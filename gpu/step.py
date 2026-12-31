"""Production MD step assembly (M2): the full GPU step chain.

    spread (Q16.48 tile) -> dequantize -> rfftn -> c(m) -> irfftn -> phi
    -> interp_gather (adjoint reciprocal forces, fp64)
    + direct_q (Q24.40, per-pair pillar-1 accumulation)
    -> force combine (elementwise int64 add of the quantized reciprocal
       contribution -- opus single_point quantizes the recip force once
       per atom; elementwise == per (atom, replica, component), order-free)
    -> dequantize (exact 2^-40 scaling)
    -> baoab_step (+SHAKE / RATTLE inline)

K-window chunking (the neighbor-list rebuild cadence) must not perturb
the trajectory: pillar 5 (different lists -> identical forces; pairs
beyond rc+skin are exact zero / absent) + pillar 3 (the O-step RNG keys
on the ABSOLUTE step counter, never a window-relative one).  The M2 gate:
forall K in {1,5,25,50}, same binary, bitwise-equal trajectories.

C1 flag (ruling a): heavy-atom (mass > 3.5 -- rigid-water H excluded
per spec 5.2; HMR x3 puts water H at 3.02, which a mass >= 2 filter
would wrongly include) displacement from the window
start vs d_thresh = 0.14 nm; K=50 is the deliberate over-budget point
(200 fs heavy-atom displacement p50 0.16-0.18 > 0.14 at dt=4 fs).
"""
from __future__ import annotations

import numpy as np

D_THRESH = 0.14  # nm, ruling a


class StepCtx:
    """Immutable per-system constants + device-resident influence table."""

    def __init__(self, *, q, sig, eps, mass, box, ng, tc, alpha, rc, skin,
                 dt, gamma, kT, seed, r_oh, r_hh, shake_iters=12,
                 bonds=None, alch=None, alch_mode=0):
        import cupy as cp
        self.q = np.ascontiguousarray(q, dtype=np.float64)
        self.sig = np.ascontiguousarray(sig, dtype=np.float64)
        self.eps = np.ascontiguousarray(eps, dtype=np.float64)
        self.mass = np.asarray(mass, dtype=np.float64)
        self.invm = (1.0 / self.mass).astype(np.float64)
        self.box = np.asarray(box, dtype=np.float64)
        self.ng = int(ng)
        self.tc = int(tc)
        self.alpha = float(alpha)
        self.rc = float(rc)
        self.skin = float(skin)
        self.dt = float(dt)
        self.gamma = float(gamma)
        self.kT = float(kT)
        self.seed = int(seed)
        # None = 无约束体系(柔性溶质/非水系统);baoab_step 与
        # graph_window._body 均按 None 跳过 SHAKE/RATTLE
        self.r_oh = None if r_oh is None else float(r_oh)
        self.r_hh = None if r_hh is None else float(r_hh)
        self.shake_iters = int(shake_iters)
        self.n = int(self.q.shape[0])
        from opus.pme import PmeGrid
        g = PmeGrid(self.box, (self.ng, self.ng, self.ng), self.alpha,
                    order=4)
        self.inv_box = g.inv_box
        ch = np.ascontiguousarray(g.c[:, :, :self.ng // 2 + 1])
        # opus.pme normalization: phi = N_grid_total * ifftn(qhat * c).
        # The N factor was MISSING from the GPU FFT chain since the
        # first water-engine commit -- found 2026-12-31 by the M3 A6
        # cross-check (GPU forces vs opus.alchem): the recip forces
        # were ng**3 (~10x4-10x5) times too small.  It survived because
        # every bitwise gate is GPU-vs-GPU self-consistent and the
        # dynamics fixtures were charge-zero, so nothing ever
        # cross-checked the ABSOLUTE reciprocal forces.  ng is a power
        # of two (enforced) -> ng**3 is a power of two -> the multiply
        # is EXACT (no rounding, no ulp change in the fix itself).
        ch = ch * float(self.ng ** 3)
        self.c_half_dev = cp.asarray(ch)
        from gpu import force_q24, pme
        self.pme = pme
        self.force_q24 = force_q24
        self._dev = {}
        # alchemical bonds (M3): bij (nb,2) int32, r0/k0/dk (nb,)
        # f64; dk = k(1) - k(0); k_b(lambda_r) = k0[b] + lam[r]*dk[b]
        # evaluated in-kernel.  None = no bonded forces (water engine).
        if bonds is not None:
            from gpu.bonded import bond_atom_map
            amap = bond_atom_map(bonds["bij"], self.n)
            self.bonds = {
                "bij": np.ascontiguousarray(
                    bonds["bij"], dtype=np.int32),
                "r0": np.ascontiguousarray(
                    bonds["r0"], dtype=np.float64),
                "k0": np.ascontiguousarray(
                    bonds["k0"], dtype=np.float64),
                "dk": np.ascontiguousarray(
                    bonds["dk"], dtype=np.float64),
                "amap": amap,
                "maxab": int(amap[4]),
            }
        else:
            self.bonds = None
        # alchemical atom flags (M3, spec 4.6): q_i(lam) = lam*q_i on
        # alchemical atoms (annihilation/decouple charge form); the
        # softcore LJ applies to pairs with exactly one alchemical atom
        # (alch_mode 0 "full", the decouple default) or any (1 "all").
        # None -> all zero (the water engine, bitwise unchanged).
        if alch is not None:
            # alchemical atom INDICES (the opus.alchem convention);
            # stored as an (n,) int8 flag array for the kernels
            idx = np.asarray(alch, dtype=np.int64).ravel()
            flags = np.zeros(self.n, dtype=np.int8)
            flags[idx] = 1
            self.alch = flags
        else:
            self.alch = None
        self.alch_mode = int(alch_mode)
        # per-SLOT lambda state (M3, spec 4.4/8.1): a FIXED device
        # buffer attached by the HREX driver; HREX swaps are CONTENT
        # permutations (pointer never changes -> captured graphs stay
        # valid).  None until attach_lam is called (bonds require it).
        self._lam_dev = None

    def attach_lam(self, lam_dev):
        """Attach the (R,) float64 device lambda buffer (per slot).
        Call once, before the first window; the pointer is then fixed
        for the lifetime of the captured graphs."""
        import cupy as cp
        if self._lam_dev is not None:
            raise RuntimeError("lam buffer already attached")
        self._lam_dev = cp.asarray(lam_dev, dtype=cp.float64)
        return self._lam_dev

    def update_lam(self, lam_host):
        """Update the lambda CONTENTS in place (HREX swap semantics:
        state moves, pointer stays)."""
        import cupy as cp
        cp.copyto(self._lam_dev, cp.asarray(lam_host, dtype=cp.float64))

    @property
    def lam_dev(self):
        if self._lam_dev is None:
            if self.bonds is None:
                return None
            raise RuntimeError("bonds require ctx.attach_lam() first")
        return self._lam_dev

    def dev_consts(self):
        import cupy as cp
        if "q" not in self._dev:
            self._dev["q"] = cp.asarray(self.q)
            self._dev["sig"] = cp.asarray(self.sig)
            self._dev["eps"] = cp.asarray(self.eps)
            self._dev["mass"] = cp.asarray(self.mass)
            self._dev["invm"] = cp.asarray(self.invm)
            if self.alch is not None:
                self._dev["alch"] = cp.asarray(self.alch)
            else:
                self._dev["alch"] = None
            if self.bonds is not None:
                self._dev["r0"] = cp.asarray(self.bonds["r0"])
                self._dev["k0"] = cp.asarray(self.bonds["k0"])
                self._dev["dk"] = cp.asarray(self.bonds["dk"])
                o, bi, bs, ac, mb = self.bonds["amap"]
                self._dev["amap"] = (cp.asarray(o), cp.asarray(bi),
                                     cp.asarray(bs), cp.asarray(ac), mb)
        return self._dev

    def lists(self, x_host, pairs):
        """Full per-atom lists from an undirected pair list (exclusions
        already removed by the caller)."""
        n = self.n
        maxnb = max(sum(1 for p in pairs if a in p) for a in range(n)) + 1
        nlist = np.full((n, maxnb), -1, dtype=np.int32)
        ncnt = np.zeros(n, dtype=np.int32)
        for (i, j) in pairs:
            nlist[i, ncnt[i]] = j
            ncnt[i] += 1
            nlist[j, ncnt[j]] = i
            ncnt[j] += 1
        return nlist, ncnt


def brute_pairs_vec(x0, box, rc):
    """Vectorized MIC UNION pair list within rc (host): a pair is listed
    if within rc in ANY replica (opus build_union_list semantics)."""
    n, R, _ = x0.shape
    L = np.diag(np.asarray(box, dtype=np.float64))
    mask = np.zeros((n, n), dtype=bool)
    for r in range(R):
        d = np.abs(x0[:, r, :] - x0[:, r, :][:, None, :])
        d = np.minimum(d, L - d)
        mask |= np.sqrt((d ** 2).sum(-1)) < rc
    iu, ju = np.where(np.triu(np.ones((n, n), dtype=bool), 1) & mask)
    return list(zip(iu.tolist(), ju.tolist()))


def md_window(ctx, x, v, pairs, step0, k_steps, x_snap=None,
              fq_snap=None):
    """Run ONE K-step window in place; x, v are device arrays (flat f64).

    The neighbor list is rebuilt at the window start.  Returns the C1
    flag count: heavy-atom displacement from the window start crossing
    D_THRESH (rule a; heavy = mass > 3.5, rigid-water H excluded:
    spec 5.2 -- the mass >= 2 proxy silently includes HMR x3 water H
    at 3.02, found by the q006 d=0.14 re-measure 2026-12-30).

    pairs: undirected host pair list (test-scale brute oracle) or
    None -> the device-side union cell-list builder (gpu/nblist.py,
    production; spec 5.2 union semantics, no host roundtrip)."""
    import cupy as cp
    from gpu import integrate
    n, R = ctx.n, x.shape[0] // (3 * ctx.n)
    ctx.r_rep = R
    xh = cp.asnumpy(x).reshape(n, R, 3)
    x_win0 = xh.copy()
    x3 = x.reshape(n, R, 3)  # device-side (N, R, 3) view for the kernels
    if pairs is None:
        # production path: device-side union cell-list builder
        # (spec 5.2 union semantics; replaces the host brute oracle)
        from gpu import nblist
        d_nlist, d_ncnt = nblist.build_union_list(
            x3, ctx.box, ctx.rc + ctx.skin)
    else:
        nlist, ncnt = ctx.lists(xh, pairs)
        d_nlist = cp.asarray(nlist)
        d_ncnt = cp.asarray(ncnt)
    d = ctx.dev_consts()
    flags = 0
    for step in range(step0, step0 + k_steps):
        # PME: spread -> dequant -> rfft -> c(m) -> irfft -> phi
        grid = ctx.pme.spread(x3, d["q"], ctx.box, ng=ctx.ng,
                              mode="tile", alch=d["alch"],
                              lam=ctx.lam_dev)
        gf = grid.astype(np.float64) * (2.0 ** -48)
        G = cp.fft.rfftn(gf, axes=(1, 2, 3))
        G *= ctx.c_half_dev
        pot = cp.fft.irfftn(G, s=(ctx.ng, ctx.ng, ctx.ng),
                            axes=(1, 2, 3)).real
        f_recip = ctx.pme.interp_forces(x3, d["q"],
                                        pot.reshape(ctx.r_rep, -1),
                                        ctx.box, ng=ctx.ng,
                                        alch=d["alch"], lam=ctx.lam_dev)
        # direct: Q24.40 per-pair accumulation
        if ctx._lam_dev is not None and ctx._lam_dev.shape[0] != R:
            raise RuntimeError("lam buffer R mismatch")
        Fq_dir, sticky = ctx.force_q24.direct_forces_q(
            x3, d["q"], d["sig"], d["eps"], d_nlist, d_ncnt,
            ctx.alpha, ctx.rc, box=ctx.box, alch=d["alch"],
            lam=ctx.lam_dev, alch_mode=ctx.alch_mode)
        # alchemical bonds: Q24.40 append-only accumulation (M3)
        if ctx.bonds is not None:
            from gpu import bonded
            sticky_b = bonded.bond_forces_q(
                x3, d["amap"], d["r0"], d["k0"], d["dk"],
                ctx.lam_dev, box=ctx.box, fq_out=Fq_dir)
            sticky += sticky_b
        if sticky:
            raise RuntimeError(f"Q24.40 overflow (sticky={sticky})")
        # combine: opus quantizes the recip contribution once per atom
        Fq = Fq_dir + cp.rint(f_recip * float(1 << 40)).astype(cp.int64)
        f64 = Fq * (2.0 ** -40)
        integrate.baoab_step(x, v, f64.reshape(-1), d["mass"],
                             d["invm"], n, R, dt=ctx.dt, gamma=ctx.gamma,
                             kT=ctx.kT, step=step, seed=ctx.seed,
                             first=(step == 0), r_oh=ctx.r_oh,
                             r_hh=ctx.r_hh, iters=ctx.shake_iters)
        if x_snap is not None:
            x_snap.append(cp.asnumpy(x).copy())
        if fq_snap is not None:
            fq_snap.append(cp.asnumpy(Fq).copy())
    # C1 flag: heavy-atom displacement vs window start (rule a)
    x_end = cp.asnumpy(x).reshape(n, R, 3)
    if (ctx.mass > 3.5).any():
        disp = np.abs(x_end - x_win0)
        worst = float(disp[ctx.mass > 3.5].max())
        if worst > D_THRESH:
            flags += 1
    return flags
