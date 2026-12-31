"""Alchemical energy layer (M3, Q-007/B9): U(x; lambda) on device.

The C3 quadratic expansion (spec 5.1) for the current engine class
(no exceptions kernel, no dispersion tail; alchemical bonds linear):

    U(lambda_k; x_r) = E_LJ_plain(x_r)                 [lambda-free]
        + c0(r) + c1(r)*lam + c2(r)*lam^2              direct coulomb,
          bucketed by pair class (env/env, exactly-one-alch,
          both-alch; q_i(lam) q_j(lam) is 1, lam, lam^2 * q_i q_j)
        + S_ee(r) + 2*lam*S_ea(r) + lam^2*S_aa(r)      recip: the
          spread is linear in q up to the per-cell quantization
          rounding, so separately-quantized env/alch grids give the
          quadratic to ulp tolerance
        - alpha/sqrt(pi) * (S_env + lam^2 * S_alch)    self energy
        + sum over softcore pairs U_sc(r; lam_k)       evaluated
          directly per (alch pair, state) -- cheap, N_alch pairs only
        + sum over bonds 0.5*k(lam)*(r-r0)^2           linear in lam

direct_energy_q: per-pair Q34.30 quantization (llrint(E * 2^30)),
int64 per-thread registers, per-atom buckets, exact integer sums --
order-free and deterministic by construction (the house fxp
discipline; dequantized once at the end).  Both endpoints process
every pair (the full list), so totals are halved.

The rfftn half-space energy sum carries explicit hermitian weights
(w=2 generic, w=1 on the kz in {0, ng/2} self-conjugate planes); the
ctx c_half_dev is ng^3-scaled (the potential-chain normalization),
so the energy divides by ng^3 -- an exact power-of-two division.

Engine-class limitation (registered): exception terms and the
dispersion tail are NOT in the GPU energy layer yet (the real-topology
ingest layer brings them; the A6 fixtures avoid both).
"""
from __future__ import annotations

import numpy as np

from .erfc_poly import emit_cuda

_KERNEL_TMPL = r"""
#define KE %(ke)s
#define INV_SQRT_PI %(ispi)s

__ERFC__

// Q34.30 direct-space ENERGY, class-bucketed for the C3 quadratic.
// One thread per (atom, replica); four int64 registers; every pair is
// processed by both endpoint threads -> totals halved at the host.
// Buckets: [0]=c0 (env-env coulomb), [1]=c1 (one-alch coulomb),
// [2]=c2 (both-alch coulomb), [3]=e_lj_plain (plain-LJ pairs; the
// softcore pairs are evaluated per state outside this kernel).
extern "C" __global__ void direct_energy_q(
    const double* __restrict__ x, const int* __restrict__ nlist,
    const int* __restrict__ ncount,
    const double* __restrict__ q, const double* __restrict__ sig,
    const double* __restrict__ eps,
    const char* __restrict__ alch, const int alch_mode,
    long long* __restrict__ Ecls,
    int N, int R, int maxnb, int periodic,
    double rc2, double alpha,
    double Lx, double Ly, double Lz,
    double invlx, double invly, double invlz,
    double scale, double vmaxd)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int a = idx / R, r = idx - a * R;
    if (a >= N) return;
    long long i = ((long long)a * R + r) * 3;
    double xi = x[i], yi = x[i + 1], zi = x[i + 2];
    double qa = q[a], sa = sig[a], ea = eps[a];
    long long b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    int nb = ncount[a];
    for (int k = 0; k < nb; ++k) {
        int j = nlist[a * maxnb + k];
        long long jb = ((long long)j * R + r) * 3;
        double dx = x[jb] - xi, dy = x[jb + 1] - yi, dz = x[jb + 2] - zi;
        if (periodic) {
            double ux = dx * invlx; ux -= rint(ux); dx = ux * Lx;
            double uy = dy * invly; uy -= rint(uy); dy = uy * Ly;
            double uz = dz * invlz; uz -= rint(uz); dz = uz * Lz;
        }
        double r2 = (dx * dx + dy * dy) + dz * dz;
        double inside = (r2 < rc2) ? 1.0 : 0.0;
        double r2s = r2 < 1e-12 ? 1e-12 : r2;
        double rr = sqrt(r2s);
        double inv_r = 1.0 / rr;
        double ar = alpha * rr;
        double y = ar * ar;
        double emx2 = exp(-y);
        double er = erfc_poly(ar, emx2);
        double e_c = KE * (qa * q[j]) * er * inv_r;
        int ai = (int)alch[a], aj = (int)alch[j];
        int scpair = alch_mode ? (ai | aj) : (ai ^ aj);
        double e_lj = 0.0;
        if (!scpair) {
            double s = 0.5 * (sa + sig[j]);
            double sr2 = s * s / (r2s);
            double sr6 = sr2 * sr2 * sr2;
            double eij = sqrt(ea * eps[j]);
            e_lj = 4.0 * eij * (sr6 * sr6 - sr6);
        }
        double vals[2]; vals[0] = e_c * inside; vals[1] = e_lj * inside;
        long long* regs[4];
        int cls = (ai & aj) ? 2 : ((ai ^ aj) ? 1 : 0);
        regs[0] = &b0; regs[1] = &b1; regs[2] = &b2; regs[3] = &b3;
        // coulomb into its class bucket, LJ into b3
        double s0 = vals[0] * scale;
        if (!(fabs(s0) <= vmaxd)) s0 = (s0 > 0.0) ? vmaxd : -vmaxd;
        *regs[cls] += llrint(s0);
        if (scpair == 0) {
            double s1 = vals[1] * scale;
            if (!(fabs(s1) <= vmaxd)) s1 = (s1 > 0.0) ? vmaxd : -vmaxd;
            b3 += llrint(s1);
        }
    }
    long long* out = Ecls + (((long long)a * R + r) * 4);
    out[0] = b0; out[1] = b1; out[2] = b2; out[3] = b3;
}
"""

_MOD = None


def _constants():
    from opus.nonbonded import KE
    ispi = 1.0 / np.sqrt(np.pi)
    return repr(KE), repr(ispi)


def _module():
    global _MOD
    if _MOD is None:
        import cupy as cp
        ke, ispi = _constants()
        src = (_KERNEL_TMPL
               .replace("%(ke)s", ke)
               .replace("%(ispi)s", ispi)
               .replace("__ERFC__", emit_cuda()))
        _MOD = cp.RawModule(code=src, options=("-fmad", "false"))
    return _MOD


def direct_energy_classes(x3, q, sig, eps, nlist, ncnt, alch, alpha, rc,
                          box=None, alch_mode=0):
    """Per-replica C3 coulomb class coefficients + plain-LJ energy.

    Returns (c0, c1, c2, e_lj_plain) -- (R,) float64 arrays, kJ/mol,
    the DIRECT-space pieces only (halved double count included):
    U_direct(lam) = c0 + c1*lam + c2*lam^2 + e_lj_plain(+ softcore per
    state).  Q34.30 int64 accumulation inside (order-free).
    """
    import cupy as cp
    m = _module()
    N, R, _ = x3.shape
    maxnb = nlist.shape[1]
    scale = float(1 << 30)
    vmax = float(2.0 ** 62)
    if box is not None:
        box = np.asarray(box, dtype=np.float64)
        inv_box = np.linalg.inv(box)
        bd = np.linalg.inv(inv_box)
        ld = np.diag(bd)
        ild = np.diag(inv_box)
    else:
        ld = np.zeros(3)
        ild = np.zeros(3)

    def _d(a, dt=np.float64):
        if hasattr(a, "get"):
            return cp.ascontiguousarray(a, dtype=dt)
        return cp.asarray(np.ascontiguousarray(a, dtype=dt))

    x_dev = _d(x3)
    if alch is None:
        alch = cp.zeros(N, dtype=cp.int8)
    else:
        alch = _d(alch, np.int8)
    Ecls = cp.zeros(N * R * 4, dtype=cp.int64)
    args = (x_dev, _d(nlist, np.int32), _d(ncnt, np.int32),
            _d(q), _d(sig), _d(eps), alch, np.int32(alch_mode),
            Ecls, N, R, maxnb, 1 if box is not None else 0,
            rc * rc, alpha,
            float(ld[0]), float(ld[1]), float(ld[2]),
            float(ild[0]), float(ild[1]), float(ild[2]),
            scale, vmax)
    block = 128
    grid = (int((N * R + block - 1) // block),)
    m.get_function("direct_energy_q")(grid, (block,), args)
    cp.cuda.Stream.null.synchronize()
    ec = Ecls.reshape(N, R, 4)
    tot = ec.sum(axis=0)            # (R, 4) exact integer sums
    tot = cp.asnumpy(tot) * (2.0 ** -30)
    return (tot[:, 0] * 0.5, tot[:, 1] * 0.5,
            tot[:, 2] * 0.5, tot[:, 3] * 0.5)


def recip_quadratic(x3, q, alch, box, ng, c_half_dev):
    """Reciprocal-space quadratic coefficients (S_ee, S_ea, S_aa).

    E_recip(lam) = S_ee + lam*S_ea + lam^2*S_aa  (kJ/mol, per
    replica) from TWO separately-quantized spreads (env charges, alch
    charges):  0.5*|A + lam*B|^2 c = 0.5|A|^2 c
    + lam*Re(A conj(B)) c + 0.5 lam^2 |B|^2 c.  (S_ea carries NO
    factor 1/2 or 2 -- the cross term is lam * S_ea exactly.)  The
    env/alch grids quantize independently, so the quadratic holds to
    the grid ulp (Q16.48 per cell), not bitwise.
    """
    import cupy as cp
    from . import pme as gpme
    N, R, _ = x3.shape
    qh = np.asarray(q, dtype=np.float64)
    if alch is None:
        alch_h = np.zeros(N, dtype=np.int8)
    else:
        alch_h = (cp.asnumpy(alch) if hasattr(alch, "get")
                  else np.asarray(alch, dtype=np.int8))
    q_env = np.where(alch_h != 0, 0.0, qh)
    q_alch = np.where(alch_h != 0, qh, 0.0)
    # the c_half_dev already carries the ng^3 potential-chain scaling:
    # divide it back out (exact, power of two)
    inv_n3 = 1.0 / float(ng ** 3)
    # hermitian weights: w=2 generic, w=1 on the kz in {0, ng/2}
    w = np.full((1, 1, ng, ng // 2 + 1), 2.0)
    w[..., 0] = 1.0
    w[..., ng // 2] = 1.0
    w_dev = cp.asarray(w)
    out = []
    for qa in (q_env, q_alch):
        grid = gpme.spread(x3, cp.asarray(qa), box, ng=ng, mode="tile")
        gf = grid.astype(cp.float64).reshape(R, ng, ng, ng) * (2.0 ** -48)
        out.append(cp.fft.rfftn(gf, axes=(1, 2, 3)))
    G_env, G_alch = out
    c = c_half_dev.reshape(1, ng, ng, ng // 2 + 1)
    S_ee = 0.5 * (w_dev * (cp.abs(G_env) ** 2) * c).sum(
        axis=(1, 2, 3)) * inv_n3
    S_aa = 0.5 * (w_dev * (cp.abs(G_alch) ** 2) * c).sum(
        axis=(1, 2, 3)) * inv_n3
    S_ea = (w_dev * (G_env.real * G_alch.real
                     + G_env.imag * G_alch.imag) * c).sum(
        axis=(1, 2, 3)) * inv_n3
    return (cp.asnumpy(S_ee), cp.asnumpy(S_ea), cp.asnumpy(S_aa))


def softcore_states(xh, q, sig, eps, alch, nlist, ncnt, lams, rc,
                    box=None, alch_mode=0):
    """Per-state softcore LJ energies (K,) per replica: U_sc summed
    over exactly-one-alch pairs (mode 0) at each state's lambda.

    Host numpy, vectorized over pairs; xh host (N, R, 3).  Minimum
    image + rc masking (the pair only counts inside the cutoff, the
    same as the reference's direct-space loop).
    """
    from opus.alchem import softcore_lj
    N, R, _ = xh.shape
    alch_h = np.asarray(alch, dtype=np.int8)
    K = len(lams)
    tot = np.zeros((K, R))
    alch_idx = np.where(alch_h != 0)[0]
    if alch_mode == 1:
        # "all": both-alch pairs also soften -- handled by scanning all
        # rows whose pair class is any-alch; keep to mode 0 for now
        raise NotImplementedError("alch_mode=1 softcore energies")
    Ld = np.zeros(3)
    if box is not None:
        Ld = np.diag(np.asarray(box, dtype=np.float64))
        inv = 1.0 / Ld
    for a in alch_idx:
        js = nlist[a, :ncnt[a]]
        for j in js:
            if alch_h[j] != 0:
                continue        # both-alch = plain LJ (mode "full")
            d = xh[j] - xh[a]                   # (R, 3)
            if box is not None:
                d -= Ld * np.round(d * inv)
            r = np.sqrt((d * d).sum(-1))       # (R,)
            m = r < rc                          # inside mask (ref)
            if not m.any():
                continue
            rm = np.where(m, r, 2.0 * rc)
            sij = 0.5 * (sig[a] + sig[j])
            eij = np.sqrt(eps[a] * eps[j])
            for k, lam in enumerate(lams):
                U, _, _ = softcore_lj(rm, sij, eij, lam)
                U = np.where(m, U, 0.0)
                tot[k] += U
    return tot


def bond_linear(xh, bonds, lams):
    """Alchemical bond energies per state: 0.5*k(lam)*(r-r0)^2 summed
    over bonds; linear in lambda.  xh host (N, R, 3)."""
    N, R, _ = xh.shape
    K = len(lams)
    tot = np.zeros((K, R))
    bij = bonds["bij"]
    for b in range(bij.shape[0]):
        i, j = int(bij[b, 0]), int(bij[b, 1])
        r0 = float(bonds["r0"][b])
        k0 = float(bonds["k0"][b])
        dk = float(bonds["dk"][b])
        d = xh[j] - xh[i]
        rr = np.sqrt((d * d).sum(-1))
        dd = rr - r0
        for k, lam in enumerate(lams):
            tot[k] += 0.5 * (k0 + lam * dk) * dd * dd
    return tot


def alchemical_energy_fn(ctx):
    """HrexRunner energy_fn seam: fn(x_dev_flat, lams) -> U (K, R).

    Rebuilds the union list at the call (a valid superset for the
    current conformations) and assembles the C3 quadratic + per-state
    softcore + linear bonds.  x is the DEVICE flat state.
    """
    import cupy as cp
    from . import nblist as gnb
    from opus.nonbonded import KE as _KE

    def fn(x, lams):
        import cupy as cp
        n = ctx.n
        if hasattr(x, "get"):
            x = cp.asnumpy(x)
        x = np.ascontiguousarray(x)
        if x.ndim == 3:            # (n, R, 3) from the runner's _U
            x3 = cp.asarray(x)
        else:                      # flat (n*R*3,)
            x3 = cp.asarray(x.reshape(n, x.shape[0] // (3 * n), 3))
        R = x3.shape[1]
        lams = np.asarray(lams, dtype=float)
        K = len(lams)
        nl, nc = gnb.build_union_list(x3, ctx.box, ctx.rc + ctx.skin)
        alch = ctx.alch
        c0, c1, c2, elj = direct_energy_classes(
            x3, ctx.q, ctx.sig, ctx.eps, nl, nc, alch, ctx.alpha,
            ctx.rc, box=ctx.box, alch_mode=ctx.alch_mode)
        s_ee, s_ea, s_aa = recip_quadratic(
            x3, ctx.q, alch, ctx.box, ctx.ng, ctx.c_half_dev)
        alch_h = (np.zeros(n, dtype=np.int8) if alch is None
                  else np.asarray(alch, dtype=np.int8))
        s_env = float(np.sum(ctx.q[alch_h == 0] ** 2))
        s_alch = float(np.sum(ctx.q[alch_h != 0] ** 2))
        self_c = -_KE * ctx.alpha / np.sqrt(np.pi)
        xh = cp.asnumpy(x3)
        nlh = cp.asnumpy(nl)
        nch = cp.asnumpy(nc)
        sc = softcore_states(xh, ctx.q, ctx.sig, ctx.eps, alch_h,
                             nlh, nch, lams, ctx.rc, box=ctx.box,
                             alch_mode=ctx.alch_mode)
        if ctx.bonds is not None:
            bd = bond_linear(xh, ctx.bonds, lams)
        else:
            bd = np.zeros((K, R))
        lam = lams[:, None]
        U = (elj[None, :] + c0[None, :] + c1[None, :] * lam
             + c2[None, :] * lam * lam
             + s_ee[None, :] + lam * s_ea[None, :]
             + lam * lam * s_aa[None, :]
             + self_c * (s_env + lam * lam * s_alch)
             + sc + bd)
        return U

    return fn
