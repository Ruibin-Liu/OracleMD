"""Production CUDA-graph K-step window (M2, spec section 7; E0l ported).

Persistent-graph rework (2026-12-30, spec pre-capture semantics): the
graphs are captured ONCE per shape signature and replayed across
windows.  E0q measured the earlier per-window re-capture at ~1.1 steps
of extra work: at production scale (N=60k/R=48, ~68 ms/step, of which
launch+python is only ~2%), per-window capture made the window a NET
-9%; the capture must amortize.  Pointer stability for the captured
graphs comes from fixed workspace buffers (x, v, nlist, ncnt); per
window the caller state is D2D-copied in/out and the neighbor list is
either H2D-copied into the fixed nlist buffer (explicit host pair
path) or built device-side straight into it (pairs=None production
path, gpu/nblist.py); a capacity growth is the only recapture
trigger.  The graph body is
K-INDEPENDENT (body = one step; K = replay count), so one graph pair
serves every K: the adaptive-K rollback policy needs no recapture,
superseding the spec's three-graph {25, 12, 6} pre-capture.

Structure (E0l two-graph discipline, production kernels):

    per step, SERIAL (not capturable by design):
        spread (tile)  -- cell_sort has a data-dependent host sync
                          (.get() for E) + dynamic sizing -> the whole
                          spread path stays outside graphs
        rfftn / scale / irfftn  -- cupy fft allocates per call; runs on
                          STABLE G/pot buffers so the graph's interp
                          reads fixed pointers (the cufft-exec full-graph
                          node stays the registered production item)
    per step, GRAPH g2 (captured once, replayed every step of every
                        window with the same shapes):
        interp_gather -> direct_q (Q24.40, device sticky) -> sticky
        accumulate -> combine (rint/quant/int64-add) -> dequant ->
        BAOAB streaming (half_kick / [RATTLE] / half_kick / drift_orn
        reading the DEVICE step counter / SHAKE) -> step_inc

Device-side step counter (spec section 7): the drift RNG keys on the
absolute step; inside the graph the counter is incremented by step_inc
(never cudaGraphExecKernelNodeSetParams).  The counter PERSISTS across
windows (run() resets it to step0 only -- the same buffer the serial
path writes, so serial and graph share ONE kernel binary and the RNG
stream is identical).

Window-boundary host semantics (identical to gpu/step.md_window):
  - sticky (Q24.40 overflow) accumulates across the window's steps and
    is read once at the boundary (spec: "checked at graph/window
    boundaries"); the serial path checks per step -- for the ==0 gate
    they are equivalent.
  - C1 flag (rule a: heavy-atom (mass > 3.5, rigid-water H excluded)
    displacement from the window start vs D_THRESH = 0.14 nm) computed
    on host from the end-of-window state; K=50 remains the deliberate
    over-budget point.

`first` composition: the BAOAB streaming decomposition needs
first=(absolute step == 0); a window at step0 == 0 replays gA (first
composition) once then gB (not-first) K-1 times; later windows replay
gB only.  Both graphs are captured once per (n, R) shape signature.

Caveat (pointer-stability contract): the graphs embed pointers to the
workspace buffers, the ctx device constants and the RawModule kernels.
The ctx and this GraphWindow must outlive all run() calls, and ctx
geometry (n, R, ng, rc, ...) must not change between calls -- the
workspace/graph caches key on (n, R) only.

Bitwise gate: tests/test_graph_window.py -- graph vs serial md_window,
K in {1, 5, 25, 50}, same binary.
"""
from __future__ import annotations

import numpy as np

from gpu.step import D_THRESH

_STEPINC_SRC = r"""
extern "C" __global__ void step_inc(unsigned long long* step) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *step += 1ULL;
}
"""
_INC: dict = {}
_CAST: dict = {}


def _step_inc():
    import cupy as cp
    if "k" not in _INC:
        _INC["k"] = cp.RawModule(code=_STEPINC_SRC).get_function(
            "step_inc")
    return _INC["k"]


def _cast_f64_i64():
    """Exact cast kernel (post-rint values are integral; == astype)."""
    import cupy as cp
    if "k" not in _CAST:
        _CAST["k"] = cp.ElementwiseKernel(
            "double x", "int64 y", "y = (long long)x")
    return _CAST["k"]


class GraphWindow:
    """K-step window runner: capture once per shape signature, replay.

    Persistent CUDA graphs (2026-12-30 rework, E0q justification):
    self._graphs[(n, R)] = (gA, gB) survive across run() calls; the
    only recapture triggers are an nlist capacity growth (pointer +
    stride change) -- and shape changes, which rebuild the workspace.
    """

    def __init__(self, ctx):
        self.ctx = ctx
        self._ws: dict = {}
        self._graphs: dict = {}

    def _workspace(self, n, R):
        import cupy as cp
        if self._ws.get("key") == (n, R):
            return self._ws
        ng = self.ctx.ng
        w = {
            "key": (n, R),
            "gf": cp.empty(R * ng ** 3),                      # f64
            "G": cp.empty((R, ng, ng, ng // 2 + 1),
                          dtype=cp.complex128),
            "pot": cp.empty((R, ng, ng, ng)),
            "frec": cp.empty(n * R * 3),                      # f64
            "fq": cp.empty(n * R * 3, dtype=cp.int64),
            "sticky_step": cp.zeros(1, dtype=cp.int32),
            "sticky_win": cp.zeros(1, dtype=cp.int32),
            "t_f": cp.empty(n * R * 3),                       # f64
            "t_i": cp.empty(n * R * 3, dtype=cp.int64),
            "f64": cp.empty(n * R * 3),                       # f64
            "d_step": cp.zeros(1, dtype=cp.uint64),
            # fixed state buffers the captured graphs operate on
            "wx": cp.empty(n * R * 3),
            "wv": cp.empty(n * R * 3),
            # fixed neighbor-list buffer (grow-on-demand, recapture)
            "wnlist": cp.empty((n, 64), dtype=cp.int32),
            "wncnt": cp.empty(n, dtype=cp.int32),
            "nlist_cap": 64,
        }
        self._ws = w
        self._graphs.clear()   # shape change: old graphs are stale
        return w

    # ---- serial front: spread + FFT chain into stable buffers ----
    def _front(self, x3, d, ws, R):
        import cupy as cp
        ctx = self.ctx
        ng = ctx.ng
        grid = ctx.pme.spread(x3, d["q"], ctx.box, ng=ng, mode="tile",
                              alch=d["alch"], lam=ctx.lam_dev)
        cp.multiply(grid.reshape(-1), 2.0 ** -48, out=ws["gf"])
        ws["G"][...] = cp.fft.rfftn(ws["gf"].reshape(R, ng, ng, ng),
                                    axes=(1, 2, 3))
        cp.multiply(ws["G"], ctx.c_half_dev, out=ws["G"])
        ws["pot"][...] = cp.fft.irfftn(ws["G"], s=(ng, ng, ng),
                                       axes=(1, 2, 3))

    # ---- graph body: everything after the FFT, capture-safe ----
    def _body(self, x, v, x3, d, d_nlist, d_ncnt, ws, n, R, first):
        """No syncs, no fresh allocations, stable buffers only.

        Mirrors the md_window loop body and baoab_step composition
        exactly (same kernels, same order, same constants).
        """
        import cupy as cp
        from gpu.integrate import half_kick, drift_orn
        from gpu.constrain import project_water, shake_water
        ctx = self.ctx
        # PME reciprocal forces (adjoint gather)
        ctx.pme.interp_forces(x3, d["q"], ws["pot"].reshape(R, -1),
                              ctx.box, ng=ctx.ng, out=ws["frec"],
                              alch=d["alch"], lam=ctx.lam_dev)
        # direct space: Q24.40 per-pair accumulation (device sticky)
        ctx.force_q24.direct_forces_q(
            x3, d["q"], d["sig"], d["eps"], d_nlist, d_ncnt,
            ctx.alpha, ctx.rc, box=ctx.box,
            fq_out=ws["fq"], sticky_out=ws["sticky_step"],
            alch=d["alch"], lam=ctx.lam_dev, alch_mode=ctx.alch_mode)
        # alchemical bonds: Q24.40 append-only accumulation (M3)
        if ctx.bonds is not None:
            from gpu import bonded
            bonded.bond_forces_q(
                x3, d["amap"], d["r0"], d["k0"], d["dk"],
                ctx.lam_dev, box=ctx.box, fq_out=ws["fq"],
                sticky_out=ws["sticky_step"])
        # window-level sticky accumulation (boundary-read semantics;
        # AFTER both the direct and the bond kernels)
        cp.add(ws["sticky_win"], ws["sticky_step"], out=ws["sticky_win"])
        # combine: opus quantizes the recip contribution once per atom
        cp.multiply(ws["frec"], float(1 << 40), out=ws["t_f"])
        cp.rint(ws["t_f"], out=ws["t_f"])
        _cast_f64_i64()(ws["t_f"], ws["t_i"])
        cp.add(ws["fq"], ws["t_i"], out=ws["fq"])
        # dequantize (exact 2^-40 scaling)
        cp.multiply(ws["fq"], 2.0 ** -40, out=ws["f64"])
        # BAOAB streaming composition (== integrate.baoab_step)
        s = 0.5 * ctx.dt
        f = ws["f64"]
        if not first:
            half_kick(v, f, d["mass"], n, R, s, sync=False)
            if ctx.r_oh is not None:
                project_water(v, x, d["invm"], iters=ctx.shake_iters,
                              sync=False)
        half_kick(v, f, d["mass"], n, R, s, sync=False)
        drift_orn(x, v, d["mass"], n, R, s=s, gamma=ctx.gamma,
                  dt=ctx.dt, kT=ctx.kT, step_ptr=ws["d_step"],
                  seed=ctx.seed, sync=False)
        if ctx.r_oh is not None:
            shake_water(x, d["invm"], r_oh=ctx.r_oh, r_hh=ctx.r_hh,
                        iters=ctx.shake_iters, sync=False)
        # device step counter ++ AFTER the drift read (first replay
        # of a window at step0 reads step0, matching the serial loop)
        _step_inc()((1,), (1,), (ws["d_step"],))

    def _capture(self, x3, d, ws, n, R):
        """Capture the (gA, gB) graph pair once; state is restored."""
        import cupy as cp
        wx, wv = ws["wx"], ws["wv"]
        x_save, v_save = wx.copy(), wv.copy()
        d_nlist, d_ncnt = ws["wnlist"], ws["wncnt"]
        # warmup (JIT + allocator + pool) -- executes once
        self._front(x3, d, ws, R)
        self._body(wx, wv, x3, d, d_nlist, d_ncnt, ws, n, R, True)
        cp.cuda.Stream.null.synchronize()
        cp.copyto(wx, x_save)
        cp.copyto(wv, v_save)
        ws["sticky_win"].fill(0)
        s = cp.cuda.Stream()
        with s:
            s.synchronize()
            s.begin_capture()
            self._body(wx, wv, x3, d, d_nlist, d_ncnt, ws, n, R, True)
            g_a = s.end_capture()
            s.begin_capture()
            self._body(wx, wv, x3, d, d_nlist, d_ncnt, ws, n, R, False)
            g_b = s.end_capture()
        s.synchronize()
        # defensive restore (CUDA capture records without executing,
        # but restore regardless -- cheap and makes the invariant
        # local): counters/sticky are reset by run() anyway
        cp.copyto(wx, x_save)
        cp.copyto(wv, v_save)
        return g_a, g_b

    def run(self, x, v, pairs, step0, k_steps):
        """Run ONE K-step window in place; returns (c1_flags, sticky).

        x, v: flat device f64 (n*R*3,).  Same call contract as
        gpu/step.md_window (x, v are mutated to the end-of-window
        state -- via the fixed buffers, D2D-copied back).
        """
        import cupy as cp
        ctx = self.ctx
        n = ctx.n
        R = x.shape[0] // (3 * n)
        ctx.r_rep = R
        ws = self._workspace(n, R)
        d = ctx.dev_consts()

        # host mirror for the C1 reference (caller state)
        xh = cp.asnumpy(x).reshape(n, R, 3)
        x_win0 = xh.copy()
        if pairs is None:
            # production path: device union builder writes straight
            # into the fixed workspace buffers (no host roundtrip, no
            # H2D); a capacity growth swaps the nlist buffer, which is
            # the recapture trigger below
            from gpu import nblist
            nlist, ncnt = nblist.build_union_list(
                x.reshape(n, R, 3), ctx.box, ctx.rc + ctx.skin,
                out_nlist=ws["wnlist"], out_ncnt=ws["wncnt"])
            if nlist is not ws["wnlist"]:
                ws["wnlist"] = nlist
                ws["nlist_cap"] = int(nlist.shape[1])
                self._graphs.pop((n, R), None)
        else:
            nlist, ncnt = ctx.lists(xh, pairs)
            maxnb = nlist.shape[1]
            if maxnb > ws["nlist_cap"]:
                # capacity growth: pointers + strides change -> recapture
                ws["wnlist"] = cp.empty((n, maxnb), dtype=cp.int32)
                ws["nlist_cap"] = maxnb
                self._graphs.pop((n, R), None)
            wl = ws["wnlist"][:, :maxnb]
            cp.copyto(wl, cp.asarray(nlist))
            cp.copyto(ws["wncnt"], cp.asarray(ncnt))

        # fixed state buffers: the captured graphs operate on these
        wx, wv = ws["wx"], ws["wv"]
        cp.copyto(wx, x)
        cp.copyto(wv, v)
        x3 = wx.reshape(n, R, 3)

        first = (step0 == 0)
        ws["d_step"].fill(int(step0))
        ws["sticky_win"].fill(0)

        pair = self._graphs.get((n, R))
        if pair is None:
            pair = self._capture(x3, d, ws, n, R)
            self._graphs[(n, R)] = pair
            ws["d_step"].fill(int(step0))
            ws["sticky_win"].fill(0)
        ga, gb = pair

        # replay: K steps of [serial front + graph body]
        n_first = 1 if first else 0
        for _ in range(k_steps):
            self._front(x3, d, ws, R)
            if n_first > 0:
                ga.launch()
                n_first -= 1
            else:
                gb.launch()
        cp.cuda.Stream.null.synchronize()

        # window boundary (host): sticky + C1 flag, md_window semantics
        sticky = int(ws["sticky_win"].get()[0])
        # deliver the end-of-window state to the caller's buffers
        cp.copyto(x, wx)
        cp.copyto(v, wv)
        flags = 0
        x_end = cp.asnumpy(wx).reshape(n, R, 3)
        if (ctx.mass > 3.5).any():
            disp = np.abs(x_end - x_win0)
            worst = float(disp[ctx.mass > 3.5].max())
            if worst > D_THRESH:
                flags += 1
        return flags, sticky
