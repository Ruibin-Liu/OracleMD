"""M2 CUDA-graph gate: graph replay vs serial md_window, bitwise.

gpu/graph_window.py captures the post-FFT chain (interp -> direct_q ->
combine -> BAOAB+SHAKE -> device step counter) into per-window graphs
and replays them K times; spread (cell_sort host sync) and the FFT
chain run serially by design (E0l structure).  Gate: for K in
{1, 5, 25, 50} the graph path must reproduce the serial md_window
trajectory bitwise -- same binary, same kernels, same RNG stream
(pillar 3: the O-step keys on the absolute step via the device-side
counter; pillar 5: K-window chunking neutrality carries over to the
graph form).  C1 flag counts (rule a) must match the serial arm;
sticky (Q24.40 overflow) must be 0 on clean physics.

Run-to-run determinism (M15 sanity) for the graph arm is gated too.
K=50 keeps the deliberate over-budget point semantics.
"""
import numpy as np
import pytest

from opus.dynamics import KB_KJ
from gpu.step import md_window, brute_pairs_vec
from gpu.graph_window import GraphWindow
from tests.test_m2_forall_k import water_cluster


def _pairs(xh, ctx, L):
    return [(i, j) for (i, j) in brute_pairs_vec(
        xh, np.diag([L, L, L]), ctx.rc + ctx.skin)
        if i // 3 != j // 3]


@pytest.fixture(scope="module")
def gctx():
    cupy = pytest.importorskip("cupy")
    from gpu.step import StepCtx
    # same physical system as the forall-K serial gate (skin 0.35 is
    # calibrated for water-like forces; see tests/test_m2_forall_k.py)
    nw, r, L = 64, 2, 2.6
    x0 = water_cluster(nw, r, seed=17, box_len=L, jitter=0.01,
                       min_sep=0.42)
    rng = np.random.default_rng(18)
    n = nw * 3
    q = np.tile(np.array([-0.734, 0.367, 0.367]), nw)
    sig = np.tile(np.array([0.3186, 0.0087, 0.0087]), nw)
    eps = np.tile(np.array([0.6502, 0.0, 0.0]), nw)
    m = np.tile(np.array([15.999, 1.008, 1.008]), nw)
    v0 = rng.normal(0, 0.15, x0.shape)
    ctx = StepCtx(q=q, sig=sig, eps=eps, mass=m, box=np.diag([L, L, L]),
                  ng=64, tc=8, alpha=3.5, rc=0.9, skin=0.35,
                  dt=2.0e-3, gamma=1.0, kT=KB_KJ * 300.0, seed=77,
                  r_oh=0.09572, r_hh=0.15139)
    return dict(ctx=ctx, x0=x0, v0=v0, n=n, r=r, L=L, cupy=cupy)


def _run_serial(ctx, x0, v0, K, nsteps, n, r, L):
    import cupy as cp
    x = cp.asarray(x0.reshape(-1))
    v = cp.asarray(v0.reshape(-1))
    flags = []
    step = 0
    while step < nsteps:
        k = min(K, nsteps - step)
        xh = cp.asnumpy(x).reshape(n, r, 3)
        f = md_window(ctx, x, v, _pairs(xh, ctx, L), step, k)
        flags.append(f)
        step += k
    return {"x": cp.asnumpy(x).copy(), "v": cp.asnumpy(v).copy(),
            "flags": flags}


def _run_graph(ctx, x0, v0, K, nsteps, n, r, L):
    import cupy as cp
    gw = GraphWindow(ctx)
    x = cp.asarray(x0.reshape(-1))
    v = cp.asarray(v0.reshape(-1))
    flags, stickies = [], []
    step = 0
    while step < nsteps:
        k = min(K, nsteps - step)
        xh = cp.asnumpy(x).reshape(n, r, 3)
        f, st = gw.run(x, v, _pairs(xh, ctx, L), step, k)
        flags.append(f)
        stickies.append(st)
        step += k
    return {"x": cp.asnumpy(x).copy(), "v": cp.asnumpy(v).copy(),
            "flags": flags, "stickies": stickies}


class TestGraphWindow:

    @pytest.mark.parametrize("K", [1, 5, 25, 50])
    def test_graph_bitwise_vs_serial(self, gctx, K):
        ctx, x0, v0 = gctx["ctx"], gctx["x0"], gctx["v0"]
        n, r, L = gctx["n"], gctx["r"], gctx["L"]
        nsteps = 30
        ser = _run_serial(ctx, x0, v0, K, nsteps, n, r, L)
        gr = _run_graph(ctx, x0, v0, K, nsteps, n, r, L)
        # int64 views: NaN-bitwise discipline (see E0l note 2026-09-10)
        assert np.array_equal(ser["x"].view(np.int64),
                              gr["x"].view(np.int64))
        assert np.array_equal(ser["v"].view(np.int64),
                              gr["v"].view(np.int64))
        # C1 flag (rule a) semantics identical on the host boundary
        assert ser["flags"] == gr["flags"]
        # Q24.40 overflow: clean physics must be exactly 0
        assert all(s == 0 for s in gr["stickies"])

    def test_graph_run_to_run_deterministic(self, gctx):
        # M15 sanity: two identical graph arms are bitwise equal
        ctx, x0, v0 = gctx["ctx"], gctx["x0"], gctx["v0"]
        n, r, L = gctx["n"], gctx["r"], gctx["L"]
        a = _run_graph(ctx, x0, v0, 25, 25, n, r, L)
        b = _run_graph(ctx, x0, v0, 25, 25, n, r, L)
        assert np.array_equal(a["x"].view(np.int64),
                              b["x"].view(np.int64))
        assert np.array_equal(a["v"].view(np.int64),
                              b["v"].view(np.int64))
