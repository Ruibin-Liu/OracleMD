"""Device union neighbor-list builder gates (M2 production item).

Gates (design: gpu/nblist.py module docstring):
  - set-equality vs the brute_pairs_vec + ctx.lists host oracle
    (spec 5.2 union semantics, PBC min-image, molecule exclusion),
    across (n, R) and replica-divergence scales -- including strongly
    diverged replicas where the union strictly exceeds every single
    replica's list
  - determinism: same input -> identical arrays (stable sort +
    deterministic kernels, M15 discipline)
  - forces bitwise: md_window(pairs=None) == md_window(pairs=brute)
    over multi-window runs (the production integration gate; pillar
    5: list content carries no semantics -- both lists are exact
    unions so the sets are equal anyway)
  - graph path: GraphWindow(pairs=None) == serial md_window(pairs=None)
    bitwise (the persistent graphs read the device-built list from
    the fixed workspace buffer, exercising the capacity-growth
    recapture path on the first window)
  - small-n partial-warp edge (n=6)
"""
import numpy as np
import pytest

from opus.dynamics import KB_KJ
from gpu.step import StepCtx, md_window, brute_pairs_vec
from gpu.graph_window import GraphWindow
from tests.test_m2_forall_k import water_cluster


def _ctx(n, L, seed=5, ng=32):
    nw = n // 3
    q = np.tile(np.array([-0.734, 0.367, 0.367]), nw)
    sig = np.tile(np.array([0.3186, 0.0087, 0.0087]), nw)
    eps = np.tile(np.array([0.6502, 0.0, 0.0]), nw)
    m = np.tile(np.array([15.999, 1.008, 1.008]), nw)
    return StepCtx(q=q, sig=sig, eps=eps, mass=m,
                   box=np.diag([L, L, L]), ng=ng, tc=8, alpha=3.5,
                   rc=0.9, skin=0.35, dt=2.0e-3, gamma=1.0,
                   kT=KB_KJ * 300.0, seed=seed,
                   r_oh=0.09572, r_hh=0.15139)


def _host_rows(xh, ctx, L):
    pairs = [(i, j) for (i, j) in brute_pairs_vec(
        xh, np.diag([L, L, L]), ctx.rc + ctx.skin)
        if i // 3 != j // 3]
    nlist, ncnt = ctx.lists(xh, pairs)
    return [set(nlist[a, :ncnt[a]].tolist())
            for a in range(xh.shape[0])]


@pytest.mark.parametrize(
    "nw,r,scale",
    [(2, 1, 0.0), (8, 1, 0.0), (8, 4, 0.02), (24, 3, 0.2),
     (16, 8, 0.5), (6, 2, 0.05)])
def test_set_equality_vs_brute(nw, r, scale):
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    from gpu import nblist
    L = 2.6
    x0 = water_cluster(nw, r, seed=31, box_len=L)
    rng = np.random.default_rng(7)
    x = (x0 + rng.normal(0, scale, x0.shape)) % L
    ctx = _ctx(nw * 3, L)
    host = _host_rows(x, ctx, L)
    nlist, ncnt = nblist.build_union_list(
        cp.asarray(x), ctx.box, ctx.rc + ctx.skin)
    nlh = cp.asnumpy(nlist)
    nch = cp.asnumpy(ncnt)
    dev = [set(nlh[a, :nch[a]].tolist()) for a in range(nlh.shape[0])]
    assert len(host) == len(dev)
    for a in range(len(host)):
        assert host[a] == dev[a], f"row {a}: host {len(host[a])} vs " \
            f"device {len(dev[a])}; extra={host[a] ^ dev[a]}"


def test_union_strictly_exceeds_any_single_replica():
    """Two unrelated configurations as the two replicas: the union
    must contain pairs in-range only for one of them (the exact
    union property, not just a single-replica list)."""
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    from gpu import nblist
    L = 2.6
    x0 = water_cluster(16, 1, seed=41, box_len=L)
    x1 = water_cluster(16, 1, seed=42, box_len=L)
    x = np.stack([x0[:, 0, :], x1[:, 0, :]], axis=1)
    ctx = _ctx(x.shape[0], L)
    nlist, ncnt = nblist.build_union_list(
        cp.asarray(x), ctx.box, ctx.rc + ctx.skin)
    nlh = cp.asnumpy(nlist)
    nch = cp.asnumpy(ncnt)
    n = x.shape[0]
    union = [set(nlh[a, :nch[a]].tolist()) for a in range(n)]
    for rep in (0, 1):
        single = _host_rows(x[:, rep:rep + 1, :], ctx, L)
        for a in range(n):
            assert union[a] >= single[a]
    # the strict-growth property: the union exceeds replica 0's own
    # list for at least one atom (unrelated configurations)
    grew = any(union[a] - _host_rows(
        x[:, 0:1, :], ctx, L)[a] for a in range(n))
    assert grew, "unrelated replicas must grow the union somewhere"


def test_determinism():
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    from gpu import nblist
    L = 2.6
    x = water_cluster(12, 3, seed=51, box_len=L)
    rng = np.random.default_rng(9)
    x = (x + rng.normal(0, 0.1, x.shape)) % L
    ctx = _ctx(x.shape[0], L)
    xd = cp.asarray(x)
    nl1, nc1 = nblist.build_union_list(xd, ctx.box, ctx.rc + ctx.skin)
    nl2, nc2 = nblist.build_union_list(xd, ctx.box, ctx.rc + ctx.skin)
    assert nl1.shape == nl2.shape
    assert cp.array_equal(nc1, nc2)
    h1, h2, hc = cp.asnumpy(nl1), cp.asnumpy(nl2), cp.asnumpy(nc1)
    for a in range(x.shape[0]):
        # compare the used prefix only: the tail past ncnt[a] is
        # uninitialized scratch (never read by the force kernel)
        assert np.array_equal(h1[a, :hc[a]], h2[a, :hc[a]])


def test_forces_bitwise_windows():
    """Production integration gate: md_window with the device-built
    list == md_window with the host brute oracle, bitwise, over
    multiple windows (per-window rebuild in both arms)."""
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    nw, r, L = 64, 2, 2.6
    x0 = water_cluster(nw, r, seed=17, box_len=L, jitter=0.01,
                       min_sep=0.42)
    rng = np.random.default_rng(18)
    v0 = rng.normal(0, 0.15, x0.shape)
    ctx = _ctx(nw * 3, L, seed=77)
    n = nw * 3

    def run(device_list):
        x = cp.asarray(x0.reshape(-1))
        v = cp.asarray(v0.reshape(-1))
        flags = []
        step = 0
        while step < 24:
            k = min(12, 24 - step)
            if device_list:
                f = md_window(ctx, x, v, None, step, k)
            else:
                xh = cp.asnumpy(x).reshape(n, r, 3)
                pairs = [(i, j) for (i, j) in brute_pairs_vec(
                    xh, np.diag([L, L, L]), ctx.rc + ctx.skin)
                    if i // 3 != j // 3]
                f = md_window(ctx, x, v, pairs, step, k)
            flags.append(f)
            step += k
        return cp.asnumpy(x).copy(), cp.asnumpy(v).copy(), flags

    xd, vd, fd = run(device_list=True)
    xh_, vh_, fh = run(device_list=False)
    assert np.array_equal(xd, xh_)
    assert np.array_equal(vd, vh_)
    assert fd == fh


def test_graph_device_path_bitwise():
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    nw, r, L = 64, 2, 2.6
    x0 = water_cluster(nw, r, seed=17, box_len=L, jitter=0.01,
                       min_sep=0.42)
    rng = np.random.default_rng(18)
    v0 = rng.normal(0, 0.15, x0.shape)
    ctx = _ctx(nw * 3, L, seed=77)

    x1 = cp.asarray(x0.reshape(-1))
    v1 = cp.asarray(v0.reshape(-1))
    f1 = md_window(ctx, x1, v1, None, 0, 12)

    gw = GraphWindow(ctx)
    x2 = cp.asarray(x0.reshape(-1))
    v2 = cp.asarray(v0.reshape(-1))
    f2, st2 = gw.run(x2, v2, None, 0, 12)
    assert st2 == 0

    assert np.array_equal(cp.asnumpy(x1), cp.asnumpy(x2))
    assert np.array_equal(cp.asnumpy(v1), cp.asnumpy(v2))
    assert f1 == f2
