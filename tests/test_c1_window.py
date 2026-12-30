"""M13/M14: C1 window mechanism -- trigger, invalidation, effectiveness.

Spec 5.2 C1 layer 3 (machine gates):

* M13 -- construct initial conditions that NECESSARILY trip a mid-window
  rebuild (lever: depressed skin).  Assert (a) the C1 flag fires,
  (b) the production policy applies: window invalidated, rolled back to
  the window-start checkpoint (x, v only; F recomputed) and re-run with
  shortened K (halved, floor 1), and (c) the final trajectory is
  bitwise == the per-step-checking reference (K=1 windows, list rebuilt
  every step).  Rollback neutrality is pillar 5: within the (depressed)
  shell, beyond-rc contributions are exact zero, so list content does
  not enter the semantics; the pair force switches on at the same
  absolute step in both arms.

* M14 -- safety OFF (the flagged window is kept as-is): the stale
  window-start list misses the pair that entered rc mid-window; the
  trajectory must differ from the reference DETECTABLY (a safety check
  that never fires -- or that changes nothing -- is no safety check).

Toy system (mechanism-faithful, not physics-realistic): 6 atoms, A
(idx 1, group 0) and B (idx 4, group 1) start 0.65 nm apart -- just
outside the depressed shell rc+skin = 0.63 -- and approach at ~1.0
nm/ps; every atom carries a coherent +x drift (~2.2 nm/ps) so heavy
displacement crosses D_THRESH (0.14 nm) around step ~28 of the 50-step
window.  A and B are like charges: the missed (or caught) force is
repulsive, bounded, no Q24.40 overflow.  K=50 single window; reference
arm = 50 x K=1.
"""
import numpy as np
import pytest

from opus.dynamics import KB_KJ
from gpu.step import md_window, brute_pairs_vec


def _pairs(xh, ctx, L):
    return [(i, j) for (i, j) in brute_pairs_vec(
        xh, np.diag([L, L, L]), ctx.rc + ctx.skin)
        if i // 3 != j // 3]


@pytest.fixture(scope="module")
def c1ctx():
    cupy = pytest.importorskip("cupy")
    from gpu.step import StepCtx
    n, r, L = 6, 2, 2.6
    base = np.array([
        [0.20, 0.20, 0.20],   # 0 (group 0)
        [1.00, 1.10, 1.10],   # 1 = A
        [0.25, 0.25, 0.20],   # 2 (group 0)
        [2.00, 2.00, 2.00],   # 3 (group 1)
        [1.65, 1.10, 1.10],   # 4 = B   (d0(A,B) = 0.65 > rc+skin)
        [2.05, 2.00, 2.00]])  # 5 (group 1)
    x0 = np.zeros((n, r, 3))
    for rep in range(r):
        x0[:, rep, :] = base
    rng = np.random.default_rng(23)
    v0 = np.zeros((n, r, 3))
    v0[:, :, 0] += 2.2            # coherent drift -> C1 trigger
    v0[1, :, 0] += 0.5            # A approaches B (rel. ~1.0 nm/ps)
    v0[4, :, 0] -= 0.5
    v0 += rng.normal(0, 0.02, v0.shape)
    ctx = StepCtx(q=np.full(n, 0.3), sig=np.full(n, 0.3),
                  eps=np.full(n, 0.05), mass=np.full(n, 12.0),
                  box=np.diag([L, L, L]), ng=32, tc=8, alpha=3.5,
                  rc=0.6, skin=0.03, dt=2.0e-3, gamma=1.0,
                  kT=KB_KJ * 300.0, seed=99,
                  r_oh=None, r_hh=None)
    return dict(ctx=ctx, x0=x0, v0=v0, n=n, r=r, L=L, cupy=cupy)


def _window(ctx, x, v, step0, k, n, r, L):
    """One window under the spec 5.2 C1.2 policy: run k steps; on flag,
    roll back to the window-start checkpoint (x, v only; F recomputed
    after rollback) and re-run the window with K halved (floor 1 --
    which is exactly per-step checking).  Returns flag count."""
    import cupy as cp
    xh = cp.asnumpy(x).reshape(n, r, 3)
    pairs = _pairs(xh, ctx, L)
    if k == 1:
        return md_window(ctx, x, v, pairs, step0, 1)
    x_ck, v_ck = x.copy(), v.copy()
    flags = md_window(ctx, x, v, pairs, step0, k)
    if not flags:
        return 0
    # window invalidated: rollback + shortened re-run
    cp.copyto(x, x_ck)
    cp.copyto(v, v_ck)
    half = max(1, k // 2)
    for s0 in range(step0, step0 + k, half):
        kk = min(half, step0 + k - s0)
        flags += _window(ctx, x, v, s0, kk, n, r, L)
    return flags


def run_reference(ctx, x0, v0, nsteps, n, r, L):
    """Per-step-checking reference: K=1 windows throughout."""
    import cupy as cp
    x = cp.asarray(x0.reshape(-1))
    v = cp.asarray(v0.reshape(-1))
    flags = 0
    for step in range(nsteps):
        xh = cp.asnumpy(x).reshape(n, r, 3)
        flags += md_window(ctx, x, v, _pairs(xh, ctx, L), step, 1)
    return {"x": cp.asnumpy(x).copy(), "v": cp.asnumpy(v).copy(),
            "flags": flags}


def run_c1(ctx, x0, v0, K, nsteps, n, r, L, honor_flag=True):
    """K-step windows with the C1 policy; honor_flag=False = M14."""
    import cupy as cp
    x = cp.asarray(x0.reshape(-1))
    v = cp.asarray(v0.reshape(-1))
    flags = 0
    step = 0
    while step < nsteps:
        k = min(K, nsteps - step)
        if honor_flag:
            flags += _window(ctx, x, v, step, k, n, r, L)
        else:
            xh = cp.asnumpy(x).reshape(n, r, 3)
            flags += md_window(ctx, x, v, _pairs(xh, ctx, L), step, k)
        step += k
    return {"x": cp.asnumpy(x).copy(), "v": cp.asnumpy(v).copy(),
            "flags": flags}


class TestC1Window:

    def test_m13_flag_and_rollback_neutrality(self, c1ctx):
        """M13: depressed-skin initial conditions trip the flag mid-window;
        the rollback+shorten policy reproduces the per-step reference
        bitwise (pillar 5: shell-interior beyond-rc = exact zero)."""
        ctx, x0, v0 = c1ctx["ctx"], c1ctx["x0"], c1ctx["v0"]
        n, r, L = c1ctx["n"], c1ctx["r"], c1ctx["L"]
        nsteps, K = 50, 50
        ref = run_reference(ctx, x0, v0, nsteps, n, r, L)
        on = run_c1(ctx, x0, v0, K, nsteps, n, r, L, honor_flag=True)
        # (a) the flag DID fire (not a vacuous safety check)
        assert on["flags"] >= 1
        # (b)+(c) rollback + shortened re-run == per-step reference
        assert np.array_equal(on["x"].view(np.int64),
                              ref["x"].view(np.int64))
        assert np.array_equal(on["v"].view(np.int64),
                              ref["v"].view(np.int64))

    def test_m14_safety_off_diverges(self, c1ctx):
        """M14: ignoring the flag keeps the stale window-start list; the
        pair entering rc mid-window is missed -> detectable divergence
        from the per-step reference."""
        ctx, x0, v0 = c1ctx["ctx"], c1ctx["x0"], c1ctx["v0"]
        n, r, L = c1ctx["n"], c1ctx["r"], c1ctx["L"]
        nsteps, K = 50, 50
        ref = run_reference(ctx, x0, v0, nsteps, n, r, L)
        off = run_c1(ctx, x0, v0, K, nsteps, n, r, L, honor_flag=False)
        # the flag fired (same initial conditions as M13)
        assert off["flags"] >= 1
        # and the trajectory is detectably wrong, not just bitwise-off
        assert not np.array_equal(off["x"].view(np.int64),
                                  ref["x"].view(np.int64))
        dx = np.abs(off["x"] - ref["x"]).max()
        assert dx > 1e-4, f"stale-list miss not detectable (max dx={dx})"
