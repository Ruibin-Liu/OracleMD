"""M3 production slice gates: alchemical bonds + HREX on the GPU engine.

Mirrors tests/test_m3_hrex.py (the reference/oracle side) on the
production path (gpu/step.md_window + gpu/graph_window + gpu/hrex):

  - bond_forces_q vs the closed-form numpy reference (Q24.40
    quantization is ~2^-41 absolute; A1-style tolerance)
  - graph vs serial bitwise for K in {1, 5, 25} INCLUDING a mid-run
    lam content swap (the HREX boundary): the swap must not disturb
    the captured graphs (pointer-stability contract, spec 8.1/4.4)
  - A7a: mean swap acceptance vs analytic (k_i/k_j)^{3/2}
  - A7b: exchange on/off per-state energy marginals agree (KS)
  - end-to-end: HREX + u_kn columns + pymbar MBAR vs analytic
    dF = -(3/2) kT ln(k0/k1)   (the production-form gate the
    reference side only proved via independent sampling)
  - slot discipline: a swap moves the lam contents, never x/v
  - cross-network never swaps (2-network topology)

Fixture (same as the reference): 2 atoms, one alchemical bond
k(lambda) = k0 + lambda*(k1-k0), r0 = 0 -> isotropic 3D harmonic
oscillator.  The engine runs the FULL chain (PME with zero charges ->
zero recip/direct contribution; machinery uniformity is the point) at
dt = 2 fs, gamma = 10/ps, T = 300 K like the reference.
"""
import numpy as np
import pytest

from opus.dynamics import KB_KJ
from gpu.step import StepCtx, md_window
from gpu.graph_window import GraphWindow
from gpu.hrex import HrexRunner, harmonic_energy_fn

T = 300.0
KT = KB_KJ * T
BETA = 1.0 / KT
K0, K1 = 2000.0, 8000.0
L = 6.0


def _ho_ctx(R, seed=5, ng=8):
    import cupy as cp
    ctx = StepCtx(
        q=np.zeros(2), sig=np.array([0.3, 0.3]),
        eps=np.zeros(2), mass=np.array([100.0, 100.0]),
        box=np.diag([L, L, L]), ng=ng, tc=8, alpha=3.5,
        rc=0.9, skin=0.35, dt=2.0e-3, gamma=10.0, kT=KT, seed=seed,
        r_oh=None, r_hh=None,
        bonds={"bij": np.array([[0, 1]]), "r0": np.array([0.0]),
               "k0": np.array([K0]), "dk": np.array([K1 - K0])})
    ctx.attach_lam(cp.zeros(R))
    return ctx


def _start(R, seed=7):
    rng = np.random.default_rng(seed)
    x0 = np.zeros((2, R, 3))
    x0[1, :, 0] = 0.06
    x0 += rng.normal(0, 0.01, x0.shape)
    v0 = rng.normal(0, 0.3, x0.shape)
    return x0, v0


def _U_ho(x, k):
    import cupy as cp
    xh = cp.asnumpy(x).reshape(2, -1, 3)
    r = np.sqrt(((xh[1] - xh[0]) ** 2).sum(-1))
    return 0.5 * k * r ** 2


def test_bond_forces_vs_closed_form():
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    from gpu import bonded
    R = 5
    rng = np.random.default_rng(3)
    x = rng.uniform(0.04, 0.2, (2, R, 3)) + 2.5
    lam = np.array([0.0, 0.3, 0.7, 1.0, 0.5])
    ctx = _ho_ctx(R)
    ctx.update_lam(lam)
    d = ctx.dev_consts()
    fq = cp.zeros((2, R, 3), dtype=cp.int64)
    st = bonded.bond_forces_q(
        cp.asarray(x), d["amap"], d["r0"], d["k0"], d["dk"],
        ctx.lam_dev, box=ctx.box, fq_out=fq)
    assert st == 0
    f = cp.asnumpy(fq) * (2.0 ** -40)
    # closed form: F_i = +k (r-r0)/r * d,  F_j = -F_i
    dd = x[1] - x[0]
    r = np.sqrt((dd * dd).sum(-1))
    k = K0 + lam * (K1 - K0)
    ko = (k * (r - 0.0) / r)[:, None]
    f_ref = np.empty_like(x)
    f_ref[0] = ko * dd
    f_ref[1] = -ko * dd
    err = np.abs(f - f_ref).max()
    assert err < 1e-9, f"bond force err {err}"


@pytest.mark.parametrize("K", [1, 5, 25])
def test_graph_vs_serial_lambda_bitwise(K):
    """The M2-style gate extended: bonds + per-slot lam, INCLUDING a
    mid-run lam content swap between windows (HREX boundary) -- the
    captured graphs must not be disturbed (pointer stability)."""
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    R = 4
    lams = np.linspace(0, 1, R)
    rolled = np.roll(lams, 1)

    def arm(graph):
        ctx = _ho_ctx(R)
        ctx.update_lam(lams)
        x0, v0 = _start(R)
        if graph:
            gw = GraphWindow(ctx)

            def run(s0, k):
                f, st = gw.run(x, v, None, s0, k)
                assert st == 0
                return f
        else:
            def run(s0, k):
                return md_window(ctx, x, v, None, s0, k)
        x = cp.asarray(x0.reshape(-1))
        v = cp.asarray(v0.reshape(-1))
        step = 0
        for w in range(4):
            k = K
            run(step, k)
            step += k
            if w == 1:
                ctx.update_lam(rolled)   # HREX-style content swap
        return cp.asnumpy(x).copy(), cp.asnumpy(v).copy()

    xs, vs = arm(graph=False)
    xg, vg = arm(graph=True)
    assert np.array_equal(xs, xg)
    assert np.array_equal(vs, vg)


def test_a7a_harmonic_acceptance_analytic():
    """Mean swap acceptance from state-i (soft) samples vs the analytic
    (k_i/k_j)^{3/2} = 0.125 (isotropic 3D HO, one bond).

    Statistical power note (measured, 2026-12-31): the fixture's x
    relaxation is SLOW (underdamped bond, tau ~ 200 steps at
    gamma=10/ps) -- short runs leave the acceptance estimator
    sigma-level noisy (a 2400-step R=8 run measured 0.15 vs 0.125 at
    ~1.5 sigma; the OU noise and the split map itself were verified
    exact separately: free-particle <v^2> = 0.997 (kT/m), and a
    deterministic gamma=0 6-step trajectory matches the analytic split
    map to 4e-6 = the Q24.40 quantization).  Mirror the reference's
    12000-step run with R=4 independent state-i trajectories."""
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    R = 4
    ctx = _ho_ctx(R, seed=11)
    x0, v0 = _start(R, seed=11)
    x = cp.asarray(x0.reshape(-1))
    v = cp.asarray(v0.reshape(-1))
    gw = GraphWindow(ctx)
    accs = []
    step = 0
    for w in range(2400):
        f, st = gw.run(x, v, None, step, 5)
        assert st == 0
        step += 5
        if w < 200:
            continue
        u_i = _U_ho(x, K0)          # (R,) per-slot energies
        u_j = _U_ho(x, K1)
        accs.extend(np.minimum(1.0, np.exp(-BETA * (u_j - u_i))))
    measured = float(np.mean(accs))
    analytic = (K0 / K1) ** 1.5
    assert abs(measured - analytic) < 0.02, \
        f"A7a: measured {measured:.4f} vs analytic {analytic:.4f}"


def _drive(n_states=4, n_windows=240, K=25, swap_every=20, seed=5,
           burnin_windows=60, swap=True, n_networks=1):
    ctx = _ho_ctx(n_states, seed=seed)
    lams = np.linspace(0, 1, n_states)
    ctx.update_lam(lams)
    x0, v0 = _start(n_states, seed=seed)
    import cupy as cp
    x = cp.asarray(x0.reshape(-1))
    v = cp.asarray(v0.reshape(-1))
    gw = GraphWindow(ctx)

    def runner(xx, vv, s0, k):
        f, st = gw.run(xx, vv, None, s0, k)
        assert st == 0
        return f

    hr = HrexRunner(ctx, lams, KT, runner, seed=seed,
                    energy_fn=harmonic_energy_fn(
                        ctx.bonds["bij"], ctx.bonds["r0"],
                        ctx.bonds["k0"], ctx.bonds["dk"]),
                    n_networks=n_networks)
    hr.run(x, v, 0, n_windows, K,
           swap_every_windows=swap_every if swap else 10 ** 9,
           sample_every_windows=1, burnin_windows=burnin_windows)
    return hr, x, v


def test_a7b_marginals_exchange_on_off():
    """HREX on vs off: per-state energy marginals must agree (KS) --
    exchange does not change the equilibrium distribution."""
    from scipy.stats import ks_2samp
    hr_on, _, _ = _drive(swap=True)
    hr_off, _, _ = _drive(swap=False)
    for k in range(4):
        a = hr_on.own_state_energy(k)
        b = hr_off.own_state_energy(k)
        assert len(a) > 50 and len(b) > 50
        res = ks_2samp(a, b)
        assert res.pvalue > 0.01, \
            f"state {k}: KS D={res.statistic:.3f} p={res.pvalue:.4g}"


def test_end_to_end_mbar_delta_g():
    """HREX + u_kn columns + pymbar MBAR vs analytic
    dF = -(3/2) kT ln(k0/k1)  (production form)."""
    pytest.importorskip("cupy")
    from pymbar import MBAR
    hr, _, _ = _drive(n_states=4, n_windows=240, K=25, swap_every=20)
    assert hr.n_swaps > 3, "no mixing (accepted swaps too rare)"
    u_kn, N_k = hr.ukn_matrix()
    assert (N_k > 20).all(), f"sparse states: {N_k}"
    mbar = MBAR(u_kn / KT, N_k)
    out = mbar.compute_free_energy_differences()
    df = out["Delta_f"][0, -1]              # kT units
    analytic = -1.5 * np.log(K0 / K1)       # +2.079 kT
    assert abs(df - analytic) < 0.35, \
        f"MBAR dF {df:.3f} vs analytic {analytic:.3f} kT"


def test_slot_discipline_swap_moves_lam_not_coordinates():
    cupy = pytest.importorskip("cupy")
    import cupy as cp
    ctx = _ho_ctx(4, seed=5)
    lams = np.linspace(0, 1, 4)
    ctx.update_lam(lams)
    x0, v0 = _start(4)
    x = cp.asarray(x0.reshape(-1))
    v = cp.asarray(v0.reshape(-1))
    x_before = cp.asnumpy(x).copy()
    v_before = cp.asnumpy(v).copy()
    lam_before = cp.asnumpy(ctx.lam_dev).copy()
    ctx.update_lam(np.roll(lams, 2))
    assert np.array_equal(cp.asnumpy(x), x_before)
    assert np.array_equal(cp.asnumpy(v), v_before)
    assert not np.array_equal(cp.asnumpy(ctx.lam_dev), lam_before)


def test_cross_network_never_swaps():
    hr, _, _ = _drive(n_states=4, n_windows=60, K=25, swap_every=10,
                      n_networks=2)
    table = hr.table
    for (step, si, sj) in table.permutation_log:
        assert table.network_of_slot(si) == table.network_of_slot(sj)
