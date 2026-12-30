# domain: net_charge
# basis: spec.md "net_charge_finite_size_correction(q_net, box_L, alpha) -> float" — 立方盒 + 锡箔边界约定:ΔE = −k·q²·α/L²,k = 1/(4πε₀)。适用条件:立方盒、锡箔(导体)边界、点电荷。
import kernels
import math

def test_net_charge_zero_charge() -> None:
    """q_net=0 → ΔE=0 regardless of box_L and alpha."""
    assert kernels.net_charge_finite_size_correction(0.0, 10.0, 0.3) == 0.0
    assert kernels.net_charge_finite_size_correction(0.0, 1.0, 1.0) == 0.0

def test_net_charge_always_negative_for_charged() -> None:
    """For q_net != 0, alpha > 0, box_L > 0: ΔE must be strictly negative
    (correction lowers energy of charged system under tin-foil boundary)."""
    for q in [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]:
        for L in [1.0, 5.0, 20.0, 50.0]:
            for a in [0.1, 0.3, 1.0]:
                assert kernels.net_charge_finite_size_correction(q, L, a) < 0.0

def test_net_charge_quadratic_in_q() -> None:
    """ΔE ∝ q²: doubling q_net quadruples |ΔE|. Sign of q_net irrelevant."""
    L, a = 10.0, 0.3
    e_q1 = kernels.net_charge_finite_size_correction(1.0, L, a)
    e_q2 = kernels.net_charge_finite_size_correction(2.0, L, a)
    assert e_q1 == e_q2  # q=1 and q=-1 give same ΔE (depends on q²)

    e_q1_pos = kernels.net_charge_finite_size_correction(1.0, L, a)
    e_q2_pos = kernels.net_charge_finite_size_correction(2.0, L, a)
    # |ΔE(2q)| = 4 * |ΔE(q)|, and both negative, so ΔE(2q) = 4*ΔE(q)
    assert e_q2_pos == 4.0 * e_q1_pos

def test_net_charge_inverse_square_box_L() -> None:
    """ΔE ∝ 1/L²: doubling L quarters |ΔE|."""
    q, a = 1.0, 0.3
    e_L10 = kernels.net_charge_finite_size_correction(q, 10.0, a)
    e_L20 = kernels.net_charge_finite_size_correction(q, 20.0, a)
    # |ΔE(20)| = |ΔE(10)| / 4, both negative: ΔE(20) = ΔE(10) / 4
    assert e_L20 == e_L10 / 4.0

def test_net_charge_linear_in_alpha() -> None:
    """ΔE ∝ α."""
    q, L = 1.0, 10.0
    e_a1 = kernels.net_charge_finite_size_correction(q, L, 1.0)
    for a in [0.2, 0.5, 2.0, 3.0]:
        e_a = kernels.net_charge_finite_size_correction(q, L, a)
        assert e_a == a * e_a1

def test_net_charge_product_decomposition() -> None:
    """ΔE = -k * alpha * q² / L². For fixed alpha and q, ΔE * L² = const."""
    q, a = 1.5, 0.4
    base = kernels.net_charge_finite_size_correction(q, 1.0, a)
    for L in [2.0, 5.0, 10.0, 25.0]:
        e = kernels.net_charge_finite_size_correction(q, L, a)
        # e * L² should equal base * 1² = base
        assert math.isclose(e * L * L, base, rel_tol=1e-12, abs_tol=1e-15)
