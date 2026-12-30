# domain: pme_exclusions
# basis: spec.md "pme_self_exclusion(net_q2, alpha) -> float" — 自能修正 = −α·Σq²/√π(net_q2 = Σq²)。恒为负;随 α 线性。
import kernels
import math

def test_pme_self_exclusion_basic() -> None:
    """alpha=1.0, net_q2=1.0 → -1.0/√π."""
    expected = -1.0 / math.sqrt(math.pi)
    assert kernels.pme_self_exclusion(1.0, 1.0) == expected

def test_pme_self_exclusion_zero_charge() -> None:
    """net_q2=0 → 0 regardless of alpha."""
    assert kernels.pme_self_exclusion(0.0, 1.0) == 0.0
    assert kernels.pme_self_exclusion(0.0, 100.0) == 0.0

def test_pme_self_exclusion_zero_alpha() -> None:
    """alpha=0 → 0 regardless of net_q2."""
    assert kernels.pme_self_exclusion(1.0, 0.0) == 0.0
    assert kernels.pme_self_exclusion(10.0, 0.0) == 0.0

def test_pme_self_exclusion_always_negative() -> None:
    """For alpha > 0 and net_q2 > 0, result must be strictly negative."""
    for a in [0.1, 0.5, 1.0, 2.0, 10.0]:
        for q2 in [0.1, 1.0, 4.0, 10.0]:
            assert kernels.pme_self_exclusion(q2, a) < 0.0

def test_pme_self_exclusion_linear_in_alpha() -> None:
    """Result scales linearly with alpha: E(alpha) = alpha * E(1)."""
    q2 = 2.5
    e_at_1 = kernels.pme_self_exclusion(q2, 1.0)
    for a in [0.5, 2.0, 3.7]:
        assert kernels.pme_self_exclusion(q2, a) == a * e_at_1

def test_pme_self_exclusion_linear_in_net_q2() -> None:
    """Result scales linearly with net_q2: E(q2) = q2 * E(1)/1."""
    a = 1.5
    e_at_q2_1 = kernels.pme_self_exclusion(1.0, a)
    for q2 in [0.5, 2.0, 5.0, 8.0]:
        assert kernels.pme_self_exclusion(q2, a) == q2 * e_at_q2_1

def test_pme_self_exclusion_specific_value_alpha_2() -> None:
    """alpha=2.0, net_q2=1.0 → -2.0/√π."""
    expected = -2.0 / math.sqrt(math.pi)
    assert kernels.pme_self_exclusion(1.0, 2.0) == expected

def test_pme_self_exclusion_specific_value_q2_4() -> None:
    """alpha=1.0, net_q2=4.0 → -4.0/√π."""
    expected = -4.0 / math.sqrt(math.pi)
    assert kernels.pme_self_exclusion(4.0, 1.0) == expected

def test_pme_self_exclusion_symmetry() -> None:
    """E(alpha, q2) = E(q2, alpha) — both are multiplicative factors."""
    assert kernels.pme_self_exclusion(2.0, 3.0) == kernels.pme_self_exclusion(3.0, 2.0)
