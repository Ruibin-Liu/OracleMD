# domain: shake_settle
# basis: spec.md "shake_dof(n_atoms, n_constraints) -> int" — 非线性分子:自由度 = 3N − 6 − n_constraints。适用条件:N ≥ 2,非线性构型。
import kernels
import math

def test_shake_dof_trimer_no_constraints() -> None:
    """N=3, c=0 → 3*3-6-0 = 3 (water-like non-linear trimer)."""
    assert kernels.shake_dof(3, 0) == 3

def test_shake_dof_trimer_fully_constrained() -> None:
    """N=3, c=3 → 3*3-6-3 = 0 (fully rigid trimer)."""
    assert kernels.shake_dof(3, 3) == 0

def test_shake_dof_dimer_no_constraints() -> None:
    """N=2, c=0 → 3*2-6-0 = 0 (boundary of applicability)."""
    assert kernels.shake_dof(2, 0) == 0

def test_shake_dof_pentamer_no_constraints() -> None:
    """N=5, c=0 → 3*5-6-0 = 9."""
    assert kernels.shake_dof(5, 0) == 9

def test_shake_dof_pentamer_partial_constraints() -> None:
    """N=5, c=3 → 3*5-6-3 = 6."""
    assert kernels.shake_dof(5, 3) == 6

def test_shake_dof_100_atoms_no_constraints() -> None:
    """N=100, c=0 → 3*100-6-0 = 294."""
    assert kernels.shake_dof(100, 0) == 294

def test_shake_dof_100_atoms_100_constraints() -> None:
    """N=100, c=100 → 3*100-6-100 = 194."""
    assert kernels.shake_dof(100, 100) == 194

def test_shake_dof_zero_constraints_always_3n_minus_6() -> None:
    """For any N≥2 with c=0: DOF = 3N-6 (non-linear)."""
    for n in [2, 3, 4, 10, 50, 200]:
        assert kernels.shake_dof(n, 0) == 3 * n - 6
