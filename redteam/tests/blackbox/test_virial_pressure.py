# domain: virial_pressure
# basis: spec.md "virial_pressure(volume, kinetic, virial) -> float" — P = (2/3)·(K − W)/V。W 为位力(含键合与非键合贡献之和),V > 0, K ≥ 0。
import kernels
import math

def test_virial_pressure_ideal_gas() -> None:
    """Ideal gas: W=0, P = (2/3)·K/V. K=3, V=1 → P=2."""
    assert kernels.virial_pressure(1.0, 3.0, 0.0) == (2.0 / 3.0) * (3.0 - 0.0) / 1.0

def test_virial_pressure_zero_kinetic_zero_virial() -> None:
    """K=0, W=0 → P=0."""
    assert kernels.virial_pressure(1.0, 0.0, 0.0) == 0.0

def test_virial_pressure_kinetic_equals_virial() -> None:
    """K=W → P=0 regardless of V. K=W=1.5, V=1.0."""
    assert kernels.virial_pressure(1.0, 1.5, 1.5) == 0.0

def test_virial_pressure_general_case() -> None:
    """K=6, W=0, V=3 → P = (2/3)*6/3 = 4/3."""
    expected = (2.0 / 3.0) * (6.0 - 0.0) / 3.0
    assert kernels.virial_pressure(3.0, 6.0, 0.0) == expected

def test_virial_pressure_general_with_virial() -> None:
    """K=4.5, W=1.5, V=2 → P = (2/3)*(4.5-1.5)/2 = 1.0."""
    expected = (2.0 / 3.0) * (4.5 - 1.5) / 2.0
    assert kernels.virial_pressure(2.0, 4.5, 1.5) == expected

def test_virial_pressure_large_values() -> None:
    """K=300, W=100, V=100 → P = (2/3)*200/100 = 4/3."""
    expected = (2.0 / 3.0) * (300.0 - 100.0) / 100.0
    assert kernels.virial_pressure(100.0, 300.0, 100.0) == expected

def test_virial_pressure_virial_exceeds_kinetic() -> None:
    """W > K: K=10, W=20, V=5 → P = (2/3)*(10-20)/5 = -4/3 (negative pressure, physically valid for tension)."""
    expected = (2.0 / 3.0) * (10.0 - 20.0) / 5.0
    assert kernels.virial_pressure(5.0, 10.0, 20.0) == expected

def test_virial_pressure_fraction_2_over_3_not_3_over_2() -> None:
    """Directly verify the prefactor is 2/3 not 3/2. K=9, W=0, V=3.
    With 2/3: (2/3)*9/3 = 2.0
    With 3/2 (wrong): (3/2)*9/3 = 4.5"""
    result = kernels.virial_pressure(3.0, 9.0, 0.0)
    assert result == 2.0
    assert result != 4.5
