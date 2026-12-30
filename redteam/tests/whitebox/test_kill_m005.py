"""演示用「模拟白盒红队」击杀测试。

真实工作流中由 harness 从白盒 delegate 报告落盘(白盒见过实现与存活变异体,
迭代喂的是击杀结果这一事实)。此文件演示:针对存活种子 m005(L 指数变异)
写出 spec 精确断言,把它杀死。
"""
import math

import kernels

# 独立推导自 spec「单位约定(全局)」(r2 决策①): 净电荷条目钉死 q[e]/L[Å]/α[Å⁻¹]/ΔE[kcal/mol]
# k = 1/(4πε₀) 换算到 [kcal·mol⁻¹·Å·e⁻²] = k_e[J·m·C⁻²]·e²·1e10[Å/m]·N_A[mol⁻¹]÷4184[J/kcal]
_EPS0 = 8.8541878128e-12  # F/m, CODATA
_E = 1.602176634e-19      # C, SI 精确定义值
_NA = 6.02214076e23       # mol⁻¹, SI 精确定义值
K_COULOMB = (1.0 / (4.0 * math.pi * _EPS0)) * _E * _E * 1e10 * _NA / 4184.0  # kcal·mol⁻¹·Å·e⁻²


# kill: m004 (net_charge L-exponent mutant) — 弱基线测试放过的那个
def test_net_charge_exact_value():
    got = kernels.net_charge_finite_size_correction(2.0, 2.0, 0.25)
    want = -K_COULOMB * 4.0 * 0.25 / 4.0
    assert abs(got - want) / abs(want) < 1e-9
