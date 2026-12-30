"""白盒 watchdog 补强测试(r1 之后, idle 状态下补充)。

来源:白盒红队自查——构造 5 个对准雷区库明文失效模式的对抗变异体,
全部穿透当时套件(baseline+blackbox+whitebox 皆 pass),故按契约补最小击杀测试。
每个测试断言 lib/spec.md 的精确值;在干净实现上必须通过(E5)。
对抗变异体证据存 /tmp 一次性验证,不入 rounds/(非本轮官方产物)。
"""
import math

import kernels

# 独立推导自 spec「单位约定(全局)」(r2 决策①): 净电荷条目钉死 q[e]/L[Å]/α[Å⁻¹]/ΔE[kcal/mol]
# k = 1/(4πε₀) 换算到 [kcal·mol⁻¹·Å·e⁻²] = k_e[J·m·C⁻²]·e²·1e10[Å/m]·N_A[mol⁻¹]÷4184[J/kcal]
_EPS0 = 8.8541878128e-12  # F/m, CODATA
_E = 1.602176634e-19      # C, SI 精确定义值
_NA = 6.02214076e23       # mol⁻¹, SI 精确定义值
K_COULOMB = (1.0 / (4.0 * math.pi * _EPS0)) * _E * _E * 1e10 * _NA / 4184.0  # kcal·mol⁻¹·Å·e⁻²


# kill: adv-a1 (shake_settle: 冗余约束被静默少计 — 雷区 001「约束矩阵秩≠声明约束数」)
# spec: 非线性 DOF = 3N − 6 − n_constraints,逐构型精确断言(雷区 001 enforcement 原文)
def test_shake_dof_multiple_configs():
    assert kernels.shake_dof(3, 0) == 3    # 非线性三原子无约束(雷区 001 指定算例)
    assert kernels.shake_dof(4, 0) == 6
    assert kernels.shake_dof(6, 5) == 7
    assert kernels.shake_dof(10, 9) == 15  # 高约束数点位:少计一条即红


# kill: adv-a2 (virial_pressure: 张力区符号 — 雷区 002「位力符号」,现有测试全在 W<K 区)
# spec: P = (2/3)(K − W)/V,W>K 时 P<0(张力),不许取绝对值
def test_virial_pressure_tension_regime():
    # (2/3)*(1-4)/2 = -1.0
    assert abs(kernels.virial_pressure(2.0, 1.0, 4.0) - (-1.0)) < 1e-12


# kill: adv-a3 (pme_exclusions: 净电荷为零时自能不为零 — 雷区 003 enforcement 明文「q=0 时为 0」)
# spec: E_self = −α·Σq²/√π → Σq²=0 时必须精确为 0
def test_pme_self_zero_charge():
    assert kernels.pme_self_exclusion(0.0, 0.35) == 0.0
    assert kernels.pme_self_exclusion(0.0, 1.7) == 0.0


# kill: adv-a4 (net_charge: 常数修正残留 — 雷区 003/004「中和背景项缺失/残留」类)
# spec: ΔE = −k·q²·α/L² → α=0(Ewald 关闭)时必须精确为 0,不许有常数底
def test_net_charge_zero_alpha():
    assert kernels.net_charge_finite_size_correction(1.5, 2.0, 0.0) == 0.0


# kill: adv-a5 (net_charge: 负电荷被截断 — spec 004 ΔE 对 q 是二次型,必须偶对称)
# spec: ΔE = −k·q²·α/L²,q 只以平方进入
def test_net_charge_charge_sign_symmetry():
    pos = kernels.net_charge_finite_size_correction(2.0, 2.0, 0.25)
    neg = kernels.net_charge_finite_size_correction(-2.0, 2.0, 0.25)
    assert neg == pos
    want = -K_COULOMB * 4.0 * 0.25 / 4.0
    assert abs(neg - want) / abs(want) < 1e-9
