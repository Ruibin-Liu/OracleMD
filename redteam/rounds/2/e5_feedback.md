# Round 2 黑盒 E5 无效测试反馈(进入下一轮黑盒任务书)

- tests/test_pme_self_exclusion.py::test_pme_self_exclusion_linear_in_net_q2
  因「浮点精确相等(==)判定线性缩放」无法通过干净实现:断言语义符合 spec,
  但 spec 未提供比特级 oracle;线性缩放类断言应使用容差比较(如 math.isclose)。
- tests/test_net_charge_finite_size_correction.py::test_net_charge_quadratic_in_q
  因「corr(1.0) == corr(2.0)」断言与 spec ΔE ∝ q² 矛盾(spec 预言 q 与 −q 相等、
  2q 为 4 倍),无法通过干净实现;变量命名与注释表明意图是比较 ±q,代码写错比较对象。

两个文件原始内容保留于 rounds/2/blackbox/tests/(未改动),仅不计入测试套件。
