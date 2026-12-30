# Round 2 决策(user,2026-08-26)

| 域 | gap | 决策 | 执行 |
|---|---|---|---|
| net_charge | gap-001 | ① 补 oracle | `lib/spec.md` 增「单位约定(全局)」节 + net_charge 条目钉死单位制(e, Å, Å⁻¹, kcal/mol)与量纲一致性 oracle;`lib/minefield/004` 的 oracle/enforcement 同步 |
| conditional_approximations | gap-002 | ② 硬编码检查 | `lib/minefield/005` 的 `## enforcement` 增四类前置条件(倒空间网格、截断/switch 域、TI 端点可积性、BAR/MBAR 重叠度),违反必须报错不许静默给数 |

- 决策①依据(user):项目约定所有运算「数值 + 单位一起」(带单位运算);方程两端单位一致本身即可判定 oracle。
- 决策②同时覆盖 r1 遗留的 gap-001(同域 conditional_approximations,见 rounds/1/table.md 未决行)。
- 后续(蓝队任务,不在本轮红队范围):DEMO 桩 `K_COULOMB` 是 SI 裸数,与新增带单位 oracle 不一致;接入真实代码/下次蓝队提交必须改为带单位定义,否则按新 spec 写的黑盒测试将在干净实现上失败 → 按 BRIEF 属发现的 bug,保持断言,经 E5 反馈流程记录。
- 本轮独立发现率 1.0(> 0.7):已提醒换黑盒红队模型(config.routes.blackbox),未自行硬测凑数。
