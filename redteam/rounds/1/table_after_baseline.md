# Round 1 每周表 · 2026-08-25

- 种子捕获率: **0.8** (4/5)
- 白盒击杀集 W = ∅;黑盒击杀集 B = ∅
- 独立发现率 |W∩B|/|W∪B| = **None**

| 物理域 | 状态 | 空白标记 | 动作 |
|---|---|---|---|
| shake_settle | ✅ 1/1 种子 | — | 自动流转 |
| virial_pressure | ✅ 1/1 种子 | — | 自动流转 |
| pme_exclusions | ✅ 1/1 种子 | — | 自动流转 |
| net_charge | ⚠️ 存活: ['m004'] | — | 白盒任务(alive.md) |
| conditional_approximations | ✅ 无种子(未接线) | — | 自动流转 |

> 你只处理「未覆盖无oracle」「双红队皆盲」两行;其余自动流转。决策写 decisions.md。