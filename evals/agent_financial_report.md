# 财务 Agent 评估（W6）

> 生成于 2026-12-07T09:46:31；模型 `deepseek-chat`；数据 `financial_av_v1.csv`。
> 本评估**不证明 Agent 增加了分析**：比率由 `extra_metrics` 恒算，Agent 只决定检验是否执行。

## 1. 逐用例

| 用例 | 问题 | 步数 | 工具 | 下限 | 检验行（agent/pipeline） | 需求覆盖 | 比率一致 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f_ratios | 这六家公司的盈利能力和现金质量如何？ | 2 | compute_metrics、run_stat_tests | compute_metrics | 210 / 150 | 1.00 | 是 |
| f_significance | 营业收入的趋势是否显著？序列平稳吗？ | 2 | compute_metrics、run_stat_tests | compute_metrics、run_stat_tests | 210 / 150 | 1.00 | 是 |
| f_redflag | 应收账款和经营现金流有没有需要警惕的信号？ | 2 | compute_metrics、run_stat_tests | compute_metrics | 210 / 150 | 1.00 | 是 |
| f_open | 这批报表有什么值得注意的地方？ | 2 | compute_metrics、run_stat_tests | compute_metrics | 210 / 150 | 1.00 | 是 |

## 2. 汇总

| 指标 | 值 |
| --- | --- |
| 成功率 | 1.0 |
| 需求覆盖 | 1.0 |
| 下限达标 | 1.0 |
| 比率与 pipeline 一致 | 1.0 |
| 要求检验的用例确实跑了检验 | 1.0 |
| 越界执行 | 0 |
| 步数 | [2, 2, 2, 2] |

## 3. 读数注意

1. **纯比率问题仍会跑检验**：`f_ratios` 跑了 210 行；`f_redflag` 跑了 210 行；`f_open` 跑了 210 行。模型把「计划中的检验尚未执行」当作缺口，用下限额外的 1 步补上；所以不能声称「按需跳过检验」。
2. **agent 的检验行数比 pipeline 多**（210 vs 150）：`run_stat_tests` 按工具语义把分析开关全开，额外汇出 randomness / chi2_uniform 两族；这是 `_plan_for_tool` 的既有行为，不是本场景新增分析。比率不受影响。
3. 比率与 pipeline 逐项一致（容差 1e-9）——场景指标不依赖工具选择，这是设计使然，不是 Agent 的功劳。
4. Agent 的代价是 2 次模型调用；收益目前只是「API 上三个场景都支持 Agent」，不是分析能力提升。

## 4. 判定

| 检查 | 结果 |
| --- | --- |
| 成功率=1.0 | 通过 |
| 需求覆盖=1.0 | 通过 |
| 下限达标=1.0 | 通过 |
| 比率与 pipeline 一致 | 通过 |
| 要求检验的用例确实跑了检验 | 通过 |
| 无越界执行 | 通过 |

总体：**通过**。
