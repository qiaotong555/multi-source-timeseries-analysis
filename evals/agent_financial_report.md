# 财务 Agent 评估（W6）

> 生成于 2026-12-20T13:19:24；模型 `deepseek-chat`；数据 `financial_av_v1.csv`。
> 本评估**不证明 Agent 增加了分析**：比率由 `extra_metrics` 恒算，Agent 只决定检验是否执行。

## 1. 逐用例

| 用例 | 问题 | 步数 | 工具 | 下限 | 检验行（agent/pipeline） | 需求覆盖 | 比率一致 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f_ratios | 这六家公司的盈利能力和现金质量如何？ | 2 | compute_metrics、run_stat_tests | compute_metrics | 0 / 0 | 1.00 | 是 |
| f_significance | 营业收入的趋势是否显著？序列平稳吗？ | 2 | compute_metrics、run_stat_tests | compute_metrics、run_stat_tests | 150 / 150 | 1.00 | 是 |
| f_redflag | 应收账款和经营现金流有没有需要警惕的信号？ | 2 | compute_metrics、run_stat_tests | compute_metrics | 0 / 0 | 1.00 | 是 |
| f_open | 这批报表有什么值得注意的地方？ | 2 | compute_metrics、run_stat_tests | compute_metrics | 0 / 0 | 1.00 | 是 |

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

1. **纯比率问题不产出检验行**（P2 后，两种模式一致）：`f_ratios` 0 行；`f_redflag` 0 行；`f_open` 0 行。工具可能仍被调用，但按 `plan.analyses` 执行、返回 0 行。
2. **两种模式的检验行数一致**：财务 `run_stat_tests` 按 `plan.analyses` 执行（P2 起，与 pipeline 同语义），不再多出 randomness / chi2_uniform 两族。
3. 比率与 pipeline 逐项一致（容差 1e-9）——场景指标不依赖工具选择，这是设计使然，不是 Agent 的功劳。
4. 步数 [2, 2, 2, 2]；Agent 的收益是 API 口径三场景一致，不是分析能力提升。

## 4. 判定

| 检查 | 结果 |
| --- | --- |
| 成功率=1.0 | 通过 |
| 需求覆盖=1.0 | 通过 |
| 下限达标=1.0 | 通过 |
| 比率与 pipeline 一致 | 通过 |
| 要求检验的用例确实跑了检验 | 通过 |
| 检验行数与 pipeline 一致（同语义） | 通过 |
| 无越界执行 | 通过 |

总体：**通过**。
