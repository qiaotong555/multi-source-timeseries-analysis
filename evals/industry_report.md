# 行业分组评估（#75，步骤 3′）

> 生成于 2026-12-20T22:03:56；数据 `fixtures/financial_edgar_v1.csv`（47 家 / 2984 行，14 家排除）；映射 `fixtures/financial_edgar_v1_meta.json`；门槛 min_group_size=20（且该比率有效值 ≥20）。

## 1. 行业分组结果

| SIC | 行业 | 公司数 | 达标 | 中位数个数 | 拒绝原因 / 未计算比率 |
| --- | --- | --- | --- | --- | --- |
| 3571 | Electronic Computers | 3 | 否 | 0 | n=3 < 20（组内公司数不足，不计算同行中位数） |
| 3674 | Semiconductors & Related Devices | 23 | 是 | 10 | — |
| 7372 | Services-Prepackaged Software | 21 | 是 | 9 | gross_margin: 有效值 15 家 < 20，6 家无值 |

## 2. 样本内同行中位数（落盘指标行）

| 指标 | 代码 | SIC | n | 中位数 |
| --- | --- | --- | --- | --- |
| 毛利率 | `fin.industry_median.gross_margin@3674` | 3674 | 23 | 0.539343 |
| 营业利润率 | `fin.industry_median.operating_margin@3674` | 3674 | 23 | 0.183180 |
| 净利率 | `fin.industry_median.net_margin@3674` | 3674 | 23 | 0.167686 |
| 净资产收益率 ROE | `fin.industry_median.roe@3674` | 3674 | 23 | 0.148084 |
| 总资产收益率 ROA | `fin.industry_median.roa@3674` | 3674 | 23 | 0.102045 |
| 总资产周转率 | `fin.industry_median.asset_turnover@3674` | 3674 | 23 | 0.586200 |
| 流动比率 | `fin.industry_median.current_ratio@3674` | 3674 | 23 | 3.370441 |
| 资产负债率 | `fin.industry_median.debt_to_assets@3674` | 3674 | 23 | 0.320058 |
| 经营现金流/净利润 | `fin.industry_median.ocf_to_net_income@3674` | 3674 | 23 | 1.237746 |
| 应计比率 | `fin.industry_median.accrual_ratio@3674` | 3674 | 23 | -0.046319 |
| 营业利润率 | `fin.industry_median.operating_margin@7372` | 7372 | 21 | 0.238278 |
| 净利率 | `fin.industry_median.net_margin@7372` | 7372 | 21 | 0.184114 |
| 净资产收益率 ROE | `fin.industry_median.roe@7372` | 7372 | 21 | 0.240299 |
| 总资产收益率 ROA | `fin.industry_median.roa@7372` | 7372 | 21 | 0.087501 |
| 总资产周转率 | `fin.industry_median.asset_turnover@7372` | 7372 | 21 | 0.526851 |
| 流动比率 | `fin.industry_median.current_ratio@7372` | 7372 | 21 | 1.132325 |
| 资产负债率 | `fin.industry_median.debt_to_assets@7372` | 7372 | 21 | 0.588564 |
| 经营现金流/净利润 | `fin.industry_median.ocf_to_net_income@7372` | 7372 | 21 | 1.884676 |
| 应计比率 | `fin.industry_median.accrual_ratio@7372` | 7372 | 21 | -0.085746 |

## 3. EDGAR vs 金标准（AAPL / MSFT 最新 4 季）

| 公司 | 比率 | EDGAR | 金标准（S&P Global） | 差（pp） | 通过 |
| --- | --- | --- | --- | --- | --- |
| AAPL | gross_margin | 0.487856 | 0.487856 | +0.0000 | 是 |
| AAPL | net_margin | 0.276035 | 0.276035 | +0.0000 | 是 |
| AAPL | roe | 1.276147 | 1.276147 | +0.0000 | 是 |
| AAPL | current_ratio | 1.023200 | 1.023200 | +0.0000 | 是 |
| AAPL | debt_to_assets | 0.722918 | 0.722918 | +0.0000 | 是 |
| AAPL | ocf_to_net_income | 1.097764 | 1.097764 | +0.0000 | 是 |
| MSFT | gross_margin | 0.676569 | 0.676569 | +0.0000 | 是 |
| MSFT | net_margin | 0.411699 | 0.411699 | +0.0000 | 是 |
| MSFT | roe | 0.332059 | 0.332059 | +0.0000 | 是 |
| MSFT | current_ratio | 1.224843 | 1.224843 | +0.0000 | 是 |
| MSFT | debt_to_assets | 0.396321 | 0.396321 | +0.0000 | 是 |
| MSFT | ocf_to_net_income | 1.373320 | 1.373320 | +0.0000 | 是 |

## 4. 判定

| 编号 | 检查 | 结果 | 问题 |
| --- | --- | --- | --- |
| G1 | 数据契约（47 家 / 3 个 SIC / ≥40 连续季） | 通过 | — |
| G2 | 行业分组与门槛（3674: 10/10；7372: 9/10；3571: 0/10） | 通过 | — |
| G3 | 中位数可由 pandas groupby.median 独立复算（≤1e-12） | 通过 | — |
| G4 | 门槛探针（真实数据截到 19 / 20 家） | 通过 | — |
| G5 | EDGAR 面板的 AAPL/MSFT 与金标准 12 格一致（±0.5pp） | 通过 | — |
| G6 | 报告 / 结论 / caveat / 复现脚本与指标同源 | 通过 | — |

总体：**通过**。
