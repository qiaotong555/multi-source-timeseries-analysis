# 判据命中评估（按规则 ID）

> 生成于 2026-12-20T11:45:28；注册表 v1.0。零命中不判失败——它可能是数据情形缺失，本表给出最近观测供判断。

## 1. 数据

| 数据 | 说明 | 公司数 | 指标行 | 命中 | 跳过 |
| --- | --- | --- | --- | --- | --- |
| av | financial_av_v1.csv | 6 | 162 | 4 | 0 |
| synthetic | financial_us_v1.csv | 6 | 162 | 4 | 0 |
| av_v2 | financial_av_v2.csv | 12 | 324 | 9 | 0 |
| edgar | financial_edgar_v1.csv | 47 | 1288 | 31 | 0 |

## 2. 逐条规则

| 规则 | 级别 | 阈值 | 评估次数 | 命中 | 命中（按数据） | 最近未命中的观测 |
| --- | --- | --- | --- | --- | --- | --- |
| FIN-R001 应收 TTM 增速显著高于收入增速 | high | 20.0% | 69 | 8 | av: —；synthetic: WMT；av_v2: —；edgar: APPF、AVGO、CDNS、DELL、INTC、MPWR、SMCI | edgar/PAYC 18.6%（低于阈值，差 1.44%） |
| FIN-R002 经营现金流对净利润的覆盖偏弱 | high | 0.80 | 71 | 10 | av: NVDA；synthetic: XOM；av_v2: HON、NVDA；edgar: AMBA、INTC、KLIC、NVDA、SMCI、UCTT | edgar/AMAT 0.88（高于阈值，差 0.079） |
| FIN-R003 净利润为负 | high | 0.0% | 71 | 2 | av: —；synthetic: —；av_v2: —；edgar: AMBA、INTC | edgar/UCTT 1.1%（高于阈值，差 1.09%） |
| FIN-R004 资产负债率偏高 | medium | 80.0% | 71 | 6 | av: —；synthetic: —；av_v2: HD、LOW；edgar: BLKB、BOX、DELL、PAYC | av_v2/CAT 79.9%（低于阈值，差 0.11%） |
| FIN-R005 流动比率低于 1 | medium | 1.00 | 71 | 10 | av: WMT；synthetic: WMT；av_v2: HON、WMT；edgar: ADBE、ADSK、BLKB、CRM、NOW、ORCL | synthetic/KO 1.00（高于阈值，差 0.000） |
| FIN-R006 应计比率偏高 | medium | 10.0% | 71 | 5 | av: NVDA；synthetic: XOM；av_v2: NVDA；edgar: NVDA、SMCI | edgar/KLIC 8.7%（低于阈值，差 1.26%） |
| FIN-R007 营业收入显著收缩 | medium | -10.0% | 71 | 1 | av: —；synthetic: —；av_v2: HON；edgar: — | edgar/SWKS -3.1%（高于阈值，差 6.89%） |
| FIN-R008 资本开支强度高 | info | 15.0% | 70 | 6 | av: MSFT；synthetic: —；av_v2: MSFT；edgar: INTC、MSFT、MU、ORCL | edgar/TXN 12.4%（低于阈值，差 2.59%） |

### 按行业（edgar，SIC）

单元格为「命中 / 评估」；评估数为该行业里该规则有可比指标的公司数。小样本行业（n<20）的命中只作描述，不据此判定阈值好坏。

| 规则 | SIC 3571 Electronic Computers（3 家） | SIC 3674 Semiconductors & Related Devices（23 家） | SIC 7372 Services-Prepackaged Software（21 家） |
|---|---|---|---|
| FIN-R001 应收 TTM 增速显著高于收入增速 | 2 / 3（DELL、SMCI） | 3 / 23（AVGO、INTC、MPWR） | 2 / 20（APPF、CDNS） |
| FIN-R002 经营现金流对净利润的覆盖偏弱 | 1 / 3（SMCI） | 5 / 23（AMBA、INTC、KLIC、NVDA、UCTT） | 0 / 21 |
| FIN-R003 净利润为负 | 0 / 3 | 2 / 23（AMBA、INTC） | 0 / 21 |
| FIN-R004 资产负债率偏高 | 1 / 3（DELL） | 0 / 23 | 3 / 21（BLKB、BOX、PAYC） |
| FIN-R005 流动比率低于 1 | 0 / 3 | 0 / 23 | 6 / 21（ADBE、ADSK、BLKB、CRM、NOW、ORCL） |
| FIN-R006 应计比率偏高 | 1 / 3（SMCI） | 1 / 23（NVDA） | 0 / 21 |
| FIN-R007 营业收入显著收缩 | 0 / 3 | 0 / 23 | 0 / 21 |
| FIN-R008 资本开支强度高 | 0 / 3 | 2 / 23（INTC、MU） | 2 / 20（MSFT、ORCL） |

## 3. 显式关闭的规则

| 规则 | 名称 | 关闭原因 |
| --- | --- | --- |
| FIN-X001 | 存货周转天数上升 | 需要连续 8 季的营业成本与平均存货，且行业差异极大；本场景未做行业分组，阈值无法设定 |
| FIN-X002 | 应收账款周转天数超过 90 天 | 与 X001 同因：行业账期差异大；且应收含票据与关联方时口径不一 |
| FIN-X003 | 审计意见为非标 | Alpha Vantage 的三张表不含审计意见字段；接 XBRL 原文前无法判定 |
| FIN-X004 | 商誉占净资产比例过高 | 数据源不单独提供商誉；合成夹具也没有该字段 |

## 4. 判定

| 检查 | 结果 |
| --- | --- |
| R1 每条规则都有可评估的指标 | 通过 |
| R2 没有规则被跳过 | 通过 |
| R3 合成数据的注入红旗命中 | 通过 |
| R4 命中可由落盘指标二次复算 | 通过 |
| R5 逐规则命中数之和等于总命中数 | 通过 |

总体：**通过**。
