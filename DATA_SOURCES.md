# 数据来源与署名

代码与文档的授权见 `LICENSE`。**本文件管的是第三方数据**：代码许可证不覆盖这些数据；
即使代码采用 Apache-2.0 这样的宽松许可，下列署名要求仍然必须保留，删掉或改掉就是违反数据条款。

> 条款以各来源站点当前公示为准；本表整理于 2026-10-24，对外交付前请再核对一次（链接见 §3）。

## 1. 数据清单

| 编号 | 数据集 | 来源 | 时间范围 | 行数 | 许可证 |
| --- | --- | --- | --- | --- | --- |
| R01 | berlin_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R02 | singapore_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R03 | phoenix_daily_2015_2024 | Open-Meteo Archive API | 2015-01-01 ~ 2024-12-31 | 3,653 | CC BY 4.0 |
| R04 | reykjavik_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R05 | three_cities_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 26,352 | CC BY 4.0 |
| R06 | nyc_central_park_daily_2018_2024 | NOAA GHCN-Daily | 2018-01-01 ~ 2024-12-31 | 2,557 | 公有领域（美国政府作品） |
| R07 | melbourne_daily_2018_2024 | NOAA GHCN-Daily | 2018-01-01 ~ 2024-12-31 | 2,557 | 公有领域（美国政府作品） |
| R08 | berlin_tegel_hourly_2024 | DWD Open Data | 2024-01-01 ~ 2024-12-31 | 8,780 | CC BY 4.0 |
| R09 | munich_hourly_2024 | DWD Open Data | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R10 | toronto_hourly_2024 | ECCC Bulk Data | 2024-01-01 ~ 2024-12-31 | 8,783 | Open Government Licence – Canada |
| R11 | la_paz_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R12 | quito_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R13 | addis_ababa_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R14 | nairobi_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R15 | cairo_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R16 | ushuaia_hourly_2024 | Open-Meteo Archive API | 2024-01-01 ~ 2024-12-31 | 8,784 | CC BY 4.0 |
| R17 | nyc_asos_hourly_2018_2024 | NOAA/NWS ASOS via Iowa Environmental Mesonet | 2018-01-01 ~ 2024-12-30 | 61,098 | 公有领域 + IEM 引用要求 |

### 1.1 合成夹具（不属于真实数据）

| 文件 | 生成方式 | 说明 |
| --- | --- | --- |
| `fixtures/stock_v1.csv` | `fixtures/gen_fixtures.py::gen_stock` | 合成股票，DEMO.SZ，非真实投资表现 |
| `fixtures/financial_us_v1.csv` | `fixtures/gen_fixtures.py::gen_financial` | 合成三张表摘要，6 家 × 40 季，公司名仅作占位 |

两者都由固定随机种子生成，可逐字节复现；**不得**在对外材料中当作真实公司数据引用。

### 1.2 真实财报数据（2026-12-04 接入）

| 项 | 值 |
| --- | --- |
| 来源 | Alpha Vantage 三个端点（`INCOME_STATEMENT` / `BALANCE_SHEET` / `CASH_FLOW`），底层为上市公司向 SEC 的申报 |
| 抓取时间 | 2026-12-04 |
| 覆盖 | 6 家 × 81 季 = 486 行；区间 2006-09-30 ~ 2026-10-31 |
| 财季末日 | AAPL / MSFT / KO / XOM 为 9 月；WMT / NVDA 为 10 月（**不一致**，见 `doc/改进记录.md` #54） |
| 落盘 | `fixtures/financial_av_v1.csv`（导入后，单位百万美元，已入库）；原始 JSON 在 `data/raw/av/`，**不入库** |
| 许可 | Alpha Vantage 免费 key 限非商业用途；数据本身来自公开申报。对外引用需注明来源与抓取日期 |
| 复现 | `python scripts/import_financials.py --input-dir data/raw/av --out fixtures/financial_av_v1.csv` |

原始 JSON 不入库的理由：18 个文件共 2.8 MB，且重新抓取的内容可能随申报更新而变化；
入库的是导入后的 CSV（56 KB），字段、单位与行数固定，便于对照报告复算。

SEC EDGAR 的 `data.sec.gov` 对本机出口 IP 返回 403（"Undeclared Automated Tool"），
因此走 Alpha Vantage 聚合层；若以后要直连，需换网络出口或申请 SEC 的自动化访问许可。

### 1.3 财务金标准集（2026-12-19，`fixtures/financial_golden_v1.json`）

| 项 | 值 |
| --- | --- |
| 用途 | 校验财务场景 6 个比率（#71，`evals/financial_golden_eval.py`）；**不是**流水线输入数据 |
| 来源 | S&P Global Market Intelligence，经 stockanalysis.com 公开页抓取（`/stocks/<sym>/financials/<statement>/?p=quarterly`） |
| 覆盖 | 3 家（AAPL / KO / MSFT）× 最新 4 季 × 9 个原始科目；金标准 18 格比率 |
| 抓取时间 | 2026-12-19；页面标注数据最后更新 2026-11-03 |
| 与 AV 的关系 | 同季度 9 个关键科目与 `financial_av_v1.csv` 逐项核对，差 ≤0.5 百万美元才纳入；来源、选择规则与差异记在 JSON 的 `sources` / `selection_rule` / `caveats` |
| 抽查 | SEC EDGAR XBRL `companyconcept` 对 AAPL 季度收入抽查一致（本机直连 `data.sec.gov` 仍 403，经 fetch 代理可读） |
| 许可 | 数据来自公开申报、经 S&P Global 整理；仅用于本项目内部评估与复算，不再分发原始数据 |

## 2. 必须原样保留的署名文本

- **Open-Meteo Archive API**（CC BY 4.0）
  `Contains information from Open-Meteo (https://open-meteo.com/), licensed under CC BY 4.0.`
- **NOAA GHCN-Daily**（公有领域（美国政府作品））
  `Data from NOAA NCEI GHCN-Daily (U.S. Government work, public domain).`
- **DWD Open Data**（CC BY 4.0）
  `Contains data from Deutscher Wetterdienst (DWD), licensed under CC BY 4.0.`
- **ECCC Bulk Data**（Open Government Licence – Canada）
  `Contains information licensed under the Open Government Licence – Canada.`
- **NOAA/NWS ASOS via Iowa Environmental Mesonet**（公有领域 + IEM 引用要求）
  `ASOS observations from NOAA/NWS via the Iowa Environmental Mesonet (IEM); please cite IEM.`

## 3. 条款链接

- Open-Meteo Archive API — CC BY 4.0 — https://open-meteo.com/en/license
- NOAA GHCN-Daily — 公有领域（美国政府作品） — https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily
- DWD Open Data — CC BY 4.0 — https://www.dwd.de/EN/service/copyright/copyright_node.html
- ECCC Bulk Data — Open Government Licence – Canada — https://eccc-msc.github.io/open-data/license-canada-open-data/
- NOAA/NWS ASOS via Iowa Environmental Mesonet — 公有领域 + IEM 引用要求 — https://mesonet.agron.iastate.edu/

## 4. 复核与更新

`fixtures/real_weather/registry.json` 记录了每份数据的 `source`、`start`/`end`、
`rows` 与 `data_sha1`。增删数据后请同步更新本表，并重新核对条款是否仍然适用。
