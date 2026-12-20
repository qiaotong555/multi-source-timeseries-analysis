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

2026-12-19 复核（#75）：带可联系的 `User-Agent` 直连 `data.sec.gov` 返回 200——此前的 403
（"Undeclared Automated Tool"）是请求没带合规 User-Agent 所致，不是 IP 封锁。SEC 的自动化
访问政策要求声明身份与联系方式、不超过 10 请求/秒；`scripts/import_edgar_financials.py --fetch`
强制校验 User-Agent 含 `@`，每次请求间隔 0.15 s。

### 1.2.1 财务报表扩样 v2（2026-12-19，`fixtures/financial_av_v2.csv`）

| 项 | 值 |
| --- | --- |
| 来源 | 同 §1.2：Alpha Vantage 三端点（底层为 SEC 申报） |
| 抓取时间 | 2026-12-19（v1 的 6 家不重抓，沿用 2026-12-04 的批次） |
| 覆盖 | **12 家 × 81 季 = 972 行**；区间 2006-09-30 ~ 2026-10-31（v1 6 家 + 新增 6 家） |
| 新增 6 家 | 医疗保健：JNJ（制药/医疗器械）、ABT（医疗设备）；可选消费：HD、LOW（家居建材零售）；工业：CAT（工程机械）、HON（多元工业）。行业为 GICS 大类的人工标注，**不是** Alpha Vantage `OVERVIEW` 的字段；非银行/保险（`FIN-R004` 不适用） |
| 财季末日 | 新增 6 家：JNJ/ABT/CAT/HON 为 9 月；HD/LOW 为 10 月（1 月/4 月/7 月/10 月财年）。与原 6 家混合（9 月 / 10 月），宽表时间轴是并集 |
| 落盘 | `fixtures/financial_av_v2.csv`（972 行，111,964 字节，SHA1 `f0a116aa550a8473313245165777182a7a60e750`，已入库）；`financial_av_v1.csv` **不动**（SHA1 `5f96a3c082dbe5030c12e72fe58cae091a5a036f`，v2 的 v1 子集与它逐格一致） |
| 原始 JSON | `data/raw/av/` 18 个文件（6 家 × 3 表，2,818,019 字节，**不入库**）；SHA1 见下表 |
| 复现 | 见本节末命令 |
| 许可 | 同 §1.2（Alpha Vantage 免费 key 限非商业用途；数据来自公开申报；对外引用注明来源与抓取日期） |

原始 JSON SHA1（2026-12-19 抓取，`data/raw/av/`）：

| 公司 | INCOME_STATEMENT | BALANCE_SHEET | CASH_FLOW |
| --- | --- | --- | --- |
| JNJ | `d68af2783b04f7b825971d0fcdeb205a7eb2d49c` | `74ef4e6e7227fa24e7a37c72d580c13e29954122` | `0b23aac159859591670ae99be3c52927b840d441` |
| ABT | `cfb333f9d2a0e57799f1c986d39e2b05dbda4189` | `a7c1e811d85d932b6e31fe8cef98369b534a0aa9` | `734dab040b0b5dfd600edecd32ef33d39e775b6f` |
| HD | `132c9728ac66d17b7de74b32a8d6cb33174e6252` | `804625a4b4c11750d8741de929fcf1f81788eee1` | `beda94e15ce1856d042d0dbd35440357073a2bc6` |
| LOW | `7815bccbe0ab470a42ae12ec7b84d53aa1a69c31` | `acb2ea40bb8434d81d4b13966580e266b4949ece` | `2d81ce44535be6a3762543243c77b7e621c120ba` |
| CAT | `100a0c4b798b301b17a1914e1c7118bc102e55fe` | `5c727d99f8022c91bd011828e6129d979ddfc1a8` | `a61abd78c6c15a4895a0b09a149aa2c35c9b44d8` |
| HON | `34d066a8f566cc2a088c74893e325d3ffa05c8dd` | `02fddcd21e89e008e0c4d5e74a6e0e57efa3d7ab` | `409dfc6e7f5b89cb3436ea1980ecdbd5e66bdef1` |

**被排除的一家：NKE。** 2026-12-19 首次抓取时（18 + 3 = 21 次请求），NKE 的利润表/资产负债表
已更新到 2026-11-30 季，而现金流表仍停在 2026-08-31（新季申报未同步）；且该季资产负债表
`total_equity` 与 `total_assets` 同为 36,878（= 36,878 − 21,321 = 15,557 的会计恒等式对不上），
判断为数据商更新中途的脏数据。原始 JSON 留在 `data/raw/av_rejected/`（3 文件，466,407 字节，
SHA1 `13ded1a78c04ce5b0ade2174953b396794ff6980` / `bac5cdf704c7704343ed2fe4cd09e37cb070f6d1` /
`62b7dba5379158500e5c42ada36b8c1392610b20`），**不进夹具**；同日改抓 LOW（同一行业：家居建材零售）。
抓取顺序与配额：JNJ 试调 1 次 + 首批 6 家（含 NKE）18 次 + LOW 3 次 = **22 次 / 25 次上限**。

**字段非空率（导入后，972 行）：** 13 个科栏目里 12 个全部非空；
`receivables` 在 LOW 名下缺 **16 / 81 季**（1 月财季与部分季度无 `currentNetReceivables`），
其余 11 家 81 / 81 全非空。缺失**不插值**；按 #73 的窗口规则，LOW 的
`receivables_ttm_yoy` / `receivables_gap` 因前 4 季窗口不完整而为空，不产出数值、不触发 `FIN-R001`。
LOW 的 `total_equity` 自 2021-07-31 季起为负（22 个季度，最新季 −6,408 百万美元），`debt_to_assets` 因此 > 100%，
`FIN-R004` 照常命中（`roe` 为负，图注已写明「为负时比值为负」）。

导入命令（同一批 JSON 两次导入 SHA1 相同；v2 由「v1 原样 + 新 6 家」合并，排序 `symbol, period`）：

```bash
# 1) 抓取（需 ALPHAVANTAGE_API_KEY；免费层 25 次/日，6 家 = 18 次）
python scripts/import_financials.py --symbols JNJ,ABT,HD,LOW,CAT,HON \
  --api-key "$ALPHAVANTAGE_API_KEY" --out data/raw/av/_new6_online.csv
# 2) 只读本地 JSON 重导入（离线、可重放；输入是 data/raw/av 的 18 个文件）
python scripts/import_financials.py --input-dir data/raw/av --out <新 6 家 csv>
# 3) 合并成 v2（v1 原样保留，只追加新 6 家；v1 子集与 v1 文件逐格一致，由 tests/test_financial_v2.py 锁定）
python - <<'PY'
import pandas as pd
v1 = pd.read_csv("fixtures/financial_av_v1.csv", dtype=str)
new = pd.read_csv("<新 6 家 csv>", dtype=str)
v2 = pd.concat([v1, new], ignore_index=True).sort_values(["symbol", "period"])
v2.to_csv("fixtures/financial_av_v2.csv", index=False, encoding="utf-8-sig")
PY
```

### 1.3 财务金标准集（2026-12-19，`fixtures/financial_golden_v1.json`）

| 项 | 值 |
| --- | --- |
| 用途 | 校验财务场景 6 个比率（#71，`evals/financial_golden_eval.py`）；**不是**流水线输入数据 |
| 来源 | S&P Global Market Intelligence，经 stockanalysis.com 公开页抓取（`/stocks/<sym>/financials/<statement>/?p=quarterly`） |
| 覆盖 | 3 家（AAPL / KO / MSFT）× 最新 4 季 × 9 个原始科目；金标准 18 格比率 |
| 抓取时间 | 2026-12-19；页面标注数据最后更新 2026-11-03 |
| 与 AV 的关系 | 同季度 9 个关键科目与 `financial_av_v1.csv` 逐项核对，差 ≤0.5 百万美元才纳入；来源、选择规则与差异记在 JSON 的 `sources` / `selection_rule` / `caveats` |
| 抽查 | SEC EDGAR XBRL `companyconcept` 对 AAPL 季度收入抽查一致（本机直连 `data.sec.gov` 需带可联系 User-Agent（2026-12-19 复核 200；旧记录称 403）） |
| 许可 | 数据来自公开申报、经 S&P Global 整理；仅用于本项目内部评估与复算，不再分发原始数据 |

### 1.4 EDGAR 财务面板（#75，2026-12-19，`fixtures/financial_edgar_v1.csv`）

| 项 | 值 |
| --- | --- |
| 来源 | SEC EDGAR XBRL `companyfacts` 与 `submissions`（`data.sec.gov`，官方公开申报） |
| 抓取时间 | 2026-12-19（UTC 14:18–14:22）；原始 JSON 在 `data/raw/edgar/`，**不入库** |
| 候选池 | `fixtures/edgar_universe_v1.json`：61 家 × 3 个 SIC 四位码（3674 半导体 31 / 7372 预包装软件 27 / 3571 电子计算机 3） |
| 覆盖 | **47 家 × 2,984 行**：3674 半导体 23 家、7372 预包装软件 21 家、3571 电子计算机 3 家；排除 14 家（季度数不足 40，原因逐家写在 meta.excluded） |
| 区间 | 各公司不同（每家 ≥40 个连续季度，40–77 季；相邻财季末间隔 75–110 天） |
| 落盘 | `fixtures/financial_edgar_v1.csv` + `fixtures/financial_edgar_v1_meta.json`（每家标签使用、负债来源、覆盖率、原始文件 URL/字节/SHA1/抓取时间）+ `fixtures/edgar_universe_v1.json` |
| 许可 | 公开申报（SEC 不主张版权）；使用需遵守 `data.sec.gov` 的自动化访问政策（声明 User-Agent 与联系方式、礼貌频率）。SIC 分类来自 EDGAR submissions |
| 复现 | `python scripts/import_edgar_financials.py`（从本地原始 JSON 可重放，两次输出字节一致）；`--fetch` 只补缺失文件 |

字段与 `financial_av_v1.csv` 同列、单位百万美元。口径要点（完整见 meta）：
单季事实优先，10-Q 只有 YTD 时按同一起点差分（Q2=6M−Q1、Q3=9M−6M、Q4=FY−9M）；
同一 `(start,end)` 多份申报取 `filed` 最晚（as-restated）；标签优先级按字段写明；
`Liabilities` 标签缺失时用 `LiabilitiesAndStockholdersEquity − 权益` 推导（逐家记录）；
缺失留空、不插值。最新 8 季核心 9 字段 47/47 完整；`gross_profit` 41/47、`receivables` 46/47、
`capex` 46/47、`inventory` 30/47（软件公司多不披露存货）。

> 行尾：这两个文件由导入器按 LF 写出，且 `tests/test_edgar_import.py` 对 CSV 做内容哈希断言，
> `.gitattributes` 已把它们锁成 `text eol=lf`（Windows `core.autocrlf=true` 检出成 CRLF 会让断言假失败）。

## 2. 必须原样保留的署名文本
### 1.5 导入期数据校验（#76 阶段 ③，2026-12-20）

两个导入器（`scripts/import_financials.py`、`scripts/import_edgar_financials.py`）在写出前调用
`mtsa.datacheck.check_all`，违规明细写进 `<out>_meta.json` 的 `datacheck` 段（类别 / 公司 / 期间 / 幅度 / 阈值）。

| 项 | 值 |
| --- | --- |
| 判据 | 恒等式缺口（1% 资产）、负权益、单季净利 > 收入、相邻季收入突变（5×）、未来期末 |
| 默认行为 | 只标记并落盘，**不改数据、不删行**；重放逐格等于既有夹具 |
| `--strict` | 有违规即拒绝写出（退出码 3）；只用于**新增**数据——既有夹具含历史脏行 |
| 已知盲区 | 抓不到逐季单调累积的量级漂移（MU 2026 年 8 季涨 7.9×，相邻季环比最大 1.75×） |
| 实测 | AV v1 181 / v2 191 / EDGAR 246 / 合成 0 行恒等式缺口；负权益 v2 31 行、EDGAR 80 行 |

四份夹具的违规统计可用 `python -c "import pandas as pd; from mtsa.datacheck import check_all; ..."` 复核，
或直接跑 `pytest tests/test_datacheck.py`（76-2 逐份断言）。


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
