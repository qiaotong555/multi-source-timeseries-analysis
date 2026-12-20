# -*- coding: utf-8 -*-
"""SEC EDGAR XBRL companyfacts → 财务场景季度面板（fixtures/financial_edgar_v1.csv + meta）。

为什么自己抽而不用聚合层
------------------------
EDGAR 的 companyfacts 是「按 XBRL 标签罗列的事实」，不是季度报表。从它到
`financial.py` 需要的宽表，要处理四件事（每一步都记进 meta）：

1. **单季 vs 年初至今（YTD）**：10-Q 的现金流量表通常只有 YTD 数（Q1/Q2/Q3 累计），
   直接按 3 个月窗口过滤只能拿到 Q1。做法：同一 fiscal-year 起点 s 的 YTD 事实成链，
   Q2 = 6M − Q1、Q3 = 9M − 6M、Q4 = FY − 9M；单季直接披露的事实优先。
2. **重述 / 比较期**：同一 (start, end) 会因为后续 10-Q/10-K 的比较期出现多份申报。
   取 `filed` 最晚的一份（同日取 `accn` 最大），即 as-restated；改动过的键数写进 meta。
3. **缺标签**：不是每家公司都打 `Liabilities`（AMD / INTC / ADI / MCHP / CRUS 实测没有），
   这时用 `LiabilitiesAndStockholdersEquity − 权益` 推导（优先含少数股东权益口径），
   逐家记录来源；缺什么就留空，不插值、不用相邻季顶替。
4. **财历不统一**：52/53 周财历、9 月/1 月/6 月财年都有。按每家公司自己的季度序列，
   只保留以最新季度结尾的**连续尾段**（相邻财季末间隔 75–110 天）；不够 min_quarters 就排除。

候选池与纳入条件见 `fixtures/edgar_universe_v1.json`：只看 SIC 与数据可得性，
不按财务结果或规则命中筛选。原始 JSON 落 `data/raw/edgar/`（.gitignore，不入库），
meta 里记录每个原始文件的 URL / 字节数 / SHA1 / 抓取时间，便于复核。

运行
----
    # 首次：拉取原始 JSON（SEC 要求 User-Agent 带联系方式；10 请求/秒以内）
    python scripts/import_edgar_financials.py --fetch --user-agent "your-name you@example.com"

    # 从本地原始 JSON 生成 CSV + meta（可重放：两次输出逐字节相同）
    python scripts/import_edgar_financials.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import date, datetime, timezone

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW = os.path.join(ROOT, "data", "raw", "edgar")
DEFAULT_UNIVERSE = os.path.join(ROOT, "fixtures", "edgar_universe_v1.json")
DEFAULT_OUT = os.path.join(ROOT, "fixtures", "financial_edgar_v1.csv")
DEFAULT_META = os.path.join(ROOT, "fixtures", "financial_edgar_v1_meta.json")

# 输出列与 fixtures/financial_av_v1.csv 一致
FIELDS = [
    "revenue", "gross_profit", "operating_income", "net_income",
    "total_assets", "total_liabilities", "total_equity",
    "current_assets", "current_liabilities", "inventory", "receivables",
    "operating_cash_flow", "capex",
]
COLS = ["period", "symbol"] + FIELDS

# 资产负债表科目是时点值（instant），其余是区间值（flow）
INSTANT_FIELDS = {
    "total_assets", "total_liabilities", "total_equity", "current_assets",
    "current_liabilities", "inventory", "receivables",
}
FLOW_FIELDS = [f for f in FIELDS if f not in INSTANT_FIELDS]

# 标签优先级：同一字段多个标签时，列表靠前者在重叠季度上优先；
# 靠后的标签只补缺口（如 ASC 606 前的 Revenues、NVDA 2020 年后的
# PaymentsToAcquireProductiveAssets、旧式应收标签）。
TAG_POLICY: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "total_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "inventory": ["InventoryNet"],
    "receivables": [
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "AccountsNotesAndLoansReceivableNetCurrent",
    ],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
}

# 用于 total_liabilities 推导的辅助标签（不作为输出字段）
HELPER_TAGS = {
    "total_liabilities_identity": "LiabilitiesAndStockholdersEquity",
    "equity_including_nci": "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
}

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# 季度 / 半年 / 9 个月 / 全年的时长窗口（天）。52/53 周财历的单季是 84–98 天。
DUR_Q = (70, 110)
DUR_6M = (160, 200)
DUR_9M = (245, 295)
DUR_12M = (335, 390)
MIN_QUARTER_GAP = 75
MAX_QUARTER_GAP = 110


# ---------------------------------------------------------------- 基础工具

def _d(s: str) -> date:
    return date.fromisoformat(s)


def _duration(fact: dict) -> int | None:
    try:
        return (_d(fact["end"]) - _d(fact["start"])).days
    except (KeyError, TypeError, ValueError):
        return None


def _pick_latest(facts: list[dict]) -> dict:
    """同一事实键（同一 start/end 或同一 instant 日期）的多份申报：取 filed 最晚。"""
    return max(facts, key=lambda f: (f.get("filed") or "", f.get("accn") or "", str(f.get("val"))))


def _sha1_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


# ---------------------------------------------------------------- 单个标签的季度序列

def series_from_tag(tag_doc: dict | None, flow: bool) -> tuple[dict[str, float], dict]:
    """把一个 us-gaap 标签的 USD 事实转成 {end: value}（单位：美元）。

    flow=True：区间值。直接披露的 3 个月事实优先；其余季度由同一 fiscal-year 起点
    的 YTD 链差分得到（Q2=6M−Q1，Q3=9M−6M，Q4=FY−9M）。
    flow=False：时点值，按 end 取最新申报。
    返回 (series, stats)；stats 里的 restated_keys 是「值真的变过」的键数。
    """
    arr = ((tag_doc or {}).get("units") or {}).get("USD") or []
    stats = {"n_direct": 0, "n_derived": 0, "restated_keys": 0}
    if not arr:
        return {}, stats

    if not flow:
        by_end: dict[str, list[dict]] = {}
        for f in arr:
            if f.get("start") and f["start"] != f["end"]:
                continue
            if not f.get("end"):
                continue
            by_end.setdefault(f["end"], []).append(f)
        restated = sum(1 for c in by_end.values()
                       if len({x.get("val") for x in c}) > 1)
        out = {e: float(_pick_latest(c)["val"]) for e, c in by_end.items()}
        stats["n_direct"] = len(out)
        stats["restated_keys"] = restated
        return out, stats

    by_key: dict[tuple[str, str], list[dict]] = {}
    for f in arr:
        if not f.get("start") or not f.get("end"):
            continue
        dur = _duration(f)
        if dur is None or not (DUR_Q[0] <= dur <= DUR_12M[1]):
            continue
        by_key.setdefault((f["start"], f["end"]), []).append(f)
    restated = sum(1 for c in by_key.values() if len({x.get("val") for x in c}) > 1)
    reps = {k: float(_pick_latest(c)["val"]) for k, c in by_key.items()}

    direct: dict[str, float] = {}
    chains: dict[str, list[tuple[str, int, float]]] = {}
    for (s, e), v in reps.items():
        dur = (_d(e) - _d(s)).days
        if DUR_Q[0] <= dur <= DUR_Q[1]:
            direct[e] = v
        chains.setdefault(s, []).append((e, dur, v))

    derived: dict[str, float] = {}
    for _s, items in chains.items():
        items.sort()
        # 链必须从 3 个月事实开始；相邻 YTD 的时长差约一个季度（±20 天）
        if not items or not (DUR_Q[0] <= items[0][1] <= DUR_Q[1]):
            continue
        prev_d, prev_v = items[0][1], items[0][2]
        for e, dur, v in items[1:]:
            if abs((dur - prev_d) - 91) <= 20:
                derived[e] = v - prev_v
                prev_d, prev_v = dur, v
            else:
                break

    out = dict(direct)
    for e, v in derived.items():
        if e not in out:
            out[e] = v
            stats["n_derived"] += 1
    stats["n_direct"] = len(direct)
    stats["restated_keys"] = restated
    return out, stats


def merge_fields(gaap: dict) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, int]],
                                       dict[str, dict[str, int]]]:
    """按 TAG_POLICY 合并字段序列。

    返回 (fields, tag_usage, tag_stats)：
    - tag_usage[field][tag] = 该标签在该字段最终序列里贡献的季度数（>0 才列出）；
    - tag_stats[field][tag] = 该标签自身的 n_direct / n_derived / restated_keys。
    """
    fields: dict[str, dict[str, float]] = {}
    usage: dict[str, dict[str, int]] = {}
    stats: dict[str, dict[str, int]] = {}
    for name, tags in TAG_POLICY.items():
        flow = name in FLOW_FIELDS
        merged: dict[str, float] = {}
        used: dict[str, int] = {}
        for tag in tags:
            if tag not in gaap:
                continue
            series, st = series_from_tag(gaap[tag], flow)
            if not series:
                continue
            added = 0
            for e, v in series.items():
                if e not in merged:
                    merged[e] = v
                    added += 1
            if added:
                used[tag] = added
                stats.setdefault(name, {})[tag] = st
        if merged:
            fields[name] = merged
            usage[name] = used
    for name, tag in HELPER_TAGS.items():
        if tag in gaap:
            series, _ = series_from_tag(gaap[tag], False)
            if series:
                fields[name] = series
    return fields, usage, stats


def contiguous_tail(ends: list[str], lo: int = MIN_QUARTER_GAP,
                    hi: int = MAX_QUARTER_GAP) -> list[str]:
    """以最新季度结尾的连续段：相邻财季末间隔必须在 [lo, hi] 天内。"""
    if not ends:
        return []
    keep = [ends[-1]]
    for e in reversed(ends[:-1]):
        gap = (_d(keep[-1]) - _d(e)).days
        if lo <= gap <= hi:
            keep.append(e)
        else:
            break
    return list(reversed(keep))


# ---------------------------------------------------------------- 单家公司

def build_company(facts_doc: dict) -> tuple[list[dict] | None, dict]:
    """从 companyfacts 抽出该公司的季度行（百万美元，保留 4 位小数）。

    返回 (rows, info)；rows=None 表示没有可用的 revenue / net_income。
    """
    gaap = ((facts_doc.get("facts") or {}).get("us-gaap")) or {}
    fields, usage, tag_stats = merge_fields(gaap)
    if "net_income" not in fields or "revenue" not in fields:
        return None, {"reason": "no_revenue_or_net_income"}
    ends = sorted(set(fields["net_income"]) & set(fields["revenue"]))
    tail = contiguous_tail(ends)
    if not tail:
        return None, {"reason": "no_contiguous_quarters"}

    liab_info = {"reported": 0, "derived_with_nci_equity": 0, "derived_with_parent_equity": 0}
    rows: list[dict] = []
    for e in tail:
        row: dict = {"period": e}
        for name in FIELDS:
            v = fields.get(name, {}).get(e)
            if name == "total_liabilities" and v is None:
                # 缺 Liabilities 标签：用 负债和权益合计 − 权益 推导（会计恒等式），逐季记录口径
                lse = fields.get("total_liabilities_identity", {}).get(e)
                eq_nci = fields.get("equity_including_nci", {}).get(e)
                eq_parent = fields.get("total_equity", {}).get(e)
                if lse is not None and eq_nci is not None:
                    v = lse - eq_nci
                    liab_info["derived_with_nci_equity"] += 1
                elif lse is not None and eq_parent is not None:
                    v = lse - eq_parent
                    liab_info["derived_with_parent_equity"] += 1
            if v is None:
                row[name] = None
                continue
            if name == "capex":
                v = abs(v)  # 资本开支统一取流出绝对值，与 AV 口径一致
            row[name] = round(float(v) / 1e6, 4)
        if row["total_liabilities"] is not None and fields.get("total_liabilities", {}).get(e) is not None:
            liab_info["reported"] += 1
        rows.append(row)

    if liab_info["reported"] == 0:
        liab_source = "derived_identity"
    elif liab_info["derived_with_nci_equity"] or liab_info["derived_with_parent_equity"]:
        liab_source = "mixed"
    else:
        liab_source = "reported"

    def _cov(subset: list[dict]) -> dict[str, int]:
        return {name: sum(1 for r in subset if r[name] is not None) for name in FIELDS}

    info = {
        "n_quarters": len(rows),
        "first_period": tail[0],
        "last_period": tail[-1],
        "dropped_earlier_quarters": len(ends) - len(tail),
        "tag_usage": usage,
        "tag_stats": tag_stats,
        "liabilities_source": liab_source,
        "liabilities_counts": liab_info,
        "coverage": {k: round(v / len(rows), 4) for k, v in _cov(rows).items()},
        "covered_quarters": _cov(rows),
        "covered_latest8": _cov(rows[-8:]),
        # 每个 flow 字段由 YTD 差分得到的季度数（直接披露的季度不计）
        "q4_derived_quarters": {
            name: sum(int(st.get("n_derived") or 0)
                      for st in (tag_stats.get(name) or {}).values())
            for name in FLOW_FIELDS if name in tag_stats
        },
    }
    return rows, info


# ---------------------------------------------------------------- 拉取（--fetch）

def _http_get(url: str, user_agent: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _file_record(path: str, url: str, fetched_at: str | None) -> dict:
    raw = open(path, "rb").read()
    return {"url": url, "bytes": len(raw), "sha1": _sha1_bytes(raw), "fetched_at": fetched_at}


def fetch_missing(raw_dir: str, tickers: list[str], user_agent: str) -> None:
    """只下载缺失的原始文件；已有文件不重下（避免同一批数据被静默换源）。"""
    if not user_agent or "@" not in user_agent:
        raise ValueError("--fetch 需要带联系方式的 User-Agent（如 'name you@example.com'）："
                         "SEC 的自动化访问政策要求可联系")
    sub_dir = os.path.join(raw_dir, "submissions")
    cf_dir = os.path.join(raw_dir, "companyfacts")
    os.makedirs(sub_dir, exist_ok=True)
    os.makedirs(cf_dir, exist_ok=True)
    meta_path = os.path.join(raw_dir, "fetch_meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {"files": {}}

    def _ensure(rel: str, url: str) -> None:
        path = os.path.join(raw_dir, rel)
        if os.path.exists(path):
            if rel not in meta["files"]:
                meta["files"][rel] = _file_record(path, url, None)
            return
        raw = _http_get(url, user_agent)
        with open(path, "wb") as fh:
            fh.write(raw)
        meta["files"][rel] = _file_record(path, url, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        time.sleep(0.15)  # SEC：10 请求/秒以内

    if not os.path.exists(os.path.join(raw_dir, "company_tickers.json")):
        raw = _http_get(SEC_TICKERS_URL, user_agent)
        with open(os.path.join(raw_dir, "company_tickers.json"), "wb") as fh:
            fh.write(raw)
        time.sleep(0.15)
    tk = json.load(open(os.path.join(raw_dir, "company_tickers.json"), encoding="utf-8"))
    by = {v["ticker"]: str(v["cik_str"]).zfill(10) for v in tk.values()}
    missing = [t for t in tickers if t not in by]
    if missing:
        raise ValueError(f"company_tickers.json 里找不到这些 ticker：{missing}")
    for t in tickers:
        cik = by[t]
        _ensure(f"submissions/CIK{cik}.json", SEC_SUBMISSIONS_URL.format(cik=cik))
        _ensure(f"companyfacts/CIK{cik}.json", SEC_COMPANYFACTS_URL.format(cik=cik))
    with open(meta_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


# ---------------------------------------------------------------- 构建数据集

def load_universe(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != 1:
        raise ValueError(f"候选池文件 schema 不支持：{doc.get('schema')!r}（期望 1）")
    groups = doc.get("groups") or []
    if not groups:
        raise ValueError("候选池没有 groups")
    seen: set[str] = set()
    for g in groups:
        if not (isinstance(g.get("sic"), str) and g["sic"].isdigit() and len(g["sic"]) == 4):
            raise ValueError(f"候选池里的 SIC 不是四位码：{g.get('sic')!r}")
        for t in g.get("tickers") or []:
            if t in seen:
                raise ValueError(f"候选池 ticker 重复：{t}")
            seen.add(t)
    return doc


def build_dataset(raw_dir: str, universe: dict) -> tuple[list[dict], dict]:
    """返回 (csv_rows, meta)。缺原始文件直接报错（不静默跳过）。"""
    tk_path = os.path.join(raw_dir, "company_tickers.json")
    if not os.path.exists(tk_path):
        raise FileNotFoundError(f"缺少 {tk_path}；请先运行带 --fetch 的导入")
    tk = json.load(open(tk_path, encoding="utf-8"))
    by_ticker = {v["ticker"]: (str(v["cik_str"]).zfill(10), v["title"]) for v in tk.values()}
    fetch_meta_path = os.path.join(raw_dir, "fetch_meta.json")
    fetch_meta = (json.load(open(fetch_meta_path, encoding="utf-8"))
                  if os.path.exists(fetch_meta_path) else {"files": {}})
    min_q = int(universe.get("min_quarters", 40))

    csv_rows: list[dict] = []
    companies: list[dict] = []
    excluded: list[dict] = []
    sources: dict[str, dict] = {}
    n_candidates = 0
    for group in universe["groups"]:
        sic = group["sic"]
        for ticker in group["tickers"]:
            n_candidates += 1
            if ticker not in by_ticker:
                raise ValueError(f"ticker {ticker} 不在 company_tickers.json 里（先 --fetch 更新）")
            cik, title = by_ticker[ticker]
            sub_rel = f"submissions/CIK{cik}.json"
            cf_rel = f"companyfacts/CIK{cik}.json"
            sub_path = os.path.join(raw_dir, sub_rel)
            cf_path = os.path.join(raw_dir, cf_rel)
            for p in (sub_path, cf_path):
                if not os.path.exists(p):
                    raise FileNotFoundError(f"缺少原始文件 {p}；请先运行带 --fetch 的导入")
            sub = json.load(open(sub_path, encoding="utf-8"))
            facts = json.load(open(cf_path, encoding="utf-8"))
            row_sources = {}
            for rel, url_tpl in ((sub_rel, SEC_SUBMISSIONS_URL), (cf_rel, SEC_COMPANYFACTS_URL)):
                path = os.path.join(raw_dir, rel)
                fm = (fetch_meta.get("files") or {}).get(rel) or {}
                rec = _file_record(path, url_tpl.format(cik=cik), fm.get("fetched_at"))
                row_sources[rel.split("/")[0]] = rec
                sources[rel] = rec
            base = {"symbol": ticker, "ticker": ticker, "cik": cik,
                    "name": sub.get("name") or title,
                    "sic": str(sub.get("sic") or ""), "sic_description": sub.get("sicDescription")}
            if base["sic"] != sic:
                excluded.append({**base, "expected_sic": sic, "reason": "sic_mismatch"})
                continue
            rows, info = build_company(facts)
            if rows is None:
                excluded.append({**base, "expected_sic": sic,
                                 "reason": "no_quarterly_panel", "detail": info.get("reason")})
                continue
            if len(rows) < min_q:
                excluded.append({**base, "expected_sic": sic, "reason": "insufficient_history",
                                 "n_quarters": len(rows), "min_quarters": min_q,
                                 "first_period": rows[0]["period"] if rows else None,
                                 "last_period": rows[-1]["period"] if rows else None})
                continue
            for r in rows:
                csv_rows.append({"period": r["period"], "symbol": ticker,
                                 **{f: r[f] for f in FIELDS}})
            companies.append({
                **base,
                "expected_sic": sic,
                "fiscal_year_end": sub.get("fiscalYearEnd"),
                "n_quarters": info["n_quarters"],
                "first_period": info["first_period"],
                "last_period": info["last_period"],
                "dropped_earlier_quarters": info["dropped_earlier_quarters"],
                "tag_usage": info["tag_usage"],
                "tag_stats": info["tag_stats"],
                "liabilities_source": info["liabilities_source"],
                "liabilities_counts": info["liabilities_counts"],
                "coverage": info["coverage"],
                "covered_latest8": info["covered_latest8"],
                "covered_quarters": info["covered_quarters"],
                "q4_derived_quarters": info["q4_derived_quarters"],
                "source_files": row_sources,
            })

    total_rows = len(csv_rows)
    overall_cov = {}
    for f in FIELDS:
        n = sum(1 for r in csv_rows if r.get(f) is not None)
        overall_cov[f] = {"non_null": n, "total": total_rows,
                          "rate": round(n / total_rows, 4) if total_rows else None}
    by_sic = []
    for group in universe["groups"]:
        syms = [c["symbol"] for c in companies if c["expected_sic"] == group["sic"]]
        by_sic.append({"sic": group["sic"], "sic_description": group["sic_description"],
                       "tickers": syms, "n": len(syms)})
    meta = {
        "schema": 1,
        "name": "EDGAR 财务扩样 v1（SIC 分组）",
        "created_at": universe.get("created_at"),
        "source": "SEC EDGAR XBRL companyfacts（data.sec.gov，官方公开申报）",
        "universe": os.path.relpath(DEFAULT_UNIVERSE, ROOT).replace(os.sep, "/"),
        "dataset": "fixtures/financial_edgar_v1.csv",
        "units": "百万美元（XBRL USD 值 / 1e6，保留 4 位小数）",
        "criteria": [
            "候选池按 EDGAR submissions 的四位 SIC 事前列出（见 universe）",
            f"SIC 精确等于组码；>= {min_q} 个连续季度；相邻财季末间隔 75–110 天",
            "以最新季度结尾的连续尾段为样本，缺口之前的季度整段丢弃（dropped_earlier_quarters）",
            "缺失标签留空，不插值；最近 8 季 revenue 与 net_income 必须非空（实际纳入者均满足）",
        ],
        "tag_policy": TAG_POLICY,
        "flow_policy": (
            "单季直接披露优先（3 个月事实）；否则按 fiscal-year 起点把 YTD 事实成链差分："
            "Q2=6M−Q1、Q3=9M−6M、Q4=FY−9M（时长窗口 70–110 / 160–200 / 245–295 / 335–390 天，"
            "相邻 YTD 时长差 91±20 天）。同一 (start,end) 多份申报取 filed 最晚（同日取 accn 最大）。"
        ),
        "instant_policy": "时点值按 end 取 filed 最晚的一份",
        "liabilities_policy": (
            "优先 Liabilities 标签；该标签缺失时用 LiabilitiesAndStockholdersEquity − 权益 推导："
            "优先含少数股东权益的权益（StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest），"
            "没有则用归母权益（StockholdersEquity）；逐家记录 liabilities_source / liabilities_counts"
        ),
        "capex_policy": "取流出绝对值（与 Alpha Vantage 口径一致）",
        "submission_policy": "以 data/raw/edgar/ 本地原始 JSON 为准，--fetch 只补缺失文件、不覆盖已有文件",
        "n_candidates": n_candidates,
        "n_companies": len(companies),
        "n_excluded": len(excluded),
        "n_rows": total_rows,
        "min_quarters": min_q,
        "industry_groups": by_sic,
        "coverage": overall_cov,
        "sources": sources,
        "companies": companies,
        "excluded": sorted(excluded, key=lambda x: (x["expected_sic"], x["ticker"])),
    }
    return csv_rows, meta


def write_outputs(csv_rows: list[dict], meta: dict, out_csv: str, out_meta: str) -> dict:
    frame = pd.DataFrame(csv_rows, columns=COLS)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    text = frame.to_csv(index=False, na_rep="", lineterminator="\n")
    data = b"\xef\xbb\xbf" + text.encode("utf-8")  # utf-8-sig，与 financial_av_v1.csv 一致
    with open(out_csv, "wb") as fh:
        fh.write(data)
    meta = dict(meta)
    meta["csv_sha1"] = _sha1_bytes(data)
    meta["meta_schema"] = 1
    payload = json.dumps(meta, ensure_ascii=False, indent=1) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(out_meta)), exist_ok=True)
    with open(out_meta, "wb") as fh:
        fh.write(payload.encode("utf-8"))
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SEC EDGAR companyfacts → 财务场景季度面板")
    ap.add_argument("--raw-dir", default=DEFAULT_RAW)
    ap.add_argument("--universe", default=DEFAULT_UNIVERSE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--meta", default=DEFAULT_META)
    ap.add_argument("--fetch", action="store_true", help="下载缺失的原始 JSON（不覆盖已有文件）")
    ap.add_argument("--as-of", default=None,
                    help="抓取日（ISO 日期）；给出时检查是否有期末晚于它的季度")
    ap.add_argument("--strict", action="store_true",
                    help="发现数据可信度违规即拒绝写出（默认只标记并落盘到 meta.datacheck）")
    ap.add_argument("--identity-tol", type=float, default=0.01,
                    help="恒等式相对容差（默认 0.01 = 1%% 资产）")
    ap.add_argument("--jump-factor", type=float, default=5.0,
                    help="相邻季收入突变倍数阈值（默认 5）")
    ap.add_argument("--user-agent", default=os.environ.get("MTSA_SEC_USER_AGENT", ""),
                    help="SEC 要求的 User-Agent（含联系方式）；默认读 MTSA_SEC_USER_AGENT")
    args = ap.parse_args(argv)

    universe = load_universe(args.universe)
    all_tickers = sorted({t for g in universe["groups"] for t in g["tickers"]})
    if args.fetch:
        fetch_missing(args.raw_dir, all_tickers, args.user_agent)

    rows, meta = build_dataset(args.raw_dir, universe)

    # 导入期数据可信度校验（#76 ③）：默认只标记并落盘，不改数据、不删行。
    # 既有 EDGAR 夹具本身含历史脏行（246 行恒等式缺口），默认拒绝会挡住重放，
    # 所以 `--strict` 只用于**新增**数据。
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from mtsa.datacheck import check_all  # noqa: E402  延迟导入：脚本可独立运行

    frame = pd.DataFrame(rows, columns=COLS)
    result = check_all(frame, as_of=args.as_of,
                       identity_tol=args.identity_tol, jump_factor=args.jump_factor)
    counts = result["counts"]
    print("数据校验：恒等式 %d / 负权益 %d / 净利>收入 %d / 收入突变 %d / 未来期末 %d"
          "（共 %d 条，涉及 %d 家）"
          % (counts["identity_gap"], counts["negative_equity"], counts["profit_over_revenue"],
             counts["revenue_jump"], counts["future_period"], result["n_violations"],
             result["n_symbols"]))
    if args.strict and result["n_violations"]:
        print("拒绝写出：--strict 下存在 %d 条数据可信度违规" % result["n_violations"],
              file=sys.stderr)
        for v in result["violations"][:20]:
            print("  - [%s] %s %s：%s" % (v["kind"], v["symbol"], v["period"], v["detail"]),
                  file=sys.stderr)
        if result["n_violations"] > 20:
            print("  … 另有 %d 条" % (result["n_violations"] - 20), file=sys.stderr)
        return 3
    meta["datacheck"] = {
        "params": result["params"],
        "counts": counts,
        "n_violations": result["n_violations"],
        "n_symbols": result["n_symbols"],
        "by_symbol": result["by_symbol"],
        "violations": result["violations"],
    }

    meta = write_outputs(rows, meta, args.out, args.meta)
    print(f"已写出 {args.out}：{meta['n_companies']} 家 / {meta['n_rows']} 行；"
          f"排除 {meta['n_excluded']} 家（原因见 meta.excluded）")
    print(f"已写出 {args.meta}：csv_sha1={meta['csv_sha1']}")
    for g in meta["industry_groups"]:
        print(f"  SIC {g['sic']} {g['sic_description']}: {g['n']} 家")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
