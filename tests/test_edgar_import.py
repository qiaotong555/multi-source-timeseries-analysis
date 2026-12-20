# -*- coding: utf-8 -*-
"""EDGAR companyfacts 导入器（#75）：解析规则、可重放与数据契约。

锁四件事：

1. 季度序列怎么来：单季事实优先；10-Q 现金流量表只有 YTD 时按同一起点差分
   （Q2=6M−Q1、Q3=9M−6M、Q4=FY−9M）；同一键多份申报取 filed 最晚（重述）；
2. 标签拼接：AS C 606 前后的收入标签、缺 Liabilities 时的恒等式推导、capex 取绝对值；
3. 连续尾段：相邻财季末间隔超出 75–110 天就截断，不跨缺口取「最近 4 季」；
4. 导入可重放（两次输出字节一致）、缺文件明确报错、仓库内 47 家数据的契约。
"""
from __future__ import annotations

import hashlib
import json
import os

import pandas as pd
import pytest

from scripts import import_edgar_financials as imp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDGAR_CSV = os.path.join(ROOT, "fixtures", "financial_edgar_v1.csv")
EDGAR_META = os.path.join(ROOT, "fixtures", "financial_edgar_v1_meta.json")
AV_CSV = os.path.join(ROOT, "fixtures", "financial_av_v1.csv")


# ---------------------------------------------------------------- 构造 companyfacts 夹具

def _f(start, end, val, filed="2025-01-01", accn="a1"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": "10-Q", "accn": accn}


def _i(end, val, filed="2025-01-01", accn="a1"):
    return {"end": end, "val": val, "filed": filed, "form": "10-Q", "accn": accn}


def _tag(facts):
    return {"units": {"USD": facts}}


def test_ytd_chain_derives_quarterly_flow_values():
    """Q1 单季直接披露，Q2/Q3/Q4 由同一 fiscal-year 起点的 YTD 差分得到。"""
    tag = _tag([
        _f("2024-01-01", "2024-03-31", 100),
        _f("2024-01-01", "2024-06-30", 220),
        _f("2024-01-01", "2024-09-30", 360),
        _f("2024-01-01", "2024-12-31", 520),
    ])
    series, stats = imp.series_from_tag(tag, flow=True)
    assert [series[d] for d in ("2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31")] == \
        [100.0, 120.0, 140.0, 160.0]
    assert stats["n_direct"] == 1 and stats["n_derived"] == 3


def test_direct_quarter_wins_over_derived_and_incomplete_chain_stops():
    """直接披露的 3 个月事实优先于差分；当前财年还没出 FY 时 Q2/Q3 仍可推。"""
    tag = _tag([
        _f("2024-01-01", "2024-03-31", 100),
        _f("2024-01-01", "2024-06-30", 220),
        _f("2024-04-01", "2024-06-30", 125),          # 直接披露的 Q2
        _f("2025-01-01", "2025-03-31", 200),          # 下一年
        _f("2025-01-01", "2025-06-30", 450),
        _f("2025-01-01", "2025-09-30", 720),          # 还没有 FY
    ])
    series, _ = imp.series_from_tag(tag, flow=True)
    assert series["2024-06-30"] == 125.0
    assert series["2025-06-30"] == 250.0 and series["2025-09-30"] == 270.0
    assert "2025-12-31" not in series


def test_restatement_uses_latest_filed_and_counts_changed_keys():
    """同一 (start,end) 两份申报：取 filed 最晚的；值真的变过才算重述键。"""
    tag = _tag([
        _f("2024-01-01", "2024-03-31", 100, filed="2024-05-01", accn="a1"),
        _f("2024-01-01", "2024-03-31", 90, filed="2025-05-01", accn="a2"),   # 重述
        _f("2024-04-01", "2024-06-30", 110, filed="2024-08-01", accn="b1"),
        _f("2024-04-01", "2024-06-30", 110, filed="2025-08-01", accn="b2"),   # 比较期同值
    ])
    series, stats = imp.series_from_tag(tag, flow=True)
    assert series["2024-03-31"] == 90.0
    assert series["2024-06-30"] == 110.0
    assert stats["restated_keys"] == 1


def test_instant_series_takes_latest_filed():
    tag = _tag([
        _i("2024-12-31", 1000, filed="2025-02-01", accn="x1"),
        _i("2024-12-31", 1010, filed="2026-02-01", accn="x2"),
        _i("2025-03-31", 1100, filed="2025-05-01", accn="y1"),
    ])
    series, _ = imp.series_from_tag(tag, flow=False)
    assert series == {"2024-12-31": 1010.0, "2025-03-31": 1100.0}


def test_contiguous_tail_breaks_at_gap():
    ends = ["2024-03-31", "2024-06-30", "2024-12-31", "2025-03-31", "2025-06-30"]
    assert imp.contiguous_tail(ends) == ["2024-12-31", "2025-03-31", "2025-06-30"]
    assert imp.contiguous_tail([]) == []


def test_merge_fields_tag_priority_and_gap_filling():
    """新收入标签优先；旧 Revenues 只补新标签没有的早期季度。"""
    gaap = {
        "RevenueFromContractWithCustomerExcludingAssessedTax": _tag([
            _f("2024-04-01", "2024-06-30", 200),
            _f("2024-07-01", "2024-09-30", 210),
        ]),
        "Revenues": _tag([
            _f("2024-01-01", "2024-03-31", 150),
            _f("2024-04-01", "2024-06-30", 199),      # 重叠季度：应被新标签覆盖
            _f("2024-07-01", "2024-09-30", 209),
        ]),
    }
    fields, usage, _ = imp.merge_fields(gaap)
    assert fields["revenue"]["2024-06-30"] == 200.0
    assert fields["revenue"]["2024-03-31"] == 150.0
    assert usage["revenue"]["RevenueFromContractWithCustomerExcludingAssessedTax"] == 2
    assert usage["revenue"]["Revenues"] == 1


def _company_facts(quarters=("2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31")):
    """构造一个 4 季小公司：季度末是月末，flow 用单季事实（最简单），缺 Liabilities 标签。"""
    q_starts = {"2024-03-31": "2024-01-01", "2024-06-30": "2024-04-01",
                "2024-09-30": "2024-07-01", "2024-12-31": "2024-10-01"}
    rev = [100e6, 110e6, 120e6, 130e6]
    ni = [10e6, 11e6, 12e6, 13e6]
    gp = [40e6, 44e6, 48e6, 52e6]
    oi = [15e6, 16e6, 17e6, 18e6]
    assets = [500e6, 510e6, 520e6, 530e6]
    eq = [300e6, 305e6, 310e6, 315e6]
    lse = [a for a in assets]                      # 负债 + 权益 = 资产
    ocf = [12e6, 13e6, 14e6, 15e6]
    capex = [-5e6, -6e6, -7e6, -8e6]               # 流出记负数，导入后应取绝对值
    facts = {q: [] for q in quarters}
    for k, q in enumerate(quarters):
        facts[q] = [rev[k], gp[k], oi[k], ni[k], assets[k], eq[k], lse[k], ocf[k], capex[k]]
    gaap = {
        "RevenueFromContractWithCustomerExcludingAssessedTax": _tag(
            [_f(q_starts[q], q, facts[q][0]) for q in quarters]),
        "GrossProfit": _tag([_f(q_starts[q], q, facts[q][1]) for q in quarters]),
        "OperatingIncomeLoss": _tag([_f(q_starts[q], q, facts[q][2]) for q in quarters]),
        "NetIncomeLoss": _tag([_f(q_starts[q], q, facts[q][3]) for q in quarters]),
        "Assets": _tag([_i(q, facts[q][4]) for q in quarters]),
        "StockholdersEquity": _tag([_i(q, facts[q][5]) for q in quarters]),
        "LiabilitiesAndStockholdersEquity": _tag([_i(q, facts[q][6]) for q in quarters]),
        "NetCashProvidedByUsedInOperatingActivities": _tag(
            [_f(q_starts[q], q, facts[q][7]) for q in quarters]),
        "PaymentsToAcquirePropertyPlantAndEquipment": _tag(
            [_f(q_starts[q], q, facts[q][8]) for q in quarters]),
        "AssetsCurrent": _tag([_i(q, 200e6 + i * 5e6) for i, q in enumerate(quarters)]),
        "LiabilitiesCurrent": _tag([_i(q, 100e6 + i * 5e6) for i, q in enumerate(quarters)]),
        "AccountsReceivableNetCurrent": _tag([_i(q, 20e6 + i * 2e6) for i, q in enumerate(quarters)]),
        "InventoryNet": _tag([_i(q, 30e6) for q in quarters]),
    }
    return {"facts": {"us-gaap": gaap}}


def test_build_company_derives_liabilities_and_abs_capex():
    rows, info = imp.build_company(_company_facts())
    assert info["n_quarters"] == 4
    first = rows[0]
    assert first["period"] == "2024-03-31"
    assert first["revenue"] == 100.0 and first["net_income"] == 10.0
    # Liabilities 标签缺失：用 负债和权益合计 − 权益 推导（500 − 300 = 200 百万美元）
    assert first["total_liabilities"] == 200.0
    assert info["liabilities_source"] == "derived_identity"
    assert info["liabilities_counts"]["derived_with_parent_equity"] == 4
    # capex 原始为负数（流出），导入后取绝对值
    assert first["capex"] == 5.0
    assert info["coverage"]["revenue"] == 1.0
    assert info["covered_latest8"]["revenue"] == 4


def _write_raw(raw_dir, companies):
    """companies: {ticker: (cik, sic, facts_doc)}"""
    os.makedirs(os.path.join(raw_dir, "submissions"), exist_ok=True)
    os.makedirs(os.path.join(raw_dir, "companyfacts"), exist_ok=True)
    tk = {}
    for i, (ticker, (cik, sic, facts)) in enumerate(companies.items()):
        tk[str(i)] = {"cik_str": int(cik), "ticker": ticker, "title": f"{ticker} Inc."}
        sub = {"name": f"{ticker} Inc.", "sic": sic, "sicDescription": "Test Industry",
               "tickers": [ticker], "fiscalYearEnd": "1231"}
        with open(os.path.join(raw_dir, "submissions", f"CIK{cik}.json"), "w", encoding="utf-8") as fh:
            json.dump(sub, fh)
        with open(os.path.join(raw_dir, "companyfacts", f"CIK{cik}.json"), "w", encoding="utf-8") as fh:
            json.dump(facts, fh)
    with open(os.path.join(raw_dir, "company_tickers.json"), "w", encoding="utf-8") as fh:
        json.dump(tk, fh)
    with open(os.path.join(raw_dir, "fetch_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"files": {}}, fh)


def _universe(min_quarters=4):
    return {
        "schema": 1, "created_at": "2026-12-19", "min_quarters": min_quarters,
        "groups": [
            {"sic": "3674", "sic_description": "Test Industry", "tickers": ["AAA", "BBB", "CCC"]},
        ],
    }


def test_build_dataset_filters_and_writes_reproducible_bytes(tmp_path):
    raw = str(tmp_path / "raw")
    short = _company_facts(quarters=("2024-03-31", "2024-06-30", "2024-09-30"))  # 3 季 < 4
    _write_raw(raw, {
        "AAA": ("0000000001", "3674", _company_facts()),
        "BBB": ("0000000002", "3674", short),
        "CCC": ("0000000003", "7372", _company_facts()),   # SIC 与组码不符
    })
    rows, meta = imp.build_dataset(raw, _universe(min_quarters=4))
    assert [c["symbol"] for c in meta["companies"]] == ["AAA"]
    reasons = {e["ticker"]: e["reason"] for e in meta["excluded"]}
    assert reasons == {"BBB": "insufficient_history", "CCC": "sic_mismatch"}
    assert meta["n_rows"] == 4 and meta["n_companies"] == 1

    out_csv = str(tmp_path / "a.csv")
    out_meta = str(tmp_path / "a.json")
    m1 = imp.write_outputs(rows, meta, out_csv, out_meta)
    b1 = open(out_csv, "rb").read(), open(out_meta, "rb").read()
    m2 = imp.write_outputs(rows, meta, str(tmp_path / "b.csv"), str(tmp_path / "b.json"))
    b2 = open(tmp_path / "b.csv", "rb").read(), open(tmp_path / "b.json", "rb").read()
    assert b1 == b2 and m1["csv_sha1"] == m2["csv_sha1"] == hashlib.sha1(b1[0]).hexdigest()
    frame = pd.read_csv(out_csv)
    assert list(frame.columns) == imp.COLS
    assert frame.loc[0, "period"] == "2024-03-31" and frame.loc[0, "total_liabilities"] == 200.0


def test_build_dataset_missing_raw_file_names_fetch(tmp_path):
    raw = str(tmp_path / "raw")
    _write_raw(raw, {"AAA": ("0000000001", "3674", _company_facts())})
    os.remove(os.path.join(raw, "companyfacts", "CIK0000000001.json"))
    with pytest.raises(FileNotFoundError, match="--fetch"):
        imp.build_dataset(raw, _universe(min_quarters=4))


def test_fetch_requires_contactable_user_agent(tmp_path):
    with pytest.raises(ValueError, match="User-Agent"):
        imp.fetch_missing(str(tmp_path), ["AAA"], "no-contact")
    with pytest.raises(ValueError, match="User-Agent"):
        imp.fetch_missing(str(tmp_path), ["AAA"], "")


def test_repo_dataset_contract():
    """仓库内 EDGAR 数据契约（D1/D2）：47 家、3 个 SIC、每家 >=40 连续季、列与 AV 一致。"""
    meta = json.load(open(EDGAR_META, encoding="utf-8"))
    frame = pd.read_csv(EDGAR_CSV)
    av = pd.read_csv(AV_CSV)
    assert list(frame.columns) == list(av.columns) == imp.COLS
    assert meta["schema"] == 1 and meta["n_companies"] == 47
    assert 30 <= meta["n_companies"] <= 50
    counts = {g["sic"]: g["n"] for g in meta["industry_groups"]}
    assert counts == {"3674": 23, "7372": 21, "3571": 3}
    assert meta["n_rows"] == len(frame) == 2984
    assert meta["n_excluded"] == 14
    assert all(e["reason"] == "insufficient_history" for e in meta["excluded"])
    # CSV 内容与 meta 里记录的 SHA1 一致（CRLF 归一为 LF 后比对：meta 记的是导入器
    # 写出的 LF 字节；检出时被转成 CRLF 会让字节哈希假失败，#75 实测）
    raw = open(EDGAR_CSV, "rb").read().replace(b"\r\n", b"\n")
    assert hashlib.sha1(raw).hexdigest() == meta["csv_sha1"]
    # 每家公司 >=40 个连续季度，且与 meta 一致
    for c in meta["companies"]:
        sub = frame[frame.symbol == c["symbol"]].sort_values("period")
        assert len(sub) == c["n_quarters"] >= 40, c["symbol"]
        gaps = pd.to_datetime(sub["period"]).diff().dt.days.dropna()
        assert gaps.between(75, 110).all(), c["symbol"]
        assert sub["period"].iloc[0] == c["first_period"]
        assert sub["period"].iloc[-1] == c["last_period"]
    # 最新 8 季：核心 9 字段 47/47 完整；缺失字段按约定留空
    def full(field):
        return sum(1 for c in meta["companies"] if c["covered_latest8"][field] == 8)
    for f in ("revenue", "operating_income", "net_income", "total_assets", "total_liabilities",
              "total_equity", "current_assets", "current_liabilities", "operating_cash_flow"):
        assert full(f) == 47, f
    assert full("gross_profit") == 41
    assert full("receivables") == 46 and full("capex") == 46 and full("inventory") == 30
    for sym in ("ORCL", "CDNS"):
        tail = frame[frame.symbol == sym].sort_values("period").gross_profit.tail(8)
        assert tail.isna().all(), sym  # 最近 8 季未披露 GrossProfit：留空，不用 0 或推算值顶替
    # 口径可追溯：每家都有标签使用、负债来源、原始文件 SHA1/URL/抓取时间
    for c in meta["companies"]:
        assert c["tag_usage"]["revenue"] and c["liabilities_source"] in ("reported", "mixed", "derived_identity")
        for kind in ("submissions", "companyfacts"):
            src = c["source_files"][kind]
            assert src["url"].startswith("https://") and src["sha1"] and len(src["sha1"]) == 40
            assert src["fetched_at"] and src["bytes"] > 0
    # 缺 Liabilities 的公司走恒等式推导（EDGAR 实测：AMD / INTC / ADI / MCHP 等）
    derived = {c["symbol"] for c in meta["companies"]
               if c["liabilities_source"] in ("derived_identity", "mixed")}
    assert {"AMD", "INTC", "ADI", "MCHP", "CRUS"} <= derived
    # 至少有一个字段出现过 YTD 差分（现金流量表通常只有 YTD）
    assert sum(1 for c in meta["companies"]
               if c["tag_stats"].get("operating_cash_flow", {}).get(
                   "NetCashProvidedByUsedInOperatingActivities", {}).get("n_derived", 0) > 0) >= 40
