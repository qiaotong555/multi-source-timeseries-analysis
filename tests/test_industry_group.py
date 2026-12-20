# -*- coding: utf-8 -*-
"""行业分组与样本内同行中位数（#75）。

锁五件事：

1. 映射文件严格校验：缺文件 / 坏 JSON / schema 不符 / 重复 symbol / 非四位 SIC 都明确报错；
2. 门槛写死两处：组内公司数 ≥20 **且**该比率有效值 ≥20 才给中位数；19 与 20 的边界都要测；
3. 中位数可由 `scenario_metrics` 独立复算（pandas groupby median），`n` 等于组内非空值数；
4. 未达标组不给数字：报告写拒绝原因、结论写「不计算」，指标表里没有它们的行；
5. 不给映射时输出不变（无 `data.industry`、无行业指标行、无「行业对比」结论/小节）。
"""
from __future__ import annotations

import json
import os
import statistics

import pandas as pd
import pytest

from mtsa import industry as industry_mod
from mtsa.models import AnalysisPlan, AnalysisRequest, CleanDataset, MetricRow
from mtsa.scenarios.base import ScenarioContext
from mtsa.scenarios.financial import FinancialAdapter
import mtsa.engine as engine
import mtsa.report as report_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX_STOCK = os.path.join(ROOT, "fixtures", "stock_v1.csv")

FIELDS = ["revenue", "gross_profit", "operating_income", "net_income", "total_assets",
          "total_liabilities", "total_equity", "current_assets", "current_liabilities",
          "inventory", "receivables", "operating_cash_flow", "capex"]
PERIODS = ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
           "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31"]


def _panel(symbols, drop_gross_profit=()):
    """合成多公司季度面板：每家公司 8 季，数值随公司序号与季度变化（便于手算中位数）。"""
    rows = []
    for i, sym in enumerate(symbols):
        for t, period in enumerate(PERIODS):
            rev = 100.0 * (1 + 0.05 * i) * (1.03 ** t)
            ni = rev * (0.10 + 0.004 * i)
            rows.append({
                "period": period, "symbol": sym,
                "revenue": rev, "gross_profit": None if sym in drop_gross_profit else rev * 0.40,
                "operating_income": rev * 0.20, "net_income": ni,
                "total_assets": rev * 2.0, "total_liabilities": rev * 0.8, "total_equity": rev * 1.2,
                "current_assets": rev * 0.8, "current_liabilities": rev * 0.4,
                "inventory": rev * 0.10, "receivables": rev * 0.15,
                "operating_cash_flow": ni * 1.10, "capex": rev * 0.05,
            })
    return pd.DataFrame(rows)


def _wide(long: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in FIELDS:
        w = long.pivot(index="period", columns="symbol", values=f)
        w.columns = [f"{f}@{c}" for c in w.columns]
        parts.append(w)
    return pd.concat(parts, axis=1).sort_index()


def _map_for(mapping: dict[str, tuple[str, str]]) -> dict:
    """{sym: (sic, desc)} → load_industry_map 的返回结构。"""
    return {"source": "test", "companies":
            {s: {"sic": v[0], "sic_description": v[1]} for s, v in mapping.items()}}


def _run_adapter(long: pd.DataFrame, industry_map: dict | None = None):
    adapter = FinancialAdapter()
    plan = adapter.plan("分析盈利能力与现金质量", None, None, long)
    if industry_map is not None:
        plan.parameters["industry_map"] = industry_map
    clean = CleanDataset(frame=_wide(long))
    extra = adapter.extra_metrics(clean, plan)
    return adapter, plan, clean, extra


def _median_row(rows, metric_id):
    hit = [r for r in rows if r.metric_id == metric_id]
    return hit[0] if hit else None


# ---------------------------------------------------------------- 负权益 caveat（#76 ③）

def test_negative_equity_members_are_flagged_in_group_caveats():
    """76-3：组内权益乘数 ≤ 0 的公司写进 data_caveats，并列出公司名。

    这类公司仍计入中位数（#75 只在结论层剔除），所以必须让读者看到样本构成。
    """
    symbols = [f"S{i:02d}" for i in range(20)]
    long = _panel(symbols)
    # 让两家的权益为负：负债 > 资产
    for sym in ("S03", "S11"):
        long.loc[long.symbol == sym, "total_liabilities"] = long.loc[long.symbol == sym, "total_assets"] * 1.5
        long.loc[long.symbol == sym, "total_equity"] = long.loc[long.symbol == sym, "total_assets"] * -0.5
    _, _, _, extra = _run_adapter(long, _map_for({s: ("3674", "半导体") for s in symbols}))
    block = industry_mod.summarize(extra.rows, _map_for({s: ("3674", "半导体") for s in symbols}))
    group = block["groups"][0]
    assert group["eligible"] is True
    assert group["negative_equity_tickers"] == ["S03", "S11"]
    assert len(group["data_caveats"]) == 1
    assert "S03" in group["data_caveats"][0] and "S11" in group["data_caveats"][0]
    assert "无经济含义" in group["data_caveats"][0]


def test_negative_equity_caveat_also_written_for_ineligible_group():
    """未达标组也要写 caveat：样本构成是事实，与够不够格算中位数无关。"""
    symbols = [f"T{i:02d}" for i in range(5)]
    long = _panel(symbols)
    long.loc[long.symbol == "T01", "total_liabilities"] = long.loc[long.symbol == "T01", "total_assets"] * 1.5
    long.loc[long.symbol == "T01", "total_equity"] = long.loc[long.symbol == "T01", "total_assets"] * -0.5
    mp = _map_for({s: ("3571", "电子计算机") for s in symbols})
    _, _, _, extra = _run_adapter(long, mp)
    block = industry_mod.summarize(extra.rows, mp)
    group = block["groups"][0]
    assert group["eligible"] is False
    assert group["medians"] == {}
    assert group["negative_equity_tickers"] == ["T01"]
    assert group["data_caveats"]


def test_group_without_negative_equity_has_empty_caveats():
    """干净样本不写 caveat（避免 caveat 变成噪音）。"""
    symbols = [f"C{i:02d}" for i in range(20)]
    long = _panel(symbols)
    mp = _map_for({s: ("7372", "软件") for s in symbols})
    _, _, _, extra = _run_adapter(long, mp)
    group = industry_mod.summarize(extra.rows, mp)["groups"][0]
    assert group["data_caveats"] == []
    assert "negative_equity_tickers" not in group


def test_report_renders_data_caveats_for_eligible_and_refused_groups():
    """76-3：报告行业小节渲染数据可信度 caveat，含未达标组。"""
    symbols = [f"R{i:02d}" for i in range(20)] + ["SMALL1", "SMALL2"]
    long = _panel(symbols)
    for sym in ("R05", "SMALL2"):
        long.loc[long.symbol == sym, "total_liabilities"] = long.loc[long.symbol == sym, "total_assets"] * 1.5
        long.loc[long.symbol == sym, "total_equity"] = long.loc[long.symbol == sym, "total_assets"] * -0.5
    mapping = {s: ("3674", "半导体") for s in symbols[:20]}
    mapping.update({"SMALL1": ("3571", "电子计算机"), "SMALL2": ("3571", "电子计算机")})
    mp = _map_for(mapping)
    _, _, _, extra = _run_adapter(long, mp)
    block = industry_mod.summarize(extra.rows, mp)
    lines: list[str] = []
    report_mod._append_industry(lines, extra.rows, block)
    text = "\n".join(lines)
    assert "**数据可信度**" in text
    assert "SIC 3674" in text and "R05" in text
    assert "SIC 3571" in text and "SMALL2" in text


# ---------------------------------------------------------------- load_industry_map

def test_load_industry_map_valid_and_rejects_bad_files(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"schema": 1, "companies": [
        {"symbol": "aaa", "sic": "3674", "sic_description": "Semis"},
        {"symbol": "BBB", "sic": "7372", "sic_description": "Software"},
    ]}), encoding="utf-8")
    m = industry_mod.load_industry_map(str(good))
    assert m["source"] == "good.json"
    assert m["companies"]["AAA"] == {"sic": "3674", "sic_description": "Semis"}
    assert m["companies"]["BBB"]["sic"] == "7372"

    with pytest.raises(industry_mod.IndustryMapError, match="不存在"):
        industry_mod.load_industry_map(str(tmp_path / "nope.json"))

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(industry_mod.IndustryMapError, match="JSON"):
        industry_mod.load_industry_map(str(bad_json))

    cases = {
        "schema": {"schema": 2, "companies": [{"symbol": "A", "sic": "3674"}]},
        "companies": {"schema": 1, "companies": []},
        "四位": {"schema": 1, "companies": [{"symbol": "A", "sic": "36"}]},
        "重复": {"schema": 1, "companies": [{"symbol": "A", "sic": "3674"},
                                            {"symbol": "a", "sic": "7372"}]},
        "symbol": {"schema": 1, "companies": [{"sic": "3674"}]},
    }
    for match, doc in cases.items():
        p = tmp_path / f"{match}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(industry_mod.IndustryMapError, match=match):
            industry_mod.load_industry_map(str(p))


# ---------------------------------------------------------------- 门槛：19 vs 20

def test_group_threshold_19_refused_20_allowed():
    syms19 = [f"C{i:02d}" for i in range(19)]
    long19 = _panel(syms19)
    _, _, _, extra19 = _run_adapter(long19, _map_for({s: ("3674", "Semis") for s in syms19}))
    block19 = industry_mod.summarize(extra19.rows, _map_for({s: ("3674", "Semis") for s in syms19}))
    g = block19["groups"][0]
    assert g["n_companies"] == 19 and g["eligible"] is False and g["medians"] == {}
    assert "n=19 < 20" in g["reason"]
    assert not [r for r in extra19.rows if r.metric_id.startswith("fin.industry_median.")]

    syms20 = [f"C{i:02d}" for i in range(20)]
    long20 = _panel(syms20)
    mp = _map_for({s: ("3674", "Semis") for s in syms20})
    adapter, plan, clean, extra20 = _run_adapter(long20, mp)
    block = industry_mod.summarize(extra20.rows, mp)
    g = block["groups"][0]
    assert g["n_companies"] == 20 and g["eligible"] is True and g["reason"] is None
    assert len(g["medians"]) == 10
    med_rows = [r for r in extra20.rows if r.metric_id.startswith("fin.industry_median.")]
    assert len(med_rows) == 10
    row = _median_row(extra20.rows, "fin.industry_median.net_margin@3674")
    assert row is not None and row.method == "industry_median" and row.group is None
    assert row.value == pytest.approx(g["medians"]["net_margin"]["value"], abs=1e-12)
    assert g["medians"]["net_margin"]["n"] == 20
    assert "SIC 3674" in row.name


def test_ratio_valid_count_below_20_is_refused_per_ratio():
    """组 20 家达标，但毛利率只有 14 家有值 → 毛利率中位数拒绝，其余 9 个照给。"""
    syms = [f"S{i:02d}" for i in range(20)]
    drop = tuple(syms[:6])
    long = _panel(syms, drop_gross_profit=drop)
    mp = _map_for({s: ("7372", "Software") for s in syms})
    _, _, _, extra = _run_adapter(long, mp)
    block = industry_mod.summarize(extra.rows, mp)
    g = block["groups"][0]
    assert g["eligible"] is True and g["n_companies"] == 20
    assert "gross_margin" not in g["medians"]
    assert "14" in g["ratio_notes"]["gross_margin"] and "< 20" in g["ratio_notes"]["gross_margin"]
    assert len(g["medians"]) == 9
    assert _median_row(extra.rows, "fin.industry_median.gross_margin@7372") is None
    assert _median_row(extra.rows, "fin.industry_median.net_margin@7372") is not None


def test_medians_recomputable_and_unmapped_symbols_reported():
    syms = [f"M{i:02d}" for i in range(20)] + ["ZZZ"]
    long = _panel(syms)
    mp = _map_for({s: ("3674", "Semis") for s in syms[:-1]})     # ZZZ 不在映射里
    _, _, _, extra = _run_adapter(long, mp)
    block = industry_mod.summarize(extra.rows, mp)
    assert block["unmapped_symbols"] == ["ZZZ"]
    assert block["missing_in_data"] == [] and block["tickers"] == 21
    g = block["groups"][0]
    assert g["n_companies"] == 20 and g["eligible"] is True

    # 用落盘的公司行值按 pandas groupby.median 独立复算 10 个中位数
    frame = pd.DataFrame([{"metric_id": r.metric_id, "group": r.group, "value": r.value}
                          for r in extra.rows if r.value is not None])
    frame = frame[frame.metric_id.str.startswith("fin.")].copy()
    frame["ratio"] = frame.metric_id.str.split("@").str[0]
    frame["ratio"] = frame["ratio"].str.replace("fin.", "", regex=False)
    frame = frame[frame.group.isin(syms[:-1]) & (frame.ratio.isin(industry_mod.MEDIAN_RATIOS))]
    piv = frame.pivot(index="group", columns="ratio", values="value")
    for key in industry_mod.MEDIAN_RATIOS:
        col = piv[key].dropna()
        med = float(col.median())
        assert g["medians"][key]["n"] == int(col.count())
        assert g["medians"][key]["value"] == pytest.approx(med, abs=1e-12), key
        row = _median_row(extra.rows, f"fin.industry_median.{key}@3674")
        assert row.value == pytest.approx(med, abs=1e-12), key


# ---------------------------------------------------------------- 报告与结论（直接调用，不起整条流水线）

def test_report_industry_table_lists_only_eligible_groups():
    syms = [f"M{i:02d}" for i in range(20)] + ["T0", "T1", "T2"]
    long = _panel(syms)
    mapping = {s: ("3674", "Semis") for s in syms[:20]}
    mapping.update({s: ("3571", "Computers") for s in ("T0", "T1", "T2")})
    mp = _map_for(mapping)
    adapter, plan, clean, extra = _run_adapter(long, mp)
    block = industry_mod.summarize(extra.rows, mp)
    lines: list[str] = []
    report_mod._append_industry(lines, extra.rows, block)
    text = "\n".join(lines)
    assert "### 行业对比（同行中位数）" in text
    assert "SIC 3674（20 家）" in text and "SIC 3571（" not in text.split("低于 20 家门槛")[0]
    assert "低于 20 家门槛、**不计算**同行中位数：SIC 3571 Computers（3 家）" in text
    assert "不是全行业分位" in text and "财季末不同" in text

    # 结论层：一条「行业对比」，数字与指标同源；未达标组只写家数、不给中位数
    ctx = ScenarioContext(clean, plan, extra, [], [], [], [], extra, None)  # type: ignore[arg-type]
    concls, evidences = adapter.conclusions(ctx)
    ind = next(c for c in concls if c.category == "行业对比")
    med_val = _median_row(extra.rows, "fin.industry_median.net_margin@3674").value
    assert f"{med_val:.1%}" in ind.text
    assert "SIC 3571（3 家）" in ind.text and "不计算" in ind.text
    assert "不是全行业分位" in (ind.limitations or "")
    ev = next(e for e in evidences if e.evidence_id in ind.evidence_ids[0:1] or e.claim == ind.text)
    assert "fin.industry_median.net_margin@3674" in ev.metric_ids


# ---------------------------------------------------------------- 端到端：映射读取、告警、失败与复现脚本

def _write_csv(tmp_path, syms, name="fin_ind.csv"):
    path = str(tmp_path / name)
    _panel(syms).to_csv(path, index=False)
    return path


def _write_map(tmp_path, mapping, name="map.json"):
    path = str(tmp_path / name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"schema": 1, "companies": [
            {"symbol": s, "sic": v[0], "sic_description": v[1]} for s, v in mapping.items()]}, fh)
    return path


def test_engine_end_to_end_small_multi_company(tmp_path):
    syms = ["A0", "A1", "A2", "B0"]
    csv_path = _write_csv(tmp_path, syms)
    mapping = {s: ("3674", "Semis") for s in ("A0", "A1", "A2")}
    mapping["B0"] = ("3571", "Computers")
    map_path = _write_map(tmp_path, mapping)

    req = AnalysisRequest(request_id="ind_e2e", input_path=csv_path, scene_id="financial",
                          question="分析盈利能力与现金质量", output_dir=str(tmp_path / "out"),
                          mode="pipeline", planner="rule", industry_map_path=map_path)
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    block = res.data["industry"]
    assert block["tickers"] == 4 and block["unmapped_symbols"] == []
    groups = {g["sic"]: g for g in block["groups"]}
    assert groups["3674"]["n_companies"] == 3 and groups["3674"]["eligible"] is False
    assert groups["3571"]["n_companies"] == 1 and "n=1 < 20" in groups["3571"]["reason"]
    # 两组都不足 20 → 没有任何中位数指标行
    assert not [r for r in res.data["scenario_metrics"]
                if r["metric_id"].startswith("fin.industry_median.")]
    cats = [c.category for c in res.conclusions]
    assert "行业对比" in cats
    ind = next(c for c in res.conclusions if c.category == "行业对比")
    assert "未计算样本内同行中位数" in ind.text and "SIC 3674（3 家）" in ind.text
    # 报告：行业小节存在，且没有把 3 家的中位数写出来
    report = open(next(a.path for a in res.artifacts if a.artifact_id == "art_report_md"),
                  encoding="utf-8").read()
    assert "### 行业对比（同行中位数）" in report
    assert "没有任何 SIC 组同时满足" in report
    assert "SIC 3674（3 家）" in report
    # 数据集与复现脚本：路径与映射都在，脚本带 --industry-map
    ds = res.datasets[0]
    assert ds["industry_map_path"] == map_path and ds["industry"]["min_group_size"] == 20
    script = open(next(a.path for a in res.artifacts if a.artifact_id == "art_script"),
                  encoding="utf-8").read()
    assert "--industry-map" in script and os.path.basename(map_path) in script
    # 不给映射的同一数据集：没有 industry 键与行业结论
    res2 = engine.run_analysis(AnalysisRequest(
        request_id="ind_off", input_path=csv_path, scene_id="financial",
        question="分析盈利能力与现金质量", output_dir=str(tmp_path / "out2"),
        mode="pipeline", planner="rule"), verbose=False)
    assert res2.status == "succeeded"
    assert "industry" not in res2.data
    assert "行业对比" not in [c.category for c in res2.conclusions]
    report2 = open(next(a.path for a in res2.artifacts if a.artifact_id == "art_report_md"),
                   encoding="utf-8").read()
    assert "### 行业对比" not in report2


def test_engine_unmapped_symbols_warn(tmp_path):
    syms = ["A0", "A1", "B0", "B1"]
    csv_path = _write_csv(tmp_path, syms)
    map_path = _write_map(tmp_path, {"A0": ("3674", "Semis"), "A1": ("3674", "Semis")})
    res = engine.run_analysis(AnalysisRequest(
        request_id="ind_unmapped", input_path=csv_path, scene_id="financial",
        question="分析盈利能力", output_dir=str(tmp_path / "out"),
        mode="pipeline", planner="rule", industry_map_path=map_path), verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["industry"]["unmapped_symbols"] == ["B0", "B1"]
    assert any("行业映射缺少 2 家公司" in w for w in res.warnings)


def test_engine_rejects_bad_map_and_wrong_scene(tmp_path):
    csv_path = _write_csv(tmp_path, ["A0", "A1"])
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": 1, "companies": [{"symbol": "A0", "sic": "xx"}]}', encoding="utf-8")
    res = engine.run_analysis(AnalysisRequest(
        request_id="ind_bad", input_path=csv_path, scene_id="financial",
        question="分析盈利能力", output_dir=str(tmp_path / "o1"), mode="pipeline",
        planner="rule", industry_map_path=str(bad)), verbose=False)
    assert res.status == "failed" and res.error.code == "INTERNAL_ERROR"
    assert res.error.details.get("reason") == "industry_map_invalid"

    missing = engine.run_analysis(AnalysisRequest(
        request_id="ind_missing", input_path=csv_path, scene_id="financial",
        question="分析盈利能力", output_dir=str(tmp_path / "o2"), mode="pipeline",
        planner="rule", industry_map_path=str(tmp_path / "nope.json")), verbose=False)
    assert missing.status == "failed"
    assert missing.error.details.get("reason") == "industry_map_invalid"

    map_path = _write_map(tmp_path, {"A0": ("3674", "Semis")})
    stock = engine.run_analysis(AnalysisRequest(
        request_id="ind_stock", input_path=FIX_STOCK, scene_id="stock",
        question="分析收益与回撤", output_dir=str(tmp_path / "o3"), mode="pipeline",
        planner="rule", industry_map_path=map_path), verbose=False)
    assert stock.status == "failed" and stock.error.code == "INTERNAL_ERROR"
    assert stock.error.details.get("reason") == "industry_map_scene_unsupported"
