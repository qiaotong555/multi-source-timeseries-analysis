# -*- coding: utf-8 -*-
"""财务报表场景：检测、计划边界、比率与红旗。

重点锁三件事：

1. 季度数据不选频谱/季节，并在 `not_supported` 里写明——否则报告会拿 40 个点
   去谈「季节强度」，比不写更糟；
2. 比率口径是 TTM：利润表/现金流最近 4 季求和，资产负债表最近 4 季均值；
3. 两条注入的红旗必须被规则抓到（WMT 应收、XOM 现金质量），而不是靠人看。
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

import mtsa.engine as engine
from mtsa.models import AnalysisRequest
from mtsa.scenarios.financial import FinancialAdapter
from mtsa.scenarios.stock import StockAdapter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures", "financial_us_v1.csv")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_csv(FIX)


def test_financial_scores_higher_than_stock(frame):
    fin = FinancialAdapter().detect(frame, None)
    stk = StockAdapter().detect(frame, None)
    assert fin >= 0.9
    assert fin > stk


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("fin")
    req = AnalysisRequest(request_id="fin", input_path=FIX,
                          scene_id="financial", question="分析盈利能力、成长性与现金质量",
                          output_dir=str(out), mode="pipeline", planner="rule")
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    return res


def test_plan_skips_spectrum_and_seasonal(result):
    plan = result.data["plan"]
    assert plan["scene_id"] == "financial"
    for off in ("spectrum", "seasonal", "anomaly", "changepoint"):
        assert off not in plan["analyses"]
    assert set(plan["not_supported"]) == {"spectrum", "seasonal", "anomaly", "changepoint"}
    assert len(plan["target_columns"]) >= 24


def _metric(result, mid):
    row = next(r for r in result.data["scenario_metrics"] if r["metric_id"] == mid)
    return row["value"]


def test_ttm_net_margin_matches_hand_calc(result):
    df = pd.read_csv(FIX)
    aapl = df[df.symbol == "AAPL"].sort_values("period").tail(4)
    expected = aapl["net_income"].sum() / aapl["revenue"].sum()
    assert _metric(result, "fin.net_margin@AAPL") == pytest.approx(expected, rel=1e-9)


def test_red_flags_are_detected(result):
    # WMT：应收 ramp 注入，TTM 平均应收的增速显著高于收入
    assert _metric(result, "fin.receivables_ttm_yoy@WMT") > 0.25
    assert _metric(result, "fin.receivables_gap@WMT") > 0.20
    # XOM：最后 4 季经营现金流被压到净利润的 45%
    assert _metric(result, "fin.ocf_to_net_income@XOM") < 0.6
    cats = {c.category for c in result.conclusions}
    assert "红旗" in cats
    assert "现金质量" in cats


def test_figures_and_conclusions(result):
    ids = {a.artifact_id for a in result.artifacts}
    assert "art_fig_fin_margin" in ids
    assert "art_fig_fin_roe" in ids
    assert len(result.conclusions) >= 5


def test_rule_hits_match_injected_flags(result):
    """两条注入的信号必须由编号判据抓到，而不是靠人读表格。"""
    from mtsa import rules as rules_mod

    hits = {(h["rule_id"], h["entity"]) for h in result.data["rule_hits"]}
    assert ("FIN-R001", "WMT") in hits          # 应收 ramp
    assert ("FIN-R002", "XOM") in hits          # 现金流被压
    assert result.data["rules"]["version"] == rules_mod.REGISTRY_VERSION
    # 关闭的判据要出现在快照里，否则读者以为「没查」就是不查
    assert "FIN-X001" in result.data["rules"]["disabled"]


def test_report_lists_rule_hits(result):
    import re

    path = next(a.path for a in result.artifacts if a.artifact_id == "art_report_md")
    report = open(path, encoding="utf-8").read()
    assert "判据命中（注册表 v" in report
    assert "FIN-R001" in report
    # 条数会随注册表变，别把 8 写死
    assert re.search(r"已执行 \d+ 条启用的判据，命中 \d+ 条", report)
    flag = next(c for c in result.conclusions if c.category == "红旗")
    assert "FIN-R001" in flag.text and "FIN-R002" in flag.text


def test_misaligned_fiscal_calendars_keep_gaps(tmp_path):
    """两家公司财季末日不同时，不能把对方的时点插值成自己的观测。

    这是合成夹具掩盖过的缺陷：生成器让六家公司共用同一串季度末日，
    透视后没有空档，插值不会发生。真实数据（9 月与 10 月混排）一旦插值，
    「最近 4 季求和」就变成「最近 4 个网格点求和」，TTM 全错。
    """
    rows = []
    aaa = ["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31",
           "2021-03-31", "2021-06-30", "2021-09-30", "2021-12-31"]
    bbb = ["2020-01-31", "2020-04-30", "2020-07-31", "2020-10-31",
           "2021-01-31", "2021-04-30", "2021-07-31", "2021-10-31"]
    for i, period in enumerate(aaa):
        rows.append({"period": period, "symbol": "AAA",
                     "revenue": 100.0 + 10 * i, "gross_profit": 40.0 + 4 * i,
                     "operating_income": 20.0 + 2 * i, "net_income": 10.0 + i,
                     "total_assets": 500.0, "total_liabilities": 200.0,
                     "total_equity": 300.0, "current_assets": 150.0,
                     "current_liabilities": 100.0, "inventory": 30.0,
                     "receivables": 20.0 + 2 * i, "operating_cash_flow": 12.0 + i,
                     "capex": 5.0})
    for i, period in enumerate(bbb):
        rows.append({"period": period, "symbol": "BBB",
                     "revenue": 200.0 + 5 * i, "gross_profit": 60.0 + 2 * i,
                     "operating_income": 30.0 + i, "net_income": 20.0 + i,
                     "total_assets": 800.0, "total_liabilities": 300.0,
                     "total_equity": 500.0, "current_assets": 240.0,
                     "current_liabilities": 120.0, "inventory": 50.0,
                     "receivables": 40.0 + i, "operating_cash_flow": 22.0 + i,
                     "capex": 8.0})
    path = os.path.join(str(tmp_path), "fin_misaligned.csv")
    pd.DataFrame(rows).to_csv(path, index=False)

    res = engine.run_analysis(AnalysisRequest(
        request_id="req_fin_mis", input_path=path, scene_id="financial",
        question="分析盈利与现金质量", seed=20260927,
        output_dir=os.path.join(str(tmp_path), "out")), verbose=False)
    assert res.status == "succeeded", res.error

    ops = [o["op"] for o in res.data["clean"]["operations"]]
    assert "keep_entity_gaps" in ops
    assert res.data["clean"]["imputed_cells"] == 0

    vals = {m["metric_id"]: m["value"] for m in res.data["scenario_metrics"]}
    # 8 个季度、收入 100..170：最近 4 季 = 140+150+160+170
    assert vals["fin.revenue_ttm@AAA"] == pytest.approx(620.0)
    assert vals["fin.revenue_ttm@BBB"] == pytest.approx(220 + 225 + 230 + 235)
    # 同比：620 / (100+110+120+130) - 1
    assert vals["fin.revenue_yoy@AAA"] == pytest.approx(620 / 460 - 1)


def test_short_history_marks_rules_as_not_evaluable(tmp_path):
    """季度不足 8 期时，应收 TTM 判据算不出来——必须写「未能评估」，不是「未命中」。"""
    df = pd.read_csv(FIX)
    short = df.groupby("symbol").tail(6)
    path = os.path.join(str(tmp_path), "fin_short.csv")
    short.to_csv(path, index=False)

    res = engine.run_analysis(AnalysisRequest(
        request_id="req_fin_short", input_path=path, scene_id="financial",
        question="分析盈利与现金质量", seed=20260927,
        output_dir=os.path.join(str(tmp_path), "out")), verbose=False)
    assert res.status == "succeeded", res.error

    skipped = {s["rule_id"] for s in res.data["rules"]["skipped"]}
    assert {"FIN-R001", "FIN-R007"} <= skipped

    abstain = [c for c in res.conclusions if c.support == "abstain"]
    assert abstain, "短历史数据应产出「证据不足」结论"
    flag = next(c for c in abstain if c.category == "判据适用性")
    assert "证据不足" in flag.text and "FIN-R001" in flag.text

    # 报告里也要写明「未能评估」，否则读者会把它当成「查过、没命中」
    report = next(a.path for a in res.artifacts if a.artifact_id == "art_report_md")
    text = open(report, encoding="utf-8").read()
    assert "条判据未能评估" in text
    assert "[判据适用性·证据不足]" in text
