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
    assert "spectrum" not in plan["analyses"]
    assert "seasonal" not in plan["analyses"]
    assert set(plan["not_supported"]) == {"spectrum", "seasonal"}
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
    # WMT：应收 ramp 注入，应收增速显著高于收入
    assert _metric(result, "fin.receivables_gap@WMT") > 0.15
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
