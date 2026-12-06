# -*- coding: utf-8 -*-
"""财务比率的同比基准（W4）。

锁四件事：

1. 基准是**同一公式在 t−4 季重算**，不是拿本期值减某个分量；
2. 只有方向明确的比率才给 `beats_baseline`，中性指标（权益乘数、增速、杜邦分解）为 null；
3. 历史不足 8 季时不给基准，也不用上期值或 0 顶替；
4. 报告里的「比率同比」表与结论层的数字同源。
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

import mtsa.engine as engine
from mtsa.models import AnalysisRequest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures", "financial_us_v1.csv")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_csv(FIX)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("fin_base")
    req = AnalysisRequest(request_id="fin_base", input_path=FIX, scene_id="financial",
                          question="分析盈利能力、成长性与现金质量",
                          output_dir=str(out), mode="pipeline", planner="rule")
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    return res


def _row(result, mid):
    return next(r for r in result.data["scenario_metrics"] if r["metric_id"] == mid)


def test_baseline_is_recomputed_on_truncated_history(result, frame):
    aapl = frame[frame.symbol == "AAPL"].sort_values("period")
    cur = aapl.gross_profit.tail(4).sum() / aapl.revenue.tail(4).sum()
    prev = aapl.gross_profit.iloc[:-4].tail(4).sum() / aapl.revenue.iloc[:-4].tail(4).sum()

    row = _row(result, "fin.gross_margin@AAPL")
    assert row["value"] == pytest.approx(cur, rel=1e-9)
    assert row["baseline"] == pytest.approx(prev, rel=1e-9)
    assert row["baseline_note"] == "上年同期"
    assert row["direction"] == "higher_better"
    assert row["beats_baseline"] is (row["value"] > row["baseline"])
    assert row["baseline_delta"] == pytest.approx(row["value"] - row["baseline"], rel=1e-12)


def test_lower_is_better_direction(result):
    row = _row(result, "fin.debt_to_assets@AAPL")
    assert row["direction"] == "lower_better"
    assert row["beats_baseline"] is (row["value"] < row["baseline"])


def test_neutral_ratios_have_no_verdict(result):
    # 增速、杠杆、资本开支强度、杜邦分解：没有行业基准可判优劣，不给方向。
    for mid in ("fin.revenue_yoy@AAPL", "fin.equity_multiplier@AAPL",
                "fin.dupont_roe@AAPL", "fin.capex_to_revenue@AAPL"):
        row = _row(result, mid)
        assert row["direction"] is None, mid
        assert row["beats_baseline"] is None, mid
        assert row["baseline"] is not None, mid


def test_short_history_gives_no_baseline(tmp_path, frame):
    short = frame.groupby("symbol").tail(6)
    path = os.path.join(str(tmp_path), "short.csv")
    short.to_csv(path, index=False)
    res = engine.run_analysis(AnalysisRequest(
        request_id="short_base", input_path=path, scene_id="financial",
        question="分析盈利能力", output_dir=os.path.join(str(tmp_path), "out"),
        mode="pipeline", planner="rule"), verbose=False)
    assert res.status == "succeeded", res.error
    row = _row(res, "fin.gross_margin@AAPL")
    assert row["value"] is not None
    assert row["baseline"] is None
    assert row["beats_baseline"] is None
    assert row["baseline_delta"] is None


def test_report_table_and_conclusion_agree(result):
    rows = [r for r in result.data["scenario_metrics"]
            if r["direction"] and r["baseline"] is not None]
    n = len(rows)
    improved = sum(1 for r in rows if r["beats_baseline"])

    report = next(a.path for a in result.artifacts if a.artifact_id == "art_report_md")
    text = open(report, encoding="utf-8").read()
    assert "### 比率同比（基准＝上年同期）" in text
    assert f"{n} 项比率中，{improved} 项较上年同期改善" in text

    concl = next(c for c in result.conclusions if c.category == "同比")
    assert f"{n} 项「公司×比率」组合中 {improved} 项改善" in concl.text
    assert "不表示幅度显著" in concl.text or "不表示幅度显著" in (concl.limitations or "")
