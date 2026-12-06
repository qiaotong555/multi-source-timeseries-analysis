# -*- coding: utf-8 -*-
"""财务变化归因（W5）：杜邦三因子与净利润两因子。

锁四件事：

1. 效应与 pandas 独立复算一致——分解是恒等式，不是另一套公式；
2. 残差为 0（≤1e-9），证明没有漏项；
3. 不足 8 季不产出归因行，不用 0 或上期值顶替；
4. 报告表与结论层的数字来自同一批指标行，主导项按绝对值取。
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

import mtsa.engine as engine
from mtsa.models import AnalysisRequest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures", "financial_us_v1.csv")

LABELS = {"margin": "净利率", "turnover": "周转", "leverage": "杠杆"}


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_csv(FIX)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("fin_attr")
    req = AnalysisRequest(request_id="fin_attr", input_path=FIX, scene_id="financial",
                          question="分析盈利能力、成长性与现金质量",
                          output_dir=str(out), mode="pipeline", planner="rule")
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    return res


def _row(result, mid):
    return next(r for r in result.data["scenario_metrics"] if r["metric_id"] == mid)


def _components(sub: pd.DataFrame):
    """与适配器同口径：流量类最近 4 季求和，存量类最近 4 季均值。"""
    rev = sub.revenue.tail(4).sum()
    ni = sub.net_income.tail(4).sum()
    assets = sub.total_assets.tail(4).mean()
    equity = sub.total_equity.tail(4).mean()
    return ni / rev, rev / assets, assets / equity, ni / equity


def test_roe_attribution_matches_hand_calc(result, frame):
    aapl = frame[frame.symbol == "AAPL"].sort_values("period").reset_index(drop=True)
    m1, t1, e1, roe1 = _components(aapl)
    m0, t0, e0, roe0 = _components(aapl.iloc[:-4])
    expected = {
        "fin.roe_delta": roe1 - roe0,
        "fin.roe_attr_margin": (m1 - m0) * t0 * e0,
        "fin.roe_attr_turnover": m1 * (t1 - t0) * e0,
        "fin.roe_attr_leverage": m1 * t1 * (e1 - e0),
    }
    for mid, want in expected.items():
        got = _row(result, f"{mid}@AAPL")["value"]
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12), mid


def test_roe_delta_equals_value_minus_baseline(result):
    row = _row(result, "fin.roe@AAPL")
    delta = _row(result, "fin.roe_delta@AAPL")["value"]
    assert delta == pytest.approx(row["value"] - row["baseline"], rel=1e-12)


def test_residuals_are_zero_for_all_companies(result):
    roe = [r for r in result.data["scenario_metrics"]
           if r["metric_id"].startswith("fin.roe_attr_residual@")]
    ni = [r for r in result.data["scenario_metrics"]
          if r["metric_id"].startswith("fin.ni_attr_residual@")]
    assert len(roe) == 6 and len(ni) == 6
    for r in roe + ni:
        assert abs(r["value"]) <= 1e-9, (r["metric_id"], r["value"])


def test_ni_attribution_matches_hand_calc(result, frame):
    aapl = frame[frame.symbol == "AAPL"].sort_values("period").reset_index(drop=True)

    def parts(sub):
        rev = sub.revenue.tail(4).sum()
        ni = sub.net_income.tail(4).sum()
        return rev, ni, ni / rev

    r1, n1, m1 = parts(aapl)
    r0, n0, m0 = parts(aapl.iloc[:-4])
    assert _row(result, "fin.ni_delta@AAPL")["value"] == pytest.approx(n1 - n0, rel=1e-9)
    assert _row(result, "fin.ni_attr_revenue@AAPL")["value"] == pytest.approx(
        (r1 - r0) * m0, rel=1e-9)
    assert _row(result, "fin.ni_attr_margin@AAPL")["value"] == pytest.approx(
        r1 * (m1 - m0), rel=1e-9)


def test_short_history_has_no_attribution(tmp_path, frame):
    short = frame.groupby("symbol").tail(6)
    path = os.path.join(str(tmp_path), "short.csv")
    short.to_csv(path, index=False)
    res = engine.run_analysis(AnalysisRequest(
        request_id="short_attr", input_path=path, scene_id="financial",
        question="分析盈利能力", output_dir=os.path.join(str(tmp_path), "out"),
        mode="pipeline", planner="rule"), verbose=False)
    assert res.status == "succeeded", res.error
    assert not [r for r in res.data["scenario_metrics"]
                if r["metric_id"].startswith(("fin.roe_attr_", "fin.ni_attr_"))]


def test_report_tables_and_conclusion_agree(result):
    rows = {r["metric_id"]: r for r in result.data["scenario_metrics"]}
    deltas = {m.split("@")[1]: r["value"] for m, r in rows.items()
              if m.startswith("fin.roe_delta@")}
    top = max(deltas, key=lambda g: abs(deltas[g]))
    eff = {k: rows[f"fin.roe_attr_{k}@{top}"]["value"]
           for k in ("margin", "turnover", "leverage")}
    dom = LABELS[max(eff, key=lambda k: abs(eff[k]))]

    report = next(a.path for a in result.artifacts if a.artifact_id == "art_report_md")
    text = open(report, encoding="utf-8").read()
    assert "### 变化归因（同比）" in text
    assert "| 公司 | ROE 变化 |" in text and "| 公司 | 净利润变化 |" in text
    # 每家公司两行：ROE 表 + 净利润表
    assert text.count(f"\n| {top} |") >= 2

    concl = next(c for c in result.conclusions if c.category == "归因")
    assert top in concl.text and dom in concl.text
    assert "个百分点" in concl.text
    assert "恒等分解" in (concl.limitations or "") or "不是因果" in (concl.limitations or "")
