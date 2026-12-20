# -*- coding: utf-8 -*-
"""扩样暴露的财务场景旧假设（#75）：财历不一致的同比基准、缺失对齐、文案与宽表。

1. **同比基准/归因错位（W4 缺陷）**：多公司财历不同 → 宽表索引是各公司财季末并集，
   `df.iloc[:-4]` 切的是全表行而不是该公司的 4 个季度，基准退化为本期值（delta 恒 0）。
   原来 6 家夹具共用同一串季度末日，掩盖了它。
2. **缺失跨季拼窗**：`dropna().tail(4)` 在列内缺一期时会拿 5 个季度凑 4 个数；改为按位置
   要求最近 k 期完整，缺就 null。
3. **写死的文案**：「六家公司」与实际家数无关；「每家公司 N 个季度」写的是最大值。
4. **宽表**：公司数 >12 时比率同比矩阵不再逐公司展开。
5. **负净资产**：ROE 与三项效应在权益乘数 ≤0 时无经济含义，不参与「变化最大」选取。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

import mtsa.engine as engine
import mtsa.report as report_mod
from mtsa.models import AnalysisRequest, MetricRow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FIELDS = ["revenue", "gross_profit", "operating_income", "net_income", "total_assets",
          "total_liabilities", "total_equity", "current_assets", "current_liabilities",
          "inventory", "receivables", "operating_cash_flow", "capex"]

AAA_PERIODS = ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31",
               "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
               "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31"]
BBB_PERIODS = ["2022-01-31", "2022-04-30", "2022-07-31", "2022-10-31",
               "2023-01-31", "2023-04-30", "2023-07-31", "2023-10-31",
               "2024-01-31", "2024-04-30", "2024-07-31", "2024-10-31"]


def _row(sym, period, t, i=0, equity=None):
    rev = 100.0 * (1 + 0.05 * i) * (1.04 ** t)
    ni = rev * (0.08 + 0.01 * t)          # 净利率逐季上升 → 本期与上年同期必不相等
    eq = 120.0 if equity is None else equity
    assets = 200.0 if equity is None else equity + 100.0
    return {
        "period": period, "symbol": sym, "revenue": rev, "gross_profit": rev * 0.4,
        "operating_income": rev * 0.2, "net_income": ni, "total_assets": assets,
        "total_liabilities": assets - eq, "total_equity": eq,
        "current_assets": 80.0, "current_liabilities": 40.0, "inventory": 10.0,
        "receivables": 15.0, "operating_cash_flow": ni * 1.1, "capex": 5.0,
    }


def _misaligned():
    rows = [_row("AAA", p, t, 0) for t, p in enumerate(AAA_PERIODS)]
    rows += [_row("BBB", p, t, 1) for t, p in enumerate(BBB_PERIODS)]
    return pd.DataFrame(rows)


def _run(tmp_path, df, name="fin.csv", req_id="align", **kw):
    path = os.path.join(str(tmp_path), name)
    df.to_csv(path, index=False)
    return engine.run_analysis(AnalysisRequest(
        request_id=req_id, input_path=path, scene_id="financial",
        question="分析盈利能力与成长性", output_dir=os.path.join(str(tmp_path), "out_" + req_id),
        mode="pipeline", planner="rule", **kw), verbose=False)


def _metrics(res):
    return {r["metric_id"]: r for r in res.data["scenario_metrics"]}


# ---------------------------------------------------------------- F1 财历不一致的基准

def test_baseline_and_attribution_survive_misaligned_calendars(tmp_path):
    df = _misaligned()
    res = _run(tmp_path, df)
    assert res.status == "succeeded", res.error
    m = _metrics(res)

    for sym, periods in (("AAA", AAA_PERIODS), ("BBB", BBB_PERIODS)):
        sub = df[df.symbol == sym].sort_values("period")
        cur = sub.net_income.tail(4).sum() / sub.revenue.tail(4).sum()
        prev = sub.net_income.iloc[-8:-4].sum() / sub.revenue.iloc[-8:-4].sum()
        row = m[f"fin.net_margin@{sym}"]
        assert row["value"] == pytest.approx(cur, rel=1e-12)
        assert row["baseline"] == pytest.approx(prev, rel=1e-12)
        assert row["baseline_delta"] == pytest.approx(cur - prev, abs=1e-12)
        assert abs(row["baseline_delta"]) > 1e-4          # 修复前这里恒为 0.0
        assert row["beats_baseline"] is bool(cur > prev)
        # 归因同样不能拿错 4 季：delta = 本期 − 上年同期
        d = m[f"fin.roe_delta@{sym}"]
        roe_cur = sub.net_income.tail(4).sum() / sub.total_equity.tail(4).mean()
        roe_prev = sub.net_income.iloc[-8:-4].sum() / sub.total_equity.iloc[-8:-4].mean()
        assert d["value"] == pytest.approx(roe_cur - roe_prev, abs=1e-12)
        assert abs(d["value"]) > 1e-4
    # 结论层的「同比」条数：2 家 × 10 个有方向比率（毛利率等全部可算）
    conclusive = next(c for c in res.conclusions if c.category == "同比")
    assert "20 项「公司×比率」组合" in conclusive.text
    assert "改善最多的是" in conclusive.text


# ---------------------------------------------------------------- F2 缺失对齐

def test_internal_missing_value_produces_null_instead_of_spanning_five_quarters(tmp_path):
    df = _misaligned()
    # AAA 的倒数第 3 个季度收入缺失：最近 4 个季度不完整 → TTM 类比率全部 null
    mask = (df.symbol == "AAA") & (df.period == "2024-06-30")
    df.loc[mask, "revenue"] = np.nan
    # AAA 最新一季的流动资产缺失 → 流动比率取最新一期，不能用上一季顶替
    df.loc[(df.symbol == "AAA") & (df.period == "2024-12-31"), "current_assets"] = np.nan
    res = _run(tmp_path, df, name="gap.csv", req_id="gap")
    assert res.status == "succeeded", res.error
    m = _metrics(res)
    assert m["fin.revenue_ttm@AAA"]["value"] is None
    assert m["fin.net_margin@AAA"]["value"] is None
    assert m["fin.gross_margin@AAA"]["value"] is None
    assert m["fin.revenue_yoy@AAA"]["value"] is None
    assert m["fin.current_ratio@AAA"]["value"] is None
    # 不受影响的公司与指标照常
    assert m["fin.net_margin@BBB"]["value"] is not None
    assert m["fin.revenue_ttm@AAA"]["baseline"] is None


# ---------------------------------------------------------------- F3 文案

def test_company_count_and_quarter_span_are_dynamic(tmp_path):
    df = _misaligned()
    res = _run(tmp_path, df)
    profit = next(c for c in res.conclusions if c.category == "盈利能力")
    assert profit.text.startswith("2 家公司 TTM 净利率中位数")
    assert "六家" not in profit.text
    scope = next(c for c in res.conclusions if c.category == "数据口径")
    assert "每家公司 12 个季度（2 家）" in scope.text

    # 季度数不一致时给区间，而不是拿最大值说「每家公司 11 个季度」
    df2 = df[~((df.symbol == "BBB") & (df.period == "2024-10-31"))]
    res2 = _run(tmp_path, df2, name="uneven.csv", req_id="uneven")
    scope2 = next(c for c in res2.conclusions if c.category == "数据口径")
    assert "每家公司 11–12 个季度（2 家）" in scope2.text


# ---------------------------------------------------------------- F4 宽表

def _baseline_rows(n):
    rows = []
    for i in range(n):
        rows.append(MetricRow(
            metric_id=f"fin.net_margin@E{i:02d}", name="净利率", column="revenue",
            group=f"E{i:02d}", value=0.20, method="ttm_ratio", formula="x",
            baseline=0.18, baseline_note="上年同期", direction="higher_better",
            beats_baseline=(i % 2 == 0), baseline_delta=0.02 if i % 2 == 0 else -0.02))
    return rows


def test_ratio_baseline_matrix_collapses_above_twelve_companies():
    lines: list[str] = []
    report_mod._append_ratio_baseline(lines, _baseline_rows(13))
    text = "\n".join(lines)
    assert "公司数 13 > 12" in text and "不逐公司展开矩阵" in text
    assert "| 指标 | 有基准公司数 | 改善 | 恶化 |" in text
    assert "| 净利率（fin.net_margin） | 13 | 7 | 6 |" in text
    assert "E00" not in text                       # 不再列公司列
    assert "scenario_metrics.csv" in text

    lines12: list[str] = []
    report_mod._append_ratio_baseline(lines12, _baseline_rows(12))
    text12 = "\n".join(lines12)
    assert "不逐公司展开矩阵" not in text12
    assert "| 指标 | E00 |" in text12 and "E11" in text12


# ---------------------------------------------------------------- F5 负净资产

def test_negative_equity_company_not_picked_as_largest_roe_change(tmp_path):
    aaa = [_row("AAA", p, t, 0) for t, p in enumerate(AAA_PERIODS)]
    # NEG：最近 4 季权益从 -10 变成 -50（越负），ROE 由 -0.9 变到 -0.2，|Δ| 远大于 AAA
    neg = []
    for t, p in enumerate(AAA_PERIODS):
        eq = -10.0 if t < 8 else -50.0
        neg.append(_row("NEG", p, t, 3, equity=eq))
    df = pd.DataFrame(aaa + neg)
    res = _run(tmp_path, df, name="neg.csv", req_id="neg")
    assert res.status == "succeeded", res.error
    m = _metrics(res)
    assert m["fin.roe@NEG"]["value"] < 0 and m["fin.equity_multiplier@NEG"]["value"] < 0
    attr = next(c for c in res.conclusions if c.category == "归因")
    assert "ROE 变化最大的是 AAA" in attr.text
    assert "NEG" not in attr.text.split("ROE 变化最大的是")[1].split("。")[0]
    assert "1 家（NEG）" in attr.text and "净资产为负" in attr.text
    # 数值仍在指标表里（没有被删掉，只是不参与极值选取）
    assert m["fin.roe_delta@NEG"]["value"] is not None
