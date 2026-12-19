# -*- coding: utf-8 -*-
"""财务扩样 P1（#73）与两项口径修正（#74 基准、#73 缺失窗口）。

锁五件事：

1. `fixtures/financial_av_v2.csv` = v1 六家 + 新增六家（12 家 × 81 季 = 972 行），
   v1 子集与 `financial_av_v1.csv` 逐格一致（v1 不动）；
2. 「上年同期」基准是**本公司自己的 t−4 季**，不是并集时间轴上的「往前 4 行」
   ——混合财季日历（9 月 vs 10 月）下两者不同（#74）；
3. 任一窗口内缺失的季度不许拿更早的季度凑数：应收前 4 季窗口缺 1 期时
   `receivables_ttm_yoy` / `receivables_gap` 为 None，且不触发 FIN-R001（#73）；
4. 12 家时报告第 5 节的明细表截断在 120 行，但「核心比率一览」列出全部 12 家；
5. 首屏结论的公司数是数出来的（12 家），不是写死的「六家」。
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

import mtsa.engine as engine
from mtsa.models import AnalysisRequest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures")
AV1 = os.path.join(FIX, "financial_av_v1.csv")
AV2 = os.path.join(FIX, "financial_av_v2.csv")
SYN = os.path.join(FIX, "financial_us_v1.csv")
QUESTION = "分析盈利能力、成长性与现金流质量，并检查财务红旗"
OLD6 = {"AAPL", "KO", "MSFT", "NVDA", "WMT", "XOM"}
NEW6 = {"ABT", "CAT", "HD", "HON", "JNJ", "LOW"}


def _run(path: str, out_dir: str, tag: str):
    res = engine.run_analysis(AnalysisRequest(
        request_id=tag, input_path=path, scene_id="financial", question=QUESTION,
        output_dir=out_dir, mode="pipeline", planner="rule"), verbose=False)
    assert res.status == "succeeded", res.error
    return res


def _row(result, mid):
    return next(r for r in result.data["scenario_metrics"] if r["metric_id"] == mid)


def test_v2_fixture_is_v1_plus_six_and_v1_untouched():
    v1 = pd.read_csv(AV1, dtype=str).sort_values(["symbol", "period"]).reset_index(drop=True)
    v2 = pd.read_csv(AV2, dtype=str).sort_values(["symbol", "period"]).reset_index(drop=True)
    assert set(v2["symbol"]) == OLD6 | NEW6
    assert not v2.duplicated(["symbol", "period"]).any()
    per = v2.groupby("symbol")["period"].agg(["count", "min", "max"])
    assert (per["count"] == 81).all()
    sub = v2[v2["symbol"].isin(OLD6)].reset_index(drop=True)
    assert sub.equals(v1), "v2 的 v1 子集与 v1 不一致——历史评估会失去可比性"


def test_mixed_calendar_baseline_uses_own_quarters(tmp_path):
    """混合日历（AAPL/KO 9 月、WMT 10 月）下，基准必须等于本公司 t−4 季。"""
    df = pd.read_csv(AV1)
    part = df[df["symbol"].isin(["AAPL", "KO", "WMT"])].groupby("symbol").tail(12)
    path = os.path.join(str(tmp_path), "mixed.csv")
    part.to_csv(path, index=False)
    res = _run(path, os.path.join(str(tmp_path), "out"), "mixed_base")
    aapl = pd.read_csv(path)
    aapl = aapl[aapl["symbol"] == "AAPL"].sort_values("period").reset_index(drop=True)
    cur = aapl.tail(4)
    prev = aapl.iloc[-8:-4]
    assert prev["period"].iloc[-1] == "2025-09-30"  # t−4 季 = 上年同期，不是并集轴上往前 4 行
    expect = prev["gross_profit"].sum() / prev["revenue"].sum()
    row = _row(res, "fin.gross_margin@AAPL")
    assert row["baseline"] == pytest.approx(expect, rel=1e-9)
    assert row["value"] == pytest.approx(cur["gross_profit"].sum() / cur["revenue"].sum(),
                                         rel=1e-9)


def test_incomplete_receivables_window_is_none_not_borrowed(tmp_path):
    """应收前 4 季窗口缺 1 期 → TTM 增速与 gap 为 None，FIN-R001 不命中。

    用合成夹具里注入过应收坡度的 WMT（末 12 季），外加一家占位公司凑成多实体
    ——单实体时列名不带 `@公司`，预处理会走单列插补，测不到财务场景的窗口规则。
    """
    df = pd.read_csv(SYN)
    wmt = df[df["symbol"] == "WMT"].sort_values("period").tail(12).reset_index(drop=True)
    dup = wmt.copy()
    dup["symbol"] = "PEER"
    pair = pd.concat([wmt, dup], ignore_index=True)
    base_path = os.path.join(str(tmp_path), "base.csv")
    pair.to_csv(base_path, index=False)
    base = _run(base_path, os.path.join(str(tmp_path), "out_base"), "rw_base")
    assert _row(base, "fin.receivables_gap@WMT")["value"] > 0.2, "对照组本身应触发 R001"
    base_hits = {(h["rule_id"], h["entity"]) for h in (base.data.get("rule_hits") or [])}
    assert ("FIN-R001", "WMT") in base_hits

    holed_pair = pair.copy()
    # 上年 TTM 窗口 = 本公司第 4..7 个季度（索引 4..7）；挖掉索引 5 这一期
    holed_pair.loc[(holed_pair["symbol"] == "WMT")
                   & (holed_pair["period"] == wmt.loc[5, "period"]), "receivables"] = float("nan")
    holed_path = os.path.join(str(tmp_path), "holed.csv")
    holed_pair.to_csv(holed_path, index=False)
    res = _run(holed_path, os.path.join(str(tmp_path), "out_holed"), "rw_holed")

    gap = _row(res, "fin.receivables_gap@WMT")
    assert gap["value"] is None and gap["baseline"] is None
    assert _row(res, "fin.receivables_ttm_yoy@WMT")["value"] is None
    # 单季同比只用到 t 与 t−4 两期，不受前一窗口缺失影响
    assert _row(res, "fin.receivables_yoy@WMT")["value"] is not None
    hits = {(h["rule_id"], h["entity"]) for h in (res.data.get("rule_hits") or [])}
    assert ("FIN-R001", "WMT") not in hits
    # 另一家（PEER）窗口完整，照常命中——挖洞只影响缺数的那家
    assert ("FIN-R001", "PEER") in hits


@pytest.fixture(scope="module")
def v2_result(tmp_path_factory):
    out = tmp_path_factory.mktemp("fin_v2")
    return _run(AV2, str(out), "fin_v2")


def test_report_core_ratio_matrix_lists_all_twelve(v2_result):
    report = next(a.path for a in v2_result.artifacts if a.artifact_id == "art_report_md")
    text = open(report, encoding="utf-8").read()
    assert "### 核心比率一览（全部公司）" in text
    assert "仅列出前 120 行；完整 324 行" in text
    block = text.split("### 核心比率一览（全部公司）", 1)[1].split("\n### ", 1)[0]
    header = block.split("\n\n", 2)[1]
    for sym in OLD6 | NEW6:
        assert f"| {sym} " in header or header.rstrip().endswith(f"{sym} |"), sym
    assert block.count("\n| ") >= 13  # 13 个核心比率各一行


def test_conclusion_count_and_low_hits(v2_result):
    margins = next(c for c in v2_result.conclusions if c.category == "盈利能力")
    assert margins.text.startswith("12 家公司 TTM 净利率中位数")
    hits = {(h["rule_id"], h["entity"]) for h in v2_result.data["rule_hits"]}
    # LOW 的应收前 4 季窗口缺失 → 不产出 gap、不命中 R001；负净资产仍会被 R004 命中
    assert ("FIN-R001", "LOW") not in hits
    assert _row(v2_result, "fin.receivables_gap@LOW")["value"] is None
    assert ("FIN-R004", "LOW") in hits


def test_rule_eval_registers_v2_as_new_dataset():
    os.environ.setdefault("PYTHONPATH", "src")
    import importlib
    import sys
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    rule_eval = importlib.import_module("evals.rule_eval")
    names = {d[0]: d[1] for d in rule_eval.DATASETS}
    assert names.get("av") == "financial_av_v1.csv"  # v1 保留不动
    assert names.get("av_v2") == "financial_av_v2.csv"  # v2 新增而非替换
