# -*- coding: utf-8 -*-
"""结论级异常收敛（改进 1）：检测器给全量，报告只写每列前 k。

这里锁四件事：

1. 收敛按「列内 |Z| 排序」取前 k，且保持时间顺序；
2. `top_k <= 0` 原样返回（旧行为可复现）；
3. 引擎落盘时两套并存：`data.anomalies` 全量、`data.conclusion_anomalies` 收敛后；
4. 报告第 8 节在发生收敛时，标题与脚注都要说明「候选数 ≠ 列出数」——
   否则读者会把 3 个当成全部检出。
"""
from __future__ import annotations

import os

import mtsa.engine as engine
from mtsa.anomaly import converge_anomalies
from mtsa.models import AnalysisRequest, AnomalyPoint

FIX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures")


def _pt(col: str, idx: int, score: float) -> AnomalyPoint:
    return AnomalyPoint(timestamp=f"2024-01-01 {idx:02d}:00:00", index=idx, column=col,
                        value=1.0, score=score, method="test")


def test_keeps_top_k_per_column_in_time_order():
    # index 是行号（全局唯一），不是列内序号
    pts = [_pt("a", 1, 9.0), _pt("a", 2, 12.0), _pt("a", 3, 10.0),
           _pt("b", 4, 8.0), _pt("b", 5, 20.0)]
    got = converge_anomalies(pts, 2)
    # a 列取分最高的 index 2 (12.0) 与 3 (10.0)；b 列两个都要（不足 k）
    assert [(p.column, p.index) for p in got] == [("a", 2), ("a", 3), ("b", 4), ("b", 5)]
    # 保持时间顺序：按 index 递增
    assert [p.index for p in got] == sorted(p.index for p in got)


def test_zero_or_negative_k_is_passthrough():
    pts = [_pt("a", 1, 9.0), _pt("a", 2, 3.0)]
    assert converge_anomalies(pts, 0) == pts
    assert converge_anomalies(pts, -1) == pts


def test_engine_writes_both_sets(tmp_path):
    req = AnalysisRequest(request_id="conv", input_path=os.path.join(FIX, "weather_short_v1.csv"),
                          scene_id="weather", question="分析这份数据的趋势、季节性和异常点",
                          output_dir=str(tmp_path), mode="pipeline", planner="rule")
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error

    full = res.data["anomalies"]
    conv = res.data["conclusion_anomalies"]
    k = res.data["conclusion_top_k"]
    assert k == 8
    assert len(conv) <= len(full)
    # 每列不超过 k 个，且收敛集是全量的子集（按 列+时间 比较）
    per_col: dict[str, int] = {}
    for a in conv:
        per_col[a["column"]] = per_col.get(a["column"], 0) + 1
    assert per_col and max(per_col.values()) <= k
    key = lambda a: (a["column"], a["timestamp"])
    assert {key(a) for a in conv} <= {key(a) for a in full}


def test_report_states_candidates_vs_listed(tmp_path):
    req = AnalysisRequest(request_id="conv2", input_path=os.path.join(FIX, "weather_short_v1.csv"),
                          scene_id="weather", question="分析温度的趋势、季节性和异常点",
                          output_dir=str(tmp_path), mode="pipeline", planner="rule")
    res = engine.run_analysis(req, verbose=False)
    report = next(a.path for a in res.artifacts if a.kind == "report_md")
    md = open(report, encoding="utf-8").read()
    if len(res.data["conclusion_anomalies"]) < len(res.data["anomalies"]):
        assert "个候选，报告列出" in md
        assert "收敛规则" in md
    else:
        assert "异常点" in md
