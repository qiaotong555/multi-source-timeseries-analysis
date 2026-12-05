# -*- coding: utf-8 -*-
"""结论复核清单：每条检查都要能抓到它该抓的错误。

只测「正常结果通过」没有意义——一个永远返回通过的清单等于没做。
这里为每条检查构造一条**错误结论**，断言它被点名、级别正确。
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from mtsa.review import run_review


def _metric(mid: str, value: float) -> NS:
    return NS(metric_id=mid, value=value)


def _art(aid: str) -> NS:
    return NS(artifact_id=aid)


def _run(text: str, metrics: list[NS], *, category: str = "趋势",
         support: str = "supported", metric_ids: list[str] | None = None,
         artifact_ids: list[str] | None = None, artifacts: list[NS] | None = None,
         extra_conclusions: list | None = None) -> dict:
    ev = NS(evidence_id="ev_1", metric_ids=metric_ids or [], artifact_ids=artifact_ids or [])
    con = NS(conclusion_id="con_1", category=category, text=text,
             support=support, evidence_ids=["ev_1"])
    return run_review([con] + list(extra_conclusions or []), [ev], metrics,
                      artifacts if artifacts is not None else [])


def test_direction_mismatch_is_error():
    """正文写「上升」，tau 却是负的。"""
    out = _run("x：tau=-0.30，方向上升。",
               [_metric("ts.trend.mann_kendall_tau:x", -0.30)],
               metric_ids=["ts.trend.mann_kendall_tau:x"])
    assert out["passed"] is False
    assert out["checks"][0]["findings"][0]["check"] == "direction"


def test_direction_consistent_passes():
    out = _run("x：tau=+0.30，方向上升。",
               [_metric("ts.trend.mann_kendall_tau:x", 0.30)],
               metric_ids=["ts.trend.mann_kendall_tau:x"])
    assert out["passed"] is True


def test_significance_claim_without_p_is_error():
    out = _run("x：存在显著单调趋势，方向上升。",
               [_metric("ts.trend.mann_kendall_p:x", 0.20)],
               metric_ids=["ts.trend.mann_kendall_p:x"])
    assert out["passed"] is False
    assert any(f["check"] == "significance" for f in out["checks"][1]["findings"])


def test_negative_wording_is_not_treated_as_claim():
    """「未发现显著单调趋势」不能因为含「显著」二字被判成宣称。"""
    out = _run("x：p=0.60，未发现显著单调趋势。",
               [_metric("ts.trend.mann_kendall_p:x", 0.60)],
               metric_ids=["ts.trend.mann_kendall_p:x"])
    assert out["passed"] is True


def test_denial_with_significant_p_is_error():
    out = _run("x：p=0.001，未发现显著单调趋势。",
               [_metric("ts.trend.mann_kendall_p:x", 0.001)],
               metric_ids=["ts.trend.mann_kendall_p:x"])
    assert out["passed"] is False


def test_abstain_must_not_claim_discovery():
    out = _run("x：存在显著单调趋势。", [], support="abstain")
    assert out["passed"] is False
    assert any(f["check"] == "abstain" and f["severity"] == "error"
               for f in out["checks"][2]["findings"])


def test_abstain_without_explanation_is_warning_only():
    out = _run("x：结果不明确。", [], support="abstain")
    assert out["passed"] is True          # warn 不算失败
    assert out["warnings"] == 1


def test_dangling_metric_and_artifact_are_errors():
    out = _run("x：某结论。", [], metric_ids=["ts.missing:1"],
               artifact_ids=["art_fig_nope"], artifacts=[_art("art_fig_series")])
    assert out["passed"] is False
    details = [f["detail"] for f in out["checks"][3]["findings"]]
    assert any("不存在的指标" in d for d in details)
    assert any("不存在的产物" in d for d in details)


def test_duplicate_conclusion_is_warning():
    a = NS(conclusion_id="con_1", category="质量", text="同一句话。",
           support="supported", evidence_ids=[])
    b = NS(conclusion_id="con_2", category="质量", text="同一句话。",
           support="supported", evidence_ids=[])
    out = run_review([a, b], [], [], [])
    assert out["checks"][4]["findings"][0]["check"] == "duplicate"
    assert out["passed"] is True          # 重复只是提示


def test_clean_result_passes_with_all_checks_listed():
    out = _run("x：tau=0.5，p=0.001，存在显著单调趋势，方向上升。",
               [_metric("ts.trend.mann_kendall_tau:x", 0.5),
                _metric("ts.trend.mann_kendall_p:x", 0.001)],
               metric_ids=["ts.trend.mann_kendall_tau:x", "ts.trend.mann_kendall_p:x"])
    assert out["passed"] is True
    assert len(out["checks"]) == 5
    assert out["errors"] == 0 and out["warnings"] == 0
