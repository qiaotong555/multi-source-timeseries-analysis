# -*- coding: utf-8 -*-
"""判据注册表：编号唯一、阈值边界、场景隔离、文档不过期。

这些测试防的不是「函数写错」，而是「规则表被悄悄改动」：
阈值改了却忘了升版本、文档没重新生成、关闭的规则又偷偷启用——
三种事故在报告里都表现为「结论与判据对不上」，而且很难在事后发现。
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from mtsa import rules as rules_mod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "doc", "判据注册表.md")


def _row(mid: str, value, group: str = ""):
    return SimpleNamespace(metric_id=mid, value=value, group=group)


# ---------------------------------------------------------------- 注册表本身

def test_rule_ids_are_unique():
    ids = [r.rule_id for r in rules_mod.REGISTRY]
    dup = {i for i in ids if ids.count(i) > 1}
    assert not dup, f"重复编号：{dup}"


def test_disabled_rules_must_explain_themselves():
    for rule in rules_mod.REGISTRY:
        if not rule.enabled:
            assert rule.disabled_reason.strip(), f"{rule.rule_id} 关闭但没有写原因"


def test_enabled_rules_have_rationale():
    """阈值是经验线，必须写清来路——否则读的人会以为它经过校准。"""
    for rule in rules_mod.REGISTRY:
        if rule.enabled:
            assert rule.rationale.strip(), f"{rule.rule_id} 缺少阈值依据"


def test_financial_rules_hang_on_financial_metrics():
    """规则只能挂在财务指标族上；前缀写错会让规则永远不命中，且不会报错。"""
    for rule in rules_mod.FINANCIAL_RULES:
        assert rule.metric.startswith("fin."), rule.rule_id


def test_invalid_rule_is_rejected():
    with pytest.raises(ValueError):
        rules_mod.Rule("X", "n", "financial", "c", "high", "fin.x@*", "between", 1.0)
    with pytest.raises(ValueError):
        rules_mod.Rule("X", "n", "financial", "c", "urgent", "fin.x@*", "gt", 1.0)
    with pytest.raises(ValueError):
        rules_mod.Rule("X", "n", "financial", "c", "high", "fin.x@*", "gt", 1.0, enabled=False)


# ---------------------------------------------------------------- 求值

def test_threshold_boundary_is_strict():
    """`gt 0.20` 在 0.20 上不命中：等于阈值不是「高于」。"""
    metrics = [_row("fin.receivables_gap@A", 0.20), _row("fin.receivables_gap@B", 0.2001)]
    hits = rules_mod.evaluate("financial", metrics)
    assert [h.entity for h in hits if h.rule_id == "FIN-R001"] == ["B"]


def test_lt_is_strict_too():
    metrics = [_row("fin.ocf_to_net_income@A", 0.80), _row("fin.ocf_to_net_income@B", 0.79)]
    hits = rules_mod.evaluate("financial", metrics)
    assert [h.entity for h in hits if h.rule_id == "FIN-R002"] == ["B"]


def test_none_values_are_skipped():
    metrics = [_row("fin.net_margin@A", None), _row("fin.net_margin@B", -0.01)]
    hits = rules_mod.evaluate("financial", metrics)
    assert [h.entity for h in hits if h.rule_id == "FIN-R003"] == ["B"]


def test_wildcard_expands_per_entity():
    metrics = [_row("fin.current_ratio@A", 0.9, "A"), _row("fin.current_ratio@B", 0.8, "B"),
               _row("fin.current_ratio@C", 1.2, "C")]
    hits = [h for h in rules_mod.evaluate("financial", metrics) if h.rule_id == "FIN-R005"]
    assert [(h.entity, round(h.value, 2)) for h in hits] == [("A", 0.9), ("B", 0.8)]


def test_exact_metric_does_not_match_siblings():
    rule = rules_mod.Rule("T-1", "t", "financial", "c", "high",
                          "fin.current_ratio", "lt", 1.0)
    metrics = [_row("fin.current_ratio@A", 0.5)]
    assert rules_mod.evaluate("financial", metrics, rules=[rule]) == []


def test_disabled_rules_are_not_evaluated():
    metrics = [_row("fin.current_ratio@A", 0.5)]
    rule = rules_mod.Rule("T-2", "t", "financial", "c", "high", "fin.current_ratio@*",
                          "lt", 1.0, enabled=False, disabled_reason="测试")
    assert rules_mod.evaluate("financial", metrics, rules=[rule]) == []


def test_scene_gating():
    """财务判据不能在天气场景里跑，哪怕指标名对得上。"""
    metrics = [_row("fin.current_ratio@A", 0.5)]
    assert rules_mod.evaluate("weather", metrics) == []


def test_hits_sorted_by_severity():
    metrics = [_row("fin.current_ratio@A", 0.5),      # medium
               _row("fin.net_margin@B", -0.2)]        # high
    hits = rules_mod.evaluate("financial", metrics)
    assert [h.severity for h in hits][0] == "high"


def test_fingerprint_tracks_content_changes():
    """指纹必须自动跟着阈值走——人工版本号靠不住。"""
    from dataclasses import replace

    base = rules_mod.get("FIN-R001")
    assert replace(base, threshold=0.16).fingerprint != base.fingerprint
    assert replace(base, op="ge").fingerprint != base.fingerprint
    assert replace(base).fingerprint == base.fingerprint


def test_describe_is_traceable():
    """命中描述必须带编号与阈值，读者能据此回到第 5 节。"""
    hits = rules_mod.evaluate("financial", [_row("fin.receivables_gap@WMT", 0.272, "WMT")])
    text = hits[0].describe()
    assert "FIN-R001" in text and "27.2%" in text and "20.0%" in text


# ---------------------------------------------------------------- 文档

def test_doc_is_up_to_date():
    """判据表是生成的：改了规则不重新生成，这里就红。"""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from gen_rule_doc import render_doc

    assert os.path.exists(DOC), "doc/判据注册表.md 不存在"
    with open(DOC, encoding="utf-8") as fh:
        current = fh.read()
    assert current == render_doc(), "判据表已过期，运行 python scripts/gen_rule_doc.py"


def test_doc_has_no_bare_angle_bracket():
    """md 源稿禁止裸尖括号：会破坏渲染。"""
    with open(DOC, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            body = line.lstrip(">").strip()
            assert "<" not in body and ">" not in body, f"第 {lineno} 行有裸尖括号"


def test_evaluate_detailed_reports_skipped_rules():
    """指标缺失的判据要进 skipped，不能与「未命中」混为一谈。"""
    from types import SimpleNamespace as NS

    # 只给一条 OCF/净利指标：R001（应收）与 R007（收入同比）都没有可比值
    metrics = [NS(metric_id="fin.ocf_to_net_income@A", value=0.95, group="A")]
    hits, skipped = rules_mod.evaluate_detailed("financial", metrics)
    ids = {s["rule_id"] for s in skipped}
    assert "FIN-R001" in ids and "FIN-R007" in ids
    assert all(s["reason"] for s in skipped)
    assert hits == []            # 0.95 > 0.8，不命中


def test_evaluate_detailed_skips_none_values():
    """指标行存在但值为 None，同样不算「评估过」。"""
    from types import SimpleNamespace as NS

    metrics = [NS(metric_id="fin.ocf_to_net_income@A", value=None, group="A")]
    _, skipped = rules_mod.evaluate_detailed("financial", metrics)
    assert any(s["rule_id"] == "FIN-R002" for s in skipped)
