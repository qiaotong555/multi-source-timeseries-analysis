# -*- coding: utf-8 -*-
"""规则命中评估的聚合口径（W4）。

不跑整份评估（那要跑两次流水线），只锁最容易写错的一处：
**「最近未命中的观测」不能取到已命中的行**——否则读者会看到「最近观测已命中」
这种自相矛盾的说明，也就失去了「零命中是数据缺失还是阈值过紧」的判断依据。
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from evals import rule_eval  # noqa: E402
from mtsa import rules  # noqa: E402


def _run(name, rows, hits):
    return {"name": name, "rows": rows, "hits": hits}


def test_closest_miss_ignores_hit_rows():
    rule = rules.get("FIN-R003")          # 净利率 < 0
    runs = [_run("av",
                 [{"metric_id": "fin.net_margin@A", "value": -0.05, "group": "A"},
                  {"metric_id": "fin.net_margin@B", "value": 0.02, "group": "B"},
                  {"metric_id": "fin.net_margin@C", "value": 0.30, "group": "C"}],
                 [{"rule_id": "FIN-R003", "entity": "A"}])]
    out = rule_eval._per_rule(rule, runs)
    assert out["hit"] == 1
    assert out["closest_miss"]["entity"] == "B"
    assert out["closest_miss"]["distance"] == 0.02
    assert out["closest_miss"]["side"] == "高于阈值"


def test_all_hit_has_no_closest_miss():
    rule = rules.get("FIN-R005")          # 流动比率 < 1
    runs = [_run("x",
                 [{"metric_id": "fin.current_ratio@A", "value": 0.8, "group": "A"}],
                 [{"rule_id": "FIN-R005", "entity": "A"}])]
    out = rule_eval._per_rule(rule, runs)
    assert out["hit"] == 1
    assert out["closest_miss"] is None


def test_evaluated_counts_only_non_null_values():
    rule = rules.get("FIN-R002")
    runs = [_run("x",
                 [{"metric_id": "fin.ocf_to_net_income@A", "value": None, "group": "A"},
                  {"metric_id": "fin.ocf_to_net_income@B", "value": 1.2, "group": "B"}],
                 [])]
    out = rule_eval._per_rule(rule, runs)
    assert out["evaluated"] == 1
    assert out["by_dataset"]["x"]["entities"] == ["B"]


def test_render_md_mentions_zero_hit_and_disabled():
    doc = {"generated_at": "2026-12-05T00:00:00", "registry_version": "1.0",
           "datasets": [{"name": "x", "file": "x.csv", "entities": 1,
                         "metric_rows": 1, "hits": 0, "skipped": []}],
           "rules": [{"rule_id": "FIN-R003", "name": "净利润为负", "severity": "high",
                      "unit": "pct", "threshold": 0.0, "evaluated": 1, "hit": 0,
                      "by_dataset": {"x": {"hit_entities": []}},
                      "closest_miss": {"dataset": "x", "entity": "A", "value": 0.02,
                                       "threshold": 0.0, "distance": 0.02,
                                       "side": "高于阈值"}}],
           "zero_hit_rules": ["FIN-R003"],
           "disabled": [{"rule_id": "FIN-X001", "name": "存货周转", "reason": "缺字段"}],
           "checks": {"R1": True}, "passed": True}
    md = rule_eval._render_md(doc)
    assert "零命中的规则：FIN-R003" in md
    assert "FIN-X001" in md
    assert "x/A 2.0%" in md
