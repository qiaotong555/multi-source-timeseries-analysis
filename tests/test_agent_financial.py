# -*- coding: utf-8 -*-
"""财务场景 Agent（W6）：白名单、下限与「未执行检验」的写法。

财务 Agent 的工具只有 `compute_metrics` 与 `run_stat_tests`：适配器的
`not_supported` 写明频谱/季节/异常/变化点在季度报表上不适用。本测试锁三条：

1. 白名单外工具会被拒（`scope_exceeded`），不执行；
2. 只跑 `compute_metrics` 时，报告第 7 节必须写「未执行」，不能写「未发现」；
3. 场景指标（比率）与同参数 pipeline 逐项一致——Agent 不改变比率。
"""
from __future__ import annotations

import os

import pytest

import mtsa.engine as engine
from mtsa.agent_runtime import AGENT_SCENES, AgentRunner, agent_tools_for
from mtsa.models import AnalysisRequest
from mtsa.scope import infer_floor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures", "financial_av_v1.csv")
ALLOWED = ("compute_metrics", "run_stat_tests")


class FakeClient:
    model = "fake-model"

    def __init__(self, decisions):
        self._decisions = list(decisions)

    def chat_json(self, system: str, user: str) -> dict:
        if not self._decisions:
            raise AssertionError("模型调用次数超出预期")
        return self._decisions.pop(0)


def _act(name, reason="需要"):
    return {"action": name, "args": {}, "reason": reason}


def _finish():
    return {"action": "finish", "args": {}, "reason": "已覆盖"}


def _patch(monkeypatch, decisions):
    def fake(ctx, question, env=None, max_steps=8, allowed_tools=None,
             scope_mode="guided", max_extra_steps=1, max_tokens=0):
        return AgentRunner(ctx, FakeClient(decisions), question,
                           max_steps=max_steps, allowed_tools=allowed_tools,
                           scope_mode=scope_mode, max_extra_steps=max_extra_steps,
                           max_tokens=max_tokens)
    monkeypatch.setattr(engine, "build_agent_runner", fake)


def _run(tmp_path, mode, question="这六家公司的盈利能力如何？"):
    req = AnalysisRequest(
        request_id=f"fin_agent_{mode}", input_path=FIX, scene_id="financial",
        question=question, output_dir=os.path.join(str(tmp_path), mode),
        mode=mode, planner="rule", agent_max_steps=8)
    return engine.run_analysis(req, verbose=False)


def test_scene_registered_with_two_tools():
    assert "financial" in AGENT_SCENES
    assert agent_tools_for("financial") == ALLOWED


def test_floor_depends_on_question():
    ratio = infer_floor("这六家公司的盈利能力如何？", ALLOWED)
    assert ratio.tools == ("compute_metrics",)
    test = infer_floor("收入趋势显著吗？序列平稳吗？", ALLOWED)
    assert test.tools == ("compute_metrics", "run_stat_tests")


def test_agent_skipping_tests_writes_not_run(monkeypatch, tmp_path):
    _patch(monkeypatch, [_act("compute_metrics"), _finish()])
    res = _run(tmp_path, "agent")
    assert res.status == "succeeded", res.error
    assert not res.data["tests"]
    assert len(res.data["scenario_metrics"]) == 162

    report = next(a.path for a in res.artifacts if a.artifact_id == "art_report_md")
    text = open(report, encoding="utf-8").read()
    section = text.split("## 7. 统计检验结果", 1)[1].split("## 8.", 1)[0]
    assert "未执行" in section
    assert "未发现" not in section


def test_out_of_scope_tool_is_rejected(monkeypatch, tmp_path):
    _patch(monkeypatch, [_act("detect_anomalies"), _act("compute_metrics"), _finish()])
    res = _run(tmp_path, "agent")
    assert res.status == "succeeded", res.error
    agent = res.data["agent"]
    assert "detect_anomalies" not in agent["tools_run"]
    assert agent["guard_stats"]["by_kind"].get("tool_not_allowed", 0) >= 1
    assert not res.data["anomalies"]


def test_ratios_match_pipeline(monkeypatch, tmp_path):
    _patch(monkeypatch, [_act("compute_metrics"), _finish()])
    ag = _run(tmp_path, "agent")
    pl = _run(tmp_path, "pipeline")
    assert ag.status == pl.status == "succeeded"

    a = {r["metric_id"]: r["value"] for r in ag.data["scenario_metrics"]
         if r["metric_id"].startswith("fin.")}
    b = {r["metric_id"]: r["value"] for r in pl.data["scenario_metrics"]
         if r["metric_id"].startswith("fin.")}
    assert a.keys() == b.keys()
    for k in a:
        if a[k] is None:
            assert b[k] is None, k
        else:
            assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-9), k
