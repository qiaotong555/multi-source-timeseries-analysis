# -*- coding: utf-8 -*-
"""P2：财务计划按问题裁剪与检验族级（2026-12-19）。

锁五件事：
1. 关键词选择表（纯函数白盒）：纯比率 → trend；平稳 / 正态 / 自相关 / 随机性各只开对应族；
   「趋势是否显著」→ test；「平稳性检验是否显著」不再多开 test；否定句「不用做检验」不触发。
2. 纯比率问题 pipeline：data.tests == []；报告第 7 节写「未执行 / 本次计划未选统计检验」；
   与「要求统计检验」的问题相比，162 行场景指标（比率/同比/归因）逐项一致。
3. 含显著 / 平稳的问题：分别得到 5 类（ADF、KPSS、Ljung-Box、Jarque-Bera、Mann-Kendall）与 2 类检验。
4. 显式 analyses 覆盖（--analyses / 请求字段）：确定性指定；非法值中止并给允许清单；与 replay 互斥；
   复现脚本带 --analyses。
5. 财务 Agent 的 run_stat_tests 按计划执行（与 pipeline 同语义）；天气仍按既有全开语义（回归）。
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import mtsa.engine as engine
from mtsa import tools
from mtsa.models import AnalysisPlan, AnalysisRequest, CleanDataset
from mtsa.scenarios.financial import select_analyses

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures", "financial_av_v1.csv")
PURE_Q = "分析盈利能力、成长性与现金质量"
FIVE = {"adf", "kpss", "ljungbox", "jarque_bera", "mann_kendall"}


def _run(out_dir, question=PURE_Q, analyses=None, mode="pipeline"):
    req = AnalysisRequest(request_id="p2_test", input_path=FIX, scene_id="financial",
                          question=question, output_dir=str(out_dir), mode=mode,
                          planner="rule", analyses=analyses)
    return engine.run_analysis(req, verbose=False)


def _families(result) -> set:
    return {t["test_id"].split(":")[0] for t in (result.data or {}).get("tests") or []}


@pytest.fixture(scope="module")
def pure_result(tmp_path_factory):
    res = _run(tmp_path_factory.mktemp("p2_pure"))
    assert res.status == "succeeded", res.error
    return res


@pytest.fixture(scope="module")
def full_result(tmp_path_factory):
    res = _run(tmp_path_factory.mktemp("p2_full"), question="营业收入的趋势是否显著？序列平稳吗？")
    assert res.status == "succeeded", res.error
    return res


@pytest.fixture(scope="module")
def stationarity_only_result(tmp_path_factory):
    res = _run(tmp_path_factory.mktemp("p2_stat"), question="收入序列平稳吗？")
    assert res.status == "succeeded", res.error
    return res


@pytest.fixture(scope="module")
def override_result(tmp_path_factory):
    res = _run(tmp_path_factory.mktemp("p2_ovr"), analyses=["trend", "stationarity"])
    assert res.status == "succeeded", res.error
    return res


@pytest.mark.parametrize("question,expected", [
    (PURE_Q, ["trend"]),
    ("这六家公司的盈利能力和现金质量如何？", ["trend"]),
    ("收入的趋势是否显著", ["trend", "test"]),
    ("营业收入的趋势是否显著？序列平稳吗？", ["trend", "test", "stationarity"]),
    ("收入是否平稳", ["trend", "stationarity"]),
    ("做ADF检验和KPSS检验", ["trend", "stationarity"]),
    ("平稳性检验是否显著", ["trend", "stationarity"]),
    ("正态性如何？", ["trend", "normality"]),
    ("做Jarque-Bera检验", ["trend", "normality"]),
    ("残差有没有自相关？", ["trend", "autocorr"]),
    ("做Ljung-Box检验", ["trend", "autocorr"]),
    ("序列是随机的吗？做游程检验", ["trend", "randomness"]),
    ("做卡方检验", ["trend", "randomness"]),
    ("对收入做统计检验", ["trend", "test"]),
    ("统计检验与平稳性", ["trend", "test", "stationarity"]),
    ("不用做统计检验，只看比率", ["trend"]),
    ("不需要做显著性检验", ["trend"]),
    ("不做检验，但看看正态性", ["trend", "normality"]),
])
def test_select_analyses_keyword_table(question, expected):
    assert select_analyses(question) == expected


def test_pure_ratio_pipeline_runs_no_tests(pure_result):
    assert pure_result.data["plan"]["analyses"] == ["trend"]
    assert pure_result.data.get("tests") == []
    outdir = os.path.dirname(pure_result.artifacts[0].path)
    report = open(os.path.join(outdir, "report.md"), encoding="utf-8").read()
    sec7 = report[report.index("## 7. 统计检验结果"):report.index("## 8. 异常点与变化点")]
    assert "未执行" in sec7 and "本次计划未选统计检验" in sec7
    assert "未发现" not in sec7 and "未检出" not in sec7


def test_trimming_does_not_change_scenario_metrics(pure_result, full_result):
    p = {r["metric_id"]: r for r in pure_result.data["scenario_metrics"]}
    f = {r["metric_id"]: r for r in full_result.data["scenario_metrics"]}
    assert len(p) == len(f) == 162
    assert set(p) == set(f)
    for k in p:
        assert p[k]["value"] == f[k]["value"], k
        assert p[k]["baseline"] == f[k]["baseline"], k
        assert p[k]["baseline_delta"] == f[k]["baseline_delta"], k


def test_significance_question_runs_all_five_tests(full_result):
    assert "test" in full_result.data["plan"]["analyses"]
    assert _families(full_result) == FIVE
    assert len(full_result.data["tests"]) == 150


def test_stationarity_question_runs_only_adf_kpss(stationarity_only_result):
    assert stationarity_only_result.data["plan"]["analyses"] == ["trend", "stationarity"]
    assert _families(stationarity_only_result) == {"adf", "kpss"}
    assert len(stationarity_only_result.data["tests"]) == 60


def test_explicit_analyses_override_stationarity(override_result):
    assert override_result.data["plan"]["analyses"] == ["trend", "stationarity"]
    assert _families(override_result) == {"adf", "kpss"}
    nodes = [e.node for e in override_result.events]
    assert "analyses_override" in nodes


def test_explicit_analyses_override_test_switch(tmp_path):
    res = _run(tmp_path, analyses=["trend", "test"])
    assert res.status == "succeeded", res.error
    assert res.data["plan"]["analyses"] == ["trend", "test"]
    assert _families(res) == FIVE


@pytest.mark.parametrize("analyses,needle", [
    (["trend", "spectrum"], "场景不支持"),
    (["trend", "foo"], "未知分析项"),
    ([], "列表为空"),
])
def test_invalid_analyses_override_fails_loudly(tmp_path, analyses, needle):
    res = _run(tmp_path, analyses=analyses)
    assert res.status == "failed"
    assert res.error.code == "INTERNAL_ERROR"
    assert res.error.details.get("reason") == "invalid_analyses"
    assert needle in res.error.message
    assert "trend" in res.error.details.get("allowed", [])


def test_analyses_override_rejected_with_replay(monkeypatch):
    monkeypatch.setattr(engine.replay_mod, "load_replay", lambda path: {"plan": {}})
    req = AnalysisRequest(request_id="p2_replay", input_path=FIX, question=PURE_Q,
                          scene_id="financial", mode="agent", planner="rule",
                          replay_from="dummy.json", analyses=["trend"])
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "failed"
    assert res.error.code == "REPLAY_INVALID"
    assert "analyses" in res.error.message


def test_reproduce_script_carries_analyses_override(override_result):
    assert override_result.datasets[0].get("analyses_override") == ["trend", "stationarity"]
    outdir = os.path.dirname(override_result.artifacts[0].path)
    script = open(os.path.join(outdir, "reproduce.py"), encoding="utf-8").read()
    assert '"--analyses"' in script and '"trend,stationarity"' in script
    compile(script, "reproduce.py", "exec")


def _tool_ctx(scene_id: str, analyses: list[str]) -> tools.ToolContext:
    rng = np.random.default_rng(0)
    n = 40
    frame = pd.DataFrame(
        {"revenue": 100.0 + np.arange(n) + rng.normal(0, 1, n)},
        index=pd.date_range("2020-01-01", periods=n, freq="QE"))
    plan = AnalysisPlan(scene_id=scene_id, scene_confidence=1.0, question="t",
                        target_columns=["revenue"], analyses=analyses, parameters={})
    return tools.ToolContext(clean=CleanDataset(frame=frame), plan=plan, adapter=None)


def test_financial_stat_tool_follows_plan_no_tests():
    got = tools.run_tool("run_stat_tests", _tool_ctx("financial", ["trend"]))
    assert got.outcome == "ok"
    assert got.data == []
    assert got.summary["test_count"] == 0


def test_financial_stat_tool_follows_plan_stationarity_only():
    got = tools.run_tool("run_stat_tests", _tool_ctx("financial", ["trend", "stationarity"]))
    assert {r.test_id.split(":")[0] for r in got.data} == {"adf", "kpss"}


def test_weather_stat_tool_keeps_expand_all_semantics():
    """回归：天气 / 股票不在此次改动范围，工具仍按 _plan_for_tool 全开。"""
    got = tools.run_tool("run_stat_tests", _tool_ctx("weather", ["trend"]))
    names = {r.test_id.split(":")[0] for r in got.data}
    assert {"adf", "kpss", "ljungbox", "jarque_bera", "mann_kendall",
            "runs", "chi2_uniform"} <= names


def test_cli_analyses_flag_dry_run():
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), MTSA_PLANNER="rule")
    cmd = [sys.executable, "-m", "mtsa.cli", "run", "--scene", "financial",
           "--input", FIX, "--question", PURE_Q, "--planner", "rule",
           "--analyses", "trend,stationarity", "--dry-run"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr[-300:]
    assert "stationarity" in r.stdout and "2 项分析" in r.stdout


def test_cli_rejects_unsupported_analyses():
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), MTSA_PLANNER="rule")
    cmd = [sys.executable, "-m", "mtsa.cli", "run", "--scene", "financial",
           "--input", FIX, "--question", PURE_Q, "--planner", "rule",
           "--analyses", "trend,spectrum", "--dry-run"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert r.returncode != 0
    assert "无效的 analyses 覆盖" in r.stderr and "spectrum" in r.stderr
