# -*- coding: utf-8 -*-
"""探索性分析（受控代码生成）的四道闸门。

锁四件事：

1. 静态校验拒绝 import / 文件 IO / 双下划线属性；
2. 通过校验的代码在子进程里执行，结果被裁剪成契约结构；
3. 同一脚本执行两次，数值不一致时判 `EXPLORE_UNSTABLE`，不写进报告；
4. 引擎只有在 `explore=True` 时才产出该节，默认路径的 schema 不变。

测试用注入的 `generate` 代替真实模型：探索通道的核心不是"模型会不会写"，
而是"写出来的东西能不能被约束住"。
"""
from __future__ import annotations

import json
import os

import mtsa.engine as engine
import mtsa.explore as explore_mod
from mtsa.explore import run_explore, static_check
from mtsa.models import AnalysisRequest

FIX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures")

GOOD = """def analyze(df):
    s = df["temperature"].dropna()
    return {
        "summary": "读数：均值 %.2f。含义：整体水平。边界：仅描述，不构成因果。" % s.mean(),
        "metrics": {"mean": float(s.mean()), "n": int(len(s))},
        "tables": {"head": [{"t": str(s.index[0]), "v": float(s.iloc[0])}]},
    }
"""


def test_static_check_accepts_pure_computation():
    assert static_check(GOOD) == []


def test_static_check_rejects_dangerous_nodes():
    assert any("import" in r for r in static_check("import os\ndef analyze(df):\n    return {}"))
    assert any("open" in r for r in static_check("def analyze(df):\n    open('x','w')\n    return {}"))
    assert any("双下划线" in r for r in static_check(
        "def analyze(df):\n    return {'x': df.__class__.__name__}"))
    # 名字黑名单绕过与「再读一个文件」都要挡住
    assert any("下划线" in r for r in static_check(
        "def analyze(df):\n    return {'x': __builtins__['open']}"))
    assert any("read_csv" in r for r in static_check(
        "def analyze(df):\n    return {'x': pd.read_csv('C:/Windows/win.ini')}"))


def test_run_explore_happy_path(tmp_path):
    res = run_explore(_frame(), "温度均值是多少", str(tmp_path),
                      generate=lambda df, q: GOOD)
    assert res["status"] == "ok", res
    assert res["replay_match"] is True
    assert res["metrics"]["n"] > 0
    # 子进程用 -I 启动，会忽略 PYTHONIOENCODING；所以运行器必须输出 ASCII 转义，
    # 否则中文摘要会以 cp936 写出、以 UTF-8 解码，变成乱码。
    assert "读数" in res["summary"]
    assert os.path.exists(tmp_path / "explore" / "explore_001.py")
    meta = json.loads((tmp_path / "explore" / "explore_001.json").read_text(encoding="utf-8"))
    assert meta["script_sha1"] and meta["input_sha1"]


def test_run_explore_rejects_unstable_code(tmp_path):
    code = """def analyze(df):
    import time
    return {"summary": "", "metrics": {"now": time.time()}, "tables": {}}
"""
    res = run_explore(_frame(), "时间", str(tmp_path), generate=lambda df, q: code)
    assert res["status"] == "failed"
    assert res["error"]["code"] == "EXPLORE_REJECTED"


def test_run_explore_flags_nondeterministic_numbers(tmp_path):
    # datetime 是允许的模块，但用当前时间做指标会让两次执行不一致——
    # 这正是二次复算要抓的情况。
    code = """def analyze(df):
    return {"summary": "", "metrics": {"ts": float(datetime.datetime.now().timestamp())},
            "tables": {}}
"""
    res = run_explore(_frame(), "时间", str(tmp_path), generate=lambda df, q: code)
    assert res["status"] == "rejected", res
    assert res["error"]["code"] == "EXPLORE_UNSTABLE"
    assert res["replay_match"] is False


def test_engine_only_adds_section_when_enabled(tmp_path, monkeypatch):
    # 探索通道要求"有模型可配"；测试用假客户端，只验证接线与产物形态。
    monkeypatch.setenv("MTSA_LLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("MTSA_LLM_API_KEY", "test-key")
    monkeypatch.setenv("MTSA_LLM_MODEL", "test-model")
    monkeypatch.setattr(explore_mod, "generate_code", lambda client, frame, q: GOOD)
    req = AnalysisRequest(request_id="exp", input_path=os.path.join(FIX, "weather_short_v1.csv"),
                          scene_id="weather", question="温度均值是多少",
                          output_dir=str(tmp_path), mode="pipeline", planner="rule",
                          explore=True)
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["explore"][0]["status"] == "ok"
    report = open(os.path.join(str(tmp_path), "report.md"), encoding="utf-8").read()
    assert "## 9b. 探索性分析" in report
    assert "不参与 22 项指标" in report


def test_engine_default_schema_unchanged(tmp_path):
    req = AnalysisRequest(request_id="noexp", input_path=os.path.join(FIX, "weather_short_v1.csv"),
                          scene_id="weather", question="温度均值是多少",
                          output_dir=str(tmp_path), mode="pipeline", planner="rule")
    res = engine.run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    assert "explore" not in res.data
    report = open(os.path.join(str(tmp_path), "report.md"), encoding="utf-8").read()
    assert "9b. 探索性分析" not in report


def _frame():
    import pandas as pd
    import numpy as np
    idx = pd.date_range("2024-01-01", periods=48, freq="h")
    return pd.DataFrame({"temperature": np.linspace(0, 10, 48)}, index=idx)
