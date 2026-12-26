"""天气场景联网检索：搜索、因素抽取、数据字段对齐与报告接入（不访问真实网络）。"""
import json

import pandas as pd
import pytest

from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest
from mtsa.weather_web import build_weather_web, is_factor_question, render_html, render_markdown


def fake_search(query, timeout=None, provider=None):
    results = [
        {"title": "影响气温的主要因素", "url": "https://example.org/factors",
         "snippet": "影响气温的因素主要有太阳辐射、大气环流、海陆位置、地形和人类活动；"
                    "湿度、气压、风速和降水也会影响气温。云量通过削弱太阳辐射影响气温。",
         "provider": "fake"},
        {"title": "气象科普：气温与降水", "url": "https://example.org/climate",
         "snippet": "地形与海拔高度影响气温垂直分布，纬度决定太阳辐射总量。",
         "provider": "fake"},
    ]
    return results, {"provider": "fake", "attempts": [{"provider": "fake", "results": len(results)}]}


def frame():
    return pd.DataFrame({
        "timestamp": ["2024-01-01 00:00", "2024-01-01 01:00"],
        "station": ["A", "A"],
        "temperature": [5.0, 4.2],
        "humidity": [70.0, 72.0],
        "pressure": [1012.0, 1011.0],
        "wind_speed": [2.0, 1.5],
        "rainfall": [0.0, 0.1],
    })


def test_factor_question_detection():
    assert is_factor_question("影响温度的因素有哪些？")
    assert is_factor_question("温度受哪些因素影响")
    assert not is_factor_question("温度均值是多少")


def test_search_extract_factors_and_match_columns(tmp_path):
    block = build_weather_web("影响温度的因素有哪些？", frame(), outdir=str(tmp_path),
                              search_fn=fake_search)
    assert block["status"] == "ok"
    assert block["intent"] == "factors"
    assert block["provider"] == "fake"
    names = {f["name"] for f in block["factors"]}
    assert {"太阳辐射", "湿度 / 水汽", "气压", "风速 / 风", "降水 / 降雨", "云量"} <= names
    matched = {m["factor"]: m["column"] for m in block["matched"]}
    assert matched["湿度 / 水汽"] == "humidity"
    assert matched["气压"] == "pressure"
    assert matched["风速 / 风"] == "wind_speed"
    assert matched["降水 / 降雨"] == "rainfall"
    missing = {m["factor"] for m in block["missing"]}
    assert {"太阳辐射", "云量"} <= missing
    assert "humidity" in block["analysis_candidates"]
    assert (tmp_path / "weather_web.json").exists()
    saved = json.loads((tmp_path / "weather_web.json").read_text(encoding="utf-8"))
    assert saved["status"] == "ok" and saved["results"]


def test_wide_frame_matches_only_same_entity():
    wide = pd.DataFrame({
        "temperature@STA_A": [5.0], "humidity@STA_A": [70.0], "humidity@STA_B": [80.0],
        "pressure@STA_A": [1012.0], "wind_speed@STA_A": [2.0],
    })
    block = build_weather_web("影响温度的因素有哪些？", wide, target_col="temperature@STA_A",
                              search_fn=fake_search)
    cols = {m["column"] for m in block["matched"]}
    assert "humidity@STA_A" in cols
    assert "humidity@STA_B" not in cols


def test_offline_fallback_uses_builtin_knowledge():
    def broken(query, timeout=None, provider=None):
        return [], {"provider": "", "attempts": [{"provider": "so", "error": "URLError: timed out"}]}

    block = build_weather_web("影响温度的因素有哪些？", frame(), search_fn=broken)
    assert block["status"] == "fallback_offline"
    assert "内置天气知识库" in block["provider"]
    names = {f["name"] for f in block["factors"]}
    assert {"太阳辐射", "湿度 / 水汽", "气压", "风速 / 风"} <= names
    assert any("回退" in n for n in block["notes"])
    md = "\n".join(render_markdown(block))
    html = render_html(block)
    assert "离线回退" in md and "数据未覆盖" in md
    assert "外部检索资料（天气场景）" in html and "内置天气知识库" in html


def test_general_weather_search_returns_results_without_factor_claims():
    block = build_weather_web("高温热浪的判定标准是什么？", frame(), search_fn=fake_search)
    assert block["status"] == "ok"
    assert block["intent"] == "general"
    assert block["results"] and block["factors"] == []
    assert any("一般性检索" in n for n in block["notes"])
    md = "\n".join(render_markdown(block))
    assert "外部检索资料" in md and "https://example.org/factors" in md


def test_weather_pipeline_web_search_e2e(tmp_path, monkeypatch):
    import mtsa.weather_web as weather_web

    seen = []

    def search(query, timeout=None, provider=None):
        seen.append(query)
        return fake_search(query, timeout, provider)

    monkeypatch.setattr(weather_web, "_search_web", search)
    out = tmp_path / "out"
    res = run_analysis(AnalysisRequest(
        request_id="weather_web_e2e", input_path="fixtures/weather_v1.csv",
        scene_id="weather", question="影响温度的因素有哪些？", planner="rule",
        web_search=True, output_dir=str(out)), verbose=False)
    assert res.status == "succeeded", res.error
    assert seen  # 真实链路会调用搜索（此处替换为假搜索，避免测试联网）
    plan = res.data["plan"]
    assert plan["analyses"] == ["factors"]
    assert plan["parameters"]["question_focus"] is True
    assert plan["parameters"]["factor_target"] == "temperature@STA_A"
    assert set(plan["parameters"]["factor_candidates"]) == {
        "humidity@STA_A", "pressure@STA_A", "wind_speed@STA_A", "rainfall@STA_A"}
    web = res.data["weather_web"]
    assert web["status"] == "ok"
    assert set(web["analysis_candidates"]) == {"humidity", "pressure", "wind_speed", "rainfall"}
    assert any(n["analysis"] == "factors" and n["status"] == "answered"
               for n in res.data["needs"])
    md = (out / "report.md").read_text(encoding="utf-8")
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "外部检索资料（天气场景）" in md
    assert "候选因素与数据字段对齐" in md and "太阳辐射" in md and "数据未覆盖" in md
    assert md.index("外部检索资料") < md.index("## 2. 针对问题的回答")
    assert "外部检索资料（天气场景）" in html and "数据未覆盖" in html
    assert (out / "weather_web.json").exists()


def test_code_agent_weather_model_initiates_web_search_and_renders_sources(tmp_path, monkeypatch):
    """代码分析 Agent：模型在分析过程中按需发起 web_search，系统执行并渲染来源链接。"""
    from unittest.mock import patch

    import mtsa.weather_web as weather_web

    seen_context = []

    class ScriptedClient:
        model = "scripted-weather-web"

        def chat_json(self, system, user):
            ctx = json.loads(user)
            seen_context.append(ctx)
            if "task" not in ctx:
                return {"goal": "描述站点 A 气温", "target_columns": ["temperature@STA_A"],
                        "steps": ["计算均值并画图"]}
            if "steps" in ctx:
                return {"decision": "finish", "reason": "done",
                    "summary": ["样本均值 {{s1.metrics.均值}}。", "外部检索仅作方法背景，不作为数据证据。",
                                "本报告数值均来自本地计算。"],
                    "sections": [{"title": "气温水平",
                                  "paragraph": "站点 A 样本均值 {{s1.metrics.均值}}。检索资料只作方法参考，"
                                               "只有数据中的字段能进入计算。",
                                  "evidence_refs": ["s1.metrics.均值"], "chart_ids": ["s1.chart1"],
                                  "chart_reading": "折线展示气温序列。", "limitation": "仅单站点描述。"}]}
            if not ctx.get("web_search_history"):
                # 模型先申请检索，而不是系统预取
                return {"tool": "web_search", "purpose": "确认气温趋势的常用检验方法",
                        "query": "气温 变化趋势 检验方法", "max_results": 3}
            return {"purpose": "计算均值并画图", "code": (
                "def analyze(df):\n"
                "    s = df['temperature@STA_A'].dropna()\n"
                "    return {'metrics': {'均值': {'value': float(s.mean()), 'unit': '', 'method': '均值'}},\n"
                "            'charts': [{'title': '气温序列', 'kind': 'line',\n"
                "                        'x': s.iloc[:120].index.astype(str).tolist(),\n"
                "                        'y': s.iloc[:120].tolist(), 'y_label': '气温'}]}\n")}

    def fake(query, timeout=None, provider=None):
        return fake_search(query, timeout, provider)

    monkeypatch.setattr(weather_web, "_search_web", fake)
    out = tmp_path / "code_agent"
    with patch("mtsa.code_agent.client_from_env", return_value=ScriptedClient()):
        res = run_analysis(AnalysisRequest(
            request_id="ww_code_agent", input_path="fixtures/weather_v1.csv",
            scene_id="weather", question="分析气温的变化趋势", code_agent=True,
            mode="agent", web_search=True, output_dir=str(out)), verbose=False)
    assert res.status == "succeeded", res.error
    # 调用前没有预取 weather_web；模型拿到的是检索工具配置
    tasks = [ctx["task"] for ctx in seen_context if "task" in ctx]
    assert tasks and "weather_web" not in tasks[0]
    assert tasks[0]["web_search"]["enabled"] is True
    # 新策略：首轮检索先于代码执行，第一次代码请求已经包含来源。
    assert seen_context[1].get("web_search_history")
    assert any(ctx.get("web_search_history") for ctx in seen_context)
    block = res.data["agent_web"]
    assert block["enabled"] is True and len(block["searches"]) == 1
    assert block["searches"][0]["query"] == "分析气温的变化趋势 气象 天气 领域背景 分析方法"
    assert block["searches"][0]["results"]
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "外部检索资料（模型按需检索）" in html
    assert "检索 1：分析气温的变化趋势 气象 天气 领域背景 分析方法" in html
    assert "example.org/factors" in html and "target=\"_blank\"" in html
    assert not (out / "weather_web.json").exists()
