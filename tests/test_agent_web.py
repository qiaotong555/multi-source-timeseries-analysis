"""模型按需联网检索工具：过滤、错误状态、来源渲染与场景开关。"""
import json
from pathlib import Path

import pandas as pd
import pytest

from mtsa import agent_web
from mtsa import weather_web
from mtsa.code_agent import run_research


def test_search_filters_media_and_dedupes(monkeypatch):
    raw = [
        {"title": "气温趋势检验方法综述", "url": "https://example.org/a", "snippet": "Mann-Kendall 与 Theil-Sen"},
        {"title": "气温趋势检验方法综述", "url": "https://example.org/a", "snippet": "重复结果"},
        {"title": "图片：气温趋势", "url": "https://image.so.com/x", "snippet": "图片"},
        {"title": "气温趋势解读视频", "url": "https://example.org/video", "snippet": "短视频"},
        {"title": "季节分解与趋势", "url": "https://example.org/b", "snippet": "STL 分解"},
    ]
    monkeypatch.setattr(weather_web, "_search_web",
                        lambda q, timeout=None, provider=None: (raw, {"provider": "fake", "attempts": []}))
    block = agent_web.search("气温 趋势 检验方法", max_results=3)
    assert block["status"] == "ok"
    assert block["provider"] == "fake"
    assert [r["url"] for r in block["results"]] == ["https://example.org/a", "https://example.org/b"]
    assert any("不能作为数据证据" in note for note in block["notes"])


def test_search_error_is_reported_not_raised(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("network down")
    monkeypatch.setattr(weather_web, "_search_web", boom)
    block = agent_web.search("季节 对比 方法")
    assert block["status"] == "error"
    assert block["results"] == []
    assert any("未获得可用检索结果" in note for note in block["notes"])


def test_search_query_validation_and_scene_gate():
    for scene in ("weather", "stock", "financial", "csi", "lottery"):
        assert agent_web.is_enabled(scene) is True
        assert agent_web.scene_note(scene)
    assert "股票场景" in agent_web.scene_note("stock")
    assert "财务报表" in agent_web.scene_note("financial")
    assert "WiFi CSI" in agent_web.scene_note("csi")
    assert "不预测" in agent_web.scene_note("lottery")
    with pytest.raises(ValueError):
        agent_web.normalize_query(" ")


def test_render_html_lists_clickable_sources():
    block = {"enabled": True, "max_searches": 4, "searches": [{
        "id": "w1", "query": "气温 变化趋势 检验方法", "purpose": "确认方法",
        "status": "ok", "provider": "fake", "retrieved_at": "2026-12-25T03:00:00",
        "results": [{"title": "趋势检验综述", "url": "https://example.org/trend",
                     "snippet": "Mann-Kendall 检验适用于单调趋势"}],
        "notes": ["检索结果只作候选知识、方法或背景参考，不能作为数据证据；数值结论必须由本地代码计算与检验。"],
    }]}
    html = agent_web.render_html(block)
    assert "外部检索资料（模型按需检索）" in html
    assert 'href="https://example.org/trend"' in html
    assert "趋势检验综述" in html
    assert "不作为数据证据" in html
    assert agent_web.render_html({"searches": []}) == ""


def test_search_tool_blocked_when_scene_not_enabled(tmp_path):
    frame = pd.DataFrame({"temperature": [1.0, 2.0, 3.0]},
                         index=pd.date_range("2024-01-01", periods=3, freq="h"))

    class Client:
        model = "scripted"
        def __init__(self):
            self.n = 0

        def chat_json(self, system, user):
            ctx = json.loads(user)
            self.n += 1
            if "task" not in ctx:
                return {"goal": "描述", "target_columns": ["temperature"], "steps": ["计算均值"]}
            if self.n == 2:
                return {"tool": "web_search", "purpose": "查资料", "query": "气温 趋势 方法"}
            return {"decision": "clarify", "reason": "需要补充资料",
                    "next_analysis": "请补充可用的分析方法"}

    trace = run_research(frame, {"numeric_columns": ["temperature"], "scene": "weather"},
                         Client(), tmp_path, max_rounds=2)
    assert trace["searches"] == []
    assert trace["steps"][0]["outcome"] == "error"
    assert "未开放联网检索" in trace["steps"][0]["error"]
    assert not (Path(tmp_path) / "web_search_01.json").exists()


@pytest.mark.parametrize("queries", [["气温 趋势 季节性 分析方法"], []])
def test_plan_search_queries_run_before_code_stage(tmp_path, monkeypatch, queries):
    """模型在计划里给出 search_queries 时，先执行检索并在代码阶段见到来源摘要。"""
    raw = [{"title": "趋势与季节分析方法", "url": "https://example.org/method",
            "snippet": "线性趋势、季节分解与分组对比的常用做法"}]
    monkeypatch.setattr(weather_web, "_search_web",
                        lambda q, timeout=None, provider=None: (raw, {"provider": "fake", "attempts": []}))
    frame = pd.DataFrame({"temperature": [1.0, 2.0, 3.0]},
                         index=pd.date_range("2024-01-01", periods=3, freq="h"))
    seen = []

    class Client:
        model = "scripted"

        def chat_json(self, system, user):
            ctx = json.loads(user)
            seen.append(ctx)
            if "task" not in ctx:
                return {"goal": "描述温度", "target_columns": ["temperature"], "steps": ["计算均值并画图"],
                        "search_queries": queries}
            if "steps" in ctx:
                return {"decision": "finish", "reason": "done",
                        "summary": ["样本均值 {{s1.metrics.均值}}。", "仅作描述，不作外推。", "结果只反映本样本。"],
                        "sections": [{"title": "温度水平",
                                      "paragraph": "样本均值 {{s1.metrics.均值}}，仅描述当前样本。",
                                      "evidence_refs": ["s1.metrics.均值"], "chart_ids": ["s1.chart1"],
                                      "chart_reading": "折线展示温度变化。", "limitation": "样本很短。"}]}
            return {"purpose": "计算均值并画图", "code": (
                "def analyze(df):\n"
                "    s = df['temperature'].dropna()\n"
                "    return {'metrics': {'均值': {'value': float(s.mean()), 'unit': '', 'method': '算术均值'}},\n"
                "            'charts': [{'title': '温度', 'kind': 'line',\n"
                "                        'x': s.index.astype(str).tolist(), 'y': s.tolist(), 'y_label': '温度'}]}\n")}

    trace = run_research(frame, {"numeric_columns": ["temperature"], "scene": "weather",
                                 "web_search": {"enabled": True, "max_searches": 3}},
                         Client(), tmp_path, max_rounds=2)
    assert trace["terminate_reason"] == "model_finished"
    assert len(trace["searches"]) == 1
    assert trace["searches"][0]["purpose"] == "规划阶段检索"
    assert trace["searches"][0]["query"] == (queries[0] if queries else "描述温度 气象 天气 领域背景 分析方法")
    code_ctx = [ctx for ctx in seen if "previous_steps" in ctx]
    assert code_ctx and code_ctx[0]["web_search_history"][0]["results"][0]["url"] == "https://example.org/method"
    assert (Path(tmp_path) / "web_search_01.json").exists()


def test_research_search_defaults_are_distinct_from_explicit_optout():
    from mtsa.models import AnalysisRequest
    from mtsa.api import AnalysisIn
    assert AnalysisRequest(request_id="test", input_path="data.csv", question="温度").web_search is None
    assert AnalysisIn(input_path="data.csv", question="温度").web_search is None
    assert AnalysisIn(input_path="data.csv", question="温度", web_search=False).web_search is False


def test_stock_scene_search_prompt_and_report_note(tmp_path, monkeypatch):
    """股票场景开放检索：提示词注入股票检索边界，执行首轮检索并在报告说明中标注。"""
    raw = [{"title": "A股复权与除权规则说明", "url": "https://example.org/stock-rule",
            "snippet": "前复权、后复权与除权除息口径"}]
    monkeypatch.setattr(weather_web, "_search_web",
                        lambda q, timeout=None, provider=None: (raw, {"provider": "fake", "attempts": []}))
    frame = pd.DataFrame({"close": [10.0, 11.0, 12.0]},
                         index=pd.date_range("2024-01-01", periods=3, freq="D"))
    seen = []

    class Client:
        model = "scripted"

        def chat_json(self, system, user):
            ctx = json.loads(user)
            seen.append((system, ctx))
            if "task" not in ctx:
                return {"goal": "描述收盘价", "target_columns": ["close"], "steps": ["计算均值并画图"],
                        "search_queries": ["A股 复权 规则"]}
            if "steps" in ctx:
                return {"decision": "finish", "reason": "done",
                        "summary": ["样本均值 {{s1.metrics.均值}}。", "外部资料只作背景，不构成投资建议。",
                                    "结果只反映本样本。"],
                        "sections": [{"title": "收盘价水平",
                                      "paragraph": "样本均值 {{s1.metrics.均值}}，仅描述当前样本。",
                                      "evidence_refs": ["s1.metrics.均值"], "chart_ids": ["s1.chart1"],
                                      "chart_reading": "折线展示收盘价变化。", "limitation": "样本很短。"}]}
            return {"purpose": "计算均值并画图", "code": (
                "def analyze(df):\n"
                "    s = df['close'].dropna()\n"
                "    return {'metrics': {'均值': {'value': float(s.mean()), 'unit': '', 'method': '算术均值'}},\n"
                "            'charts': [{'title': '收盘价', 'kind': 'line',\n"
                "                        'x': s.index.astype(str).tolist(), 'y': s.tolist(), 'y_label': '收盘价'}]}\n")}

    trace = run_research(frame, {"numeric_columns": ["close"], "scene": "stock",
                                 "web_search": {"enabled": True, "max_searches": 3}},
                         Client(), tmp_path, max_rounds=2)
    assert trace["terminate_reason"] == "model_finished"
    assert len(trace["searches"]) == 1
    assert trace["searches"][0]["query"] == "A股 复权 规则"
    plan_system = seen[0][0]
    assert "股票场景的联网检索" in plan_system and "不得给出买卖建议" in plan_system
    code_systems = [system for system, ctx in seen if "previous_steps" in ctx]
    assert code_systems and "不得给出买卖建议" in code_systems[0]
    html = agent_web.render_html({"scene": "stock", "scene_note": agent_web.scene_note("stock"),
                                  "searches": trace["searches"]})
    assert "股票场景" in html and "不构成投资建议" in html and "example.org/stock-rule" in html


def test_lottery_search_blocks_prediction_queries_and_filters_results(monkeypatch):
    """彩票场景：预测/选号类检索直接拦截；普通检索过滤预测类网页。"""
    called = []
    def fake(query, timeout=None, provider=None):
        called.append(query)
        return ([{"title": "双色球选号技巧与预测号码推荐", "url": "https://example.org/bad",
                  "snippet": "本期推荐号码..."},
                 {"title": "双色球游戏规则说明", "url": "https://example.org/rules",
                  "snippet": "红球 1-33、蓝球 1-16，开奖随机独立"}],
                {"provider": "fake", "attempts": []})
    monkeypatch.setattr(weather_web, "_search_web", fake)
    blocked = agent_web.search("双色球 预测中奖号码", scene="lottery")
    assert blocked["status"] == "blocked" and blocked["results"] == []
    assert called == []  # 预测类检索不应发出
    block = agent_web.search("双色球 玩法规则", scene="lottery")
    assert block["status"] == "ok"
    assert [r["url"] for r in block["results"]] == ["https://example.org/rules"]
    assert called == ["双色球 玩法规则"]


@pytest.mark.parametrize("scene, phrase, fallback_word", [
    ("financial", "财务报表场景的联网检索", "财务"),
    ("csi", "WiFi CSI 场景的联网检索", "WiFi CSI"),
    ("lottery", "彩票场景的联网检索", "彩票"),
])
def test_new_scenes_inject_rules_and_default_first_search(tmp_path, monkeypatch, scene, phrase, fallback_word):
    raw = [{"title": "方法说明", "url": "https://example.org/method", "snippet": "统计方法定义与适用条件"}]
    monkeypatch.setattr(weather_web, "_search_web",
                        lambda q, timeout=None, provider=None: (raw, {"provider": "fake", "attempts": []}))
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0]},
                         index=pd.date_range("2024-01-01", periods=3, freq="h"))
    seen = []

    class Client:
        model = "scripted"

        def chat_json(self, system, user):
            ctx = json.loads(user)
            seen.append((system, ctx))
            if "task" not in ctx:
                return {"goal": "描述数值", "target_columns": ["value"], "steps": ["计算均值并画图"]}
            if "steps" in ctx:
                return {"decision": "finish", "reason": "done",
                        "summary": ["样本均值 {{s1.metrics.均值}}。", "仅作描述，不作外推。", "结果只反映本样本。"],
                        "sections": [{"title": "数值水平",
                                      "paragraph": "样本均值 {{s1.metrics.均值}}，仅描述当前样本。",
                                      "evidence_refs": ["s1.metrics.均值"], "chart_ids": ["s1.chart1"],
                                      "chart_reading": "折线展示数值变化。", "limitation": "样本很短。"}]}
            return {"purpose": "计算均值并画图", "code": (
                "def analyze(df):\n"
                "    s = df['value'].dropna()\n"
                "    return {'metrics': {'均值': {'value': float(s.mean()), 'unit': '', 'method': '算术均值'}},\n"
                "            'charts': [{'title': '数值', 'kind': 'line',\n"
                "                        'x': s.index.astype(str).tolist(), 'y': s.tolist(), 'y_label': '数值'}]}\n")}

    trace = run_research(frame, {"numeric_columns": ["value"], "scene": scene,
                                 "web_search": {"enabled": True, "max_searches": 3}},
                         Client(), tmp_path, max_rounds=2)
    assert trace["terminate_reason"] == "model_finished"
    assert len(trace["searches"]) == 1
    assert fallback_word in trace["searches"][0]["query"]
    assert phrase in seen[0][0]
    html = agent_web.render_html({"scene": scene, "scene_note": agent_web.scene_note(scene),
                                  "searches": trace["searches"]})
    assert agent_web.scene_note(scene)[:6] in html
