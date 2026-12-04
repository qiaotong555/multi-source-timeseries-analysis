# -*- coding: utf-8 -*-
"""需求抽取与首屏「直接回答」的测试。

两类断言：

1. **词表与评估集一致**：`evals/agent_eval.py` 里 11 个有明确期望的天气用例，
   抽出来的需求项必须覆盖手工标注的 `expect`。这条测试是词表的护栏——
   词表改了而评估集没改（或反过来），会立刻暴露。
2. **判定不撒谎**：未执行、不适用、无对应结论必须分开；「已回答」只表示有结论，
   不表示结论是阳性。
"""
from __future__ import annotations

import os
import sys

import pytest

from mtsa import needs as needs_mod
from mtsa.models import Conclusion, TestResultRow as StatTestRow
from mtsa.report import render_needs_section

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- 抽取

def _keys(question: str, scene: str = "weather") -> list[str]:
    found, _ = needs_mod.extract(question, scene)
    return [n.key for n in found]


@pytest.mark.parametrize("question,expect", [
    ("分析温度的趋势、季节性与极端事件", ["trend", "seasonal", "extreme"]),
    ("检查数据中的异常点和突变更点", ["anomaly", "changepoint"]),
    ("分析温度与湿度之间的相关性以及领先滞后关系", ["corr", "lag"]),
    ("评估这条时间序列是否平稳，并说明其自相关结构", ["stationarity", "autocorr"]),
    ("温度序列的周期性与主要频率成分是什么", ["spectrum"]),
    ("找出温度序列中的均值突变位置", ["changepoint"]),
    ("统计极端高温事件的频率与强度", ["extreme"]),
    ("检验温度数据是否服从正态分布", ["normality"]),
    ("先看温度的趋势和季节结构，再判断序列是否平稳，最后给出异常点和变化点的位置",
     ["trend", "seasonal", "stationarity", "anomaly", "changepoint"]),
    ("温度有没有明显上升趋势？如果没有，请说明判断依据", ["trend"]),
])
def test_weather_extraction_is_exact(question, expect):
    assert _keys(question) == expect


def test_extraction_covers_eval_expectations():
    """词表必须覆盖评估集手工标注的每一项；多出来的是允许的（评估集不是穷举）。"""
    sys.path.insert(0, ROOT)
    from evals.agent_eval import CASES

    for case in CASES:
        if case.get("probe"):
            continue
        got = set(_keys(case["question"]))
        missing = set(case["expect"]) - got
        assert not missing, f"{case['id']} 漏了 {missing}"


def test_frequency_does_not_trigger_spectrum():
    """「极端高温事件的频率」是频率这个词的日常用法，不是频谱分析。"""
    assert "spectrum" not in _keys("统计极端高温事件的频率与强度")


def test_next_period_is_forecast_not_spectrum():
    assert _keys("下一周期的温度范围") == ["forecast"]
    assert _keys("预测未来 24 小时的温度") == ["forecast"]


def test_autocorrelation_is_not_plain_correlation():
    assert _keys("说明其自相关结构") == ["autocorr"]


def test_generic_test_is_suppressed_by_specific_one():
    assert _keys("检验温度是否服从正态分布") == ["normality"]
    assert _keys("对温度做统计检验") == ["test"]


def test_scene_gating():
    """财务词不进天气场景，股票词不进财务场景。"""
    assert _keys("分析这六家公司的盈利能力", "weather") == []
    assert _keys("分析这六家公司的盈利能力", "financial") == ["profitability"]
    assert _keys("看看量价关系", "financial") == []
    assert _keys("看看量价关系", "stock") == ["volume_price"]


def test_conjunction_of_subjects_is_not_split():
    """「气温与气压」是并列主语；切开会让「气温」变成孤立的未识别子句。"""
    found, unmatched = needs_mod.extract(
        "柏林 2024 年的气温与气压有什么季节性和趋势？", "weather")
    assert [n.key for n in found] == ["seasonal", "trend"]
    assert unmatched == []


def test_named_column_wins_over_first_conclusion():
    """子句问气压，就不能拿第一条（气温）的结论当回答。"""
    cons = [_con("con_1", "季节性", "temperature：月均振幅 20.2，峰值月 8 月。"),
            _con("con_2", "季节性", "pressure：月均振幅 6.1，峰值月 1 月。")]
    got = _answer("气压有什么季节性", conclusions=cons)
    assert got["seasonal"].conclusion_ids[0] == "con_2"
    assert got["seasonal"].summary.startswith("共 2 条")


def test_unmatched_clause_is_reported():
    """没映射到分析项的子句必须露出来，不能静默丢掉。"""
    found, unmatched = needs_mod.extract("有没有异常交易日？跳空多不多？", "stock")
    assert [n.key for n in found] == ["anomaly"]
    assert unmatched == ["跳空多不多"]


def test_meta_clause_is_not_reported_as_unmatched():
    """「请说明判断依据」是元话语，不是没被识别的问题。"""
    _, unmatched = needs_mod.extract("温度有没有明显上升趋势？如果没有，请说明判断依据", "weather")
    assert unmatched == []


def test_open_question_has_no_needs():
    found, unmatched = needs_mod.extract("帮我看看这两年的温度数据有什么值得注意的地方", "weather")
    assert found == []
    assert unmatched  # 整句会作为未识别项；报告在无需求时不会打印它


# ---------------------------------------------------------------- 判定

def _con(cid: str, category: str, text: str) -> Conclusion:
    return Conclusion(conclusion_id=cid, category=category, text=text, evidence_ids=["e1"])


def _answer(question: str, scene: str = "weather", **kwargs):
    found, _ = needs_mod.extract(question, scene)
    defaults = dict(conclusions=[], tests=[], analyses=[], not_supported=[])
    defaults.update(kwargs)
    return {a.need.key: a for a in needs_mod.resolve(found, **defaults)}


def test_answered_points_at_conclusion():
    got = _answer("分析温度的趋势", conclusions=[_con("con_003", "趋势", "温度：未发现显著单调趋势。")])
    assert got["trend"].status == "answered"
    assert got["trend"].conclusion_ids == ["con_003"]
    assert got["trend"].summary == "温度：未发现显著单调趋势。"


def test_planned_but_no_conclusion_is_not_not_run():
    got = _answer("分析温度的趋势", analyses=["trend"])
    assert got["trend"].status == "no_conclusion"


def test_missing_from_plan_is_not_run():
    got = _answer("分析温度的趋势", analyses=["anomaly"])
    assert got["trend"].status == "not_run"
    assert "trend" in got["trend"].summary


def test_plan_has_item_but_tool_not_run():
    """agent 模式：计划里有 anomaly，但没调用工具——不能说「样本不足」。"""
    got = _answer("检查异常点", analyses=["anomaly"], executed_tools={"compute_metrics"})
    assert got["anomaly"].status == "not_run"
    assert "detect_anomalies" in got["anomaly"].summary


def test_unsupported_is_not_not_run():
    got = _answer("这六家公司的收入有没有周期性", "financial",
                  analyses=["trend"], not_supported=["spectrum"])
    assert got["spectrum"].status == "unsupported"
    assert "频谱" in got["spectrum"].summary


def test_stationarity_answered_by_table():
    rows = [StatTestRow(test_id="adf:temperature", name="ADF 单位根检验", column="temperature",
                          statistic=-4.2, p_value=0.0012, reject_null=True, conclusion="拒绝单位根"),
            StatTestRow(test_id="kpss:temperature", name="KPSS 平稳性检验", column="temperature",
                          statistic=0.31, p_value=0.09, reject_null=False, conclusion="不拒绝平稳")]
    got = _answer("评估这条时间序列是否平稳", tests=rows, analyses=["stationarity"])
    ans = got["stationarity"]
    assert ans.status == "table"
    # ADF 与 KPSS 的原假设方向相反，措辞必须把原假设写出来，不能笼统说「显著」
    assert "单位根" in ans.summary and "平稳" in ans.summary
    assert "p=0.0012" in ans.summary


def test_quality_answered_by_section_two():
    class _Q:
        issues = []
        missing_ratio = {"a": 0.0, "b": 0.0}

    got = _answer("数据里有缺失", quality=_Q())
    assert got["quality"].status == "table"
    assert "第 2 节" in got["quality"].summary


def test_conclusion_wins_over_not_supported():
    """声明关闭但确实有结论时以产出为准，避免「有结论却标不适用」。"""
    got = _answer("收入有没有周期性", "financial", not_supported=["spectrum"],
                  conclusions=[_con("con_9", "周期", "主频 0.25 Hz。")])
    assert got["spectrum"].status == "answered"


# ---------------------------------------------------------------- 首屏渲染

def test_section_lists_each_need_and_status():
    got = needs_mod.resolve(
        needs_mod.extract("分析温度的趋势、季节性与极端事件", "weather")[0],
        conclusions=[_con("con_003", "趋势", "温度：未发现显著单调趋势。")],
        tests=[], analyses=["trend", "seasonal", "extreme"])
    text = "\n".join(render_needs_section(got, []))
    assert "## 直接回答" in text
    assert "未发现显著单调趋势" in text
    assert "con_003" in text
    assert "无对应结论" in text            # seasonal 在计划里、没有结论
    assert "已验证" not in text


def test_section_states_the_status_meaning():
    """首屏必须写明：已回答 ≠ 发现异常，否则读者会把「没检出」读成「没问题」。"""
    got = needs_mod.resolve(
        needs_mod.extract("分析温度的趋势", "weather")[0],
        conclusions=[_con("con_1", "趋势", "未发现显著趋势。")], tests=[], analyses=["trend"])
    text = "\n".join(render_needs_section(got, []))
    assert "不代表「有没有发现问题」" in text


def test_section_on_open_question_is_explicit():
    text = "\n".join(render_needs_section([], []))
    assert "没有可识别的具体分析项" in text


def test_section_reports_unmatched():
    got = needs_mod.resolve(
        needs_mod.extract("有没有异常交易日？跳空多不多？", "stock")[0],
        conclusions=[_con("con_1", "异常检测", "检出 3 个异常交易日。")], tests=[],
        analyses=["anomaly"])
    text = "\n".join(render_needs_section(got, ["跳空多不多"]))
    assert "跳空多不多" in text
    assert "--explore" in text


def test_section_escapes_pipe():
    """子句里带竖线时不能把表格冲成多一列。"""
    got = needs_mod.resolve(
        needs_mod.extract("温度的趋势 | 季节性", "weather")[0],
        conclusions=[], tests=[], analyses=[])
    text = "\n".join(render_needs_section(got, []))
    row = [ln for ln in text.splitlines() if "温度的趋势" in ln][0]
    assert "\\|" in row
