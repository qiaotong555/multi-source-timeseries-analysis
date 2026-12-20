"""专项问题必须约束实际计算，而不只是缩短展示。"""
import pytest

from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest, AnalysisPlan
from mtsa.question_focus import focus_weather_plan
from mtsa.tools import _plan_for_tool


@pytest.fixture
def weather_csv(tmp_path):
    from .helpers import make_weather_frame
    frame = make_weather_frame(n=720, stations=1)
    frame.loc[350, "temperature"] += 30
    path = tmp_path / "weather.csv"
    frame.to_csv(path, index=False)
    return path


def plan(question):
    return AnalysisPlan(scene_id="weather", scene_confidence=1, question=question,
                        target_columns=["temperature", "humidity", "pressure"],
                        analyses=["trend", "corr", "lag", "anomaly", "test", "seasonal"],
                        parameters={"anomaly_threshold": 8.0})


@pytest.mark.parametrize("question,columns,analyses", [
    ("分析温度的趋势、周期和异常点", ["temperature"], ["trend", "spectrum", "anomaly"]),
    ("温度和湿度的相关性", ["temperature", "humidity"], ["corr"]),
    ("温度和湿度是否一起变化", ["temperature", "humidity"], ["corr"]),
    ("气温与湿度是不是同步变化", ["temperature", "humidity"], ["corr"]),
    ("温度和湿度有什么关系", ["temperature", "humidity"], ["corr"]),
    ("Do temperature and humidity move together?", ["temperature", "humidity"], ["corr"]),
    ("pressure stationarity", ["pressure"], ["stationarity"]),
    ("找出温度所有异常点", ["temperature"], ["anomaly"]),
])
def test_scope(question, columns, analyses):
    focused = focus_weather_plan(plan(question))
    assert focused.target_columns == columns
    assert focused.analyses == analyses
    assert focused.parameters["anomaly_threshold"] == 8.0
    assert _plan_for_tool(focused).analyses == analyses


def test_overview_and_unknown_stay_explicitly_broad():
    for question in ("全面分析所有变量", "看看数据"):
        original = plan(question)
        assert focus_weather_plan(original) == original


def test_short_alias_does_not_match_inside_word():
    assert focus_weather_plan(plan("station trend")).target_columns == plan("").target_columns


def test_unsupported_requested_field_is_not_substituted():
    p = plan("分析降水量的周期")
    focused = focus_weather_plan(p)
    assert focused.not_supported
    assert not focused.parameters.get("question_focus")


def test_missing_one_of_two_variables_is_explicit():
    focused = focus_weather_plan(plan("温度和降雨的相关性"))
    assert focused.parameters.get("question_focus_error")


def test_weather_pipeline_focus(tmp_path, weather_csv):
    res = run_analysis(AnalysisRequest(
        request_id="question_focus", input_path=str(weather_csv),
        scene_id="weather", question="分析温度的趋势、周期和异常点",
        output_dir=str(tmp_path), mode="pipeline", planner="rule", question_focus=True), verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["plan"]["target_columns"] == ["temperature"]
    assert len(res.data["metrics"]) <= 10
    assert not res.data["scenario_metrics"]
    assert {s["column"] for s in res.data["spectrum"]} == {"temperature"}
    assert {a["column"] for a in res.data["anomalies"]} <= {"temperature"}
    assert {t["column"] for t in res.data["tests"]} <= {"temperature"}
    assert not res.data["extremes"]
    figures = [a for a in res.artifacts if a.kind == "figure_interactive"]
    assert len(figures) == 3
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "针对问题的回答" in report
    assert "未执行" in report or "候选" in report
    assert "wx_corr" not in report
    assert "年化波动" not in report
    assert "全表检查" in report
    artifact_ids = {a.artifact_id for a in res.artifacts}
    for ev in res.evidence:
        for aid in ev.artifact_ids:
            if aid.startswith("art_fig_"):
                assert aid in artifact_ids


def test_agent_focus_uses_real_tools_with_fake_decisions(monkeypatch, tmp_path, weather_csv):
    from .test_engine_agent import _patch_runner, _act, _finish
    _patch_runner(monkeypatch, [_act("compute_metrics"), _act("analyze_spectrum"),
                               _act("detect_anomalies"), _act("run_stat_tests"), _finish()])
    res = run_analysis(AnalysisRequest(
        request_id="focus_agent", input_path=str(weather_csv),
        scene_id="weather", question="分析温度的趋势、周期和异常点",
        output_dir=str(tmp_path), mode="agent", planner="rule", question_focus=True), verbose=False)
    assert res.status == "succeeded", res.error
    assert len(res.data["metrics"]) == 8
    assert len(res.data["spectrum"]) == 1
    assert len(res.data["tests"]) == 1
    assert {a["column"] for a in res.data["anomalies"]} == {"temperature"}
    assert res.data["agent"]["tools_run"] == ["compute_metrics", "analyze_spectrum",
                                               "detect_anomalies", "run_stat_tests"]


def test_two_variable_correlation_executes_only_requested_pair(tmp_path, weather_csv):
    res = run_analysis(AnalysisRequest(
        request_id="focus_pair", input_path=str(weather_csv),
        scene_id="weather", question="温度和湿度的相关性", output_dir=str(tmp_path),
        mode="pipeline", planner="rule", question_focus=True), verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["plan"]["target_columns"] == ["temperature", "humidity"]
    assert not res.data["spectrum"] and not res.data["anomalies"]
    assert any(m["metric_id"].startswith("ts.corr.pearson:") for m in res.data["metrics"])


@pytest.mark.parametrize("question", ["温度和湿度是否一起变化", "温度和湿度的相关性"])
def test_correlation_scope_reaches_metrics_figures_and_report(tmp_path, weather_csv, question):
    res = run_analysis(AnalysisRequest(request_id="natural_corr", input_path=str(weather_csv),
        scene_id="weather", question=question, output_dir=str(tmp_path),
        mode="pipeline", planner="rule", question_focus=True), verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["plan"]["target_columns"] == ["temperature", "humidity"]
    assert res.data["plan"]["analyses"] == ["corr"]
    assert {r["metric_id"] for r in res.data["metrics"]} == {
        "ts.corr.pearson:temperature~humidity", "ts.corr.spearman:temperature~humidity"}
    assert not any(res.data[key] for key in
                   ("scenario_metrics", "spectrum", "tests", "anomalies", "change_points", "extremes"))
    figures = [a for a in res.artifacts if a.kind == "figure_interactive"]
    assert len(figures) == 2
    assert any("wx_series" in a.artifact_id for a in figures)
    assert any("wx_corr" in a.artifact_id for a in figures)
    for a in figures:
        assert '"pressure"' not in open(a.path, encoding="utf-8").read()
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "### 相关性" in report and "Pearson 相关系数" in report
    assert "异常候选与变化点" not in report
    assert "最优滞后" not in report and "年化波动" not in report
    assert "采样率无法识别或样本长度不足" not in report


def test_named_variables_with_unknown_task_do_not_expand_to_overview(tmp_path, weather_csv):
    res = run_analysis(AnalysisRequest(request_id="unknown_named", input_path=str(weather_csv),
        scene_id="weather", question="解释温度和湿度的业务含义", output_dir=str(tmp_path),
        mode="pipeline", planner="rule", question_focus=True), verbose=False)
    assert res.status == "failed"
    assert "明确" in res.error.message
    assert not (tmp_path / "report.md").exists()


def test_explicit_forecast_flag_supplies_task_without_expanding_scope():
    focused = focus_weather_plan(plan("分析温度"), forecast=True)
    assert focused.target_columns == ["temperature"]
    assert focused.analyses == []
    assert focused.parameters.get("question_focus")
    assert not focused.parameters.get("question_focus_error")


def test_agent_correlation_cannot_execute_unrequested_tools(monkeypatch, tmp_path, weather_csv):
    from .test_engine_agent import _patch_runner, _act, _finish
    _patch_runner(monkeypatch, [_act("compute_metrics"), _act("analyze_spectrum"), _finish()])
    res = run_analysis(AnalysisRequest(request_id="corr_agent", input_path=str(weather_csv),
        scene_id="weather", question="温度和湿度是否一起变化", output_dir=str(tmp_path),
        mode="agent", planner="rule", question_focus=True), verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["agent"]["allowed_tools"] == ["compute_metrics"]
    assert res.data["agent"]["tools_run"] == ["compute_metrics"]
    assert res.data["agent"]["rejects"]
    assert len(res.data["metrics"]) == 2
    assert not res.data["spectrum"]


def test_weak_correlation_still_answers_the_question():
    import pandas as pd
    from mtsa.models import CleanDataset, MetricRow, MetricTable, QualityReport
    from mtsa.scenarios.base import ScenarioContext
    from mtsa.scenarios.weather import WeatherAdapter
    metric = MetricRow(metric_id="ts.corr.pearson:temperature~humidity", name="Pearson",
        column="temperature~humidity", value=0.05, method="pearson", formula="cov/(sd_a*sd_b)")
    ctx = ScenarioContext(clean=CleanDataset(frame=pd.DataFrame()),
        plan=focus_weather_plan(plan("温度和湿度是否一起变化")),
        metrics=MetricTable(rows=[metric], generated_by="test", code_ref="test"),
        spectrum=[], tests=[], anomalies=[], change_points=[],
        extra=MetricTable(rows=[], generated_by="test", code_ref="test"), quality=QualityReport())
    conclusions, evidences = WeatherAdapter().conclusions(ctx)
    corr = [c for c in conclusions if c.category == "相关性"]
    assert len(corr) == 1
    assert "0.050" in corr[0].text and "弱" in corr[0].text
    assert any(metric.metric_id in e.metric_ids for e in evidences)


def test_missing_requested_variable_fails_without_broad_report(tmp_path):
    import pandas as pd
    path = tmp_path / "only_temperature.csv"
    pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=30, freq="h"),
                  "temperature": range(30)}).to_csv(path, index=False)
    res = run_analysis(AnalysisRequest(request_id="missing", input_path=str(path),
        scene_id="weather", question="温度和湿度的相关性", output_dir=str(tmp_path / "out"),
        mode="pipeline", planner="rule", question_focus=True), verbose=False)
    assert res.status == "failed"
    assert not (tmp_path / "out/report.md").exists()


def test_open_ended_weather_question_keeps_full_plan():
    base = plan("帮我看看这两年的温度数据有什么值得注意的地方")
    focused = focus_weather_plan(base)
    assert focused.analyses == base.analyses
    assert not focused.parameters.get("question_focus_error")
    assert not focused.parameters.get("question_focus")


def test_question_focus_is_opt_in_and_default_keeps_full_plan(tmp_path, weather_csv):
    # 主线 22 项规则评估与冒烟用例按完整规则计划标定：默认请求不裁剪。
    res = run_analysis(AnalysisRequest(request_id="default_full", input_path=str(weather_csv),
        scene_id="weather", question="分析温度的趋势、周期和异常点",
        output_dir=str(tmp_path), mode="pipeline", planner="rule"), verbose=False)
    assert res.status == "succeeded", res.error
    assert set(res.data["plan"]["target_columns"]) >= {"temperature", "humidity", "pressure"}
    assert len(res.data["plan"]["analyses"]) >= 5
    assert not res.data["plan"]["parameters"].get("question_focus")
