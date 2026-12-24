# -*- coding: utf-8 -*-
"""彩票场景：识别、频率/分布/随机性检验、偏置检出、不预测号码边界。"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest
from mtsa.stats_tests import chi_square_uniformity

FIX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures")
LOT_CSV = os.path.join(FIX, "lottery_v1.csv")


@pytest.fixture(scope="module")
def lot_result(tmp_path_factory):
    out = tmp_path_factory.mktemp("lot")
    req = AnalysisRequest(
        request_id="req_lot", input_path=LOT_CSV,
        question="分析号码频率、位置分布、奇偶区间、随机性，能不能预测下一期中奖号码",
        planner="rule", output_dir=str(out))
    return run_analysis(req, verbose=False)


def _make_draws(n_draws: int = 240, bias: float = 0.0, seed: int = 7,
                drop_row: bool = False, duplicate_draw: bool = False,
                shuffle: bool = False, n_red: int = 6, red_max: int = 33,
                blue_max: int = 16) -> pd.DataFrame:
    """双色球式长表：6 红(1..33) + 1 蓝(1..16)。bias>0 时把红球位置 1 偏向号码 1。"""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2020-01-02 20:30:00", periods=n_draws, freq="3D")
    rows = []
    for i in range(n_draws):
        issue = 2020001 + i
        dt = times[i].strftime("%Y-%m-%d %H:%M:%S")
        reds = list(rng.choice(np.arange(1, red_max + 1), size=n_red, replace=False))
        if bias > 0 and rng.random() < bias:
            if 1 not in reds:
                reds[0] = 1
            else:
                reds.remove(1)
                reds.insert(0, 1)
        for pos, num in enumerate(reds, start=1):
            rows.append((issue, dt, int(num), pos, "red"))
        rows.append((issue, dt, int(rng.integers(1, blue_max + 1)), 1, "blue"))
    df = pd.DataFrame(rows, columns=["issue", "draw_time", "number", "position", "region"])
    df["number_max"] = df["region"].map({"red": red_max, "blue": blue_max})
    if drop_row:
        # 第 10 期红球位置 3 的号码为空：质量检查报 MISSING_VALUES，
        # 清洗后该实体列保留空值（不插值伪造号码）
        idx = df[(df["issue"] == 2020011) & (df["region"] == "red") & (df["position"] == 3)].index
        df.loc[idx, "number"] = np.nan
    if duplicate_draw:
        dup = df[df["issue"] == 2020021].copy()
        df = pd.concat([df, dup], ignore_index=True)
    if shuffle:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def test_detects_lottery_and_entity_without_false_duplicates(lot_result):
    assert lot_result.status == "succeeded", lot_result.error
    assert lot_result.data["plan"]["scene_id"] == "lottery"
    assert lot_result.data["profile"]["entity_columns"] == ["region", "position"]
    issues = lot_result.data["quality"]["issues"]
    # 一期内多个位置共享同一开奖时间，但位置不同：不是重复时间戳
    assert not any(i["code"] == "DUPLICATE_TIMESTAMPS" for i in issues)


def test_lottery_tests_and_conclusions(lot_result):
    assert lot_result.status == "succeeded", lot_result.error
    data = lot_result.data
    tests = {t["test_id"]: t for t in data["tests"]}
    for fam in ("lot_freq:red", "lot_freq:blue", "lot_odd_even:red", "lot_zone:red",
                "lot_window:red", "lot_run:red", "lot_run:blue",
                "lot_ljungbox:number@red/1"):
        assert fam in tests, f"缺少彩票专属检验 {fam}"
    # 所有检验都走 Holm 校正并带结论
    for t in tests.values():
        if t["p_value"] is not None:
            assert t.get("p_adjusted") is not None
            assert t["conclusion"]
    assert tests["lot_run:blue"]["p_value"] is not None      # 单号码区域也能算游程

    cats = {c.category for c in lot_result.conclusions}
    assert {"号码频率", "位置分布", "奇偶与区间", "随机性检验", "自相关",
            "时间窗口稳定性", "免责声明"} <= cats
    disclaimer = next(c.text for c in lot_result.conclusions if c.category == "免责声明")
    assert "不预测中奖号码" in disclaimer and "购彩建议" in disclaimer
    for c in lot_result.conclusions:
        assert "预测中奖号码为" not in c.text

    metrics = {m["metric_id"]: m for m in data["scenario_metrics"]}
    assert metrics["lot.total_draws"]["value"] == 500
    assert metrics["lot.range:red"]["value"] == 33
    assert metrics["lot.range:blue"]["value"] == 16
    assert 0 <= metrics["lot.oddeven.odd_ratio:red"]["value"] <= 1
    assert metrics["lot.freq.hottest:red"]["value"] in range(1, 34)
    assert "lot.freq.count:red#1" in metrics

    fig_ids = {a.artifact_id for a in lot_result.artifacts if a.kind == "figure_interactive"}
    assert {"art_fig_lot_freq", "art_fig_lot_heatmap", "art_fig_lot_zone",
            "art_fig_lot_rolling"} <= fig_ids
    report = next(a.path for a in lot_result.artifacts if a.kind == "report_md")
    md = open(report, encoding="utf-8").read()
    assert "## 5b. 号码频率、分布与稳定性" in md
    assert "不能用于预测下一期" in md
    assert "号码频率卡方检验（均匀分布）" in md
    assert "## 7. 统计检验结果" in md


def test_lottery_needs_answers_and_prediction_refusal(lot_result):
    needs = {n["analysis"]: n for n in lot_result.data["needs"]}
    assert needs["lot_freq"]["status"] == "answered"
    assert needs["lot_dist"]["status"] == "answered"
    assert needs["lot_random"]["status"] == "answered"
    assert needs["forecast"]["status"] == "unsupported"
    assert "不预测中奖号码" in needs["forecast"]["summary"]
    assert needs["lot_predict"]["status"] == "answered"


def test_chi_square_uniformity_handles_discrete_support():
    """完美均匀的整数样本必须得到 0 统计量：等宽分箱下各箱整数个数不等，
    按 n/bins 当期望会把离散均匀误判为偏离均匀。"""
    x = np.tile(np.arange(1, 34, dtype=float), 10)
    stat, p, dof = chi_square_uniformity(x)
    assert stat == pytest.approx(0.0, abs=1e-9)
    assert p == pytest.approx(1.0, abs=1e-9)
    assert dof == 9
    # 连续均匀数据保持原口径（不应被当成离散整数处理）
    rng = np.random.default_rng(0)
    stat_c, p_c, dof_c = chi_square_uniformity(rng.random(2000))
    assert p_c > 0.01 and dof_c == 9


def test_biased_draws_are_detected(tmp_path):
    """把红球位置 1 系统偏向号码 1：频率卡方应给出极小 p 并拒绝均匀假设。"""
    df = _make_draws(n_draws=300, bias=0.65, seed=11)
    p = tmp_path / "lot_biased.csv"
    df.to_csv(p, index=False)
    req = AnalysisRequest(request_id="req_lot_bias", input_path=str(p),
                          question="检验号码频率是否均匀", planner="rule",
                          output_dir=str(tmp_path / "out_bias"))
    res = run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["plan"]["scene_id"] == "lottery"
    tests = {t["test_id"]: t for t in res.data["tests"]}
    assert tests["lot_freq:red"]["p_value"] < 1e-6
    assert tests["lot_freq:red"]["reject_null"] is True
    concl = next(c.text for c in res.conclusions
                 if c.category == "号码频率" and c.text.startswith("red"))
    assert "拒绝均匀分布原假设" in concl
    assert "不能拒绝均匀分布原假设" not in concl
    metrics = {m["metric_id"]: m for m in res.data["scenario_metrics"]}
    assert metrics["lot.freq.hottest:red"]["value"] == 1.0
    # 即使检出偏离，也不得给出预测口径
    disclaimer = next(c.text for c in res.conclusions if c.category == "免责声明")
    assert "不预测中奖号码" in disclaimer


def test_missing_row_and_duplicate_draw_are_reported_not_crashing(tmp_path):
    df = _make_draws(n_draws=120, drop_row=True, duplicate_draw=True, shuffle=True)
    p = tmp_path / "lot_dirty.csv"
    df.to_csv(p, index=False)
    req = AnalysisRequest(request_id="req_lot_dirty", input_path=str(p), scene_id="lottery",
                          question="分析号码频率与随机性", planner="rule",
                          output_dir=str(tmp_path / "out_dirty"))
    res = run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    codes = {i["code"] for i in res.data["quality"]["issues"]}
    # 缺失值来自某个 (region, position) 在某期没有记录；时间交错属于重复时间戳
    assert "MISSING_VALUES" in codes
    assert "DUPLICATE_TIMESTAMPS" in codes or "OUT_OF_ORDER" in codes
    # 缺失实体列不会被插值伪造号码
    clean = pd.read_csv(os.path.join(tmp_path, "out_dirty", "clean_data.csv"),
                        index_col=0, parse_dates=True)
    assert clean["number@red/3"].isna().any()


def test_lottery_rejects_trend_override_and_agent(tmp_path):
    df = _make_draws(n_draws=100, seed=5)
    p = tmp_path / "lot_small.csv"
    df.to_csv(p, index=False)
    # 彩票场景显式指定 trend 应中止并列出允许项，不能静默跑趋势
    req = AnalysisRequest(request_id="req_lot_trend", input_path=str(p), scene_id="lottery",
                          question="看号码趋势", planner="rule", analyses=["trend"],
                          output_dir=str(tmp_path / "out_trend"))
    res = run_analysis(req, verbose=False)
    assert res.status == "failed"
    assert res.error.details.get("reason") == "invalid_analyses"
    assert "trend" in res.error.details.get("unsupported", [])

    # 彩票不在 Agent 白名单内：--mode agent 明确失败，不降级伪装成功
    req2 = AnalysisRequest(request_id="req_lot_agent", input_path=str(p), scene_id="lottery",
                           question="分析随机性", planner="rule", mode="agent",
                           output_dir=str(tmp_path / "out_agent"))
    res2 = run_analysis(req2, verbose=False)
    assert res2.status == "failed"
    assert res2.error.code == "AGENT_SCENE_UNSUPPORTED"
