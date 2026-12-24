# -*- coding: utf-8 -*-
"""WiFi CSI 场景：识别、长表复合实体、去噪/相位校准/PCA 指标与端到端产物。"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from mtsa.engine import run_analysis
from mtsa.models import ERR_AGENT_SCENE_UNSUPPORTED, AnalysisRequest
from mtsa.scenarios import csi as csi_scene
from mtsa.scenarios.base import get_adapter

FIX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures")
CSI_CSV = os.path.join(FIX, "csi_v1.csv")


@pytest.fixture(scope="module")
def csi_result(tmp_path_factory):
    out = tmp_path_factory.mktemp("csi")
    req = AnalysisRequest(
        request_id="req_csi", input_path=CSI_CSV,
        question="分析CSI的丢包、去噪、子载波相关性、相位校准、活动片段与异常",
        planner="rule", output_dir=str(out))
    return run_analysis(req, verbose=False)


def _tiny_csi(n_packets: int = 80, with_label: bool = True,
              drop_packets=(20, 21, 22), duplicates: bool = True,
              shuffle: bool = True, seed: int = 3) -> pd.DataFrame:
    """2 天线 × 2 子载波的小型 CSI 长表，可注入乱序/重复/丢包/缺失标签。"""
    rng = np.random.default_rng(seed)
    keep = [i for i in range(n_packets) if i not in set(drop_packets)]
    ts_all = pd.date_range("2024-06-01 10:00:00", periods=n_packets, freq="100ms")
    rows = []
    for pid in keep:
        t = pid / 10.0
        for ant in ("A1", "A2"):
            for sc in ("SC1", "SC2"):
                amp = 1.0 + 0.1 * np.sin(0.7 * t) + rng.normal(0, 0.02)
                if pid == 10 and ant == "A1" and sc == "SC1":
                    amp += 1.2
                phase = (1.3 * int(sc[-1]) + 0.2 * int(ant[-1]) + rng.normal(0, 0.03) + np.pi)
                phase = (phase + np.pi) % (2 * np.pi) - np.pi
                row = {"timestamp": ts_all[pid], "packet_id": pid, "antenna": ant,
                       "subcarrier": sc, "amplitude": float(amp), "phase": float(phase)}
                if with_label:
                    row["activity_label"] = "walk" if 2.0 <= t < 5.0 else "sit"
                rows.append(row)
    df = pd.DataFrame(rows)
    if duplicates:
        # 同一 (实体, 时间) 的真正重复：应被质量检查标出并在清洗阶段按均值合并
        dup = df[(df["packet_id"] == 30)].iloc[:2].copy()
        dup["amplitude"] = dup["amplitude"] + 0.5
        df = pd.concat([df, dup], ignore_index=True)
    if shuffle:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def test_detects_csi_without_explicit_scene(csi_result):
    assert csi_result.status == "succeeded", csi_result.error
    assert csi_result.data["plan"]["scene_id"] == "csi"
    # 长表由 (antenna, subcarrier) 共同标识实体，不能再把跨子载波的同一时刻算成重复
    assert csi_result.data["profile"]["entity_columns"] == ["antenna", "subcarrier"]


def test_csi_pipeline_outputs(csi_result):
    assert csi_result.status == "succeeded", csi_result.error
    data = csi_result.data
    cols = data["plan"]["target_columns"]
    assert len(cols) == 8 and all(c.startswith("amplitude@") for c in cols)
    metrics = {m["metric_id"]: m for m in data["scenario_metrics"]}
    assert abs(metrics["csi.link.packet_loss_rate"]["value"] - 9 / 600) < 1e-9
    assert metrics["csi.link.missing_packets"]["value"] == 9
    assert metrics["csi.signal.snr_db_median"]["value"] > 0     # 信噪比为正 dB
    assert metrics["csi.denoise.hf_db_median"]["value"] > 0
    assert metrics["csi.corr.mean_abs"]["value"] > 0.3
    assert 0 <= metrics["csi.phase.residual_std_rad"]["value"] < 0.2
    assert 0 < metrics["csi.pca.pc1_var_ratio"]["value"] < 1
    assert metrics["csi.activity.segment_count"]["value"] == 3
    assert metrics["csi.activity.distinct_labels"]["value"] == 2

    cats = {c.category for c in csi_result.conclusions}
    assert {"链路质量", "去噪与信噪比", "相关性", "相位校准", "主成分", "周期", "活动片段",
            "异常检测", "变化点", "免责声明"} <= cats
    # 注入的 3 个跳点能被检出，且阈值没有把行走段正常起伏刷成大量异常
    assert 1 <= len(data["anomalies"]) <= 30
    assert any("amplitude@A1/SC1" == a["column"] for a in data["anomalies"])

    tests = data["tests"]
    assert len(tests) == 40
    assert {t["test_id"].split(":", 1)[0] for t in tests} == {
        "adf", "kpss", "ljungbox", "jarque_bera", "mann_kendall"}

    # 频谱：10 Hz 采样必须算得出主频（此前按整秒截断导致 fs=0 / 空结果）
    assert len(data["spectrum"]) == 8
    assert all(s["dominant_freq"] and s["sampling_rate_hz"] == pytest.approx(10.0)
               for s in data["spectrum"])

    fig_ids = {a.artifact_id for a in csi_result.artifacts if a.kind == "figure_interactive"}
    assert {"art_fig_csi_waveform", "art_fig_csi_heatmap", "art_fig_csi_spectrum",
            "art_fig_csi_tf", "art_fig_csi_pca", "art_fig_csi_timeline",
            "art_fig_csi_anomaly"} <= fig_ids
    report = next(a.path for a in csi_result.artifacts if a.kind == "report_md")
    md = open(report, encoding="utf-8").read()
    assert "## 5b. CSI 信号质量与活动片段" in md
    assert "activity_label" in md and "不写回原始 phase" in md
    # 时间戳与实体列全部可定位：没有把相位卷绕误报为“疑似单位变化”
    issues = data["quality"]["issues"]
    assert not any(i["code"] == "POSSIBLE_UNIT_CHANGE" for i in issues)
    assert not any(i["code"] == "DUPLICATE_TIMESTAMPS" for i in issues)
    assert any(i["code"] == "SAMPLING_GAP" for i in issues)


def test_needs_first_screen_answers_csi_question(csi_result):
    needs = {n["analysis"]: n for n in csi_result.data["needs"]}
    assert needs["csi_packet"]["status"] == "answered"
    assert needs["csi_activity"]["status"] == "answered"
    assert needs["corr"]["status"] == "answered"
    assert needs["anomaly"]["status"] == "answered"


def test_csi_helpers_unit():
    # 去噪：白噪声序列经滑动平均后高频差分应被压制
    rng = np.random.default_rng(0)
    s = pd.Series(np.sin(np.arange(200) / 8) + rng.normal(0, 0.2, 200))
    sm = csi_scene.denoise_series(s, 5)
    assert np.nanstd(np.diff(s)) > np.nanstd(np.diff(sm))
    summ = csi_scene.signal_summary(pd.DataFrame({"x": s}), ["x"], 5)
    assert summ["x"]["snr_db"] > 0 and summ["x"]["hf_reduction_db"] > 0

    # 相位校准：带线性斜率的卷绕相位，解卷绕并去线性后残差应很小
    frame = pd.DataFrame(index=pd.RangeIndex(80))
    for k in range(1, 5):
        frame[f"phase@A1/SC{k}"] = (1.4 * k + 0.3 + rng.normal(0, 0.01, 80) + np.pi) % (2 * np.pi) - np.pi
    cal = csi_scene.phase_calibration(frame, list(frame.columns))
    assert cal["residual_std_rad"] < 0.08
    assert cal["wrap_ratio"] > 0
    assert cal["raw_spread_rad"] > 2.0

    # PCA：强共线的两列，PC1 方差解释率应占绝对多数
    z = rng.normal(0, 1, 100)
    frame2 = pd.DataFrame({"a": z + rng.normal(0, 0.05, 100),
                           "b": z + rng.normal(0, 0.05, 100),
                           "c": rng.normal(0, 1, 100)})
    pca = csi_scene.pca_projection(frame2, ["a", "b", "c"])
    # 两个强共线变量 + 一个独立变量：PC1 应解释约 2/3 的标准化方差，且明显大于 PC2
    assert pca["var_ratio"][0] > 0.6
    assert pca["var_ratio"][0] > pca["var_ratio"][1]
    assert pca["n_components_90"] in (1, 2, 3)


def test_csi_dirty_long_table_quality_and_recovery(tmp_path):
    """乱序、重复(同实体同时间)、丢包、缺标签：仍应成功，且问题被正确归因到实体。"""
    df = _tiny_csi(n_packets=80, with_label=True, drop_packets=(20, 21, 22),
                   duplicates=True, shuffle=True)
    p = tmp_path / "csi_dirty.csv"
    df.to_csv(p, index=False)
    req = AnalysisRequest(request_id="req_csi_dirty", input_path=str(p), scene_id="csi",
                          question="分析CSI异常与活动片段", planner="rule",
                          output_dir=str(tmp_path / "out"))
    res = run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    issues = {}
    for i in res.data["quality"]["issues"]:
        issues.setdefault(i["code"], 0)
        issues[i["code"]] += 1
    assert "OUT_OF_ORDER" in issues and "DUPLICATE_TIMESTAMPS" in issues
    assert "SAMPLING_GAP" in issues
    # 重复发生在 (A1/SC1, t) 与 (A2/SC2, t)，清洗按 (时间, 实体) 聚合而非跨实体混在一起
    ops = {o["op"] for o in res.data["clean"]["operations"]}
    assert "composite_group" in ops and "pivot_wide" in ops
    # 乱序输入不影响时间索引单调
    clean = pd.read_csv(os.path.join(tmp_path, "out", "clean_data.csv"),
                        index_col=0, parse_dates=True)
    assert clean.index.is_monotonic_increasing
    assert "activity_label" in clean.columns


def test_csi_without_activity_label_still_runs(tmp_path):
    df = _tiny_csi(n_packets=60, with_label=False, drop_packets=(), duplicates=False)
    p = tmp_path / "csi_nolabel.csv"
    df.to_csv(p, index=False)
    req = AnalysisRequest(request_id="req_csi_nolabel", input_path=str(p), scene_id="csi",
                          question="分析CSI的丢包与异常", planner="rule",
                          output_dir=str(tmp_path / "out_nl"))
    res = run_analysis(req, verbose=False)
    assert res.status == "succeeded", res.error
    assert res.data["plan"]["parameters"]["label_column"] is None
    texts = {c.category: c.text for c in res.conclusions}
    assert "未提供 activity_label" in texts["活动片段"]
    # 无标签时不会伪造活动片段指标
    modes = [m for m in res.data["scenario_metrics"]
             if m["metric_id"] == "csi.activity.segment_count"]
    assert modes and modes[0]["value"] == 0


def test_csi_agent_mode_is_explicitly_unsupported(tmp_path):
    df = _tiny_csi(n_packets=40, drop_packets=(), duplicates=False)
    p = tmp_path / "csi_small.csv"
    df.to_csv(p, index=False)
    req = AnalysisRequest(request_id="req_csi_agent", input_path=str(p), scene_id="csi",
                          question="分析CSI异常", mode="agent", planner="rule",
                          output_dir=str(tmp_path / "out_agent"))
    res = run_analysis(req, verbose=False)
    assert res.status == "failed"
    assert res.error.code == ERR_AGENT_SCENE_UNSUPPORTED
    assert "pipeline" in res.error.details.get("hint", "")
    assert get_adapter("csi").scene_id == "csi"
