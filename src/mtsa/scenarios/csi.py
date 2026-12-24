# -*- coding: utf-8 -*-
"""WiFi CSI 场景适配器。

输入为长表：timestamp、packet_id、antenna、subcarrier、amplitude、phase、activity_label
（列名可变化，按角色识别）。清洗阶段按 (antenna, subcarrier) 复合实体透视成宽表，
每个实体一列幅度、一列相位（如 `amplitude@A1/SC1`）。

覆盖规范要求：丢包与采样间隔检查、异常点、幅相校准、去噪、滑动统计、
子载波相关性、FFT/功率谱与时频分析、活动片段/变化点识别，以及 PCA 投影。

边界：CSI 只反映无线信道统计特征；活动片段来自数据标签或统计分割，
不等同于人体动作语义识别，也不构成安防/灾害判断。
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..anomaly import MIN_ANOMALY_POINTS, anomaly_window_len, change_point_min_len, examined_series
from ..models import (
    AnalysisPlan,
    CleanDataset,
    Conclusion,
    DatasetProfile,
    Evidence,
    MetricRow,
    MetricTable,
    QualityReport,
)
from .base import ScenarioAdapter, ScenarioContext, register

AMP_HINT = re.compile(r"(amplitude|\bamp\b|幅值|幅度)", re.I)
PHASE_HINT = re.compile(r"(phase|相位)", re.I)
SUBCARRIER_HINT = re.compile(r"(subcarrier|sub_carrier|subcar|子载波|\bsc\b)", re.I)
ANTENNA_HINT = re.compile(r"(antenna|antenna_id|天线|\bant\b)", re.I)
PACKET_HINT = re.compile(r"(packet|packet_id|pkt|包序号|包号)", re.I)
LABEL_HINT = re.compile(r"(activity_label|activity|label|动作|活动标签)", re.I)

CAT = {
    "quality": "数据口径",
    "link": "链路质量",
    "denoise": "去噪与信噪比",
    "corr": "相关性",
    "phase": "相位校准",
    "pca": "主成分",
    "spectrum": "周期",
    "activity": "活动片段",
    "changepoint": "变化点",
    "anomaly": "异常检测",
    "extreme": "极端值",
    "disclaimer": "免责声明",
}


# ---------------------------------------------------------------- 通用工具（viz 也复用）

def entity_of(column: Any) -> str:
    text = str(column)
    return text.split("@", 1)[1] if "@" in text else ""


def cols_with_base(frame: pd.DataFrame, base: Optional[str]) -> list[str]:
    """取某个原始测量列透视后的全部实体列，按实体名排序保证顺序确定。

    宽表输入（没有 `@实体` 后缀）时退回该列本身，保证同一套指标仍可计算。
    """
    if not base:
        return []
    out = [c for c in frame.columns
           if "@" in str(c) and str(c).split("@", 1)[0] == str(base)]
    if out:
        return sorted(out, key=lambda c: entity_of(c))
    if str(base) in frame.columns:
        return [str(base)]
    return []


def denoise_series(s: pd.Series, window: int = 5) -> pd.Series:
    """中心滑动平均去噪（不改原始数据，仅用于派生指标与展示）。"""
    w = max(1, int(window or 1))
    x = pd.to_numeric(s, errors="coerce")
    if w <= 1:
        return x
    return x.rolling(w, center=True, min_periods=1).mean()


def signal_summary(frame: pd.DataFrame, amp_cols: list[str], window: int) -> dict[str, dict]:
    """逐列估计信噪比与去噪后高频起伏下降量（dB）。

    - SNR_dB = 10*log10(mean(平滑信号^2) / var(原始−平滑残差))；
    - 高频下降 = 20*log10(std(diff(raw)) / std(diff(smooth)))，衡量一阶差分被压掉多少。
    """
    out: dict[str, dict] = {}
    for col in amp_cols:
        if col not in frame.columns:
            continue
        s = pd.to_numeric(frame[col], errors="coerce")
        if s.notna().sum() < 8:
            continue
        raw = s.to_numpy(dtype=float)
        smooth = denoise_series(s, window).to_numpy(dtype=float)
        resid = raw - smooth
        # 信号功率取平滑后幅度的均方（含静态分量与慢变化，即二阶矩），
        # 噪声功率取去噪残差的方差。只用「方差」会在 CSI 幅度近乎恒定时得到负 dB；
        # 只用「均值平方」会在零均值振荡信号上失效。
        sig_power = float(np.nanmean(smooth ** 2))
        var_noise = float(np.nanvar(resid))
        snr_db = 10.0 * math.log10(sig_power / var_noise) if var_noise > 0 and sig_power > 0 else None
        d_raw = np.diff(raw)
        d_smooth = np.diff(smooth)
        sd_raw = float(np.nanstd(d_raw))
        sd_smooth = float(np.nanstd(d_smooth))
        hf_db = (20.0 * math.log10(sd_raw / sd_smooth)
                 if sd_raw > 0 and sd_smooth > 0 else None)
        out[col] = {"snr_db": snr_db, "hf_reduction_db": hf_db,
                    "noise_std": float(np.nanstd(resid))}
    return out


def pca_projection(frame: pd.DataFrame, amp_cols: list[str]) -> Optional[dict]:
    """对标准化幅度矩阵做 SVD（PCA），返回前两主成分得分与方差解释率。"""
    cols = [c for c in amp_cols if c in frame.columns]
    if len(cols) < 2 or len(frame) < 5:
        return None
    num = frame[cols].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if len(num) < 5:
        return None
    x = num.to_numpy(dtype=float)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    z = (x - mu) / sd
    u, s, _vt = np.linalg.svd(z, full_matrices=False)
    var = s ** 2
    total = float(var.sum())
    ratio = var / total if total > 0 else np.zeros_like(var)
    scores = u[:, :2] * s[:2] if len(s) >= 2 else u[:, :1] * s[:1]
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    return {
        "index": num.index,
        "scores": scores,
        "var_ratio": ratio,
        "n": int(len(num)),
        "n_components_90": int(np.searchsorted(np.cumsum(ratio), 0.90) + 1),
    }


def phase_calibration(frame: pd.DataFrame, phase_cols: list[str]) -> Optional[dict]:
    """相位线性校准：按天线分组的子载波相位跨子载波解卷绕，再逐时刻线性去趋势。

    返回解卷绕前的相邻跳变（>π，计为卷绕）比例、校准前跨度与校准后残差标准差。
    只做派生评估，不写回原始 phase 列。
    """
    cols = [c for c in phase_cols if c in frame.columns]
    if len(cols) < 2:
        return None
    groups: dict[str, list[str]] = {}
    for c in cols:
        ent = entity_of(c)
        ant = ent.split("/", 1)[0] if "/" in ent else ""
        groups.setdefault(ant, []).append(c)
    residuals: list[np.ndarray] = []
    spread_means: list[float] = []
    wrap_hits = wrap_total = 0
    for ant, members in groups.items():
        if len(members) < 2:
            continue
        def coordinate(column):
            carrier = entity_of(column).rsplit("/", 1)[-1]
            match = re.fullmatch(r"(?:SC)?(-?\d+(?:\.\d+)?)", carrier, re.I)
            if not match:
                raise ValueError(f"子载波 {carrier} 缺少可解析的数值编号，无法线性校准")
            return float(match.group(1))
        members = sorted(members, key=coordinate)
        coordinates = np.asarray([coordinate(c) for c in members])
        if len(np.unique(coordinates)) != len(coordinates):
            raise ValueError("子载波编号重复，无法校准")
        mat = frame[members].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        ok = ~np.isnan(mat).any(axis=1)
        if ok.sum() < 8:
            continue
        raw = mat[ok]
        wrap_hits += int((np.abs(np.diff(raw, axis=1)) > np.pi).sum())
        wrap_total += int(raw.shape[0] * (raw.shape[1] - 1))
        unwrapped = np.unwrap(raw, axis=1)
        spread_means.append(float(np.mean(unwrapped.max(axis=1) - unwrapped.min(axis=1))))
        x = coordinates.copy()
        x = x - x.mean()
        slope = (unwrapped * x).sum(axis=1, keepdims=True) / float((x ** 2).sum())
        fit = slope * x + unwrapped.mean(axis=1, keepdims=True)
        residuals.append((unwrapped - fit).ravel())
    if not residuals:
        return None
    res = np.concatenate(residuals)
    return {
        "residual_std_rad": float(np.std(res)),
        "raw_spread_rad": float(np.mean(spread_means)) if spread_means else None,
        "wrap_ratio": (wrap_hits / wrap_total) if wrap_total else 0.0,
        "subcarriers": sum(len(v) for v in groups.values() if len(v) >= 2),
    }


def activity_segments(frame: pd.DataFrame, label_col: Optional[str],
                      step_seconds: float = 0.0) -> list[dict]:
    """按 activity_label 的连续相同取值切分事件片段。

    返回 [{index, label, start, end, n, duration_s}]；duration 按时间跨度 + 一个采样间隔计。
    """
    if not label_col or label_col not in frame.columns or len(frame) == 0:
        return []
    lab = frame[label_col]
    if lab.notna().sum() == 0:
        return []
    keys = (lab.astype(str) != lab.astype(str).shift()).cumsum()
    out: list[dict] = []
    for _, sub in frame.groupby(keys, sort=False):
        v = sub[label_col].dropna()
        if v.empty:
            continue
        first, last = sub.index[0], sub.index[-1]
        try:
            span = float((last - first).total_seconds())
        except (AttributeError, TypeError):
            span = float(max(len(sub) - 1, 0))
        dur = span + (step_seconds if step_seconds > 0 else 0.0)
        out.append({"index": len(out) + 1, "label": str(v.iloc[0]),
                    "start": str(first), "end": str(last),
                    "n": int(len(sub)), "duration_s": float(dur)})
    return out


def spectrogram_data(frame: pd.DataFrame, amp_cols: list[str]) -> Optional[dict]:
    """对全子载波平均幅度做短时傅里叶变换（STFT），返回频率、时间与 dB 功率矩阵。"""
    from scipy import signal as sp_signal
    cols = [c for c in amp_cols if c in frame.columns]
    if not cols or len(frame) < 32:
        return None
    from ..freq import longest_regular_segment
    mean_amp = longest_regular_segment(frame[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1))
    if len(mean_amp) < 32:
        return None
    if isinstance(mean_amp.index, pd.DatetimeIndex) and len(mean_amp) > 2:
        dt = np.diff(mean_amp.index.values).astype("timedelta64[ns]").astype(float) / 1e9
        dt = dt[dt > 0]
        step = float(np.median(dt)) if len(dt) else 1.0
    else:
        step = 1.0
    fs = 1.0 / step if step > 0 else 1.0
    nperseg = int(min(128, max(16, 2 ** int(math.log2(max(16, len(mean_amp) // 6))))))
    nperseg = min(nperseg, len(mean_amp))
    freqs, times, sxx = sp_signal.spectrogram(
        mean_amp.to_numpy(dtype=float), fs=fs, window="hann",
        nperseg=nperseg, noverlap=nperseg // 2, scaling="density", mode="psd")
    power_db = 10.0 * np.log10(np.maximum(sxx, 1e-12))
    if isinstance(mean_amp.index, pd.DatetimeIndex):
        t0 = mean_amp.index[0]
        time_axis = [t0 + pd.Timedelta(seconds=float(t)) for t in times]
    else:
        time_axis = [float(t) for t in times]
    return {"freqs": freqs, "times": time_axis, "power_db": power_db, "fs": fs,
            "nperseg": nperseg, "segment_start": str(mean_amp.index[0]),
            "segment_end": str(mean_amp.index[-1]), "segment_points": len(mean_amp)}


def subcarrier_matrix(frame: pd.DataFrame, amp_cols: list[str], max_points: int = 400) -> dict:
    """取得「实体 × 时间」的幅度矩阵（按时间等间隔抽样，最多 max_points 列）。"""
    cols = [c for c in amp_cols if c in frame.columns]
    num = frame[cols].apply(pd.to_numeric, errors="coerce")
    if len(num) > max_points:
        idx = np.linspace(0, len(num) - 1, max_points).astype(int)
        num = num.iloc[idx]
    return {"entities": [entity_of(c) or c for c in cols],
            "times": list(num.index),
            "z": num.to_numpy(dtype=float).T}


# ---------------------------------------------------------------- 适配器

def _roles(frame: pd.DataFrame) -> dict[str, Optional[str]]:
    """按列名识别 CSI 各角色；只做列名匹配，不做内容猜测。"""
    roles: dict[str, Optional[str]] = {
        "amplitude": None, "phase": None, "subcarrier": None,
        "antenna": None, "packet": None, "label": None,
    }
    for col in frame.columns:
        name = str(col)
        low = name.lower()
        if roles["label"] is None and LABEL_HINT.search(low):
            roles["label"] = col
        elif roles["amplitude"] is None and AMP_HINT.search(name):
            roles["amplitude"] = col
        elif roles["phase"] is None and PHASE_HINT.search(name):
            roles["phase"] = col
        elif roles["subcarrier"] is None and SUBCARRIER_HINT.search(low):
            roles["subcarrier"] = col
        elif roles["antenna"] is None and ANTENNA_HINT.search(low):
            roles["antenna"] = col
        elif roles["packet"] is None and PACKET_HINT.search(low):
            roles["packet"] = col
    return roles


def _entity_columns(frame: pd.DataFrame, roles: dict[str, Optional[str]]) -> list[str]:
    cols: list[str] = []
    for key in ("antenna", "subcarrier"):
        c = roles.get(key)
        if c and c in frame.columns and int(frame[c].nunique(dropna=True)) >= 2:
            cols.append(c)
    if cols:
        return cols
    # 没有角色列时退回普通数值分组列（可能仍可用）
    return []


class CsiAdapter(ScenarioAdapter):
    scene_id = "csi"
    name = "WiFi CSI 信道状态分析"

    # ---------------- 场景识别 ----------------
    def detect(self, frame: pd.DataFrame, profile: DatasetProfile) -> float:
        roles = _roles(frame)
        weight = {"amplitude": 0.35, "phase": 0.20, "subcarrier": 0.20,
                  "antenna": 0.15, "label": 0.10, "packet": 0.10}
        hit = sum(w for k, w in weight.items() if roles.get(k))
        core = bool(roles.get("amplitude") or roles.get("phase"))
        n_roles = sum(1 for k in ("amplitude", "phase", "subcarrier", "antenna", "label")
                      if roles.get(k))
        if not core or n_roles < 2:
            return 0.0
        return round(min(1.0, hit), 4)

    # ---------------- 分析计划 ----------------
    def plan(self, question: str, profile: DatasetProfile, quality: QualityReport,
             frame: pd.DataFrame) -> AnalysisPlan:
        roles = _roles(frame)
        amp = roles["amplitude"]
        phase = roles["phase"]
        target_raw = amp if amp else (phase or (profile.numeric_columns[0] if profile.numeric_columns else None))
        targets = [target_raw] if target_raw else list(profile.numeric_columns[:3])

        entity_cols = _entity_columns(frame, roles)
        med_sec = profile.time_axis.median_interval_seconds if profile.time_axis else None
        rate = (1.0 / med_sec) if med_sec and med_sec > 0 else None
        carry = [roles["label"]] if roles["label"] in frame.columns else []
        exclude = [c for c in (roles["packet"], roles["antenna"], roles["subcarrier"])
                   if c and c in frame.columns]
        params: dict[str, Any] = {
            "amplitude_column": amp,
            "phase_column": phase,
            "subcarrier_column": roles["subcarrier"],
            "antenna_column": roles["antenna"],
            "packet_column": roles["packet"],
            "label_column": roles["label"],
            "sampling_rate_hz": rate,
            "denoise_window": 5,
            "rolling_window": 10,
            "max_lag": 10,
            # 稳健 Z 阈值：10 Hz 短样本里静止/行走两段的噪声水平差 2–3 倍，
            # 5σ 会把行走段的正常起伏判成异常（合成样例实测 277 个）；注入跳点仍在 30σ 量级。
            "anomaly_threshold": 10.0,
        }
        if len(entity_cols) >= 2:
            params["group_key_columns"] = entity_cols
        if carry:
            params["carry_columns"] = carry
        if exclude:
            params["exclude_columns"] = exclude
        return AnalysisPlan(
            scene_id="csi",
            scene_confidence=0.0,
            question=question,
            target_columns=targets,
            group_column=entity_cols[-1] if entity_cols else None,
            resample_rule=None,
            analyses=["spectrum", "corr", "extreme", "anomaly", "changepoint", "test"],
            parameters=params,
            not_supported=["seasonal", "forecast", "factors", "trend"],
        )

    # ---------------- 专属指标 ----------------
    def extra_metrics(self, clean: CleanDataset, plan: AnalysisPlan) -> MetricTable:
        frame = clean.frame
        p = plan.parameters or {}
        rows: list[MetricRow] = []

        def add(mid, name, col, value, unit, method, formula, window=None, group=None):
            rows.append(MetricRow(
                metric_id=mid, name=name, column=str(col or ""), group=group,
                value=None if value is None or (isinstance(value, float) and not np.isfinite(value)) else float(value),
                unit=unit, window=window, method=method, formula=formula,
            ))

        amp_cols = cols_with_base(frame, p.get("amplitude_column"))
        if not amp_cols:
            amp_cols = [c for c in plan.target_columns if c in frame.columns]
        phase_cols = cols_with_base(frame, p.get("phase_column"))
        window = int(p.get("denoise_window", 5) or 5)

        # 1) 采样间隔 / 丢包（按时间轴缺口估计，不依赖 packet_id 是否保留）
        med_dt = None
        if isinstance(frame.index, pd.DatetimeIndex) and len(frame) > 2:
            d = np.diff(frame.index.values).astype("timedelta64[ns]").astype(float) / 1e9
            d = d[np.isfinite(d) & (d > 0)]
            if len(d):
                med_dt = float(np.median(d))
                missing = int(np.sum(np.maximum(np.rint(d / med_dt) - 1, 0)))
                denom = len(frame) + missing
                add("csi.link.median_interval_s", "采样间隔中位数", "", med_dt, "秒",
                    "median_diff", "median(diff(t))")
                add("csi.link.interval_cv", "采样间隔变异系数", "",
                    float(np.std(d) / med_dt) if med_dt > 0 else None, None,
                    "std_over_mean", "std(diff(t)) / median(diff(t))")
                add("csi.link.missing_packets", "估计丢包数", "", float(missing), "个",
                    "gap_count", "sum(round(dt/median_dt) - 1)")
                add("csi.link.packet_loss_rate", "丢包率", "",
                    float(missing / denom) if denom > 0 else 0.0, None,
                    "gap_ratio", "missing / (observed_rows + missing)")
                add("csi.link.max_gap_s", "最大采样间隔", "", float(np.max(d)), "秒",
                    "max_diff", "max(diff(t))")

        # 2) 信噪比与去噪（中心滑动平均）
        sig = signal_summary(frame, amp_cols, window)
        snrs, hfs = [], []
        for col, info in sig.items():
            if info["snr_db"] is not None:
                add(f"csi.signal.snr_db:{col}", "滑动平均估计信噪比", col, info["snr_db"], "dB",
                    "moving_average_snr",
                    f"10*log10(mean(smooth^2) / var(x - smooth)), smooth=rolling_mean(x,{window},center=1)")
                snrs.append(info["snr_db"])
            if info["hf_reduction_db"] is not None:
                add(f"csi.denoise.hf_reduction_db:{col}", "去噪后高频差分下降", col,
                    info["hf_reduction_db"], "dB", "diff_std_ratio",
                    f"20*log10(std(diff(x)) / std(diff(rolling_mean(x,{window},center=1))))")
                hfs.append(info["hf_reduction_db"])
            add(f"csi.signal.noise_std:{col}", "去噪残差标准差", col, info["noise_std"], None,
                "residual_std", "std(x - rolling_mean)")
        if snrs:
            add("csi.signal.snr_db_median", "信噪比中位数（跨子载波）", "", float(np.median(snrs)),
                "dB", "median", "median(snr_db)")
        if hfs:
            add("csi.denoise.hf_db_median", "去噪高频下降中位数（跨子载波）", "",
                float(np.median(hfs)), "dB", "median", "median(hf_reduction_db)")

        # 3) 子载波相关性（幅度矩阵 Pearson）
        if len(amp_cols) >= 2:
            num = frame[amp_cols].apply(pd.to_numeric, errors="coerce")
            corr = num.corr(min_periods=10)
            pairs = []
            for i, a in enumerate(amp_cols):
                for b in amp_cols[i + 1:]:
                    v = corr.loc[a, b]
                    if pd.notna(v):
                        pairs.append((abs(float(v)), float(v), a, b))
            if pairs:
                pairs.sort(key=lambda x: x[0], reverse=True)
                absv, signed, a, b = pairs[0]
                add("csi.corr.mean_abs", "子载波幅度相关绝对值均值", "",
                    float(np.mean([x[0] for x in pairs])), None, "mean_abs_pearson",
                    "mean(|corr(x_i, x_j)|), i<j")
                add("csi.corr.max_abs", "最强子载波幅度相关（绝对值）", f"{a}~{b}", absv, None,
                    "max_abs_pearson", f"corr({a}, {b})={signed:.4f}")
                add("csi.corr.pair_count", "参与相关的子载波对数", "", float(len(pairs)), "对",
                    "count", "n*(n-1)/2")

        # 4) 相位校准（解卷绕 + 线性去趋势）
        if phase_cols:
            cal = phase_calibration(frame, phase_cols)
            if cal:
                add("csi.phase.residual_std_rad", "相位线性校准后残差标准差", "",
                    cal["residual_std_rad"], "rad", "unwrap_linear_detrend",
                    "std(phase_unwrapped - linear_fit_per_timestamp)")
                add("csi.phase.raw_spread_rad", "校准前相位跨度均值", "",
                    cal["raw_spread_rad"], "rad", "unwrap_span",
                    "mean(max(phase_unwrapped) - min(phase_unwrapped))")
                add("csi.phase.wrap_ratio", "相邻子载波相位卷绕比例", "", cal["wrap_ratio"], None,
                    "wrap_ratio", "mean(|diff(phase,axis=subcarrier)| > pi)")
                add("csi.phase.subcarrier_count", "参与相位校准的子载波数", "",
                    float(cal["subcarriers"]), "个", "count", "参与校准的 phase 列数")

        # 5) PCA（标准化幅度矩阵 SVD）
        pca = pca_projection(frame, amp_cols)
        if pca:
            add("csi.pca.pc1_var_ratio", "PC1 方差解释率", "", float(pca["var_ratio"][0]), None,
                "svd_pca", "s[0]^2 / sum(s^2)（标准化后）")
            if len(pca["var_ratio"]) > 1:
                add("csi.pca.pc2_var_ratio", "PC2 方差解释率", "",
                    float(pca["var_ratio"][1]), None, "svd_pca",
                    "s[1]^2 / sum(s^2)（标准化后）")
            add("csi.pca.components_90", "达到 90% 方差所需主成分数", "",
                float(pca["n_components_90"]), "个", "cumulative_var",
                "argmin_k(cumsum(var_ratio) >= 0.90) + 1")
            add("csi.pca.samples", "参与 PCA 的完整样本数", "", float(pca["n"]), "个",
                "count", "dropna(how='any').shape[0]")

        # 6) 活动片段（按 activity_label 连续取值切分）
        label_col = p.get("label_column")
        segs = activity_segments(frame, label_col, med_dt or 0.0)
        if segs:
            add("csi.activity.segment_count", "活动/状态片段数", "", float(len(segs)), "段",
                "label_run_count", "count(runs of activity_label)")
            add("csi.activity.distinct_labels", "不同 activity_label 数", "",
                float(len({s["label"] for s in segs})), "类", "nunique", "nunique(activity_label)")
            add("csi.activity.total_duration_s", "片段总时长", "",
                float(sum(s["duration_s"] for s in segs)), "秒", "sum", "sum(run_duration_s)")
            for s in segs[:MAX_SEGMENTS_IN_METRICS]:
                add(f"csi.activity.segment:{s['index']}",
                    f"活动片段 {s['index']}（{s['label']}）", s["label"], s["duration_s"],
                    "秒", "label_run_duration",
                    f"连续相同 activity_label 的段，{s['n']} 个采样点",
                    window=f"{s['start']}~{s['end']}", group=s["label"])
        else:
            add("csi.activity.segment_count", "活动/状态片段数", "", 0.0, "段",
                "label_run_count", "无 activity_label 列或全为空")

        return MetricTable(rows=rows, generated_by="mtsa.scenarios.csi.extra_metrics",
                           code_ref="src/mtsa/scenarios/csi.py::CsiAdapter.extra_metrics")

    # ---------------- 图表 ----------------
    def figure_specs(self, plan: AnalysisPlan) -> list[dict]:
        cols = list(plan.target_columns)
        if not cols:
            return []
        return [
            {"id": "csi_waveform", "kind": "csi_waveform",
             "title": "原始与去噪波形（子载波幅度）", "columns": cols[:2],
             "denoise_window": int(plan.parameters.get("denoise_window", 5) or 5)},
            {"id": "csi_heatmap", "kind": "csi_heatmap",
             "title": "子载波幅度热力图（时间 × 子载波）", "columns": cols},
            {"id": "csi_spectrum", "kind": "spectrum",
             "title": "子载波幅度功率谱（Welch）", "columns": cols[:4]},
            {"id": "csi_tf", "kind": "csi_spectrogram",
             "title": "时频图（全子载波平均幅度 STFT）", "columns": cols},
            {"id": "csi_pca", "kind": "csi_pca",
             "title": "PCA 投影（PC1–PC2）", "columns": cols},
            {"id": "csi_timeline", "kind": "csi_timeline",
             "title": "活动片段与事件时间线", "columns": cols},
            {"id": "csi_anomaly", "kind": "anomaly",
             "title": "异常点与变化点（代表子载波）", "columns": cols[:2],
             "label_map": {c: (entity_of(c) or c) for c in cols[:2]}},
        ]

    # ---------------- 报告章节 ----------------
    def report_sections(self, ctx: ScenarioContext) -> list[tuple[str, list[str]]]:
        from ..report import _fmt, _md_table
        frame = ctx.clean.frame
        p = ctx.plan.parameters or {}
        amp_cols = cols_with_base(frame, p.get("amplitude_column")) or list(ctx.plan.target_columns)

        def mv(mid):
            r = ctx.metric(mid)
            return r.value if r is not None and r.value is not None else None

        rows = []
        for label, mid, unit in (
            ("丢包率（按时间轴缺口估计）", "csi.link.packet_loss_rate", None),
            ("估计丢包数", "csi.link.missing_packets", "个"),
            ("采样间隔中位数", "csi.link.median_interval_s", "秒"),
            ("最大采样间隔", "csi.link.max_gap_s", "秒"),
            ("信噪比中位数（滑动平均估计）", "csi.signal.snr_db_median", "dB"),
            ("去噪高频下降中位数", "csi.denoise.hf_db_median", "dB"),
            ("子载波相关绝对值均值", "csi.corr.mean_abs", None),
            ("相位校准残差标准差", "csi.phase.residual_std_rad", "rad"),
            ("相位卷绕比例", "csi.phase.wrap_ratio", None),
            ("PCA PC1 方差解释率", "csi.pca.pc1_var_ratio", None),
            ("PCA PC2 方差解释率", "csi.pca.pc2_var_ratio", None),
        ):
            v = mv(mid)
            text = "—" if v is None else (
                f"{v:.2%}" if "rate" in mid or "ratio" in mid else _fmt(v))
            rows.append([label, text + (f" {unit}" if unit and v is not None else "")])
        lines = [_md_table(["项目", "取值"], rows), ""]
        max_r = ctx.metric("csi.corr.max_abs")
        if max_r is not None and max_r.value is not None:
            lines += [f"最强子载波相关对：`{max_r.column}`（|r|={max_r.value:.3f}）。", ""]

        segs = activity_segments(frame, p.get("label_column"), _median_step(frame))
        if segs:
            lines += ["### 活动片段（activity_label 连续段）", ""]
            src = [_md_table(["序号", "标签", "起始", "结束", "时长（秒）", "点数"],
                             [[str(s["index"]), s["label"], s["start"], s["end"],
                               f"{s['duration_s']:.2f}", str(s["n"])] for s in segs[:40]])]
            if len(segs) > 40:
                src += ["", f"> 仅列前 40 段，共 {len(segs)} 段。"]
            src += ["", "> 片段边界来自数据自带的 activity_label；标签语义未在本次分析中验证。"]
            lines += src + [""]
        else:
            lines += ["未提供 activity_label（或为空），不做活动片段划分；活动变化见第 8 节变化点。", ""]
        lines += ["### 口径说明", "",
                  f"- 去噪：窗口 {int(p.get('denoise_window', 5) or 5)} 的中心滑动平均，只用于派生指标与展示，不替换原始观测；",
                  "- 相位校准：按天线跨子载波解卷绕 + 逐时刻线性去趋势，只做派生评估、不写回原始 phase 列；",
                  "- 子载波相关性：幅度宽表两两 Pearson 相关（非因果）。"]
        return [("## 5b. CSI 信号质量与活动片段", lines)]

    # ---------------- 结论 ----------------
    def conclusions(self, ctx: ScenarioContext) -> tuple[list[Conclusion], list[Evidence]]:
        conclusions: list[Conclusion] = []
        evidences: list[Evidence] = []
        nid = [0]
        p = ctx.plan.parameters or {}

        def add(category, text, metric_ids, artifact_ids, code_ref, caveat="",
                data_refs=(), support="supported", support_reason=""):
            nid[0] += 1
            eid = f"ev_csi_{nid[0]:03d}"
            evidences.append(Evidence(evidence_id=eid, claim=text, metric_ids=list(metric_ids),
                                      artifact_ids=list(artifact_ids), code_ref=code_ref,
                                      caveat=caveat, data_refs=list(data_refs)))
            conclusions.append(Conclusion(conclusion_id=f"con_{nid[0]:03d}", category=category,
                                          text=text, evidence_ids=[eid], limitations=caveat,
                                          support=support, support_reason=support_reason))

        def m(mid):
            return ctx.metric(mid)

        frame = ctx.clean.frame
        amp_cols = cols_with_base(frame, p.get("amplitude_column")) or list(ctx.plan.target_columns)
        n_cols = len(amp_cols)

        # 1) 数据质量口径
        issues = list(ctx.quality.issues)
        if issues:
            for i, iss in enumerate(issues[:6]):
                where = []
                if iss.column:
                    where.append(f"列 {iss.column}")
                if iss.group:
                    where.append(f"分组 {iss.group}")
                prefix = ("，".join(where) + " ") if where else ""
                add(CAT["quality"],
                    f"{iss.code}：{prefix}{iss.detail}（数量 {iss.count}）。",
                    [], ["art_clean_csv"], "src/mtsa/quality.py::check_quality",
                    "质量检查只报告，不修改原始数据；对应清洗动作见报告第 4 节",
                    data_refs=[f"data.quality.issues[{i}]"])
            if len(issues) > 6:
                add(CAT["quality"],
                    f"另有 {len(issues) - 6} 条质量问题未逐条列出，详见报告第 2 节。",
                    [], ["art_clean_csv"], "src/mtsa/quality.py::check_quality",
                    data_refs=["data.quality.issues"])
        else:
            add(CAT["quality"],
                f"未发现数据质量问题（已检查 {len(ctx.quality.missing_ratio or {})} 个数值列的缺失率、"
                "时间轴重复/乱序/解析率、采样缺口、异常候选与疑似单位变化）。",
                [], [], "src/mtsa/quality.py::check_quality",
                "检查项之外仍需业务确认：非数值列只查时间轴；CSI 的相位卷绕属于物理现象，"
                "由相位校准处理，不当作质量问题")

        # 2) 信号质量（丢包 / 采样间隔）
        loss, miss = m("csi.link.packet_loss_rate"), m("csi.link.missing_packets")
        maxgap, medint = m("csi.link.max_gap_s"), m("csi.link.median_interval_s")
        if loss and miss and maxgap:
            add(CAT["link"],
                f"按时间轴缺口估计丢包 {int(round(miss.value))} 个（丢包率 {loss.value:.2%}），"
                f"采样间隔中位数 {medint.value:.3f} s，最大间隔 {maxgap.value:.3f} s；"
                "清洗阶段不对实体列插值，缺口保留在原位。",
                [r.metric_id for r in (loss, miss, maxgap, medint) if r],
                ["art_fig_csi_timeline", "art_fig_csi_waveform"],
                "src/mtsa/scenarios/csi.py::CsiAdapter.extra_metrics",
                "丢包数按「时间间隔/中位间隔」估计，不等同于发送端计数；packet_id 存在跳号时"
                "以时间轴为准")
        else:
            add(CAT["link"], "未发现采样缺口（时间轴等间隔；无法估计丢包）。",
                [], ["art_fig_csi_timeline"], "src/mtsa/scenarios/csi.py::CsiAdapter.extra_metrics",
                "未发现缺口不等于没有丢包：仅按时间轴判断")

        # 3) 去噪与信噪比
        snr, hf = m("csi.signal.snr_db_median"), m("csi.denoise.hf_db_median")
        window = int(p.get("denoise_window", 5) or 5)
        if snr and hf and snr.value is not None and hf.value is not None:
            add(CAT["denoise"],
                f"对 {n_eff(frame, amp_cols)} 条幅度序列做窗口 {window} 的中心滑动平均："
                f"高频一阶差分标准差中位下降 {hf.value:.2f} dB，信噪比中位数 {snr.value:.2f} dB；"
                "去噪仅用于派生指标与展示，不替换原始观测参与检测与检验。",
                [snr.metric_id, hf.metric_id],
                ["art_fig_csi_waveform"], "src/mtsa/scenarios/csi.py::signal_summary",
                "信噪比按滑动平均的残差方差估计，依赖窗口大小；窗口越大 SNR 越高，不能跨窗口比较")
        else:
            add(CAT["denoise"], "幅度序列长度不足，未估计信噪比与去噪效果。",
                [], ["art_fig_csi_waveform"], "src/mtsa/scenarios/csi.py::signal_summary",
                "样本不足时不给替代数值")

        # 4) 子载波相关性
        mean_abs, max_abs, pairs = m("csi.corr.mean_abs"), m("csi.corr.max_abs"), m("csi.corr.pair_count")
        if mean_abs and max_abs and mean_abs.value is not None:
            add(CAT["corr"],
                f"{int(round(pairs.value)) if pairs else 0} 对子载波幅度两两相关系数的绝对值均值为 "
                f"{mean_abs.value:.3f}，最强一对 {max_abs.column} 为 {max_abs.value:.3f}。",
                [r.metric_id for r in (mean_abs, max_abs) if r],
                ["art_fig_csi_heatmap"], "src/mtsa/scenarios/csi.py::CsiAdapter.extra_metrics",
                "相关不等于因果；同一根天线/相邻子载波本就共享多径环境，高相关不能当作独立证据，"
                "也不能直接等同于人体存在")
        else:
            add(CAT["corr"], "幅度子载波不足 2 条，无法计算子载波相关性。",
                [], ["art_fig_csi_heatmap"], "src/mtsa/scenarios/csi.py::CsiAdapter.extra_metrics",
                "至少需要 2 个子载波")

        # 5) 相位校准
        res, spread, wrap = (m("csi.phase.residual_std_rad"), m("csi.phase.raw_spread_rad"),
                             m("csi.phase.wrap_ratio"))
        if res and res.value is not None:
            add(CAT["phase"],
                f"相位按天线跨子载波解卷绕并逐时刻线性去趋势后，残差标准差 {res.value:.4f} rad"
                f"（校准前跨度均值 {spread.value:.3f} rad；相邻子载波 2π 卷绕比例 {wrap.value:.2%}）。",
                [r.metric_id for r in (res, spread, wrap) if r and r.value is not None],
                ["art_fig_csi_heatmap"], "src/mtsa/scenarios/csi.py::phase_calibration",
                "校准为线性相位假设下的派生评估，不写回原始 phase 列；多径严重或非线性相位失真时"
                "残差会偏高")
        else:
            add(CAT["phase"], "缺少相位列或子载波数不足（<2），未执行幅相校准。",
                [], ["art_fig_csi_heatmap"], "src/mtsa/scenarios/csi.py::phase_calibration",
                "未执行不是「相位质量良好」")

        # 6) PCA
        pc1, pc2, n90 = m("csi.pca.pc1_var_ratio"), m("csi.pca.pc2_var_ratio"), m("csi.pca.components_90")
        if pc1 and pc1.value is not None and pc2 and pc2.value is not None:
            add(CAT["pca"],
                f"标准化幅度矩阵的 PCA：PC1 解释 {pc1.value:.2%} 方差，PC2 {pc2.value:.2%}，"
                f"合计 {(pc1.value + pc2.value):.2%}；达到 90% 方差需 {int(round(n90.value))} 个主成分。",
                [r.metric_id for r in (pc1, pc2, n90) if r],
                ["art_fig_csi_pca"], "src/mtsa/scenarios/csi.py::pca_projection",
                "线性 PCA 只概括子载波共同起伏；主成分是统计投影，没有天然的物理/动作含义")

        # 7) 频谱/周期
        if ctx.spectrum:
            s0 = ctx.spectrum[0]
            if s0.dominant_freq:
                add(CAT["spectrum"],
                    f"{s0.column} 的 Welch 功率谱主频 {s0.dominant_freq:.4g} Hz（对应周期 "
                    f"{s0.dominant_period}），低/中/高频能量占比 "
                    f"{s0.band_power.get('低频', 0):.2%} / {s0.band_power.get('中频', 0):.2%} / "
                    f"{s0.band_power.get('高频', 0):.2%}；全部 {len(ctx.spectrum)} 条子载波的主频见结果文件。",
                    [], ["art_fig_csi_spectrum"], "src/mtsa/freq.py::analyze_spectrum",
                    "Welch 主频分辨率受 nperseg 与采样时长限制；短样本下周期估计不稳定",
                    data_refs=["data.spectrum[0]"])
        else:
            add(CAT["spectrum"], "本次未执行频谱分析或样本不足，未估计主频。",
                [], ["art_fig_csi_spectrum"], "src/mtsa/freq.py::analyze_spectrum",
                "未执行 ≠ 没有周期成分")

        # 8) 活动片段
        seg_count = m("csi.activity.segment_count")
        if seg_count and seg_count.value:
            seg_rows = [r for r in ctx.extra.rows if r.metric_id.startswith("csi.activity.segment:")]
            parts = []
            for r in seg_rows[:4]:
                parts.append(f"{r.column}（{r.window}，{r.value:.2f} s）" if r.value is not None
                             else f"{r.column}（{r.window}）")
            more = "；另有片段见指标表" if int(round(seg_count.value)) > len(seg_rows[:4]) else ""
            add(CAT["activity"],
                f"按 activity_label 连续相同取值切分为 {int(round(seg_count.value))} 段，"
                f"共 {int(round(m('csi.activity.distinct_labels').value))} 类标签："
                + "；".join(parts) + more + "。",
                [seg_count.metric_id] + [r.metric_id for r in seg_rows[:4]],
                ["art_fig_csi_timeline"], "src/mtsa/scenarios/csi.py::activity_segments",
                "片段边界来自数据自带标签，标签本身的准确性未在本次分析中验证；"
                "没有标签时本结论只报告未切分")
        else:
            add(CAT["activity"],
                "未提供 activity_label（或全为空），未按标签切分活动片段；"
                "活动变化改由第 8 节变化点检测与统计检验间接反映。",
                [], ["art_fig_csi_timeline"], "src/mtsa/scenarios/csi.py::activity_segments",
                "无标签不等于无活动；标签缺失时不做语义推断")

        # 9) 异常检测（受工具门控）
        n_anom = len(ctx.anomalies)
        if not ctx.tool_ran("detect_anomalies"):
            add(CAT["anomaly"], "本次未执行异常检测，`data.anomalies` 为空不能解读为「未发现异常」。",
                [], ["art_fig_csi_anomaly"], "src/mtsa/scenarios/csi.py::conclusions",
                "工具未执行 ≠ 未检出")
        elif not n_anom:
            n_run = examined_series(frame, ctx.plan.target_columns, MIN_ANOMALY_POINTS)
            thr = float(p.get("anomaly_threshold") or 0)
            win = anomaly_window_len(len(frame), p)
            add(CAT["anomaly"],
                f"未检出异常点：已对 {n_run}/{len(ctx.plan.target_columns)} 条目标序列执行稳健 z 检测"
                f"（阈值 {thr:g}σ，滚动窗口 {win} 点；插补点不计入）。",
                [], ["art_fig_csi_anomaly"], "src/mtsa/scenarios/csi.py::conclusions",
                "只覆盖单点偏离；缓慢漂移与整段偏移不在判据内")
        else:
            top = max(ctx.anomalies, key=lambda a: abs(a.score))
            top_idx = next(i for i, a in enumerate(ctx.anomalies) if a is top)
            add(CAT["anomaly"],
                f"检出 {n_anom} 个异常点，覆盖 {len({a.column for a in ctx.anomalies})} 条序列；"
                f"偏离最大的是 {top.column} 在 {top.timestamp}（稳健 Z={top.score:.2f}，值 {top.value:.4g}）。",
                [], ["art_fig_csi_anomaly"], "src/mtsa/scenarios/csi.py::conclusions",
                "异常点是相对自身基线的统计偏离；可能是跳点/干扰，也可能是有意义的真实动作，需核对",
                data_refs=[f"data.anomalies[{top_idx}]"])
        # 10) 变化点
        n_cp = len(ctx.change_points)
        if not ctx.tool_ran("detect_change_points"):
            add(CAT["changepoint"],
                "本次未执行变化点检测，`data.change_points` 为空不能解读为「无状态变化」。",
                [], ["art_fig_csi_anomaly"], "src/mtsa/scenarios/csi.py::conclusions",
                "工具未执行 ≠ 未检出")
        elif not n_cp:
            min_len = change_point_min_len(len(frame))
            n_run = examined_series(frame, ctx.plan.target_columns, 4 * min_len)
            add(CAT["changepoint"],
                f"未检出均值突变（已对 {n_run}/{len(ctx.plan.target_columns)} 条目标序列做 SSE 二分 + "
                f"局部信噪比判据，最小段长 {min_len} 点）。",
                [], ["art_fig_csi_anomaly"], "src/mtsa/scenarios/csi.py::conclusions",
                "判据只覆盖均值突变；幅度方差/多普勒变化引起的状态切换不一定表现为均值跳变，"
                "此时应看活动标签或方差类特征")
        else:
            cp = max(ctx.change_points, key=lambda c: abs(c.statistic))
            cp_idx = next(i for i, c in enumerate(ctx.change_points) if c is cp)
            add(CAT["changepoint"],
                f"检出 {n_cp} 个变化点，覆盖 {len({c.column for c in ctx.change_points})} 条序列；"
                f"最强一处在 {cp.column} 的 {cp.timestamp}（{cp.kind}，统计量 {cp.statistic:.2f}）。",
                [], ["art_fig_csi_anomaly"], "src/mtsa/scenarios/csi.py::conclusions",
                "变化点定位误差约为窗口一半；只反映均值水平突变，不是精确动作发生时刻",
                data_refs=[f"data.change_points[{cp_idx}]"])

        # 11) 极端值
        exts = list(getattr(ctx, "extremes", None) or [])
        if exts:
            e = exts[0]
            add(CAT["extreme"],
                f"绝对极端（按本列经验 p{float(e.get('quantile') or 0.99) * 100:g}）：{e.get('column')} "
                f"{'高' if e.get('tail') == 'high' else '低'}端阈值 {float(e.get('threshold') or 0):g}，"
                f"{e.get('count')} 个点、{e.get('run_count')} 段；共 {len(exts)} 条序列有超阈值点。",
                [], ["art_fig_csi_anomaly"], "src/mtsa/anomaly.py::detect_extremes",
                "分位阈值随数据分布变化；极端幅度可能来自动作/遮挡/干扰，需结合时间与标签核对",
                data_refs=["data.extremes[0]"])

        add(CAT["disclaimer"],
            "本报告仅做 WiFi CSI 幅度/相位的统计与时频分析；活动片段来自数据标签或统计分割，"
            "不代表人体动作语义识别结果，不用于安防、医疗或灾害判断。",
            [], [], "src/mtsa/scenarios/csi.py::conclusions", "")
        return conclusions, evidences


MAX_SEGMENTS_IN_METRICS = 24


def _median_step(frame: pd.DataFrame) -> float:
    """时间索引的中位采样间隔（秒）；无法计算时返回 0。"""
    if isinstance(frame.index, pd.DatetimeIndex) and len(frame) > 2:
        d = np.diff(frame.index.values).astype("timedelta64[ns]").astype(float) / 1e9
        d = d[np.isfinite(d) & (d > 0)]
        return float(np.median(d)) if len(d) else 0.0
    return 0.0


def n_eff(frame: pd.DataFrame, cols: list[str]) -> int:
    """实际参与信号指标估计的序列条数。"""
    n = 0
    for c in cols:
        if c in frame.columns and pd.to_numeric(frame[c], errors="coerce").notna().sum() >= 8:
            n += 1
    return n


register(CsiAdapter())
