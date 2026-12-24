# -*- coding: utf-8 -*-
"""频域分析：Welch 功率谱、主频与周期、分频段能量、时频图数据。

采样率由时间轴中位间隔推算；未识别到时间轴时返回空结果并告警，不编造采样率。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import signal

from .models import AnalysisPlan, CleanDataset, SpectrumResult
from .metrics import periods_per_year


def longest_regular_segment(series: pd.Series) -> pd.Series:
    """选择最长的连续等间隔有效片段，保留真实时间戳，不跨缺口拼接。"""
    series = series.sort_index()
    if not isinstance(series.index, pd.DatetimeIndex) or len(series) < 3:
        return series.iloc[:0]
    deltas = np.diff(series.index.values).astype("timedelta64[ns]").astype(float) / 1e9
    positive = deltas[deltas > 0]
    if not len(positive):
        return series.iloc[:0]
    step = float(np.median(positive))
    valid = np.isfinite(pd.to_numeric(series, errors="coerce").to_numpy(dtype=float))
    cuts = np.r_[True, ~np.isclose(deltas, step, rtol=1e-4, atol=1e-9) | ~valid[:-1] | ~valid[1:]]
    starts = np.flatnonzero(valid & cuts)
    ends = np.flatnonzero(valid & np.r_[cuts[1:], True]) + 1
    if not len(starts):
        return series.iloc[:0]
    best = int(np.argmax(ends - starts))
    return series.iloc[starts[best]:ends[best]]


def sampling_rate_hz(index: pd.Index) -> float:
    if isinstance(index, pd.DatetimeIndex) and len(index) > 2:
        # 用纳秒再换算成秒：CSI 这类 10 Hz 数据的间隔是 0.1 s，按整秒截断会得到 0。
        deltas = np.diff(index.values).astype("timedelta64[ns]").astype(float) / 1e9
        med = float(np.median(deltas[deltas > 0])) if np.any(deltas > 0) else 0.0
        if med > 0:
            return 1.0 / med
    return float("nan")


def _period_parts(freq: float) -> tuple[Optional[float], str, int]:
    """把主频换算成「数值 + 单位 + 小数位」。

    单独拆出来是为了让 `SpectrumResult.dominant_period_value` 与显示文本用**同一套**
    四舍五入：结论里写 23.27 小时，结果里就要能查到 23.27，而不是 23.2715。
    """
    if freq is None or freq <= 0:
        return None, "无穷大（直流/趋势）", 0
    sec = 1.0 / freq
    if sec < 90:
        return round(sec, 1), "秒", 1
    if sec < 5400:
        return round(sec / 60, 1), "分钟", 1
    if sec < 172800:
        return round(sec / 3600, 2), "小时", 2
    return round(sec / 86400, 2), "天", 2


def _period_label(freq: float) -> str:
    value, unit, ndigits = _period_parts(freq)
    if value is None:
        return unit
    return f"{value:.{ndigits}f} {unit}"


def analyze_spectrum(clean: CleanDataset, plan: AnalysisPlan) -> list[SpectrumResult]:
    frame = clean.frame
    fs = sampling_rate_hz(frame.index)
    out: list[SpectrumResult] = []
    if not np.isfinite(fs) or fs <= 0:
        return out

    nperseg = int(plan.parameters.get("nperseg", 0)) or int(min(256, max(32, len(frame) // 8)))
    for col in plan.target_columns:
        if col not in frame.columns:
            continue
        s = pd.to_numeric(frame[col], errors="coerce")
        if plan.scene_id == "csi":
            s = longest_regular_segment(s)
        segment_size = min(nperseg, len(s) // 2) if plan.scene_id == "csi" else nperseg
        if segment_size < 8 or s.notna().sum() < segment_size * 2:
            continue
        s = s.interpolate(limit_direction="both").fillna(0.0)
        vals = s.to_numpy(dtype=float)
        freqs, power = signal.welch(vals, fs=fs, nperseg=segment_size)
        # 忽略直流与极低频趋势分量以寻找真实周期
        mask = freqs > 0
        if not mask.any():
            continue
        sub_f, sub_p = freqs[mask], power[mask]
        dom_i = int(np.argmax(sub_p))
        dom_f = float(sub_f[dom_i])
        total = float(sub_p.sum())
        if total <= 0:
            continue
        thirds = len(sub_f) // 3
        bands = {
            "低频": float(sub_p[:thirds].sum() / total),
            "中频": float(sub_p[thirds:2 * thirds].sum() / total),
            "高频": float(sub_p[2 * thirds:].sum() / total),
        }
        step = max(1, len(freqs) // 500)
        out.append(SpectrumResult(
            column=col,
            sampling_rate_hz=float(fs),
            freqs=[round(float(x), 8) for x in freqs[::step]],
            power=[round(float(x), 10) for x in power[::step]],
            dominant_freq=round(dom_f, 8),
            dominant_period=_period_label(dom_f),
            dominant_period_value=_period_parts(dom_f)[0],
            dominant_period_unit=_period_parts(dom_f)[1],
            band_power={k: round(v, 6) for k, v in bands.items()},
            method=(f"welch(nperseg={segment_size}; longest regular segment {s.index[0]}..{s.index[-1]})"
                    if plan.scene_id == "csi" else f"welch(nperseg={nperseg})"),
        ))
    return out


def compute_spectrogram(series: pd.Series, fs: float, nperseg: int = 64):
    """返回（时间轴秒、频率轴、功率谱密度矩阵），供时频图使用。"""
    vals = pd.to_numeric(series, errors="coerce").interpolate(limit_direction="both").fillna(0.0).to_numpy(float)
    f, t, S = signal.spectrogram(vals, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    return t, f, 10 * np.log10(S + 1e-12)
