# -*- coding: utf-8 -*-
"""F：预测（点预测 + 区间 + walk-forward 回测）。

接缝：
- `forecast.infer_period` / `_forecast_from` / `_fit_column` / `build_forecast`；
- `engine`：`--forecast` 才写 `data.forecast`，关闭时既有字段逐位不变；
- `report` 8c 节、`weather.conclusions` 的「预测」分类。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mtsa import forecast
from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest

from .helpers import make_weather_frame


def _series(n: int = 2000, seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    hour = idx.hour.to_numpy()
    vals = 15 + 6 * np.sin(2 * np.pi * (hour - 14) / 24) + rng.normal(0, 0.6, n)
    return pd.Series(vals, index=idx, name="temperature")


def test_infer_period_from_spacing():
    hourly = pd.date_range("2024-01-01", periods=100, freq="h")
    daily = pd.date_range("2024-01-01", periods=100, freq="D")
    quarter = pd.date_range("2024-01-01", periods=100, freq="15min")
    assert forecast.infer_period(hourly) == 24
    assert forecast.infer_period(daily) == 7
    assert forecast.infer_period(quarter) == 96
    # 非时间索引不猜周期
    assert forecast.infer_period(pd.RangeIndex(100)) == 1


def test_prediction_never_reads_the_future():
    """F2：同一条序列，改动 origin 之后的观测，该 origin 的预测必须完全不变。"""
    s = _series(1200, seed=5)
    y = s.to_numpy(dtype=float)
    n = len(y)
    origins = forecast._origins(n, 24, forecast.DEFAULT_ORIGINS)
    assert len(origins) >= 10
    rng = np.random.default_rng(9)
    for t in (origins[0], origins[len(origins) // 2], origins[-1]):
        for m in forecast.METHODS:
            base = forecast._forecast_from(y[:t], 24, 24, m)
            future = y.copy()
            future[t:] = rng.normal(0, 50, n - t)      # 把「未来」换成完全不同的值
            assert np.array_equal(base, forecast._forecast_from(future[:t], 24, 24, m)), m


def test_constant_series_falls_back_to_baseline():
    idx = pd.date_range("2024-01-01", periods=800, freq="h")
    out = forecast._fit_column(pd.Series(np.full(800, 5.0), index=idx, name="c"), 24, 24, 40)
    assert out["status"] == "ok"
    assert out["selected"] == "seasonal_naive"
    assert ("回退" in out["selected_reason"]) or ("未优于" in out["selected_reason"])
    assert out["beats_baseline"] is False
    assert out["selected_mase"] is None          # 常数序列 MASE 无定义，不伪造 0


def test_perfectly_periodic_series_keeps_baseline():
    idx = pd.date_range("2024-01-01", periods=1200, freq="h")
    vals = 10 + 5 * np.sin(2 * np.pi * np.arange(1200) / 24)
    out = forecast._fit_column(pd.Series(vals, index=idx, name="p"), 24, 24, 40)
    assert out["selected"] == "seasonal_naive"
    assert out["methods"][0]["mae"] == 0.0       # 基线在完美周期上误差为 0
    # 完美周期下 1 阶差分为 0，MASE 无定义：返回 None，不用 2e-14 的分母硬算
    assert out["methods"][0]["mase"] is None
    assert out["beats_baseline"] is False


def test_interval_coverage_is_near_nominal():
    """F3：90% 区间的回测覆盖率落在 [0.80, 0.98]。"""
    out = forecast._fit_column(_series(2000, seed=11), 24, 24, forecast.DEFAULT_ORIGINS)
    cov = out["interval_coverage"]
    assert cov is not None and 0.80 <= cov <= 0.98, cov
    assert out["interval_coverage_points"] > 100
    assert out["interval_method"] == "empirical_binned_conformal"
    assert out["zero_inflated"] is False
    # 非零观测覆盖率必须一起报：只有整体覆盖率时，看不出「哪一段在漏」
    assert out["interval_coverage_nonzero"] is not None
    assert out["interval_coverage_nonzero_points"] == out["interval_coverage_points"]
    pts = out["forecast"]
    assert len(pts) == 24
    for p in pts:
        assert p["lo"] <= p["value"] <= p["hi"]


def test_calibrate_bins_width_by_horizon():
    """分箱标定：误差随 horizon 变大时，区间宽度必须跟着分段变大。

    池化版（把 24 个 horizon 混成一个残差池、取单一分位）会把这个梯度抹平，
    实测后果是「逐段覆盖率随 horizon 单调下滑」。这个测试锁住梯度不被抹平。
    """
    rng = np.random.default_rng(0)
    horizon = 24
    errs = np.zeros((12, horizon))
    for k, sd in enumerate((1.0, 2.0, 4.0, 8.0)):
        errs[:, k * 6:(k + 1) * 6] = rng.normal(0, sd, (12, 6))
    cal = forecast._calibrate(errs)
    width = cal["hi"] - cal["lo"]
    seg = [float(np.mean(width[k * 6:(k + 1) * 6])) for k in range(4)]
    assert seg[0] < seg[1] < seg[2] < seg[3], seg
    assert cal["method"] == "empirical_binned_conformal"


def test_calibrate_uses_conformal_rank_not_np_quantile():
    """上/下界取 conformal 位次，而不是 np.quantile。

    40 个互异残差时，上界取第 ceil(41*0.95)=39 小（即 39.0），
    而 np.quantile(0.95) 落在第 37.05 个插值上（38.05），系统性偏窄。
    """
    vals = np.arange(1.0, 41.0).reshape(-1, 1)
    cal = forecast._calibrate(vals)
    # 归一化后再乘回 scale，所以界就是原始残差的位次值
    assert cal["hi"][0] == pytest.approx(39.0)
    assert cal["lo"][0] == pytest.approx(2.0)
    assert float(np.quantile(vals.ravel(), 0.95)) < float(cal["hi"][0])


def test_zero_inflated_column_marks_coverage_inapplicable():
    """零膨胀列：整体覆盖率接近 1 不代表区间好，必须同时给非零观测覆盖率。"""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=3000, freq="h")
    vals = np.where(rng.random(3000) < 0.92, 0.0, rng.gamma(2.0, 1.0, 3000))
    out = forecast._fit_column(pd.Series(vals, index=idx, name="rainfall"), 24, 24, 40)
    assert out["status"] == "ok"
    assert out["zero_inflated"] is True
    assert out["zero_share"] > 0.85
    assert out["interval_coverage"] is not None
    # 非零观测点数必须显著少于总点数，否则说明掩码没生效
    assert out["interval_coverage_nonzero_points"] < out["interval_coverage_points"]
    assert "零膨胀" in out["coverage_note"]


def test_forecast_off_by_default(tmp_path):
    df = make_weather_frame(n=600, stations=1)
    p = tmp_path / "w.csv"
    df.to_csv(p, index=False)
    out = tmp_path / "off"
    res = run_analysis(AnalysisRequest(
        request_id="f_off", input_path=str(p), scene_id="weather",
        question="分析温度的趋势", mode="pipeline", seed=20260927,
        output_dir=str(out)), verbose=False)
    assert res.status == "succeeded", res.error
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert "forecast" not in doc["data"]
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "## 8c." not in text
    assert "预测" not in {c["category"] for c in doc["conclusions"]}


def test_forecast_on_adds_section_and_keeps_other_fields(tmp_path):
    """F1/F5/F7：开启后有完整字段、报告分节、结论单列；其余字段与关闭时逐位相同。"""
    df = make_weather_frame(n=600, stations=1)
    p = tmp_path / "w.csv"
    df.to_csv(p, index=False)
    base = dict(input_path=str(p), scene_id="weather", question="分析温度的趋势",
                mode="pipeline", seed=20260927)
    off_dir, on_dir = tmp_path / "off", tmp_path / "on"
    r_off = run_analysis(AnalysisRequest(request_id="f_off2", output_dir=str(off_dir),
                                         **base), verbose=False)
    r_on = run_analysis(AnalysisRequest(request_id="f_on", output_dir=str(on_dir),
                                        forecast=True, **base), verbose=False)
    assert r_off.status == "succeeded", r_off.error
    assert r_on.status == "succeeded", r_on.error
    d_off = json.loads((off_dir / "result.json").read_text(encoding="utf-8"))
    d_on = json.loads((on_dir / "result.json").read_text(encoding="utf-8"))

    fc = d_on["data"]["forecast"]
    assert {"enabled", "period", "horizon", "interval_level", "methods",
            "baseline", "columns", "disclaimer"} <= set(fc)
    assert fc["horizon"] == fc["period"] == 24
    col = fc["columns"][0]
    assert {"column", "status", "points", "period", "horizon", "origins",
            "methods", "selected", "selected_reason", "beats_baseline",
            "baseline_mase", "interval_level", "interval_coverage",
            "forecast"} <= set(col)
    assert len(col["forecast"]) == 24
    assert {m["method"] for m in col["methods"]} == set(forecast.METHODS)

    # F5：除 forecast 外，data 其余字段逐位相同。
    # `review` 是由结论派生的审计块，而 forecast 会新增一条结论，所以它必然变化——
    # 把它一起比会把「派生视图」误当成「原始数据」。
    rest_on = {k: v for k, v in d_on["data"].items() if k not in ("forecast", "review")}
    rest_off = {k: v for k, v in d_off["data"].items() if k != "review"}
    assert rest_on == rest_off
    assert d_on["data"]["review"]["passed"] is True
    # 既有结论是新增结论的前缀，没有被改写
    assert d_on["conclusions"][:len(d_off["conclusions"])] == d_off["conclusions"]

    text = (on_dir / "report.md").read_text(encoding="utf-8")
    assert "## 8c. 预测（回测口径）" in text
    assert "不是事实" in text
    # 复现脚本必须带上同样参数，否则「复现」出来的是一份没有预测的报告
    repro = (on_dir / "reproduce.py").read_text(encoding="utf-8")
    assert "--forecast" in repro and "--forecast-horizon" in repro
    assert "--forecast" not in (off_dir / "reproduce.py").read_text(encoding="utf-8")

    cats = {c["category"] for c in d_on["conclusions"]}
    assert "预测" in cats
    forecast_con = [c for c in d_on["conclusions"] if c["category"] == "预测"]
    assert forecast_con and all(c["evidence_ids"] for c in forecast_con)
    assert any("horizon" in c["text"] for c in forecast_con)


def test_forecast_horizon_override(tmp_path):
    df = make_weather_frame(n=600, stations=1)
    p = tmp_path / "w.csv"
    df.to_csv(p, index=False)
    out = tmp_path / "h"
    res = run_analysis(AnalysisRequest(
        request_id="f_h", input_path=str(p), scene_id="weather",
        question="分析温度", mode="pipeline", seed=20260927,
        output_dir=str(out), forecast=True, forecast_horizon=12), verbose=False)
    assert res.status == "succeeded", res.error
    doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert doc["data"]["forecast"]["horizon"] == 12
    assert all(len(c["forecast"]) == 12 for c in doc["data"]["forecast"]["columns"])


def test_conditional_interval_only_for_zero_inflated():
    """条件区间只给零膨胀列；普通列不该多出这个段。"""
    out = forecast._fit_column(_series(2000, seed=3), 24, 24, forecast.DEFAULT_ORIGINS)
    assert out["zero_inflated"] is False
    assert out["conditional"] is None


def test_conditional_interval_learns_from_nonzero_only():
    """条件区间：只用「有观测」的误差标定，统计也只在这些点上。

    两条硬性质：
    - 参与点数必须显著少于整体覆盖率点数（否则说明掩码没生效）；
    - 区间必须比整体区间宽——零膨胀列的整体区间被大量 0 误差压窄，
      真下雨时必然覆盖不足（改前实测 0.50 ~ 0.78）。
    """
    rng = np.random.default_rng(4)
    n = 3000
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    wet = rng.random(n) < 0.10
    vals = np.where(wet, rng.gamma(3.0, 2.0, n), 0.0)
    out = forecast._fit_column(pd.Series(vals, index=idx, name="rainfall"),
                               24, 24, forecast.DEFAULT_ORIGINS)
    assert out["zero_inflated"] is True
    cond = out["conditional"]
    assert cond is not None
    assert cond["method"] == "nonzero_pooled_conformal"
    assert cond["coverage"] is not None
    assert cond["coverage_points"] < out["interval_coverage_points"]
    width_cond = float(np.mean(np.array(cond["hi"]) - np.array(cond["lo"])))
    width_all = float(np.mean(np.array([p["hi"] - p["lo"] for p in out["forecast"]])))
    assert width_cond > width_all, (width_cond, width_all)


# ---------------- 区间下界的物理约束 ----------------
# 预测下界 = point + 误差下分位，零膨胀列上会算出负数。实测 94 列里 44 列有负下界
# （降水 299 点、风速 164 点、湿度 18 点、温度 148 点）；温度那部分是真的（-20.1 °C）。

def test_physical_lower_bound_only_for_nonnegative_variables():
    for col in ("rainfall@A", "降水量@北京", "wind_speed@B", "风速@上海",
                "wind_gust@C", "humidity@A", "湿度@北京"):
        assert forecast.physical_lower_bound(col) == 0.0, col
    for col in ("temperature@A", "温度@北京", "pressure@B", "气压@上海"):
        assert forecast.physical_lower_bound(col) is None, col


def _rain_series(n: int = 2000, seed: int = 5) -> pd.Series:
    """偶数天 14 点下雨、奇数天不下：季节朴素法会取到前一天的值，误差为负。"""
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    vals = np.zeros(n)
    for d in range(0, n // 24, 2):
        vals[d * 24 + 14] = 5.0
    return pd.Series(vals, index=idx, name="rainfall@STA_A")


def test_precipitation_interval_is_clipped_at_zero():
    res = forecast._fit_column(_rain_series(), 24, 24, 150)
    assert res["lower_bound"] == 0.0
    los = [p["lo"] for p in res["forecast"] if p.get("lo") is not None]
    assert los and all(v >= 0.0 for v in los), min(los)


def test_temperature_keeps_negative_lower_bound():
    """温度不能截断：雷克雅未克冬季实测 -20.1 °C，截到 0 就是改数据。"""
    idx = pd.date_range("2024-01-01", periods=2000, freq="h")
    rng = np.random.default_rng(9)
    vals = 0.4 + rng.normal(0, 0.5, 2000)      # 在 0 附近抖动，下界必然为负
    s = pd.Series(vals, index=idx, name="temperature@STA_A")
    res = forecast._fit_column(s, 24, 24, 150)
    assert res["lower_bound"] is None
    los = [p["lo"] for p in res["forecast"] if p.get("lo") is not None]
    assert any(v < 0 for v in los), los
