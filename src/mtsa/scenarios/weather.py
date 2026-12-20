# -*- coding: utf-8 -*-
"""天气场景适配器（主场景）。

覆盖规范要求的：重采样、缺失插值、日/月/季节统计、趋势与周期分解、极端天气识别、
变量相关与滞后关系、站点对比。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..anomaly import (MIN_ANOMALY_POINTS, anomaly_window_len, change_point_min_len,
                       examined_series)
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

CANON = {
    "temperature": ("temperature", "temp", "air_temperature", "ta", "温度", "气温"),
    "humidity": ("humidity", "rh", "relative_humidity", "湿度"),
    "pressure": ("pressure", "pres", "air_pressure", "气压"),
    "wind": ("wind", "wind_speed", "ws", "风速"),
    # 阵风单列：D3 的 R17 是站点观测阵风，不能并进平均风速（两者差 2–3 倍）
    "wind_gust": ("wind_gusts", "wind_gust", "gust", "阵风"),
    "rainfall": ("rainfall", "rain", "precip", "precipitation", "降雨", "降水量"),
}
STATION_HINT = ("station", "site", "city", "站点", "城市", "station_id")
# 结论里最多展开几段区间；完整清单在报告第 2 节与 result.json。
MAX_RUNS_IN_CONCLUSION = 3


def _issue_range_text(issue, limit: int = MAX_RUNS_IN_CONCLUSION) -> str:
    """把问题的可定位区间压成一句短话，避免结论被区间列表淹没。"""
    runs = getattr(issue, "runs", None) or []
    if runs:
        parts = []
        for r in runs[:limit]:
            a = r.get("start") or "—"
            b = r.get("end") or "—"
            body = a if a == b else f"{a}~{b}"
            parts.append(f"{body}（{r.get('count')} 点）")
        total = getattr(issue, "run_count", 0) or len(runs)
        tail = ""
        if total > len(runs[:limit]) or getattr(issue, "runs_truncated", False):
            tail = f"；另有 {max(total - len(runs[:limit]), 0)} 段，完整区间见报告第 2 节"
        return "，区间 " + "；".join(parts) + tail
    start = getattr(issue, "start", None)
    if start:
        end = getattr(issue, "end", None)
        body = f"{start}~{end}" if end and end != start else str(start)
        return f"，起始 {body}"
    return ""


def _canon_map(columns) -> dict[str, str]:
    """把实际列名映射到规范字段名。"""
    mapping: dict[str, str] = {}
    lowered = {str(c): c for c in columns}
    for canon, aliases in CANON.items():
        for alias in aliases:
            for low, orig in lowered.items():
                if canon == "wind" and _is_gust(low.lower()):
                    continue      # 阵风有自己的 canon，不被 wind 通配吞掉
                if low.lower() == alias or low.lower().startswith(alias + "_") or alias in low.lower():
                    mapping.setdefault(canon, orig)
    return mapping


def _is_gust(name: str) -> bool:
    return "gust" in name or "阵风" in name


def _same_source_wind_pair(pair: str) -> bool:
    """阵风 × 平均风速是同源派生量，不作为「两变量相关」结论报告。"""
    a, _, b = str(pair).partition("~")
    al, bl = a.lower(), b.lower()
    return ((_is_gust(al) and ("wind" in bl or "风速" in b))
            or (_is_gust(bl) and ("wind" in al or "风速" in a)))


def _family_size(ctx: ScenarioContext, col: str) -> int:
    """趋势检验的族大小，优先读指标名里写的数，读不到就退化成目标列数。"""
    m = ctx.metric(f"ts.trend.mann_kendall_p_holm:{col}")
    if m and "族大小" in m.name:
        try:
            return int(m.name.split("族大小", 1)[1].split("）", 1)[0].strip())
        except (ValueError, IndexError):
            pass
    return len(ctx.plan.target_columns)


class WeatherAdapter(ScenarioAdapter):
    scene_id = "weather"
    name = "天气时序分析"

    # ---------------- 场景识别 ----------------
    def detect(self, frame: pd.DataFrame, profile: DatasetProfile) -> float:
        mapping = _canon_map(frame.columns)
        hit = len(mapping)
        if hit == 0:
            return 0.0
        score = min(1.0, 0.24 * hit)
        # 出现股票字段则降低天气置信度
        stockish = sum(
            1 for c in frame.columns
            if re.search(r"(open|high|low|close|volume|symbol|开盘|收盘|成交量)", str(c), re.I)
        )
        if stockish >= 2:
            score *= 0.3
        return round(score, 4)

    # ---------------- 分析计划 ----------------
    def plan(self, question: str, profile: DatasetProfile, quality: QualityReport,
             frame: pd.DataFrame) -> AnalysisPlan:
        mapping = _canon_map(frame.columns)
        # 去重：同一列可能同时命中多个 canon（例如只有阵风列时 wind 与 wind_gust 都会指它）
        targets, seen = [], set()
        for c in mapping.values():
            if c in frame.columns and c not in seen:
                seen.add(c)
                targets.append(c)
        if not targets:
            targets = profile.numeric_columns[:5]

        group = None
        for c in frame.columns:
            if any(h in str(c).lower() for h in STATION_HINT):
                group = c
                break
        if group is None and profile.group_columns:
            group = profile.group_columns[0]

        med_sec = profile.time_axis.median_interval_seconds if profile.time_axis else None
        period = None
        if med_sec and 0 < med_sec < 86400:
            period = int(round(86400.0 / med_sec))
        if med_sec and med_sec >= 86400 * 20:
            period = 12

        # 单位变化修复：温度列前后中位数比值落在 [2.4, 4.2] 判定为华氏度段。
        # 一次真实的量纲错误会产生两个转移点（进入异常量纲 / 回到正常量纲），
        # 必须配对成区间换算；否则第二个转移点会把已修正的数据再换算一遍。
        group_col = profile.group_columns[0] if profile.group_columns else None
        pending: dict[tuple, list] = {}
        for iss in quality.issues:
            if iss.code != "POSSIBLE_UNIT_CHANGE" or not iss.start:
                continue
            canon = next((k for k, v in mapping.items() if v == iss.column), None)
            if canon != "temperature":
                continue
            m = re.search(r"比值\s*([0-9.]+)", iss.detail or "")
            if not m:
                continue
            ratio = float(m.group(1))
            # 这里只用比值判断「进入」还是「退出」异常量纲（>1 进入，<1 退出）。
            # 比值能否作为量纲证据已由质量层判定：温度列必须同时满足
            # 「阶跃幅度」与「换算后边界连续」。不再用固定区间 [2.4, 4.2]
            # 过滤——该区间依赖基线温度（比值 = 1.8 + 32/T），冷站点会误伤。
            pending.setdefault((iss.column, iss.group), []).append((iss.start, ratio))

        conversions = []
        open_intervals = []
        for (col, gval), items in pending.items():
            items.sort(key=lambda x: x[0])
            i = 0
            while i + 1 < len(items):
                (t0, r0), (t1, r1) = items[i], items[i + 1]
                if (r0 > 1) != (r1 > 1):          # 方向相反的一对构成一个异常量纲区间
                    conversions.append({
                        "column": col, "kind": "fahrenheit_to_celsius",
                        "start_time": t0, "end_time": t1,
                        "group_column": group_col, "group_value": gval,
                        "from_unit": "°F", "to_unit": "°C",
                    })
                    i += 2
                else:
                    i += 1
            if i == len(items) - 1:
                # 只有一个转移点：无法区分「量纲变化」与「真实水平跳变」，
                # 不自动换算，只交给人工核对（避免一次误判改写整份数据）。
                open_intervals.append({
                    "column": col, "start_time": items[i][0],
                    "group_value": gval, "ratio": items[i][1],
                    "reason": "single_transition",
                })

        analyses = [
            "trend", "corr", "lag", "extreme", "spectrum", "changepoint", "anomaly",
            "test", "stationarity", "autocorr", "normality", "seasonal",
        ]
        params = {
            "seasonal_period": period,
            "rolling_window": 24 if (med_sec and med_sec < 86400) else 7,
            "max_lag": 48 if (med_sec and med_sec < 86400) else 12,
            # 阈值在开发集（带真值标签）上按精确率/召回率权衡选定：
            # 单条序列约 1.75 万个采样点且残差存在重尾，|z|<=5 的判定会产生大量误报。
            # 已知限制：未用独立保留集复核该阈值。
            "anomaly_threshold": 8.0,
            "unit_conversions": conversions,
            "unit_change_open_intervals": open_intervals,
        }
        return AnalysisPlan(
            scene_id="weather",
            scene_confidence=0.0,  # 由编排层写入真实置信度
            question=question,
            target_columns=targets,
            group_column=group,
            resample_rule=None,
            analyses=analyses,
            parameters=params,
            not_supported=[],
        )

    # ---------------- 专属指标 ----------------
    def extra_metrics(self, clean: CleanDataset, plan: AnalysisPlan) -> MetricTable:
        frame = clean.frame
        rows: list[MetricRow] = []
        if plan.parameters.get("question_focus") and not set(plan.analyses) & {"seasonal", "extreme"}:
            return MetricTable(rows=[], generated_by="mtsa.scenarios.weather.extra_metrics",
                               code_ref="src/mtsa/scenarios/weather.py::WeatherAdapter.extra_metrics")

        def add(mid, name, col, value, unit, method, formula, window=None, group=None):
            rows.append(MetricRow(
                metric_id=mid, name=name, column=col, group=group,
                value=None if value is None or not np.isfinite(value) else float(value),
                unit=unit, window=window, method=method, formula=formula,
            ))

        is_dt = isinstance(frame.index, pd.DatetimeIndex)
        for col in plan.target_columns:
            if col not in frame.columns:
                continue
            s = pd.to_numeric(frame[col], errors="coerce").dropna()
            if s.empty:
                continue
            if is_dt:
                sub = pd.to_numeric(frame[col], errors="coerce")
                monthly = sub.groupby(sub.index.month).mean()
                if len(monthly) >= 3:
                    add(f"wx.seasonal.monthly_amplitude:{col}", "月均振幅", col,
                        float(monthly.max() - monthly.min()), None, "groupby_month_mean_range",
                        "max(mean_by_month) - min(mean_by_month)")
                    add(f"wx.seasonal.hottest_month:{col}", "最热月份", col,
                        float(monthly.idxmax()), "月", "groupby_month_mean_argmax",
                        "argmax(mean_by_month)")
                    add(f"wx.seasonal.coldest_month:{col}", "最冷月份", col,
                        float(monthly.idxmin()), "月", "groupby_month_mean_argmin",
                        "argmin(mean_by_month)")
                # 用年月均值拟合趋势，削弱季节周期对趋势检验的干扰
                ym = sub.groupby([sub.index.year, sub.index.month]).mean()
                if len(ym) >= 4:
                    xm = np.arange(len(ym), dtype=float)
                    ymv = ym.to_numpy(dtype=float)
                    ok = ~np.isnan(ymv)
                    if ok.sum() >= 4 and np.std(xm[ok]) > 0:
                        add(f"wx.trend.monthly_ols_slope:{col}", "月度均值 OLS 斜率", col,
                            float(np.polyfit(xm[ok], ymv[ok], 1)[0]), "单位/月",
                            "ols_on_monthly_mean", "polyfit(month_index, mean_by_month, 1)[0]")
                if plan.parameters.get("seasonal_period"):
                    hourly = sub.groupby(sub.index.hour).mean()
                    add(f"wx.seasonal.diurnal_range:{col}", "日内温差（小时均值极差）", col,
                        float(hourly.max() - hourly.min()), None, "groupby_hour_mean_range",
                        "max(mean_by_hour) - min(mean_by_hour)")
                # 极端事件
                p95, p99 = float(s.quantile(0.95)), float(s.quantile(0.99))
                above = (sub > p95)
                if above.any():
                    runs = _max_run_length(above.to_numpy())
                    add(f"wx.extreme.max_consecutive_high:{col}", "超 95 分位最长连续时长", col,
                        float(runs), "采样点", "max_run_length", "最长连续 True 段长度")
                if "rainfall" in col.lower() or "降雨" in col:
                    dry = (sub.fillna(0) <= 0.0)
                    add(f"wx.extreme.max_dry_spell:{col}", "最长连续无降水时长", col,
                        float(_max_run_length(dry.to_numpy())), "采样点", "max_run_length",
                        "最长连续降水量<=0 的段长度")
                    add(f"wx.extreme.heavy_rain_count:{col}", "强降水事件数（超 99 分位）", col,
                        float(int((sub > p99).sum())), "次", "count", "count(x > p99)")
        # 站点对比：清洗阶段已把多实体透视成 `列名@分组` 的宽表
        base_cols = sorted({c.split("@")[0] for c in plan.target_columns if "@" in c})
        for base in base_cols:
            members = [c for c in plan.target_columns if c.split("@")[0] == base]
            if len(members) < 2 or not any(m in frame.columns for m in members):
                continue
            gmean = pd.DataFrame({m: pd.to_numeric(frame[m], errors="coerce") for m in members}).mean()
            add(f"wx.station.max_mean:{base}", "分组均值最高", base, float(gmean.max()),
                None, "group_mean_max", "max(mean_by_group)")
            add(f"wx.station.spread:{base}", "分组均值极差", base,
                float(gmean.max() - gmean.min()), None, "group_mean_range",
                "max(mean_by_group) - min(mean_by_group)")
            add(f"wx.station.argmax:{base}", "均值最高的分组", base,
                float(list(gmean.index).index(gmean.idxmax())), "序号", "group_mean_argmax",
                "argmax(mean_by_group)")

        return MetricTable(rows=rows, generated_by="mtsa.scenarios.weather.extra_metrics",
                           code_ref="src/mtsa/scenarios/weather.py::WeatherAdapter.extra_metrics")

    # ---------------- 图表 ----------------
    def figure_specs(self, plan: AnalysisPlan) -> list[dict]:
        # 图例写中文并带单位：`temperature@STA_A` 既不是读者语言，也没说单位。
        # 一张图里四五种单位，纵轴标题写不下，单位只能挂在图例上。
        element = {
            "temperature": ("温度", "°C"), "humidity": ("湿度", "%"),
            "pressure": ("气压", "hPa"),
            # 列名可能是 `wind` 也可能是 `wind_speed`（原表头保留），两个都要覆盖，
            # 否则图例会出现半中半英的 `wind_speed STA_A`。
            "wind": ("风速", "m/s"), "wind_speed": ("风速", "m/s"),
            "wind_gust": ("阵风", "m/s"), "gust": ("阵风", "m/s"),
            "rainfall": ("降水量", "mm"),
        }

        def _label(col: str) -> str:
            base, _, station = str(col).partition("@")
            text, unit = element.get(base, (base, ""))
            head = f"{text} {station}".strip() if station else text
            return f"{head}（{unit}）" if unit else head

        # 同一种要素的所有站点列（`temperature@STA_A`、`temperature@STA_B`）单位相同，
        # 可以画在一张图上；不同要素量级差一两个数量级，混在一根轴上只会剩最高的那条。
        groups: dict[str, list[str]] = {}
        for c in plan.target_columns:
            groups.setdefault(str(c).split("@", 1)[0], []).append(c)
        first_base = next(iter(groups), "")
        main_cols = groups.get(first_base, [])
        main_text, main_unit = element.get(first_base, (first_base, ""))
        main_title = f"{main_text}（{main_unit}）" if main_unit else main_text

        specs = [
            # 概览图保留全部要素，靠副轴解决气压与其他要素的量级差。
            {"id": "wx_series", "kind": "series", "title": "气象要素时间序列",
             "columns": plan.target_columns, "downsample": 4000,
             "label_map": {c: _label(c) for c in plan.target_columns},
             "secondary_bases": ("pressure",), "secondary_title": "气压（hPa）",
             # 10 hPa 一格：0.1 hPa 的精度在这个量级上没有意义。
             "secondary_dtick": 10, "secondary_tickformat": ",.0f",
             "note": "左轴：温度 / 湿度 / 风速 / 降水；右轴：气压（虚线）"},
            {"id": "wx_corr", "kind": "heatmap", "title": "变量相关矩阵", "columns": plan.target_columns},
            {"id": "wx_spectrum", "kind": "spectrum", "title": "功率谱密度（Welch）", "columns": plan.target_columns},
            # 以下三张只画同一个要素：月度均值、箱线图、异常点本身都是「看形状」，
            # 混入别单位的要素后纵轴被最大量级占满，其余形状全被压平。
            {"id": "wx_month", "kind": "bar", "title": f"月度均值：{main_title}",
             "columns": main_cols, "groupby": "month",
             "label_map": {c: _label(c) for c in main_cols}},
            {"id": "wx_calendar", "kind": "calendar", "title": "日历热力图（日均值）",
             "columns": main_cols[:1], "agg": "mean"},
            {"id": "wx_box_month", "kind": "box", "title": f"按月分布：{main_title}",
             "columns": main_cols[:2], "groupby": "month",
             "note": "箱体不含离群点，极值见「异常点与变化点」图",
             "label_map": {c: _label(c) for c in main_cols[:2]}},
            {"id": "wx_anomaly", "kind": "anomaly", "title": f"异常点与变化点：{main_title}",
             "columns": main_cols[:3],
             "label_map": {c: _label(c) for c in main_cols[:3]}},
        ]
        # 不再生成「各站点要素均值对比」：它把 hPa、°C、%、m/s 五种单位的均值画进
        # 同一根轴，只有气压可见（实测其余四类贴着零轴）。站点差异改由「月度均值」
        # 按要素呈现，那张图的纵轴只有一个单位。
        if plan.parameters.get("question_focus"):
            ids = {"wx_series"}
            analyses = set(plan.analyses)
            if analyses & {"corr", "lag"} and len(plan.target_columns) >= 2:
                ids.add("wx_corr")
            if "spectrum" in analyses:
                ids.add("wx_spectrum")
            if analyses & {"anomaly", "changepoint"}:
                ids.add("wx_anomaly")
            if "seasonal" in analyses:
                ids.update({"wx_month", "wx_box_month"})
            specs = [s for s in specs if s["id"] in ids]
        if "factors" in plan.analyses:
            specs.append({"id": "wx_factors", "kind": "factors",
                          "title": "候选因素的增量关联（时间留出比较）",
                          "columns": plan.target_columns})
        return specs

    # ---------------- 结论 ----------------
    def conclusions(self, ctx: ScenarioContext) -> tuple[list[Conclusion], list[Evidence]]:
        conclusions: list[Conclusion] = []
        evidences: list[Evidence] = []
        nid = [0]

        def add(category, text, metric_ids, artifact_ids, code_ref, caveat="",
                data_refs=(), support="supported", support_reason=""):
            nid[0] += 1
            eid = f"ev_{nid[0]:03d}"
            cid = f"con_{nid[0]:03d}"
            evidences.append(Evidence(evidence_id=eid, claim=text, metric_ids=metric_ids,
                                      artifact_ids=artifact_ids, code_ref=code_ref,
                                      caveat=caveat, data_refs=list(data_refs)))
            conclusions.append(Conclusion(conclusion_id=cid, category=category, text=text,
                                          evidence_ids=[eid], limitations=caveat,
                                          support=support, support_reason=support_reason))

        frame = ctx.clean.frame
        conv = ctx.clean.unit_conversions
        if conv:
            for i, c in enumerate(conv):
                seg = f"{c.get('start_time') or '起始'} ~ {c.get('end_time') or '序列末尾'}"
                who = f"（分组 {c['group_value']}）" if c.get("group_value") else ""
                add("数据口径",
                    f"字段 {c['column']}{who} 在 {seg} 区间被识别为华氏度段，共 {c['rows']} 个采样点，"
                    f"已统一换算为摄氏度（区间中位数 {c['median_before']:.2f} → {c['median_after']:.2f}）。",
                    [], ["art_clean_csv"], "src/mtsa/preprocess.py::_apply_unit_conversions",
                    "换算依据为前后中位数比值落在华氏—摄氏区间，属推断，需与数据来源方确认",
                    data_refs=[f"data.clean.unit_conversions[{i}]"])

        # 质量问题：每条 issue 生成一条「数据口径」结论；没有问题时也要明确说「未发现」。
        issues = list(ctx.quality.issues)
        if issues:
            for i, iss in enumerate(issues[:8]):
                where = []
                if iss.column:
                    where.append(f"列 {iss.column}")
                if iss.group:
                    where.append(f"分组 {iss.group}")
                prefix = ("，".join(where) + " ") if where else ""
                add("数据口径",
                    f"{iss.code}：{prefix}{iss.detail}（数量 {iss.count}）"
                    f"{_issue_range_text(iss)}。",
                    [], ["art_clean_csv"], "src/mtsa/quality.py::check_quality",
                    "质量检查只报告，不修改原始数据；对应清洗动作见报告第 4 节",
                    # 候选异常点的阈值（5.0）是模块常量，不在 issue 里，
                    # 引到整个 quality 节点才能解析到 robust_z_threshold。
                    data_refs=(["data.quality"] if iss.code == "OUTLIER_CANDIDATE"
                               else ["data.quality.missing_ratio"] if iss.code == "MISSING_VALUES"
                               else [f"data.quality.issues[{i}]"]))
            if len(issues) > 8:
                add("数据口径",
                    f"另有 {len(issues) - 8} 条质量问题未逐条列出，详见报告第 2 节。",
                    [], ["art_clean_csv"], "src/mtsa/quality.py::check_quality",
                    data_refs=["data.quality.issues"])
        else:
            n_cols = len(ctx.quality.missing_ratio or {})
            add("数据口径",
                f"未发现数据质量问题（已检查 {n_cols} 个数值列的缺失率与连续缺失段、空列、"
                f"时间轴重复/乱序/解析率、采样缺口、稳健 |Z| > 5 的异常候选、"
                f"分组内水平跳变与疑似单位变化）。",
                [], [], "src/mtsa/quality.py::check_quality",
                "检查项之外的情形仍需业务确认：非数值列只查时间轴；有效点少于 60 的序列"
                "不做水平跳变/单位变化检测；传感器漂移、量程越界、跨列一致性不在检查项内")

        for col in ctx.plan.target_columns:
            mk = ctx.metric(f"ts.trend.mann_kendall_p:{col}")
            mk_adj = ctx.metric(f"ts.trend.mann_kendall_p_holm:{col}")
            tau = ctx.metric(f"ts.trend.mann_kendall_tau:{col}")
            slope = ctx.metric(f"wx.trend.monthly_ols_slope:{col}")
            if mk and tau and mk.value is not None:
                extra = f"；月度均值 OLS 斜率 {slope.value:+.4f} 单位/月" if slope and slope.value is not None else ""
                # 判定用 Holm 校正后的 p：5 列各判一次，未校正时「至少一列显著」的概率
                # 远高于 5%。校正前后的分歧不写成「没有趋势」，而是「证据不足」。
                adj_p = mk_adj.value if (mk_adj and mk_adj.value is not None) else mk.value
                raw_sig = mk.value < 0.05
                sig = adj_p < 0.05
                ids = [r.metric_id for r in (tau, mk, mk_adj, slope) if r]
                if raw_sig and not sig:
                    add("趋势",
                        f"{col}：Mann-Kendall tau={tau.value:.4f}，原始 p={mk.value:.4g} 显著，"
                        f"但 {_family_size(ctx, col)} 条序列的 Holm 校正后 p={adj_p:.4g} "
                        f"不显著——证据不足，暂不判定是否存在趋势{extra}。",
                        ids, ["art_fig_wx_series"], "src/mtsa/multiple_testing.py::holm",
                        "多重比较：同一批序列上做的趋势检验次数越多，单次过线越可能是偶然；"
                        "校正后不显著的列不宣称趋势",
                        support="abstain",
                        support_reason=f"原始 p={mk.value:.4g}，Holm 校正后 {adj_p:.4g}")
                else:
                    add("趋势",
                        f"{col}：Mann-Kendall tau={tau.value:.4f}，p={adj_p:.4g}（Holm 校正），"
                        f"{'存在' if sig else '未发现'}显著单调趋势"
                        f"{'，方向' + ('上升' if tau.value > 0 else '下降') if sig else ''}{extra}。",
                        ids, ["art_fig_wx_series"], "src/mtsa/metrics.py::compute_metrics",
                        "Mann-Kendall 要求观测独立；未做季节调整时强季节周期会污染趋势检验，"
                        "应以月度均值斜率与 STL 趋势项为准")

            spec_idx = next((i for i, s in enumerate(ctx.spectrum) if s.column == col), None)
            spec = ctx.spectrum[spec_idx] if spec_idx is not None else None
            if spec and spec.dominant_freq:
                add("周期",
                    f"{col}：功率谱主频 {spec.dominant_freq:.6g} Hz，对应周期 {spec.dominant_period}；"
                    f"低/中/高频能量占比 {spec.band_power.get('低频', 0):.2%} / "
                    f"{spec.band_power.get('中频', 0):.2%} / {spec.band_power.get('高频', 0):.2%}。",
                    [], ["art_fig_wx_spectrum"], "src/mtsa/freq.py::analyze_spectrum",
                    "Welch 法主频分辨率受 nperseg 限制；短样本下周期估计不稳定",
                    data_refs=[f"data.spectrum[{spec_idx}]"])

            amp = ctx.metric(f"wx.seasonal.monthly_amplitude:{col}")
            hot = ctx.metric(f"wx.seasonal.hottest_month:{col}")
            cold = ctx.metric(f"wx.seasonal.coldest_month:{col}")
            if amp and hot and cold:
                add("季节性",
                    f"{col}：月均振幅 {amp.value:.3f}，峰值月 {int(hot.value)} 月，谷值月 {int(cold.value)} 月。",
                    [amp.metric_id, hot.metric_id, cold.metric_id], ["art_fig_wx_month"],
                    "src/mtsa/scenarios/weather.py::extra_metrics",
                    "月度统计按日历月聚合，跨年样本合并了不同年份")

        # 相关性结论
        corr_rows = [r for r in ctx.metrics.rows
                     if r.metric_id.startswith("ts.corr.pearson:")
                     and not _same_source_wind_pair(r.column)]
        strong = sorted(corr_rows, key=lambda r: abs(r.value or 0), reverse=True)[:3]
        for r in strong:
            focused_corr = ctx.plan.parameters.get("question_focus") and "corr" in ctx.plan.analyses
            if r.value is None or (abs(r.value) < 0.3 and not focused_corr):
                continue
            relation = ("线性相关较弱" if abs(r.value) < 0.3 else
                        f"{'正' if r.value > 0 else '负'}相关，{'强' if abs(r.value) >= 0.6 else '中等'}")
            add("相关性",
                f"{r.column}：Pearson 相关系数 {r.value:.3f}（{relation}）。",
                [r.metric_id], ["art_fig_wx_corr"], "src/mtsa/metrics.py::compute_metrics",
                "相关不等于因果；两列可能共同受季节驱动"
                + ("；此处比较同一时刻的观测值，不等同于变化率同步或领先滞后关系" if focused_corr else ""))

        lag_rows = [r for r in ctx.metrics.rows
                    if r.metric_id.startswith("ts.corr.best_lag:")
                    and not _same_source_wind_pair(r.column)]
        for r in lag_rows[:2]:
            if r.value in (None, 0):
                continue
            c = ctx.metric(r.metric_id.replace("best_lag:", "best_lag_corr:"))
            add("滞后关系",
                f"{r.column}：最优滞后 {int(r.value)} 个采样点"
                f"（相关系数 {c.value:.3f}），{'前者领先后者' if r.value > 0 else '后者领先前者'}。",
                [r.metric_id] + ([c.metric_id] if c else []), ["art_fig_wx_series"],
                "src/mtsa/metrics.py::lag_correlation",
                "滞后扫描在有限 lag 范围内取最大绝对相关，多重比较下需谨慎")

        # 异常与变化点
        if ctx.anomalies:
            anom_pos = {id(a): i for i, a in enumerate(ctx.anomalies)}
            by_col: dict[str, list] = {}
            for a in ctx.anomalies:
                by_col.setdefault(a.column, []).append(a)
            for col, items in list(by_col.items())[:3]:
                worst = max(items, key=lambda x: abs(x.score))
                add("异常检测",
                    f"{col}：检出 {len(items)} 个候选异常点，最显著者位于 {worst.timestamp}，"
                    f"取值 {worst.value:.3f}，稳健 Z={worst.score:.2f}（方法：{worst.method}）。",
                    [], ["art_fig_wx_anomaly"], "src/mtsa/anomaly.py::detect_anomalies",
                    "阈值与窗口为可配置参数；极端值与真实事件需业务确认",
                    data_refs=[f"data.anomalies[{anom_pos[id(worst)]}]"])
        if ctx.change_points:
            cp = ctx.change_points[0]
            add("变化点",
                f"{cp.column} 在 {cp.timestamp}（第 {cp.index} 个采样点）存在均值突变，"
                f"前后中位数 {cp.before:.3f} → {cp.after:.3f}，统计量 {cp.statistic:.2f}。",
                [], ["art_fig_wx_anomaly"], "src/mtsa/anomaly.py::detect_change_points",
                "二分分割受最大深度限制，密集变化点可能被合并",
                data_refs=["data.change_points[0]"])

        # 零检出：只有「工具确实执行过」才能说「未发现」。
        # 且执行范围必须写实检列数与实检窗口——目标列数会让 N 虚高
        # （列缺失或有效点不足的列根本不进入检测），
        # `rolling_window` 是指标模块的窗口，与异常检测用的 `anomaly_window` 无关。
        params = ctx.plan.parameters or {}
        frame = ctx.clean.frame
        n_total = len(ctx.plan.target_columns or [])
        if ctx.tool_ran("detect_anomalies") and not ctx.anomalies:
            n_run = examined_series(frame, ctx.plan.target_columns, MIN_ANOMALY_POINTS)
            thr = params.get("anomaly_threshold")
            win = anomaly_window_len(len(frame), params)
            detail = ([f"稳健 Z 阈值 {thr}"] if thr is not None else [])
            detail.append(f"滚动窗口 {win} 点")
            method = "，".join(detail) + "；"
            add("异常检测",
                f"未发现异常点（{method}已对 {n_run}/{n_total} 条目标序列执行检测；"
                f"有效点少于 {MIN_ANOMALY_POINTS} 的列不参与，插补点不计入）。",
                [], ["art_fig_wx_anomaly"], "src/mtsa/anomaly.py::detect_anomalies",
                "未检出不等于不存在；阈值与窗口可配置，极端事件需业务确认",
                data_refs=["data.plan.parameters"])
        if ctx.tool_ran("detect_change_points") and not ctx.change_points:
            min_len = change_point_min_len(len(frame))
            n_run = examined_series(frame, ctx.plan.target_columns, 4 * min_len)
            add("变化点",
                f"未发现均值突变（二分分割；已对 {n_run}/{n_total} 条目标序列执行检测，"
                f"最小段长 {min_len} 点，序列有效点须 ≥ {4 * min_len} 点才纳入）。",
                [], ["art_fig_wx_anomaly"], "src/mtsa/anomaly.py::detect_change_points",
                "未检出不等于不存在；密集或幅度较小的变化点可能低于检出下限",
                data_refs=["data.plan.parameters"])

        # 绝对极端：与统计异常分开报告。
        # agent 分支仍要求 detect_anomalies 真跑过（D3 的「不替 agent 扩权」）；
        # pipeline 只要算了极值就该出结论——计划里选了 `extreme` 也算，
        # 否则会出现「表里有点、结论里没提」的半截状态。
        exts = list(getattr(ctx, "extremes", None) or [])
        if exts and (ctx.executed_tools is None or ctx.tool_ran("detect_anomalies")):
            for ei, e in enumerate(exts[:3]):
                tail_cn = "高" if e.get("tail") == "high" else "低"
                runs = e.get("runs") or []
                longest = max(runs, key=lambda r: r.get("count") or 0) if runs else {}
                seg = (f"最长段 {longest.get('start')}~{longest.get('end')}"
                       f"（{longest.get('count')} 点）") if longest else "无连续段"
                add("极端值",
                    f"{e.get('column')} 的{tail_cn}端 p{float(e.get('quantile') or 0.99) * 100:g} "
                    f"阈值 {float(e.get('threshold') or 0):g}：{e.get('count')} 个点、"
                    f"{e.get('run_count')} 段；{seg}。"
                    f"这是按本列经验分位判定的绝对极端，不等同于统计异常。",
                    [], ["art_clean_csv"], "src/mtsa/anomaly.py::detect_extremes",
                    "分位阈值随数据分布变化；换站点或季节需重新确认",
                    data_refs=[f"data.extremes[{ei}]"])

        # 预测（F）：只在开启 --forecast 时存在；单独分类，不混进解释性结论。
        fc = getattr(ctx, "forecast", None)
        if fc:
            ok_cols = [c for c in (fc.get("columns") or []) if c.get("status") == "ok"]
            for c in ok_cols[:3]:
                first = (c.get("forecast") or [{}])[0]
                cov = c.get("interval_coverage")
                cov_txt = (f"90% 区间回测覆盖率 {cov:.1%}" if cov is not None
                           else "区间覆盖率未测（回测 origin 不足）")
                base_mase = c.get("baseline_mase")
                sel_mase = c.get("selected_mase")
                mase_txt = ("回测 MASE %.3f（基线 seasonal naive %.3f）" % (sel_mase, base_mase)
                            if sel_mase is not None and base_mase is not None
                            else "回测 MASE 不可用（序列近乎常数）")
                judge = ("优于基线" if c.get("beats_baseline")
                         else "未优于 seasonal naive，已回退基线")
                add("预测",
                    f"{c['column']}：horizon {c['horizon']} 步、季节周期 {c['period']}，"
                    f"选中 {c['selected']}，{mase_txt}，{judge}，{cov_txt}；"
                    f"首个预测点 {first.get('timestamp') or '—'} 约 {first.get('value')}"
                    f"（90% 区间 {first.get('lo')} ~ {first.get('hi')}）。",
                    [], ["art_report_md", "art_clean_csv"],
                    "src/mtsa/forecast.py::build_forecast",
                    "预测是回测口径下的条件推断，不是事实；假设季节形态延续，"
                    "horizon 越长误差越大，不能用于交易或避险决策")
            n_bad = len(fc.get("columns") or []) - len(ok_cols)
            if n_bad > 0:
                add("预测",
                    f"另有 {n_bad} 列因样本不足未做预测，未给出任何替代估计。",
                    [], ["art_report_md"], "src/mtsa/forecast.py::build_forecast",
                    "不给预测也不给占位值；缺数据时只能补数据或缩短 horizon")

        # 只有质量结论、没有任何分析结论时，仍然要说明「不足以支撑分析」。
        if not [c for c in conclusions if c.category != "数据口径"]:
            add("总体", "样本量或字段不足，未生成可支持的结构化结论。", [], [],
                "src/mtsa/scenarios/weather.py::conclusions", "需补充数据后重跑")
        return conclusions, evidences


def _max_run_length(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


register(WeatherAdapter())
