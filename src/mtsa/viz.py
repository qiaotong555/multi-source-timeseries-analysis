# -*- coding: utf-8 -*-
"""可视化：Plotly 生成静态图（PNG）与交互图（HTML）。

图表字段映射由场景适配器的 figure_specs 决定；渲染不修改任何数据。
静态图导出失败时明确记录 warning，不静默跳过。

静态图导出的稳定性
------------------
plotly 7 + kaleido 1.x 的 PNG 导出依赖外部浏览器（Chrome 优先，Edge 回退），
浏览器启动失败是这类环境最常见的故障，典型报错是
``BrowserFailedError: The browser seemed to close immediately after starting``。
常见诱因：浏览器刚自动更新、已有同名实例占用、机器繁忙。

因此导出做三件事：
1. **重试**：失败后短暂等待再试，绝大多数据偶发失败可在第二次成功。
2. **清理残留**：最终失败时删除同名旧 PNG。否则目录里留着上一次的图，
   看起来「有图」，实际上本次没生成——这种掩盖比缺少文件更危险。
3. **给可操作提示**：把「怎么修」写进 warning，而不是只把系统异常原文抛给人看。
"""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from .models import Artifact
from .scenarios.base import ScenarioContext

FIG_WIDTH = 1280
FIG_HEIGHT = 640

# 静态图导出的总尝试次数与间隔。浏览器启动失败多为瞬时，重试一次即可覆盖多数情形；
# 不设更高次数，因为持续失败意味着环境问题，反复重试只会拖长运行时间。
PNG_ATTEMPTS = 2
PNG_RETRY_DELAY_S = 1.5

_BROWSER_HINT = (
    "若持续失败，可依次尝试："
    "① 重跑一次（浏览器刚自动更新时，重启后即可恢复）；"
    "② 关闭所有已打开的浏览器进程后重试（同名实例会抢占启动）；"
    "③ 安装本机 Chrome，并把环境变量 BROWSER_PATH 指向 chrome.exe——"
    "kaleido 优先用 Chrome，不受 Edge 自动更新影响。"
    "注意 kaleido 自带的 get_chrome_sync 需访问 storage.googleapis.com，国内网络通常不可达。"
    "交互图（HTML）不受影响，已正常生成。"
)


def _export_png(fig: go.Figure, path: str) -> tuple[bool, str]:
    """导出静态图；返回 (是否成功, 失败原因)。成功即写入文件。"""
    last_exc: Exception | None = None
    for attempt in range(PNG_ATTEMPTS):
        try:
            fig.write_image(path, width=FIG_WIDTH, height=FIG_HEIGHT)
            return True, ""
        except Exception as exc:                      # noqa: BLE001  导出失败原因不可枚举
            last_exc = exc
            if attempt + 1 < PNG_ATTEMPTS:
                time.sleep(PNG_RETRY_DELAY_S)
    # 全部尝试失败：删除可能残留的旧文件，避免「目录里有图」掩盖本次失败
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
    return False, f"{type(last_exc).__name__}: {last_exc}"



def _export_png_batch(figs: list[go.Figure], paths: list[str]) -> tuple[bool, str]:
    """用一次浏览器会话导出多张 PNG。

    kaleido 1.x 下每次 `write_image` 都会启动并回收一次浏览器：7 张图约 7 次启动，
    实测占整条流水线的三分之二。plotly 的 `write_images` 复用同一会话，
    官方文档明确「比逐张快得多」。

    批量是 all-or-nothing：任一张失败即返回 False，由调用方回退到 `_export_png`
    逐张重试——删除残留旧图与提示语义都保留在单张路径里。
    """
    if not figs:
        return True, ""
    if len(figs) == 1:
        return _export_png(figs[0], paths[0])
    try:
        pio.write_images(figs, paths, width=FIG_WIDTH, height=FIG_HEIGHT)
        return True, ""
    except Exception as exc:                      # noqa: BLE001  导出失败原因不可枚举
        return False, f"{type(exc).__name__}: {exc}"


def _downsample(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame
    step = max(1, len(frame) // n)
    return frame.iloc[::step]


# 副轴序列的配色：用无彩色的深灰系。原先取暖色，结果与 plotly 默认调色板里的
# 湿度红（#EF553B）几乎同色，两条线只能靠虚线分辨。无彩色不与任何默认色相撞，
# 读者也不会误以为「红线都属于同一个轴」。
SECONDARY_COLORS = ("#1F1F1F", "#6E6E6E", "#8C8C8C")


def _fig_series(frame: pd.DataFrame, spec: dict) -> go.Figure:
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    d = _downsample(frame, int(spec.get("downsample", 4000)))
    fig = go.Figure()

    # 双轴：量级差两个数量级的要素（气压 ~1013 hPa 与温度 0–30 °C）画在同一轴上，
    # 小量级的线会被压成贴着零轴的一条直线。`secondary_bases` 按列名 `@` 前的
    # 要素名匹配，这样多站点透视后的 `pressure@STA_A` 也能进副轴。
    sec_cols = tuple(spec.get("secondary_columns") or ())
    sec_bases = tuple(spec.get("secondary_bases") or ())

    def _is_secondary(c: str) -> bool:
        return c in sec_cols or (bool(sec_bases) and str(c).split("@", 1)[0] in sec_bases)

    sec_i = 0
    for c in cols:
        y = pd.to_numeric(d[c], errors="coerce")
        # **实体列（列名含 `@`）只画真实观测点。** 多实体透视后各实体的时间轴是并集，
        # `revenue@AAPL` 在别人申报的时点上是空值；`mode="lines"` 遇到 NaN 就断线，
        # 而这类列每两点之间必有一个空值——结果是一条线都画不出来（实测整张图空白）。
        # 这里按列取非空点，横轴仍用各自的真实日期，既有线也不伪造观测。
        # 普通列保留 NaN 并 `connectgaps=False`，让真实缺失继续断线。
        if "@" in str(c):
            y = y.dropna()
        # 图例写中文：`revenue@AAPL` 是内部列名，读者不该在图上见到数据库字段。
        label = (spec.get("label_map") or {}).get(c, c)
        secondary = _is_secondary(c)
        line = dict(width=1.2)
        if secondary:
            line["color"] = SECONDARY_COLORS[sec_i % len(SECONDARY_COLORS)]
            # 虚线：只靠颜色区分主轴/副轴不够——暖色与温度的默认色接近，
            # 投影或色弱时几乎分不出。线型是比颜色更稳的第二重编码。
            line["dash"] = "dash"
            sec_i += 1
        fig.add_trace(go.Scatter(x=(y.index if "@" in str(c) else d.index), y=y,
                                 mode="lines", name=label, line=line,
                                 yaxis="y2" if secondary else "y",
                                 connectgaps=False))
    # 有纵轴标题时左边距要加大，否则旋转的中文标题会被画布裁掉。
    left = 90 if spec.get("yaxis_title") else 60
    note = str(spec.get("note") or "")
    layout = dict(title=(dict(text=spec.get("title", "时间序列"),
                              subtitle=dict(text=note, font=dict(size=12, color="#4A5568")))
                         if note else spec.get("title", "时间序列")),
                  height=FIG_HEIGHT, width=FIG_WIDTH,
                  template="plotly_white", legend=dict(orientation="h"),
                  xaxis_title="时间", yaxis_title=spec.get("yaxis_title"),
                  # 有单位时用千分位：`140k` 与「百万美元」叠在一起要读两次换算。
                  yaxis_tickformat=spec.get("yaxis_tickformat"))
    # 横轴时间格式按跨度选：plotly 默认给英文月份（`Jan 2024`），
    # 与中文报告不一致；数字格式语言无关，短跨度到日、长跨度到月。
    if isinstance(d.index, pd.DatetimeIndex) and len(d.index) > 1:
        span_days = int((d.index.max() - d.index.min()).days)
        layout["xaxis_tickformat"] = ("%m/%d" if span_days <= 120
                                      else "%Y/%m" if span_days <= 1100 else "%Y")
    if sec_i:
        # 右轴不画网格线：两套网格交错会让人分不清读数属于哪个轴。
        layout["yaxis2"] = dict(
            title=dict(text=spec.get("secondary_title"),
                       font=dict(color=SECONDARY_COLORS[0])),
            overlaying="y", side="right", showgrid=False,
            tickfont=dict(color=SECONDARY_COLORS[0]),
            # 副轴默认按数据范围切出八九个带小数的刻度（1,043.3 hPa），
            # 既密又给了不存在的精度；允许场景直接给刻度间隔。
            dtick=spec.get("secondary_dtick"),
            tickformat=spec.get("secondary_tickformat"),
        )
    layout["margin"] = dict(l=left, r=90 if sec_i else 30, t=70 if note else 50, b=50)
    fig.update_layout(**layout)
    return fig


def _fig_heatmap(frame: pd.DataFrame, spec: dict) -> go.Figure:
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    num = frame[cols].apply(pd.to_numeric, errors="coerce")
    corr = num.corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values, x=list(corr.columns), y=list(corr.index),
        colorscale="RdBu_r", zmin=-1, zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in corr.values],
        texttemplate="%{text}", colorbar=dict(title="corr"),
    ))
    fig.update_layout(title=spec.get("title", "相关矩阵"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", margin=dict(l=80, r=40, t=50, b=80))
    return fig


def _fig_spectrum(ctx: ScenarioContext, spec: dict) -> go.Figure:
    fig = go.Figure()
    for s in ctx.spectrum:
        if s.column not in spec.get("columns", []):
            continue
        f = np.array(s.freqs)
        p = np.array(s.power)
        m = f > 0
        if m.sum() < 2:
            continue
        fig.add_trace(go.Scatter(x=f[m], y=p[m], mode="lines", name=f"{s.column}（主频 {s.dominant_freq:.4g} Hz）"))
    fig.update_xaxes(type="log", title="频率 (Hz)")
    fig.update_yaxes(type="log", title="功率谱密度")
    fig.update_layout(title=spec.get("title", "功率谱"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", legend=dict(orientation="h"),
                      margin=dict(l=70, r=30, t=50, b=50))
    return fig


def _fig_bar(ctx: ScenarioContext, spec: dict) -> go.Figure:
    frame = ctx.clean.frame
    groupby = spec.get("groupby")
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    fig = go.Figure()
    label_map = spec.get("label_map") or {}
    if groupby == "month" and isinstance(frame.index, pd.DatetimeIndex):
        key = frame.index.month
        labels = [f"{m}月" for m in range(1, 13)]
        for c in cols:
            means = pd.to_numeric(frame[c], errors="coerce").groupby(key).mean()
            fig.add_trace(go.Bar(x=[f"{i}月" for i in means.index], y=means.values,
                                 name=label_map.get(c, c)))
        fig.update_xaxes(categoryorder="array", categoryarray=labels)
    elif groupby and groupby in frame.columns:
        for c in cols:
            means = pd.to_numeric(frame[c], errors="coerce").groupby(frame[groupby]).mean()
            fig.add_trace(go.Bar(x=[str(i) for i in means.index], y=means.values,
                                 name=label_map.get(c, c)))
    else:
        for c in cols:
            s = pd.to_numeric(frame[c], errors="coerce").dropna()
            fig.add_trace(go.Bar(x=[label_map.get(c, c)], y=[float(s.mean())],
                                 name=label_map.get(c, c)))
    fig.update_layout(title=spec.get("title", "分组均值"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", barmode="group", legend=dict(orientation="h"),
                      margin=dict(l=60, r=30, t=50, b=60))
    return fig


def _fig_metric_bar(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """按实体画场景指标（如各公司净利率）。数据来自 `ctx.extra`，不是原始列。"""
    prefix = str(spec.get("metric_prefix") or "")
    rows = [r for r in ctx.extra.rows
            if r.metric_id.startswith(prefix) and r.value is not None]
    rows.sort(key=lambda r: float(r.value), reverse=True)
    labels = [r.group or "本公司" for r in rows]
    values = [float(r.value) for r in rows]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color="#1E4FA8",
                           text=[f"{v:.1%}" for v in values] if spec.get("percent", True) else None,
                           textposition="outside"))
    # 副标题写清「哪个时点、怎么排序」：柱状图本身没有时间轴，
    # 不写清楚读者会以为这是时间序列上的某个平均值。
    note = str(spec.get("note") or "")
    as_of = ""
    try:
        latest = f"{ctx.clean.frame.index.max():%Y-%m-%d}"
        # 多实体时各家的「最新财报」不是同一天（9 月 vs 10 月财季），
        # 写「截至 X」会让人以为六家都覆盖到那一天。
        as_of = (f"各公司最新财季（最晚 {latest}）"
                 if getattr(ctx.plan, "group_column", None) else f"截至 {latest}")
    except (AttributeError, TypeError, ValueError):
        as_of = ""
    subtitle = "；".join(x for x in (as_of, "按数值降序", note) if x)
    # plotly 的 subtitle 默认字号很小，1090 px 宽的画布上不可读；显式给字号与颜色。
    fig.update_layout(title=dict(text=spec.get("title", "场景指标"),
                                 subtitle=dict(text=subtitle or None,
                                               font=dict(size=13, color="#4A5568"))
                                 if subtitle else None),
                      height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", margin=dict(l=60, r=30, t=70, b=60),
                      yaxis_tickformat=".0%" if spec.get("percent", True) else None)
    return fig


def _fig_box(ctx: ScenarioContext, spec: dict) -> go.Figure:
    frame = ctx.clean.frame
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    label_map = spec.get("label_map") or {}
    fig = go.Figure()
    if isinstance(frame.index, pd.DatetimeIndex):
        key = frame.index.month
        months = [f"{m}月" for m in range(1, 13)]
        for c in cols:
            ser = pd.to_numeric(frame[c], errors="coerce")
            # 四分位与须线自己算，不用 plotly 的默认实现：实测它把单个 −61 °C 的
            # 极值当成须线端点画到 −60，纵轴被拉到 ±100，十二个箱体压成薄片。
            # 按教科书定义取 1.5 IQR 内的最远观测，须线止于栅栏内，离群点不画
            # （它们在「异常点与变化点」图里单独呈现）。
            stats: dict[int, tuple[float, float, float, float, float, float]] = {}
            for m in range(1, 13):
                v = ser[key == m].dropna().to_numpy(dtype=float)
                if v.size == 0:
                    continue
                q1, med, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
                iqr = q3 - q1
                inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
                lo = float(inside.min()) if inside.size else q1
                hi = float(inside.max()) if inside.size else q3
                stats[m] = (q1, med, q3, lo, hi, float(v.mean()))
            idx = sorted(stats)
            fig.add_trace(go.Box(
                x=[f"{m}月" for m in idx],
                q1=[stats[m][0] for m in idx], median=[stats[m][1] for m in idx],
                q3=[stats[m][2] for m in idx],
                lowerfence=[stats[m][3] for m in idx], upperfence=[stats[m][4] for m in idx],
                mean=[stats[m][5] for m in idx], boxmean=True,
                name=label_map.get(c, c), offsetgroup=str(c),
                showlegend=len(cols) > 1, boxpoints=False))
        fig.update_xaxes(categoryorder="array", categoryarray=months)
    else:
        for c in cols:
            fig.add_trace(go.Box(y=pd.to_numeric(frame[c], errors="coerce").dropna(),
                                 name=label_map.get(c, c), boxmean=True,
                                 showlegend=len(cols) > 1))
    note = str(spec.get("note") or "")
    fig.update_layout(title=(dict(text=spec.get("title", "分布"),
                                  subtitle=dict(text=note, font=dict(size=12, color="#4A5568")))
                             if note else spec.get("title", "分布")),
                      height=FIG_HEIGHT, width=FIG_WIDTH, boxmode="group",
                      template="plotly_white", legend=dict(orientation="h"),
                      margin=dict(l=60, r=30, t=70 if note else 50, b=60))
    return fig


def _fig_anomaly(ctx: ScenarioContext, spec: dict) -> go.Figure:
    frame = _downsample(ctx.clean.frame, int(spec.get("downsample", 4000)))
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    label_map = spec.get("label_map") or {}
    fig = go.Figure()
    for c in cols:
        y = pd.to_numeric(frame[c], errors="coerce")
        # 与 `_fig_series` 同一个坑：实体列在别人的时点上是空值，整列会被断成孤立点。
        if "@" in str(c):
            y = y.dropna()
        fig.add_trace(go.Scatter(x=(y.index if "@" in str(c) else frame.index), y=y,
                                 mode="lines", name=label_map.get(c, c), line=dict(width=1.1)))
    for c in cols:
        pts = [a for a in ctx.anomalies if a.column == c]
        if pts:
            fig.add_trace(go.Scatter(
                x=[pd.Timestamp(a.timestamp) if isinstance(frame.index, pd.DatetimeIndex) else a.index
                   for a in pts],
                y=[a.value for a in pts], mode="markers",
                name=f"{label_map.get(c, c)} 异常点",
                marker=dict(color="#c0392b", size=8, symbol="x")))
    for cp in ctx.change_points:
        if cp.column not in cols:
            continue
        x = pd.Timestamp(cp.timestamp) if isinstance(frame.index, pd.DatetimeIndex) else cp.index
        fig.add_vline(x=x, line_width=1.5, line_dash="dash", line_color="#16a34a",
                      annotation_text=f"{cp.kind}@{cp.column}")
    fig.update_layout(title=spec.get("title", "异常点与变化点"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", legend=dict(orientation="h"),
                      margin=dict(l=60, r=30, t=50, b=50))
    return fig


def _fig_nav(ctx: ScenarioContext, spec: dict) -> go.Figure:
    close = (spec.get("columns") or [None])[0]
    frame = ctx.clean.frame
    if not close or close not in frame.columns:
        close = ctx.plan.parameters.get("close_column")
    px = pd.to_numeric(frame[close], errors="coerce")
    rets = px.pct_change().fillna(0.0)
    nav = (1 + rets).cumprod()
    dd = nav / nav.cummax() - 1
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        subplot_titles=("累计净值（买入持有）", "水下回撤"))
    fig.add_trace(go.Scatter(x=frame.index, y=nav, mode="lines", name="净值",
                             line=dict(color="#1f4e79", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=frame.index, y=dd, mode="lines", name="回撤", fill="tozeroy",
                             line=dict(color="#16a34a", width=1)), row=2, col=1)
    fig.update_layout(title=spec.get("title", "净值与回撤"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", margin=dict(l=60, r=30, t=60, b=50))
    return fig


def _fig_rolling(ctx: ScenarioContext, spec: dict) -> go.Figure:
    frame = ctx.clean.frame
    p = ctx.plan.parameters
    close = p.get("close_column") or (spec.get("columns") or [None])[0]
    bench = p.get("benchmark_column")
    w = int(p.get("rolling_window", 20))
    rets = pd.to_numeric(frame[close], errors="coerce").pct_change() if close in frame.columns else None
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=(f"滚动 {w} 日年化波动率", "与基准滚动相关"))
    if rets is not None:
        rv = rets.rolling(w, min_periods=w).std() * np.sqrt(252)
        fig.add_trace(go.Scatter(x=frame.index, y=rv, mode="lines", name="年化波动率",
                                 line=dict(color="#c0392b", width=1.3)), row=1, col=1)
        if bench and bench in frame.columns:
            b = pd.to_numeric(frame[bench], errors="coerce").pct_change()
            rc = rets.rolling(w, min_periods=w).corr(b)
            fig.add_trace(go.Scatter(x=frame.index, y=rc, mode="lines", name="滚动相关",
                                     line=dict(color="#1f4e79", width=1.3)), row=2, col=1)
    fig.update_layout(title=spec.get("title", "滚动指标"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", margin=dict(l=60, r=30, t=60, b=50))
    return fig


def _fig_fold(ctx: ScenarioContext, spec: dict) -> go.Figure:
    rows = [r for r in ctx.extra.rows if r.metric_id.startswith("stk.bt.fold")]
    strat = {r.window: r.value for r in rows if r.metric_id.endswith("_strategy")}
    bench = {r.window: r.value for r in rows if r.metric_id.endswith("_benchmark")}
    order = sorted(strat, key=lambda x: x or "")
    labels = [f"第 {i + 1} 段" for i in range(len(order))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[strat[k] for k in order], name="策略", marker_color="#1f4e79"))
    fig.add_trace(go.Bar(x=labels, y=[bench[k] for k in order], name="基准", marker_color="#c0392b"))
    fig.update_layout(title=spec.get("title", "Walk-forward 分段收益"), height=FIG_HEIGHT,
                      width=FIG_WIDTH, template="plotly_white", barmode="group",
                      yaxis_tickformat=".2%", margin=dict(l=70, r=30, t=50, b=50))
    return fig


def _fig_calendar(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """日历热力图：行=星期、列=ISO 周、色深=当日聚合值。

    字段映射全部由 spec 决定，渲染不改数据：

    - `columns[0]`：要画的那一列（多站点宽表 `列名@站点` 也先按日跨列汇总，
      一张图只画一个变量，避免把两个站点叠在同一格子里）；
    - `agg`：`mean`（默认）/ `sum` / `max` / `min`，按自然日聚合；
    - `unit`：仅用于色标标题，不参与计算。

    缺日和整周无观测的格子留空（NaN），不用 0 填充——0 与「没有数据」在热力图上
    必须能分开看，否则降雨图的旱季会长出一条假的零值带。
    """
    frame = ctx.clean.frame
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("calendar 图需要时间索引，当前是 %s" % type(frame.index).__name__)
    if not cols:
        raise ValueError("calendar 图没有可用列：%s" % (spec.get("columns") or []))
    how = str(spec.get("agg", "mean")).lower()
    if how not in ("mean", "sum", "max", "min"):
        raise ValueError("calendar 图的 agg 只支持 mean/sum/max/min，收到 %r" % how)

    col = cols[0]
    value = pd.to_numeric(frame[col], errors="coerce")
    daily = value.groupby(frame.index.normalize()).agg(how).dropna()
    if daily.empty:
        raise ValueError("calendar 图没有可绘制的日聚合值：%s" % col)

    iso = [(ts, ts.isocalendar()[0], ts.isocalendar()[1], ts.isocalendar()[2])
           for ts in daily.index]
    weeks: list[str] = []
    for _, y, w, _ in iso:
        label = "%d-W%02d" % (y, w)
        if not weeks or weeks[-1] != label:
            weeks.append(label)
    pos = {label: i for i, label in enumerate(weeks)}

    z = np.full((7, len(weeks)), np.nan, dtype=float)
    text = [[""] * len(weeks) for _ in range(7)]
    for ts, y, w, d in iso:
        i, j = int(d) - 1, pos["%d-W%02d" % (y, w)]
        val = float(daily.loc[ts])
        z[i, j] = val
        text[i][j] = "%s %s<br>%s %s = %.2f" % (
            ts.strftime("%Y-%m-%d"), "周" + "一二三四五六日"[int(d) - 1],
            col, how, val)

    fig = go.Figure(data=go.Heatmap(
        z=z, x=weeks, y=["周一", "周二", "周三", "周四", "周五", "周六", "周日"],
        text=text, hovertemplate="%{text}<extra></extra>",
        colorscale="RdYlBu_r", xgap=1, ygap=1,
        colorbar=dict(title=str(spec.get("unit") or col)),
    ))
    fig.update_yaxes(autorange="reversed")          # 周一在最上面，符合日历阅读顺序
    fig.update_layout(title=spec.get("title", "日历热力图"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", xaxis_title="ISO 周",
                      margin=dict(l=70, r=30, t=50, b=70))
    return fig


def _fig_stock_task(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """专项股票图只计算和展示请求的曲线；概览图保持原行为。"""
    frame, p = ctx.clean.frame, ctx.plan.parameters
    px = pd.to_numeric(frame[p["close_column"]], errors="coerce")
    returns = px.pct_change().fillna(0.0)
    tasks = spec["tasks"]
    if tasks == ["volprice"]:
        fig = go.Figure(go.Scatter(x=frame[p["volume_column"]], y=returns.abs(),
                                  mode="markers", name="成交量与绝对收益"))
        fig.update_xaxes(title_text="成交量")
        fig.update_yaxes(title_text="绝对收益率")
    else:
        fig = make_subplots(rows=len(tasks), cols=1, shared_xaxes=True)
        for i, task in enumerate(tasks, 1):
            if task == "return":
                values = (1 + returns).cumprod() - 1
            elif task == "drawdown":
                nav = (1 + returns).cumprod()
                values = nav / nav.cummax() - 1
            elif task == "benchmark":
                bench = pd.to_numeric(frame[p["benchmark_column"]], errors="coerce").pct_change()
                values = returns.rolling(int(p.get("rolling_window", 20))).corr(bench)
            else:
                window = int(p.get("rolling_window", 20))
                values = returns.rolling(window).std() * np.sqrt(252)
                if task == "ratios":
                    values = (returns.rolling(window).mean() * 252 - p.get("rf", 0.02)) / values.replace(0, np.nan)
            label = {"return": "累计收益", "drawdown": "回撤", "volatility": "年化波动率",
                     "benchmark": "基准滚动相关", "ratios": "滚动夏普比率"}[task]
            fig.add_trace(go.Scatter(x=frame.index, y=values, mode="lines", name=label), row=i, col=1)
    fig.update_layout(title=spec["title"], height=FIG_HEIGHT, width=FIG_WIDTH, template="plotly_white")
    return fig


def _fig_factors(ctx: ScenarioContext, spec: dict) -> go.Figure:
    rows=[r for r in ctx.metrics.rows if r.metric_id.startswith('ts.factor.delta_r2:') and r.value is not None]
    fig=go.Figure(go.Bar(x=[r.column for r in rows],y=[r.value for r in rows],
                         name='移除后R²下降',marker_color='#176b58'))
    fig.add_hline(y=0,line_color='#666')
    overall=next((r.value for r in ctx.metrics.rows if r.metric_id.startswith('ts.factor.holdout_r2:')),None)
    if overall is not None:
        fig.add_annotation(text=f'完整模型留出R²={overall:.3f}；'+('整体解释能力不足，柱高不能当作可靠原因' if overall<=0 else '仅为同期关联，非因果贡献比例'),
            xref='paper',yref='paper',x=0,y=1.08,showarrow=False,xanchor='left')
    fig.update_layout(title=spec['title'],yaxis_title='完整模型R² − 移除该因素后的R²',
        xaxis_title='目标 ~ 候选因素；正值表示有增量关联，不代表因果',
        template='plotly_white',height=FIG_HEIGHT,width=FIG_WIDTH)
    return fig


def _fig_csi_waveform(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """CSI 原始波形与滑动平均去噪波形叠加（每条代表子载波一组）。"""
    from .scenarios.csi import denoise_series, entity_of
    frame = ctx.clean.frame
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    window = int(spec.get("denoise_window") or ctx.plan.parameters.get("denoise_window", 5) or 5)
    d = _downsample(frame, 1200)
    fig = go.Figure()
    palette = [("#1f4e79", "#c0392b"), ("#176b58", "#d97706")]
    for i, c in enumerate(cols):
        raw = pd.to_numeric(d[c], errors="coerce")
        sm = denoise_series(raw, window)
        name = entity_of(c) or c
        col_raw, col_sm = palette[i % len(palette)]
        fig.add_trace(go.Scatter(x=d.index, y=raw, mode="lines", name=f"{name} 原始",
                                 line=dict(color=col_raw, width=0.9), opacity=0.55))
        fig.add_trace(go.Scatter(x=d.index, y=sm, mode="lines",
                                 name=f"{name} 去噪（窗口 {window}）",
                                 line=dict(color=col_sm, width=1.8)))
    fig.update_layout(title=spec.get("title", "原始与去噪波形"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", legend=dict(orientation="h"),
                      xaxis_title="时间", yaxis_title="幅度",
                      margin=dict(l=60, r=30, t=50, b=50))
    return fig


def _fig_csi_heatmap(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """子载波幅度热力图：y=实体（天线/子载波），x=时间，颜色=幅度。"""
    from .scenarios.csi import subcarrier_matrix
    cols = [c for c in spec.get("columns", []) if c in ctx.clean.frame.columns]
    if not cols:
        raise ValueError("csi_heatmap 没有可用列")
    mat = subcarrier_matrix(ctx.clean.frame, cols, max_points=300)
    fig = go.Figure(go.Heatmap(z=mat["z"], x=mat["times"], y=mat["entities"],
                               colorscale="Viridis", colorbar=dict(title="幅度"),
                               connectgaps=False))
    fig.update_layout(title=spec.get("title", "子载波幅度热力图"), height=FIG_HEIGHT,
                      width=FIG_WIDTH, template="plotly_white",
                      xaxis_title="时间", yaxis_title="实体（天线/子载波）",
                      margin=dict(l=100, r=30, t=50, b=50))
    return fig


def _fig_csi_spectrogram(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """时频图：对全子载波平均幅度做 STFT，色深为 dB 功率。"""
    from .scenarios.csi import spectrogram_data
    cols = [c for c in spec.get("columns", []) if c in ctx.clean.frame.columns]
    data = spectrogram_data(ctx.clean.frame, cols)
    if data is None:
        raise ValueError("csi_spectrogram 可用样本不足")
    fig = go.Figure(go.Heatmap(z=data["power_db"], x=data["times"], y=data["freqs"],
                               colorscale="Viridis", colorbar=dict(title="功率 (dB)")))
    fig.update_layout(title=spec.get("title", "时频图"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white", xaxis_title="时间", yaxis_title="频率 (Hz)",
                      margin=dict(l=70, r=30, t=50, b=50))
    return fig


def _fig_csi_pca(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """PCA 投影：PC1–PC2 散点，按 activity_label 着色（无标签则按时间顺序着色）。"""
    from .scenarios.csi import entity_of, pca_projection
    frame = ctx.clean.frame
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    pca = pca_projection(frame, cols)
    if pca is None:
        raise ValueError("csi_pca 可用样本或子载波不足")
    scores = pca["scores"]
    explained = [float(v) for v in pca["var_ratio"][:2]]
    fig = go.Figure()
    label_col = ctx.plan.parameters.get("label_column")
    x, y = scores[:, 0], scores[:, 1] if scores.shape[1] > 1 else np.zeros(len(scores))
    if label_col and label_col in frame.columns:
        labels = frame.loc[pca["index"], label_col].astype(str).to_numpy()
        # 同一标签点用同一颜色；标签只用于着色，不参与 PCA 计算
        for lab in sorted(set(labels.tolist())):
            mask = labels == lab
            fig.add_trace(go.Scatter(x=x[mask], y=y[mask], mode="markers", name=lab,
                                     marker=dict(size=5, opacity=0.7)))
    else:
        order = np.arange(len(x))
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="样本",
                                 marker=dict(size=5, opacity=0.7, color=order,
                                             colorscale="Viridis", showscale=True,
                                             colorbar=dict(title="采样序号"))))
    fig.update_layout(title=spec.get("title", "PCA 投影"), height=FIG_HEIGHT, width=FIG_WIDTH,
                      template="plotly_white",
                      xaxis_title=f"PC1（{explained[0]:.1%} 方差）" if explained else "PC1",
                      yaxis_title=(f"PC2（{explained[1]:.1%} 方差）"
                                   if len(explained) > 1 else "PC2（不足两维）"),
                      legend=dict(orientation="h"), margin=dict(l=70, r=30, t=50, b=50))
    return fig


def _fig_csi_timeline(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """事件时间线：全子载波平均幅度的滑动波动，叠加活动片段色带与变化点竖线。"""
    from .scenarios.csi import activity_segments, entity_of
    frame = ctx.clean.frame
    params = ctx.plan.parameters or {}
    cols = [c for c in spec.get("columns", []) if c in frame.columns]
    fig = go.Figure()
    if cols:
        mean_amp = frame[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        w = int(params.get("rolling_window", 10) or 10)
        w = max(3, min(w, max(3, len(mean_amp) // 5)))
        fluct = mean_amp.rolling(w, min_periods=max(3, w // 2)).std()
        fig.add_trace(go.Scatter(x=fluct.index, y=fluct, mode="lines", name=f"滑动波动（窗口 {w}）",
                                 line=dict(color="#1f4e79", width=1.4)))
    segs = activity_segments(frame, params.get("label_column"))
    colors = ["rgba(22,163,74,0.10)", "rgba(192,57,43,0.12)", "rgba(30,79,168,0.10)",
              "rgba(217,119,6,0.12)"]
    label_color: dict[str, str] = {}
    for i, seg in enumerate(segs):
        color = label_color.setdefault(seg["label"], colors[i % len(colors)])
        try:
            x0, x1 = pd.Timestamp(seg["start"]), pd.Timestamp(seg["end"])
        except (ValueError, TypeError):
            continue
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=1, line_width=0,
                      annotation_text=f"{seg['label']}（{seg['duration_s']:.1f}s）",
                      annotation_position="top left", annotation_font_size=11)
    for cp in ctx.change_points[:10]:
        try:
            x = pd.Timestamp(cp.timestamp)
        except (ValueError, TypeError):
            continue
        fig.add_vline(x=x, line_width=1.2, line_dash="dash", line_color="#c0392b",
                      annotation_text=f"变化点 {cp.column}", annotation_font_size=10)
    note = ("色带=activity_label 片段（仅示意标签），竖线=均值变化点；"
            "波动线为全子载波平均幅度的滑动标准差")
    fig.update_layout(title=dict(text=spec.get("title", "活动片段与事件时间线"),
                                 subtitle=dict(text=note, font=dict(size=12, color="#4A5568"))),
                      height=FIG_HEIGHT, width=FIG_WIDTH, template="plotly_white",
                      xaxis_title="时间", yaxis_title="滑动标准差",
                      legend=dict(orientation="h"), margin=dict(l=60, r=30, t=70, b=50))
    return fig


def _lottery_analysis(ctx: ScenarioContext):
    from .scenarios.lottery import analyze_lottery
    return analyze_lottery(ctx.clean.frame, ctx.plan.parameters or {})


def _fig_lottery_freq(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """号码频率柱状图：每个区域一行子图，柱=出现次数，虚线=均匀期望。"""
    analysis = _lottery_analysis(ctx)
    regions = list(analysis["regions"].items())
    if not regions:
        raise ValueError("lottery_freq 没有可绘制的区域")
    fig = make_subplots(rows=len(regions), cols=1,
                        subplot_titles=[f"{r}（{st['n_draws']} 期，{st['n_balls']} 个号码）"
                                        for r, st in regions],
                        vertical_spacing=0.12 if len(regions) > 1 else 0.0)
    for i, (region, st) in enumerate(regions, start=1):
        nums = list(range(1, st["k"] + 1))
        fig.add_trace(go.Bar(x=nums, y=st["counts"], name=f"{region} 出现次数",
                             marker_color="#1E4FA8", showlegend=False), row=i, col=1)
        if st["range_known"]:
            fig.add_hline(y=st["expected"], line_dash="dash", line_color="#c0392b",
                          annotation_text=f"均匀期望 {st['expected']:.1f}", row=i, col=1)
    fig.update_xaxes(title_text="号码")
    fig.update_yaxes(title_text="出现次数")
    fig.update_layout(title=spec.get("title", "号码频率柱状图"), height=max(FIG_HEIGHT, 300 * len(regions)),
                      width=FIG_WIDTH, template="plotly_white",
                      margin=dict(l=60, r=30, t=60, b=50))
    return fig


def _fig_lottery_heatmap(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """位置 × 号码 出现次数热力图：行为区域·位置，列为号码，空白表示该号码不在该区域范围。"""
    from .scenarios.lottery import _col_meta
    analysis = _lottery_analysis(ctx)
    frame = ctx.clean.frame
    params = ctx.plan.parameters or {}
    regions = analysis["regions"]
    if not regions:
        raise ValueError("lottery_heatmap 没有可绘制的区域")
    max_k = max(st["k"] for st in regions.values())
    labels: list[str] = []
    rows: list[np.ndarray] = []
    for region, st in regions.items():
        for c, ps in st["per_position"].items():
            meta = _col_meta(c, params)
            pos = meta.get("position", _entity_of(c))
            labels.append(f"{region}·位置{pos}" if region != "全部" else f"位置{pos}")
            arr = np.full(max_k, np.nan)
            arr[:st["k"]] = ps["counts"]
            rows.append(arr)
    z = np.vstack(rows)
    fig = go.Figure(go.Heatmap(z=z, x=list(range(1, max_k + 1)), y=labels,
                               colorscale="Blues", colorbar=dict(title="次数"),
                               connectgaps=False))
    fig.update_layout(title=spec.get("title", "位置 × 号码热力图"), height=FIG_HEIGHT,
                      width=FIG_WIDTH, template="plotly_white",
                      xaxis_title="号码", yaxis_title="区域·位置",
                      margin=dict(l=100, r=30, t=50, b=50))
    return fig


def _fig_lottery_zone(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """区间分布与奇偶占比：每个区域一行，柱=各号码区间实际占比，虚线=均匀期望占比。"""
    analysis = _lottery_analysis(ctx)
    regions = list(analysis["regions"].items())
    if not regions:
        raise ValueError("lottery_zone 没有可绘制的区域")
    fig = make_subplots(rows=len(regions), cols=1,
                        subplot_titles=[f"{r}（奇数占比 {st['odd_ratio']:.1%}；" +
                                        (f"理论 {st['odd_expected_ratio']:.1%}）" if st['range_known'] else "合法范围未知）")
                                        for r, st in regions],
                        vertical_spacing=0.14 if len(regions) > 1 else 0.0)
    for i, (region, st) in enumerate(regions, start=1):
        xs = [f"{lo}–{hi}" for lo, hi, _, _ in st["zones"]]
        obs = [o / st["n_balls"] if st["n_balls"] else 0.0 for _, _, o, _ in st["zones"]]
        exp = [e / st["n_balls"] if st["n_balls"] and st["range_known"] else None for _, _, _, e in st["zones"]]
        fig.add_trace(go.Bar(x=xs, y=obs, name=f"{region} 实际占比", marker_color="#176b58",
                             showlegend=False), row=i, col=1)
        fig.add_trace(go.Scatter(x=xs, y=exp, mode="lines+markers", name=f"{region} 均匀期望",
                                 line=dict(color="#c0392b", dash="dash"), showlegend=False),
                      row=i, col=1)
    fig.update_yaxes(title_text="占比", tickformat=".0%")
    fig.update_xaxes(title_text="号码区间")
    fig.update_layout(title=spec.get("title", "区间分布与奇偶占比"),
                      height=max(FIG_HEIGHT, 320 * len(regions)), width=FIG_WIDTH,
                      template="plotly_white", margin=dict(l=60, r=30, t=60, b=50))
    return fig


def _fig_lottery_rolling(ctx: ScenarioContext, spec: dict) -> go.Figure:
    """滚动窗口稳定性：各位置号码的滚动均值，虚线为均匀分布理论均值 (k+1)/2。"""
    analysis = _lottery_analysis(ctx)
    frame = ctx.clean.frame
    params = ctx.plan.parameters or {}
    regions = list(analysis["regions"].items())
    if not regions:
        raise ValueError("lottery_rolling 没有可绘制的区域")
    w = int(params.get("rolling_window", 20) or 20)
    w = max(5, min(w, max(5, len(frame) // 3)))
    fig = make_subplots(rows=len(regions), cols=1,
                        subplot_titles=[f"{r}（滚动窗口 {w} 期）" for r, _ in regions],
                        vertical_spacing=0.12 if len(regions) > 1 else 0.0)
    for i, (region, st) in enumerate(regions, start=1):
        for c in st["positions"]:
            s = pd.to_numeric(frame[c], errors="coerce")
            roll = s.rolling(w, min_periods=max(3, w // 2)).mean()
            label = f"{region}·位置{_col_meta_pos(c, params)}"
            fig.add_trace(go.Scatter(x=frame.index, y=roll, mode="lines", name=label,
                                     line=dict(width=1.2)), row=i, col=1)
        fig.add_hline(y=(st["k"] + 1) / 2.0, line_dash="dash", line_color="#6b7280",
                      annotation_text=f"理论均值 {(st['k'] + 1) / 2.0:.1f}", row=i, col=1)
    fig.update_yaxes(title_text="滚动均值（号码）")
    fig.update_layout(title=spec.get("title", "滚动窗口稳定性"), height=max(FIG_HEIGHT, 320 * len(regions)),
                      width=FIG_WIDTH, template="plotly_white", legend=dict(orientation="h"),
                      margin=dict(l=60, r=30, t=60, b=50))
    return fig


def _entity_of(column: Any) -> str:
    text = str(column)
    return text.split("@", 1)[1] if "@" in text else ""


def _col_meta_pos(column: str, params: dict) -> str:
    from .scenarios.lottery import _col_meta
    return _col_meta(column, params).get("position") or _entity_of(column)


_BUILDERS = {
    "lottery_freq": _fig_lottery_freq,
    "lottery_heatmap": _fig_lottery_heatmap,
    "lottery_zone": _fig_lottery_zone,
    "lottery_rolling": _fig_lottery_rolling,
    "csi_waveform": _fig_csi_waveform,
    "csi_heatmap": _fig_csi_heatmap,
    "csi_spectrogram": _fig_csi_spectrogram,
    "csi_pca": _fig_csi_pca,
    "csi_timeline": _fig_csi_timeline,
    "factors": _fig_factors,
    "stock_task": _fig_stock_task,
    "series": lambda ctx, spec: _fig_series(ctx.clean.frame, spec),
    "heatmap": lambda ctx, spec: _fig_heatmap(ctx.clean.frame, spec),
    "spectrum": _fig_spectrum,
    "bar": _fig_bar,
    "metric_bar": _fig_metric_bar,
    "box": _fig_box,
    "anomaly": _fig_anomaly,
    "calendar": _fig_calendar,
    "nav": _fig_nav,
    "rolling": _fig_rolling,
    "fold": _fig_fold,
}


def build_figures(ctx: ScenarioContext, specs: list[dict], outdir: str) -> tuple[list[Artifact], list[str]]:
    os.makedirs(outdir, exist_ok=True)
    artifacts: list[Artifact] = []
    warnings: list[str] = []
    png_hint_given = False          # 修复建议只在首次失败时给一次，避免同样的长文本重复七遍
    built: list[dict[str, Any]] = []

    for i, spec in enumerate(specs):
        kind = spec.get("kind")
        builder = _BUILDERS.get(kind)
        if builder is None:
            warnings.append(f"图表类型未支持，已跳过：{kind}（spec={spec.get('id')}）")
            continue
        try:
            fig = builder(ctx, spec)
        except Exception as exc:  # 记录并继续，不中断整条流水线
            warnings.append(f"图表 {spec.get('id')} 渲染失败：{type(exc).__name__}: {exc}")
            continue
        base = f"fig_{i + 1:02d}_{spec.get('id', kind)}"
        html_path = os.path.join(outdir, base + ".html")
        png_path = os.path.join(outdir, base + ".png")
        try:
            fig.write_html(html_path, include_plotlyjs="cdn")
        except Exception as exc:
            warnings.append(f"交互图 {base}.html 写出失败：{exc}")
            continue
        built.append({"fig": fig, "base": base, "spec": spec,
                      "html": html_path, "png": png_path})

    if not built:
        return artifacts, warnings

    # 先尝试批量导出（一次浏览器会话）；失败再逐张重试，保留原有的清理与提示语义。
    batch_ok, batch_reason = _export_png_batch(
        [b["fig"] for b in built], [b["png"] for b in built])
    if batch_ok:
        results: list[tuple[bool, str]] = [(True, "")] * len(built)
    else:
        results = [_export_png(b["fig"], b["png"]) for b in built]

    for b, (ok, reason) in zip(built, results):
        spec = b["spec"]
        base = b["base"]
        artifacts.append(Artifact(artifact_id=f"art_fig_{spec.get('id', spec.get('kind'))}",
                                  kind="figure_interactive", path=b["html"],
                                  title=spec.get("title", spec.get("kind")),
                                  fields=spec.get("columns", [])))
        if ok:
            artifacts.append(Artifact(artifact_id=f"art_fig_{spec.get('id', spec.get('kind'))}_png",
                                      kind="figure_static", path=b["png"],
                                      title=spec.get("title", spec.get("kind")) + "（静态）",
                                      fields=spec.get("columns", [])))
        else:
            msg = f"静态图 {base}.png 导出失败（kaleido）：{reason or batch_reason}"
            if not png_hint_given:
                msg += "。" + _BROWSER_HINT
                png_hint_given = True
            warnings.append(msg)
    return artifacts, warnings
