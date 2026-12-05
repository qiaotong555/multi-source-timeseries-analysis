# -*- coding: utf-8 -*-
"""时序折线图：实体列不能因为结构性空值画成白图。

背景。多实体透视后（`revenue@AAPL`、`temperature@STA_A`）各实体的时间轴是并集，
一个实体在别人申报的时点上是空值。`mode="lines"` 遇到 NaN 就断线，而这类列
**每两点之间必有一个空值**——结果整张图一条线都画不出来。

这是 #54（停止对实体列插值）带出来的回归：绘图层原本依赖插值后的连续序列。
修复方式是按列取非空点，横轴仍用各自的真实日期，不补点、不插值。

同时锁住一个反向约束：**普通列的真实缺失必须继续断线**，不能被悄悄连上。
"""
from __future__ import annotations

import math

import pandas as pd

from mtsa import viz

IDX = pd.date_range("2020-03-31", periods=6, freq="QE")


def test_entity_column_plots_only_observed_points():
    """实体列：空值被剔除，横轴是真实观测日期，不是补齐后的网格。"""
    frame = pd.DataFrame({"revenue@A": [1.0, None, 2.0, None, 3.0, None]}, index=IDX)
    fig = viz._fig_series(frame, {"columns": ["revenue@A"]})
    trace = fig.data[0]
    assert list(trace.y) == [1.0, 2.0, 3.0]
    assert list(trace.x) == [IDX[0], IDX[2], IDX[4]]
    assert trace.mode == "lines"


def test_entity_column_with_no_observations_is_empty_not_error():
    """全空列不报错，只是没有点——避免一张表拖垮整份报告。"""
    frame = pd.DataFrame({"revenue@A": [None] * 6}, index=IDX)
    fig = viz._fig_series(frame, {"columns": ["revenue@A"]})
    assert len(fig.data[0].y) == 0


def test_plain_column_keeps_real_gaps():
    """普通列的真实缺失必须断线：把缺口连上等于伪造观测。"""
    frame = pd.DataFrame({"temperature": [1.0, None, 2.0]}, index=IDX[:3])
    fig = viz._fig_series(frame, {"columns": ["temperature"]})
    trace = fig.data[0]
    assert len(trace.x) == 3
    assert math.isnan(trace.y[1])
    assert not trace.connectgaps


def test_label_map_and_axis_options_are_applied():
    """图例写中文、纵轴带单位与千分位——图上的 `revenue@AAPL` 读者读不懂。"""
    frame = pd.DataFrame({"revenue@A": [1.0, 2.0]}, index=IDX[:2])
    fig = viz._fig_series(frame, {
        "columns": ["revenue@A"], "label_map": {"revenue@A": "营业收入"},
        "yaxis_title": "百万美元", "yaxis_tickformat": ",.0f"})
    assert fig.data[0].name == "营业收入"
    assert fig.layout.yaxis.title.text == "百万美元"
    assert fig.layout.yaxis.tickformat == ",.0f"
