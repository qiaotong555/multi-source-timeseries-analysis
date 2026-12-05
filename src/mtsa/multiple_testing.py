# -*- coding: utf-8 -*-
"""多重检验校正（Holm step-down）。

为什么需要：一次运行会同时对多列做 ADF / KPSS / Ljung-Box / Jarque-Bera / Mann-Kendall。
每项按 α=0.05 单独判定时，即使所有原假设都为真，期望也会有 0.05×N 个「显著」。
weather 场景 5 列 × 4 类 = 20 项，期望假阳性约 1 个——这正好是「报告里总有一两条
看着像发现、其实只是噪声」的来源。

为什么用 Holm 而不是 Bonferroni：Holm 在同样控制 FWER 的前提下检出力更高，
且不需要检验之间独立（只要求子集有效）。它按 p 升序逐步收紧阈值，
校正后的 p 值保持单调。

**族的定义**（本项目的约定）：同一次运行里、同一种检验，跨目标列算一族。
不把 ADF 与 Jarque-Bera 混进同一族——它们回答的问题不同，混在一起会过度校正，
让真信号也被压掉。族的边界写在报告第 7 节，读者能看到「这次一共比了几次」。
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence


def holm(pvalues: Sequence[Optional[float]]) -> list[Optional[float]]:
    """Holm step-down 校正后的 p 值；`None` / NaN 原样返回。

    返回与输入等长，位置一一对应。校正值不小于原始 p，且按原 p 升序单调不减。
    """
    idx = [i for i, p in enumerate(pvalues)
           if p is not None and math.isfinite(float(p))]
    m = len(idx)
    out: list[Optional[float]] = [None] * len(pvalues)
    if m == 0:
        return out
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: float(pvalues[i])), start=1):
        val = (m - rank + 1) * float(pvalues[i])       # type: ignore[arg-type]
        running = max(running, val)
        out[i] = min(1.0, running)
    return out


def holm_family(items: Iterable[tuple[str, Optional[float]]]) -> dict[str, Optional[float]]:
    """按 key → p 的形式批量校正，返回 key → 校正 p。"""
    materialized = list(items)
    adjusted = holm([p for _, p in materialized])
    return {key: adj for (key, _), adj in zip(materialized, adjusted)}


def reject(p: Optional[float], alpha: float = 0.05) -> Optional[bool]:
    """p 值是否落在拒绝域；`None` 表示无法判定（不是「不显著」）。"""
    if p is None or not math.isfinite(float(p)):
        return None
    return float(p) < alpha
