# -*- coding: utf-8 -*-
"""财务面板导入期数据校验（#76 阶段 ③）。

背景：2026-12-19/20 的两次扩样（AV 12 家、EDGAR 47 家）都在**事后核验**里发现同一类问题——
会计恒等式对不上、负权益、单季净利大于收入、量级突变。这些不是分析口径问题，而是**数据可信度**
问题；事后才发现意味着已经写进报告的结论要回头更正（#74 就是一次）。

本模块把这类检查前移到导入期，做成**纯函数**：不读文件、不联网、不依赖 mtsa 其它模块，
两个导入器（Alpha Vantage / SEC EDGAR）与评估脚本共用同一套判据，避免各写一份导致口径漂移。

设计约定：
- 只**标记**，不改数据、不删行（剔除脏行是另一个决策，见任务书「不做」）；
- 判据全部确定性：同样的输入永远得到同样的违规清单（排序固定），便于写进 meta 复核；
- 阈值显式传参，不藏默认值——恒等式容差、量级倍数都应能被审计。

**已知盲区（不要高估本模块）**：本模块抓不到「逐季单调累积」的量级漂移。
实测 EDGAR 的 MU 在 2026 年 8 个季度里收入从 8,053 涨到 63,613（7.9×），但相邻季环比最大
只有 1.75×，最新季/前 4 季中位数也只有 1.95×——`revenue_jump`（相邻季判据）与任何合理的
倍数阈值都不会标记它。这类异常需要人工判断，且 2026 年的真实值本项目无法独立核实，
因此**不能声称导入期门禁能抓住它**。全 EDGAR 相邻季收入比值中位数 1.04、p99 1.72、最大 3.26，
把阈值降到 3× 只会增加假阳性（>3× 仅 1 行，<1/3 有 11 行），不会带来 MU 这一类检出。

用法：
    from mtsa.datacheck import check_all
    result = check_all(frame, as_of="2026-12-19")
    result["counts"]      # {kind: 条数}
    result["violations"]  # 逐条明细（已排序）
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# 违规类别（写进 meta.violations[].kind，评估与文档按这个字符串引用）
KIND_IDENTITY = "identity_gap"
KIND_NEGATIVE_EQUITY = "negative_equity"
KIND_PROFIT_OVER_REVENUE = "profit_over_revenue"
KIND_REVENUE_JUMP = "revenue_jump"
KIND_FUTURE_PERIOD = "future_period"

ALL_KINDS = (
    KIND_IDENTITY,
    KIND_NEGATIVE_EQUITY,
    KIND_PROFIT_OVER_REVENUE,
    KIND_REVENUE_JUMP,
    KIND_FUTURE_PERIOD,
)

_REQUIRED = ("period", "symbol", "revenue", "net_income",
             "total_assets", "total_liabilities", "total_equity")


def _require_columns(df: pd.DataFrame) -> None:
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise KeyError("财务面板缺少必需列：%s（需要 %s）" % (missing, list(_REQUIRED)))


def _violation(kind: str, symbol: Any, period: Any, detail: str,
               value: float | None = None, threshold: float | None = None) -> dict:
    return {"kind": kind, "symbol": str(symbol), "period": str(period),
            "detail": detail, "value": value, "threshold": threshold}


def identity_gap(df: pd.DataFrame, tol: float = 0.01) -> list[dict]:
    """|资产 − (负债 + 权益)| 超过 `tol` × |资产| 的季度。

    `tol` 是**相对**容差（默认 1% 资产）。三个科目任一缺失的行不判——缺值不是恒等式违规。
    缺口符号写进 detail：正缺口（资产 > 负债+权益）与负缺口要分开统计，
    「权益不含少数股东权益」只能解释正缺口。
    """
    _require_columns(df)
    out: list[dict] = []
    for _, row in df.iterrows():
        a, l, e = row["total_assets"], row["total_liabilities"], row["total_equity"]
        if pd.isna(a) or pd.isna(l) or pd.isna(e) or a == 0:
            continue
        gap = float(a) - (float(l) + float(e))
        rel = gap / abs(float(a))
        if abs(rel) > tol:
            sign = "正" if gap > 0 else "负"
            out.append(_violation(
                KIND_IDENTITY, row["symbol"], row["period"],
                "资产 %.4f − (负债 %.4f + 权益 %.4f) = %+.4f（%s缺口，相对 %.2f%%）"
                % (a, l, e, gap, sign, rel * 100),
                value=round(rel, 6), threshold=tol))
    return out


def negative_equity(df: pd.DataFrame) -> list[dict]:
    """权益为负的季度。

    这类公司「净资产为负时杠杆效应无经济含义」——#75 起已从结论层主导项分布剔除，
    但仍计入指标表、归因表与行业中位数，所以必须能被单独统计出来。
    """
    _require_columns(df)
    out: list[dict] = []
    for _, row in df.iterrows():
        e = row["total_equity"]
        if pd.isna(e):
            continue
        if float(e) < 0:
            out.append(_violation(
                KIND_NEGATIVE_EQUITY, row["symbol"], row["period"],
                "权益 %.4f < 0（资产 %.4f，负债 %.4f）"
                % (e, row["total_assets"], row["total_liabilities"]),
                value=float(e), threshold=0.0))
    return out


def profit_over_revenue(df: pd.DataFrame) -> list[dict]:
    """单季净利润 > 单季收入。

    会计上不可能（除非含巨额非经常性损益且收入口径不同），一律标记；是否剔除由人决定。
    """
    _require_columns(df)
    out: list[dict] = []
    for _, row in df.iterrows():
        rev, ni = row["revenue"], row["net_income"]
        if pd.isna(rev) or pd.isna(ni):
            continue
        if float(ni) > float(rev):
            out.append(_violation(
                KIND_PROFIT_OVER_REVENUE, row["symbol"], row["period"],
                "单季净利润 %.4f > 单季收入 %.4f" % (ni, rev),
                value=float(ni), threshold=float(rev)))
    return out


def revenue_jump(df: pd.DataFrame, factor: float = 5.0) -> list[dict]:
    """相邻季度收入突变：本期/上期 > `factor` 或 < 1/`factor`。

    只在**同一公司**内、按 period 排序后比较相邻两行；上期或本期缺失、任一非正则跳过。
    用于抓「数据商更新中途」或拼接错位导致的量级异常（如单季收入放大一个数量级）。
    """
    _require_columns(df)
    out: list[dict] = []
    for symbol, group in df.groupby("symbol", sort=True):
        group = group.sort_values("period")
        prev_rev: float | None = None
        prev_period: Any = None
        for _, row in group.iterrows():
            cur = row["revenue"]
            if prev_rev is not None and pd.notna(cur) and prev_rev > 0 and float(cur) > 0:
                ratio = float(cur) / prev_rev
                if ratio > factor or ratio < 1.0 / factor:
                    out.append(_violation(
                        KIND_REVENUE_JUMP, symbol, row["period"],
                        "收入 %.4f 相对上一季（%s：%.4f）比值 %.2f，超出 [%.2f, %.2f]"
                        % (cur, prev_period, prev_rev, ratio, 1.0 / factor, factor),
                        value=round(ratio, 6), threshold=factor))
            prev_rev = float(cur) if pd.notna(cur) else None
            prev_period = row["period"]
    return out


def future_periods(df: pd.DataFrame, as_of: str) -> list[dict]:
    """期末晚于抓取日 `as_of` 的季度（period 为 ISO 日期串，按字典序即时间序）。"""
    _require_columns(df)
    out: list[dict] = []
    for _, row in df.iterrows():
        period = str(row["period"])
        if period > str(as_of):
            out.append(_violation(
                KIND_FUTURE_PERIOD, row["symbol"], row["period"],
                "期末 %s 晚于抓取日 %s" % (period, as_of),
                value=None, threshold=None))
    return out


def magnitude_outliers(df: pd.DataFrame, factor: float = 5.0) -> list[dict]:
    """量级异常：单季净利 > 收入 + 相邻季收入突变。"""
    return profit_over_revenue(df) + revenue_jump(df, factor=factor)


def _sort_key(v: dict) -> tuple:
    return (v["kind"], v["symbol"], v["period"])


def summarize(violations: list[dict]) -> dict:
    """按类别与公司汇总，供 meta 与报告 caveat 直接引用。"""
    by_kind = {k: 0 for k in ALL_KINDS}
    by_symbol: dict[str, dict[str, int]] = {}
    for v in violations:
        by_kind[v["kind"]] = by_kind.get(v["kind"], 0) + 1
        slot = by_symbol.setdefault(v["symbol"], {})
        slot[v["kind"]] = slot.get(v["kind"], 0) + 1
    return {
        "counts": by_kind,
        "n_violations": len(violations),
        "n_symbols": len(by_symbol),
        "by_symbol": {s: by_symbol[s] for s in sorted(by_symbol)},
    }


def check_all(df: pd.DataFrame, as_of: str | None = None,
              identity_tol: float = 0.01, jump_factor: float = 5.0) -> dict:
    """跑全部校验，返回 {violations, counts, n_violations, n_symbols, by_symbol, params}。

    `as_of` 为空时跳过未来期末检查（本地重放历史夹具时不需要）。
    """
    _require_columns(df)
    violations: list[dict] = []
    violations += identity_gap(df, tol=identity_tol)
    violations += negative_equity(df)
    violations += magnitude_outliers(df, factor=jump_factor)
    if as_of is not None:
        violations += future_periods(df, as_of=as_of)
    violations.sort(key=_sort_key)
    result = summarize(violations)
    result["violations"] = violations
    result["params"] = {"identity_tol": identity_tol, "jump_factor": jump_factor,
                        "as_of": as_of}
    return result
