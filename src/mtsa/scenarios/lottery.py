# -*- coding: utf-8 -*-
"""彩票场景适配器。

输入为长表：issue、draw_time、number、position、region（期号/开奖时间/号码/位置/区域）。
清洗阶段按 (region, position) 透视成宽表：每行一期，每列是某区域某位置的号码。

只做「频率、分布、随机性」检验：
- 号码频率（卡方拟合优度：是否均匀）；
- 位置分布（各位置均值、归一化熵、位置×号码热力图）；
- 奇偶比例、号码区间分布（卡方）；
- 随机性（游程检验、每期奇数个数游程、Ljung-Box 自相关）；
- 不同时间窗口的稳定性（窗口×号码列联表卡方、前后半段比例最大差）。

边界：不预测中奖号码，不把历史频率当作下一期的概率优势；「未拒绝均匀/随机」也不等于证明了公平。
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from ..models import (
    AnalysisPlan,
    CleanDataset,
    Conclusion,
    DatasetProfile,
    Evidence,
    MetricRow,
    MetricTable,
    QualityReport,
    TestResultRow,
)
from ..stats_tests import apply_holm, ljungbox_fft
from .base import ScenarioAdapter, ScenarioContext, register

NUMBER_HINT = re.compile(r"(^number$|^num$|^ball$|号码|中奖号|开奖号)", re.I)
POSITION_HINT = re.compile(r"(position|^pos$|位置|顺序|第几)", re.I)
REGION_HINT = re.compile(r"(region|zone|pool|区域|分区|区)", re.I)
ISSUE_HINT = re.compile(r"(issue|期号|^期$)", re.I)
TIME_HINT = re.compile(r"(draw_time|draw_date|time|date|时间|日期)", re.I)
N_ZONES = 3
N_WINDOWS = 4


def entity_of(column: Any) -> str:
    text = str(column)
    return text.split("@", 1)[1] if "@" in text else ""


def _roles(frame: pd.DataFrame) -> dict[str, Optional[str]]:
    roles: dict[str, Optional[str]] = {
        "number": None, "position": None, "region": None, "issue": None, "time": None,
    }
    for col in frame.columns:
        name = str(col)
        low = name.lower()
        if roles["number"] is None and NUMBER_HINT.search(name):
            roles["number"] = col
        elif roles["position"] is None and POSITION_HINT.search(name):
            roles["position"] = col
        elif roles["region"] is None and REGION_HINT.search(low):
            roles["region"] = col
        elif roles["issue"] is None and ISSUE_HINT.search(name):
            roles["issue"] = col
        elif roles["time"] is None and TIME_HINT.search(low):
            roles["time"] = col
    return roles


def _col_meta(col: str, params: dict) -> dict[str, str]:
    """从宽表列名解析出区域/位置（取决于透视时用了哪些角色列）。"""
    ent = entity_of(col)
    roles = list(params.get("entity_roles") or [])
    parts = ent.split("/") if ent else []
    meta = {"entity": ent, "region": "全部", "position": ent}
    if len(roles) == len(parts):
        for role, val in zip(roles, parts):
            meta[role] = val
    return meta


def _zone_bounds(k: int, n_zones: int = N_ZONES) -> list[tuple[int, int]]:
    """把 1..k 均分成 n_zones 个互不重叠的连续号码区间（闭区间）。"""
    zones = np.array_split(np.arange(1, k + 1), n_zones)
    return [(int(z[0]), int(z[-1])) for z in zones if len(z) > 0]


def _runs_on_odd_counts(odd_counts: np.ndarray, n_positions: int) -> tuple[float, float]:
    """每期奇数个数相对「半数位置」的游程检验（>半数记 +，<半数记 -，相等期剔除）。

    不用中位数二值化：单号码区域（蓝球）每期奇数个数只有 0/1，奇数占比不过半时
    中位数就是 0，中位数切分退化成一个符号、检验无法计算。
    """
    x = np.asarray(odd_counts, dtype=float)
    half = n_positions / 2.0
    signs = np.where(x > half, 1.0, np.where(x < half, -1.0, 0.0))
    signs = signs[signs != 0]
    n = len(signs)
    if n < 10:
        return float("nan"), float("nan")
    n_pos = int((signs > 0).sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    exp = 2.0 * n_pos * n_neg / n + 1.0
    var = (2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n)) / (n ** 2 * (n - 1))
    if var <= 0:
        return float("nan"), float("nan")
    z = (runs - exp) / math.sqrt(var)
    p = float(2.0 * (1.0 - sp_stats.norm.cdf(abs(z))))
    return float(z), p


def _normalized_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0 or len(counts) < 2:
        return float("nan")
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log(p)) / math.log(len(counts)))


def _chi2_uniform(counts: np.ndarray) -> tuple[float, float, int]:
    total = int(counts.sum())
    if total <= 0:
        return float("nan"), float("nan"), 0
    expected = np.full(len(counts), total / len(counts), dtype=float)
    stat = float(np.sum((counts - expected) ** 2 / expected))
    p = float(1.0 - sp_stats.chi2.cdf(stat, len(counts) - 1))
    return stat, p, len(counts) - 1


def analyze_lottery(frame: pd.DataFrame, params: dict) -> dict[str, Any]:
    """彩票核心统计的确定性实现（指标、检验、结论、图表共用同一份结果）。"""
    number = params.get("number_column")
    cols = sorted([c for c in frame.columns
                   if "@" in str(c) and str(c).split("@", 1)[0] == str(number)],
                  key=entity_of)
    if not cols and number in frame.columns:
        cols = [number]
    out: dict[str, Any] = {"cols": cols, "regions": {}, "n_draws": int(len(frame))}
    if not cols:
        return out
    metas = {c: _col_meta(c, params) for c in cols}
    region_order: list[str] = []
    for c in cols:
        reg = metas[c]["region"]
        if reg not in region_order:
            region_order.append(reg)
    n_draws = int(len(frame))
    n_windows = int(params.get("n_windows", N_WINDOWS) or N_WINDOWS)
    n_windows = max(2, min(n_windows, max(2, n_draws // 10)))

    for region in region_order:
        rcols = [c for c in cols if metas[c]["region"] == region]
        num = frame[rcols].apply(pd.to_numeric, errors="coerce")
        values = num.to_numpy(dtype=float)
        present = values[~np.isnan(values)]
        if present.size == 0:
            continue
        declared = (params.get("number_ranges") or {}).get(region)
        range_known = declared is not None
        k = int(declared) if range_known else int(np.nanmax(values))
        if not np.isfinite(present).all() or np.any(present != np.floor(present)) or np.any(present < 1):
            raise ValueError("彩票号码必须是正整数，不能插值或截断小数")
        if range_known and (k < 2 or np.any(present > k)):
            raise ValueError(f"{region} 号码超出声明范围 1..{k}")
        if k < 2:
            continue
        flat = present.astype(int)
        counts = np.bincount(flat, minlength=k + 1)[1:k + 1].astype(float)
        total = float(counts.sum())
        chi2, chi2_p, chi2_dof = _chi2_uniform(counts)
        hottest = int(np.argmax(counts)) + 1
        coldest = int(np.argmin(counts)) + 1
        expected = total / k
        max_dev = float(np.max(np.abs(counts - expected) / expected)) if expected > 0 else float("nan")
        max_dev_num = int(np.argmax(np.abs(counts - expected))) + 1
        odd = float(counts[(np.arange(1, k + 1) % 2 == 1)].sum())
        even = total - odd
        odd_exp = total * ((k + 1) // 2) / k
        even_exp = total - odd_exp
        odd_chi2 = (float((odd - odd_exp) ** 2 / odd_exp + (even - even_exp) ** 2 / even_exp)
                    if odd_exp > 0 and even_exp > 0 else float("nan"))
        odd_p = float(1.0 - sp_stats.chi2.cdf(odd_chi2, 1)) if np.isfinite(odd_chi2) else float("nan")
        zones = []
        zone_chi2 = zone_p = float("nan")
        bounds = _zone_bounds(k)
        if len(bounds) >= 2:
            obs = []
            for lo, hi in bounds:
                obs.append(float(counts[lo - 1:hi].sum()))
            obs_arr = np.asarray(obs, dtype=float)
            exp_arr = np.asarray([total * (hi - lo + 1) / k for lo, hi in bounds])
            if np.all(exp_arr > 0):
                zone_chi2 = float(np.sum((obs_arr - exp_arr) ** 2 / exp_arr))
                zone_p = float(1.0 - sp_stats.chi2.cdf(zone_chi2, len(obs_arr) - 1))
            zones = [(int(bounds[i][0]), int(bounds[i][1]), float(obs[i]),
                      float(exp_arr[i])) for i in range(len(bounds))]

        if not range_known:
            chi2 = chi2_p = odd_chi2 = odd_p = zone_chi2 = zone_p = float("nan")

        # 时间窗口稳定性：窗口×号码列联表卡方 + 前后半段最大比例差
        win_chi2 = win_p = float("nan")
        win_dof = None
        win_note = ""
        half_dev = half_num = float("nan")
        window_table = []
        if n_draws >= n_windows * 10:
            edges = np.linspace(0, n_draws, n_windows + 1).astype(int)
            rows = []
            for i in range(n_windows):
                chunk = values[edges[i]:edges[i + 1], :]
                cvals = chunk[~np.isnan(chunk)].astype(int)
                rows.append(np.bincount(cvals, minlength=k + 1)[1:k + 1].astype(float))
            table = np.vstack(rows)
            window_table = table
            keep = table.sum(axis=0) > 0
            sub = table[:, keep]
            if sub.shape[1] >= 2 and sub.sum() > 0:
                try:
                    res = sp_stats.chi2_contingency(sub, correction=False)
                    win_chi2, win_p, win_dof = float(res[0]), float(res[1]), int(res[2])
                    expect = np.asarray(res[3])
                    if float((expect < 5).mean()) > 0.2:
                        win_note = "超过 20% 的格子期望频数 < 5，卡方近似需谨慎"
                except ValueError:
                    win_note = "列联表存在全零行/列，未计算窗口卡方"
        if n_draws >= 20:
            half = n_draws // 2
            def _counts(block: np.ndarray) -> np.ndarray:
                v = block[~np.isnan(block)].astype(int)
                if v.size == 0:
                    return np.zeros(k, dtype=float)
                return np.bincount(v, minlength=k + 1)[1:k + 1].astype(float)
            c1, c2 = _counts(values[:half]), _counts(values[half:])
            p1 = c1 / c1.sum() if c1.sum() > 0 else np.zeros(k)
            p2 = c2 / c2.sum() if c2.sum() > 0 else np.zeros(k)
            diff = np.abs(p1 - p2)
            if diff.size:
                half_dev = float(np.max(diff))
                half_num = int(np.argmax(diff)) + 1

        per_position: dict[str, dict] = {}
        for c in rcols:
            s = pd.to_numeric(frame[c], errors="coerce").dropna()
            if s.empty:
                continue
            vals = s.to_numpy(dtype=float)
            vc = np.bincount(vals.astype(int), minlength=k + 1)[1:k + 1].astype(float)
            lag1 = None
            if len(vals) > 10 and np.std(vals[:-1]) > 0 and np.std(vals[1:]) > 0:
                lag1 = float(np.corrcoef(vals[:-1], vals[1:])[0, 1])
            lags = int(min(int(params.get("max_lag", 5) or 5), max(1, len(vals) // 5)))
            lb_q, lb_p = ljungbox_fft(vals, lags)
            per_position[c] = {
                "position": metas[c]["position"], "n": int(len(vals)),
                "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "entropy": _normalized_entropy(vc), "counts": vc,
                "lag1": lag1, "lb_q": lb_q, "lb_p": lb_p, "lb_lags": lags,
            }

        # 每期奇数个数的游程：以「半数位置」为界二值化（单号码区域的 0/1 也适用）
        odd_counts = (num % 2 == 1).sum(axis=1).to_numpy()
        run_z, run_p = _runs_on_odd_counts(odd_counts, len(rcols))

        out["regions"][region] = {
            "positions": rcols, "k": k, "range_known": range_known,
            "odd_expected_ratio": ((k + 1) // 2) / k,
            "n_draws": n_draws, "n_balls": int(total),
            "counts": counts, "chi2": chi2, "chi2_p": chi2_p, "chi2_dof": chi2_dof,
            "hottest": hottest, "hottest_count": float(counts[hottest - 1]),
            "coldest": coldest, "coldest_count": float(counts[coldest - 1]),
            "max_dev": max_dev, "max_dev_number": max_dev_num, "expected": expected,
            "odd": odd, "even": even, "odd_ratio": float(odd / total) if total > 0 else float("nan"),
            "odd_chi2": odd_chi2, "odd_p": odd_p,
            "zones": zones, "zone_chi2": zone_chi2, "zone_p": zone_p,
            "window_chi2": win_chi2, "window_p": win_p, "window_dof": win_dof,
            "window_note": win_note, "window_table": window_table,
            "half_max_dev": half_dev, "half_dev_number": half_num,
            "per_position": per_position,
            "run_z": run_z, "run_p": run_p,
        }
    return out


class LotteryAdapter(ScenarioAdapter):
    scene_id = "lottery"
    name = "彩票号码统计检验"

    # ---------------- 场景识别 ----------------
    def detect(self, frame: pd.DataFrame, profile: DatasetProfile) -> float:
        roles = _roles(frame)
        if not roles.get("number") or not roles.get("time"):
            return 0.0
        hit = 0.30
        if roles.get("position"):
            hit += 0.25
        if roles.get("region"):
            hit += 0.20
        if roles.get("issue"):
            hit += 0.15
        if not (roles.get("position") or roles.get("region")):
            return 0.0
        return round(min(1.0, hit), 4)

    # ---------------- 分析计划 ----------------
    def plan(self, question: str, profile: DatasetProfile, quality: QualityReport,
             frame: pd.DataFrame) -> AnalysisPlan:
        roles = _roles(frame)
        number = roles["number"]
        targets = [number] if number else list(profile.numeric_columns[:2])
        entity_roles: list[str] = []
        entity_cols: list[str] = []
        for role in ("region", "position"):
            c = roles.get(role)
            if c and c in frame.columns and int(frame[c].nunique(dropna=True)) >= 2:
                entity_roles.append(role)
                entity_cols.append(c)
        if not entity_cols:
            entity_cols = [c for c in profile.group_columns if c in frame.columns][:1]
            entity_roles = ["position"] if entity_cols else []
        # 合法范围来自显式元数据，不能由样本最大值推断。
        number_ranges = {}
        if "number_max" in frame.columns:
            groups = frame.groupby(roles["region"], dropna=False) if roles.get("region") in entity_cols else [("全部", frame)]
            for region, block in groups:
                declared = pd.to_numeric(block["number_max"], errors="raise").dropna().unique()
                if len(declared) != 1 or not np.isfinite(declared[0]) or declared[0] < 2 or declared[0] != int(declared[0]):
                    raise ValueError("每个区域的 number_max 必须是唯一的合法正整数上界")
                number_ranges[str(region)] = int(declared[0])
                if number and (pd.to_numeric(block[number], errors="raise").dropna() > declared[0]).any():
                    raise ValueError(f"{region} 号码超出声明范围 1..{int(declared[0])}")
        if number:
            values = pd.to_numeric(frame[number], errors="raise").dropna()
            if not np.isfinite(values).all() or (values < 1).any() or (values != np.floor(values)).any():
                raise ValueError("彩票号码必须是正整数")
            keys = [c for c in (roles["time"], *entity_cols) if c]
            if keys and (frame.groupby(keys, dropna=False)[number].nunique(dropna=True) > 1).any():
                raise ValueError("同一期同区域同位置存在冲突号码，不能取平均")
        n_draws = int(frame[roles["issue"]].nunique()) if roles.get("issue") else int(len(frame))
        params: dict[str, Any] = {
            "number_column": number,
            "number_ranges": number_ranges,
            "fill_missing": False,
            "position_column": roles["position"],
            "region_column": roles["region"],
            "issue_column": roles["issue"],
            "entity_roles": entity_roles,
            "n_windows": N_WINDOWS,
            "max_lag": 5,
            "rolling_window": max(10, n_draws // 10),
            "alpha": 0.05,
            "n_draws_estimate": n_draws,
        }
        if len(entity_cols) >= 2:
            params["group_key_columns"] = entity_cols
        exclude = [c for c in (roles["issue"], roles["position"], roles["region"], "number_max")
                   if c and c in frame.columns]
        if exclude:
            params["exclude_columns"] = exclude
        return AnalysisPlan(
            scene_id="lottery",
            scene_confidence=0.0,
            question=question,
            target_columns=targets,
            group_column=roles["position"] or (entity_cols[0] if entity_cols else None),
            resample_rule=None,
            analyses=["randomness"],
            parameters=params,
            not_supported=["trend", "corr", "lag", "extreme", "spectrum", "changepoint",
                           "anomaly", "test", "stationarity", "normality", "seasonal",
                           "factors", "forecast"],
        )

    # ---------------- 专属指标 ----------------
    def extra_metrics(self, clean: CleanDataset, plan: AnalysisPlan) -> MetricTable:
        frame = clean.frame
        params = plan.parameters or {}
        analysis = analyze_lottery(frame, params)
        rows: list[MetricRow] = []

        def add(mid, name, col, value, unit, method, formula, window=None, group=None):
            rows.append(MetricRow(
                metric_id=mid, name=name, column=str(col or ""), group=group,
                value=None if value is None or (isinstance(value, float) and not np.isfinite(value)) else float(value),
                unit=unit, window=window, method=method, formula=formula,
            ))

        add("lot.total_draws", "总期数", "", float(analysis["n_draws"]), "期",
            "count", "len(draws)")
        if not analysis["regions"]:
            return MetricTable(rows=rows, generated_by="mtsa.scenarios.lottery.extra_metrics",
                               code_ref="src/mtsa/scenarios/lottery.py::LotteryAdapter.extra_metrics")

        for region, st in analysis["regions"].items():
            k = st["k"]
            add(f"lot.range:{region}", "号码范围上界（声明规则；未知时仅为观测最大值）", region, float(k), "号",
                "declared_max" if st["range_known"] else "observed_max",
                "number_max 元数据" if st["range_known"] else "仅观测范围，不用于均匀性判定")
            add(f"lot.freq.chi2:{region}", "号码频率卡方统计量", region, st["chi2"], None,
                "chi2_goodness_of_fit", f"sum((obs-exp)^2/exp), exp={st['n_balls']}/{k}")
            add(f"lot.freq.chi2_p:{region}", "号码频率卡方 p 值", region, st["chi2_p"], None,
                "chi2_goodness_of_fit", f"1 - chi2.cdf(stat, df={st['chi2_dof']})")
            add(f"lot.freq.max_abs_dev:{region}", "号码频率最大相对偏差",
                f"{region}#{st['max_dev_number']}", st["max_dev"], None,
                "max_rel_dev", "max(|obs-exp|/exp)")
            add(f"lot.freq.hottest:{region}", f"最热号码（出现 {int(st['hottest_count'])} 次）",
                region, float(st["hottest"]), "号", "argmax", "argmax(counts)（并列取小号）")
            add(f"lot.freq.coldest:{region}", f"最冷号码（出现 {int(st['coldest_count'])} 次）",
                region, float(st["coldest"]), "号", "argmin", "argmin(counts)（并列取小号）")
            add(f"lot.oddeven.odd_ratio:{region}", "奇数比例", region, st["odd_ratio"], None,
                "odd_share", "sum(counts[odd]) / total")
            add(f"lot.oddeven.chi2:{region}", "奇偶分布卡方统计量", region, st["odd_chi2"], None,
                "chi2_goodness_of_fit", "期望频数按合法号码池中奇数、偶数的数量比例计算")
            add(f"lot.oddeven.chi2_p:{region}", "奇偶分布卡方 p 值", region, st["odd_p"], None,
                "chi2_goodness_of_fit", "1 - chi2.cdf(stat, df=1)")
            add(f"lot.zone.chi2_p:{region}", "区间分布卡方 p 值", region, st["zone_p"], None,
                "chi2_goodness_of_fit", f"{N_ZONES} 个连续号码区间，df={max(len(st['zones']) - 1, 0)}")
            add(f"lot.zone.max_abs_dev:{region}", "区间占比最大绝对偏差", region,
                max((abs(o - e) / e for _, _, o, e in st["zones"]), default=None), None,
                "max_rel_dev", "max(|obs-exp|/exp) over number zones")
            add(f"lot.window.chi2:{region}", "时间窗口同质性卡方统计量", region,
                st["window_chi2"], None, "chi2_contingency",
                f"{N_WINDOWS} 个等分时间窗口 × {k} 个号码的列联表")
            add(f"lot.window.chi2_p:{region}", "时间窗口同质性卡方 p 值", region,
                st["window_p"], None, "chi2_contingency",
                f"1 - chi2.cdf(stat, df={st['window_dof']})" if st["window_dof"] else "—")
            add(f"lot.window.max_half_dev:{region}", "前后半段最大频率占比差",
                f"{region}#{st['half_dev_number']}", st["half_max_dev"], None,
                "half_split_max_diff", "max(|p_first_half - p_second_half|)")
            add(f"lot.run.odd_count:{region}", "每期奇数个数游程检验 p 值",
                region, st["run_p"], None, "runs_test",
                "每期奇数个数与该区域位置数的一半比较二值化（相等期剔除），做 Wald–Wolfowitz 游程检验")
            if st.get("window_note"):
                # 近似条件不满足时给出显式指标行，报告与结论可引用，而不是只写在注释里
                add(f"lot.window.note_flag:{region}", "窗口卡方近似提示", region, 1.0, None,
                    "caveat_flag", st["window_note"])
            for c, ps in st["per_position"].items():
                pos = ps["position"]
                add(f"lot.position.mean:{c}", f"位置 {pos} 号码均值", c, ps["mean"], "号",
                    "mean", "mean(number)")
                add(f"lot.position.std:{c}", f"位置 {pos} 号码标准差", c, ps["std"], "号",
                    "std", "std(number, ddof=1)")
                add(f"lot.position.entropy:{c}", f"位置 {pos} 号码分布归一化熵", c,
                    ps["entropy"], None, "normalized_entropy",
                    "H(counts)/log(k)，1 表示完全均匀")
                add(f"lot.autocorr.lag1:{c}", f"位置 {pos} 号码一阶自相关", c, ps["lag1"], None,
                    "pearson_lag1", "corr(x[:-1], x[1:])")
                add(f"lot.autocorr.lb_p:{c}", f"位置 {pos} Ljung-Box p 值（lag={ps['lb_lags']}）",
                    c, ps["lb_p"], None, "ljung_box", f"ljungbox(x, lags={ps['lb_lags']})")
                add(f"lot.position.counts:{c}@N{int(np.argmax(ps['counts'])) + 1}",
                    f"位置 {pos} 出现最多的号码", c,
                    float(np.argmax(ps["counts"]) + 1), "号", "argmax",
                    "argmax(counts)（并列取小号）", window=f"次数={int(ps['counts'].max())}")

        # 每个号码的频数单独落指标：完整表见 scenario_metrics.csv / 图 csi→lot_freq
        for region, st in analysis["regions"].items():
            for num_i, cnt in enumerate(st["counts"], start=1):
                add(f"lot.freq.count:{region}#{num_i}", f"号码 {num_i} 出现次数",
                    f"{region}#{num_i}", float(cnt), "次", "count", "count(number == num_i)")
        return MetricTable(rows=rows, generated_by="mtsa.scenarios.lottery.extra_metrics",
                           code_ref="src/mtsa/scenarios/lottery.py::LotteryAdapter.extra_metrics")

    # ---------------- 场景专属检验 ----------------
    def extra_tests(self, clean: CleanDataset, plan: AnalysisPlan) -> list[TestResultRow]:
        analysis = analyze_lottery(clean.frame, plan.parameters or {})
        rows: list[TestResultRow] = []
        alpha = 0.05
        for region, st in analysis["regions"].items():
            k, dof = st["k"], st["chi2_dof"]

            def _verdict(p):
                if p is None or not np.isfinite(p):
                    return "无法判定"
                return "拒绝原假设" if p < alpha else "不能拒绝原假设"

            rows.append(TestResultRow(
                test_id=f"lot_freq:{region}", name="号码频率卡方检验（均匀分布）", column=region,
                statistic=st["chi2"], p_value=st["chi2_p"], critical_value=float(dof),
                reject_null=bool(st["chi2_p"] < alpha) if np.isfinite(st["chi2_p"]) else None,
                conclusion=(f"{_verdict(st['chi2_p'])}：号码 1–{k} 的频数与均匀分布"
                            f"{'存在显著差异' if np.isfinite(st['chi2_p']) and st['chi2_p'] < alpha else '无显著差异'}")
                if np.isfinite(st["chi2_p"]) else "缺少合法号码范围或样本不足，无法判定",
                assumptions=f"df={dof}；每类期望频数 {st['n_balls'] / k:.1f}（>=5 才可靠）；合法范围1..{k}须由元数据声明",
            ))
            rows.append(TestResultRow(
                test_id=f"lot_odd_even:{region}", name="奇偶分布卡方检验", column=region,
                statistic=st["odd_chi2"], p_value=st["odd_p"], critical_value=1.0,
                reject_null=bool(st["odd_p"] < alpha) if np.isfinite(st["odd_p"]) else None,
                conclusion=(f"{_verdict(st['odd_p'])}：奇数占比 {st['odd_ratio']:.2%}"),
                assumptions="原假设奇偶概率按声明号码池计数；df=1；每格期望频数 >=5",
            ))
            if st["zones"]:
                rows.append(TestResultRow(
                    test_id=f"lot_zone:{region}", name=f"号码区间分布卡方检验（{len(st['zones'])} 区间）",
                    column=region, statistic=st["zone_chi2"], p_value=st["zone_p"],
                    critical_value=float(max(len(st["zones"]) - 1, 0)),
                    reject_null=bool(st["zone_p"] < alpha) if np.isfinite(st["zone_p"]) else None,
                    conclusion=(f"{_verdict(st['zone_p'])}：区间 "
                                + "、".join(f"{lo}–{hi}" for lo, hi, _, _ in st["zones"])),
                    assumptions="把 1..k 切为连续区间，期望占比按区间含号码个数计算",
                ))
            if np.isfinite(st["window_p"]):
                rows.append(TestResultRow(
                    test_id=f"lot_window:{region}", name="时间窗口同质性卡方检验", column=region,
                    statistic=st["window_chi2"], p_value=st["window_p"],
                    critical_value=float(st["window_dof"]) if st["window_dof"] else None,
                    reject_null=bool(st["window_p"] < alpha),
                    conclusion=(f"{_verdict(st['window_p'])}："
                                f"按时间等分窗口后号码分布"
                                f"{'存在显著差异' if st['window_p'] < alpha else '无显著差异'}"
                                + (f"（{st['window_note']}）" if st.get("window_note") else "")),
                    assumptions=(f"{N_WINDOWS} 个等分时间窗口 × {k} 个号码的列联表；"
                                 f"df={st['window_dof']}；"
                                 + (st["window_note"] or "要求每格期望频数 >=5")),
                ))
            rows.append(TestResultRow(
                test_id=f"lot_run:{region}", name="游程检验（每期奇数个数相对半数位置）", column=region,
                statistic=st["run_z"], p_value=st["run_p"],
                reject_null=bool(st["run_p"] < alpha) if np.isfinite(st["run_p"]) else None,
                conclusion=(f"{_verdict(st['run_p'])}：每期奇数个数的序列"
                            + ("存在聚集或交替结构" if np.isfinite(st["run_p"]) and st["run_p"] < alpha
                               else "未发现显著的非随机结构")),
                assumptions="以每期奇数个数 > 位置数/2 记 +、< 记 -（相等期剔除）；n >= 10",
            ))
            for c, ps in st["per_position"].items():
                q, p = ps["lb_q"], ps["lb_p"]
                rows.append(TestResultRow(
                    test_id=f"lot_ljungbox:{c}", name=f"Ljung-Box 自相关检验（lag={ps['lb_lags']}）",
                    column=c, statistic=q, p_value=p,
                    reject_null=bool(p < alpha) if np.isfinite(p) else None,
                    conclusion=(f"{_verdict(p)}：位置 {ps['position']} 的号码序列"
                                + ("存在显著自相关" if np.isfinite(p) and p < alpha else "未发现显著自相关")),
                    assumptions=f"检验前 {ps['lb_lags']} 阶自相关；要求样本量 > lag",
                ))
        return apply_holm(rows)

    # ---------------- 图表 ----------------
    def figure_specs(self, plan: AnalysisPlan) -> list[dict]:
        cols = list(plan.target_columns)
        return [
            {"id": "lot_freq", "kind": "lottery_freq", "title": "号码频率柱状图",
             "columns": cols},
            {"id": "lot_heatmap", "kind": "lottery_heatmap", "title": "位置 × 号码出现次数热力图",
             "columns": cols},
            {"id": "lot_zone", "kind": "lottery_zone", "title": "区间分布与奇偶占比",
             "columns": cols},
            {"id": "lot_rolling", "kind": "lottery_rolling", "title": "滚动窗口稳定性",
             "columns": cols},
        ]

    # ---------------- 报告章节 ----------------
    def report_sections(self, ctx: ScenarioContext) -> list[tuple[str, list[str]]]:
        from ..report import _fmt, _md_table
        analysis = analyze_lottery(ctx.clean.frame, ctx.plan.parameters or {})
        lines: list[str] = []
        if not analysis["regions"]:
            return [("## 5b. 号码频率、分布与稳定性", ["未识别到可用的号码列。"])]
        for region, st in analysis["regions"].items():
            lines += [f"### {region}（{st['n_draws']} 期，号码 1–{st['k']}）", ""]
            lines.append(_md_table(["项目", "取值"], [
                ["号码总数", str(st["n_balls"])],
                ["频率卡方统计量（df；未校正 p）",
                 f"{_fmt(st['chi2'])}（{st['chi2_dof']}），p={_fmt(st['chi2_p'])}"],
                ["最热号码", f"{st['hottest']}（{int(st['hottest_count'])} 次）"],
                ["最冷号码", f"{st['coldest']}（{int(st['coldest_count'])} 次）"],
                ["最大相对偏差", f"{st['max_dev']:.2%}（号码 {st['max_dev_number']}）"],
                ["奇数占比（理论比例按合法号码池计算；未知规则不判定）", f"{st['odd_ratio']:.2%}，卡方 p={_fmt(st['odd_p'])}"],
                ["窗口同质性卡方 p", _fmt(st["window_p"])],
                ["前后半段最大占比差",
                 f"{st['half_max_dev']:.2%}（号码 {st['half_dev_number']}）"
                 if np.isfinite(st["half_max_dev"]) else "—"],
                ["每期奇数个数游程 p", _fmt(st["run_p"])],
            ]))
            lines.append("")
            counts = st["counts"]
            if len(counts):
                hot = np.argsort(-counts, kind="stable")[:5]
                cold = np.argsort(counts, kind="stable")[:5]
                lines.append("- 最热 5 个：" + "、".join(f"{i + 1}（{int(counts[i])} 次）" for i in hot))
                lines.append("- 最冷 5 个：" + "、".join(f"{i + 1}（{int(counts[i])} 次）" for i in cold))
                if st["zones"]:
                    lines.append("- 区间分布：" + "；".join(
                        f"{lo}–{hi} 实测 {o:.1f} / 期望 {e:.1f}"
                        for lo, hi, o, e in st["zones"]))
                lines.append("")
        lines += ["> 彩票号码按独立随机抽取理解：频率、卡方与游程只描述样本内偏离，"
                  "**不能用于预测下一期**；完整检验见第 7 节，结论见第 9 节。"]
        return [("## 5b. 号码频率、分布与稳定性", lines)]

    # ---------------- 结论 ----------------
    def conclusions(self, ctx: ScenarioContext) -> tuple[list[Conclusion], list[Evidence]]:
        conclusions: list[Conclusion] = []
        evidences: list[Evidence] = []
        nid = [0]
        p = ctx.plan.parameters or {}

        def add(category, text, metric_ids, artifact_ids, code_ref, caveat="",
                data_refs=(), support="supported", support_reason=""):
            nid[0] += 1
            eid = f"ev_lot_{nid[0]:03d}"
            evidences.append(Evidence(evidence_id=eid, claim=text, metric_ids=list(metric_ids),
                                      artifact_ids=list(artifact_ids), code_ref=code_ref,
                                      caveat=caveat, data_refs=list(data_refs)))
            conclusions.append(Conclusion(conclusion_id=f"con_{nid[0]:03d}", category=category,
                                          text=text, evidence_ids=[eid], limitations=caveat,
                                          support=support, support_reason=support_reason))

        def m(mid):
            return ctx.metric(mid)

        def test_ref(test_id: str, field: str = "p_value") -> list[str]:
            for i, t in enumerate(ctx.tests):
                if t.test_id == test_id:
                    return [f"data.tests[{i}].{field}"]
            return []

        def test_adj_p(test_id: str, raw):
            """取同族 Holm 校正后的 p（没有该检验时退回原始 p）。"""
            for t in ctx.tests:
                if t.test_id == test_id:
                    return t.p_adjusted if getattr(t, "p_adjusted", None) is not None else t.p_value
            return raw

        analysis = analyze_lottery(ctx.clean.frame, p)
        alpha = float(p.get("alpha", 0.05) or 0.05)

        # 1) 数据质量
        issues = list(ctx.quality.issues)
        if issues:
            for i, iss in enumerate(issues[:5]):
                where = []
                if iss.column:
                    where.append(f"列 {iss.column}")
                if iss.group:
                    where.append(f"分组 {iss.group}")
                prefix = ("，".join(where) + " ") if where else ""
                add("数据口径", f"{iss.code}：{prefix}{iss.detail}（数量 {iss.count}）。",
                    [], ["art_clean_csv"], "src/mtsa/quality.py::check_quality",
                    "质量检查只报告，不修改原始输入",
                    data_refs=[f"data.quality.issues[{i}]"])
            if len(issues) > 5:
                add("数据口径", f"另有 {len(issues) - 5} 条质量问题见报告第 2 节。",
                    [], ["art_clean_csv"], "src/mtsa/quality.py::check_quality",
                    data_refs=["data.quality.issues"])
        else:
            add("数据口径",
                f"未发现数据质量问题（已检查 {len(ctx.quality.missing_ratio or {})} 个数值列的缺失、"
                "重复/乱序时间戳与采样缺口）。",
                [], [], "src/mtsa/quality.py::check_quality",
                "合法号码池由 number_max 声明；缺少规则时不做均匀性、奇偶和区间理论判定")

        if not analysis["regions"]:
            add("总体", "未识别到可用的号码列（需形如 number 的数值列与 position/region 分组），"
                        "无法进行频率与随机性检验。", [], [],
                "src/mtsa/scenarios/lottery.py::analyze_lottery", "需补数据后重跑")
            return conclusions, evidences

        # 2) 号码频率
        for region, st in analysis["regions"].items():
            k = st["k"]
            if not st["range_known"]:
                add("号码频率", f"{region} 未提供合法号码范围；仅展示观测频数，不作均匀性判定。",
                    [], ["art_fig_lot_freq"], "src/mtsa/scenarios/lottery.py::analyze_lottery",
                    "请在 CSV 中提供每区域一致的 number_max（合法号码池为 1..number_max）。",
                    support="abstain", support_reason="缺少合法号码池")
                continue
            p_adj = test_adj_p(f"lot_freq:{region}", st["chi2_p"])
            sig = np.isfinite(p_adj) and p_adj < alpha
            add("号码频率",
                f"{region} 号码 1–{k}（{st['n_draws']} 期、共 {st['n_balls']} 个号码）："
                f"卡方统计量 {st['chi2']:.2f}（df={st['chi2_dof']}），原始 p={st['chi2_p']:.4g}，"
                f"Holm 校正后 p={p_adj:.4g}，{'拒绝' if sig else '不能拒绝'}均匀分布原假设；"
                f"最热号码 {st['hottest']}（{int(st['hottest_count'])} 次），最冷号码 {st['coldest']}"
                f"（{int(st['coldest_count'])} 次），最大相对偏差 {st['max_dev']:.1%}"
                f"（号码 {st['max_dev_number']}）。",
                [r.metric_id for r in (m(f"lot.freq.chi2:{region}"), m(f"lot.freq.chi2_p:{region}"),
                                       m(f"lot.freq.hottest:{region}"), m(f"lot.freq.coldest:{region}"),
                                       m(f"lot.freq.max_abs_dev:{region}")) if r],
                ["art_fig_lot_freq"], "src/mtsa/scenarios/lottery.py::analyze_lottery",
                "卡方检验只针对本次样本内的频率偏离；未拒绝不等于证明公平，拒绝也不等于可预测或作弊；"
                "号码范围来自声明的合法号码池；判定用 Holm 校正后的 p（同族=各区域频率检验）",
                data_refs=test_ref(f"lot_freq:{region}"),
                support="supported" if np.isfinite(st["chi2_p"]) else "abstain",
                support_reason="" if np.isfinite(st["chi2_p"]) else "频率卡方无法计算")

        # 3) 位置分布
        for region, st in analysis["regions"].items():
            pos_items = list(st["per_position"].items())
            if not pos_items:
                continue
            means = [ps["mean"] for _, ps in pos_items]
            ents = [ps["entropy"] for _, ps in pos_items if np.isfinite(ps["entropy"])]
            exp_mean = (st["k"] + 1) / 2.0
            mids = [m(f"lot.position.mean:{c}") for c, _ in pos_items[:6]]
            mids += [m(f"lot.position.entropy:{c}") for c, _ in pos_items[:4]]
            add("位置分布",
                f"{region} 各位置号码均值在 {min(means):.2f}–{max(means):.2f} 之间"
                f"（按当前展示范围计算的中点 {exp_mean:.2f}，未知规则时不代表理论均值），平均归一化熵 "
                f"{np.mean(ents):.3f}（1 为完全均匀）；各位置明细见指标表与位置热力图。",
                [r.metric_id for r in mids if r], ["art_fig_lot_heatmap"],
                "src/mtsa/scenarios/lottery.py::analyze_lottery",
                "位置均值与熵是描述性统计；不同位置可能对应不同号码池规则，需按规则解读",
                )

        # 4) 奇偶与区间
        for region, st in analysis["regions"].items():
            if not st["range_known"]:
                add("奇偶与区间", f"{region} 未提供合法号码池，无法确定理论比例。",
                    [], ["art_fig_lot_zone"], "src/mtsa/scenarios/lottery.py::analyze_lottery",
                    "缺少规则时不把奇偶默认当作各半。", support="abstain", support_reason="缺少号码池")
                continue
            p_odd = test_adj_p(f"lot_odd_even:{region}", st["odd_p"])
            p_zone = test_adj_p(f"lot_zone:{region}", st["zone_p"])
            sig_odd = np.isfinite(p_odd) and p_odd < alpha
            sig_zone = np.isfinite(p_zone) and p_zone < alpha
            add("奇偶与区间",
                f"{region} 奇数占比 {st['odd_ratio']:.2%}（理论 {st['odd_expected_ratio']:.2%}），奇偶卡方原始 p={st['odd_p']:.4g}、"
                f"校正后 p={p_odd:.4g}（{'拒绝' if sig_odd else '不能拒绝'}奇偶均衡）；"
                f"{len(st['zones'])} 个号码区间占比最大绝对偏差 "
                f"{max((abs(o - e) / e for _, _, o, e in st['zones']), default=float('nan')):.2%}，"
                f"区间卡方原始 p={st['zone_p']:.4g}、校正后 p={p_zone:.4g}"
                f"（{'拒绝' if sig_zone else '不能拒绝'}各区间占比符合号码池比例）。",
                [r.metric_id for r in (m(f"lot.oddeven.odd_ratio:{region}"),
                                       m(f"lot.oddeven.chi2_p:{region}"),
                                       m(f"lot.zone.chi2_p:{region}"),
                                       m(f"lot.zone.max_abs_dev:{region}")) if r],
                ["art_fig_lot_zone"], "src/mtsa/scenarios/lottery.py::analyze_lottery",
                "奇偶与区间划分是人为口径；区间边界按 1..k 均分；判定用 Holm 校正后的 p"
                "（同族=各区域的奇偶/区间检验）",
                data_refs=(test_ref(f"lot_odd_even:{region}")
                           + test_ref(f"lot_zone:{region}")))

        # 5) 随机性（游程）
        runs_rows = [(i, t) for i, t in enumerate(ctx.tests)
                     if str(t.test_id).startswith("runs:") or str(t.test_id).startswith("lot_run:")]
        if runs_rows:
            rej = [t for _, t in runs_rows
                   if (t.significant if t.significant is not None else t.reject_null)]
            small_p = [t for _, t in runs_rows if t.p_value is not None and np.isfinite(t.p_value)]
            pmin = min((t.p_value for t in small_p), default=float("nan"))
            add("随机性检验",
                f"游程检验共 {len(runs_rows)} 行（各位置号码序列 + 每期奇数个数序列），"
                f"其中 {len(rej)} 行在 Holm 校正后拒绝随机性原假设"
                + (f"（最小 p={pmin:.4g}）" if np.isfinite(pmin) else "")
                + "；拒绝项表示该序列存在聚集或交替迹象，不等于可预测。",
                [], ["art_fig_lot_rolling"], "src/mtsa/stats_tests.py::runs_test",
                "游程检验只捕捉中位数上下的交替/聚集结构；样本量有限时检验功效有限",
                data_refs=[f"data.tests[{i}].p_value" for i, _ in runs_rows[:6]])

        # 6) 自相关
        lb_rows = [(i, t) for i, t in enumerate(ctx.tests) if str(t.test_id).startswith("lot_ljungbox:")]
        if lb_rows:
            rej = [t for _, t in lb_rows
                   if (t.significant if t.significant is not None else t.reject_null)]
            ps = [t.p_value for _, t in lb_rows if t.p_value is not None and np.isfinite(t.p_value)]
            add("自相关",
                f"各位置号码序列的 Ljung-Box 自相关检验共 {len(lb_rows)} 行，"
                f"{len(rej)} 行拒绝无自相关原假设"
                + (f"（p 中位数 {float(np.median(ps)):.4g}）" if ps else "")
                + "；未拒绝表示未发现显著线性自相关，不代表序列一定独立。",
                [], ["art_fig_lot_rolling"], "src/mtsa/stats_tests.py::ljungbox_fft",
                "Ljung-Box 只检验线性自相关；对非线性依赖或跨期规则无效",
                data_refs=[f"data.tests[{i}].p_value" for i, _ in lb_rows[:6]])

        # 7) 时间窗口稳定性
        for region, st in analysis["regions"].items():
            if not np.isfinite(st["window_p"]):
                continue
            p_adj = test_adj_p(f"lot_window:{region}", st["window_p"])
            sig = p_adj < alpha
            add("时间窗口稳定性",
                f"{region} 按时间等分 {N_WINDOWS} 个窗口做同质性卡方检验：统计量 "
                f"{st['window_chi2']:.2f}，原始 p={st['window_p']:.4g}，Holm 校正后 p={p_adj:.4g}"
                f"（{'拒绝' if sig else '不能拒绝'}「各窗口号码分布相同」）；"
                f"前后半段最大频率占比差 {st['half_max_dev']:.2%}（号码 {st['half_dev_number']}）。"
                + (f"注意：{st['window_note']}。" if st.get("window_note") else ""),
                [r.metric_id for r in (m(f"lot.window.chi2_p:{region}"),
                                       m(f"lot.window.max_half_dev:{region}")) if r],
                ["art_fig_lot_rolling"], "src/mtsa/scenarios/lottery.py::analyze_lottery",
                "窗口切分为等分时间块；判定用 Holm 校正后的 p（同族=各区域的窗口检验），"
                "偶然显著不应解读为规律",
                data_refs=test_ref(f"lot_window:{region}"))

        # 8) 数据口径：零检出的检验不能写成「没有问题」
        if not any(c.category == "随机性检验" for c in conclusions):
            add("随机性检验", "统计检验表为空或样本不足，未能执行游程/自相关检验；不能解读为「序列随机」。",
                [], ["art_fig_lot_rolling"], "src/mtsa/scenarios/lottery.py::conclusions",
                "未执行 ≠ 随机", support="abstain", support_reason="无可用检验结果")

        add("免责声明",
            "彩票各期开奖结果在规则下视为独立随机事件；本报告只判断样本内是否存在频率、分布或"
            "随机性方面的统计偏离，不预测中奖号码，也不构成任何购彩建议——历史频率不能提高"
            "下一期中奖概率。",
            [], [], "src/mtsa/scenarios/lottery.py::conclusions", "")
        return conclusions, evidences


register(LotteryAdapter())
