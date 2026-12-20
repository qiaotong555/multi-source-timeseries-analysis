# -*- coding: utf-8 -*-
"""行业分组与样本内同行中位数（#75，步骤 3′）。

口径（写死，不随数据改）
------------------------
- **行业 = EDGAR submissions 的四位 SIC 码**。映射文件由
  `scripts/import_edgar_financials.py` 产出（`fixtures/financial_edgar_v1_meta.json`），
  也可手写同 schema 的文件：`{"schema": 1, "companies": [{"symbol", "sic", "sic_description"}]}`。
- **两处门槛都要满足才给中位数**：组内公司数 ≥ 20，**且**该比率的有效值 ≥ 20。
  不满足就拒绝，并把原因写进 `reason` / `ratio_notes`——「样本不够所以不算」本身是结论。
- 中位数是**样本内同行中位数**：样本是预选的大公司子集，不是全行业分位；每家公司取各自
  最新 TTM，财季末不同（不是同一时点截面）。报告与结论必须带这条 caveat。
- `summarize` 是纯函数：只读 `scenario_metrics` 里已经算好的公司比率行，不重算公司比率，
  也不读原始数据；中位数用 `statistics.median`（偶数个取中间两数均值）。
"""
from __future__ import annotations

import json
import os
import statistics

MIN_GROUP_SIZE = 20
SCHEMA = 1

# 有明确优劣方向的 10 类比率（与 `financial.RATIO_DIRECTION` 同集合；这里固定展示顺序）。
MEDIAN_RATIOS: tuple[str, ...] = (
    "gross_margin", "operating_margin", "net_margin", "roe", "roa",
    "asset_turnover", "current_ratio", "debt_to_assets",
    "ocf_to_net_income", "accrual_ratio",
)

NOTE = ("样本内同行中位数：预选大公司子集，不是全行业分位；各公司取各自最新 TTM，"
        "财季末不同；组内公司数 ≥20 且该比率有效值 ≥20 才计算")

# 负权益公司在中位数里的处理（#76 阶段 ③）。
# `summarize` 是纯函数，只读 scenario_metrics 的公司比率行，**读不到原始面板**，
# 因此这里只能标记「权益乘数 ≤ 0」的公司——恒等式缺口不在本层判断（见 datacheck）。
NEGATIVE_EQUITY_NOTE = ("组内 {n} 家权益乘数 ≤ 0（{syms}）：净资产为负或接近零，"
                        "ROE / 资产负债率 / 权益乘数的中位数含这类公司，"
                        "「净资产为负时杠杆效应无经济含义」，引用时需自行剔除")


class IndustryMapError(ValueError):
    """行业映射文件不合法（缺文件、坏 JSON、schema 不符、symbol 重复、SIC 非四位码）。"""


def load_industry_map(path: str) -> dict:
    """读取并校验行业映射。失败抛 `IndustryMapError`（不静默兜底）。"""
    if not path or not os.path.isfile(path):
        raise IndustryMapError(f"行业映射文件不存在：{path}")
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise IndustryMapError(f"行业映射文件无法读取或不是合法 JSON：{path}（{exc}）") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        got = doc.get("schema") if isinstance(doc, dict) else type(doc).__name__
        raise IndustryMapError(f"行业映射 schema 不支持：{got!r}（期望 {SCHEMA}）")
    comps = doc.get("companies")
    if not isinstance(comps, list) or not comps:
        raise IndustryMapError("行业映射缺少非空的 companies 列表")
    companies: dict[str, dict] = {}
    for i, item in enumerate(comps):
        if not isinstance(item, dict):
            raise IndustryMapError(f"行业映射 companies[{i}] 不是对象")
        sym = str(item.get("symbol") or "").strip().upper()
        sic = str(item.get("sic") or "").strip()
        if not sym:
            raise IndustryMapError(f"行业映射 companies[{i}] 缺 symbol")
        if not (sic.isdigit() and len(sic) == 4):
            raise IndustryMapError(f"行业映射 {sym} 的 SIC 不是四位数字：{sic!r}")
        if sym in companies:
            raise IndustryMapError(f"行业映射 symbol 重复：{sym}")
        companies[sym] = {"sic": sic,
                          "sic_description": str(item.get("sic_description") or "").strip()}
    return {"source": os.path.basename(path), "companies": companies}


def _fields(row) -> tuple[str, str, float | None, str | None, str | None]:
    """兼容 MetricRow 与 dict：取 (metric_id, group, value, name, window)。"""
    if isinstance(row, dict):
        return (str(row.get("metric_id") or ""), str(row.get("group") or ""),
                row.get("value"), row.get("name"), row.get("window"))
    return (str(getattr(row, "metric_id", "") or ""), str(getattr(row, "group", "") or ""),
            getattr(row, "value", None), getattr(row, "name", None),
            getattr(row, "window", None))


def summarize(rows, industry_map: dict, min_size: int = MIN_GROUP_SIZE) -> dict:
    """按 SIC 分组，计算样本内同行中位数。

    rows：`scenario_metrics` 的行（含 `fin.<ratio>@<SYM>` 公司比率行）。
    返回可直接落盘的块；`groups` 按 SIC 升序，每组含：
    `sic / sic_description / tickers / n_companies / eligible / reason / medians / ratio_notes`。
    """
    if not isinstance(industry_map, dict) or "companies" not in industry_map:
        raise IndustryMapError("industry_map 结构不合法：缺 companies")
    comp: dict[str, dict] = industry_map["companies"]
    rows = list(rows)
    names: dict[str, str] = {}
    windows: dict[str, str] = {}
    values: dict[str, float] = {}
    symbols_present: set[str] = set()
    for r in rows:
        mid, grp, val, name, window = _fields(r)
        if not grp or not mid.startswith("fin.") or "@" not in mid:
            continue
        base = mid.split("@", 1)[0]
        if base.startswith("fin.industry_median."):
            continue
        symbols_present.add(grp)
        if val is not None:
            values[mid] = float(val)
        if name:
            names.setdefault(base, name)
        if window:
            windows.setdefault(base, window)

    data_symbols = sorted(symbols_present)
    mapped = [s for s in data_symbols if s in comp]
    unmapped = [s for s in data_symbols if s not in comp]
    missing_in_data = sorted(s for s in comp if s not in symbols_present)

    by_sic: dict[str, list[str]] = {}
    for s in mapped:
        by_sic.setdefault(comp[s]["sic"], []).append(s)

    groups: list[dict] = []
    for sic in sorted(by_sic):
        members = sorted(by_sic[sic])
        desc = next((comp[s]["sic_description"] for s in members if comp[s]["sic_description"]), "")
        n = len(members)
        group = {"sic": sic, "sic_description": desc, "tickers": members,
                 "n_companies": n, "eligible": n >= min_size,
                 "reason": None, "medians": {}, "ratio_notes": {},
                 "data_caveats": []}
        # 负权益样本构成（#76 ③）：即使组不达标也要写——「样本里混着负权益公司」是事实，
        # 不是「够不够格算中位数」的问题。
        neg = sorted(s for s in members
                     if f"fin.equity_multiplier@{s}" in values
                     and values[f"fin.equity_multiplier@{s}"] <= 0)
        if neg:
            group["data_caveats"].append(NEGATIVE_EQUITY_NOTE.format(n=len(neg), syms="、".join(neg)))
            group["negative_equity_tickers"] = neg
        if n < min_size:
            group["reason"] = f"n={n} < {min_size}（组内公司数不足，不计算同行中位数）"
            groups.append(group)
            continue
        for key in MEDIAN_RATIOS:
            base = f"fin.{key}"
            vals = [values[f"{base}@{s}"] for s in members if f"{base}@{s}" in values]
            if len(vals) < min_size:
                miss = n - len(vals)
                group["ratio_notes"][key] = f"有效值 {len(vals)} 家 < {min_size}，{miss} 家无值"
                continue
            group["medians"][key] = {
                "n": len(vals),
                "value": float(statistics.median(vals)),
                "metric_id": f"fin.industry_median.{key}@{sic}",
                "name": names.get(base, key),
                "window": windows.get(base, "TTM"),
            }
        groups.append(group)

    return {
        "source": industry_map.get("source"),
        "min_group_size": min_size,
        "groups": groups,
        "ratio_names": {k: names.get(f"fin.{k}", k) for k in MEDIAN_RATIOS},
        "unmapped_symbols": unmapped,
        "missing_in_data": missing_in_data,
        "tickers": len(data_symbols),
        "note": NOTE,
    }


def medians_of(block: dict) -> list[dict]:
    """把 `summarize` 的结果摊平成中位数条目列表（带 sic，便于构造指标行/表格）。"""
    out = []
    for g in block.get("groups") or []:
        for key in MEDIAN_RATIOS:
            if key in (g.get("medians") or {}):
                out.append({"sic": g["sic"], "sic_description": g.get("sic_description") or "",
                            "ratio": key, **g["medians"][key]})
    return out
