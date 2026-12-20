# -*- coding: utf-8 -*-
"""行业分组评估（#75，步骤 3′）：EDGAR 面板上的分组、门槛、中位数复算与外部金标准对照。

为什么单独做一份评估
--------------------
`rule_eval` 测的是「规则是否命中」，`financial_golden_eval` 测的是「3 家 AV 公司的 6 个比率
算得对不对」。行业分组引入了一个新的结论类型——「样本内同行中位数」——它需要自己的证据：

- G1 数据契约：EDGAR 面板 47 家（30–50）、3 个 SIC 组（23/21/3）、每家 ≥40 个连续季度、列与 AV 一致；
- G2 分组与门槛：3674 组 10/10 有中位数；7372 组 9/10（毛利率有效 15<20 被拒）；
  3571 组 0/10（3 家 <20 被拒）；未达标组没有任何 `fin.industry_median.*` 行；
- G3 独立复算：用 pandas groupby.median 在落盘的公司比率行上重算中位数，与落盘行差 ≤1e-12；
  n 等于组内非空值数；不满足「有效值 ≥20」的格子不产出；
- G4 门槛探针（真实数据）：把 3674 组截到 19 家 → 必须拒绝；截到 20 家 → 必须给出中位数
  （证明门槛在 20，不是事后按结果写死的）；
- G5 外部金标准：EDGAR 面板里 AAPL、MSFT 的最新 4 季 × 6 比率（12 格）与
  `fixtures/financial_golden_v1.json`（S&P Global，独立来源）的期望值差 ≤±0.5pp——
  EDGAR 标签映射与 YTD 差分口径由此有了外部锚点；
- G6 报告与结论：报告第 5 节有「行业对比（同行中位数）」表，数字与指标行同源；
  拒绝原因写进报告与结论；caveat 写明「样本内同行中位数、不是全行业分位」；复现脚本带 `--industry-map`。

运行：
    PYTHONPATH=src python -m evals.industry_eval
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for _p in (SRC, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mtsa import industry as industry_mod  # noqa: E402
from mtsa.engine import run_analysis  # noqa: E402
from mtsa.models import AnalysisRequest  # noqa: E402
from evals.financial_golden_eval import compute_ratios, load_golden  # noqa: E402
from mtsa.evidence import write_sidecar  # noqa: E402

FIX = os.path.join(ROOT, "fixtures")
EDGAR_CSV = os.path.join(FIX, "financial_edgar_v1.csv")
EDGAR_META = os.path.join(FIX, "financial_edgar_v1_meta.json")
AV_CSV = os.path.join(FIX, "financial_av_v1.csv")
OUT_JSON = os.path.join(ROOT, "evals", "industry_results.json")
OUT_MD = os.path.join(ROOT, "evals", "industry_report.md")
ART = os.path.join(ROOT, "artifacts", "industry_eval")
QUESTION = "分析盈利能力、成长性与现金流质量，并检查财务红旗"
MIN_GROUP = 20
GOLDEN_SYMBOLS = ("AAPL", "MSFT")     # 金标准 3 家（AAPL/KO/MSFT）里落在 EDGAR 面板的 2 家
GOLDEN_FIELDS = ("revenue", "gross_profit", "net_income", "operating_cash_flow",
                 "total_assets", "total_liabilities", "total_equity",
                 "current_assets", "current_liabilities")


def _load():
    meta = json.load(open(EDGAR_META, encoding="utf-8"))
    frame = pd.read_csv(EDGAR_CSV)
    return meta, frame


def check_g1(meta: dict, frame: pd.DataFrame) -> dict:
    av_cols = list(pd.read_csv(AV_CSV, nrows=1).columns)
    cols_ok = list(frame.columns) == av_cols
    sizes = {g["sic"]: g["n"] for g in meta["industry_groups"]}
    n = meta["n_companies"]
    min_q = min(c["n_quarters"] for c in meta["companies"])
    contiguous = True
    bad = []
    for c in meta["companies"]:
        sub = frame[frame.symbol == c["symbol"]].sort_values("period")
        gaps = pd.to_datetime(sub["period"]).diff().dt.days.dropna()
        if len(sub) != c["n_quarters"] or not gaps.between(75, 110).all():
            contiguous = False
            bad.append(c["symbol"])
    problems = []
    if not (30 <= n <= 50):
        problems.append(f"公司数 {n} 不在 30–50")
    if sizes != {"3674": 23, "7372": 21, "3571": 3}:
        problems.append(f"行业规模不符：{sizes}")
    if min_q < 40 or not contiguous:
        problems.append(f"最短季度数 {min_q} < 40 或不连续：{bad}")
    if not cols_ok:
        problems.append("列与 financial_av_v1.csv 不一致")
    if meta["n_rows"] != len(frame):
        problems.append("meta.n_rows 与 CSV 行数不一致")
    return {"id": "G1", "name": "数据契约（47 家 / 3 个 SIC / ≥40 连续季）",
            "passed": not problems, "problems": problems,
            "detail": {"n_companies": n, "n_rows": len(frame), "industry_sizes": sizes,
                       "min_quarters": min_q, "columns_match_av": cols_ok,
                       "n_excluded": meta["n_excluded"]}}


def run_pipeline() -> tuple[dict, dict]:
    """跑一次 rule 计划流水线（带行业映射），返回 (结果摘要, 产物路径)。"""
    outdir = os.path.join(ART, "edgar")
    res = run_analysis(AnalysisRequest(
        request_id="industry_eval_edgar", input_path=EDGAR_CSV, scene_id="financial",
        question=QUESTION, output_dir=outdir, mode="pipeline", planner="rule",
        industry_map_path=EDGAR_META), verbose=False)
    if res.status != "succeeded":
        raise RuntimeError(f"EDGAR 流水线失败：{res.status} {res.error}")
    art = {a.artifact_id: a.path for a in res.artifacts}
    run = {
        "rows": res.data.get("scenario_metrics") or [],
        "industry": res.data.get("industry") or {},
        "conclusions": [c.model_dump(mode="json") for c in res.conclusions],
        "datasets": res.datasets,
        "warnings": res.warnings,
        "artifacts": art,
    }
    return run, outdir


def check_g2(meta: dict, run: dict) -> dict:
    block = run["industry"]
    groups = {g["sic"]: g for g in block.get("groups") or []}
    problems = []
    expect = {"3571": (3, False, 0), "3674": (23, True, 10), "7372": (21, True, 9)}
    for sic, (n, eligible, n_med) in expect.items():
        g = groups.get(sic)
        if not g:
            problems.append(f"缺 SIC {sic} 组")
            continue
        if g["n_companies"] != n or g["eligible"] is not eligible:
            problems.append(f"SIC {sic}: n={g['n_companies']} eligible={g['eligible']}（期望 {n}/{eligible}）")
        if len(g["medians"]) != n_med:
            problems.append(f"SIC {sic}: 中位数 {len(g['medians'])} 个（期望 {n_med}）")
    note = (groups.get("7372") or {}).get("ratio_notes", {}).get("gross_margin", "")
    if "15" not in note or "20" not in note:
        problems.append(f"7372 毛利率拒绝原因缺失或不含「15/20」：{note!r}")
    if "n=3 < 20" not in (groups.get("3571") or {}).get("reason", ""):
        problems.append("3571 的拒绝原因未写明 n=3 < 20")

    med_rows = [r for r in run["rows"] if str(r["metric_id"]).startswith("fin.industry_median.")]
    if len(med_rows) != 19:
        problems.append(f"行业中位数指标行 {len(med_rows)} 条（期望 19）")
    for r in med_rows:
        sic = str(r["metric_id"]).rsplit("@", 1)[-1]
        if r.get("method") != "industry_median" or r.get("group") is not None or r.get("value") is None:
            problems.append(f"指标行字段不符：{r['metric_id']}")
        if sic not in ("3674", "7372"):
            problems.append(f"未达标组出现了中位数行：{r['metric_id']}")
    if any(r["metric_id"].startswith("fin.industry_median.") and r["metric_id"].endswith("@3571")
           for r in run["rows"]):
        problems.append("3571（3 家）不应有中位数行")
    if block.get("unmapped_symbols"):
        problems.append(f"存在未映射公司：{block['unmapped_symbols']}")
    if block.get("min_group_size") != MIN_GROUP:
        problems.append(f"min_group_size={block.get('min_group_size')}（期望 {MIN_GROUP}）")
    return {"id": "G2", "name": "行业分组与门槛（3674: 10/10；7372: 9/10；3571: 0/10）",
            "passed": not problems, "problems": problems,
            "detail": {sic: {"n_companies": g["n_companies"], "eligible": g["eligible"],
                             "reason": g["reason"], "n_medians": len(g["medians"]),
                             "ratio_notes": g.get("ratio_notes") or {}}
                       for sic, g in groups.items()}}


def check_g3(run: dict) -> dict:
    """用 pandas groupby.median 在落盘公司比率行上独立复算。"""
    rows = run["rows"]
    block = run["industry"]
    problems = []
    cells = []
    frame = pd.DataFrame([{"metric_id": r["metric_id"], "group": r.get("group"), "value": r.get("value")}
                          for r in rows if r.get("value") is not None
                          and str(r["metric_id"]).startswith("fin.")
                          and not str(r["metric_id"]).startswith("fin.industry_median.")])
    frame["ratio"] = frame.metric_id.str.split("@").str[0].str.replace("fin.", "", regex=False)
    frame["symbol"] = frame.metric_id.str.rsplit("@", n=1).str[-1]
    med_rows = {r["metric_id"]: r for r in rows
                if str(r["metric_id"]).startswith("fin.industry_median.") and r.get("value") is not None}
    expected_ids = set()
    for g in block.get("groups") or []:
        members = set(g.get("tickers") or [])
        for key in industry_mod.MEDIAN_RATIOS:
            base = f"fin.{key}"
            vals = frame[(frame.ratio == key) & (frame.symbol.isin(members))].value.astype(float).tolist()
            n_valid = len(vals)
            mid = f"fin.industry_median.{key}@{g['sic']}"
            if g["eligible"] and n_valid >= MIN_GROUP:
                expected_ids.add(mid)
                want = float(statistics.median(vals))
                row = med_rows.get(mid)
                gm = (g.get("medians") or {}).get(key)
                if row is None or gm is None:
                    problems.append(f"{mid} 应有中位数行但缺失")
                    continue
                diff_row = abs(float(row["value"]) - want)
                diff_block = abs(float(gm["value"]) - want)
                if diff_row > 1e-12 or diff_block > 1e-12:
                    problems.append(f"{mid} 复算差：行 {diff_row:.3e} / 块 {diff_block:.3e}")
                if gm.get("n") != n_valid:
                    problems.append(f"{mid} n={gm.get('n')} 与有效值数 {n_valid} 不符")
                cells.append({"metric_id": mid, "n": n_valid, "median": want,
                              "diff_row": diff_row, "diff_block": diff_block})
            else:
                if mid in med_rows:
                    problems.append(f"{mid} 不应产出（eligible={g['eligible']} n_valid={n_valid}）")
    extra_ids = sorted(set(med_rows) - expected_ids)
    if extra_ids:
        problems.append(f"多出的中位数行：{extra_ids}")
    # 与 data.industry 的一致性
    for g in block.get("groups") or []:
        for key, gm in (g.get("medians") or {}).items():
            row = med_rows.get(gm["metric_id"])
            if row is None or abs(float(row["value"]) - float(gm["value"])) > 1e-12:
                problems.append(f"data.industry 与指标行不一致：{gm['metric_id']}")
    max_diff = max([c["diff_row"] for c in cells] + [c["diff_block"] for c in cells] + [0.0])
    return {"id": "G3", "name": "中位数可由 pandas groupby.median 独立复算（≤1e-12）",
            "passed": not problems, "problems": problems,
            "detail": {"cells": len(cells), "expected_rows": len(expected_ids),
                       "actual_rows": len(med_rows), "max_diff": max_diff}}


def check_g4(run: dict) -> dict:
    """门槛探针：在真实 EDGAR 行上把 3674 组截到 19 / 20 家，看门槛是否正好在 20。"""
    rows = run["rows"]
    meta = json.load(open(EDGAR_META, encoding="utf-8"))
    mp = industry_mod.load_industry_map(EDGAR_META)
    semis = sorted(c["symbol"] for c in meta["companies"] if c["sic"] == "3674")
    problems = []
    detail = {}
    for k in (19, 20):
        keep = set(semis[:k])
        sub_rows = [r for r in rows
                    if str(r["metric_id"]).startswith("fin.industry_median.")
                    or (r.get("group") in keep)]
        block = industry_mod.summarize(sub_rows, mp)
        g = next(x for x in block["groups"] if x["sic"] == "3674")
        detail[f"n={k}"] = {"eligible": g["eligible"], "medians": len(g["medians"]),
                            "reason": g["reason"]}
        if k == 19:
            if g["eligible"] or g["medians"] or "n=19 < 20" not in (g["reason"] or ""):
                problems.append(f"19 家组应被拒绝：{detail['n=19']}")
        else:
            if not g["eligible"] or len(g["medians"]) != 10:
                problems.append(f"20 家组应给出 10 个中位数：{detail['n=20']}")
            # 20 家的中位数应等于这 20 家净利率的手算中位数
            vals = sorted(float(r["value"]) for r in rows
                          if r["metric_id"].startswith("fin.net_margin@")
                          and r["metric_id"].split("@")[1] in keep and r.get("value") is not None)
            want = float(statistics.median(vals))
            got = g["medians"]["net_margin"]["value"]
            if abs(got - want) > 1e-12:
                problems.append(f"20 家净利率中位数 {got} != 手算 {want}")
    return {"id": "G4", "name": "门槛探针（真实数据截到 19 / 20 家）",
            "passed": not problems, "problems": problems, "detail": detail}


def check_g5(frame: pd.DataFrame) -> dict:
    """EDGAR 面板的 AAPL / MSFT 最新 4 季 × 6 比率 与 S&P Global 金标准对照（±0.5pp）。"""
    gold = load_golden()
    tol = float(gold["tolerance_pp"])
    problems = []
    cells = []
    for sym in GOLDEN_SYMBOLS:
        sub = frame[frame.symbol == sym].sort_values("period").tail(4)
        if len(sub) != 4:
            problems.append(f"{sym} 不足 4 季")
            continue
        qs = [{"period": r["period"], **{k: float(r[k]) for k in GOLDEN_FIELDS}} for _, r in sub.iterrows()]
        calc = compute_ratios(qs)
        for mkey in gold["metrics"]:
            mid = gold["metrics"][mkey]["metric_id"].format(symbol=sym)
            g = float(gold["expected"][mid])
            a = float(calc[mkey])
            diff_pp = (a - g) * 100.0
            ok = abs(diff_pp) <= tol
            cells.append({"symbol": sym, "metric": mkey, "metric_id": mid,
                          "period_last": str(sub["period"].iloc[-1]),
                          "golden": g, "edgar": a, "diff_pp": diff_pp, "passed": ok})
            if not ok:
                problems.append(f"{mid}: EDGAR {a:.6f} vs 金标准 {g:.6f}（{diff_pp:+.3f}pp > ±{tol}）")
    max_abs = max([abs(c["diff_pp"]) for c in cells] + [0.0])
    return {"id": "G5", "name": "EDGAR 面板的 AAPL/MSFT 与金标准 12 格一致（±0.5pp）",
            "passed": not problems, "problems": problems,
            "detail": {"cells": len(cells), "max_abs_diff_pp": max_abs,
                       "tolerance_pp": tol, "by_cell": cells}}


def check_g6(run: dict) -> dict:
    """报告表、结论、caveat 与复现脚本。"""
    from mtsa.report import _fmt  # 与报告表同一个格式化函数
    report = open(run["artifacts"]["art_report_md"], encoding="utf-8").read()
    script = open(run["artifacts"]["art_script"], encoding="utf-8").read()
    block = run["industry"]
    groups = {g["sic"]: g for g in block.get("groups") or []}
    problems = []
    checks = {
        "报告有行业小节": "### 行业对比（同行中位数）" in report,
        "表头含 3674（23 家）": "SIC 3674（23 家）" in report,
        "表头含 7372（21 家）": "SIC 7372（21 家）" in report,
        "3571 在拒绝段而非表头": "SIC 3571（3 家）" not in report.split("低于 20 家门槛")[0]
                                and "SIC 3571 Electronic Computers（3 家）" in report,
        "毛利拒绝原因入报告": "SIC 7372 毛利率（有效值 15 家 < 20，6 家无值）" in report,
        "caveat 非全行业分位": "不是全行业分位" in report,
        "caveat 财季末不同": "财季末不同" in report,
    }
    nm3674 = groups["3674"]["medians"]["net_margin"]
    nm7372 = groups["7372"]["medians"]["net_margin"]
    checks["表格数字与指标同源"] = (
        f"| 净利率 | {_fmt(nm3674['value'])}（n={nm3674['n']}） | {_fmt(nm7372['value'])}（n={nm7372['n']}） |"
        in report)
    ind_concl = next((c for c in run["conclusions"] if c["category"] == "行业对比"), None)
    checks["结论层有「行业对比」"] = ind_concl is not None
    if ind_concl:
        checks["结论数字与指标同源"] = f"{nm3674['value']:.1%}" in ind_concl["text"] \
            and f"{nm7372['value']:.1%}" in ind_concl["text"]
        checks["结论写明 3571 不计算"] = "SIC 3571（3 家）" in ind_concl["text"] and "不计算" in ind_concl["text"]
        checks["结论 caveat 非全行业分位"] = "不是全行业分位" in (ind_concl.get("limitations") or "")
    else:
        checks["结论数字与指标同源"] = False
        checks["结论写明 3571 不计算"] = False
        checks["结论 caveat 非全行业分位"] = False
    checks["复现脚本带 --industry-map"] = "--industry-map" in script and "financial_edgar_v1_meta.json" in script
    ds = (run["datasets"] or [{}])[0]
    checks["dataset 记录行业映射路径"] = ds.get("industry_map_path") == EDGAR_META
    checks["无未映射告警"] = not any("行业映射缺少" in w for w in run["warnings"])
    for k, v in checks.items():
        if not v:
            problems.append(f"检查未通过：{k}")
    return {"id": "G6", "name": "报告 / 结论 / caveat / 复现脚本与指标同源",
            "passed": not problems, "problems": problems,
            "detail": {"checks": checks,
                       "conclusion": (ind_concl or {}).get("text", ""),
                       "report_section_excerpt": report.split("### 行业对比（同行中位数）", 1)[-1][:1200]}}


def _render_md(doc: dict) -> str:
    lines = ["# 行业分组评估（#75，步骤 3′）", "",
             f"> 生成于 {doc['generated_at']}；数据 `fixtures/financial_edgar_v1.csv`"
             f"（{doc['dataset']['n_companies']} 家 / {doc['dataset']['n_rows']} 行，"
             f"{doc['dataset']['n_excluded']} 家排除）；映射 `fixtures/financial_edgar_v1_meta.json`；"
             f"门槛 min_group_size={doc['min_group_size']}（且该比率有效值 ≥{doc['min_group_size']}）。", ""]
    lines += ["## 1. 行业分组结果", "",
              "| SIC | 行业 | 公司数 | 达标 | 中位数个数 | 拒绝原因 / 未计算比率 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for g in doc["groups"]:
        note = g.get("reason") or "；".join(f"{k}: {v}" for k, v in (g.get("ratio_notes") or {}).items()) or "—"
        lines.append(f"| {g['sic']} | {g['sic_description']} | {g['n_companies']} | "
                     f"{'是' if g['eligible'] else '否'} | {g['n_medians']} | {note} |")
    lines += ["", "## 2. 样本内同行中位数（落盘指标行）", "",
              "| 指标 | 代码 | SIC | n | 中位数 |", "| --- | --- | --- | --- | --- |"]
    for m in doc["medians"]:
        lines.append(f"| {m['name']} | `{m['metric_id']}` | {m['sic']} | {m['n']} | {m['value']:.6f} |")
    lines += ["", "## 3. EDGAR vs 金标准（AAPL / MSFT 最新 4 季）", "",
              "| 公司 | 比率 | EDGAR | 金标准（S&P Global） | 差（pp） | 通过 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for c in doc["golden_cells"]:
        lines.append(f"| {c['symbol']} | {c['metric']} | {c['edgar']:.6f} | {c['golden']:.6f} | "
                     f"{c['diff_pp']:+.4f} | {'是' if c['passed'] else '**否**'} |")
    lines += ["", "## 4. 判定", "", "| 编号 | 检查 | 结果 | 问题 |", "| --- | --- | --- | --- |"]
    for c in doc["checks"]:
        lines.append(f"| {c['id']} | {c['name']} | {'通过' if c['passed'] else '**未通过**'} | "
                     f"{'；'.join(c['problems']) or '—'} |")
    lines += ["", f"总体：**{'通过' if doc['passed'] else '未通过'}**。", ""]
    return "\n".join(lines)


def main() -> int:
    meta, frame = _load()
    g1 = check_g1(meta, frame)
    run, outdir = run_pipeline()
    g2 = check_g2(meta, run)
    g3 = check_g3(run)
    g4 = check_g4(run)
    g5 = check_g5(frame)
    g6 = check_g6(run)
    checks = [g1, g2, g3, g4, g5, g6]
    passed = all(c["passed"] for c in checks)

    block = run["industry"]
    medians = []
    for g in block.get("groups") or []:
        for key, m in (g.get("medians") or {}).items():
            medians.append({"sic": g["sic"], "ratio": key, "metric_id": m["metric_id"],
                            "name": m["name"], "n": m["n"], "value": m["value"]})
    doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {"file": "fixtures/financial_edgar_v1.csv",
                    "n_companies": meta["n_companies"], "n_rows": meta["n_rows"],
                    "n_excluded": meta["n_excluded"], "csv_sha1": meta["csv_sha1"]},
        "industry_map": "fixtures/financial_edgar_v1_meta.json",
        "min_group_size": MIN_GROUP,
        "groups": [{"sic": g["sic"], "sic_description": g.get("sic_description"),
                    "n_companies": g["n_companies"], "eligible": g["eligible"],
                    "n_medians": len(g.get("medians") or {}), "reason": g.get("reason"),
                    "ratio_notes": g.get("ratio_notes") or {},
                    "tickers": g.get("tickers") or []} for g in block.get("groups") or []],
        "medians": medians,
        "golden_cells": g5["detail"]["by_cell"],
        "checks": checks,
        "passed": passed,
        "result_dir": os.path.relpath(outdir, ROOT).replace(os.sep, "/"),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, sort_keys=True, indent=2)
    write_sidecar(OUT_JSON)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write(_render_md(doc))
    print(_render_md(doc))
    print(f"结果：{OUT_JSON}\n报告：{OUT_MD}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
