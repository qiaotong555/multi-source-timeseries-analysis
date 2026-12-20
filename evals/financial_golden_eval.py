# -*- coding: utf-8 -*-
"""财务金标准评估（改进 #71）：用独立数据源与独立算式校验财务场景的 6 个比率。

为什么单独做一份评估：财务场景不在 22 项冻结指标里（`evals/run_evals.py::THRESHOLDS`
只覆盖天气/股票口径），`evals/rule_eval.py` 测的是「规则是否命中」而不是「比率算得对不对」。
#54 的跨财季插值把季度序列抹成月度、TTM 全算错，是人工换算才发现的——那时没有外部真值。

金标准（`fixtures/financial_golden_v1.json`）：
- 数据：S&P Global Market Intelligence（经 stockanalysis.com 公开页，2026-12-19 抓取），
  3 家（AAPL / KO / MSFT）× 最新 4 个季度的 9 个原始科目；与 Alpha Vantage 夹具逐项核对过
  （差 ≤0.5 百万美元才纳入）；
- 算式：本文件 `compute_ratios` 的纯算术，**不调用 mtsa 代码**；
- 被测：`fixtures/financial_av_v1.csv` 上跑 rule 计划流水线，取 `data.scenario_metrics`。

检查：
- G1 金标准自洽：`compute_ratios(quarters)` 与金标准文件里 `expected` 的 18 格一致；
- G2 流水线 18 格与金标准差 ≤0.5pp（容差见金标准文件 `tolerance_pp`）；
- G3 错位 TTM 探针被检出：给 AAPL 的 Q2→Q3 之间插入两行线性插值月（模拟 #54 的月度行进入
  `tail(4)`），至少有 TTM 比率被金标准判失败——证明这套金标准能抓住口径错位，不是永远 PASS。

运行：PYTHONPATH=src python -m evals.financial_golden_eval
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import pandas as pd
from mtsa.evidence import write_sidecar  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for _p in (SRC, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GOLDEN_PATH = os.path.join(ROOT, "fixtures", "financial_golden_v1.json")
INPUT = os.path.join(ROOT, "fixtures", "financial_av_v1.csv")
OUT_JSON = os.path.join(ROOT, "evals", "financial_golden_results.json")
OUT_MD = os.path.join(ROOT, "evals", "financial_golden_report.md")
ART = os.path.join(ROOT, "artifacts", "financial_golden_eval")
QUESTION = "分析盈利能力、成长性与现金质量"

RAW_FIELDS = ("revenue", "gross_profit", "net_income", "operating_cash_flow",
              "total_assets", "total_liabilities", "total_equity",
              "current_assets", "current_liabilities")
# 探针要证明「错位会被抓住」的 TTM 比率（点值比率 latest 不受插入月度行影响）。
MISALIGNED_EXPECT_FAIL = ("fin.roe@AAPL", "fin.ocf_to_net_income@AAPL")


def load_golden(path: str = GOLDEN_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != 1:
        raise ValueError("金标准文件 schema 不支持：%r" % (doc.get("schema"),))
    return doc


def compute_ratios(quarters: list[dict]) -> dict[str, float]:
    """独立纯算术：quarters 由旧到新、恰好 4 个季度（单位百万美元）。

    与 `src/mtsa/scenarios/financial.py` 的公式口径一致，但实现独立——
    本函数不 import mtsa，金标准不依赖被测代码。
    """
    if len(quarters) != 4:
        raise ValueError("金标准每组需要恰好 4 个季度，收到 %d" % len(quarters))

    def ttm(key: str) -> float:
        return float(sum(float(q[key]) for q in quarters))

    def mean(key: str) -> float:
        return ttm(key) / 4.0

    latest = quarters[-1]
    return {
        "gross_margin": ttm("gross_profit") / ttm("revenue"),
        "net_margin": ttm("net_income") / ttm("revenue"),
        "roe": ttm("net_income") / mean("total_equity"),
        "current_ratio": float(latest["current_assets"]) / float(latest["current_liabilities"]),
        "debt_to_assets": float(latest["total_liabilities"]) / float(latest["total_assets"]),
        "ocf_to_net_income": ttm("operating_cash_flow") / ttm("net_income"),
    }


def golden_selfcheck(doc: dict) -> dict:
    """G1：金标准文件里存的 expected 必须等于从 quarters 重算的结果。"""
    mismatches = []
    for comp in doc["companies"]:
        calc = compute_ratios(comp["quarters"])
        for mkey, val in calc.items():
            mid = doc["metrics"][mkey]["metric_id"].format(symbol=comp["symbol"])
            stored = doc["expected"].get(mid)
            if stored is None or abs(float(stored) - val) > 1e-12:
                mismatches.append({"metric_id": mid, "stored": stored, "recomputed": val})
    return {"passed": not mismatches, "mismatches": mismatches,
            "cells": len(doc["expected"])}


def compare(doc: dict, actual: dict, tolerance_pp: float | None = None) -> dict:
    """逐格比较金标准与实测值。差值单位为百分点（pp = 小数差 × 100）。"""
    tol = float(doc.get("tolerance_pp", 0.5) if tolerance_pp is None else tolerance_pp)
    cells: list[dict] = []
    for comp in doc["companies"]:
        sym = comp["symbol"]
        gold = compute_ratios(comp["quarters"])
        for mkey, meta in doc["metrics"].items():
            mid = meta["metric_id"].format(symbol=sym)
            g = float(gold[mkey])
            a = actual.get(mid)
            if a is None:
                cells.append({"symbol": sym, "metric": mkey, "metric_id": mid,
                              "name": meta["name"], "golden": g, "actual": None,
                              "diff_pp": None, "tolerance_pp": tol,
                              "status": "missing", "passed": False})
                continue
            a = float(a)
            diff_pp = (a - g) * 100.0
            ok = abs(diff_pp) <= tol
            cells.append({"symbol": sym, "metric": mkey, "metric_id": mid,
                          "name": meta["name"], "golden": g, "actual": a,
                          "diff_pp": round(diff_pp, 6), "tolerance_pp": tol,
                          "status": "pass" if ok else "fail", "passed": ok})
    diffs = [abs(c["diff_pp"]) for c in cells if c["diff_pp"] is not None]
    failed = [c["metric_id"] for c in cells if not c["passed"]]
    return {
        "tolerance_pp": tol,
        "cells": cells,
        "failed_cells": failed,
        "max_abs_diff_pp": round(max(diffs), 6) if diffs else None,
        "passed": not failed,
    }


def pipeline_metrics(input_path: str = INPUT, output_dir: str = ART) -> dict[str, float | None]:
    """在给定 CSV 上跑 rule 计划流水线，返回 {metric_id: value}（只取场景指标）。"""
    from mtsa.engine import run_analysis
    from mtsa.models import AnalysisRequest

    req = AnalysisRequest(request_id="financial_golden", input_path=input_path,
                          scene_id="financial", question=QUESTION,
                          output_dir=output_dir, mode="pipeline", planner="rule")
    res = run_analysis(req, verbose=False)
    if res.status != "succeeded":
        raise RuntimeError("财务金标准流水线失败：%s %s" % (res.status, res.error))
    rows = res.data.get("scenario_metrics") or []
    return {str(r["metric_id"]): r.get("value") for r in rows if r.get("metric_id")}


def build_misaligned_csv(src_csv: str, dst_csv: str, symbol: str = "AAPL") -> int:
    """构造「错位」数据：在最后一对季度之间插入两行线性插值月（模拟 #54 的月度行）。

    季度序列被抹成月度后，`tail(4)` 取到的是「1 个季度 + 2 个插值月 + 最后 1 个季度」，
    TTM 不再等于 4 个季度之和；latest 取最后一行仍是真季度末，点值比率不受影响。
    返回插入的行数。
    """
    df = pd.read_csv(src_csv, encoding="utf-8-sig")
    sub = df[df["symbol"] == symbol].sort_values("period")
    if len(sub) < 2:
        raise ValueError("找不到足够的季度行：%s %s" % (src_csv, symbol))
    a, b = sub.iloc[-2], sub.iloc[-1]
    date_a = pd.Timestamp(a["period"])
    num_cols = [c for c in df.columns if c not in ("period", "symbol")]
    new_rows = []
    for frac, offset in ((1.0 / 3.0, 1), (2.0 / 3.0, 2)):
        row = {"period": (date_a + pd.DateOffset(months=offset)).strftime("%Y-%m-%d"),
               "symbol": symbol}
        for c in num_cols:
            row[c] = float(a[c]) + (float(b[c]) - float(a[c])) * frac
        new_rows.append(row)
    out = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    out = out.sort_values(["symbol", "period"]).reset_index(drop=True)
    out.to_csv(dst_csv, index=False, encoding="utf-8")
    return len(new_rows)


def misaligned_probe(doc: dict, workdir: str) -> dict:
    """G3 探针：构造错位 TTM 数据，确认金标准会判失败（且失败落在 TTM 比率上）。"""
    os.makedirs(workdir, exist_ok=True)
    bad_csv = os.path.join(workdir, "financial_misaligned_aapl.csv")
    inserted = build_misaligned_csv(INPUT, bad_csv, symbol="AAPL")
    actual = pipeline_metrics(bad_csv, os.path.join(workdir, "run"))
    cmp = compare(doc, actual)
    failed = [c for c in cmp["cells"] if not c["passed"]]
    failed_ids = [c["metric_id"] for c in failed]
    # 只允许 AAPL 失败（错位只造在 AAPL）；且必须包含 TTM 类比率
    other_failed = [mid for mid in failed_ids if not mid.endswith("@AAPL")]
    detected = (not cmp["passed"]) and not other_failed and \
        all(mid in failed_ids for mid in MISALIGNED_EXPECT_FAIL)
    return {
        "inserted_rows": inserted,
        "failed_cells": failed_ids,
        "other_company_failed": other_failed,
        "expected_fail": list(MISALIGNED_EXPECT_FAIL),
        "detected": bool(detected),
    }


def evaluate(golden_path: str = GOLDEN_PATH, workdir: str | None = None,
             with_probe: bool = True) -> dict:
    doc = load_golden(golden_path)
    selfcheck = golden_selfcheck(doc)
    actual = pipeline_metrics(INPUT, ART if workdir is None else os.path.join(workdir, "run_base"))
    cmp = compare(doc, actual)
    probe = misaligned_probe(doc, ART if workdir is None else workdir) if with_probe else None
    checks = {
        "G1 金标准自洽（quarters 重算 == expected）": selfcheck["passed"],
        "G2 18 格全部在 ±%.1fpp 内" % cmp["tolerance_pp"]: cmp["passed"],
    }
    if with_probe:
        checks["G3 错位 TTM 探针被检出"] = probe["detected"]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "golden": os.path.relpath(golden_path, ROOT).replace(os.sep, "/"),
        "dataset": os.path.relpath(INPUT, ROOT).replace(os.sep, "/"),
        "companies": [c["symbol"] for c in doc["companies"]],
        "tolerance_pp": cmp["tolerance_pp"],
        "max_abs_diff_pp": cmp["max_abs_diff_pp"],
        "cells": cmp["cells"],
        "selfcheck": selfcheck,
        "misaligned_probe": probe,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _render_md(doc: dict) -> str:
    lines = ["# 财务金标准评估（3 家 × 6 比率）", "",
             f"> 生成于 {doc['generated_at']}；金标准 `{doc['golden']}`（独立数据源 + 独立算式），"
             f"被测 `{doc['dataset']}`（rule 计划流水线）；容差 ±{doc['tolerance_pp']}pp。"
             f"最大偏差 {doc['max_abs_diff_pp']}pp。", "",
             "## 1. 逐格对照", "",
             "| 公司 | 比率 | 金标准 | 流水线 | 差（pp） | 判定 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for c in doc["cells"]:
        if c["status"] == "missing":
            lines.append(f"| {c['symbol']} | {c['name']} | {c['golden']:.6f} | — | — | **缺失** |")
        else:
            mark = "通过" if c["passed"] else "**失败**"
            lines.append(f"| {c['symbol']} | {c['name']} | {c['golden']:.6f} | {c['actual']:.6f} | "
                         f"{c['diff_pp']:+.4f} | {mark} |")
    lines += ["", "## 2. 检查项", "", "| 检查 | 结果 |", "| --- | --- |"]
    for k, v in doc["checks"].items():
        lines.append(f"| {k} | {'通过' if v else '**失败**'} |")
    p = doc.get("misaligned_probe")
    if p:
        lines += ["", "## 3. 错位 TTM 探针（模拟 #54）", "",
                  f"在 AAPL 最后两个季度之间插入 {p['inserted_rows']} 行线性插值月后，"
                  "金标准判失败的格子：", ""]
        for mid in p["failed_cells"]:
            lines.append(f"- `{mid}`")
        lines += ["", f"其它公司被误伤：{'无' if not p['other_company_failed'] else '、'.join(p['other_company_failed'])}；"
                      f"探针结论：{'检出（符合预期）' if p['detected'] else '**未检出（异常）**'}。"]
    lines += ["", "## 4. 口径与限制", "",
              "- 金标准数据：S&P Global Market Intelligence（经 stockanalysis.com 公开页 2026-12-19 抓取）；"
              "SEC EDGAR XBRL 仅对 AAPL 季度收入做了抽查，其余未逐项对照 10-K 原文。",
              "- 只覆盖 3 家 × 6 比率 × 最新季度（2026 年 9 月季）；其他季度、其他比率不在本版范围。",
              "- 三家按「与 AV 夹具逐项一致」选定（AAPL 全部一致；KO 权益取 totalCommonEquity；"
              "MSFT 应收口径与 S&P 有差、本集合不用应收类比率）；WMT/XOM 因毛利/营业利润口径差未纳入。"]
    return "\n".join(lines) + "\n"


def main() -> int:
    doc = evaluate()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    write_sidecar(OUT_JSON)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(_render_md(doc))
    print(_render_md(doc))
    print(f"结果：{OUT_JSON}\n报告：{OUT_MD}")
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
