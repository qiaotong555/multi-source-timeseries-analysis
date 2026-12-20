# -*- coding: utf-8 -*-
"""按规则 ID 统计判据命中（W4）。

为什么单独做一份评估：判据注册表的价值一半在「查什么」，另一半在「哪条从没查出来过」。
只把命中写进报告，读者无法区分「规则没问题」与「数据里根本没有这种情形」。
本脚本对每条规定回答三个问题：

1. 评估到了多少家公司（该规则指向的指标有几行非空）；
2. 命中了几家、是谁；
3. 未命中时，**最近的观测**是哪家、数值多少、离阈值多远——零命中不等于规则失效。

数据：四份财务夹具各跑一次固定流水线（planner=rule）。
- `fixtures/financial_av_v1.csv`：6 家真实公司（Alpha Vantage，81 季，2026-12-04 抓取）；
- `fixtures/financial_us_v1.csv`：6 家合成公司（40 季，注入两条红旗）；
- `fixtures/financial_av_v2.csv`：12 家真实公司（v1 的 6 家 + 2026-12-19 新增 6 家，各 81 季）。
  v1 保留不动（历史数字与 README 引用不换源），v2 是新增的一份数据。
- `fixtures/financial_edgar_v1.csv`：47 家（SEC EDGAR XBRL，3 个 SIC 行业，每家 ≥40 连续季；#75），
  带 `--industry-map fixtures/financial_edgar_v1_meta.json` 跑，额外输出「规则 × 行业」的评估与命中。

判定：
- R1 每条启用规则在每份数据上都能评估（指标行非空），否则 FAIL；
- R2 两次运行的 `rules.skipped` 均为空，否则 FAIL；
- R3 合成数据的注入红旗必须命中：`FIN-R001@WMT`、`FIN-R002@XOM`，否则 FAIL；
- R4 用 `rules.evaluate_detailed` 在落盘指标上二次复算，命中集合必须与引擎逐条一致，否则 FAIL。

零命中本身**不判失败**：数据里没有亏损公司，`FIN-R003` 当然不会命中。
通过与否只说明「评估链路是否完整」，命中分布是描述性统计。

运行：
    PYTHONPATH=src python -m evals.rule_eval
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for _p in (SRC, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mtsa import rules as rules_mod  # noqa: E402
from mtsa.engine import run_analysis  # noqa: E402
from mtsa.models import AnalysisRequest, MetricRow  # noqa: E402
from mtsa.evidence import write_sidecar  # noqa: E402

FIX = os.path.join(ROOT, "fixtures")
OUT_JSON = os.path.join(ROOT, "evals", "rule_results.json")
OUT_MD = os.path.join(ROOT, "evals", "rule_report.md")
ART = os.path.join(ROOT, "artifacts", "rule_eval")

DATASETS = (
    ("av", "financial_av_v1.csv", "真实 6 家（Alpha Vantage，81 季）"),
    ("synthetic", "financial_us_v1.csv", "合成 6 家（40 季，注入两条红旗）"),
    ("av_v2", "financial_av_v2.csv", "真实 12 家（v1 6 家 + 2026-12-19 新增 6 家）"),
    ("edgar", "financial_edgar_v1.csv", "EDGAR 47 家（3 个 SIC 行业，>=40 连续季）"),
)
# 带行业映射跑的数据集（EDGAR 才有 SIC）；其余数据集没有 industry 块，by_industry 为空。
INDUSTRY_MAP = {"edgar": "financial_edgar_v1_meta.json"}

QUESTION = "分析盈利能力、成长性与现金流质量，并检查财务红旗"

# 合成夹具里人为注入的两条红旗：WMT 应收增速远超收入，XOM 现金覆盖被压低。
REQUIRED_HITS = (("synthetic", "FIN-R001", "WMT"), ("synthetic", "FIN-R002", "XOM"))


def _run(name: str, filename: str) -> dict:
    outdir = os.path.join(ART, name)
    req = AnalysisRequest(request_id=f"rule_eval_{name}",
                          input_path=os.path.join(FIX, filename),
                          scene_id="financial", question=QUESTION,
                          output_dir=outdir, mode="pipeline", planner="rule",
                          industry_map_path=(os.path.join(FIX, INDUSTRY_MAP[name])
                                             if name in INDUSTRY_MAP else None))
    res = run_analysis(req, verbose=False)
    if res.status != "succeeded":
        raise RuntimeError(f"{name}: {res.status} {res.error}")
    return {
        "name": name,
        "file": filename,
        "output_dir": outdir,
        "rows": res.data.get("scenario_metrics") or [],
        "hits": res.data.get("rule_hits") or [],
        "skipped": (res.data.get("rules") or {}).get("skipped") or [],
        "evaluated": (res.data.get("rules") or {}).get("evaluated") or [],
        "disabled": (res.data.get("rules") or {}).get("disabled") or [],
        "industry": res.data.get("industry"),
    }


def _side(rule: rules_mod.Rule, value: float) -> str:
    if rule.op in ("gt", "ge"):
        return "高于阈值" if value > rule.threshold else "低于阈值"
    if rule.op in ("lt", "le"):
        return "低于阈值" if value < rule.threshold else "高于阈值"
    return "绝对值高于阈值" if abs(value) > rule.threshold else "绝对值低于阈值"


def _per_rule(rule: rules_mod.Rule, runs: list[dict]) -> dict:
    prefix = rule.metric.split("*", 1)[0]
    per: dict[str, dict] = {}
    by_industry: dict[str, dict] = {}
    closest = None
    total_eval = total_hit = 0
    for run in runs:
        rows = [r for r in run["rows"]
                if str(r.get("metric_id", "")).startswith(prefix)
                and r.get("value") is not None]
        hits = [h for h in run["hits"] if h["rule_id"] == rule.rule_id]
        hit_entities = {h["entity"] for h in hits if h["entity"]}
        entities = sorted({str(r.get("group")) for r in rows if r.get("group")})
        per[run["name"]] = {"evaluated": len(rows), "hit": len(hits),
                            "entities": entities,
                            "hit_entities": sorted(hit_entities)}
        # 按行业（SIC）分组：只有带 industry 块的数据集（EDGAR）才有
        ind = run.get("industry")
        if ind:
            group_rows: dict[str, dict] = {}
            for g in ind.get("groups") or []:
                members = set(g.get("tickers") or [])
                sub_rows = [r for r in rows if str(r.get("group") or "") in members]
                sub_hits = sorted(e for e in hit_entities if e in members)
                group_rows[g["sic"]] = {"sic_description": g.get("sic_description") or "",
                                        "n_companies": g.get("n_companies"),
                                        "evaluated": len(sub_rows), "hit": len(sub_hits),
                                        "hit_entities": sub_hits}
            by_industry[run["name"]] = group_rows
        total_eval += len(rows)
        total_hit += len(hits)
        # 最近观测只取**未命中**的行：命中行说明规则在工作，不是「零命中的原因」。
        for r in rows:
            if (r.get("group") or "") in hit_entities:
                continue
            gap = abs(float(r["value"]) - rule.threshold)
            if closest is None or gap < closest["distance"]:
                closest = {
                    "dataset": run["name"], "entity": r.get("group") or "—",
                    "value": float(r["value"]), "threshold": rule.threshold,
                    "distance": gap, "side": _side(rule, float(r["value"])),
                }
    return {"rule_id": rule.rule_id, "name": rule.name, "severity": rule.severity,
            "category": rule.category, "version": rule.version,
            "fingerprint": rule.fingerprint, "op": rule.op,
            "threshold": rule.threshold, "unit": rule.unit,
            "evaluated": total_eval, "hit": total_hit,
            "hit_entities": sorted({e for d in per.values() for e in d["hit_entities"]}),
            "by_dataset": per, "by_industry": by_industry, "closest_miss": closest}


def _recompute(runs: list[dict]) -> tuple[bool, list[str]]:
    """在落盘指标上重跑一遍注册表，比对命中集合（规则只读指标，应能完全复算）。"""
    problems: list[str] = []
    for run in runs:
        # 用落盘的指标行还原 MetricRow，走与引擎同一个入口——不复刻比较逻辑，
        # 否则「复算」只是把同一段代码抄第二遍。
        metric_rows = [MetricRow(**r) for r in run["rows"]]
        recomputed_hits, _ = rules_mod.evaluate_detailed("financial", metric_rows)
        recomputed = {(h.rule_id, h.entity or "") for h in recomputed_hits}
        actual = {(h["rule_id"], h["entity"] or "") for h in run["hits"]}
        if recomputed != actual:
            only_re = sorted(recomputed - actual)[:5]
            only_engine = sorted(actual - recomputed)[:5]
            problems.append(f"{run['name']}: 二次复算不一致；仅复算 {only_re}；仅引擎 {only_engine}")
    return (not problems), problems


def main() -> int:
    runs = [_run(name, fn) for name, fn, _ in DATASETS]
    enabled = rules_mod.rules_for("financial")
    disabled = rules_mod.rules_for("financial", include_disabled=True)
    disabled = [r for r in disabled if not r.enabled]

    per_rule = [_per_rule(r, runs) for r in enabled]
    hit_total = sum(len(run["hits"]) for run in runs)
    sum_per_rule = sum(r["hit"] for r in per_rule)

    missing = [r["rule_id"] for r in per_rule
               if any(d["evaluated"] == 0 for d in r["by_dataset"].values())]
    skipped = [f"{run['name']}:{s.get('rule_id', s)}" for run in runs for s in run["skipped"]]
    hit_set = {(run["name"], h["rule_id"], h["entity"]) for run in runs for h in run["hits"]}
    miss_required = [f"{ds}:{rid}@{ent}" for ds, rid, ent in REQUIRED_HITS
                     if (ds, rid, ent) not in hit_set]
    recomputed_ok, recompute_problems = _recompute(runs)

    checks = {
        "R1 每条规则都有可评估的指标": not missing,
        "R2 没有规则被跳过": not skipped,
        "R3 合成数据的注入红旗命中": not miss_required,
        "R4 命中可由落盘指标二次复算": recomputed_ok,
        "R5 逐规则命中数之和等于总命中数": hit_total == sum_per_rule,
    }
    passed = all(checks.values())
    zero_hit = [r["rule_id"] for r in per_rule if r["hit"] == 0]

    doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "registry_version": rules_mod.REGISTRY_VERSION,
        "datasets": [{"name": run["name"], "file": run["file"],
                      "entities": len({r.get("group") for r in run["rows"] if r.get("group")}),
                      "metric_rows": len(run["rows"]), "hits": len(run["hits"]),
                      "skipped": run["skipped"],
                      "industries": [{"sic": g["sic"], "sic_description": g.get("sic_description"),
                                      "n_companies": g.get("n_companies")}
                                     for g in ((run.get("industry") or {}).get("groups") or [])]}
                     for run in runs],
        "totals": {"rules_enabled": len(enabled), "rules_disabled": len(disabled),
                   "hits": hit_total, "hit_rules": len([r for r in per_rule if r["hit"]])},
        "rules": per_rule,
        "zero_hit_rules": zero_hit,
        "disabled": [{"rule_id": r.rule_id, "name": r.name, "reason": r.disabled_reason}
                     for r in disabled],
        "checks": checks,
        "problems": {"missing_metric": missing, "skipped": skipped,
                     "required_hit_missing": miss_required,
                     "recompute": recompute_problems},
        "passed": passed,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, sort_keys=True, indent=2)
    write_sidecar(OUT_JSON)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(_render_md(doc))
    print(_render_md(doc))
    print(f"结果：{OUT_JSON}\n报告：{OUT_MD}")
    return 0 if passed else 1


def _fmt_rule_value(value: float, unit: str) -> str:
    return rules_mod.fmt_value(value, unit)


def _fmt_distance(value: float, unit: str) -> str:
    # 距离要能看出「差一点点」：比率两位小数会把 0.003 显示成 0.00。
    if unit == "pct":
        return f"{value:.2%}"
    if unit == "ratio":
        return f"{value:.3f}"
    return f"{value:,.0f}"


def _render_md(doc: dict) -> str:
    lines = ["# 判据命中评估（按规则 ID）", "",
             f"> 生成于 {doc['generated_at']}；注册表 v{doc['registry_version']}。"
             "零命中不判失败——它可能是数据情形缺失，本表给出最近观测供判断。", ""]
    lines += ["## 1. 数据", "", "| 数据 | 说明 | 公司数 | 指标行 | 命中 | 跳过 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for d in doc["datasets"]:
        lines.append(f"| {d['name']} | {d['file']} | {d['entities']} | "
                     f"{d['metric_rows']} | {d['hits']} | {len(d['skipped'])} |")
    lines += ["", "## 2. 逐条规则", "",
              "| 规则 | 级别 | 阈值 | 评估次数 | 命中 | 命中（按数据） | 最近未命中的观测 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in doc["rules"]:
        c = r["closest_miss"]
        near = ("—（该规则在此数据上全部命中）" if not c else
                f"{c['dataset']}/{c['entity']} {_fmt_rule_value(c['value'], r['unit'])}"
                f"（{c['side']}，差 {_fmt_distance(c['distance'], r['unit'])}）")
        who = "；".join(f"{name}: {'、'.join(d['hit_entities']) or '—'}"
                       for name, d in r["by_dataset"].items())
        lines.append(f"| {r['rule_id']} {r['name']} | {r['severity']} | "
                     f"{_fmt_rule_value(r['threshold'], r['unit'])} | {r['evaluated']} | "
                     f"{r['hit']} | {who} | {near} |")
    # 按行业（SIC）的评估与命中：只有带行业映射的数据集（EDGAR）有
    ind_ds = [d for d in doc["datasets"] if d.get("industries")]
    if ind_ds:
        d = ind_ds[0]
        sics = [g for g in d["industries"]]
        lines += ["", f"### 按行业（{d['name']}，SIC）", "",
                  "单元格为「命中 / 评估」；评估数为该行业里该规则有可比指标的公司数。"
                  "小样本行业（n<20）的命中只作描述，不据此判定阈值好坏。", ""]
        lines.append("| 规则 | " + " | ".join(
            f"SIC {g['sic']} {g['sic_description']}（{g['n_companies']} 家）" for g in sics) + " |")
        lines.append("|" + "|".join(["---"] * (len(sics) + 1)) + "|")
        for r in doc["rules"]:
            cells = []
            for g in sics:
                cell = ((r.get("by_industry") or {}).get(d["name"]) or {}).get(g["sic"])
                if not cell:
                    cells.append("—")
                else:
                    who = "、".join(cell["hit_entities"]) or "—"
                    cells.append(f"{cell['hit']} / {cell['evaluated']}" + (f"（{who}）" if cell["hit"] else ""))
            lines.append(f"| {r['rule_id']} {r['name']} | " + " | ".join(cells) + " |")
    if doc["zero_hit_rules"]:
        lines += ["", "零命中的规则：" + "、".join(doc["zero_hit_rules"]) +
                  "。逐条看「最近未命中的观测」：若距离很远，是数据里没有这种情形，"
                  "不能据此说规则无效；若距离很近，才需要复核阈值。"]
    lines += ["", "## 3. 显式关闭的规则", "",
              "| 规则 | 名称 | 关闭原因 |", "| --- | --- | --- |"]
    for r in doc["disabled"]:
        lines.append(f"| {r['rule_id']} | {r['name']} | {r['reason']} |")
    lines += ["", "## 4. 判定", "", "| 检查 | 结果 |", "| --- | --- |"]
    for k, v in doc["checks"].items():
        lines.append(f"| {k} | {'通过' if v else '**未通过**'} |")
    lines += ["", f"总体：**{'通过' if doc['passed'] else '未通过'}**。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
