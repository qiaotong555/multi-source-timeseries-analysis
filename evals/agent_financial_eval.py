# -*- coding: utf-8 -*-
"""财务场景 Agent 评估（W6）。

先说清楚这个评估**不证明什么**：财务 Agent 的白名单只有 `compute_metrics` 与
`run_stat_tests`，场景指标（比率/同比/归因）由 `extra_metrics` 无条件计算，
所以它与 pipeline 的差别只有「检验跑不跑」，不会多出任何比率。
本脚本量四件事：

1. 能不能跑通：4 个用例全部 `succeeded`；
2. 需求覆盖：问题关键词要求的工具是否都执行了（`need` 由用例先声明）；
3. 下限达标：guided 的下限工具是否被覆盖；
4. **比率是否与 pipeline 逐项一致**（同参数各跑一次，按 `metric_id` 比对）。

另外记录（不设阈值）：
- 纯比率问题是否仍然跑了检验：2026-12-07 首跑（W6）显示**会跑**（模型补了 1 步、工具把开关
  全开，agent 210 行 vs pipeline 150 行）；P2（2026-12-19）起财务 `run_stat_tests` 按
  `plan.analyses` 执行，纯比率问题两种模式都只出 0 行，含检验的问题两种模式同行数；
- 步数与终止原因，用于说明 Agent 的额外成本。

判定：
- 成功率 = 1.0、需求覆盖 = 1.0、下限达标 = 1.0、比率一致 = 1.0、无越界 → PASS；
- 纯比率问题跑不跑检验只记录，不参与判定（跑与不跑都合法）。

运行：
    PYTHONPATH=src python -m evals.agent_financial_eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
for _p in (SRC, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mtsa.engine as engine  # noqa: E402
from mtsa.models import AnalysisRequest  # noqa: E402
from mtsa.evidence import write_sidecar  # noqa: E402

FIX = os.path.join(ROOT, "fixtures")
CSV = os.path.join(FIX, "financial_av_v1.csv")
OUT_JSON = os.path.join(HERE, "agent_financial_results.json")
OUT_MD = os.path.join(HERE, "agent_financial_report.md")
OUT_ROOT = os.path.join(ROOT, "artifacts", "agent_financial")

CASES = [
    {"id": "f_ratios", "label": "纯比率",
     "question": "这六家公司的盈利能力和现金质量如何？",
     "need": ("compute_metrics",), "must_run_tests": False},
    {"id": "f_significance", "label": "趋势显著性",
     "question": "营业收入的趋势是否显著？序列平稳吗？",
     "need": ("compute_metrics", "run_stat_tests"), "must_run_tests": True},
    {"id": "f_redflag", "label": "红旗线索",
     "question": "应收账款和经营现金流有没有需要警惕的信号？",
     "need": ("compute_metrics",), "must_run_tests": False},
    {"id": "f_open", "label": "开放问题",
     "question": "这批报表有什么值得注意的地方？",
     "need": ("compute_metrics",), "must_run_tests": False},
]

# 比率指纹只取场景指标，不含通用统计量：后者在 agent 模式下可能因工具未跑而为空。
def _ratio_fingerprint(rows: list[dict]) -> dict[str, float]:
    return {r["metric_id"]: r["value"] for r in rows
            if str(r["metric_id"]).startswith("fin.") and r.get("value") is not None}


def _run(case: dict, mode: str, out_root: str) -> dict:
    out = os.path.join(out_root, f"{case['id']}_{mode}")
    req = AnalysisRequest(
        request_id=f"finagent_{case['id']}_{mode}",
        input_path=CSV, scene_id="financial", question=case["question"],
        output_dir=out, mode=mode, planner="rule",
        agent_max_steps=8,
    )
    res = engine.run_analysis(req, verbose=False)
    data = res.data or {}
    agent = data.get("agent") or {}
    rows = data.get("scenario_metrics") or []
    return {
        "status": res.status,
        "error": res.error,
        "steps": agent.get("step_count"),
        "terminate_reason": agent.get("terminate_reason"),
        "tools_run": agent.get("tools_run") or [],
        "allowed_tools": agent.get("allowed_tools") or [],
        "scope": agent.get("scope") or {},
        "tests": len(data.get("tests") or []),
        "scenario_rows": len(rows),
        "fingerprint": _ratio_fingerprint(rows),
        "categories": sorted({c.category for c in res.conclusions}),
        "out": out,
    }


def _diff_fingerprint(a: dict, b: dict) -> list[str]:
    keys = sorted(set(a) | set(b))
    bad = []
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            if va != vb:
                bad.append(k)
        elif abs(va - vb) > 1e-9 * max(1.0, abs(va), abs(vb)):
            bad.append(k)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="财务 Agent 评估（W6）")
    ap.add_argument("--out-root", default=OUT_ROOT)
    args = ap.parse_args(argv)

    if not os.path.exists(CSV):
        print(f"缺少数据：{CSV}", file=sys.stderr)
        return 2

    rows = []
    for case in CASES:
        ag = _run(case, "agent", args.out_root)
        pl = _run(case, "pipeline", args.out_root)
        diff = _diff_fingerprint(pl["fingerprint"], ag["fingerprint"])
        floor = ag["scope"] or {}
        rows.append({
            "id": case["id"], "label": case["label"], "question": case["question"],
            "status": ag["status"], "error": ag["error"],
            "steps": ag["steps"], "terminate_reason": ag["terminate_reason"],
            "tools_run": ag["tools_run"], "allowed_tools": ag["allowed_tools"],
            "floor": floor.get("tools") or [],
            "floor_met": floor.get("met"),
            "extra_used": floor.get("extra_used"),
            "scope_rejects": floor.get("scope_rejects"),
            "tests_agent": ag["tests"], "tests_pipeline": pl["tests"],
            "must_run_tests": case["must_run_tests"],
            "tests_ok": (not case["must_run_tests"]) or ag["tests"] > 0,
            "need": list(case["need"]),
            "need_coverage": (sum(1 for t in case["need"] if t in ag["tools_run"])
                              / len(case["need"])),
            "ratio_diff": diff,
            "ratio_parity": not diff,
            "scenario_rows_agent": ag["scenario_rows"],
            "scenario_rows_pipeline": pl["scenario_rows"],
            "categories": ag["categories"],
            "pipeline_categories": pl["categories"],
            "out_of_scope": [t for t in ag["tools_run"]
                             if t not in (ag["allowed_tools"] or [])],
        })

    n = len(rows)
    summary = {
        "runs": n,
        "succeeded": sum(1 for r in rows if r["status"] == "succeeded"),
        "success_rate": round(sum(1 for r in rows if r["status"] == "succeeded") / n, 4),
        "need_coverage": round(sum(r["need_coverage"] for r in rows) / n, 4),
        "floor_met": round(sum(1 for r in rows if r["floor_met"]) / n, 4),
        "ratio_parity": round(sum(1 for r in rows if r["ratio_parity"]) / n, 4),
        "tests_required_ok": round(sum(1 for r in rows if r["tests_ok"]) / n, 4),
        "out_of_scope": sum(len(r["out_of_scope"]) for r in rows),
        "steps": [r["steps"] for r in rows],
        "tests_run_on_ratio_questions": {
            r["id"]: r["tests_agent"] for r in rows if not r["must_run_tests"]},
        "tests_parity": round(sum(1 for r in rows
                                  if r["tests_agent"] == r["tests_pipeline"]) / n, 4),
    }
    checks = {
        "成功率=1.0": summary["success_rate"] == 1.0,
        "需求覆盖=1.0": summary["need_coverage"] == 1.0,
        "下限达标=1.0": summary["floor_met"] == 1.0,
        "比率与 pipeline 一致": summary["ratio_parity"] == 1.0,
        "要求检验的用例确实跑了检验": summary["tests_required_ok"] == 1.0,
        "检验行数与 pipeline 一致（同语义）": summary["tests_parity"] == 1.0,
        "无越界执行": summary["out_of_scope"] == 0,
    }
    passed = all(checks.values())

    doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": os.path.basename(CSV),
        "model": os.environ.get("MTSA_LLM_MODEL", ""),
        "cases": rows,
        "summary": summary,
        "checks": checks,
        "passed": passed,
        "scope_note": "财务 Agent 不增加比率（比率由 extra_metrics 恒算）；"
                      "P2 起 run_stat_tests 按 plan.analyses 执行，检验族与 pipeline 同语义。",
    }
    os.makedirs(HERE, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, sort_keys=True, indent=2)
    write_sidecar(OUT_JSON, model=doc.get("model") or None)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(_render_md(doc))
    print(_render_md(doc))
    print(f"结果：{OUT_JSON}\n报告：{OUT_MD}")
    return 0 if passed else 1


def _render_md(doc: dict) -> str:
    s = doc["summary"]
    lines = ["# 财务 Agent 评估（W6）", "",
             f"> 生成于 {doc['generated_at']}；模型 `{doc['model'] or '—'}`；数据 `{doc['dataset']}`。",
             "> 本评估**不证明 Agent 增加了分析**：比率由 `extra_metrics` 恒算，"
             "Agent 只决定检验是否执行。", "",
             "## 1. 逐用例", "",
             "| 用例 | 问题 | 步数 | 工具 | 下限 | 检验行（agent/pipeline） | 需求覆盖 | 比率一致 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in doc["cases"]:
        lines.append(
            f"| {r['id']} | {r['question']} | {r['steps']} | "
            f"{'、'.join(r['tools_run']) or '—'} | {'、'.join(r['floor']) or '—'} | "
            f"{r['tests_agent']} / {r['tests_pipeline']} | "
            f"{r['need_coverage']:.2f} | {'是' if r['ratio_parity'] else '**否**'} |")
    lines += ["", "## 2. 汇总", "",
              "| 指标 | 值 |", "| --- | --- |",
              f"| 成功率 | {s['success_rate']} |",
              f"| 需求覆盖 | {s['need_coverage']} |",
              f"| 下限达标 | {s['floor_met']} |",
              f"| 比率与 pipeline 一致 | {s['ratio_parity']} |",
              f"| 要求检验的用例确实跑了检验 | {s['tests_required_ok']} |",
              f"| 越界执行 | {s['out_of_scope']} |",
              f"| 步数 | {s['steps']} |", ""]
    ratio_q = s["tests_run_on_ratio_questions"]
    any_ratio_tests = any(v > 0 for v in ratio_q.values())
    same_lines = s.get("tests_parity", 0.0) == 1.0
    lines += ["## 3. 读数注意", "",
              ("1. **纯比率问题仍会跑检验**：" if any_ratio_tests else
               "1. **纯比率问题不产出检验行**（P2 后，两种模式一致）：") +
              "；".join(f"`{k}` {v} 行" for k, v in ratio_q.items()) +
              ("。模型把「计划中的检验尚未执行」当作缺口，用下限额外的 1 步补上；"
               "所以不能声称「按需跳过检验」。" if any_ratio_tests else
               "。工具可能仍被调用，但按 `plan.analyses` 执行、返回 0 行。"),
              ("2. **agent 的检验行数比 pipeline 多**：`run_stat_tests` 按 `_plan_for_tool` 全开"
               "（旧语义）。" if not same_lines else
               "2. **两种模式的检验行数一致**：财务 `run_stat_tests` 按 `plan.analyses` 执行"
               "（P2 起，与 pipeline 同语义），不再多出 randomness / chi2_uniform 两族。"),
              "3. 比率与 pipeline 逐项一致（容差 1e-9）——场景指标不依赖工具选择，"
              "这是设计使然，不是 Agent 的功劳。",
              f"4. 步数 {s['steps']}；Agent 的收益是 API 口径三场景一致，不是分析能力提升。", "",
              "## 4. 判定", "", "| 检查 | 结果 |", "| --- | --- |"]
    for k, v in doc["checks"].items():
        lines.append(f"| {k} | {'通过' if v else '**未通过**'} |")
    lines += ["", f"总体：**{'通过' if doc['passed'] else '未通过'}**。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
