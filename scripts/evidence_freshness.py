# -*- coding: utf-8 -*-
"""证据时效检查：每个评估产物是否「覆盖了当前代码」（2026-12-19 改为内容哈希判据）。

背景：2026-11-03 发现 `evals/eval_results.json` 停在 10-25，而 11-02/11-03 改过变化点判据，
「结论级变化点F1」两项还停留在 0.5（修完是 1.0）。产物本身没写错，只是**没人知道它过期了**。
README 的状态表逐行引用了这些文件，于是整张表都在悄悄失真。

旧判据（#28）是「产物 mtime 晚于依赖源码 mtime」。它在本机有效，但 mtime 不是仓库内容：
git clone / 交接包解压后全部重置，实测新克隆上 18 项全判过期——「14 新鲜 / 4 过期」
换台机器无法复核。

现行判据（改进 #70）：**盖戳时记录的依赖源码内容指纹 == 当前依赖源码指纹**，
且产物自身哈希与盖戳时一致：
- `--stamp` 把每个证据条目依赖的源码文件逐个取 SHA1（CRLF 归一为 LF），汇总成 `src_sha1`，
  同时记录产物自身的 `artifact_sha1`，写进 `evals/evidence_manifest.json`；
- 检查时按当前文件重算指纹并比对：指纹不同 → stale（列出变化的文件）；产物被改 → modified；
  没有清单条目 → unstamped；产物不存在 → missing；
- 4 个锁定基线（真实数据 / D3 / holdout / benchmark）登记为 locked：不重跑、不参与判定；
- 仍保守：依赖集合里任一文件内容变化（含新增文件）就判过期；换机器、换时区结论一致。

盖戳不等于重跑：`--stamp` 只记录「此刻」的源码指纹与产物哈希，只在评估批全部跑完后执行。

用法：
    python scripts/evidence_freshness.py            # 检查（读 evals/evidence_manifest.json）
    python scripts/evidence_freshness.py --quiet    # 只返回退出码
    python scripts/evidence_freshness.py --stamp    # 评估批跑完后重盖戳
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from datetime import datetime
from typing import Mapping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = "evals/evidence_manifest.json"
MANIFEST_SCHEMA = 1

SRC = "src/mtsa/**/*.py"
EVALS = "evals/*.py"

# (证据文件, 它依赖的源码 glob, 一句话说明)
# 只列 README 与文档实际引用的产物；未列出的不判，避免把一次性实验产物也算进来。
EVIDENCE: list[tuple[str, tuple[str, ...], str]] = [
    ("evals/test_logs/summary.json", (SRC, "tests/*.py"), "工程基线（测试汇总）"),
    ("evals/robustness_results.json", (SRC, EVALS), "鲁棒性 37/37"),
    ("evals/conclusion_gate_v2_results.json", (SRC, EVALS), "结论门禁 24/24"),
    ("evals/eval_results.json", (SRC, EVALS), "22 项规则指标"),
    ("evals/real_data_results.json", (SRC, EVALS), "真实数据 14 项验收"),
    ("evals/d3_results.json", (SRC, EVALS), "数据扩容 D3"),
    ("evals/forecast_results.json", (SRC, EVALS), "预测 F3–F6"),
    ("evals/mode_compare_results.json", (SRC, "src/mtsa/agent*.py", EVALS), "Agent 对照 13 用例"),
    ("evals/llm_eval_results.json", ("src/mtsa/planner.py", "src/mtsa/scenarios/*.py",
                                     "evals/llm_eval.py"), "LLM 计划指标"),
    ("evals/agent_eval_results.json", ("src/mtsa/agent_runtime.py", "src/mtsa/tools.py",
                                       "src/mtsa/scenarios/*.py"), "Agent 指标"),
    ("evals/agent_stock_results.json", ("src/mtsa/agent_runtime.py", "src/mtsa/engine.py",
                                        "src/mtsa/scenarios/stock.py",
                                        "evals/agent_stock_eval.py"), "股票 Agent 门控"),
    ("evals/holdout_results.json", (SRC, "evals/holdout_eval.py"), "holdout 三折"),
    ("evals/stability_results.json", (SRC, "evals/stability_eval.py"), "稳定性"),
    ("evals/probe_eval_results.json", (SRC, "evals/probe_eval.py"), "探针"),
    ("evals/conclusion_eval_results.json", (SRC, "evals/conclusion_eval.py"), "结论评估"),
    ("evals/benchmark_results.json", (SRC, "evals/benchmark.py"), "规模与性能"),
    ("evals/rule_results.json", ("src/mtsa/rules.py", "src/mtsa/scenarios/financial.py",
                                "src/mtsa/industry.py", "evals/rule_eval.py",
                                "fixtures/financial_av_v1.csv",
                                "fixtures/financial_us_v1.csv",
                                "fixtures/financial_av_v2.csv",
                                "fixtures/financial_edgar_v1.csv",
                                "fixtures/financial_edgar_v1_meta.json"),
     "判据命中（按规则 ID；4 份数据 + 按行业）"),
    ("evals/agent_financial_results.json", ("src/mtsa/agent_runtime.py", "src/mtsa/engine.py",
                                            "src/mtsa/scenarios/financial.py",
                                            "evals/agent_financial_eval.py"), "财务 Agent"),
    ("evals/financial_golden_results.json",
     ("src/mtsa/scenarios/financial.py", "evals/financial_golden_eval.py",
      "fixtures/financial_golden_v1.json", "fixtures/financial_av_v1.csv"),
     "财务金标准（3 家 × 6 比率）"),
    ("evals/industry_results.json",
     ("src/mtsa/industry.py", "src/mtsa/scenarios/financial.py", "src/mtsa/engine.py",
      "src/mtsa/report.py", "evals/industry_eval.py", "scripts/import_edgar_financials.py",
      "fixtures/financial_edgar_v1.csv", "fixtures/financial_edgar_v1_meta.json",
      "fixtures/financial_golden_v1.json"),
     "行业分组与 EDGAR 面板（#75）"),
]

# 锁定基线：阶段基线或长基准，设计上不重跑。登记为 locked，不参与「过期」判定。
LOCKED: dict[str, str] = {
    "evals/real_data_results.json":
        "锁定基线（2026-10-24）：真实数据 14 项验收的阶段基线；registry 已从 10 份扩到 17 份，重跑会换源",
    "evals/d3_results.json":
        "锁定基线（2026-10-24）：数据扩容 D3 记录的是扩容当时的结果，重跑会换源",
    "evals/holdout_results.json":
        "锁定基线（2026-10-25）：冻结保留集，一次性结果，脚本拒绝重跑",
    "evals/benchmark_results.json":
        "锁定基线（2026-10-23）：规模与性能长基准，耗时随机器负载变化，重跑得到的不是「更真」的数",
}

# 这些状态会阻塞（退出码 1）；locked 不算。
BLOCKING = ("stale", "missing", "modified", "unstamped")


# ---------------------------------------------------------------- 哈希

def _sha1_normalized(path: str) -> str:
    """内容 SHA1；CRLF 归一为 LF，使 Windows（autocrlf）与 Linux 检出得到同一哈希。"""
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha1(data).hexdigest()


def _glob_files(patterns: tuple[str, ...], root: str = ROOT) -> list[str]:
    seen: set[str] = set()
    for pat in patterns:
        for path in glob.glob(os.path.join(root, pat), recursive=True):
            if os.path.isfile(path):
                seen.add(os.path.relpath(path, root).replace(os.sep, "/"))
    return sorted(seen)


def snapshot(patterns: tuple[str, ...], root: str = ROOT) -> dict[str, str]:
    """依赖源码的文件级快照：{相对路径: 内容 SHA1}。"""
    return {rel: _sha1_normalized(os.path.join(root, rel)) for rel in _glob_files(patterns, root)}


def fingerprint(files: Mapping[str, str]) -> str:
    """把文件级快照汇总成一个指纹（对排序后的 `路径\\0sha1\\n` 取 SHA1）。"""
    payload = "".join(f"{rel}\0{files[rel]}\n" for rel in sorted(files))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _manifest_path(root: str, manifest: str | None) -> str:
    return manifest if manifest else os.path.join(root, MANIFEST)


def _read_manifest_doc(path: str) -> dict:
    """读清单全文（保留未知顶层键）；文件不存在返回 {}，schema 不支持则报错。"""
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("证据清单 schema 不支持：%r（期望 %r）" % (
            doc.get("schema") if isinstance(doc, dict) else None, MANIFEST_SCHEMA))
    return doc


def _load_manifest(path: str) -> dict:
    entries = _read_manifest_doc(path).get("entries")
    return entries if isinstance(entries, dict) else {}


def _pending_entries(doc: Mapping) -> set[str]:
    """清单顶层 `pending_rerun.entries` 声明的「待重跑」产物。"""
    entries = (doc.get("pending_rerun") or {}).get("entries") or []
    return {str(x) for x in entries}


# ---------------------------------------------------------------- 盖戳与检查

def stamp(evidence: list[tuple[str, tuple[str, ...], str]] = EVIDENCE,
          root: str = ROOT, manifest: str | None = None) -> dict:
    """盖戳：记录当前源码指纹与产物哈希。产物不存在的条目跳过并告警（不静默）。

    两条不变量（#76 ①）：
    - **保留清单里的未知顶层键**（尤其 `pending_rerun`）：旧实现重建清单时只写
      schema/note/entries，任何一次 `--stamp` 都会静默删掉登记。
    - **不给已登记「待重跑」的产物盖戳**：登记的含义是「外部依赖不可用，产物保持旧版本」，
      若照旧盖戳，登记还在、门禁却转绿——那就是假新鲜。这类条目保持未盖戳，由
      `--allow-pending` 显式放行。
    """
    mpath = _manifest_path(root, manifest)
    previous = _read_manifest_doc(mpath)
    pending = _pending_entries(previous)
    entries: dict = {}
    n_stamped = n_locked = 0
    skipped_pending: list[str] = []
    for rel, patterns, label in evidence:
        if rel in LOCKED:
            entries[rel] = {"label": label, "locked": True, "reason": LOCKED[rel]}
            n_locked += 1
            continue
        art = os.path.join(root, rel)
        if not os.path.isfile(art):
            print("[跳过] 产物不存在：%s" % rel, file=sys.stderr)
            continue
        if rel in pending:
            skipped_pending.append(rel)
            print("[跳过] 已登记为待重跑，不盖戳：%s" % rel, file=sys.stderr)
            continue
        files = snapshot(patterns, root)
        entries[rel] = {
            "label": label,
            "deps": list(patterns),
            "files": files,
            "src_sha1": fingerprint(files),
            "artifact_sha1": _sha1_normalized(art),
            "stamped_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        n_stamped += 1
    doc = {
        "schema": MANIFEST_SCHEMA,
        "note": "由 `python scripts/evidence_freshness.py --stamp` 生成。"
                "files = 盖戳时各依赖源码文件的内容 SHA1（CRLF 归一为 LF）；"
                "src_sha1 = files 的汇总指纹；artifact_sha1 = 产物内容 SHA1；"
                "locked 条目为锁定基线（不重跑、不参与判定）。"
                "未知顶层键（如 pending_rerun）原样保留；已登记待重跑的产物不盖戳。",
        "entries": entries,
    }
    # 保留未知顶层键：按原顺序写回，不静默丢弃任何登记。
    for key, value in previous.items():
        if key not in doc:
            doc[key] = value
    os.makedirs(os.path.dirname(mpath), exist_ok=True)
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=1))
        f.write("\n")
    return {"path": mpath, "stamped": n_stamped, "locked": n_locked,
            "entries": entries, "skipped_pending": skipped_pending,
            "preserved_keys": sorted(k for k in previous if k not in ("schema", "note", "entries"))}


def check(evidence: list[tuple[str, tuple[str, ...], str]] = EVIDENCE,
          root: str = ROOT, manifest: str | None = None) -> list[dict]:
    """逐个证据判定：fresh / stale / locked / missing / modified / unstamped。"""
    entries = _load_manifest(_manifest_path(root, manifest))
    rows: list[dict] = []
    for rel, patterns, label in evidence:
        base = {"file": rel, "label": label}
        if rel in LOCKED:
            rows.append({**base, "status": "locked", "reason": LOCKED[rel]})
            continue
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            rows.append({**base, "status": "missing"})
            continue
        ent = entries.get(rel)
        if not isinstance(ent, dict) or "src_sha1" not in ent or "artifact_sha1" not in ent:
            rows.append({**base, "status": "unstamped"})
            continue
        if _sha1_normalized(path) != ent["artifact_sha1"]:
            rows.append({**base, "status": "modified", "stamped_at": ent.get("stamped_at")})
            continue
        cur = snapshot(patterns, root)
        if fingerprint(cur) != ent["src_sha1"]:
            recorded = ent.get("files") or {}
            changed = sorted(k for k in set(recorded) | set(cur) if recorded.get(k) != cur.get(k))
            rows.append({**base, "status": "stale", "stamped_at": ent.get("stamped_at"),
                         "changed": changed})
            continue
        rows.append({**base, "status": "fresh", "stamped_at": ent.get("stamped_at")})
    return rows


def has_blocking(rows: list[dict]) -> bool:
    """是否有阻塞状态（stale / missing / modified / unstamped）。"""
    return any(r["status"] in BLOCKING for r in rows)


def declared_pending(root: str = ROOT, manifest: str | None = None) -> set[str]:
    """清单顶层 pending_rerun.entries 声明的「待重跑」产物。

    外部依赖不可用（例如模型余额不足）时评估无法重跑，产物只能保持旧版本；这类条目由清单
    显式登记，供发布模式（--allow-pending）放行。状态判定不变：未登记的阻塞状态照样阻塞。
    """
    return _pending_entries(_read_manifest_doc(_manifest_path(root, manifest)))


def _fmt(iso: str | None) -> str:
    return iso.replace("T", " ")[:16] if iso else "—"


def render(rows: list[dict]) -> str:
    out = ["| 证据 | 用途 | 盖戳时间 | 判定 |",
           "| --- | --- | --- | --- |"]
    for r in rows:
        st = r["status"]
        if st == "fresh":
            verdict = "新鲜"
        elif st == "locked":
            verdict = "锁定基线（不重跑）"
        elif st == "missing":
            verdict = "**缺失**"
        elif st == "unstamped":
            verdict = "**未盖戳**（跑 `--stamp`）"
        elif st == "modified":
            verdict = "**产物已改动**（与盖戳时哈希不符，需重盖戳）"
        else:  # stale
            verdict = "**过期**（依赖源码已变：%d 个文件）" % len(r.get("changed") or [])
        out.append("| `%s` | %s | %s | %s |" % (
            r["file"], r["label"], _fmt(r.get("stamped_at")), verdict))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="检查评估产物是否覆盖当前代码（内容哈希判据）")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--stamp", action="store_true",
                   help="盖戳：记录当前源码指纹与产物哈希（评估批全部跑完后执行）")
    g.add_argument("--allow-pending", action="store_true",
                   help="发布模式：已登记在清单 pending_rerun 的阻塞状态不计入退出码（状态判定不变）")
    ap.add_argument("--quiet", action="store_true", help="只返回退出码，不打印表格")
    args = ap.parse_args(argv)

    if args.stamp:
        res = stamp()
        print("已盖戳 %d 条 / 锁定 %d 条 → %s" % (res["stamped"], res["locked"], res["path"]))
        if res["skipped_pending"]:
            print("已登记为待重跑、本次不盖戳 %d 条：%s"
                  % (len(res["skipped_pending"]), "、".join(res["skipped_pending"])))
        if res["preserved_keys"]:
            print("已保留清单中的未知顶层键：%s" % "、".join(res["preserved_keys"]))
        print("注意：盖戳只记录「此刻」的源码指纹与产物哈希，不等于重跑评估；应在评估批全部跑完后执行。")
        return 0

    rows = check()
    counts = {k: sum(1 for r in rows if r["status"] == k)
              for k in ("fresh", "locked", "stale", "missing", "unstamped", "modified")}
    if not args.quiet:
        print(render(rows))
        print()
        print("新鲜 %d / 锁定基线 %d / 过期 %d / 缺失 %d / 未盖戳 %d / 产物改动 %d（共 %d）" % (
            counts["fresh"], counts["locked"], counts["stale"], counts["missing"],
            counts["unstamped"], counts["modified"], len(rows)))
        if counts["stale"]:
            print("过期清单：")
            for r in rows:
                if r["status"] != "stale":
                    continue
                changed = r.get("changed") or []
                shown = "、".join(changed[:6]) + ("… 等" if len(changed) > 6 else "")
                print("  - %s（%s；依赖源码已变：%s）" % (r["file"], r["label"], shown or "—"))
        if counts["missing"] or counts["unstamped"] or counts["modified"]:
            print("需处理：")
            for r in rows:
                if r["status"] in ("missing", "unstamped", "modified"):
                    print("  - %s（%s）：%s" % (r["file"], r["label"], r["status"]))
        print()
        print("判据：盖戳时记录的依赖源码内容指纹（SHA1，CRLF 归一为 LF）必须等于当前指纹，"
              "且产物内容与盖戳时一致；不读 mtime，新克隆/换机器结论一致。"
              "锁定基线不参与判定；改到无关代码仍会标过期（保守）。")
    blocking = [r for r in rows if r["status"] in BLOCKING]
    allowed = declared_pending() if args.allow_pending else set()
    undeclared = [r for r in blocking if r["file"] not in allowed]
    if args.allow_pending and not args.quiet:
        declared = [r for r in blocking if r["file"] in allowed]
        if declared:
            print("发布模式（--allow-pending）：%d 项阻塞状态已登记为待重跑，不计入退出码：%s"
                  % (len(declared), "、".join(r["file"] for r in declared)))
        else:
            print("发布模式（--allow-pending）：无已登记的待重跑项。")
        if undeclared:
            print("未登记的阻塞状态仍会阻塞：%s" % "、".join(r["file"] for r in undeclared))
    return 0 if not undeclared else 1


if __name__ == "__main__":
    raise SystemExit(main())
