# -*- coding: utf-8 -*-
"""证据清单、源码指纹与「生成时侧车」（#76 阶段 ②，B-minimal）。

一份证据产物要证明「由当前源码产出」，需要两样东西：

1. **门禁清单** `evals/evidence_manifest.json`：`--stamp` 记录此刻的依赖源码指纹与产物哈希；
2. **生成时侧车** `<artifact>.run.json`：写出产物的脚本在**同一时刻**记录依赖源码指纹、
   产物哈希、模型与工具版本。

`--stamp` 只记录「盖戳那一刻」，不能证明产物是当时源码产出的——先改源码、不重跑评估、
直接盖戳会得到新鲜的假象。侧车与门禁共用本模块的依赖模式、快照与指纹实现，保证两处口径一致：
改源码只盖戳 → 侧车 `src_sha1` 仍指向旧源码 → 门禁仍判 stale。
产物内部不新增时间戳字段，避免同一评估重跑产生字节差异（76-7）。
"""
from __future__ import annotations

import glob
import hashlib
import importlib.metadata
import json
import os
import platform
from datetime import datetime
from typing import Mapping

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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

SIDECAR_SUFFIX = ".run.json"
SIDECAR_SCHEMA = 1


# ---------------------------------------------------------------- 哈希

def sha1_normalized(path: str) -> str:
    """内容 SHA1；CRLF 归一为 LF，使 Windows（autocrlf）与 Linux 检出得到同一哈希。"""
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha1(data).hexdigest()


def glob_files(patterns: tuple[str, ...], root: str = ROOT) -> list[str]:
    seen: set[str] = set()
    for pat in patterns:
        for path in glob.glob(os.path.join(root, pat), recursive=True):
            if os.path.isfile(path):
                seen.add(os.path.relpath(path, root).replace(os.sep, "/"))
    return sorted(seen)


def snapshot(patterns: tuple[str, ...], root: str = ROOT) -> dict[str, str]:
    """依赖源码的文件级快照：{相对路径: 内容 SHA1}。"""
    return {rel: sha1_normalized(os.path.join(root, rel)) for rel in glob_files(patterns, root)}


def fingerprint(files: Mapping[str, str]) -> str:
    """把文件级快照汇总成一个指纹（对排序后的 `路径\\0sha1\\n` 取 SHA1）。"""
    payload = "".join(f"{rel}\0{files[rel]}\n" for rel in sorted(files))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def lookup_patterns(rel: str) -> tuple[str, ...] | None:
    """按证据相对路径查它登记的依赖模式；未登记返回 None（如 `--out` 指向临时路径）。"""
    rel = rel.replace("\\", "/")
    for r, pats, _ in EVIDENCE:
        if r == rel:
            return pats
    return None


def patterns_for(rel: str) -> tuple[str, ...]:
    """同 lookup_patterns，但未登记直接抛 KeyError（供显式口径的调用方）。"""
    pats = lookup_patterns(rel)
    if pats is None:
        raise KeyError("未在 EVIDENCE 登记的证据产物：%s" % rel.replace("\\", "/"))
    return pats


# ---------------------------------------------------------------- 生成时侧车

def sidecar_path(artifact_path: str) -> str:
    return artifact_path + SIDECAR_SUFFIX


def tool_versions(root: str | None = None) -> dict:
    """生成时工具版本（解释器 + 关键依赖 + pyproject 版本），用于审计；不参与新鲜判定。"""
    out: dict = {"python": platform.python_version()}
    for dist in ("numpy", "pandas", "scipy", "statsmodels", "plotly"):
        try:
            out[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist] = None
    # mtsa 版本取自源码树 pyproject.toml（不读已安装的 dist-info：旧克隆的 editable 元数据可能过期）
    out["mtsa"] = None
    try:
        with open(os.path.join(root or ROOT, "pyproject.toml"), encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("version") and "=" in line:
                    out["mtsa"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    except OSError:
        pass
    return out


def write_sidecar(artifact_path: str, *, root: str | None = None,
                  patterns: tuple[str, ...] | None = None, model: str | None = None,
                  generated_at: str | None = None) -> dict | None:
    """在产物旁边写生成时侧车 `<artifact>.run.json`。

    必须在**写出产物之后、同一评估进程内**调用：`src_sha1` 是此刻依赖源码的指纹，
    `artifact_sha1` 是刚写出的产物内容哈希。`patterns` 缺省按 EVIDENCE 登记查表；
    产物不在 EVIDENCE（例如 `--out` 指向仓库外临时路径）则不写侧车并返回 None——
    门禁只核对清单里登记的证据，未登记产物不必有侧车。
    """
    root_abs = os.path.abspath(root or ROOT)
    artifact_abs = os.path.abspath(artifact_path)
    rel = os.path.relpath(artifact_abs, root_abs).replace(os.sep, "/")
    if patterns is None:
        pats = lookup_patterns(rel)
        if pats is None:
            return None
    else:
        pats = tuple(patterns)
    files = snapshot(pats, root_abs)
    doc = {
        "schema": SIDECAR_SCHEMA,
        "artifact": rel,
        "deps": list(pats),
        "generated_at": generated_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "src_sha1": fingerprint(files),
        "artifact_sha1": sha1_normalized(artifact_abs),
        "model": model,
        "tool_versions": tool_versions(root_abs),
    }
    out = sidecar_path(artifact_abs)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, sort_keys=True, indent=1)
        f.write("\n")
    return doc


def read_sidecar(artifact_path: str) -> dict | None:
    """读侧车；不存在或不是 JSON 对象返回 None（由 check 判为未验证）。"""
    p = sidecar_path(artifact_path)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None
