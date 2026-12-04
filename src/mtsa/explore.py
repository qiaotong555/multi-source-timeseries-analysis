# -*- coding: utf-8 -*-
"""探索性分析：模型写代码，但代码必须落盘、过闸、隔离执行、二次复算。

为什么单开一条通道
------------------
固定流水线回答的是「这十二项查了什么」，遇到没覆盖的问题只能拒答。探索通道让模型
针对具体问题写一段分析代码，补上这一类空白。但它**不能**进默认路径：
同输入两次运行可能得到不同代码，一旦混进 22 项指标，「重复运行一致率 1.000」
立刻失真。因此这里的所有产物都单独存放，并在报告里标注「非默认路径」。

四道闸门
--------
1. **落盘**：代码原样写入 `explore/explore_001.py`，附输入 sha1 与脚本 sha1；
2. **静态校验**：AST 只允许计算类节点，禁止 import / 文件 IO / 网络 / 双下划线属性；
3. **隔离执行**：子进程 + 独立临时目录 + 超时；**这是进程级隔离，不是安全边界**——
   本机没有容器运行时，真正的恶意代码挡不住，只能挡「模型写出乱删文件的代码」；
4. **二次复算**：同一脚本跑两次，`metrics` 与 `tables` 必须逐字节一致才允许进报告。

产物契约
--------
`analyze(df)` 返回 `{"summary": str, "metrics": {name: number}, "tables": {name: rows}}`。
`df` 的索引是时间列（若原数据有时间列），列名与清洗后数据一致。
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Callable, Optional

import pandas as pd

from .llm_client import LLMError, client_from_env

MAX_CODE_CHARS = 8000
MAX_CODE_LINES = 120
MAX_METRICS = 20
MAX_TABLES = 3
MAX_TABLE_ROWS = 20
MAX_TABLE_COLS = 8
MAX_SUMMARY_CHARS = 2000
DEFAULT_TIMEOUT_S = 20.0

# 只允许这些名字出现在生成代码里。pandas / numpy / stats / math / datetime 由
# 运行器预注入，所以代码本身不需要 import——禁掉 import 才能堵住大部分逃逸路径。
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help",
    "memoryview", "object", "type", "super", "property", "staticmethod", "classmethod",
}
# 写文件 / 起进程 / 改环境的方法。字符串的 replace、Series 的 replace 不在此列。
BANNED_ATTRS = {
    # 读文件与写文件一样危险：df 已经给了，代码没有理由再读盘。
    "read_csv", "read_pickle", "read_json", "read_excel", "read_sql", "read_parquet",
    "read_html", "read_xml", "read_clipboard", "read_table", "read_fwf", "read_feather",
    "load", "loadtxt", "genfromtxt", "fromfile", "memmap", "HDFStore", "eval",
    "to_csv", "to_pickle", "to_excel", "to_sql", "to_json", "to_html", "to_parquet",
    "to_feather", "to_hdf", "to_clipboard", "to_markdown", "to_xml", "to_stata",
    "system", "popen", "remove", "unlink", "rmdir", "rmtree", "chmod",
    "kill", "fork", "spawn", "socket", "connect", "urlopen", "request",
    # 注意：不要禁 `rename` / `replace`。它们是 pandas 的常用列操作，
    # 禁掉会把正常代码打成「危险代码」——第一版就踩了这个坑。

}
ALLOWED_TOP = (ast.FunctionDef, ast.Expr)

SYSTEM_PROMPT = """你是时序数据分析助手。用户会给出数据摘要和一个具体问题，你要写一段 Python 代码回答它。

只输出一个 JSON 对象，格式：
{"code": "def analyze(df):\\n    ...", "rationale": "一句话说明思路"}

代码必须满足：
1. 只定义一个函数 `def analyze(df):`，返回 {"summary": str, "metrics": {名称: 数值}, "tables": {名称: [行字典]}}；
2. 不要 import，不要读写文件，不要联网；运行器已预注入 pd（pandas）、np（numpy）、stats（scipy.stats）、math、datetime；
3. `df` 的索引是时间列（若数据有时间列），列名与给定摘要一致；
4. metrics 不超过 20 个，tables 不超过 3 张、每张不超过 20 行 8 列；
5. summary 用中文写「读数 → 含义 → 边界」三段，不超过 500 字；不要编造数字，所有数值必须由代码算出；
6. 代码不超过 120 行。

不要输出除 JSON 以外的任何文字。"""


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _strip_fences(code: str) -> str:
    text = code.strip()
    m = re.match(r"^```(?:python)?\s*\n(.*?)\n```$", text, re.S)
    return m.group(1).strip() if m else text


def static_check(code: str) -> list[str]:
    """返回拒绝理由；空列表表示通过。只做静态检查，不执行。"""
    reasons: list[str] = []
    if not code.strip():
        return ["代码为空"]
    if len(code) > MAX_CODE_CHARS:
        reasons.append(f"代码超过 {MAX_CODE_CHARS} 字符")
    if len(code.splitlines()) > MAX_CODE_LINES:
        reasons.append(f"代码超过 {MAX_CODE_LINES} 行")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"语法错误：{exc.msg}（第 {exc.lineno} 行）"]

    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    others = [n for n in tree.body if not isinstance(n, ALLOWED_TOP)]
    if others:
        reasons.append("顶层只允许函数定义（不允许 import / 赋值 / 调用）")
    if len(funcs) != 1 or funcs[0].name != "analyze":
        reasons.append("必须且只能定义 `def analyze(df):`")
    elif len(funcs[0].args.args) != 1:
        reasons.append("`analyze` 只接收一个参数（df）")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            reasons.append("禁止 import")
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            reasons.append("禁止 with（文件/上下文操作）")
        elif isinstance(node, (ast.ClassDef, ast.Lambda)):
            reasons.append("禁止定义类或 lambda")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            reasons.append(f"禁止使用 `{node.id}`")
        elif isinstance(node, ast.Name) and node.id.startswith("_"):
            # `__builtins__` / `_` 这类名字可以用来绕开名字黑名单。
            reasons.append(f"禁止使用下划线开头的名字 `{node.id}`")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                reasons.append(f"禁止访问双下划线/私有属性 `{node.attr}`")
            elif node.attr in BANNED_ATTRS:
                reasons.append(f"禁止调用 `{node.attr}`")
    # 去重但保持顺序
    seen: set[str] = set()
    out: list[str] = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out[:8]


def _json_default(obj: Any) -> Any:
    try:
        return obj.item()          # numpy 标量
    except Exception:              # noqa: BLE001
        return str(obj)


_RUNNER = '''# -*- coding: utf-8 -*-
import json, sys, math, datetime
import pandas as pd
import numpy as np
from scipy import stats

def _default(o):
    try:
        return o.item()
    except Exception:
        return str(o)

CSV = sys.argv[1]
df = pd.read_csv(CSV)
if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.set_index("timestamp")

{code}

try:
    out = analyze(df)
    payload = json.dumps(out, ensure_ascii=True, default=_default)
    print("__EXPLORE_JSON__")
    print(payload)
except Exception as exc:
    print("__EXPLORE_ERROR__")
    print(json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)}, ensure_ascii=True))
'''


def _run_once(code: str, frame: pd.DataFrame, workdir: str,
              timeout_s: float) -> dict[str, Any]:
    os.makedirs(workdir, exist_ok=True)
    csv_path = os.path.join(workdir, "input.csv")
    frame.to_csv(csv_path, index=True, index_label="timestamp")
    runner = os.path.join(workdir, "runner.py")
    with open(runner, "w", encoding="utf-8") as fh:
        fh.write(_RUNNER.replace("{code}", code))
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    t0 = time.monotonic()
    try:
        proc = subprocess.run([sys.executable, "-I", runner, csv_path],
                              cwd=workdir, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"执行超过 {timeout_s:.0f} 秒", "stderr": ""}
    elapsed = round(time.monotonic() - t0, 2)
    out = proc.stdout or ""
    if "__EXPLORE_ERROR__" in out:
        tail = out.split("__EXPLORE_ERROR__", 1)[1].strip()
        try:
            err = json.loads(tail.splitlines()[0]).get("error", "未知错误")
        except Exception:          # noqa: BLE001
            err = tail[:300]
        return {"ok": False, "error": err, "stderr": (proc.stderr or "")[-800:],
                "duration_s": elapsed}
    if "__EXPLORE_JSON__" not in out:
        return {"ok": False,
                "error": "代码没有返回结果（缺少输出标记）",
                "stderr": (proc.stderr or "")[-800:], "duration_s": elapsed}
    payload = out.split("__EXPLORE_JSON__", 1)[1].strip()
    try:
        data = json.loads(payload.splitlines()[0])
    except Exception as exc:       # noqa: BLE001
        return {"ok": False, "error": f"结果不是合法 JSON：{exc}",
                "stderr": (proc.stderr or "")[-800:], "duration_s": elapsed}
    return {"ok": True, "data": data, "duration_s": elapsed,
            "stderr": (proc.stderr or "")[-800:]}


def _normalize(payload: Any) -> dict[str, Any]:
    """校验并裁剪模型返回的载荷；不合法就抛 ValueError。"""
    if not isinstance(payload, dict):
        raise ValueError("analyze 必须返回 dict")
    summary = payload.get("summary") or ""
    if not isinstance(summary, str):
        raise ValueError("summary 必须是字符串")
    summary = summary.strip()[:MAX_SUMMARY_CHARS]

    metrics_in = payload.get("metrics") or {}
    if not isinstance(metrics_in, dict):
        raise ValueError("metrics 必须是字典")
    metrics: dict[str, Any] = {}
    for k, v in list(metrics_in.items())[:MAX_METRICS]:
        # 允许字符串：模型常把「最低时刻」「最相关列」放进 metrics。
        # 拒绝它们会让整段分析白跑；这类值同样是代码算出来的，只是不是数值。
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError(f"metrics[{k}] 不是标量")
        if isinstance(v, str):
            metrics[str(k)] = v[:200]
        else:
            # 整数保持整数：计数写成 2876.0 会让读者以为是浮点测量值。
            metrics[str(k)] = v if isinstance(v, int) else float(v)

    tables_in = payload.get("tables") or {}
    if not isinstance(tables_in, dict):
        raise ValueError("tables 必须是字典")
    tables: dict[str, list[dict[str, Any]]] = {}
    for name, rows in list(tables_in.items())[:MAX_TABLES]:
        if not isinstance(rows, list):
            raise ValueError(f"tables[{name}] 必须是行列表")
        clean_rows: list[dict[str, Any]] = []
        for row in rows[:MAX_TABLE_ROWS]:
            if not isinstance(row, dict):
                raise ValueError(f"tables[{name}] 的行必须是字典")
            clean_rows.append({str(k): v for k, v in list(row.items())[:MAX_TABLE_COLS]})
        tables[str(name)] = clean_rows
    return {"summary": summary, "metrics": metrics, "tables": tables}


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=_json_default)


def _dataset_digest(frame: pd.DataFrame) -> str:
    try:
        return hashlib.sha1(pd.util.hash_pandas_object(frame, index=True)
                            .values.tobytes()).hexdigest()
    except Exception:                  # noqa: BLE001  混合类型哈希失败不影响主流程
        return ""


def build_user_prompt(frame: pd.DataFrame, question: str) -> str:
    head = frame.head(3).reset_index()
    head.columns = [str(c) for c in head.columns]
    lines = [
        f"问题：{question}",
        f"数据规模：{len(frame)} 行 × {len(frame.columns)} 列",
        "列（名称: 类型, 缺失数）：",
    ]
    for col in frame.columns:
        lines.append(f"- {col}: {frame[col].dtype}, {int(frame[col].isna().sum())}")
    if isinstance(frame.index, pd.DatetimeIndex) and len(frame):
        lines.append(f"时间范围：{frame.index.min()} ~ {frame.index.max()}")
    lines.append("前 3 行（CSV，时间列已作为索引）：")
    lines.append(head.to_csv(index=False).strip())
    return "\n".join(lines)


def generate_code(client: Any, frame: pd.DataFrame, question: str) -> str:
    resp = client.chat_json(SYSTEM_PROMPT, build_user_prompt(frame, question))
    code = resp.get("code")
    if not isinstance(code, str) or not code.strip():
        raise LLMError("模型没有返回 code 字段")
    return _strip_fences(code)


def run_explore(frame: pd.DataFrame, question: str, outdir: str,
                generate: Optional[Callable[[pd.DataFrame, str], str]] = None,
                timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """执行一次探索分析。永不抛异常：失败写进返回值。"""
    t0 = time.monotonic()
    exp_dir = os.path.join(outdir, "explore")
    os.makedirs(exp_dir, exist_ok=True)
    base = {
        "question": question,
        "policy": "进程级隔离，非安全边界；脚本已落盘；不参与 22 项指标",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    def fail(code: str, message: str, **extra: Any) -> dict[str, Any]:
        return {**base, "status": "failed", "error": {"code": code,
                                                      "message": message},
                **extra, "duration_s": round(time.monotonic() - t0, 2)}

    if frame is None or frame.empty:
        return fail("EXPLORE_EMPTY_DATA", "清洗后没有数据，无法探索")

    try:
        if generate is None:
            client = client_from_env()
            if client is None:
                return fail("EXPLORE_UNAVAILABLE",
                            "未配置模型（MTSA_LLM_BASE_URL / MODEL / API_KEY），"
                            "探索通道需要模型写代码")
            code = generate_code(client, frame, question)
        else:
            code = _strip_fences(generate(frame, question))
    except LLMError as exc:
        return fail("EXPLORE_LLM_FAILED", f"模型调用失败：{exc}")
    except Exception as exc:       # noqa: BLE001
        return fail("EXPLORE_LLM_FAILED", f"{type(exc).__name__}: {exc}")

    code_path = os.path.join(exp_dir, "explore_001.py")
    reasons = static_check(code)
    if reasons:
        with open(os.path.join(exp_dir, "explore_001.rejected.py"), "w",
                  encoding="utf-8") as fh:
            fh.write(code)
        return fail("EXPLORE_REJECTED", "；".join(reasons),
                    rejected_script="explore/explore_001.rejected.py")
    with open(code_path, "w", encoding="utf-8") as fh:
        fh.write(code)

    try:
        run_a = _run_once(code, frame, os.path.join(exp_dir, "_work_a"), timeout_s)
    except Exception as exc:           # noqa: BLE001
        return fail("EXPLORE_RUNTIME_ERROR", f"{type(exc).__name__}: {exc}",
                    script="explore/explore_001.py")
    if not run_a.get("ok"):
        return fail("EXPLORE_RUNTIME_ERROR", run_a.get("error", "未知错误"),
                    stderr=run_a.get("stderr", ""), script="explore/explore_001.py")
    try:
        norm_a = _normalize(run_a["data"])
    except ValueError as exc:
        return fail("EXPLORE_BAD_OUTPUT", str(exc), script="explore/explore_001.py")

    try:
        run_b = _run_once(code, frame, os.path.join(exp_dir, "_work_b"), timeout_s)
    except Exception as exc:           # noqa: BLE001
        return fail("EXPLORE_RUNTIME_ERROR", f"第二次执行异常：{type(exc).__name__}: {exc}",
                    script="explore/explore_001.py")
    if not run_b.get("ok"):
        return fail("EXPLORE_RUNTIME_ERROR", "第二次执行失败：" + run_b.get("error", ""),
                    stderr=run_b.get("stderr", ""), script="explore/explore_001.py")
    norm_b = _normalize(run_b["data"])
    replay_match = _canonical({"metrics": norm_a["metrics"], "tables": norm_a["tables"]}) == \
        _canonical({"metrics": norm_b["metrics"], "tables": norm_b["tables"]})

    meta = {
        **base,
        "status": "ok" if replay_match else "rejected",
        "script": "explore/explore_001.py",
        "script_sha1": _sha1_text(code),
        "input_sha1": _dataset_digest(frame),
        "replay_match": replay_match,
        "duration_s": round(time.monotonic() - t0, 2),
        "summary": norm_a["summary"],
        "metrics": norm_a["metrics"],
        "tables": norm_a["tables"],
        "policy_detail": "同一脚本执行两次；metrics/tables 逐字节一致才视为通过",
    }
    if not replay_match:
        meta["error"] = {"code": "EXPLORE_UNSTABLE",
                         "message": "两次执行结果不一致，已拒绝写入报告"}
        meta["diff_hint"] = {
            "run_a": _canonical({"metrics": norm_a["metrics"], "tables": norm_a["tables"]})[:600],
            "run_b": _canonical({"metrics": norm_b["metrics"], "tables": norm_b["tables"]})[:600],
        }
    with open(os.path.join(exp_dir, "explore_001.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    meta["json_path"] = "explore/explore_001.json"
    return meta
