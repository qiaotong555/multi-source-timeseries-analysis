# -*- coding: utf-8 -*-
"""导入期数据校验的接入（#76 阶段 ③，验收 76-1 的 --strict 部分）。

`tests/test_datacheck.py` 测判据本身；这里测**导入器真的调用了判据**，并且：
- 默认模式只标记并落盘，**不改变输出数据**（重放必须逐格等于既有夹具）；
- `--strict` 拒绝写出（不留半成品 CSV / meta），退出码非 0；
- meta 里的违规明细可复核（类别、公司、期间、幅度、阈值）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "import_financials.py")
RAW_AV = os.path.join(ROOT, "data", "raw", "av")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(RAW_AV) or not os.listdir(RAW_AV),
    reason="需要本地 data/raw/av 原始 JSON（gitignore，不随仓库分发）")


def _run(out_csv: str, *extra: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    return subprocess.run(
        [sys.executable, SCRIPT, "--input-dir", RAW_AV, "--out", out_csv,
         "--as-of", "2026-12-19", *extra],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")


def test_default_mode_marks_violations_without_changing_data(tmp_path):
    """默认模式：输出 CSV 与既有夹具逐格相同，违规只写进 meta。"""
    out = str(tmp_path / "recheck.csv")
    proc = _run(out)
    assert proc.returncode == 0, proc.stderr[-500:]
    assert "数据校验：" in proc.stdout

    produced = pd.read_csv(out, encoding="utf-8-sig")
    v2 = pd.read_csv(os.path.join(ROOT, "fixtures", "financial_av_v2.csv"), encoding="utf-8-sig")
    syms = sorted(produced.symbol.unique())
    expected = v2[v2.symbol.isin(syms)].sort_values(["symbol", "period"]).reset_index(drop=True)
    actual = produced.sort_values(["symbol", "period"]).reset_index(drop=True)
    assert list(actual.columns) == list(expected.columns)
    assert actual.equals(expected), "导入期校验不得改动数据"

    meta = json.loads((tmp_path / "recheck_meta.json").read_text(encoding="utf-8"))
    dc = meta["datacheck"]
    assert dc["params"] == {"identity_tol": 0.01, "jump_factor": 5.0, "as_of": "2026-12-19"}
    assert dc["n_violations"] == sum(dc["counts"].values())
    assert dc["n_violations"] > 0
    # 明细可复核：每条都有类别、公司、期间、说明
    for v in dc["violations"]:
        assert set(v) == {"kind", "symbol", "period", "detail", "value", "threshold"}
        assert v["symbol"] and v["period"] and v["detail"]
    # 已知事实：HD/LOW 负权益
    assert set(dc["by_symbol"].get("HD", {})) & {"negative_equity"}
    assert set(dc["by_symbol"].get("LOW", {})) & {"negative_equity"}


def test_strict_mode_refuses_to_write_and_exits_nonzero(tmp_path):
    """`--strict` 下有违规就拒绝：退出码非 0，且不留 CSV / meta 半成品。"""
    out = str(tmp_path / "strict.csv")
    proc = _run(out, "--strict")
    assert proc.returncode == 3
    assert "拒绝写出" in proc.stderr
    assert not os.path.exists(out)
    assert not os.path.exists(str(tmp_path / "strict_meta.json"))


def test_strict_threshold_is_a_parameter(tmp_path):
    """阈值是参数：把恒等式容差放宽到 100% 后只剩负权益与净利>收入，仍非零退出。

    锁住「阈值可调」这件事——写死阈值会让「拒绝」变成不可审计的黑箱。
    """
    out = str(tmp_path / "loose.csv")
    proc = _run(out, "--strict", "--identity-tol", "1.0")
    assert proc.returncode == 3
    assert "恒等式 0" in proc.stdout
