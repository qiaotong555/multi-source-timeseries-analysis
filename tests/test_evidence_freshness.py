# -*- coding: utf-8 -*-
"""证据时效检查器的判据本身要被测住（2026-12-19 起为内容哈希口径）。

判据一句话：**盖戳时记录的依赖源码指纹 == 当前依赖源码指纹，且产物字节未变**。
旧判据是 mtime 比较，新克隆 / 交接包解压后 mtime 被重置，实测 18 项全判过期——
所以判据必须只看内容。方向仍是「宁多报、不漏报」：依赖里任一文件变了就标过期。
"""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evidence_freshness.py"
_spec = importlib.util.spec_from_file_location("evidence_freshness", _PATH)
EF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EF)

EV = [("evals/e.json", ("src/*.py",), "测试用")]


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _setup(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "a.py", b"alpha\n")
    _write(tmp_path / "evals" / "e.json", b'{"ok": true}\n')


def _check(tmp_path: Path) -> dict:
    return EF.check(EV, root=str(tmp_path))[0]


def test_stamped_and_unchanged_is_fresh_regardless_of_mtime(tmp_path):
    """H1+H2：盖戳后不管 mtime 谁新谁旧、行尾换成 CRLF，内容没变就是新鲜。"""
    _setup(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    assert _check(tmp_path)["status"] == "fresh"
    now = time.time()
    # 源码 mtime 比产物晚 10 小时（旧判据必判过期）
    os.utime(tmp_path / "src" / "a.py", (now + 36000, now + 36000))
    os.utime(tmp_path / "evals" / "e.json", (now - 36000, now - 36000))
    assert _check(tmp_path)["status"] == "fresh"
    # 同内容换成 CRLF 行尾（Windows autocrlf 检出的情形）仍是新鲜
    _write(tmp_path / "src" / "a.py", b"alpha\r\n")
    _write(tmp_path / "evals" / "e.json", b'{"ok": true}\r\n')
    assert _check(tmp_path)["status"] == "fresh"


def test_source_change_after_stamp_is_stale_and_names_changed_file(tmp_path):
    """H3：依赖源码内容变化 / 新增文件 → 过期，并指出是哪个文件。"""
    _setup(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    _write(tmp_path / "src" / "a.py", b"beta\n")
    row = _check(tmp_path)
    assert row["status"] == "stale"
    assert row["changed"] == ["src/a.py"]
    EF.stamp(EV, root=str(tmp_path))
    _write(tmp_path / "src" / "b.py", b"new file\n")
    row = _check(tmp_path)
    assert row["status"] == "stale"
    assert row["changed"] == ["src/b.py"]


def test_artifact_modified_after_stamp_is_flagged(tmp_path):
    """H4：产物内容被手动改动且没重盖戳 → modified（不当作新鲜，也不当作源码过期）。"""
    _setup(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    _write(tmp_path / "evals" / "e.json", b'{"ok": false}\n')
    row = _check(tmp_path)
    assert row["status"] == "modified"
    assert EF.has_blocking([row])


def test_missing_and_unstamped_evidence_are_reported_not_silently_skipped(tmp_path):
    """H4：缺产物 → missing；有产物但清单里没有 → unstamped；都阻塞退出码。"""
    _setup(tmp_path)
    assert _check(tmp_path)["status"] == "unstamped"
    EF.stamp(EV, root=str(tmp_path))
    assert _check(tmp_path)["status"] == "fresh"
    os.remove(tmp_path / "evals" / "e.json")
    row = _check(tmp_path)
    assert row["status"] == "missing"
    assert EF.has_blocking([row])


def test_locked_baseline_is_not_blocking(tmp_path):
    """H5：锁定基线（不重跑的阶段基线）判 locked，不阻塞退出码。"""
    rel = "evals/real_data_results.json"
    _write(tmp_path / rel, b'{"generated_at": "2026-10-24T14:23:33"}\n')
    rows = EF.check([(rel, ("src/*.py",), "真实数据 14 项验收")], root=str(tmp_path))
    assert rows[0]["status"] == "locked"
    assert rows[0]["reason"] == EF.LOCKED[rel]
    assert not EF.has_blocking(rows)


def test_render_flags_each_status():
    rows = [
        {"file": "a.json", "label": "甲", "status": "fresh", "stamped_at": "2026-12-19T21:50:00+08:00"},
        {"file": "b.json", "label": "乙", "status": "stale", "changed": ["src/a.py"]},
        {"file": "c.json", "label": "丙", "status": "locked", "reason": "r"},
        {"file": "d.json", "label": "丁", "status": "missing"},
        {"file": "e.json", "label": "戊", "status": "modified"},
        {"file": "f.json", "label": "己", "status": "unstamped"},
    ]
    text = EF.render(rows)
    assert "新鲜" in text and "**过期**" in text and "锁定基线" in text
    assert "**缺失**" in text and "**产物已改动**" in text and "**未盖戳**" in text
    assert "a.json" in text and "f.json" in text


def test_repo_manifest_covers_evidence():
    """H5 仓库态：清单覆盖全部 18 项；非锁定 14 项新鲜、4 项锁定、无阻塞状态。"""
    listed = {rel for rel, _, _ in EF.EVIDENCE}
    for must in ("evals/test_logs/summary.json",
                 "evals/robustness_results.json",
                 "evals/conclusion_gate_v2_results.json",
                 "evals/eval_results.json",
                 "evals/real_data_results.json",
                 "evals/forecast_results.json",
                 "evals/agent_stock_results.json",
                 "evals/mode_compare_results.json"):
        assert must in listed, must
    rows = EF.check()
    status = {r["file"]: r["status"] for r in rows}
    assert len(rows) == len(listed) == 18
    assert {k for k, v in status.items() if v == "locked"} == set(EF.LOCKED)
    assert {k for k, v in status.items() if v == "fresh"} == listed - set(EF.LOCKED)
    assert not EF.has_blocking(rows)
