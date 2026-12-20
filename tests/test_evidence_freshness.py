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

from mtsa.evidence import SIDECAR_SCHEMA, write_sidecar as _write_sidecar  # noqa: E402

EV = [("evals/e.json", ("src/*.py",), "测试用")]


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _generate(tmp_path: Path) -> None:
    """模拟评估重跑：按当前源码重写产物旁的生成时侧车（#76 ②）。"""
    _write_sidecar(tmp_path / "evals" / "e.json", root=str(tmp_path),
                   patterns=("src/*.py",))


def _setup(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "a.py", b"alpha\n")
    _write(tmp_path / "evals" / "e.json", b'{"ok": true}\n')
    _generate(tmp_path)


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
    """H3 + 76-4：依赖源码变化 / 新增文件 → 过期，并指出是哪个文件。

    改源码后**只盖戳不重跑**也会 stale（生成时侧车指纹不符）；重写侧车 + 盖戳才转 fresh。
    """
    _setup(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    _write(tmp_path / "src" / "a.py", b"beta\n")
    row = _check(tmp_path)
    assert row["status"] == "stale"
    assert row["changed"] == ["src/a.py"]
    assert not row.get("only_stamped")

    EF.stamp(EV, root=str(tmp_path))            # 只盖戳，不重跑
    row = _check(tmp_path)
    assert row["status"] == "stale", "只盖戳不能把旧产物变成新鲜"
    assert row.get("only_stamped") is True
    assert EF.has_blocking([row])

    _generate(tmp_path)                         # 模拟重跑：按当前源码重写侧车
    EF.stamp(EV, root=str(tmp_path))
    assert _check(tmp_path)["status"] == "fresh"

    _write(tmp_path / "src" / "b.py", b"new file\n")
    row = _check(tmp_path)
    assert row["status"] == "stale"
    assert row["changed"] == ["src/b.py"]


def test_missing_sidecar_is_unverified_and_blocking(tmp_path):
    """76-4：有产物、有盖戳，但没有生成时侧车 → unverified（阻塞），不能算新鲜。"""
    _setup(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    assert _check(tmp_path)["status"] == "fresh"

    sidecar = tmp_path / "evals" / "e.json.run.json"
    assert sidecar.is_file()
    sidecar.unlink()
    row = _check(tmp_path)
    assert row["status"] == "unverified"
    assert EF.has_blocking([row])

    sidecar.write_text("{not json", encoding="utf-8")   # 损坏的侧车同样不算数
    assert _check(tmp_path)["status"] == "unverified"

    _generate(tmp_path)                         # 重写侧车后无需重盖戳（源码未变）
    assert _check(tmp_path)["status"] == "fresh"


def test_replaced_artifact_restamped_without_rerun_stays_stale(tmp_path):
    """76-4：产物被替换后只重盖戳 → 侧车 artifact_sha1 不符仍 stale；重写侧车才 fresh。"""
    _setup(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    _write(tmp_path / "evals" / "e.json", b'{"ok": false}\n')
    assert _check(tmp_path)["status"] == "modified"
    EF.stamp(EV, root=str(tmp_path))            # 只盖戳把清单更新到新产物
    row = _check(tmp_path)
    assert row["status"] == "stale" and row.get("only_stamped") is True
    _generate(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    assert _check(tmp_path)["status"] == "fresh"


def test_sidecar_fields_and_only_generated_at_differs(tmp_path):
    """76-4/76-7：侧车字段齐全、指纹可独立复算；两次生成仅 generated_at 不同。"""
    import json
    _setup(tmp_path)
    art = tmp_path / "evals" / "e.json"
    d1 = _write_sidecar(art, root=str(tmp_path), patterns=("src/*.py",),
                        model="deepseek-chat", generated_at="2026-12-20T13:00:00+08:00")
    d2 = _write_sidecar(art, root=str(tmp_path), patterns=("src/*.py",),
                        model="deepseek-chat", generated_at="2026-12-20T13:05:00+08:00")
    assert d1["schema"] == SIDECAR_SCHEMA
    for key in ("generated_at", "src_sha1", "artifact_sha1", "model", "tool_versions"):
        assert key in d1, key
    assert d1["model"] == "deepseek-chat"
    assert "python" in d1["tool_versions"]
    # 指纹独立复算
    files = EF.snapshot(("src/*.py",), str(tmp_path))
    assert d1["src_sha1"] == EF.fingerprint(files)
    assert d1["artifact_sha1"] == EF._sha1_normalized(str(art))
    assert {k: v for k, v in d1.items() if k != "generated_at"} == \
        {k: v for k, v in d2.items() if k != "generated_at"}
    # 侧车落盘为 <artifact>.run.json
    on_disk = json.loads((tmp_path / "evals" / "e.json.run.json").read_text(encoding="utf-8"))
    assert on_disk["generated_at"] == "2026-12-20T13:05:00+08:00"
    assert on_disk["src_sha1"] == d1["src_sha1"]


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
        {"file": "g.json", "label": "庚", "status": "unverified"},
        {"file": "h.json", "label": "辛", "status": "stale", "changed": [],
         "only_stamped": True},
    ]
    text = EF.render(rows)
    assert "新鲜" in text and "**过期**" in text and "锁定基线" in text
    assert "**缺失**" in text and "**产物已改动**" in text and "**未盖戳**" in text
    assert "**未验证**" in text and "仅盖戳" in text
    assert "a.json" in text and "f.json" in text and "g.json" in text


def _declared_pending() -> set[str]:
    """清单里显式登记的「待重跑」项（外部依赖不可用时用，例如模型余额不足）。

    没有登记时返回空集——此时判据与原来一样严：任何阻塞状态都会让本测试失败。
    """
    import json
    path = _PATH.resolve().parents[1] / "evals" / "evidence_manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    pending = (doc.get("pending_rerun") or {}).get("entries") or []
    return {str(x) for x in pending}


def test_declared_pending_reads_manifest_top_level(tmp_path):
    """H6：`pending_rerun.entries` 声明的条目可读出；没有清单 / 没有该段时为空集。"""
    import json
    assert EF.declared_pending(root=str(tmp_path)) == set()
    m = tmp_path / "evals" / "evidence_manifest.json"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"schema": 1, "entries": {},
                             "pending_rerun": {"entries": ["evals/a.json"]}}),
                 encoding="utf-8")
    assert EF.declared_pending(root=str(tmp_path)) == {"evals/a.json"}
    m.write_text(json.dumps({"schema": 1, "entries": {}}), encoding="utf-8")
    assert EF.declared_pending(root=str(tmp_path)) == set()


def test_allow_pending_only_forgives_declared_entries(monkeypatch):
    """H7：`--allow-pending` 只放过**已登记**的待重跑项；未登记的阻塞状态照样返回 1。

    状态判定不变：`rows` 里那一条仍是 `unstamped`，只是不计入退出码。
    """
    rows = [{"file": "evals/a.json", "label": "甲", "status": "unstamped"},
            {"file": "evals/b.json", "label": "乙", "status": "fresh"}]
    monkeypatch.setattr(EF, "check", lambda *a, **k: rows)
    monkeypatch.setattr(EF, "declared_pending", lambda *a, **k: {"evals/a.json"})
    assert EF.main(["--quiet"]) == 1                       # 默认严格：任何阻塞都失败
    assert EF.main(["--quiet", "--allow-pending"]) == 0    # 已登记项放行
    monkeypatch.setattr(EF, "declared_pending", lambda *a, **k: set())
    assert EF.main(["--quiet", "--allow-pending"]) == 1    # 未登记不放过
    assert rows[0]["status"] == "unstamped"                # 判定本身没被改


def test_stamp_preserves_unknown_top_level_keys(tmp_path):
    """76-5：盖戳保留清单里的未知顶层键（尤其 pending_rerun），不静默删除登记。

    旧实现重建清单时只写 schema/note/entries，任何一次 `--stamp` 都会把登记删掉。
    """
    import json
    _setup(tmp_path)
    EF.stamp(EV, root=str(tmp_path))
    m = tmp_path / "evals" / "evidence_manifest.json"
    doc = json.loads(m.read_text(encoding="utf-8"))
    doc["pending_rerun"] = {"entries": ["evals/other.json"], "reason": "外部依赖不可用"}
    doc["future_key"] = {"keep": "me"}
    m.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    res = EF.stamp(EV, root=str(tmp_path))
    after = json.loads(m.read_text(encoding="utf-8"))
    assert after["pending_rerun"] == {"entries": ["evals/other.json"], "reason": "外部依赖不可用"}
    assert after["future_key"] == {"keep": "me"}
    assert set(res["preserved_keys"]) == {"future_key", "pending_rerun"}
    assert EF.declared_pending(root=str(tmp_path)) == {"evals/other.json"}
    # 本次仍正常盖戳了未被登记的条目
    assert _check(tmp_path)["status"] == "fresh"


def test_stamp_does_not_stamp_declared_pending_entries(tmp_path):
    """76-5 配套：已登记「待重跑」的产物**不盖戳**——否则登记还在、门禁却转绿（假新鲜）。"""
    import json
    _setup(tmp_path)
    m = tmp_path / "evals" / "evidence_manifest.json"
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"schema": 1, "entries": {},
                             "pending_rerun": {"entries": ["evals/e.json"]}}),
                 encoding="utf-8")

    res = EF.stamp(EV, root=str(tmp_path))
    assert res["stamped"] == 0
    assert res["skipped_pending"] == ["evals/e.json"]
    doc = json.loads(m.read_text(encoding="utf-8"))
    assert "evals/e.json" not in doc["entries"]          # 没有被盖成 fresh
    assert doc["pending_rerun"]["entries"] == ["evals/e.json"]   # 登记仍在
    assert _check(tmp_path)["status"] == "unstamped"     # 判定不变：仍是阻塞状态


def test_repo_manifest_covers_evidence():
    """H5 仓库态：清单覆盖全部 20 项；除显式登记的「待重跑」项外全部新鲜，4 项锁定。

    登记了 pending_rerun 时，阻塞状态必须**恰好落在**登记的那几项里——不能借登记掩盖别的过期。
    """
    listed = {rel for rel, _, _ in EF.EVIDENCE}
    for must in ("evals/test_logs/summary.json",
                 "evals/robustness_results.json",
                 "evals/conclusion_gate_v2_results.json",
                 "evals/eval_results.json",
                 "evals/real_data_results.json",
                 "evals/forecast_results.json",
                 "evals/agent_stock_results.json",
                 "evals/mode_compare_results.json",
                 "evals/industry_results.json"):
        assert must in listed, must
    rows = EF.check()
    status = {r["file"]: r["status"] for r in rows}
    assert len(rows) == len(listed) == 20
    assert {k for k, v in status.items() if v == "locked"} == set(EF.LOCKED)
    pending = _declared_pending()
    assert pending <= listed, pending - listed
    blocking = {r["file"] for r in rows if EF.has_blocking([r])}
    assert blocking <= pending, blocking - pending
    assert {k for k, v in status.items() if v == "fresh"} == listed - set(EF.LOCKED) - blocking
    assert not EF.has_blocking([r for r in rows if r["file"] not in pending])
