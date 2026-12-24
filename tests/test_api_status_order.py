"""状态与产物必须一起可见。

轮询方以 `status` 为「可以读了」的信号：一旦非 ACTIVE，就去读 `artifacts`。
如果先写 status 再填 artifacts，中间会存在「succeeded 但产物为空」的窗口——
2026-11-29 全量并发跑时真实出现过（`test_api_store.py::test_state_survives_restart`
间歇拿到空 artifacts）。这个测试用一个人为放慢的产物列表把窗口放大，锁住顺序。
"""

import os
import threading
import time
from types import SimpleNamespace

from mtsa import api


class _SlowArtifact:
    """只实现 `_execute` 用到的两个成员：`kind` 与 `path`。

    每次读 `path` 时记录一次「此刻记录的状态」，并停 5 ms 把窗口拉开。
    修复后整段产物遍历都发生在 status 仍是 running 的时候；修复前第一次读
    就会看到 succeeded。
    """

    kind = "figure_static"

    def __init__(self, path: str, note):
        self._path = path
        self._note = note

    @property
    def path(self) -> str:
        self._note()
        time.sleep(0.005)
        return self._path


def test_status_is_published_only_after_artifacts(tmp_path, monkeypatch):
    app = api.create_app("t", workers=1, db_path=str(tmp_path / "db.sqlite3"))
    seen: list[str] = []

    def fake_run(req, **kwargs):
        rid = req.request_id

        def note():
            seen.append(app.state.records[rid].status)

        arts = [_SlowArtifact(str(tmp_path / ("f%d.png" % i)), note) for i in range(60)]
        return SimpleNamespace(status="succeeded", run_id="run_fake",
                               error=None, events=[], artifacts=arts)

    monkeypatch.setattr(api, "run_with_timeout", fake_run)

    rec = api._new_run(input_path="fixtures/weather_short_v1.csv",
                       question="趋势", mode="pipeline")
    try:
        api._submit(app, rec)
        deadline = time.monotonic() + 20
        while rec.status in api.ACTIVE and time.monotonic() < deadline:
            if rec.status == "succeeded" and not rec.artifacts:
                # 抓到窗口就够了，不必等它自然关闭
                break
            time.sleep(0.001)
    finally:
        app.state.pool.shutdown(wait=True)

    assert rec.status == "succeeded", rec.status
    assert len(rec.artifacts) == 60
    assert seen, "产物路径一次都没被读，测试没有覆盖到窗口"
    assert set(seen) == {"running"}, "status 在 artifacts 之前发布了：%s" % sorted(set(seen))


def test_code_agent_has_separate_total_timeout(tmp_path, monkeypatch):
    monkeypatch.delenv("MTSA_CODE_AGENT_RUN_TIMEOUT", raising=False)
    app = api.create_app("t", run_timeout=300, db_path="off")
    seen = []

    def fake_run(req, **kwargs):
        seen.append(kwargs["timeout_s"])
        return SimpleNamespace(status="succeeded", run_id="run_fake",
                               error=None, events=[], artifacts=[])

    monkeypatch.setattr(api, "run_with_timeout", fake_run)
    for code_agent in (False, True):
        rec = api._new_run(input_path="fixtures/weather_short_v1.csv",
                           question="趋势", mode="agent", code_agent=code_agent)
        app.state.records[rec.run_id] = rec
        api._execute(app, rec.run_id)
        assert rec.status == "succeeded"
    app.state.pool.shutdown(wait=True)
    assert seen == [300, 0]
