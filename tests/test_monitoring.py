import multiprocessing
import sys
import tempfile

import psutil
import pytest

from mlpf.model.monitoring import monitor_open_files


def _fail_open_files(self):
    raise AssertionError("psutil.Process.open_files must not be called")


def _hold(conn):
    conn.recv()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fd counting via /proc is Linux-specific")
def test_monitor_open_files_counts_fds_without_open_files(monkeypatch):
    monkeypatch.setattr(psutil.Process, "open_files", _fail_open_files)

    before = monitor_open_files()
    assert not before["error"]
    assert before["process_open_files"] > 0
    assert before["total_open_files"] == before["process_open_files"] + before["child_process_open_files"]
    assert before["soft_limit"] > 0
    assert "soft_limit_usage_percent" in before

    with tempfile.TemporaryFile() as f1, tempfile.TemporaryFile() as f2:
        assert f1 and f2
        after = monitor_open_files()
    assert not after["error"]
    assert after["process_open_files"] - before["process_open_files"] == 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fd counting via /proc is Linux-specific")
def test_monitor_open_files_counts_children(monkeypatch):
    monkeypatch.setattr(psutil.Process, "open_files", _fail_open_files)

    parent_conn, child_conn = multiprocessing.Pipe()
    proc = multiprocessing.get_context("fork").Process(target=_hold, args=(child_conn,))
    proc.start()
    try:
        metrics = monitor_open_files()
    finally:
        parent_conn.send(None)
        proc.join(timeout=10)
    assert not metrics["error"]
    assert metrics["child_process_open_files"] > 0
    assert metrics["total_open_files"] == metrics["process_open_files"] + metrics["child_process_open_files"]
