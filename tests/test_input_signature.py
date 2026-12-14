"""A resume warns when input files changed since the run started (audit 2026-12-12, #17).

The checkpoint fingerprint covers the config text only: picks corrected in
place between an interruption and its resume went unnoticed. A fresh run now
records (size, mtime_ns) of its inputs; a resume compares and warns, then
resumes (user's choice: warn, do not force a full re-run).
"""

import json
import os
from types import SimpleNamespace

import pytest

from dbclust.executors import base
from dbclust.executors import input_signature as sig
from dbclust.executors.base import ExecutorBase


def _touch(path, text="x", mtime_ns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


@pytest.fixture
def cfg(tmp_path):
    picks = tmp_path / "picks.pq"
    for year, month in [(2014, 6), (2014, 7), (2014, 8), (2025, 1)]:
        _touch(picks / f"year={year}" / f"month={month}" / "data_0.parquet")
    _touch(tmp_path / "manual.csv")
    _touch(tmp_path / "inventory.xml")
    _touch(tmp_path / "templates" / "a.conf")
    _touch(tmp_path / "grids" / "P.hdr")  # time grids: never listed
    return SimpleNamespace(
        pick=SimpleNamespace(
            start="2014-07-09", end="2014-07-10",
            filenames=[str(picks / "**" / "*.parquet"), str(tmp_path / "manual.csv")],
        ),
        station=SimpleNamespace(inventory_files=[str(tmp_path / "inventory.xml")], fallback=None),
        nll=SimpleNamespace(template_path=str(tmp_path / "templates"),
                            time_path=str(tmp_path / "grids")),
        time=SimpleNamespace(time_window=10, overlap_window=60, partition_duration="6h",
                             time_partitions=[("s0", "e0"), ("s1", "e1")]),
        file=SimpleNamespace(
            task_profiles_path=str(tmp_path / "task_profiles.csv"),
            execution_summary_path=str(tmp_path / "execution_summary.csv"),
            task_profiles_reference_path=None,
            worker_log_dir=str(tmp_path / "logs"),
        ),
        parallel=SimpleNamespace(executor="parsl_thread",
                                 local=SimpleNamespace(n_workers=2, oversubscription_factor=1)),
        catalog=SimpleNamespace(qml_path=str(tmp_path)),
    )


def test_input_files_keep_only_the_run_months(cfg, tmp_path):
    names = [os.path.relpath(f, tmp_path) for f in sig.input_files(cfg)]
    assert names == [
        "inventory.xml",
        "manual.csv",
        os.path.join("picks.pq", "year=2014", "month=7", "data_0.parquet"),
        os.path.join("templates", "a.conf"),
    ]


def test_month_margin_reaches_the_previous_month(cfg, tmp_path):
    cfg.pick.start = "2014-07-01T00:00:00"
    names = [os.path.relpath(f, tmp_path) for f in sig.input_files(cfg)]
    assert os.path.join("picks.pq", "year=2014", "month=6", "data_0.parquet") in names


def test_compare_signatures():
    old = {"a": [1, 10], "b": [2, 20], "c": [3, 30]}
    new = {"a": [1, 10], "b": [2, 21], "d": [4, 40]}
    assert sig.compare_signatures(old, new) == (["b"], ["d"], ["c"])


def test_resume_detects_a_changed_pick_file(cfg, tmp_path):
    checkpoint = str(tmp_path / "task_profiles.completed.json")
    sig.record_inputs(checkpoint, cfg)
    assert not sig.check_inputs_on_resume(checkpoint, cfg)

    # Picks of July re-published (csv2parquet-sync rewrites the month file).
    _touch(tmp_path / "picks.pq" / "year=2014" / "month=7" / "data_0.parquet",
           "new content", mtime_ns=2_000_000_000_000_000_000)
    assert sig.check_inputs_on_resume(checkpoint, cfg)


def test_change_outside_the_run_months_is_ignored(cfg, tmp_path):
    checkpoint = str(tmp_path / "task_profiles.completed.json")
    sig.record_inputs(checkpoint, cfg)
    _touch(tmp_path / "picks.pq" / "year=2025" / "month=1" / "data_0.parquet", "more")
    _touch(tmp_path / "picks.pq" / "year=2025" / "month=2" / "data_0.parquet", "new month")
    _touch(tmp_path / "grids" / "S.hdr", "new grid")
    assert not sig.check_inputs_on_resume(checkpoint, cfg)


def test_resume_without_recorded_signature(cfg, tmp_path):
    assert not sig.check_inputs_on_resume(str(tmp_path / "task_profiles.completed.json"), cfg)


def test_recording_failure_does_not_stop_the_run(cfg, tmp_path, monkeypatch):
    def boom(_cfg):
        raise PermissionError("denied")

    monkeypatch.setattr(sig, "input_signature", boom)
    sig.record_inputs(str(tmp_path / "task_profiles.completed.json"), cfg)


# --- executor integration ------------------------------------------------------


class _Executor(ExecutorBase):
    name = "fake"

    def initialize(self):
        pass

    def submit_task(self, job_index):
        return job_index

    def wait_for_results(self, futures):
        for idx in futures:
            yield (idx, True, 0.0, 0.0)

    def cleanup(self):
        pass


@pytest.fixture
def calls(monkeypatch):
    seen = {"record": 0, "check": 0}
    monkeypatch.setattr(base, "record_inputs",
                        lambda *a: seen.__setitem__("record", seen["record"] + 1))
    monkeypatch.setattr(base, "check_inputs_on_resume",
                        lambda *a: seen.__setitem__("check", seen["check"] + 1))
    return seen


def test_fresh_run_records_once_even_if_called_again(cfg, calls):
    executor = _Executor(cfg)
    for _ in range(3):  # parsl_hte calls _load_completed several times
        executor._load_completed()
        executor._mark_completed(0)
    assert calls == {"record": 1, "check": 0}


def test_resume_checks_once(cfg, calls):
    first = _Executor(cfg)
    first._load_completed()
    first._mark_completed(0)

    resumed = _Executor(cfg)
    assert resumed._load_completed() == {0}
    resumed._load_completed()
    assert calls == {"record": 1, "check": 1}


def test_signature_file_written_by_a_fresh_run(cfg, tmp_path):
    _Executor(cfg)._load_completed()
    with open(tmp_path / "task_profiles.inputs.json") as f:
        assert len(json.load(f)) == 4
