"""A resumed run reports progress over all tasks (audit 2026-12-12, #19).

ExecutorBase.run() did not pass done_offset: after 7 of 10 tasks, a resume
logged and wrote [1/3] ... [3/3] instead of [8/10] ... [10/10] (parsl_hte
already passed it).
"""
import csv
from types import SimpleNamespace

import pytest

from dbclust.executors import base
from dbclust.executors.base import ExecutorBase


class _Executor(ExecutorBase):
    name = "fake"

    def initialize(self):
        pass

    def submit_task(self, job_index):
        return job_index

    def wait_for_results(self, futures):
        for idx in futures:
            yield (idx, True, 1.0, 10.0)

    def cleanup(self):
        pass


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "record_inputs", lambda *a: None)
    monkeypatch.setattr(base, "check_inputs_on_resume", lambda *a: None)
    return SimpleNamespace(
        pick=SimpleNamespace(start="2014-07-09", end="2014-07-10"),
        time=SimpleNamespace(time_window=10, overlap_window=60, partition_duration="6h",
                             time_partitions=[(f"s{i}", f"e{i}") for i in range(10)]),
        file=SimpleNamespace(
            task_profiles_path=str(tmp_path / "task_profiles.csv"),
            execution_summary_path=str(tmp_path / "execution_summary.csv"),
            task_profiles_reference_path=None,
            worker_log_dir=str(tmp_path / "logs"),
        ),
        parallel=SimpleNamespace(executor="parsl_thread",
                                 local=SimpleNamespace(n_workers=20, oversubscription_factor=1)),
        catalog=SimpleNamespace(qml_path=str(tmp_path)),
    )


def _progress(path):
    with open(path) as f:
        return sorted((int(r["completed_count"]), int(r["total_tasks"])) for r in csv.DictReader(f))


def test_resume_counts_tasks_done_before(cfg):
    first = _Executor(cfg)
    first._load_completed()
    first._init_csv()  # the interrupted run wrote the header
    for idx in range(7):
        first._mark_completed(idx)

    _Executor(cfg).run()
    assert _progress(cfg.file.task_profiles_path) == [(8, 10), (9, 10), (10, 10)]


def test_fresh_run_unchanged(cfg):
    _Executor(cfg).run()
    assert _progress(cfg.file.task_profiles_path) == [(i, 10) for i in range(1, 11)]
