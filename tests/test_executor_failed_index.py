"""A failed ray/dask task reports its real partition index, not -1 (A3)."""
import logging

import pytest
from test_executor_checkpoint import make_cfg

logging.disable(logging.WARNING)


class FakeFuture:
    def __init__(self, key, outcome):
        self.key = key
        self._outcome = outcome

    def result(self):
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _ok(idx):
    return {"task_index": idx, "result": {"n": idx}, "duration_sec": 1.0, "peak_memory_mb": 0}


def _futures():
    return {0: FakeFuture("k0", _ok(0)), 1: FakeFuture("k1", RuntimeError("worker died"))}


def test_dask_failed_task_keeps_index(tmp_path, monkeypatch):
    dask_distributed = pytest.importorskip("dask.distributed")
    from dbclust.executors.dask_executor import DaskExecutor

    class FakeAsCompleted(list):
        def add(self, f):
            self.append(f)

    monkeypatch.setattr(dask_distributed, "as_completed", FakeAsCompleted)
    futures = _futures()
    ex = DaskExecutor(make_cfg(tmp_path, n_partitions=2))
    ex.client = type("C", (), {"submit": lambda self, fn, cfg, idx, **kw: futures[idx]})()

    submitted = [ex.submit_task(i) for i in (0, 1)]
    out = list(ex.wait_for_results(submitted))

    assert [(idx, res) for idx, res, _, _ in out] == [(0, {"n": 0}), (1, None)]
    assert ex._future_index == {}


def test_ray_failed_task_keeps_index(tmp_path, monkeypatch):
    pytest.importorskip("ray")
    import dbclust.executors.ray_executor as rx

    futures = _futures()

    class FakeRemote:
        def options(self, **kw):
            return self

        def remote(self, cfg, idx):
            return futures[idx]

    monkeypatch.setattr(rx, "_run_dbclust_task", FakeRemote())
    monkeypatch.setattr(rx.ray, "wait", lambda refs, num_returns=1: (refs[:1], refs[1:]))
    monkeypatch.setattr(rx.ray, "get", lambda f: f.result())

    ex = rx.RayExecutor(make_cfg(tmp_path, n_partitions=2))
    ex.cfg.parallel.local.oversubscription_factor = 1
    submitted = [ex.submit_task(i) for i in (0, 1)]
    out = list(ex.wait_for_results(submitted))

    assert [(idx, res) for idx, res, _, _ in out] == [(0, {"n": 0}), (1, None)]
    assert ex._future_index == {}
