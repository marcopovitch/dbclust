"""C5 (BUG_REPORT_2026-12-05): the Slurm autoscale thread must size its
target on the unfinished tasks, as start-up does, not on max_blocks."""
from types import SimpleNamespace

import pytest

pytest.importorskip("parsl")

from dbclust.executors import parsl_hte  # noqa: E402
from dbclust.executors.parsl_slurm import ParslSlurmExecutor  # noqa: E402


def _executor(max_blocks=10, nodes_per_block=1, max_workers_per_node=4):
    ex = ParslSlurmExecutor.__new__(ParslSlurmExecutor)
    ex.cfg = SimpleNamespace(
        slurm=SimpleNamespace(
            max_blocks=max_blocks,
            nodes_per_block=nodes_per_block,
            max_workers_per_node=max_workers_per_node,
        )
    )
    return ex


def test_target_blocks():
    ex = _executor()
    assert ex._target_blocks(None) == 10
    assert ex._target_blocks(1) == 1
    assert ex._target_blocks(4) == 1
    assert ex._target_blocks(5) == 2
    assert ex._target_blocks(1000) == 10


class _Future:
    def __init__(self, done):
        self._done = done

    def done(self):
        return self._done


class _StopAfterOne:
    def __init__(self):
        self.calls = 0

    def wait(self, timeout=None):
        self.calls += 1
        return self.calls > 1


class _Executor:
    def __init__(self):
        self.scaled = []

    def scale_out_facade(self, n):
        self.scaled.append(n)


class _Lock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _run_once(monkeypatch, futures, n_active):
    import subprocess

    out = "\n".join(["parsl.dbclust_slurm.x"] * n_active)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out)
    )
    slurm_exec = _Executor()
    ex = _executor()
    parsl_hte.ParslHTEExecutor._autoscale_thread(
        ex, slurm_exec, _StopAfterOne(), _Lock(), futures
    )
    return slurm_exec.scaled


def test_autoscale_replaces_only_needed_blocks(monkeypatch):
    # 6 unfinished tasks, 4 workers/block -> 2 blocks needed, 1 alive.
    futures = [_Future(False)] * 6 + [_Future(True)] * 100
    assert _run_once(monkeypatch, futures, n_active=1) == [1]


def test_autoscale_idle_when_all_done(monkeypatch):
    futures = [_Future(True)] * 10
    assert _run_once(monkeypatch, futures, n_active=0) == []
