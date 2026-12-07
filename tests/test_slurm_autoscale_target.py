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
        parallel=SimpleNamespace(
            slurm=SimpleNamespace(
                max_blocks=max_blocks,
                nodes_per_block=nodes_per_block,
                max_workers_per_node=max_workers_per_node,
            )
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


# --- release of idle blocks at the end of a run --------------------------------


class _HTEX:
    """Records scale-in calls; managers as returned by connected_managers()."""

    def __init__(self, managers, outstanding, released=None):
        self.managers = managers
        self._outstanding = outstanding
        self.released = released
        self.scale_in = []
        self.scaled = []

    def connected_managers(self):
        return self.managers

    def outstanding(self):
        return self._outstanding

    def scale_out_facade(self, n):
        self.scaled.append(n)

    def scale_in_facade(self, n, max_idletime=None):
        self.scale_in.append((n, max_idletime))
        return self.released or []


def _slurm_ex(scale_in_idle_s=120.0, min_blocks=0):
    ex = _executor()
    ex.cfg.parallel.slurm.scale_in_idle_s = scale_in_idle_s
    ex.cfg.parallel.slurm.min_blocks = min_blocks
    return ex


def _busy(tasks, block="0"):
    return {"block_id": block, "tasks": tasks, "active": True, "idle_duration": 0.0}


def _tick(monkeypatch, ex, htex, futures, n_active):
    import subprocess

    out = "\n".join(["parsl.dbclust_slurm.x"] * n_active)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    parsl_hte.ParslHTEExecutor._autoscale_thread(ex, htex, _StopAfterOne(), _Lock(), futures)


def test_release_surplus_blocks_at_end_of_run(monkeypatch):
    # 3 tasks left, all running, 6 blocks: 1 needed -> release up to 5 idle.
    htex = _HTEX([_busy(2, "0"), _busy(1, "1")], outstanding=3, released=["2", "3"])
    futures = [_Future(False)] * 3 + [_Future(True)] * 50
    _tick(monkeypatch, _slurm_ex(), htex, futures, n_active=6)
    assert htex.scale_in == [(5, 120.0)]
    assert htex.scaled == []


def test_no_release_while_tasks_wait_for_a_worker(monkeypatch):
    # 40 tasks, 4 workers/block -> target 10 < 12 blocks, but 8 tasks are
    # still queued: blocks not started yet (no task) must be kept.
    htex = _HTEX([_busy(4, str(i)) for i in range(8)], outstanding=40)
    _tick(monkeypatch, _slurm_ex(), htex, [_Future(False)] * 40, n_active=12)
    assert htex.scale_in == []


def test_release_disabled_or_floored(monkeypatch):
    futures = [_Future(False)]
    htex = _HTEX([_busy(1)], outstanding=1)
    _tick(monkeypatch, _slurm_ex(scale_in_idle_s=None), htex, futures, n_active=4)
    assert htex.scale_in == []
    _tick(monkeypatch, _slurm_ex(min_blocks=3), htex, futures, n_active=4)
    assert htex.scale_in == [(1, 120.0)]


def test_scale_in_idle_s_validated():
    from dbclust.config import SlurmConfig

    with pytest.raises(ValueError, match="scale_in_idle_s"):
        SlurmConfig(scale_in_idle_s=-1)
    assert SlurmConfig().scale_in_idle_s == 120.0
