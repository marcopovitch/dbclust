"""Slurm job states from squeue (not sacct) and cancellation of the jobs a
run leaves queued (HPC 2026-12-07: sacct lag made Parsl fail every task and
leave 4 pending jobs)."""
import subprocess
from types import SimpleNamespace

import pytest

pytest.importorskip("parsl")

from parsl.jobs.states import JobState, JobStatus  # noqa: E402

from dbclust.executors import parsl_slurm  # noqa: E402
from dbclust.executors.parsl_slurm import ParslSlurmExecutor  # noqa: E402
from dbclust.executors.parsl_slurm import SqueueSlurmProvider  # noqa: E402


def _provider(answers, batch=10):
    """Provider with job ids 1..3 pending, squeue answers given in order."""
    p = SqueueSlurmProvider.__new__(SqueueSlurmProvider)
    p.clusters = None
    p.status_batch_size = batch
    p._cmd = "squeue --job '{0}'"
    p._translate_table = parsl_slurm.squeue_translate_table
    p.resources = {
        jid: {
            "status": JobStatus(JobState.PENDING),
            "job_stdout_path": None,
            "job_stderr_path": None,
        }
        for jid in ("1", "2", "3")
    }
    calls = []

    def execute_wait(cmd):
        calls.append(cmd)
        return answers.pop(0)

    p.execute_wait = execute_wait
    return p, calls


def _states(p):
    return {jid: job["status"].state for jid, job in p.resources.items()}


def test_constructor_uses_squeue():
    p = SqueueSlurmProvider(partition="x", cmd_timeout=5)
    assert p._cmd.startswith("squeue ") and "sacct" not in p._cmd


def test_listed_jobs_keep_their_state_missing_ones_completed():
    p, calls = _provider([(0, "1 PD\n2 R\n", "")])
    p._status()
    assert calls == ["squeue --job '1,2,3'"]
    assert _states(p) == {
        "1": JobState.PENDING,
        "2": JobState.RUNNING,
        "3": JobState.COMPLETED,
    }


def test_invalid_job_id_means_all_gone():
    p, _ = _provider([(1, "", "slurm_load_jobs error: Invalid job id specified")])
    p._status()
    assert set(_states(p).values()) == {JobState.COMPLETED}


def test_other_squeue_error_updates_nothing():
    p, _ = _provider([(1, "", "Socket timed out on send/recv operation")])
    p._status()
    assert set(_states(p).values()) == {JobState.PENDING}


def test_batches_and_terminal_jobs_skipped():
    p, calls = _provider([(0, "1 PD\n", ""), (0, "", "")], batch=1)
    p.resources["3"]["status"] = JobStatus(JobState.COMPLETED)
    p._status()
    assert calls == ["squeue --job '1'", "squeue --job '2'"]
    assert _states(p)["2"] == JobState.COMPLETED


def _run_recorder(monkeypatch, squeue_rc=0, squeue_out=""):
    runs = []

    def fake_run(cmd, **kwargs):
        runs.append(cmd)
        if cmd[0] == "squeue":
            return SimpleNamespace(returncode=squeue_rc, stdout=squeue_out)
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return runs


def test_cancel_only_this_runs_queued_jobs(monkeypatch):
    # 12 has left squeue, 14 is completing (Parsl cancelled it already)
    runs = _run_recorder(monkeypatch, squeue_out="11 PD\n13 R\n14 CG\n")
    ex = ParslSlurmExecutor.__new__(ParslSlurmExecutor)
    ex._provider = SimpleNamespace(resources={"11": {}, "12": {}, "13": {}, "14": {}})
    ex._cancel_leftover_jobs()
    assert runs[0][:4] == ["squeue", "--noheader", "--format=%i %t", "--job"]
    assert runs[0][4] == "11,12,13,14"
    assert runs[1] == ["scancel", "11", "13"]


def test_nothing_cancelled_when_all_gone(monkeypatch):
    runs = _run_recorder(monkeypatch, squeue_rc=1)
    ex = ParslSlurmExecutor.__new__(ParslSlurmExecutor)
    ex._provider = SimpleNamespace(resources={"11": {}})
    ex._cancel_leftover_jobs()
    assert [r[0] for r in runs] == ["squeue"]


def test_cleanup_cancels_even_without_dfk(monkeypatch):
    import parsl

    def no_dfk():
        raise RuntimeError("no DFK")

    monkeypatch.setattr(parsl, "dfk", no_dfk)
    runs = _run_recorder(monkeypatch, squeue_out="21 PD\n")
    ex = ParslSlurmExecutor.__new__(ParslSlurmExecutor)
    ex._provider = SimpleNamespace(resources={"21": {}})
    ex.cleanup()
    assert ["scancel", "21"] in runs
