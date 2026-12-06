"""parallel.slurm.cores_per_node may be null and cores_per_worker is passed to Parsl.

- cores_per_node null: the Slurm submit script requests no --cpus-per-task and
  exports no PARSL_CORES, so Parsl counts the CPUs of the (exclusive) node it
  gets; with a value, both are written, as before.
- cores_per_worker reaches the HighThroughputExecutor (was hard-coded to 1).
"""
from pathlib import Path
from types import SimpleNamespace

import parsl
import parsl.config
import parsl.executors
import pytest
from dacite import from_dict

from dbclust.config import SlurmConfig
from dbclust.executors.parsl_slurm import ParslSlurmExecutor


def _executor(**slurm_kw):
    ex = ParslSlurmExecutor.__new__(ParslSlurmExecutor)
    slurm = from_dict(
        data_class=SlurmConfig,
        data={"account": "acc", "walltime": "01:00:00", **slurm_kw},
    )
    ex.cfg = SimpleNamespace(
        parallel=SimpleNamespace(slurm=slurm, parsl=SimpleNamespace(run_dir=None))
    )
    return ex


def _submit_script(tmp_path, monkeypatch, **slurm_kw) -> str:
    provider = _executor(**slurm_kw)._get_provider()
    provider.script_dir = str(tmp_path)
    monkeypatch.setattr(
        provider, "execute_wait", lambda cmd, *a, **k: (0, "Submitted batch job 42", "")
    )
    provider.submit("echo worker", 1, "job")
    # the provider names the script "<job_name>.<timestamp>"
    (script,) = Path(tmp_path).glob("job.*")
    return script.read_text()


def test_config_accepts_null_cores_and_fractional_worker():
    s = _executor(cores_per_node=None, cores_per_worker=0.85).cfg.parallel.slurm
    assert s.cores_per_node is None and s.cores_per_worker == 0.85
    # YAML integers are accepted for the float field; default stays 1
    assert _executor(cores_per_worker=1).cfg.parallel.slurm.cores_per_worker == 1
    assert _executor().cfg.parallel.slurm.cores_per_worker == 1.0


@pytest.mark.parametrize("kw", [{"cores_per_worker": 0}, {"cores_per_node": 0}])
def test_config_rejects_non_positive(kw):
    with pytest.raises(ValueError):
        _executor(**kw)


def test_submit_script_null_cores_lets_parsl_count_node_cpus(tmp_path, monkeypatch):
    script = _submit_script(tmp_path, monkeypatch, cores_per_node=None)
    assert "--cpus-per-task" not in script
    assert "PARSL_CORES" not in script
    assert "#SBATCH --exclusive" in script


def test_submit_script_with_cores_pins_parsl_cores(tmp_path, monkeypatch):
    script = _submit_script(tmp_path, monkeypatch, cores_per_node=24)
    assert "#SBATCH --cpus-per-task=24" in script
    assert "export PARSL_CORES=24" in script


def test_cores_per_worker_reaches_htex(monkeypatch):
    captured = {}

    class FakeHTEX:
        def __init__(self, **kw):
            captured.update(kw)

        def scale_out_facade(self, n):
            pass

    monkeypatch.setattr(parsl.executors, "HighThroughputExecutor", FakeHTEX)
    monkeypatch.setattr(parsl.config, "Config", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(parsl, "load", lambda config: None)
    ex = _executor(cores_per_node=None, cores_per_worker=0.85, max_workers_per_node=36)
    monkeypatch.setattr(ex, "_warn_if_stale_rundir", lambda run_dir: None)
    ex.initialize()
    assert captured["cores_per_worker"] == 0.85
    assert captured["max_workers_per_node"] == 36
