"""Config layout of 2026-12 (notes/plans/PLAN_config_restructure.md).

- every moved key is rejected with its new place, unknown keys with their
  full path;
- parallel.executor selects the engine (sequential included), parsl_slurm
  needs parallel.slurm, unused sub-sections only warn;
- time.get_time_partitions keeps the former slices;
- Utils/migrate_config.py rewrites an old config as text and the result
  loads strictly.
"""
import importlib.util
import logging
import os
import sys
import tempfile
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from dbclust import runner
from dbclust.config import MOVED_KEYS
from dbclust.config import DBClustConfig
from dbclust.config import ParallelConfig
from dbclust.config import SlurmConfig
from dbclust.config import TimeConfig
from dbclust.config import config_key_errors
from dbclust.config import unused_parallel_subsections
from test_sample_configs import SAMPLES_DIR
from test_sample_configs import build_fake_tree
from test_sample_configs import rewrite_sample

_spec = importlib.util.spec_from_file_location(
    "migrate_config", os.path.join(ROOT, "Utils", "migrate_config.py")
)
migrate_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migrate_config)


# --- strict keys --------------------------------------------------------------


def _sample(tmp, name="config.yml", patch=None):
    """Write a loadable copy of a sample, optionally patched as a dict."""
    build_fake_tree(tmp)
    dest = os.path.join(tmp, name)
    rewrite_sample(os.path.join(SAMPLES_DIR, name), tmp, dest)
    if patch is not None:
        from dbclust.read_yml import read_config

        data = read_config(dest)
        patch(data)
        with open(dest, "w") as f:
            yaml.safe_dump(data, f)
    return dest


@pytest.mark.parametrize("name", ["config.yml", "config_slurm.yml"])
def test_samples_load_strictly(name):
    with tempfile.TemporaryDirectory() as tmp:
        cfg = DBClustConfig(_sample(tmp, name))
    if name == "config_slurm.yml":
        assert cfg.parallel.executor == "parsl_slurm"
        assert isinstance(cfg.parallel.slurm, SlurmConfig)


@pytest.mark.parametrize("old", sorted(MOVED_KEYS))
def test_each_moved_key_names_its_new_place(old):
    data = {"file": {}, "time": {}, "parallel": {}}
    node = data
    parts = old.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = {} if old == "slurm" else 1
    moved, _ = config_key_errors(data)
    assert (old, MOVED_KEYS[old]) in moved


def test_dbclust_config_rejects_old_layout():
    def old_layout(d):
        d["parallel"]["n_workers"] = 4
        d["parallel"]["partition_duration"] = "6h"
        d["slurm"] = {"enabled": True, "partition": "grant"}

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError) as err:
            DBClustConfig(_sample(tmp, patch=old_layout))
    msg = str(err.value)
    assert "Utils/migrate_config.py" in msg
    assert "parallel.n_workers -> parallel.local.n_workers" in msg
    assert "parallel.partition_duration -> time.partition_duration" in msg
    assert "slurm -> parallel.slurm" in msg
    assert "slurm.enabled -> parallel.executor: parsl_slurm" in msg


def test_unknown_keys_reported_with_full_path():
    def typos(d):
        d["cluster"]["min_clustr_size"] = 3
        d["pyocto"]["models"][0]["associator"]["n_pick"] = 4
        d["nonsense"] = {"a": 1}

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="unknown config keys") as err:
            DBClustConfig(_sample(tmp, patch=typos))
    msg = str(err.value)
    assert "cluster.min_clustr_size" in msg
    assert "pyocto.models[0].associator.n_pick" in msg
    assert "nonsense" in msg


def test_anchor_keys_are_accepted():
    """Anchors kept in the YAML (pick.path, file.run_id, file.run_root) are
    declared keys."""
    _, unknown = config_key_errors(
        {
            "pick": {"path": "/x"},
            "file": {"run_id": "r", "run_root": "/runs/", "data_path": "/d"},
        }
    )
    assert unknown == []


# --- parallel ---------------------------------------------------------------


def test_executor_is_validated():
    with pytest.raises(ValueError, match="executor"):
        ParallelConfig(executor="threads")


def test_parsl_slurm_needs_slurm_section():
    with pytest.raises(ValueError, match="parallel.slurm"):
        ParallelConfig(executor="parsl_slurm")
    ParallelConfig(executor="parsl_slurm", slurm=SlurmConfig())


def test_unused_subsections():
    yaml_data = {"parallel": {"local": {}, "parsl": {}, "ray": {}, "slurm": {}}}
    assert unused_parallel_subsections(yaml_data, "parsl_slurm") == ["local", "ray"]
    assert unused_parallel_subsections(yaml_data, "dask") == ["parsl", "ray", "slurm"]
    assert unused_parallel_subsections(yaml_data, "sequential") == [
        "local", "parsl", "ray", "slurm",
    ]
    assert unused_parallel_subsections({"parallel": {"local": {}}}, "parsl_hte") == []


def _cfg(executor, yaml_parallel):
    return SimpleNamespace(
        parallel=SimpleNamespace(executor=executor, local_proj_data=False),
        yaml_data={"parallel": yaml_parallel},
    )


@pytest.mark.parametrize(
    "executor, expected", [("sequential", "seq"), ("parsl_hte", "par")]
)
def test_run_processing_dispatch(monkeypatch, executor, expected):
    monkeypatch.setattr(runner, "run_sequential", lambda cfg: ["seq"])
    monkeypatch.setattr(runner, "run_parallel", lambda cfg: ["par"])
    results, sequential = runner.run_processing(_cfg(executor, {"local": {}}))
    assert results == [expected]
    assert sequential is (executor == "sequential")


def test_run_processing_warns_unused_subsection(monkeypatch, caplog):
    monkeypatch.setattr(runner, "run_sequential", lambda cfg: [])
    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        runner.run_processing(_cfg("sequential", {"ray": {"temp_dir": "/x"}}))
    assert "parallel.ray is ignored" in caplog.text


# --- time partitions -----------------------------------------------------------


def test_get_time_partitions_slices():
    pick = SimpleNamespace(start="2020-01-01T00:00:30Z", end="2020-01-02T03:00:10Z")
    time_cfg = TimeConfig(time_window=10, overlap_window=60, partition_duration="12h")
    parts = time_cfg.get_time_partitions(pick)
    t0 = pd.Timestamp("2020-01-01T00:00:00Z")
    h12 = pd.Timedelta("12h")
    # 27 h 01 min -> two full slices and a third one, aligned on the minute
    assert parts == [(t0 + i * h12, t0 + (i + 1) * h12) for i in range(3)]
    assert time_cfg.nb_partitions == 3


# --- migration script -----------------------------------------------------------

OLD = """\
file:
  data_path: &DATA /data
  tmp_path: /tmp/nll
time:
  time_window: 15
pick:
  path: !join &P [*DATA, "/", "picks"]
  filenames:
    - !join [*P, "/", "picks.csv"]
  start: 2022-01-01T00:00:00.000Z
parallel:
  # workers per machine
  n_workers: 8
  partition_duration: "1D"  # one slice a day
  worker_log_dir: "/tmp/logs"
  parsl_run_dir: "/tmp/parsl"
  executor: parsl_hte
slurm:
  enabled: True
  # the partition
  partition: grant
  max_blocks: 10
"""

NEW = """\
file:
  data_path: &DATA /data
  tmp_path: /tmp/nll
  worker_log_dir: "/tmp/logs"
time:
  time_window: 15
  partition_duration: "1D"  # one slice a day
pick:
  path: !join &P [*DATA, "/", "picks"]
  filenames:
    - !join [*P, "/", "picks.csv"]
  start: 2022-01-01T00:00:00.000Z
parallel:
  executor: parsl_slurm
  slurm:
    # the partition
    partition: grant
    max_blocks: 10
  local:
    # workers per machine
    n_workers: 8
  parsl:
    run_dir: "/tmp/parsl"
"""


def test_migrate_text_exact():
    new, done = migrate_config.migrate_text(OLD)
    assert new == NEW
    assert "slurm -> parallel.slurm" in done
    assert "parallel.executor: parsl_slurm" in done


def test_migrate_text_is_idempotent():
    new, done = migrate_config.migrate_text(NEW)
    assert new == NEW and done == []


def test_migrate_sequential():
    old = "file:\n  a: 1\ntime:\n  b: 2\nparallel:\n  n_workers: 1\n  oversubscription_factor: 3\n"
    new, _ = migrate_config.migrate_text(old)
    assert new == "file:\n  a: 1\ntime:\n  b: 2\nparallel:\n  executor: sequential\n"


def test_migrate_pick_data_path_keeps_its_anchor():
    old = (
        "file:\n  data_path: &DATA /d\ntime:\n  b: 2\n"
        "pick:\n  data_path: !join &P [*DATA, \"/\", \"picks\"]  # picks\n"
        "  filenames:\n    - !join [*P, \"/\", \"a.pq\"]\n"
    )
    new, done = migrate_config.migrate_text(old)
    assert new == old.replace("  data_path: !join &P", "  path: !join &P")
    assert done == ["pick.data_path -> pick.path"]
    # already migrated, or both keys present: left alone
    assert migrate_config.migrate_text(new) == (new, [])


def test_migrate_file_checks_and_backup(tmp_path, capsys):
    path = tmp_path / "cfg.yml"
    path.write_text(OLD)
    from dbclust.read_yml import read_config

    resolved_old = read_config(str(path))
    assert migrate_config.migrate_file(str(path), dry_run=True) == "migrated"
    assert path.read_text() == OLD  # dry run writes nothing

    assert migrate_config.migrate_file(str(path), dry_run=False) == "migrated"
    assert path.read_text() == NEW
    backups = [p for p in os.listdir(tmp_path) if ".bak-" in p]
    assert len(backups) == 1 and (tmp_path / backups[0]).read_text() == OLD
    assert read_config(str(path)) == migrate_config.migrate_resolved(resolved_old)
    assert config_key_errors(read_config(str(path))) == ([], [])
    assert not list(tmp_path.glob("*.migrating.tmp"))


def test_migrate_file_leaves_unknown_keys_untouched(tmp_path, capsys):
    path = tmp_path / "cfg.yml"
    text = OLD + "  typo_key: 1\n"
    path.write_text(text)
    assert migrate_config.migrate_file(str(path), dry_run=False) == "failed"
    assert path.read_text() == text
    assert "parallel.slurm.typo_key" in capsys.readouterr().out
