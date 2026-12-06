"""Node-local copy of pyproj's data (dbclust/proj_local.py)."""

import logging
import multiprocessing
import os

import pytest
from pyproj import Transformer, datadir

from dbclust import proj_local
from dbclust.config import ParallelConfig

TMERC = "+proj=tmerc +lat_0=48 +lon_0=7 +units=km"


def _point():
    t = Transformer.from_crs(4326, TMERC, always_xy=True)
    return t.transform(7.5, 48.5)


@pytest.fixture(autouse=True)
def restore_pyproj():
    """Leave pyproj and the module as they were for the other tests."""
    original = datadir.get_data_dir()
    proj_local._reset_for_tests()
    yield original
    datadir.set_data_dir(original)
    proj_local._reset_for_tests()


def test_copy_points_pyproj_to_target(tmp_path, restore_pyproj, caplog):
    before = _point()
    target = str(tmp_path / "proj")
    with caplog.at_level(logging.INFO, logger="dbclust"):
        assert proj_local.ensure_local_proj_data(target) == target
    assert datadir.get_data_dir() == target
    assert os.path.getsize(os.path.join(target, "proj.db")) == os.path.getsize(
        os.path.join(restore_pyproj, "proj.db")
    )
    assert _point() == before
    assert f"pyproj data in {target}" in caplog.text


def test_second_call_does_not_copy_again(tmp_path, monkeypatch):
    target = str(tmp_path / "proj")
    assert proj_local.ensure_local_proj_data(target) == target
    calls = []
    monkeypatch.setattr(proj_local, "_copy", lambda *a: calls.append(a))
    assert proj_local.ensure_local_proj_data(str(tmp_path / "other")) == target
    assert calls == []


def test_existing_complete_copy_is_reused(tmp_path, monkeypatch):
    target = str(tmp_path / "proj")
    assert proj_local.ensure_local_proj_data(target) == target
    proj_local._reset_for_tests()
    monkeypatch.setattr(
        proj_local.shutil, "copytree", lambda *a, **k: pytest.fail("copied again")
    )
    assert proj_local.ensure_local_proj_data(target) == target


def test_concurrent_workers_share_one_copy(tmp_path):
    target = str(tmp_path / "proj")
    # spawn: fresh interpreters, like Parsl/Dask workers starting on a node
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        used = pool.map(proj_local.ensure_local_proj_data, [target] * 8)
    assert used == [target] * 8
    assert sorted(os.listdir(tmp_path)) == ["proj"]  # no temporary dir left
    assert proj_local._complete(target, datadir.get_data_dir())


def test_failure_keeps_pyproj_dir(tmp_path, restore_pyproj, caplog):
    blocked = tmp_path / "ro"
    blocked.mkdir()
    blocked.chmod(0o500)
    try:
        with caplog.at_level(logging.WARNING, logger="dbclust"):
            assert proj_local.ensure_local_proj_data(str(blocked / "proj")) is None
    finally:
        blocked.chmod(0o700)
    assert datadir.get_data_dir() == restore_pyproj
    assert "pyproj keeps" in caplog.text
    task_log = logging.getLogger("test_proj_local_task")
    with caplog.at_level(logging.WARNING, logger=task_log.name):
        caplog.clear()
        proj_local.log_local_proj_report(task_log)
    assert caplog.records[0].levelno == logging.WARNING


def test_option_off_does_nothing(restore_pyproj):
    assert proj_local.ensure_local_proj_data(None) is None
    assert datadir.get_data_dir() == restore_pyproj


@pytest.mark.parametrize(
    "option, executor, expected",
    [
        ("auto", "parsl_slurm", "default"),
        ("auto", "dask", None),
        ("auto", "sequential", None),
        (True, "dask", "default"),
        (False, "parsl_slurm", None),
        ("/scratch/proj", "dask", "/scratch/proj"),
    ],
)
def test_resolve(option, executor, expected):
    if expected == "default":
        expected = proj_local.default_target()
    assert proj_local.resolve_local_proj_data(option, executor) == expected


def test_default_target_names_user_and_version():
    import pyproj

    assert proj_local.default_target().endswith(f"-proj-{pyproj.__version__}")


@pytest.mark.parametrize("value", ["auto", True, False, "/tmp/x"])
def test_config_accepts(value):
    assert ParallelConfig(n_workers=1, local_proj_data=value).local_proj_data == value


@pytest.mark.parametrize("value", ["", "  ", 3])
def test_config_rejects(value):
    with pytest.raises(ValueError, match="local_proj_data"):
        ParallelConfig(n_workers=1, local_proj_data=value)
