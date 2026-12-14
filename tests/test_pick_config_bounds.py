"""PickConfig reads the pick data only to fill a missing start or end.

Every Parsl worker rebuilds the config: the MIN/MAX(phase_time) query over all
pick files, run by ~1400 workers at once on BeeGFS, held the start of the
Alceste 2010-2023 HPC run for many minutes although start and end were set.
"""
import pandas as pd
import pytest

from dbclust import config as config_module
from dbclust.config import PickConfig


@pytest.fixture
def pick_file(tmp_path):
    path = tmp_path / "picks.parquet"
    pd.DataFrame(
        {"phase_time": pd.to_datetime(["2014-07-09 01:00:00", "2014-07-09 23:00:00"])}
    ).to_parquet(path)
    return str(path)


def _pick_config(pick_file, start=None, end=None):
    return PickConfig(
        filenames=[pick_file], type="parquet",
        P_uncertainty=0.1, S_uncertainty=0.2,
        P_proba_threshold=0.3, S_proba_threshold=0.3,
        P_proximity_threshold=0.1, S_proximity_threshold=0.2,
        start=start, end=end,
    )


def test_start_and_end_set_do_not_read_the_data(pick_file, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("pick data read although start and end are set")

    monkeypatch.setattr(config_module, "duckdb_init_parquet", fail)
    cfg = _pick_config(pick_file, "2014-07-09 00:00:00", "2014-07-10 00:00:00")
    assert pd.Timestamp(cfg.start) == pd.Timestamp("2014-07-09")
    assert pd.Timestamp(cfg.end) == pd.Timestamp("2014-07-10")


@pytest.mark.parametrize("start, end, expected", [
    (None, None, ("2014-07-09 01:00:00", "2014-07-09 23:00:00")),
    ("2014-07-09 00:00:00", None, ("2014-07-09 00:00:00", "2014-07-09 23:00:00")),
    (None, "2014-07-10 00:00:00", ("2014-07-09 01:00:00", "2014-07-10 00:00:00")),
])
def test_missing_bound_comes_from_the_data(pick_file, start, end, expected):
    cfg = _pick_config(pick_file, start, end)
    assert pd.Timestamp(cfg.start).tz_localize(None) == pd.Timestamp(expected[0])
    assert pd.Timestamp(cfg.end).tz_localize(None) == pd.Timestamp(expected[1])
