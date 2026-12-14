"""Day harness (Utils/run_dbclust_windows.py): never validate a stale CSV.

A window's CSV must come from the run just made. Before, the DB name was
assumed (alceste-<run_id>.db): when the run left no DB under that name (no
event found, or a template naming it otherwise), the export was skipped
silently and the CSV of an earlier run was validated (audit 2026-12-12, #13).
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location(
        "run_dbclust_windows", ROOT / "Utils" / "run_dbclust_windows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- find_run_db ------------------------------------------------------------


def test_single_db_found_whatever_its_name(harness, tmp_path):
    (tmp_path / "db").mkdir()
    db = tmp_path / "db" / "rittershoffen-x.db"
    db.touch()
    assert harness.find_run_db(tmp_path, "alceste-x.db") == (db, "")


def test_no_db_is_an_error(harness, tmp_path):
    (tmp_path / "db").mkdir()
    path, why = harness.find_run_db(tmp_path, "alceste-x.db")
    assert path is None and "no SQLite DB" in why


def test_several_dbs_prefer_expected_name(harness, tmp_path):
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "other.db").touch()
    expected = tmp_path / "db" / "alceste-x.db"
    expected.touch()
    assert harness.find_run_db(tmp_path, "alceste-x.db") == (expected, "")


def test_several_dbs_without_expected_name_is_an_error(harness, tmp_path):
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "a.db").touch()
    (tmp_path / "db" / "b.db").touch()
    path, why = harness.find_run_db(tmp_path, "alceste-x.db")
    assert path is None and "a.db, b.db" in why


# --- main: rerun that produces no DB ---------------------------------------

WITNESS = {
    "name": "w1",
    "time_start": "2014-07-09 10:00:00",
    "time_end": "2014-07-09 10:01:00",
    "lat_min": 45.0, "lat_max": 46.0,
    "lon_min": 6.0, "lon_max": 7.0,
}
STALE_ROW = {
    "time": "2014-07-09 10:00:30", "latitude": "45.5", "longitude": "6.5",
    "depth_km": "5", "rms": "0.1", "quality": "A", "used_station_count": "8",
}


def _setup_rerun(tmp_path):
    """Test config + an earlier run whose CSV satisfies the witness."""
    (tmp_path / "template.yml").write_text("unused: the run is mocked\n")
    (tmp_path / "windows.csv").write_text(
        "run_id,start,end\nday,2014-07-09 00:00:00,2014-07-10 00:00:00\n"
    )
    import yaml

    (tmp_path / "test.yml").write_text(yaml.safe_dump({
        "template_config": str(tmp_path / "template.yml"),
        "dest_dir": str(tmp_path / "runs"),
        "windows_file": str(tmp_path / "windows.csv"),
        "run_id_prefix": "t",
        "witnesses": [WITNESS],
    }))
    db_dir = tmp_path / "runs" / "t_day" / "db"
    db_dir.mkdir(parents=True)
    stale = db_dir / "alceste-t_day.csv"
    stale.write_text(",".join(STALE_ROW) + "\n" + ",".join(STALE_ROW.values()) + "\n")
    return stale


def test_rerun_without_db_does_not_validate_stale_csv(harness, tmp_path, monkeypatch, capsys):
    stale = _setup_rerun(tmp_path)
    monkeypatch.setattr(harness, "dbclust_running", lambda run_id: False)
    monkeypatch.setattr(harness, "generate_config", lambda *a: tmp_path / "gen.yml")
    # dbclust exits 0 but leaves no DB (e.g. no event found).
    monkeypatch.setattr(harness, "run_window", lambda run_id, cfg: 0)
    monkeypatch.setattr(
        sys, "argv", ["run_dbclust_windows.py", "--config", str(tmp_path / "test.yml"),
                      "--force-rerun"]
    )

    assert harness.main() == 1
    out = capsys.readouterr()
    assert "no SQLite DB" in out.err
    assert "witness PASS" not in out.out
    assert not stale.exists()
