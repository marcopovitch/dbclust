"""export_quakeml_monthly: month bounds and ranges (review 2026-12-05 R3/I4)."""
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import pytest

import dbclust.inject_spatialite as inj


@pytest.fixture
def calls(monkeypatch):
    out = []
    monkeypatch.setattr(inj, "create_schema", lambda _p: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(inj, "refresh_event_coordinates_view", lambda _c: None)
    monkeypatch.setattr(
        inj, "export_sqlite_to_quakeml",
        lambda db, path, start_time, end_time: out.append((path, start_time, end_time)),
    )
    return out


def _range(monkeypatch, lo, hi):
    monkeypatch.setattr(inj, "get_database_time_range", lambda _p: (lo, hi))


def test_bounds_use_stored_time_format(monkeypatch, calls, tmp_path):
    _range(monkeypatch, datetime(2014, 7, 1), datetime(2014, 7, 31))
    inj.export_quakeml_monthly("x.db", str(tmp_path))
    assert [(p.rsplit("/", 1)[1], s, e) for p, s, e in calls] == [
        ("2014-07.qml", "2014-07-01 00:00:00", "2014-08-01 00:00:00")
    ]
    # The bounds keep the 1st of the month in its own month, as stored
    # ('YYYY-MM-DD HH:MM:SS', space separator) and compared as strings.
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE o (time TEXT)")
    c.executemany("INSERT INTO o VALUES (?)",
                  [("2014-07-01 08:00:00",), ("2014-08-01 02:00:00",)])
    _, s, e = calls[0]
    got = [r[0] for r in c.execute("SELECT time FROM o WHERE time >= ? AND time < ?", (s, e))]
    assert got == ["2014-07-01 08:00:00"]


def test_first_month_exported_when_range_starts_mid_month(monkeypatch, calls, tmp_path):
    _range(monkeypatch, datetime(2014, 7, 9), datetime(2014, 8, 20))
    inj.export_quakeml_monthly("x.db", str(tmp_path))
    assert [p.rsplit("/", 1)[1] for p, _, _ in calls] == ["2014-07.qml", "2014-08.qml"]


def test_empty_database_exports_nothing(monkeypatch, calls, tmp_path):
    _range(monkeypatch, None, None)
    inj.export_quakeml_monthly("x.db", str(tmp_path))
    assert calls == []
