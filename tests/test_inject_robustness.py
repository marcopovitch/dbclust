"""Robustness of inject_spatialite helpers (review 2026-12-05, M28/M30)."""

import logging
import sqlite3

import pytest

import dbclust.inject_spatialite as inj


def test_create_schema_closes_connection_on_error(monkeypatch, tmp_path):
    """M28: a failing create_schema must not leak its connection."""
    closed = []

    class FakeConn:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(inj, "create_safe_connection", lambda *a, **k: FakeConn())
    monkeypatch.setattr(inj, "load_spatialite", lambda *a, **k: False)
    with pytest.raises(Exception, match="SpatiaLite"):
        inj.create_schema(str(tmp_path / "x.db"))
    assert closed == [True]


def test_recompute_reports_events_without_quakeml(caplog):
    """M30: rows without stored QuakeML are not counted as processed."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE quakeml (event_id TEXT PRIMARY KEY, data BLOB)")
    conn.executemany(
        "INSERT INTO quakeml VALUES (?, NULL)", [(f"ev{i}",) for i in range(3)]
    )
    with caplog.at_level(logging.INFO, logger=inj.logger.name):
        inj.recompute_erh_erz_and_mag_uncertainty(conn, max_workers=1)
    assert "(0 events processed, 0 errors, 3 without stored QuakeML)" in caplog.text
    assert "3/3 events have no stored QuakeML" in caplog.text


def test_import_catalog_into_new_database(tmp_path):
    """M29: importing into a missing database creates its schema first."""
    from obspy import Catalog, UTCDateTime
    from obspy.core.event import Event, Origin, OriginQuality

    t0 = UTCDateTime(2014, 7, 9, 12)
    o = Origin(time=t0, latitude=48.5, longitude=7.5, depth=10000.0,
               quality=OriginQuality())
    ev = Event(origins=[o])
    ev.preferred_origin_id = o.resource_id

    db = tmp_path / "new.db"
    inj.import_catalog_object_to_sqlite_from_file(
        str(db), Catalog(events=[ev]), disable_tqdm=True
    )
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    finally:
        conn.close()
