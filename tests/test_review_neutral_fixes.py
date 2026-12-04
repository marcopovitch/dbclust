"""Catalogue-neutral fixes from the 2026-12-04 review.

- fdsnws: whole-second events at starttime, great-circle radius, QuakeML order
- leiden: a one-pick community gets ORPHAN_STABILITY, not 1.0
- core.dbclust: a configuration error raises (never recorded as completed)
"""
import asyncio
import inspect
import json
import logging
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from dbclust.constants import ORPHAN_STABILITY
from fdsnws.server import create_app, iso_to_sqlite

logging.disable(logging.WARNING)


def _query(db_path, **params):
    app = create_app(db_path, max_events=None)
    route = next(r for r in app.routes if getattr(r, "path", "") == "/fdsnws/event/1/query")
    kwargs = {
        name: getattr(p.default, "default", p.default)
        for name, p in inspect.signature(route.endpoint).parameters.items()
        if name != "request"
    }
    kwargs.update(format="json", **params)
    try:
        resp = route.endpoint(request=None, **kwargs)
    except HTTPException as e:
        return e.status_code, {"detail": e.detail}
    return resp.status_code, json.loads(resp.body)


# --- time bounds -------------------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [
        ("2014-07-09T10:00:00Z", "2014-07-09 10:00:00"),
        ("2014-07-09T10:00:00.250Z", "2014-07-09 10:00:00.250000"),
        ("2014-07-09T12:00:00+02:00", "2014-07-09 10:00:00"),
    ],
)
def test_iso_to_sqlite_matches_the_stored_format(value, expected):
    assert iso_to_sqlite(value) == expected


def test_whole_second_event_is_inside_its_own_time_bounds(tmp_path):
    path = str(tmp_path / "events.db")
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE event_coordinates (event_id TEXT, time TIMESTAMP, latitude REAL, "
            "longitude REAL, depth_km REAL, magnitude REAL, geometry BLOB)"
        )
        # stored like inject_spatialite stores it: a datetime via sqlite3's adapter
        conn.executemany(
            "INSERT INTO event_coordinates VALUES (?, ?, 45.0, 7.0, 5.0, 1.0, NULL)",
            [("whole", datetime(2014, 7, 9, 10, 0, 0)),
             ("frac", datetime(2014, 7, 9, 10, 0, 0, 500000))],
        )
    status, body = _query(path, starttime="2014-07-09T10:00:00Z",
                          endtime="2014-07-09T10:00:00Z")
    assert status == 200
    assert [e["event_id"] for e in body["events"]] == ["whole"]


# --- great-circle radius -------------------------------------------------------

def _spatial_db(path):
    from dbclust.inject_spatialite import load_spatialite

    conn = sqlite3.connect(path)
    try:
        if not load_spatialite(conn):
            pytest.skip("SpatiaLite not available")
    except Exception:
        pytest.skip("SpatiaLite not available")
    conn.execute("SELECT InitSpatialMetadata(1)")
    conn.execute(
        "CREATE TABLE event_coordinates (event_id TEXT, time TIMESTAMP, latitude REAL, "
        "longitude REAL, depth_km REAL, magnitude REAL, geometry BLOB)"
    )
    events = [
        ("east", 45.0, 7.9),    # 0.64 deg great circle, 0.90 deg planar
        ("north", 45.7, 7.0),   # 0.70 deg either way
        ("far", 46.0, 7.0),     # 1.00 deg
    ]
    conn.executemany(
        "INSERT INTO event_coordinates VALUES (?, ?, ?, ?, 5.0, 1.0, MakePoint(?, ?, 4326))",
        [(e, datetime(2014, 7, 9, 10, i), lat, lon, lon, lat)
         for i, (e, lat, lon) in enumerate(events)],
    )
    conn.commit()
    conn.close()


def test_radius_search_uses_great_circle_degrees(tmp_path):
    path = str(tmp_path / "spatial.db")
    _spatial_db(path)
    status, body = _query(path, latitude=45.0, longitude=7.0, maxradius=0.75)
    assert status == 200
    assert sorted(e["event_id"] for e in body["events"]) == ["east", "north"]

    status, body = _query(path, latitude=45.0, longitude=7.0, minradius=0.67, maxradius=2.0)
    assert sorted(e["event_id"] for e in body["events"]) == ["far", "north"]


# --- QuakeML order -------------------------------------------------------------

def test_quakeml_output_follows_requested_order(tmp_path, monkeypatch):
    import fdsnws.export_quakeml as eq

    path = str(tmp_path / "qml.db")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE quakeml (event_id TEXT, data BLOB)")
        conn.executemany("INSERT INTO quakeml VALUES (?, ?)",
                         [(e, e.encode()) for e in ("ev1", "ev2", "ev3")])
    monkeypatch.setattr(eq, "process_quakeml_row",
                        lambda row, buf, ns: buf.write(b"<" + row[0] + b">"))

    resp = eq.generate_quake_response(["ev3", "ev1", "ev2"], path)

    async def collect():
        return "".join([c if isinstance(c, str) else c.decode()
                        async for c in resp.body_iterator])

    body = asyncio.run(collect())
    assert body.index("<ev3>") < body.index("<ev1>") < body.index("<ev2>")


# --- Leiden stability ------------------------------------------------------------

def test_one_pick_community_gets_orphan_stability():
    from dbclust.leiden import _compute_stabilities

    rows, cols, w = np.array([0]), np.array([1]), np.array([0.5])
    stabs = _compute_stabilities([np.array([0, 1]), np.array([2])], rows, cols, w)
    assert stabs == [0.5, ORPHAN_STABILITY]


# --- configuration errors raise ------------------------------------------------------

@pytest.mark.parametrize("partitions, job_index", [(None, 0), (None, None), ([("a", "b")], 3)])
def test_dbclust_config_error_raises(partitions, job_index):
    from dbclust.core import dbclust

    cfg = SimpleNamespace(parallel=SimpleNamespace(time_partitions=partitions))
    with pytest.raises(ValueError):
        dbclust(cfg, job_index=job_index)
