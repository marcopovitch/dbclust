"""fdsnws event query: server-side cap on returned events (A7), UTC times (S7)."""
import inspect
import json
import logging
import sqlite3

import pytest
from fastapi import HTTPException

from fdsnws.server import create_app

logging.disable(logging.WARNING)

N_EVENTS = 5


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "events.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE event_coordinates (event_id TEXT, time TEXT, latitude REAL, "
            "longitude REAL, depth_km REAL, magnitude REAL, geometry BLOB)"
        )
        conn.executemany(
            "INSERT INTO event_coordinates VALUES (?, ?, 48.0, 7.0, 5.0, 1.0, NULL)",
            [(f"ev{i}", f"2014-07-09T00:0{i}:00") for i in range(N_EVENTS)],
        )
    return str(path)


def _query(db_path, max_events, **params):
    """Call the route function directly (no httpx/TestClient dependency).

    Returns (status_code, payload)."""
    app = create_app(db_path, max_events=max_events)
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
    return resp.status_code, json.loads(resp.body) if resp.body else None


@pytest.mark.parametrize("nodata, status", [(204, 204), (404, 404), (500, 400)])
def test_query_events_nodata(db_path, nodata, status):
    code, _ = _query(db_path, None, starttime="2020-01-01", nodata=nodata)
    assert code == status


@pytest.mark.parametrize(
    "max_events, params, status, n",
    [
        (None, {}, 200, N_EVENTS),  # no cap: whole catalogue (FDSN default)
        (0, {}, 200, N_EVENTS),  # 0 disables the cap
        (N_EVENTS, {}, 200, N_EVENTS),  # exactly at the cap
        (3, {}, 413, None),  # more matches than the cap
        (3, {"limit": 2}, 200, 2),  # explicit limit under the cap
        (3, {"limit": 3, "offset": 3}, 200, 3),  # paging under the cap
        (3, {"limit": 10}, 413, None),  # explicit limit above the cap, too many rows
        (10, {"limit": 20}, 200, N_EVENTS),  # limit above cap but few rows
    ],
)
def test_query_events_max_events(db_path, max_events, params, status, n):
    code, payload = _query(db_path, max_events, **params)

    assert code == status
    if status == 200:
        assert len(payload["events"]) == n
    else:
        assert "limit" in payload["detail"]


# --- S7: event times are ISO-8601 UTC ("Z") in machine-readable formats -----------


def test_sqlite_to_iso_utc():
    from fdsnws.server import sqlite_to_iso_utc

    assert sqlite_to_iso_utc("2014-07-09 00:01:00.250000") == "2014-07-09T00:01:00.250000Z"
    assert sqlite_to_iso_utc("2014-07-09T00:01:00Z") == "2014-07-09T00:01:00Z"
    assert sqlite_to_iso_utc("2014-07-09T00:01:00+00:00") == "2014-07-09T00:01:00+00:00"
    assert sqlite_to_iso_utc(None) is None


def test_query_events_json_times_are_utc(db_path):
    code, payload = _query(db_path, None)

    assert code == 200
    assert all(ev["time"].endswith("Z") and "T" in ev["time"] for ev in payload["events"])


# Audit 2026-12-21 #8/#9: a negative cap answered 413 "limit<=-1"; a zero or
# negative waveform window returned one sample per trace.
@pytest.mark.parametrize("kw", [
    {"max_events": -1},
    {"waveforms_window_s": 0.0},
    {"waveforms_window_s": -5.0},
    {"waveforms_window_s": 121.0},
])
def test_create_app_refuses_invalid_settings(db_path, kw):
    with pytest.raises(ValueError):
        create_app(db_path, **kw)


@pytest.mark.parametrize("argv", [["--max-events", "-1"], ["--waveforms-window", "0"],
                                  ["--waveforms-window", "200"]])
def test_cli_refuses_invalid_settings(db_path, monkeypatch, capsys, argv):
    from fdsnws import server

    monkeypatch.setattr("sys.argv", ["fdsnws-server", "--db", db_path, *argv])
    monkeypatch.setattr(server.uvicorn, "run", lambda *a, **k: pytest.fail("server started"))
    with pytest.raises(SystemExit):
        server.main()
    assert "must be" in capsys.readouterr().err
