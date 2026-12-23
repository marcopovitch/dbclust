"""export_sqlite_to_quakeml: each time bound applies on its own; ids and bounds are not combined.

A single bound used to export the whole catalogue, and event ids silently
ignored the bounds given with them (audit 2026-12-21, #5).
"""
import sqlite3
import zlib

import pytest
from obspy import read_events

import dbclust.inject_spatialite as inj

TIMES = {"ev1": "2014-07-01 00:00:00", "ev2": "2014-07-15 00:00:00", "ev3": "2014-08-01 00:00:00"}


def _qml(ev):
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<q:quakeml xmlns="http://quakeml.org/xmlns/bed/1.2" '
        'xmlns:q="http://quakeml.org/xmlns/quakeml/1.2">'
        f'<eventParameters publicID="smi:local/cat"><event publicID="smi:local/{ev}"><type>earthquake</type></event>'
        "</eventParameters></q:quakeml>"
    )


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "events.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE quakeml (event_id TEXT, data BLOB)")
    conn.execute("CREATE TABLE event_coordinates (event_id TEXT, time TEXT)")  # a view in a real database
    for ev, t in TIMES.items():
        conn.execute("INSERT INTO quakeml VALUES (?, ?)", (ev, zlib.compress(_qml(ev).encode())))
        conn.execute("INSERT INTO event_coordinates VALUES (?, ?)", (ev, t))
    conn.commit()
    conn.close()
    return path


def _export(db, tmp_path, **kw):
    out = str(tmp_path / "out.qml")
    inj.export_sqlite_to_quakeml(db, out, **kw)
    return sorted(e.resource_id.id.rsplit("/", 1)[1] for e in read_events(out))


@pytest.mark.parametrize("kw, expected", [
    ({}, ["ev1", "ev2", "ev3"]),
    ({"start_time": "2014-07-10 00:00:00"}, ["ev2", "ev3"]),
    ({"end_time": "2014-07-10 00:00:00"}, ["ev1"]),
    ({"start_time": "2014-07-10 00:00:00", "end_time": "2014-08-01 00:00:00"}, ["ev2"]),
    ({"event_ids": ["ev3"]}, ["ev3"]),
])
def test_time_bounds_apply_on_their_own(db, tmp_path, kw, expected):
    assert _export(db, tmp_path, **kw) == expected


def test_ids_with_bounds_refused(db, tmp_path):
    with pytest.raises(ValueError, match="cannot be combined"):
        _export(db, tmp_path, event_ids=["ev3"], end_time="2014-07-10 00:00:00")
    assert list(tmp_path.glob("out.qml*")) == []


def test_cli_refuses_ids_with_bounds(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("sys.argv", ["injectdb", "-d", str(tmp_path / "x.db"), "--export-quakeml",
                                     str(tmp_path / "o.qml"), "--event-id", "ev3", "--start-time", "2014-07-01"])
    with pytest.raises(SystemExit):
        inj.parse_arguments()
    assert "cannot be combined" in capsys.readouterr().err
