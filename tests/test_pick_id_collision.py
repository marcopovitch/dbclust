"""A pick id reused by two events is logged (audit 2026-12-12, #14).

INSERT OR IGNORE kept the first event's row silently: the second event's
arrivals then point to a pick of the first one. DBClust pick ids embed their
event id (0 such case on Alceste 2010-2023), so only external QuakeML can do
this; the import is unchanged, the collision is now logged.
"""
import logging

from obspy import UTCDateTime
from obspy.core.event import (
    Arrival, Catalog, Event, Origin, OriginQuality, Pick, ResourceIdentifier, WaveformStreamID,
)

from dbclust.inject_spatialite import create_schema, import_catalog_to_sqlite


def _event(name, pick_ids, time, lat):
    picks = [
        Pick(
            resource_id=ResourceIdentifier(pid),
            time=UTCDateTime(time) + 3 + i,
            waveform_id=WaveformStreamID("FR", f"STA{i}"),
            phase_hint="P",
            evaluation_mode="automatic",
        )
        for i, pid in enumerate(pick_ids)
    ]
    origin = Origin(
        resource_id=ResourceIdentifier(f"smi:test/origin/{name}"),
        time=UTCDateTime(time),
        latitude=lat,
        longitude=7.0,
        depth=5000.0,
        arrivals=[Arrival(pick_id=p.resource_id, phase="P") for p in picks],
        quality=OriginQuality(
            used_phase_count=len(picks), used_station_count=len(picks),
            standard_error=0.1, azimuthal_gap=90.0,
        ),
    )
    event = Event(resource_id=ResourceIdentifier(f"smi:test/event/{name}"),
                  origins=[origin], picks=picks)
    event.preferred_origin_id = origin.resource_id
    return event


def _import(tmp_path, events):
    conn = create_schema(str(tmp_path / "catalog.db"))
    import_catalog_to_sqlite(conn, Catalog(events), enable_quakeml=True, disable_tqdm=True)
    conn.commit()
    return conn


def _collisions(caplog):
    return [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and "already belongs to event" in r.getMessage()]


def test_pick_id_shared_by_two_events_is_logged(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    a = _event("a", ["smi:ext/pick/1", "smi:ext/pick/shared"], "2014-07-09T01:00:00", 48.0)
    b = _event("b", ["smi:ext/pick/2", "smi:ext/pick/shared"], "2014-07-09T02:00:00", 45.0)
    conn = _import(tmp_path, [a, b])

    messages = _collisions(caplog)
    assert len(messages) == 1
    assert "smi:ext/pick/shared" in messages[0] and "smi:test/event/a" in messages[0]
    # Behaviour unchanged: the first event keeps the row.
    owner = conn.execute("SELECT event_id FROM picks WHERE id = 'smi:ext/pick/shared'").fetchone()
    assert owner == ("smi:test/event/a",)
    assert conn.execute("SELECT count(*) FROM picks").fetchone() == (3,)


def test_distinct_pick_ids_log_nothing(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    a = _event("a", ["smi:test/event/a/pick/0"], "2014-07-09T01:00:00", 48.0)
    b = _event("b", ["smi:test/event/b/pick/0"], "2014-07-09T02:00:00", 45.0)
    _import(tmp_path, [a, b])
    assert _collisions(caplog) == []
