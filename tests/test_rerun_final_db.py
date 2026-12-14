"""A fresh run never merges into an earlier run's catalogue (audit 2026-12-12, #2).

finalize_sqlite merges the temp DBs into the final DB with INSERT OR IGNORE.
Re-running in the same output directory after a config change used to merge
into the previous catalogue: the earlier run's events stayed, and an event
found again with the same origin time (same event_id) kept its old version.
A resume (valid checkpoint) must still merge into it: the temp DBs of the
jobs merged by the interrupted run are gone, the final DB is their only copy.
"""

import json
import logging
import os
import sqlite3
from types import SimpleNamespace

import pytest
from obspy import UTCDateTime
from obspy.core.event import Arrival
from obspy.core.event import Catalog
from obspy.core.event import Event
from obspy.core.event import Origin
from obspy.core.event import OriginQuality
from obspy.core.event import Pick
from obspy.core.event import ResourceIdentifier
from obspy.core.event import WaveformStreamID

from dbclust import runner
from dbclust.executors.base import config_fingerprint
from dbclust.inject_spatialite import create_schema
from dbclust.inject_spatialite import import_catalog_to_sqlite

logging.disable(logging.WARNING)


def _event(name, time, lat):
    pick = Pick(
        resource_id=ResourceIdentifier(f"smi:test/pick/{name}"),
        time=UTCDateTime(time) + 3,
        waveform_id=WaveformStreamID("FR", "STA1"),
        phase_hint="P",
        evaluation_mode="automatic",
    )
    origin = Origin(
        resource_id=ResourceIdentifier(f"smi:test/origin/{name}"),
        time=UTCDateTime(time),
        latitude=lat,
        longitude=7.0,
        depth=5000.0,
        arrivals=[Arrival(pick_id=pick.resource_id, phase="P")],
        quality=OriginQuality(
            used_phase_count=1, used_station_count=1, standard_error=0.1, azimuthal_gap=90.0
        ),
    )
    event = Event(resource_id=ResourceIdentifier(f"smi:test/event/{name}"),
                  origins=[origin], picks=[pick])
    event.preferred_origin_id = origin.resource_id
    return event


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "tmp_db").mkdir()
    return SimpleNamespace(
        pick=SimpleNamespace(start="2014-07-09", end="2014-07-10"),
        time=SimpleNamespace(
            time_window=10, overlap_window=60, partition_duration="6h",
            time_partitions=[("s0", "e0"), ("s1", "e1")],
        ),
        file=SimpleNamespace(task_profiles_path=str(tmp_path / "task_profiles.csv")),
        parallel=SimpleNamespace(executor="parsl_thread"),
        catalog=SimpleNamespace(
            qml_path=str(tmp_path),
            enable_sqlite=True,
            temp_db_dir=str(tmp_path / "tmp_db"),
            sqlite_db_path=str(tmp_path),
            sqlite_db_fullpath=str(tmp_path / "catalog.db"),
            keep_temp_db_after_merge=False,
        ),
    )


def _job(cfg, job_index, events):
    """What a dbclust job leaves behind: its temp DB."""
    conn = create_schema(os.path.join(cfg.catalog.temp_db_dir, f"tmp_worker_{job_index}.db"))
    import_catalog_to_sqlite(conn, Catalog(events), enable_quakeml=True, disable_tqdm=True)
    conn.commit()
    conn.close()


def _catalogue(path):
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT event_id, latitude FROM origins ORDER BY event_id"
        ).fetchall()
    finally:
        conn.close()
    return [(e.rsplit("/", 1)[1], lat) for e, lat in rows]


def _write_checkpoint(cfg, fingerprint, done):
    with open(runner._checkpoint_path(cfg), "w") as f:
        f.write(json.dumps({"fingerprint": fingerprint}) + "\n")
        for i in done:
            f.write(json.dumps({"done": i}) + "\n")


def _first_run(cfg):
    _job(cfg, 0, [_event("evA1", "2014-07-09T10:00:00", 45.0),
                  _event("evA2", "2014-07-09T11:00:00", 46.0)])
    assert runner.finalize_sqlite(cfg, completed_job_indices={0})


def test_sequential_rerun_rebuilds_the_catalogue(cfg):
    _first_run(cfg)

    assert runner.prepare_final_db(cfg, sequential=True)
    _job(cfg, 0, [_event("evB1", "2014-07-09T10:00:00", 45.2)])
    assert runner.finalize_sqlite(cfg, completed_job_indices={0})

    final = cfg.catalog.sqlite_db_fullpath
    assert _catalogue(final) == [("evB1", 45.2)]
    assert _catalogue(final + ".prev") == [("evA1", 45.0), ("evA2", 46.0)]


def test_event_found_again_keeps_its_new_version(cfg):
    # The event_id comes from the origin time: same time, same id.
    _job(cfg, 0, [_event("ev1", "2014-07-09T10:00:00", 45.0)])
    runner.finalize_sqlite(cfg, completed_job_indices={0})

    runner.prepare_final_db(cfg, sequential=True)
    _job(cfg, 0, [_event("ev1", "2014-07-09T10:00:00", 45.3)])
    runner.finalize_sqlite(cfg, completed_job_indices={0})

    assert _catalogue(cfg.catalog.sqlite_db_fullpath) == [("ev1", 45.3)]


@pytest.mark.parametrize("checkpoint", ["missing", "stale", "invalid"])
def test_parallel_fresh_run_sets_the_catalogue_aside(cfg, checkpoint):
    _first_run(cfg)
    if checkpoint == "stale":  # result-affecting config changed
        _write_checkpoint(cfg, "other-config", [0, 1])
    elif checkpoint == "invalid":
        with open(runner._checkpoint_path(cfg), "w") as f:
            f.write("garbage\n")

    assert runner.prepare_final_db(cfg, sequential=False)
    assert not os.path.exists(cfg.catalog.sqlite_db_fullpath)
    assert os.path.exists(cfg.catalog.sqlite_db_fullpath + ".prev")


def test_parallel_resume_merges_into_the_existing_catalogue(cfg):
    # Interrupted run: job 0 done and merged (its temp DB deleted), job 1 crashed.
    _first_run(cfg)
    _write_checkpoint(cfg, config_fingerprint(cfg), [0])

    assert not runner.prepare_final_db(cfg, sequential=False)
    _job(cfg, 1, [_event("evA3", "2014-07-09T20:00:00", 47.0)])
    _write_checkpoint(cfg, config_fingerprint(cfg), [0, 1])
    assert runner.finalize_sqlite(cfg, completed_job_indices={0, 1})

    assert _catalogue(cfg.catalog.sqlite_db_fullpath) == [
        ("evA1", 45.0), ("evA2", 46.0), ("evA3", 47.0),
    ]


def test_older_prev_replaced_and_wal_files_follow(cfg):
    final = cfg.catalog.sqlite_db_fullpath
    for path, text in [(final, "new"), (final + "-wal", "wal"),
                       (final + ".prev", "old"), (final + ".prev-shm", "old shm")]:
        with open(path, "w") as f:
            f.write(text)

    assert runner.prepare_final_db(cfg, sequential=True)

    assert sorted(p for p in os.listdir(os.path.dirname(final)) if p.startswith("catalog")) == [
        "catalog.db.prev", "catalog.db.prev-wal",
    ]
    with open(final + ".prev") as f:
        assert f.read() == "new"


def test_nothing_to_set_aside(cfg):
    assert not runner.prepare_final_db(cfg, sequential=True)
    cfg.catalog.enable_sqlite = False
    with open(cfg.catalog.sqlite_db_fullpath, "w") as f:
        f.write("x")
    assert not runner.prepare_final_db(cfg, sequential=True)
