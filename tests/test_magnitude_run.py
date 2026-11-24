"""injectdb --add-magnitude-run / --set-preferred-magnitude (batch MLv of seisweb-batch-magnitude)."""
import json
import sqlite3

import pandas as pd
import pytest

from dbclust.inject_spatialite import EVENT_COORDINATES_VIEW, create_tables, ensure_required_columns_exist
from dbclust.magnitude_run import (
    EVENTS_REQUIRED,
    QUALITY_RULE,
    add_magnitude_run,
    magnitude_id,
    magnitude_quality,
    set_preferred_magnitude,
    station_magnitude_id,
)

RUN = "mlv-test"
# event_id: (preferred origin, fake reason)
DB_EVENTS = {
    "e_eq": ("o_eq", None),
    "e_fake": ("o_fake", "noise_silent"),
    "e_agency": ("o_agency", None),
    "e_skip": ("o_skip", None),
    "e_moved": ("o_moved2", None),     # preferred origin changed after the batch (computed on o_moved1)
}
# event_id, origin used by the batch, station MLv values (None: skipped)
RUN_EVENTS = [
    ("e_eq", "o_eq", [1.0, 1.2, 1.4, 3.0]),
    ("e_fake", "o_fake", [2.0, 2.4, 1.6]),
    ("e_agency", "o_agency", [2.5, 2.7]),
    ("e_skip", "o_skip", None),
    ("e_moved", "o_moved1", [1.5, 1.7]),
    ("e_ghost", "o_ghost", [1.0, 1.1]),  # not in the database
]


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    for eid, (oid, fake) in DB_EVENTS.items():
        c.execute("INSERT INTO events (event_id, spectrocnn_fake_reason, nb_magnitudes) VALUES (?,?,0)",
                  (eid, fake))
        c.execute("INSERT INTO origins (id, event_id, preferred, time, latitude, longitude, depth) "
                  "VALUES (?,?,1,'2020-01-01',48,7,1000)", (oid, eid))
    c.execute("INSERT INTO origins (id, event_id, preferred) VALUES ('o_moved1','e_moved',0)")
    c.execute("INSERT INTO magnitudes (id, origin_id, event_id, magnitude, magnitude_type, preferred) "
              "VALUES ('agency_ML','o_agency','e_agency',2.9,'ML',1)")
    c.execute("UPDATE events SET nb_magnitudes = 1 WHERE event_id = 'e_agency'")
    c.commit()
    yield c
    c.close()


def _write(tmp_path, run_events=RUN_EVENTS, with_json=True):
    ev, st = [], []
    for eid, oid, mags in run_events:
        row = dict.fromkeys(EVENTS_REQUIRED)
        row.update(event_id=eid, origin_id=oid, n_p_stations=5, n_not_in_cache=1, n_no_response=0, n_gap=0,
                   n_out_of_range=0, n_window_truncated=0)
        if mags is None:
            row.update(status="skipped", skip_reason="no waveforms in the cache")
        else:
            kept = mags[:3] if len(mags) == 4 else mags         # the 4th value is "trimmed"
            mean = sum(kept) / len(kept)
            row.update(status="ok", MLv=mean, MLv_median=sorted(mags)[len(mags) // 2],
                       MLv_std=pd.Series(kept).std(), n_used=len(kept), n_measured=len(mags))
            for i, m in enumerate(mags):
                st.append(dict(event_id=eid, origin_id=oid, pick_id=f"{eid}/pick/{i}", waveform_id=f"FR.S{i}.00.HHZ",
                               station_name=f"FR.S{i}", distance_km=10.0 * (i + 1),
                               p_time="2020-01-01T00:00:05.000000Z", amplitude_mm=0.1 * (i + 1), amp_factor=2.0,
                               period_s=0.5, snr=3.0, noise_length_s=30.0, window_begin=-5.0, window_end=40.0,
                               window_truncated=0, amp_time_rel=3.2, MLv=m, weight=int(m in kept),
                               residual=m - mean, status="ok"))
        ev.append(row)
    base = tmp_path / "mlv"
    pd.DataFrame(ev).to_csv(f"{base}.events.csv", index=False)
    pd.DataFrame(st).to_csv(f"{base}.stations.csv", index=False)
    if with_json:
        (tmp_path / "mlv.run.json").write_text(json.dumps(
            {"engine": "seisweb.mag_calc.compute_magnitude", "commit": "abc123",
             "params": {"pre_filter_kind": "local", "trim_percent": 25.0}, "inventory": "inv.pkl"}))
    return f"{base}.events.csv", len(st)


def _count(c, sql, *a):
    return c.execute(sql, a).fetchone()[0]


def test_dry_run_writes_nothing(conn, tmp_path):
    path, n_st = _write(tmp_path)
    s = add_magnitude_run(conn, path, RUN)
    assert (s["dry_run"], s["magnitudes"], s["skipped"], s["unknown_event_ids"]) == (True, 4, 1, 1)
    assert s["station_magnitudes"] == n_st - 2 and s["origin_not_preferred"] == 1
    assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='magnitude_runs'").fetchone() or \
        _count(conn, "SELECT COUNT(*) FROM magnitude_runs") == 0
    assert _count(conn, "SELECT COUNT(*) FROM magnitudes") == 1


def test_import(conn, tmp_path):
    path, n_st = _write(tmp_path)
    s = add_magnitude_run(conn, path, RUN, dry_run=False)
    assert (s["magnitudes"], s["station_magnitudes"], s["station_rows_ignored"]) == (4, n_st - 2, 2)
    run = conn.execute("SELECT engine_commit, params_json, n_magnitudes, n_skipped, n_station_magnitudes "
                       "FROM magnitude_runs WHERE run_id=?", (RUN,)).fetchone()
    assert run[0] == "abc123" and json.loads(run[1])["pre_filter_kind"] == "local"
    assert run[2:] == (4, 1, n_st - 2)
    # every event of the file that is in the database has a run row, skipped ones with their reason
    rows = dict(conn.execute("SELECT event_id, skip_reason FROM magnitude_run_events WHERE run_id=?", (RUN,)))
    assert set(rows) == set(DB_EVENTS) and rows["e_skip"] == "no waveforms in the cache"
    # the event magnitude: trimmed mean, std and count of the kept stations, never preferred by the import
    mid = magnitude_id(RUN, "o_eq", "MLv")
    m = conn.execute("SELECT magnitude, uncertainty, station_count, preferred, run_id FROM magnitudes "
                     "WHERE id=?", (mid,)).fetchone()
    assert m[0] == pytest.approx(1.2) and m[1] == pytest.approx(0.2) and m[2:] == (3, 0, RUN)
    # contributions: weight 0 for the trimmed station, residual = station - event
    c = conn.execute("SELECT s.station_name, s.magnitude, c.weight, c.residual FROM station_magnitude_contributions c "
                     "JOIN station_magnitudes s ON s.id = c.id WHERE c.magnitude_id=? ORDER BY 1", (mid,)).fetchall()
    assert [r[2] for r in c] == [1, 1, 1, 0]
    assert all(r[3] == pytest.approx(r[1] - 1.2) for r in c)
    # amplitude linked to the pick and to its station magnitude
    a = conn.execute("SELECT a.pick_id, a.amplitude, a.unit, a.time_begin, a.time_end, a.filter_id "
                     "FROM amplitudes a JOIN station_magnitudes s ON s.amplitude_id = a.id WHERE s.id=?",
                     (station_magnitude_id(RUN, "o_eq", "FR.S1.00.HHZ"),)).fetchone()
    assert a == ("e_eq/pick/1", pytest.approx(0.2), "mm", -5.0, 40.0, "smi:dbclust/filter/local")
    assert _count(conn, "SELECT nb_magnitudes FROM events WHERE event_id='e_agency'") == 2
    assert _count(conn, "SELECT COUNT(*) FROM magnitudes WHERE event_id='e_ghost'") == 0


def test_run_guard_and_idempotent_replace(conn, tmp_path):
    path, _ = _write(tmp_path)
    add_magnitude_run(conn, path, RUN, dry_run=False)
    with pytest.raises(ValueError, match="already exists"):
        add_magnitude_run(conn, path, RUN, dry_run=False)
    snapshot = [list(conn.execute(f"SELECT * FROM {t} ORDER BY 1")) for t in
                ("magnitudes", "station_magnitudes", "station_magnitude_contributions", "amplitudes",
                 "magnitude_run_events")]
    add_magnitude_run(conn, path, RUN, dry_run=False, replace=True)
    again = [list(conn.execute(f"SELECT * FROM {t} ORDER BY 1")) for t in
             ("magnitudes", "station_magnitudes", "station_magnitude_contributions", "amplitudes",
              "magnitude_run_events")]
    assert again == snapshot


def test_replace_keeps_the_agency_and_other_runs(conn, tmp_path):
    path, _ = _write(tmp_path)
    add_magnitude_run(conn, path, RUN, dry_run=False)
    add_magnitude_run(conn, path, "other", dry_run=False)
    add_magnitude_run(conn, path, RUN, dry_run=False, replace=True)
    assert _count(conn, "SELECT COUNT(*) FROM magnitudes WHERE run_id='other'") == 4
    assert _count(conn, "SELECT COUNT(*) FROM magnitudes WHERE run_id IS NULL") == 1


def test_missing_column(conn, tmp_path):
    path, _ = _write(tmp_path)
    pd.read_csv(path).drop(columns=["MLv_std"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="MLv_std"):
        add_magnitude_run(conn, path, RUN)


def test_set_preferred(conn, tmp_path):
    path, _ = _write(tmp_path)
    add_magnitude_run(conn, path, RUN, dry_run=False)
    s = set_preferred_magnitude(conn, RUN)                       # dry run
    assert _count(conn, "SELECT COUNT(*) FROM magnitudes WHERE preferred=1") == 1
    assert (s["preferred"], s["fake"], s["kept_agency"], s["origin_not_preferred"]) == (2, 1, 1, 1)
    set_preferred_magnitude(conn, RUN, dry_run=False)
    pref = dict(conn.execute("SELECT event_id, id FROM magnitudes WHERE preferred=1"))
    assert pref == {"e_eq": magnitude_id(RUN, "o_eq", "MLv"), "e_fake": magnitude_id(RUN, "o_fake", "MLv"),
                    "e_agency": "agency_ML"}
    # --force replaces the agency magnitude
    s = set_preferred_magnitude(conn, RUN, force=True, dry_run=False)
    assert s["replaced_agency"] == 1
    assert _count(conn, "SELECT preferred FROM magnitudes WHERE id='agency_ML'") == 0
    assert _count(conn, "SELECT COUNT(*) FROM magnitudes WHERE event_id='e_agency' AND preferred=1") == 1


def test_second_run_needs_set_preferred(conn, tmp_path):
    path, _ = _write(tmp_path)
    add_magnitude_run(conn, path, RUN, dry_run=False)
    set_preferred_magnitude(conn, RUN, dry_run=False)
    add_magnitude_run(conn, path, "mlv-2", dry_run=False)
    assert _count(conn, "SELECT run_id FROM magnitudes WHERE event_id='e_eq' AND preferred=1") == RUN
    s = set_preferred_magnitude(conn, "mlv-2", dry_run=False)
    assert s["replaced_other_run"] == 2                         # e_eq and e_fake
    assert _count(conn, "SELECT run_id FROM magnitudes WHERE event_id='e_eq' AND preferred=1") == "mlv-2"


def test_fake_events_get_their_magnitude(conn, tmp_path):
    path, _ = _write(tmp_path)
    add_magnitude_run(conn, path, RUN, dry_run=False)
    s = set_preferred_magnitude(conn, RUN, dry_run=False)
    assert s["fake"] == 1
    assert _count(conn, "SELECT id FROM magnitudes WHERE event_id='e_fake' AND preferred=1") == \
        magnitude_id(RUN, "o_fake", "MLv")


def test_unknown_run(conn):
    with pytest.raises(ValueError, match="not found"):
        set_preferred_magnitude(conn, "nope")


def test_view_gives_the_preferred_mlv(conn, tmp_path):
    conn.execute("ALTER TABLE origins ADD COLUMN geometry BLOB")  # added by SpatiaLite on a real database
    conn.execute(EVENT_COORDINATES_VIEW)
    path, _ = _write(tmp_path)
    add_magnitude_run(conn, path, RUN, dry_run=False)
    set_preferred_magnitude(conn, RUN, dry_run=False)
    r = conn.execute("SELECT magnitude, magnitude_type, magnitude_uncertainty, magnitude_station_count, "
                     "magnitude_quality FROM event_coordinates WHERE event_id='e_eq'").fetchone()
    assert r[0] == pytest.approx(1.2) and r[1] == "MLv" and r[2] == pytest.approx(0.2) and r[3:] == (3, "C")


@pytest.mark.parametrize("n, std, q", [
    (12, 0.30, "A"), (5, 0.25, "A"), (4, 0.25, "B"), (8, 0.35, "B"), (3, 0.10, "C"), (9, 0.45, "C"),
    (2, 0.05, "D"), (1, None, "D"), (20, 0.9, "D"), (None, None, None),
])
def test_magnitude_quality(n, std, q):
    assert magnitude_quality(n, std) == q


def test_quality_stored_with_the_rule(conn, tmp_path):
    path, _ = _write(tmp_path)
    s = add_magnitude_run(conn, path, RUN, dry_run=False)
    assert s["quality"] == {"C": 2, "D": 2}           # e_eq, e_fake: 3 stations; e_agency, e_moved: 2
    q = dict(conn.execute("SELECT event_id, quality FROM magnitudes WHERE run_id=?", (RUN,)))
    assert q == {"e_eq": "C", "e_fake": "C", "e_agency": "D", "e_moved": "D"}
    assert _count(conn, "SELECT quality FROM magnitudes WHERE id='agency_ML'") is None
    assert _count(conn, "SELECT quality_rule FROM magnitude_runs WHERE run_id=?", RUN) == QUALITY_RULE


def test_schema_migration_on_old_tables(tmp_path):
    c = sqlite3.connect(tmp_path / "old.db")
    c.executescript("""
        CREATE TABLE events (event_id TEXT PRIMARY KEY);
        CREATE TABLE origins (id TEXT PRIMARY KEY, event_id TEXT);
        CREATE TABLE picks (id TEXT PRIMARY KEY);
        CREATE TABLE magnitudes (id TEXT PRIMARY KEY, origin_id TEXT, event_id TEXT, magnitude DOUBLE,
            uncertainty DOUBLE, station_count INTEGER, magnitude_type TEXT, evaluation_mode TEXT,
            method_id TEXT, preferred BOOLEAN);
        CREATE TABLE station_magnitudes (id TEXT PRIMARY KEY, origin_id TEXT, magnitude DOUBLE,
            uncertainty DOUBLE, magnitude_type TEXT, method_id TEXT, waveform_id TEXT);
        CREATE TABLE station_magnitude_contributions (id TEXT NOT NULL, magnitude_id TEXT NOT NULL,
            residual DOUBLE, weight DOUBLE, PRIMARY KEY (id, magnitude_id));
    """)
    ensure_required_columns_exist(c)
    cols = {r[1] for r in c.execute("PRAGMA table_info(station_magnitudes)")}
    assert {"run_id", "event_id", "amplitude_id", "distance_km"} <= cols
    assert "run_id" in {r[1] for r in c.execute("PRAGMA table_info(magnitudes)")}
    assert c.execute("SELECT 1 FROM sqlite_master WHERE name='amplitudes'").fetchone()
