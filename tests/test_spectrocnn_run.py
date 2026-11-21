"""injectdb --add-spectrocnn-run / --apply-spectrocnn-event-type (spectrocnn 6-class, v20)."""
import hashlib
import json
import sqlite3

import pandas as pd
import pytest

from dbclust.inject_spatialite import (
    EVENT_COORDINATES_VIEW,
    NOISE_EVENT_TYPE,
    add_spectrocnn_run,
    apply_spectrocnn_event_type,
    create_tables,
    is_noise,
)

EV_COLS = ["event_id", "pred_class", "p_EQ", "p_QB", "p_XP", "p_RS", "p_LS", "p_NO",
           "hdq50", "hdq50mad", "proba_count", "n_traces_agree", "n_traces_NO",
           "p_NO_median", "model", "weights", "noise_bias"]


def _ev(event_id, pred, n, k, hdq50=0.9, p_no_median=0.2):
    return dict(zip(EV_COLS, [event_id, pred, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, hdq50, 0.05,
                              n, n - k, k, p_no_median, "v20", "w.pt", 0.0]))


EVENTS = [
    _ev("e_null", "EQ", 6, 0),
    _ev("e_cnn_eq", "EQ", 5, 4, hdq50=0.8, p_no_median=0.7),   # noise by ge75_le1
    _ev("e_cnn_qb", "QB", 5, 0),
    _ev("e_agency", "NO", 4, 4, hdq50=0.9),
    _ev("e_cons", "QB", 5, 0),
    _ev("e_rs", "RS", 7, 0),
    _ev("e_ghost", "EQ", 5, 0),                                 # not in the database
]

# event_id, event_type, event_type_source, event_type_agencies_json, nb_agencies
DB_EVENTS = [
    ("e_null", None, None, None, 0),
    ("e_cnn_eq", "earthquake", "spectrocnn", '{"SPECTROCNN": "earthquake"}', 0),
    ("e_cnn_qb", "quarry blast", "spectrocnn", '{"SPECTROCNN": "quarry blast"}', 0),
    ("e_agency", "earthquake", "single:LDG", '{"LDG": "earthquake"}', 1),
    ("e_cons", "quarry blast", "consensus", '{"LDG": "quarry blast", "BCSF": "quarry blast"}', 2),
    ("e_skip", "earthquake", "spectrocnn", '{"SPECTROCNN": "earthquake"}', 0),
    ("e_rs", None, None, None, 0),
    ("e_out", "earthquake", "spectrocnn", '{"SPECTROCNN": "earthquake"}', 0),
]


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    c.executemany(
        "INSERT INTO events (event_id, event_type, event_type_source, event_type_agencies_json,"
        " nb_agencies) VALUES (?,?,?,?,?)",
        DB_EVENTS,
    )
    c.execute("INSERT INTO event_type_agencies VALUES ('e_cnn_eq','SPECTROCNN','earthquake')")
    c.commit()  # the functions under test open their own transaction
    yield c
    c.close()


def _write(tmp_path, events=None, traces=True, skipped=True, name="run", drop=()):
    ev = pd.DataFrame(EVENTS if events is None else events).drop(columns=list(drop))
    base = tmp_path / name
    ev.to_csv(f"{base}.events.csv", index=False)
    n_tr = 0
    if traces:
        rows = []
        for e in ev["event_id"]:
            for sta, lab in (("WLS", "EQ"), ("ARBF", "EQ")):
                rows.append(dict(event_id=e, trace_id=f"FR.{sta}..SH", status="classified",
                                 predicted_label=lab, p_EQ=0.9, has_pick=True, coverage=1.0,
                                 n_segments=3))
        pd.DataFrame(rows).to_csv(f"{base}.traces.csv", index=False)
        n_tr = len(rows)
    if skipped:
        pd.DataFrame([{"event_id": "e_skip", "reason": "no usable trace (7 excluded)"}]).to_csv(
            f"{base}.skipped.csv", index=False)
    return f"{base}.events.csv", n_tr


def _dump(conn):
    return (conn.execute("SELECT * FROM events ORDER BY event_id").fetchall(),
            conn.execute("SELECT * FROM event_type_agencies ORDER BY 1, 2").fetchall())


def _imported(conn, tmp_path, run_id="r1", **kw):
    path, _ = _write(tmp_path)
    add_spectrocnn_run(conn, path, run_id, **kw)
    return path


def _row(conn, event_id):
    cur = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,))
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))


def test_import(conn, tmp_path):
    path, n_tr = _write(tmp_path)
    before = _dump(conn)
    stats = add_spectrocnn_run(conn, path, "r1", spectrogram_standard="legacy-2026-06")
    assert stats == {"events": 6, "skipped": 1, "traces": 12, "unknown_event_ids": 1}
    run = conn.execute("SELECT * FROM spectrocnn_runs").fetchall()
    assert len(run) == 1
    r = dict(zip([d[0] for d in conn.execute("SELECT * FROM spectrocnn_runs").description], run[0]))
    assert (r["model"], r["weights"], r["noise_bias"]) == ("v20", "w.pt", 0.0)
    assert r["events_sha256"] == hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert r["spectrogram_standard"] == "legacy-2026-06" and r["n_traces"] == 12
    assert conn.execute("SELECT COUNT(*) FROM spectrocnn_events").fetchone()[0] == 7
    assert conn.execute(
        "SELECT COUNT(*) FROM spectrocnn_events WHERE status='skipped'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM spectrocnn_traces").fetchone()[0] == n_tr - 2
    t = conn.execute("SELECT network, station, location, band, has_pick FROM spectrocnn_traces"
                     " LIMIT 1").fetchone()
    assert (t[0], t[4]) == ("FR", 1)  # network split from trace_id, bool -> 1
    assert _dump(conn) == before  # step A never touches events


def test_unknown_ids_not_inserted(conn, tmp_path):
    _imported(conn, tmp_path)
    assert conn.execute(
        "SELECT COUNT(*) FROM spectrocnn_events WHERE event_id='e_ghost'").fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM spectrocnn_traces WHERE event_id='e_ghost'").fetchone()[0] == 0


def test_run_guard(conn, tmp_path):
    path = _imported(conn, tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        add_spectrocnn_run(conn, path, "r1")
    add_spectrocnn_run(conn, path, "r1", replace=True)
    assert conn.execute("SELECT COUNT(*) FROM spectrocnn_events").fetchone()[0] == 7
    assert conn.execute("SELECT COUNT(*) FROM spectrocnn_traces").fetchone()[0] == 12
    add_spectrocnn_run(conn, path, "r2")
    assert conn.execute("SELECT COUNT(DISTINCT run_id) FROM spectrocnn_events").fetchone()[0] == 2


@pytest.mark.parametrize("col", ["pred_class", "hdq50", "n_traces_NO", "model"])
def test_required_column_missing(conn, tmp_path, col):
    path, _ = _write(tmp_path, drop=[col])
    with pytest.raises(ValueError, match=col):
        add_spectrocnn_run(conn, path, "r1")
    assert conn.execute("SELECT COUNT(*) FROM spectrocnn_runs").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM spectrocnn_events").fetchone()[0] == 0


def test_model_must_be_unique(conn, tmp_path):
    rows = [dict(r) for r in EVENTS]
    rows[0]["model"] = "other"
    path, _ = _write(tmp_path, events=rows)
    with pytest.raises(ValueError, match="model"):
        add_spectrocnn_run(conn, path, "r1")


@pytest.mark.parametrize("rule,expected", [
    ("api", {(1, 1): True, (2, 1): False, (3, 2): False, (4, 3): False, (5, 4): False,
             (8, 6): False, (8, 7): False, (0, 0): False}),
    ("ge75_le1", {(1, 1): True, (2, 1): False, (3, 2): False, (4, 3): True, (5, 4): True,
                  (8, 6): False, (8, 7): True, (0, 0): False}),
    ("ge75_le2", {(1, 1): True, (2, 1): False, (3, 2): False, (4, 3): True, (5, 4): True,
                  (8, 6): True, (8, 7): True, (0, 0): False}),
])
def test_is_noise(rule, expected):
    for (n, k), want in expected.items():
        assert is_noise(n, k, rule) is want, (rule, n, k)
    with pytest.raises(ValueError):
        is_noise(1, 1, "nope")


def test_dry_run_changes_nothing(conn, tmp_path):
    _imported(conn, tmp_path)
    before = _dump(conn)
    res = apply_spectrocnn_event_type(conn, "r1", dry_run=True)
    assert _dump(conn) == before
    assert res["dry_run"] and res["n_changed"] == 3  # e_null, e_cnn_eq, e_rs
    assert res["turned_noise_by_nb_agencies"] == {"0": 1, "1": 0, ">=2": 0}
    assert res["crosstab"][("earthquake", NOISE_EVENT_TYPE)] == 1
    assert res["event_type_after"].get(NOISE_EVENT_TYPE) == 1 and NOISE_EVENT_TYPE not in res["event_type_before"]


def test_commit_rules(conn, tmp_path):
    _imported(conn, tmp_path)
    apply_spectrocnn_event_type(conn, "r1", dry_run=False)

    r = _row(conn, "e_null")
    assert (r["event_type"], r["event_type_source"]) == ("earthquake", "spectrocnn")
    assert r["spectrocnn_class"] == "EQ" and r["spectrocnn_run_id"] == "r1"
    assert r["spectrocnn_noise_rule"] == "ge75_le1" and r["spectrocnn_station_count"] == 6
    assert json.loads(r["event_type_agencies_json"]) == {"SPECTROCNN": "earthquake"}

    r = _row(conn, "e_cnn_eq")
    assert r["event_type"] == NOISE_EVENT_TYPE and r["spectrocnn_class"] == "NO"
    assert r["spectrocnn_probability"] == pytest.approx(0.7)  # p_NO_median
    assert r["spectrocnn_certainty"] is None
    assert conn.execute("SELECT event_type FROM event_type_agencies WHERE event_id='e_cnn_eq'"
                        " AND agency_name='SPECTROCNN'").fetchone()[0] == NOISE_EVENT_TYPE

    r = _row(conn, "e_cnn_qb")
    assert r["event_type"] == "quarry blast" and r["spectrocnn_probability"] == pytest.approx(0.9)
    assert r["spectrocnn_certainty"] == pytest.approx(0.05)

    r = _row(conn, "e_agency")  # agency type never changes, v20 disagreement stays visible
    assert (r["event_type"], r["event_type_source"]) == ("earthquake", "single:LDG")
    assert r["spectrocnn_class"] == "NO"
    assert json.loads(r["event_type_agencies_json"]) == {"LDG": "earthquake",
                                                         "SPECTROCNN": NOISE_EVENT_TYPE}
    assert conn.execute("SELECT event_type FROM event_type_agencies WHERE event_id='e_agency'"
                        ).fetchone()[0] == NOISE_EVENT_TYPE

    r = _row(conn, "e_cons")
    assert (r["event_type"], r["event_type_source"]) == ("quarry blast", "consensus")
    assert set(json.loads(r["event_type_agencies_json"])) == {"LDG", "BCSF", "SPECTROCNN"}

    r = _row(conn, "e_skip")  # only the run id is set
    assert r["spectrocnn_run_id"] == "r1" and r["spectrocnn_class"] is None
    assert (r["event_type"], r["event_type_source"]) == ("earthquake", "spectrocnn")

    assert _row(conn, "e_out")["spectrocnn_run_id"] is None  # untouched
    assert _row(conn, "e_out")["event_type"] == "earthquake"

    assert _row(conn, "e_rs")["event_type"] == "rockslide"


def test_keep_spectrocnn_types(conn, tmp_path):
    _imported(conn, tmp_path)
    apply_spectrocnn_event_type(conn, "r1", overwrite_spectrocnn=False, dry_run=False)
    r = _row(conn, "e_cnn_eq")
    assert r["event_type"] == "earthquake"            # old 2-class type kept...
    assert r["spectrocnn_class"] == "NO" and r["spectrocnn_run_id"] == "r1"   # ...columns filled
    assert _row(conn, "e_null")["event_type"] == "earthquake"  # NULL rows still typed


def test_api_rule(conn, tmp_path):
    _imported(conn, tmp_path)
    apply_spectrocnn_event_type(conn, "r1", noise_rule="api", dry_run=False)
    r = _row(conn, "e_cnn_eq")
    assert r["event_type"] == "earthquake" and r["spectrocnn_class"] == "EQ"
    assert r["spectrocnn_noise_rule"] == "api"
    assert r["spectrocnn_probability"] == pytest.approx(0.8)


def test_idempotent(conn, tmp_path):
    _imported(conn, tmp_path)
    apply_spectrocnn_event_type(conn, "r1", dry_run=False)
    first = _dump(conn)
    apply_spectrocnn_event_type(conn, "r1", dry_run=False)
    assert _dump(conn) == first


def test_report_csv(conn, tmp_path):
    _imported(conn, tmp_path)
    out = tmp_path / "changes.csv"
    apply_spectrocnn_event_type(conn, "r1", dry_run=True, report_csv=str(out))
    df = pd.read_csv(out)
    assert sorted(df["event_id"]) == ["e_cnn_eq", "e_null", "e_rs"]
    assert {"old_event_type", "new_event_type", "n_traces_NO", "nb_agencies"} <= set(df.columns)


def test_unknown_run(conn):
    with pytest.raises(ValueError, match="not found"):
        apply_spectrocnn_event_type(conn, "nope")


def test_view_exposes_class_and_hides_noise():
    assert "e.spectrocnn_class" in EVENT_COORDINATES_VIEW
    assert "e.spectrocnn_run_id" in EVENT_COORDINATES_VIEW
    assert "'not existing'" in EVENT_COORDINATES_VIEW


def test_schema_migration_on_old_events_table(tmp_path):
    from dbclust.inject_spatialite import _ensure_spectrocnn_schema

    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE events (event_id TEXT PRIMARY KEY, event_type TEXT)")
    _ensure_spectrocnn_schema(c)
    cols = {r[1] for r in c.execute("PRAGMA table_info(events)")}
    assert {"spectrocnn_run_id", "spectrocnn_class", "spectrocnn_noise_rule"} <= cols
    _ensure_spectrocnn_schema(c)  # idempotent
