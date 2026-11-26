"""injectdb --apply-spectrocnn-event-type --noise-rule fake_silence (v20 + silence score)."""
import json
import math
import sqlite3

import pandas as pd
import pytest

from dbclust.inject_spatialite import (
    NOISE_EVENT_TYPE,
    add_spectrocnn_run,
    apply_spectrocnn_event_type,
    create_tables,
    fake_reason,
    far_silent_big,
)

EV_COLS = ["event_id", "status", "skip_reason", "pred_class", "p_EQ", "p_QB", "p_XP", "p_RS", "p_LS",
           "p_NO", "hdq50", "hdq50mad", "proba_count", "n_traces_agree", "n_traces_NO", "p_NO_median",
           "n_ok", "n_ok_NO", "model", "weights", "noise_bias"]


def _ev(event_id, pred, n, k, n_ok=None, n_ok_no=None):
    n_ok = n if n_ok is None else n_ok
    n_ok_no = k if n_ok_no is None else n_ok_no
    return dict(zip(EV_COLS, [event_id, "classified", None, pred, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9,
                              0.05, n, n - k, k, 0.8, n_ok, n_ok_no, "v20", "w.h5", 4.0]))


def _skip(event_id, reason):
    return dict(zip(EV_COLS, [event_id, "skipped", reason] + [None] * (len(EV_COLS) - 3)))


# merged events CSV (classified + skipped rows), as merge_v20_all.py writes it
EVENTS = [
    _ev("noise_silent", "EQ", 5, 4),           # ge75_le1, silence 0.5 -> fake
    _ev("noise_heard", "EQ", 5, 4),            # ge75_le1, silence 0.2 -> v20 EQ
    _ev("api_no_heard", "NO", 3, 3),           # all NO, silence 0.1 -> not fake, keeps 2-class type
    _skip("nousable_silent", "no usable trace (2 excluded)"),   # silence 0.9 -> fake
    _skip("nousable_heard", "no usable trace (0 excluded)"),    # silence 0.3 -> untouched
    _skip("not_cached", "not in the cache"),                    # silence 0.9 -> untouched
    _ev("ls_noise", "LS", 6, 4),               # 2 non-NO, silence 0.7 -> fake
    _ev("ls_weak_silence", "LS", 6, 4),        # silence 0.5 < 0.6 -> landslide
    _ev("ls_real", "LS", 6, 2),                # 4 non-NO -> landslide
    _ev("agency_fake", "EQ", 4, 4),            # LDG event, silence 0.8 -> fake flag, LDG type kept
    _ev("no_silence", "NO", 4, 4),             # no silence score -> not fake, keeps type
]
SILENCE = {"noise_silent": 0.5, "noise_heard": 0.2, "api_no_heard": 0.1, "nousable_silent": 0.9,
           "nousable_heard": 0.3, "not_cached": 0.9, "ls_noise": 0.7, "ls_weak_silence": 0.5,
           "ls_real": 0.95, "agency_fake": 0.8}
AGENCY = {"agency_fake": ("earthquake", "single:LDG", '{"LDG": "earthquake"}', 1)}


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    for i, e in enumerate(r["event_id"] for r in EVENTS):
        t, src, js, nb = AGENCY.get(e, ("earthquake", "spectrocnn", '{"SPECTROCNN": "earthquake"}', 0))
        c.execute("INSERT INTO events (event_id, event_type, event_type_source, event_type_agencies_json,"
                  " nb_agencies) VALUES (?,?,?,?,?)", (e, t, src, js, nb))
        c.execute("INSERT INTO origins (id, event_id, preferred) VALUES (?,?,1)", (100 + i, e))
        c.execute("INSERT INTO origins (id, event_id, preferred) VALUES (?,?,0)", (500 + i, e))
        if e in SILENCE:
            c.execute("INSERT INTO silence_scores (origin_id, score) VALUES (?,?)", (100 + i, SILENCE[e]))
            c.execute("INSERT INTO silence_scores (origin_id, score) VALUES (?,?)", (500 + i, 0.0))
    c.commit()
    path = tmp_path / "all.events.csv"
    pd.DataFrame(EVENTS).to_csv(path, index=False)
    add_spectrocnn_run(c, str(path), "r1", import_traces=False)
    yield c
    c.close()


def _row(conn, event_id):
    cur = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,))
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))


def test_merged_csv_import(conn):
    st = dict(conn.execute("SELECT status, COUNT(*) FROM spectrocnn_events GROUP BY status").fetchall())
    assert st == {"classified": 8, "skipped": 3}
    assert conn.execute("SELECT skip_reason FROM spectrocnn_events WHERE event_id='not_cached'"
                        ).fetchone()[0] == "not in the cache"


@pytest.mark.parametrize("args,want", [
    (("classified", None, "EQ", 5, 4, 5, 4, 0.4), "noise_silent"),
    (("classified", None, "EQ", 5, 4, 5, 4, 0.39), None),
    (("classified", None, "EQ", 5, 3, 5, 3, 0.9), None),            # 2 non-NO: not ge75_le1
    (("skipped", "no usable trace (1 excluded)", None, None, None, None, None, 0.4), "no_usable_trace_silent"),
    (("skipped", "not in the cache", None, None, None, None, None, 1.0), None),
    (("classified", None, "RS", 6, 4, 6, 4, 0.6), "mass_movement_noise"),
    (("classified", None, "LS", 6, 3, 6, 3, 0.9), None),            # 3 non-NO
    (("classified", None, "QB", 6, 4, 6, 4, 0.9), None),            # not RS/LS
    (("classified", None, "EQ", 4, 4, 4, 4, None), None),
    (("classified", None, "EQ", 4, 4, 4, 4, math.nan), None),
    (("classified", None, "QB", 8, 6, 8, 6, 0.8), "noise_silent_2"),   # 75 % NO, 2 others, silence 0.8
    (("classified", None, "QB", 11, 9, 11, 9, 0.85), "noise_silent_2"),
    (("classified", None, "QB", 8, 6, 8, 6, 0.79), None),              # silence < 0.8
    (("classified", None, "EQ", 7, 5, 7, 5, 0.9), None),               # 71 % NO
    (("classified", None, "EQ", 9, 6, 9, 6, 0.9), None),               # 3 others
    (("classified", None, "LS", 8, 6, 8, 6, 0.7), "mass_movement_noise"),  # mass movement first
])
def test_fake_reason(args, want):
    assert fake_reason(*args) == want


def test_dry_run_counts(conn):
    before = conn.execute("SELECT * FROM events ORDER BY event_id").fetchall()
    res = apply_spectrocnn_event_type(conn, "r1", noise_rule="fake_silence", dry_run=True)
    assert conn.execute("SELECT * FROM events ORDER BY event_id").fetchall() == before
    assert res["fake_by_reason"] == {"noise_silent": 2, "no_usable_trace_silent": 1,
                                     "mass_movement_noise": 1}
    assert res["fake_by_nb_agencies"] == {"0": 3, "1": 1, ">=2": 0}
    assert res["silence_missing"] == 1


def test_commit(conn):
    apply_spectrocnn_event_type(conn, "r1", noise_rule="fake_silence", dry_run=False)

    def check(e, typ, src, cls, reason):
        r = _row(conn, e)
        assert (r["event_type"], r["event_type_source"], r["spectrocnn_class"],
                r["spectrocnn_fake_reason"]) == (typ, src, cls, reason), e
        return r

    r = check("noise_silent", NOISE_EVENT_TYPE, "spectrocnn", "NO", "noise_silent")
    assert r["spectrocnn_probability"] == pytest.approx(0.8) and r["spectrocnn_certainty"] is None
    assert r["spectrocnn_noise_rule"] == "fake_silence"
    check("noise_heard", "earthquake", "spectrocnn", "EQ", None)
    r = check("api_no_heard", "earthquake", "spectrocnn", "NO", None)   # previous type kept
    assert json.loads(r["event_type_agencies_json"]) == {"SPECTROCNN": "earthquake"}
    r = check("nousable_silent", NOISE_EVENT_TYPE, "spectrocnn", "NO", "no_usable_trace_silent")
    assert r["spectrocnn_station_count"] is None
    r = check("nousable_heard", "earthquake", "spectrocnn", None, None)
    assert r["spectrocnn_run_id"] == "r1"
    check("not_cached", "earthquake", "spectrocnn", None, None)
    check("ls_noise", NOISE_EVENT_TYPE, "spectrocnn", "NO", "mass_movement_noise")
    check("ls_weak_silence", "landslide", "spectrocnn", "LS", None)
    check("ls_real", "landslide", "spectrocnn", "LS", None)
    r = check("agency_fake", "earthquake", "single:LDG", "NO", "noise_silent")
    assert json.loads(r["event_type_agencies_json"]) == {"LDG": "earthquake", "SPECTROCNN": NOISE_EVENT_TYPE}
    check("no_silence", "earthquake", "spectrocnn", "NO", None)


def test_idempotent_and_rule_switch(conn):
    apply_spectrocnn_event_type(conn, "r1", noise_rule="fake_silence", dry_run=False)
    first = conn.execute("SELECT * FROM events ORDER BY event_id").fetchall()
    apply_spectrocnn_event_type(conn, "r1", noise_rule="fake_silence", dry_run=False)
    assert conn.execute("SELECT * FROM events ORDER BY event_id").fetchall() == first
    apply_spectrocnn_event_type(conn, "r1", noise_rule="ge75_le1", dry_run=False)
    assert conn.execute("SELECT COUNT(*) FROM events WHERE spectrocnn_fake_reason IS NOT NULL"
                        ).fetchone()[0] == 0


def test_needs_silence_table(tmp_path):
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    c.execute("DROP TABLE silence_scores")
    c.execute("INSERT INTO events (event_id) VALUES ('noise_silent')")
    c.commit()
    path = tmp_path / "x.events.csv"
    pd.DataFrame(EVENTS[:1]).to_csv(path, index=False)
    add_spectrocnn_run(c, str(path), "r1", import_traces=False)
    with pytest.raises(ValueError, match="silence_scores"):
        apply_spectrocnn_event_type(c, "r1", noise_rule="fake_silence")


# ---- small-event protection ----------------------------------------------------------------------------------

def _small_conn(tmp_path, mlv, n_auto, n_manual=0, pred="EQ", n=5, k=4, agency=None):
    """One event that fake_silence calls fake (noise_silent), with a preferred magnitude and picks."""
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    t, src, js, nb = agency or ("earthquake", "spectrocnn", '{"SPECTROCNN": "earthquake"}', 0)
    c.execute("INSERT INTO events (event_id, event_type, event_type_source, event_type_agencies_json, nb_agencies)"
              " VALUES ('e1',?,?,?,?)", (t, src, js, nb))
    c.execute("INSERT INTO origins (id, event_id, preferred) VALUES (1, 'e1', 1)")
    c.execute("INSERT INTO silence_scores (origin_id, score) VALUES (1, 0.9)")
    if mlv is not None:
        c.execute("INSERT INTO magnitudes (id, origin_id, magnitude, preferred) VALUES ('m1', 1, ?, 1)", (mlv,))
    picks = [(f"FR.S{i}", "automatic") for i in range(n_auto)] + [(f"FR.M{i}", "manual") for i in range(n_manual)]
    for i, (sta, mode) in enumerate(picks):
        c.execute("INSERT INTO picks (id, station_name, evaluation_mode) VALUES (?,?,?)", (f"p{i}", sta, mode))
        c.execute("INSERT INTO arrivals (origin_id, pick_id, time_weight) VALUES (1, ?, 1.0)", (f"p{i}",))
    c.commit()
    path = tmp_path / "small.events.csv"
    pd.DataFrame([_ev("e1", pred, n, k)]).to_csv(path, index=False)
    add_spectrocnn_run(c, str(path), "r1", import_traces=False)
    apply_spectrocnn_event_type(c, "r1", noise_rule="fake_silence", dry_run=False)
    return c


@pytest.mark.parametrize("mlv,n_auto,n_manual,protected", [
    (0.3, 5, 0, True),        # small, 5 stations
    (0.49, 6, 0, True),       # limits included: MLv < 0.5, <= 6 stations
    (0.5, 5, 0, False),       # MLv 0.5 is not small
    (0.3, 7, 0, False),       # 7 automatic stations
    (0.3, 4, 5, True),        # manual picks do not count
    (None, 4, 0, False),      # no magnitude: never protected
])
def test_small_event_protection(tmp_path, mlv, n_auto, n_manual, protected):
    c = _small_conn(tmp_path, mlv, n_auto, n_manual)
    r = _row(c, "e1")
    if protected:
        assert r["spectrocnn_fake_reason"] is None
        assert r["spectrocnn_doubt_reason"] == "small_event"
        assert (r["event_type"], r["event_type_certainty"]) == ("earthquake", "suspected")
    else:
        assert r["spectrocnn_fake_reason"] == "noise_silent"
        assert r["spectrocnn_doubt_reason"] is None
        assert (r["event_type"], r["event_type_certainty"]) == (NOISE_EVENT_TYPE, "known")
    c.close()


def test_small_event_v20_class_kept(tmp_path):
    # a protected small event classified QB by v20 (all traces but one NO) keeps the v20 type
    c = _small_conn(tmp_path, 0.2, 4, pred="QB")
    r = _row(c, "e1")
    assert (r["event_type"], r["spectrocnn_class"], r["event_type_certainty"]) == ("quarry blast", "QB", "suspected")
    c.close()


def test_small_event_all_no_is_earthquake(tmp_path):
    c = _small_conn(tmp_path, 0.2, 4, pred="NO", n=4, k=4)
    r = _row(c, "e1")
    assert (r["event_type"], r["spectrocnn_class"], r["event_type_certainty"]) == ("earthquake", "NO", "suspected")
    c.close()


def test_small_event_agency_type_kept(tmp_path):
    c = _small_conn(tmp_path, 0.2, 4, agency=("earthquake", "single:LDG", '{"LDG": "earthquake"}', 1))
    r = _row(c, "e1")
    assert (r["event_type"], r["event_type_source"]) == ("earthquake", "single:LDG")
    assert (r["spectrocnn_doubt_reason"], r["event_type_certainty"]) == ("small_event", "known")
    c.close()


def test_untyped_skipped_not_fake_becomes_suspected(tmp_path):
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    for i, (e, sil) in enumerate((("u_heard", 0.2), ("u_silent", 0.9), ("u_class", 0.1))):
        c.execute("INSERT INTO events (event_id, nb_agencies) VALUES (?, 0)", (e,))
        c.execute("INSERT INTO origins (id, event_id, preferred) VALUES (?,?,1)", (i + 1, e))
        c.execute("INSERT INTO silence_scores (origin_id, score) VALUES (?,?)", (i + 1, sil))
    c.commit()
    path = tmp_path / "u.events.csv"
    pd.DataFrame([_ev("u_class", "EQ", 5, 0), _skip("u_heard", "no usable trace (0 excluded)"),
                  _skip("u_silent", "no usable trace (0 excluded)")]).to_csv(path, index=False)
    add_spectrocnn_run(c, str(path), "r1", import_traces=False)
    apply_spectrocnn_event_type(c, "r1", noise_rule="fake_silence", dry_run=False)
    h, s = _row(c, "u_heard"), _row(c, "u_silent")
    assert (h["event_type"], h["event_type_source"], h["event_type_certainty"], h["spectrocnn_doubt_reason"]) == \
        ("earthquake", "spectrocnn", "suspected", "no_classification")
    assert (s["event_type"], s["spectrocnn_fake_reason"]) == (NOISE_EVENT_TYPE, "no_usable_trace_silent")
    c.close()


# ---- far_silent_big: distant picks, silent neighbourhood, large magnitude ---------------------------------------

@pytest.mark.parametrize("mlv,n_auto,dmin,silence,want", [
    (7.9, 5, 186.0, 0.917, True),     # sihex2013BN7BY9lIDA
    (2.9, 6, 197.0, 0.956, True),     # sihex2023BgHEQDTcqw
    (2.5, 6, 120.1, 0.9, True),       # limits: MLv >= 2.5, <= 6 stations, silence >= 0.9, dmin > 120
    (2.49, 6, 200.0, 0.95, False),    # magnitude below 2.5
    (3.0, 7, 200.0, 0.95, False),     # 7 stations
    (3.0, 5, 120.0, 0.95, False),     # nearest pick at 120 km
    (3.0, 5, 200.0, 0.89, False),     # silence below 0.9
    (None, 5, 200.0, 0.95, False),    # missing values never make a fake
    (3.0, 5, math.nan, 0.95, False),
    (3.0, 5, 200.0, None, False),
])
def test_far_silent_big(mlv, n_auto, dmin, silence, want):
    assert far_silent_big(mlv, n_auto, dmin, silence) is want


def _far_conn(tmp_path, dmin_deg, silence=0.95, mlv=3.0, n_auto=5, pred="QB", n=3, k=1, agency=None):
    """One event v20 does not call noise (QB, 1 of 3 traces NO) with picks at dmin_deg and beyond."""
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    t, src, js, nb = agency or ("quarry blast", "spectrocnn", '{"SPECTROCNN": "quarry blast"}', 0)
    c.execute("INSERT INTO events (event_id, event_type, event_type_source, event_type_agencies_json, nb_agencies)"
              " VALUES ('e1',?,?,?,?)", (t, src, js, nb))
    c.execute("INSERT INTO origins (id, event_id, preferred) VALUES (1, 'e1', 1)")
    c.execute("INSERT INTO silence_scores (origin_id, score) VALUES (1, ?)", (silence,))
    c.execute("INSERT INTO magnitudes (id, origin_id, magnitude, preferred) VALUES ('m1', 1, ?, 1)", (mlv,))
    for i in range(n_auto):
        c.execute("INSERT INTO picks (id, station_name, evaluation_mode) VALUES (?,?,'automatic')",
                  (f"p{i}", f"FR.S{i}"))
        c.execute("INSERT INTO arrivals (origin_id, pick_id, time_weight, distance) VALUES (1, ?, 1.0, ?)",
                  (f"p{i}", dmin_deg + i))
    # an unused pick close by does not count
    c.execute("INSERT INTO picks (id, station_name, evaluation_mode) VALUES ('px', 'FR.NEAR', 'automatic')")
    c.execute("INSERT INTO arrivals (origin_id, pick_id, time_weight, distance) VALUES (1, 'px', 0.0, 0.1)")
    c.commit()
    path = tmp_path / "far.events.csv"
    pd.DataFrame([_ev("e1", pred, n, k)]).to_csv(path, index=False)
    add_spectrocnn_run(c, str(path), "r1", import_traces=False)
    apply_spectrocnn_event_type(c, "r1", noise_rule="fake_silence", dry_run=False)
    return c


def test_far_silent_big_applied(tmp_path):
    c = _far_conn(tmp_path, dmin_deg=1.7)            # ~189 km
    r = _row(c, "e1")
    assert (r["spectrocnn_fake_reason"], r["event_type"], r["spectrocnn_class"]) == \
        ("far_silent_big", NOISE_EVENT_TYPE, "NO")
    c.close()


def test_far_silent_big_near_pick_not_fake(tmp_path):
    c = _far_conn(tmp_path, dmin_deg=0.9)            # ~100 km
    r = _row(c, "e1")
    assert (r["spectrocnn_fake_reason"], r["event_type"]) == (None, "quarry blast")
    c.close()


def test_far_silent_big_agency_type_kept(tmp_path):
    c = _far_conn(tmp_path, dmin_deg=1.7, agency=("earthquake", "single:SED", '{"SED": "earthquake"}', 1))
    r = _row(c, "e1")
    assert (r["spectrocnn_fake_reason"], r["event_type"], r["event_type_source"]) == \
        ("far_silent_big", "earthquake", "single:SED")
    c.close()


def test_view_has_event_type_certainty(tmp_path):
    # a protected small event is in event_coordinates with its 'suspected' certainty
    from dbclust.inject_spatialite import EVENT_COORDINATES_VIEW

    c = _small_conn(tmp_path, 0.3, 5)
    c.execute("UPDATE origins SET time = '2020-01-01T00:00:00', latitude = 45.0, longitude = 5.0 WHERE id = 1")
    c.commit()
    if "geometry" not in [r[1] for r in c.execute("PRAGMA table_info(origins)")]:
        c.execute("ALTER TABLE origins ADD COLUMN geometry BLOB")   # added by SpatiaLite in a real database
    c.execute("DROP VIEW IF EXISTS event_coordinates")   # the view SQL alone (no SpatiaLite registration)
    c.execute(EVENT_COORDINATES_VIEW)
    cols = [r[1] for r in c.execute("PRAGMA table_info(event_coordinates)")]
    assert "event_type_certainty" in cols
    assert c.execute("SELECT event_type_certainty FROM event_coordinates WHERE event_id = 'e1'").fetchone() == \
        ("suspected",)
    c.close()
