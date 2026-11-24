"""injectdb --add-noise-score and the event_review view."""
import json
import sqlite3

import pandas as pd
import pytest

from dbclust.inject_spatialite import EVENT_COORDINATES_VIEW, create_tables
from dbclust.noise_score import EVENT_REVIEW_VIEW, SCORE_FEATURES, add_noise_score

EVENTS = {"e_real": (None, "earthquake"), "e_fake": ("noise_silent", "not existing"), "e_none": (None, "earthquake")}


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    c.execute("ALTER TABLE origins ADD COLUMN geometry BLOB")      # added by SpatiaLite on a real database
    for eid, (fake, etype) in EVENTS.items():
        c.execute("INSERT INTO events (event_id, event_type, spectrocnn_fake_reason) VALUES (?,?,?)", (eid, etype, fake))
        c.execute("INSERT INTO origins (id, event_id, preferred, latitude, longitude) VALUES (?,?,1,48,7)",
                  (eid + "/o", eid))
    c.execute("INSERT INTO magnitudes (id, origin_id, event_id, magnitude, magnitude_type, preferred, quality) "
              "VALUES ('m1','e_fake/o','e_fake',1.9,'MLv',1,'D')")
    c.execute(EVENT_COORDINATES_VIEW)
    c.execute(EVENT_REVIEW_VIEW)
    c.commit()
    yield c
    c.close()


def _write(tmp_path, scores, name="ns"):
    rows = [dict(event_id=e, score=s, **{f: 0.5 for f in SCORE_FEATURES}) for e, s in scores.items()]
    p = tmp_path / f"{name}.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    (tmp_path / f"{name}.json").write_text(json.dumps({"model": "hgb", "target": "fake", "features": SCORE_FEATURES,
                                                       "auc_fake_vs_real": 0.95}))
    return str(p)


def _q(c, sql, *a):
    return c.execute(sql, a).fetchall()


def test_dry_run_and_import(conn, tmp_path):
    p = _write(tmp_path, {"e_real": 0.1, "e_fake": 0.15, "e_ghost": 0.9})
    s = add_noise_score(conn, p, "ns1")
    assert (s["dry_run"], s["events"], s["unknown_event_ids"], s["score_lt_0.2"]) == (True, 2, 1, 2)
    assert _q(conn, "SELECT COUNT(*) FROM event_noise_scores") == [(0,)]
    add_noise_score(conn, p, "ns1", magnitude_run_id="mlv-x", dry_run=False)
    assert _q(conn, "SELECT model, auc, magnitude_run_id, active, n_events FROM noise_score_runs") == \
        [("hgb", 0.95, "mlv-x", 1, 2)]
    with pytest.raises(ValueError, match="already exists"):
        add_noise_score(conn, p, "ns1", dry_run=False)


def test_review_view_shows_fake_events_with_their_score(conn, tmp_path):
    add_noise_score(conn, _write(tmp_path, {"e_real": 0.1, "e_fake": 0.15}), "ns1", dry_run=False)
    r = dict((e, (f, m, q, s)) for e, f, m, q, s in _q(
        conn, "SELECT event_id, is_fake, magnitude, magnitude_quality, noise_score FROM event_review"))
    assert r == {"e_real": (0, None, None, 0.1), "e_fake": (1, 1.9, "D", 0.15), "e_none": (0, None, None, None)}
    # event_coordinates still hides the fake event
    assert {e for (e,) in _q(conn, "SELECT event_id FROM event_coordinates")} == {"e_real", "e_none"}


def test_only_the_active_score_is_shown(conn, tmp_path):
    add_noise_score(conn, _write(tmp_path, {"e_real": 0.1}, "a"), "a", dry_run=False)
    add_noise_score(conn, _write(tmp_path, {"e_real": 0.7}, "b"), "b", dry_run=False)
    assert _q(conn, "SELECT score_id FROM noise_score_runs WHERE active=1") == [("b",)]
    assert _q(conn, "SELECT noise_score_id, noise_score FROM event_review WHERE event_id='e_real'") == [("b", 0.7)]
    add_noise_score(conn, _write(tmp_path, {"e_real": 0.2}, "a"), "a", replace=True, dry_run=False)
    assert _q(conn, "SELECT noise_score_id, noise_score FROM event_review WHERE event_id='e_real'") == [("a", 0.2)]
    assert _q(conn, "SELECT COUNT(*) FROM event_noise_scores") == [(2,)]


@pytest.mark.parametrize("bad, match", [({"drop": "r_loga_logd"}, "r_loga_logd"), ({"score": 1.5}, r"\[0, 1\]")])
def test_bad_input(conn, tmp_path, bad, match):
    p = _write(tmp_path, {"e_real": 0.1})
    df = pd.read_csv(p)
    if "drop" in bad:
        df = df.drop(columns=bad["drop"])
    else:
        df["score"] = bad["score"]
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match=match):
        add_noise_score(conn, p, "x")
