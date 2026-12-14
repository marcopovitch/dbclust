"""Regression tests for the independent review of 2026-12-08
(notes/revues/PLAN_CORRECTIF_REVUE_INDEPENDANTE_2026-12-08.md)."""
import datetime as dt
import logging
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core.event import Arrival, Comment, Event, Origin, Pick, ResourceIdentifier

from dbclust.datetime_utils import iso_to_sqlite
from dbclust.preprocessing_picks import deduplicate_picks_by_time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Utils"))

logging.disable(logging.WARNING)


# --- H1: a NaT phase_time no longer wins the time group of a valid pick ---

def test_nat_phase_time_does_not_drop_the_valid_pick():
    t = pd.Timestamp("2024-01-01T00:00:00", tz="UTC")
    df = pd.DataFrame(
        {
            "station_id": ["FR.STA", "FR.STA"],
            "channel": ["00.HH", "00.HH"],
            "phase_type": ["P", "P"],
            "phase_time": [t, pd.NaT],
            "phase_score": [0.3, 0.9],
            "phase_evaluation": ["automatic", "automatic"],
            "phase_method": ["PHASENET", "PHASENET"],
            "event_id": [None, None],
            "agency": ["RENASS", "RENASS"],
        }
    )
    out = deduplicate_picks_by_time(df, 5.0, 5.0)
    assert len(out) == 1
    assert out["phase_time"].iloc[0] == t


# --- H3: db2dbclust --from/--to compare in the stored format ---

@pytest.mark.parametrize(
    "value, expected",
    [
        ("2023-01-01T00:00:00", "2023-01-01 00:00:00"),
        ("2023-01-01T00:00:00Z", "2023-01-01 00:00:00"),
        ("2023-01-01T02:00:00+02:00", "2023-01-01 00:00:00"),
    ],
)
def test_iso_to_sqlite(value, expected):
    assert iso_to_sqlite(value) == expected


def test_from_time_keeps_the_first_day():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE o (time TEXT)")
    conn.executemany(
        "INSERT INTO o VALUES (?)", [("2023-01-01 10:00:00",), ("2023-01-02 10:00:00",)]
    )
    rows = conn.execute(
        "SELECT time FROM o WHERE time >= ?", (iso_to_sqlite("2023-01-01T00:00:00"),)
    ).fetchall()
    assert len(rows) == 2


# --- H2: the sliding window uses parallel.local.oversubscription_factor ---

def test_max_inflight_uses_local_oversubscription(tmp_path, monkeypatch):
    from test_executor_checkpoint import FakeExecutor, make_cfg

    cfg = make_cfg(tmp_path, n_partitions=2)
    cfg.parallel.local.oversubscription_factor = 3
    ex = FakeExecutor(cfg, {0: True, 1: True})
    seen = {}
    monkeypatch.setattr(
        ex, "_process_results_windowed",
        lambda parts, pmap, max_inflight, **kw: seen.setdefault("m", max_inflight) and [],
    )
    ex._run_initialized()
    assert seen["m"] == 2 * 3


# --- M2: degenerate MAD still applies the absolute threshold ---

def _mad_locator(abs_threshold=0.1):
    from dbclust.localization import NllLoc

    loc = NllLoc.__new__(NllLoc)
    loc.enable_time_weight_outlier_filter = True
    loc.time_weight_outlier_min_picks = 3
    loc.time_weight_outlier_mad_factor = 3.0
    loc.time_weight_outlier_absolute_threshold = abs_threshold
    loc.keep_manual_picks = False
    return loc


def _event_with_weights(weights):
    picks, arrivals = [], []
    for w in weights:
        p = Pick(time=UTCDateTime(0), evaluation_mode="automatic")
        picks.append(p)
        arrivals.append(Arrival(pick_id=p.resource_id, phase="P", time_weight=w))
    return Event(picks=picks), Origin(arrivals=arrivals)


def test_mad_zero_applies_absolute_threshold():
    ev, o = _event_with_weights([1.0, 1.0, 1.0, 1.0, 0.0])
    out = _mad_locator()._detect_mad_outliers(ev, o)
    assert [a.time_weight for a in out] == [0.0]


def test_mad_zero_majority_null_flags_nothing():
    ev, o = _event_with_weights([0.0, 0.0, 0.0, 1.0, 1.0])
    assert _mad_locator()._detect_mad_outliers(ev, o) == []


# --- M5: empty PyOcto sidecar merge keeps the event ---

def test_preloc_empty_merge_no_exception(tmp_path):
    from dbclust.localization import make_preloc_origin

    vel = tmp_path / "x.vel"
    vel.write_text("h\nh\n2024-01-01T00:00:00\n48.0\n7.0\n5000\n0\nmodel\n")
    picks = tmp_path / "x-picks.csv"
    picks.write_text("station,phase,time,residual\nFR.A.00.HHZ,P,2024-01-01T00:00:02,0.1\n")
    sta = tmp_path / "x-sta.csv"
    sta.write_text("id,latitude,longitude,elevation\nFR.B.00.HHZ,48,7,0\n")
    assert make_preloc_origin(str(vel), str(picks), str(sta), {"agency_id": "XX"}) == (None, None)

    sta.write_text("id,latitude,longitude,elevation\nFR.A.00.HHZ,48,7.1,0\n")
    origin, picks_list = make_preloc_origin(str(vel), str(picks), str(sta), {"agency_id": "XX"})
    assert origin.creation_info.agency_id == "XX"
    assert origin.arrivals[0].creation_info.agency_id == "XX"
    d = origin.arrivals[0].distance
    assert origin.quality.minimum_distance == d
    assert origin.quality.maximum_distance == d
    assert origin.quality.median_distance == d
    assert len(picks_list) == 1


# --- M6: associator.min_node_size is optional and ignored ---

def test_associator_min_node_size_optional():
    from dbclust.config import Associator

    fields = Associator.__dataclass_fields__
    assert fields["min_node_size"].default is None


# --- M8 / M9: FDSNWS radius without centre, catalog name ---

@pytest.fixture
def fdsn_db(tmp_path):
    db = tmp_path / "cat.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE event_coordinates (event_id TEXT, time TEXT, latitude REAL, "
        "longitude REAL, depth_km REAL, magnitude REAL, geometry BLOB)"
    )
    conn.execute(
        "INSERT INTO event_coordinates VALUES "
        "('ev1', '2024-01-01 00:00:00', 48.0, 7.0, 5.0, 1.0, NULL)"
    )
    conn.commit()
    conn.close()
    return str(db)


def _get(db, **params):
    """Call the route directly (no httpx), as tests/test_fdsnws_max_events.py."""
    import inspect

    from fastapi import HTTPException
    from fdsnws.server import create_app

    app = create_app(db, max_events=None)
    route = next(r for r in app.routes if getattr(r, "path", "") == "/fdsnws/event/1/query")
    kwargs = {
        name: getattr(p.default, "default", p.default)
        for name, p in inspect.signature(route.endpoint).parameters.items()
        if name != "request"
    }
    kwargs.update(params)
    try:
        resp = route.endpoint(request=None, **kwargs)
    except HTTPException as e:
        return e.status_code, e.detail
    return resp.status_code, resp.body.decode() if resp.body else ""


def test_radius_without_centre_is_rejected(fdsn_db):
    assert _get(fdsn_db, minradius=0.5, format="json")[0] == 400


def test_catalog_param_names_the_text_catalog(fdsn_db, monkeypatch):
    import fdsnws.server as server
    from fastapi.responses import Response

    seen = {}

    def fake_text(results, catalog=""):
        seen["catalog"] = catalog
        return Response(status_code=200)

    monkeypatch.setattr(server, "generate_text_response", fake_text)
    assert _get(fdsn_db, format="text", catalog="MYCAT")[0] == 200
    assert seen["catalog"] == "MYCAT"
    _get(fdsn_db, format="text")
    assert seen["catalog"] == "cat.db"


def test_geometry_not_in_json(fdsn_db):
    import json

    code, body = _get(fdsn_db, format="json")
    assert code == 200
    assert "geometry" not in json.loads(body)["events"][0]


# --- M13: gt5 backfills azimuthal_gap columns on old databases ---

def test_gt5_backfills_gap_columns():
    from dbclust.gt5 import compute_gt5_score

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE origins (id INTEGER, event_id TEXT, preferred INTEGER)")
    conn.execute("INSERT INTO origins VALUES (1, 'e', 1)")
    conn.execute(
        "CREATE TABLE arrivals (origin_id INTEGER, pick_id INTEGER, azimuth REAL, "
        "distance REAL, name TEXT, time_weight REAL)"
    )
    conn.execute("CREATE TABLE picks (id INTEGER, station_name TEXT)")
    compute_gt5_score(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(origins)")}
    assert {"azimuthal_gap", "secondary_azimuthal_gap"} <= cols


# --- M15: match_bulletins distance uses both longitudes ---

def test_pseudo_dist_uses_first_longitude():
    import match_bulletins as mb

    p1 = SimpleNamespace(lat=45.0, lon=6.0, T0=dt.datetime(2024, 1, 1))
    p2 = SimpleNamespace(lat=45.0, lon=7.0, T0=dt.datetime(2024, 1, 1))
    # 1 degree of longitude at 45N is ~79 km; vmean=1 km/s -> ~79 s
    assert mb.compute_pseudo_dist(p1, p2, 1.0) == pytest.approx(78.8, abs=1.0)


# --- L7: qml2dbclust keeps the pick's own probability ---

def test_qml2dbclust_pick_probability():
    import qml2dbclust as q

    p = Pick(comments=[Comment(text='{"probability": {"name": "RENASS", "value": 0.42}}')])
    assert q._pick_probability(p) == pytest.approx(0.42)
    assert q._pick_probability(Pick()) == 1.0


# --- P1: noise-S absorption picks the same P as the former scan ---

class _Ph:
    def __init__(self, net, sta, phase, t):
        self.network, self.station, self.phase, self.time = net, sta, phase, t

    def is_p(self):
        return self.phase == "P"

    def is_s(self):
        return self.phase == "S"


def _absorb_reference(clusters, noise, phases, tt, maxd):
    idx = {id(p): i for i, p in enumerate(phases)}
    rest = []
    for s in noise:
        if not s.is_s():
            rest.append(s)
            continue
        i_s, done = idx.get(id(s)), False
        for c in clusters:
            for p in c:
                if not (p.is_p() and p.network == s.network and p.station == s.station):
                    continue
                if s.time <= p.time:
                    continue
                i_p = idx.get(id(p))
                if i_s is None or i_p is None or tt[i_p, i_s] > maxd:
                    continue
                c.append(s)
                done = True
                break
            if done:
                break
        if not done:
            rest.append(s)
    return clusters, rest


def test_absorb_noise_s_picks_matches_reference():
    from dbclust.clusterize import Clusterize

    rng = np.random.default_rng(1)
    for _ in range(50):
        phases = [
            _Ph("FR", f"S{rng.integers(4)}", rng.choice(["P", "S"]), float(rng.random() * 20))
            for _ in range(40)
        ]
        tt = rng.random((40, 40)) * 2
        ids = rng.integers(-1, 3, 40)
        clusters_a = [[p for p, c in zip(phases, ids) if c == k] for k in range(3)]
        clusters_b = [list(c) for c in clusters_a]
        noise = [p for p, c in zip(phases, ids) if c == -1]
        ca, ra = Clusterize._absorb_noise_s_picks(clusters_a, list(noise), phases, tt, 1.0)
        cb, rb = _absorb_reference(clusters_b, list(noise), phases, tt, 1.0)
        assert [[id(p) for p in c] for c in ca] == [[id(p) for p in c] for c in cb]
        assert [id(p) for p in ra] == [id(p) for p in rb]


# --- M1 (rejected, intended): P-S-dropped picks stay orphans ---

def test_ps_dropped_picks_stay_orphans():
    """Picks dropped by filter_incoherent_ps_pairs are in no cluster and must
    stay available to reserve consolidation. See AGENTS.md 'P-S-dropped picks
    stay orphans for the reserve'."""
    from dbclust.dbclust2pyocto import _orphan_picks

    def pk(sta, phase, sec):
        return SimpleNamespace(
            network="FR", station=sta, phase=phase,
            time=UTCDateTime(2024, 1, 1, 0, 0, sec),
        )

    kept = [pk("A", "P", 1), pk("A", "S", 3)]
    dropped = [pk("B", "P", 2), pk("B", "S", 9)]  # incoherent S-P pair
    orphans = _orphan_picks(kept + dropped, [kept])
    assert orphans == dropped
