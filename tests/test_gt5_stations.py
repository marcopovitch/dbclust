"""M27 (BUG_REPORT_2026-12-05): GT criteria count distinct stations within
150 km, one azimuth per station (Bondár & McLaughlin 2009; Gallacher et al.
2025), and the DB pass never leaves stale values behind."""
import sqlite3

from obspy.core.event import Arrival, Event, Origin, Pick, WaveformStreamID

from dbclust.constants import KM_PER_DEGREE
from dbclust.gt5 import (
    compute_gallacher_gt5_score_obspy,
    compute_gt5_score,
    compute_gt5_score_obspy,
)


def _origin(stations):
    """stations: list of (code, azimuth, distance_km, phases)."""
    event = Event()
    origin = Origin(latitude=45.0, longitude=5.0, depth=5000.0)
    for code, az, dist_km, phases in stations:
        for ph in phases:
            pick = Pick(
                waveform_id=WaveformStreamID("FR", code, "00", "HHZ"), phase_hint=ph
            )
            event.picks.append(pick)
            origin.arrivals.append(
                Arrival(
                    pick_id=pick.resource_id,
                    phase=ph,
                    azimuth=az,
                    distance=dist_km / KM_PER_DEGREE,
                    time_weight=1.0,
                )
            )
    event.origins.append(origin)
    _KEEP_ALIVE.append(event)  # arrival.pick_id resolves only while picks live
    return origin


_KEEP_ALIVE = []


def test_ps_station_counted_once():
    # 5 local stations with P and S: 10 arrivals but 5 stations
    sta = [(f"S{i}", i * 72.0, 5.0 + i * 20, "PS") for i in range(5)]
    _, details = compute_gt5_score_obspy(_origin(sta))
    assert details["num_stations_150km"] == 5
    assert details["num_stations_10km"] == 1


def test_distant_stations_excluded_from_local_metrics():
    local = [(f"L{i}", i * 90.0, 50.0, "P") for i in range(4)]
    far = [("FAR", 45.0, 400.0, "P")]
    _, details = compute_gt5_score_obspy(_origin(local + far))
    assert details["num_stations_150km"] == 4
    assert details["primary_gap"] == 90.0  # the 45° far station does not count


def test_gallacher_counts_local_ps_stations_and_far_distance():
    sta = [(f"S{i}", i * 60.0, 30.0, "PS") for i in range(6)] + [("FAR", 10.0, 300.0, "P")]
    _, details = compute_gallacher_gt5_score_obspy(_origin(sta))
    assert details["num_stations_150km"] == 6
    assert details["num_stations_both_ps"] == 6
    assert details["max_distance_deg"] == 300.0 / KM_PER_DEGREE


def _db(rows, stale=True):
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE origins (id TEXT, event_id TEXT, preferred INTEGER,
            azimuthal_gap REAL, secondary_azimuthal_gap REAL,
            gt5_status BOOLEAN, delta_U FLOAT,
            num_stations_10km INTEGER, num_stations_150km INTEGER);
        CREATE TABLE picks (id TEXT, station_name TEXT);
        CREATE TABLE arrivals (origin_id TEXT, pick_id TEXT, name TEXT,
            azimuth REAL, distance REAL, time_weight REAL);
        """
    )
    conn.execute(
        "INSERT INTO origins VALUES ('o1', 'e1', 1, NULL, NULL, ?, ?, ?, ?)",
        (1, 0.1, 99, 99) if stale else (None, None, None, None),
    )
    for i, (sta, az, dist_km, ph) in enumerate(rows):
        conn.execute("INSERT INTO picks VALUES (?, ?)", (f"p{i}", sta))
        conn.execute(
            "INSERT INTO arrivals VALUES ('o1', ?, ?, ?, ?, 1.0)",
            (f"p{i}", ph, az, None if dist_km is None else dist_km / KM_PER_DEGREE),
        )
    return conn


def test_db_counts_stations_and_overwrites_stale_values():
    # one local station with P and S (azimuth twice), others without azimuth
    conn = _db([("FR.A", 10.0, 5.0, "P"), ("FR.A", 10.0, 5.0, "S"), ("FR.B", None, 20.0, "P")])
    compute_gt5_score(conn)
    row = conn.execute(
        "SELECT gt5_status, delta_U, num_stations_10km, num_stations_150km FROM origins"
    ).fetchone()
    assert row == (0, None, 1, 1)


def test_db_ps_duplicates_do_not_reach_ten_stations():
    rows = []
    for i in range(6):
        rows += [(f"FR.S{i}", i * 60.0, 5.0 + i, "P"), (f"FR.S{i}", i * 60.0, 5.0 + i, "S")]
    conn = _db(rows, stale=False)
    compute_gt5_score(conn)
    status, n150 = conn.execute("SELECT gt5_status, num_stations_150km FROM origins").fetchone()
    assert n150 == 6 and status == 0  # 12 arrivals used to pass ">= 10 stations"


# Audit 2026-12-21 #1: injectdb --gallacher-gt5 (SQL) and the injection (ObsPy)
# gave different CPQ/status for one event: the SQL path took every arrival (a P+S
# station twice, distant stations in the CPQ) and stored counts/gap/distance.
import pytest  # noqa: E402
from obspy.core.event import OriginUncertainty  # noqa: E402

from dbclust.inject_spatialite import compute_gallacher_gt5_score  # noqa: E402


@pytest.mark.parametrize("stations", [
    # the audit probe: five local stations at 5 km and one at 300 km
    [(f"L{i}", i * 72.0, 5.0, "PS") for i in range(5)] + [("FAR", 10.0, 300.0, "P")],
    # passes every criterion
    [(f"L{i}", i * 60.0, 5.0 + 10 * i, "PS") for i in range(6)] + [("FAR", 200.0, 300.0, "P")],
    # clustered azimuths, P only
    [(f"L{i}", i * 15.0, 40.0, "P") for i in range(6)] + [("FAR", 30.0, 260.0, "P")],
])
def test_gallacher_sql_matches_obspy(stations):
    origin = _origin(stations)
    origin.origin_uncertainty = OriginUncertainty(horizontal_uncertainty=2000.0)
    expected, details = compute_gallacher_gt5_score_obspy(origin)

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE origins (id TEXT, preferred INTEGER, depth REAL, depth_type TEXT, erh REAL,
            cpq REAL, gallacher_gt5_status INTEGER);
        CREATE TABLE picks (id TEXT, station_name TEXT);
        CREATE TABLE arrivals (origin_id TEXT, pick_id TEXT, name TEXT,
            azimuth REAL, distance REAL, time_weight REAL);
        """
    )
    conn.execute("INSERT INTO origins VALUES ('o1', 1, 5000.0, NULL, 2.0, NULL, NULL)")
    for i, (code, az, dist_km, phases) in enumerate(stations):
        conn.execute("INSERT INTO picks VALUES (?, ?)", (code, f"FR.{code}"))
        for ph in phases:
            conn.execute("INSERT INTO arrivals VALUES ('o1', ?, ?, ?, ?, 1.0)",
                         (code, ph, az, dist_km / KM_PER_DEGREE))
    compute_gallacher_gt5_score(conn)
    cpq, status = conn.execute("SELECT cpq, gallacher_gt5_status FROM origins").fetchone()
    assert status == int(expected)
    assert cpq == pytest.approx(details["cpq"])
