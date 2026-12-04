#!/usr/bin/env python3
"""PyOcto must see one station per physical station (NET.STA).

Phase._fetch_coordinates() gives a P pick the vertical channel (e.g. HHZ) and
an S pick a horizontal one (e.g. HHE). The station id handed to PyOcto used to
include the channel (NET.STA.LOC.CHA), so the P and S of one station were two
PyOcto stations: n_p_and_s_picks ("stations with both P and S") could never be
met, and the station table held one row per pick.

The full SEED id is still needed downstream: the PyOcto prelocation CSV files
are read back by make_preloc_origin(), whose picks are matched to the event
picks on the SEED string (NllLoc._remap_arrivals_to_picks).
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyocto
from obspy import UTCDateTime

import dbclust.dbclust2pyocto as d2p

T0 = UTCDateTime("2014-07-09T10:00:00")
SRC_LAT, SRC_LON, SRC_DEPTH_KM = 46.0, 7.0, 8.0
VP, VS = 6.0, 3.5


def _phase(net, sta, loc, chan, phase, time, lat, lon):
    return SimpleNamespace(
        network=net, station=sta, location=loc, channel=chan, phase=phase,
        time=time, coord={"latitude": lat, "longitude": lon, "elevation": 500.0},
    )


def _synthetic_event():
    """P (HHZ) and S (HHE) of one earthquake at 6 stations around the source."""
    offsets = [(0.2, 0.1), (-0.15, 0.25), (0.1, -0.3), (-0.25, -0.2), (0.35, 0.3), (-0.3, 0.4)]
    phases = []
    for k, (dlat, dlon) in enumerate(offsets):
        lat, lon = SRC_LAT + dlat, SRC_LON + dlon
        epi_km = d2p._haversine_km(SRC_LAT, SRC_LON, lat, lon)
        dist_km = float(np.hypot(epi_km, SRC_DEPTH_KM))
        sta = f"ST{k:02d}"
        phases.append(_phase("XX", sta, "00", "HHZ", "P", T0 + dist_km / VP, lat, lon))
        phases.append(_phase("XX", sta, "00", "HHE", "S", T0 + dist_km / VS, lat, lon))
    return phases


def test_station_table_has_one_row_per_station():
    cluster = _synthetic_event()
    stations = d2p.get_stations_from_cluster(cluster)
    assert sorted(stations["id"]) == [f"XX.ST{k:02d}" for k in range(6)]


def test_p_and_s_share_the_station_id_and_keep_their_seed_id():
    cluster = _synthetic_event()
    picks = d2p.get_picks_from_cluster(cluster)
    p_row, s_row = picks.iloc[0], picks.iloc[1]
    assert p_row["station"] == s_row["station"] == "XX.ST00"
    assert p_row["seed_id"] == "XX.ST00.00.HHZ"
    assert s_row["seed_id"] == "XX.ST00.00.HHE"
    # every pick station is in the station table (_prepare filters on it)
    assert set(picks["station"]) <= set(d2p.get_stations_from_cluster(cluster)["id"])


def test_events_list_writes_seed_ids_for_make_preloc_origin():
    cluster = _synthetic_event()
    stations = d2p.get_stations_from_cluster(cluster)
    picks = d2p.get_picks_from_cluster(cluster)
    picks["idx"] = np.arange(len(picks))
    events = pd.DataFrame({
        "idx": [0], "time": [T0.datetime], "latitude": [SRC_LAT],
        "longitude": [SRC_LON], "depth": [SRC_DEPTH_KM], "picks": [len(picks)],
    })
    assignments = pd.DataFrame({
        "event_idx": [0] * len(picks), "pick_idx": picks["idx"], "residual": 0.0,
    }).merge(picks, left_on="pick_idx", right_on="idx")

    (hypo,) = d2p.get_events_list(events, assignments, stations, "model")

    assert hypo["picks_col_names"] == ["station", "phase", "time", "residual"]
    assert hypo["coords_col_names"] == ["id", "latitude", "longitude", "elevation"]
    pick_ids = [row[0] for row in hypo["phases"]]
    assert pick_ids[:2] == ["XX.ST00.00.HHZ", "XX.ST00.00.HHE"]
    # make_preloc_origin() inner-merges picks and coords on these ids
    coords = {row[0]: row[1:] for row in hypo["coords"]}
    assert set(pick_ids) <= set(coords)
    assert coords["XX.ST00.00.HHE"] == coords["XX.ST00.00.HHZ"]


def test_pyocto_counts_p_and_s_on_the_same_station():
    """With n_p_and_s_picks=3, the event is only found if PyOcto pairs P and S."""
    cluster = _synthetic_event()
    stations = d2p.get_stations_from_cluster(cluster)
    picks = d2p.get_picks_from_cluster(cluster)
    associator = pyocto.OctoAssociator.from_area(
        lat=(SRC_LAT - 0.5, SRC_LAT + 0.5),
        lon=(SRC_LON - 0.5, SRC_LON + 0.5),
        zlim=(0, 30),
        time_before=60,
        velocity_model=pyocto.VelocityModel0D(
            p_velocity=VP, s_velocity=VS, tolerance=1.0
        ),
        n_picks=6,
        n_p_picks=3,
        n_s_picks=3,
        n_p_and_s_picks=3,
    )
    associator.transform_stations(stations)
    events, assignments = associator.associate(picks, stations)
    assert len(events) == 1
    assert len(assignments) == len(cluster)
