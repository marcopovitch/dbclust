#!/usr/bin/env python3
"""Regression tests for cross-cluster duplicate picks at the PyOcto entry.

merge_cluster_with_common_phases() (clusterize.py) absorbs each new-window
cluster into the FIRST carried-over cluster that matches and then breaks, so
the same new-window community can leave its picks duplicated across several
carried-over clusters. With the window overlap re-reading the same picks at
every boundary, those duplicates persist until PyOcto (notes/analyses/PERF_pyocto_duplicate_picks.md:
478/1622 picks, 29 %, in one window; one PyOcto attempt cut from 366.8 s to 167.2 s
after merging). dbclust2pyocto() must make sure no pick is handed to PyOcto twice.

A pick shared by two clusters with identical (network, station, phase, time)
is the *same observation* recorded in both, so keeping just one of its copies
is always enough. We therefore de-duplicate picks across qualifying cluster
pairs WITHOUT merging the clusters (an earlier merge-based fix absorbed whole
host clusters and dropped real small events, 35 -> 27 on the half window).
Each duplicated pick stays in exactly one cluster. It is owned by the LARGER
cluster carrying it — the robust one that can spare the copy — with one guard:
a cluster carrying NO pick unique to itself is fragile and always keeps its
shared picks (a robust neighbour would survive the loss, the fragile one may
not, and PyOcto must still see its small real event). event_id only breaks a
size tie between clusters of equal status. Clusters left empty by the dedup
are dropped and the index arrays are realigned.
"""
import datetime

import numpy as np
import pytest
from obspy import UTCDateTime

import dbclust.dbclust2pyocto as d2p
from dbclust.clusterize import Clusterize
from dbclust.phase import Phase


_COORD = {"latitude": 44.55, "longitude": 6.75, "elevation": 800.0}


def _pick(net, sta, family, t, event_id=None, agency="TEST"):
    return Phase(
        network=net,
        station=sta,
        location="",
        channel="EHZ" if family == "P" else "EHN",
        phase=family,
        time=UTCDateTime(t),
        time_uncertainty=None,
        proba=0.9,
        info_sta="",
        event_id=event_id,
        agency=agency,
        coord=dict(_COORD),
    )


def _key(p):
    return (p.network, p.station, p.phase[0].upper(), p.time.datetime)


def _pick_c(net, sta, family, t, lat, lon, event_id=None):
    """Like _pick but with a per-station coordinate (needed for the
    travel-time/station-coherent re-injection, which depends on pick coords)."""
    return Phase(
        network=net,
        station=sta,
        location="",
        channel="EHZ" if family == "P" else "EHN",
        phase=family,
        time=UTCDateTime(t),
        time_uncertainty=None,
        proba=0.9,
        info_sta="",
        event_id=event_id,
        agency="TEST",
        coord={"latitude": lat, "longitude": lon, "elevation": 800.0},
    )


def _make_clusterize(clusters, stabilities=None, prelocs=None):
    mc = Clusterize(phases=None, min_cluster_size=3, min_com_phases=2)
    mc.clusters = [list(c) for c in clusters]
    mc.n_clusters = len(mc.clusters)
    mc.clusters_stability = (
        np.array(stabilities, dtype=float)
        if stabilities is not None
        else np.array([1.0] * len(clusters), dtype=float)
    )
    mc.preloc = list(prelocs) if prelocs is not None else None
    return mc


def test_shared_picks_are_deduped_clusters_stay_separate():
    # c0 (5 picks) and c1 (3 picks) both contain 19:10:04 and 19:10:05 (the
    # cross-window duplicate); c2 is a disjoint cluster. Clusters are NOT
    # merged: only the duplicated picks drop from the non-owner. Neither c0 nor
    # c1 is fragile (each has a pick unique to it), so the shared picks belong
    # to the LARGER cluster (c0); c1 keeps only its unique STA6 pick, c0's 3
    # unique picks and c2 are untouched.
    shared = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c0 = shared + [
        _pick("FR", "STA3", "P", "2012-10-05T19:10:06"),
        _pick("FR", "STA4", "S", "2012-10-05T19:10:07"),
        _pick("FR", "STA5", "P", "2012-10-05T19:10:08"),
    ]
    c1 = shared + [_pick("FR", "STA6", "P", "2012-10-05T19:11:00")]
    c2 = [_pick("FR", "STB1", "P", "2012-10-05T19:20:00")]
    mc = _make_clusterize([c0, c1, c2], stabilities=[0.4, 0.8, 0.5])

    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)

    # owner is the larger cluster (c0): it keeps all 5, c1 loses the 2 shared
    # ones but keeps its STA6 unique pick; neither merge.
    assert mc.n_clusters == 3
    sizes = sorted(len(c) for c in mc.clusters)
    assert sizes == [1, 1, 5]
    # invariant: no pick appears in more than one cluster
    all_keys = [k for c in mc.clusters for k in (_key(p) for p in c)]
    assert len(all_keys) == len(set(all_keys))
    assert len(mc.clusters[0]) + len(mc.clusters[1]) + len(mc.clusters[2]) == 7


def test_dedup_keeps_cluster_stability_untouched():
    # c0 and c1 share 2 picks; c1 keeps its unique pick so both survive. No
    # merge => each cluster's stability is preserved (no size-weighted
    # averaging across a merge).
    shared = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c0 = shared + [_pick("FR", "STA3", "P", "2012-10-05T19:10:06")]  # 3 picks
    c1 = shared + [_pick("FR", "STA4", "P", "2012-10-05T19:11:00")]  # 3 picks
    mc = _make_clusterize([c0, c1], stabilities=[0.25, 0.75])

    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)

    # tie on both size and event_id status: owner is the first cluster (c0)
    assert mc.n_clusters == 2
    assert list(mc.clusters_stability) == [0.25, 0.75]


def test_dedup_prefers_pick_with_event_id():
    t = "2012-10-05T19:10:04"
    no_eid = _pick("FR", "STA1", "P", t)
    with_eid = _pick("FR", "STA1", "P", t, event_id="evt-1")
    t2 = "2012-10-05T19:10:05"
    no_eid2 = _pick("FR", "STA2", "P", t2)
    with_eid2 = _pick("FR", "STA2", "P", t2, event_id="evt-1")
    c0 = [no_eid, no_eid2]
    c1 = [with_eid, with_eid2]
    mc = _make_clusterize([c0, c1])

    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)

    # c1 owns every shared pick (it carries the event_id); c0 is emptied and
    # dropped, leaving c1's two picks.
    assert mc.n_clusters == 1
    kept = [p for p in mc.clusters[0] if _key(p) == _key(no_eid)]
    assert len(kept) == 1
    assert kept[0].event_id == "evt-1"


def test_pair_sharing_below_threshold_is_left_as_is():
    c0 = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c1 = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),  # only 1 shared pick
        _pick("FR", "STA3", "P", "2012-10-05T19:11:00"),
    ]
    mc = _make_clusterize([c0, c1])

    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)

    assert mc.n_clusters == 2  # mirror the threshold granularity: left as-is


def test_deduplicated_picks_survive_in_their_owner_no_merge():
    # a (2) ~ b (4) share 2, b (4) ~ c (2) share 2, and a, b, c have NO pick
    # unique to themselves (every pick lives in at least two clusters) — all
    # three are fragile. Between fragile clusters the LARGER wins, so b (4)
    # owns every shared pick; a and c are fully emptied and dropped. Nothing
    # is merged.
    a = [_pick("FR", "ST1", "P", "2012-10-05T19:10:04"), _pick("FR", "ST2", "P", "2012-10-05T19:10:05")]
    b = [
        _pick("FR", "ST1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "ST2", "P", "2012-10-05T19:10:05"),
        _pick("FR", "ST3", "P", "2012-10-05T19:11:04"),
        _pick("FR", "ST4", "P", "2012-10-05T19:11:05"),
    ]
    c = [_pick("FR", "ST3", "P", "2012-10-05T19:11:04"), _pick("FR", "ST4", "P", "2012-10-05T19:11:05")]
    mc = _make_clusterize([a, b, c])

    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)

    # b (the largest fragile carrier) owns all shared picks; the two small
    # clones a and c are emptied and dropped.
    assert mc.n_clusters == 1
    sizes = sorted(len(x) for x in mc.clusters)
    assert sizes == [4]
    all_keys = [k for c in mc.clusters for k in (_key(p) for p in c)]
    assert len(all_keys) == len(set(all_keys))
    assert len(mc.clusters[0]) == 4


def test_preloc_stays_aligned_after_empty_cluster_is_dropped():
    # c0 and c1 are full clones (same 2 picks, nothing unique). Sizes tie
    # (2 == 2); the first cluster (c0) wins the ownership tie, so every pick
    # of c1 is owned by c0 and c1 is fully emptied and dropped.
    c0 = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c1 = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    mc = _make_clusterize([c0, c1], stabilities=[0.9, 0.2], prelocs=[{"time": "t0"}, {"time": "t1"}])

    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)

    # c1 (all its picks owned by the tie-winning c0) is emptied and dropped;
    # stability and preloc are realigned to the survivor.
    assert mc.n_clusters == 1
    assert list(mc.clusters_stability) == [0.9]
    assert mc.preloc == [{"time": "t0"}]


def test_noise_is_untouched():
    shared = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c0 = shared + [_pick("FR", "STA3", "P", "2012-10-05T19:10:06")]
    c1 = shared + [_pick("FR", "STA4", "P", "2012-10-05T19:11:00")]
    noise = [_pick("FR", "STZ", "P", "2012-10-05T19:30:00")]
    mc = _make_clusterize([c0, c1])
    mc.noise = noise
    mc.n_noise = len(noise)

    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)

    assert mc.noise == noise
    assert mc.n_noise == 1


def test_single_cluster_or_no_overlap_is_noop():
    mc = _make_clusterize(
        [[_pick("FR", "STA1", "P", "2012-10-05T19:10:04")]], stabilities=[0.9]
    )
    stab_before = mc.clusters_stability.copy()
    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)
    assert mc.n_clusters == 1
    assert np.array_equal(mc.clusters_stability, stab_before)

    c0 = [_pick("FR", "STA1", "P", "2012-10-05T19:10:04")]
    c1 = [_pick("FR", "STA2", "P", "2012-10-05T19:11:00")]
    mc = _make_clusterize([c0, c1])
    d2p._dedup_cross_cluster_picks(mc, min_com_phases=2)
    assert mc.n_clusters == 2


# --- orphan pick attachment post-PyOcto (_attach_orphan_picks) ---------------
# An emitted event's origin and a few orphan picks near it (travel-time
# coherent).

_ORIGIN_LAT, _ORIGIN_LON = 44.55, 6.75
_ORIGIN_T = "2012-10-05T19:14:38"
_VP, _VS = 6.0, 3.5
_TOL = 2.0


def _sta_at(sta, dlat=0.0, dlon=0.0):
    """Coordinates for a pick of an event at _ORIGIN: offset by dlat/dlon deg."""
    return (_ORIGIN_LAT + dlat, _ORIGIN_LON + dlon)


def _pick_at(stations, origin_t=_ORIGIN_T, lat=_ORIGIN_LAT,
             lon=_ORIGIN_LON, delay=0.0, ps_stations=0):
    """Build one pick per entry with a REAL arrival time = origin_t + dist/v
    (+delay if an out-of-coherence pick is wanted), placed at the given
    (offset_lat, offset_lon) from the origin. Returns list[(Phase, offset)].
    If ``ps_stations`` > 0, the first ``ps_stations`` entries also get an S
    pick at dist/vs (S later than P) — a real event's signature, required by
    the P&S election guard (all 35 real events in the base catalogue carry
    >= 2 P&S stations; coincidental orphan alignments carry none)."""
    from obspy.geodetics import gps2dist_azimuth
    out = []
    for i, (sta, dlat, dlon) in enumerate(stations):
        slat, slon = lat + dlat, lon + dlon
        dm, _, _ = gps2dist_azimuth(lat, lon, slat, slon)
        tp = UTCDateTime(origin_t) + dm / 1000.0 / _VP + delay
        picks = [_pick_c(
            sta.split(".")[0], sta.split(".")[1], "P", tp, slat, slon)]
        if i < ps_stations:
            ts = UTCDateTime(origin_t) + dm / 1000.0 / _VS + delay
            picks.append(_pick_c(
                sta.split(".")[0], sta.split(".")[1], "S", ts, slat, slon))
        for p in picks:
            out.append((p, (dlat, dlon)))
    return out


def _preloc(t=_ORIGIN_T, lat=_ORIGIN_LAT, lon=_ORIGIN_LON):
    return {"time": t, "latitude": lat, "longitude": lon, "depth_m": 0.0,
            "phase_count": 1, "stability": d2p.ORPHAN_STABILITY}


def test_attach_orphan_to_lone_emitted_event():
    # E1 emitted; an orphan pick coherent with E1's origin (nearby station,
    # real arrival time) must be appended to E1's cluster.
    e1_pick = _pick_c("YP", "E1", "P", _ORIGIN_T, *_sta_at("E1", 0.02, 0.01))
    (orphan, _), = _pick_at([("YP.C1", 0.03, 0.02)])
    clusters = [[e1_pick]]
    prelocs = [_preloc()]
    n_att = d2p._attach_orphan_picks(clusters, prelocs, [orphan], _VP, _VS, _TOL)
    assert n_att == 1
    assert clusters[0] == [e1_pick, orphan]


def test_attach_ambiguous_orphan_is_not_attached():
    # orphan coherent with TWO emitted origins → ambiguous → not attached.
    e1_pick = _pick_c("YP", "E1", "P", _ORIGIN_T, *_sta_at("E1", 0.02, 0.01))
    e2_pick = _pick_c("YP", "E2", "P", _ORIGIN_T, *_sta_at("E2", 0.05, 0.03))
    (orphan, _), = _pick_at([("YP.C1", 0.04, 0.02)])
    clusters = [[e1_pick], [e2_pick]]
    prelocs = [_preloc(), _preloc()]
    n_att = d2p._attach_orphan_picks(clusters, prelocs, [orphan], _VP, _VS, _TOL)
    assert n_att == 0
    for c in clusters:
        assert orphan not in c


def test_attach_wide_pass_and_never_creates_events():
    # +4 s residual: missed by tol_s=2, caught by attach_tol_s=5. An orphan
    # predicted by no emitted event stays orphan: no cluster is ever created.
    e1_pick = _pick_c("YP", "E1", "P", _ORIGIN_T, *_sta_at("E1", 0.02, 0.01))
    (late, _), = _pick_at([("YP.C1", 0.1, 0.1)], delay=4.0)
    far = _pick_c("CH", "SULZ", "S", "2012-10-05T19:30:00", *_sta_at("SU", -0.5, 0.5))
    clusters = [[e1_pick]]
    prelocs = [_preloc()]
    assert d2p._attach_orphan_picks(clusters, prelocs, [late, far], _VP, _VS, _TOL) == 0
    n_att = d2p._attach_orphan_picks(
        clusters, prelocs, [late, far], _VP, _VS, _TOL, attach_tol_s=5.0
    )
    assert n_att == 1
    assert clusters == [[e1_pick, late]]
    assert len(prelocs) == 1


def test_dbclust2pyocto_entry_dedups_before_processing(monkeypatch):
    """The entry hook must run before any PyOcto work: prove it by making the
    helper the first thing dbclust2pyocto() touches."""

    def fake_dedup(myclust, min_com_phases):
        raise AssertionError(f"entry dedup called with min_com_phases={min_com_phases}")

    monkeypatch.setattr(d2p, "_dedup_cross_cluster_picks", fake_dedup)
    mc = _make_clusterize([[_pick("FR", "STA1", "P", "2012-10-05T19:10:04")]])
    with pytest.raises(AssertionError, match="min_com_phases=2"):
        # associator/velocity model are None: the helper must be called before
        # they are ever dereferenced
        d2p.dbclust2pyocto(mc, "dummy", None, None, min_com_phases=2)
