#!/usr/bin/env python3
"""Regression tests for cross-cluster duplicate picks at the PyOcto entry.

merge_cluster_with_common_phases() (clusterize.py) absorbs each new-window
cluster into the FIRST carried-over cluster that matches and then breaks, so
the same new-window community can leave its picks duplicated across several
carried-over clusters. With the window overlap re-reading the same picks at
every boundary, those duplicates persist until PyOcto (PERF_pyocto_duplicate_picks.md:
478/1622 picks, 29 %, in one window; one PyOcto attempt cut from 366.8 s to 167.2 s
after merging). dbclust2pyocto() must merge the surviving clusters that share
>= min_com_phases picks before handing them to PyOcto, so no pick is processed
twice.
"""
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


def test_shared_picks_clusters_are_merged_and_picks_unique():
    # c0 and c1 are carried-over clusters that both contain picks 19:10:04
    # and 19:10:05 (the cross-window duplicate); c2 is a disjoint cluster.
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

    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)

    assert mc.n_clusters == 2
    sizes = sorted(len(c) for c in mc.clusters)
    assert sizes == [1, 6]  # 5 + 3 - 2 shared
    # invariant: no pick appears in more than one cluster
    all_keys = [k for c in mc.clusters for k in (_key(p) for p in c)]
    assert len(all_keys) == len(set(all_keys))
    # disjoint cluster untouched (group root order keeps merged c0+c1 first)
    one_pick = next(c for c in mc.clusters if len(c) == 1)
    assert [p.station for p in one_pick] == ["STB1"]


def test_merged_stability_is_size_weighted():
    shared = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c0 = shared + [_pick("FR", "STA3", "P", "2012-10-05T19:10:06")]  # 3 picks
    c1 = shared + [_pick("FR", "STA4", "P", "2012-10-05T19:11:00")]  # 3 picks
    mc = _make_clusterize([c0, c1], stabilities=[0.25, 0.75])

    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)

    assert mc.n_clusters == 1
    assert mc.clusters_stability[0] == pytest.approx(0.5)  # (0.25*3 + 0.75*3) / 6


def test_merge_prefers_pick_with_event_id():
    t = "2012-10-05T19:10:04"
    no_eid = _pick("FR", "STA1", "P", t)
    with_eid = _pick("FR", "STA1", "P", t, event_id="evt-1")
    t2 = "2012-10-05T19:10:05"
    no_eid2 = _pick("FR", "STA2", "P", t2)
    with_eid2 = _pick("FR", "STA2", "P", t2, event_id="evt-1")
    c0 = [no_eid, no_eid2]
    c1 = [with_eid, with_eid2]
    mc = _make_clusterize([c0, c1])

    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)

    assert mc.n_clusters == 1
    kept = [p for p in mc.clusters[0] if _key(p) == _key(no_eid)]
    assert len(kept) == 1
    assert kept[0].event_id == "evt-1"


def test_pair_sharing_below_threshold_is_not_merged():
    c0 = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c1 = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),  # only 1 shared pick
        _pick("FR", "STA3", "P", "2012-10-05T19:11:00"),
    ]
    mc = _make_clusterize([c0, c1])

    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)

    assert mc.n_clusters == 2  # mirror the merge's granularity: left as-is


def test_merge_is_transitive():
    # c0 ~ c1 (2 shared), c1 ~ c2 (2 shared), c0 and c2 disjoint: all three
    # must end up in a single cluster.
    a = [_pick("FR", "ST1", "P", "2012-10-05T19:10:04"), _pick("FR", "ST2", "P", "2012-10-05T19:10:05")]
    b = [
        _pick("FR", "ST1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "ST2", "P", "2012-10-05T19:10:05"),
        _pick("FR", "ST3", "P", "2012-10-05T19:11:04"),
        _pick("FR", "ST4", "P", "2012-10-05T19:11:05"),
    ]
    c = [_pick("FR", "ST3", "P", "2012-10-05T19:11:04"), _pick("FR", "ST4", "P", "2012-10-05T19:11:05")]
    mc = _make_clusterize([a, b, c])

    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)

    assert mc.n_clusters == 1
    assert len(mc.clusters[0]) == 4  # 2 + 4 + 2 - 2 - 2
    assert len({_key(p) for p in mc.clusters[0]}) == 4


def test_preloc_stays_aligned_with_merged_clusters():
    shared = [
        _pick("FR", "STA1", "P", "2012-10-05T19:10:04"),
        _pick("FR", "STA2", "P", "2012-10-05T19:10:05"),
    ]
    c0 = shared + [_pick("FR", "STA3", "P", "2012-10-05T19:10:06")]  # 3 picks
    c1 = shared + [_pick("FR", "STA4", "P", "2012-10-05T19:11:00")]  # 3 picks
    mc = _make_clusterize([c0, c1], prelocs=[{"time": "t0"}, {"time": "t1"}])

    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)

    assert mc.n_clusters == 1
    assert len(mc.preloc) == 1
    # tie on size: largest member is the first one (index 0)
    assert mc.preloc[0] == {"time": "t0"}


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

    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)

    assert mc.noise == noise
    assert mc.n_noise == 1


def test_single_cluster_or_no_overlap_is_noop():
    mc = _make_clusterize(
        [[_pick("FR", "STA1", "P", "2012-10-05T19:10:04")]], stabilities=[0.9]
    )
    stab_before = mc.clusters_stability.copy()
    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)
    assert mc.n_clusters == 1
    assert np.array_equal(mc.clusters_stability, stab_before)

    c0 = [_pick("FR", "STA1", "P", "2012-10-05T19:10:04")]
    c1 = [_pick("FR", "STA2", "P", "2012-10-05T19:11:00")]
    mc = _make_clusterize([c0, c1])
    d2p._merge_cross_cluster_duplicates(mc, min_com_phases=2)
    assert mc.n_clusters == 2


def test_dbclust2pyocto_entry_merges_before_processing(monkeypatch):
    """The entry hook must run before any PyOcto work: prove it by making the
    helper the first thing dbclust2pyocto() touches."""

    def fake_merge(myclust, min_com_phases):
        raise AssertionError(f"entry merge called with min_com_phases={min_com_phases}")

    monkeypatch.setattr(d2p, "_merge_cross_cluster_duplicates", fake_merge)
    mc = _make_clusterize([[_pick("FR", "STA1", "P", "2012-10-05T19:10:04")]])
    with pytest.raises(AssertionError, match="min_com_phases=2"):
        # associator/velocity model are None: the helper must be called before
        # they are ever dereferenced
        d2p.dbclust2pyocto(mc, "dummy", None, None, min_com_phases=2)
