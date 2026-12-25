"""Regression tests for the event-ID merge guard and the event_id owner rule
(dbclust/dbclust2pyocto.py: EventIdMergeGuard, clusters_moveout_fraction,
cluster_merge, aggregate_pick_to_cluster_with_common_event_id;
dbclust/clusterize.py: preloc_pseudo_tt, Clusterize.cluster_merge_based_on_eventid;
dbclust/config.py: validate_eventid_merge_config).

Same convention as test_refuse_fragment_events.py: lightweight fakes, plain
assertions, runnable with `python test_eventid_merge_guard.py` or pytest.
"""
import datetime
from types import SimpleNamespace

import numpy as np

from dbclust.clusterize import Clusterize, preloc_pseudo_tt
from dbclust.config import validate_eventid_merge_config
from dbclust.dbclust2pyocto import (
    MOVEOUT_COMPATIBLE,
    MOVEOUT_INCOMPATIBLE,
    MOVEOUT_UNDETERMINED,
    EventIdMergeGuard,
    MultipleEventIDsWithSameAgencyError,
    _merge_split_pieces,
    aggregate_and_split_by_event_id,
    aggregate_pick_to_cluster_with_common_event_id,
    cluster_merge,
    clusters_moveout_fraction,
)


class FakeTime(float):
    """UTCDateTime-like: float() and .datetime."""

    @property
    def datetime(self):
        return datetime.datetime.fromtimestamp(float(self))


class FakePhase:
    def __init__(self, sta, phase, t, lat, lon, event_id=None, agency=None, net="XX"):
        self.network = net
        self.station = sta
        self.phase = phase
        self.time = FakeTime(t)
        self.coord = {"latitude": lat, "longitude": lon}
        self.event_id = event_id
        self.agency = agency

    def is_p(self):
        return self.phase[0].upper() == "P"

    def is_s(self):
        return self.phase[0].upper() == "S"

    def __repr__(self):
        return f"<{self.station}/{self.phase}/eid={self.event_id}>"


T0 = 1700000000.0
VP = 6.0


def _event(n, lat0, lon0, t0, event_id=None, agency=None, start=0):
    """n P picks of one earthquake at (lat0, lon0, t0): stations on a north
    line, arrival = t0 + distance / VP (always moveout-compatible)."""
    picks = []
    for i in range(n):
        lat = lat0 + 0.2 * (i + 1)
        dist_km = 0.2 * (i + 1) * 111.19
        picks.append(FakePhase(f"S{start + i}", "P", t0 + dist_km / VP, lat, lon0, event_id, agency))
    return picks


def _preloc(lat, lon, t):
    return {"latitude": lat, "longitude": lon, "time": datetime.datetime.fromtimestamp(t)}


FAR = (_preloc(47.44, 4.03, T0), _preloc(46.32, 7.18, T0 + 40))  # ~270 km, 40 s
CLOSE = (_preloc(47.44, 4.03, T0), _preloc(47.46, 4.05, T0 + 2))


def _guard(**kw):
    params = dict(max_tt_s=30.0, average_velocity=5.0, vp=VP, vs=3.5, min_fraction=0.9, min_picks=3)
    params.update(kw)
    return EventIdMergeGuard(**params)


# --- preloc_pseudo_tt -------------------------------------------------------

def test_preloc_pseudo_tt_burgundy_valais():
    dist_km, dt_s, tt_s = preloc_pseudo_tt(*FAR, 5.0)
    assert abs(dist_km - 270.4) < 1.0, dist_km
    assert dt_s == 40.0
    assert abs(tt_s - np.hypot(40.0, dist_km / 5.0)) < 1e-9
    assert 66 < tt_s < 69, tt_s


def test_preloc_pseudo_tt_missing_preloc():
    assert preloc_pseudo_tt(FAR[0], None, 5.0) is None
    assert preloc_pseudo_tt(FAR[0], {"latitude": 1.0}, 5.0) is None


# --- moveout verdict --------------------------------------------------------

def test_moveout_same_earthquake_is_compatible():
    a = _event(6, 45.0, 6.0, T0)
    b = _event(4, 45.0, 6.5, T0, start=10)
    frac, n_pairs, n1, n2 = clusters_moveout_fraction(a, b, VP, 3.5)
    assert frac == 1.0 and n_pairs == 24 and (n1, n2) == (6, 4)
    assert _guard().moveout_verdict(a, b)[0] == MOVEOUT_COMPATIBLE


def test_moveout_60s_offset_is_incompatible():
    a = _event(6, 45.0, 6.0, T0)
    b = _event(4, 45.0, 6.1, T0 + 60, start=10)
    assert _guard().moveout_verdict(a, b)[0] == MOVEOUT_INCOMPATIBLE


def test_moveout_two_picks_is_undetermined():
    """Pairs are a product: 8 x 2 = 16 pairs, but only 2 independent picks."""
    a = _event(8, 45.0, 6.0, T0)
    b = _event(2, 45.0, 6.5, T0, start=10)
    verdict, details = _guard().moveout_verdict(a, b)
    assert verdict == MOVEOUT_UNDETERMINED, details


def test_moveout_s_against_p_is_undetermined():
    a = _event(6, 45.0, 6.0, T0)
    b = [FakePhase(f"T{i}", "S", T0 + 30 + i, 45.5 + 0.1 * i, 6.5) for i in range(5)]
    frac, n_pairs, _, _ = clusters_moveout_fraction(a, b, VP, 3.5)
    assert frac is None and n_pairs == 0
    assert _guard().moveout_verdict(a, b)[0] == MOVEOUT_UNDETERMINED


# --- decision table ---------------------------------------------------------

def test_decision_close_preloc_incompatible_moveout_refuses():
    """The moveout vetoes a merge whose prelocations are close: two clusters
    whose picks cannot come from a single wavefront are distinct earthquakes,
    whatever the prelocation separation."""
    a = _event(6, 45.0, 6.0, T0)
    b = _event(4, 45.0, 6.1, T0 + 60, start=10)
    allowed, details = _guard().decide(a, b, *CLOSE)
    assert not allowed and MOVEOUT_INCOMPATIBLE in details


def test_decision_co_located_repeaters_refused():
    """sihex2017BV40XINmLg (2017-11-17 21:24, found 2026-12-23): E1 and E2 at
    the same place, 11.5 s apart. Prelocations 0 km / dt 11.5 s give
    tt = 11.5 s < max_tt_s, so the old guard merged them on one shared
    event_id pick; the moveout of two distinct wavefronts is incompatible
    and now vetoes the merge."""
    a = _event(6, 45.0, 6.0, T0)
    b = _event(4, 45.0, 6.05, T0 + 11.5, start=10)
    repeaters = (_preloc(45.0, 6.0, T0), _preloc(45.001, 6.001, T0 + 11.5))
    _, _, tt_s = preloc_pseudo_tt(*repeaters, 5.0)
    assert tt_s < 30.0
    allowed, details = _guard().decide(a, b, *repeaters)
    assert not allowed and MOVEOUT_INCOMPATIBLE in details


def test_decision_close_preloc_compatible_still_merges():
    """Fragments of one earthquake: close prelocations and moveout-compatible
    picks still merge."""
    a = _event(6, 45.0, 6.0, T0)
    b = _event(4, 45.0, 6.5, T0, start=10)
    allowed, _ = _guard().decide(a, b, *CLOSE)
    assert allowed


def test_decision_close_preloc_undetermined_still_merges():
    """Too few checkable picks to judge: the historical close-preloc merge
    stands (the veto needs a firm INCOMPATIBLE verdict)."""
    a = _event(8, 45.0, 6.0, T0)
    b = _event(2, 45.0, 6.5, T0 + 60, start=10)
    allowed, _ = _guard().decide(a, b, *CLOSE)
    assert allowed


def test_decision_missing_preloc_merges():
    a, b = _event(6, 45.0, 6.0, T0), _event(4, 45.0, 6.1, T0 + 60, start=10)
    assert _guard().decide(a, b, FAR[0], None)[0]


def test_decision_far_preloc_compatible_merges():
    a, b = _event(6, 45.0, 6.0, T0), _event(4, 45.0, 6.5, T0, start=10)
    allowed, details = _guard().decide(a, b, *FAR)
    assert allowed and MOVEOUT_COMPATIBLE in details


def test_decision_far_preloc_incompatible_refuses():
    a, b = _event(6, 45.0, 6.0, T0), _event(4, 45.0, 6.1, T0 + 60, start=10)
    assert not _guard().decide(a, b, *FAR)[0]


def _marginal_clusters(delta=14.0):
    """Two 3-pick P clusters on parallel north lines 1 deg of longitude
    apart (~78 km), b's origin delta seconds later. The cross-pair moveout
    ratios land just above 1 (median ~1.2, max < 2): a below-min_fraction
    fraction with only MARGINAL violations — velocity-model mismatch and
    pick noise, not two distinct wavefronts."""
    a = [
        FakePhase(f"A{i}", "P", T0 + i * 33.4 / VP, 45.0 + 0.3 * i, 6.0)
        for i in range(3)
    ]
    b = [
        FakePhase(f"B{j}", "P", T0 + delta + j * 33.4 / VP, 45.0 + 0.3 * j, 7.0)
        for j in range(3)
    ]
    return a, b


def test_moveout_marginal_violations_degrade_to_undetermined():
    """Below min_fraction but with only marginal violations (ratio just
    above 1), the verdict degrades to UNDETERMINED instead of INCOMPATIBLE:
    the picks remain consistent with a single wavefront, so the prelocation
    separation decides. Bench evidence 2026-12-26: the 2014-07-09 02:45
    fragments of sihex2014BP25s02j7Q, refused at fraction 0.88-0.94 with
    median violating ratio 1.02-1.04 and no pair above 2."""
    a, b = _marginal_clusters()
    frac, n_pairs, n1, n2 = clusters_moveout_fraction(a, b, VP, 3.5)
    assert frac is not None and frac < 0.9 and (n1, n2) == (3, 3)
    verdict, details = _guard().moveout_verdict(a, b)
    assert verdict == MOVEOUT_UNDETERMINED, details
    assert "marginal" in details


def test_decision_close_preloc_marginal_moveout_merges():
    """Close prelocations + marginal moveout violations: the shared event_id
    is trusted again — fragments of one event re-fuse (the 2014-07-09 02:45
    case that the fraction-only veto split apart)."""
    a, b = _marginal_clusters()
    allowed, details = _guard().decide(a, b, *CLOSE)
    assert allowed, details


def test_decision_far_preloc_marginal_moveout_refuses():
    """Far prelocations + marginal violations: still refused — the fraction
    rule keeps deciding far merges, only close prelocations are relaxed."""
    a, b = _marginal_clusters()
    allowed, details = _guard().decide(a, b, *FAR)
    assert not allowed, details


def test_decision_close_preloc_severe_pair_keeps_veto():
    """One pair beyond twice the inter-station travel time keeps the veto
    even when prelocations are close (distinct wavefronts)."""
    a, b = _marginal_clusters(delta=40.0)
    allowed, details = _guard().decide(a, b, *CLOSE)
    assert not allowed and MOVEOUT_INCOMPATIBLE in details


def test_decision_far_preloc_undetermined_refuses():
    a, b = _event(8, 45.0, 6.0, T0), _event(2, 45.0, 6.5, T0, start=10)
    assert not _guard().decide(a, b, *FAR)[0]


# --- both merge points ------------------------------------------------------

def _two_clusters_sharing_an_event_id(offset_s):
    big = _event(6, 45.0, 6.0, T0, event_id="E1", agency="SED")
    small = _event(4, 45.0, 6.1, T0 + offset_s, event_id="E1", agency="SED", start=10)
    return big, small


def test_cluster_merge_far_and_incompatible_is_refused():
    big, small = _two_clusters_sharing_an_event_id(60)
    merged, _ = cluster_merge([list(big), list(small)], list(FAR), 2,
                              eventid_shared_min_distinct_ids=1, guard=_guard())
    assert len(merged) == 2
    merged, _ = cluster_merge([list(big), list(small)], list(FAR), 2,
                              eventid_shared_min_distinct_ids=1, guard=None)
    assert len(merged) == 1  # guard disabled: previous behaviour


def test_cluster_merge_far_but_compatible_is_kept():
    big, small = _two_clusters_sharing_an_event_id(0)
    merged, _ = cluster_merge([list(big), list(small)], list(FAR), 2,
                              eventid_shared_min_distinct_ids=1, guard=_guard())
    assert len(merged) == 1


def test_cluster_merge_co_located_repeaters_are_refused():
    """The sihex2017BV40XINmLg bug at the cluster_merge level: two clusters
    sharing one event_id, prelocations ~0 km / 11.5 s apart (tt < max_tt_s),
    moveout incompatible -> not merged. With the guard disabled the historical
    behaviour (merged) is kept."""
    big = _event(6, 45.0, 6.0, T0, event_id="E1", agency="RENASS")
    small = _event(4, 45.0, 6.05, T0 + 11.5, event_id="E1", agency="RENASS", start=10)
    repeaters = [_preloc(45.0, 6.0, T0), _preloc(45.001, 6.001, T0 + 11.5)]
    merged, _ = cluster_merge([list(big), list(small)], repeaters, 2,
                              eventid_shared_min_distinct_ids=1, guard=_guard())
    assert len(merged) == 2
    merged, _ = cluster_merge([list(big), list(small)], repeaters, 2,
                              eventid_shared_min_distinct_ids=1, guard=None)
    assert len(merged) == 1


class _BareClusterize(Clusterize):
    def __init__(self):  # skip clustering: only cluster_merge_based_on_eventid is tested
        pass


def _clusterize(clusters, prelocs, max_tt_s):
    c = _BareClusterize()
    c.clusters = [list(x) for x in clusters]
    c.n_clusters = len(c.clusters)
    c.clusters_stability = [1.0] * c.n_clusters
    c.preloc = list(prelocs)
    c.min_com_phases = 2
    c.eventid_shared_min_picks_per_cluster = None
    c.eventid_shared_min_distinct_ids = 1
    c.average_velocity = 5.0
    c.eventid_merge_max_tt_s = max_tt_s
    c.eventid_merge_moveout_min_fraction = 0.9
    c.eventid_merge_moveout_min_picks = 3
    c.eventid_merge_moveout_vp = VP
    c.eventid_merge_moveout_vs = 3.5
    return c


def test_merge_based_on_eventid_applies_the_same_guard():
    big, small = _two_clusters_sharing_an_event_id(60)
    c = _clusterize([big, small], FAR, 30.0)
    c.cluster_merge_based_on_eventid()
    assert c.n_clusters == 2 and len(c.preloc) == 2

    c = _clusterize([big, small], FAR, None)
    c.cluster_merge_based_on_eventid()
    assert c.n_clusters == 1 and len(c.preloc) == 1

    big, small = _two_clusters_sharing_an_event_id(0)
    c = _clusterize([big, small], FAR, 30.0)
    c.cluster_merge_based_on_eventid()
    assert c.n_clusters == 1


# --- event_id owner rule ----------------------------------------------------

def _owner_case():
    big = _event(44, 43.0, 0.0, T0, event_id="LDG1", agency="LDG")
    big_other = _event(6, 43.0, 0.5, T0, event_id="IGN1", agency="IGN", start=100)
    small = _event(5, 44.0, 2.0, T0, event_id="LDG1", agency="LDG", start=200)
    small_other = _event(4, 44.0, 2.5, T0, start=300)
    noise = _event(3, 42.0, 0.0, T0, event_id="LDG1", agency="LDG", start=400)
    pool = big + big_other + small + small_other + noise
    return [big + big_other, small + small_other], pool


def test_owner_rule_no_pick_in_two_clusters():
    clusters, pool = _owner_case()
    out = aggregate_pick_to_cluster_with_common_event_id(clusters, pool, pick_count_threshold=3)
    ids = [{id(p) for p in c} for c in out]
    assert not ids[0] & ids[1]
    ldg = [sum(p.event_id == "LDG1" for p in c) for c in out]
    assert ldg == [52, 0], ldg  # all picks of the event follow its owner


def test_owner_rule_independent_of_cluster_order():
    clusters, pool = _owner_case()
    out = aggregate_pick_to_cluster_with_common_event_id(clusters[::-1], pool, pick_count_threshold=3)
    assert [sum(p.event_id == "LDG1" for p in c) for c in out] == [0, 52]
    assert not {id(p) for p in out[0]} & {id(p) for p in out[1]}


# --- local cluster split on same-agency conflict (split_clusters_local) -----

def _conflict_case():
    """One cluster holding two GEOBS multiplets on the same stations (4 and
    6 picks, both above the threshold of 3) plus one unrelated PHASENET event
    (5 picks) and 2 noise picks with no event_id. The default path must raise;
    the local split must keep the strongest GEOBS event and re-check the
    remainder."""
    geo_a = _event(4, 44.0, 1.0, T0, event_id="GEOBS_A", agency="GEOBS")
    geo_b = _event(6, 44.1, 1.1, T0 + 1.5, event_id="GEOBS_B", agency="GEOBS")
    other = _event(5, 44.2, 1.2, T0 + 3.0, event_id="PNET", agency="PHASENET", start=100)
    noise = _event(2, 44.3, 1.3, T0 + 4.5, start=200)
    return [geo_a + geo_b + other + noise], geo_a + geo_b + other + noise


def test_local_split_raises_by_default():
    clusters, pool = _conflict_case()
    try:
        aggregate_pick_to_cluster_with_common_event_id(clusters, pool, pick_count_threshold=3)
    except MultipleEventIDsWithSameAgencyError:
        return
    raise AssertionError("no exception raised without split_clusters_local")


def _no_pick_twice(clusters):
    ids = [id(p) for c in clusters for p in c]
    return len(ids) == len(set(ids))


def _eids(cluster):
    return {p.event_id for p in cluster if p.event_id}


def test_local_split_keeps_dominant_and_rechecks_remainder():
    clusters, pool = _conflict_case()
    out, origins, secondary = aggregate_and_split_by_event_id(
        clusters, pool, pick_count_threshold=3, split_clusters_local=True
    )
    # GEOBS_B is stronger (6 > 4): it is the dominant piece, first, not
    # secondary. PNET and the noise have no GEOBS pick at their stations (no
    # time reference): they stay with the dominant, where PyOcto put them.
    assert [_eids(c) for c in out] == [{"GEOBS_B", "PNET"}, {"GEOBS_A"}]
    assert len(out[0]) == 6 + 5 + 2
    assert origins == [0, 0]
    assert secondary == [1]
    assert _no_pick_twice(out)


def test_local_split_chain_of_conflicts():
    """Three GEOBS events in one cluster: B (6) dominant, then the remainder
    A + C splits again (C 5 > A 4). Only B keeps the input prelocation: the
    pieces cut from a remainder are secondary."""
    a = _event(4, 44.0, 1.0, T0, event_id="GEOBS_A", agency="GEOBS")
    b = _event(6, 44.1, 1.1, T0 + 1.5, event_id="GEOBS_B", agency="GEOBS")
    c = _event(5, 44.2, 1.2, T0 + 3.0, event_id="GEOBS_C", agency="GEOBS")
    out, origins, secondary = aggregate_and_split_by_event_id(
        [a + b + c], a + b + c, pick_count_threshold=3, split_clusters_local=True
    )
    assert [_eids(cl) for cl in out] == [{"GEOBS_B"}, {"GEOBS_C"}, {"GEOBS_A"}]
    assert origins == [0, 0, 0]
    assert secondary == [1, 2]
    assert _no_pick_twice(out)


def test_local_split_below_threshold_does_not_split():
    """A single GEOBS event_id above the threshold is not a conflict: the
    cluster is aggregated normally, no split."""
    a = _event(5, 44.0, 1.0, T0, event_id="GEOBS_A", agency="GEOBS")
    b = _event(2, 44.1, 1.1, T0 + 1.5, event_id="GEOBS_A", agency="GEOBS", start=50)
    clusters = [a + b]
    out, origins, secondary = aggregate_and_split_by_event_id(
        clusters, a + b, pick_count_threshold=3, split_clusters_local=True
    )
    assert len(out) == 1 and len(out[0]) == 7
    assert origins == [0] and secondary == []


def test_local_split_keeps_the_clusters_after_it_aligned():
    """Review 2026-12-08: a split adds a cluster; the cluster after it (an
    unrelated event) must keep ITS prelocation and must not be dropped."""
    a = _event(4, 44.0, 1.0, T0, event_id="GEOBS_A", agency="GEOBS")
    b = _event(6, 44.1, 1.1, T0 + 1.5, event_id="GEOBS_B", agency="GEOBS")
    other = _event(5, 45.0, 2.0, T0 + 60, event_id="OTHER", agency="RENASS", start=100)
    out, origins, secondary = aggregate_and_split_by_event_id(
        [a + b, other], a + b + other, pick_count_threshold=3, split_clusters_local=True
    )
    assert [_eids(c) for c in out] == [{"GEOBS_B"}, {"GEOBS_A"}, {"OTHER"}]
    assert origins == [0, 0, 1] and secondary == [1]

    calls = []

    def reassociate(pieces):
        calls.append(pieces)
        return [list(pieces[0])], ["preloc_A"]

    clusters, prelocs = _merge_split_pieces(
        out, ["preloc0", "preloc1"], origins, secondary, reassociate
    )
    assert [_eids(c) for c in clusters] == [{"GEOBS_B"}, {"OTHER"}, {"GEOBS_A"}]
    assert prelocs == ["preloc0", "preloc1", "preloc_A"]
    assert calls == [[out[1]]]


def test_merge_split_pieces_drops_a_piece_pyocto_rejects():
    clusters, prelocs = _merge_split_pieces(
        [["b"], ["a"]], ["p0"], [0, 0], [1], lambda pieces: ([], [])
    )
    assert clusters == [["b"]] and prelocs == ["p0"]


def _multiplet(n_sta, t0, event_id, agency="GEOBS"):
    """n_sta P picks of one event, on stations S0.. (shared by every
    multiplet built with this helper: same place, origin t0)."""
    return _event(n_sta, 44.0, 1.0, t0, event_id=event_id, agency=agency)


def test_split_sends_automatic_picks_to_the_event_they_fit():
    """Two GEOBS multiplets 1.2 s apart on the same 6 stations, plus one
    automatic pick per station near each event: each automatic pick follows
    the event whose catalogue pick at that station is nearest in time. A pick
    at a station with no catalogue pick stays with the dominant."""
    b = _multiplet(6, T0, "GEOBS_B")
    a = _multiplet(5, T0 + 1.2, "GEOBS_A")
    auto_b = [FakePhase(p.station, "P", float(p.time) + 0.05, 0, 0) for p in b]
    auto_a = [FakePhase(p.station, "P", float(p.time) - 0.04, 0, 0) for p in a]
    lone = FakePhase("FAR", "P", T0 + 0.5, 0, 0)  # station with no catalogue pick
    pool = b + a + auto_b + auto_a + [lone]
    out, origins, secondary = aggregate_and_split_by_event_id(
        [list(pool)], pool, pick_count_threshold=3, split_clusters_local=True
    )
    dominant, remainder = out
    assert {id(p) for p in dominant} == {id(p) for p in b + auto_b + [lone]}
    assert {id(p) for p in remainder} == {id(p) for p in a + auto_a}
    assert secondary == [1]


def test_split_moves_an_other_agency_event_as_a_whole():
    """A RENASS event_id (another agency, no conflict) on the stations of the
    dominant GEOBS event goes with it, all its picks together."""
    b = _multiplet(6, T0, "GEOBS_B")
    a = _multiplet(5, T0 + 1.2, "GEOBS_A")
    renass_b = [FakePhase(p.station, "P", float(p.time) + 0.02, 0, 0, "RENASS_B", "RENASS")
                for p in b[:4]]
    pool = b + a + renass_b
    out, _, _ = aggregate_and_split_by_event_id(
        [list(pool)], pool, pick_count_threshold=3, split_clusters_local=True
    )
    assert _eids(out[0]) == {"GEOBS_B", "RENASS_B"}
    assert _eids(out[1]) == {"GEOBS_A"}


def test_split_pairs_the_other_agency_conflict_by_pick_times():
    """close_in_time 2021-07-03 01:49: ICGC and IGN both list two events of
    a doublet. The dominant ICGC event takes the IGN event_id whose picks
    match its own; the other IGN event_id follows the second ICGC event."""
    b = _multiplet(6, T0, "ICGC_B", "ICGC")
    a = _multiplet(5, T0 + 2.0, "ICGC_A", "ICGC")
    ign_b = [FakePhase(p.station, "P", float(p.time) + 0.3, 0, 0, "IGN_B", "IGN") for p in b[:4]]
    ign_a = [FakePhase(p.station, "P", float(p.time) - 0.3, 0, 0, "IGN_A", "IGN") for p in a[:4]]
    pool = b + a + ign_b + ign_a
    out, _, secondary = aggregate_and_split_by_event_id(
        [list(pool)], pool, pick_count_threshold=3, split_clusters_local=True
    )
    assert [_eids(c) for c in out] == [{"ICGC_B", "IGN_B"}, {"ICGC_A", "IGN_A"}]
    assert secondary == [1]


def test_split_dominant_still_aggregates_its_own_picks():
    """Review 2026-12-08: the dominant piece goes through the usual
    aggregation, so it pulls the picks of its event_id held by another
    cluster (moved, not copied)."""
    b = _multiplet(6, T0, "GEOBS_B")
    a = _multiplet(5, T0 + 1.2, "GEOBS_A")
    b_extra = _event(2, 44.0, 1.0, T0, event_id="GEOBS_B", agency="GEOBS", start=300)
    unrelated = _event(5, 46.0, 3.0, T0 + 80, event_id="X", agency="RENASS", start=400)
    pool = b + a + b_extra + unrelated
    out, origins, _ = aggregate_and_split_by_event_id(
        [b + a, b_extra + unrelated], pool, pick_count_threshold=3,
        split_clusters_local=True,
    )
    dominant = out[0]
    assert {id(p) for p in b_extra} <= {id(p) for p in dominant}
    assert _eids(out[2]) == {"X"} and len(out[2]) == 5  # B picks moved out
    assert origins == [0, 0, 1]
    assert _no_pick_twice(out)


def test_split_piece_gives_up_picks_aggregated_elsewhere():
    """Review 2026-12-08: a split piece is a new list; when another cluster
    owns an event_id that also has picks in that piece, those picks are moved
    out of the piece (no pick in two clusters)."""
    b = _multiplet(6, T0, "GEOBS_B")
    a = _multiplet(5, T0 + 1.2, "GEOBS_A")
    x_in_piece = _event(2, 46.0, 3.0, T0 + 80, event_id="X", agency="RENASS", start=500)
    x_owner = _event(5, 46.0, 3.0, T0 + 80, event_id="X", agency="RENASS", start=400)
    pool = b + a + x_in_piece + x_owner
    out, _, _ = aggregate_and_split_by_event_id(
        [b + a + x_in_piece, x_owner], pool, pick_count_threshold=3,
        split_clusters_local=True,
    )
    owner = [c for c in out if any(p in x_owner for p in c)][0]
    assert {id(p) for p in x_in_piece} <= {id(p) for p in owner}
    assert _no_pick_twice(out)


def test_aggregate_without_split_is_unchanged():
    """split_clusters_local=False: same clusters, same order, no bookkeeping
    surprise (origins identity, nothing secondary)."""
    b = _event(6, 44.0, 1.0, T0, event_id="B", agency="GEOBS")
    x = _event(5, 46.0, 3.0, T0 + 80, event_id="X", agency="RENASS", start=400)
    out, origins, secondary = aggregate_and_split_by_event_id([b, x], b + x, 3)
    assert out == [b, x] and origins == [0, 1] and secondary == []
    assert aggregate_pick_to_cluster_with_common_event_id([b, x], b + x, 3) == [b, x]


# --- config validation ------------------------------------------------------

def _cluster_cfg(**kw):
    params = dict(eventid_merge_max_tt_s=30.0, eventid_merge_moveout_min_fraction=0.9,
                  eventid_merge_moveout_min_picks=3, eventid_merge_moveout_vp=6.0,
                  eventid_merge_moveout_vs=3.5)
    params.update(kw)
    return SimpleNamespace(**params)


def test_config_validation():
    validate_eventid_merge_config(_cluster_cfg())
    validate_eventid_merge_config(_cluster_cfg(eventid_merge_max_tt_s=None))
    validate_eventid_merge_config(None)
    for bad in (
        dict(eventid_merge_max_tt_s=0),
        dict(eventid_merge_moveout_min_fraction=0),
        dict(eventid_merge_moveout_min_fraction=1.5),
        dict(eventid_merge_moveout_min_picks=0),
        dict(eventid_merge_moveout_vs=6.0),
    ):
        try:
            validate_eventid_merge_config(_cluster_cfg(**bad))
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid config {bad}")


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    failures = []
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failures.append(t.__name__)
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)
