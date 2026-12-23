"""Regression tests for the moveout fragment re-fusion logic in
dbclust/dbclust2pyocto.py (_refuse_fragment_events, _dedup_picks_prefer_event_id,
_haversine_km, _tolerance_candidates).

These use lightweight fakes instead of real Phase/Clusterize objects so they
run without ObsPy/PyOcto/NonLinLoc — matches the rest of this repo's
test_*.py convention (plain assertions, runnable directly with `python
test_refuse_fragment_events.py`; also discoverable by pytest if introduced
later, since every check lives in a test_* function).
"""
import datetime

from dbclust.dbclust2pyocto import (
    _dedup_picks_prefer_event_id,
    _haversine_km,
    _refuse_fragment_events,
    _tolerance_candidates,
)


class FakePhase:
    def __init__(self, net, sta, phase, t, lat, lon, event_id=None):
        self.network = net
        self.station = sta
        self.phase = phase
        self.time = t
        self.coord = {"latitude": lat, "longitude": lon}
        self.event_id = event_id

    def is_p(self):
        return self.phase[0].upper() == "P"

    def is_s(self):
        return self.phase[0].upper() == "S"

    def __repr__(self):
        return f"<{self.station}/{self.phase}/eid={self.event_id}>"


class FakeTime(float):
    """Minimal stand-in for dbclust's Phase.time (UTCDateTime-like): supports
    float() and .datetime, which is all _refuse_fragment_events/dedup need.
    """

    @property
    def datetime(self):
        return datetime.datetime.fromtimestamp(float(self))


T0 = 1700000000.0


def _station_ring(n, t0, start_idx=0):
    """n picks on n distinct stations, all consistent with a single source
    near (0, 0) at time t0 (tiny lat/lon/time offsets, well within any
    reasonable vp/vs moveout bound)."""
    return [
        FakePhase("XX", f"ST{start_idx + i}", "P", FakeTime(t0 + i * 0.01), 0.01 * i, 0.01 * i)
        for i in range(n)
    ]


def _preloc(t, lat, lon):
    """Preloc dict with the keys preloc_pseudo_tt needs (time, latitude,
    longitude) — real prelocs from get_events_list carry all three."""
    return {
        "time": datetime.datetime.fromtimestamp(t),
        "latitude": lat,
        "longitude": lon,
    }


def test_fragment_fuses_into_compatible_larger_event():
    """A small, moveout-compatible fragment must be fused into the larger
    event it split off from."""
    large = _station_ring(10, T0)
    small = _station_ring(3, T0, start_idx=10)
    clusters = [small, large]
    prelocs = [_preloc(T0 + 0.05, 0.06, 0.06), _preloc(T0, 0.0, 0.0)]

    n_fused = _refuse_fragment_events(
        clusters, prelocs, vp=6.0, vs=3.5, min_station_count=5, max_search_dist=8.0,
        vmean=5.0, max_origin_tt_s=5.0,
    )

    assert n_fused == 1
    assert len(clusters) == 1
    assert len(clusters[0]) == 13


def test_distinct_nearby_event_is_not_fused():
    """A genuinely separate event, close in time but geometrically
    incompatible with the moveout bound, must not be merged in."""
    large = _station_ring(10, T0)
    distinct = [
        FakePhase(
            "XX", f"ST{10 + i}", "P", FakeTime(T0 + 50 + i * 0.01), 5.0 + 0.01 * i, 5.0 + 0.01 * i
        )
        for i in range(3)
    ]
    clusters = [distinct, large]
    prelocs = [_preloc(T0 + 50, 5.0, 5.0), _preloc(T0, 0.0, 0.0)]

    n_fused = _refuse_fragment_events(
        clusters, prelocs, vp=6.0, vs=3.5, min_station_count=5, max_search_dist=8.0,
        vmean=5.0, max_origin_tt_s=5.0,
    )

    assert n_fused == 0
    assert len(clusters) == 2


def test_fragment_larger_than_frag_max_st_is_not_fused():
    """frag_max_st (derived as min_station_count + 1) must still gate: a
    "fragment" as large as the target event is not a fragment."""
    large = _station_ring(10, T0)
    not_a_fragment = _station_ring(10, T0, start_idx=10)
    clusters = [not_a_fragment, large]
    prelocs = [_preloc(T0, 0.05, 0.05), _preloc(T0, 0.0, 0.0)]

    n_fused = _refuse_fragment_events(
        clusters, prelocs, vp=6.0, vs=3.5, min_station_count=5, max_search_dist=8.0,
        vmean=5.0, max_origin_tt_s=5.0,
    )

    assert n_fused == 0
    assert len(clusters) == 2


def test_too_few_cross_pairs_blocks_fusion():
    """min_pairs_checked guards against deciding compatibility from a single
    coincidentally-compatible pair."""
    large = _station_ring(10, T0)
    # Single-pick fragment: at most 1 cross pair, below the default
    # min_pairs_checked=3 threshold.
    single = [FakePhase("XX", "ST99", "P", FakeTime(T0), 0.0, 0.0)]
    clusters = [single, large]
    prelocs = [_preloc(T0, 0.0, 0.0), _preloc(T0, 0.0, 0.0)]

    n_fused = _refuse_fragment_events(
        clusters, prelocs, vp=6.0, vs=3.5, min_station_count=5, max_search_dist=8.0,
        vmean=5.0, max_origin_tt_s=5.0,
    )

    assert n_fused == 0
    assert len(clusters) == 2


def test_empty_clusters_is_a_noop():
    n_fused = _refuse_fragment_events(
        [], [], vp=6.0, vs=3.5, min_station_count=5, max_search_dist=8.0,
        vmean=5.0, max_origin_tt_s=5.0,
    )
    assert n_fused == 0


def _teleseism_target(t0, o_lat, o_lon):
    """12-station target cluster (6 P + 6 S) east/north of a preloc at
    (o_lat, o_lon, t0), picks consistent with that origin (vp=6, vs=3.5)."""
    target = []
    for i in range(6):
        lat = o_lat + 0.5 + 0.1 * i
        lon = o_lon + 0.5 + 0.1 * i
        d = _haversine_km(o_lat, o_lon, lat, lon)
        target.append(FakePhase("FR", f"TP{i}", "P", FakeTime(t0 + d / 6.0), lat, lon))
        target.append(FakePhase("FR", f"TS{i}", "S", FakeTime(t0 + d / 3.5), lat, lon))
    return target


def test_distant_origin_fragment_is_not_fused():
    """Regression — 2022-07-24 ghost event (sihex2022BeSTFlfJTw).

    The moveout re-fusion fused a 4-pick all-S fragment (Massif Central
    stations) into a teleseism cluster although their preloc origins were
    29.07 s and ~175 km apart: the origin bound was max_search_dist (70 s,
    a pick-pair search radius whose distance term accommodates inter-station
    moveout, not an origin-separation scale), and the S-S cross pairs ~250 km
    apart satisfied dt <= d/vs trivially (run log: fraction 1.00, 60/60).
    The origin separation bound (preloc pseudo-TT <= max_origin_tt_s) must
    block the fusion.
    """
    t0 = T0
    o_lat, o_lon = 44.98, 5.19  # target preloc (teleseism-mimicking origin)
    target = _teleseism_target(t0, o_lat, o_lon)
    # Fragment: 4 S picks at Massif Central stations ~175-230 km west, with
    # times fitting the TARGET preloc (vs ~3.65) — the stolen picks.
    frag_stations = [(45.58, 2.92), (45.59, 2.89), (45.57, 2.92), (45.39, 2.56)]
    fragment = [
        FakePhase("XX", f"FS{i}", "S",
                  FakeTime(t0 + _haversine_km(o_lat, o_lon, la, lo) / 3.65), la, lo)
        for i, (la, lo) in enumerate(frag_stations)
    ]
    clusters = [fragment, target]
    prelocs = [
        _preloc(t0 + 29.07, 45.6, 2.9),  # fragment preloc (the real MC event)
        _preloc(t0, o_lat, o_lon),        # target preloc
    ]

    n_fused = _refuse_fragment_events(
        clusters, prelocs, vp=6.0, vs=3.5, min_station_count=4,
        max_search_dist=70.0, vmean=5.0, max_origin_tt_s=5.0,
    )

    assert n_fused == 0
    assert len(clusters) == 2


def test_unlinkable_cross_pairs_block_fusion_despite_close_origins():
    """Regression — linkability veto in cross_moveout_ok.

    With preloc origins nearly identical (pseudo-TT well below
    max_origin_tt_s), same-phase cross pairs whose pseudo-TT exceeds
    max_search_dist were never edges in the clustering graph: the moveout
    filter cannot have been what split them, and dt <= d/v alone is
    trivially true at large distances (d/vs > 100 s). They must veto the
    fusion even though the moveout bound passes.
    """
    t0 = T0
    o_lat, o_lon = 44.98, 5.19
    target = _teleseism_target(t0, o_lat, o_lon)
    # Fragment: 4 S picks ~400 km west; times close enough to the target's
    # S picks that dt <= d/vs holds (moveout bound passes) but pseudo-TT
    # exceeds max_search_dist (linkability veto fires).
    frag_stations = [(45.5, 1.0), (45.6, 1.1), (45.4, 0.9), (45.55, 1.05)]
    fragment = [
        FakePhase("XX", f"FS{i}", "S", FakeTime(t0 + 30.0 + 0.1 * i), la, lo)
        for i, (la, lo) in enumerate(frag_stations)
    ]
    clusters = [fragment, target]
    prelocs = [
        _preloc(t0 + 0.5, o_lat + 0.01, o_lon + 0.01),
        _preloc(t0, o_lat, o_lon),
    ]

    n_fused = _refuse_fragment_events(
        clusters, prelocs, vp=6.0, vs=3.5, min_station_count=4,
        max_search_dist=70.0, vmean=5.0, max_origin_tt_s=5.0,
    )

    assert n_fused == 0
    assert len(clusters) == 2


def test_dedup_prefers_pick_with_event_id_regardless_of_order():
    t = FakeTime(T0)
    no_id = FakePhase("XX", "ST1", "P", t, 0.0, 0.0, event_id=None)
    with_id = FakePhase("XX", "ST1", "P", t, 0.0, 0.0, event_id="evt123")

    result_a = _dedup_picks_prefer_event_id([no_id, with_id])
    result_b = _dedup_picks_prefer_event_id([with_id, no_id])

    assert len(result_a) == 1 and result_a[0].event_id == "evt123"
    assert len(result_b) == 1 and result_b[0].event_id == "evt123"


def test_dedup_keeps_distinct_picks():
    t = FakeTime(T0)
    a = FakePhase("XX", "ST1", "P", t, 0.0, 0.0)
    b = FakePhase("XX", "ST2", "P", t, 0.0, 0.0)  # different station -> distinct

    result = _dedup_picks_prefer_event_id([a, b])

    assert len(result) == 2


def test_haversine_zero_distance():
    assert abs(_haversine_km(45.0, 5.0, 45.0, 5.0)) < 1e-9


def test_haversine_known_distance():
    # Strasbourg -> Paris, ~400 km great-circle.
    d = _haversine_km(48.5734, 7.7521, 48.8566, 2.3522)
    assert 390.0 < d < 410.0


def test_haversine_handles_identical_antipodal_edge_case():
    # Same point at the pole: must not raise even with float rounding.
    assert _haversine_km(90.0, 0.0, 90.0, 0.0) == 0.0


def test_tolerance_candidates_descend_from_original_to_min():
    candidates = _tolerance_candidates(2.0, {1: 0.5, 0: 0.1}, 0.5)
    assert candidates == [2.0, 1.5, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    assert candidates == sorted(candidates, reverse=True)
    assert candidates[-1] >= 0.5


def test_tolerance_candidates_single_step():
    candidates = _tolerance_candidates(1.0, {0: 0.5}, 0.5)
    assert candidates == [1.0, 0.5]


# Steps used by core.py (audit 2026-12-12, #3).
CORE_STEPS = {1: 1, 0.5: 0.1, 0: 0.05}
FINE = [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1]


def test_tolerance_candidates_step_stops_at_band_bound():
    # 1.5 - 1 = 0.5 skipped the whole 0.1 band; the step stops at 1.0.
    assert _tolerance_candidates(1.5, CORE_STEPS, 0.1) == [1.5, 1.0] + FINE
    assert _tolerance_candidates(2.5, CORE_STEPS, 0.1) == [2.5, 1.5, 1.0] + FINE
    assert _tolerance_candidates(1.2, CORE_STEPS, 0.1) == [1.2, 1.0] + FINE
    assert _tolerance_candidates(0.75, CORE_STEPS, 0.1) == [0.75, 0.65, 0.55, 0.5] + FINE[5:]


def test_tolerance_candidates_no_float_drift():
    # Accumulated float error gave 0.5000000001 (> 0.5: 0.4 instead of 0.45)
    # and 0.0999 (< 0.1: last candidate dropped).
    assert _tolerance_candidates(5, CORE_STEPS, 0.1) == [5, 4, 3, 2, 1.0] + FINE


def test_tolerance_candidates_band_order_does_not_matter():
    assert _tolerance_candidates(1.5, {0: 0.05, 0.5: 0.1, 1: 1}, 0.1) == [1.5, 1.0] + FINE


def test_tolerance_below_min_is_tried_alone():
    # Was an empty list, then IndexError on candidates[0].
    assert _tolerance_candidates(0.05, CORE_STEPS, 0.1) == [0.05]


def test_tolerance_candidates_terminate_with_zero_min():
    assert _tolerance_candidates(0.1, CORE_STEPS, 0) == [0.1, 0.05, 0]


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
