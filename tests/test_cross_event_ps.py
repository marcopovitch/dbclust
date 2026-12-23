"""Tests for filter_cross_event_ps_picks (cross-event P-S coherence,
"S too early" directional veto) in dbclust/dbclust2pyocto.py.

Regression context: 2022-07-24 window (sihex2022BeSTFjA_EQ) — a
teleseism-train origin held the S picks of real local events whose P picks
went to another cluster or stayed unassigned; filter_incoherent_ps_pairs
never saw the pairs (it only checks one event's picks plus unassigned
externals at hard confidence).

Lightweight fakes, plain assertions: runnable directly with
`python tests/test_cross_event_ps.py` and via pytest.
"""
import datetime

from dbclust.dbclust2pyocto import filter_cross_event_ps_picks


class FakePhase:
    def __init__(self, net, sta, phase, t, lat, lon, event_id=None, agency=None):
        self.network = net
        self.station = sta
        self.phase = phase
        self.time = t
        self.coord = {"latitude": lat, "longitude": lon}
        self.event_id = event_id
        self.agency = agency

    def is_p(self):
        return self.phase[0].upper() == "P"

    def is_s(self):
        return self.phase[0].upper() == "S"


class FakeTime(float):
    """Stand-in for Phase.time (UTCDateTime-like): supports float() and
    ordering comparisons."""

    @property
    def datetime(self):
        return datetime.datetime.fromtimestamp(float(self))


T0 = 1700000000.0
VP, VS = 5.5, 3.2  # apparent velocities (config cluster.apparent_vp/vs)
ZLIM = (0.0, 30.0)
STA_LAT, STA_LON = 45.0, 5.0
FAR_LAT, FAR_LON = 44.0, 5.0  # ~111 km south of the station


def _preloc(lat, lon):
    return {
        "latitude": lat,
        "longitude": lon,
        "time": datetime.datetime.fromtimestamp(T0),
    }


def _run(clusters, prelocs, all_picks):
    clusters = [list(c) for c in clusters]
    n = filter_cross_event_ps_picks(
        clusters, prelocs, all_picks, ZLIM, vp=VP, vs=VS,
    )
    return n, clusters


def test_stolen_s_dropped_from_distant_origin():
    """The theft signature: an S held by a cluster whose preloc is ~111 km
    from the station, with an earlier same-station P in another cluster
    (S-P = 1 s << expected min ~10 s) -> the S is dropped from the distant
    cluster, the P's cluster is untouched."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON)
    ghost = [s_pick]
    owner = [p_pick]
    n, clusters = _run(
        [ghost, owner],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 1
    assert clusters[0] == []          # S dropped from the distant cluster
    assert clusters[1] == [p_pick]    # owner cluster untouched


def test_unassigned_external_p_also_vetted():
    """The external P may be unassigned (in no cluster) — it is still
    vetted via all_picks."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON)
    ghost = [s_pick]
    n, clusters = _run(
        [ghost, []],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],  # p_pick in no cluster
    )
    assert n == 1
    assert clusters[0] == []


def test_marginal_mismatch_not_vetoed():
    """Severity factor: an S-P just below the expected minimum (ratio 0.68
    here) is left alone — bench false positives sat at ratios 0.76-0.94.
    Only severe mismatches (ratio < 0.5) veto."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 13), STA_LAT, STA_LON)
    # sp_min ~ 10.2 s at epi ~111 km; observed S-P = 7 s -> ratio 0.68
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick]


def test_too_late_direction_not_vetoed():
    """Multiplet protection: an external P much earlier (S-P far above the
    expected maximum) is the 'too late' direction — never vetoed, so
    same-location multiplets with shifted origins are safe."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 - 30), STA_LAT, STA_LON)
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick]


def test_causal_order_enforced():
    """An external P AFTER the S is not a candidate pair (P must precede
    S) -> no veto."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 25), STA_LAT, STA_LON)
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick]


def test_own_cluster_p_not_vetted_here():
    """A P in the same cluster is handled by filter_incoherent_ps_pairs
    pass 1, not by this cross-event pass."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON)
    n, clusters = _run(
        [[s_pick, p_pick]],
        [_preloc(FAR_LAT, FAR_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick, p_pick]


def test_local_origin_practically_never_vetoed():
    """For a local origin (preloc at the station) the expected S-P minimum
    is ~0, so the 'too early' veto cannot fire."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON)
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(STA_LAT, STA_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick]


def test_p_picks_are_never_vetted():
    """Only S picks are vetted. A P in a cluster with a bad (far) preloc
    and an external earlier S must NOT be dropped — that is what protects
    the south-Alpine event whose PyOcto preloc sits ~200 km from its real
    source in the 2022-07-24 window."""
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON)
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    n, clusters = _run(
        [[p_pick], [s_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [p_pick, s_pick],
    )
    assert n == 0
    assert clusters[0] == [p_pick]
    assert clusters[1] == [s_pick]


def test_same_agency_different_event_ids_skipped():
    """The agency itself distinguished two events -> not a real pair."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="ev2", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick]


def test_missing_preloc_skips_cluster():
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON)
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON)
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [None, _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick]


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
