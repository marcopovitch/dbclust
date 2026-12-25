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


def _run(clusters, prelocs, all_picks, **kw):
    clusters = [list(c) for c in clusters]
    n = filter_cross_event_ps_picks(
        clusters, prelocs, all_picks, ZLIM, vp=VP, vs=VS, **kw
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


def test_same_event_id_external_p_skipped():
    """ev2 regression (LDG 5014529, 2019-04-11 03:27): the external P carries the
    SAME catalog event_id as the S (both anchored to the same agency event,
    split across two clusters). The agency itself groups the pair, so the P
    is not foreign — the cluster preloc is what is wrong (120 km vs true
    ~12 km). The veto must not fire, even on a severe geometric mismatch."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick]
    assert clusters[1] == [p_pick]


def test_same_event_id_skip_disabled_vetoes():
    """With skip_same_event_id=False the pre-fix behavior is restored: the
    same-event_id pair is vetted like any other and the veto fires on the
    severe mismatch (A/B escape hatch, config key
    ps_coherence_cross_event_skip_same_event_id)."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
        skip_same_event_id=False,
    )
    assert n == 1
    assert clusters[0] == []
    assert clusters[1] == [p_pick]


def test_event_id_on_s_only_still_vetted():
    """Control: the same-event_id skip requires BOTH picks to carry it. An
    external P with no event_id stays foreign -> the veto fires."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON)
    n, clusters = _run(
        [[s_pick], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, p_pick],
    )
    assert n == 1
    assert clusters[0] == []


def test_same_event_id_minority_anchor_vetoed():
    """2019-04-29 06:14 regression (cluster 20): the S and the external P
    share event_id evB, but the S's cluster is DOMINATED by another catalog
    id (evA x3 vs evB x1). The shared id is a minority anchor riding along
    in another event's cluster — the agency's grouping does not describe
    this cluster, so the refined skip must not apply and the veto fires
    (the kept minority Sg had made pass 2 jump ~190 km away)."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="evB", agency="AG")
    a1 = FakePhase("XX", "SB", "P", FakeTime(T0 + 18), STA_LAT, STA_LON,
                   event_id="evA", agency="AG")
    a2 = FakePhase("XX", "SC", "P", FakeTime(T0 + 18), STA_LAT, STA_LON,
                   event_id="evA", agency="AG")
    a3 = FakePhase("XX", "SD", "P", FakeTime(T0 + 18), STA_LAT, STA_LON,
                   event_id="evA", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON,
                       event_id="evB", agency="AG")
    n, clusters = _run(
        [[s_pick, a1, a2, a3], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, a1, a2, a3, p_pick],
    )
    assert n == 1
    assert clusters[0] == [a1, a2, a3]   # S dropped, dominant picks kept
    assert clusters[1] == [p_pick]


def test_same_event_id_dominant_anchor_skipped():
    """ev2/ev4/ev1 gains preserved: the shared event_id is the unique
    (dominant) anchor of the S's cluster -> the skip still applies even
    with the dominant-anchor refinement."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    a1 = FakePhase("XX", "SB", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                   event_id="ev1", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    n, clusters = _run(
        [[s_pick, a1], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, a1, p_pick],
    )
    assert n == 0
    assert clusters[0] == [s_pick, a1]


def test_same_event_id_tie_no_dominant_anchor_vetoed():
    """Tie policy: two catalog ids with equal pick counts in the S's
    cluster mean no unique dominant anchor -> the skip does not apply and
    the veto fires (conservative: an ambiguous cluster is not protected)."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    a1 = FakePhase("XX", "SB", "P", FakeTime(T0 + 18), STA_LAT, STA_LON,
                   event_id="ev2", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON,
                       event_id="ev1", agency="AG")
    n, clusters = _run(
        [[s_pick, a1], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, a1, p_pick],
    )
    assert n == 1
    assert clusters[0] == [a1]


def test_dominant_anchor_requirement_disabled_restores_unrefined_skip():
    """With skip_require_dominant_anchor=False the unrefined skip is
    restored: a minority-anchor same-event_id pair is skipped again
    (A/B escape hatch, config key
    ps_coherence_cross_event_skip_require_dominant_anchor)."""
    s_pick = FakePhase("XX", "STA", "S", FakeTime(T0 + 20), STA_LAT, STA_LON,
                       event_id="evB", agency="AG")
    a1 = FakePhase("XX", "SB", "P", FakeTime(T0 + 18), STA_LAT, STA_LON,
                   event_id="evA", agency="AG")
    a2 = FakePhase("XX", "SC", "P", FakeTime(T0 + 18), STA_LAT, STA_LON,
                   event_id="evA", agency="AG")
    p_pick = FakePhase("XX", "STA", "P", FakeTime(T0 + 19), STA_LAT, STA_LON,
                       event_id="evB", agency="AG")
    n, clusters = _run(
        [[s_pick, a1, a2], [p_pick]],
        [_preloc(FAR_LAT, FAR_LON), _preloc(STA_LAT, STA_LON)],
        [s_pick, a1, a2, p_pick],
        skip_require_dominant_anchor=False,
    )
    assert n == 0
    assert clusters[0] == [s_pick, a1, a2]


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


def test_cross_event_config_keys_defaults():
    """The cross-event filter toggle and severity factor are exposed in the
    Associator config with behavior-preserving defaults (user request
    2026-12-24): enable=True keeps the historical always-on behavior,
    severity_factor=0.5 matches the previously hardcoded value."""
    from dataclasses import fields

    from dbclust.config import Associator

    fmap = {f.name: f for f in fields(Associator)}
    assert "ps_coherence_cross_event_enable" in fmap
    assert fmap["ps_coherence_cross_event_enable"].default is True
    assert "ps_coherence_cross_event_severity_factor" in fmap
    assert fmap["ps_coherence_cross_event_severity_factor"].default == 0.5
    assert "ps_coherence_cross_event_skip_same_event_id" in fmap
    assert fmap["ps_coherence_cross_event_skip_same_event_id"].default is True
    assert "ps_coherence_cross_event_skip_require_dominant_anchor" in fmap
    assert fmap["ps_coherence_cross_event_skip_require_dominant_anchor"].default is True


def test_cross_event_config_keys_load_from_dict():
    """Old configs without the new keys still load (dacite defaults), and
    explicit values are honored."""
    import typing
    from dataclasses import fields, MISSING

    from dacite import from_dict

    from dbclust.config import Associator

    data = {}
    for f in fields(Associator):
        if f.default is not MISSING or f.default_factory is not MISSING:
            continue
        # minimal dummy for required fields, by annotated type
        t = f.type
        if t is float:
            data[f.name] = 1.0
        elif t is int:
            data[f.name] = 1
        elif t is bool:
            data[f.name] = True
        elif t is str:
            data[f.name] = "x"
        elif typing.get_origin(t) is list:
            args = typing.get_args(t)
            data[f.name] = [0.0, 40.0] if args == (float,) else ["PHASENET"]
        else:
            data[f.name] = None  # Optional[...] and friends
    cfg = from_dict(data_class=Associator, data=data)
    assert cfg.ps_coherence_cross_event_enable is True
    assert cfg.ps_coherence_cross_event_severity_factor == 0.5
    assert cfg.ps_coherence_cross_event_skip_same_event_id is True
    assert cfg.ps_coherence_cross_event_skip_require_dominant_anchor is True
    data["ps_coherence_cross_event_enable"] = False
    data["ps_coherence_cross_event_severity_factor"] = 0.3
    data["ps_coherence_cross_event_skip_same_event_id"] = False
    data["ps_coherence_cross_event_skip_require_dominant_anchor"] = False
    cfg2 = from_dict(data_class=Associator, data=data)
    assert cfg2.ps_coherence_cross_event_enable is False
    assert cfg2.ps_coherence_cross_event_severity_factor == 0.3
    assert cfg2.ps_coherence_cross_event_skip_same_event_id is False
    assert cfg2.ps_coherence_cross_event_skip_require_dominant_anchor is False
