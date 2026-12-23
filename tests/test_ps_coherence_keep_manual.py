"""Tests for the manual-pick exemption on the "hard, external" P-S coherence
check (filter_incoherent_ps_pairs pass 2, config ps_coherence_keep_manual).

Reference case: ISTerre2017wmmfkh (2026-12-23) — the manual P+S pairs of a
real local catalog event were dropped because PyOcto had mis-assigned them
to a phantom origin ~150 km away (S-P ~1 s impossible at that distance);
the real event never formed and its identity anchored the phantom.
"""
from dbclust.dbclust2pyocto import filter_incoherent_ps_pairs


class FakePhase:
    def __init__(self, station, phase, time, event_id=None, evaluation=None,
                 lat=45.0, lon=6.0):
        self.network = "XX"
        self.station = station
        self.phase = phase
        self.time = time
        self.event_id = event_id
        self.evaluation = evaluation
        self.coord = {"latitude": lat, "longitude": lon, "elevation": 0.0}

    def is_p(self):
        return self.phase.upper().startswith("P")

    def is_s(self):
        return self.phase.upper().startswith("S")


# Station at (45.0, 6.0); phantom origin ~155 km north at (46.4, 6.0).
# Expected S-P there: ~14-24 s (vp=6.0, vs=3.5, zlim=(0, 50), error budget);
# observed S-P = 0.83 s -> geometric mismatch, as in the wmmfkh case.
FAR_LAT, FAR_LON = 46.4, 6.0
ZLIM = (0.0, 50.0)


def _pair(evaluation):
    p = FakePhase("EPIR", "P", 100.0, event_id="evt1", evaluation=evaluation)
    s = FakePhase("EPIR", "S", 100.83, event_id="evt1", evaluation=evaluation)
    return p, s


def _run(s_assigned, p_external, keep_manual, protected_event_ids=None):
    """S assigned to the far phantom origin, P external (unassigned)."""
    return filter_incoherent_ps_pairs(
        [s_assigned], FAR_LAT, FAR_LON, ZLIM, vp=6.0, vs=3.5,
        external_candidates=[p_external], keep_manual=keep_manual,
        protected_event_ids=protected_event_ids,
    )


def test_manual_pair_kept_on_mismatch_when_protected():
    """Manual pick of a RARE (protected) event_id is kept on mismatch."""
    p, s = _pair("manual")
    kept, dropped = _run(s, p, keep_manual=True, protected_event_ids={"evt1"})
    assert dropped == []
    assert kept == [s]


def test_manual_pair_of_well_covered_event_dropped():
    """Manual pick of a well-covered (non-protected) event_id keeps the
    historical drop — the real event holds other copies elsewhere."""
    p, s = _pair("manual")
    kept, dropped = _run(s, p, keep_manual=True, protected_event_ids=set())
    assert kept == []
    assert dropped == [s]


def test_manual_pair_kept_when_no_guard_provided():
    """protected_event_ids=None disables the guard (unguarded keep)."""
    p, s = _pair("manual")
    kept, dropped = _run(s, p, keep_manual=True, protected_event_ids=None)
    assert dropped == []
    assert kept == [s]


def test_keep_manual_false_restores_historical_drop():
    """ps_coherence_keep_manual=False restores the pre-2026-12-23 behavior."""
    p, s = _pair("manual")
    kept, dropped = _run(s, p, keep_manual=False, protected_event_ids={"evt1"})
    assert kept == []
    assert dropped == [s]


def test_automatic_picks_still_dropped():
    """The exemption is manual-only: automatic picks carrying an event_id
    keep the historical drop behavior."""
    p, s = _pair("automatic")
    kept, dropped = _run(s, p, keep_manual=True, protected_event_ids={"evt1"})
    assert kept == []
    assert dropped == [s]
