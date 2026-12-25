"""Rule 1 ***K fallback supersede: predicate (_same_physical_event) and loop
(_supersede_pending_fallbacks).

Regression tests for the 2026-12-24 review findings:
- a fallback must only be superseded by an event of a LATER window (a
  same-window event is a concurrent detection, not a re-detection);
- an anchor-only match (single shared catalog event_id, no sufficient pick
  overlap) additionally requires close preferred origins, because one
  mis-associated catalog pick can tag two DISTINCT events with the same
  event_id (2017-11-17 aftershock case).
"""
from obspy import UTCDateTime
from obspy.core.event import CreationInfo, Event, Origin, Pick, WaveformStreamID

from dbclust.core import _same_physical_event, _supersede_pending_fallbacks

T0 = UTCDateTime(2019, 4, 30, 6, 10)
DT = 5.0  # max_origin_dt_s used in the tests


def _pick(sta, dt, phase="P", anchor=None):
    p = Pick(
        time=T0 + dt,
        phase_hint=phase,
        waveform_id=WaveformStreamID(network_code="FR", station_code=sta),
    )
    if anchor is not None:
        p.creation_info = CreationInfo(agency_id="TEST", author=anchor)
    return p


def _event(picks, origin_dt=0.0):
    origin = Origin(time=T0 + origin_dt, latitude=45.0, longitude=6.0)
    ev = Event(picks=picks, origins=[origin])
    ev.preferred_origin_id = origin.resource_id
    return ev


# ---------------------------------------------------------------------------
# Predicate: _same_physical_event
# ---------------------------------------------------------------------------

def test_pick_overlap_majority_supersedes():
    a = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    b = _event(
        [_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)]
        + [_pick("E", 4), _pick("F", 5), _pick("G", 6), _pick("H", 7)],
        origin_dt=30.0,  # origins far apart: pick overlap alone suffices
    )
    assert _same_physical_event(a, b, DT)


def test_pick_overlap_minority_does_not_supersede():
    a = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2)] + [_pick(f"S{i}", 10 + i) for i in range(7)])
    b = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2)] + [_pick(f"T{i}", 20 + i) for i in range(7)])
    assert not _same_physical_event(a, b, DT)


def test_too_few_shared_picks_do_not_supersede():
    a = _event([_pick("A", 0), _pick("B", 1)])
    b = _event([_pick("A", 0), _pick("B", 1)])
    assert not _same_physical_event(a, b, DT)


def test_phase_family_matching():
    a = _event([_pick("A", 0, phase="Pg"), _pick("B", 1, phase="Sg"), _pick("C", 2, phase="Pg")])
    b = _event([_pick("A", 0, phase="P"), _pick("B", 1, phase="S"), _pick("C", 2, phase="P")])
    assert _same_physical_event(a, b, DT)


def test_disjoint_events_do_not_supersede():
    a = _event([_pick("A", 0, anchor="smi:local/ev1"), _pick("B", 1), _pick("C", 2)])
    b = _event([_pick("X", 10, anchor="smi:local/ev2"), _pick("Y", 11), _pick("Z", 12)], origin_dt=60.0)
    assert not _same_physical_event(a, b, DT)


def test_anchor_only_with_close_origins_supersedes():
    # re-detection that lost its picks: no common pick, one shared anchor,
    # origins within the tolerance -> same event
    a = _event([_pick("A", 0, anchor="smi:local/ev1"), _pick("B", 1), _pick("C", 2)])
    b = _event([_pick("X", 10, anchor="smi:local/ev1"), _pick("Y", 11), _pick("Z", 12)], origin_dt=2.0)
    assert _same_physical_event(a, b, DT)


def test_anchor_only_with_far_origins_does_not_supersede():
    # 2017-11-17 aftershock case: two DISTINCT events sharing one
    # mis-associated catalog event_id, no common pick, origins far apart
    a = _event([_pick("A", 0, anchor="smi:local/ev1"), _pick("B", 1), _pick("C", 2)])
    b = _event([_pick("X", 10, anchor="smi:local/ev1"), _pick("Y", 11), _pick("Z", 12)], origin_dt=60.0)
    assert not _same_physical_event(a, b, DT)


def test_anchor_only_without_origin_does_not_supersede():
    a = _event([_pick("A", 0, anchor="smi:local/ev1"), _pick("B", 1), _pick("C", 2)])
    b = Event(picks=[_pick("X", 10, anchor="smi:local/ev1"), _pick("Y", 11), _pick("Z", 12)])
    assert not _same_physical_event(a, b, DT)


# ---------------------------------------------------------------------------
# Loop: _supersede_pending_fallbacks
# ---------------------------------------------------------------------------

def _fb(picks, window, origin_dt=0.0):
    return (_event(picks, origin_dt=origin_dt), window)


def test_later_window_reDetection_supersedes():
    fb = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    redet = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3), _pick("E", 4)])
    still, superseded = _supersede_pending_fallbacks([(fb, 1)], [redet], 2, DT)
    assert still == []
    assert superseded == [(fb, redet)]


def test_same_window_event_does_not_supersede():
    # review finding 1: the ***X loop must not compare a fallback against
    # events of the SAME window it was created in
    fb = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    concurrent = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    still, superseded = _supersede_pending_fallbacks([(fb, 2)], [concurrent], 2, DT)
    assert still == [(fb, 2)]
    assert superseded == []


def test_non_matching_survivor_keeps_fallback():
    fb = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    other = _event([_pick("X", 10), _pick("Y", 11), _pick("Z", 12)], origin_dt=60.0)
    still, superseded = _supersede_pending_fallbacks([(fb, 1)], [other], 2, DT)
    assert still == [(fb, 1)]
    assert superseded == []


def test_newer_window_fallback_supersedes_older_fallback():
    # a ***K created in the current window is a valid superseder for an
    # older pending fallback (Rule 1 can fire again on a re-detection)
    old_fb = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    new_fb = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3), _pick("E", 4)])
    still, superseded = _supersede_pending_fallbacks(
        [(old_fb, 1), (new_fb, 2)], [new_fb], 2, DT
    )
    assert still == [(new_fb, 2)]
    assert superseded == [(old_fb, new_fb)]


def test_anchor_only_far_origins_not_superseded_by_loop():
    fb = _event([_pick("A", 0, anchor="smi:local/ev1"), _pick("B", 1), _pick("C", 2)])
    other = _event([_pick("X", 10, anchor="smi:local/ev1"), _pick("Y", 11), _pick("Z", 12)], origin_dt=60.0)
    still, superseded = _supersede_pending_fallbacks([(fb, 1)], [other], 2, DT)
    assert still == [(fb, 1)]
    assert superseded == []


def test_mixed_pending_one_superseded_one_kept():
    fb1 = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    fb2 = _event([_pick("X", 10), _pick("Y", 11), _pick("Z", 12)], origin_dt=60.0)
    redet = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    still, superseded = _supersede_pending_fallbacks(
        [(fb1, 1), (fb2, 1)], [redet], 2, DT
    )
    assert still == [(fb2, 1)]
    assert superseded == [(fb1, redet)]
