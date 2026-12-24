"""Rule 1 ***K fallback supersede criterion (_same_physical_event).

A fallback kept in the window overlap zone must be dropped when a later
window of the same partition re-detects the same physical event, even with
somewhat different picks; it must NOT be dropped for a genuinely different
event (that would recreate the ev5-type loss the fallback fixes).
"""
from obspy import UTCDateTime
from obspy.core.event import CreationInfo, Event, Origin, Pick, WaveformStreamID

from dbclust.core import _same_physical_event

T0 = UTCDateTime(2019, 4, 30, 6, 10)


def _pick(sta, dt, phase="P", anchor=None):
    p = Pick(
        time=T0 + dt,
        phase_hint=phase,
        waveform_id=WaveformStreamID(network_code="FR", station_code=sta),
    )
    if anchor is not None:
        p.creation_info = CreationInfo(agency_id="TEST", author=anchor)
    return p


def _event(picks):
    ev = Event(picks=picks, origins=[Origin(time=T0, latitude=45.0, longitude=6.0)])
    return ev


def test_shared_catalog_anchor_supersedes():
    a = _event([_pick("A", 0, anchor="smi:local/ev1"), _pick("B", 1), _pick("C", 2)])
    b = _event([_pick("X", 10, anchor="smi:local/ev1"), _pick("Y", 11), _pick("Z", 12)])
    assert _same_physical_event(a, b)


def test_shared_picks_majority_supersedes():
    # no anchors; 4 shared picks out of 4 (smaller set) -> supersede
    a = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)])
    b = _event(
        [_pick("A", 0), _pick("B", 1), _pick("C", 2), _pick("D", 3)]
        + [_pick("E", 4), _pick("F", 5), _pick("G", 6), _pick("H", 7)]
    )
    assert _same_physical_event(a, b)


def test_shared_picks_minority_do_not_supersede():
    # 3 shared picks but only 3/10 of the smaller set -> different event
    a = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2)] + [_pick(f"S{i}", 10 + i) for i in range(7)])
    b = _event([_pick("A", 0), _pick("B", 1), _pick("C", 2)] + [_pick(f"T{i}", 20 + i) for i in range(7)])
    assert not _same_physical_event(a, b)


def test_too_few_shared_picks_do_not_supersede():
    a = _event([_pick("A", 0), _pick("B", 1)])
    b = _event([_pick("A", 0), _pick("B", 1)])
    assert not _same_physical_event(a, b)


def test_phase_family_matching():
    # same station/time but Pg vs P (same family) still matches
    a = _event([_pick("A", 0, phase="Pg"), _pick("B", 1, phase="Sg"), _pick("C", 2, phase="Pg")])
    b = _event([_pick("A", 0, phase="P"), _pick("B", 1, phase="S"), _pick("C", 2, phase="P")])
    assert _same_physical_event(a, b)


def test_disjoint_events_do_not_supersede():
    a = _event([_pick("A", 0, anchor="smi:local/ev1"), _pick("B", 1), _pick("C", 2)])
    b = _event([_pick("X", 10, anchor="smi:local/ev2"), _pick("Y", 11), _pick("Z", 12)])
    assert not _same_physical_event(a, b)
