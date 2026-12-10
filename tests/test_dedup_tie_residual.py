"""Same station/phase dedup before relabeling: best time_weight, then the
smallest |time_residual| on a weight tie (two null pass-1 weights)."""
import logging

from obspy import UTCDateTime
from obspy.core.event import Arrival, Event, Origin, Pick, WaveformStreamID

from dbclust.localization import dedup_same_station_phase_arrivals

logging.disable(logging.WARNING)


def _event(rows):
    """rows: (station, phase, seconds, weight, residual, agency)."""
    picks, arrivals = [], []
    for sta, phase, sec, w, r, agency in rows:
        p = Pick(
            time=UTCDateTime(2024, 1, 1, 0, 0, 0) + sec,
            phase_hint=phase,
            waveform_id=WaveformStreamID(network_code="XX", station_code=sta),
            creation_info={"agency_id": agency},
        )
        picks.append(p)
        arrivals.append(
            Arrival(pick_id=p.resource_id, phase=phase, time_weight=w, time_residual=r)
        )
    origin = Origin(arrivals=arrivals)
    return Event(picks=picks, origins=[origin]), origin


def _kept(event, origin):
    out = []
    for a in origin.arrivals:
        p = a.pick_id.get_referred_object()
        out.append((p.waveform_id.station_code, a.phase, p.creation_info.agency_id))
    return sorted(out)


def test_null_weight_tie_keeps_smallest_residual():
    ev, o = _event([
        ("STA", "P", 12.20, 0.0, 3.2, "RENASS"),  # first in .obs order
        ("STA", "P", 12.90, 0.0, 0.4, "SED"),
        ("OTH", "P", 10.00, 1.0, 0.1, "RENASS"),
    ])
    assert dedup_same_station_phase_arrivals(ev, o) == 1
    assert _kept(ev, o) == [("OTH", "P", "RENASS"), ("STA", "P", "SED")]
    assert len(ev.picks) == 2


def test_negative_residual_compared_in_absolute_value():
    ev, o = _event([
        ("STA", "S", 20.0, 0.0, -0.3, "RENASS"),
        ("STA", "S", 21.0, 0.0, 1.0, "LDG"),
    ])
    dedup_same_station_phase_arrivals(ev, o)
    assert _kept(ev, o) == [("STA", "S", "RENASS")]


def test_weight_still_decides_before_residual():
    ev, o = _event([
        ("STA", "P", 12.20, 0.3, 0.05, "RENASS"),
        ("STA", "P", 12.90, 1.1, 0.60, "SED"),
    ])
    dedup_same_station_phase_arrivals(ev, o)
    assert _kept(ev, o) == [("STA", "P", "SED")]


def test_full_tie_keeps_obs_order():
    ev, o = _event([
        ("STA", "P", 12.20, 0.0, 0.5, "RENASS"),
        ("STA", "P", 12.90, 0.0, -0.5, "SED"),
    ])
    dedup_same_station_phase_arrivals(ev, o)
    assert _kept(ev, o) == [("STA", "P", "RENASS")]


def test_missing_residual_sorts_last():
    ev, o = _event([
        ("STA", "P", 12.20, 0.0, None, "RENASS"),
        ("STA", "P", 12.90, 0.0, 2.0, "SED"),
    ])
    dedup_same_station_phase_arrivals(ev, o)
    assert _kept(ev, o) == [("STA", "P", "SED")]


def test_different_phases_or_stations_untouched():
    ev, o = _event([
        ("STA", "P", 12.20, 0.0, 3.0, "RENASS"),
        ("STA", "Pg", 12.25, 0.0, 0.1, "LDG"),
        ("STB", "P", 13.00, 0.0, 0.2, "SED"),
    ])
    assert dedup_same_station_phase_arrivals(ev, o) == 0
    assert len(o.arrivals) == 3
