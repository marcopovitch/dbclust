"""Display/relocation helpers must not crash on external origins (no quality,
no weights, no preferred origin) after a successful localization."""

import pytest
from obspy import UTCDateTime
from obspy.core.event import Arrival, Event, Origin, OriginQuality

from dbclust.localization import (
    LocalizationError,
    NllLoc,
    _fmt_or_dash,
    format_origin,
)


def _origin(quality=None):
    return Origin(
        time=UTCDateTime(2024, 1, 1), latitude=48.0, longitude=7.0,
        depth=5000.0, quality=quality,
    )


def test_fmt_or_dash():
    assert _fmt_or_dash(None, ".2f") == "-"
    assert _fmt_or_dash(0.5, ".2f") == "0.50"


def test_format_origin_without_quality():
    out = format_origin(_origin(quality=None), "ext")
    assert out.startswith("ext, ")


def test_format_origin_with_quality():
    q = OriginQuality(used_station_count=4, used_phase_count=7, standard_error=0.2)
    out = format_origin(_origin(q), "x")
    assert "0.200" in out and ", 4, 7," in out


def test_format_origin_arrival_without_weight():
    o = _origin()
    o.arrivals = [Arrival(phase="P")]
    format_origin(o, "x")  # must not raise


def test_reloc_event_without_preferred_origin():
    ev = Event(origins=[_origin()])
    ev.preferred_origin_id = None
    nll = NllLoc.__new__(NllLoc)  # no NLL install needed: fails before any run
    with pytest.raises(LocalizationError, match="no preferred origin"):
        nll.reloc_event(ev)
