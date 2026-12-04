"""C7: an automatic pick in phase conflict ("removed: already set") must leave
the event before the pass-2 NLLOC_OBS file is written (the writer serialises
every pick of the event), unless the arrival holding the target phase is
itself removed by another filter, in which case the station keeps it.
"""
import json
from collections import OrderedDict
from types import SimpleNamespace

import pandas as pd
from obspy import UTCDateTime
from obspy.core.event import Arrival, Event, Origin, OriginQuality, Pick, WaveformStreamID

import dbclust.localization as loc
from dbclust.localization import NllLoc

T0 = UTCDateTime(2014, 7, 9, 12, 10)


def _nllloc():
    n = object.__new__(NllLoc)
    n.min_dist_relabel_deg = 0
    n.use_deactivated_arrivals = False
    n.min_time_weight = None
    n.dist_km_cutoff = None
    n.enable_residual_threshold_with_pick_zone = False
    n.enable_relabel_pick_zone = True
    n.enable_time_weight_outlier_filter = False
    n.P_time_residual_threshold = None
    n.S_time_residual_threshold = None
    return n


def _event():
    wid = WaveformStreamID(network_code="FR", station_code="STA", channel_code="HHZ")
    p = Pick(time=T0 + 5, phase_hint="P", waveform_id=wid, evaluation_mode="automatic")
    s = Pick(time=T0 + 9, phase_hint="S", waveform_id=wid, evaluation_mode="automatic")
    arrivals = [
        Arrival(pick_id=pk.resource_id, phase=pk.phase_hint, time_weight=1.0,
                time_residual=0.0, distance=0.3)
        for pk in (p, s)
    ]
    origin = Origin(time=T0, latitude=45.0, longitude=6.0, arrivals=arrivals,
                    quality=OriginQuality())
    ev = Event(picks=[p, s], origins=[origin])
    ev.preferred_origin_id = origin.resource_id
    return ev, p, s


def _zone():
    return SimpleNamespace(picks_delimiter=pd.DataFrame({"region": ["R"]}), sigma=[])


def _always_pg(*_args, **_kwargs):
    return "Pg", 0.9, OrderedDict({"Pg": 0.9}), 0.9


def _action(relabel, pick, phase):
    key = f"{pick.waveform_id.get_seed_string()}-{phase}-{pick.time}"
    return json.loads(relabel[key].text)["relabel"]["action"]


def test_conflicting_automatic_pick_removed_before_pass2(monkeypatch):
    monkeypatch.setattr(loc, "get_best_polygon_for_point", _always_pg)
    ev, p, s = _event()

    ev, relabel = _nllloc().cleanup_picks_and_relabel_picks(ev, _zone())

    assert ev.picks == [p]
    assert [a.phase for a in ev.preferred_origin().arrivals] == ["Pg"]
    assert _action(relabel, s, "S") == "removed: already set"


def test_conflict_kept_when_phase_holder_is_removed(monkeypatch):
    # The Pg holder has a null pass-1 weight: with use_deactivated_arrivals
    # False it is removed by the time_weight=0 rule, so the S that conflicts
    # with it must stay (otherwise the station would lose both picks).
    monkeypatch.setattr(loc, "get_best_polygon_for_point", _always_pg)
    ev, p, s = _event()
    p.phase_hint = "Pg"
    p_arrival = ev.preferred_origin().arrivals[0]
    p_arrival.phase = "Pg"
    p_arrival.time_weight = 0.0

    ev, relabel = _nllloc().cleanup_picks_and_relabel_picks(ev, _zone())

    assert ev.picks == [s]
    assert [a.phase for a in ev.preferred_origin().arrivals] == ["S"]
    assert _action(relabel, s, "S") == "ignored: already set (holder removed)"


def test_no_time_weight_mad_between_passes(monkeypatch):
    # The time_weight MAD filter runs on pass 0 and pass 2, not here.
    monkeypatch.setattr(loc, "get_best_polygon_for_point", _always_pg)
    called = []
    monkeypatch.setattr(NllLoc, "_detect_mad_outliers", lambda self, e, o: called.append(1) or [])
    ev, _, _ = _event()

    _nllloc().cleanup_picks_and_relabel_picks(ev, _zone())

    assert called == []
