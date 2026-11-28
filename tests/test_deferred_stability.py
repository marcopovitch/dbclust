"""Deferred clusters carry the stability of their source cluster, never a default 1.0."""
from obspy import UTCDateTime
from obspy.core.event import Arrival, Event, Origin, Pick, WaveformStreamID

from dbclust.clusterize import Clusterize
from dbclust.core import (
    deferred_source_stability,
    find_cluster_index_for_event,
    find_cluster_phases_for_event,
)
from dbclust.dbclust2pyocto import ORPHAN_STABILITY
from dbclust.phase import Phase

T0 = UTCDateTime(2014, 7, 9, 12, 10)


def _phase(sta, dt, phase="P"):
    return Phase(
        network="FR", station=sta, location="00", channel="HHZ", phase=phase,
        time=T0 + dt, time_uncertainty=0.1, proba=0.9, info_sta="", event_id=None,
        coord={"latitude": 45.0, "longitude": 6.0, "elevation": 0.0},
    )


def _event(phases):
    picks = [
        Pick(time=p.time, phase_hint=p.phase,
             waveform_id=WaveformStreamID(network_code=p.network, station_code=p.station))
        for p in phases
    ]
    origin = Origin(time=T0, latitude=45.0, longitude=6.0, arrivals=[
        Arrival(pick_id=pk.resource_id, phase=pk.phase_hint, time_weight=1.0, time_residual=0.0)
        for pk in picks
    ])
    ev = Event(picks=picks, origins=[origin])
    ev.preferred_origin_id = origin.resource_id
    return ev


def test_absorb_deferred_cluster_uses_given_stability():
    clust = Clusterize(phases=None, min_cluster_size=3, average_velocity=5.0)
    clust.clusters = [[_phase("AAA", 0), _phase("BBB", 1), _phase("CCC", 2)]]
    clust.clusters_stability = [0.12]
    clust.noise = []
    deferred = [_phase(s, 400 + i) for i, s in enumerate(("DDD", "EEE", "FFF"))]

    clust.absorb_deferred_cluster(deferred, overlap_seconds=0.0, stability=0.25)

    assert len(clust.clusters_stability) == len(clust.clusters) == 2
    assert list(clust.clusters_stability) == [0.12, 0.25]


def test_deferred_source_stability():
    assert deferred_source_stability([0.3, 0.7], 1) == 0.7
    assert deferred_source_stability([0.3], -1) == ORPHAN_STABILITY
    assert deferred_source_stability([0.3], 5) == ORPHAN_STABILITY
    assert deferred_source_stability([], 0) == ORPHAN_STABILITY


def test_core_never_defaults_stability_to_one():
    """Project rule: an unknown cluster stability is ORPHAN_STABILITY, never 1.0."""
    import re
    from pathlib import Path

    import dbclust.core

    src = Path(dbclust.core.__file__).read_text()
    # an `else 1.0` within 3 lines after a clusters_stability access
    assert not re.search(r"clusters_stability[^\n]*(?:\n[^\n]*){0,3}?else\s+1\.0", src)


def test_inherit_parent_stability_and_ops():
    from types import SimpleNamespace
    from dbclust.dbclust2pyocto import _inherit_parent_stability_and_ops

    a, b = _phase("AAA", 0), _phase("BBB", 1)
    c, d = _phase("CCC", 10), _phase("DDD", 11)
    e = _phase("EEE", 99)  # noise pick with no parent
    myclust = SimpleNamespace(clusters=[[a, b], [c, d]], clusters_stability=[0.30, 0.60])
    newclust = SimpleNamespace(clusters=[[a, b], [c, e]])

    _inherit_parent_stability_and_ops(myclust, newclust)

    assert list(newclust.clusters_stability) == [0.30, 0.60]  # mean over parents; e has none
    assert newclust.clusters_pyocto_ops[0]["op"] == "passthrough"

    # A cluster with no parent at all gets ORPHAN_STABILITY, not a default 1.0
    newclust2 = SimpleNamespace(clusters=[[e]])
    _inherit_parent_stability_and_ops(myclust, newclust2)
    assert list(newclust2.clusters_stability) == [ORPHAN_STABILITY]


def test_find_cluster_index_for_event():
    c0 = [_phase("AAA", 0), _phase("BBB", 1)]
    c1 = [_phase("CCC", 30), _phase("DDD", 31), _phase("EEE", 32)]
    ev = _event(c1[:2])
    assert find_cluster_index_for_event(ev, [c0, c1]) == 1
    assert find_cluster_phases_for_event(ev, [c0, c1]) == c1
    assert find_cluster_index_for_event(_event([_phase("ZZZ", 99)]), [c0, c1]) == -1
