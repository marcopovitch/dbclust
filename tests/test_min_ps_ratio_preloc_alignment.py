"""min_ps_ratio filtering keeps pyocto_preloc aligned with pyocto_clusters.

Before the fix, every PyOcto event's prelocation was stored while only the
clusters passing min_ps_ratio were kept: one filtered event shifted all later
prelocations onto the wrong cluster (NLL model, event-ID merge guard, moveout
refusion).
"""
import pytest
from obspy import UTCDateTime

from dbclust.dbclust2pyocto import _filter_by_min_ps_ratio
from dbclust.phase import Phase

T0 = UTCDateTime(2014, 7, 9, 12, 10)


def _phase(sta, dt, phase="P"):
    return Phase(
        network="FR", station=sta, location="00", channel="HHZ", phase=phase,
        time=T0 + dt, time_uncertainty=0.1, proba=0.9, info_sta="", event_id=None,
        coord={"latitude": 45.0, "longitude": 6.0, "elevation": 0.0},
    )


def _p_only(n, dt0=0.0):
    return [_phase(f"S{k}", dt0 + k) for k in range(n)]


def _p_and_s(n, dt0=0.0):
    return [_phase(f"S{k}", dt0 + k) for k in range(n)] + [
        _phase(f"S{k}", dt0 + k + 3, "S") for k in range(n)
    ]


def test_filtered_event_drops_its_own_preloc():
    clusters = [_p_only(4), _p_and_s(4, 100), _p_and_s(3, 200)]
    prelocs = [{"name": "ev0"}, {"name": "ev1"}, {"name": "ev2"}]

    kept, kept_pre, n_filtered = _filter_by_min_ps_ratio(clusters, prelocs, 0.5)

    assert kept == clusters[1:]
    assert [p["name"] for p in kept_pre] == ["ev1", "ev2"]
    assert n_filtered == 4


def test_nothing_filtered_keeps_everything():
    clusters = [_p_and_s(3), _p_and_s(4, 100)]
    prelocs = [{"name": "a"}, {"name": "b"}]

    kept, kept_pre, n_filtered = _filter_by_min_ps_ratio(clusters, prelocs, 0.5)

    assert kept == clusters
    assert kept_pre == prelocs
    assert n_filtered == 0


def test_misaligned_inputs_raise():
    with pytest.raises(ValueError):
        _filter_by_min_ps_ratio([_p_and_s(3)], [], 0.5)
