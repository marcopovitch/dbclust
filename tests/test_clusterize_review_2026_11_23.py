"""Regression tests for the clusterize.py review of 2026-11-23 (lot A).

- tt_clip_seconds must not undo the TT_FAR push-apart of impossible P-S pairs.
- cluster_merge_based_on_eventid() keeps clusters_pyocto_ops aligned.
- merge() keeps stability / preloc / clusters_pyocto_ops aligned.
- unknown stability is ORPHAN_STABILITY, never 1.0.
- hdbscan_min_samples defaults to 1 and is passed through to HDBSCAN.
"""
import logging

import numpy as np
import pytest
from obspy import UTCDateTime

from dbclust.clusterize import TT_FAR
from dbclust.clusterize import Clusterize
from dbclust.clusterize import clip_tt_matrix
from dbclust.config import ClusterConfig
from dbclust.constants import ORPHAN_STABILITY
from dbclust.phase import Phase

logging.disable(logging.WARNING)

T0 = UTCDateTime(2020, 1, 1)
VMEAN, VP, VS, MAX_SEARCH_DIST = 5.0, 5.5, 3.2, 70


def phase(ph, dt, station="S0", event_id=None, lat=48.0, lon=7.0):
    return Phase(
        network="FR", station=station, location="", channel="HHZ", phase=ph,
        time=T0 + dt, time_uncertainty=0.1, proba=0.9, info_sta=None,
        event_id=event_id,
        coord={"latitude": lat, "longitude": lon, "elevation": 0.0},
    )


def empty_clust(**kw):
    return Clusterize(phases=None, min_cluster_size=3, average_velocity=VMEAN, **kw)


# --- 1. tt_clip_seconds -----------------------------------------------------

def test_clip_keeps_tt_far():
    m = Clusterize.numpy_compute_tt_matrix_vectorized(
        [phase("P", 0.0), phase("S", 100.0), phase("P", 500.0, station="S1")],
        VMEAN, vp=VP, vs=VS, max_search_dist=MAX_SEARCH_DIST,
    )
    assert m[0, 1] == TT_FAR  # S-P = 100 s > sp_max
    clipped = clip_tt_matrix(m, 60.0, MAX_SEARCH_DIST)
    assert clipped[0, 1] == TT_FAR
    assert clipped[1, 0] == TT_FAR
    assert clipped[0, 2] == pytest.approx(60.0)  # normal pair is clipped
    assert np.all(np.diag(clipped) == 0.0)


def test_clip_disabled_is_identity():
    m = np.array([[0.0, 5.0], [5.0, 0.0]])
    assert clip_tt_matrix(m, 0.0) is m


# --- 2c. eventid merge keeps clusters_pyocto_ops aligned ---------------------

def _cluster(eid, t0, sta_prefix):
    return [phase("P", t0 + k, station=f"{sta_prefix}{k}", event_id=eid) for k in range(3)]


def test_eventid_merge_keeps_ops_aligned():
    clust = empty_clust(eventid_shared_min_distinct_ids=1)
    c_a1 = _cluster("A", 0, "A")
    c_b = _cluster("B", 1000, "B")
    c_a2 = _cluster("A", 2, "C")
    clust.clusters = [c_a1, c_b, c_a2]
    clust.clusters_stability = np.array([0.2, 0.5, 0.4])
    clust.clusters_pyocto_ops = [
        {"op": "passthrough", "parent_stabilities": [0.2]},
        {"op": "split", "parent_stabilities": [0.5]},
        {"op": "passthrough", "parent_stabilities": [0.4]},
    ]

    clust.cluster_merge_based_on_eventid()

    assert len(clust.clusters) == 2
    assert len(clust.clusters_pyocto_ops) == 2
    by_eid = {c[0].event_id: i for i, c in enumerate(clust.clusters)}
    a, b = by_eid["A"], by_eid["B"]
    assert clust.clusters_pyocto_ops[b] == {"op": "split", "parent_stabilities": [0.5]}
    assert clust.clusters_pyocto_ops[a]["op"] == "eventid_merge"
    assert sorted(clust.clusters_pyocto_ops[a]["parent_stabilities"]) == [0.2, 0.4]
    assert clust.clusters_stability[b] == pytest.approx(0.5)
    assert clust.clusters_stability[a] == pytest.approx(0.3)


def test_eventid_merge_keeps_real_stability_on_desync():
    clust = empty_clust(eventid_shared_min_distinct_ids=1)
    clust.clusters = [_cluster("A", 0, "A"), _cluster("B", 1000, "B")]
    clust.clusters_stability = np.array([0.7])  # one value missing
    clust.cluster_merge_based_on_eventid()
    assert list(clust.clusters_stability) == pytest.approx([0.7, ORPHAN_STABILITY])


# --- 2a. merge() -------------------------------------------------------------

def test_merge_truncates_too_long_stability():
    c1, c2 = empty_clust(), empty_clust()
    c1.clusters = [_cluster("A", 0, "A")]
    c1.clusters_stability = np.array([0.1])
    c2.clusters = [_cluster("B", 100, "B")]
    c2.clusters_stability = np.array([0.2, 0.9, 0.9])  # too long
    c1.merge(c2)
    assert list(c1.clusters_stability) == [0.1, 0.2]


def test_merge_pads_with_orphan_stability():
    c1, c2 = empty_clust(), empty_clust()
    c2.clusters = [_cluster("B", 100, "B"), _cluster("C", 200, "C")]
    c2.clusters_stability = np.array([0.2])
    c1.merge(c2)
    assert list(c1.clusters_stability) == [0.2, ORPHAN_STABILITY]


def test_merge_concatenates_positional_metadata():
    c1, c2 = empty_clust(), empty_clust()
    c1.clusters = [_cluster("A", 0, "A")]
    c1.clusters_stability = np.array([0.1])
    c1.preloc = [{"id": "a"}]
    c1.clusters_pyocto_ops = [{"op": "passthrough", "parent_stabilities": [0.1]}]
    c2.clusters = [_cluster("B", 100, "B")]
    c2.clusters_stability = np.array([0.2])
    c2.preloc = [{"id": "b"}]
    c2.clusters_pyocto_ops = [{"op": "merge", "parent_stabilities": [0.2, 0.3]}]
    c1.merge(c2)
    assert [p["id"] for p in c1.preloc] == ["a", "b"]
    assert [o["op"] for o in c1.clusters_pyocto_ops] == ["passthrough", "merge"]
    assert c2.preloc is None and c2.clusters_pyocto_ops is None


def test_merge_drops_partial_positional_metadata():
    c1, c2 = empty_clust(), empty_clust()
    c1.clusters = [_cluster("A", 0, "A")]
    c1.clusters_stability = np.array([0.1])
    c1.preloc = [{"id": "a"}]
    c2.clusters = [_cluster("B", 100, "B")]
    c2.clusters_stability = np.array([0.2])
    c1.merge(c2)
    assert c1.preloc is None  # would be misaligned for the new cluster


def test_merge_into_empty_keeps_metadata():
    c1, c2 = empty_clust(), empty_clust()
    c2.clusters = [_cluster("B", 100, "B")]
    c2.clusters_stability = np.array([0.2])
    c2.preloc = [{"id": "b"}]
    c1.merge(c2)
    assert c1.preloc == [{"id": "b"}]


# --- 12. _stability_at -------------------------------------------------------

def test_stability_at_defaults_to_orphan():
    clust = empty_clust()
    clust.clusters = [_cluster("A", 0, "A")]
    clust.clusters_stability = np.array([])
    assert clust._stability_at(0) == ORPHAN_STABILITY


# --- 9. hdbscan_min_samples --------------------------------------------------

def test_hdbscan_min_samples_default_is_one():
    assert ClusterConfig.__dataclass_fields__["hdbscan_min_samples"].default == 1
    assert empty_clust().hdbscan_min_samples == 1


def test_hdbscan_min_samples_passed_through(monkeypatch):
    import dbclust.clusterize as cz

    seen = {}
    real = cz.hdbscan.HDBSCAN

    def spy(**kw):
        seen["min_samples"] = kw["min_samples"]
        return real(**kw)

    monkeypatch.setattr(cz.hdbscan, "HDBSCAN", spy)
    phases = [phase("P", k, station=f"S{k}") for k in range(6)]
    m = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    Clusterize.get_clusters(phases, m, MAX_SEARCH_DIST, 3, hdbscan_min_samples=2)
    assert seen["min_samples"] == 2
    Clusterize.get_clusters(phases, m, MAX_SEARCH_DIST, 3)
    assert seen["min_samples"] == 1


# --- lot B, 7. feed_picks_probabilities --------------------------------------

from obspy.core.event import Catalog, Event, Pick, WaveformStreamID  # noqa: E402

from dbclust.clusterize import feed_picks_probabilities  # noqa: E402


def _qpick(net, sta, hint, dt):
    return Pick(
        time=T0 + dt, phase_hint=hint,
        waveform_id=WaveformStreamID(network_code=net, station_code=sta),
    )


def _proba_phase(net, sta, ph, dt, proba):
    p = phase(ph, dt, station=sta)
    p.network, p.proba = net, proba
    return p


def _probas(pick):
    return [c.text for c in pick.comments if "probability" in c.text]


def test_probability_same_station_code_two_networks():
    # GU.GENL and IV.GENL picked at the same time: each gets its own value only.
    gu, iv = _qpick("GU", "GENL", "P", 10), _qpick("IV", "GENL", "P", 10)
    cat = Catalog([Event(picks=[gu, iv])])
    feed_picks_probabilities(cat, [[
        _proba_phase("GU", "GENL", "P", 10, 0.11),
        _proba_phase("IV", "GENL", "P", 10, 0.22),
    ]])
    assert _probas(gu) == ['{"probability": {"name": "undefined", "value": 0.11}}']
    assert _probas(iv) == ['{"probability": {"name": "undefined", "value": 0.22}}']


def test_probability_p_and_s_same_time_not_crossed():
    pp, ps = _qpick("FR", "S0", "P", 10), _qpick("FR", "S0", "S", 10)
    cat = Catalog([Event(picks=[pp, ps])])
    feed_picks_probabilities(cat, [[
        _proba_phase("FR", "S0", "P", 10, 0.3),
        _proba_phase("FR", "S0", "S", 10, 0.6),
    ]])
    assert len(_probas(pp)) == 1 and "0.30" in _probas(pp)[0]
    assert len(_probas(ps)) == 1 and "0.60" in _probas(ps)[0]


def test_probability_survives_relabel():
    pick = _qpick("FR", "S0", "Pg", 10)  # relabelled after clustering
    feed_picks_probabilities(Catalog([Event(picks=[pick])]),
                             [[_proba_phase("FR", "S0", "P", 10, 0.42)]])
    assert len(_probas(pick)) == 1 and "0.42" in _probas(pick)[0]


# --- lot B, 8. min_station_count counts net.sta ------------------------------

def test_min_station_count_is_network_aware(monkeypatch):
    clust = empty_clust(min_station_count=2)
    clust.clusters = [[
        _proba_phase("GU", "GENL", "P", 10, 0.9),
        _proba_phase("IV", "GENL", "P", 10, 0.9),
    ]]
    clust.clusters_stability = np.array([0.5])
    seen = []
    real = clust._check_pre_nll_filter

    def spy(label, failed, *a, **kw):
        seen.append((label, failed))
        return real(label, failed, *a, **kw)

    monkeypatch.setattr(clust, "_check_pre_nll_filter", spy)
    try:
        clust.generate_nllobs(OBS_PATH=None)
    except Exception:
        pass  # only the min_station_count decision matters here
    msc = [s for s in seen if s[0].startswith("min_station_count")]
    assert msc and msc[0] == ("min_station_count (2/2)", False)
