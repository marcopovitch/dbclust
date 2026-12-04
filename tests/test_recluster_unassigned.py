#!/usr/bin/env python3
"""Re-clustering of PyOcto leftovers and parent-stability inheritance.

_recluster_unassigned: with a Leiden config, a small pool is re-clustered
with HDBSCAN; its TT matrix must then push impossible same-station P-S pairs
apart (TT_FAR), as for any HDBSCAN run. It used to follow the configured
method (Leiden: no separation).

_inherit_parent_stability_and_ops: picks are matched to their parent cluster
on the canonical identity (network, station, phase family, time).
"""
from types import SimpleNamespace

import numpy as np
from obspy import UTCDateTime

import dbclust.dbclust2pyocto as d2p
from dbclust.clusterize import TT_FAR, Clusterize

T0 = UTCDateTime("2014-07-09T10:00:00")


class FakePick(SimpleNamespace):
    def is_p(self):
        return self.phase[0].upper() == "P"

    def is_s(self):
        return self.phase[0].upper() == "S"

    def identity(self):
        return (self.network, self.station, self.phase[0].upper(), self.time.datetime)


def _pick(sta, phase, dt, net="XX", lat=46.0, lon=7.0):
    return FakePick(network=net, station=sta, phase=phase, time=T0 + dt,
                    coord={"latitude": lat, "longitude": lon, "elevation": 0.0})


def _leiden_clusterize():
    return Clusterize(phases=None, clustering_method="leiden", max_search_dist=70,
                      min_cluster_size=3)


def _capture_get_clusters(myclust):
    seen = {}

    def fake(phases, pseudo_tt, **kwargs):
        seen["tt"] = pseudo_tt
        seen.update(kwargs)
        return [], [], list(phases)

    myclust.get_clusters = fake
    return seen


def _pool(n_extra):
    # Station A: S 5 s BEFORE its P -> impossible same-station pair.
    pool = [_pick("A", "P", 10.0), _pick("A", "S", 5.0)]
    pool += [_pick(f"B{k}", "P", 12.0 + k, lat=46.1 + 0.01 * k) for k in range(n_extra)]
    return pool


def test_small_pool_under_leiden_uses_hdbscan_with_ps_separation():
    myclust = _leiden_clusterize()
    seen = _capture_get_clusters(myclust)

    d2p._recluster_unassigned(myclust, _pool(4))

    assert seen["clustering_method"] == "hdbscan"
    assert seen["tt"][0, 1] == TT_FAR and seen["tt"][1, 0] == TT_FAR
    # Re-clustering parameters stay what they implicitly were.
    assert seen["max_search_dist"] == 70
    assert seen["cluster_selection_method"] == "eom"
    assert seen["allow_single_cluster"] is True


def test_large_pool_under_leiden_keeps_leiden_without_ps_separation():
    myclust = _leiden_clusterize()
    seen = _capture_get_clusters(myclust)

    d2p._recluster_unassigned(myclust, _pool(d2p.RECLUSTER_HDBSCAN_MAX_PICKS))

    assert seen["clustering_method"] == "leiden"
    assert seen["tt"][0, 1] < TT_FAR  # Leiden relies on PS-boost instead


def test_hdbscan_config_keeps_its_recluster_epsilon():
    myclust = Clusterize(phases=None, clustering_method="hdbscan", max_search_dist=70,
                         min_cluster_size=3)
    seen = _capture_get_clusters(myclust)

    d2p._recluster_unassigned(myclust, _pool(4))

    assert seen["clustering_method"] == "hdbscan"
    assert seen["max_search_dist"] == d2p.RECLUSTER_HDBSCAN_EPSILON_S
    assert seen["tt"][0, 1] == TT_FAR


def _inherit(parents, stabilities, children):
    myclust = SimpleNamespace(clusters=parents, clusters_stability=np.array(stabilities))
    newclust = SimpleNamespace(clusters=children)
    d2p._inherit_parent_stability_and_ops(myclust, newclust)
    return newclust


def test_stability_inheritance_tells_networks_apart():
    iv = _pick("GENL", "P", 3.0, net="IV")
    gu = _pick("GENL", "P", 3.0, net="GU")  # same station code and time
    new = _inherit([[iv], [gu]], [0.1, 0.9], [[iv]])
    assert new.clusters_stability.tolist() == [0.1]


def test_stability_inheritance_follows_phase_family():
    parent = _pick("A", "P", 3.0)
    child = _pick("A", "Pg", 3.0)  # same arrival, relabelled within its family
    new = _inherit([[parent]], [0.7], [[child]])
    assert new.clusters_stability.tolist() == [0.7]
    assert new.clusters_pyocto_ops[0]["op"] == "passthrough"
