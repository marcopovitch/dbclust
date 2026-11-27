"""Tests for the Leiden post-processing review (BUG_REPORT_leiden_review_2026-11-27)."""

import logging

import numpy as np
from obspy import UTCDateTime

import dbclust.leiden as leiden_mod
from dbclust.clusterize import Clusterize
from dbclust.leiden import _merge_split_ps_pairs
from dbclust.phase import Phase

T0 = UTCDateTime(2020, 1, 1)
VMEAN, MAX_SEARCH_DIST = 5.0, 70


def phase(ph, dt, station="S0", lat=48.0, lon=7.0):
    return Phase(
        network="FR", station=station, location="", channel="HHZ", phase=ph,
        time=T0 + dt, time_uncertainty=0.1, proba=0.9, info_sta=None,
        event_id=None,
        coord={"latitude": lat, "longitude": lon, "elevation": 0.0},
    )


def _fake_leiden(clusters, stabilities, noise):
    def fake(*args, **kwargs):
        return [list(c) for c in clusters], list(stabilities), list(noise)
    return fake


def test_leiden_branch_absorbs_noise_s_with_p_in_cluster(monkeypatch):
    p0, p1, p2 = (phase("P", k, station=f"S{k}") for k in range(3))
    s0 = phase("S", 4.0, station="S0")
    phases = [p0, p1, p2, s0]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    monkeypatch.setattr(
        leiden_mod, "leiden_cluster", _fake_leiden([[p0, p1, p2]], [0.5], [s0])
    )
    clusters, stab, noise = Clusterize.get_clusters(
        phases, tt, MAX_SEARCH_DIST, 3, clustering_method="leiden",
    )
    assert len(clusters) == 1 and s0 in clusters[0]
    assert noise == [] and stab == [0.5]


def test_leiden_branch_keeps_s_before_p_in_noise(monkeypatch):
    p0, p1, p2 = (phase("P", 5 + k, station=f"S{k}") for k in range(3))
    s0 = phase("S", 1.0, station="S0")  # S earlier than P: not causal
    phases = [p0, p1, p2, s0]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    monkeypatch.setattr(
        leiden_mod, "leiden_cluster", _fake_leiden([[p0, p1, p2]], [0.5], [s0])
    )
    clusters, _, noise = Clusterize.get_clusters(
        phases, tt, MAX_SEARCH_DIST, 3, clustering_method="leiden",
    )
    assert s0 not in clusters[0] and noise == [s0]


def test_fallback_sends_picks_absent_from_phases_to_noise(monkeypatch):
    in_phases = [phase("P", 600 * k, station=f"S{k}") for k in range(3)]
    foreign = phase("P", 9000, station="X9")
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(in_phases, VMEAN)
    monkeypatch.setattr(
        leiden_mod, "leiden_cluster", _fake_leiden([], [], in_phases + [foreign])
    )
    clusters, _, noise = Clusterize.get_clusters(
        in_phases, tt, MAX_SEARCH_DIST, 3, clustering_method="leiden",
        leiden_hdbscan_fallback=True,
    )
    returned = [p for c in clusters for p in c] + noise
    assert foreign in noise
    assert sorted(map(id, returned)) == sorted(map(id, in_phases + [foreign]))


def test_merge_split_ps_pairs_logs_sizes(caplog):
    # communities: 0 = nodes 0..4 (5 picks), 1 = nodes 5..6 (2 picks)
    raw = np.array([0, 0, 0, 0, 0, 1, 1])
    rows, cols = np.array([0, 2]), np.array([5, 3])
    ps_same = np.array([True, False])
    with caplog.at_level(logging.DEBUG, logger=leiden_mod.logger.name):
        merged = _merge_split_ps_pairs(raw, rows, cols, ps_same)
    assert len(set(merged.tolist())) == 1
    assert "communities of 5 and 2 picks" in caplog.text
    assert "largest smaller side: 2 picks" in caplog.text
