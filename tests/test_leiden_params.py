"""Tests for the Leiden noise-diagnostics cheapening and parameter validation.

Covers the changes evaluated on branch fix/leiden-noncausal-ps against the
sihex2-v3 baseline (bench 2026-12-26, runs day__2014-07-09__leidenb1_* and
cit__leidenb1_*):
- B3: _log_noise_s_diagnostics precomputes the station -> P-pick map once
  (was an O(noise_S x N) per-pick np.where scan) and the call is skipped
  entirely when INFO logging is disabled. Catalogue-neutral: this file
  checks the gating does not change the clustering output.
- B4: leiden_cluster validates resolution > 0, min_cluster_size >= 1 and
  warns when ps_boost_factor <= 1/resolution.

The B1 fix (dropping non-causal same-station P-S edges in _build_edges) was
implemented and benched on this branch but NOT retained: on 2014-07-09 it
lost 2 E events and gained 2 D events (witnesses 37/37 both sides), and on
close_in_time_not_in_space it downgraded several B/C events to D/E for a
net +2 events and +15% CPU. See the bench notes before re-adding it.
"""

import logging

import numpy as np
import pytest
from obspy import UTCDateTime

from dbclust.clusterize import Clusterize
from dbclust.leiden import leiden_cluster
from dbclust.phase import Phase

T0 = UTCDateTime(2020, 1, 1)
VMEAN, MAX_SEARCH_DIST, SIGMA = 5.0, 70.0, 35.0


def phase(ph, dt, station="S0", lat=48.0, lon=7.0, proba=0.9):
    return Phase(
        network="FR", station=station, location="", channel="HHZ", phase=ph,
        time=T0 + dt, time_uncertainty=0.1, proba=proba, info_sta=None,
        event_id=None,
        coord={"latitude": lat, "longitude": lon, "elevation": 0.0},
    )


def test_leiden_cluster_causal_pair_clustered():
    # Causal same-station P-S pair: boosted edge, one community of 2.
    p = phase("P", 5.0, station="A")
    s = phase("S", 10.0, station="A")
    phases = [p, s]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    clusters, _, noise = leiden_cluster(
        phases, tt, MAX_SEARCH_DIST, 2, resolution=0.05,
        edge_weight_scale=SIGMA,
    )
    assert len(clusters) == 1
    assert sorted(map(id, clusters[0])) == sorted(map(id, phases))
    assert noise == []


def test_noise_diagnostics_gating_keeps_output_identical():
    # B3: skipping _log_noise_s_diagnostics when INFO is disabled must not
    # change clusters or noise. The pick set includes a noise S pick (station
    # B, no P within max_search_dist) so the diagnostics path is exercised.
    phases = [
        phase("P", 5.0, station="A", lat=48.0, lon=7.0),
        phase("S", 10.0, station="A", lat=48.0, lon=7.0),
        phase("S", 10.0, station="B", lat=49.5, lon=8.5),
    ]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    logger = logging.getLogger("dbclust.leiden")
    old_level = logger.level

    def run(level):
        logger.setLevel(level)
        try:
            return leiden_cluster(
                phases, tt, MAX_SEARCH_DIST, 2, resolution=0.05,
                edge_weight_scale=SIGMA,
            )
        finally:
            logger.setLevel(old_level)

    clusters_info, _, noise_info = run(logging.INFO)
    clusters_warn, _, noise_warn = run(logging.WARNING)
    assert [[id(p) for p in c] for c in clusters_info] == [
        [id(p) for p in c] for c in clusters_warn
    ]
    assert sorted(map(id, noise_info)) == sorted(map(id, noise_warn))


def test_leiden_cluster_validates_resolution():
    phases = [phase("P", 0.0)]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    with pytest.raises(ValueError, match="resolution"):
        leiden_cluster(phases, tt, MAX_SEARCH_DIST, 2, resolution=0.0)
    with pytest.raises(ValueError, match="resolution"):
        leiden_cluster(phases, tt, MAX_SEARCH_DIST, 2, resolution=-0.1)


def test_leiden_cluster_validates_min_cluster_size():
    phases = [phase("P", 0.0)]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    with pytest.raises(ValueError, match="min_cluster_size"):
        leiden_cluster(phases, tt, MAX_SEARCH_DIST, 0, resolution=0.05)


def test_leiden_cluster_warns_when_boost_not_much_greater_than_inv_resolution(caplog):
    phases = [phase("P", 0.0)]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, VMEAN)
    with caplog.at_level(logging.WARNING, logger="dbclust.leiden"):
        # 1/resolution = 20; boost 10 <= 20 -> warning
        leiden_cluster(phases, tt, MAX_SEARCH_DIST, 2, resolution=0.05,
                       ps_boost_factor=10.0)
    assert any("not >> 1/resolution" in r.message for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dbclust.leiden"):
        # boost 100 >> 20 -> no warning
        leiden_cluster(phases, tt, MAX_SEARCH_DIST, 2, resolution=0.05,
                       ps_boost_factor=100.0)
    assert not any("not >> 1/resolution" in r.message for r in caplog.records)
