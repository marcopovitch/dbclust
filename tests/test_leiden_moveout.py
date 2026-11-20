"""Tests for the Leiden moveout compatibility filter tolerance."""

import numpy as np
import pytest
from obspy import UTCDateTime

pytest.importorskip("leidenalg")
pytest.importorskip("igraph")

from dbclust.clusterize import Clusterize  # noqa: E402
from dbclust.leiden import _build_edges  # noqa: E402

T0 = 1.4e9
VP, VS = 6.0, 3.5


class _Phase:
    def __init__(self, sta, phase, t, lat, lon, proba=0.9):
        self.network, self.station, self.phase = "XX", sta, phase
        self.time, self.proba = UTCDateTime(t), proba
        self.coord = {"latitude": lat, "longitude": lon}

    def is_p(self):
        return self.phase.startswith("P")

    def is_s(self):
        return self.phase.startswith("S")


def _edges(picks, tol, max_search_dist=70.0):
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(picks, 5.0)
    lat = np.radians([p.coord["latitude"] for p in picks])
    lon = np.radians([p.coord["longitude"] for p in picks])
    a = (np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :])
         * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2)
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    rows, cols, *_ = _build_edges(
        tt, np.array([p.proba for p in picks]),
        np.array([f"XX.{p.station}" for p in picks]),
        np.array([p.is_p() for p in picks]), np.array([p.is_s() for p in picks]),
        np.array([float(p.time) for p in picks]),
        max_search_dist, 35.0, 0.03, dist_km=dist, vp=VP, vs=VS,
        moveout_dt_tol=tol,
    )
    return set(zip(rows.tolist(), cols.tolist()))


def test_same_station_duplicate_p_needs_tolerance():
    """Manual + automatic P at the same station (d = 0, dt = 0.3 s)."""
    picks = [_Phase("S0", "P", T0, 48, 7), _Phase("S0", "P", T0 + 0.3, 48, 7)]
    assert _edges(picks, 0.0) == set()
    assert _edges(picks, 0.5) == {(0, 1)}


@pytest.mark.parametrize("phase,v", [("P", VP), ("S", VS)])
def test_cross_station_bound_shifted_by_tolerance(phase, v):
    # Stations 55.6 km apart (0.5 deg of latitude): bound d / v.
    d = 0.5 * 111.195
    bound = d / v
    near = [_Phase("S0", phase, T0, 48.0, 7), _Phase("S1", phase, T0 + bound + 0.8, 48.5, 7)]
    assert _edges(near, 0.0) == set()
    assert _edges(near, 1.0) == {(0, 1)}
    far = [_Phase("S0", phase, T0, 48.0, 7), _Phase("S1", phase, T0 + bound + 1.5, 48.5, 7)]
    assert _edges(far, 1.0) == set()


def test_ps_pairs_never_filtered():
    picks = [_Phase("S0", "P", T0, 48, 7), _Phase("S1", "S", T0 + 40.0, 48.01, 7)]
    assert _edges(picks, 0.0) == {(0, 1)}


def _cluster_cfg(**kw):
    from dbclust.config import ClusterConfig

    base = dict(min_cluster_size=3, min_station_count=3,
                min_station_with_P_and_S=1, average_velocity=5.0,
                min_picks_common=3)
    base.update(kw)
    return ClusterConfig(**base)


def test_config_default_and_validation():
    assert _cluster_cfg().leiden_moveout_dt_tol == 0.0
    with pytest.raises(ValueError, match="leiden_moveout_dt_tol"):
        _cluster_cfg(leiden_moveout_dt_tol=-1.0)


@pytest.mark.parametrize("tol", [0.0, 1.5])
def test_get_clusters_forwards_tolerance(monkeypatch, tol):
    import dbclust.leiden as leiden_mod

    seen = {}

    def fake(*args, **kwargs):
        seen["tol"] = kwargs.get("moveout_dt_tol")
        return [], [], []

    monkeypatch.setattr(leiden_mod, "leiden_cluster", fake)
    picks = [_Phase(f"S{k}", "P", T0 + k, 48 + k / 10, 7) for k in range(4)]
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(picks, 5.0)
    Clusterize.get_clusters(picks, tt, 70.0, 3, clustering_method="leiden",
                            leiden_moveout_dt_tol=tol)
    assert seen == {"tol": tol}


def test_clusterize_stores_tolerance():
    c = Clusterize(phases=None, min_cluster_size=3, clustering_method="leiden",
                   leiden_moveout_dt_tol=2.0)
    assert c.leiden_moveout_dt_tol == 2.0
