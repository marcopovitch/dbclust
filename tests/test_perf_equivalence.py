"""The P1-P3 performance rewrites give the same results as the code they replace.

- deduplicate_picks_by_time: vectorized chaining vs a 1-D DBSCAN per
  station and phase family (sklearn), same pick kept per group.
- numpy_compute_tt_matrix_vectorized: in-place computation bit-identical to
  the plain broadcast formula; separate_impossible_ps_pairs per station
  identical to the N x N mask.
- _NearClusterTest: same decisions as min(compute_tt) over the cluster.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import DBSCAN

from dbclust.clusterize import TT_FAR, Clusterize, _NearClusterTest, compute_tt
from dbclust.preprocessing_picks import deduplicate_picks_by_time

T0 = pd.Timestamp("2014-07-09T10:00:00", tz="UTC")


class Ph:
    def __init__(self, sta, phase, t, lat, lon):
        self.network, self.station, self.phase = "FR", sta, phase
        self.time = t
        self.coord = {"latitude": lat, "longitude": lon}

    def is_p(self):
        return self.phase.upper().startswith("P")

    def is_s(self):
        return self.phase.upper().startswith("S")


def _phases(n, n_sta, seed):
    rng = np.random.default_rng(seed)
    lat = rng.uniform(42, 51, n_sta)
    lon = rng.uniform(-5, 9, n_sta)
    out = []
    for _ in range(n):
        k = int(rng.integers(n_sta))
        ph = str(rng.choice(["P", "Pg", "Pn", "S", "Sg"]))
        out.append(Ph(f"S{k}", ph, 1.4e9 + rng.uniform(0, 300), lat[k], lon[k]))
    return out


# --- P1 ---------------------------------------------------------------------

def _reference_dedup(df, eps_p, eps_s):
    """DBSCAN grouping, then highest unique score, else median-time pick of
    the manual picks (or of the group)."""
    kept = []
    for fam, eps in (("P", eps_p), ("S", eps_s)):
        sub = df[df["phase_type"].str.contains(fam)]
        for _, g in sub.groupby("station_id"):
            t = (g["phase_time"] - T0).dt.total_seconds().to_numpy()[:, None]
            labels = DBSCAN(eps=eps, min_samples=1).fit_predict(t)
            for lab in np.unique(labels):
                grp = g[labels == lab]
                top = grp[grp["phase_score"] == grp["phase_score"].max()]
                if len(top) == 1:
                    kept.append(top.index[0])
                    continue
                pool = grp[grp["phase_evaluation"] == "manual"]
                pool = pool if len(pool) else grp
                kept.append(pool["phase_time"].sort_values().index[len(pool) // 2])
    return set(kept)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dedup_matches_dbscan(seed):
    rng = np.random.default_rng(seed)
    n = 600
    df = pd.DataFrame({
        "station_id": [f"FR.S{k}" for k in rng.integers(0, 15, n)],
        "channel": "00.HHZ",
        "phase_type": rng.choice(["P", "Pg", "Pn", "S", "Sg"], n),
        # distinct times; ~ 1 pick per 0.5 s per station and family
        "phase_time": T0 + pd.to_timedelta(rng.permutation(n * 7)[:n] * 0.031, "s"),
        # coarse scores to create ties
        "phase_score": rng.choice([0.5, 0.7, 0.9], n),
        "phase_evaluation": rng.choice(["automatic", "manual"], n, p=[0.8, 0.2]),
        "phase_method": "X", "event_id": None, "agency": "X",
    })
    for eps in ((0.1, 0.2), (1.0, 1.5)):
        out = deduplicate_picks_by_time(df, *eps)
        assert len(out) == len(_reference_dedup(df, *eps))
        # one row per kept pick, same rows (compare on unique keys)
        key = ["station_id", "phase_type", "phase_time"]
        ref = df.loc[sorted(_reference_dedup(df, *eps))]
        assert out[key].sort_values(key).reset_index(drop=True).equals(
            ref[key].sort_values(key).reset_index(drop=True)
        )
        # output order: phase_time, then station_id
        assert out["phase_time"].is_monotonic_increasing


def test_dedup_chains_close_picks():
    df = pd.DataFrame({
        "station_id": ["FR.A"] * 4, "channel": "00.HHZ", "phase_type": "P",
        # 0, 0.08, 0.16 chained (each gap <= 0.1), 0.40 apart
        "phase_time": T0 + pd.to_timedelta([0.0, 0.08, 0.16, 0.40], "s"),
        "phase_score": [0.5, 0.9, 0.6, 0.4], "phase_evaluation": "automatic",
        "phase_method": "X", "event_id": None, "agency": "X",
    })
    out = deduplicate_picks_by_time(df, 0.1, 0.2)
    assert list(out["phase_score"]) == [0.9, 0.4]


@pytest.mark.parametrize("t0", ["07:49:06.7", "07:53:06.123", "07:54:00"])
def test_dedup_gap_equal_to_eps_is_merged(t0):
    # LDG picks are rounded to 0.1 s: a gap of exactly eps must be merged
    # whatever the window origin (the former DBSCAN decided by float noise).
    # first pick only sets the family's time origin
    times = [t0, "07:54:21.200", "07:54:21.300", "07:58:00.000"]
    df = pd.DataFrame({
        "station_id": ["RD.MFF"] * 4, "channel": ".BHZ", "phase_type": "Pg",
        "phase_time": [pd.Timestamp(f"2021-07-31 {t}", tz="UTC") for t in times],
        "phase_score": [0.1, 0.99, 0.95, 0.5], "phase_evaluation": "manual",
        "phase_method": "X", "event_id": None, "agency": "X",
    })
    out = deduplicate_picks_by_time(df, 0.1, 0.2)
    # 21.2 and 21.3 merged: only the 0.99 pick is kept
    assert 0.95 not in set(out["phase_score"])
    assert 0.99 in set(out["phase_score"])


def test_dedup_empty():
    df = pd.DataFrame(columns=["station_id", "phase_type", "phase_time", "phase_score"])
    assert deduplicate_picks_by_time(df, 0.1, 0.2).empty


# --- P3 ---------------------------------------------------------------------

def _reference_tt(phases, vmean):
    R = 6371.0
    lats = np.radians([p.coord["latitude"] for p in phases])
    lons = np.radians([p.coord["longitude"] for p in phases])
    times = np.array([float(p.time) for p in phases])
    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2) ** 2
    dd = 2 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))) / vmean
    dt = times[:, None] - times[None, :]
    return np.sqrt(dt**2 + dd**2)


def _reference_separation(tt, phases, vmean, vp, vs, msd):
    sp_max = msd * vmean * (1.0 / vs - 1.0 / vp)
    times = np.array([float(p.time) for p in phases])
    sta = np.array([p.station for p in phases])
    is_p = np.array([p.is_p() for p in phases])
    is_s = np.array([p.is_s() for p in phases])
    ps = (sta[:, None] == sta[None, :]) & is_p[:, None] & is_s[None, :]
    d = times[None, :] - times[:, None]
    bad = ps & ((d <= 0) | (d > sp_max))
    bad |= bad.T
    tt = tt.copy()
    tt[bad] = TT_FAR
    return tt


@pytest.mark.parametrize("coord_dtype", [float, np.float32])
def test_tt_matrix_bit_identical(coord_dtype):
    # phase.py stores station coordinates as np.float32
    phases = _phases(400, 25, 0)
    for p in phases:
        p.coord = {k: coord_dtype(v) for k, v in p.coord.items()}
    ref = _reference_tt(phases, 6.0)
    assert ref.dtype == np.float64
    tt = Clusterize.numpy_compute_tt_matrix_vectorized(phases, 6.0)
    assert tt.dtype == np.float64
    assert np.array_equal(tt, ref)
    sep = Clusterize.numpy_compute_tt_matrix_vectorized(
        phases, 6.0, vp=6.0, vs=3.5, max_search_dist=10
    )
    expected = _reference_separation(ref, phases, 6.0, 6.0, 3.5, 10)
    assert (expected >= TT_FAR).sum() > 0
    assert np.array_equal(sep, expected)


# --- P2 ---------------------------------------------------------------------

@pytest.mark.parametrize("msd", [5.0, 20.0, 70.0])
def test_near_cluster_test_matches_brute_force(msd):
    phases = _phases(300, 30, 1)
    cluster, cand = phases[:20], phases[20:]
    brute = list(cluster)
    near = _NearClusterTest(cluster, 6.0, msd)
    for p in cand:
        expected = min(compute_tt(p, c, 6.0) for c in brute) <= msd
        assert near.accepts(p) == expected
        if expected:
            brute.append(p)
            near.add(p)


def test_near_cluster_test_empty_cluster():
    assert not _NearClusterTest([], 6.0, 70.0).accepts(_phases(1, 1, 0)[0])
