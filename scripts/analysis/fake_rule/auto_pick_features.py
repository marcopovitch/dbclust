"""Location-quality features of each preferred origin, recomputed from its AUTOMATIC picks only.

The stored origin features (median_prob_p/s, station_score, quality_factor, cpq, gap, P/S counts) mix the
automatic picks with the manual agency picks merged into the event, whose probability counts as 1.0: they reveal
whether an agency catalogued the event, which is the ground truth of the fake-rule study. These features keep only
picks with evaluation_mode = 'automatic'; "used" means time_weight > 0 in the preferred origin.
With --confirmed (manual pick ids confirmed by a raw PhaseNet pick, silence_score match-manual-picks), those manual
picks count too, as the pick PhaseNet made at that station (dbclust put the manual pick in its place): they enter
the counts, geometry and residuals, never the probabilities (a manual pick has probability 1.0).

rms/erh/erz/quality_factor come from a location made with every pick and cannot be cleaned without relocating.

Output columns (one row per event with a preferred origin):
    auto_n_P, auto_n_S, auto_n_sta            used automatic P / S arrivals, distinct stations
    auto_frac_used                            used / all automatic arrivals
    auto_prob_P, auto_prob_S                  median pick probability of the used automatic P / S
    auto_res_rms                              rms time residual of the used automatic arrivals (s)
    auto_gap, auto_cpq                        azimuthal gap (deg) and CPQ (Gallacher et al. 2025) of their azimuths
    auto_dmin_km                              nearest used automatic arrival (km)
    n_manual                                  manual arrivals (leak marker, never a rule feature)
    acc_n_sta, acc_score, acc_n_PS, phasenet_ok   dbclust acceptance filters on the PhaseNet-view picks (all
                                              associated arrivals): False = the event exists through the agency

Usage: python auto_pick_features.py <db> <out.pkl> [--confirmed confirmed.csv]
"""
import argparse
import sqlite3

import numpy as np
import pandas as pd

SQL = """
SELECT o.event_id, p.id AS pick_id, p.evaluation_mode = 'manual' AS manual, p.phase_hint, p.probability, p.station_name,
       a.time_weight, a.time_residual, a.azimuth, a.distance
FROM origins o
JOIN arrivals a ON a.origin_id = o.id
JOIN picks p ON p.id = a.pick_id
WHERE o.preferred = 1
"""


def azimuth_coverage(ev: np.ndarray, az: np.ndarray) -> pd.DataFrame:
    """Gap and CPQ per event (rows already grouped by event, any order inside)."""
    order = np.lexsort((az, ev))
    ev, az = ev[order], az[order]
    start = np.r_[True, ev[1:] != ev[:-1]]
    first = np.flatnonzero(start)
    group = np.cumsum(start) - 1
    last = np.r_[first[1:], len(ev)] - 1
    nxt = np.arange(len(ev)) + 1
    nxt[last] = first                                  # wrap around within the event
    gap_step = (az[nxt] - az) % 360.0
    gap_step[first[last == first]] = 360.0             # a single azimuth: full gap
    x, y = np.sin(np.radians(az)), np.cos(np.radians(az))
    cross = x * y[nxt] - y * x[nxt]
    n = np.bincount(group)
    out = pd.DataFrame({
        "event_id": ev[first],
        "auto_gap": np.maximum.reduceat(gap_step, first),
        "auto_cpq": np.abs(np.bincount(group, weights=cross)) / (2 * np.pi),
    })
    out.loc[n < 3, "auto_cpq"] = np.nan
    return out


def build(db: str, confirmed: set | None = None) -> pd.DataFrame:
    con = sqlite3.connect(db)
    a = pd.read_sql(SQL, con)
    con.close()
    manual = a.groupby("event_id").manual.sum().rename("n_manual")
    a["seen"] = (a.manual == 0) | a.pick_id.isin(confirmed or set())
    auto = a[a.seen]
    frac = auto.groupby("event_id").time_weight.apply(lambda w: (w > 0).mean()).rename("auto_frac_used")
    u = auto[auto.time_weight > 0].copy()
    u["P"] = u.phase_hint.str.upper().str.startswith("P")
    u["S"] = u.phase_hint.str.upper().str.startswith("S")
    g = u.groupby("event_id")
    f = pd.DataFrame({
        "auto_n_P": g.P.sum(),
        "auto_n_S": g.S.sum(),
        "auto_n_sta": g.station_name.nunique(),
        "auto_prob_P": u[u.P & (u.manual == 0)].groupby("event_id").probability.median(),
        "auto_prob_S": u[u.S & (u.manual == 0)].groupby("event_id").probability.median(),
        "auto_res_rms": np.sqrt((u.time_residual ** 2).groupby(u.event_id).mean()),
        "auto_dmin_km": g.distance.min() * 111.19,
    })
    cov = azimuth_coverage(u.event_id.to_numpy(), u.azimuth.to_numpy(dtype=float) % 360.0).set_index("event_id")
    # dbclust acceptance filters (min_station_count 4, min_station_score 5) on every associated PhaseNet-view arrival, whatever its weight: would PhaseNet
    # alone have produced this event? The manual picks enter dbclust's clustering, so an agency event can pass
    # these filters only thanks to them.
    st = auto.assign(P=auto.phase_hint.str.upper().str.startswith("P"),
                     S=auto.phase_hint.str.upper().str.startswith("S")).groupby(["event_id", "station_name"])[["P", "S"]].any()
    st["score"] = np.where(st.P & st.S, 2.0, np.where(st.P, 1.0, 0.5))
    acc = st.groupby("event_id").agg(acc_n_sta=("score", "size"), acc_score=("score", "sum"),
                                     acc_n_PS=("score", lambda x: (x == 2.0).sum()))
    f = f.join(cov).join(frac, how="outer").join(manual, how="outer").join(acc, how="outer")
    for c in ("auto_n_P", "auto_n_S", "auto_n_sta", "n_manual", "acc_n_sta", "acc_n_PS"):
        f[c] = f[c].fillna(0).astype(int)
    f.loc[f.auto_n_sta == 0, "auto_gap"] = 360.0
    f["acc_score"] = f.acc_score.fillna(0.0)
    # min_station_with_P_and_S is left out: with every stored pick only 60 % of the events pass it, so it was not
    # applied to this database; >= 4 stations and score >= 5 are met by 98 % of them.
    f["phasenet_ok"] = (f.acc_n_sta >= 4) & (f.acc_score >= 5)
    return f.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("out")
    ap.add_argument("--confirmed", help="CSV of manual pick ids confirmed by PhaseNet (column pick_id)")
    a = ap.parse_args()
    f = build(a.db, set(pd.read_csv(a.confirmed).pick_id) if a.confirmed else None)
    f.to_pickle(a.out)
    print(len(f), "events;", (f.n_manual > 0).sum(), "with manual picks")
    print(f.describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
