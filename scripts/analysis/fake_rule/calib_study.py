"""Agency rate p stratified by the number of PhaseNet stations, and bootstrap confidence intervals.

p was the agency rate of credible real events per MLv bin x working hours. It also depends strongly on the number of
stations (night, MLv 0.5-2: 46 % with <= 6 stations, 97 % with > 20), and the real events a rule tags have few
stations, so the old p underestimates the real events lost. Here p is computed per MLv bin x working hours x station
bin (auto_n_sta: <= 6, 7-10, 11-20, > 20), falling back to MLv bin x working hours when a cell has fewer than
--min-cell credible events.

Then:
- CatBoost out-of-fold is retrained with the new baseline log p (catboost_study.oof_catboost);
- real events among the tagged, old p vs new p, for the CatBoost ranking, T1 PhaseNet view and the current rule;
- 95 % intervals: bootstrap over whole months (events of a month are resampled together), --n-boot draws;
- per period at the global threshold tagging --n-tagged events (new p recomputed inside each period).

Outputs: catboost_scores_pnsta.pkl (event_id, CatBoost P(real) with the new p), printed tables.

Usage: python calib_study.py events_scores.pkl phasenet_picks.pkl clean_phasenet.pkl noise_score_a.pkl --out-dir DIR
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import catboost_study as cb
import clean_study as cs
import feature_study as fs
from fake_tree import P_FLOOR, agency_rate

STA_BINS = [-1, 6, 10, 20, 10_000]


def credible(d: pd.DataFrame) -> pd.Series:
    return ~d.fake & d.mag_quality.isin(["A", "B"]) & (d.pred_class != "NO")


def agency_rate_sta(d: pd.DataFrame, min_cell: int) -> np.ndarray:
    d = d.assign(sta_bin=pd.cut(d.auto_n_sta.fillna(0), STA_BINS))
    c = d[credible(d)]
    fine = c.groupby(["mlv_bin", "day", "sta_bin"], observed=True).agency.agg(["mean", "size"])
    coarse = c.groupby(["mlv_bin", "day"], observed=True).agency.mean()
    key_f = pd.MultiIndex.from_frame(d[["mlv_bin", "day", "sta_bin"]])
    p_f = fine["mean"].where(fine["size"] >= min_cell).reindex(key_f).to_numpy()
    p_c = coarse.reindex(pd.MultiIndex.from_frame(d[["mlv_bin", "day"]])).to_numpy()
    return np.maximum(np.where(np.isnan(p_f), p_c, p_f).astype(float), P_FLOOR)


def ratio(k: np.ndarray, e: np.ndarray) -> float:
    return 100 * k.sum() / e.sum()


def boot(d: pd.DataFrame, masks: dict, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """Percentile 95 % intervals of sum(agency)/sum(p) inside each mask, resampling whole months."""
    month = pd.to_datetime(d.time, format="mixed").dt.to_period("M").astype(str).to_numpy()
    months, inv = np.unique(month, return_inverse=True)
    ag = d.agency.to_numpy().astype(float)
    sums = {}
    for name, (mask, pcol) in masks.items():
        m = mask.to_numpy()
        sums[name] = (np.bincount(inv, weights=ag * m, minlength=len(months)),
                      np.bincount(inv, weights=d[pcol].to_numpy() * m, minlength=len(months)))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in masks}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(months), len(months)), minlength=len(months))
        for k, (a, e) in sums.items():
            draws[k].append(100 * (w * a).sum() / (w * e).sum())
    rows = []
    for k, (mask, pcol) in masks.items():
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        rows.append({"set": k, "tagged": int(mask.sum()), "agency": int(d.agency[mask].sum()),
                     "real_%": ratio(d.agency[mask].to_numpy(), d[pcol][mask].to_numpy()), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).set_index("set")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("auto")
    ap.add_argument("clean")
    ap.add_argument("noise_a")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-cell", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--n-tagged", type=int, default=240_000)
    a = ap.parse_args()
    out = Path(a.out_dir)
    d = fs.load(a.scores, a.auto).merge(pd.read_pickle(a.clean), on="event_id", how="left")
    d = d[fs.phasenet_built(d)].reset_index(drop=True)
    d = d.merge(pd.read_pickle(a.noise_a), on="event_id", how="left")
    d = d.merge(pd.read_pickle(out / "catboost_scores.pkl")[["event_id", "CatBoost"]], on="event_id", how="left")
    d = d.rename(columns={"CatBoost": "r_old"})
    d["p_old"] = np.maximum(agency_rate(d), P_FLOOR)
    d["p_new"] = agency_rate_sta(d, a.min_cell)
    print(f"{len(d):,} events; mean p old {d.p_old.mean():.3f}, new {d.p_new.mean():.3f}")
    c = d[credible(d)].assign(sta_bin=pd.cut(d.auto_n_sta.fillna(0), STA_BINS))
    print("\nnew p (%), working hours False/True, per MLv bin x station bin (credible counts in brackets)")
    t = c.groupby(["day", "mlv_bin", "sta_bin"], observed=True).agency.agg(["mean", "size"])
    t = (100 * t["mean"]).round(0).astype(int).astype(str) + " (" + t["size"].astype(str) + ")"
    print(t.unstack("sta_bin").to_string())

    d["p"] = d.p_new
    d["r_new"], imp = cb.oof_catboost(d, cb.FEATURES, monotone=False)
    d[["event_id", "r_new"]].rename(columns={"r_new": "CatBoost"}).to_pickle(out / "catboost_scores_pnsta.pkl")

    ns = np.array([100_000, 150_000, 200_000, 240_000, 280_000, 320_000])
    tab = pd.DataFrame({
        "old p, old model": fs.frontier(d.assign(p=d.p_old), d.r_old.to_numpy(), ns),
        "new p, old model": fs.frontier(d.assign(p=d.p_new), d.r_old.to_numpy(), ns),
        "new p, new model": fs.frontier(d.assign(p=d.p_new), d.r_new.to_numpy(), ns),
    }, index=ns)
    print("\nReal events among the tagged, %")
    print(tab.round(3).to_string())

    rules = cs.rules(d)
    thr_old = np.sort(d.r_old.to_numpy())[a.n_tagged - 1]
    thr_new = np.sort(d.r_new.to_numpy())[a.n_tagged - 1]
    masks = {
        "CatBoost old, old p": (d.r_old <= thr_old, "p_old"),
        "CatBoost old, new p": (d.r_old <= thr_old, "p_new"),
        "CatBoost new, new p": (d.r_new <= thr_new, "p_new"),
        "T1 PhaseNet view, old p": (rules["T1, PhaseNet view"][0].fillna(False), "p_old"),
        "T1 PhaseNet view, new p": (rules["T1, PhaseNet view"][0].fillna(False), "p_new"),
        "Current rule, old p": (rules["Current rule"][0].fillna(False), "p_old"),
        "Current rule, new p": (rules["Current rule"][0].fillna(False), "p_new"),
    }
    print(f"\nWith 95 % intervals (bootstrap over months, {a.n_boot} draws); CatBoost at {a.n_tagged:,} tagged")
    print(boot(d, masks, a.n_boot).round(3).to_string())

    d["year"] = pd.to_datetime(d.time, format="mixed").dt.year
    d["period"] = pd.cut(d.year, [2009, 2014, 2019, 2023], labels=["2010-2014", "2015-2019", "2020-2023"])
    rows = []
    for per, g in d.groupby("period", observed=True):
        g = g.copy()
        g["p_per"] = agency_rate_sta(g, a.min_cell)
        m = {"x": (g.r_new <= thr_new, "p_per")}
        b = boot(g, m, a.n_boot).iloc[0]
        rows.append({"period": per, "events": len(g), "tagged": int(b.tagged), "tagged_%": 100 * b.tagged / len(g),
                     "agency": int(b.agency), "real_%": b["real_%"], "ci_low": b.ci_low, "ci_high": b.ci_high})
    print("\nPer period, CatBoost new at the global threshold, p per period")
    print(pd.DataFrame(rows).set_index("period").round(3).to_string())
    print("\nCatBoost importance (new p)")
    print(imp.sort_values(ascending=False).round(2).head(12).to_string())


if __name__ == "__main__":
    main()
