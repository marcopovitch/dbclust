"""Select events around the P(real) threshold for a blind manual review, with the reasons of each score.

Score: the out-of-fold CatBoost P(real) of catboost_study.py (catboost_scores.pkl). A final CatBoost model is fitted
on every event (same features, Poisson loss, baseline log p) and saved (fake_model.cbm); its SHAP values give, per
event, the parameters that pushed the score toward fake or toward real.

Strata, each split evenly over the periods 2010-2014 / 2015-2019 / 2020-2023 (seeded):
- near_tagged: threshold/3 < P(real) <= threshold (the model would tag it, but not by much);
- near_kept:   threshold < P(real) <= threshold*3 (kept, but not by much);
- clear_fake:  P(real) <= threshold/10 (control);
- clear_real:  P(real) > 0.5 (control).
Columns: event_id, stratum, period, P_real, time, latitude, longitude, MLv, n_sta, agency, top_fake, top_real
(the three largest SHAP pushes each way, "feature=value").

Usage: python select_review.py events_scores.pkl phasenet_picks.pkl clean_phasenet.pkl catboost_scores.pkl
       --out review_selection.csv --model fake_model.cbm [--n 30 30 20 20] [--n-tagged 240000]
"""
import argparse

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import catboost_study as cb
import feature_study as fs

PERIODS = {"2010-2014": (2010, 2014), "2015-2019": (2015, 2019), "2020-2023": (2020, 2023)}


def top(row: pd.Series, x: pd.Series, sign: int, k: int = 3) -> str:
    s = (row * sign).sort_values(ascending=False)
    s = s[s > 0].head(k)
    return "; ".join(f"{f}={x[f]:.3g}" if pd.notna(x[f]) else f"{f}=NA" for f in s.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("auto")
    ap.add_argument("clean")
    ap.add_argument("model_scores")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-tagged", type=int, default=240_000, help="the threshold tags this many events")
    ap.add_argument("--n", type=int, nargs=4, default=[30, 30, 20, 20])
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    d = fs.load(a.scores, a.auto).merge(pd.read_pickle(a.clean), on="event_id", how="left")
    d = d[fs.phasenet_built(d)].reset_index(drop=True)
    d = d.merge(pd.read_pickle(a.model_scores)[["event_id", "CatBoost"]], on="event_id").rename(
        columns={"CatBoost": "P_real"})
    d["year"] = pd.to_datetime(d.time, format="mixed").dt.year
    d["period"] = pd.cut(d.year, [2009, 2014, 2019, 2023], labels=list(PERIODS))

    t = np.sort(d.P_real.to_numpy())[a.n_tagged - 1]
    print(f"threshold P(real) <= {t:.5f} tags {a.n_tagged:,} events")
    strata = {
        "near_tagged": (d.P_real > t / 3) & (d.P_real <= t),
        "near_kept": (d.P_real > t) & (d.P_real <= t * 3),
        "clear_fake": d.P_real <= t / 10,
        "clear_real": d.P_real > 0.5,
    }
    rng = np.random.default_rng(a.seed)
    picks = []
    for (name, mask), n in zip(strata.items(), a.n):
        print(f"{name}: {mask.sum():,} events")
        per = n // len(PERIODS)
        for i, p in enumerate(PERIODS):
            pool = d.index[mask & (d.period == p)]
            k = per + (1 if i < n - per * len(PERIODS) else 0)
            sel = rng.choice(pool, size=min(k, len(pool)), replace=False)
            picks += [(j, name) for j in sel]
    idx = [j for j, _ in picks]
    s = d.loc[idx].copy()
    s["stratum"] = [n for _, n in picks]

    params = dict(loss_function="Poisson", iterations=1500, learning_rate=0.06, depth=6, l2_leaf_reg=5,
                  random_seed=0, thread_count=-1, verbose=0)
    m = CatBoostRegressor(**params)
    m.fit(Pool(d[cb.FEATURES], d.agency.astype(float), baseline=np.log(d.p.to_numpy())))
    m.save_model(a.model)
    shap = m.get_feature_importance(Pool(s[cb.FEATURES]), type="ShapValues")[:, :-1]
    shap = pd.DataFrame(shap, index=s.index, columns=cb.FEATURES)
    s["top_fake"] = [top(shap.loc[i], s.loc[i, cb.FEATURES], -1) for i in s.index]
    s["top_real"] = [top(shap.loc[i], s.loc[i, cb.FEATURES], 1) for i in s.index]
    cols = ["event_id", "stratum", "period", "P_real", "time", "latitude", "longitude", "MLv", "auto_n_sta",
            "agency", "top_fake", "top_real"]
    s = s[cols].rename(columns={"auto_n_sta": "n_sta"}).sample(frac=1, random_state=a.seed)
    s.to_csv(a.out, index=False)
    print(s.groupby(["stratum", "period"], observed=True).size().unstack().to_string())
    print(a.out, "|", a.model)


if __name__ == "__main__":
    main()
