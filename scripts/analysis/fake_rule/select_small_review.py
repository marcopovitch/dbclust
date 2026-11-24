"""Select small events (MLv < 0.5, 4 to 6 PhaseNet stations) around the P(real) threshold for a blind review.

The first review (select_review.py) found 4 real events out of 27 just above the threshold where the score said
1.9 %, half of them tiny events seen by 4-5 stations: the agencies catalogue few of these, so the agency-calibrated
score underestimates them. This review measures how many real small events each score band holds.

Population: PhaseNet-built events (feature_study.phasenet_built) with MLv_a < --max-mlv (MLv when MLv_a is missing)
and --min-sta <= auto_n_sta <= --max-sta, not already in an earlier review (--exclude, CSVs with event_id).
Strata (thr = the threshold tagging --n-tagged events over all PhaseNet-built events), --n per stratum, spread over
the three periods: s1 P <= thr/3, s2 thr/3 < P <= thr (tagged), s3 thr < P <= 3 thr, s4 3 thr < P <= 10 thr (kept).
Each row also carries the current rule's flag and the SHAP reasons of the saved model (fake_model.cbm).
The population size of each stratum is printed, to scale the review counts up.

Usage: python select_small_review.py events_scores.pkl phasenet_picks.pkl clean_phasenet.pkl catboost_scores.pkl
       fake_model.cbm --out small_review_selection.csv [--exclude review_selection.csv]
"""
import argparse

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import catboost_study as cb
import feature_study as fs
from select_review import PERIODS, top


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("auto")
    ap.add_argument("clean")
    ap.add_argument("model_scores")
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--n-tagged", type=int, default=240_000)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--max-mlv", type=float, default=0.5)
    ap.add_argument("--min-sta", type=int, default=4)
    ap.add_argument("--max-sta", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    d = fs.load(a.scores, a.auto).merge(pd.read_pickle(a.clean), on="event_id", how="left")
    d = d[fs.phasenet_built(d)].reset_index(drop=True)
    d = d.merge(pd.read_pickle(a.model_scores)[["event_id", "CatBoost"]], on="event_id").rename(
        columns={"CatBoost": "P_real"})
    t = np.sort(d.P_real.to_numpy())[a.n_tagged - 1]
    d["year"] = pd.to_datetime(d.time, format="mixed").dt.year
    d["period"] = pd.cut(d.year, [2009, 2014, 2019, 2023], labels=list(PERIODS))
    mlv = d.MLv_a.fillna(d.MLv)
    small = (mlv < a.max_mlv) & d.auto_n_sta.between(a.min_sta, a.max_sta)
    for f in a.exclude:
        small &= ~d.event_id.isin(pd.read_csv(f).event_id)
    print(f"threshold P(real) <= {t:.5f}; small events: {small.sum():,} of {len(d):,}")
    strata = {"s1_tagged_low": d.P_real <= t / 3, "s2_tagged_near": (d.P_real > t / 3) & (d.P_real <= t),
              "s3_kept_near": (d.P_real > t) & (d.P_real <= 3 * t), "s4_kept_far": (d.P_real > 3 * t) & (d.P_real <= 10 * t)}
    rng = np.random.default_rng(a.seed)
    picks = []
    for name, mask in strata.items():
        m = small & mask
        print(f"{name}: {m.sum():,} small events (current rule tags {100 * d.fake[m].mean():.0f} %, "
              f"agency {100 * d.agency[m].mean():.1f} %)")
        per = a.n // len(PERIODS)
        for i, p in enumerate(PERIODS):
            pool = d.index[m & (d.period == p)]
            k = per + (1 if i < a.n - per * len(PERIODS) else 0)
            picks += [(j, name) for j in rng.choice(pool, size=min(k, len(pool)), replace=False)]
    s = d.loc[[j for j, _ in picks]].copy()
    s["stratum"] = [n for _, n in picks]
    s["current_rule"] = np.where(s.fake, "fake", "kept")
    m = CatBoostRegressor()
    m.load_model(a.model)
    shap = pd.DataFrame(m.get_feature_importance(Pool(s[cb.FEATURES]), type="ShapValues")[:, :-1], index=s.index,
                        columns=cb.FEATURES)
    s["top_fake"] = [top(shap.loc[i], s.loc[i, cb.FEATURES], -1) for i in s.index]
    s["top_real"] = [top(shap.loc[i], s.loc[i, cb.FEATURES], 1) for i in s.index]
    s["MLv"] = mlv[s.index]
    cols = ["event_id", "stratum", "period", "P_real", "time", "latitude", "longitude", "MLv", "auto_n_sta", "agency",
            "current_rule", "top_fake", "top_real"]
    s = s[cols].rename(columns={"auto_n_sta": "n_sta"}).sample(frac=1, random_state=a.seed)
    s.to_csv(a.out, index=False)
    print(s.groupby(["stratum", "period"], observed=True).size().unstack().to_string())
    print(a.out)


if __name__ == "__main__":
    main()
