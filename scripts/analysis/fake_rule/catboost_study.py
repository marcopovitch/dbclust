"""CatBoost P(real) model on the PhaseNet-view features, against the HistGradientBoosting model of clean_study.py.

Target. An event is catalogued by an agency with probability p * r, where p is the agency rate of real events at its
MLv and day/night (feature_study.load) and r = P(real). CatBoost is trained on the 0/1 agency flag with a Poisson loss
and a baseline log(p), so the model output exp(f) is r directly. The HistGradientBoosting reference regresses
z = agency / p with a Poisson loss, which is the same model up to the weighting.

Features: the PhaseNet-view groups of clean_study.py, without noise_score_a (trained on the current fake label).
Optionally, monotone constraints where the profiles are monotone (--monotone).

Same events (agency-built ones left out), same 5 folds by month, same frontier.
Outputs (in --out): frontier_catboost.png, importance_catboost.csv (CatBoost prediction-values change),
catboost_scores.pkl (event_id, out-of-fold P(real) of each model).

Usage: python catboost_study.py events_scores.pkl phasenet_picks.pkl clean_phasenet.pkl --out figures/ [--monotone]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import clean_study as cs
import feature_study as fs

FEATURES = [f for g in cs.CLEAN.values() for f in g[0] if f != "noise_score_a"]
# +1: P(real) rises with the feature, -1: falls (from profiles_clean.png); others free
MONOTONE = {"silence_a": -1, "frac_NO_a": -1, "nearest3_NO_a": -1, "p_NO_median_a": -1,
            "auto_prob_P": 1, "auto_prob_S": 1}


def oof_catboost(d: pd.DataFrame, feats: list[str], monotone: bool, seed: int = 0):
    pred = np.zeros(len(d))
    imp = pd.Series(0.0, index=feats)
    base = np.log(d.p.to_numpy())
    y = d.agency.astype(float).to_numpy()
    params = dict(loss_function="Poisson", iterations=1500, learning_rate=0.06, depth=6, l2_leaf_reg=5,
                  random_seed=seed, thread_count=-1, verbose=0)
    if monotone:
        params["monotone_constraints"] = [MONOTONE.get(f, 0) for f in feats]
    for k in range(5):
        tr, te = (d.fold != k).to_numpy(), (d.fold == k).to_numpy()
        x = d[feats]
        m = CatBoostRegressor(**params)
        m.fit(Pool(x[tr], y[tr], baseline=base[tr]))
        # raw formula value without the baseline = log r
        pred[te] = np.exp(m.predict(Pool(x[te]), prediction_type="RawFormulaVal"))
        imp += pd.Series(m.get_feature_importance(), index=feats) / 5
        print(f"fold {k}: done", flush=True)
    return pred, imp


def poisson_dev(d: pd.DataFrame, r: np.ndarray) -> float:
    mu = np.clip(d.p.to_numpy() * r, 1e-9, None)
    y = d.agency.astype(float).to_numpy()
    return 2 * np.mean(np.where(y > 0, y * np.log(np.clip(y, 1e-9, None) / mu), 0) - (y - mu))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("auto")
    ap.add_argument("clean")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--monotone", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    d = fs.load(a.scores, a.auto).merge(pd.read_pickle(a.clean), on="event_id", how="left")
    d = d[fs.phasenet_built(d)].reset_index(drop=True)
    d = d.merge(pd.read_pickle(out.parent / "noise_score_a.pkl"), on="event_id", how="left")  # for the T1 point
    print(f"{len(d):,} events, {len(FEATURES)} features")

    preds = {}
    preds["HistGradientBoosting (reference)"], _ = fs.oof(d, FEATURES)
    preds["CatBoost"], imp = oof_catboost(d, FEATURES, monotone=False)
    if a.monotone:
        preds["CatBoost, monotone"], _ = oof_catboost(d, FEATURES, monotone=True)

    ns = np.array([100_000, 150_000, 200_000, 240_000, 280_000, 320_000])
    print("\nReal events among the tagged, % (agency-calibrated)")
    print(pd.DataFrame({k: fs.frontier(d, v, ns) for k, v in preds.items()}, index=ns).round(3).to_string())
    print("\nPoisson deviance of the agency flag (lower is better)")
    for k, v in preds.items():
        print(f"  {k}: {poisson_dev(d, v):.5f}")
    print("\nCatBoost importance (%)")
    print(imp.sort_values(ascending=False).round(2).head(20).to_string())
    imp.sort_values(ascending=False).to_csv(out / "importance_catboost.csv", header=["importance"])

    sc = d[["event_id"]].copy()
    for k, v in preds.items():
        sc[k] = v
    sc.to_pickle(out.parent / "catboost_scores.pkl")

    xs = np.arange(20_000, 360_001, 2_000)
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    colours = ["#59636e", "#2a6fdb", "#1f9e74"]
    for (k, v), c in zip(preds.items(), colours):
        ax.plot(xs / 1000, fs.frontier(d, v, xs), color=c, lw=2, label=k)
    for name, (mask, marker) in cs.rules(d).items():
        if name.startswith("T1, PhaseNet"):
            n, pr = fs.rule_point(d, mask)
            ax.plot(n / 1000, pr, marker, color=fs.INK, ms=7)
            ax.annotate(f"{name}\n{n:,} | {pr:.2f} %", (n / 1000, pr), textcoords="offset points",
                        xytext=(10, -22), fontsize=8.5, color=fs.INK)
    ax.set_xlabel("Events tagged fake, most fake-like first (thousands)")
    ax.set_ylabel("Real events among them, % (agency-calibrated)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fs.style(ax, "CatBoost vs HistGradientBoosting, PhaseNet-view features",
             f"Out-of-fold, 5 folds by month; {len(d):,} events. Lower is better.")
    fig.tight_layout()
    fig.savefig(out / "frontier_catboost.png")
    print(out / "frontier_catboost.png")


if __name__ == "__main__":
    main()
