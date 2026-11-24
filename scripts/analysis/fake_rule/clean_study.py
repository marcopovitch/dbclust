"""Fake-event rule study with leak-free features only (PhaseNet view: automatic picks + manual picks confirmed by PhaseNet), against the current features.

Inputs: events_scores.pkl (build_table.py), phasenet_picks.pkl (auto_pick_features.py --confirmed), clean.pkl (clean_features.py
with --silence). Ground truth, model and frontier as in feature_study.py.

Figures (in --out):
- leak_clean.png: leak AUC of each feature, as stored (agency stations included) vs PhaseNet-view;
- importance_clean.png: permutation importance of the PhaseNet-view model;
- frontier_clean.png: fakes tagged vs real events among them, current features vs PhaseNet-view, with the rules;
- profiles_clean.png: P(real) per decile of the main PhaseNet-view features.
A depth-3 regression tree on the PhaseNet-view features is printed with its leaf table: a readable candidate rule.

Usage: python clean_study.py events_scores.pkl auto_picks.pkl clean.pkl --out figures/
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

import feature_study as fs
from dbclust.magnitude_noise_score import out_of_fold_scores
from fake_tree import FEATURES, leaf_table

MAG_A = ["MLv_a", "MLv_std_a", "mag_n_used_a", "MLv_std_all_a", "snr_med_a", "snr_max_a", "frac_snr3_a",
         "slope_mlv_logd_a", "slope_loga_logd_a", "r_loga_logd_a", "period_med_a", "tmax_frac_med_a", "dmin_km_a",
         "dmax_km_a"]
NOISE_A = ["MLv_a", "MLv_std_a", "MLv_std_all_a", "mag_n_used_a", "snr_med_a", "snr_max_a", "frac_snr3_a",
           "slope_mlv_logd_a", "slope_loga_logd_a", "r_loga_logd_a", "period_med_a", "tmax_frac_med_a", "dmin_km_a",
           "dmax_km_a"]
CLEAN = {
    "SpectroCNN v20": (["frac_NO_a", "p_NO_median_a", "n_traces_a", "n_ok_a", "n_ok_NO_a", "nearest3_NO_a",
                        "cnn_dmin_km_a"], "#2a6fdb", None),
    "Silence": (["silence_a", "silence_n_active_a", "silence_n_missing_a", "silence_missing_weight_a",
                 "silence_radius_km_a"], "#e8853d", None),
    "Magnitude": (MAG_A + ["noise_score_a"], "#8a63d2", None),
    "PhaseNet picks": (fs.AUTO, "#1f9e74", None),
}
PAIRS = [  # (stored, PhaseNet-view) for the leak figure
    ("silence", "silence_a"), ("silence_n_missing", "silence_n_missing_a"), ("noise_score", "noise_score_a"),
    ("mag_n_used", "mag_n_used_a"), ("MLv_std_all", "MLv_std_all_a"), ("snr_max", "snr_max_a"),
    ("mag_dmin_km", "dmin_km_a"), ("r_loga_logd", "r_loga_logd_a"), ("n_traces", "n_traces_a"), ("n_ok", "n_ok_a"),
    ("frac_NO", "frac_NO_a"), ("p_NO_median", "p_NO_median_a"), ("nearest3_NO", "nearest3_NO_a"),
    ("cnn_dmin_km", "cnn_dmin_km_a"), ("P_count", "auto_n_P"), ("S_count", "auto_n_S"),
    ("used_station_count", "auto_n_sta"), ("median_prob_p", "auto_prob_P"), ("median_prob_s", "auto_prob_S"),
    ("cpq", "auto_cpq"), ("azimuthal_gap", "auto_gap"), ("loc_dmin_km", "auto_dmin_km"),
]
CURRENT = FEATURES["spectrocnn"] + FEATURES["silence"] + FEATURES["magnitude"]
SETS = {
    "Current features (agency stations included)": (CURRENT, "#2a6fdb", "-"),
    "PhaseNet-view features": ([f for g in CLEAN.values() for f in g[0]], "#1f9e74", "-"),
}


def rules(d: pd.DataFrame) -> dict:
    return {
        "Current rule": (d.fake, "s"),
        "T1": ((d.silence > 0.7) & (d.noise_score > 0.5) & (d.frac_NO >= 0.5), "o"),
        "T1, PhaseNet view": ((d.silence_a > 0.7) & (d.noise_score_a > 0.5) & (d.frac_NO_a >= 0.5), "D"),
    }


def fig_leak(leak: pd.Series, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    pairs = sorted(PAIRS, key=lambda p: leak[p[0]])
    for i, (a, b) in enumerate(pairs):
        ax.plot([leak[a], leak[b]], [i, i], "-", color=fs.GRID, lw=2, zorder=1)
        ax.plot(leak[a], i, "o", color="#9aa6b2", ms=7, zorder=2)
        ax.plot(leak[b], i, "o", color="#1f9e74", ms=7, zorder=3)
    ax.set_yticks(range(len(pairs)), [f"{a}  →  {b}" for a, b in pairs], fontsize=7.5)
    ax.axvline(fs.LEAK_MARK, ls="--", lw=0.8, color=fs.MUTED)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUC for 'catalogued by an agency' among credible real events (0.5 = no leak)")
    ax.grid(True, axis="x", color=fs.GRID, lw=0.6, zorder=0)
    ax.legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=7) for c in ("#9aa6b2", "#1f9e74")],
              ["As stored (agency stations included)", "PhaseNet view"], loc="lower right", fontsize=8,
              frameon=False)
    fs.style(ax, "Leak check: stored features vs their PhaseNet-view version",
             "Credible real events, AUC within MLv bin x day/night. MLv itself: 0.53 (reference of a non-leaky value).")
    fig.tight_layout()
    fig.savefig(out / "leak_clean.png")
    plt.close(fig)


def fig_importance(imp: pd.Series, out: Path) -> None:
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 9), dpi=150)
    for i, (f, v) in enumerate(imp.items()):
        colour = next(c for fs_, c, _ in CLEAN.values() if f in fs_)
        ax.barh(i, v, color=colour, height=0.75, zorder=2)
    ax.set_yticks(range(len(imp)), imp.index, fontsize=7.5)
    ax.set_xlabel("Permutation importance (% of explained deviance lost)")
    ax.grid(True, axis="x", color=fs.GRID, lw=0.6, zorder=0)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in CLEAN.values()], CLEAN.keys(),
              loc="lower right", fontsize=8, frameon=False)
    fs.style(ax, "Parameter importance, PhaseNet-view features", "Gradient boosting on agency detections, "
             "out-of-fold; correlated parameters share their importance.")
    fig.tight_layout()
    fig.savefig(out / "importance_clean.png")
    plt.close(fig)


def fig_frontier(d: pd.DataFrame, preds: dict, out: Path) -> None:
    ns = np.arange(20_000, 360_001, 2_000)
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    for name, (_, colour, ls) in SETS.items():
        ax.plot(ns / 1000, fs.frontier(d, preds[name], ns), ls, color=colour, lw=2, label=name, zorder=3)
    offsets = {"Current rule": (-8, 10), "T1": (-8, 10), "T1, PhaseNet view": (10, -22)}
    for label, (mask, mk) in rules(d).items():
        n, pr = fs.rule_point(d, mask)
        ax.plot(n / 1000, pr, mk, color=fs.INK, ms=7, zorder=4)
        dx, dy = offsets[label]
        ax.annotate(f"{label}\n{n:,} | {pr:.2f} %", (n / 1000, pr), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8, color=fs.INK, ha="right" if dx < 0 else "left")
    ax.set_xlabel("Events tagged fake, most fake-like first (thousands)")
    ax.set_ylabel("Real events among them, % (agency-calibrated)")
    ax.set_ylim(0, None)
    ax.grid(True, color=fs.GRID, lw=0.6, zorder=0)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fs.style(ax, "Fakes tagged vs real events lost, without the agency leak",
             f"Out-of-fold gradient boosting, 5 folds by month; {len(d):,} events with an MLv. Lower is better.")
    fig.tight_layout()
    fig.savefig(out / "frontier_clean.png")
    plt.close(fig)


def fig_profiles(d: pd.DataFrame, feats: list[str], out: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(13, 9), dpi=150)
    for ax, f in zip(axes.flat, feats):
        g = d[d[f].notna()]
        q = pd.qcut(g[f].rank(method="first"), 10, labels=False)
        s = g.groupby(q).agg(x=(f, "median"), k=("agency", "sum"), e=("p", "sum"))
        colour = next(c for fs_, c, _ in CLEAN.values() if f in fs_)
        ax.plot(range(10), 100 * s.k / s.e, "o-", color=colour, ms=4, lw=1.6)
        ax.set_xticks(range(10), [f"{v:.2g}" for v in s.x], fontsize=6.5, rotation=45)
        ax.set_title(f, fontsize=9, color=fs.INK, loc="left")
        ax.set_ylim(0, None)
        ax.grid(True, color=fs.GRID, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("P(real) % per decile of the main PhaseNet-view parameters (x: decile median); "
                 "values above 100 % come from the agency-rate calibration, read the trend",
                 fontsize=10, color=fs.INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "profiles_clean.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("auto")
    ap.add_argument("clean")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--depth", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = fs.load(a.scores, a.auto).merge(pd.read_pickle(a.clean), on="event_id", how="left")
    # Events failing dbclust's acceptance filters on their PhaseNet picks exist through the agency picks: not fake candidates, and their
    # low PhaseNet counts would let the model spot the agency. Counted, then left out.
    agency_built = ~fs.phasenet_built(d)
    print(f"agency-built events (fail dbclust's filters on PhaseNet picks): {agency_built.sum():,}; with an agency "
          f"{100 * d.agency[agency_built].mean():.1f} %; fake label {100 * d.fake[agency_built].mean():.1f} %")
    d = d[~agency_built].copy()
    # noise score retrained on the PhaseNet-view station features (same model and folds as dbclust)
    has = d.mag_n_used_a.notna()
    d.loc[has, "noise_score_a"] = out_of_fold_scores(d.loc[has, NOISE_A], d.loc[has, "fake"].to_numpy(),
                                                     d.loc[has, "fold"].to_numpy())
    leak = fs.leak_auc(d, sorted({x for p in PAIRS for x in p} | {"MLv"}))
    print(pd.DataFrame(PAIRS, columns=["stored", "auto"]).assign(
        leak_stored=lambda t: t.stored.map(leak).round(3), leak_auto=lambda t: t.auto.map(leak).round(3)).to_string())
    fig_leak(leak, out)
    preds, imp = {}, None
    for name, (feats, _, _) in SETS.items():
        preds[name], i = fs.oof(d, feats, importance=name.startswith("PhaseNet"))
        if name.startswith("PhaseNet"):
            imp = i
    fig_importance(imp, out)
    fig_frontier(d, preds, out)
    fig_profiles(d, imp.sort_values(ascending=False).index[:12].tolist(), out)
    ns = np.array([100_000, 200_000, 240_000, 280_000, 320_000])
    print(pd.DataFrame({k: fs.frontier(d, v, ns) for k, v in preds.items()}, index=ns).round(3).to_string())
    for label, (mask, _) in rules(d).items():
        print(label, fs.rule_point(d, mask))
    print(imp.sort_values(ascending=False).round(2).head(15).to_string())
    feats = SETS["PhaseNet-view features"][0]
    tree = DecisionTreeRegressor(max_depth=a.depth, min_samples_leaf=3000, random_state=0)
    x = d[feats].fillna(-1)
    tree.fit(x, d.z)
    print(export_text(tree, feature_names=feats, decimals=2))
    print(leaf_table(d, tree.apply(x)).to_string(index=False))
    imp.to_csv(out / "importance_clean.csv")
    d[["event_id", "noise_score_a"]].to_pickle(out.parent / "noise_score_a.pkl")


if __name__ == "__main__":
    main()
