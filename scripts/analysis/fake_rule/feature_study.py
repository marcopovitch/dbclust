"""Which per-event parameters help to tag fake events, which ones leak the ground truth: four figures.

Ground truth: agency detections calibrated by MLv and day/night (see fake_tree.py), target z = agency / p.

1. leak.png: does a parameter reveal the agency, at constant "realness"? Among credible real events (not fake,
   magnitude quality A/B, v20 class not NO), AUC of the parameter for "an agency catalogued it", computed within
   each MLv bin x day/night cell and averaged. A real event's parameter should not depend on whether an agency also
   saw it: |AUC - 0.5| well above the clean parameters marks a leak (manual agency picks merged into the origin).
2. importance.png: permutation importance (drop of the Poisson deviance explained, out-of-fold) of a gradient
   boosting model of z, for the clean set + automatic-pick features and for the clean set + stored location
   features (leaky).
3. frontier.png: events tagged fake (ranked by the out-of-fold model, most fake-like first) against the fraction
   of real events among them, for each parameter set, with the current rule and T1 as points.
4. profiles.png: P(real) per decile of the main parameters.

Usage: python feature_study.py events_scores.pkl auto_picks.pkl --out figures/
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance, roc_auc_score

from fake_tree import FEATURES, P_FLOOR, add_day, agency_rate

AUTO = ["auto_n_P", "auto_n_S", "auto_n_sta", "auto_prob_P", "auto_prob_S", "auto_res_rms", "auto_gap", "auto_cpq",
        "auto_dmin_km"]
LOCATION = FEATURES["location"] + ["cpq", "secondary_azimuthal_gap"]
GROUPS = {  # name: (features, colour, hatch)
    "SpectroCNN v20": (FEATURES["spectrocnn"], "#2a6fdb", None),
    "Silence": (FEATURES["silence"], "#e8853d", None),
    "Magnitude": (FEATURES["magnitude"], "#8a63d2", None),
    "Automatic picks": (AUTO, "#1f9e74", None),
    "Stored location (leaky)": (LOCATION, "#9aa6b2", "///"),
}
SETS = {  # name: groups, colour, style
    "SpectroCNN + silence + magnitude": (["SpectroCNN v20", "Silence", "Magnitude"], "#2a6fdb", "-"),
    "+ automatic picks": (["SpectroCNN v20", "Silence", "Magnitude", "Automatic picks"], "#1f9e74", "-"),
    "+ stored location (leaky)": (["SpectroCNN v20", "Silence", "Magnitude", "Stored location (leaky)"], "#9aa6b2",
                                  "--"),
}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d1d9e0"
LEAK_MARK = 0.62          # leak AUC above which a parameter is flagged


def group_of(f: str) -> str:
    return next(g for g, (fs, _, _) in GROUPS.items() if f in fs)


def style(ax, title: str, sub: str | None = None) -> None:
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load(scores: str, auto: str) -> pd.DataFrame:
    d = add_day(pd.read_pickle(scores)).merge(pd.read_pickle(auto), on="event_id", how="left")
    d = d[d.MLv.notna()].copy()
    d["p"] = agency_rate_sta(d)                       # MLv bin x working hours x station bin
    d["z"] = d.agency / d.p
    t = pd.to_datetime(d.time, format="mixed")
    d["fold"] = (t.dt.year * 12 + t.dt.month) % 5    # whole months per fold
    return d


STA_BINS = [-1, 6, 10, 20, 10_000]
MIN_CELL = 100


def agency_rate_sta(d: pd.DataFrame, min_cell: int = MIN_CELL) -> np.ndarray:
    """Agency rate of credible real events per MLv bin x working hours x PhaseNet station bin (auto_n_sta).

    The rate depends strongly on the number of stations (night, MLv 0.5-2: 46 % with <= 6 stations, 97 % with
    > 20), and the real events a rule tags have few stations. A cell with fewer than min_cell credible events falls
    back to MLv bin x working hours. Floor P_FLOOR.
    """
    d = d.assign(sta_bin=pd.cut(d.auto_n_sta.fillna(0), STA_BINS))
    c = d[~d.fake & d.mag_quality.isin(["A", "B"]) & (d.pred_class != "NO")]
    if "phasenet_ok" in c:                            # reference: events PhaseNet alone would have produced
        c = c[phasenet_built(c)]
    fine = c.groupby(["mlv_bin", "day", "sta_bin"], observed=True).agency.agg(["mean", "size"])
    coarse = c.groupby(["mlv_bin", "day"], observed=True).agency.mean()
    p_f = fine["mean"].where(fine["size"] >= min_cell).reindex(
        pd.MultiIndex.from_frame(d[["mlv_bin", "day", "sta_bin"]])).to_numpy()
    p_c = coarse.reindex(pd.MultiIndex.from_frame(d[["mlv_bin", "day"]])).to_numpy()
    return np.maximum(np.where(np.isnan(p_f), p_c, p_f).astype(float), P_FLOOR)


def phasenet_built(d: pd.DataFrame) -> pd.Series:
    """True when PhaseNet alone would have produced the event (dbclust acceptance filters on the PhaseNet-view picks).

    The agency's manual picks enter dbclust's clustering: an event with too few PhaseNet stations exists only through
    them. Such events are not fake candidates and would let the model spot the agency (U-shaped profiles of the
    station counts), so the studies leave them out.
    """
    return d.phasenet_ok.fillna(False).astype(bool)


def leak_auc(d: pd.DataFrame, feats: list[str]) -> pd.Series:
    cred = d[~d.fake & d.mag_quality.isin(["A", "B"]) & (d.pred_class != "NO")]
    out = {}
    for f in feats:
        num, den = 0.0, 0
        for _, g in cred.groupby(["mlv_bin", "day"], observed=True):
            g = g[g[f].notna()]
            if g.agency.nunique() < 2 or g.agency.sum() < 30 or (~g.agency).sum() < 30:
                continue
            auc = roc_auc_score(g.agency, g[f])
            num += max(auc, 1 - auc) * len(g)
            den += len(g)
        out[f] = num / den if den else np.nan
    return pd.Series(out)


def oof(d: pd.DataFrame, feats: list[str], importance: bool = False, seed: int = 0):
    pred = np.zeros(len(d))
    imp = pd.Series(0.0, index=feats)
    rng = np.random.default_rng(seed)
    for k in range(5):
        tr, te = (d.fold != k).to_numpy(), (d.fold == k).to_numpy()
        m = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                          min_samples_leaf=200, random_state=seed)
        m.fit(d.loc[tr, feats], d.z[tr])
        pred[te] = m.predict(d.loc[te, feats])
        if importance and k == 0:
            x = d.loc[te, feats].sample(min(80_000, te.sum()), random_state=seed)
            y = d.z.loc[x.index]
            null = mean_poisson_deviance(y + 1e-9, np.full(len(y), y.mean()))
            base = mean_poisson_deviance(y + 1e-9, m.predict(x))
            for f in feats:
                xs = x.copy()
                xs[f] = rng.permutation(xs[f].to_numpy())
                imp[f] = (mean_poisson_deviance(y + 1e-9, m.predict(xs)) - base) / (null - base) * 100
    return pred, imp


def frontier(d: pd.DataFrame, score: np.ndarray, ns: np.ndarray) -> np.ndarray:
    o = np.argsort(score, kind="stable")
    k, e = np.cumsum(d.agency.to_numpy()[o]), np.cumsum(d.p.to_numpy()[o])
    return 100 * k[ns - 1] / e[ns - 1]


def rule_point(d: pd.DataFrame, mask: pd.Series) -> tuple[int, float]:
    g = d[mask.fillna(False)]
    return len(g), 100 * g.agency.sum() / g.p.sum()


def fig_leak(d: pd.DataFrame, out: Path) -> pd.Series:
    feats = [f for g in GROUPS.values() for f in g[0]]
    leak = leak_auc(d, feats).sort_values()
    fig, ax = plt.subplots(figsize=(8, 10), dpi=150)
    for i, (f, v) in enumerate(leak.items()):
        _, colour, hatch = GROUPS[group_of(f)]
        ax.barh(i, v - 0.5, left=0.5, color=colour, hatch=hatch, edgecolor="white", lw=0.4, height=0.75, zorder=2)
        ax.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(leak)), leak.index, fontsize=7.5)
    ax.axvline(LEAK_MARK, ls="--", lw=0.8, color=MUTED)
    ax.set_xlim(0.5, max(1.0, leak.max() + 0.03))
    ax.set_xlabel("AUC for 'catalogued by an agency' among credible real events (0.5 = no leak)")
    ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, hatch=h, ec="white") for _, c, h in GROUPS.values()]
    ax.legend(handles, GROUPS.keys(), loc="lower right", fontsize=8, frameon=False)
    style(ax, "Leak check: does a parameter reveal the agency at constant realness?",
          "Credible real events (not fake, quality A/B, v20 not NO), AUC within MLv bin x day/night, weighted mean.")
    fig.tight_layout()
    fig.savefig(out / "leak.png")
    plt.close(fig)
    return leak


def fig_importance(imps: dict[str, pd.Series], out: Path) -> None:
    fig, axes = plt.subplots(1, len(imps), figsize=(6 * len(imps), 9), dpi=150)
    for ax, (name, imp) in zip(np.atleast_1d(axes), imps.items()):
        imp = imp.sort_values()
        for i, (f, v) in enumerate(imp.items()):
            _, colour, hatch = GROUPS[group_of(f)]
            ax.barh(i, v, color=colour, hatch=hatch, edgecolor="white", lw=0.4, height=0.75, zorder=2)
        ax.set_yticks(range(len(imp)), imp.index, fontsize=7.5)
        ax.set_xlabel("Permutation importance (% of explained deviance lost)")
        ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
        style(ax, name)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, hatch=h, ec="white") for _, c, h in GROUPS.values()]
    fig.legend(handles, GROUPS.keys(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("Parameter importance for P(real), gradient boosting on agency detections (out-of-fold)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out / "importance.png")
    plt.close(fig)


def fig_frontier(d: pd.DataFrame, preds: dict[str, np.ndarray], out: Path) -> None:
    ns = np.arange(20_000, 360_001, 2_000)
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    for name, (_, colour, ls) in SETS.items():
        ax.plot(ns / 1000, frontier(d, preds[name], ns), ls, color=colour, lw=2, label=name, zorder=3)
    t1 = (d.silence > 0.7) & (d.noise_score > 0.5) & (d.frac_NO >= 0.5)
    for label, mask, mk in (("Current rule", d.fake, "s"), ("T1", t1, "o")):
        n, pr = rule_point(d, mask)
        ax.plot(n / 1000, pr, mk, color=INK, ms=7, zorder=4)
        ax.annotate(f"{label}\n{n:,} | {pr:.2f} %", (n / 1000, pr), textcoords="offset points", xytext=(-8, 10),
                    fontsize=8, color=INK, ha="right")
    ax.set_xlabel("Events tagged fake, most fake-like first (thousands)")
    ax.set_ylabel("Real events among them, % (agency-calibrated)")
    ax.set_ylim(0, None)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    style(ax, "How many fakes can be tagged, and at what cost in real events",
          f"Out-of-fold gradient boosting, 5 folds by month; {len(d):,} events with an MLv. Lower is better.")
    fig.tight_layout()
    fig.savefig(out / "frontier.png")
    plt.close(fig)


def fig_profiles(d: pd.DataFrame, feats: list[str], out: Path) -> None:
    n = len(feats)
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(13, 3 * np.ceil(n / cols)), dpi=150)
    for ax, f in zip(axes.flat, feats):
        g = d[d[f].notna()]
        q = pd.qcut(g[f].rank(method="first"), 10, labels=False)
        s = g.groupby(q).agg(x=(f, "median"), k=("agency", "sum"), e=("p", "sum"))
        _, colour, _ = GROUPS[group_of(f)]
        ax.plot(range(10), 100 * s.k / s.e, "o-", color=colour, ms=4, lw=1.6)
        ax.set_xticks(range(10), [f"{v:.2g}" for v in s.x], fontsize=6.5, rotation=45)
        ax.set_title(f, fontsize=9, color=INK, loc="left")
        ax.set_ylim(0, None)
        ax.grid(True, color=GRID, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle("P(real) % per decile of each parameter (x: decile median); colour = parameter group",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "profiles.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("auto")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.scores, a.auto)
    print("agency vs manual picks:\n", pd.crosstab(d.agency, d.n_manual > 0))
    leak = fig_leak(d, out)
    print("leak AUC:\n", leak.sort_values(ascending=False).round(3).to_string())
    preds, imps = {}, {}
    for name, (groups, _, _) in SETS.items():
        feats = [f for g in groups for f in GROUPS[g][0]]
        preds[name], imp = oof(d, feats, importance=True)
        imps[name] = imp
        print(name, "done")
    fig_importance({k: imps[k] for k in list(SETS)[1:]}, out)
    fig_frontier(d, preds, out)
    top = imps["+ automatic picks"].sort_values(ascending=False).index[:16].tolist()
    fig_profiles(d, top, out)
    ns = np.array([100_000, 200_000, 240_000, 280_000, 320_000])
    print(pd.DataFrame({k: frontier(d, v, ns) for k, v in preds.items()}, index=ns).round(2).to_string())
    print("T1", rule_point(d, (d.silence > 0.7) & (d.noise_score > 0.5) & (d.frac_NO >= 0.5)),
          "current", rule_point(d, d.fake))
    print(imps["+ automatic picks"].sort_values(ascending=False).round(2).head(20).to_string())
    pd.DataFrame(imps).to_csv(out / "importance.csv")
    leak.to_csv(out / "leak.csv")


if __name__ == "__main__":
    main()
