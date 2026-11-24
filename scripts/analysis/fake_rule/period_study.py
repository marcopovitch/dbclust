"""Stability of the CatBoost P(real) score over time (PhaseNet coverage grows from 2010 to 2023).

The agency rate p (MLv bin x working hours x station bin, feature_study.agency_rate_sta) is recomputed inside each period, so a change of agency practice over the
years does not pass for a change of the model. For each period:
- one global threshold on P(real) (the one tagging --n-tagged events over 2010-2023): events tagged, share of the
  period, real events among them;
- frontier: real events among the tagged vs the share of the period's events tagged;
- calibration: mean predicted P(real) vs agency-calibrated P(real), per decile of the score.

Usage: python period_study.py events_scores.pkl phasenet_picks.pkl clean_phasenet.pkl catboost_scores.pkl --out figures/
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import feature_study as fs

PERIODS = [(2010, 2014), (2015, 2019), (2020, 2023)]
COLOURS = ["#e8853d", "#8a63d2", "#1f9e74"]
MODEL = "CatBoost"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("auto")
    ap.add_argument("clean")
    ap.add_argument("model_scores")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--n-tagged", type=int, default=240_000)
    a = ap.parse_args()
    d = fs.load(a.scores, a.auto).merge(pd.read_pickle(a.clean), on="event_id", how="left")
    d = d[fs.phasenet_built(d)]
    d = d.merge(pd.read_pickle(a.model_scores)[["event_id", MODEL]], on="event_id").rename(columns={MODEL: "r"})
    d["year"] = pd.to_datetime(d.time, format="mixed").dt.year
    d["period"] = pd.cut(d.year, [p[0] - 1 for p in PERIODS] + [PERIODS[-1][1]],
                         labels=[f"{p[0]}-{p[1]}" for p in PERIODS])
    d["p_pooled"] = d.p
    d["p"] = np.nan
    for _, idx in d.groupby("period", observed=True).groups.items():
        g = d.loc[idx]
        d.loc[idx, "p"] = fs.agency_rate_sta(g)
    thr = np.sort(d.r.to_numpy())[a.n_tagged - 1]
    d["tagged"] = d.r <= thr
    print(f"global threshold P(real) <= {thr:.4f} tags {d.tagged.sum():,} events")

    rows = []
    for per, g in d.groupby("period", observed=True):
        t = g[g.tagged]
        rows.append({"period": per, "events": len(g), "agency_%": 100 * g.agency.mean(),
                     "tagged": len(t), "tagged_%": 100 * len(t) / len(g),
                     "real_in_tagged_%": 100 * t.agency.sum() / t.p.sum(),
                     "real_in_tagged_%_pooled_p": 100 * t.agency.sum() / t.p_pooled.sum(),
                     "agency_in_tagged": int(t.agency.sum()),
                     "real_lost_est": t.agency.sum() / t.p.sum() * len(t)})
    tab = pd.DataFrame(rows).set_index("period")
    print(tab.round(3).to_string())
    print("\nagency rate p per MLv bin (day + night pooled), per period")
    print(d.pivot_table(index="mlv_bin", columns="period", values="p", aggfunc="mean", observed=True).round(3)
          .to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)
    for (per, g), c in zip(d.groupby("period", observed=True), COLOURS):
        o = np.argsort(g.r.to_numpy(), kind="stable")
        k, e = np.cumsum(g.agency.to_numpy()[o]), np.cumsum(g.p.to_numpy()[o])
        frac = np.arange(1, len(g) + 1) / len(g)
        sel = (frac >= 0.03) & (frac <= 0.75)
        ax1.plot(100 * frac[sel], 100 * k[sel] / e[sel], color=c, lw=2, label=f"{per} ({len(g):,} events)")
        t = g[g.tagged]
        ax1.plot(100 * len(t) / len(g), 100 * t.agency.sum() / t.p.sum(), "o", color=c, ms=7, mec="white")
        q = pd.qcut(g.r.rank(method="first"), 10, labels=False)
        cal = g.groupby(q).apply(lambda x: pd.Series({"pred": 100 * x.r.mean(),
                                                      "obs": 100 * x.agency.sum() / x.p.sum()}))
        ax2.plot(cal.pred, cal.obs, "o-", color=c, lw=1.6, ms=5, label=per)
    ax1.set_xlabel("Share of the period's events tagged fake, %")
    ax1.set_ylabel("Real events among them, % (agency-calibrated)")
    ax1.set_ylim(0, 2)
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    fs.style(ax1, "Frontier per period", f"Dots: the global threshold tagging {a.n_tagged:,} events")
    lim = [0, max(ax2.get_xlim()[1], ax2.get_ylim()[1])]
    ax2.plot(lim, lim, ls="--", color=fs.MUTED, lw=1, label="perfect calibration")
    ax2.set_xscale("symlog", linthresh=1)
    ax2.set_yscale("symlog", linthresh=1)
    ax2.set_xlabel("Predicted P(real), decile mean, %")
    ax2.set_ylabel("Agency-calibrated P(real), %")
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    fs.style(ax2, "Calibration per period", "Deciles of the score; on the dashed line, the score means what it says")
    fig.tight_layout()
    out = Path(a.out) / "period_catboost.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
