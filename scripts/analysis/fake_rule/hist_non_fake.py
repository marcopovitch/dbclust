"""MLv histogram of the events a fake rule keeps (does not tag as fake), stacked by category.

Rules:
- T1 (default): fake if silence > 0.7 and magnitude noise score > 0.5 and frac_NO >= 0.5;
- T1T2: fake if T1, or noise score > 0.4 and silence > 0.4;
- current: the current label (events.spectrocnn_fake_reason).
Categories of the kept events: earthquake, quarry blast, other event types, and "fake by the current rule" (kept by
the new rule although the current one tags them).

Usage: python hist_non_fake.py events_scores.pkl --rule T1 --out figures/hist_non_fake_T1.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#1f2328", "#59636e", "#d1d9e0"
CATEGORIES = [  # label, colour
    ("Earthquake", "#2a6fdb"),
    ("Quarry blast", "#e8853d"),
    ("Other event types", "#8a63d2"),
    ("Fake by the current rule", "#9aa6b2"),
]


def is_fake(d: pd.DataFrame, rule: str) -> pd.Series:
    t1 = (d.silence > 0.7) & (d.noise_score > 0.5) & (d.frac_NO >= 0.5)
    if rule == "T1":
        return t1
    if rule == "T1T2":
        return t1 | ((d.noise_score > 0.4) & (d.silence > 0.4))
    return d.fake


def category(d: pd.DataFrame) -> np.ndarray:
    return np.select(
        [d.fake, d.event_type == "earthquake", d.event_type == "quarry blast"],
        ["Fake by the current rule", "Earthquake", "Quarry blast"], "Other event types")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--rule", choices=["T1", "T1T2", "current"], default="T1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or f"figures/hist_non_fake_{a.rule}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    d = pd.read_pickle(a.table)
    kept = d[~is_fake(d, a.rule).fillna(False)].copy()
    no_mlv = int(kept.MLv.isna().sum())
    kept = kept[kept.MLv.notna()]
    kept["cat"] = category(kept)
    lo, hi = np.floor(kept.MLv.quantile(0.0005) * 10) / 10, np.ceil(kept.MLv.quantile(0.9995) * 10) / 10
    outside = int(((kept.MLv < lo) | (kept.MLv >= hi)).sum())
    edges = np.round(np.arange(lo, hi + 1e-9, 0.1), 1)

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    bottom = np.zeros(len(edges) - 1)
    for label, colour in CATEGORIES:
        h, _ = np.histogram(kept.loc[kept.cat == label, "MLv"], bins=edges)
        n = int(h.sum())
        ax.bar(edges[:-1], h, width=0.1, align="edge", bottom=bottom, color=colour, edgecolor="white", lw=0.4,
               label=f"{label} ({n:,})", zorder=2)
        bottom += h
    ax.set_xlabel("MLv (preferred)")
    ax.set_ylabel("Events per 0.1 bin")
    rule_txt = {"T1": "T1: silence > 0.7 and noise score > 0.5 and ≥ 50 % NO traces",
                "T1T2": "T1 or T2 (noise score > 0.4 and silence > 0.4)",
                "current": "current rule (spectrocnn_fake_reason)"}[a.rule]
    ax.set_title(f"Alceste 2010–2023: events kept as real by {a.rule}", fontsize=11, color=INK, loc="left", pad=30)
    ax.text(0, 1.015, f"Fake if {rule_txt}\n{len(kept):,} kept events with an MLv; not shown: {no_mlv:,} without MLv, "
            f"{outside:,} outside {lo:.1f}–{hi:.1f}",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    print(out, len(kept), kept.cat.value_counts().to_dict())


if __name__ == "__main__":
    main()
