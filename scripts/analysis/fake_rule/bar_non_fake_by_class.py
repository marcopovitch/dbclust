"""Number of non-fake events per SpectroCNN v20 class (spectrocnn_events.pred_class), current rule vs T1.

T1: fake if silence > 0.7 and magnitude noise score > 0.5 and frac_NO >= 0.5. "Skipped" = no v20 class (event
skipped by SpectroCNN).

Usage: python bar_non_fake_by_class.py events_scores.pkl --out figures/bar_non_fake_by_class.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#1f2328", "#59636e", "#d1d9e0"
SERIES = [("Current rule", "#9aa6b2"), ("T1", "#2a6fdb")]
CLASSES = ["EQ", "QB", "XP", "RS", "LS", "NO", "Skipped"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--out", default="figures/bar_non_fake_by_class.png")
    a = ap.parse_args()
    d = pd.read_pickle(a.table)
    d["cls"] = d.pred_class.fillna("Skipped")
    t1 = ((d.silence > 0.7) & (d.noise_score > 0.5) & (d.frac_NO >= 0.5)).fillna(False)
    counts = pd.DataFrame({
        "Current rule": d[~d.fake].cls.value_counts(),
        "T1": d[~t1].cls.value_counts(),
        "All events": d.cls.value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    print(counts.assign(**{"T1 - current": counts["T1"] - counts["Current rule"]}).to_string())

    x = np.arange(len(CLASSES))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    for i, (name, colour) in enumerate(SERIES):
        v = counts[name].to_numpy()
        bars = ax.bar(x + (i - 0.5) * w, v, width=w - 0.03, color=colour, label=f"{name} ({v.sum():,})", zorder=2)
        for b, n in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, n, f"{n:,}", ha="center", va="bottom", fontsize=7.5,
                    color=INK if name == "T1" else MUTED)
    ax.set_xticks(x, CLASSES)
    ax.set_xlabel("SpectroCNN v20 class")
    ax.set_ylabel("Non-fake events")
    ax.set_title("Alceste 2010–2023: non-fake events per class", fontsize=11, color=INK, loc="left", pad=30)
    ax.text(0, 1.015, "Current rule: events.spectrocnn_fake_reason is null.  "
            "T1: fake if silence > 0.7 and noise score > 0.5 and ≥ 50 % NO traces.\n"
            f"{len(d):,} events in all; Skipped = no v20 class.", transform=ax.transAxes, fontsize=8.5,
            color=MUTED, va="bottom")
    ax.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
