"""Histograms of the time difference between manual (agency) picks and the nearest raw PhaseNet pick, P and S.

Input: the CSV of silence_score's match-manual-picks (dt: nearest PhaseNet pick, same station and phase family;
dt_shift: the same with the manual time shifted by 60 s, a chance match only).
Top row: events per 0.05 s bin, real vs chance, with the matching window. Bottom row: share of manual picks matched
as a function of the window width.

Usage: python plot_pick_match.py manual_matches.csv --window-p 1.0 --window-s 1.5 --out figures/pick_match.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#1f2328", "#59636e", "#d1d9e0"
REAL, CHANCE = "#2a6fdb", "#e8853d"
STEP = 0.05


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
    ap.add_argument("--window-p", type=float, default=1.0)
    ap.add_argument("--window-s", type=float, default=1.5)
    ap.add_argument("--out", default="figures/pick_match.png")
    a = ap.parse_args()
    m = pd.read_csv(a.matches, usecols=["phase", "dt", "dt_shift"])
    max_dt = np.ceil(max(m.dt.max(), m.dt_shift.max()) * 10) / 10
    edges = np.arange(0, max_dt + STEP / 2, STEP)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for col, (phase, window) in enumerate((("P", a.window_p), ("S", a.window_s))):
        g = m[m.phase == phase]
        n = len(g)
        top, bottom = axes[0, col], axes[1, col]
        h_real, _ = np.histogram(g.dt.dropna(), edges)
        h_chance, _ = np.histogram(g.dt_shift.dropna(), edges)
        top.bar(edges[:-1], h_real, width=STEP, align="edge", color=REAL, edgecolor="white", lw=0.3,
                label="Real time", zorder=2)
        top.step(edges[:-1], h_chance, where="post", color=CHANCE, lw=1.6, label="Shifted by 60 s (chance)",
                 zorder=3)
        top.set_yscale("log")
        top.set_ylabel(f"Manual {phase} picks per {STEP:.2f} s")
        x = edges[1:]
        cum_real = 100 * np.cumsum(h_real) / n
        cum_chance = 100 * np.cumsum(h_chance) / n
        bottom.plot(x, cum_real, color=REAL, lw=2, label="Real time")
        bottom.plot(x, cum_chance, color=CHANCE, lw=2, label="Chance")
        bottom.set_ylabel("Matched within the window, %")
        bottom.set_xlabel("|t manual − t PhaseNet| (s), same station, same phase family")
        bottom.set_ylim(0, 100)
        k = int(round(window / STEP)) - 1
        for ax in (top, bottom):
            ax.axvline(window, ls="--", lw=1, color=INK)
            ax.grid(True, color=GRID, lw=0.5, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        bottom.annotate(f"window {window:.1f} s: {cum_real[k]:.1f} % matched,\n{cum_chance[k]:.1f} % by chance",
                        (window, cum_real[k]), textcoords="offset points", xytext=(10, -40), fontsize=8.5,
                        color=INK)
        med = g.dt.median()
        top.set_title(f"{phase} (P, Pg, Pn)" if phase == "P" else f"{phase} (S, Sg, Sn)", loc="left",
                      fontsize=11, color=INK, pad=20)
        top.text(0, 1.01, f"{n:,} manual picks; {100 * g.dt.notna().mean():.1f} % have a PhaseNet pick within "
                 f"{max_dt:.0f} s; median |dt| {med:.2f} s", transform=top.transAxes, fontsize=8, color=MUTED,
                 va="bottom")
        top.legend(loc="upper right", fontsize=8.5, frameon=False)
    fig.suptitle("Manual agency picks vs raw PhaseNet picks, Alceste 2010–2023", x=0.01, ha="left", fontsize=12,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(a.out)
    for phase in ("P", "S"):
        g = m[m.phase == phase]
        print(phase, len(g), {w: (round(100 * (g.dt <= w).mean(), 2), round(100 * (g.dt_shift <= w).mean(), 2))
                              for w in (0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0)})


if __name__ == "__main__":
    main()
