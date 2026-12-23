#!/usr/bin/env python3
"""Score how much a dbclust event looks like noise, from its batch MLv station contributions.

For a real event the Wood-Anderson amplitude decays with distance and the station MLv agree; on a noise window
(a fake event) the amplitude is flat with distance, so the station MLv grow with distance (the -logA0
correction) and scatter. Per-event features are computed from the station rows of a batch MLv run
(ui-picker ``seisweb-batch-magnitude``), then a gradient-boosting classifier learns the current fake label
(dbclust ``events.spectrocnn_fake_reason``). Every score is out-of-fold (folds by month): an event is never
scored by a model that saw it.

The label comes from SpectroCNN, so the score mimics it; its value is in the disagreements:
- fake events with a low score: candidate real events wrongly flagged as fake;
- events kept as real with a high score: candidate missed fakes.
On Alceste 2010-2023 (MLv run mlv-2026-11): out-of-fold AUC 0.95 against all non-fake events, and 69 of the 83
fake events that are in the RENASS catalogue score < 0.2.

Usage:
    magnitude-noise-score \\
        --events mlv-local-all.events.csv --stations mlv-local-all.stations.csv \\
        --db alceste-2010_2023.db --out noise-score-2026-11.csv [--reference renass_matched.csv]

Outputs ``<out>`` (one row per event with an MLv: score + features) and ``<out minus .csv>.json`` (model,
features, folds, AUC, counts). The database is opened read-only.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dbclust.sqlite_uri import sqlite_ro_uri

logger = logging.getLogger(__name__)

STATION_COLUMNS = ["event_id", "distance_km", "amplitude_mm", "period_s", "snr", "window_begin", "window_end",
                   "amp_time_rel", "MLv"]
STATION_FEATURES = ["n_sta", "MLv_mean_all", "MLv_std_all", "snr_med", "snr_max", "frac_snr3", "slope_mlv_logd",
                    "slope_loga_logd", "r_loga_logd", "period_med", "tmax_frac_med", "dmin_km", "dmax_km"]
FEATURES = ["MLv", "MLv_std", "MLv_std_all", "n_used", "snr_med", "snr_max", "frac_snr3", "slope_mlv_logd",
            "slope_loga_logd", "r_loga_logd", "period_med", "tmax_frac_med", "dmin_km", "dmax_km"]
MIN_LOGD_SPAN = 0.05      # log10(km): below this the stations are at one distance, no slope
CHUNK = 2_000_000


def station_features(stations: pd.DataFrame) -> pd.DataFrame:
    """Per-event features from station rows (vectorised; one row per event_id).

    Input: one row per (event, station) of a batch MLv run. Only stations with a finite MLv and a positive
    Wood-Anderson amplitude are used (the amplitude is log-transformed).

    Output features (one row per event_id), with the behaviour expected on a real event vs a noise window:

    - n_sta: stations kept (all stations with an MLv, not only those used in the network MLv).
    - MLv_mean_all, MLv_std_all: mean / sample std (ddof=1, NaN for 1 station) of the station MLv. A real event
      has consistent station MLv (small std); on noise they scatter.
    - snr_med, snr_max: median / max station SNR of the amplitude measurement.
    - frac_snr3: fraction of stations with SNR >= 3. Low on noise windows.
    - period_med: median period (s) of the measured amplitude.
    - tmax_frac_med: median position of the amplitude maximum within its measurement window, 0 = window start,
      1 = window end (NaN for an empty window). On a real event the maximum sits at the S/Lg arrival; on noise
      it falls anywhere, often on a window edge.
    - dmin_km, dmax_km: epicentral distance range of the stations.
    - slope_loga_logd: least-squares slope of log10(amplitude) vs log10(distance). Negative on a real event
      (geometric spreading + attenuation); about 0 on noise (flat amplitude).
    - slope_mlv_logd: slope of the station MLv vs log10(distance). MLv = log10(A) - log10(A0(d)): about 0 when the
      amplitude decays as the -log10(A0) correction assumes (real event); positive on noise, where the -log10(A0)
      correction grows with distance while A stays flat.
    - r_loga_logd: Pearson correlation of log10(amplitude) vs log10(distance). Close to -1 on a real event,
      close to 0 on noise.

    The three regression features are NaN when fewer than 3 stations are kept or when the stations span less than
    MIN_LOGD_SPAN in log10(distance) (all at about the same distance: the slope is undefined). The classifier
    (HistGradientBoosting) handles NaN natively.

    Note: n_sta and MLv_mean_all are computed but not in FEATURES (the model uses the event-level n_used and MLv).
    """
    # Keep stations usable for log-amplitude regressions.
    s = stations[np.isfinite(stations["MLv"]) & (stations["amplitude_mm"] > 0)].copy()
    # x = log10(distance in km), clamped at 1 km so that a station at the epicentre does not give log10(0).
    s["x"] = np.log10(np.maximum(s["distance_km"].to_numpy(), 1.0))
    # la = log10(Wood-Anderson amplitude in mm).
    s["la"] = np.log10(s["amplitude_mm"].to_numpy())
    # tfrac = relative position of the amplitude maximum in [window_begin, window_end] (NaN if the window is empty;
    # the inner np.where only avoids a division by zero, those rows are NaN anyway).
    span = (s["window_end"] - s["window_begin"]).to_numpy()
    s["tfrac"] = np.where(span > 0, (s["amp_time_rel"] - s["window_begin"]).to_numpy() / np.where(span > 0, span, 1),
                          np.nan)
    # 1.0 if the station SNR >= 3: its per-event mean is the fraction of good-SNR stations.
    s["snr3"] = (s["snr"] >= 3).astype(float)
    # Squares and cross products: per-event sums of these give the regressions in a single groupby pass
    # (no Python loop over events).
    for c in ("x", "la", "MLv"):
        s[f"{c}2"] = s[c] ** 2
    s["x_la"] = s["x"] * s["la"]
    s["x_m"] = s["x"] * s["MLv"]
    g = s.groupby("event_id", sort=False)
    a = g.agg(n_sta=("MLv", "size"), MLv_mean_all=("MLv", "mean"), MLv_std_all=("MLv", "std"),
              snr_med=("snr", "median"), snr_max=("snr", "max"), frac_snr3=("snr3", "mean"),
              period_med=("period_s", "median"), tmax_frac_med=("tfrac", "median"),
              dmin_km=("distance_km", "min"), dmax_km=("distance_km", "max"),
              sx=("x", "sum"), sla=("la", "sum"), sm=("MLv", "sum"), sx2=("x2", "sum"), sla2=("la2", "sum"),
              sxla=("x_la", "sum"), sxm=("x_m", "sum"), xmin=("x", "min"), xmax=("x", "max"))
    # Centred sums of squares / cross products from the raw sums (Sxx = sum(x^2) - (sum x)^2 / n, etc.):
    #   vx = Sxx, vla = Syy (y = log10 A), cxla = Sxy (x, log10 A), cxm = Sxy (x, MLv).
    # Then OLS slope = Sxy / Sxx and Pearson r = Sxy / sqrt(Sxx * Syy). The one-pass formula can lose precision
    # when the mean is large compared to the spread; here x is in [0, ~3.5] and log10 A in a few units, so the
    # cancellation is negligible.
    n = a["n_sta"].astype(float)
    vx = a["sx2"] - a["sx"] ** 2 / n
    vla = a["sla2"] - a["sla"] ** 2 / n
    cxla = a["sxla"] - a["sx"] * a["sla"] / n
    cxm = a["sxm"] - a["sx"] * a["sm"] / n
    # A slope needs at least 3 stations and a distance spread (MIN_LOGD_SPAN = 0.05 in log10, i.e. dmax/dmin
    # >= ~1.12); otherwise vx is ~0 and the slope is meaningless.
    ok = (n >= 3) & ((a["xmax"] - a["xmin"]) >= MIN_LOGD_SPAN)
    with np.errstate(divide="ignore", invalid="ignore"):
        a["slope_loga_logd"] = np.where(ok, cxla / vx, np.nan)
        a["slope_mlv_logd"] = np.where(ok, cxm / vx, np.nan)
        a["r_loga_logd"] = np.where(ok & (vla > 0), cxla / np.sqrt(vx * vla), np.nan)
    return a[STATION_FEATURES].reset_index()


def read_station_features(path: str) -> pd.DataFrame:
    """station_features over a large stations CSV, read in chunks (rows of one event may straddle two)."""
    parts, carry = [], None
    for chunk in pd.read_csv(path, usecols=STATION_COLUMNS, chunksize=CHUNK):
        if carry is not None:
            chunk = pd.concat([carry, chunk])
        last = chunk["event_id"].iloc[-1]
        carry = chunk[chunk["event_id"] == last]
        parts.append(station_features(chunk[chunk["event_id"] != last]))
        logger.info("station features: %d events", sum(len(p) for p in parts))
    if carry is not None and len(carry):
        parts.append(station_features(carry))
    f = pd.concat(parts, ignore_index=True)
    if not f["event_id"].is_unique:
        raise ValueError(f"'{path}' is not grouped by event_id")
    return f


def read_labels(db: str) -> pd.DataFrame:
    """event_id, time, event_type, fake_reason of every event (preferred origin), database opened read-only."""
    con = sqlite3.connect(sqlite_ro_uri(db), uri=True)
    try:
        return pd.read_sql(
            "SELECT e.event_id, o.time, e.event_type, e.spectrocnn_fake_reason AS fake_reason "
            "FROM events e JOIN origins o ON o.event_id = e.event_id AND o.preferred = 1", con)
    finally:
        con.close()


def month_folds(times: pd.Series, n_folds: int) -> np.ndarray:
    month = pd.to_datetime(times, format="mixed").dt.to_period("M").astype(str)
    order = {m: i % n_folds for i, m in enumerate(sorted(month.unique()))}
    return month.map(order).to_numpy()


def out_of_fold_scores(X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, seed: int = 0) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier

    score = np.full(len(X), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)
        clf.fit(X[tr], y[tr])
        score[te] = clf.predict_proba(X[te])[:, 1]
    return score


def build(events_csv: str, stations_csv: str, db: str, n_folds: int = 5, seed: int = 0,
          reference: str | None = None) -> tuple[pd.DataFrame, dict]:
    from sklearn import __version__ as sk_version
    from sklearn.metrics import roc_auc_score

    ev = pd.read_csv(events_csv, usecols=["event_id", "status", "MLv", "MLv_std", "n_used"])
    ev = ev[(ev["status"] == "ok") & ev["MLv"].notna()].drop(columns="status")
    lab = read_labels(db)
    d = ev.merge(lab, on="event_id", how="inner").merge(read_station_features(stations_csv), on="event_id",
                                                         how="left")
    missing = len(ev) - len(d)
    if missing:
        logger.warning("%d events of the MLv run are not in the database: not scored", missing)
    d["fake"] = d["fake_reason"].notna()
    d["score"] = out_of_fold_scores(d[FEATURES], d["fake"].to_numpy(), month_folds(d["time"], n_folds), seed)
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": f"sklearn {sk_version} HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, "
                 f"random_state={seed})",
        "target": "events.spectrocnn_fake_reason IS NOT NULL",
        "features": FEATURES, "folds": f"{n_folds} folds by month, out-of-fold scores",
        "events_csv": str(Path(events_csv).resolve()), "stations_csv": str(Path(stations_csv).resolve()),
        "db": str(Path(db).resolve()), "n_events": int(len(d)), "n_fake": int(d["fake"].sum()),
        "auc_fake_vs_real": round(float(roc_auc_score(d["fake"], d["score"])), 4),
    }
    if reference:
        ref = set(pd.read_csv(reference, usecols=["event_id"])["event_id"])
        d_ref = d["event_id"].isin(ref)
        sel = d["fake"] | d_ref
        meta["reference"] = str(Path(reference).resolve())
        meta["auc_fake_vs_reference"] = round(float(roc_auc_score(d.loc[sel, "fake"], d.loc[sel, "score"])), 4)
        meta["reference_fakes"] = int((d["fake"] & d_ref).sum())
        meta["reference_fakes_score_lt_0.2"] = int((d["fake"] & d_ref & (d["score"] < 0.2)).sum())
        meta["reference_real_flagged_ge_0.9"] = int((~d["fake"] & d_ref & (d["score"] >= 0.9)).sum())
    meta["fake_score_lt_0.2"] = int((d["fake"] & (d["score"] < 0.2)).sum())
    meta["real_score_ge_0.95"] = int((~d["fake"] & (d["score"] >= 0.95)).sum())
    cols = ["event_id", "score", "fake_reason", "event_type"] + [c for c in FEATURES if c not in ("MLv", "MLv_std",
                                                                                                  "n_used")]
    return d[cols], meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--events", required=True, help="<prefix>.events.csv of a batch MLv run (merged)")
    ap.add_argument("--stations", required=True, help="<prefix>.stations.csv of the same run")
    ap.add_argument("--db", required=True, help="dbclust database (read-only): labels and origin times")
    ap.add_argument("--out", required=True, help="output CSV (one row per scored event)")
    ap.add_argument("--reference", help="CSV with an event_id column of confirmed real events (e.g. RENASS match)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out)
    if out.exists():
        ap.error(f"{out} already exists")
    d, meta = build(a.events, a.stations, a.db, a.folds, a.seed, a.reference)
    d.to_csv(out, index=False, float_format="%.5g")
    meta["out"] = str(out.resolve())
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    json.dump(meta, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
