"""Import a per-event noise score (dbclust ``magnitude-noise-score``) and expose it in the event_review view.

The score (0..1) says how much an event's batch-MLv station contributions look like noise (flat amplitude with
distance, scattered station magnitudes). It is learned out-of-fold from the current fake label, so its use is in
the disagreements: fake events with a low score are candidate real events, events kept as real with a high score
are candidate missed fakes.

Several score runs can be stored; one is active and shown in event_review. event_review lists every event,
fake events included, unlike event_coordinates (which feeds the QuakeML export and fdsnws and hides them).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

SCORE_FEATURES = ["MLv_std_all", "snr_med", "snr_max", "frac_snr3", "slope_mlv_logd", "slope_loga_logd",
                  "r_loga_logd", "period_med", "tmax_frac_med", "dmin_km", "dmax_km"]

NOISE_SCORE_TABLES_SQL = [
    """
    CREATE TABLE IF NOT EXISTS noise_score_runs (
        score_id TEXT PRIMARY KEY,
        model TEXT,
        target TEXT,
        features TEXT,
        magnitude_run_id TEXT,
        auc DOUBLE,
        meta_json TEXT,
        csv_path TEXT, csv_sha256 TEXT,
        n_events INTEGER,
        active INTEGER NOT NULL DEFAULT 0,
        imported_at TEXT NOT NULL,
        notes TEXT
    );
    """,
    f"""
    CREATE TABLE IF NOT EXISTS event_noise_scores (
        score_id TEXT NOT NULL REFERENCES noise_score_runs(score_id) ON DELETE CASCADE,
        event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
        score DOUBLE,
        {', '.join(f'{c} DOUBLE' for c in SCORE_FEATURES)},
        PRIMARY KEY (score_id, event_id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_event_noise_scores_event ON event_noise_scores(event_id);",
]

# Every event (fake ones included) with its preferred magnitude, its quality class and the active noise score.
# o.rowid is the integer id QGIS needs (see EVENT_COORDINATES_VIEW).
EVENT_REVIEW_VIEW = """
    CREATE VIEW IF NOT EXISTS event_review AS
    SELECT
        o.rowid AS rowid,
        e.event_id,
        o.id AS origin_id,
        o.time,
        o.latitude, o.longitude,
        o.depth / 1000.0 AS depth_km,
        o.used_station_count,
        o.quality AS location_quality,
        e.event_type,
        e.event_type_source,
        e.spectrocnn_class,
        e.spectrocnn_fake_reason AS fake_reason,
        (e.spectrocnn_fake_reason IS NOT NULL) AS is_fake,
        m.magnitude,
        m.magnitude_type,
        m.uncertainty AS magnitude_uncertainty,
        m.station_count AS magnitude_station_count,
        m.quality AS magnitude_quality,
        ns.score_id AS noise_score_id,
        ROUND(ns.score, 3) AS noise_score,
        ROUND(ns.r_loga_logd, 2) AS noise_r_loga_logd,
        ROUND(ns.slope_mlv_logd, 2) AS noise_slope_mlv_logd,
        ROUND(ns.MLv_std_all, 2) AS noise_mlv_std_all,
        ROUND(ns.dmin_km, 1) AS noise_dmin_km,
        o.geometry
    FROM
        events AS e
        JOIN origins AS o ON e.event_id = o.event_id AND o.preferred = 1
        LEFT JOIN magnitudes AS m ON o.id = m.origin_id AND m.preferred = 1
        LEFT JOIN event_noise_scores AS ns ON ns.event_id = e.event_id
            AND ns.score_id = (SELECT score_id FROM noise_score_runs WHERE active = 1 LIMIT 1);
"""


def ensure_noise_score_schema(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    for sql in NOISE_SCORE_TABLES_SQL:
        cursor.execute(sql)
    conn.commit()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def add_noise_score(
    conn: sqlite3.Connection,
    csv_path: str,
    score_id: str,
    meta_json: Optional[str] = None,
    magnitude_run_id: Optional[str] = None,
    replace: bool = False,
    activate: bool = True,
    dry_run: bool = True,
    notes: Optional[str] = None,
) -> dict:
    """Import one noise score run (one row per event); by default it becomes the active one.

    Raises:
        ValueError: unreadable CSV, missing column, duplicated event, score outside [0, 1], or ``score_id``
            already present without ``replace``.
    """
    if meta_json is None:
        guess = os.path.splitext(csv_path)[0] + ".json"
        meta_json = guess if os.path.exists(guess) else None
    meta: dict[str, Any] = {}
    if meta_json:
        with open(meta_json) as f:
            meta = json.load(f)
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        raise ValueError(f"Error reading CSV file '{csv_path}': {e}") from e
    missing = [c for c in ["event_id", "score"] + SCORE_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"CSV file '{csv_path}' is missing required columns: {', '.join(missing)}")
    if df["event_id"].duplicated().any():
        raise ValueError(f"'{csv_path}' has duplicated event_id")
    if not df["score"].dropna().between(0, 1).all():
        raise ValueError(f"column 'score' of '{csv_path}' must be within [0, 1]")

    cursor = conn.cursor()
    known = {r[0] for r in cursor.execute("SELECT event_id FROM events")}
    in_db = df["event_id"].isin(known)
    unknown = int((~in_db).sum())
    df = df[in_db]
    have = cursor.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='noise_score_runs'").fetchone()
    exists = bool(have and cursor.execute("SELECT 1 FROM noise_score_runs WHERE score_id = ?",
                                          (score_id,)).fetchone())
    if exists and not replace:
        raise ValueError(f"noise score '{score_id}' already exists; use --replace-noise-score to replace it")
    stats = {"score_id": score_id, "dry_run": dry_run, "events": len(df), "unknown_event_ids": unknown,
             "replaced": exists, "active": activate,
             "score_lt_0.2": int((df["score"] < 0.2).sum()), "score_ge_0.95": int((df["score"] >= 0.95).sum())}
    if dry_run:
        _report(stats)
        return stats

    ensure_noise_score_schema(conn)
    rows = df[["event_id", "score"] + SCORE_FEATURES].astype(object)
    rows = rows.where(pd.notna(rows), None)
    try:
        cursor.execute("BEGIN TRANSACTION")
        if exists:
            cursor.execute("DELETE FROM event_noise_scores WHERE score_id = ?", (score_id,))
            cursor.execute("DELETE FROM noise_score_runs WHERE score_id = ?", (score_id,))
        if activate:
            cursor.execute("UPDATE noise_score_runs SET active = 0")
        cursor.execute(
            """INSERT INTO noise_score_runs (score_id, model, target, features, magnitude_run_id, auc, meta_json,
               csv_path, csv_sha256, n_events, active, imported_at, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (score_id, meta.get("model"), meta.get("target"),
             json.dumps(meta["features"]) if meta.get("features") else None, magnitude_run_id,
             meta.get("auc_fake_vs_real"), json.dumps(meta) if meta else None, os.path.abspath(csv_path),
             _sha256(csv_path), len(df), int(activate), datetime.now(timezone.utc).isoformat(), notes))
        cols = ["score_id", "event_id", "score"] + SCORE_FEATURES
        cursor.executemany(
            f"INSERT INTO event_noise_scores ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            [(score_id,) + tuple(r) for r in rows.itertuples(index=False, name=None)])
        conn.commit()
    except Exception as e:
        logger.error(f"Error in add_noise_score: {e}")
        conn.rollback()
        raise
    _report(stats)
    return stats


def _report(stats: dict) -> None:
    msg = ", ".join(f"{k}={v}" for k, v in stats.items())
    logger.info(msg)
    print(f"  {'DRY RUN, nothing written: ' if stats.get('dry_run') else ''}{msg}")
