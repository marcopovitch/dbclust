"""Import a batch magnitude run (ui-picker ``seisweb-batch-magnitude``) into a dbclust database.

Two steps, like the spectrocnn runs:

- ``add_magnitude_run``: writes the run (provenance), one row per event (status, skip reason, lost stations),
  the magnitudes, amplitudes, station magnitudes and their contributions. It never sets ``preferred`` and
  never touches events.event_type, the origins or the spectrocnn columns.
- ``set_preferred_magnitude``: makes the run's magnitude of the preferred origin the preferred magnitude of
  its event, fake events (events.spectrocnn_fake_reason) included: the magnitude is a measurement, and the MLv
  of a fake event helps tell a real event from noise. Whether an event is real and whether its magnitude is
  reliable are carried by their own columns, not by a missing magnitude.

Input files (``<prefix>.events.csv``, ``<prefix>.stations.csv``, optional ``<prefix>.run.json``) are the
merged outputs of ``seisweb-batch-magnitude merge`` and the run.json of one shard.

Model (QuakeML): magnitude_runs 1-n magnitude_run_events; magnitudes 1-n station_magnitude_contributions
n-1 station_magnitudes n-1 amplitudes n-1 picks. Ids are deterministic and carry the run id:
``smi:dbclust/<run_id>/<origin_id>/<type>``, ``.../amp/<NET.STA.LOC.CHA>``, ``.../stamag/<NET.STA.LOC.CHA>``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

MAGNITUDE_TABLES_SQL = [
    """
    CREATE TABLE IF NOT EXISTS magnitude_runs (
        run_id TEXT PRIMARY KEY,
        magnitude_type TEXT NOT NULL,
        engine TEXT,
        engine_commit TEXT,
        params_json TEXT,
        inventory TEXT,
        caches TEXT,
        events_csv TEXT, events_sha256 TEXT,
        stations_csv TEXT, stations_sha256 TEXT,
        n_events INTEGER, n_magnitudes INTEGER, n_skipped INTEGER, n_station_magnitudes INTEGER,
        quality_rule TEXT,
        imported_at TEXT NOT NULL,
        notes TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS magnitude_run_events (
        run_id TEXT NOT NULL REFERENCES magnitude_runs(run_id) ON DELETE CASCADE,
        event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
        origin_id TEXT,
        status TEXT NOT NULL,
        skip_reason TEXT,
        magnitude_id TEXT,
        magnitude_median DOUBLE,
        n_used INTEGER, n_measured INTEGER, n_p_stations INTEGER,
        n_not_in_cache INTEGER, n_no_response INTEGER, n_gap INTEGER, n_out_of_range INTEGER,
        n_window_truncated INTEGER,
        PRIMARY KEY (run_id, event_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS amplitudes (
        id TEXT PRIMARY KEY,
        run_id TEXT,
        event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
        origin_id TEXT,
        pick_id TEXT,
        waveform_id TEXT,
        station_name TEXT,
        type TEXT,
        amplitude DOUBLE,
        unit TEXT,
        period DOUBLE,
        snr DOUBLE,
        time_reference TEXT,
        time_begin DOUBLE,
        time_end DOUBLE,
        scaling_time_rel DOUBLE,
        noise_length DOUBLE,
        window_truncated INTEGER,
        filter_id TEXT,
        method_id TEXT
    );
    """,
]

# new columns of the tables created by create_tables (ALTER TABLE on older databases)
MAGNITUDE_EXTRA_COLUMNS = {
    "magnitudes": {"run_id": "TEXT", "quality": "TEXT"},
    "magnitude_runs": {"quality_rule": "TEXT"},
    "station_magnitudes": {
        "run_id": "TEXT", "event_id": "TEXT", "station_name": "TEXT", "amplitude_id": "TEXT",
        "distance_km": "DOUBLE", "status": "TEXT",
    },
}

# created after the bulk insert
MAGNITUDE_INDEXES_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_magnitudes_run_id ON magnitudes(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_magnitude_run_events_event ON magnitude_run_events(event_id);",
    "CREATE INDEX IF NOT EXISTS idx_amplitudes_run_id ON amplitudes(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_amplitudes_event_id ON amplitudes(event_id);",
    "CREATE INDEX IF NOT EXISTS idx_station_magnitudes_run_id ON station_magnitudes(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_station_magnitudes_event_id ON station_magnitudes(event_id);",
    "CREATE INDEX IF NOT EXISTS idx_smc_magnitude_id ON station_magnitude_contributions(magnitude_id);",
]

EVENTS_REQUIRED = ["event_id", "origin_id", "status", "skip_reason", "MLv", "MLv_median", "MLv_std", "n_used",
                   "n_measured", "n_p_stations", "n_not_in_cache", "n_no_response", "n_gap", "n_out_of_range",
                   "n_window_truncated"]
STATIONS_REQUIRED = ["event_id", "origin_id", "pick_id", "waveform_id", "station_name", "distance_km", "p_time",
                     "amplitude_mm", "amp_factor", "period_s", "snr", "noise_length_s", "window_begin",
                     "window_end", "window_truncated", "amp_time_rel", "MLv", "weight", "residual", "status"]
COUNT_COLUMNS = ["n_used", "n_measured", "n_p_stations", "n_not_in_cache", "n_no_response", "n_gap",
                 "n_out_of_range", "n_window_truncated"]
STATIONS_CHUNK = 500_000

# Quality class of a network magnitude, from the number of kept stations (n_used) and their standard deviation
# (MLv_std). Calibrated on the 80 103 Alceste events matched with the RENASS SeisComP catalogue (2026-11-24,
# robust scatter of MLv - MLv_RENASS): A 0.13, B 0.21, C 0.27, D 0.34 (D also biased +0.13). The distance to the
# nearest station does not change the scatter, so it is not used.
QUALITY_CLASSES = [("A", 5, 0.3), ("B", 4, 0.4), ("C", 3, 0.5)]   # (class, min n_used, max std)
QUALITY_RULE = "; ".join(f"{q}: n_used>={n} and std<={sd}" for q, n, sd in QUALITY_CLASSES) + "; D: other"


def magnitude_quality(n_used: Optional[int], std: Optional[float]) -> Optional[str]:
    if n_used is None:
        return None
    for q, n_min, std_max in QUALITY_CLASSES:
        if n_used >= n_min and std is not None and std <= std_max:
            return q
    return "D"


def magnitude_id(run_id: str, origin_id: str, mag_type: str) -> str:
    return f"smi:dbclust/{run_id}/{origin_id}/{mag_type}"


def amplitude_id(run_id: str, origin_id: str, waveform_id: str) -> str:
    return f"smi:dbclust/{run_id}/{origin_id}/amp/{waveform_id}"


def station_magnitude_id(run_id: str, origin_id: str, waveform_id: str) -> str:
    return f"smi:dbclust/{run_id}/{origin_id}/stamag/{waveform_id}"


def _ensure_column(cursor: sqlite3.Cursor, table: str, column: str, coltype: str) -> None:
    cols = {r[1] for r in cursor.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")


def ensure_magnitude_schema(conn: sqlite3.Connection) -> None:
    """Create the run tables and add the run columns to magnitudes / station_magnitudes (idempotent)."""
    cursor = conn.cursor()
    for sql in MAGNITUDE_TABLES_SQL:
        cursor.execute(sql)
    for table, cols in MAGNITUDE_EXTRA_COLUMNS.items():
        if cursor.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            for col, coltype in cols.items():
                _ensure_column(cursor, table, col, coltype)
    conn.commit()


def create_magnitude_indexes(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    for sql in MAGNITUDE_INDEXES_SQL:
        cursor.execute(sql)
    conn.commit()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _prefix(events_csv: str) -> str:
    base = events_csv[:-4] if events_csv.endswith(".csv") else events_csv
    return base[: -len(".events")] if base.endswith(".events") else base


def _num(x: Any) -> Optional[float]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return float(x)


def _int(x: Any) -> Optional[int]:
    v = _num(x)
    return None if v is None else int(v)


def _read_csv(path: str, required: list[str], **kw) -> Any:
    try:
        df = pd.read_csv(path, low_memory=False, **kw)
    except Exception as e:
        raise ValueError(f"Error reading CSV file '{path}': {e}") from e
    first = df if isinstance(df, pd.DataFrame) else None
    if first is not None:
        missing = [c for c in required if c not in first.columns]
        if missing:
            raise ValueError(f"CSV file '{path}' is missing required columns: {', '.join(missing)}")
    return df


def _delete_run(cursor: sqlite3.Cursor, run_id: str) -> None:
    cursor.execute(
        "DELETE FROM station_magnitude_contributions WHERE magnitude_id IN "
        "(SELECT id FROM magnitudes WHERE run_id = ?)", (run_id,))
    for table in ("station_magnitudes", "amplitudes", "magnitudes", "magnitude_run_events", "magnitude_runs"):
        cursor.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))


def _update_nb_magnitudes(cursor: sqlite3.Cursor, event_ids: list[str]) -> None:
    cursor.execute("CREATE TEMP TABLE IF NOT EXISTS _mag_events (event_id TEXT PRIMARY KEY)")
    cursor.execute("DELETE FROM _mag_events")
    cursor.executemany("INSERT OR IGNORE INTO _mag_events VALUES (?)", [(e,) for e in event_ids])
    cursor.execute(
        "UPDATE events SET nb_magnitudes = "
        "(SELECT COUNT(*) FROM magnitudes m WHERE m.event_id = events.event_id) "
        "WHERE event_id IN (SELECT event_id FROM _mag_events)")
    cursor.execute("DROP TABLE _mag_events")


def add_magnitude_run(
    conn: sqlite3.Connection,
    events_csv: str,
    run_id: str,
    stations_csv: Optional[str] = None,
    run_json: Optional[str] = None,
    magnitude_type: str = "MLv",
    replace: bool = False,
    dry_run: bool = True,
    notes: Optional[str] = None,
) -> dict:
    """Import one batch magnitude run. With ``dry_run`` the files are read and checked, nothing is written.

    Raises:
        ValueError: unreadable CSV, missing column, duplicated event, or ``run_id`` already present
            without ``replace``.
    """
    prefix = _prefix(events_csv)
    stations_csv = stations_csv or f"{prefix}.stations.csv"
    if run_json is None and os.path.exists(f"{prefix}.run.json"):
        run_json = f"{prefix}.run.json"
    if not os.path.exists(stations_csv):
        raise ValueError(f"stations file '{stations_csv}' not found")
    meta: dict[str, Any] = {}
    if run_json:
        with open(run_json) as f:
            meta = json.load(f)

    ev = _read_csv(events_csv, EVENTS_REQUIRED)
    if ev["event_id"].duplicated().any():
        raise ValueError(f"'{events_csv}' has duplicated event_id")
    bad = set(ev["status"].dropna().unique()) - {"ok", "skipped", "error"}
    if bad:
        raise ValueError(f"column 'status' of '{events_csv}' has unexpected values: {sorted(bad)}")

    cursor = conn.cursor()
    known_events = {r[0] for r in cursor.execute("SELECT event_id FROM events")}
    preferred_origin = dict(cursor.execute("SELECT event_id, id FROM origins WHERE preferred = 1"))
    in_db = ev["event_id"].isin(known_events)
    unknown = ev.loc[~in_db, "event_id"].tolist()
    ev = ev[in_db].copy()
    ok = ev[(ev["status"] == "ok") & ev["MLv"].notna()]
    not_preferred = int((ok["origin_id"] != ok["event_id"].map(preferred_origin)).sum())
    if unknown:
        logger.warning(f"{len(unknown)} event_id not in the database (first 5: {unknown[:5]})")
    if not_preferred:
        logger.warning(f"{not_preferred} magnitudes computed on an origin that is no longer the preferred one")

    have_runs_table = cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='magnitude_runs'").fetchone()
    exists = bool(have_runs_table and cursor.execute(
        "SELECT 1 FROM magnitude_runs WHERE run_id = ?", (run_id,)).fetchone())
    if exists and not replace:
        raise ValueError(f"magnitude run '{run_id}' already exists; use --replace-magnitude-run to replace it")

    mag_ids = {r.event_id: magnitude_id(run_id, r.origin_id, magnitude_type) for r in ok.itertuples()}
    ok_origin = dict(zip(ok["event_id"], ok["origin_id"]))
    stats: dict[str, Any] = {
        "run_id": run_id, "dry_run": dry_run, "events": len(ev), "magnitudes": len(ok),
        "skipped": int((ev["status"] != "ok").sum()), "unknown_event_ids": len(unknown),
        "origin_not_preferred": not_preferred, "station_magnitudes": 0, "station_rows_ignored": 0,
        "replaced": exists,
        "quality": pd.Series([magnitude_quality(_int(n), _num(sd)) for n, sd in zip(ok["n_used"], ok["MLv_std"])],
                             dtype=object).value_counts().sort_index().to_dict(),
        "skip_reasons": ev.loc[ev["status"] != "ok", "skip_reason"].fillna("").value_counts().to_dict(),
    }

    def station_chunks():
        for chunk in pd.read_csv(stations_csv, chunksize=STATIONS_CHUNK, low_memory=False):
            missing = [c for c in STATIONS_REQUIRED if c not in chunk.columns]
            if missing:
                raise ValueError(f"CSV file '{stations_csv}' is missing required columns: {', '.join(missing)}")
            keep = chunk["event_id"].map(ok_origin) == chunk["origin_id"]
            stats["station_rows_ignored"] += int((~keep).sum())
            yield chunk[keep]

    if dry_run:
        dup = 0
        for chunk in station_chunks():
            stats["station_magnitudes"] += len(chunk)
            dup += int(chunk.duplicated(["event_id", "waveform_id"]).sum())
        if dup:
            raise ValueError(f"'{stations_csv}' has {dup} duplicated (event_id, waveform_id) rows")
        _report(stats)
        return stats

    ensure_magnitude_schema(conn)
    params = meta.get("params", {})
    filter_id = f"smi:dbclust/filter/{params.get('pre_filter_kind', 'unknown')}"
    method_id = f"smi:dbclust/method/{meta.get('engine', 'seisweb.mag_calc')}/{magnitude_type}"
    try:
        cursor.execute("BEGIN TRANSACTION")
        if exists:
            _delete_run(cursor, run_id)
        cursor.execute(
            """INSERT INTO magnitude_runs (run_id, magnitude_type, engine, engine_commit, params_json, inventory,
               caches, events_csv, events_sha256, stations_csv, stations_sha256, n_events, n_magnitudes,
               n_skipped, n_station_magnitudes, quality_rule, imported_at, notes)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, magnitude_type, meta.get("engine"), meta.get("commit"),
             json.dumps(params, sort_keys=True) if params else None, meta.get("inventory"),
             json.dumps(meta.get("caches")) if meta.get("caches") else None,
             os.path.abspath(events_csv), _sha256(events_csv), os.path.abspath(stations_csv),
             _sha256(stations_csv), stats["events"], stats["magnitudes"], stats["skipped"], 0, QUALITY_RULE,
             datetime.now(timezone.utc).isoformat(), notes))
        cursor.executemany(
            f"""INSERT INTO magnitude_run_events (run_id, event_id, origin_id, status, skip_reason, magnitude_id,
                magnitude_median, {', '.join(COUNT_COLUMNS)}) VALUES ({', '.join('?' * (7 + len(COUNT_COLUMNS)))})""",
            [(run_id, r["event_id"], r["origin_id"], r["status"],
              None if pd.isna(r["skip_reason"]) else r["skip_reason"], mag_ids.get(r["event_id"]),
              _num(r["MLv_median"]) if r["event_id"] in mag_ids else None)
             + tuple(_int(r[c]) for c in COUNT_COLUMNS)
             for r in ev.to_dict("records")])
        cursor.executemany(
            """INSERT INTO magnitudes (id, origin_id, event_id, magnitude, uncertainty, station_count,
               magnitude_type, evaluation_mode, method_id, preferred, run_id, quality)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(mag_ids[r.event_id], r.origin_id, r.event_id, float(r.MLv), _num(r.MLv_std), _int(r.n_used),
              magnitude_type, "automatic", method_id, 0, run_id, magnitude_quality(_int(r.n_used), _num(r.MLv_std)))
             for r in ok.itertuples()])
        for chunk in station_chunks():
            amps, smags, contribs = [], [], []
            for r in chunk.itertuples(index=False):
                aid = amplitude_id(run_id, r.origin_id, r.waveform_id)
                sid = station_magnitude_id(run_id, r.origin_id, r.waveform_id)
                amps.append((aid, run_id, r.event_id, r.origin_id, r.pick_id, r.waveform_id, r.station_name,
                             magnitude_type, _num(r.amplitude_mm), "mm", _num(r.period_s), _num(r.snr), r.p_time,
                             _num(r.window_begin), _num(r.window_end), _num(r.amp_time_rel),
                             _num(r.noise_length_s), _int(r.window_truncated), filter_id, method_id))
                smags.append((sid, r.origin_id, _num(r.MLv), None, magnitude_type, method_id, r.waveform_id,
                              run_id, r.event_id, r.station_name, aid, _num(r.distance_km), r.status))
                contribs.append((sid, mag_ids[r.event_id], _num(r.residual), _num(r.weight)))
            cursor.executemany(f"INSERT INTO amplitudes VALUES ({', '.join('?' * 20)})", amps)
            cursor.executemany(
                """INSERT INTO station_magnitudes (id, origin_id, magnitude, uncertainty, magnitude_type, method_id,
                   waveform_id, run_id, event_id, station_name, amplitude_id, distance_km, status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", smags)
            cursor.executemany(
                "INSERT INTO station_magnitude_contributions (id, magnitude_id, residual, weight) VALUES (?,?,?,?)",
                contribs)
            stats["station_magnitudes"] += len(chunk)
            logger.info(f"magnitude run '{run_id}': {stats['station_magnitudes']} station magnitudes")
        cursor.execute("UPDATE magnitude_runs SET n_station_magnitudes = ? WHERE run_id = ?",
                       (stats["station_magnitudes"], run_id))
        _update_nb_magnitudes(cursor, ev["event_id"].tolist())
        conn.commit()
    except Exception as e:
        logger.error(f"Error in add_magnitude_run: {e}")
        conn.rollback()
        raise
    create_magnitude_indexes(conn)
    _report(stats)
    return stats


def set_preferred_magnitude(
    conn: sqlite3.Connection,
    run_id: str,
    magnitude_type: str = "MLv",
    force: bool = False,
    dry_run: bool = True,
) -> dict:
    """Make the run's magnitude of the preferred origin the preferred magnitude of its event.

    Fake events (events.spectrocnn_fake_reason) are included and counted apart.
    Left out (their current preferred magnitude, if any, is kept):
    - events whose preferred magnitude does not come from a run (agency), unless ``force``;
    - magnitudes computed on an origin that is no longer the preferred one.
    A preferred magnitude from another run is replaced.
    """
    cursor = conn.cursor()
    if not cursor.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='magnitude_runs'").fetchone() \
            or not cursor.execute("SELECT 1 FROM magnitude_runs WHERE run_id = ?", (run_id,)).fetchone():
        raise ValueError(f"magnitude run '{run_id}' not found; import it with --add-magnitude-run first")
    event_cols = {r[1] for r in cursor.execute("PRAGMA table_info(events)")}
    fake_expr = "e.spectrocnn_fake_reason" if "spectrocnn_fake_reason" in event_cols else "NULL"
    rows = cursor.execute(
        f"""SELECT m.id, m.event_id, (o.id IS NOT NULL) AS on_preferred_origin, {fake_expr} AS fake,
                   (SELECT p.id FROM magnitudes p WHERE p.event_id = m.event_id AND p.preferred = 1
                    AND p.id != m.id LIMIT 1) AS current_id,
                   (SELECT p.run_id IS NULL FROM magnitudes p WHERE p.event_id = m.event_id AND p.preferred = 1
                    AND p.id != m.id LIMIT 1) AS current_is_agency,
                   m.preferred
            FROM magnitudes m
            JOIN events e ON e.event_id = m.event_id
            LEFT JOIN origins o ON o.id = m.origin_id AND o.preferred = 1
            WHERE m.run_id = ? AND m.magnitude_type = ?""", (run_id, magnitude_type)).fetchall()

    to_prefer, to_unprefer = [], []
    stats = {"run_id": run_id, "dry_run": dry_run, "magnitudes": len(rows), "preferred": 0,
             "replaced_other_run": 0, "replaced_agency": 0, "kept_agency": 0, "fake": 0,
             "origin_not_preferred": 0}
    for mid, eid, on_pref, fake, current_id, current_is_agency, was_preferred in rows:
        if not on_pref:
            stats["origin_not_preferred"] += 1
            if was_preferred:
                to_unprefer.append(mid)
            continue
        if current_id is not None:
            if current_is_agency and not force:
                stats["kept_agency"] += 1
                continue
            stats["replaced_agency" if current_is_agency else "replaced_other_run"] += 1
        to_prefer.append((mid, eid))
        stats["preferred"] += 1
        stats["fake"] += int(bool(fake))

    if not dry_run:
        try:
            cursor.execute("BEGIN TRANSACTION")
            cursor.executemany("UPDATE magnitudes SET preferred = 0 WHERE id = ?", [(m,) for m in to_unprefer])
            cursor.executemany("UPDATE magnitudes SET preferred = (id = ?) WHERE event_id = ?", to_prefer)
            conn.commit()
        except Exception as e:
            logger.error(f"Error in set_preferred_magnitude: {e}")
            conn.rollback()
            raise
    _report(stats)
    return stats


def _report(stats: dict) -> None:
    msg = ", ".join(f"{k}={v}" for k, v in stats.items())
    logger.info(msg)
    print(f"  {'DRY RUN, nothing written: ' if stats.get('dry_run') else ''}{msg}")
