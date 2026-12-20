#!/usr/bin/env python
"""
Processes QuakeML files and stores the data in a SpatiaLite-enabled SQLite database.

Module organization:
    1. Imports
    2. Constants & Configuration
    3. ObsPy Patches
    4. Database Connection & Utilities
    5. QuakeML Data Extraction
    6. Database Schema Management
    7. Data Insertion (QuakeML -> SQLite)
    8. Data Import
    9. Data Export
    10. Database Enhancements
    11. CLI & Main
"""

# =============================================================================
# IMPORTS
# =============================================================================

import argparse
import csv
import json
import logging
import math
import os
import random
import sqlite3
import sys
import threading
import time
import warnings
import xml.etree.ElementTree as ET
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from datetime import datetime
from datetime import timezone
from io import BytesIO
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
import pandas as pd
from obspy import Catalog
from obspy import read_events
from obspy import UTCDateTime
from obspy.core.event import Arrival
from obspy.core.event import Event
from obspy.core.event import Magnitude
from obspy.core.event import Origin
from obspy.core.event import OriginQuality
from obspy.core.event import Pick
from tqdm import tqdm

from dbclust.constants import KM_PER_DEGREE
from dbclust.db import validate_sql_identifier
from dbclust.gap import compute_azimuthal_gap
from dbclust.gap import compute_secondary_azimuthal_gap
from dbclust.gt5 import compute_cpq
from dbclust.gt5 import compute_gallacher_gt5_score_obspy
from dbclust.magnitude_run import add_magnitude_run
from dbclust.magnitude_run import ensure_magnitude_schema
from dbclust.magnitude_run import MAGNITUDE_TABLES_SQL
from dbclust.magnitude_run import set_preferred_magnitude
from dbclust.noise_score import add_noise_score
from dbclust.noise_score import ensure_noise_score_schema
from dbclust.noise_score import EVENT_REVIEW_VIEW
from dbclust.noise_score import NOISE_SCORE_TABLES_SQL
from dbclust.gt5 import compute_gt5_score
from dbclust.localization_error import get_erh_erz
from dbclust.localization_quality import classify_Michele_mod2
from dbclust.localization_quality import geodesic_distance_km

# =============================================================================
# CONSTANTS & CONFIGURATION
# =============================================================================

# Suppress UserWarnings in ObsPy
warnings.filterwarnings("ignore", category=UserWarning, module="obspy")

# Logger (hierarchical name for selective level control)
logger = logging.getLogger("dbclust.inject_spatialite")

# ANSI escape codes for terminal colors
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"
WHITE = "\033[97m"
RESET = "\033[0m"

# Non-standard QuakeML event types used by some agencies
NON_STANDARD_EVENT_TYPES = [
    "outside of network interest",
    "not locatable",
    "duplicate",
]

# event_type written by --add-discrimination for an event spectrocnn calls NO (noise, no event).
# QuakeML standard type; the event_coordinates view leaves "not existing" events out.
NOISE_EVENT_TYPE = "not existing"

# event_type values left out of the event_coordinates view (and so of the
# CSV/QuakeML/QGIS exports). "outside of network interest" events are real
# and stay in; a "duplicate" (agency type) is the copy of another event.
VIEW_EXCLUDED_EVENT_TYPES = ("not existing", "not locatable", "duplicate")
VIEW_EXCLUDED_EVENT_TYPES_SQL = ", ".join(f"'{t}'" for t in VIEW_EXCLUDED_EVENT_TYPES)

# -----------------------------------------------------------------------------
# spectrocnn 6-class (v20) classification: schema, noise rules, class mapping
# (see PLAN_spectrocnn_v20_injection.md)
# -----------------------------------------------------------------------------

SPECTROCNN_CLASSES = ("EQ", "QB", "XP", "RS", "LS", "NO")

# class -> QuakeML event_type (NO -> NOISE_EVENT_TYPE)
SPECTROCNN_CLASS_EVENT_TYPE = {
    "EQ": "earthquake",
    "QB": "quarry blast",
    "XP": "explosion",
    "RS": "rockslide",
    "LS": "landslide",
    "NO": NOISE_EVENT_TYPE,
}

TRACE_NOISE_RULES = ("api", "ge75_le1", "ge75_le2")  # decided from the trace counts alone
# fake_silence: trace counts + silence score (see fake_reason); the rule studied on Alceste 2010-2023
FAKE_SILENCE_RULE = "fake_silence"
NOISE_RULES = TRACE_NOISE_RULES + (FAKE_SILENCE_RULE,)
DEFAULT_NOISE_RULE = "ge75_le1"

# fake_silence thresholds
FAKE_SILENCE_MIN = 0.4                 # noise_silent and no_usable_trace_silent
FAKE_MASS_MOVEMENT_SILENCE_MIN = 0.6   # mass_movement_noise
FAKE_MASS_MOVEMENT_MAX_NON_NO = 2      # usable traces not labelled NO
FAKE_SILENT_2_SILENCE_MIN = 0.8        # noise_silent_2: >= 75 % NO with exactly 2 other traces
# far_silent_big: a few distant stations associated into an event inside a well-covered area. The nearest station
# with a used automatic pick is far, the active stations around the location stayed silent, and the magnitude, measured
# on distant stations only, is large for so few stations (a real MLv >= 2.5 is picked by ~30 PhaseNet stations).
# Alceste 2010-2023 (studies/fake_rule): 150 more fakes, ~2 real events without an agency lost by the agency
# estimate (6 catalogued events among them, which keep their agency type).
FAR_SILENT_BIG_DMIN_KM = 120.0         # nearest used automatic pick strictly farther
FAR_SILENT_BIG_SILENCE_MIN = 0.9
FAR_SILENT_BIG_MLV_MIN = 2.5
FAR_SILENT_BIG_MAX_STATIONS = 6        # distinct stations with a used automatic pick
FAKE_REASONS = ("noise_silent", "no_usable_trace_silent", "mass_movement_noise", "noise_silent_2", "far_silent_big")

# Small-event protection (fake_silence): a small event seen by few PhaseNet stations is never called fake.
# Blind reviews of Alceste 2010-2023 found 38-88 % real events among the small events (MLv < 0.5, 4-6 stations)
# the scores called fake; the agencies catalogue almost none of them, so no rule trained or judged on the
# agency catalogues sees them (dbclust scripts/analysis/fake_rule/README.md). Such an event is typed from
# its v20 class, 'earthquake' when v20 says NO, with event_type_certainty 'suspected'.
SMALL_EVENT_MLV_MAX = 0.5              # preferred magnitude strictly below
SMALL_EVENT_MAX_STATIONS = 6           # distinct stations with a used automatic pick
DOUBT_SMALL_EVENT = "small_event"
# An event SpectroCNN could not classify, not fake (silence < threshold) and typed by nobody (no agency, no
# earlier type): typed 'earthquake' with event_type_certainty 'suspected' instead of staying untyped.
DOUBT_NO_CLASSIFICATION = "no_classification"
SMALL_EVENT_TYPE = "earthquake"

# New events columns (added by ALTER TABLE on older databases)
SPECTROCNN_EVENT_COLUMNS = {
    "spectrocnn_run_id": "TEXT",
    "spectrocnn_class": "TEXT",
    "spectrocnn_noise_rule": "TEXT",
    "spectrocnn_fake_reason": "TEXT",
    "spectrocnn_doubt_reason": "TEXT",
    "event_type_certainty": "TEXT",   # QuakeML typeCertainty: 'known' or 'suspected'
}

SPECTROCNN_TABLES_SQL = [
    """
    CREATE TABLE IF NOT EXISTS spectrocnn_runs (
        run_id         TEXT PRIMARY KEY,
        model          TEXT NOT NULL,
        weights        TEXT NOT NULL,
        noise_bias     DOUBLE,
        spectrogram_standard TEXT,
        events_csv     TEXT, events_sha256 TEXT,
        traces_csv     TEXT, traces_sha256 TEXT,
        n_events INTEGER, n_skipped INTEGER, n_traces INTEGER,
        imported_at    TEXT NOT NULL,
        notes          TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS spectrocnn_events (
        run_id   TEXT NOT NULL REFERENCES spectrocnn_runs(run_id) ON DELETE CASCADE,
        event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
        status   TEXT NOT NULL,
        skip_reason TEXT,
        pred_class TEXT,
        p_EQ DOUBLE, p_QB DOUBLE, p_XP DOUBLE, p_RS DOUBLE, p_LS DOUBLE, p_NO DOUBLE,
        hdq50 DOUBLE, hdq50mad DOUBLE,
        n_traces INTEGER, n_traces_agree INTEGER, n_traces_NO INTEGER,
        frac_NO DOUBLE, p_NO_mean DOUBLE, p_NO_median DOUBLE,
        n_ok INTEGER, n_ok_NO INTEGER,
        dist_min_km DOUBLE, nearest_label TEXT, nearest3_NO INTEGER,
        n_excluded INTEGER, n_stations_data INTEGER, n_picked_stations INTEGER,
        n_picked_no_data INTEGER,
        n_lowcov INTEGER, n_flat INTEGER,
        PRIMARY KEY (run_id, event_id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_spectrocnn_events_event ON spectrocnn_events(event_id);",
    "CREATE INDEX IF NOT EXISTS idx_spectrocnn_events_class ON spectrocnn_events(run_id, pred_class);",
    """
    CREATE TABLE IF NOT EXISTS spectrocnn_traces (
        run_id   TEXT NOT NULL REFERENCES spectrocnn_runs(run_id) ON DELETE CASCADE,
        event_id TEXT NOT NULL,
        trace_id TEXT NOT NULL,
        network TEXT, station TEXT, location TEXT, band TEXT,
        status TEXT NOT NULL, excluded_reason TEXT, predicted_label TEXT,
        p_EQ DOUBLE, p_QB DOUBLE, p_XP DOUBLE, p_RS DOUBLE, p_LS DOUBLE, p_NO DOUBLE,
        distance_km DOUBLE, snr_z DOUBLE, snr_n DOUBLE, snr_e DOUBLE, filled_components TEXT,
        has_pick INTEGER, pick_phase TEXT, pick_time TEXT,
        coverage DOUBLE, start_delay_s DOUBLE, n_segments INTEGER, flat_frac DOUBLE,
        zero_frac DOUBLE, coverage_model DOUBLE, flat_frac_model DOUBLE,
        PRIMARY KEY (run_id, event_id, trace_id)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_spectrocnn_traces_event ON spectrocnn_traces(event_id);",
    "CREATE INDEX IF NOT EXISTS idx_spectrocnn_traces_station ON spectrocnn_traces(network, station);",
]

# CSV contract (events file): required / optional columns
SPECTROCNN_EVENTS_REQUIRED = [
    "event_id", "pred_class",
    "p_EQ", "p_QB", "p_XP", "p_RS", "p_LS", "p_NO",
    "hdq50", "hdq50mad", "proba_count", "n_traces_agree", "n_traces_NO",
    "model", "weights", "noise_bias",
]
SPECTROCNN_EVENTS_OPTIONAL = [
    "frac_NO", "p_NO_mean", "p_NO_median", "n_ok", "n_ok_NO",
    "dist_min_km", "nearest_label", "nearest3_NO", "n_excluded",
    "n_stations_data", "n_picked_stations", "n_picked_no_data", "n_lowcov", "n_flat",
]
# spectrocnn_events columns filled from the events CSV (n_traces comes from proba_count)
SPECTROCNN_EVENTS_DB_COLUMNS = (
    ["pred_class", "p_EQ", "p_QB", "p_XP", "p_RS", "p_LS", "p_NO", "hdq50", "hdq50mad",
     "n_traces", "n_traces_agree", "n_traces_NO"]
    + SPECTROCNN_EVENTS_OPTIONAL
)
SPECTROCNN_TRACES_REQUIRED = ["event_id", "trace_id", "status"]
SPECTROCNN_TRACES_DB_COLUMNS = [
    "network", "station", "location", "band", "status", "excluded_reason", "predicted_label",
    "p_EQ", "p_QB", "p_XP", "p_RS", "p_LS", "p_NO",
    "distance_km", "snr_z", "snr_n", "snr_e", "filled_components",
    "has_pick", "pick_phase", "pick_time",
    "coverage", "start_delay_s", "n_segments", "flat_frac", "zero_frac",
    "coverage_model", "flat_frac_model",
]

# =============================================================================
# SQL VIEW DEFINITIONS
# =============================================================================

# SQL for creating the event coordinates view
# IMPORTANT: o.rowid is required for QGIS to display the view correctly.
# QGIS needs an integer rowid to identify features in SpatiaLite views.
EVENT_COORDINATES_VIEW = """
    CREATE VIEW IF NOT EXISTS event_coordinates AS
    SELECT
        o.rowid AS rowid,
        e.event_id,
        o.id AS origin_id,
        o.time,
        o.latitude, o.longitude,
        o.depth / 1000.0 AS depth_km,
        o.rms,
        o.erh AS erh_km,
        o.erz AS erz_km,
        o.er_method,
        o.method_id AS location_method_id,
        o.earth_model_id,
        e.nb_origins,
        e.nb_magnitudes,
        m.magnitude,
        m.magnitude_type,
        m.uncertainty AS magnitude_uncertainty,
        m.station_count AS magnitude_station_count,
        m.quality AS magnitude_quality,
        o.used_station_count, o.used_phase_count, o.P_count, o.S_count,
        o.minimum_distance AS minimum_distance_deg,
        o.maximum_distance AS maximum_distance_deg,
        o.median_distance AS median_distance_deg,
        o.azimuthal_gap, o.secondary_azimuthal_gap,
        o.expectation_latitude, o.expectation_longitude,
        o.expectation_depth / 1000.0 AS expectation_depth_km,
        o.scatter_volume,
        ROUND(o.nll_epicenters_diff_km, 2) AS nll_epicenters_diff_km,
        ROUND(o.nll_hypocenters_diff_km, 2) AS nll_hypocenters_diff_km,
        e.dist_km_from_preloc AS dist_from_preloc_km,
        e.nb_agencies, e.agencies_list, e.agency_names, e.agency_ai_contributors, e.multiple_same_agencies,
        o.evaluation_mode,
        e.event_type,
        e.event_type_source,
        e.event_type_consensus,
        e.event_type_agencies_json,
        e.event_type_certainty,
        e.spectrocnn_probability,
        e.spectrocnn_station_count,
        e.spectrocnn_certainty,
        e.spectrocnn_class,
        e.spectrocnn_run_id,
        o.quality, o.quality_factor,
        o.gt5_status, o.delta_U, o.num_stations_10km, o.num_stations_30km, o.num_stations_150km,
        o.cpq, o.gallacher_gt5_status,
        COALESCE(o.station_score, 0.0) AS station_score,
        o.ps_ratio,
        o.ps_station_count,
        COALESCE(o.median_prob_p, 0.0) AS median_prob_p,
        COALESCE(o.median_prob_s, 0.0) AS median_prob_s,
        COALESCE(o.median_prob_total, 0.0) AS median_prob_total,
        ROUND(ss.score, 2) AS silence_score,
        ss.search_radius_km AS silence_search_radius_km,
        ss.n_active AS silence_n_active,
        ss.effective_radius_km AS silence_effective_radius_km,
        o.geometry
    FROM
        events AS e
        JOIN origins AS o ON e.event_id = o.event_id AND o.preferred = 1
        LEFT JOIN magnitudes AS m ON o.id = m.origin_id AND m.preferred = 1
        LEFT JOIN silence_scores AS ss ON ss.origin_id = o.id
    WHERE
        COALESCE(e.event_type, '') NOT IN ({excluded_types});
""".format(excluded_types=VIEW_EXCLUDED_EVENT_TYPES_SQL)

RELABELING_VIEW = """
    CREATE VIEW IF NOT EXISTS relabeling AS
    SELECT
        e.event_id,
        o.time,
        o.latitude, o.longitude,
        o.depth / 1000.0 AS depth_km,
        o.rms,
        o.erh AS erh_km,
        o.erz AS erz_km,
        o.quality,
        o.quality_factor,
        p.station_name,
        a.name AS phase_name,
        p.pick_time,
        a.time_weight,
        a.time_residual,
        a.distance AS distance_deg,
        a.relabel_action,
        a.relabel_previous_phase,
        a.relabel_evaluation_score,
        a.relabel_scores
    FROM
        events e
    JOIN
        origins o ON o.event_id = e.event_id
    JOIN
        arrivals a ON a.origin_id = o.id
    JOIN
        picks p ON a.pick_id = p.id
    WHERE
        o.preferred = 1
        AND a.time_weight != 0;
"""

# =============================================================================
# OBSPY PATCHES
# =============================================================================


def _patch_obspy_event_types():
    """Add non-standard event types to ObsPy's EventType enum."""
    try:
        from obspy.core.event.header import EventType

        for event_type in NON_STANDARD_EVENT_TYPES:
            if event_type not in EventType.keys():
                # Access internal, name-mangled OrderedDict to add new types.
                # Fragile: relies on ObsPy's Enum internals (_Enum__enums),
                # which could change without notice in a future ObsPy release.
                # Failure degrades silently via the except clause below.
                EventType._Enum__enums[event_type.lower()] = event_type
    except Exception as e:
        logger.debug(f"Could not patch ObsPy EventType enum: {e}")


_patch_obspy_event_types()


# =============================================================================
# DATABASE CONNECTION & UTILITIES
# =============================================================================


_spatialite_sentinel = None
_spatialite_sentinel_lock = threading.Lock()


def keep_spatialite_loaded(path: str) -> None:
    """Keep one SpatiaLite connection open for the life of the process.

    When the last connection that loaded mod_spatialite closes, SpatiaLite's
    global cleanup runs, and every later fork() crashes (SIGSEGV in the parent,
    or in the child before exec): subprocess pipes, multiprocessing, Linux
    ProcessPoolExecutor. Seen with Homebrew mod_spatialite 5.1.0 after the
    per-request fdsnws connections or the injectdb helpers close. A fork while
    one connection is still open is safe, so a never-closed in-memory
    connection makes closing the others harmless.
    """
    global _spatialite_sentinel
    if _spatialite_sentinel is not None:
        return
    with _spatialite_sentinel_lock:
        if _spatialite_sentinel is not None:
            return
        sentinel = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            sentinel.enable_load_extension(True)
            sentinel.load_extension(path)
            sentinel.enable_load_extension(False)
        except (sqlite3.Error, AttributeError):
            sentinel.close()
            return
        _spatialite_sentinel = sentinel


def load_spatialite(conn, logger=None):
    """
    Load SpatiaLite with better error handling and bus error prevention.
    """
    # Check if already loaded using a side-effect-free query
    try:
        conn.execute("SELECT spatialite_version()")
        if logger:
            logger.debug("SpatiaLite already loaded on this connection")
        return True
    except sqlite3.OperationalError:
        # SpatiaLite not loaded yet, continue
        pass
    except Exception as e:
        if logger:
            logger.debug(f"SpatiaLite check failed: {e}")

    try:
        # Enable loading extensions with better error handling
        conn.enable_load_extension(True)

        # SQLite's load_extension() automatically appends the platform suffix
        # (.so on Linux, .dylib on macOS) — do NOT include the extension in the path.
        spatialite_paths = [
            "mod_spatialite",  # system PATH
            "/opt/homebrew/lib/mod_spatialite",  # Apple Silicon Mac
            "/usr/local/lib/mod_spatialite",  # Intel Mac / custom build
            "/usr/lib64/mod_spatialite",  # Linux RHEL/CentOS/HPC
            "/usr/lib/mod_spatialite",  # Linux Debian/Ubuntu
        ]

        import platform as _platform
        _so_suffix = ".dylib" if _platform.system() == "Darwin" else ".so"

        for i, path in enumerate(spatialite_paths):
            try:
                if logger:
                    logger.debug(f"Attempting to load SpatiaLite from: {path}")

                # For absolute paths, verify the file exists before trying
                if i > 0:
                    if not os.path.exists(path + _so_suffix) and not os.path.exists(path):
                        continue

                conn.load_extension(path)

                # Verify the extension loaded correctly
                conn.execute("SELECT sqlite_version(), spatialite_version()")
                keep_spatialite_loaded(path)

                if logger:
                    logger.info(f"SpatiaLite loaded successfully from {path}")
                return True

            except sqlite3.OperationalError as e:
                if "cannot open shared object file" in str(
                    e
                ) or "image not found" in str(e):
                    continue  # Try next path
                elif "already loaded" in str(e):
                    if logger:
                        logger.info("SpatiaLite already loaded")
                    return True
                else:
                    if logger:
                        logger.debug(f"Failed to load from {path}: {e}")
                    continue
            except Exception as e:
                if logger:
                    logger.warning(f"Unexpected error loading from {path}: {e}")
                continue

        if logger:
            logger.warning("Could not load SpatiaLite from any known path")
        return False

    except Exception as e:
        if logger:
            logger.error(f"Critical error loading SpatiaLite: {e}")
        return False
    finally:
        try:
            conn.enable_load_extension(False)
        except (sqlite3.Error, AttributeError):
            pass


class MedianAggregate:
    """SQLite aggregate function that computes the median of a set of values."""

    def __init__(self):
        self.values = []

    def step(self, value):
        if value is not None:
            self.values.append(value)

    def finalize(self):
        if not self.values:
            return None
        self.values.sort()
        n = len(self.values)
        mid = n // 2
        if n % 2 == 0:
            return (self.values[mid - 1] + self.values[mid]) / 2.0
        return self.values[mid]


def create_safe_connection(db_path: str, uri=False, logger=None):
    """
    Create a SQLite connection with safe settings to prevent bus errors.
    """
    conn = None
    try:
        # Use connection WITHOUT autocommit mode to avoid transaction conflicts
        if uri:
            conn = sqlite3.connect(
                db_path, timeout=30, check_same_thread=False, uri=True
            )
        else:
            conn = sqlite3.connect(db_path, timeout=30, check_same_thread=False)

        # Set PRAGMA settings BEFORE any transactions start
        # These must be set outside of transactions
        pragmas_outside_transaction = [
            ("journal_mode", "WAL"),  # Better concurrency
            ("synchronous", "NORMAL"),  # Good balance of safety/performance
            ("busy_timeout", "60000"),  # 60s timeout for busy databases
        ]

        # These can be set anytime
        pragmas_anytime = [
            ("cache_size", "-2000"),  # Memory cache
            ("temp_store", "MEMORY"),  # Store temp tables in memory
            ("foreign_keys", "ON"),  # Enable foreign key constraints
        ]

        # Set critical pragmas first (outside transaction)
        for pragma, value in pragmas_outside_transaction:
            try:
                conn.execute(f"PRAGMA {pragma}={value};")
            except Exception as e:
                if logger:
                    logger.warning(f"Could not set PRAGMA {pragma}: {e}")
        conn.commit()  # Ensure pragmas are applied

        # Set other pragmas
        for pragma, value in pragmas_anytime:
            try:
                conn.execute(f"PRAGMA {pragma}={value};")
            except Exception as e:
                if logger:
                    logger.warning(f"Could not set PRAGMA {pragma}: {e}")

        # Register custom aggregate functions
        conn.create_aggregate("MEDIAN", 1, MedianAggregate)

        return conn

    except Exception as e:
        if conn:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        if logger:
            logger.error(f"Failed to create safe connection: {e}")
        raise


# =============================================================================
# DATABASE UTILITIES
# =============================================================================


def _get_table_columns(cursor: sqlite3.Cursor, table: str) -> list:
    """Return the list of column names for a given table."""
    table = validate_sql_identifier(table)
    cursor.execute(f"PRAGMA table_info({table});")
    return [row[1] for row in cursor.fetchall()]


def _ensure_column(
    cursor: sqlite3.Cursor, table: str, column: str, col_type: str
) -> None:
    """Add *column* to *table* if it does not already exist."""
    table = validate_sql_identifier(table)
    column = validate_sql_identifier(column)
    if column not in _get_table_columns(cursor, table):
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type};")


# =============================================================================
# QUAKEML DATA EXTRACTION
# =============================================================================


def get_event_agencies_ids(event: Event) -> list:
    """
    Extracts and returns a list of event agency IDs from the comments of a given event.
    Args:
        event (Event): An event object containing comments with potential agency IDs.
    Returns:
        list: A list of agency IDs extracted from the event's comments.
    """
    ids = list()
    for comment in event.comments:
        try:
            info = json.loads(comment.text)
        except (json.JSONDecodeError, TypeError):
            continue

        if "event_ids" in info.keys():
            ids.extend(info["event_ids"])
    return ids


def get_distance_km_info(event: Event) -> float:
    """
    Extracts from the event's comment the distance from preloc to preferred origin in kilometers.
    Args:
        event (Event): An event object containing comments with potential distance information.
    Returns:
        float or None: The distance in kilometers if found, otherwise None.
    """
    dist_km = None
    for comment in event.comments:
        try:
            info = json.loads(comment.text)
        except (json.JSONDecodeError, TypeError):
            continue
        if "preloc_distance_km" in info.keys():
            dist_km = info["preloc_distance_km"]
            break
    return dist_km


def get_scatter_volume(origin: Origin) -> float:
    """
    Extracts from the origin's comment the scatter volume.

    Args:
        origin (Origin): An origin object containing comments with potential scatter volume information.
    Returns:
        float or None: The scatter volume if found, otherwise None.
    """
    scatter_volume = None
    for comment in origin.comments:
        try:
            info = json.loads(comment.text)
        except (json.JSONDecodeError, TypeError):
            continue
        if "scatter_volume" in info.keys():
            scatter_volume = info["scatter_volume"]
            break
    return scatter_volume


def get_expectation_localization(origin: Origin) -> Tuple[float, float, float]:
    """
    Extracts from the origin's comment the expectation localization.

    Args:
        origin (Origin): An origin object containing comments with potential expectation localization information.
    Returns:
        Tuple[float, float, float] or None: The expectation localization if found, otherwise None.
    """
    expectation_latitude = None
    expectation_longitude = None
    expectation_depth = None
    for comment in origin.comments:
        try:
            info = json.loads(comment.text)
        except (json.JSONDecodeError, TypeError):
            continue

        data = info.get("expectation")
        if data:
            expectation_latitude = data.get("latitude")
            expectation_longitude = data.get("longitude")
            depth = data.get("depth")
            expectation_depth = depth * 1000.0 if depth is not None else None
            break
    return expectation_latitude, expectation_longitude, expectation_depth


def get_max_likelihood_localization(origin: Origin) -> Tuple[float, float, float]:
    """
    Extracts from the origin's comment NonLinLoc's maximum-likelihood hypocenter.

    Only present when the origin itself is the expectation hypocenter
    (LOCHYPOUT SAVE_NLLOC_EXPECTATION).

    Returns:
        Tuple (latitude, longitude, depth in meters), (None, None, None) if not found.
    """
    for comment in origin.comments:
        try:
            info = json.loads(comment.text)
        except (json.JSONDecodeError, TypeError):
            continue
        data = info.get("maximum_likelihood") if isinstance(info, dict) else None
        if data:
            depth = data.get("depth")
            return (
                data.get("latitude"),
                data.get("longitude"),
                depth * 1000.0 if depth is not None else None,
            )
    return None, None, None


def get_reserve_pick_weight(pick) -> Optional[float]:
    """ps_count_weight of a pick consolidated from the dbclust reserve pool.

    Returns None for a regular pick. Reserve picks carry a
    {"reserve_consolidated": true, ..., "ps_count_weight": w} comment
    (0.5 — the historical default — when the weight is missing).
    """
    for comment in pick.comments:
        try:
            info = json.loads(comment.text)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(info, dict) and info.get("reserve_consolidated"):
            return float(info.get("ps_count_weight", 0.5))
    return None


def get_pick_probability(pick):
    """
    Extracts the probability of the pick from the pick's comment.

    Args:
        pick (Pick): A pick object containing comments with potential probability information.

    Returns:
        float or None: The probability if found, otherwise None.
    """
    probability = None
    for comment in pick.comments:
        try:
            info = json.loads(comment.text)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(info, dict):
            continue
        if "probability" in info:
            probability = info["probability"]["value"]
            break
    return probability


def _recompute_event_from_quakeml(compressed_quakeml: bytes) -> dict:
    """
    Decompress and parse a single event's QuakeML, recomputing erh/erz/er_method
    for every origin and uncertainty for every magnitude.

    Runs in a worker process (no DB connection): must only take/return picklable
    primitives, not ObsPy objects.

    Returns:
        dict with "origin_updates": list of (erh, erz, er_method, origin_id) and
        "magnitude_updates": list of (uncertainty, magnitude_id), or an "error" key
        if the QuakeML could not be parsed.
    """
    try:
        quakeml_data = zlib.decompress(compressed_quakeml)
        catalog = read_events(BytesIO(quakeml_data))
    except Exception as e:
        return {"origin_updates": [], "magnitude_updates": [], "error": str(e)}

    origin_updates = []
    magnitude_updates = []
    for event in catalog:
        for origin in event.origins:
            erh, erz, er_method = get_erh_erz(origin)
            origin_updates.append((erh, erz, er_method, origin.resource_id.id))
        for magnitude in event.magnitudes:
            uncertainty = (
                magnitude.mag_errors.uncertainty if magnitude.mag_errors else None
            )
            magnitude_updates.append((uncertainty, magnitude.resource_id.id))

    return {"origin_updates": origin_updates, "magnitude_updates": magnitude_updates}


def recompute_erh_erz_and_mag_uncertainty(
    conn: sqlite3.Connection, max_workers: Optional[int] = None, chunk_size: int = 2000
) -> None:
    """
    Recompute origins.erh/erz/er_method and magnitudes.uncertainty for every event
    by reparsing the QuakeML stored in the `quakeml` table.

    This is only needed for columns whose source data (origin.comments,
    origin.origin_uncertainty, origin.*_errors, magnitude.mag_errors) is not stored
    in any relational table, unlike num_stations_*/P_count/S_count which can be
    recomputed from arrivals/picks alone (see recompute_station_and_phase_counts).

    Parsing QuakeML is CPU-bound, so it is parallelized across worker processes.
    All SQLite writes happen on the single connection passed in, from the calling
    process only, to avoid concurrent writers on the same database file.
    """
    logger.info("Recomputing erh/erz and magnitude uncertainty from QuakeML...")
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM quakeml")
    (total,) = cursor.fetchone()

    error_count = 0
    skipped_count = 0  # events imported without --enable-quakeml (data IS NULL)
    update_batch_size = 5000
    pending_origin_updates = []
    pending_magnitude_updates = []

    def flush():
        if pending_origin_updates:
            cursor.executemany(
                "UPDATE origins SET erh = ?, erz = ?, er_method = ? WHERE id = ?",
                pending_origin_updates,
            )
            pending_origin_updates.clear()
        if pending_magnitude_updates:
            cursor.executemany(
                "UPDATE magnitudes SET uncertainty = ? WHERE id = ?",
                pending_magnitude_updates,
            )
            pending_magnitude_updates.clear()
        conn.commit()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        with tqdm(total=total, desc="Recomputing from QuakeML", unit="event") as pbar:
            offset = 0
            while True:
                cursor.execute(
                    "SELECT event_id, data FROM quakeml LIMIT ? OFFSET ?",
                    (chunk_size, offset),
                )
                rows = cursor.fetchall()
                if not rows:
                    break
                offset += chunk_size

                futures = {
                    executor.submit(_recompute_event_from_quakeml, data): event_id
                    for event_id, data in rows
                    if data is not None
                }
                skipped = len(rows) - len(futures)
                skipped_count += skipped
                pbar.update(skipped)
                for future in as_completed(futures):
                    event_id = futures[future]
                    result = future.result()
                    if result.get("error"):
                        error_count += 1
                        logger.error(
                            f"Could not recompute event {event_id} from QuakeML: {result['error']}"
                        )
                        pbar.update(1)
                        continue

                    pending_origin_updates.extend(result["origin_updates"])
                    pending_magnitude_updates.extend(result["magnitude_updates"])
                    if (
                        len(pending_origin_updates) + len(pending_magnitude_updates)
                        >= update_batch_size
                    ):
                        flush()
                    pbar.update(1)

    flush()
    logger.info(
        f"erh/erz/magnitude uncertainty recomputation completed "
        f"({total - error_count - skipped_count} events processed, "
        f"{error_count} errors, {skipped_count} without stored QuakeML)"
    )
    if skipped_count:
        logger.warning(
            f"{skipped_count}/{total} events have no stored QuakeML (imported "
            "without --enable-quakeml): their erh/erz/uncertainty were not recomputed."
        )


def get_relabel_info(
    arrival: Arrival,
) -> Tuple[Optional[str], Optional[str], Optional[float], Dict[str, float]]:
    """Extract relabeling information from an Arrival object.

    Args:
        arrival: An Arrival object containing the information.

    Returns:
        A tuple (action, previous_phase, evaluation_score, scores)

    Examples:
        >>> arrival = Arrival()
        >>> arrival.comments = [Comment(text='{"relabel": {"prev_phase": "P", "action": "score too low", "eval_score": "1.0024", "scores": {"Pg": "0.5006", "Sg": "0.4994"}}}')]
        >>> get_relabel_info(arrival)
        ('score too low', 'P', 1.0024, {'Pg': 0.5006, 'Sg': 0.4994})
    """
    if not arrival or not hasattr(arrival, "comments"):
        return None, None, None, {}

    for comment in arrival.comments:
        try:
            relabel_data = json.loads(comment.text)
            if isinstance(relabel_data, dict) and "relabel" in relabel_data:
                relabel_info = relabel_data["relabel"]

                action = relabel_info.get("action")
                previous_phase = relabel_info.get("prev_phase")
                evaluation_score = (
                    float(relabel_info["eval_score"])
                    if "eval_score" in relabel_info
                    else None
                )
                scores = {
                    k: float(v) for k, v in relabel_info.get("scores", {}).items()
                }
                return action, previous_phase, evaluation_score, scores

        except (json.JSONDecodeError, TypeError, ValueError) as e:
            continue

    return None, None, None, {}


def _picks_by_id(event: Event) -> Dict[str, Pick]:
    """Map pick resource id -> pick (first one wins, as a linear search would)."""
    picks = {}
    for p in event.picks:
        picks.setdefault(p.resource_id.id, p)
    return picks


def _pick_of(picks_by_id: Dict[str, Pick], arrival) -> Optional[Pick]:
    """Pick referenced by an arrival, or None."""
    return picks_by_id.get(arrival.pick_id.id) if arrival.pick_id else None


def phase_count(event: Event, origin: Origin, phase_type: str) -> int:
    """
    Count the number of used phases of a given type in an origin.

    Only counts phases with time_weight > 0 (i.e., phases actually used
    in the localization, not rejected ones).

    Parameters:
        event (Event): The event containing picks.
        origin (Origin): The origin.
        phase_type (str): The phase type "P" or "S".

    Returns:
        int: The number of used phases of the given type.
    """
    count = 0
    picks_by_id = _picks_by_id(event)
    for arrival in origin.arrivals:
        # Skip phases not used in localization (weight = 0 or missing)
        if not hasattr(arrival, "time_weight") or arrival.time_weight == 0:
            continue

        pick = _pick_of(picks_by_id, arrival)
        if pick is None:
            logger.error(
                f"Pick not found for arrival {arrival.resource_id.id} in event {event.resource_id.id}"
            )
            logger.debug(f"  event: {event.resource_id.id}")
            logger.debug(f"  origin: {origin.resource_id.id}")
            logger.debug(f"  arrival: {arrival.resource_id.id}")
            continue

        if pick.phase_hint and phase_type in pick.phase_hint.upper():
            count += 1

    return count


def compute_used_phase_count(origin: Origin) -> int:
    """
    Count the number of phases actually used in localization.

    Only counts arrivals with time_weight > 0 (i.e., phases actually used
    in the localization, not rejected ones).

    Parameters:
        origin (Origin): The origin containing arrivals.

    Returns:
        int: The number of used phases.
    """
    return sum(
        1
        for arrival in origin.arrivals
        if arrival.time_weight is not None and arrival.time_weight != 0
    )


def compute_used_station_count(event: Event, origin: Origin) -> int:
    """
    Count the number of unique stations actually used in localization.

    Only counts stations from arrivals with time_weight > 0.

    Parameters:
        event (Event): The event containing picks.
        origin (Origin): The origin containing arrivals.

    Returns:
        int: The number of unique stations used.
    """
    weighted_stations = set()
    picks_by_id = _picks_by_id(event)
    for arrival in origin.arrivals:
        if arrival.time_weight is None or arrival.time_weight == 0:
            continue
        if arrival.pick_id:
            pick = _pick_of(picks_by_id, arrival)
            if pick and pick.waveform_id:
                station_code = (
                    f"{pick.waveform_id.network_code}.{pick.waveform_id.station_code}"
                )
                weighted_stations.add(station_code)
    return len(weighted_stations)


def compute_ps_ratio(event: Event, origin: Origin) -> float:
    """
    Compute the ratio of stations with both P and S used phases
    over the total number of stations with at least one used phase.

    Only considers arrivals with time_weight not None and != 0.

    Parameters:
        event (Event): The event containing picks.
        origin (Origin): The origin containing arrivals.

    Returns:
        float: The PS ratio (0.0 to 1.0), or None if no used station.
    """
    ps_ratio, _, _ = compute_ps_ratio_and_station_score(event, origin)
    return ps_ratio


def compute_ps_ratio_and_station_score(
    event: Event, origin: Origin
) -> Tuple[Optional[float], float, int]:
    """
    Compute ps_ratio, station_score, and ps_station_count in a single pass over arrivals.

    Returns:
        Tuple[Optional[float], float, int]: (ps_ratio, station_score, ps_station_count)
    """
    station_phases = defaultdict(set)
    reserve_weights = {}
    picks_by_id = _picks_by_id(event)
    for arrival in origin.arrivals:
        if arrival.time_weight is None or arrival.time_weight == 0:
            continue
        pick = _pick_of(picks_by_id, arrival)
        if pick is None or pick.waveform_id is None:
            continue
        station_code = (
            f"{pick.waveform_id.network_code}.{pick.waveform_id.station_code}"
        )
        phase = arrival.phase.lower() if arrival.phase else ""
        if phase.startswith("p"):
            station_phases[station_code].add("P")
        elif phase.startswith("s"):
            station_phases[station_code].add("S")
            weight = get_reserve_pick_weight(pick)
            if weight is not None:
                reserve_weights[station_code] = weight

    ps_ratio, station_score, stations_with_both = _score_station_phases(
        station_phases, reserve_weights
    )
    return ps_ratio, station_score, stations_with_both


def _score_station_phases(station_phases: dict, reserve_weights: dict) -> Tuple:
    """(ps_ratio, station_score, ps_station_count) from per-station phase sets.

    station_score: P+S=2.0, P only=1.0, S only=0.5. A P+S pair whose S was
    consolidated from the reserve pool (dbclust reserve_pick) counts
    1.0 + w in station_score and w in ps_station_count, w being the
    ps_count_weight used by the run — same values as the pipeline's gate
    (NllLoc._compute_ps_ratio / get_origin_station_score).
    """
    total_stations = len(station_phases)
    station_score = 0.0
    stations_with_both = 0
    for station_code, phases in station_phases.items():
        has_p = "P" in phases
        has_s = "S" in phases
        if has_p and has_s:
            weight = reserve_weights.get(station_code)
            if weight is not None:
                station_score += 1.0 + weight
                stations_with_both += weight
            else:
                station_score += 2.0
                stations_with_both += 1
        elif has_p:
            station_score += 1.0
        elif has_s:
            station_score += 0.5

    ps_ratio = stations_with_both / total_stations if total_stations > 0 else None
    return ps_ratio, station_score, stations_with_both


# -----------------------------------------------------------------------------
# Data Utilities
# -----------------------------------------------------------------------------


def compress_quakeml_data(catalog: Catalog, format: str = "QUAKEML"):
    """
    Compresses a QuakeML catalog using zlib compression.

    Parameters:
        catalog (Catalog): The QuakeML catalog to be compressed.
        format (str): The format of the catalog, default is "QUAKEML".

    Returns:
        bytes: The compressed catalog data.
    """
    buffer = BytesIO()
    catalog.write(buffer, format=format)
    raw_quakeml = buffer.getvalue()
    buffer.close()
    compressed_data = zlib.compress(raw_quakeml)
    return compressed_data


def to_datetime(utc_datetime: UTCDateTime) -> datetime:
    """
    Convert a UTCDateTime object to a datetime object.

    Parameters:
        utc_datetime (UTCDateTime or datetime): The input object to be converted.

    Returns:
        datetime:
            converted datetime object if the input is a UTCDateTime object,
            otherwise returns the input as is.
    """
    return (
        utc_datetime.datetime if isinstance(utc_datetime, UTCDateTime) else utc_datetime
    )


def execute_with_retry(conn, operation, retries=10, delay=0.5):
    """Execute an operation with retry logic in case of database lock.

    A failed attempt is undone before the next one, so a lock hit halfway
    through a multi-statement operation does not replay the statements that
    already succeeded (IntegrityError, event counted as a duplicate). Inside
    an open transaction the attempt runs in its own savepoint; otherwise the
    implicit transaction it opened is rolled back.
    """
    attempts = 0
    while attempts < retries:
        in_transaction = conn.in_transaction
        if in_transaction:
            conn.execute("SAVEPOINT sp_retry;")
        try:
            operation()
            if in_transaction:
                conn.execute("RELEASE SAVEPOINT sp_retry;")
            return
        except Exception as e:
            locked = isinstance(e, sqlite3.OperationalError) and "locked" in str(e)
            if in_transaction:
                # Undo this attempt and close its savepoint whatever the
                # error; the caller's own savepoint handling is unchanged.
                conn.execute("ROLLBACK TO SAVEPOINT sp_retry;")
                conn.execute("RELEASE SAVEPOINT sp_retry;")
            elif locked and conn.in_transaction:
                conn.rollback()
            if not locked:
                raise
            attempts += 1
            # Add random jitter to avoid synchronized retries
            jitter = random.uniform(0, delay)
            time.sleep(delay + jitter)
    raise sqlite3.OperationalError("Database is locked after multiple attempts")


# =============================================================================
# DATA INSERTION (QuakeML -> SQLite)
# =============================================================================


def repair_origin_quality(origin: Origin, event: Event) -> None:
    """Reconstruct missing OriginQuality from arrival data.

    Args:
        origin: Origin with missing quality.
        event: Parent event (used for station count via picks).
    """
    arrivals = origin.arrivals
    if not arrivals:
        logger.warning(
            f"Cannot repair quality for origin '{origin.resource_id.id}': no arrivals."
        )
        origin.quality = OriginQuality()
        return

    # Distances
    distances = [a.distance for a in arrivals if a.distance is not None]
    azimuths = [a.azimuth for a in arrivals if a.azimuth is not None]
    residuals = [
        a.time_residual
        for a in arrivals
        if a.time_residual is not None and a.time_weight and a.time_weight > 0
    ]

    quality = OriginQuality()

    if distances:
        quality.minimum_distance = min(distances)
        quality.maximum_distance = max(distances)
        quality.median_distance = float(np.median(distances))

    if azimuths:
        quality.azimuthal_gap = compute_azimuthal_gap(azimuths)
        quality.secondary_azimuthal_gap = compute_secondary_azimuthal_gap(azimuths)

    if residuals:
        quality.standard_error = float(
            np.round(np.sqrt(np.mean(np.array(residuals) ** 2)), 3)
        )

    quality.used_phase_count = compute_used_phase_count(origin)
    quality.used_station_count = compute_used_station_count(event, origin)
    quality.associated_phase_count = len(arrivals)

    origin.quality = quality
    logger.warning(
        f"Repaired missing quality for origin '{origin.resource_id.id}' "
        f"in event '{event.resource_id.id}' from {len(arrivals)} arrivals."
    )


def inject_event(
    conn: sqlite3.Connection,
    event: Event,
    quakeml: str,
    fix_quality: bool = False,
    ignore_missing_picks: bool = False,
) -> None:
    """
    Injects an earthquake event and its related data into a SpatiaLite-enabled SQLite database.

    Parameters:
        conn (sqlite3.Connection): The SQLite database connection object.
        event (Event): The earthquake event containing event details.
        quakeml (str): The QuakeML XML string representing the event.
        fix_quality (bool): If True, repair missing origin quality from arrival data.
        ignore_missing_picks (bool): If True, remove arrivals with missing picks instead of rejecting.

    Raises:
        ValueError: If the event is malformed and cannot be fixed.
        Exception: If any database operation fails.
    """
    # Validate and optionally fix event before any insertion
    pick_ids = {p.resource_id.id for p in event.picks}
    for origin in event.origins:
        # Would otherwise fail later in ST_GeomFromText('POINT(None None)')
        # with an OperationalError that aborts the import of the whole file.
        if origin.latitude is None or origin.longitude is None:
            raise ValueError(
                f"Malformed QuakeML: origin '{origin.resource_id.id}' "
                f"has no coordinates (latitude/longitude is None)"
            )
        if origin.quality is None:
            if fix_quality:
                repair_origin_quality(origin, event)
            else:
                raise ValueError(
                    f"Malformed QuakeML: origin '{origin.resource_id.id}' "
                    f"has no quality information (origin.quality is None)"
                )

        bad_arrivals = [
            a for a in origin.arrivals if a.pick_id and a.pick_id.id not in pick_ids
        ]
        if bad_arrivals:
            if ignore_missing_picks:
                for a in bad_arrivals:
                    logger.warning(
                        f"Event '{event.resource_id.id}': removing arrival referencing "
                        f"missing pick '{a.pick_id.id}' in origin '{origin.resource_id.id}'."
                    )
                origin.arrivals = [
                    a
                    for a in origin.arrivals
                    if not a.pick_id or a.pick_id.id in pick_ids
                ]
            else:
                raise ValueError(
                    f"Malformed QuakeML: arrival in origin '{origin.resource_id.id}' "
                    f"references missing pick '{bad_arrivals[0].pick_id.id}'"
                )

    def insert_event_data():
        logger.debug(f"Inserting event {event.resource_id.id}.")

        # Insert full QuakeML data
        logger.debug(f"Inserting QuakeML data for event {event.resource_id.id}.")

        conn.execute(
            """
            INSERT INTO quakeml (event_id, data)
            VALUES (?, ?)
            """,
            (event.resource_id.id, quakeml),
        )

        # Insert event metadata
        all_agencies_ids = get_event_agencies_ids(event)
        agencies_list_str = json.dumps(all_agencies_ids)
        logger.debug(f"Agencies list: {agencies_list_str}")

        conn.execute(
            """
            INSERT INTO events (event_id, event_type, dist_km_from_preloc, nb_agencies, agencies_list, nb_origins, nb_magnitudes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.resource_id.id,
                event.event_type,
                get_distance_km_info(event),
                len(all_agencies_ids),
                agencies_list_str,
                len(event.origins),
                len(event.magnitudes),
            ),
        )

        # Deduplicate origins by resource_id (some QuakeML files contain duplicate origins)
        seen_origin_ids = set()
        unique_origins = []
        for origin in event.origins:
            if origin.resource_id.id not in seen_origin_ids:
                seen_origin_ids.add(origin.resource_id.id)
                unique_origins.append(origin)
            else:
                logger.warning(
                    f"Duplicate origin {origin.resource_id.id} "
                    f"in event {event.resource_id.id}, skipping."
                )

        # Insert origins (track which ones were actually inserted)
        logger.debug(f"Inserting origins for event {event.resource_id.id}.")
        inserted_origins = []
        for origin in unique_origins:
            if insert_origin(conn, origin, event):
                inserted_origins.append(origin)

        # Insert picks
        logger.debug(f"Inserting picks for event {event.resource_id.id}.")
        for pick in event.picks:
            agency_id = (
                pick.creation_info.agency_id
                if pick.creation_info and hasattr(pick.creation_info, "agency_id")
                else None
            )
            source_event_id = (
                pick.creation_info.author
                if pick.creation_info and hasattr(pick.creation_info, "author")
                else None
            )
            method_id = (
                pick.method_id.id
                if pick.method_id and hasattr(pick.method_id, "id")
                else None
            )
            # Keep only the last component of a URI method_id (e.g. "PHASENET")
            if method_id and "/" in method_id:
                method_id = method_id.rsplit("/", 1)[-1]
            probability = get_pick_probability(pick)

            inserted = conn.execute(
                """
                INSERT OR IGNORE INTO picks (
                    id, event_id, station_name, location_code, channel_code,
                    pick_time, uncertainty, evaluation_mode, phase_hint, agency_id,
                    source_event_id, probability, method_id, reserve_weight)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pick.resource_id.id,
                    event.resource_id.id,
                    f"{pick.waveform_id.network_code}.{pick.waveform_id.station_code}",
                    pick.waveform_id.location_code or "",
                    pick.waveform_id.channel_code or "",
                    to_datetime(pick.time),
                    pick.time_errors.uncertainty if pick.time_errors else None,
                    pick.evaluation_mode,
                    pick.phase_hint,
                    agency_id,
                    source_event_id,
                    probability,
                    method_id,
                    get_reserve_pick_weight(pick),
                ),
            ).rowcount
            if inserted == 0:
                # DBClust pick ids embed their event id, so a kept row of
                # another event only comes from external QuakeML reusing a
                # pick id: this event's arrivals then point to that event's
                # pick (audit 2026-12-12, #14). Same-event duplicates are
                # harmless and logged by remove_duplicate_picks.
                owner = conn.execute(
                    "SELECT event_id FROM picks WHERE id = ?", (pick.resource_id.id,)
                ).fetchone()
                if owner and owner[0] != event.resource_id.id:
                    logger.warning(
                        f"Pick {pick.resource_id.id} of event {event.resource_id.id} "
                        f"not inserted: the id already belongs to event {owner[0]}; "
                        f"this event's arrivals will point to that pick"
                    )

        # Insert arrivals for each origin
        logger.debug(f"Inserting arrivals for event {event.resource_id.id}.")
        picks_by_id = _picks_by_id(event)
        for origin in inserted_origins:
            insert_arrivals(conn, origin)

            # Compute median pick probabilities for this origin (in Python)
            probs_p = []
            probs_s = []
            probs_all = []
            for arrival in origin.arrivals:
                if not arrival.pick_id:
                    continue
                pick = _pick_of(picks_by_id, arrival)
                if pick is None:
                    continue
                # Use pick probability if available, otherwise fallback
                pick_prob = get_pick_probability(pick)
                prob = (
                    1.0
                    if pick.evaluation_mode == "manual"
                    else (pick_prob if pick_prob is not None else 0.0)
                )
                probs_all.append(prob)
                phase_hint = pick.phase_hint or ""
                if phase_hint.upper().startswith("P"):
                    probs_p.append(prob)
                elif phase_hint.upper().startswith("S"):
                    probs_s.append(prob)

            median_prob_p = float(np.median(probs_p)) if probs_p else 0.0
            median_prob_s = float(np.median(probs_s)) if probs_s else 0.0
            median_prob_total = float(np.median(probs_all)) if probs_all else 0.0

            conn.execute(
                "UPDATE origins SET median_prob_p = ?, median_prob_s = ?, median_prob_total = ? WHERE id = ?",
                (
                    median_prob_p,
                    median_prob_s,
                    median_prob_total,
                    origin.resource_id.id,
                ),
            )

        # Insert magnitudes
        logger.debug(f"Inserting magnitudes for event {event.resource_id.id}.")
        inserted_origin_ids = {o.resource_id.id for o in inserted_origins}
        insert_magnitudes(conn, event, inserted_origin_ids)
        insert_station_magnitudes(conn, event, inserted_origin_ids)

        logger.debug(f"Event {event.resource_id.id} successfully inserted.")

    try:
        execute_with_retry(conn, insert_event_data)
    except Exception as e:
        logger.error(f"Failed to insert event {event.resource_id.id}: {e}")
        raise


def insert_origin(conn: sqlite3.Connection, origin: Origin, event: Event) -> bool:
    """Inserts an origin into the database.

    Returns:
        bool: True if the origin was inserted, False if it was skipped.
    """
    quality = origin.quality
    if quality is None:
        logger.warning(
            f"Origin '{origin.resource_id.id}' in event '{event.resource_id.id}' "
            f"has no quality information (origin.quality is None). "
            f"This origin and its arrivals will be skipped."
        )
        return False
    rms = getattr(quality, "standard_error", None)
    P_count = phase_count(event, origin, "P")
    S_count = phase_count(event, origin, "S")
    erh, erz, err_method = get_erh_erz(origin)

    # Recalculate used_phase_count and used_station_count from arrivals with non-zero weight
    # This is more reliable than using quality.used_phase_count/used_station_count
    used_phase_count = compute_used_phase_count(origin)
    used_station_count = compute_used_station_count(event, origin)

    # Some origins may not have arrivals fully populated
    valid_arrivals = [
        arrival
        for arrival in origin.arrivals
        if arrival.time_weight
        and hasattr(arrival, "distance")
        and arrival.distance is not None
    ]

    if valid_arrivals:
        picks_by_id = _picks_by_id(event)
        stations_10km = set()
        stations_30km = set()
        stations_150km = set()
        for arrival in valid_arrivals:
            pick = _pick_of(picks_by_id, arrival)
            if pick is None or pick.waveform_id is None:
                continue
            station_id = (
                f"{pick.waveform_id.network_code}.{pick.waveform_id.station_code}"
            )
            distance_km = arrival.distance * KM_PER_DEGREE
            if distance_km <= 10:
                stations_10km.add(station_id)
            if distance_km <= 30:
                stations_30km.add(station_id)
            if distance_km <= 150:
                stations_150km.add(station_id)
        num_stations_10km = len(stations_10km)
        num_stations_30km = len(stations_30km)
        num_stations_150km = len(stations_150km)
    else:
        num_stations_10km = None
        num_stations_30km = None
        num_stations_150km = None

    scatter_volume = get_scatter_volume(origin)
    expectation_latitude, expectation_longitude, expectation_depth = (
        get_expectation_localization(origin)
    )

    # NonLinLoc maximum-likelihood hypocenter: the origin itself, unless the
    # origin is the expectation (LOCHYPOUT SAVE_NLLOC_EXPECTATION), in which
    # case NonLinLoc reports it separately. Comparing it (not the origin) with
    # the expectation keeps dloch/dz meaningful in both modes.
    max_like_latitude, max_like_longitude, max_like_depth = (
        get_max_likelihood_localization(origin)
    )
    ml_latitude = max_like_latitude if max_like_latitude is not None else origin.latitude
    ml_longitude = max_like_longitude if max_like_longitude is not None else origin.longitude
    ml_depth = max_like_depth if max_like_depth is not None else origin.depth

    # distance in km between the horizontal coordinates of the maximum
    # likelihood and the expectation coordinates
    if expectation_latitude is not None and expectation_longitude is not None:
        dloch = geodesic_distance_km(
            ml_latitude,
            ml_longitude,
            expectation_latitude,
            expectation_longitude,
        )
    else:
        dloch = None

    # distance in km between the depth of the maximum likelihood and the
    # expectation depth
    dz = (
        abs(ml_depth - expectation_depth) / 1000.0
        if expectation_depth is not None and ml_depth is not None
        else None
    )

    # 3D distance in km between the origin hypocenter and the expectation hypocenter
    dloc_hypo = (
        math.sqrt(dloch**2 + dz**2) if dloch is not None and dz is not None else None
    )

    # Strip only the SMI prefix (the single "/" in "smi:local/...") so
    # external origins keep their short name (e.g. "LOCSAT") and dbclust
    # origins keep the full "NonLinLoc+<method>+<type>" identity.
    origin_method_id = getattr(getattr(origin, "method_id", None), "id", "unknown")
    if isinstance(origin_method_id, str) and "/" in origin_method_id:
        origin_method_id = origin_method_id.rsplit("/", 1)[-1]

    earth_model_id = getattr(getattr(origin, "earth_model_id", None), "id", "unknown")
    if isinstance(earth_model_id, str) and "/" in earth_model_id:
        earth_model_id = earth_model_id.rsplit("/", 1)[-1]

    # GT5 score will be computed by the compute_gt5_score function when called with --gt5
    gt5_status = None
    delta_U = None

    # Gallacher GT5 score (cpq + gallacher_gt5_status) computed at injection time
    cpq = None
    gallacher_gt5_status = None
    try:
        gallacher_gt5_bool, gallacher_details = compute_gallacher_gt5_score_obspy(origin)
        cpq = gallacher_details.get("cpq")
        gallacher_gt5_status = gallacher_gt5_bool
    except Exception as e:
        logger.debug(f"Could not compute Gallacher GT5 score for origin {origin.resource_id.id}: {e}")

    # Ratio of stations with both P and S used phases over total used stations
    # Also compute station_score and ps_station_count in the same pass to avoid redundant iteration
    ps_ratio, station_score, ps_station_count = compute_ps_ratio_and_station_score(event, origin)

    # Use azimuthal gaps from quality object
    azimuthal_gap = quality.azimuthal_gap
    secondary_azimuthal_gap = quality.secondary_azimuthal_gap

    # compute Michele et al. quality factor
    try:
        quality_factor, quality_class = classify_Michele_mod2(
            rms,
            erh,
            erz,
            used_phase_count,
            quality.minimum_distance,
            quality.median_distance,
            azimuthal_gap,
            secondary_azimuthal_gap,
            scatter_volume,
            dloch,
            dz,
        )
    except Exception as e:
        logger.debug(f"Error classifying Michele mod: {e}")
        quality_factor = None
        quality_class = None

    conn.execute(
        """
        INSERT INTO origins (
            id, event_id, time, time_errors,
            latitude, longitude, depth, depth_type,
            rms, erh, erz, er_method,
            method_id,
            earth_model_id,
            used_station_count, used_phase_count, P_count, S_count,
            minimum_distance, maximum_distance, median_distance,
            azimuthal_gap, secondary_azimuthal_gap,
            expectation_latitude, expectation_longitude, expectation_depth,
            scatter_volume,
            quality, quality_factor,
            num_stations_10km,
            num_stations_30km,
            num_stations_150km,
            delta_U,
            gt5_status,
            cpq,
            gallacher_gt5_status,
            evaluation_mode, preferred, ps_ratio, ps_station_count, station_score,
            nll_epicenters_diff_km, nll_hypocenters_diff_km,
            max_likelihood_latitude, max_likelihood_longitude, max_likelihood_depth,
            geometry
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?,
            ?, ?, ?,
            ST_GeomFromText(?, 4326)
        )
        """,
        (
            origin.resource_id.id,
            event.resource_id.id,
            to_datetime(origin.time),
            origin.time_errors.uncertainty if origin.time_errors else None,
            origin.latitude,
            origin.longitude,
            origin.depth,
            origin.depth_type,
            rms,
            erh,
            erz,
            err_method,
            origin_method_id,
            earth_model_id,
            used_station_count,
            used_phase_count,
            P_count,
            S_count,
            quality.minimum_distance,
            quality.maximum_distance,
            quality.median_distance,
            azimuthal_gap,
            secondary_azimuthal_gap,
            expectation_latitude,
            expectation_longitude,
            expectation_depth,
            scatter_volume,
            quality_class,
            quality_factor,
            num_stations_10km,
            num_stations_30km,
            num_stations_150km,
            delta_U,
            None if gt5_status is None else (1 if gt5_status else 0),
            cpq,
            None if gallacher_gt5_status is None else (1 if gallacher_gt5_status else 0),
            origin.evaluation_mode,
            (
                1
                if event.preferred_origin()
                and origin.resource_id.id == event.preferred_origin().resource_id.id
                else 0
            ),
            ps_ratio,
            ps_station_count,
            station_score,
            dloch,
            dloc_hypo,
            max_like_latitude,
            max_like_longitude,
            max_like_depth,
            f"POINT({origin.longitude} {origin.latitude})",
        ),
    )
    logger.debug(f"Origin {origin.resource_id.id} inserted.")
    return True


def insert_magnitudes(
    conn: sqlite3.Connection, event: Event, inserted_origin_ids: Optional[set] = None
) -> None:
    """Inserts all magnitudes into the database."""
    for magnitude in event.magnitudes:
        # Only reference origin_id if it was actually inserted in the database
        origin_id = magnitude.origin_id.id if magnitude.origin_id else None
        if origin_id and inserted_origin_ids and origin_id not in inserted_origin_ids:
            logger.warning(
                f"Magnitude {magnitude.resource_id.id} references unknown origin {origin_id}, "
                f"setting origin_id to None."
            )
            origin_id = None

        conn.execute(
            """
            INSERT INTO magnitudes (id, origin_id, event_id, magnitude, uncertainty, station_count, magnitude_type, evaluation_mode, method_id, preferred)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                magnitude.resource_id.id,
                origin_id,
                event.resource_id.id,
                magnitude.mag,
                magnitude.mag_errors.uncertainty if magnitude.mag_errors else None,
                magnitude.station_count,
                magnitude.magnitude_type,
                magnitude.evaluation_mode,
                magnitude.method_id.id if magnitude.method_id else None,
                (
                    1
                    if event.preferred_magnitude()
                    and magnitude.resource_id.id
                    == event.preferred_magnitude().resource_id.id
                    else 0
                ),
            ),
        )
        insert_station_magnitude_contributions(conn, magnitude)
        logger.debug(f"Magnitude {magnitude.resource_id.id} inserted.")


def insert_station_magnitudes(
    conn: sqlite3.Connection, event: Event, inserted_origin_ids: Optional[set] = None
) -> None:
    """Inserts all station magnitudes into the database."""
    for station_magnitude in event.station_magnitudes:
        # Handle empty origin_id: use None instead of empty string to avoid FK constraint failure
        origin_id = None
        if station_magnitude.origin_id and station_magnitude.origin_id.id:
            origin_id = station_magnitude.origin_id.id

        # Only reference origin_id if it was actually inserted in the database
        if origin_id and inserted_origin_ids and origin_id not in inserted_origin_ids:
            logger.warning(
                f"Station magnitude {station_magnitude.resource_id.id} references unknown origin {origin_id}, "
                f"setting origin_id to None."
            )
            origin_id = None

        conn.execute(
            """
            INSERT OR IGNORE INTO station_magnitudes (id, origin_id, magnitude, uncertainty, magnitude_type, method_id, waveform_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                station_magnitude.resource_id.id,
                origin_id,
                station_magnitude.mag,
                (
                    station_magnitude.mag_errors.uncertainty
                    if station_magnitude.mag_errors
                    else None
                ),
                station_magnitude.station_magnitude_type,
                station_magnitude.method_id.id if station_magnitude.method_id else None,
                (
                    station_magnitude.waveform_id.get_seed_string()
                    if station_magnitude.waveform_id
                    else None
                ),
            ),
        )
        logger.debug(f"Station Magnitude {station_magnitude.resource_id.id} inserted.")


def insert_station_magnitude_contributions(
    conn: sqlite3.Connection, magnitude: Magnitude
) -> None:
    """Inserts all station magnitude contribution for a given magnitude into the database."""

    magnitude_id = magnitude.resource_id.id
    for station_magnitude_contribution in magnitude.station_magnitude_contributions:
        # StationMagnitudeContribution in ObsPy has station_magnitude_id, not resource_id
        if (
            not hasattr(station_magnitude_contribution, "station_magnitude_id")
            or station_magnitude_contribution.station_magnitude_id is None
        ):
            logger.warning(
                f"Station magnitude contribution for magnitude {magnitude_id} has no station_magnitude_id, skipping"
            )
            continue

        # Use station_magnitude_id as the unique identifier
        contribution_id = station_magnitude_contribution.station_magnitude_id.id

        conn.execute(
            """
            INSERT INTO station_magnitude_contributions (id, magnitude_id, residual, weight)
            VALUES (?, ?, ?, ?)
            """,
            (
                contribution_id,
                magnitude_id,
                station_magnitude_contribution.residual,
                station_magnitude_contribution.weight,
            ),
        )
        logger.debug(
            f"Station Magnitude Contribution {contribution_id} "
            f"for magnitude {magnitude_id} inserted."
        )


def insert_arrivals(conn: sqlite3.Connection, origin: Origin) -> None:
    """Inserts arrivals associated with an origin into the database."""
    for arrival in origin.arrivals:
        pick_id = arrival.pick_id.id if arrival.pick_id else None
        action, previous_phase, evaluation_score, scores = get_relabel_info(arrival)
        conn.execute(
            """
            INSERT INTO arrivals (id, origin_id, pick_id, name, time_weight, time_residual,
                takeoff_angle, azimuth, distance,
                relabel_action, relabel_previous_phase, relabel_evaluation_score, relabel_scores)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                arrival.resource_id.id,
                origin.resource_id.id,
                pick_id,
                arrival.phase,
                arrival.time_weight,
                arrival.time_residual,
                arrival.takeoff_angle,
                arrival.azimuth,
                arrival.distance,
                action,
                previous_phase,
                evaluation_score,
                json.dumps(scores),
            ),
        )
        logger.debug(f"Arrival {arrival.resource_id.id} inserted.")


# -----------------------------------------------------------------------------
# QuakeML Export Helpers (used by export functions in DATA EXPORT section)
# -----------------------------------------------------------------------------


def export_sqlite_to_quakeml(
    db_path: str,
    output_file: str,
    event_ids: List[str] = None,
    start_time: str = None,
    end_time: str = None,
) -> None:
    """
    Concatenate multiple QuakeML streams stored in a database into a single XML file,
    minimizing memory usage by writing to the file incrementally.

    Args:
        db_path (str): Path to the SQLite database.
        output_file (str): Path to the output QuakeML file.
        event_ids (List[str], optional): List of event IDs to export. Defaults to None.
        start_time (str, optional): Start time for filtering events. Defaults to None.
        end_time (str, optional): End time for filtering events. Defaults to None.
    """
    # Write to a temp file renamed at the end: an export interrupted by an
    # error never leaves a truncated QuakeML (no closing tags) behind.
    tmp_file = f"{output_file}.{os.getpid()}.tmp"
    n_skipped = 0
    conn = create_safe_connection(db_path, logger=logger)
    try:
        spatialite_loaded = load_spatialite(conn, logger)
        if not spatialite_loaded:
            raise Exception("Failed to load SpatiaLite")

        cursor = conn.cursor()

        with open(tmp_file, "wb") as f:
            # Write the XML declaration and root element for QuakeML
            f.write(b'<?xml version="1.0" encoding="utf-8"?>\n')
            f.write(
                b'<q:quakeml xmlns="http://quakeml.org/xmlns/bed/1.2" xmlns:q="http://quakeml.org/xmlns/quakeml/1.2">\n'
            )
            f.write(b"  <eventParameters>\n")

            # Define the namespace used in the QuakeML XML
            namespaces = {
                "": "http://quakeml.org/xmlns/bed/1.2",  # Default namespace for "quakeml"
            }

            # Iterate over the rows of QuakeML data in the database
            if event_ids:
                # Iterate through event IDs and query the database for each one
                for event_id in event_ids:
                    query = "SELECT data FROM quakeml WHERE event_id = ?;"
                    cursor.execute(query, (event_id,))
                    rows = cursor.fetchall()
                    if not rows:
                        print(f"No data found for event_id: {event_id}")
                    for row in rows:
                        n_skipped += not process_quakeml_row(row, f, namespaces)
            else:
                # If no event_ids are provided, process all data in the table
                # count the number of events
                count_query = (
                    """
                    SELECT COUNT(*) FROM event_coordinates as e WHERE e.time >= ? AND e.time < ?;
                    """
                    if start_time and end_time
                    else "SELECT COUNT(*) FROM quakeml;"
                )
                cursor.execute(
                    count_query, (start_time, end_time) if start_time and end_time else ()
                )
                row = cursor.fetchone()
                count = row[0] if row else 0
                logger.info(f"Processing {count} events from {start_time} to {end_time}")

                query = (
                    """
                    SELECT q.data FROM quakeml q JOIN event_coordinates e ON q.event_id = e.event_id
                    WHERE e.time >= ? AND e.time < ?;
                    """
                    if start_time and end_time
                    else "SELECT q.data FROM quakeml q;"
                )

                for row in cursor.execute(
                    query, (start_time, end_time) if start_time and end_time else ()
                ):
                    n_skipped += not process_quakeml_row(row, f, namespaces)

            # Close the eventParameters tag and the root tag
            f.write(b"  </eventParameters>\n")
            f.write(b"</q:quakeml>\n")

        os.replace(tmp_file, output_file)
    except BaseException:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
        raise
    finally:
        conn.close()

    if n_skipped:
        logger.error(
            f"{n_skipped} QuakeML blob(s) skipped (corrupted or malformed), "
            f"see the errors above"
        )
    logger.info(f"Concatenated QuakeML written to {output_file}")


def process_quakeml_row(row, output_file, namespaces):
    """
    Process a single row of QuakeML data and write events to the output file.

    Args:
        row (tuple): Row containing compressed QuakeML data.
        output_file (file): Open file object to write the events.
        namespaces (dict): XML namespaces to handle in the QuakeML data.

    Returns:
        bool: False if the blob could not be decompressed or parsed (skipped).
    """
    # Each row contains a compressed QuakeML
    compressed_quakeml_data = row[0]
    if compressed_quakeml_data is None:
        return True

    try:
        # Decompress and parse the QuakeML data. A corrupted blob is skipped
        # like a malformed XML: it must not abort the whole export.
        quakeml_data = zlib.decompress(compressed_quakeml_data).decode("utf-8")
        root = ET.fromstring(quakeml_data)

        # Find all <event> elements and process them
        for event in root.findall(".//event", namespaces):
            # Remove any namespace from the event element
            for elem in event.iter():
                if isinstance(elem.tag, str) and elem.tag.startswith("{"):
                    elem.tag = elem.tag.split("}", 1)[1]  # Remove namespace part

            # Write the event directly to the output file
            output_file.write(ET.tostring(event, encoding="utf-8"))

    except (zlib.error, UnicodeDecodeError) as e:
        logger.error(f"Corrupted QuakeML blob skipped: {e}")
        return False
    except ET.ParseError as e:
        logger.error(f"Error parsing QuakeML: {e}")
        return False
    return True


# =============================================================================
# DATABASE SCHEMA MANAGEMENT
# =============================================================================


def create_schema(db_path: str, create_spatial_index: bool = False) -> sqlite3.Connection:
    """
    Create the database schema for a SpatiaLite-enabled SQLite database.

    Args:
        db_path (str): The file path to the SQLite database.
        create_spatial_index (bool): Whether to create a spatial index on the
            geometry column. Disabled by default to avoid segfaults on macOS ARM
            during temp DB creation. Enable only on the final merged database.

    Returns:
        sqlite3.Connection: The connection object to the SQLite database.
    """
    conn = None
    try:
        conn = create_safe_connection(db_path, logger=logger)
        spatialite_loaded = load_spatialite(conn, logger)
        if not spatialite_loaded:
            raise Exception("Failed to load SpatiaLite")

        cursor = conn.cursor()

        # Initialize SpatiaLite metadata if not already initialized
        cursor.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='spatial_ref_sys';"
        )
        row = cursor.fetchone()
        if row is None or row[0] == 0:
            logger.info(f"Initializing SpatiaLite metadata : {db_path}")
            cursor.execute("SELECT InitSpatialMetadata();")

        # Create tables
        create_tables(cursor)

        # Ensure 'geometry' column exists in 'origins' table
        if "geometry" not in _get_table_columns(cursor, "origins"):
            logger.info("Adding 'geometry' column to 'origins' table...")
            cursor.execute(
                "SELECT AddGeometryColumn('origins', 'geometry', 4326, 'POINT', 'XY');"
            )

        # Optionally create spatial index (skip for temp DBs — CreateSpatialIndex
        # can cause segfaults on macOS ARM when called in parallel subprocesses)
        if create_spatial_index:
            cursor.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='idx_origins_geometry';"
            )
            row = cursor.fetchone()
            if row is None or row[0] == 0:
                try:
                    logger.info(
                        "Creating spatial index for 'geometry' column in 'origins' table..."
                    )
                    cursor.execute("SELECT CreateSpatialIndex('origins', 'geometry');")
                except sqlite3.OperationalError as e:
                    logger.error(f"Error creating spatial index: {e}")
        else:
            logger.debug("Skipping spatial index creation (create_spatial_index=False)")

        # Create the event coordinates view
        cursor.execute(EVENT_COORDINATES_VIEW)
        logger.info("Database SpatiaLite schema created successfully.")

        return conn

    except Exception as e:
        logger.error(f"Error creating schema: {e}")
        # The caller never gets the connection: close it here. load_spatialite
        # keeps its own SpatiaLite connection open, so later forks stay safe.
        if conn is not None:
            conn.close()
        raise


def create_tables(cursor: sqlite3.Cursor, create_indexes: bool = False) -> None:
    """
    Create the required tables in the database.

    Args:
        cursor (sqlite3.Cursor): The database cursor.
        create_indexes (bool): If True, also create indexes. Default False for faster bulk inserts.
    """
    logger.info("Creating database tables...")

    try:
        # Begin a transaction to speed up execution
        cursor.execute("BEGIN TRANSACTION;")

        # Table creation SQL
        tables_sql = [
            """
            CREATE TABLE IF NOT EXISTS quakeml (
                event_id TEXT PRIMARY KEY,
                data BLOB
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY REFERENCES quakeml(event_id) ON DELETE CASCADE,
                event_type TEXT,
                event_type_source TEXT,
                event_type_consensus TEXT,
                event_type_agencies_json JSON,
                dist_km_from_preloc DOUBLE,
                spectrocnn_probability DOUBLE,
                spectrocnn_station_count INTEGER,
                spectrocnn_certainty DOUBLE,
                spectrocnn_run_id TEXT,
                spectrocnn_class TEXT,
                spectrocnn_noise_rule TEXT,
                spectrocnn_fake_reason TEXT,
                spectrocnn_doubt_reason TEXT,
                event_type_certainty TEXT,
                nb_agencies INTEGER,
                agencies_list JSON,
                agency_names TEXT,
                agency_ai_contributors JSON,
                multiple_same_agencies BOOLEAN,
                nb_origins INTEGER,
                nb_magnitudes INTEGER
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS event_type_agencies (
                event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
                agency_name TEXT NOT NULL,
                event_type TEXT NOT NULL,
                PRIMARY KEY (event_id, agency_name)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS picks (
                id TEXT PRIMARY KEY,
                event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
                station_name TEXT,
                location_code TEXT,
                channel_code TEXT,
                pick_time TIMESTAMP,
                evaluation_mode TEXT,
                uncertainty DOUBLE,
                phase_hint TEXT,
                agency_id TEXT,
                source_event_id TEXT,
                probability DOUBLE,
                method_id TEXT,
                reserve_weight DOUBLE
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS origins (
                id TEXT PRIMARY KEY,
                event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
                time TIMESTAMP,
                time_errors DOUBLE,
                latitude DOUBLE,
                longitude DOUBLE,
                depth DOUBLE,
                depth_type TEXT,
                rms DOUBLE,
                erh DOUBLE,
                erz DOUBLE,
                er_method TEXT,
                method_id TEXT,
                earth_model_id TEXT,
                used_station_count INTEGER,
                used_phase_count INTEGER,
                P_count INTEGER,
                S_count INTEGER,
                minimum_distance DOUBLE,
                maximum_distance DOUBLE,
                median_distance DOUBLE,
                azimuthal_gap DOUBLE,
                secondary_azimuthal_gap DOUBLE,
                expectation_latitude DOUBLE,
                expectation_longitude DOUBLE,
                expectation_depth DOUBLE,
                scatter_volume DOUBLE,
                quality TEXT,
                quality_factor DOUBLE,
                num_stations_10km INTEGER,
                num_stations_30km INTEGER,
                num_stations_150km INTEGER,
                delta_U DOUBLE,
                gt5_status BOOLEAN,
                cpq DOUBLE,
                gallacher_gt5_status BOOLEAN,
                evaluation_mode TEXT,
                preferred BOOLEAN,
                station_score DOUBLE,
                ps_ratio DOUBLE,
                ps_station_count INTEGER,
                median_prob_p DOUBLE,
                median_prob_s DOUBLE,
                median_prob_total DOUBLE,
                nll_epicenters_diff_km DOUBLE,
                nll_hypocenters_diff_km DOUBLE,
                max_likelihood_latitude DOUBLE,
                max_likelihood_longitude DOUBLE,
                max_likelihood_depth DOUBLE
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS arrivals (
                id TEXT PRIMARY KEY,
                origin_id TEXT REFERENCES origins(id) ON DELETE CASCADE,
                pick_id TEXT REFERENCES picks(id) ON DELETE CASCADE,
                name TEXT,
                time_weight DOUBLE,
                time_residual DOUBLE,
                takeoff_angle DOUBLE,
                azimuth DOUBLE,
                distance DOUBLE,
                relabel_action TEXT,
                relabel_previous_phase TEXT,
                relabel_evaluation_score DOUBLE,
                relabel_scores TEXT
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS magnitudes (
                id TEXT PRIMARY KEY,
                origin_id TEXT REFERENCES origins(id) ON DELETE CASCADE,
                event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
                magnitude DOUBLE,
                uncertainty DOUBLE,
                station_count INTEGER,
                magnitude_type TEXT,
                evaluation_mode TEXT,
                method_id TEXT,
                preferred BOOLEAN,
                run_id TEXT,
                quality TEXT
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS station_magnitudes (
                id TEXT PRIMARY KEY,
                origin_id TEXT REFERENCES origins(id) ON DELETE CASCADE,
                magnitude DOUBLE,
                uncertainty DOUBLE,
                magnitude_type TEXT,
                method_id TEXT,
                waveform_id TEXT,
                run_id TEXT,
                event_id TEXT,
                station_name TEXT,
                amplitude_id TEXT,
                distance_km DOUBLE,
                status TEXT
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS station_magnitude_contributions (
                id TEXT NOT NULL,
                magnitude_id TEXT NOT NULL,
                residual DOUBLE,
                weight DOUBLE,
                PRIMARY KEY (id, magnitude_id)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS silence_scores (
                origin_id TEXT PRIMARY KEY REFERENCES origins(id) ON DELETE CASCADE,
                event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
                score DOUBLE,
                n_candidates INTEGER,
                n_excluded INTEGER,
                n_used INTEGER,
                n_used_outside_radius INTEGER,
                n_active INTEGER,
                n_active_missing INTEGER,
                expected_weight DOUBLE,
                missing_weight DOUBLE,
                effective_radius_km DOUBLE,
                reason TEXT,
                radius_km DOUBLE,
                threshold DOUBLE,
                decay_factor DOUBLE,
                search_radius_km DOUBLE,
                min_active_stations INTEGER,
                max_radius_km DOUBLE,
                cache_fingerprint TEXT,
                scored_at TEXT,
                exclude_networks TEXT,
                exclude_stations TEXT
            );
            """,
        ] + SPECTROCNN_TABLES_SQL + MAGNITUDE_TABLES_SQL + NOISE_SCORE_TABLES_SQL

        for sql in tables_sql:
            cursor.execute(sql)

        # Only create indexes if explicitly requested (defer for bulk imports)
        if create_indexes:
            create_indexes_sql(cursor)

        cursor.execute("COMMIT;")
        logger.info("Database tables created successfully.")

    except sqlite3.Error as e:
        logger.error(f"Error creating tables: {e}")
        cursor.execute("ROLLBACK;")
        raise


def create_indexes_sql(cursor: sqlite3.Cursor) -> None:
    """
    Create indexes on database tables. Should be called AFTER bulk data insertion.

    Args:
        cursor (sqlite3.Cursor): The database cursor.
    """
    logger.info("Creating database indexes...")

    try:
        cursor.execute("BEGIN TRANSACTION;")

        indexes_sql = [
            #
            "CREATE INDEX IF NOT EXISTS idx_events_event_id ON events(event_id);",
            #
            "CREATE INDEX IF NOT EXISTS idx_origins_time ON origins(time);",
            "CREATE INDEX IF NOT EXISTS idx_origins_id ON origins(id);",
            "CREATE INDEX IF NOT EXISTS idx_origins_event_id ON origins(event_id);",
            "CREATE INDEX IF NOT EXISTS idx_origins_preferred ON origins(preferred);",
            "CREATE INDEX IF NOT EXISTS idx_origins_event_preferred ON origins(event_id, preferred);",
            # Composite index for event_coordinates' "preferred=1 AND time
            # BETWEEN ..." query pattern (fdsnws /query with starttime/
            # endtime): without it, SQLite picks idx_origins_preferred alone
            # and scans every preferred origin in the whole catalog before
            # filtering by time in memory, instead of seeking directly into
            # the requested time window. Also satisfies ORDER BY time,
            # avoiding a temp b-tree sort.
            "CREATE INDEX IF NOT EXISTS idx_origins_preferred_time ON origins(preferred, time);",
            #
            "CREATE INDEX IF NOT EXISTS idx_magnitudes_event_id ON magnitudes(event_id);",
            "CREATE INDEX IF NOT EXISTS idx_magnitudes_preferred ON magnitudes(preferred);",
            "CREATE INDEX IF NOT EXISTS idx_magnitudes_event_preferred ON magnitudes(event_id, preferred);",
            "CREATE INDEX IF NOT EXISTS idx_magnitudes_origin_id ON magnitudes(origin_id);",
            "CREATE INDEX IF NOT EXISTS idx_station_magnitudes_origin_id ON station_magnitudes(origin_id);",
            #
            "CREATE INDEX IF NOT EXISTS idx_arrivals_pick_id ON arrivals(pick_id);",
            "CREATE INDEX IF NOT EXISTS idx_arrivals_origin_id ON arrivals(origin_id);",
            "CREATE INDEX IF NOT EXISTS idx_arrivals_time_weight ON arrivals(time_weight);",
            "CREATE INDEX IF NOT EXISTS idx_arrivals_origin_time_weight ON arrivals(origin_id, time_weight);",
            #
            "CREATE INDEX IF NOT EXISTS idx_picks_id ON picks(id);",
            "CREATE INDEX IF NOT EXISTS idx_picks_station_name ON picks(station_name);",
            "CREATE INDEX IF NOT EXISTS idx_picks_event_id ON picks(event_id);",
            "CREATE INDEX IF NOT EXISTS idx_picks_evaluation_mode ON picks(evaluation_mode);",
            "CREATE INDEX IF NOT EXISTS idx_picks_phase_hint ON picks(phase_hint);",
            "CREATE INDEX IF NOT EXISTS idx_picks_agency_id ON picks(agency_id);",
            "CREATE INDEX IF NOT EXISTS idx_picks_probability ON picks(probability);",
            "CREATE INDEX IF NOT EXISTS idx_picks_station_name_id ON picks(station_name, id);",
            #
            "CREATE INDEX IF NOT EXISTS idx_arrivals_relabel_action ON arrivals(relabel_action);",
            "CREATE INDEX IF NOT EXISTS idx_arrivals_relabel_previous_phase ON arrivals(relabel_previous_phase);",
            "CREATE INDEX IF NOT EXISTS idx_arrivals_relabel_evaluation_score ON arrivals(relabel_evaluation_score);",
            "CREATE INDEX IF NOT EXISTS idx_arrivals_relabel_scores ON arrivals(relabel_scores);",
        ]

        for sql in indexes_sql:
            cursor.execute(sql)

        cursor.execute("COMMIT;")
        logger.info("Database indexes created successfully.")

    except sqlite3.Error as e:
        logger.error(f"Error creating indexes: {e}")
        cursor.execute("ROLLBACK;")
        raise


def print_view_statistics(conn: sqlite3.Connection):
    """
    Print statistics about the event_coordinates view and underlying tables.

    Args:
        conn: SQLite connection object.
    """
    cursor = conn.cursor()

    # Count events and origins
    cursor.execute("SELECT COUNT(*) FROM events;")
    total_events = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM origins;")
    total_origins = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM origins WHERE preferred = 1;")
    preferred_origins = cursor.fetchone()[0]

    # Count rows in the view
    cursor.execute("SELECT COUNT(*) FROM event_coordinates;")
    view_count = cursor.fetchone()[0]

    # Count the events the view leaves out (same list as the view)
    cursor.execute(
        f"SELECT COUNT(*) FROM events WHERE event_type IN ({VIEW_EXCLUDED_EVENT_TYPES_SQL});"
    )
    excluded_events = cursor.fetchone()[0]

    # Print statistics
    print(f"  Statistics:")
    print(f"    - Total events in database: {total_events}")
    print(f"    - Total origins in database: {total_origins}")
    print(f"    - Preferred origins: {preferred_origins}")
    print(
        f"    - Excluded events ({'/'.join(VIEW_EXCLUDED_EVENT_TYPES)}): {excluded_events}"
    )
    print(f"    - Rows in event_coordinates view: {view_count}")

    # Warn if view is empty but there are events
    if view_count == 0:
        if total_events == 0:
            print("  Warning: No events in database. Import data first.")
        elif preferred_origins == 0:
            print(
                "  Warning: No preferred origins found. "
                "Ensure origins have 'preferred = 1' set."
            )
        else:
            print(
                "  Warning: View is empty despite having data. "
                "Check event_type values or origin-event links."
            )


def refresh_event_coordinates_view(conn: sqlite3.Connection):
    """
    Refreshes event_coordinates view in SQLite by dropping and recreating it,
    and registers the geometry column in geometry_columns.

    Args:
        conn: SQLite connection object.
    """
    with conn:
        cursor = conn.cursor()

        # Ensure all required columns exist
        ensure_required_columns_exist(conn)
        # The view reads silence_scores.search_radius_km: migrate older tables
        _ensure_silence_scores_schema(conn, must_exist=False)

        # Drop the view if it exists
        cursor.execute("DROP VIEW IF EXISTS event_coordinates;")

        # Recreate the view
        cursor.execute(EVENT_COORDINATES_VIEW)

        # Register the geometry column
        register_geometry_for_view(
            conn=conn,
            view_name="event_coordinates",
            geometry_column="geometry",
            srid=4326,
            geom_type=1,  # POINT
            coord_dim=2,  # XY
        )

        # event_review: every event, fake ones included, with magnitude quality and noise score (QGIS only;
        # the QuakeML export and fdsnws keep reading event_coordinates)
        cursor.execute("DROP VIEW IF EXISTS event_review;")
        cursor.execute(EVENT_REVIEW_VIEW)
        register_geometry_for_view(
            conn=conn, view_name="event_review", geometry_column="geometry", srid=4326, geom_type=1, coord_dim=2
        )

        # Print statistics about the refreshed view
        print_view_statistics(conn)


def register_geometry_for_view(
    conn, view_name, geometry_column, srid=4326, geom_type=1, coord_dim=2
):
    """
    Automatically register a geometry column for a view in SpatiaLite.

    Args:
        conn (sqlite3.Connection): Active connection to the SQLite database.
        view_name (str): Name of the view.
        geometry_column (str): Name of the geometry column in the view.
        srid (int): Spatial reference ID (default: 4326).
        geom_type (int): Geometry type (default: 1 for POINT).
        coord_dim (int): Coordinate dimension (default: 2 for XY).
    """
    cursor = conn.cursor()

    # Check if the view exists
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='view' AND name=?;", (view_name,)
    )
    if not cursor.fetchone():
        raise ValueError(f"The view '{view_name}' does not exist.")

    # Clean previous registrations (if any) in both tables to avoid duplicates
    try:
        cursor.execute(
            "DELETE FROM views_geometry_columns WHERE view_name = ?;",
            (view_name,),
        )
    except Exception as e:
        logger.debug(f"No views_geometry_columns cleanup needed: {e}")

    try:
        # In case older code incorrectly registered the view in geometry_columns
        cursor.execute(
            "DELETE FROM geometry_columns WHERE f_table_name = ?;",
            (view_name,),
        )
    except Exception as e:
        logger.debug(f"No geometry_columns cleanup needed: {e}")

    # Register the view in views_geometry_columns
    # Map the view's geometry to the base table 'origins'.
    # IMPORTANT: view_rowid must be an INTEGER column for QGIS to work correctly.
    # Using o.rowid from the origins table (exposed as 'rowid' in the view).
    base_table = "origins"
    base_geom_col = "geometry"
    view_rowid_col = "rowid"  # INTEGER rowid from origins table, required for QGIS

    logger.info(
        f"Registering view geometry: view='{view_name}', geom='{geometry_column}', base='{base_table}.{base_geom_col}', rowid='{view_rowid_col}'"
    )

    # Detect schema of views_geometry_columns and insert accordingly
    vg_cols = _get_table_columns(cursor, "views_geometry_columns")

    if {"geometry_type", "coord_dimension", "srid"}.issubset(set(vg_cols)):
        # Newer schema with explicit geometry metadata
        cursor.execute(
            """
            INSERT INTO views_geometry_columns (
                view_name, view_geometry, view_rowid,
                f_table_name, f_geometry_column,
                read_only, geometry_type, coord_dimension, srid
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?);
            """,
            (
                view_name,
                geometry_column,
                view_rowid_col,
                base_table,
                base_geom_col,
                geom_type,
                coord_dim,
                srid,
            ),
        )
    else:
        # Older schema without geometry_type/coord_dimension/srid
        cursor.execute(
            """
            INSERT INTO views_geometry_columns (
                view_name, view_geometry, view_rowid,
                f_table_name, f_geometry_column, read_only
            ) VALUES (?, ?, ?, ?, ?, 1);
            """,
            (
                view_name,
                geometry_column,
                view_rowid_col,
                base_table,
                base_geom_col,
            ),
        )
    conn.commit()
    logger.info("View geometry registered successfully in views_geometry_columns.")


# =============================================================================
# DATA IMPORT
# =============================================================================


def import_catalog_object_to_sqlite_from_file(
    db_path: str,
    catalog,
    enable_quakeml: bool = False,
    retries: int = 3,
    delay: int = 2,
    disable_tqdm: bool = False,
    backoff: str = "exponential",
):
    """
    Import a catalog of seismic events into a SQLite database.
    Exit immediately if connection or SpatiaLite loading fails.
    """

    # A new database needs the schema: an empty file has no tables and the
    # import would fail on "no such table".
    if not os.path.exists(db_path):
        create_schema(db_path).close()

    last_exception = None

    for attempt in range(1, retries + 1):
        conn = None
        try:
            # Create connection
            conn = create_safe_connection(db_path, logger=logger)
            logger.info("Connected to the database successfully.")

            # Load SpatiaLite -> must succeed
            if not load_spatialite(conn, logger):
                raise RuntimeError("Failed to load SpatiaLite extension")

            # Import catalog
            import_catalog_to_sqlite(conn, catalog, enable_quakeml, disable_tqdm)
            logger.info("Catalog imported successfully.")
            return

        except sqlite3.OperationalError as e:
            last_exception = e
            logging.warning(f"[Attempt {attempt}/{retries}] Database error: {e}")

            if attempt < retries:
                wait_time = (
                    delay * (2 ** (attempt - 1))
                    if backoff == "exponential"
                    else delay * attempt
                )
                logging.warning(f"Waiting {wait_time} second(s) before retrying...")
                time.sleep(wait_time)

        except Exception as e:
            last_exception = e
            logging.error(f"Fatal error during catalog import: {e}")
            break

        finally:
            if conn:
                try:
                    conn.close()
                except Exception as e:
                    logging.warning(f"Error closing connection: {e}")

    # All attempts failed
    logging.error(f"Failed to import catalog after {retries} attempts.")
    raise last_exception or sqlite3.OperationalError(
        f"Unable to access the database after {retries} retries."
    )


def import_catalog_to_sqlite_from_file(
    conn: sqlite3.Connection, catalog_file: str, enable_quakeml: bool = False
):
    """
    Import a catalog of seismic events from a file to a SQLite database.

    Args:
        db_path (str): Path to the SQLite database file.
        catalog_file (str): Path to the file containing the catalog of seismic events.
        enable_quakeml (bool, optional): If True, serialize and compress QuakeML content for each event. Defaults to False.
    """

    # # Read QuakeML file
    logger.info(f"Reading catalog from file '{catalog_file}'...")
    catalog = read_events(catalog_file)

    # Import the catalog into the SQLite database
    import_catalog_to_sqlite(conn, catalog, enable_quakeml)

    # extract agency names and stats to event table
    add_agency_names(conn)


def import_catalog_to_sqlite(
    conn,
    catalog,
    enable_quakeml=False,
    disable_tqdm=False,
    fix_quality=False,
    ignore_missing_picks=False,
    sqlite_batch_size: int = 100,
):

    # batch transactions for performance
    batch_size = max(1, sqlite_batch_size)

    success_count = 0
    duplicate_count = 0
    malformed_count = 0
    batch_count = 0

    conn.execute("BEGIN IMMEDIATE;")

    try:
        for i, event in enumerate(catalog):
            conn.execute("SAVEPOINT sp_event;")
            try:
                if enable_quakeml:
                    quakeml_data = compress_quakeml_data(event, format="QUAKEML")
                else:
                    quakeml_data = None

                inject_event(
                    conn,
                    event,
                    quakeml_data,
                    fix_quality=fix_quality,
                    ignore_missing_picks=ignore_missing_picks,
                )
                conn.execute("RELEASE SAVEPOINT sp_event;")
                success_count += 1
                batch_count += 1

                # Periodic commit to avoid excessively long transactions
                if batch_count >= batch_size:
                    conn.commit()
                    logging.info(f"Committed batch of {batch_count} events")
                    batch_count = 0
                    if i < len(catalog) - 1:  # not the last iteration
                        conn.execute("BEGIN IMMEDIATE;")

            except sqlite3.IntegrityError as e:
                conn.execute("ROLLBACK TO SAVEPOINT sp_event;")
                conn.execute("RELEASE SAVEPOINT sp_event;")
                duplicate_count += 1
                logging.warning(
                    f"Event {event.resource_id.id} skipped (duplicate): {e}"
                )
                continue

            except ValueError as e:
                conn.execute("ROLLBACK TO SAVEPOINT sp_event;")
                conn.execute("RELEASE SAVEPOINT sp_event;")
                malformed_count += 1
                logging.warning(
                    f"Event {event.resource_id.id} skipped (malformed): {e}"
                )
                continue

            except sqlite3.DatabaseError:
                # structural (locked DB, disk full, corruption): abort the batch
                raise

            except Exception as e:
                # unexpected per-event failure (TypeError, AttributeError, ...):
                # skip this event only, keep the rest of the file
                conn.execute("ROLLBACK TO SAVEPOINT sp_event;")
                conn.execute("RELEASE SAVEPOINT sp_event;")
                malformed_count += 1
                logging.warning(
                    f"Event {event.resource_id.id} skipped (unexpected "
                    f"{type(e).__name__}): {e}",
                    exc_info=True,
                )
                continue

        # Final commit if there are remaining events in the batch
        if batch_count > 0:
            conn.commit()
            logging.info(f"Final commit of {batch_count} events")

        logging.info(
            f"Import completed. Success: {success_count}, "
            f"Duplicates: {duplicate_count}, Malformed: {malformed_count}"
        )

    except Exception as e:
        conn.rollback()
        logging.error(f"Fatal error, rolling back current batch: {e}")
        import traceback

        logging.error(traceback.format_exc())
        raise

    return success_count, duplicate_count, malformed_count


# =============================================================================
# DATA EXPORT
# =============================================================================


def export_view_to_csv_exclude_geometry(
    db_path: str, view_name: str, output_csv: str, batch_size: int = 10000
):
    """
    Export a SQLite view to a CSV file, excluding the 'geometry' column. Format the 'time'
    column using UTCDateTime from ObsPy and apply rounding on specific numeric columns.

    Args:
        db_path (str): Path to the SQLite database.
        view_name (str): Name of the view to export.
        output_csv (str): Path to the output CSV file.
        batch_size (int): Number of rows to process at a time. Default is 10000.
    """
    logger.info(f"Exporting view '{view_name}' to '{output_csv}' ...")

    # Validate view name to prevent SQL injection
    view_name = validate_sql_identifier(view_name)

    try:
        conn = create_safe_connection(db_path, logger=logger)
        spatialite_loaded = load_spatialite(conn, logger)
        if not spatialite_loaded:
            raise Exception("Failed to load SpatiaLite")

        cursor = conn.cursor()

        # Get column names from the view
        cursor.execute(f"SELECT * FROM {view_name} LIMIT 0;")
        column_names = [
            desc[0] for desc in cursor.description if desc[0].lower() != "geometry"
        ]

        # Columns to round and their precision
        round_columns = {
            "time_errors": 2,
            "depth": 1,
            "depth_km": 1,
            "quality_factor": 3,
            "scatter_volume": 2,
            "azimuthal_gap": 2,
            "secondary_azimuthal_gap": 2,
            "minimum_distance": 2,
            "maximum_distance": 2,
            "median_distance": 2,
            "minimum_distance_deg": 2,
            "maximum_distance_deg": 2,
            "median_distance_deg": 2,
            "rms": 2,
            "erh": 2,
            "erz": 2,
            "erh_km": 2,
            "erz_km": 2,
            "expectation_depth": 1,
            "expectation_depth_km": 1,
            "ps_ratio": 2,
            "median_prob_p": 2,
            "median_prob_s": 2,
            "median_prob_total": 2,
            "magnitude": 2,
            "magnitude_uncertainty": 2,
            "uncertainty": 2,
            "dist_km_from_preloc": 2,
            "dist_from_preloc_km": 2,
            "spectrocnn_probability": 3,
            "spectrocnn_certainty": 2,
            "delta_U": 2,
            "cpq": 3,
        }

        time_idx = column_names.index("time") if "time" in column_names else -1
        round_idx = [
            (column_names.index(col), precision)
            for col, precision in round_columns.items()
            if col in column_names
        ]

        # One query, read in batches: LIMIT/OFFSET re-ran the view join for
        # every batch (quadratic) and, ORDER BY time not being a total order,
        # could export an event twice and skip another across a batch border.
        cursor.execute(
            f"""
            SELECT {", ".join(f'"{col}"' for col in column_names)}
            FROM {view_name}
            ORDER BY time;
            """
        )

        with open(output_csv, mode="w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(column_names)  # Write the header

            total_processed = 0
            while True:
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break

                for row in rows:
                    processed_row = list(row)

                    if time_idx >= 0 and processed_row[time_idx]:
                        try:
                            processed_row[time_idx] = UTCDateTime(
                                processed_row[time_idx]
                            ).isoformat(sep=" ")
                        except (ValueError, TypeError):
                            pass  # Keep original value if conversion fails

                    for col_idx, precision in round_idx:
                        value = processed_row[col_idx]
                        if value is not None and isinstance(value, (int, float)):
                            try:
                                processed_row[col_idx] = round(float(value), precision)
                            except (ValueError, TypeError):
                                pass  # Keep original value if conversion fails

                    writer.writerow(processed_row)

                total_processed += len(rows)
                logger.info(f"Processed {total_processed} rows...")

        logger.info(f"Successfully exported {total_processed} rows to '{output_csv}'")

    except Exception as e:
        logger.error(f"Error exporting view to CSV: {str(e)}")
        raise
    finally:
        if "conn" in locals():
            conn.close()


# =============================================================================
# DATABASE COLUMN ADDITIONS
# =============================================================================


def add_agency_names(conn: sqlite3.Connection) -> None:
    """
    Populate agency columns in the 'events' table from picks:
      - agency_names: JSON array of distinct agency_id values that contributed a
        real localization (picks with a non-null source_event_id, i.e. picks that
        originate from an operator's catalogue event).
      - agency_ai_contributors: JSON array of distinct agency_id values that only
        contributed AI/automatic picks (source_event_id IS NULL) without being
        counted as a localizing agency.
      - agencies_list: JSON array of distinct source_event_id display labels for
        picks used in the preferred origin (real ids for operator picks, synthetic
        "AGENCY/METHOD" labels for AI picks).
      - nb_agencies: count of distinct agencies that provided a real localization.
      - multiple_same_agencies: True if any localizing agency contributed picks
        from more than one distinct real source_event_id (signals a merge bug).

    Args:
        conn (sqlite3.Connection): Active connection to the SQLite database.
    """
    cursor = conn.cursor()
    _ensure_column(cursor, "events", "agency_names", "JSON")
    _ensure_column(cursor, "events", "agency_ai_contributors", "JSON")
    _ensure_column(cursor, "events", "multiple_same_agencies", "BOOLEAN")

    # Only consider picks actually used in the preferred origin (time_weight > 0).
    #
    # real_source_event_id IS NOT NULL  →  pick comes from a real operator catalogue
    #                                       event: the agency is a localizing agency.
    # real_source_event_id IS NULL      →  pick is AI/automatic without a catalogue
    #                                       origin: the agency is an AI contributor only.
    #
    # agency_names        : agencies with at least one real (operator) pick.
    # agency_ai_contributors: agencies whose picks are exclusively AI/automatic.
    # nb_agencies         : count of localizing agencies only.
    # multiple_same_agencies: localizing agency with > 1 distinct real source_event_id
    #                         (merge/association bug — AI picks excluded intentionally).
    _ensure_column(cursor, "picks", "source_event_id", "TEXT")
    _ensure_column(cursor, "picks", "method_id", "TEXT")

    # Boost cache for this heavy operation: 128 MB instead of the default 2 MB.
    cursor.execute("PRAGMA cache_size = -128000;")

    # Step 1 – materialise used_picks into a temp table so it is scanned only once
    # instead of being re-evaluated for every downstream CTE reference.
    cursor.executescript(
        """
        DROP TABLE IF EXISTS temp.t_used_picks;
        CREATE TEMP TABLE t_used_picks AS
            SELECT p.event_id,
                   p.agency_id,
                   p.source_event_id AS real_source_event_id,
                   CASE
                       WHEN p.source_event_id IS NOT NULL THEN p.source_event_id
                       WHEN p.method_id IS NOT NULL       THEN p.agency_id || '/' || p.method_id
                       WHEN p.evaluation_mode = 'automatic' THEN p.agency_id || '/AI'
                       ELSE NULL
                   END AS source_event_id
            FROM picks p
            JOIN arrivals a ON a.pick_id = p.id
            JOIN origins o  ON o.id = a.origin_id
            WHERE o.preferred = 1
              AND a.time_weight > 0
              AND p.agency_id IS NOT NULL
              AND p.agency_id != '';

        CREATE INDEX temp.idx_tup_event_agency
            ON t_used_picks (event_id, agency_id);

        -- Step 2 – localizing agencies: those with at least one real operator pick.
        DROP TABLE IF EXISTS temp.t_localizing;
        CREATE TEMP TABLE t_localizing AS
            SELECT DISTINCT event_id, agency_id
            FROM t_used_picks
            WHERE real_source_event_id IS NOT NULL;

        CREATE INDEX temp.idx_tloc_event_agency
            ON t_localizing (event_id, agency_id);

        -- Step 3 – events where a localizing agency spans > 1 source_event_id (merge bug).
        DROP TABLE IF EXISTS temp.t_multi;
        CREATE TEMP TABLE t_multi AS
            SELECT DISTINCT event_id
            FROM t_used_picks
            WHERE real_source_event_id IS NOT NULL
            GROUP BY event_id, agency_id
            HAVING COUNT(DISTINCT real_source_event_id) > 1;

        CREATE INDEX temp.idx_tmulti_event ON t_multi (event_id);
        """
    )

    # Step 4 – aggregate and update in a single pass over the materialised tables.
    cursor.execute(
        """
        UPDATE events
        SET agency_names           = agg.agency_names,
            agency_ai_contributors = agg.agency_ai_contributors,
            agencies_list          = agg.agencies_list,
            nb_agencies            = agg.nb_agencies,
            multiple_same_agencies = agg.multiple_same_agencies
        FROM (
            SELECT
                up.event_id,
                json_group_array(DISTINCT la.agency_id)
                    FILTER (WHERE la.agency_id IS NOT NULL) AS agency_names,
                json_group_array(DISTINCT up.agency_id)
                    FILTER (WHERE la.agency_id IS NULL)     AS agency_ai_contributors,
                json_group_array(DISTINCT up.source_event_id) AS agencies_list,
                COUNT(DISTINCT la.agency_id)                  AS nb_agencies,
                MAX(CASE WHEN m.event_id IS NOT NULL THEN 1 ELSE 0 END)
                                                              AS multiple_same_agencies
            FROM t_used_picks up
            LEFT JOIN t_localizing la
                   ON la.event_id = up.event_id AND la.agency_id = up.agency_id
            LEFT JOIN t_multi m ON m.event_id = up.event_id
            GROUP BY up.event_id
        ) AS agg
        WHERE events.event_id = agg.event_id;
        """
    )

    conn.commit()

    # Cleanup temp tables
    cursor.executescript(
        """
        DROP TABLE IF EXISTS temp.t_used_picks;
        DROP TABLE IF EXISTS temp.t_localizing;
        DROP TABLE IF EXISTS temp.t_multi;
        """
    )


def add_discrimination_info(conn: sqlite3.Connection, csv_file: str) -> None:
    """
    Add spectrocnn discrimination info to the events table from a CSV file.

    Writes spectrocnn_probability, spectrocnn_station_count, spectrocnn_certainty.
    Also writes event_type, event_type_source = 'spectrocnn', and
    event_type_agencies_json = '{"SPECTROCNN": "<value>"}' — but only for rows
    where event_type is currently NULL (does not overwrite agency-enriched values).

    Args:
        conn: SQLite database connection
        csv_file (str): Path to the CSV file containing discrimination info.
    """
    import json as _json

    try:
        discrimination_df = pd.read_csv(csv_file)
    except Exception as e:
        logger.error(f"Error reading CSV file '{csv_file}': {e}")
        return

    cursor = conn.cursor()
    try:
        cursor.execute("BEGIN TRANSACTION")

        required_columns = [
            "event_id",
            "predhdq50",            # 0 = earthquake, 1 = quarry blast
            "EqProbaPred hdq50",    # spectrocnn_probability (raw)
            "proba_count",          # spectrocnn_station_count
            "hdq50mad",             # spectrocnn_certainty
        ]
        missing_columns = [
            col for col in required_columns if col not in discrimination_df.columns
        ]
        if missing_columns:
            logger.error(
                f"CSV file '{csv_file}' is missing required columns: {', '.join(missing_columns)}"
            )
            logger.error(f"{RED}Required columns: {', '.join(required_columns)}{RESET}")
            cursor.execute("ROLLBACK")
            return

        logger.info(f"Adding spectrocnn discrimination info from '{csv_file}'...")

        label_map = {0: "earthquake", 1: "quarry blast"}
        df = discrimination_df.copy()
        df["_event_type"] = df["predhdq50"].map(label_map).fillna("unknown")
        df["_agencies_json"] = df["_event_type"].apply(
            lambda et: _json.dumps({"SPECTROCNN": et})
        )
        raw = df["EqProbaPred hdq50"]
        df["_probability"] = raw.where(raw > 0.5, 1 - raw)

        # 6-class spectrocnn CSV (scripts/classify_cached_events.py): an event the model calls
        # NO (noise / no event) has no predhdq50 (that column is 0/1 for EQ/QB only), so it
        # would be written as "unknown". With a pred_class column it gets NOISE_EVENT_TYPE and
        # the probability of the NO class (hdq50) instead.
        if "pred_class" in df.columns:
            is_noise = df["pred_class"] == "NO"
            df.loc[is_noise, "_event_type"] = NOISE_EVENT_TYPE
            if "hdq50" in df.columns:
                df.loc[is_noise, "_probability"] = df.loc[is_noise, "hdq50"]
            df["_agencies_json"] = df["_event_type"].apply(
                lambda et: _json.dumps({"SPECTROCNN": et})
            )

        updates = list(zip(
            df["_event_type"],
            df["_agencies_json"],
            df["_probability"],
            df["proba_count"],
            df["hdq50mad"],
            df["event_id"],
        ))

        if updates:
            try:
                updated_count = 0
                for row_args in updates:
                    _event_type, _agencies_json, _probability, _station_count, _certainty, _event_id = row_args

                    # spectrocnn_* columns are always written: they record the
                    # CNN prediction for this event regardless of which source
                    # (agency consensus or spectrocnn) ended up as event_type.
                    cursor.execute(
                        """
                        UPDATE events
                        SET spectrocnn_probability = ?,
                            spectrocnn_station_count = ?,
                            spectrocnn_certainty = ?
                        WHERE event_id = ?
                        """,
                        (_probability, _station_count, _certainty, _event_id),
                    )

                    # event_type / event_type_source / event_type_agencies_json
                    # must not overwrite values already set by agency-based
                    # enrichment (add_event_type_enrichment), hence the
                    # event_type IS NULL guard.
                    cursor.execute(
                        """
                        UPDATE events
                        SET event_type = ?,
                            event_type_source = 'spectrocnn',
                            event_type_agencies_json = ?
                        WHERE event_id = ? AND event_type IS NULL
                        """,
                        (_event_type, _agencies_json, _event_id),
                    )
                    if cursor.rowcount > 0:
                        updated_count += 1
                logger.info(
                    f"Updated {updated_count}/{len(updates)} events with spectrocnn discrimination info"
                    + (
                        f" ({len(updates) - updated_count} already had event_type set, skipped)"
                        if updated_count < len(updates)
                        else ""
                    )
                )

                # Second pass: backfill event_type_source / event_type_agencies_json
                # for rows that already had event_type (written by an older version of this
                # function) but are missing event_type_source.
                backfill = [
                    (row_args[1], row_args[0], row_args[-1])   # (agencies_json, event_type_for_json_key, event_id)
                    for row_args in updates
                ]
                backfill_count = 0
                for agencies_json, _et, event_id in backfill:
                    cursor.execute(
                        """
                        UPDATE events
                        SET event_type_source = 'spectrocnn',
                            event_type_agencies_json = ?
                        WHERE event_id = ? AND event_type_source IS NULL
                        """,
                        (agencies_json, event_id),
                    )
                    if cursor.rowcount > 0:
                        backfill_count += 1
                if backfill_count:
                    logger.info(f"Backfilled event_type_source for {backfill_count} existing events")

                conn.commit()
            except Exception as e:
                conn.rollback()
                logger.error(f"Error updating events: {e}")
                raise
        else:
            logger.warning("No valid updates to process")
            conn.rollback()

    except Exception as e:
        logger.error(f"Unexpected error in add_discrimination_info: {e}")
        try:
            conn.rollback()
        except Exception as rollback_error:
            logger.error(f"Error during rollback: {rollback_error}")
        raise


def add_event_type_enrichment(conn: sqlite3.Connection, csv_file: str) -> None:
    """
    Enrich events with multi-agency event_type information from the alceste
    enriched CSV produced by Utils/add_event_type_columns.py.

    Writes to events table:
      - event_type          ← event_type_final (always overwrites)
      - event_type_source   ← event_type_final_source
      - event_type_consensus
      - event_type_agencies_json  ← dict {agency: event_type} for non-null agency cols

    Writes to event_type_agencies table:
      - one row per (event_id, agency_name) with non-null event_type
        (includes SPECTROCNN from event_type_SPECTROCNN column)

    Args:
        conn: SQLite database connection
        csv_file: Path to the enriched alceste CSV file.
    """
    import json as _json

    try:
        df = pd.read_csv(csv_file, low_memory=False)
    except Exception as e:
        logger.error(f"Error reading CSV file '{csv_file}': {e}")
        return

    required_columns = ["event_id", "event_type_final", "event_type_final_source", "event_type_consensus"]
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        logger.error(f"CSV file '{csv_file}' is missing required columns: {', '.join(missing)}")
        return

    # Detect all event_type_<AGENCY> columns (includes event_type_SPECTROCNN).
    # Agency names are upper-case (e.g. RENASS, LDG, SPECTROCNN); columns whose
    # suffix contains lower-case letters are computed/metadata columns (source,
    # consensus, agencies_json, final, final_source) and must be excluded.
    agency_cols = [
        c for c in df.columns
        if c.startswith("event_type_") and c[len("event_type_"):].isupper()
    ]

    logger.info(
        f"Adding event_type enrichment from '{csv_file}' "
        f"({len(df):,} rows, {len(agency_cols)} agency columns)..."
    )

    cursor = conn.cursor()
    try:
        cursor.execute("BEGIN TRANSACTION")

        # Vectorised build of events_updates
        agency_prefix = len("event_type_")
        agency_name_map = {col: col[agency_prefix:] for col in agency_cols}

        def _build_agencies_json(row):
            d = {agency_name_map[c]: str(row[c]).strip()
                 for c in agency_cols if pd.notna(row[c]) and str(row[c]).strip()}
            return _json.dumps(d) if d else None

        df["_agencies_json"] = df.apply(_build_agencies_json, axis=1)

        events_updates = list(zip(
            df["event_type_final"].where(df["event_type_final"].notna(), None),
            df["event_type_final_source"].where(df["event_type_final_source"].notna(), None),
            df["event_type_consensus"].where(df["event_type_consensus"].notna(), None),
            df["_agencies_json"],
            df["event_id"],
        ))

        # Build agency_rows from long-format melt (fast, no iterrows)
        melted = df[["event_id"] + agency_cols].melt(
            id_vars="event_id", value_vars=agency_cols,
            var_name="col", value_name="val"
        )
        melted = melted[melted["val"].notna() & (melted["val"].str.strip() != "")]
        melted["agency_name"] = melted["col"].str[agency_prefix:]
        agency_rows = list(zip(melted["event_id"], melted["agency_name"], melted["val"].str.strip()))

        # Batch UPDATE events
        updated_count = 0
        for args in events_updates:
            cursor.execute(
                """
                UPDATE events
                SET event_type = ?,
                    event_type_source = ?,
                    event_type_consensus = ?,
                    event_type_agencies_json = ?
                WHERE event_id = ?
                """,
                args,
            )
            if cursor.rowcount > 0:
                updated_count += 1
        logger.info(f"  events: updated {updated_count:,}/{len(events_updates):,} rows")

        # Batch INSERT OR REPLACE into event_type_agencies
        cursor.executemany(
            "INSERT OR REPLACE INTO event_type_agencies (event_id, agency_name, event_type) VALUES (?, ?, ?)",
            agency_rows,
        )
        logger.info(f"  event_type_agencies: inserted/replaced {len(agency_rows):,} rows")

        conn.commit()

    except Exception as e:
        conn.rollback()
        logger.error(f"Error in add_event_type_enrichment: {e}")
        raise


SILENCE_SCORE_BASE_COLUMNS = [
    "score",
    "n_candidates",
    "n_excluded",
    "n_used",
    "n_used_outside_radius",
    "n_active",
    "n_active_missing",
    "expected_weight",
    "missing_weight",
    "effective_radius_km",
    "reason",
    "radius_km",
    "threshold",
    "decay_factor",
]

# Optional columns (provenance + adaptive-radius parameters): NULL when absent
# from the CSV, added by ALTER TABLE on older databases.
SILENCE_SCORE_PROVENANCE_COLUMNS = {
    "search_radius_km": "DOUBLE",
    "min_active_stations": "INTEGER",
    "max_radius_km": "DOUBLE",
    "cache_fingerprint": "TEXT",
    "scored_at": "TEXT",
    "exclude_networks": "TEXT",
    "exclude_stations": "TEXT",
}


def _ensure_silence_scores_schema(
    conn: sqlite3.Connection, must_exist: bool = True
) -> None:
    """Add missing optional columns to silence_scores.

    Makes the import and the event_coordinates view idempotent on databases
    created before these columns existed (ALTER TABLE ... ADD COLUMN, no data
    rewrite). When the table is absent: raise if `must_exist`, else do nothing.
    """
    cursor = conn.cursor()
    exists = cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='silence_scores'"
    ).fetchone()
    if not exists:
        if must_exist:
            raise sqlite3.OperationalError(
                "table silence_scores does not exist (run injectdb table creation first)"
            )
        return
    present = {r[1] for r in cursor.execute("PRAGMA table_info(silence_scores)")}
    for col, coltype in SILENCE_SCORE_PROVENANCE_COLUMNS.items():
        if col not in present:
            cursor.execute(f"ALTER TABLE silence_scores ADD COLUMN {col} {coltype}")
            logger.info(f"silence_scores: added column {col}")
    conn.commit()


def add_silence_score(
    conn: sqlite3.Connection, csv_file: str, replace: bool = False
) -> None:
    """
    Import silence scores from a CSV file into the silence_scores table.

    The CSV is the output of the silence-score tool. Each row is matched to an
    origin via the optional `origin_id` column; when absent, the preferred origin
    for the event is used.

    Provenance columns (`cache_fingerprint`, `scored_at`, `exclude_networks`,
    `exclude_stations`) are optional; they are stored as NULL when missing.
    Existing databases are migrated automatically.

    By default rows are upserted (INSERT OR REPLACE on origin_id). To avoid
    mixing scores computed from different activity caches, the import is
    refused when the table already holds a cache_fingerprint different from
    the incoming one, unless `replace` is True, in which case the table is
    emptied first (same transaction).

    Args:
        conn: SQLite database connection
        csv_file: Path to the silence score CSV file
        replace: Empty silence_scores before importing

    Raises:
        ValueError: CSV unreadable, missing required columns, or fingerprint
            conflict without `replace`.
    """
    try:
        df = pd.read_csv(csv_file, low_memory=False)
    except Exception as e:
        raise ValueError(f"Error reading CSV file '{csv_file}': {e}") from e

    required_columns = ["event_id"] + SILENCE_SCORE_BASE_COLUMNS
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"CSV file '{csv_file}' is missing required columns: "
            f"{', '.join(missing_columns)}"
        )

    provenance_cols = list(SILENCE_SCORE_PROVENANCE_COLUMNS)
    missing_prov = [c for c in provenance_cols if c not in df.columns]
    if missing_prov:
        logger.warning(
            f"CSV has no provenance columns {missing_prov}; stored as NULL"
        )
        for c in missing_prov:
            df[c] = None

    _ensure_silence_scores_schema(conn)

    # Load preferred origins from DB into memory for fast lookup (event_id → origin_id)
    cursor = conn.cursor()
    has_origin_id_col = "origin_id" in df.columns

    if has_origin_id_col:
        # Build set of known origin ids for validation
        cursor.execute("SELECT id FROM origins")
        known_origins = {r[0] for r in cursor.fetchall()}
        df_matched = df[df["origin_id"].notna()].copy()
        skipped_no_origin = int((~df_matched["origin_id"].isin(known_origins)).sum())
        df_matched = df_matched[df_matched["origin_id"].isin(known_origins)]
        skipped_no_event = 0
    else:
        cursor.execute("SELECT event_id, id FROM origins WHERE preferred = 1")
        preferred = {r[0]: r[1] for r in cursor.fetchall()}
        df_matched = df.copy()
        df_matched["origin_id"] = df_matched["event_id"].map(preferred)
        skipped_no_event = int(df_matched["origin_id"].isna().sum())
        skipped_no_origin = 0
        df_matched = df_matched[df_matched["origin_id"].notna()]

    insert_cols = (
        ["origin_id", "event_id"] + SILENCE_SCORE_BASE_COLUMNS + provenance_cols
    )
    # Replace NaN with None for SQLite (object dtype so None survives)
    data = df_matched[insert_cols].astype(object)
    data = data.where(pd.notna(data), None)
    rows = [tuple(r) for r in data.itertuples(index=False, name=None)]

    # Guard against mixing scores from different activity caches
    incoming_fps = {r for r in data["cache_fingerprint"].tolist() if r is not None}
    if not replace and incoming_fps:
        existing_fps = {
            r[0]
            for r in cursor.execute(
                "SELECT DISTINCT cache_fingerprint FROM silence_scores "
                "WHERE cache_fingerprint IS NOT NULL"
            )
        }
        conflict = existing_fps - incoming_fps
        if conflict:
            raise ValueError(
                "silence_scores already contains scores with cache_fingerprint "
                f"{sorted(conflict)} different from the CSV's {sorted(incoming_fps)}; "
                "use --replace-silence-scores to replace them"
            )

    try:
        cursor.execute("BEGIN TRANSACTION")
        if replace:
            cursor.execute("DELETE FROM silence_scores")
        cursor.executemany(
            f"""
            INSERT OR REPLACE INTO silence_scores ({', '.join(insert_cols)})
            VALUES ({', '.join('?' * len(insert_cols))})
            """,
            rows,
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Unexpected error in add_silence_score: {e}")
        try:
            conn.rollback()
        except Exception as rollback_error:
            logger.error(f"Error during rollback: {rollback_error}")
        raise

    total = len(df)
    n_null = int(data["score"].isna().sum())
    msg = (
        f"Silence scores: {len(rows)}/{total} inserted"
        + (" (table replaced)" if replace else "")
        + f", {n_null} with NULL score"
        + (f", {skipped_no_event} event not found" if skipped_no_event else "")
        + (f", {skipped_no_origin} origin not found" if skipped_no_origin else "")
    )
    logger.info(msg)
    print(f"  {msg}")
    if incoming_fps:
        print(f"  cache_fingerprint: {', '.join(sorted(incoming_fps))}")
    n_fp = cursor.execute(
        "SELECT COUNT(DISTINCT cache_fingerprint) FROM silence_scores"
    ).fetchone()[0]
    if n_fp > 1:
        logger.warning(f"silence_scores holds {n_fp} distinct cache_fingerprint values")


def is_noise(n: int, k: int, rule: str) -> bool:
    """Noise decision from n classified traces, k of them labelled NO.

    Shared by the import report and the event-type application (see
    PLAN_spectrocnn_v20_injection.md section 5).
    """
    if rule not in TRACE_NOISE_RULES:
        raise ValueError(f"unknown trace noise rule {rule!r}; choose one of {TRACE_NOISE_RULES}")
    if n <= 0:
        return False
    if k == n:
        return True  # every trace NO: noise under every rule
    if rule == "api":
        return False
    max_other = {"ge75_le1": 1, "ge75_le2": 2}[rule]
    return (n - k) <= max_other and k / n >= 0.75


def fake_reason(status, skip_reason, pred_class, n, k, n_ok, n_ok_NO, silence) -> Optional[str]:
    """Fake-event rule `fake_silence`: the reason an event is fake, or None.

    silence is the silence score of the preferred origin (fraction, weighted by station
    activity, of the active nearby stations that did not pick the event). None/NaN: not fake.

    - noise_silent: classified, >= 75 % of the traces NO and <= 1 other (ge75_le1), silence >= 0.4
    - no_usable_trace_silent: skipped for "no usable trace", silence >= 0.4
    - mass_movement_noise: class RS or LS, <= 2 usable traces not NO (n_ok - n_ok_NO),
      silence >= 0.6 (v20 puts noise in RS/LS)
    - noise_silent_2: classified, >= 75 % of the traces NO and exactly 2 others, silence >= 0.8
      (Alceste 2010-2023: 4 346 more fakes for ~48 real events lost by the agency estimate; with
      silence >= 0.4 the 5 865 events would hold 2.6 % real events)
    """
    def _num(v):
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v

    silence = _num(silence)
    if silence is None:
        return None
    if status == "skipped":
        if str(skip_reason or "").startswith("no usable trace") and silence >= FAKE_SILENCE_MIN:
            return "no_usable_trace_silent"
        return None
    if status != "classified":
        return None
    n, k = _num(n), _num(k)
    if n is not None and k is not None and is_noise(int(n), int(k), "ge75_le1") \
            and silence >= FAKE_SILENCE_MIN:
        return "noise_silent"
    n_ok, n_ok_NO = _num(n_ok), _num(n_ok_NO)
    if pred_class in ("RS", "LS") and n_ok is not None and n_ok_NO is not None \
            and (n_ok - n_ok_NO) <= FAKE_MASS_MOVEMENT_MAX_NON_NO \
            and silence >= FAKE_MASS_MOVEMENT_SILENCE_MIN:
        return "mass_movement_noise"
    if n is not None and k is not None and int(n) - int(k) == 2 and is_noise(int(n), int(k), "ge75_le2") \
            and silence >= FAKE_SILENT_2_SILENCE_MIN:
        return "noise_silent_2"
    return None


def far_silent_big(mlv, n_auto_stations, dmin_auto_km, silence) -> bool:
    """True for a fake made of distant picks (fake_silence case far_silent_big, see FAR_SILENT_BIG_DMIN_KM).

    mlv: preferred magnitude of the preferred origin; n_auto_stations: distinct stations with a used (time weight > 0)
    automatic pick; dmin_auto_km: epicentral distance of the nearest of them; silence: silence score. A missing value
    never makes an event fake.
    """
    def _ok(v):
        return v is not None and not (isinstance(v, float) and math.isnan(v))

    if not all(_ok(v) for v in (mlv, n_auto_stations, dmin_auto_km, silence)):
        return False
    return dmin_auto_km > FAR_SILENT_BIG_DMIN_KM and silence >= FAR_SILENT_BIG_SILENCE_MIN \
        and mlv >= FAR_SILENT_BIG_MLV_MIN and n_auto_stations <= FAR_SILENT_BIG_MAX_STATIONS


def small_event(mlv, n_auto_stations) -> bool:
    """True for a small event seen by few PhaseNet stations: never called fake (see SMALL_EVENT_MLV_MAX).

    mlv is the preferred magnitude of the preferred origin, n_auto_stations the number of distinct stations
    with a used (time weight > 0) automatic pick. A missing value never protects.
    """
    def _ok(v):
        return v is not None and not (isinstance(v, float) and math.isnan(v))

    return _ok(mlv) and _ok(n_auto_stations) and mlv < SMALL_EVENT_MLV_MAX \
        and n_auto_stations <= SMALL_EVENT_MAX_STATIONS


def _file_sha256(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _spectrocnn_default_paths(events_csv: str, traces_csv, skipped_csv):
    base = events_csv[:-4] if events_csv.endswith(".csv") else events_csv
    if base.endswith(".events"):
        base = base[: -len(".events")]
    return traces_csv or f"{base}.traces.csv", skipped_csv or f"{base}.skipped.csv"


def _to_sql_objects(df: pd.DataFrame) -> pd.DataFrame:
    """object dtype with None instead of NaN, so that SQLite stores NULL."""
    out = df.astype(object)
    return out.where(pd.notna(out), None)


def _flag_to_int(series: pd.Series) -> pd.Series:
    mapped = series.map(
        {True: 1, False: 0, "True": 1, "False": 0, "true": 1, "false": 0, 1: 1, 0: 0, 1.0: 1, 0.0: 0}
    )
    return mapped


def add_spectrocnn_run(
    conn: sqlite3.Connection,
    events_csv: str,
    run_id: str,
    spectrogram_standard: Optional[str] = None,
    traces_csv: Optional[str] = None,
    skipped_csv: Optional[str] = None,
    replace: bool = False,
    notes: Optional[str] = None,
    import_traces: bool = True,
) -> dict:
    """Step A: import a spectrocnn 6-class run. Does not touch events.event_type.

    Writes spectrocnn_runs (1 row), spectrocnn_events (classified + skipped events
    present in `events`) and spectrocnn_traces. Everything is one transaction.

    Raises:
        ValueError: unreadable CSV, missing required column, model/weights/noise_bias
            not unique in the file, or `run_id` already present without `replace`.
    """
    traces_csv, skipped_csv = _spectrocnn_default_paths(events_csv, traces_csv, skipped_csv)

    try:
        ev = pd.read_csv(events_csv, low_memory=False)
    except Exception as e:
        raise ValueError(f"Error reading CSV file '{events_csv}': {e}") from e
    # Merged form: one row per event with status classified / skipped (+ skip_reason)
    sk_inline = None
    if "status" in ev.columns:
        bad = set(ev["status"].dropna().unique()) - {"classified", "skipped"}
        if bad or ev["status"].isna().any():
            raise ValueError(f"column 'status' of '{events_csv}' must be classified or skipped")
        sk_inline = ev.loc[ev["status"] == "skipped", ["event_id"]].copy()
        sk_inline["reason"] = (ev.loc[ev["status"] == "skipped", "skip_reason"]
                               if "skip_reason" in ev.columns else None)
        ev = ev[ev["status"] == "classified"].drop(columns=["status"])
    missing = [c for c in SPECTROCNN_EVENTS_REQUIRED if c not in ev.columns]
    if missing:
        raise ValueError(
            f"CSV file '{events_csv}' is missing required columns: {', '.join(missing)}"
        )
    prov = {}
    for c in ("model", "weights", "noise_bias"):
        vals = ev[c].dropna().unique()
        if len(vals) != 1:
            raise ValueError(
                f"column '{c}' of '{events_csv}' must hold a single value, found {len(vals)}"
            )
        prov[c] = vals[0].item() if hasattr(vals[0], "item") else vals[0]
    for c in SPECTROCNN_EVENTS_OPTIONAL:
        if c not in ev.columns:
            ev[c] = None
    ev["n_traces"] = ev["proba_count"]

    have_traces = bool(import_traces and traces_csv and os.path.exists(traces_csv))
    if import_traces and not have_traces:
        logger.warning(f"No traces file ({traces_csv}): traces not imported")
    sk = None
    if skipped_csv and os.path.exists(skipped_csv):
        try:
            sk = pd.read_csv(skipped_csv)
        except Exception as e:
            raise ValueError(f"Error reading CSV file '{skipped_csv}': {e}") from e
        if "event_id" not in sk.columns:
            raise ValueError(f"CSV file '{skipped_csv}' has no event_id column")
    if sk_inline is not None:
        sk = sk_inline if sk is None else pd.concat([sk, sk_inline], ignore_index=True)

    cursor = conn.cursor()
    _ensure_spectrocnn_schema(conn)
    exists = cursor.execute(
        "SELECT 1 FROM spectrocnn_runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    if exists and not replace:
        raise ValueError(
            f"spectrocnn run '{run_id}' already exists; use --replace-spectrocnn-run to replace it"
        )

    known = {r[0] for r in cursor.execute("SELECT event_id FROM events")}
    in_db = ev["event_id"].isin(known)
    unknown = ev.loc[~in_db, "event_id"].tolist()
    ev = ev[in_db]
    if sk is not None:
        sk = sk[sk["event_id"].isin(known) & ~sk["event_id"].isin(set(ev["event_id"]))]
        sk = sk.drop_duplicates("event_id")
    if unknown:
        logger.warning(
            f"{len(unknown)} classified event_id not in the database (first 5: {unknown[:5]})"
        )

    ev_rows = _to_sql_objects(ev[["event_id"] + SPECTROCNN_EVENTS_DB_COLUMNS])
    event_ins_cols = ["run_id", "event_id", "status"] + SPECTROCNN_EVENTS_DB_COLUMNS
    rows_ev = [
        (run_id, r[0], "classified") + tuple(r[1:])
        for r in ev_rows.itertuples(index=False, name=None)
    ]
    rows_sk = []
    if sk is not None and len(sk):
        reason = sk["reason"] if "reason" in sk.columns else pd.Series([None] * len(sk))
        rows_sk = [
            (run_id, e, "skipped", None if pd.isna(rs) else rs)
            for e, rs in zip(sk["event_id"], reason)
        ]

    n_traces = 0
    try:
        cursor.execute("BEGIN TRANSACTION")
        if exists and replace:
            for t in ("spectrocnn_traces", "spectrocnn_events", "spectrocnn_runs"):
                cursor.execute(f"DELETE FROM {t} WHERE run_id = ?", (run_id,))
        cursor.execute(
            """INSERT INTO spectrocnn_runs
               (run_id, model, weights, noise_bias, spectrogram_standard, events_csv,
                events_sha256, traces_csv, traces_sha256, n_events, n_skipped, n_traces,
                imported_at, notes)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id, str(prov["model"]), str(prov["weights"]), float(prov["noise_bias"]),
                spectrogram_standard, os.path.abspath(events_csv), _file_sha256(events_csv),
                os.path.abspath(traces_csv) if have_traces else None,
                _file_sha256(traces_csv) if have_traces else None,
                len(rows_ev), len(rows_sk), 0,
                datetime.now(timezone.utc).isoformat(), notes,
            ),
        )
        cursor.executemany(
            f"INSERT INTO spectrocnn_events ({', '.join(event_ins_cols)}) "
            f"VALUES ({', '.join('?' * len(event_ins_cols))})",
            rows_ev,
        )
        cursor.executemany(
            "INSERT INTO spectrocnn_events (run_id, event_id, status, skip_reason) VALUES (?,?,?,?)",
            rows_sk,
        )
        if have_traces:
            tr_cols = ["run_id", "event_id", "trace_id"] + SPECTROCNN_TRACES_DB_COLUMNS
            sql = (
                f"INSERT OR REPLACE INTO spectrocnn_traces ({', '.join(tr_cols)}) "
                f"VALUES ({', '.join('?' * len(tr_cols))})"
            )
            for chunk in pd.read_csv(traces_csv, chunksize=200_000, low_memory=False):
                miss = [c for c in SPECTROCNN_TRACES_REQUIRED if c not in chunk.columns]
                if miss:
                    raise ValueError(
                        f"CSV file '{traces_csv}' is missing required columns: {', '.join(miss)}"
                    )
                chunk = chunk[chunk["event_id"].isin(known)].copy()
                if chunk.empty:
                    continue
                parts = chunk["trace_id"].astype(str).str.split(".", n=3, expand=True)
                for i, c in enumerate(["network", "station", "location", "band"]):
                    if c not in chunk.columns:
                        chunk[c] = parts[i] if i in parts.columns else None
                for c in SPECTROCNN_TRACES_DB_COLUMNS:
                    if c not in chunk.columns:
                        chunk[c] = None
                chunk["has_pick"] = _flag_to_int(chunk["has_pick"])
                data = _to_sql_objects(chunk[["event_id", "trace_id"] + SPECTROCNN_TRACES_DB_COLUMNS])
                cursor.executemany(
                    sql,
                    [(run_id,) + tuple(r) for r in data.itertuples(index=False, name=None)],
                )
                n_traces += len(data)
            cursor.execute(
                "UPDATE spectrocnn_runs SET n_traces = ? WHERE run_id = ?", (n_traces, run_id)
            )
        conn.commit()
    except Exception as e:
        logger.error(f"Error in add_spectrocnn_run: {e}")
        try:
            conn.rollback()
        except Exception as rollback_error:
            logger.error(f"Error during rollback: {rollback_error}")
        raise

    stats = {
        "events": len(rows_ev),
        "skipped": len(rows_sk),
        "traces": n_traces,
        "unknown_event_ids": len(unknown),
    }
    msg = (
        f"spectrocnn run '{run_id}': {stats['events']} events, {stats['skipped']} skipped, "
        f"{stats['traces']} traces imported, {stats['unknown_event_ids']} unknown event_id"
        + (" (run replaced)" if exists else "")
    )
    logger.info(msg)
    print(f"  {msg}")
    return stats


def _ensure_spectrocnn_schema(conn: sqlite3.Connection) -> None:
    """Create the spectrocnn tables and add the events columns (idempotent)."""
    cursor = conn.cursor()
    for sql in SPECTROCNN_TABLES_SQL:
        cursor.execute(sql)
    if cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'"
    ).fetchone():
        for col, coltype in SPECTROCNN_EVENT_COLUMNS.items():
            _ensure_column(cursor, "events", col, coltype)
    conn.commit()


def _spectrocnn_category(event_type, source) -> str:
    """'null' (no type yet) | 'spectrocnn' (old 2-class model) | 'agency'."""
    if event_type is None or (isinstance(event_type, float) and math.isnan(event_type)):
        return "null"
    if source == "spectrocnn":
        return "spectrocnn"
    return "agency"


def apply_spectrocnn_event_type(
    conn: sqlite3.Connection,
    run_id: str,
    noise_rule: str = DEFAULT_NOISE_RULE,
    overwrite_spectrocnn: bool = True,
    dry_run: bool = True,
    report_csv: Optional[str] = None,
) -> dict:
    """Step B: write the v20 classification into events (re-runnable, dry run by default).

    Rules per event (only events of `run_id`): see PLAN_spectrocnn_v20_injection.md 6.2.
    spectrocnn_* columns are always written for classified events; event_type only for
    events with no type, or typed by the old 2-class model when `overwrite_spectrocnn`.
    Agency-typed events never change type (only their SPECTROCNN JSON key / agency row).
    With noise_rule='fake_silence' the decision uses the silence score too (see fake_reason):
    fake events (skipped ones included) get class NO and type 'not existing', v20 NO events
    that are not fake keep their previous type, and events.spectrocnn_fake_reason is written.
    Besides the fake_reason cases, fake_silence calls fake an event of distant picks (far_silent_big: nearest used
    automatic pick > 120 km, silence >= 0.9, MLv >= 2.5, <= 6 automatic stations).
    A would-be fake small event (small_event: MLv < 0.5, <= 6 automatic stations) is protected instead:
    no fake reason, spectrocnn_doubt_reason 'small_event', typed from its v20 class ('earthquake' for NO)
    with events.event_type_certainty 'suspected'; every other event of the run gets 'known'.
    A skipped event that is not fake and has no type at all (no agency, no earlier type) is typed
    'earthquake' / 'suspected' with spectrocnn_doubt_reason 'no_classification'.
    With `dry_run` everything is rolled back and only the report is returned.
    """
    if noise_rule not in NOISE_RULES:
        raise ValueError(f"unknown noise rule {noise_rule!r}; choose one of {NOISE_RULES}")
    cursor = conn.cursor()
    if not cursor.execute(
        "SELECT 1 FROM spectrocnn_runs WHERE run_id = ?", (run_id,)
    ).fetchone():
        raise ValueError(f"spectrocnn run '{run_id}' not found (import it with --add-spectrocnn-run)")

    fake_rule = noise_rule == FAKE_SILENCE_RULE
    silence_sql = "NULL"
    small_sql = "NULL AS mlv, NULL AS n_auto_sta, NULL AS dmin_auto_km"
    silence_join = ""
    if fake_rule:
        if not cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='silence_scores'"
        ).fetchone():
            raise ValueError("noise rule fake_silence needs the silence_scores table (--add-silence-score)")
        # raw score of the preferred origin (the event_coordinates view rounds it to 2 decimals)
        silence_sql = "ss.score"
        small_sql = f"""(SELECT m.magnitude FROM magnitudes m
                         WHERE m.origin_id = o.id AND m.preferred = 1 LIMIT 1) AS mlv,
                        (SELECT COUNT(DISTINCT p.station_name)
                         FROM arrivals a JOIN picks p ON p.id = a.pick_id
                         WHERE a.origin_id = o.id AND a.time_weight > 0
                           AND COALESCE(p.evaluation_mode, '') != 'manual') AS n_auto_sta,
                        (SELECT MIN(a.distance) * {KM_PER_DEGREE}
                         FROM arrivals a JOIN picks p ON p.id = a.pick_id
                         WHERE a.origin_id = o.id AND a.time_weight > 0
                           AND COALESCE(p.evaluation_mode, '') != 'manual') AS dmin_auto_km"""
        silence_join = """LEFT JOIN origins o ON o.event_id = e.event_id AND o.preferred = 1
                          LEFT JOIN silence_scores ss ON ss.origin_id = o.id"""
    df = pd.read_sql_query(
        f"""SELECT se.event_id, se.status, se.skip_reason, se.pred_class, se.hdq50, se.hdq50mad,
                  se.p_NO_median, se.n_traces, se.n_traces_NO, se.n_ok, se.n_ok_NO,
                  e.event_type AS old_event_type, e.event_type_source AS old_source,
                  e.nb_agencies, {silence_sql} AS silence, {small_sql}
           FROM spectrocnn_events se JOIN events e ON e.event_id = se.event_id
           {silence_join}
           WHERE se.run_id = ?""",
        conn,
        params=(run_id,),
    )
    if df["event_id"].duplicated().any():
        raise ValueError("several preferred origins for some events: silence score ambiguous")

    if fake_rule:
        df["fake_reason"] = [
            fake_reason(*r) for r in df[["status", "skip_reason", "pred_class", "n_traces",
                                         "n_traces_NO", "n_ok", "n_ok_NO", "silence"]]
            .itertuples(index=False, name=None)
        ]
        far = [fr is None and far_silent_big(m, ns, dk, sil) for fr, m, ns, dk, sil in
               zip(df["fake_reason"], df["mlv"], df["n_auto_sta"], df["dmin_auto_km"], df["silence"])]
        df.loc[far, "fake_reason"] = "far_silent_big"
    else:
        df["fake_reason"] = None
    # small-event protection: a would-be fake small event is typed 'suspected' instead
    df["doubt_reason"] = [
        DOUBT_SMALL_EVENT if fr is not None and small_event(m, ns) else None
        for fr, m, ns in zip(df["fake_reason"], df["mlv"], df["n_auto_sta"])
    ]
    doubt_all = df["doubt_reason"].notna()
    df.loc[doubt_all, "fake_reason"] = None
    df["fake"] = df["fake_reason"].notna()
    df["category"] = [
        _spectrocnn_category(t, s) for t, s in zip(df["old_event_type"], df["old_source"])
    ]
    # fake_silence also types the skipped events it calls fake; other skipped rows only get the run id
    cls = df[(df["status"] == "classified") | df["fake"] | doubt_all].copy()
    skipped = df[(df["status"] == "skipped") & ~df["fake"] & ~doubt_all]
    untyped = skipped[skipped["old_event_type"].isna() & skipped["old_source"].isna()]

    n = cls["n_traces"].fillna(0).astype(int)
    k = cls["n_traces_NO"].fillna(0).astype(int)
    if fake_rule:
        noise = cls["fake"].astype(bool)
    else:
        noise = pd.Series(
            [is_noise(int(a), int(b), noise_rule) for a, b in zip(n, k)], index=cls.index, dtype=bool
        )
    cls["spectrocnn_class"] = cls["pred_class"].where(~noise, "NO")
    cls["turned_noise"] = noise & (cls["pred_class"] != "NO")
    cls["new_event_type"] = cls["spectrocnn_class"].map(SPECTROCNN_CLASS_EVENT_TYPE)
    if fake_rule:
        # v20 NO that the silence score does not confirm: no v20 type, the previous one stays
        cls.loc[(cls["spectrocnn_class"] == "NO") & ~cls["fake"], "new_event_type"] = None
    doubt = cls["doubt_reason"].notna()
    cls.loc[doubt & cls["new_event_type"].isna(), "new_event_type"] = SMALL_EVENT_TYPE
    cls["probability"] = cls["hdq50"].where(~cls["turned_noise"], cls["p_NO_median"])
    cls["certainty"] = cls["hdq50mad"].where(~cls["turned_noise"], None)
    has_type = cls["new_event_type"].notna()
    cls["write_type"] = has_type & ((cls["category"] == "null") | (
        (cls["category"] == "spectrocnn") & bool(overwrite_spectrocnn)
    ))
    # the agency's type stays 'known'; a type written from v20 is 'suspected' for a protected small event
    cls["type_certainty"] = ["suspected" if d and c != "agency" else "known"
                             for d, c in zip(doubt, cls["category"])]
    changed = cls[cls["write_type"] & (cls["new_event_type"] != cls["old_event_type"])]

    def counts(where: str = "") -> dict:
        return {
            (r[0] or "NULL"): r[1]
            for r in cursor.execute(
                f"SELECT event_type, COUNT(*) FROM events {where} GROUP BY event_type"
            )
        }

    before = counts()
    before_cat = cls["category"].value_counts().to_dict()

    def _nan_none(v):
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v

    try:
        cursor.execute("BEGIN TRANSACTION")
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS event_type_agencies (
                   event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
                   agency_name TEXT NOT NULL, event_type TEXT NOT NULL,
                   PRIMARY KEY (event_id, agency_name))"""
        )
        cursor.executemany(
            """UPDATE events SET spectrocnn_run_id = ?, spectrocnn_fake_reason = NULL,
                      spectrocnn_doubt_reason = NULL WHERE event_id = ?""",
            [(run_id, e) for e in skipped["event_id"]],
        )
        if fake_rule:
            cursor.executemany(
                """UPDATE events SET event_type = ?, event_type_source = 'spectrocnn',
                          event_type_agencies_json = ?, event_type_certainty = 'suspected',
                          spectrocnn_doubt_reason = ?
                   WHERE event_id = ?""",
                [(SMALL_EVENT_TYPE, json.dumps({"SPECTROCNN": SMALL_EVENT_TYPE}), DOUBT_NO_CLASSIFICATION, e)
                 for e in untyped["event_id"]],
            )
        station_count = [
            None if st == "skipped" else int(nt) for st, nt in zip(cls["status"], n)
        ]
        cursor.executemany(
            """UPDATE events SET spectrocnn_probability = ?, spectrocnn_station_count = ?,
                      spectrocnn_certainty = ?, spectrocnn_class = ?, spectrocnn_run_id = ?,
                      spectrocnn_noise_rule = ?, spectrocnn_fake_reason = ?, spectrocnn_doubt_reason = ?,
                      event_type_certainty = ?
               WHERE event_id = ?""",
            [
                (_nan_none(p), nt, _nan_none(c), sc, run_id, noise_rule, _nan_none(fr), _nan_none(dr), tc, e)
                for e, p, nt, c, sc, fr, dr, tc in zip(
                    cls["event_id"], cls["probability"], station_count, cls["certainty"],
                    cls["spectrocnn_class"], cls["fake_reason"], cls["doubt_reason"], cls["type_certainty"]
                )
            ],
        )
        w = cls[cls["write_type"]]
        cursor.executemany(
            """UPDATE events SET event_type = ?, event_type_source = 'spectrocnn',
                      event_type_agencies_json = ?
               WHERE event_id = ?""",
            [(t, json.dumps({"SPECTROCNN": t}), e) for e, t in zip(w["event_id"], w["new_event_type"])],
        )
        a = cls[(cls["category"] == "agency") & has_type]
        cursor.executemany(
            """UPDATE events SET event_type_agencies_json = CASE
                      WHEN json_valid(event_type_agencies_json)
                      THEN json_set(event_type_agencies_json, '$.SPECTROCNN', ?)
                      ELSE json_object('SPECTROCNN', ?) END
               WHERE event_id = ?""",
            [(t, t, e) for e, t in zip(a["event_id"], a["new_event_type"])],
        )
        up = cls[cls["write_type"] | ((cls["category"] == "agency") & has_type)]
        cursor.executemany(
            """INSERT INTO event_type_agencies (event_id, agency_name, event_type)
               VALUES (?, 'SPECTROCNN', ?)
               ON CONFLICT(event_id, agency_name) DO UPDATE SET event_type = excluded.event_type""",
            list(zip(up["event_id"], up["new_event_type"])),
        )
        after = counts()
        if dry_run:
            conn.rollback()
        else:
            conn.commit()
    except Exception as e:
        logger.error(f"Error in apply_spectrocnn_event_type: {e}")
        try:
            conn.rollback()
        except Exception as rollback_error:
            logger.error(f"Error during rollback: {rollback_error}")
        raise

    nb = changed.loc[changed["new_event_type"] == NOISE_EVENT_TYPE, "nb_agencies"].fillna(0)
    noise_by_agencies = {
        "0": int((nb == 0).sum()),
        "1": int((nb == 1).sum()),
        ">=2": int((nb >= 2).sum()),
    }
    crosstab = (
        changed.assign(old=changed["old_event_type"].fillna("NULL"))
        .groupby(["old", "new_event_type"]).size().to_dict()
    )
    if report_csv:
        rep = changed[
            ["event_id", "old_event_type", "old_source", "new_event_type", "pred_class",
             "spectrocnn_class", "fake_reason", "n_traces", "n_traces_NO", "nb_agencies"]
        ].copy()
        for c in ("n_traces", "n_traces_NO", "nb_agencies"):
            rep[c] = rep[c].astype("Int64")
        rep.to_csv(report_csv, index=False)

    result = {
        "dry_run": dry_run,
        "noise_rule": noise_rule,
        "events_in_run": len(cls),
        "skipped": len(skipped),
        "classified_by_category": before_cat,
        "n_changed": len(changed),
        "event_type_before": before,
        "event_type_after": after,
        "crosstab": crosstab,
        "turned_noise_by_nb_agencies": noise_by_agencies,
        "class_counts": cls["spectrocnn_class"].value_counts().to_dict(),
    }
    if fake_rule:
        fk = df[df["fake"]]
        nbf = fk["nb_agencies"].fillna(0)
        result["fake_by_reason"] = fk["fake_reason"].value_counts().to_dict()
        result["fake_by_nb_agencies"] = {
            "0": int((nbf == 0).sum()), "1": int((nbf == 1).sum()), ">=2": int((nbf >= 2).sum()),
        }
        result["silence_missing"] = int(df["silence"].isna().sum())
        result["doubtful_small_events"] = int(doubt_all.sum())
        result["unclassified_typed_suspected"] = len(untyped)
    print(
        f"  spectrocnn event_type ({'DRY RUN, nothing written' if dry_run else 'committed'}), "
        f"run '{run_id}', rule {noise_rule}:"
    )
    print(f"    classified {len(cls)}, skipped {len(skipped)}, category {before_cat}")
    print(f"    event_type changes: {len(changed)}; class counts {result['class_counts']}")
    print(f"    turned 'not existing' by nb_agencies: {noise_by_agencies}")
    if fake_rule:
        print(f"    fake by reason: {result['fake_by_reason']}; by nb_agencies (agency type kept): "
              f"{result['fake_by_nb_agencies']}; events without silence score: {result['silence_missing']}")
        print(f"    small events protected (MLv < {SMALL_EVENT_MLV_MAX}, <= {SMALL_EVENT_MAX_STATIONS} automatic "
              f"stations), typed 'suspected' instead of fake: {result['doubtful_small_events']}")
        print(f"    skipped, not fake and untyped -> earthquake 'suspected': {result['unclassified_typed_suspected']}")
    for (old, new), c in sorted(crosstab.items(), key=lambda x: -x[1]):
        print(f"      {old} -> {new}: {c}")
    return result


# Columns of events written by set_event_type, as an event_type decisions CSV holds them
# (dbclust-postproc `postproc event-type decide`).
SET_EVENT_TYPE_COLUMNS = (
    "event_type", "event_type_source", "event_type_consensus", "event_type_certainty",
    "event_type_agencies_json", "spectrocnn_run_id", "spectrocnn_class", "spectrocnn_noise_rule",
    "spectrocnn_fake_reason", "spectrocnn_doubt_reason", "spectrocnn_probability", "spectrocnn_certainty",
    "spectrocnn_station_count",
)
EVENT_TYPE_CERTAINTIES = ("known", "suspected")


def _decisions_errors(df: pd.DataFrame, cursor: sqlite3.Cursor) -> list[str]:
    """Reasons to refuse a decisions table (empty list: it can be written)."""
    from obspy.core.event.header import EventType

    errors = []
    dup = df["event_id"][df["event_id"].duplicated()]
    if len(dup):
        errors.append(f"{len(dup)} duplicated event_id, e.g. {dup.iloc[0]}")
    known_types = set(EventType)
    bad = sorted(set(df["event_type"].dropna()) - known_types)
    if bad:
        errors.append(f"event_type not in QuakeML: {bad}")
    bad = sorted(set(df["event_type_certainty"].dropna()) - set(EVENT_TYPE_CERTAINTIES))
    if bad:
        errors.append(f"event_type_certainty not in {EVENT_TYPE_CERTAINTIES}: {bad}")
    n_bad_json, bad_agency_types = 0, set()
    for v in df["event_type_agencies_json"].dropna():
        try:
            agencies = json.loads(v)
        except ValueError:
            agencies = None
        if not isinstance(agencies, dict):
            n_bad_json += 1
            continue
        # every agency value becomes a row of event_type_agencies: it must be a QuakeML event type
        bad_agency_types.update(json.dumps(t) for t in agencies.values()
                                if not isinstance(t, str) or t not in known_types)
    if n_bad_json:
        errors.append(f"{n_bad_json} event_type_agencies_json values are not a JSON object")
    if bad_agency_types:
        errors.append(f"event_type_agencies_json agency types not in QuakeML: {sorted(bad_agency_types)}")
    runs = {r[0] for r in cursor.execute("SELECT run_id FROM spectrocnn_runs")}
    bad = sorted(set(df["spectrocnn_run_id"].dropna()) - runs)
    if bad:
        errors.append(f"spectrocnn_run_id not in spectrocnn_runs: {bad}")
    return errors


def set_event_type(
    conn: sqlite3.Connection,
    decisions_csv: str,
    dry_run: bool = True,
    report_csv: Optional[str] = None,
) -> dict:
    """Write event_type decisions made elsewhere into events; decides nothing (dry run by default).

    `decisions_csv` holds one row per event: `event_id` and every column of SET_EVENT_TYPE_COLUMNS (other
    columns are ignored). Each listed event gets these columns exactly as given, an empty cell writing NULL;
    events not listed are left alone. The table event_type_agencies of a listed event is rebuilt from its
    event_type_agencies_json ({agency: event_type}). Refused as a whole, before any write, if an event_id is
    duplicated or not in the database, or a value is invalid (event_type outside QuakeML's list, certainty not
    known/suspected, JSON not an object or an agency type outside QuakeML's list, spectrocnn_run_id not imported).
    The report CSV is written before the commit, so a report that cannot be written leaves the database unchanged.
    """
    df = pd.read_csv(decisions_csv, dtype=str, keep_default_na=False, na_values=[""])
    missing = [c for c in ("event_id", *SET_EVENT_TYPE_COLUMNS) if c not in df.columns]
    if missing:
        raise ValueError(f"{decisions_csv}: missing columns {missing}")
    df = df[["event_id", *SET_EVENT_TYPE_COLUMNS]]
    for c in ("spectrocnn_probability", "spectrocnn_certainty"):
        df[c] = pd.to_numeric(df[c], errors="raise")
    df["spectrocnn_station_count"] = pd.to_numeric(df["spectrocnn_station_count"], errors="raise").astype("Int64")
    df = df.astype(object).where(df.notna(), None)

    cursor = conn.cursor()
    errors = _decisions_errors(df, cursor)
    if errors:
        raise ValueError(f"{decisions_csv}: " + "; ".join(errors))

    agency_rows = []
    for e, j in zip(df["event_id"], df["event_type_agencies_json"]):
        if j is not None:
            agency_rows.extend((e, a, t) for a, t in json.loads(j).items())
    sets = ", ".join(f"{c} = d.{c}" for c in SET_EVENT_TYPE_COLUMNS)
    try:
        cursor.execute("BEGIN TRANSACTION")
        cursor.execute("DROP TABLE IF EXISTS temp.event_type_decisions")
        cursor.execute(
            "CREATE TEMP TABLE event_type_decisions (event_id TEXT PRIMARY KEY, "
            + ", ".join(SET_EVENT_TYPE_COLUMNS) + ")"
        )
        cursor.executemany(
            f"INSERT INTO temp.event_type_decisions VALUES ({', '.join('?' * (1 + len(SET_EVENT_TYPE_COLUMNS)))})",
            df.itertuples(index=False, name=None),
        )
        unknown = cursor.execute(
            "SELECT COUNT(*), MIN(d.event_id) FROM temp.event_type_decisions d "
            "LEFT JOIN events e ON e.event_id = d.event_id WHERE e.event_id IS NULL"
        ).fetchone()
        if unknown[0]:
            raise ValueError(f"{decisions_csv}: {unknown[0]} event_id not in the database, e.g. {unknown[1]}")
        before = {(r[0] or "NULL"): r[1]
                  for r in cursor.execute("SELECT event_type, COUNT(*) FROM events GROUP BY event_type")}
        changes = pd.read_sql_query(
            """SELECT e.event_id, e.event_type AS old_event_type, d.event_type AS new_event_type,
                      e.event_type_source AS old_source, d.event_type_source AS new_source
               FROM events e JOIN temp.event_type_decisions d ON d.event_id = e.event_id
               WHERE e.event_type IS NOT d.event_type""",
            conn,
        )
        # Written before the commit: a report that cannot be written leaves the database unchanged.
        if report_csv:
            changes.to_csv(report_csv, index=False)
        cursor.execute(f"UPDATE events SET {sets} FROM temp.event_type_decisions d "
                       "WHERE events.event_id = d.event_id")
        cursor.execute(
            "DELETE FROM event_type_agencies WHERE event_id IN (SELECT event_id FROM temp.event_type_decisions)"
        )
        cursor.executemany(
            "INSERT INTO event_type_agencies (event_id, agency_name, event_type) VALUES (?, ?, ?)", agency_rows
        )
        cursor.execute("DROP TABLE temp.event_type_decisions")
        if dry_run:
            conn.rollback()
        else:
            conn.commit()
    except Exception as e:
        logger.error(f"Error in set_event_type: {e}")
        try:
            conn.rollback()
        except Exception as rollback_error:
            logger.error(f"Error during rollback: {rollback_error}")
        raise

    crosstab = (changes.assign(old=changes["old_event_type"].fillna("NULL"),
                               new=changes["new_event_type"].fillna("NULL"))
                .groupby(["old", "new"]).size().to_dict())
    # Every listed event_id exists and is unique (checked above): derive the counts instead of rescanning events.
    not_listed = sum(before.values()) - len(df)
    after = dict(before)
    for (old, new), c in crosstab.items():
        after[old] -= c
        after[new] = after.get(new, 0) + c
    after = {t: c for t, c in after.items() if c}
    result = {
        "dry_run": dry_run,
        "decisions": len(df),
        "events_not_listed": not_listed,
        "n_changed": len(changes),
        "event_type_before": before,
        "event_type_after": after,
        "crosstab": crosstab,
        "event_type_agencies_rows": len(agency_rows),
    }
    print(f"  set event_type ({'DRY RUN, nothing written' if dry_run else 'committed'}) from {decisions_csv}:")
    print(f"    {len(df)} events written, {not_listed} not listed (left alone), "
          f"{len(changes)} event_type changes, {len(agency_rows)} event_type_agencies rows")
    for (old, new), c in sorted(crosstab.items(), key=lambda x: -x[1]):
        print(f"      {old} -> {new}: {c}")
    return result


def add_compute_localization_quality(conn: sqlite3.Connection) -> None:
    """
    Compute localization quality info and add it to the event table.

    Args:
        conn (sqlite3.Connection): Active connection to the SQLite database.
    """
    cursor = conn.cursor()

    _ensure_column(cursor, "origins", "quality", "TEXT")
    _ensure_column(cursor, "origins", "quality_factor", "DOUBLE")
    _ensure_column(cursor, "origins", "max_likelihood_latitude", "DOUBLE")
    _ensure_column(cursor, "origins", "max_likelihood_longitude", "DOUBLE")
    _ensure_column(cursor, "origins", "max_likelihood_depth", "DOUBLE")
    conn.commit()

    # Fetch data for quality computation
    cursor.execute(
        """
        SELECT
            o.id,
            o.rms,
            o.erh,
            o.erz,
            o.used_phase_count,
            o.minimum_distance,
            o.median_distance,
            o.azimuthal_gap,
            o.secondary_azimuthal_gap,
            o.scatter_volume,
            -- maximum-likelihood hypocenter: stored separately when the
            -- origin is the expectation (SAVE_NLLOC_EXPECTATION), else the origin
            COALESCE(o.max_likelihood_latitude, o.latitude),
            COALESCE(o.max_likelihood_longitude, o.longitude),
            COALESCE(o.max_likelihood_depth, o.depth),
            o.expectation_latitude,
            o.expectation_longitude,
            o.expectation_depth
        FROM
            origins AS o;
        """
    )
    rows = cursor.fetchall()

    # Process each row and update localization quality and quality_factor
    for row in rows:
        (
            origin_id,
            rms,
            erh,
            erz,
            num_phases,
            min_distance,
            median_distance,
            azimuthal_gap,
            secondary_azimuthal_gap,
            scatter_volume,
            origin_latitude,
            origin_longitude,
            origin_depth,
            expectation_latitude,
            expectation_longitude,
            expectation_depth,
        ) = row

        if None in row:
            continue

        dloch = geodesic_distance_km(
            origin_latitude,
            origin_longitude,
            expectation_latitude,
            expectation_longitude,
        )
        if dloch is None:
            # Invalid coordinates (warned): no quality, as for a missing value
            continue

        dz = abs(origin_depth - expectation_depth) / 1000.0

        dloc_hypo = math.sqrt(dloch**2 + dz**2)

        quality_factor, quality = classify_Michele_mod2(
            rms,
            erh,
            erz,
            num_phases,
            min_distance,
            median_distance,
            azimuthal_gap,
            secondary_azimuthal_gap,
            scatter_volume,
            dloch,
            dz,
        )

        # Update the database with the computed quality and quality_factor
        cursor.execute(
            """
            UPDATE origins
            SET quality = ?, quality_factor = ?, nll_epicenters_diff_km = ?, nll_hypocenters_diff_km = ?
            WHERE id = ?;
            """,
            (quality, quality_factor, dloch, dloc_hypo, origin_id),
        )
    conn.commit()


# =============================================================================
# COMPUTED METRICS
# =============================================================================


def _fetch_station_phases(
    cursor: sqlite3.Cursor, origin_id: str
) -> Tuple[dict, dict]:
    """Return (station_phases, reserve_weights) for the used arrivals of an origin.

    station_phases maps station_name -> set({'P', 'S'}); reserve_weights maps
    station_name -> ps_count_weight for stations whose used S pick was
    consolidated from the dbclust reserve pool (picks.reserve_weight).

    Shared helper for compute_origin_station_score() and recompute_ps_ratio().
    Only arrivals with time_weight > 0 are considered.
    """
    _ensure_column(cursor, "picks", "reserve_weight", "DOUBLE")
    cursor.execute(
        """
        SELECT
            p.station_name,
            LOWER(a.name) as phase,
            p.reserve_weight
        FROM arrivals a
        JOIN picks p ON a.pick_id = p.id
        WHERE a.origin_id = ?
          AND a.time_weight > 0
          AND p.station_name IS NOT NULL
        """,
        (origin_id,),
    )
    station_phases: dict = {}
    reserve_weights: dict = {}
    for station_name, phase, reserve_weight in cursor.fetchall():
        if station_name not in station_phases:
            station_phases[station_name] = set()
        if phase.startswith("p"):
            station_phases[station_name].add("P")
        elif phase.startswith("s"):
            station_phases[station_name].add("S")
            if reserve_weight is not None:
                reserve_weights[station_name] = reserve_weight
    return station_phases, reserve_weights


def compute_origin_station_score(conn: sqlite3.Connection) -> None:
    """
    Compute and update station scores for all origins in the database.

    The score is calculated based on the number of P and S phases per station:
    - 2.0 points for stations with both P and S phases
      (1.0 + ps_count_weight when the S was consolidated from the reserve pool)
    - 1.0 point for stations with only P phase
    - 0.5 points for stations with only S phase

    The total score is stored in the 'station_score' column of the origins table.
    """
    logger.info("Computing station scores for all origins...")
    cursor = conn.cursor()

    _ensure_column(cursor, "origins", "station_score", "FLOAT DEFAULT 0.0")

    cursor.execute("SELECT id FROM origins WHERE preferred = 1")
    origins = cursor.fetchall()

    for (origin_id,) in origins:
        station_phases, reserve_weights = _fetch_station_phases(cursor, origin_id)
        _, score, _ = _score_station_phases(station_phases, reserve_weights)

        cursor.execute(
            "UPDATE origins SET station_score = ? WHERE id = ?", (score, origin_id)
        )

    conn.commit()
    logger.info("Station scores computation completed")


def recompute_ps_ratio(conn: sqlite3.Connection) -> None:
    """
    Recompute ps_ratio and ps_station_count for all preferred origins in the database.

    ps_ratio is the ratio of stations with both P and S phases over total stations
    with at least one used phase (time_weight > 0).
    ps_station_count is the number of stations with both P and S phases; a
    station whose S was consolidated from the reserve pool counts its
    ps_count_weight instead of 1 (same weighted value as the dbclust gate).
    """
    logger.info("Recomputing ps_ratio and ps_station_count for all preferred origins...")
    cursor = conn.cursor()

    _ensure_column(cursor, "origins", "ps_ratio", "DOUBLE")
    _ensure_column(cursor, "origins", "ps_station_count", "INTEGER")

    cursor.execute("SELECT id FROM origins WHERE preferred = 1")
    origins = cursor.fetchall()

    for (origin_id,) in origins:
        station_phases, reserve_weights = _fetch_station_phases(cursor, origin_id)
        ps_ratio, _, ps_station_count = _score_station_phases(
            station_phases, reserve_weights
        )

        cursor.execute(
            "UPDATE origins SET ps_ratio = ?, ps_station_count = ? WHERE id = ?",
            (ps_ratio, ps_station_count, origin_id)
        )

    conn.commit()
    logger.info("ps_ratio and ps_station_count recomputation completed")


def recompute_station_and_phase_counts(conn: sqlite3.Connection) -> None:
    """
    Recompute num_stations_10km/30km/150km and P_count/S_count for all preferred
    origins from the arrivals/picks tables already in the database.

    Fixes two bugs from the original injection code:
    - num_stations_* counted arrivals instead of distinct stations, so a station
      with both P and S phases was counted twice.
    - P_count/S_count could be None if a single arrival had no matching pick,
      discarding the count for the whole origin instead of skipping that arrival.
    """
    logger.info("Recomputing station/phase counts for all preferred origins...")
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM origins WHERE preferred = 1")
    origins = cursor.fetchall()

    for (origin_id,) in origins:
        cursor.execute(
            """
            SELECT p.station_name, a.distance, p.phase_hint
            FROM arrivals a
            JOIN picks p ON a.pick_id = p.id
            WHERE a.origin_id = ?
              AND a.time_weight IS NOT NULL AND a.time_weight != 0
              AND a.distance IS NOT NULL
            """,
            (origin_id,),
        )
        rows = cursor.fetchall()

        stations_10km, stations_30km, stations_150km = set(), set(), set()
        p_count, s_count = 0, 0
        for station_name, distance_deg, phase_hint in rows:
            if station_name is not None:
                distance_km = distance_deg * KM_PER_DEGREE
                if distance_km <= 10:
                    stations_10km.add(station_name)
                if distance_km <= 30:
                    stations_30km.add(station_name)
                if distance_km <= 150:
                    stations_150km.add(station_name)

            if phase_hint:
                phase_upper = phase_hint.upper()
                if "P" in phase_upper:
                    p_count += 1
                if "S" in phase_upper:
                    s_count += 1

        num_stations_10km = len(stations_10km) if rows else None
        num_stations_30km = len(stations_30km) if rows else None
        num_stations_150km = len(stations_150km) if rows else None

        cursor.execute(
            """
            UPDATE origins
            SET num_stations_10km = ?, num_stations_30km = ?, num_stations_150km = ?,
                P_count = ?, S_count = ?
            WHERE id = ?
            """,
            (
                num_stations_10km,
                num_stations_30km,
                num_stations_150km,
                p_count,
                s_count,
                origin_id,
            ),
        )

    conn.commit()
    logger.info("Station/phase counts recomputation completed")


def compute_median_probabilities(conn):
    """Compute and store median probabilities for P, S and all picks."""
    logger.info("Computing median probabilities for all origins...")

    cursor = conn.cursor()

    # Ensure required columns exist in origins table
    ensure_required_columns_exist(conn)

    # Get all origins
    cursor.execute("SELECT id FROM origins WHERE preferred = 1")
    origins = cursor.fetchall()

    for (origin_id,) in origins:
        # For manual picks, probability is 1.0
        cursor.execute(
            """
        WITH pick_probs AS (
            SELECT
                p.id,
                p.phase_hint,
                CASE
                    WHEN p.evaluation_mode = 'manual' THEN 1.0
                    ELSE COALESCE(p.probability, 0.0)
                END as prob
            FROM arrivals a
            JOIN picks p ON a.pick_id = p.id
            WHERE a.origin_id = ?
        )
        UPDATE origins
        SET
            median_prob_p = (
                SELECT COALESCE(MEDIAN(prob), 0.0)
                FROM pick_probs
                WHERE phase_hint LIKE 'P%'
            ),
            median_prob_s = (
                SELECT COALESCE(MEDIAN(prob), 0.0)
                FROM pick_probs
                WHERE phase_hint LIKE 'S%'
            ),
            median_prob_total = (
                SELECT COALESCE(MEDIAN(prob), 0.0)
                FROM pick_probs
            )
        WHERE id = ?
        """,
            (origin_id, origin_id),
        )

    conn.commit()
    logger.info("Median probabilities computation completed")


# =============================================================================
# DATABASE ENHANCEMENT WORKFLOW
# =============================================================================


def ensure_required_columns_exist(conn: sqlite3.Connection) -> None:
    """
    Ensure all required columns exist in the database tables.

    Args:
        conn: SQLite database connection
    """
    try:
        cursor = conn.cursor()

        # Check and add columns to origins
        # Check and add columns to events
        _ensure_column(cursor, "events", "agency_names", "JSON")
        _ensure_column(cursor, "events", "agency_ai_contributors", "JSON")
        _ensure_column(cursor, "events", "multiple_same_agencies", "BOOLEAN")

        # Check and add columns to origins
        _ensure_column(cursor, "origins", "station_score", "DOUBLE DEFAULT 0.0")
        _ensure_column(cursor, "origins", "ps_ratio", "DOUBLE")

        # Warn about deprecated avg_prob_* columns from older databases
        deprecated_cols = {"avg_prob_p", "avg_prob_s", "avg_prob_total"}
        found_deprecated = deprecated_cols & set(_get_table_columns(cursor, "origins"))
        if found_deprecated:
            logger.warning(
                "Deprecated columns detected in origins table: %s. "
                "These columns are no longer used and have been replaced by "
                "median_prob_p, median_prob_s, median_prob_total.",
                ", ".join(sorted(found_deprecated)),
            )

        _ensure_column(cursor, "origins", "median_prob_p", "DOUBLE DEFAULT 0.0")
        _ensure_column(cursor, "origins", "median_prob_s", "DOUBLE DEFAULT 0.0")
        _ensure_column(cursor, "origins", "median_prob_total", "DOUBLE DEFAULT 0.0")
        _ensure_column(cursor, "origins", "cpq", "DOUBLE")
        _ensure_column(cursor, "origins", "gallacher_gt5_status", "BOOLEAN")
        _ensure_column(cursor, "origins", "nll_epicenters_diff_km", "DOUBLE")
        _ensure_column(cursor, "origins", "nll_hypocenters_diff_km", "DOUBLE")
        # NonLinLoc maximum-likelihood hypocenter, set only when the origin is
        # the expectation (LOCHYPOUT SAVE_NLLOC_EXPECTATION); depth in meters.
        _ensure_column(cursor, "origins", "max_likelihood_latitude", "DOUBLE")
        _ensure_column(cursor, "origins", "max_likelihood_longitude", "DOUBLE")
        _ensure_column(cursor, "origins", "max_likelihood_depth", "DOUBLE")

        # event_type enrichment columns (multi-agency + spectrocnn)
        _ensure_column(cursor, "events", "event_type_source", "TEXT")
        _ensure_column(cursor, "events", "event_type_consensus", "TEXT")
        _ensure_column(cursor, "events", "event_type_agencies_json", "JSON")
        _ensure_column(cursor, "events", "spectrocnn_probability", "DOUBLE")
        _ensure_column(cursor, "events", "spectrocnn_station_count", "INTEGER")
        _ensure_column(cursor, "events", "spectrocnn_certainty", "DOUBLE")
        for _col, _typ in SPECTROCNN_EVENT_COLUMNS.items():
            _ensure_column(cursor, "events", _col, _typ)
        for _sql in SPECTROCNN_TABLES_SQL:
            cursor.execute(_sql)
        # Migrate old discrimination_* values → spectrocnn_* if they exist
        if "discrimination_probability" in _get_table_columns(cursor, "events"):
            cursor.execute("""
                UPDATE events SET
                    spectrocnn_probability = discrimination_probability,
                    spectrocnn_station_count = discrimination_station_count,
                    spectrocnn_certainty = discrimination_certainty
                WHERE spectrocnn_probability IS NULL AND discrimination_probability IS NOT NULL
            """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS event_type_agencies (
                event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
                agency_name TEXT NOT NULL,
                event_type TEXT NOT NULL,
                PRIMARY KEY (event_id, agency_name)
            )
        """)

        # Check and add columns to picks
        _ensure_column(cursor, "picks", "location_code", "TEXT")
        _ensure_column(cursor, "picks", "channel_code", "TEXT")
        _ensure_column(cursor, "picks", "source_event_id", "TEXT")
        _ensure_column(cursor, "picks", "method_id", "TEXT")
        _ensure_column(cursor, "picks", "reserve_weight", "DOUBLE")

        # Check and add columns to origins
        _ensure_column(cursor, "origins", "ps_station_count", "INTEGER")

        # magnitude_id is part of the composite primary key of
        # station_magnitude_contributions, so ALTER TABLE ADD COLUMN cannot add
        # it correctly. Recreate the table if it is still empty (older schemas
        # only ever populated it once magnitude support was added).
        if "magnitude_id" not in _get_table_columns(cursor, "station_magnitude_contributions"):
            cursor.execute("SELECT COUNT(*) FROM station_magnitude_contributions")
            if cursor.fetchone()[0] == 0:
                cursor.execute("DROP TABLE station_magnitude_contributions")
                cursor.execute("""
                    CREATE TABLE station_magnitude_contributions (
                        id TEXT NOT NULL,
                        magnitude_id TEXT NOT NULL,
                        residual DOUBLE,
                        weight DOUBLE,
                        PRIMARY KEY (id, magnitude_id)
                    )
                """)
            else:
                logger.warning(
                    "station_magnitude_contributions is missing 'magnitude_id' "
                    "but already has rows; skipping automatic migration."
                )

        conn.commit()
        # batch magnitude runs: run tables + run columns of magnitudes / station_magnitudes
        ensure_magnitude_schema(conn)
        # noise scores (read by the event_review view)
        ensure_noise_score_schema(conn)
        logger.info("All required columns verified/added successfully.")

    except Exception as e:
        logger.error(f"Error ensuring required columns exist: {e}")
        raise


def compute_gallacher_gt5_score(conn: sqlite3.Connection) -> None:
    """
    Compute and update Gallacher et al. (2025) GT5 metrics (cpq, gallacher_gt5_status)
    for all preferred origins in the database.

    Criteria applied:
        1. Five or more stations within 150 km
        2. CPQ >= 0.4
        3. Secondary Azimuthal Gap <= 210°
        4. One or more stations within 10 km OR five or more stations with both P & S
        5. Max distance >= 2° (teleseismic constraint)
        6. erh <= 5 km (error ellipse proxy)
        7. Depth is resolved (not fixed)
        8. Depth <= 35 km

    Args:
        conn: SQLite database connection
    """
    logger.info("Computing Gallacher GT5 metrics for all events...")
    cursor = conn.cursor()

    # Get all preferred origins with relevant fields
    cursor.execute(
        """
        SELECT id, num_stations_10km, num_stations_150km,
               secondary_azimuthal_gap, maximum_distance, depth,
               depth_type, erh
        FROM origins WHERE preferred = 1
        """
    )
    origins = cursor.fetchall()

    for row in origins:
        (
            origin_id,
            num_stations_10km,
            num_stations_150km,
            secondary_gap,
            max_distance_deg,
            depth_m,
            depth_type,
            erh,
        ) = row

        # Get arrivals with azimuth, distance and phase info
        # station_name contains "NET.STA" as stored at injection time
        cursor.execute(
            """
            SELECT a.azimuth, a.distance, a.name, p.station_name
            FROM arrivals a
            JOIN picks p ON a.pick_id = p.id
            WHERE a.origin_id = ? AND a.time_weight > 0
              AND a.azimuth IS NOT NULL AND a.distance IS NOT NULL
            """,
            (origin_id,),
        )
        arrivals = cursor.fetchall()

        if len(arrivals) < 3:
            cursor.execute(
                "UPDATE origins SET cpq = NULL, gallacher_gt5_status = 0 WHERE id = ?",
                (origin_id,),
            )
            continue

        azimuths = [a[0] for a in arrivals]
        distances_km = [a[1] * KM_PER_DEGREE for a in arrivals]

        # Stations with both P and S (station_name is "NET.STA")
        stations_with_p = set()
        stations_with_s = set()
        for _, _, phase, station_name in arrivals:
            if phase and station_name:
                ph = phase.upper()
                if ph.startswith("P"):
                    stations_with_p.add(station_name)
                elif ph.startswith("S"):
                    stations_with_s.add(station_name)
        num_stations_both_ps = len(stations_with_p & stations_with_s)

        cpq = compute_cpq(azimuths)

        # Recompute station counts from arrivals if DB values are missing
        # Distinct stations, like the injection counts (a P+S station counts once)
        def _n_stations_within(km):
            return len({a[3] for a in arrivals if a[1] * KM_PER_DEGREE <= km})

        n10 = num_stations_10km if num_stations_10km is not None else _n_stations_within(10)
        n150 = num_stations_150km if num_stations_150km is not None else _n_stations_within(150)

        depth_km = depth_m / 1000.0 if depth_m is not None else None
        depth_is_fixed = False
        if depth_type:
            dt = str(depth_type).lower()
            depth_is_fixed = "operator" in dt or "fixed" in dt

        gallacher_gt5 = all([
            n150 >= 5,
            cpq is not None and cpq >= 0.4,
            secondary_gap is not None and secondary_gap <= 210,
            (n10 >= 1) or (num_stations_both_ps >= 5),
            max_distance_deg is not None and max_distance_deg >= 2.0,
            erh is not None and erh <= 5.0,
            depth_km is not None and not depth_is_fixed,
            depth_km is not None and depth_km <= 35.0,
        ])

        cursor.execute(
            "UPDATE origins SET cpq = ?, gallacher_gt5_status = ? WHERE id = ?",
            (cpq, 1 if gallacher_gt5 else 0, origin_id),
        )

    conn.commit()
    logger.info("Gallacher GT5 metrics computation completed")


def print_discrimination_stats(conn: sqlite3.Connection) -> None:
    """Print a breakdown of event types after discrimination info has been applied."""
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT
            COALESCE(event_type, 'NULL') AS event_type,
            COUNT(*) AS count
        FROM events
        GROUP BY event_type
        ORDER BY count DESC;
        """
    )
    rows = cursor.fetchall()
    total = sum(r[1] for r in rows)
    print(f"  Discrimination stats ({total} total events):")
    for event_type, count in rows:
        print(f"    {event_type}: {count} ({100.0 * count / total:.1f}%)")


def apply_database_enhancements(args) -> None:
    """Apply database enhancements based on the provided arguments."""
    print("Applying database enhancements...")
    conn = None
    try:
        if any(
            [
                args.compute_station_scores,
                args.compute_ps_ratio,
                args.recompute_counts,
                args.recompute_from_quakeml,
                args.add_discrimination,
                args.add_event_type_enrichment,
                args.add_localization_quality,
                args.add_agency_names,
                args.gt5,
                args.gallacher_gt5,
                args.compute_prob_median,
                args.add_silence_score,
                args.add_spectrocnn_run,
                args.apply_spectrocnn_event_type,
                args.set_event_type,
                args.add_magnitude_run,
                args.set_preferred_magnitude,
                args.add_noise_score,
                args.refresh_view,
            ]
        ):
            conn = create_schema(args.database)

            # Always ensure all supplemental columns exist
            ensure_required_columns_exist(conn)

            # erh/erz and station/phase counts must be recomputed before
            # --gallacher-gt5, which reads the erh column already stored in
            # the database (it does not reparse QuakeML).
            if args.recompute_from_quakeml:
                print("Recomputing erh/erz and magnitude uncertainty from QuakeML...")
                recompute_erh_erz_and_mag_uncertainty(conn, max_workers=args.workers)

            if args.recompute_counts:
                print("Recomputing station/phase counts...")
                recompute_station_and_phase_counts(conn)

            if args.compute_station_scores:
                print("Computing station scores...")
                compute_origin_station_score(conn)

            if args.compute_ps_ratio:
                print("Recomputing ps_ratio...")
                recompute_ps_ratio(conn)

            if args.add_discrimination:
                print("Adding discrimination info...")
                add_discrimination_info(conn, args.add_discrimination)
                print_discrimination_stats(conn)

            if args.add_event_type_enrichment:
                print("Adding event_type enrichment from alceste CSV...")
                add_event_type_enrichment(conn, args.add_event_type_enrichment)

            if args.add_spectrocnn_run or args.apply_spectrocnn_event_type:
                if args.add_event_type_enrichment:
                    logger.warning(
                        "--add-event-type-enrichment overwrites event_type with the old 2-class "
                        "SPECTROCNN value: it runs first, the spectrocnn v20 steps run after it."
                    )
            if args.add_spectrocnn_run:
                print("Importing spectrocnn run...")
                add_spectrocnn_run(
                    conn,
                    args.add_spectrocnn_run,
                    args.spectrocnn_run_id,
                    spectrogram_standard=args.spectrogram_standard,
                    traces_csv=args.spectrocnn_traces,
                    skipped_csv=args.spectrocnn_skipped,
                    replace=args.replace_spectrocnn_run,
                    import_traces=not args.no_spectrocnn_traces,
                )
            if args.apply_spectrocnn_event_type:
                logger.warning("--apply-spectrocnn-event-type is deprecated: decide event_type with "
                               "dbclust-postproc (postproc event-type decide) and write it with --set-event-type")
                print("Applying spectrocnn event_type...")
                apply_spectrocnn_event_type(
                    conn,
                    args.spectrocnn_run_id,
                    noise_rule=args.noise_rule,
                    overwrite_spectrocnn=not args.keep_spectrocnn_types,
                    dry_run=not args.commit_event_type,
                    report_csv=args.spectrocnn_report,
                )
                if args.commit_event_type:
                    print_discrimination_stats(conn)
            if args.set_event_type:
                print("Setting event_type from a decisions CSV...")
                set_event_type(
                    conn,
                    args.set_event_type,
                    dry_run=not args.commit_event_type,
                    report_csv=args.event_type_report,
                )

            if args.add_localization_quality:
                print("Computing localization quality...")
                add_compute_localization_quality(conn)

            if args.add_agency_names:
                print("Adding agency names...")
                add_agency_names(conn)

            if args.compute_prob_median:
                print("Computing median probabilities...")
                compute_median_probabilities(conn)

            if args.gt5:
                print("Computing GT5 metrics...")
                compute_gt5_score(conn)

            if args.gallacher_gt5:
                print("Computing Gallacher GT5 metrics (cpq + gallacher_gt5_status)...")
                compute_gallacher_gt5_score(conn)

            if args.add_silence_score:
                print("Adding silence scores...")
                add_silence_score(
                    conn,
                    args.add_silence_score,
                    replace=args.replace_silence_scores,
                )

            if args.add_magnitude_run:
                print("Importing magnitude run...")
                add_magnitude_run(
                    conn,
                    args.add_magnitude_run,
                    args.magnitude_run_id,
                    stations_csv=args.magnitude_stations,
                    run_json=args.magnitude_run_json,
                    magnitude_type=args.magnitude_type,
                    replace=args.replace_magnitude_run,
                    dry_run=not args.commit_magnitude,
                )
            if args.set_preferred_magnitude:
                print("Setting the preferred magnitude...")
                set_preferred_magnitude(
                    conn,
                    args.magnitude_run_id,
                    magnitude_type=args.magnitude_type,
                    force=args.force_preferred_magnitude,
                    dry_run=not args.commit_magnitude,
                )
            if args.add_noise_score:
                print("Importing noise score...")
                add_noise_score(
                    conn,
                    args.add_noise_score,
                    args.noise_score_id,
                    meta_json=args.noise_score_json,
                    magnitude_run_id=args.magnitude_run_id,
                    replace=args.replace_noise_score,
                    dry_run=not args.commit_noise_score,
                )

            if any(
                [
                    args.compute_station_scores,
                    args.compute_ps_ratio,
                    args.recompute_counts,
                    args.recompute_from_quakeml,
                    args.add_discrimination,
                    args.add_event_type_enrichment,
                    args.add_localization_quality,
                    args.add_agency_names,
                    args.gt5,
                    args.gallacher_gt5,
                    args.compute_prob_median,
                    args.add_silence_score,
                    args.add_spectrocnn_run,
                    args.apply_spectrocnn_event_type,
                    args.set_event_type,
                    args.add_magnitude_run,
                    args.set_preferred_magnitude,
                    args.add_noise_score,
                    args.refresh_view,
                ]
            ):
                print("Refreshing event coordinates view...")
                refresh_event_coordinates_view(conn)
    except Exception as e:
        print(f"Error applying database enhancements: {str(e)}", file=sys.stderr)
        raise
    finally:
        if conn:
            conn.close()


# -----------------------------------------------------------------------------
# QuakeML Export Functions (called from main/CLI)
# -----------------------------------------------------------------------------


def get_database_time_range(db_path: str) -> tuple[datetime | None, datetime | None]:
    """Get the minimum and maximum time range from the database."""
    conn = None
    try:
        conn = create_safe_connection(db_path, logger=logger)
        spatialite_loaded = load_spatialite(conn, logger)
        if not spatialite_loaded:
            raise Exception("Failed to load SpatiaLite")

        cursor = conn.cursor()
        cursor.execute("SELECT MIN(time), MAX(time) FROM event_coordinates;")
        row = cursor.fetchone()
        if row is None:
            return None, None
        min_time, max_time = row

        # Convert to datetime objects
        min_time = (
            datetime.strptime(min_time.split(" ")[0], "%Y-%m-%d") if min_time else None
        )
        max_time = (
            datetime.strptime(max_time.split(" ")[0], "%Y-%m-%d") if max_time else None
        )

        return min_time, max_time
    finally:
        if conn:
            conn.close()


def export_quakeml_monthly(
    database_path: str, export_dir: str, start_time: str = None, end_time: str = None
) -> None:
    """Export QuakeML data with one file per month."""
    print(f"Exporting QuakeML by year and month to {export_dir}")

    # Ensure the database view is up-to-date
    conn = create_schema(database_path)
    refresh_event_coordinates_view(conn)
    conn.close()

    # Determine time range
    db_min, db_max = get_database_time_range(database_path)
    if (not start_time and db_min is None) or (not end_time and db_max is None):
        print("No events in database: nothing to export.")
        return

    # Convert start_time to datetime if it's a string
    if start_time:
        if isinstance(start_time, str):
            start_dt = datetime.strptime(start_time.split(" ")[0], "%Y-%m-%d")
        else:
            start_dt = start_time
    else:
        start_dt = db_min

    # Convert end_time to datetime and adjust to end of month if needed
    if end_time:
        if isinstance(end_time, str):
            end_dt = pd.to_datetime(end_time.split(" ")[0]) + pd.offsets.MonthBegin(1)
        else:
            end_dt = pd.to_datetime(end_time) + pd.offsets.MonthBegin(1)
        end_dt = end_dt.to_pydatetime()
    else:
        # If db_max is a string, parse it first
        max_time_str = (
            db_max if isinstance(db_max, str) else db_max.strftime("%Y-%m-%d")
        )
        end_dt = pd.to_datetime(max_time_str) + pd.offsets.MonthBegin(1)
        end_dt = end_dt.to_pydatetime()

    # Loop over months. Whole months, like end_dt: a "MS" range starting
    # mid-month would snap forward and skip the first month.
    start_dt = pd.Timestamp(start_dt).normalize().replace(day=1)
    months = pd.date_range(start=start_dt, end=end_dt, freq="MS")
    print(f"Exporting months from {start_dt} to {end_dt}")

    for i in range(len(months) - 1):  # Exclude the last interval
        month_start = months[i]
        month_end = months[i + 1]  # Start of the next month

        # Ensure export directory exists
        os.makedirs(export_dir, exist_ok=True)

        # Define export file path
        export_path = os.path.join(export_dir, f"{month_start:%Y-%m}.qml")

        # Skip if the file already exists
        if os.path.exists(export_path):
            print(f"File '{export_path}' already exists. Skipping...")
            continue

        print(f"Exporting {export_path}...")
        export_sqlite_to_quakeml(
            database_path,
            export_path,
            # Same format as the stored origin times ('YYYY-MM-DD HH:MM:SS'):
            # these bounds are compared as strings, and a 'T' separator
            # sorts after ' ', moving the 1st of each month to the month before.
            start_time=month_start.strftime("%Y-%m-%d %H:%M:%S"),
            end_time=month_end.strftime("%Y-%m-%d %H:%M:%S"),
        )


def export_quakeml_single(
    database_path: str,
    output_file: str,
    event_ids: list = None,
    event_id_csv: str = None,
    start_time: str = None,
    end_time: str = None,
) -> None:
    """Export QuakeML data to a single file."""
    # Handle event IDs from CSV if provided
    if event_id_csv:
        print(f"Reading event IDs from {event_id_csv}...")
        event_ids = pd.read_csv(event_id_csv)["event_id"].tolist()

    print(f"Exporting to {output_file}...")
    export_sqlite_to_quakeml(
        database_path,
        output_file,
        event_ids=event_ids,
        start_time=start_time,
        end_time=end_time,
    )


def handle_quakeml_export(args) -> None:
    """Handle QuakeML export based on the provided arguments."""
    if not args.export_quakeml:
        return

    try:
        if os.path.isdir(args.export_quakeml) or args.export_quakeml.endswith(os.sep):
            export_quakeml_monthly(
                database_path=args.database,
                export_dir=args.export_quakeml,
                start_time=args.start_time,
                end_time=args.end_time,
            )
        else:
            export_quakeml_single(
                database_path=args.database,
                output_file=args.export_quakeml,
                event_ids=args.event_id,
                event_id_csv=args.event_id_csv,
                start_time=args.start_time,
                end_time=args.end_time,
            )
    except Exception as e:
        print(f"Error during QuakeML export: {str(e)}", file=sys.stderr)
        sys.exit(1)


# =============================================================================
# CLI & ARGUMENT PARSING
# =============================================================================


def validate_date(date_str: str) -> str:
    """Validate date string format (YYYY-MM-DD) and normalize to start of day."""
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return date_str + " 00:00:00"
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid date format: {date_str}. Use YYYY-MM-DD"
        )


def validate_end_date(date_str: str) -> str:
    """Validate date string format (YYYY-MM-DD) and normalize to start of the *next* day.

    This ensures --end-time covers the full last day (exclusive upper bound).
    Example: --end-time 2024-01-15  →  '2024-01-16 00:00:00'
    SQL condition  e.time < '2024-01-16 00:00:00'  includes all events on 2024-01-15.
    """
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        next_day = dt + pd.Timedelta(days=1)
        return next_day.strftime("%Y-%m-%d 00:00:00")
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid date format: {date_str}. Use YYYY-MM-DD"
        )


def validate_file_exists(file_path: str) -> str:
    """Validate that a file exists."""
    if not os.path.exists(file_path):
        raise argparse.ArgumentTypeError(f"File not found: {file_path}")
    return file_path


def validate_dir_exists(dir_path: str) -> str:
    """Validate that a directory exists and is writable."""
    dir_path = os.path.abspath(dir_path)
    if not os.path.isdir(dir_path):
        raise argparse.ArgumentTypeError(f"Directory not found: {dir_path}")
    if not os.access(dir_path, os.W_OK):
        raise argparse.ArgumentTypeError(f"Directory not writable: {dir_path}")
    return dir_path


def parse_arguments() -> argparse.Namespace:
    """Parse and validate command line arguments."""
    # Create the top-level parser
    parser = argparse.ArgumentParser(
        description="Process QuakeML files and manage seismic event data in a SpatiaLite database.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Add a custom action to track if any unknown arguments are encountered
    class CustomHelpAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            parser.print_help()
            parser.exit(status=2)

    parser.register("action", "help", CustomHelpAction)

    # Database configuration
    db_group = parser.add_argument_group("Database Configuration")
    db_group.add_argument(
        "-d",
        "--database",
        default="seismic_data.sqlite",
        help="Path to the SQLite database file.",
    )

    # Import options
    import_group = parser.add_argument_group("Data Import Options")
    import_group.add_argument(
        "-i",
        "--input",
        nargs="+",
        type=validate_file_exists,
        help="Input QuakeML file(s) to import.",
    )
    import_group.add_argument(
        "--input-list",
        type=validate_file_exists,
        help="Text file containing QuakeML paths to import (one per line).",
    )
    import_group.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Number of events to accumulate before importing into the database.",
    )
    import_group.add_argument(
        "--sqlite-batch-size",
        type=int,
        default=100,
        help="Number of events per SQLite transaction commit during import.",
    )
    import_group.add_argument(
        "--fast-import",
        action="store_true",
        help="Enable fast import mode: disables foreign_keys and uses aggressive SQLite pragmas for bulk loading.",
    )
    import_group.add_argument(
        "-q",
        "--enable-quakeml",
        action="store_true",
        help="Store full QuakeML data in the database (increases size).",
    )
    import_group.add_argument(
        "--fix-quality",
        action="store_true",
        help="Repair missing origin quality by reconstructing from arrival data.",
    )
    import_group.add_argument(
        "--ignore-missing-picks",
        action="store_true",
        help="Ignore arrivals referencing missing picks instead of rejecting the event.",
    )
    import_group.add_argument(
        "--log-file",
        dest="log_file",
        type=str,
        default=None,
        help="Write import warnings and errors to a log file for debugging.",
    )

    # Export options
    export_group = parser.add_argument_group("Data Export Options")
    export_group.add_argument(
        "-c",
        "--csv-output",
        help="Export event coordinates to a CSV file.",
    )

    # QuakeML export options
    export_group.add_argument(
        "--export-quakeml",
        help="Export events to a QuakeML file.",
    )
    export_group.add_argument(
        "-e",
        "--event-id",
        nargs="+",
        help="Export specific events by ID (use with --export-quakeml).",
    )
    export_group.add_argument(
        "--event-id-csv",
        type=validate_file_exists,
        help="CSV file containing event IDs to export (use with --export-quakeml).",
    )
    export_group.add_argument(
        "--start-time",
        type=validate_date,
        help="Start time for export (YYYY-MM-DD).",
    )
    export_group.add_argument(
        "--end-time",
        type=validate_end_date,
        help="End time for export (YYYY-MM-DD, inclusive — covers the full day).",
    )

    # Database enhancements
    enhancement_group = parser.add_argument_group("Database Enhancements")
    enhancement_group.add_argument(
        "--compute-station-scores",
        action="store_true",
        help="Compute and store station scores for all origins.",
    )
    enhancement_group.add_argument(
        "--compute-ps-ratio",
        action="store_true",
        help="Recompute ps_ratio for all preferred origins based on P/S phase distribution.",
    )
    enhancement_group.add_argument(
        "--add-discrimination",
        type=validate_file_exists,
        help="Add spectrocnn discrimination info from CSV file to events.",
    )
    enhancement_group.add_argument(
        "--add-event-type-enrichment",
        type=validate_file_exists,
        help="Enrich events with multi-agency event_type from alceste enriched CSV (produced by Utils/add_event_type_columns.py).",
    )
    enhancement_group.add_argument(
        "--add-localization-quality",
        action="store_true",
        help="Compute and add localization quality metrics.",
    )
    enhancement_group.add_argument(
        "--add-agency-names",
        action="store_true",
        help="Add agency names to the event table.",
    )
    enhancement_group.add_argument(
        "--gt5",
        action="store_true",
        help="Compute GT5 quality metrics.",
    )
    enhancement_group.add_argument(
        "--gallacher-gt5",
        action="store_true",
        help="Compute Gallacher et al. (2025) revised GT5 metrics (cpq, gallacher_gt5_status).",
    )
    enhancement_group.add_argument(
        "--compute-prob-median",
        action="store_true",
        help="Compute median probabilities for P, S and total picks.",
    )
    enhancement_group.add_argument(
        "--add-silence-score",
        type=validate_file_exists,
        help="Import silence scores from CSV file (output of silence-score tool).",
    )
    enhancement_group.add_argument(
        "--replace-silence-scores",
        action="store_true",
        help="With --add-silence-score: empty silence_scores before importing "
        "(required when the table holds scores from another cache_fingerprint).",
    )
    enhancement_group.add_argument(
        "--add-spectrocnn-run",
        type=validate_file_exists,
        metavar="EVENTS_CSV",
        help="Import a spectrocnn 6-class run (step A; does not change event_type). "
        "<base>.traces.csv and <base>.skipped.csv are read next to it.",
    )
    enhancement_group.add_argument(
        "--spectrocnn-run-id",
        help="Run id for --add-spectrocnn-run / --apply-spectrocnn-event-type.",
    )
    enhancement_group.add_argument(
        "--spectrogram-standard",
        choices=["legacy-2026-06", "v9fs"],
        help="With --add-spectrocnn-run: spectrogram standard used by the run.",
    )
    enhancement_group.add_argument(
        "--spectrocnn-traces", type=validate_file_exists,
        help="With --add-spectrocnn-run: traces CSV (default <base>.traces.csv).",
    )
    enhancement_group.add_argument(
        "--spectrocnn-skipped", type=validate_file_exists,
        help="With --add-spectrocnn-run: skipped CSV (default <base>.skipped.csv).",
    )
    enhancement_group.add_argument(
        "--no-spectrocnn-traces", action="store_true",
        help="With --add-spectrocnn-run: import the events only.",
    )
    enhancement_group.add_argument(
        "--replace-spectrocnn-run", action="store_true",
        help="With --add-spectrocnn-run: replace an existing run with the same id.",
    )
    enhancement_group.add_argument(
        "--apply-spectrocnn-event-type", action="store_true",
        help="Deprecated: use --set-event-type with the decisions of dbclust-postproc "
        "(`postproc event-type decide`). Step B: write the spectrocnn v20 class into events (dry run unless "
        "--commit-event-type). Run it AFTER --add-event-type-enrichment, which overwrites "
        "event_type with the old 2-class SPECTROCNN value.",
    )
    enhancement_group.add_argument(
        "--noise-rule", choices=list(NOISE_RULES), default=DEFAULT_NOISE_RULE,
        help="With --apply-spectrocnn-event-type: noise rule (default %(default)s). "
        "fake_silence combines v20 with the silence score: noise_silent (ge75_le1 and silence "
        ">= 0.4), no_usable_trace_silent (skipped, silence >= 0.4), mass_movement_noise (RS/LS, "
        "<= 2 non-NO traces, silence >= 0.6); fake events become 'not existing', v20 NO events "
        "it does not confirm keep their type; reason in events.spectrocnn_fake_reason.",
    )
    enhancement_group.add_argument(
        "--keep-spectrocnn-types", action="store_true",
        help="With --apply-spectrocnn-event-type: do not overwrite events typed by the old "
        "2-class model.",
    )
    enhancement_group.add_argument(
        "--set-event-type", type=validate_file_exists, metavar="DECISIONS_CSV",
        help="Write event_type decisions made elsewhere (dbclust-postproc `postproc event-type decide`): "
        "for every event of the CSV, event_type*, spectrocnn_* columns and event_type_agencies rows exactly "
        "as given; decides nothing. Dry run unless --commit-event-type.",
    )
    enhancement_group.add_argument(
        "--event-type-report", metavar="CSV",
        help="With --set-event-type: write one row per event whose event_type changes.",
    )
    enhancement_group.add_argument(
        "--commit-event-type", action="store_true",
        help="With --apply-spectrocnn-event-type or --set-event-type: actually write (default: dry run).",
    )
    enhancement_group.add_argument(
        "--spectrocnn-report", metavar="CSV",
        help="With --apply-spectrocnn-event-type: write one row per changed event.",
    )
    enhancement_group.add_argument(
        "--add-magnitude-run",
        type=validate_file_exists,
        metavar="EVENTS_CSV",
        help="Import a batch magnitude run of seisweb-batch-magnitude (merged <prefix>.events.csv; "
        "<prefix>.stations.csv and <prefix>.run.json are read next to it). Never sets the preferred "
        "magnitude. Dry run unless --commit-magnitude.",
    )
    enhancement_group.add_argument(
        "--magnitude-run-id",
        help="Run id for --add-magnitude-run / --set-preferred-magnitude.",
    )
    enhancement_group.add_argument(
        "--magnitude-stations", type=validate_file_exists,
        help="With --add-magnitude-run: stations CSV (default <prefix>.stations.csv).",
    )
    enhancement_group.add_argument(
        "--magnitude-run-json", type=validate_file_exists,
        help="With --add-magnitude-run: run.json of one shard, for the provenance "
        "(default <prefix>.run.json if present).",
    )
    enhancement_group.add_argument(
        "--magnitude-type", default="MLv",
        help="Magnitude type of the run (default %(default)s).",
    )
    enhancement_group.add_argument(
        "--replace-magnitude-run", action="store_true",
        help="With --add-magnitude-run: replace an existing run with the same id.",
    )
    enhancement_group.add_argument(
        "--set-preferred-magnitude", action="store_true",
        help="Make the run's magnitude of the preferred origin the preferred magnitude (fake events "
        "included), except for events whose preferred magnitude comes from an agency. "
        "Dry run unless --commit-magnitude.",
    )
    enhancement_group.add_argument(
        "--force-preferred-magnitude", action="store_true",
        help="With --set-preferred-magnitude: also replace a preferred agency magnitude.",
    )
    enhancement_group.add_argument(
        "--commit-magnitude", action="store_true",
        help="With --add-magnitude-run / --set-preferred-magnitude: actually write (default: dry run).",
    )
    enhancement_group.add_argument(
        "--add-noise-score",
        type=validate_file_exists,
        metavar="CSV",
        help="Import a per-event noise score of magnitude-noise-score (<csv> and its .json) and make "
        "it the active score of the event_review view. Dry run unless --commit-noise-score.",
    )
    enhancement_group.add_argument(
        "--noise-score-id",
        help="Score id for --add-noise-score.",
    )
    enhancement_group.add_argument(
        "--noise-score-json", type=validate_file_exists,
        help="With --add-noise-score: model metadata (default <csv without .csv>.json if present).",
    )
    enhancement_group.add_argument(
        "--replace-noise-score", action="store_true",
        help="With --add-noise-score: replace an existing score with the same id.",
    )
    enhancement_group.add_argument(
        "--commit-noise-score", action="store_true",
        help="With --add-noise-score: actually write (default: dry run).",
    )
    enhancement_group.add_argument(
        "--refresh-view",
        action="store_true",
        help="Refresh the event_coordinates view.",
    )

    # Retroactive column repair: recompute columns affected by past bugs in
    # erh/erz, station/phase counts and magnitude uncertainty for events
    # already in the database (see CHANGELOG / bug fix history).
    repair_group = parser.add_argument_group("Retroactive Column Repair")
    repair_group.add_argument(
        "--recompute-counts",
        action="store_true",
        help="Recompute num_stations_10km/30km/150km (deduplicated by station) and "
        "P_count/S_count for all preferred origins from arrivals/picks already in the database.",
    )
    repair_group.add_argument(
        "--recompute-from-quakeml",
        action="store_true",
        help="Recompute origins.erh/erz/er_method and magnitudes.uncertainty for all "
        "events by reparsing the stored QuakeML. CPU-bound, parallelized via --workers.",
    )
    repair_group.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes for --recompute-from-quakeml (default: CPU count).",
    )

    # Parse known arguments first to check for help
    args, remaining = parser.parse_known_args()

    # If there are remaining arguments, they are unknown
    if remaining:
        parser.error(f"Unrecognized arguments: {' '.join(remaining)}")

    # Validate argument combinations
    if args.event_id and not args.export_quakeml:
        parser.error("--event-id requires --export-quakeml")
    if args.event_id_csv and not args.export_quakeml:
        parser.error("--event-id-csv requires --export-quakeml")
    if (args.start_time or args.end_time) and not args.export_quakeml:
        parser.error("Time range requires --export-quakeml")

    if (args.add_spectrocnn_run or args.apply_spectrocnn_event_type) and not args.spectrocnn_run_id:
        parser.error("--spectrocnn-run-id is required with --add-spectrocnn-run and --apply-spectrocnn-event-type")
    if args.commit_event_type and not (args.apply_spectrocnn_event_type or args.set_event_type):
        parser.error("--commit-event-type requires --apply-spectrocnn-event-type or --set-event-type")
    if args.apply_spectrocnn_event_type and args.set_event_type:
        parser.error("--apply-spectrocnn-event-type and --set-event-type both write event_type: choose one")
    if args.add_event_type_enrichment and args.set_event_type:
        parser.error("--add-event-type-enrichment and --set-event-type both write event_type: choose one")
    if args.event_type_report and not args.set_event_type:
        parser.error("--event-type-report requires --set-event-type")
    if (args.add_magnitude_run or args.set_preferred_magnitude) and not args.magnitude_run_id:
        parser.error("--magnitude-run-id is required with --add-magnitude-run and --set-preferred-magnitude")
    if args.commit_magnitude and not (args.add_magnitude_run or args.set_preferred_magnitude):
        parser.error("--commit-magnitude requires --add-magnitude-run or --set-preferred-magnitude")
    if args.add_noise_score and not args.noise_score_id:
        parser.error("--noise-score-id is required with --add-noise-score")
    if args.commit_noise_score and not args.add_noise_score:
        parser.error("--commit-noise-score requires --add-noise-score")

    if args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer")

    if args.sqlite_batch_size <= 0:
        parser.error("--sqlite-batch-size must be a positive integer")

    # Warn about fast-import risks
    if args.fast_import:
        print(
            "WARNING: --fast-import disables foreign key constraints and reduces durability. "
            "Use only for initial bulk loading with reliable data.",
            file=sys.stderr,
        )

    # Validate at least one action is specified if no input files are provided
    if (
        not args.input
        and not args.input_list
        and not any(
            [
                args.csv_output,
                args.export_quakeml,
                args.add_discrimination,
                args.add_event_type_enrichment,
                args.add_localization_quality,
                args.add_agency_names,
                args.gt5,
                args.gallacher_gt5,
                args.compute_prob_median,
                args.compute_station_scores,
                args.compute_ps_ratio,
                args.recompute_counts,
                args.recompute_from_quakeml,
                args.add_silence_score,
                args.add_spectrocnn_run,
                args.apply_spectrocnn_event_type,
                args.set_event_type,
                args.add_magnitude_run,
                args.set_preferred_magnitude,
                args.add_noise_score,
                args.refresh_view,
            ]
        )
    ):
        parser.error(
            "No action requested. Please specify at least one action (import, export, or enhancement option)"
        )

    return args


def collect_input_files(args: argparse.Namespace) -> List[str]:
    """Collect input file paths from CLI arguments and optional list file."""
    input_files: List[str] = []

    if args.input:
        input_files.extend(args.input)

    if args.input_list:
        listed_files: List[str] = []
        try:
            with open(args.input_list, "r", encoding="utf-8") as list_file:
                for line in list_file:
                    path = line.strip()
                    if not path or path.startswith("#"):
                        continue
                    expanded_path = os.path.expanduser(path)
                    if not os.path.exists(expanded_path):
                        raise FileNotFoundError(
                            f"File listed in {args.input_list} does not exist: {path}"
                        )
                    listed_files.append(expanded_path)
        except Exception as exc:
            logger.error(f"Error reading input list {args.input_list}: {exc}")
            raise

        input_files.extend(listed_files)
        print(f"Loaded {len(listed_files)} files from list {args.input_list}")

    return input_files


def process_quakeml_import(args: argparse.Namespace, input_files: List[str]) -> None:
    """Import QuakeML files with batching support for large datasets."""
    logger.info(f"Starting import of {len(input_files)} QuakeML files")
    logger.info(f"Batch size: {args.batch_size} events")
    logger.info(f"SQLite batch size: {args.sqlite_batch_size} events per commit")
    if args.fast_import:
        logger.info("Fast import mode enabled: using aggressive SQLite pragmas")

    conn = create_schema(args.database)
    file_handler: Optional[logging.Handler] = None

    try:
        if args.log_file:
            file_handler = logging.FileHandler(args.log_file, mode="w")
            file_handler.setLevel(logging.WARNING)
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
            logging.getLogger().addHandler(file_handler)
            print(f"Logging warnings/errors to: {args.log_file}")

        # Apply fast-import pragmas if enabled
        if args.fast_import:
            logger.info("Applying fast-import SQLite pragmas...")
            conn.execute("PRAGMA foreign_keys = OFF;")
            conn.execute("PRAGMA synchronous = OFF;")
            conn.execute("PRAGMA journal_mode = MEMORY;")
            conn.execute("PRAGMA cache_size = -64000;")  # 64 MB cache (vs 2 MB default)
            conn.commit()
            logger.info("Fast-import pragmas applied")

        parsed_count = 0
        parse_error_count = 0
        total_events = 0
        imported_count = 0
        duplicate_count = 0
        malformed_count = 0

        batch_catalog = Catalog()

        def flush_batch() -> None:
            nonlocal batch_catalog, imported_count, duplicate_count, malformed_count
            if len(batch_catalog) == 0:
                return
            success, dups, malformed = import_catalog_to_sqlite(
                conn,
                batch_catalog,
                args.enable_quakeml,
                fix_quality=args.fix_quality,
                ignore_missing_picks=args.ignore_missing_picks,
                sqlite_batch_size=args.sqlite_batch_size,
            )
            imported_count += success
            duplicate_count += dups
            malformed_count += malformed
            batch_catalog = Catalog()

        with tqdm(
            total=len(input_files), desc="Processing QuakeML files", unit="file"
        ) as pbar:
            for input_file in input_files:
                try:
                    logger.info(f"Reading catalog from file '{input_file}'...")
                    catalog = read_events(input_file)

                    parsed_count += 1
                    num_events = len(catalog)
                    total_events += num_events

                    for event in catalog:
                        batch_catalog.events.append(event)
                        if len(batch_catalog) >= args.batch_size:
                            flush_batch()

                    current_ok = imported_count
                    pbar.set_postfix(
                        {
                            "parsed": parsed_count,
                            "ok": current_ok,
                            "dup": duplicate_count,
                            "bad": malformed_count,
                        }
                    )
                    pbar.update(1)

                except Exception as exc:
                    parse_error_count += 1
                    logger.error(f"Failed to parse {input_file}: {exc}")
                    pbar.set_postfix(
                        {
                            "parsed": parsed_count,
                            "parse_errors": parse_error_count,
                        }
                    )
                    pbar.update(1)
                    continue

        # Flush any remaining events
        flush_batch()

        imported_count = total_events - duplicate_count - malformed_count

        print("\nProcessing completed:")
        print(f"  Files:  {parsed_count} parsed, {parse_error_count} unreadable")
        print(
            "  Events: "
            f"{total_events} found, {imported_count} imported, "
            f"{duplicate_count} duplicates, {malformed_count} malformed"
        )

        add_agency_names(conn)

        print("Creating database indexes...")
        cursor = conn.cursor()
        create_indexes_sql(cursor)
        print("Indexes created successfully.")

        register_geometry_for_view(conn, "event_coordinates", "geometry")

        # Restore normal SQLite pragmas if fast-import was used
        if args.fast_import:
            logger.info("Restoring normal SQLite pragmas...")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.commit()
            logger.info("Normal pragmas restored")

    finally:
        if file_handler:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()
        if conn:
            conn.close()


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main():
    """Main entry point for the script."""
    import sys

    args = parse_arguments()
    conn = None

    try:
        # Ensure database exists for operations that require it
        db_operations = [
            args.csv_output,
            args.export_quakeml,
            args.add_discrimination,
            args.add_event_type_enrichment,
            args.add_localization_quality,
            args.add_agency_names,
            args.gt5,
            args.gallacher_gt5,
            args.compute_prob_median,
            args.compute_station_scores,
            args.compute_ps_ratio,
            args.recompute_counts,
            args.recompute_from_quakeml,
            args.add_silence_score,
            args.add_spectrocnn_run,
            args.apply_spectrocnn_event_type,
            args.set_event_type,
            args.add_magnitude_run,
            args.set_preferred_magnitude,
            args.add_noise_score,
            args.refresh_view,
        ]

        if any(db_operations) and not os.path.exists(args.database):
            print(f"Error: Database '{args.database}' does not exist.", file=sys.stderr)
            sys.exit(1)

        # Handle input files (optionally via --input-list)
        input_files = collect_input_files(args)
        if input_files:
            process_quakeml_import(args, input_files)

        # Handle CSV export
        if args.csv_output:
            if os.path.exists(args.csv_output):
                print(
                    f"Error: Output file '{args.csv_output}' already exists.",
                    file=sys.stderr,
                )
                sys.exit(1)

            # Ensure the view is up-to-date before exporting
            print("Refreshing event_coordinates view...")
            conn = None
            try:
                conn = create_schema(args.database)
                refresh_event_coordinates_view(conn)
                print("Successfully refreshed event_coordinates view")
            finally:
                if conn:
                    conn.close()

            print(f"Exporting to {args.csv_output}...")
            export_view_to_csv_exclude_geometry(
                args.database, "event_coordinates", args.csv_output
            )

        # Handle QuakeML export
        handle_quakeml_export(args)

        # Database enhancements
        # Apply database enhancements if any enhancement option is specified
        enhancement_options = {
            "add_discrimination": args.add_discrimination,
            "add_event_type_enrichment": args.add_event_type_enrichment,
            "add_localization_quality": args.add_localization_quality,
            "add_agency_names": args.add_agency_names,
            "gt5": args.gt5,
            "compute_prob_median": args.compute_prob_median,
            "compute_station_scores": args.compute_station_scores,
            "compute_ps_ratio": args.compute_ps_ratio,
            "recompute_counts": args.recompute_counts,
            "recompute_from_quakeml": args.recompute_from_quakeml,
            "gallacher_gt5": args.gallacher_gt5,
            "add_silence_score": args.add_silence_score,
            "add_spectrocnn_run": args.add_spectrocnn_run,
            "apply_spectrocnn_event_type": args.apply_spectrocnn_event_type,
            "set_event_type": args.set_event_type,
            "add_magnitude_run": args.add_magnitude_run,
            "set_preferred_magnitude": args.set_preferred_magnitude,
            "add_noise_score": args.add_noise_score,
            "refresh_view": args.refresh_view,
        }
        print(
            f"Enhancement options detected: {[k for k, v in enhancement_options.items() if v]}"
        )

        active_enhancements = [k for k, v in enhancement_options.items() if v]
        if active_enhancements:
            print(f"Applying database enhancements: {', '.join(active_enhancements)}")
            apply_database_enhancements(args)
            print("Database enhancements completed successfully")
        else:
            print("No database enhancement options specified")

    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)
    finally:
        if conn:
            conn.close()


if __name__ == "__main__":
    main()
