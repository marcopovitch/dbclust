#!/usr/bin/env python
"""DBClust core processing logic - shared across all executors.

This module contains the main DBClust processing functions that are
independent of the parallel execution backend (Ray, Parsl, Dask).
"""

import gc
import logging
import math
import os
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from typing import Any, List, Optional

import numpy as np
import pandas as pd
import pyproj
import pyproj.exceptions

from obspy import Catalog, UTCDateTime

from dbclust.clusterize import Clusterize
from dbclust.clusterize import feed_cluster_stability
from dbclust.clusterize import feed_picks_event_ids
from dbclust.clusterize import feed_picks_probabilities
from dbclust.clusterize import get_picks_from_event
from dbclust.clusterize import merge_cluster_with_common_phases
from dbclust.config import DBClustConfig
from dbclust.db import duckdb_init
from dbclust.dbclust2pyocto import ORPHAN_STABILITY
from dbclust.dbclust2pyocto import adjust_associator_tolerance
from dbclust.inject_spatialite import (
    create_schema,
    import_catalog_to_sqlite,
)
from dbclust.localization import NllLoc
from dbclust.localization import format_event
from dbclust.phase import Phase
from dbclust.phase import import_phases
from dbclust.preprocessing_picks import (
    safe_deduplicate_picks_by_time as deduplicate_picks_by_time,
)
from dbclust.quakeml import deduplicate_picks_and_make_readable_ids
from dbclust.quakeml import feed_distance_from_preloc_to_pref_origin
from dbclust.rename import rename_waveform_id

# uses hierarchical name for selective level control
logger = logging.getLogger("dbclust.core")


# CSV fieldnames for progress tracking
CSV_FIELDNAMES = [
    "task_index",
    "start_time",
    "completion_time",
    "duration_sec",
    "peak_memory_mb",
    "completed_count",
    "total_tasks",
    "progress_pct",
    "time_partition_start",
    "time_partition_end",
]


class MyTemporaryDirectory:
    """Context manager for temporary directories with optional cleanup."""

    def __init__(self, delete: bool = True, dir: Optional[str] = None):
        self.delete = delete
        self.dir = dir
        self.tmp_dir = None

    def __enter__(self) -> str:
        self.tmp_dir = tempfile.mkdtemp(dir=self.dir)
        return self.tmp_dir

    def __exit__(self, exc_type, exc_value, traceback):
        if self.delete and self.tmp_dir:
            shutil.rmtree(self.tmp_dir)
        elif self.tmp_dir:
            logger.info(f"Warning undeleted directory: {self.tmp_dir}")



def write_catalog_atomic(catalog, filename: str, format: str = "QUAKEML") -> None:
    """Write a catalog to a temporary file then rename it, so a crash mid-write
    never leaves a truncated file under the final name."""
    dirname = os.path.dirname(os.path.abspath(filename))
    fd, tmp = tempfile.mkstemp(dir=dirname, prefix=".tmp_", suffix=os.path.basename(filename))
    os.close(fd)
    try:
        catalog.write(tmp, format=format)
        os.replace(tmp, filename)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def noisy_station_ids_by_frequency(
    df: pd.DataFrame,
    frequency_threshold: Optional[float],
    window_duration_minutes: float,
) -> set:
    """Return the station_ids whose pick rate (picks/minute) reaches frequency_threshold."""
    if not frequency_threshold or df is None or df.empty:
        return set()
    total_duration_in_minutes = window_duration_minutes
    if total_duration_in_minutes == 0:
        total_duration_in_minutes = 1.0  # Avoid division by zero
    frequencies = df.groupby("station_id").size() / total_duration_in_minutes
    return set(frequencies[frequencies >= frequency_threshold].index)


def apply_station_filters(
    df: pd.DataFrame,
    blacklist: Optional[List[str]],
    frequency_threshold: Optional[float],
    window_duration_minutes: float,
    rename: Optional[Any],
) -> pd.DataFrame:
    """Apply the station-level filters (blacklist, frequency, rename) to a picks DataFrame.

    Shared between the forward window (df_subset) and the backward-overlap
    window (df_backward_overlap) so both see the same station configuration.
    """
    if blacklist:
        for b in blacklist:
            df = df[~df["station_id"].str.contains(b, regex=True)]

    if frequency_threshold:
        noisy = noisy_station_ids_by_frequency(
            df, frequency_threshold, window_duration_minutes
        )
        df = df[~df["station_id"].isin(noisy)]

    if rename is not None:
        df = rename_waveform_id(df, rename)

    return df


def prepare_window_picks(
    df: pd.DataFrame,
    cfg: DBClustConfig,
    window_duration_minutes: float,
    picks_to_remove: Optional[List] = None,
    tag: str = "",
) -> "tuple[pd.DataFrame, set]":
    """Station-level preparation of a picks frame, shared by the window picks
    and the backward overlap picks so both see the same stations.

    Order: blacklist -> rename -> proximity dedup -> unload of picks already
    associated with an event -> frequency threshold.
    - The rename comes before the dedup and the unload: both must see the
      final station codes (components merged by a rename rule, e.g.
      ECHE/ECHN/ECHZ -> ECH, are deduplicated together, and picks of an
      accepted event carry the renamed code).
    - The frequency threshold comes last: the pick rate of a station is
      counted on the renamed, deduplicated picks still to be clustered.

    Returns:
        (prepared frame, station_ids found too noisy, as renamed)
    """
    if cfg.station.blacklist:
        for b in cfg.station.blacklist:
            df = df[~df["station_id"].str.contains(b, regex=True)]

    if cfg.station.rename is not None and not df.empty:
        df = rename_waveform_id(df.copy(), cfg.station.rename)

    logger.info(f"{tag} Starting pick preprocessing with {len(df)} phases.")
    df = deduplicate_picks_by_time(
        df, cfg.pick.P_proximity_threshold, cfg.pick.S_proximity_threshold
    )
    logger.info(f"{tag} End pick preprocessing with {len(df)} phases.")

    if picks_to_remove:
        n_before = len(df)
        df = unload_picks_list(df, picks_to_remove)
        logger.info(f"{tag} unload picks: {n_before} -> {len(df)} picks.")

    noisy = noisy_station_ids_by_frequency(
        df, cfg.station.frequency_threshold, window_duration_minutes
    )
    if noisy:
        df = df[~df["station_id"].isin(noisy)]
    return df, noisy


def prepare_backward_overlap_picks(
    df: pd.DataFrame,
    cfg: DBClustConfig,
    overlap_duration_minutes: float,
    window_noisy_station_ids: Optional[set] = None,
    tag: str = "",
) -> pd.DataFrame:
    """Prepare the backward overlap picks like the window picks.

    Same steps, same order as prepare_window_picks() (these picks used to be
    frequency-filtered on their original station codes, before the rename
    and the dedup). The frequency threshold is evaluated over the overlap
    duration, and the stations found too noisy in the window are dropped
    too, as for the reserve pool: a station must not be excluded from the
    window yet feed the backward picks.
    """
    df, _ = prepare_window_picks(df, cfg, overlap_duration_minutes, tag=tag)
    if window_noisy_station_ids:
        df = df[~df["station_id"].isin(window_noisy_station_ids)]
    return df


def unload_picks_list(df1: pd.DataFrame, picks: List) -> pd.DataFrame:
    """Remove picks from DataFrame that are in the picks list.

    Format picks coming from events like the ones used as input for dbclust.

    Args:
        df1: DataFrame with picks to filter.
        picks: List of picks to remove.

    Returns:
        Filtered DataFrame.
    """
    df2 = pd.DataFrame(picks, columns=["station_id", "phase_type", "phase_time"])
    df2["station_id"] = df2["station_id"].map(lambda x: ".".join(x.split(".")[:2]) if pd.notna(x) else x)
    df2["phase_time"] = pd.to_datetime(
        df2["phase_time"].map(lambda x: str(x)), utc=True
    )
    # Match on the phase family (P/S), like Phase.identity(): the event pick
    # carries the final phase_hint, which a relabel (e.g. Pg -> Pn) may have
    # changed since the pick was read from the input files.
    df2["phase_family"] = df2["phase_type"].astype(str).str[:1].str.upper()
    # remove duplicate pick as they came from same event but from multiple origins
    df2 = df2[["station_id", "phase_family", "phase_time"]].drop_duplicates()
    df2["unload"] = True

    left = df1.assign(
        phase_family=df1["phase_type"].astype(str).str[:1].str.upper()
    )
    results = pd.merge(
        left, df2, how="left", on=["station_id", "phase_family", "phase_time"]
    )
    keep = results[results["unload"].isna()]
    keep = keep.drop(columns=["unload", "phase_family"])
    return keep


PICK_COLUMNS = (
    "station_id, channel, phase_type, phase_time, phase_score, "
    "phase_evaluation, phase_method, event_id, agency"
)


def _materialize_job_picks(con, pick_type: Optional[str], lo, hi) -> None:
    """Replace the PICKS view by an in-memory table holding only [lo, hi].

    [lo, hi] must cover every time range the job queries: the backward
    overlap before the partition start and the forward overlap after its last
    window. Only a time filter is applied, so the per-window queries (score
    thresholds, phase types, DISTINCT) return exactly what they returned on
    the files. With parquet input the year/month partition columns are kept,
    since the window queries filter on them.
    """
    started = time.time()
    if pick_type == "parquet":
        columns = PICK_COLUMNS + ", year, month"
        partition_filter = (
            f"(year > {lo.year} OR (year = {lo.year} AND month >= {lo.month})) "
            f"AND (year < {hi.year} OR (year = {hi.year} AND month <= {hi.month})) AND "
        )
    else:
        columns = PICK_COLUMNS
        partition_filter = ""
    con.execute(
        f"""
        CREATE TEMP TABLE PICKS_JOB AS
        SELECT {columns} FROM PICKS
        WHERE {partition_filter} phase_time BETWEEN '{lo}' AND '{hi}'
        """
    )
    con.execute("DROP VIEW PICKS")
    con.execute("ALTER TABLE PICKS_JOB RENAME TO PICKS")
    n_rows = con.execute("SELECT COUNT(*) FROM PICKS").fetchone()[0]
    logger.info(
        f"Loaded {n_rows} picks for [{lo}, {hi}] in {time.time() - started:.2f} s"
    )


def get_cross_partition_picks(
    con, start, overlap_timedelta, global_start,
    P_proximity_threshold: float = 0.1,
    S_proximity_threshold: float = 0.2,
    P_proba_threshold: float = 0.6,
    S_proba_threshold: float = 0.5,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Fetch all picks from the backward overlap zone [start-overlap, start).

    Returns a DataFrame with all picks (catalogued and DL automatic),
    deduplicated by time unless deduplicate=False (dbclust() deduplicates
    them after the station rename, see prepare_window_picks).
    Injected into df_subset before HDBSCAN so that cross-partition events
    (suppressed by the forward overlap rule of the previous job) are
    reconstructed with their full pick set in this job.
    """
    backward_start = max(start - overlap_timedelta, global_start)
    if backward_start >= start:
        return pd.DataFrame()

    rqt = f"""
        SELECT DISTINCT station_id, channel, phase_type, phase_time,
                        phase_score, phase_evaluation, phase_method,
                        event_id, agency
        FROM PICKS
        WHERE phase_time >= '{backward_start}' AND phase_time < '{start}'
        AND phase_type IN ('P', 'Pg', 'Pn', 'S', 'Sg', 'Sn')
        AND (
            (phase_type IN ('P', 'Pg', 'Pn') AND phase_score >= {P_proba_threshold})
            OR
            (phase_type IN ('S', 'Sg', 'Sn') AND phase_score >= {S_proba_threshold})
        )
        ORDER BY station_id, phase_time, phase_type,
                 channel, agency, phase_method, phase_score, event_id
    """
    df_all = con.sql(rqt).fetchdf()
    if df_all.empty:
        return pd.DataFrame()

    if df_all["phase_time"].dt.tz is None:
        df_all["phase_time"] = df_all["phase_time"].dt.tz_localize("UTC")
    else:
        df_all["phase_time"] = df_all["phase_time"].dt.tz_convert("UTC")

    if not deduplicate:
        return df_all
    return deduplicate_picks_by_time(df_all, P_proximity_threshold, S_proximity_threshold)


def _reserve_s_band_filter(df: pd.DataFrame, s_proba_threshold_low: float, s_proba_threshold: float) -> pd.DataFrame:
    """Filter a picks DataFrame to the reserve S band.

    Reserve band = S phases with S_proba_threshold_low <= score < S_proba_threshold
    (the main import threshold is never lowered — this is an additional,
    strictly separate pool).
    """
    if df is None or df.empty:
        return pd.DataFrame()
    return df[
        df["phase_type"].isin(["S", "Sg", "Sn"])
        & (df["phase_score"] >= s_proba_threshold_low)
        & (df["phase_score"] < s_proba_threshold)
    ]


def _reserve_s_band_sql(cfg: DBClustConfig, begin, end) -> str:
    """SQL query for the reserve S band of the [begin, end] window.

    Mirrors the main windowed picks query (core.py dbclust()) restricted to
    the S band: S_proba_threshold_low <= phase_score < pick.S_proba_threshold.
    """
    s_low = cfg.reserve_pick.S_proba_threshold_low
    s_high = cfg.pick.S_proba_threshold
    band = (
        "phase_type IN ('S', 'Sg', 'Sn') "
        f"AND phase_score >= {s_low} AND phase_score < {s_high}"
    )

    if cfg.pick.type == "parquet":
        begin_year, begin_month = begin.year, begin.month
        end_year, end_month = end.year, end.month
        time_where = (
            f"(year > {begin_year} OR (year = {begin_year} AND month >= {begin_month})) "
            f"AND (year < {end_year} OR (year = {end_year} AND month <= {end_month})) "
            f"AND phase_time BETWEEN '{begin}' AND '{end}'"
        )
    else:
        time_where = f"phase_time BETWEEN '{begin}' AND '{end}'"

    return f"""
        SELECT DISTINCT station_id, channel, phase_type, phase_time,
                        phase_score, phase_evaluation, phase_method,
                        event_id, agency
        FROM PICKS
        WHERE {time_where}
        AND {band}
        ORDER BY station_id, phase_time, phase_type,
                 channel, agency, phase_method, phase_score, event_id
    """


def get_cross_partition_reserve_picks(
    con,
    start,
    overlap_timedelta,
    global_start,
    s_proba_threshold_low: float,
    s_proba_threshold: float,
    P_proximity_threshold: float = 0.1,
    S_proximity_threshold: float = 0.2,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Fetch reserve-band S picks from the backward overlap zone [start-overlap, start).

    Counterpart of get_cross_partition_picks for the reserve pool, so that
    events straddling a partition boundary keep their reserve S candidates.
    deduplicate=False leaves the time dedup to _prepare_reserve_df(), which
    runs it after the station rename, like the window's reserve picks.
    """
    backward_start = max(start - overlap_timedelta, global_start)
    if backward_start >= start:
        return pd.DataFrame()

    rqt = f"""
        SELECT DISTINCT station_id, channel, phase_type, phase_time,
                        phase_score, phase_evaluation, phase_method,
                        event_id, agency
        FROM PICKS
        WHERE phase_time >= '{backward_start}' AND phase_time < '{start}'
        AND phase_type IN ('S', 'Sg', 'Sn')
        AND phase_score >= {s_proba_threshold_low}
        AND phase_score < {s_proba_threshold}
        ORDER BY station_id, phase_time, phase_type,
                 channel, agency, phase_method, phase_score, event_id
    """
    df_all = con.sql(rqt).fetchdf()
    if df_all.empty:
        return pd.DataFrame()

    if df_all["phase_time"].dt.tz is None:
        df_all["phase_time"] = df_all["phase_time"].dt.tz_localize("UTC")
    else:
        df_all["phase_time"] = df_all["phase_time"].dt.tz_convert("UTC")

    if not deduplicate:
        return df_all
    return deduplicate_picks_by_time(df_all, P_proximity_threshold, S_proximity_threshold)


def _prepare_reserve_df(
    df_reserve: pd.DataFrame,
    cfg: DBClustConfig,
    begin,
    end,
    picks_to_remove: List,
    noisy_station_ids: Optional[set] = None,
) -> pd.DataFrame:
    """Apply to the reserve DataFrame the same filters as the active picks.

    Order mirrors the main flow (see dbclust()): blacklist, proximity dedup
    (merges S picks duplicated across components — without it the
    uniqueness rule in NllLoc would systematically reject multi-component
    S picks), unload of picks already consolidated into a previous event,
    frequency threshold + station rename.

    Frequency threshold: stations dropped as too noisy from the active picks
    (noisy_station_ids, renamed station_id: computed after the rename in
    dbclust(), and df_reserve is renamed above first) are dropped here too, on top
    of the threshold applied to the reserve band itself — a station must
    not be excluded from the active picks yet feed the reserve pool.

    The event_id column is then blanked: a reserve pick consolidated into an
    event must never contaminate event_ids_in_picks (known-event_id
    overrides in NllLoc.get_catalog_from_results).
    """
    if df_reserve is None or df_reserve.empty:
        return pd.DataFrame()

    if cfg.station.blacklist:
        for b in cfg.station.blacklist:
            df_reserve = df_reserve[
                ~df_reserve["station_id"].str.contains(b, regex=True)
            ]

    # Rename before dedup/unload, like the active picks (see dbclust()).
    if cfg.station.rename is not None and not df_reserve.empty:
        df_reserve = rename_waveform_id(df_reserve.copy(), cfg.station.rename)

    df_reserve = deduplicate_picks_by_time(
        df_reserve,
        cfg.pick.P_proximity_threshold,
        cfg.pick.S_proximity_threshold,
    )

    if picks_to_remove:
        df_reserve = unload_picks_list(df_reserve, picks_to_remove)

    if noisy_station_ids:
        df_reserve = df_reserve[~df_reserve["station_id"].isin(noisy_station_ids)]

    df_reserve = apply_station_filters(
        df_reserve,
        blacklist=None,  # already applied above
        frequency_threshold=cfg.station.frequency_threshold,
        window_duration_minutes=(end - begin).total_seconds() / 60,
        rename=None,  # already applied above, before the dedup
    )

    if df_reserve.empty:
        return df_reserve

    df_reserve = df_reserve.copy()
    df_reserve["event_id"] = None
    return df_reserve


def merge_reserve_pool(
    pool: List[Phase],
    new_phases: List[Phase],
    consumed: Optional[dict] = None,
    time_tolerance: float = 0.2,
) -> int:
    """Extend the rolling reserve pool in place with a window's reserve phases.

    Consecutive time windows overlap (end += overlap), so the reserve picks
    of the overlap zone are imported twice. Without this dedup the pool
    would hold two copies of the same physical pick and the uniqueness rule
    of NllLoc._consolidate_reserve_s_picks would reject the station.
    A new phase is skipped when the pool already holds an S pick at the
    same station within time_tolerance, or when it matches a pick already
    consolidated into an accepted event (consumed: {"NET.STA": [timestamps]},
    see NllLoc.reserve_consumed) — otherwise a re-imported pick could be
    consolidated a second time.

    Returns:
        int: number of phases actually added.
    """
    known = defaultdict(list)
    for ph in pool:
        known[f"{ph.network}.{ph.station}"].append(float(ph.time.timestamp))
    if consumed:
        for station_code, times in consumed.items():
            known[station_code].extend(times)

    added = 0
    for ph in new_phases:
        station_code = f"{ph.network}.{ph.station}"
        t = float(ph.time.timestamp)
        if any(abs(t - t0) <= time_tolerance for t0 in known[station_code]):
            continue
        pool.append(ph)
        known[station_code].append(t)
        added += 1
    return added


def find_cluster_phases_for_event(event, clusters: List[List]) -> List:
    """Return the Phase objects from the cluster that produced this event.

    Matching is done by (station, time) against the preferred origin arrivals.
    Returns all phases from the best-matching cluster (not just the arrivals),
    so that picks discarded by NLL are also carried forward.
    """
    idx = find_cluster_index_for_event(event, clusters)
    return list(clusters[idx]) if idx >= 0 else []


def deferred_source_stability(stabilities: List[float], idx: int) -> float:
    """Stability carried by a deferred cluster: its source cluster's, else ORPHAN_STABILITY.

    A deferred cluster must not get a default stability of 1.0: the PyOcto
    clusters later split from it inherit that value and silently bypass the
    P+S stability override.
    """
    if 0 <= idx < len(stabilities):
        return float(stabilities[idx])
    return ORPHAN_STABILITY


def find_cluster_index_for_event(event, clusters: List[List]) -> int:
    """Index of the cluster sharing the most NLL-used arrivals with event, or -1."""
    origin = event.preferred_origin()
    if origin is None:
        return -1

    # Build a set of (station, time) from arrivals that were used by NLL
    pick_by_id = {p.resource_id: p for p in event.picks}
    anchor_keys: set = set()
    for arrival in origin.arrivals:
        if arrival.time_weight is not None and arrival.time_residual is not None:
            pick = pick_by_id.get(arrival.pick_id)
            if pick is not None:
                anchor_keys.add((pick.waveform_id["station_code"], pick.time.datetime))

    if not anchor_keys:
        return -1

    # Find the cluster with the most matching phases
    best_idx = -1
    best_count = 0
    for idx, cluster in enumerate(clusters):
        if not cluster:
            continue
        count = sum(
            1 for p in cluster
            if (p.station, p.time.datetime) in anchor_keys
        )
        if count > best_count:
            best_count = count
            best_idx = idx

    return best_idx


def _event_anchor_ids(event) -> set:
    """Catalog event_ids carried by an event's picks (creation_info.author)."""
    return {
        p.creation_info.author.split("/")[-1]
        for p in event.picks
        if p.creation_info and p.creation_info.author
    }


def _event_pick_keys(event) -> set:
    """(station, phase family, time) identity of an event's picks."""
    keys = set()
    for p in event.picks:
        sta = p.waveform_id["station_code"] if p.waveform_id else ""
        phase = (p.phase_hint or "")[:1]
        keys.add((sta, phase, p.time.datetime))
    return keys


def _event_origin_time(event):
    """Preferred origin time of an event, or None."""
    origin = event.preferred_origin()
    return origin.time if origin is not None else None


def _same_physical_event(a, b, max_origin_dt_s: float) -> bool:
    """True if two accepted events are two localizations of the same event.

    Used to supersede a Rule 1 ***K fallback when a LATER window of the same
    partition re-detects it (***X). Criteria:
    - pick overlap: >= 3 shared picks (same station, phase family, time)
      covering >= half of the smaller event's pick set — a re-detection with
      somewhat different picks still supersedes;
    - anchor only (insufficient pick overlap): the two events share at least
      one catalog anchor (agency event_id in their picks) AND their preferred
      origin times are within max_origin_dt_s. The origin constraint is
      required because a single mis-associated catalog pick can tag two
      DISTINCT events with the same event_id (2017-11-17 aftershock case):
      without it, one event's fallback could be dropped by the other,
      recreating the loss the ***K fallback fixes.
    """
    ka, kb = _event_pick_keys(a), _event_pick_keys(b)
    shared = len(ka & kb)
    if shared >= 3 and shared >= 0.5 * min(len(ka), len(kb)):
        return True
    if not (_event_anchor_ids(a) & _event_anchor_ids(b)):
        return False
    ta, tb = _event_origin_time(a), _event_origin_time(b)
    if ta is None or tb is None:
        return False
    return abs(ta - tb) <= max_origin_dt_s


def _supersede_pending_fallbacks(pending, survivors, window_index, max_origin_dt_s):
    """Supersede ***K fallbacks re-detected in the current window (***X).

    pending: list of (event, creation_window_index) tuples.
    survivors: rule-surviving events of the current window (window_index).
    Only fallbacks created in an EARLIER window can be superseded: an event
    of the same window is a concurrent detection, not a re-detection, and
    must not drop the fallback (it could be a distinct event sharing a
    mis-associated catalog anchor). Survivors may themselves be ***K
    fallbacks created in the current window: a newer-window fallback
    supersedes an older one.

    Returns (still_pending, superseded) where superseded is a list of
    (fallback_event, superseder_event) pairs. Pure: no catalog mutation.
    """
    still_pending = []
    superseded = []
    for fb, fb_window in pending:
        if fb_window >= window_index:
            still_pending.append((fb, fb_window))
            continue
        superseder = None
        for ev in survivors:
            if ev is fb:
                continue
            if _same_physical_event(fb, ev, max_origin_dt_s):
                superseder = ev
                break
        if superseder is not None:
            superseded.append((fb, superseder))
        else:
            still_pending.append((fb, fb_window))
    return still_pending, superseded


def nllloc_kwargs_from_config(cfg: DBClustConfig) -> dict:
    """Build the NllLoc(**kwargs) dict shared by the dbclust pipeline and the
    `relocate` CLI (locate.py), so both construct a locator the same way from
    a given config instead of maintaining two divergent NllLoc(...) call sites
    (see BUGS_COHERENCE_REVIEW_2026-09-17.md, B1).

    Works with both config_type="std" (dbclust pipeline) and "reloc"
    (locate.py CLI, where some sections such as cfg.catalog are unset — see
    DBClustConfig.reloc_no_required_keys) — callers needing CLI-arg overrides
    on top (locate.py) should mutate the returned dict before constructing
    NllLoc.

    Args:
        cfg: DBClust configuration.

    Returns:
        Keyword arguments dict ready to pass to NllLoc(**kwargs).
    """
    # Type assertions and defaults for potentially None config values
    gap_dist_max_km: int = int(cfg.relocation.gap_dist_max_km) if cfg.relocation.gap_dist_max_km is not None else 360
    nll_min_phase: int = cfg.nll.min_phase if cfg.nll.min_phase is not None else 4
    min_score_threshold_pick_zone: float = cfg.relocation.min_score_threshold_pick_zone if cfg.relocation.min_score_threshold_pick_zone is not None else 0.0
    use_pick_zone: bool = cfg.relocation.use_pick_zone if cfg.relocation.use_pick_zone is not None else False
    enable_relabel_pick_zone: bool = cfg.relocation.enable_relabel_pick_zone if cfg.relocation.enable_relabel_pick_zone is not None else False
    enable_cleanup_pick_zone: bool = cfg.relocation.enable_cleanup_pick_zone if cfg.relocation.enable_cleanup_pick_zone is not None else False
    reserve_pick = getattr(cfg, "reserve_pick", None)
    reserve_enabled: bool = bool(reserve_pick and reserve_pick.enable)

    return dict(
        nll_bin=cfg.nll.nlloc_bin,
        scat2latlon_bin=cfg.nll.scat2latlon_bin,
        nll_times_path=cfg.nll.time_path,
        #
        nll_verbose=cfg.nll.verbose,
        nll_default_template=cfg.nll.default_template_file,
        nll_template=cfg.nll.template_path,
        loc_method=cfg.nll.loc_method,
        tmpdir=cfg.file.tmp_path,
        #
        double_pass=cfg.relocation.double_pass,
        P_time_residual_threshold=cfg.relocation.P_time_residual_threshold,
        S_time_residual_threshold=cfg.relocation.S_time_residual_threshold,
        gap_dist_max_km=gap_dist_max_km,
        closest_station_dist_km=cfg.relocation.closest_station_dist_km,
        dist_km_cutoff=cfg.relocation.dist_km_cutoff,
        use_deactivated_arrivals=cfg.relocation.use_deactivated_arrivals,
        keep_manual_picks=cfg.relocation.keep_manual_picks,
        nll_min_phase=nll_min_phase,
        min_station_score=cfg.cluster.min_station_score,
        min_station_with_P_and_S=cfg.cluster.min_station_with_P_and_S,
        min_station_with_P_and_S_stability_override=cfg.cluster.min_station_with_P_and_S_stability_override,
        min_station_with_P_and_S_score_override=cfg.cluster.min_station_with_P_and_S_score_override,
        p_only_max_rms=cfg.cluster.p_only_max_rms,
        ps0_mixed_min_stability=cfg.cluster.ps0_mixed_min_stability,
        small_event_max_station_count=cfg.cluster.small_event_max_station_count,
        small_event_max_rms=cfg.cluster.small_event_max_rms,
        min_ps_ratio=cfg.cluster.min_ps_ratio,
        min_ps_ratio_wilson_z=getattr(cfg.cluster, "min_ps_ratio_wilson_z", None),
        quakeml_settings=asdict(cfg.quakeml),
        keep_scat=cfg.nll.enable_scatter,
        scat_decim=cfg.nll.scatter_decim,
        hypout=cfg.nll.hypout,
        cleanup_tmp_on_error=cfg.file.automatic_cleanup_tmp,
        #
        zones=cfg.zones,
        force_zone_name="",
        min_score_threshold_pick_zone=min_score_threshold_pick_zone,
        use_pick_zone=use_pick_zone,
        enable_relabel_pick_zone=enable_relabel_pick_zone,
        enable_cleanup_pick_zone=enable_cleanup_pick_zone,
        min_dist_relabel_deg=getattr(cfg.relocation, "min_dist_relabel_deg", 0.0),
        min_time_weight=getattr(cfg.relocation, "min_time_weight", None),
        enable_residual_threshold_with_pick_zone=getattr(cfg.relocation, "enable_residual_threshold_with_pick_zone", False),
        pass2_degradation_factor=getattr(cfg.relocation, "pass2_degradation_factor", None),
        pass2_fallback=getattr(cfg.relocation, "pass2_fallback", False),
        fixed_depth_km=getattr(cfg.relocation, "fixed_depth_km", None),
        fixed_depth_xy_refine=getattr(cfg.relocation, "fixed_depth_xy_refine", 2) or 2,
        fixed_depth_search_thickness_km=getattr(cfg.relocation, "fixed_depth_search_thickness_km", 1.0) or 1.0,
        enable_time_weight_outlier_filter=getattr(cfg.relocation, "enable_time_weight_outlier_filter", False),
        time_weight_outlier_mad_factor=getattr(cfg.relocation, "time_weight_outlier_mad_factor", 3.0),
        time_weight_outlier_min_picks=getattr(cfg.relocation, "time_weight_outlier_min_picks", 5),
        time_weight_outlier_absolute_threshold=getattr(cfg.relocation, "time_weight_outlier_absolute_threshold", None),
        enable_residual_outlier_filter=getattr(cfg.relocation, "enable_residual_outlier_filter", False),
        residual_outlier_mad_factor=getattr(cfg.relocation, "residual_outlier_mad_factor", 3.0),
        residual_outlier_min_picks=getattr(cfg.relocation, "residual_outlier_min_picks", 5),
        residual_outlier_abs_floor_s=getattr(cfg.relocation, "residual_outlier_abs_floor_s", 2.0),
        #
        # cfg.catalog is unset when config_type="reloc" (locate.py CLI) —
        # see DBClustConfig.reloc_no_required_keys.
        keep_not_existing_event=getattr(
            getattr(cfg, "catalog", None), "keep_not_existing_event", False
        ),
        # --- Reserve S-pick consolidation (opt-in; reloc mode has it
        # disabled by config validation, and no pool is ever passed there) ---
        reserve_enabled=reserve_enabled,
        reserve_tt_tolerance_s=(
            reserve_pick.tt_tolerance_s if reserve_enabled else 1.0
        ),
        reserve_ps_diff_tolerance_s=(
            reserve_pick.ps_diff_tolerance_s if reserve_enabled else 0.5
        ),
        reserve_ps_count_weight=(
            reserve_pick.ps_count_weight if reserve_enabled else 0.5
        ),
        reserve_vp=reserve_pick.vp if reserve_enabled else 6.0,
        reserve_vs=reserve_pick.vs if reserve_enabled else 3.5,
        reserve_complete_p=bool(reserve_enabled and reserve_pick.complete_p),
        reserve_p_tt_tolerance_s=(
            reserve_pick.p_tt_tolerance_s if reserve_enabled else 0.5
        ),
        reserve_tt_bias_correction=(
            reserve_pick.tt_bias_correction if reserve_enabled else "none"
        ),
        reserve_tt_bias_min_picks=(
            reserve_pick.tt_bias_min_picks if reserve_enabled else 3
        ),
        reserve_tt_bias_linear_min_picks=(
            reserve_pick.tt_bias_linear_min_picks if reserve_enabled else 5
        ),
        reserve_tt_bias_linear_min_span_km=(
            reserve_pick.tt_bias_linear_min_span_km if reserve_enabled else 20.0
        ),
        reserve_tt_bias_max_abs_s=(
            reserve_pick.tt_bias_max_abs_s if reserve_enabled else 1.5
        ),
    )


def get_locator_from_config(cfg: DBClustConfig) -> NllLoc:
    """Create a NllLoc instance from configuration.

    Args:
        cfg: DBClust configuration.

    Returns:
        Configured NllLoc instance.
    """
    return NllLoc(**nllloc_kwargs_from_config(cfg))


def get_clusterize_from_config(cfg: DBClustConfig, phases=None) -> Clusterize:
    """Create a Clusterize instance from configuration.

    Args:
        cfg: DBClust configuration.
        phases: Optional list of phases to cluster.

    Returns:
        Configured Clusterize instance.
    """
    # Type assertions and defaults for potentially None config values
    # float, not int: int() silently truncated fractional values (a
    # max_search_dist of 1.5 s ran as 1 s).
    average_velocity: float = float(cfg.cluster.average_velocity) if cfg.cluster.average_velocity is not None else 5.0
    max_search_dist: float = float(cfg.cluster.max_search_dist) if cfg.cluster.max_search_dist is not None else 100.0
    apparent_vp: float = float(cfg.cluster.apparent_vp) if cfg.cluster.apparent_vp is not None else 6.0
    apparent_vs: float = float(cfg.cluster.apparent_vs) if cfg.cluster.apparent_vs is not None else 3.5
    tt_matrix_fname: str = cfg.cluster.pre_computed_tt_matrix_file or ""
    reserve_pick = getattr(cfg, "reserve_pick", None)
    reserve_enabled: bool = bool(reserve_pick and reserve_pick.enable)
    # Maximum station distance (km) bounding the S-P delay of the pre-NLL
    # reserve bypass window. max_search_dist is a pseudo travel time (s),
    # hence the conversion with average_velocity (km/s).
    reserve_max_station_dist_km: float = (
        float(reserve_pick.max_station_dist_km)
        if reserve_enabled and reserve_pick.max_station_dist_km is not None
        else float(max_search_dist * average_velocity)
    )

    myclust = Clusterize(
        phases=phases,
        min_cluster_size=cfg.cluster.min_cluster_size,
        average_velocity=average_velocity,
        min_station_count=cfg.cluster.min_station_count,
        min_station_with_P_and_S=cfg.cluster.min_station_with_P_and_S,
        min_station_with_P_and_S_stability_override=cfg.cluster.min_station_with_P_and_S_stability_override,
        min_station_with_P_and_S_score_override=cfg.cluster.min_station_with_P_and_S_score_override,
        min_station_score=cfg.cluster.min_station_score,
        min_ps_ratio=cfg.cluster.min_ps_ratio,
        force_keep_catalog_events=cfg.cluster.force_keep_catalog_events,
        apparent_vp=apparent_vp,
        apparent_vs=apparent_vs,
        cluster_selection_method=cfg.cluster.cluster_selection_method,
        allow_single_cluster=cfg.cluster.allow_single_cluster,
        tt_clip_seconds=cfg.cluster.tt_clip_seconds,
        hdbscan_min_samples=cfg.cluster.hdbscan_min_samples,
        max_search_dist=max_search_dist,
        min_com_phases=cfg.cluster.min_picks_common,
        eventid_shared_min_picks_per_cluster=cfg.cluster.eventid_shared_min_picks_per_cluster,
        eventid_shared_min_distinct_ids=cfg.cluster.eventid_shared_min_distinct_ids,
        eventid_merge_max_tt_s=cfg.cluster.eventid_merge_max_tt_s,
        eventid_merge_moveout_min_fraction=cfg.cluster.eventid_merge_moveout_min_fraction,
        eventid_merge_moveout_min_picks=cfg.cluster.eventid_merge_moveout_min_picks,
        eventid_merge_moveout_vp=cfg.cluster.eventid_merge_moveout_vp,
        eventid_merge_moveout_vs=cfg.cluster.eventid_merge_moveout_vs,
        clustering_method=cfg.cluster.clustering_method,
        leiden_resolution=cfg.cluster.leiden_resolution,
        leiden_edge_weight_scale=cfg.cluster.leiden_edge_weight_scale,
        leiden_ps_boost_factor=cfg.cluster.leiden_ps_boost_factor,
        leiden_min_edge_weight=cfg.cluster.leiden_min_edge_weight,
        leiden_vp=cfg.cluster.leiden_vp,
        leiden_vs=cfg.cluster.leiden_vs,
        mega_cluster_fallback_leiden=cfg.cluster.mega_cluster_fallback_leiden,
        mega_cluster_threshold=cfg.cluster.mega_cluster_threshold,
        mega_cluster_min_size=cfg.cluster.mega_cluster_min_size,
        mega_cluster_leiden_resolution=cfg.cluster.mega_cluster_leiden_resolution,
        leiden_hdbscan_fallback=cfg.cluster.leiden_hdbscan_fallback,
        leiden_min_stability=cfg.cluster.leiden_min_stability,
        tt_matrix_fname=tt_matrix_fname,
        tt_matrix_save=cfg.cluster.tt_matrix_save,
        zones=cfg.zones,
        reserve_enabled=reserve_enabled,
        reserve_tt_tolerance_s=(
            reserve_pick.tt_tolerance_s if reserve_enabled else 1.0
        ),
        reserve_max_station_dist_km=reserve_max_station_dist_km,
        reserve_vp=reserve_pick.vp if reserve_enabled else 6.0,
        reserve_vs=reserve_pick.vs if reserve_enabled else 3.5,
    )
    return myclust


def dbclust(
    cfg: DBClustConfig,
    df: Optional[pd.DataFrame] = None,
    job_index: Optional[int] = None,
) -> bool:
    """Detect and localize seismic events given picks.

    This is the main processing function for DBClust. It handles clustering
    of seismic picks and localization using NonLinLoc.

    Args:
        cfg: DBClust configuration containing all parameters.
        df: Optional DataFrame with picks. If None, reads from configured files.
        job_index: Job index for parallel execution. None for sequential mode.

    Returns:
        True if successful, False otherwise.

    The function processes data in parallel using job_index to determine the
    time window. It handles:
    - Clustering with HDBSCAN
    - Localization with NonLinLoc
    - Overlapping time periods and cluster merging
    - Saving results to QuakeML and SQLite formats
    """
    logger.info("")
    logger.info("")
    logger.info(
        f"============== DBClust started (job index: {job_index}) =============="
    )

    if df is None:
        df = pd.DataFrame()

    # Time blocks. A configuration error raises instead of returning False:
    # False means "ran to completion with dropped picks", and executors record
    # such a task as completed in the checkpoint, so it would never be re-run
    # although it produced nothing. An exception leaves it uncompleted.
    if job_index is not None:
        # parallel mode is enabled
        parallel_mode = True

        if cfg.time.time_partitions is None:
            raise ValueError("time_partitions not configured for parallel mode.")

        if job_index < 0 or job_index >= len(cfg.time.time_partitions):
            raise ValueError(f"Invalid job_index {job_index}, out of range.")

        if job_index == len(cfg.time.time_partitions) - 1:
            last_job = True
        else:
            last_job = False
    else:
        # sequential mode
        parallel_mode = False
        last_job = True
        job_index = 0
        if cfg.time.time_partitions is None:
            raise ValueError("time_partitions not configured.")

    start, stop = cfg.time.time_partitions[job_index]

    # Remove any leftover temp DB from a previous run at job startup (once per job).
    if cfg.catalog.enable_sqlite:
        temp_dir = cfg.catalog.temp_db_dir or cfg.catalog.sqlite_db_path
        temp_db_path = os.path.join(temp_dir, f"tmp_worker_{job_index}.db")
        for suffix in ("", "-shm", "-wal"):
            path = temp_db_path + suffix
            if os.path.exists(path):
                os.remove(path)
                logger.debug(f"Removed leftover temp DB file: {path}")

    msg = "started."
    logger.info(f"{msg} Job index: {job_index}, Start: {start}, Stop: {stop}")

    if df is None or df.empty:
        # Uses duckdb
        pick_type = cfg.pick.type or "csv"
        con = duckdb_init(cfg.pick.filenames, pick_type)
    else:
        # Uses the pandas Dataframe given as function argument.
        con = None

    # Set when a window's picks are dropped instead of localized (PyOcto data
    # error, or association exhausted with no further window to retry at) —
    # makes the eventual `return` reflect that data was lost even though the
    # job itself keeps running to completion. See BUGS_COHERENCE_REVIEW_2026-09-17.md, A2.
    picks_lost = False

    try:
        window = pd.Timedelta(minutes=cfg.time.time_window)
        overlap_timedelta = pd.Timedelta(cfg.time.overlap_window, "s")

        total_duration = stop - start
        nb_periods = math.floor(total_duration / window)
        remainder = total_duration % window
        adjusted_stop = start + nb_periods * window
        if remainder > pd.Timedelta(0):
            adjusted_stop = start + (nb_periods + 1) * window

        time_periods = list(
            pd.date_range(start, adjusted_stop, freq=window, inclusive="left")
        )
        time_divisions = [(s, s + window) for s in time_periods]

        logger.info(f"[{job_index}] has {len(time_divisions)} time divisions.")
        logger.info(f"{time_divisions}")

        # Read this job's picks from the input files once: every window query
        # below (active picks, reserve band, backward overlap) then runs on a
        # small in-memory table instead of scanning the files again.
        if con is not None and time_divisions:
            _materialize_job_picks(
                con,
                cfg.pick.type,
                start - overlap_timedelta,
                time_divisions[-1][1] + overlap_timedelta,
            )

        # Instantiate a new tool (but empty) to get clusters
        previous_myclust = get_clusterize_from_config(cfg, phases=None)

        # get a locator
        locator = get_locator_from_config(cfg)

        # keep track of each time division processed
        last_saved_event_count = 0
        picks_to_remove = []
        deferred_phases_next_round: List[List[Phase]] = []  # one sub-list per deferred event
        deferred_stabilities_next_round: List[float] = []  # stability of each deferred event's source cluster
        deferred_phases_keys: set = set()  # (station, time, phase) — global dedup across all deferred events
        clusters_for_deferred_search: List[List[Phase]] = []
        stabilities_for_deferred_search: List[float] = []
        # Reserve S-pool (opt-in): rolling window-level list. Accepted
        # candidates are consumed in place by NllLoc (single use per
        # window); entries older than the previous window are pruned below.
        reserve_pick_cfg = getattr(cfg, "reserve_pick", None)
        reserve_enabled = bool(reserve_pick_cfg and reserve_pick_cfg.enable)
        reserve_phases: List[Phase] = []
        # Rule 1 ***K fallbacks: accepted catalog-anchored events in the
        # window overlap zone are kept in memory (excluded from intermediate
        # flushes) until a LATER window of this partition re-detects them
        # (***X supersede, _supersede_pending_fallbacks) or the partition's
        # final save writes them out. List of (event, creation_window_index).
        pending_fallbacks: list = []
        i = 0

        # start time looping
        for i, (begin, end) in enumerate(time_divisions, start=1):
            # Check if this is the last time divisions
            if job_index is not None and i == len(time_divisions):
                last_partition_job = True
            else:
                last_partition_job = False

            # add the time overlap only if it is not the last round
            pick_end = cfg.pick.end
            if pick_end is None:
                pick_end = pd.Timestamp.now(tz="UTC")
            pick_end_ts = pd.Timestamp(pick_end)
            # Normalize pick_end to match begin's tz-awareness to allow comparison
            if begin.tz is None and pick_end_ts.tz is not None:
                pick_end_ts = pick_end_ts.tz_convert("UTC").tz_localize(None)
            elif begin.tz is not None and pick_end_ts.tz is None:
                pick_end_ts = pick_end_ts.tz_localize("UTC")
            if end >= pick_end_ts:
                end = pick_end_ts
                short_window = True

                # complementary check
                if end < begin:
                    end = begin

            else:
                end += overlap_timedelta
                short_window = False

            logger.info(
                f"============== job index:[{job_index}] Time window extraction with overlap {overlap_timedelta}: #{i}/{len(time_divisions)} picks from {begin} to {end}."
            )

            # Extract picks on this time period
            df_backward_overlap = None  # populated only for first window of non-first jobs
            df_reserve_backward = pd.DataFrame()  # reserve S band of the backward overlap zone
            if con:
                begin_year = begin.year
                begin_month = begin.month
                end_year = end.year
                end_month = end.month

                if cfg.pick.type == "parquet":
                    # benefit from parquet partitioning by year and month
                    rqt = f"""
                        SELECT DISTINCT station_id, channel, phase_type, phase_time,
                                        phase_score, phase_evaluation, phase_method,
                                        event_id, agency
                        FROM PICKS
                        WHERE
                        (year > {begin_year} OR (year = {begin_year} AND month >= {begin_month}))
                        AND
                        (year < {end_year} OR (year = {end_year} AND month <= {end_month}))
                        AND
                        phase_time BETWEEN '{begin}' AND '{end}'
                        AND
                        phase_type IN ('P', 'Pg', 'Pn', 'S', 'Sg', 'Sn')
                        AND (
                            (phase_type IN ('P', 'Pg', 'Pn') AND phase_score >= {cfg.pick.P_proba_threshold})
                            OR
                            (phase_type IN ('S', 'Sg', 'Sn') AND phase_score >= {cfg.pick.S_proba_threshold})
                        )
                        ORDER BY station_id, phase_time, phase_type,
                 channel, agency, phase_method, phase_score, event_id
                    """
                else:
                    # csv
                    rqt = f"""
                        SELECT DISTINCT station_id, channel, phase_type, phase_time,
                                        phase_score, phase_evaluation, phase_method,
                                        event_id, agency
                        FROM PICKS
                        WHERE phase_time BETWEEN '{begin}' AND '{end}'
                        AND phase_type IN ('P', 'Pg', 'Pn', 'S', 'Sg', 'Sn')
                        AND (
                            (phase_type IN ('P', 'Pg', 'Pn') AND phase_score >= {cfg.pick.P_proba_threshold})
                            OR
                            (phase_type IN ('S', 'Sg', 'Sn') AND phase_score >= {cfg.pick.S_proba_threshold})
                        )
                        ORDER BY station_id, phase_time, phase_type,
                 channel, agency, phase_method, phase_score, event_id
                    """

                # Time measure of the query
                start_time = time.time()
                df_subset = con.sql(rqt).fetchdf()
                elapsed_time = time.time() - start_time
                logger.info(f"Query time: {elapsed_time:.2f} s")

                if df_subset["phase_time"].dt.tz is None:
                    df_subset["phase_time"] = df_subset["phase_time"].dt.tz_localize("UTC")
                else:
                    df_subset["phase_time"] = df_subset["phase_time"].dt.tz_convert("UTC")

                # First window of non-first parallel jobs: capture picks from the
                # backward overlap zone [start-overlap, start].  They are not
                # injected into df_subset; they are clustered together with this
                # window's picks in a single pass by
                # Clusterize.build_clusters_from_backward().
                if parallel_mode and job_index > 0 and i == 1:
                    pick_start = cfg.pick.start or pd.Timestamp("1970-01-01")
                    global_start = pd.Timestamp(pick_start).tz_localize(None) if not hasattr(pick_start, 'tz') else pd.Timestamp(pick_start)
                    df_backward_overlap = get_cross_partition_picks(
                        con, start, overlap_timedelta, global_start,
                        cfg.pick.P_proximity_threshold,
                        cfg.pick.S_proximity_threshold,
                        cfg.pick.P_proba_threshold,
                        cfg.pick.S_proba_threshold,
                        deduplicate=False,  # after the rename, in prepare_window_picks
                    )
                    logger.info(
                        f"[{job_index}] Captured {len(df_backward_overlap)} backward overlap picks"
                        f" for post-clustering absorption."
                    )

                    # Reserve S band of the backward overlap zone: events
                    # straddling a partition boundary keep their candidates.
                    if reserve_enabled:
                        df_reserve_backward = get_cross_partition_reserve_picks(
                            con,
                            start,
                            overlap_timedelta,
                            global_start,
                            cfg.reserve_pick.S_proba_threshold_low,
                            cfg.pick.S_proba_threshold,
                            cfg.pick.P_proximity_threshold,
                            cfg.pick.S_proximity_threshold,
                            deduplicate=False,  # after the rename, in _prepare_reserve_df
                        )
                        logger.info(
                            f"[{job_index}] Captured {len(df_reserve_backward)} "
                            f"backward overlap reserve S picks."
                        )

            else:
                # Both bounds included, as the DuckDB path (BETWEEN)
                df_subset = df[(df["phase_time"] >= begin) & (df["phase_time"] <= end)]

            if df_subset.empty and previous_myclust.phases_count() == 0 and not deferred_phases_next_round:
                logger.info(f"[{job_index}] Skipping clustering {len(df_subset)} phases.")
                continue

            # Station-level preparation of the window picks (blacklist,
            # rename, proximity dedup, unload of already-associated picks,
            # frequency threshold), see prepare_window_picks().
            # picks_to_remove is kept for the reserve pool, prepared below.
            reserve_picks_to_remove = list(picks_to_remove)
            df_subset, noisy_station_ids = prepare_window_picks(
                df_subset,
                cfg,
                (end - begin).total_seconds() / 60,
                picks_to_remove=picks_to_remove,
                tag=f"[{job_index}]",
            )
            picks_to_remove = []

            if df_backward_overlap is not None and not df_backward_overlap.empty:
                df_backward_overlap = prepare_backward_overlap_picks(
                    df_backward_overlap,
                    cfg,
                    overlap_timedelta.total_seconds() / 60,
                    noisy_station_ids,
                    tag=f"[{job_index}] backward overlap:",
                )

            # Reserve S-band pool (opt-in): read the low-probability S band
            # of this window. The pool is NEVER injected into df_subset or
            # the clustering pick sets — it only feeds the pre-NLL bypass
            # check (Clusterize) and the pass1->pass2 consolidation (NllLoc).
            df_reserve = pd.DataFrame()
            if reserve_enabled:
                if con:
                    df_reserve = con.sql(
                        _reserve_s_band_sql(cfg, begin, end)
                    ).fetchdf()
                    if not df_reserve.empty:
                        if df_reserve["phase_time"].dt.tz is None:
                            df_reserve["phase_time"] = df_reserve[
                                "phase_time"
                            ].dt.tz_localize("UTC")
                        else:
                            df_reserve["phase_time"] = df_reserve[
                                "phase_time"
                            ].dt.tz_convert("UTC")
                    logger.info(
                        f"[{job_index}] Reserve S band: {len(df_reserve)} picks "
                        f"([{cfg.reserve_pick.S_proba_threshold_low}, "
                        f"{cfg.pick.S_proba_threshold}) in window."
                    )
                elif not df.empty:
                    df_reserve = _reserve_s_band_filter(
                        df[
                            (df["phase_time"] >= begin)
                            & (df["phase_time"] <= end)  # as BETWEEN
                        ],
                        cfg.reserve_pick.S_proba_threshold_low,
                        cfg.pick.S_proba_threshold,
                    )
                    logger.info(
                        f"[{job_index}] Reserve S band (in-memory): "
                        f"{len(df_reserve)} picks in window."
                    )
                # Backward overlap reserve picks (first window of a non-first
                # job) go through the same preparation as the window's.
                # An empty window frame has a naive datetime64 phase_time:
                # concatenating it with the tz-aware backward frame degrades
                # the column to object and breaks the dedup arithmetic.
                if not df_reserve_backward.empty:
                    if df_reserve.empty:
                        df_reserve = df_reserve_backward
                    else:
                        df_reserve = pd.concat(
                            [df_reserve, df_reserve_backward], ignore_index=True
                        )
            logger.info(f"[{job_index}] Starting clustering with {len(df_subset)} phases.")

            # Reserve pool: same filters as the active picks (blacklist,
            # dedup, unload, frequency threshold, rename) + event_id
            # stripping. Stations dropped as too noisy from the active picks
            # are dropped from the reserve pool too.
            if reserve_enabled:
                df_reserve = _prepare_reserve_df(
                    df_reserve,
                    cfg,
                    begin,
                    end,
                    reserve_picks_to_remove,
                    noisy_station_ids,
                )

            # Import forward picks and get coordinates
            forward_phases = import_phases(
                df_subset,
                cfg.pick.P_proba_threshold,
                cfg.pick.S_proba_threshold,
                cfg.pick.P_uncertainty,
                cfg.pick.S_uncertainty,
                cfg.station.info_sta,
                cfg.station.fallback_df,
                bbox=cfg.pick.bbox,
            )

            # Import reserve S-band picks (coordinates via the same
            # inventory/fallback path). The pool is a rolling window-level
            # list, never a cluster pick set.
            reserve_phases_window: List[Phase] = []
            if reserve_enabled:
                if not df_reserve.empty:
                    reserve_phases_window = import_phases(
                        df_reserve,
                        0.0,  # no P phase in the reserve band
                        cfg.reserve_pick.S_proba_threshold_low,
                        cfg.pick.P_uncertainty,
                        cfg.pick.S_uncertainty,
                        cfg.station.info_sta,
                        cfg.station.fallback_df,
                        bbox=cfg.pick.bbox,
                    )
                    logger.info(
                        f"[{job_index}] Reserve pool: "
                        f"{len(reserve_phases_window)} S phase(s) imported."
                    )
                    del df_reserve
                    gc.collect()

            if logger.isEnabledFor(logging.DEBUG):
                for p in forward_phases:
                    p.show_all()

            # clean up
            del df_subset
            gc.collect()

            if logger.isEnabledFor(logging.DEBUG):
                logger.info("previous_myclust:")
                previous_myclust.show_clusters()

            if df_backward_overlap is not None and not df_backward_overlap.empty:
                # Backward picks available: cluster backward+forward together in one
                # HDBSCAN pass so that late arrivals of backward events (e.g. S picks
                # arriving just after the job boundary) are not mixed into forward
                # clusters from different events.
                backward_phases = import_phases(
                    df_backward_overlap,
                    cfg.pick.P_proba_threshold,
                    cfg.pick.S_proba_threshold,
                    cfg.pick.P_uncertainty,
                    cfg.pick.S_uncertainty,
                    cfg.station.info_sta,
                    cfg.station.fallback_df,
                    bbox=cfg.pick.bbox,
                )
                myclust = get_clusterize_from_config(cfg, phases=None)
                myclust.build_clusters_from_backward(backward_phases, forward_phases)
                del backward_phases
            else:
                myclust = get_clusterize_from_config(cfg, phases=forward_phases)

            del forward_phases
            df_backward_overlap = None

            if logger.isEnabledFor(logging.DEBUG):
                logger.info("myclust:")
                myclust.show_clusters()

            # check if some clusters share phases with previous round
            logger.info("Check clusters related to the same event (overlapped zone).")

            # Inject deferred cluster phases from the previous ***D event into myclust
            # BEFORE merge and smart-overlap promotion, so the cluster can absorb nearby
            # noise picks from the current window and participate in the ready/deferred split.
            if deferred_phases_next_round:
                total_deferred = sum(len(c) for c in deferred_phases_next_round)
                logger.info(
                    f"[{job_index}] Injecting {total_deferred} deferred"
                    f" cluster phases ({len(deferred_phases_next_round)} event(s))"
                    f" into myclust (partition #{i}) for enrichment."
                )
                for event_cluster, stab in zip(
                    deferred_phases_next_round, deferred_stabilities_next_round
                ):
                    myclust.absorb_deferred_cluster(
                        event_cluster,
                        overlap_seconds=cfg.time.overlap_window,
                        stability=stab,
                    )
                deferred_phases_next_round = []
                deferred_stabilities_next_round = []
                deferred_phases_keys = set()

            previous_myclust, myclust, _ = (
                merge_cluster_with_common_phases(
                    previous_myclust,
                    myclust,
                    cfg.cluster.min_picks_common,
                    eventid_shared_min_picks_per_cluster=cfg.cluster.eventid_shared_min_picks_per_cluster,
                    eventid_shared_min_distinct_ids=cfg.cluster.eventid_shared_min_distinct_ids,
                )
            )

            if last_partition_job:
                logger.info(
                    "==> Last job in the time partition, merging all remaining clusters."
                )
                previous_myclust.merge(myclust)
            elif parallel_mode and job_index > 0 and i == 1 and myclust.n_clusters > 0:
                # Window #1 of a non-first parallel job: the single cluster produced by
                # build_clusters_from_backward spans backward+forward picks and would be
                # fully deferred by the temporal promotion logic (last_pick >= overlap_start).
                # Instead, promote it unconditionally so PyOcto can separate its events —
                # those with picks in the overlap zone will be re-deferred by Rule 1.
                logger.info(
                    f"[{job_index}] Window #1 backward+forward: promoting all {myclust.n_clusters}"
                    f" cluster(s) to previous_myclust for PyOcto processing."
                )
                previous_myclust.merge(myclust)
                # Clear myclust so these clusters are not re-processed in window #2.
                myclust = get_clusterize_from_config(cfg, phases=None)
            elif myclust.n_clusters > 0:
                # Smart overlap promotion: only promote clusters whose picks are entirely
                # before the overlap zone (temporally complete — they won't gain more picks
                # in the next window). Clusters with picks reaching into the overlap zone
                # are left to carry over naturally so they merge with the next window's picks
                # and avoid forming contaminated mega-clusters.
                # short_window has no meaningful overlap zone: all clusters are ready.
                overlap_start = UTCDateTime(
                    (end - overlap_timedelta).isoformat() if not short_window else end.isoformat()
                )

                ready_clusters = []
                ready_stabilities = []
                deferred_clusters = []
                deferred_stabilities = []

                for j, cluster in enumerate(myclust.clusters):
                    if not cluster:
                        continue
                    last_pick_ts = max(p.time for p in cluster)
                    stab = deferred_source_stability(myclust.clusters_stability, j)
                    if last_pick_ts < overlap_start:
                        ready_clusters.append(cluster)
                        ready_stabilities.append(stab)
                    else:
                        deferred_clusters.append(cluster)
                        deferred_stabilities.append(stab)

                if ready_clusters:
                    overlap_start_label = overlap_start.isoformat()
                    logger.info(
                        f"Promoting {len(ready_clusters)} temporally-complete cluster(s) "
                        f"(all picks before overlap zone {overlap_start_label}); "
                        f"{len(deferred_clusters)} cluster(s) deferred to next window."
                    )
                    previous_myclust.clusters += ready_clusters
                    previous_myclust.n_clusters = len(previous_myclust.clusters)
                    previous_myclust.clusters_stability = np.concatenate([
                        np.atleast_1d(np.array(previous_myclust.clusters_stability, dtype=float)),
                        np.array(ready_stabilities, dtype=float),
                    ])
                    # Move noise from myclust into the promoted batch so PyOcto has
                    # access to unassigned picks without double-counting.
                    previous_myclust.noise = (
                        list(getattr(previous_myclust, "noise", []) or [])
                        + list(myclust.noise or [])
                    )
                    previous_myclust.n_noise = len(previous_myclust.noise)
                else:
                    logger.info(
                        f"No temporally-complete clusters: all {myclust.n_clusters} "
                        f"cluster(s) have picks in the overlap zone, deferring to next window."
                    )

                # Keep only deferred clusters in myclust for next round
                myclust.clusters = deferred_clusters
                myclust.n_clusters = len(deferred_clusters)
                myclust.clusters_stability = (
                    np.array(deferred_stabilities, dtype=float)
                    if deferred_stabilities
                    else np.ones(0, dtype=float)
                )
                myclust.noise = [] if ready_clusters else list(myclust.noise or [])
                myclust.n_noise = len(myclust.noise)

            # Snapshot after PyOcto (or before if disabled) — per-event clusters used
            # by find_cluster_phases_for_event to match ***D events to their exact cluster.
            clusters_for_deferred_search = list(previous_myclust.clusters)
            stabilities_for_deferred_search = list(previous_myclust.clusters_stability)

            if cfg.pyocto.enable and cfg.pyocto.current_model:
                try:
                    result = adjust_associator_tolerance(
                        previous_myclust,
                        cfg,
                        tolerance_steps={1: 1, 0.5: 0.1, 0: 0.05},
                        min_tolerance=0.1,
                        include_noise_in_aggregation=cfg.cluster.include_noise_in_aggregation,
                        # logger.level is NOTSET (0) on this child logger
                        log_level=logger.getEffectiveLevel(),
                    )
                except pyproj.exceptions.ProjError as e:
                    # Data error (bad/out-of-range station coordinates for this window's
                    # lat/lon extent) — see dbclust2pyocto.py's "Check stations coordinates"
                    # log lines. Retrying with the same stations would fail identically, so
                    # this window's picks (previous_myclust) are not recoverable: log loudly
                    # with an exact count and drop them, but keep the job running — myclust's
                    # deferred content (this window's not-yet-ready clusters) is untouched and
                    # still carries forward normally via previous_myclust = myclust below.
                    n_lost = previous_myclust.phases_count()
                    logger.error(
                        f"[job={job_index}] Projection error in window {i}/{len(time_divisions)} "
                        f"[{begin}, {end}): {e}. Dropping {n_lost} unrecoverable picks from "
                        f"previous_myclust (bad station coordinates for this window's extent — "
                        f"see lat_range/lon_range logged above). These picks will NOT be "
                        f"localized."
                    )
                    picks_lost = True
                    previous_myclust = get_clusterize_from_config(cfg, phases=None)
                except Exception as e:
                    logger.exception(
                        f"Unexpected error in adjust_associator_tolerance(): {e}"
                    )
                    raise

                else:
                    if result is None:
                        # Tolerance exhausted, not necessarily a data problem (e.g. too few
                        # correlated picks in this window alone) — report previous_myclust
                        # forward into myclust so it's retried at the next window with more
                        # picks/context, mirroring the existing deferred-cluster mechanism.
                        # Only give up for real once there is no next window to retry at.
                        n_carried = previous_myclust.phases_count()
                        if last_partition_job:
                            # No further window in this job to carry the picks forward
                            # to — log loudly and drop them, but keep the job running
                            # to completion rather than crashing it (see
                            # BUGS_COHERENCE_REVIEW_2026-09-17.md, A2).
                            logger.error(
                                f"[job={job_index}] PyOcto association failed with every "
                                f"pick_match_tolerance in window {i}/{len(time_divisions)} "
                                f"[{begin}, {end}), and this is the last window of the job: "
                                f"dropping {n_carried} unrecoverable picks from "
                                f"previous_myclust. These picks will NOT be localized."
                            )
                            picks_lost = True
                            previous_myclust = get_clusterize_from_config(cfg, phases=None)
                        else:
                            logger.warning(
                                f"[job={job_index}] PyOcto association failed with every "
                                f"pick_match_tolerance in window {i}/{len(time_divisions)} "
                                f"[{begin}, {end}). Carrying {n_carried} picks from "
                                f"previous_myclust forward to window {i + 1} for retry "
                                f"instead of discarding them."
                            )
                            myclust.merge(previous_myclust)
                            previous_myclust = get_clusterize_from_config(cfg, phases=None)
                    else:
                        previous_myclust = result
                        # Update snapshot: PyOcto has now split mega-clusters into per-event clusters.
                        clusters_for_deferred_search = list(previous_myclust.clusters)
                        stabilities_for_deferred_search = list(previous_myclust.clusters_stability)

            # Process previous_myclust and wait next round to process myclust
            with MyTemporaryDirectory(
                dir=cfg.file.obs_path, delete=cfg.file.automatic_cleanup_tmp
            ) as TMP_OBS_PATH:
                my_obs_path = os.path.join(TMP_OBS_PATH, f"{i}")
                # Merge any clusters that share a dominant event_id before NLL submission.
                # This prevents the same physical event from being localized twice when
                # ready_clusters (promoted from myclust) and/or PyOcto fallback leave two
                # Leiden communities covering the same earthquake in previous_myclust.
                previous_myclust.cluster_merge_based_on_eventid()

                # Rolling reserve pool: prune entries older than the
                # previous window (deferred clusters span at most one window
                # back), then add this window's candidates. NllLoc consumes
                # accepted candidates in place (single use per window).
                if reserve_enabled:
                    cutoff = begin - (end - begin) - overlap_timedelta
                    reserve_phases[:] = [
                        ph for ph in reserve_phases if ph.time >= cutoff
                    ]
                    locator.prune_reserve_consumed(UTCDateTime(cutoff))
                    # Dedup against the previous (overlapping) window's
                    # entries and against picks already consumed.
                    n_added = merge_reserve_pool(
                        reserve_phases,
                        reserve_phases_window,
                        consumed=locator.reserve_consumed,
                        time_tolerance=cfg.pick.S_proximity_threshold,
                    )
                    logger.info(
                        f"[{job_index}] Reserve pool for localization: "
                        f"{len(reserve_phases)} S phase(s) "
                        f"({n_added}/{len(reserve_phases_window)} new from this window)."
                    )
                    # Orphan picks (active picks PyOcto put in no event) join
                    # a COPY of the pool for this localization round only:
                    # they are active picks, which later windows may cluster
                    # again, so they must never stay in the rolling pool.
                    pool_for_loc = reserve_phases
                    orphan_ids: set = set()
                    if reserve_pick_cfg.include_orphan_picks:
                        orphans = [
                            ph for ph in (getattr(previous_myclust, "orphan_picks", None) or [])
                            if ph.coord is not None
                            and (ph.is_s() or (reserve_pick_cfg.complete_p and ph.is_p()))
                        ]
                        pool_for_loc = list(reserve_phases)
                        n_orphans = merge_reserve_pool(
                            pool_for_loc,
                            orphans,
                            consumed=locator.reserve_consumed,
                            time_tolerance=cfg.pick.S_proximity_threshold,
                        )
                        orphan_ids = {id(ph) for ph in pool_for_loc[len(reserve_phases):]}
                        logger.info(
                            f"[{job_index}] Orphan picks added to the pool for this "
                            f"round: {n_orphans}/{len(orphans)} "
                            f"({sum(1 for ph in pool_for_loc[len(reserve_phases):] if ph.is_p())} P)."
                        )
                    locator.reserve_orphan_ids = orphan_ids
                    previous_myclust.reserve_pool = pool_for_loc

                nll_picks = previous_myclust.generate_nllobs(
                    my_obs_path, context_tag=f"job={job_index} win={i}/{len(time_divisions)}"
                )

                logger.info("-" * 60)
                logger.info(f"Starting localization using {locator.loc_method}.")
                with MyTemporaryDirectory(
                    dir=cfg.file.tmp_path,
                    delete=cfg.file.automatic_cleanup_tmp,
                ) as tmpdir_automaticaly_cleaned:
                    locator.tmpdir = tmpdir_automaticaly_cleaned

                    clustcat = locator.get_localisations_from_nllobs_dir(
                        my_obs_path,
                        picks=nll_picks,
                        append=True,
                        reserve_picks=pool_for_loc if reserve_enabled else None,
                    )
                    if reserve_enabled and orphan_ids:
                        # Back to the rolling pool without this round's orphans
                        # (consumed entries were removed, released ones put back).
                        reserve_phases[:] = [
                            ph for ph in pool_for_loc if id(ph) not in orphan_ids
                        ]
                    if reserve_enabled:
                        locator.reserve_orphan_ids = set()

                    if cfg.nll.enable_scatter and locator.scat_files:
                        for scat_src, event_id_short in locator.scat_files:
                            if not os.path.exists(scat_src):
                                continue
                            scat_dest = os.path.join(
                                cfg.catalog.qml_path, f"{event_id_short}.scat"
                            )
                            try:
                                shutil.copy2(scat_src, scat_dest)
                                logger.info(f"Scatter file copied to {scat_dest}")
                            except (IOError, OSError) as e:
                                logger.warning(f"Failed to copy scatter file for {event_id_short}: {e}")
                    # These scatter files live in this window's tmp dir, removed
                    # on exit: do not walk them again at every later window.
                    locator.scat_files = []

            if len(clustcat) > 0:
                for event in sorted(
                    clustcat.events, key=lambda e: e.preferred_origin().time
                ):
                    origin = event.preferred_origin()
                    picks = get_picks_from_event(event, origin, None)
                    if not picks:
                        logger.warning(f"Event {event.resource_id.id} has no picks, skipping")
                        continue
                    _, _, first_pick_time = picks[0]
                    _, _, last_pick_time = picks[-1]

                    # check if the event is in the overlapped zone
                    event_in_overlapped_zone = False
                    if not short_window:
                        next_begin = end - overlap_timedelta
                        if first_pick_time > next_begin:
                            event_in_overlapped_zone = True
                    else:
                        next_begin = end

                    logger.info(
                        f"Event first pick is: {first_pick_time}, last pick is: {last_pick_time}, "
                        f"overlapped zone starts: {begin}, next overlapped zone starts: {next_begin}, "
                        f"short_window={short_window}, last_job_partition={last_partition_job}, last_job={last_job}, "
                        f"pick_in_overlapped_zone={event_in_overlapped_zone}"
                    )

                    # Rule 0 — Backward overlap zone (parallel mode, first window of job N):
                    # any event whose last pick falls before the job's partition start was
                    # already handled by job N-1 and must be suppressed to avoid duplicates.
                    # EXCEPTION: if first_pick >= start - overlap, job N-1's Rule 2 would have
                    # deferred this event (not kept it), so we must NOT suppress it here.
                    if (
                        parallel_mode
                        and job_index > 0
                        and i == 1
                        and last_pick_time < start
                        and first_pick_time < start - overlap_timedelta
                    ):
                        for line in format_event(event, "***D"):
                            logger.info(line)
                        logger.info(
                            f"Event in backward overlap zone (last_pick={last_pick_time} < partition_start={start}), suppressed ({event.resource_id.id})"
                        )
                        locator.catalog.events.remove(event)
                        locator.nb_events = len(locator.catalog)
                        try:
                            clustcat.events.remove(event)
                        except ValueError:
                            pass

                    # Rule 1 — Window overlap zone: first_pick falls beyond next_begin.
                    # The next window will detect this event with more picks.
                    elif (not last_partition_job) and event_in_overlapped_zone:
                        # Catalog-anchored events (agency event_id carried by their
                        # picks, Phase.to_pick -> creation_info.author) are kept as a
                        # fallback when cfg.time.keep_anchored_overlap_events is True:
                        # Rule 1 assumes the next window re-detects the event, but
                        # that re-detection can fail the post-NLL gate, losing the
                        # event entirely (proof case 2026-12-23, INGV 22157411:
                        # accepted in window 1/6 at 44.412/10.510, deleted here,
                        # re-detected in window 2/6 as a deferred-phase mega-cluster
                        # and rejected at the mixed ps=0 gate). The fallback stays
                        # in memory (excluded from intermediate flushes) until a
                        # later window re-detects the event (***X supersede) or the
                        # partition's final save writes it out.
                        anchored = cfg.time.keep_anchored_overlap_events and any(
                            p.creation_info and p.creation_info.author
                            for p in event.picks
                        )
                        if anchored:
                            for line in format_event(event, "***K"):
                                logger.info(line)
                            logger.info(
                                f"Event in overlapped zone but catalog-anchored: kept as fallback "
                                f"({event.resource_id.id}); phases still deferred for next window re-clustering; "
                                f"fallback held in memory until superseded by a later window or partition end"
                            )
                            pending_fallbacks.append((event, i))
                        else:
                            for line in format_event(event, "***D"):
                                logger.info(line)
                            logger.info(
                                f"Found event in overlapped zone to be (D)eleted ({event.resource_id.id})"
                            )

                        src_idx = find_cluster_index_for_event(
                            event, clusters_for_deferred_search
                        )
                        cluster_phases = (
                            list(clusters_for_deferred_search[src_idx]) if src_idx >= 0 else []
                        )
                        if cluster_phases:
                            event_cluster: List[Phase] = []
                            added = 0
                            for p in cluster_phases:
                                key = p.identity()
                                if key not in deferred_phases_keys:
                                    event_cluster.append(p)
                                    deferred_phases_keys.add(key)
                                    added += 1
                            if event_cluster:
                                deferred_phases_next_round.append(event_cluster)
                                deferred_stabilities_next_round.append(
                                    deferred_source_stability(
                                        stabilities_for_deferred_search, src_idx
                                    )
                                )
                            logger.info(
                                f"[{job_index}] Deferred {added} cluster phases from overlap-zone event for next window re-clustering."
                            )

                        if not anchored:
                            locator.catalog.events.remove(event)
                            locator.nb_events = len(locator.catalog)
                            try:
                                clustcat.events.remove(event)
                            except ValueError:
                                pass

                    # Rule 2 — Forward overlap zone (parallel mode, last window of job N):
                    # any event starting in [stop-overlap, stop] is deferred to job N+1,
                    # which will reconstruct it with the full pick set via backward injection.
                    elif (
                        parallel_mode
                        and not last_job
                        and last_partition_job
                        and first_pick_time >= stop - overlap_timedelta
                    ):
                        for line in format_event(event, "***D"):
                            logger.info(line)
                        logger.info(
                            f"Event in forward overlap zone (first_pick={first_pick_time} >= "
                            f"stop-overlap={stop - overlap_timedelta}), deferred to next job "
                            f"({event.resource_id.id})"
                        )

                        locator.catalog.events.remove(event)
                        locator.nb_events = len(locator.catalog)
                        try:
                            clustcat.events.remove(event)
                        except ValueError:
                            pass

                    # Rule 3 — Straddle: first_pick in normal zone, last_pick in overlap zone.
                    # Intermediate window: prune picks beyond next_begin and keep the event.
                    # Last window of job N (last_partition_job): suppress — job N+1 has full picks.
                    elif (
                        event.event_type != "not existing"
                        and not (last_partition_job and last_job)
                        and first_pick_time < next_begin
                        and last_pick_time >= next_begin
                    ):
                        if last_partition_job:
                            for line in format_event(event, "***D"):
                                logger.info(line)
                            logger.info(
                                f"Cross-partition event suppressed, next job will handle it ({event.resource_id.id})"
                            )
                            locator.catalog.events.remove(event)
                            locator.nb_events = len(locator.catalog)
                            try:
                                clustcat.events.remove(event)
                            except ValueError:
                                pass
                        else:
                            for line in format_event(event, "***P"):
                                logger.info(line)
                            logger.info(
                                f"Found event between normal and overlapped zone where picks must be (P)runed ({event.resource_id.id})"
                            )
                            for origin in event.origins:
                                event_picks = get_picks_from_event(
                                    event, origin, next_begin
                                )
                                picks_to_remove += event_picks

                    # Rule 4 — Normal acceptance
                    else:
                        for line in format_event(event, "****"):
                            logger.info(line)
            else:
                logger.info("No event found in theses clusters.")

            # Supersede ***K fallbacks re-detected in this window. Only
            # rule-surviving events (still in clustcat after the rules loop)
            # can supersede, and only fallbacks created in an EARLIER window:
            # a same-window event is a concurrent detection, not a
            # re-detection, and must not drop the fallback. The fallback is
            # dropped from locator.catalog and the re-detected version stays.
            if pending_fallbacks and len(clustcat) > 0:
                still_pending, superseded = _supersede_pending_fallbacks(
                    pending_fallbacks,
                    list(clustcat.events),
                    i,
                    cfg.time.fallback_supersede_max_origin_dt_s,
                )
                for fb, superseder in superseded:
                    try:
                        locator.catalog.events.remove(fb)
                        locator.nb_events = len(locator.catalog)
                    except ValueError:
                        pass
                    try:
                        clustcat.events.remove(fb)
                    except ValueError:
                        pass
                    for line in format_event(fb, "***X"):
                        logger.info(line)
                    logger.info(
                        f"***K fallback superseded by re-detection "
                        f"({superseder.resource_id.id}); fallback dropped "
                        f"({fb.resource_id.id})"
                    )
                pending_fallbacks = still_pending

            # Write picks probabilities and event_ids
            feed_picks_probabilities(clustcat, previous_myclust.clusters)
            feed_picks_event_ids(clustcat, previous_myclust.clusters)
            feed_cluster_stability(
                clustcat,
                previous_myclust.clusters,
                previous_myclust.clusters_stability,
                getattr(previous_myclust, "clusters_pyocto_ops", None),
            )

            # Write distance from preferred origin and prelocalization
            clustcat = feed_distance_from_preloc_to_pref_origin(clustcat)

            # Write partial qml file and clean catalog from memory.
            # Pending ***K fallbacks are excluded from intermediate flushes:
            # they stay in memory until superseded (***X) or written by the
            # partition's final save.
            last_saved_event_count += len(clustcat)
            if last_saved_event_count > cfg.catalog.event_flush_count:
                if pending_fallbacks:
                    fb_ids = {id(fb) for fb, _ in pending_fallbacks}
                    flush_cat = Catalog(
                        events=[
                            e for e in locator.catalog.events if id(e) not in fb_ids
                        ]
                    )
                    save_catalog(flush_cat, cfg, job_index, part=i)
                    locator.catalog.events = [
                        e for e in locator.catalog.events if id(e) in fb_ids
                    ]
                    locator.nb_events = len(locator.catalog)
                else:
                    save_catalog(locator.catalog, cfg, job_index, part=i)
                    locator.catalog.clear()
                gc.collect()
                last_saved_event_count = 0

            # prepare next round. previous_myclust (just localized) is dropped
            # here; a deferred cluster is either in it (promoted, localized
            # once) or still in myclust (re-deferred), never in both.
            previous_myclust = myclust

        # Save remaining events
        save_catalog(locator.catalog, cfg, job_index, part=i + 1, finalize=True)
        logger.info(f"Finalizing job index: {job_index}")
        if picks_lost:
            logger.error(
                f"[job={job_index}] Completed with unrecoverable picks dropped in at "
                f"least one window (see 'Dropping ... unrecoverable picks' above) — "
                f"reporting failure despite reaching the end of the job."
            )
        return not picks_lost
    finally:
        if con is not None:
            con.close()


def save_catalog(
    catalog,
    cfg: DBClustConfig,
    job_index: Optional[int] = None,
    part: Optional[int] = None,
    finalize: bool = False,
) -> None:
    """Save the catalog to QuakeML and/or SQLite file formats.

    Args:
        catalog: The seismic event catalog to be saved.
        cfg: Configuration containing save paths and options.
        job_index: Job index for parallel execution, used for naming files.
        part: Part number for splitting the catalog, used for naming files.
        finalize: If True, the catalog is saved as a final output.
    """
    # Determine file name based on job index and part
    if job_index is not None:
        qml_filename = os.path.join(
            cfg.catalog.qml_path,
            f"{cfg.catalog.qml_base_filename}-{job_index}-{part}.qml",
        )
    else:
        qml_filename = os.path.join(
            cfg.catalog.qml_path, f"{cfg.catalog.qml_base_filename}-{part}.qml"
        )

    logger.info(
        f"Saving catalog: finalizing={finalize}, part={part}, job_index={job_index}, nb_events={len(catalog)}"
    )

    # Deduplicate picks and create readable IDs
    catalog = deduplicate_picks_and_make_readable_ids(
        catalog,
        prefix=cfg.quakeml.event_prefix,
        smi_base=cfg.quakeml.smi_base,
    )

    # Save to QuakeML file if enabled
    if cfg.catalog.enable_quakeml_file and len(catalog) > 0:
        logger.info(f"Writing {len(catalog)} events to {qml_filename}")
        write_catalog_atomic(catalog, qml_filename, format="QUAKEML")

    # Save to a per-worker temporary SQLite database (merged later by finalize_sqlite())
    if cfg.catalog.enable_sqlite and len(catalog) > 0:
        temp_dir = cfg.catalog.temp_db_dir or cfg.catalog.sqlite_db_path
        temp_db_path = os.path.join(temp_dir, f"tmp_worker_{job_index}.db")
        logger.info(f"Writing {len(catalog)} events to temp DB {temp_db_path}")
        conn = None
        try:
            conn = create_schema(temp_db_path)
            import_catalog_to_sqlite(conn, catalog, enable_quakeml=True, disable_tqdm=True)
            conn.commit()
            logger.info(f"Temp DB written: {temp_db_path}")
        except Exception as e:
            # Do not swallow: the job would otherwise report success, be
            # recorded in the checkpoint and never be re-run, while its events
            # are missing from the temp DB (hence from the final database).
            logger.error(f"Error writing catalog to temp SQLite: {e}")
            raise
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as close_error:
                    logger.error(f"Error closing temp SQLite connection: {close_error}")
