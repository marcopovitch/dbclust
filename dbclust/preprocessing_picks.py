#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import logging
import pandas as pd
from contextlib import contextmanager
import numpy as np

# uses hierarchical name for selective level control
logger = logging.getLogger("dbclust.preprocessing")


@contextmanager
def omp_single_thread():
    """Context manager to temporarily set OMP_NUM_THREADS=1."""
    old_val = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        yield
    finally:
        # Restore previous value
        if old_val is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = old_val


# This function is a wrapper to ensure that deduplication runs in a single thread.
# This is necessary to avoid issues with scikit-learn and libtiff when using multiple threads.
# At least on macOS
def safe_deduplicate_picks_by_time(*args, **kwargs):
    with omp_single_thread():
        return deduplicate_picks_by_time(*args, **kwargs)


def get_index(group: pd.DataFrame, debug=False) -> int:
    """
    Determines the index of the pick with the highest phase_score.
    If there are multiple picks with the highest score, it returns the index of the median phase_time,
    giving preference to manually evaluated picks.

    Args:
        group (GroupBy): A group of picks associated with a single station and phase (P|S).
        debug (bool, optional): If True, outputs debug information. Defaults to False.

    Returns:
        int: The index of the chosen pick.
    """
    max_value = group["phase_score"].max()
    max_value_indices = group[group["phase_score"] == max_value].index
    if len(max_value_indices) == 1:
        # only one absolute max
        max_index = max_value_indices[0]
        if debug:
            max_value = group.loc[max_index, "phase_score"]
            logger.debug(
                f"Preprocessing pick: nb picks {len(group)}, proba max {len(group)}: max_index={max_index} max_value={max_value}"
            )
        return max_index
    else:
        # multiple picks with the highest phase_score

        # check if there are manual picks
        if "phase_evaluation" in group.columns:
            manual_df = group[group["phase_evaluation"] == "manual"]
        else:
            manual_df = pd.DataFrame()

        # prioritize manual picks
        if len(manual_df) >= 1:
            # get the index of the phase_time median pick
            median_index = (
                manual_df["phase_time"].sort_values().index[len(manual_df) // 2]
            )
            if debug:
                median_value = manual_df.loc[median_index, "phase_time"]
                logger.debug(
                    f"Preprocessing pick: nb picks {len(group)}, median manual {len(manual_df)}: median_index={median_index} median_value={median_value}"
                )
            return median_index
        else:
            # no manual pick, get the index of the phase_time median pick
            median_index = group["phase_time"].sort_values().index[len(group) // 2]
            if debug:
                median_value = group.loc[median_index, "phase_time"]
                logger.debug(
                    f"cluster nb picks {len(group)}, median other {len(group)}: median_index={median_index} median_value={median_value}"
                )
            return median_index


def deduplicate_picks_by_time(
    df: pd.DataFrame, P_delta_time: float, S_delta_time: float
) -> pd.DataFrame:
    """
    Unloads picks that are too close in time to each other.
    Picks are grouped by station_id and phase family (P|S) as a 1-D DBSCAN
    (min_samples=1) would group them, without running DBSCAN.
    For each cluster, it keeps the pick with the highest phase_score.
    If there are multiple picks with the highest score, it returns the pick with the median phase_time,
    giving preference to manually evaluated picks.

    Args:
        df (pd.DataFrame): The DataFrame containing the picks.
        P_delta_time (float): The maximum time difference between P picks.
        S_delta_time (float): The maximum time difference between S picks.

    Returns:
        pd.DataFrame: The DataFrame containing the filtered picks.
    """

    # empty dataframe
    results = pd.DataFrame(
        columns=[
            "station_id",
            "channel",
            "phase_type",
            "phase_time",
            "phase_score",
            "phase_evaluation",
            "phase_method",
            "event_id",
            "agency",
        ]
    )

    # Vectorized equivalent of a 1-D DBSCAN (min_samples=1) per station and
    # phase family: sorted by (station, time), a new group starts when the
    # station changes or when the gap to the previous pick exceeds eps.
    # Chaining consecutive gaps <= eps gives exactly DBSCAN's connected
    # components. One pick is kept per group, chosen as get_index() does.
    parts = []
    for phase, eps in (("P", P_delta_time), ("S", S_delta_time)):
        phase_df = df[df["phase_type"].str.contains(phase)]
        if phase_df.empty:
            logger.debug(f"No {phase} picks found, skipping.")
            continue
        selected = _select_one_pick_per_time_group(phase_df, eps)
        logger.debug(f"{phase}: length before: {len(phase_df)}, after: {len(selected)}")
        parts.append(selected)

    if not parts:
        return results
    results = pd.concat(parts, ignore_index=True)
    results.sort_values(by=["phase_time", "station_id"], inplace=True)
    return results


def _select_one_pick_per_time_group(phase_df: pd.DataFrame, eps: float) -> pd.DataFrame:
    """Keep one pick per group of picks at most ``eps`` seconds apart (chained)
    on the same station.

    Choice within a group (same rule as get_index()): the pick with the
    highest phase_score if it is unique; otherwise the median-time pick of
    the group's manual picks if there are any, else of the whole group.
    Returned rows are ordered by (station_id, phase_time).
    """
    n = len(phase_df)
    # Integer nanoseconds: a gap equal to eps (common, LDG picks are rounded
    # to 0.1 s) is always "within eps", as in DBSCAN's definition. With float
    # seconds, the former sklearn DBSCAN decided such gaps by rounding noise
    # (its distance is computed as x^2 - 2xy + y^2), so either way at random.
    t0 = pd.to_datetime(phase_df["phase_time"].min(), utc=True)
    t = ((phase_df["phase_time"] - t0) // pd.Timedelta(1, "ns")).to_numpy(dtype=np.int64)
    eps_ns = int(round(eps * 1e9))
    sta_codes = pd.factorize(phase_df["station_id"], sort=True)[0]
    phase_codes = pd.factorize(phase_df["phase_type"], sort=True)[0]
    # Picks at the same time on one station (e.g. one pick reported by two
    # agencies or on two channels) are ordered as the former DBSCAN code
    # ordered them (phase_type descending, then input order reversed), so
    # the median pick of a tied group is the same one as before.
    order = np.lexsort((-np.arange(n), -phase_codes, t, sta_codes))
    t_s = t[order]
    sta_s = sta_codes[order]

    new_group = np.ones(n, dtype=bool)
    new_group[1:] = (sta_s[1:] != sta_s[:-1]) | (np.diff(t_s) > eps_ns)
    group = np.cumsum(new_group) - 1
    starts = np.flatnonzero(new_group)
    n_groups = len(starts)

    score = phase_df["phase_score"].to_numpy(dtype=float)[order]
    # max ignoring NaN, like Series.max(); an all-NaN group has no max pick
    gmax = np.full(n_groups, -np.inf)
    np.maximum.at(gmax, group, np.where(np.isnan(score), -np.inf, score))
    is_max = score == gmax[group]
    n_max = np.bincount(group, weights=is_max, minlength=n_groups).astype(int)

    if "phase_evaluation" in phase_df.columns:
        manual = (phase_df["phase_evaluation"].to_numpy() == "manual")[order]
    else:
        manual = np.zeros(n, dtype=bool)
    n_manual = np.bincount(group, weights=manual, minlength=n_groups).astype(int)

    # tie (or no max): median-time pick of the pool (manual picks if any)
    pool = np.where(n_manual[group] > 0, manual, True)
    n_pool = np.bincount(group, weights=pool, minlength=n_groups).astype(int)
    pool_cum = np.cumsum(pool)
    pool_before_group = np.concatenate(([0], pool_cum))[starts]
    rank_in_pool = pool_cum - 1 - pool_before_group[group]
    median_pick = pool & (rank_in_pool == n_pool[group] // 2)

    keep = np.where(n_max[group] == 1, is_max, median_pick)
    return phase_df.iloc[order[keep]]
