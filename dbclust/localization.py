#!/usr/bin/env python
# -*- coding: utf-8 -*-
import copy
import glob
import json
import logging
import os
import re
import resource
import shlex
import shutil
import sys
import tempfile
import traceback
import urllib.parse
import urllib.request
import warnings
from pprint import pprint
from collections import defaultdict
from itertools import combinations
from dataclasses import dataclass
from math import fabs
from math import isclose
from math import isinf
from math import isnan
from math import sqrt
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import dateparser
import geopandas as gpd
import numpy as np
import pandas as pd
from jinja2 import Template
from obspy import Catalog
from obspy import read_events
from obspy.core import UTCDateTime
from obspy.core.event import Arrival
from obspy.core.event import Comment
from obspy.core.event import CreationInfo
from obspy.core.event import Event
from obspy.core.event import Origin
from obspy.core.event import OriginQuality
from obspy.core.event import Pick
from obspy.core.event import ResourceIdentifier
from obspy.core.event import WaveformStreamID
from obspy.geodetics import gps2dist_azimuth
from obspy.geodetics import kilometer2degrees
from prettytable import PrettyTable
from shapely.geometry import Point

from dbclust.constants import KM_PER_DEGREE
from dbclust.config import Zone
from dbclust.config import Zones
from dbclust.gap import compute_azimuthal_gap
from dbclust.gap import compute_gap
from dbclust.gap import compute_secondary_azimuthal_gap
from dbclust.gap import get_arrival_with_distance_gap_greater_than
from dbclust.gap import get_closest_station_dist_km
from dbclust.gap import get_station_count_before_distance_gap
from dbclust.gt5 import compute_gallacher_gt5_score_obspy
from dbclust.localization_quality import classify_event, classify_event_michele_mod2
from dbclust.phase import Phase
from dbclust.plot import plot_arrival_time
from dbclust.quakeml import deduplicate_picks
from dbclust.relabel import get_best_polygon_for_point
from dbclust.relabel import relabel_phase_and_comment_arrival

# Disable warnings from obspy
# UserWarning: Setting attribute ... which is not a default attribute
warnings.filterwarnings("ignore", category=UserWarning, module="obspy")

# default logger (uses hierarchical name for selective level control)
logger = logging.getLogger("dbclust.localization")

# Missing NLLoc grid files already reported by this process: NLLoc prints the
# same warning for every event located near the station, so report each once.
_missing_grid_warned: set = set()


# Define the preferred phase order
phase_order = ["Pg", "Sg", "Pn", "Sn", "P", "S"]

# set time_weight tolerance
time_weight_tolerance = 0.01


def _preloc_vel_file(nll_obs_file: str, pass_count: int) -> Optional[str]:
    """Return the PyOcto preloc .vel path, or None if it must not be used.

    The preloc only guides the first pass (pass_count == 0). Nested passes
    receive their template/model explicitly (force_*) and must never re-read it.
    """
    if pass_count != 0:
        return None
    vel_file = os.path.splitext(nll_obs_file)[0] + ".vel"
    return vel_file if os.path.exists(vel_file) else None


def _fmt_or_dash(value, spec: str) -> str:
    """Format a possibly-None number; '-' when missing (external origins)."""
    return "-" if value is None else format(value, spec)


def _is_weighted(arrival) -> bool:
    """True when NLLoc actually used the arrival (non-null time_weight)."""
    return arrival.time_weight is not None and not isclose(
        arrival.time_weight, 0, abs_tol=time_weight_tolerance
    )


# NLLoc writes the observed time back to the .hyp with 0.1 ms resolution:
# an arrival and its original pick are the same pointing within 1 ms.
NLL_PICK_MATCH_TOLERANCE_S = 1e-3


def read_nll_hyp(nll_output_path: str, picks: Optional[List[Pick]]) -> Catalog:
    """Read a NonLinLoc .hyp file and attach each arrival to its original pick.

    obspy's read_nlloc_hyp(picks=...) attaches an arrival to the *first*
    original pick with the same station and phase, whatever its time. When
    the .obs holds two picks of one phase on one station (e.g. origins of
    two agencies merged with pick times beyond the merge tolerance), both
    arrivals then point to the same pick, with the second arrival's weight
    and residual, and the other pick drops out of the event. The repo's
    obspy patch (patch/obspy) adds a time condition, but it lives in
    site-packages and is lost on any reinstall.

    The file is therefore read without picks (obspy then builds one pick per
    arrival from the .hyp line and attaches nothing) and the attachment is
    done here with the patched rule, so that the result is the same as the
    patched obspy whatever obspy is installed:
      - same station code (NLLoc has no network) and same phase_hint,
      - |original time - .hyp time| < NLL_PICK_MATCH_TOLERANCE_S,
      - first matching original pick in list order,
      - no match: the pick built from the .hyp line is kept.
    """
    original_picks = picks or []
    cat = read_events(nll_output_path, format="NLLOC_HYP")
    n_unmatched = 0
    for event in cat:
        hyp_picks = {p.resource_id.id: p for p in event.picks}
        new_picks = []
        for origin in event.origins:
            for arrival in origin.arrivals:
                hyp_pick = hyp_picks[arrival.pick_id.id]
                station = hyp_pick.waveform_id.station_code
                phase = hyp_pick.phase_hint
                match = next(
                    (
                        p
                        for p in original_picks
                        if p.waveform_id.station_code == station
                        and p.phase_hint == phase
                        and abs(p.time - hyp_pick.time) < NLL_PICK_MATCH_TOLERANCE_S
                    ),
                    None,
                )
                if match is None:
                    if original_picks:
                        n_unmatched += 1
                    match = hyp_pick
                new_picks.append(match)
                arrival.pick_id = match.resource_id
        event.picks = new_picks
        # As read_nlloc_hyp does last, now over the attached picks too.
        event.scope_resource_ids()
    if n_unmatched:
        logger.warning(
            f"{nll_output_path}: {n_unmatched} arrival(s) without an original pick "
            f"(same station/phase within {NLL_PICK_MATCH_TOLERANCE_S} s); "
            f"keeping the pick built from the .hyp line"
        )
    return cat


def _arrival_label(arrival, picks_by_id: dict) -> str:
    """'STA.phase' label of an arrival, for logs."""
    pk = picks_by_id.get(arrival.pick_id)
    sta = pk.waveform_id.station_code if pk is not None and pk.waveform_id else "?"
    return f"{sta}.{arrival.phase}"

# Below this fraction of pass-1 arrivals still active (time_weight > 0), the
# pass-1 position is considered too under-determined to trust for a
# cross-family (P<->S) phase relabel decision. See cleanup_picks_and_relabel_picks.
pass1_relabel_min_active_fraction = 0.5


def safe_subprocess_run(args, *, env=None, text=True):
    """
    Simplified replacement for subprocess.run(..., stdout=PIPE, stderr=STDOUT, text=True)
    using posix_spawnp (safe for macOS).

    No cwd parameter: os.posix_spawn's file_actions has no thread-safe way to
    set a child's working directory before Python 3.13 (POSIX_SPAWN_SETCWD),
    and os.chdir() mutates the whole process, which is unsafe under the
    ThreadPoolExecutor-based parallelism this function runs under.
    """
    if os.name != "posix":
        raise OSError(
            "safe_subprocess_run requires a POSIX platform. "
            "On Windows, run DBClust inside Docker."
        )

    if isinstance(args, str):
        args = shlex.split(args)

    # Merge on top of the current environment: callers pass a handful of
    # overrides (e.g. OMP_NUM_THREADS) and expect PATH/LD_LIBRARY_PATH/etc.
    # to still reach the child process.
    # NLLoc's recursive octree search can SIGSEGV (stack overflow) on deep
    # searches; give the child a 32 MB stack before spawning.
    _stack_soft, _stack_hard = resource.getrlimit(resource.RLIMIT_STACK)
    # RLIM_INFINITY is -1 on Linux: min() with it would yield -1 and the
    # stack would never be raised (typical HPC setup: soft 8 MB, hard
    # unlimited).
    _target = (
        32 * 1024 * 1024
        if _stack_hard == resource.RLIM_INFINITY
        else min(32 * 1024 * 1024, _stack_hard)
    )
    if _stack_soft < _target:
        try:
            resource.setrlimit(resource.RLIMIT_STACK, (_target, _stack_hard))
        except (ValueError, OSError):
            pass
    env = {**os.environ, **env} if env else os.environ.copy()

    # Temporary file to capture stdout/stderr
    fd, tmpfile = tempfile.mkstemp()
    os.close(fd)
    fd_out = os.open(tmpfile, os.O_WRONLY | os.O_TRUNC)

    file_actions = [
        (os.POSIX_SPAWN_DUP2, fd_out, 1),  # stdout
        (os.POSIX_SPAWN_DUP2, fd_out, 2),  # stderr
    ]

    try:
        try:
            pid = os.posix_spawnp(
                args[0],
                args,
                env,
                file_actions=file_actions,
            )
        finally:
            os.close(fd_out)

        # Wait for process to finish (retry if interrupted by a signal)
        while True:
            try:
                _, status = os.waitpid(pid, 0)
                break
            except InterruptedError:
                continue
        returncode = os.waitstatus_to_exitcode(status)

        # Read output
        with open(tmpfile, "r", errors="replace") as f:
            output = f.read()
    finally:
        os.unlink(tmpfile)

    # Result object similar to subprocess
    class Result:
        pass

    result = Result()
    result.returncode = returncode
    result.stdout = output if text else output.encode()

    return result


def read_nll_max_likelihood(hyp_file: str) -> Optional[Tuple[float, float, float]]:
    """Maximum-likelihood hypocenter reported by NonLinLoc in a .hyp file.

    With LOCHYPOUT SAVE_NLLOC_EXPECTATION the saved hypocenter is the
    expectation, and NonLinLoc writes the maximum likelihood it replaced on a
    dedicated line:

        MAXIMUM_LIKELIHOOD  MaxLikeLat <lat> Long <lon> Depth <km> OT <s>

    Returns:
        (latitude, longitude, depth in km), or None when the line is absent
        (SAVE_NLLOC_ALL: the saved hypocenter already is the maximum likelihood).
    """
    try:
        with open(hyp_file, encoding="utf-8", errors="replace") as hyp:
            for line in hyp:
                if not line.startswith("MAXIMUM_LIKELIHOOD"):
                    continue
                fields = line.split()
                values = dict(zip(fields[1::2], fields[2::2]))
                return (
                    float(values["MaxLikeLat"]),
                    float(values["Long"]),
                    float(values["Depth"]),
                )
    except (OSError, KeyError, ValueError) as e:
        logger.warning(f"Can't read maximum likelihood hypocenter from {hyp_file}: {e}")
    return None


# NLLoc grid-boundary codes (GridLib.c, isOnGridBoundary) -> readable names.
BOUNDARY_NAMES = {
    10: "west",
    11: "east",
    20: "south",
    21: "north",
    30: "depth_top",
    31: "depth_bottom",
}


@dataclass
class NllStatus:
    """Status reported by NLLoc on a ``ABORTED|IGNORED|REJECTED`` stdout line.

    REJECTED does not mean the computation failed: it means the PDF maximum
    touches wall ``boundary`` of the search volume (10/11 = x west/east,
    20/21 = y south/north, 30 = z top, 31 = z bottom).
    """

    stat: str  # REJECTED | ABORTED | IGNORED
    boundary: Optional[int]
    message: str

    @property
    def wall(self) -> Optional[str]:
        """Readable wall name (see BOUNDARY_NAMES), None if no wall."""
        return BOUNDARY_NAMES.get(self.boundary)


# NLLoc echoes the hyp header on stdout (GridLib.c, WriteLocation):
#   NLLOC "<fileroot>" "<locStat>" "<locStatComm>"
_NLL_STATUS_RE = re.compile(
    r'NLLOC\s+"[^"]*"\s+"(ABORTED|IGNORED|REJECTED)"\s+"([^"]*)"'
)


def parse_nll_status(line: str) -> Optional[NllStatus]:
    """Parse one NLLoc stdout line; None if it carries no failure status."""
    m = _NLL_STATUS_RE.search(line)
    if m:
        stat, message = m.group(1), m.group(2)
    else:
        # Loose fallback (historical behaviour): any other line mentioning a
        # failure status, e.g. "... : EVENT IGNORED".
        for stat in ("ABORTED", "IGNORED", "REJECTED"):
            if stat in line:
                break
        else:
            return None
        message = " ".join(line.split()[3:]).replace('"', "")
    message = message.replace("WARNING: ", "").strip()
    b = re.search(r"boundary\s+(\d+)", message)
    return NllStatus(stat, int(b.group(1)) if b else None, message)


class LocalizationError(Exception):
    """Raised when NonLinLoc localization fails."""

    def __init__(self, txt: str):
        super().__init__(f"Localization failed: {txt}")
        self.txt = txt


# Fixed-depth constraint (see apply_fixed_depth_to_conf): the NLLoc depth grid is
# reduced to 2 nodes spaced by the search thickness, i.e. NLLoc searches z in
# [D, D + thickness] km and the origin depth is then overwritten with D. numz=1
# would give dz=0 and degenerate the octree. A very thin interval (0.02 km)
# degrades the epicenter (alpes blast: RMS 0.29 -> 0.99, 11 km shift); the
# historical surface templates used 0.2 km.
FIXED_DEPTH_SEARCH_THICKNESS_KM = 1.0  # default search thickness (km): thicker = fewer boundary-31 rejections, epicenter closer to the free solution
FIXED_DEPTH_GRID_NUMZ = 2


def apply_fixed_depth_to_conf(
    conf_text: str,
    depth_km: float,
    xy_refine: int = 2,
    search_thickness_km: float = FIXED_DEPTH_SEARCH_THICKNESS_KM,
) -> str:
    """Constrain a rendered NLLoc control file to a fixed depth.

    Works on any template, so no dedicated "fixed depth" template is needed:

    - ``LOCGRID nx ny nz x0 y0 z0 dx dy dz ...``: nz -> 2, z0 -> ``depth_km``,
      dz -> ``search_thickness_km`` (thickness of the searched depth interval).
    - ``LOCSEARCH OCT nx ny nz ...``: nz -> 2 (matches the 2-node depth grid)
      and nx, ny multiplied by ``xy_refine`` (the 16 16 5 -> 32 32 2 change of
      the historical surface templates). Other LOCSEARCH types are left alone.

    Raises:
        LocalizationError: no (or malformed) LOCGRID line.
    """
    n_grid = 0
    out = []
    for line in conf_text.splitlines(keepends=True):
        stripped = line.strip()
        tokens = stripped.split()
        if not tokens or stripped.startswith("#"):
            out.append(line)
            continue
        eol = line[len(line.rstrip("\r\n")):]
        if tokens[0] == "LOCGRID":
            if len(tokens) < 10:
                raise LocalizationError(f"malformed LOCGRID line: {stripped!r}")
            tokens[3] = str(FIXED_DEPTH_GRID_NUMZ)
            tokens[6] = f"{depth_km:.4f}"
            tokens[9] = f"{search_thickness_km:.4f}"
            out.append(" ".join(tokens) + eol)
            n_grid += 1
        elif tokens[0] == "LOCSEARCH":
            if len(tokens) >= 5 and tokens[1].upper() == "OCT":
                try:
                    nx, ny = int(tokens[2]), int(tokens[3])
                except ValueError:
                    raise LocalizationError(
                        f"malformed LOCSEARCH line: {stripped!r}"
                    )
                tokens[2] = str(nx * xy_refine)
                tokens[3] = str(ny * xy_refine)
                tokens[4] = str(FIXED_DEPTH_GRID_NUMZ)
                out.append(" ".join(tokens) + eol)
            else:
                logger.warning(
                    f"fixed depth: LOCSEARCH is not of type OCT, left unchanged: {stripped!r}"
                )
                out.append(line)
        else:
            out.append(line)
    if n_grid != 1:
        raise LocalizationError(
            f"fixed depth: expected exactly one LOCGRID line in template, found {n_grid}"
        )
    return "".join(out)


def sort_by_phase(arrival: Arrival) -> int:
    """
    Sorts an Arrival object by its phase.
    Parameters:
        arrival (Arrival)
    Returns:
        int: index of the phase in the predefined phase_order list. If not found returns the length of phase_order.
    """
    phase = arrival.phase  # Assuming the phase is stored in arrival.phase
    return phase_order.index(phase) if phase in phase_order else len(phase_order)


def sort_by_cluster_file(filename: str) -> float:
    match = re.search(r"cluster-(\d+)\.obs", filename)
    if match:
        # return the number to be used by sorted()
        return int(match.group(1))
    else:
        return float("inf")


def _station_phase_sets(event: Event, arrivals) -> dict:
    """Tally station -> {'P','S'} phases actually used (time_weight != 0) among arrivals.

    Shared by get_origin_station_score() and _compute_ps_ratio() so both
    metrics are derived from the same set of "used" arrivals.
    """
    station_phases = defaultdict(set)
    for arrival in arrivals:
        if arrival.time_weight is None or arrival.time_weight == 0:
            continue
        pick = next(
            (p for p in event.picks if p.resource_id == arrival.pick_id), None
        )
        if pick is None or pick.waveform_id is None:
            continue
        station_code = f"{pick.waveform_id.network_code}.{pick.waveform_id.station_code}"
        phase = arrival.phase.lower() if arrival.phase else ""
        if phase.startswith("p"):
            station_phases[station_code].add("P")
        elif phase.startswith("s"):
            station_phases[station_code].add("S")
    return station_phases


RESERVE_CONSOLIDATED_KEY = "reserve_consolidated"


def _reserve_pick_comment(pick: Pick) -> Optional[dict]:
    """Return the reserve_consolidated JSON comment of a pick, or None.

    Reserve-consolidated picks carry their traceability as a Pick comment
    (not an Arrival comment): arrivals are rebuilt from scratch by every NLL
    pass, while picks are carried through — and cloned via deepcopy by
    _remap_arrivals_to_picks, which preserves comments.
    """
    for c in pick.comments:
        try:
            info = json.loads(c.text)
        except (ValueError, TypeError):
            continue
        if isinstance(info, dict) and info.get(RESERVE_CONSOLIDATED_KEY):
            return info
    return None


def _station_phase_sets_with_reserve(
    event: Event, arrivals, default_weight: float = 0.5
) -> Tuple[dict, dict]:
    """Like _station_phase_sets, plus the stations whose S pick was
    consolidated from the reserve pool, with that S pick's ps_count_weight.

    The weight is read from the pick's reserve_consolidated comment: the
    configured reserve weight for a low-probability reserve S, 1.0 for an
    orphan S (an active pick, see ReservePickConfig.include_orphan_picks);
    ``default_weight`` when the comment carries none.

    Returns (station_phases, {station_code: ps_count_weight}).
    """
    station_phases = defaultdict(set)
    reserve_s_stations = {}
    for arrival in arrivals:
        if arrival.time_weight is None or arrival.time_weight == 0:
            continue
        pick = next(
            (p for p in event.picks if p.resource_id == arrival.pick_id), None
        )
        if pick is None or pick.waveform_id is None:
            continue
        station_code = f"{pick.waveform_id.network_code}.{pick.waveform_id.station_code}"
        phase = arrival.phase.lower() if arrival.phase else ""
        if phase.startswith("p"):
            station_phases[station_code].add("P")
        elif phase.startswith("s"):
            station_phases[station_code].add("S")
            info = _reserve_pick_comment(pick)
            if info is not None:
                reserve_s_stations[station_code] = float(
                    info.get("ps_count_weight", default_weight)
                )
    return station_phases, reserve_s_stations


class NllLoc(object):
    def __init__(
        self,
        nll_bin,
        scat2latlon_bin,
        nll_times_path,
        nll_template=None,
        nll_obs_file=None,
        nll_min_phase=4,
        nll_verbose=False,
        nll_default_template=None,  # default template to use if no preloc found
        loc_method="EDT_OT_WT_ML",
        tmpdir="/tmp",
        min_station_score=5.5,
        double_pass=False,
        force_uncertainty=False,
        P_uncertainty=0.1,
        S_uncertainty=0.2,
        gap_dist_max_km=100,
        closest_station_dist_km=None,
        dist_km_cutoff=None,
        use_deactivated_arrivals=False,
        keep_manual_picks=False,
        P_time_residual_threshold=None,
        S_time_residual_threshold=None,
        quakeml_settings=None,
        keep_scat=False,
        scat_file=None,
        scat_decim: int = 10,  # scat2latlon decimation factor (1 = every scatter sample)
        hypout: str = "SAVE_NLLOC_ALL",  # NLLoc LOCHYPOUT: which hypocenter to save as origin
        zones: Zones = None,  # zones (polygons) delimitation to keep picks
        force_zone_name: str = None,  # force zone to use
        min_score_threshold_pick_zone=0.5,  # minimum score to relabel pick in zone
        use_pick_zone: bool = True,  # use pick zones
        enable_cleanup_pick_zone: bool = True,  # clean up pick outside of zone
        enable_relabel_pick_zone: bool = False,  # relabel pick within zone
        keep_not_existing_event: bool = False,  # keep "not existing" event, or not
        min_station_with_P_and_S: int = 0,  # minimum number of stations with both P and S among arrivals used by NLL (0 = disabled)
        min_station_with_P_and_S_stability_override: float = 0.0,  # bypass P+S check if cluster_stability exceeds this (0 = disabled)
        min_station_with_P_and_S_score_override: float = 0.0,  # bypass P+S check if station_score exceeds this (0 = disabled)
        p_only_max_rms: Optional[float] = 1.0,  # accept events with no P+S station if NLL RMS < this (s) (None = always reject)
        ps0_mixed_min_stability: float = 0.10,  # rescue mixed ps=0 events (no catalog event_id) with score >= min_station_with_P_and_S_score_override and cluster_stability >= this (0 = disabled; default = bench-validated 0.10, see ClusterConfig.ps0_mixed_min_stability)
        small_event_max_station_count: int = 4,  # events with at most this many used stations are "small"
        small_event_max_rms: Optional[float] = None,  # reject small events whose NLL RMS exceeds this (s) (None = disabled)
        min_ps_ratio: Optional[float] = None,  # Minimum S/P pick ratio (None = disabled)
        min_ps_ratio_wilson_z: Optional[float] = None,  # Wilson z for adaptive threshold (None = fixed)
        min_dist_relabel_deg: float = 0.0,  # minimum distance (degrees) to epicenter to allow relabeling
        min_time_weight: Optional[float] = None,  # remove all picks (incl. manual) with NLLoc time_weight below this threshold
        enable_residual_threshold_with_pick_zone: bool = False,  # apply P/S residual thresholds even when using pick zones
        pass2_degradation_factor: Optional[float] = None,  # warn if RMS_pass2 > RMS_pass1 * factor (None = disabled)
        pass2_fallback: bool = False,  # if True AND degradation detected, revert to pass 1 as preferred origin
        enable_time_weight_outlier_filter: bool = False,  # enable MAD-based outlier detection for abnormally low time_weight
        time_weight_outlier_mad_factor: float = 3.0,  # MAD multiplier for outlier threshold (higher = less aggressive)
        time_weight_outlier_min_picks: int = 5,  # minimum picks needed to compute MAD statistics
        time_weight_outlier_absolute_threshold: Optional[float] = None,  # absolute threshold for time_weight (regardless of MAD)
        enable_residual_outlier_filter: bool = False,  # enable MAD-based outlier detection on pass-2 time residuals (two-source clusters hidden by a mixed fit)
        residual_outlier_mad_factor: float = 3.0,  # MAD multiplier for the residual outlier threshold (higher = less aggressive)
        residual_outlier_min_picks: int = 5,  # minimum weighted picks needed to compute residual MAD statistics
        residual_outlier_abs_floor_s: float = 2.0,  # absolute floor (s) of the residual threshold
        cleanup_tmp_on_error: bool = True,  # remove per-cluster NLL tmp dir on early-return/error paths
        # --- Reserve S-pick consolidation (opt-in, see ReservePickConfig) ---
        reserve_enabled: bool = False,  # complete stations with active P and no S using the reserve pool
        reserve_tt_tolerance_s: float = 1.0,  # tolerance (s) around the predicted absolute S travel time
        reserve_ps_diff_tolerance_s: float = 0.5,  # tolerance (s) around the predicted S-P difference
        reserve_ps_count_weight: float = 0.5,  # weight of a reserve-completed P+S station in ps_with_both
        reserve_vp: float = 6.0,  # homogeneous P velocity (km/s) for S-time prediction
        reserve_vs: float = 3.5,  # homogeneous S velocity (km/s) for S-time prediction
        reserve_complete_p: bool = False,  # also complete P picks from orphan picks in the pool
        reserve_p_tt_tolerance_s: float = 0.5,  # tolerance (s) around the predicted absolute P travel time
        reserve_tt_bias_correction: str = "none",  # none | median | linear (see _travel_time_bias)
        reserve_tt_bias_min_picks: int = 3,  # active picks needed for the median correction
        reserve_tt_bias_linear_min_picks: int = 5,  # active picks needed for the linear correction
        reserve_tt_bias_linear_min_span_km: float = 20.0,  # distance span needed for the linear correction
        reserve_tt_bias_max_abs_s: float = 1.5,  # no correction when |median bias| exceeds it
        fixed_depth_km: Optional[float] = None,  # force hypocenter depth (km); None = free depth
        fixed_depth_xy_refine: int = 2,  # LOCSEARCH OCT nx,ny multiplier when depth is fixed
        fixed_depth_search_thickness_km: float = FIXED_DEPTH_SEARCH_THICKNESS_KM,  # thickness of the searched depth interval
    ):
        # define locator
        self.nll_bin = nll_bin
        self.scat2latlon_bin = scat2latlon_bin
        self.nll_time_path = nll_times_path
        self.nll_template = nll_template
        self.nll_obs_file = nll_obs_file  # obs file to localize
        self.nll_min_phase = nll_min_phase
        self.nll_verbose = nll_verbose
        self.nll_default_template = nll_default_template
        self.loc_method = loc_method
        self.tmpdir = tmpdir
        self.min_station_score = min_station_score
        self.min_station_with_P_and_S = min_station_with_P_and_S
        self.min_station_with_P_and_S_stability_override = min_station_with_P_and_S_stability_override
        self.min_station_with_P_and_S_score_override = min_station_with_P_and_S_score_override
        self.p_only_max_rms = p_only_max_rms
        self.ps0_mixed_min_stability = ps0_mixed_min_stability
        self.small_event_max_station_count = small_event_max_station_count
        self.small_event_max_rms = small_event_max_rms
        self.double_pass = double_pass
        self.force_uncertainty = force_uncertainty
        self.P_uncertainty = P_uncertainty
        self.S_uncertainty = S_uncertainty
        self.gap_dist_max_km = gap_dist_max_km
        self.closest_station_dist_km = closest_station_dist_km
        self.min_ps_ratio = min_ps_ratio
        self.min_ps_ratio_wilson_z = min_ps_ratio_wilson_z
        self.dist_km_cutoff = dist_km_cutoff
        self.use_deactivated_arrivals = use_deactivated_arrivals
        self.keep_manual_picks = keep_manual_picks
        self.P_time_residual_threshold = P_time_residual_threshold
        self.S_time_residual_threshold = S_time_residual_threshold
        self.quakeml_settings = quakeml_settings
        self.keep_scat = keep_scat
        self.scat_file = scat_file
        self.scat_decim = max(1, int(scat_decim))
        self.hypout = hypout
        self.scat_files = []
        self._origin_tmp_dirs = {}  # origin resource id -> NLLoc output dir
        self._pass0_failed = False  # pass 0 preloc failed for the current event
        self._pass0_wall = None  # wall name flagged by the failed pass 0 (or None)
        self._last_nll_wall = None  # wall of the last NLLoc failure (nested calls)
        self.zones = zones
        self.force_zone_name = force_zone_name
        self.min_score_threshold_pick_zone = min_score_threshold_pick_zone
        self.use_pick_zone = use_pick_zone
        self.enable_cleanup_pick_zone = enable_cleanup_pick_zone
        self.enable_relabel_pick_zone = enable_relabel_pick_zone
        self.keep_not_existing_event = keep_not_existing_event
        self.cleanup_tmp_on_error = cleanup_tmp_on_error
        self.min_dist_relabel_deg = min_dist_relabel_deg
        self.min_time_weight = min_time_weight
        self.enable_residual_threshold_with_pick_zone = enable_residual_threshold_with_pick_zone
        self.pass2_degradation_factor = pass2_degradation_factor
        self.pass2_fallback = pass2_fallback
        self.fixed_depth_km = fixed_depth_km
        self.fixed_depth_xy_refine = fixed_depth_xy_refine
        self.fixed_depth_search_thickness_km = fixed_depth_search_thickness_km
        self.enable_time_weight_outlier_filter = enable_time_weight_outlier_filter
        self.time_weight_outlier_mad_factor = time_weight_outlier_mad_factor
        self.time_weight_outlier_min_picks = time_weight_outlier_min_picks
        self.time_weight_outlier_absolute_threshold = time_weight_outlier_absolute_threshold
        self.enable_residual_outlier_filter = enable_residual_outlier_filter
        self.residual_outlier_mad_factor = residual_outlier_mad_factor
        self.residual_outlier_min_picks = residual_outlier_min_picks
        self.residual_outlier_abs_floor_s = residual_outlier_abs_floor_s
        self.reserve_enabled = reserve_enabled
        self.reserve_tt_tolerance_s = reserve_tt_tolerance_s
        self.reserve_ps_diff_tolerance_s = reserve_ps_diff_tolerance_s
        self.reserve_ps_count_weight = reserve_ps_count_weight
        self.reserve_vp = reserve_vp
        self.reserve_vs = reserve_vs
        self.reserve_complete_p = reserve_complete_p
        self.reserve_p_tt_tolerance_s = reserve_p_tt_tolerance_s
        self.reserve_tt_bias_correction = reserve_tt_bias_correction
        self.reserve_tt_bias_min_picks = reserve_tt_bias_min_picks
        self.reserve_tt_bias_linear_min_picks = reserve_tt_bias_linear_min_picks
        self.reserve_tt_bias_linear_min_span_km = reserve_tt_bias_linear_min_span_km
        self.reserve_tt_bias_max_abs_s = reserve_tt_bias_max_abs_s
        # id() of the pool entries that are ORPHAN picks of the current window
        # (active picks PyOcto put in no event, see
        # ReservePickConfig.include_orphan_picks), set by the pipeline around
        # each localization round. They passed the main import threshold, so
        # a P+S station they complete counts fully (weight 1.0); the other
        # pool entries are low-probability reserve S picks.
        self.reserve_orphan_ids: set = set()
        # Reserve picks consolidated into ACCEPTED events: {"NET.STA": [timestamps]}.
        # Consecutive windows overlap, so the pipeline re-imports some reserve
        # picks; it filters them against this record (core.merge_reserve_pool)
        # so a pick is never consolidated into two events.
        self.reserve_consumed: dict = defaultdict(list)

        logger.info(
            f"NllLoc initialized: MAD filter={'enabled' if enable_time_weight_outlier_filter else 'disabled'}, "
            f"factor={time_weight_outlier_mad_factor}, min_picks={time_weight_outlier_min_picks}, "
            f"absolute_threshold={time_weight_outlier_absolute_threshold}, "
            f"residual filter={'enabled' if enable_residual_outlier_filter else 'disabled'} "
            f"(factor={residual_outlier_mad_factor}, min_picks={residual_outlier_min_picks}, "
            f"floor={residual_outlier_abs_floor_s}s)"
            + (
                f", reserve_pick={'enabled' if reserve_enabled else 'disabled'} "
                f"(tt_tol={reserve_tt_tolerance_s}s, ps_diff_tol={reserve_ps_diff_tolerance_s}s, "
                f"ps_weight={reserve_ps_count_weight}, vp={reserve_vp}, vs={reserve_vs}, "
                f"complete_p={reserve_complete_p}, p_tt_tol={reserve_p_tt_tolerance_s}s, "
                f"tt_bias={reserve_tt_bias_correction})"
                if reserve_enabled
                else ""
            )
        )

        # localization only if is nll_obs_file provided at init level
        if self.nll_obs_file:
            try:
                self.catalog = self.nll_localisation(
                    nll_obs_file, double_pass=self.double_pass
                )
            except LocalizationError as e:
                logger.error(f"{e} - Check your input data or parameters.")
                self.catalog = Catalog()
            except Exception as e:
                logger.error(f"Unexpected error during localization: {e}")
                self.catalog = Catalog()
        else:
            self.catalog = Catalog()
        self.nb_events = len(self.catalog)

    def get_origin_station_score(self, event: Event, origin: Origin) -> float:
        """Station score: P+S native = 2.0, P-only = 1.0, S-only = 0.5.

        A P+S pair completed by a reserve S pick counts
        1.0 + reserve_ps_count_weight (P full + S weighted), so this gate
        stays coherent with the weighted min_station_with_P_and_S gate
        instead of crediting a reserve station a full 2.0.
        """
        arrivals = origin.arrivals
        if not arrivals:
            return 0.0

        station_phases, reserve_s_stations = _station_phase_sets_with_reserve(
            event, arrivals, self.reserve_ps_count_weight
        )

        score = 0.0
        for station_code, phases in station_phases.items():
            if "P" in phases and "S" in phases:
                if station_code in reserve_s_stations:
                    score += 1.0 + reserve_s_stations[station_code]
                else:
                    score += 2.0
            elif "P" in phases:
                score += 1.0
            elif "S" in phases:
                score += 0.5

        return score

    @staticmethod
    def _hypocentral_distance_km(origin: Origin, coord: dict) -> Optional[float]:
        """Hypocentral distance (km) from an origin to a station coord dict
        ({"latitude", "longitude", "elevation"} — see Phase.coord)."""
        if (
            coord is None
            or coord.get("latitude") is None
            or coord.get("longitude") is None
        ):
            return None
        try:
            epicentral_m, _, _ = gps2dist_azimuth(
                origin.latitude,
                origin.longitude,
                coord["latitude"],
                coord["longitude"],
            )
        except Exception as e:
            logger.warning(
                f"Can't compute distance origin->station ({coord}): {e}"
            )
            return None
        depth_km = (origin.depth or 0.0) / 1000.0
        return sqrt((epicentral_m / 1000.0) ** 2 + depth_km**2)

    # Plausible apparent velocity range (km/s) for the linear bias fit: a fit
    # implying a velocity outside it is rejected (fallback to the median).
    _TT_BIAS_VELOCITY_RANGE = {"P": (4.5, 7.5), "S": (2.5, 4.5)}

    def _travel_time_bias(self, event: Event, origin: Origin, phase: str):
        """Systematic offset of the homogeneous-model prediction for one event.

        Consolidation predicts ``origin.time + d / v`` with a homogeneous
        velocity, while the pass-1 origin was fit by NLL with its own 1D
        model (and its depth may be off): every prediction of the event is
        shifted by roughly the same, distance-dependent amount. Measure it on
        the event's own ACTIVE arrivals of the same phase family:
        r_i = t_obs_i - (origin.time + d_i / v), d_i the hypocentral distance
        (NLL arrival.distance + origin depth).

        Modes (self.reserve_tt_bias_correction):
        - "none": no correction.
        Whatever the mode, no correction when |median| exceeds
        reserve_tt_bias_max_abs_s (the line, too, must stay within it).
        - "median": r(d) = median(r_i), needs reserve_tt_bias_min_picks picks.
        - "linear": r(d) = a + b*d (Theil-Sen, robust to a bad pick), needs
          reserve_tt_bias_linear_min_picks picks spanning
          reserve_tt_bias_linear_min_span_km, and an implied velocity
          1 / (1/v + b) in _TT_BIAS_VELOCITY_RANGE; applied only within the
          fitted distance range (no extrapolation), the median outside.
          Falls back to "median" when these conditions fail.

        Returns:
            (correction, description): ``correction(d_km) -> seconds`` to add
            to the homogeneous prediction, or (None, reason) when no
            correction applies.
        """
        mode = self.reserve_tt_bias_correction
        if mode not in ("median", "linear"):
            return None, "off"
        v = self.reserve_vp if phase == "P" else self.reserve_vs
        depth_km = (origin.depth or 0.0) / 1000.0
        picks_by_id = {p.resource_id: p for p in event.picks}
        pts = []
        for arrival in origin.arrivals:
            if not arrival.time_weight or not arrival.phase or arrival.distance is None:
                continue
            if not arrival.phase.upper().startswith(phase):
                continue
            pick = picks_by_id.get(arrival.pick_id)
            if pick is None:
                continue
            d = sqrt((arrival.distance * KM_PER_DEGREE) ** 2 + depth_km**2)
            pts.append((d, float(pick.time) - float(origin.time + d / v)))
        if len(pts) < self.reserve_tt_bias_min_picks:
            return None, f"{len(pts)} active {phase} pick(s) < {self.reserve_tt_bias_min_picks}"

        dists = np.array([d for d, _ in pts])
        resid = np.array([r for _, r in pts])
        med = float(np.median(resid))

        def _median(_d):
            return med

        desc = f"median {med:+.2f}s (n={len(pts)})"
        cap = self.reserve_tt_bias_max_abs_s
        if abs(med) > cap:
            # Such an offset is not a velocity-model mismatch but a bad pass-1
            # origin (or a homogeneous model unfit for the event, e.g. Pn at
            # regional distance): shifting the windows by it lets unrelated
            # picks in. Measured on 2014-07-09: up to 117 s, and -2.4 s on a
            # PHASENET-only D event it would have added.
            return None, desc + f" exceeds {cap:.2f}s: no correction"
        if mode == "median":
            return _median, desc

        d_min, d_max = float(dists.min()), float(dists.max())
        if (
            len(pts) < self.reserve_tt_bias_linear_min_picks
            or d_max - d_min < self.reserve_tt_bias_linear_min_span_km
        ):
            return _median, desc + f" [linear fallback: n={len(pts)}, span={d_max - d_min:.0f}km]"
        from scipy.stats import theilslopes

        b = float(theilslopes(resid, dists)[0])
        # Intercept as the median of the detrended residuals: scipy's
        # median(r) - b*median(d) shifts by one rank step when a single pick
        # is aberrant, this one does not.
        a = float(np.median(resid - b * dists))
        slowness = 1.0 / v + b
        lo, hi = self._TT_BIAS_VELOCITY_RANGE[phase]
        if slowness <= 0 or not lo <= 1.0 / slowness <= hi:
            return _median, desc + " [linear fallback: implied velocity out of range]"
        if max(abs(a + b * d_min), abs(a + b * d_max)) > cap:
            return _median, desc + f" [linear fallback: line exceeds {cap:.2f}s]"

        def _linear(d):
            if d_min <= d <= d_max:
                return float(a + b * d)
            return med

        return _linear, (
            f"linear {a:+.2f}s {b * 100:+.2f}s/100km over {d_min:.0f}-{d_max:.0f}km "
            f"(n={len(pts)}, implied v={1.0 / slowness:.2f}km/s; median {med:+.2f}s outside)"
        )

    def _consolidate_reserve_s_picks(
        self,
        event: Event,
        origin: Origin,
        reserve_picks: List[Phase],
    ) -> Event:
        """Consolidate pool picks into an event between pass 1 and pass 2.

        The pool holds low-probability reserve S picks and, when
        ReservePickConfig.include_orphan_picks is on, the window's ORPHAN
        picks: active P/S picks PyOcto put in no event (ids in
        self.reserve_orphan_ids). Predictions come from the pass-1 NLL
        origin (hypocentral distance, homogeneous Vp/Vs).

        1. P completion (only if self.reserve_complete_p): for a station with
           NO P pick at all in the event (active or deactivated), an orphan P
           matching origin.time + d/vp within reserve_p_tt_tolerance_s. The
           station must not be farther (epicentral) than the farthest active
           arrival, so the network is never extended outward. When the
           station has an active S, the S-P difference must also match.
        2. S completion: for each station holding an active P — or a P just
           added in step 1 — and NO S pick at all, an S (reserve or orphan)
           matching origin.time + d/vs within reserve_tt_tolerance_s and
           consistent with the observed S-P difference.

        Both steps apply the uniqueness rule (exactly one candidate in the
        window: 0 or >= 2 -> skip, no "best" selection). Accepted picks are
        appended to event.picks with a reserve_consolidated JSON comment
        (Pick comment, not Arrival: see _reserve_pick_comment) carrying the
        source ("reserve" or "orphan") and the ps_count_weight of an S
        (configured weight for a reserve S, 1.0 for an orphan S), and are
        removed from reserve_picks so a neighboring event of the same window
        cannot reuse them.

        Args:
            event: the pass-1 event being prepared for pass 2 (after the
                inter-pass cleanup).
            origin: the preferred origin of that event — the pass-1 NLL
                location (not the PyOcto preloc) whose arrivals carry the
                inter-pass cleanup (e.g. gap_dist_max_km sets time_weight=0).
            reserve_picks: pool for the current window (Phase objects);
                mutated in place (accepted candidates consumed).

        Returns:
            Event: the same event (picks appended in place).
        """
        if not self.reserve_enabled or not reserve_picks:
            return event

        # Active phases per station (arrivals with time_weight != 0)
        station_phases = _station_phase_sets(event, origin.arrivals)

        # Active P / S pick per station: the S-P anchor must be a pick
        # actually used by the location, not a deactivated one kept in
        # event.picks (use_deactivated_arrivals=True).
        picks_by_id = {p.resource_id: p for p in event.picks}
        active_p_pick, active_s_pick = {}, {}
        max_epi_km = None
        for arrival in origin.arrivals:
            if not arrival.time_weight or not arrival.phase:
                continue
            if arrival.distance is not None:
                epi_km = arrival.distance * KM_PER_DEGREE
                max_epi_km = epi_km if max_epi_km is None else max(max_epi_km, epi_km)
            p = picks_by_id.get(arrival.pick_id)
            if p is None or p.waveform_id is None:
                continue
            station_code = f"{p.waveform_id.network_code}.{p.waveform_id.station_code}"
            if arrival.phase.upper().startswith("P"):
                active_p_pick.setdefault(station_code, p)
            elif arrival.phase.upper().startswith("S"):
                active_s_pick.setdefault(station_code, p)

        # Stations holding ANY P / S pick in the event, active or not: never
        # complete those phases there (with use_deactivated_arrivals=True a
        # deactivated pick stays in event.picks and pass 2 re-evaluates it —
        # adding another on top would duplicate the phase at the station).
        stations_with_p_pick, stations_with_s_pick = set(), set()
        for p in event.picks:
            if p.waveform_id is None or not p.phase_hint:
                continue
            code = f"{p.waveform_id.network_code}.{p.waveform_id.station_code}"
            if p.phase_hint.upper().startswith("S"):
                stations_with_s_pick.add(code)
            elif p.phase_hint.upper().startswith("P"):
                stations_with_p_pick.add(code)

        def _accept(candidate, d, t_pred, phase, source, extra):
            residual = float(candidate.time) - float(t_pred)
            v = self.reserve_vp if phase == "P" else self.reserve_vs
            info = {
                RESERVE_CONSOLIDATED_KEY: True,
                "source": source,
                "phase": phase,
                "predicted_tt": round(d / v, 3),
                "residual_at_accept": round(residual, 3),
            }
            info.update(extra)
            pick = candidate.to_pick()
            pick.comments.append(Comment(text=json.dumps(info)))
            # Pool picks belong to no emitted cluster, so feed_picks_probabilities
            # never annotates them: record the probability here (same format).
            if candidate.proba is not None:
                pick.comments.append(Comment(
                    text='{"probability": {"name": "%s", "value": %.2f}}'
                    % (candidate.agency or "undefined", candidate.proba)
                ))
            event.picks.append(pick)
            # Single use: remove the accepted candidate from the pool by
            # identity (Phase __eq__ ignores proba, so list.remove() could
            # drop a physically distinct near-duplicate instead).
            reserve_picks[:] = [ph for ph in reserve_picks if ph is not candidate]
            return pick, residual

        def _unique_in_window(candidates, t_pred, tol, station_code, phase):
            in_window = [
                ph for ph in candidates
                if fabs(float(ph.time) - float(t_pred)) <= tol
            ]
            if len(in_window) != 1:
                nearest = min(
                    (float(ph.time) - float(t_pred) for ph in candidates), key=abs
                )
                # 0 candidates is the routine case; >= 2 is an ambiguity.
                (logger.info if in_window else logger.debug)(
                    f"Reserve consolidation: {station_code} {phase} skipped "
                    f"({len(in_window)} candidate(s) in the tolerance window, need exactly 1; "
                    f"predicted {t_pred}, nearest candidate {nearest:+.2f}s, tol {tol}s)."
                )
                return None
            return in_window[0]

        ps_diff_factor = 1.0 / self.reserve_vs - 1.0 / self.reserve_vp

        # Systematic offset of the homogeneous prediction, measured on the
        # event's own active arrivals BEFORE anything is added (see
        # _travel_time_bias). None -> no correction.
        bias_p, desc_p = self._travel_time_bias(event, origin, "P")
        bias_s, desc_s = self._travel_time_bias(event, origin, "S")
        if self.reserve_tt_bias_correction != "none":
            logger.info(
                f"Reserve consolidation: travel-time bias P: {desc_p}; S: {desc_s}."
            )

        def _bias(fn, d):
            return fn(d) if fn is not None else 0.0

        def _ps_diff_pred(d):
            # The S-P delay predicted by the homogeneous model carries the
            # same model bias: bias_S(d) - bias_P(d). Corrected only when
            # BOTH are measured (a one-sided correction would be worse).
            sp = d * ps_diff_factor
            if bias_p is not None and bias_s is not None:
                sp += bias_s(d) - bias_p(d)
            return sp

        # --- 1. P completion from orphan P picks (opt-in) -------------------
        added_p = {}  # station_code -> consolidated P pick (S-P anchor below)
        if self.reserve_complete_p:
            p_by_station = defaultdict(list)
            for ph in reserve_picks:
                if ph.is_p() and id(ph) in self.reserve_orphan_ids:
                    p_by_station[f"{ph.network}.{ph.station}"].append(ph)
            for station_code, candidates in p_by_station.items():
                if station_code in stations_with_p_pick:
                    continue
                d = self._hypocentral_distance_km(origin, candidates[0].coord)
                if d is None:
                    continue
                if max_epi_km is not None:
                    epi_m, _, _ = gps2dist_azimuth(
                        origin.latitude, origin.longitude,
                        candidates[0].coord["latitude"], candidates[0].coord["longitude"],
                    )
                    if epi_m / 1000.0 > max_epi_km:
                        continue
                p_bias = _bias(bias_p, d)
                t_pred = origin.time + d / self.reserve_vp + p_bias
                candidate = _unique_in_window(
                    candidates, t_pred, self.reserve_p_tt_tolerance_s, station_code, "P"
                )
                if candidate is None:
                    continue
                s_pick = active_s_pick.get(station_code)
                if s_pick is not None:
                    ps_diff_obs = float(s_pick.time) - float(candidate.time)
                    if fabs(ps_diff_obs - _ps_diff_pred(d)) > self.reserve_ps_diff_tolerance_s:
                        logger.info(
                            f"Reserve consolidation: {station_code} P skipped "
                            f"(S-P observed {ps_diff_obs:.2f}s vs predicted "
                            f"{_ps_diff_pred(d):.2f}s)."
                        )
                        continue
                pick, residual = _accept(
                    candidate, d, t_pred, "P", "orphan", {"tt_bias": round(p_bias, 3)}
                )
                added_p[station_code] = pick
                stations_with_p_pick.add(station_code)
                logger.info(
                    f"Reserve consolidation: {station_code} orphan P pick at "
                    f"{candidate.time} consolidated (d={d:.1f}km, "
                    f"TT residual={residual:.3f}s, pool now {len(reserve_picks)})."
                )

        # --- 2. S completion (reserve S + orphan S) -------------------------
        pool_by_station = defaultdict(list)
        for ph in reserve_picks:
            if ph.is_s():
                pool_by_station[f"{ph.network}.{ph.station}"].append(ph)

        p_stations = [
            code for code, phases in station_phases.items()
            if "P" in phases and "S" not in phases
        ] + [code for code in added_p if code not in station_phases]

        n_consolidated = len(added_p)
        for station_code in p_stations:
            if station_code in stations_with_s_pick:
                continue
            candidates = pool_by_station.get(station_code)
            if not candidates:
                continue

            # Anchor: the station's active P pick (or the P just completed)
            p_pick = active_p_pick.get(station_code) or added_p.get(station_code)
            if p_pick is None:
                continue

            # Predicted S time from the pass-1 origin and the station coords
            # (same station for all candidates -> single distance)
            d = self._hypocentral_distance_km(origin, candidates[0].coord)
            if d is None:
                logger.debug(
                    f"Reserve consolidation: no coordinates for {station_code}, skipping."
                )
                continue
            s_bias = _bias(bias_s, d)
            t_pred = origin.time + d / self.reserve_vs + s_bias

            candidate = _unique_in_window(
                candidates, t_pred, self.reserve_tt_tolerance_s, station_code, "S"
            )
            if candidate is None:
                continue

            # S-P coherence: observed vs predicted d*(1/vs - 1/vp)
            ps_diff_pred = _ps_diff_pred(d)
            ps_diff_obs = float(candidate.time) - float(p_pick.time)
            if fabs(ps_diff_obs - ps_diff_pred) > self.reserve_ps_diff_tolerance_s:
                logger.info(
                    f"Reserve consolidation: {station_code} skipped "
                    f"(S-P observed {ps_diff_obs:.2f}s vs predicted {ps_diff_pred:.2f}s)."
                )
                continue

            orphan = id(candidate) in self.reserve_orphan_ids
            weight = 1.0 if orphan else self.reserve_ps_count_weight
            _, residual = _accept(
                candidate, d, t_pred, "S", "orphan" if orphan else "reserve",
                # read back by inject_spatialite (weighted ps_station_count
                # and station_score stay coherent with this run's gate)
                {"ps_count_weight": weight, "tt_bias": round(s_bias, 3)},
            )
            n_consolidated += 1
            logger.info(
                f"Reserve consolidation: {station_code} "
                f"{'orphan ' if orphan else ''}S pick at {candidate.time} "
                f"consolidated (d={d:.1f}km, predicted S-P={ps_diff_pred:.2f}s, "
                f"TT residual={residual:.3f}s, pool now {len(reserve_picks)})."
            )

        if n_consolidated:
            logger.info(
                f"Reserve consolidation: {n_consolidated} pick(s) added "
                f"({len(added_p)} P, {n_consolidated - len(added_p)} S; "
                f"{len(event.picks)} picks total for pass 2)."
            )
        return event

    def prune_reserve_consumed(self, cutoff: UTCDateTime) -> None:
        """Forget consumed reserve picks older than cutoff (rolling pool bound)."""
        cutoff_ts = float(cutoff.timestamp)
        for station_code in list(self.reserve_consumed):
            kept = [t for t in self.reserve_consumed[station_code] if t >= cutoff_ts]
            if kept:
                self.reserve_consumed[station_code] = kept
            else:
                del self.reserve_consumed[station_code]

    @staticmethod
    def _find_reserve_pick(event: Event, phase: Phase) -> Optional[Pick]:
        """Return the reserve-consolidated pick of event matching a pool Phase."""
        station_code = f"{phase.network}.{phase.station}"
        t = float(phase.time)
        for p in event.picks:
            if (
                p.waveform_id is not None
                and f"{p.waveform_id.network_code}.{p.waveform_id.station_code}"
                == station_code
                and abs(float(p.time) - t) < 1e-3
                and _reserve_pick_comment(p) is not None
            ):
                return p
        return None

    def _release_unused_reserve_picks(
        self,
        cat: Optional[Catalog],
        consumed: List[Phase],
        reserve_picks: List[Phase],
    ) -> List[Phase]:
        """Give back to the pool the reserve picks an event did not keep.

        Called after nll_localisation() for each event. A consolidated
        candidate is returned to the pool (so a neighboring event may still
        use it) when:
        - the localization produced no event (pass 2 failure, abort...);
        - the final event references the pick from no arrival at all
          (pass2_fallback revert to pass 1, pass 3 MAD removal): the orphan
          pick is then also removed from event.picks.
        A pick kept with time_weight=0 is still part of the event record and
        stays consumed.

        Returns:
            List[Phase]: the candidates still consumed by the event.
        """
        if not consumed:
            return []
        if not cat or not cat.events:
            reserve_picks.extend(consumed)
            logger.info(
                f"Reserve consolidation: {len(consumed)} S pick(s) released "
                f"(no event produced)."
            )
            return []

        e = cat.events[0]
        referenced = {
            a.pick_id for o in e.origins for a in o.arrivals if a.pick_id is not None
        }
        kept = []
        for ph in consumed:
            pick = self._find_reserve_pick(e, ph)
            if pick is not None and pick.resource_id in referenced:
                kept.append(ph)
                continue
            if pick is not None:
                e.picks.remove(pick)
            reserve_picks.append(ph)
            logger.info(
                f"Reserve consolidation: {ph.network}.{ph.station} S pick at "
                f"{ph.time} released (not used by the final origin)."
            )
        return kept

    def _commit_reserve_consumed(self, consumed: List[Phase]) -> None:
        for ph in consumed:
            self.reserve_consumed[f"{ph.network}.{ph.station}"].append(
                float(ph.time.timestamp)
            )

    def _get_zone_and_template(
        self, lat: float, lon: float, vel_file: str = None
    ) -> Tuple:
        """
        Detect zone and return appropriate template/model_id.

        Args:
            lat: origin latitude
            lon: origin longitude
            vel_file: path to .vel file (prelocalization), if exists

        Returns:
            Tuple (zone, nll_template, model_id)
        """
        zone = None
        nll_template = self.nll_template
        model_id = (
            self.quakeml_settings.get("model_id") if self.quakeml_settings else None
        )

        if not self.zones:
            return zone, nll_template, model_id

        logger.debug(f"Detecting zone for lat: {lat}, lon: {lon}")

        # Zone detection
        if self.force_zone_name:
            zone = self.zones.get_zone_from_name(self.force_zone_name)
        else:
            zone, _ = self.zones.find_zone(lat, lon)

        # If no preloc and zone found, use the zone's template
        # Note: zone can be a pd.Series (row) or empty GeoDataFrame
        zone_is_valid = zone is not None and len(zone) > 0
        if (
            zone_is_valid
            and (vel_file is None or not os.path.exists(vel_file))
            and zone["template"]
        ):
            nll_template = zone["template"]
            model_id = zone["velocity_profile"]
            zone_name = zone["name"]
            logger.info(
                f"Zone '{zone_name}' found. "
                f"Using template: {nll_template}, model: {model_id}"
            )

        logger.info(f"Using template: {nll_template}, model: {model_id}")

        return zone, nll_template, model_id

    def reloc_event(self, event: Event) -> Catalog:
        """Event re-localization using a locator.

        Args:
            event (Event): The seismic event to be re-localized.

        Returns:
            Catalog: A catalog containing the re-localized event.

        Raises:
            LocalizationError: If the localization fails.
            Exception: If there is an unexpected error during localization.
        """
        myevent = copy.deepcopy(event)
        orig = myevent.preferred_origin()
        if orig is None:
            raise LocalizationError("event carries no preferred origin")
        show_event(myevent, "****", header=True)
        mypicks = []

        for arrival in orig.arrivals:
            # pick = arrival.pick_id.get_referred_object()
            pick = get_pick_from_arrival(myevent, arrival)
            if pick is None:
                logger.warning("Pick not found for arrival %s", arrival)
                continue

            # Ensure pick phase_hint is the same as arrival phase
            # in order to avoid phase mismatch in the nll_obs input file
            pick.phase_hint = arrival.phase

            if self.force_uncertainty:
                phase_upper = arrival.phase.upper()
                if "P" in phase_upper:
                    pick.time_errors.uncertainty = self.P_uncertainty
                elif "S" in phase_upper:
                    pick.time_errors.uncertainty = self.S_uncertainty

            # Remove picks associated with deactivated arrivals unless explicitly allowed.
            # arrival.time_weight can be None for arrivals from external/agency
            # QuakeML that never went through NLL (isclose() would raise on None).
            if not self.use_deactivated_arrivals and arrival.time_weight is not None and isclose(
                arrival.time_weight, 0, abs_tol=time_weight_tolerance
            ):
                continue

            # Remove arrivals from stations if their distance exceeds the cutoff.
            # External arrivals may have no distance: keep them.
            if (
                self.dist_km_cutoff is not None
                and arrival.distance is not None
                and arrival.distance > (self.dist_km_cutoff / KM_PER_DEGREE)
            ):
                continue

            mypicks.append(pick)

        myevent.picks = mypicks

        self.nll_obs_file = os.path.join(self.tmpdir, "nll_obs.txt")
        logger.debug(
            f"Writing NLLoc observation file to {self.nll_obs_file} in {self.tmpdir} directory."
        )

        # NLLoc format only requires pick information, not arrivals.
        if len(myevent.picks) == 0:
            logger.warning("No picks found for localization.")
            raise LocalizationError("no picks found.")

        myevent.write(self.nll_obs_file, format="NLLOC_OBS")

        try:
            cat = self.nll_localisation(picks=myevent.picks)
        except LocalizationError:
            raise
        except Exception as e:
            logger.error(f"Unexpected error during localization: {e}")
            traceback.print_exc()
            raise

        # Add the previous event or origin back to this event.
        if cat:
            new_loc = cat.events[0]
            new_loc.origins.append(orig)
            # NLLoc's reader already attached the localized subset of the
            # picks (same ids): add only the missing ones.
            known_ids = {p.resource_id.id for p in new_loc.picks}
            new_loc.picks.extend(
                p for p in event.picks if p.resource_id.id not in known_ids
            )
        else:
            raise LocalizationError(f"using {self.loc_method} method.")

        return cat

    def _load_nll_event(
        self, nll_output_path: str, tmp_path: str, picks: List[Pick], stdout_text: str
    ) -> Catalog | None:
        """Load NonLinLoc results and handle diagnostics."""
        if not os.path.exists(nll_output_path):
            logger.warning(
                f"Localization failed: NLL output file not found: {nll_output_path}"
            )
            logger.warning(f"NLL stdout:\n{stdout_text}")
            try:
                files = os.listdir(tmp_path)
                logger.info(f"Files in {tmp_path}: {files}")
            except Exception:
                logger.info("Unable to list temporary directory contents", exc_info=True)
            return None

        try:
            cat = read_nll_hyp(nll_output_path, picks)
        except Exception as exc:
            logger.warning(f"Localization failed: unable to read NLL output ({exc})")
            return None
        if not cat.events:
            # Empty or truncated .hyp (no NLLOC line): obspy returns an empty
            # catalog. Same outcome as a missing file, instead of an IndexError
            # on cat.events[0] reported as an unexpected error.
            logger.warning(f"Localization failed: no event in NLL output {nll_output_path}")
            logger.warning(f"NLL stdout:\n{stdout_text}")
            return None
        return cat

    @staticmethod
    def _origin_pass0_failed(origin: Origin) -> bool:
        """True if the origin carries the ``{"pass0_failed": true}`` comment."""
        for c in origin.comments:
            try:
                meta = json.loads(c.text)
            except (ValueError, TypeError):
                continue
            if isinstance(meta, dict) and meta.get("pass0_failed"):
                return True
        return False

    def _boundary_acceptable(self, s: NllStatus) -> bool:
        """Is the wall flagged by NLLoc foreseeable given the imposed constraints?

        Fixed depth, wall 31 (bottom of the thin slab [D, D+thickness]): the
        picks prefer a source deeper than the searched interval. The best
        point under the constraint is kept (depth is forced afterwards).
        """
        return (
            s.stat == "REJECTED"
            and self.fixed_depth_km is not None
            and s.boundary == 31
        )

    def _boundary_hint(self, s: NllStatus) -> str:
        """Reviewer-facing explanation of a non-acceptable wall ("" if none)."""
        fixed = self.fixed_depth_km is not None
        if s.boundary == 30:
            if fixed:
                return (
                    f"boundary 30: the picks prefer a source shallower than the "
                    f"forced depth ({self.fixed_depth_km} km) — constraint conflict"
                )
            return "boundary 30: the picks prefer a source above the grid top"
        if s.boundary == 31:
            return (
                "boundary 31: the picks prefer a source deeper than the grid "
                "depth range — widen the depth interval"
            )
        lateral = {
            10: "west (x min)",
            11: "east (x max)",
            20: "south (y min)",
            21: "north (y max)",
        }
        if s.boundary in lateral:
            return (
                f"boundary {s.boundary}: maximum against the {lateral[s.boundary]} "
                "edge of the grid — widen the grid or use another model zone"
            )
        return ""

    def nll_localisation(
        self,
        nll_obs_file: str = None,
        picks: List[Pick] = None,
        double_pass: bool = None,
        pass_count: int = 0,
        force_model_id: str = None,
        force_template: str = None,
        force_loc_method: str = None,
        _pass_label: str = None,  # optional label for logging (e.g. "Pass 0 preloc")
        reserve_picks: List[Phase] = None,  # reserve S-band pool (consumed in place)
    ):
        """
        Perform NonLinLoc localization for seismic events.

        Parameters:
        -----------
        nll_obs_file : str, optional
            Path to the NLL observation file. If not provided, uses the instance's default.
        picks : List[Pick], optional
            List of Pick objects to be used in localization.
        double_pass : bool, optional
            If True, perform a double pass localization.
        pass_count : int, optional
            Counter for the number of localization passes.
        force_model_id : str, optional
            Force the use of a specific model ID.
        force_template : str, optional
            Force the use of a specific template.

        Returns:
        --------
        Catalog
            A Catalog object containing the localized event(s).

        Raises:
        -------
        LocalizationError
            If the localization fails using the specified method.
        Exception
            If there is an error in generating the NLL configuration file or running the NLL binary.
        """

        if pass_count == 0:
            # Top-level call: forget the output directories of a previous
            # localization that was rejected before reaching the final step.
            self._origin_tmp_dirs.clear()
            self._pass0_failed = False
            self._pass0_wall = None
        self._last_nll_wall = None

        if not nll_obs_file:
            nll_obs_file = self.nll_obs_file

        if not nll_obs_file:
            logger.error("No NLL_OBS file given !")
            return Catalog()

        if double_pass is not None:
            # force double pass
            self.double_pass = double_pass
        # else: use the value defined in locator

        # use default template
        if not force_template:
            nll_template = self.nll_template
        else:
            # defined by double pass
            nll_template = force_template

        # defined model_id
        if not force_model_id:
            if (
                self.quakeml_settings
                and "model_id" in self.quakeml_settings
                and self.quakeml_settings["model_id"]
            ):
                model_id = self.quakeml_settings["model_id"]
            else:
                model_id = os.path.basename(nll_template)
        else:
            # defined by double pass
            model_id = force_model_id

        # check if .vel file is available to force localization
        # using this model/template
        # create an origin associated to this prelocalization
        vel_file = _preloc_vel_file(nll_obs_file, pass_count)
        preloc_origin = None
        preloc_picks_list = []
        # get velocity model to use thanks to preliminary location
        if vel_file:
            with open(vel_file, encoding="utf-8") as vel:
                model_id = vel.readline().strip()
                nll_template = vel.readline().strip()

            logger.info(
                f"Preloc forces localization to use model_id: {model_id}, "
                f"template: {nll_template}."
            )


        if pass_count == 0:
            # get info to create a full Origin for preliminary location
            # (only on the first location iteration)
            if vel_file:
                logger.info("Creating a preliminary location from pyocto.")
                picks_file = os.path.splitext(nll_obs_file)[0] + "-picks.csv"
                sta_file = os.path.splitext(nll_obs_file)[0] + "-sta.csv"
                # pyocto has generated a preloc
                preloc_origin, preloc_picks_list = make_preloc_origin(
                    vel_file, picks_file, sta_file, self.quakeml_settings
                )
                # logger.info("Preloc origin created: %s", preloc_origin, exc_info=True)
            else:
                # pyocto has not generated a preloc (or used to relocate the event)
                # due to clusters obtained from dbscan only.
                # Use only the default template and velocity model
                if not self.nll_default_template:
                    if self.nll_template:
                        self.nll_default_template = self.nll_template
                    else:
                        logger.error(
                            "No preloc file found and no default nll template provided !"
                        )
                        return Catalog()
                nll_template = self.nll_default_template
                logger.info(
                    f"No preloc file found. Using default nll template and model {os.path.basename(nll_template)}"
                )

                # Pass 0: fast NLL preloc with all raw picks to detect MAD outliers.
                # Only when double_pass is active — otherwise pass 1 is the only loc.
                if self.double_pass:
                    logger.info("Pass 0 (preloc NLL): GAU_ANALYTIC with all raw picks.")
                    # Use pass_count=1 to block double-pass recursion inside this call.
                    # Do NOT pass double_pass=False: that would mutate self.double_pass
                    # and break the pass 1 → pass 2 chain that follows.
                    cat_preloc = self.nll_localisation(
                        nll_obs_file,
                        picks=picks,
                        pass_count=1,  # blocks double-pass recursion without mutating self.double_pass
                        force_template=nll_template,
                        force_loc_method="GAU_ANALYTIC",
                        _pass_label="Pass 0 (preloc NLL/GAU_ANALYTIC)",
                    )
                    if not cat_preloc:
                        # Pass 0 only feeds the MAD outlier filter (an optimisation).
                        # A failure (e.g. REJECTED: max PDF on a grid boundary of the
                        # default template) must not kill the event: skip the filter
                        # and let pass 1 run on the full pick set. If the picks are
                        # truly unusable, pass 1 will fail by itself. The cause
                        # was already logged by the nested call just above.
                        logger.warning(
                            "Pass 0 preloc NLL failed — skipping MAD filter, "
                            "passing all picks to pass 1."
                        )
                        outlier_arrivals = []
                        # Flag every origin of this event (passes 1 to 3): the
                        # MAD filter did not run, a hint of a doubtful cluster.
                        self._pass0_failed = True
                        self._pass0_wall = self._last_nll_wall
                    else:
                        e_preloc = cat_preloc.events[0]
                        o_preloc = e_preloc.preferred_origin()
                        outlier_arrivals = self._detect_mad_outliers(e_preloc, o_preloc)

                    if outlier_arrivals:
                        if picks is None:
                            logger.warning(
                                "Pass 0 MAD filter: outliers detected but no picks list available "
                                "— cannot rewrite obs file, filter skipped."
                            )
                        else:
                            outlier_pick_ids = {a.pick_id for a in outlier_arrivals}
                            n_before = len(picks)
                            picks = [p for p in picks if p.resource_id not in outlier_pick_ids]
                            logger.info(
                                f"Pass 0 MAD filter: removed {n_before - len(picks)} outlier pick(s), "
                                f"{len(picks)} remaining."
                            )
                            # Rewrite the obs file from the original filtered picks list
                            # (not from e_preloc which may have NLL-merged co-located picks).
                            tmp_event = Event(picks=picks)
                            tmp_cat = Catalog(events=[tmp_event])
                            tmp_cat.write(nll_obs_file, format="NLLOC_OBS")

        logger.debug(f"Localization of {nll_obs_file} using {nll_template} template.")
        nll_obs_file_basename = os.path.basename(nll_obs_file)

        tmp_path = tempfile.mkdtemp(dir=self.tmpdir)
        logger.debug(f"Temporary directory created: {tmp_path}")

        def _abort_localization(cat: Catalog) -> Catalog:
            # Early-return helper: this per-cluster tmp dir is otherwise never
            # removed on error paths (only a successful run's scat file, if
            # kept, is read later by the caller before the parent tmpdir is
            # cleaned up). Respect cleanup_tmp_on_error so debug runs that
            # want to inspect failed NLL runs can still opt out.
            if self.cleanup_tmp_on_error:
                shutil.rmtree(tmp_path, ignore_errors=True)
            return cat

        conf_file = os.path.join(tmp_path, f"{nll_obs_file_basename}.conf")

        # path + root filename
        output = os.path.join(tmp_path, nll_obs_file_basename)

        # Values to be substituted in the template
        tags = {
            "OBSFILE": nll_obs_file,
            "NLL_TIME_PATH": self.nll_time_path,
            "OUTPUT": output,
            "NLL_MIN_PHASE": self.nll_min_phase,
            # Apply GAU_ANALYTIC only for the first pass if double_pass is enabled (to speed up the process)
            # Warning: GAU_ANALYTIC do not always work as expected
            # "LOC_METHOD": "GAU_ANALYTIC" if (double_pass and pass_count == 0) else self.loc_method,
            "LOC_METHOD": (
                self.loc_method if force_loc_method is None else force_loc_method
            ),
            # SAVE_NLLOC_EXPECTATION alone only retypes the origin; it does not
            # enable the event-file write (iSaveNLLocEvent), so combine it with
            # SAVE_NLLOC_ALL (which NLLoc parses as a space-separated list).
            "HYPOUT": (
                "SAVE_NLLOC_ALL SAVE_NLLOC_EXPECTATION"
                if "EXPECTATION" in self.hypout.upper()
                else self.hypout
            ),
        }

        # Generate NLL configuration file
        try:
            self.replace(nll_template, conf_file, tags)
            if self.fixed_depth_km is not None:
                with open(conf_file, encoding="utf-8") as fh:
                    conf_text = fh.read()
                with open(conf_file, "w", encoding="utf-8") as fh:
                    fh.write(
                        apply_fixed_depth_to_conf(
                            conf_text,
                            self.fixed_depth_km,
                            self.fixed_depth_xy_refine,
                            self.fixed_depth_search_thickness_km,
                        )
                    )
        except Exception:
            logger.error(
                f"Failed to generate NLL config: template={nll_template}, conf={conf_file}, tags={tags}"
            )
            _abort_localization(Catalog())
            raise

        ####################
        # NLL Localization #
        ####################

        cmde_args = [self.nll_bin, conf_file]
        cmde = " ".join(map(str, cmde_args))
        logger.debug(cmde)

        try:
            result = safe_subprocess_run(
                cmde_args,
                env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            )
        except BaseException:
            # e.g. NLLoc binary missing (posix_spawnp raises): drop the tmp dir.
            _abort_localization(Catalog())
            raise
        if result.returncode != 0:
            logger.error(
                f"!!! Something went wrong using: {cmde}, "
                f"returned code is {result.returncode}\n"
                f"{result.stdout}"
            )
            for p in picks if picks else []:
                logger.error(p)
            return _abort_localization(Catalog())

        # Initialize variables that may be set conditionally in the loop
        accepted_boundary = None
        scatter_volume = None
        expect_lat = None
        expect_lon = None
        expect_depth = None

        # check from stdout if there is any missing station grid file
        for line in result.stdout.splitlines():
            if "WARNING: cannot open grid buffer file" in line:
                msg = line.replace("WARNING: ", "", 1)
                if msg not in _missing_grid_warned:
                    _missing_grid_warned.add(msg)
                    logger.warning(msg + " (reported once per process)")
            elif "WARNING: too few observations to locate" in line:
                logger.warning(line.replace("WARNING: ", "", 1))
                return _abort_localization(Catalog())
            elif (st := parse_nll_status(line)) is not None:
                if self._boundary_acceptable(st):
                    # See _boundary_acceptable: the location (last.hyp is written)
                    # is kept, the depth is forced afterwards and the raw NLLoc
                    # depth is stored in the origin comment. x/y are conditioned
                    # on the search interval, hence a possible epicentral shift
                    # w.r.t. the free solution.
                    logger.info(
                        f"fixed depth {self.fixed_depth_km} km: NLLoc flagged "
                        f"boundary {st.boundary} ({st.wall}): location kept, depth forced."
                    )
                    accepted_boundary = st.boundary
                    continue  # keep scanning: later lines may still hold fatal errors
                self._last_nll_wall = st.wall
                wall_txt = f" [{st.wall}]" if st.wall else ""
                logger.warning(f"Localization was {st.stat}{wall_txt}: {st.message}")
                hint = self._boundary_hint(st)
                if hint:
                    logger.warning(hint)
                if self.nll_verbose:
                    print(result.stdout)
                return _abort_localization(Catalog())
            elif any(
                k in line
                for k in (
                    "ERROR: reading x-sheet grid file",
                    "ERROR: reading lower arrival travel time sheet",
                )
            ):
                # ERROR is not fatal here as the location can be done
                logger.warning(f"This is not fatal: {line}")
            elif "x-sheet" in line:
                l = line.split()
                station_name = l[2] if len(l) > 2 else "unknown"
                logger.warning(
                    f"Station {station_name} outside velocity bounding box coordinates: localization aborted by NonLinLoc !"
                )
                if self.nll_verbose:
                    print(result.stdout)
                return _abort_localization(Catalog())
            elif "ERROR: calc_maximum_likelihood_ot:" in line:
                # localization failed. It happens when using EDT_OT_WT
                # raise an exception to try relocation with another method
                loc_method_used = (
                    self.loc_method if force_loc_method is None else force_loc_method
                )
                raise LocalizationError(f"calc_maximum_likelihood_ot failed using {loc_method_used} method.")
            elif "ERROR" in line:
                logger.error(line)
                if self.nll_verbose:
                    print(result.stdout)
                return _abort_localization(Catalog())
            elif "scatter_volume" in line:
                l = line.split("scatter_volume")
                if len(l) > 1:
                    scatter_volume = l[1].strip()
                else:
                    scatter_volume = None
            elif "ExpectLat" in line:
                # get expectation hypocenter
                l = line.split()
                if len(l) > 6:
                    expect_lat = float(l[2])
                    expect_lon = float(l[4])
                    expect_depth = float(l[6])

        if self.nll_verbose:
            print(result.stdout)

        # Read results
        nll_output = os.path.join(tmp_path, "last.hyp")
        cat = self._load_nll_event(nll_output, tmp_path, picks, result.stdout)
        if cat is None:
            return _abort_localization(Catalog())

        # there is always only one event in the catalog
        # fixme: use resource_id to forge *better* eventid and originid
        e = cat.events[0]
        o = e.preferred_origin()

        # Remember where this pass' NLLoc output lives. The scatter file is
        # produced once, for the origin finally retained (see the end of this
        # method), not for every intermediate pass.
        self._origin_tmp_dirs[o.resource_id.id] = tmp_path

        # Count arrivals returned by NonLinLoc before any cleanup
        total_arrivals = len(o.arrivals)
        zero_weight_arrivals = sum(
            1
            for a in o.arrivals
            if a.time_weight is not None
            and isclose(a.time_weight, 0, abs_tol=time_weight_tolerance)
        )
        if zero_weight_arrivals > 0:
            logger.info(
                f"NonLinLoc returned {total_arrivals} arrivals "
                f"({zero_weight_arrivals} with time_weight=0)"
            )

        # Check if any picks were lost by NonLinLoc
        if picks and len(picks) != total_arrivals:
            logger.warning(
                f"NonLinLoc returned {total_arrivals} arrivals but {len(picks)} picks were sent. "
                f"This is usually caused by co-located stations (same NET.STA code but different channels) "
                f"where NonLinLoc merges picks into a single arrival."
            )
            # Find missing picks
            arrival_pick_ids = {a.pick_id.id for a in o.arrivals if a.pick_id}
            for pick in picks:
                if pick.resource_id.id not in arrival_pick_ids:
                    logger.warning(
                        f"  Missing arrival for pick: {pick.waveform_id.get_seed_string()} "
                        f"{pick.phase_hint} {pick.time}"
                    )

        o.quality.used_station_count = self.get_used_station_count(e, o)
        o.quality.used_phase_count = self.get_used_phase_count(e, o)
        ps_with_both, ps_total, ps_ratio, _n_reserve = self._compute_ps_ratio(e, o)
        o.quality.ps_station_count = ps_with_both

        # set time_weight to 0 for arrival if time_weight < time_weight_tolerance
        # to avoid any issue with seiscomp
        for arrival in o.arrivals:
            if arrival.time_weight is not None and isclose(
                arrival.time_weight, 0, abs_tol=time_weight_tolerance
            ):
                arrival.time_weight = 0

        # check for missing/nan/inf value in uncertainty (can happen when
        # NLLoc's covariance matrix is degenerate: ObsPy leaves uncertainty
        # as None on a caught negative covariance, or nan/inf propagates
        # straight through sqrt()/kilometer2degrees() otherwise). uncertainty
        # is normally a float (or None), but is coerced via float() first as
        # a defensive fallback in case it ever comes through as a "nan"/"inf"
        # string (e.g. from a QuakeML source parsed less strictly than
        # obspy.read_events).
        for field, val in (
            ("latitude", o.latitude_errors.uncertainty),
            ("longitude", o.longitude_errors.uncertainty),
            ("depth", o.depth_errors.uncertainty),
        ):
            if val is None:
                invalid = True
            else:
                try:
                    invalid = isnan(float(val)) or isinf(float(val))
                except (TypeError, ValueError):
                    invalid = True
            if invalid:
                logger.warning(
                    f"Found invalid {field} uncertainty value ({val!r}). Ignoring event !"
                )
                return _abort_localization(Catalog())

        if self.fixed_depth_km is not None:
            # NLLoc only searched a thin depth interval: its own depth (nll_depth_km) is
            # an interval node, not the forced depth. Keep it in the comment, then
            # write the exact depth.
            nll_depth_km = o.depth / 1000.0 if o.depth is not None else None
            o.depth = self.fixed_depth_km * 1000.0
            o.depth_type = "operator assigned"
            o.depth_errors.uncertainty = 0.0
            o.comments.append(
                Comment(
                    text=json.dumps(
                        {
                            "fixed_depth_km": self.fixed_depth_km,
                            "search_thickness_km": self.fixed_depth_search_thickness_km,
                            "nll_depth_km": (
                                None if nll_depth_km is None else round(nll_depth_km, 4)
                            ),
                            # wall accepted under the depth constraint (None if
                            # NLLoc flagged none)
                            "wall": BOUNDARY_NAMES.get(accepted_boundary),
                        }
                    )
                )
            )

        if not self.quakeml_settings:
            o.creation_info.agency_id = "MyAgencyId"
            o.creation_info.author = "DBClust"
            o.evaluation_mode = "automatic"
            o.method_id = "NonLinLoc"
            o.earth_model_id = model_id
        else:
            o.creation_info.agency_id = self.quakeml_settings["agency_id"]
            o.creation_info.author = self.quakeml_settings["author"]
            o.evaluation_mode = self.quakeml_settings["evaluation_mode"]
            o.method_id = self.quakeml_settings["method_id"]
            o.earth_model_id = model_id
        # Encode the full NonLinLoc localization identity into method_id:
        # <configured method>+<NLL location method>+<origin type>
        # (e.g. NonLinLoc+EDT_OT_WT_ML+EXPECTATION). "+" is the separator: it
        # appears in none of the three components (methods already use "_"),
        # so value.split("+") recovers the parts unambiguously, and it is a
        # valid QuakeML method id. The only "/" left is the SMI prefix, so
        # downstream consumers keep rsplit-ing on "/" (external origins stay
        # "LOCSAT").
        loc_method_used = (
            self.loc_method if force_loc_method is None else force_loc_method
        )
        origin_type = (
            "EXPECTATION" if "EXPECTATION" in self.hypout.upper() else "MAXIMUM_LIKELIHOOD"
        )
        o.method_id = f"{o.method_id}+{loc_method_used}+{origin_type}"
        # to keep track of different origins
        o.creation_info.version = pass_count + 1

        # store into comment that the pass 0 preloc failed for this event
        if self._pass0_failed:
            o.comments.append(Comment(
                    text=json.dumps(
                        {"pass0_failed": True, "pass0_wall": self._pass0_wall}
                    )
                ))

        # store into comment scatter volume
        if scatter_volume is not None:
            o.comments.append(Comment(text='{"scatter_volume": %s}' % (scatter_volume)))

        # store into comment expectation hypocenter
        if (
            expect_lat is not None
            and expect_lon is not None
            and expect_depth is not None
        ):
            o.comments.append(
                Comment(
                    text='{"expectation": {"latitude": %s, "longitude": %s, "depth": %s}}'
                    % (expect_lat, expect_lon, expect_depth)
                )
            )

        # store into comment the maximum-likelihood hypocenter when the origin
        # is the expectation: quality metrics compare the two (dloch/dz), which
        # would otherwise always be 0 in SAVE_NLLOC_EXPECTATION mode.
        max_like = read_nll_max_likelihood(nll_output)
        if max_like is not None:
            o.comments.append(
                Comment(
                    text='{"maximum_likelihood": {"latitude": %s, "longitude": %s, "depth": %s}}'
                    % max_like
                )
            )

        if self.force_uncertainty:
            for pick in e.picks:
                if "P" in pick.phase_hint.upper():
                    pick.time_errors.uncertainty = self.P_uncertainty
                elif "S" in pick.phase_hint.upper():
                    pick.time_errors.uncertainty = self.S_uncertainty

        # Log successful first pass localization
        event_ids_in_picks = sorted(set(
            p.creation_info.author.split("/")[-1]
            for p in e.picks
            if p.creation_info and p.creation_info.author
        ))
        pass_label = _pass_label if _pass_label else f"Pass {pass_count + 1}"
        logger.info(
            f"{pass_label} localization: "
            f"lat={o.latitude:.4f}, lon={o.longitude:.4f}, depth={o.depth/1000:.1f}km, "
            f"RMS={o.quality.standard_error:.3f}, phases={o.quality.used_phase_count}, "
            f"model={model_id}"
            + (f" [event_ids: {event_ids_in_picks}]" if event_ids_in_picks else "")
        )

        # try a relocation
        if self.double_pass and pass_count == 0:
            logger.debug("Starting double pass relocation.")
            cat2 = cat.copy()
            event2 = cat2.events[0]
            # event2 = deduplicate_picks(event2)

            # unset arrival with gap in distance > dist_max
            event2 = self.unset_arrival_gap_dist_km(event2, self.gap_dist_max_km)

            # Detect zone based on first pass location (for pick cleanup)
            zone, zone_template, zone_model_id = self._get_zone_and_template(
                o.latitude, o.longitude
            )
            # Update template/model_id for second pass based on NLL first-pass position.
            # The preloc (.vel) guided the first pass, but the NLL result may fall in a different zone.
            # We always trust the NLL-derived zone for the second pass (unless zone or template is forced).
            zone_is_valid = zone is not None and len(zone) > 0
            if (
                zone_is_valid
                and not self.force_zone_name
                and not force_template
                and zone_template
            ):
                # Use detected zone's template for the second pass (even if preloc existed)
                nll_template = zone_template
                model_id = zone_model_id
                logger.info(
                    f"Second pass: using zone '{zone['name']}' template: {nll_template}, model: {model_id}"
                    + (" [overrides preloc zone]" if vel_file else "")
                )

            # Clean up picks based on zone polygons
            if self.use_pick_zone and self.zones and self.enable_cleanup_pick_zone:
                if zone is not None and len(zone) > 0 and len(zone.picks_delimiter):
                    event2, relabel_dict = self.cleanup_picks_and_relabel_picks(
                        event2, zone, eval_threshold=self.min_score_threshold_pick_zone
                    )
                else:
                    event2 = self.cleanup_pick_phase(event2)
                    relabel_dict = {}
            else:
                event2 = self.cleanup_pick_phase(event2)
                relabel_dict = {}

            # Sync event2 back into cat2 (cleanup may have replaced the object)
            cat2.events[0] = event2

            # Reserve S-pick consolidation (between pass 1 and pass 2):
            # complete stations holding an active P and no S at all, using
            # the reserve pool. Predictions come from the pass-1 NLL origin
            # (no circularity, no extra NLL call). event2's origin is used,
            # not o: it carries the inter-pass cleanup (gap_dist_max_km
            # deactivations live on the copy only). Accepted candidates are
            # consumed from the pool (single use per window).
            if self.reserve_enabled and reserve_picks:
                event2 = self._consolidate_reserve_s_picks(
                    event2, event2.preferred_origin(), reserve_picks
                )
                cat2.events[0] = event2

            if len(event2.picks):
                new_nll_obs_file = nll_obs_file + ".2nd_pass"
                n_arrivals = len(event2.preferred_origin().arrivals)
                n_picks = len(event2.picks)
                logger.info(
                    f"Writing {n_picks} picks ({n_arrivals} arrivals) to NLLOC_OBS file for second pass"
                )
                if n_picks != n_arrivals:
                    # Reserve-consolidated picks have no pass-1 arrival by
                    # design but are written to the obs file (the NLLOC_OBS
                    # writer iterates event.picks) and used by pass 2: they
                    # are not orphans.
                    orphan_picks = [
                        p for p in event2.picks
                        if _reserve_pick_comment(p) is None
                        and not any(a.pick_id == p.resource_id for a in event2.preferred_origin().arrivals)
                    ]
                    if orphan_picks:
                        logger.info(
                            f"Second pass: {len(orphan_picks)} orphan pick(s) without arrival: "
                            + ", ".join(f"{p.waveform_id.get_seed_string()} {p.phase_hint}" for p in orphan_picks)
                        )
                cat2.write(new_nll_obs_file, format="NLLOC_OBS")
                loc_method_used = (
                    self.loc_method if force_loc_method is None else force_loc_method
                )
                try:
                    cat2 = self.nll_localisation(
                        new_nll_obs_file,
                        picks=event2.picks,
                        double_pass=self.double_pass,
                        pass_count=1,
                        force_model_id=model_id,
                        force_template=nll_template,
                        force_loc_method=loc_method_used,
                    )
                except LocalizationError as ex:
                    logger.warning(f"Localization failed in second pass: {ex}")
                    # retry a relocation with forced LOC_METHOD = "GAU_ANALYTIC"
                    if loc_method_used != "GAU_ANALYTIC":
                        logger.info("Retrying localization with GAU_ANALYTIC as last resort")
                        try:
                            cat2 = self.nll_localisation(
                                new_nll_obs_file,
                                picks=event2.picks,
                                double_pass=self.double_pass,
                                pass_count=1,
                                force_model_id=model_id,
                                force_template=nll_template,
                                force_loc_method="GAU_ANALYTIC",
                            )
                        except Exception as ex2:
                            logger.warning(f"Localization failed with GAU_ANALYTIC fallback: {ex2}")
                            cat2 = None
                    else:
                        cat2 = None
                except Exception as ex:
                    logger.warning(f"Localization failed in second pass: unexpected error ({ex})")
                    cat2 = None
            else:
                logger.warning("Localization failed: no picks remaining for second pass")
                cat2 = None

            if cat2:
                # there is always only one event in the catalog
                event2 = cat2.events[0]
                orig2 = event2.preferred_origin()

                # Synchronize current event phase's comments with relabel_dict info
                self._apply_relabel_info(orig2, event2, relabel_dict)

                # Re-apply gap_dist_max_km check on pass 2 result.
                # Pass 1 location may be too noisy to reveal the real station gap;
                # pass 2 with the correct velocity model gives a reliable geometry.
                # Only evaluated for fully automatic events (any manual pick bypasses this).
                # Returns None if no gap or if manual picks are present.
                station_count_before_gap = get_station_count_before_distance_gap(
                    event2, self.gap_dist_max_km
                )
                if station_count_before_gap is not None:
                    arrivals_with_gap = get_arrival_with_distance_gap_greater_than(
                        event2, self.gap_dist_max_km
                    )
                    gap_stations = []
                    for a in arrivals_with_gap:
                        p = next((pk for pk in event2.picks if pk.resource_id == a.pick_id), None)
                        if p:
                            gap_stations.append(f"{p.waveform_id.get_seed_string()} {a.phase} dist={a.distance*KM_PER_DEGREE:.0f}km")
                    # FIXME: hardcoded threshold, should be passed as a NllLoc parameter
                    if station_count_before_gap < 5:
                        # Too few local stations support the solution: likely a fake event
                        # driven by distant stations with no nearby corroboration.
                        logger.warning(
                            f"Rejected (automatic picks only): only {station_count_before_gap} station(s) "
                            f"before gap_dist_max_km={self.gap_dist_max_km}km "
                            f"< 5 (hardcoded). Likely fake event. "
                            f"Arrivals beyond gap: {', '.join(gap_stations)}"
                        )
                        e.event_type = "not existing"
                        if not self.keep_not_existing_event:
                            return _abort_localization(Catalog())
                    else:
                        logger.warning(
                            f"Pass 2 (automatic picks only): {len(arrivals_with_gap)} arrival(s) beyond "
                            f"gap_dist_max_km={self.gap_dist_max_km}km "
                            f"({station_count_before_gap} station(s) before gap): {', '.join(gap_stations)}"
                        )

                # add this new origin to catalog and set it as preferred
                # Remap arrivals in orig2 onto the picks of e, the event that
                # is emitted (event2 is a copy: same pick ids, plus the
                # reserve-consolidated picks, cloned into e with their id).
                self._remap_arrivals_to_existing_picks(orig2, event2, e)

                # Pass 3: if MAD outliers remain in Pass 2 result, relocate without them.
                # NLL may assign low time_weight to picks that survived inter-pass cleanup;
                # a cosmetic zeroing would not fix the location, so we re-run NLL.
                #
                # Arrivals outside every zone polygon are also removed here: the
                # inter-pass cleanup keeps them (pass-1 geometry is unreliable),
                # so this is where picks of a foreign event merged into the
                # cluster are caught, with the reliable pass-2 geometry.
                mad_outliers_pass2 = self._detect_mad_outliers(event2, orig2)
                # Residual-MAD outliers: two-source clusters hidden by a mixed
                # NLL fit (time_weight stays normal on both groups, so the
                # weight-based filter above finds nothing). The pass-2
                # residuals expose the split: the minority group is offset by
                # seconds. Feed them to the same pass-3 machine below.
                # Arrivals already flagged by the time_weight MAD (typically the
                # null-weight ones) are not counted twice.
                residual_outliers_pass2 = [
                    a
                    for a in self._detect_residual_outliers(event2, orig2)
                    if a not in mad_outliers_pass2
                ]
                polygon_outliers_pass2 = []
                if (
                    self.use_pick_zone
                    and self.zones
                    and self.enable_cleanup_pick_zone
                    and zone is not None
                    and len(zone) > 0
                    and len(zone.picks_delimiter)
                ):
                    polygon_outliers_pass2 = [
                        a
                        for a in self._detect_polygon_outliers(
                            list(event2.picks) + list(e.picks),
                            orig2,
                            zone,
                            self.min_score_threshold_pick_zone,
                        )
                        if a not in mad_outliers_pass2 and a not in residual_outliers_pass2
                    ]
                # Pass-2 geometry is the reliable one: automatic arrivals
                # beyond a gap_dist_max_km gap are rejected for good. The
                # pass-1 gap zeroing is only provisional (use_deactivated_arrivals
                # lets pass 2 re-evaluate it), and the check above is skipped
                # as soon as one manual pick is present. Unlike it, this one
                # only targets automatic arrivals, so mixed events are covered.
                gap_outliers_pass2 = []
                if self.gap_dist_max_km is not None:
                    already_flagged = (
                        mad_outliers_pass2
                        + polygon_outliers_pass2
                        + residual_outliers_pass2
                    )
                    gap_outliers_pass2 = [
                        a
                        for a in get_arrival_with_distance_gap_greater_than(
                            event2, self.gap_dist_max_km
                        )
                        if a not in already_flagged
                    ]
                    if gap_outliers_pass2:
                        logger.info(
                            f"Pass 2 gap_dist_max_km={self.gap_dist_max_km}km: "
                            f"{len(gap_outliers_pass2)} automatic arrival(s) beyond the gap "
                            f"flagged for removal before pass 3"
                        )
                outliers_pass2 = (
                    mad_outliers_pass2
                    + polygon_outliers_pass2
                    + gap_outliers_pass2
                    + residual_outliers_pass2
                )
                if outliers_pass2:
                    outlier_pick_ids = {a.pick_id for a in outliers_pass2}
                    picks3 = [p for p in event2.picks if p.resource_id not in outlier_pick_ids]
                    # M39 measurement: reserve-consolidated picks removed
                    # before pass 3 (never happened while their clone had a
                    # fresh id). Grep "Pass 3 reserve outliers".
                    reserve_removed = [
                        p for p in event2.picks
                        if p.resource_id in outlier_pick_ids
                        and _reserve_pick_comment(p) is not None
                    ]
                    if reserve_removed:
                        logger.info(
                            f"Pass 3 reserve outliers: {len(reserve_removed)} "
                            f"reserve-consolidated pick(s) removed: "
                            + ", ".join(
                                f"{p.waveform_id.get_seed_string()} {p.phase_hint}"
                                for p in reserve_removed
                            )
                        )
                    # Outliers NLL actually used in pass 2 (non-null weight).
                    # When there is none, pass 3 relocates with the same
                    # effective data: logged to measure how often that happens.
                    n_used_outliers = sum(
                        1
                        for a in outliers_pass2
                        if a.time_weight is not None
                        and not isclose(a.time_weight, 0, abs_tol=time_weight_tolerance)
                    )
                    logger.info(
                        f"Pass 3 (outlier post-filter): {len(outliers_pass2)} outlier(s) removed "
                        f"({len(mad_outliers_pass2)} time_weight MAD, "
                        f"{len(polygon_outliers_pass2)} outside zone polygon after pass 2, "
                        f"{len(residual_outliers_pass2)} time-residual MAD, "
                        f"{len(gap_outliers_pass2)} beyond the pass-2 gap; "
                        f"{n_used_outliers} with a non-null pass-2 weight), "
                        f"{len(picks3)} picks remaining — relaunching NLL."
                    )
                    if len(picks3) >= self.nll_min_phase:
                        event3_tmp = Event(picks=picks3)
                        cat3_tmp = Catalog(events=[event3_tmp])
                        new_nll_obs_file_3 = nll_obs_file + ".3rd_pass"
                        cat3_tmp.write(new_nll_obs_file_3, format="NLLOC_OBS")
                        try:
                            cat3 = self.nll_localisation(
                                new_nll_obs_file_3,
                                picks=picks3,
                                double_pass=self.double_pass,
                                pass_count=1,
                                force_model_id=model_id,
                                force_template=nll_template,
                                force_loc_method=loc_method_used,
                                _pass_label="Pass 3 (MAD post-filter)",
                            )
                        except Exception as ex3:
                            logger.warning(f"Pass 3 relocation failed: {ex3} — keeping Pass 2 result.")
                            cat3 = None
                        if cat3:
                            event2 = cat3.events[0]
                            orig2 = event2.preferred_origin()
                            # The pass-3 origin is a fresh NLL result: it carries
                            # neither the relabel comments nor the deactivation of
                            # the "removed" arrivals that pass 2 received.
                            self._apply_relabel_info(orig2, event2, relabel_dict)
                            self._remap_arrivals_to_existing_picks(orig2, event2, e)
                    else:
                        # Too few consistent picks to relocate. The pass-2 solution
                        # is still valid if it did not use the outliers (they all
                        # had a null time_weight); if it relied on picks judged
                        # outliers, it is not, and there are not enough consistent
                        # picks left to build another one: the event is rejected,
                        # as when pass 2 itself fails.
                        used_outliers = [
                            a
                            for a in outliers_pass2
                            if a.time_weight is not None
                            and not isclose(a.time_weight, 0, abs_tol=time_weight_tolerance)
                        ]
                        if not used_outliers:
                            logger.info(
                                f"Pass 3 skipped: only {len(picks3)} picks remaining "
                                f"(< nll_min_phase={self.nll_min_phase}) — keeping Pass 2 "
                                f"result (none of the outliers was used by it)."
                            )
                        else:
                            logger.warning(
                                f"Rejected: Pass 2 solution relies on {len(used_outliers)} "
                                f"outlier pick(s) and only {len(picks3)} consistent picks "
                                f"remain (< nll_min_phase={self.nll_min_phase})."
                            )
                            e.event_type = "not existing"
                            if not self.keep_not_existing_event:
                                return _abort_localization(Catalog())

                e.origins.append(orig2)
                e.preferred_origin_id = orig2.resource_id

                # Detect pass 2 degradation: warn always, optionally revert to pass 1
                if self.pass2_degradation_factor is not None:
                    rms1 = o.quality.standard_error if (o and o.quality) else None
                    rms2 = orig2.quality.standard_error if (orig2 and orig2.quality) else None
                    if rms1 is not None and rms2 is not None and rms1 > 0:
                        if rms2 > rms1 * self.pass2_degradation_factor:
                            if self.pass2_fallback:
                                logger.warning(
                                    f"Pass 2 degradation detected: RMS pass1={rms1:.3f}s, "
                                    f"RMS pass2={rms2:.3f}s (factor={rms2/rms1:.1f} > "
                                    f"{self.pass2_degradation_factor}). "
                                    f"Reverting to pass 1 as preferred origin and removing pass 2 origin."
                                )
                                e.preferred_origin_id = o.resource_id
                                e.origins.remove(orig2)
                            else:
                                logger.warning(
                                    f"Pass 2 degradation detected: RMS pass1={rms1:.3f}s, "
                                    f"RMS pass2={rms2:.3f}s (factor={rms2/rms1:.1f} > "
                                    f"{self.pass2_degradation_factor}). "
                                    f"Keeping pass 2 as preferred origin (pass2_fallback=False)."
                                )
                        else:
                            logger.debug(
                                f"Pass 2 OK: RMS pass1={rms1:.3f}s, RMS pass2={rms2:.3f}s "
                                f"(factor={rms2/rms1:.1f})"
                            )
            else:
                # can't relocate: set it to "not existing"
                logger.warning("Localization failed: Pass 2 relocation unsuccessful")
                e.event_type = "not existing"
                if not self.keep_not_existing_event:
                    # do not keep "not existing" event
                    return _abort_localization(Catalog())

        else:
            # pass_count > 0
            pass

        # if there is only one origin, set it to the preferred
        if len(e.origins) == 1:
            e.preferred_origin_id = e.origins[0].resource_id

        # add preloc origin to event at the end
        if preloc_origin and self.double_pass and pass_count == 0:
            # Remap preloc arrivals to existing picks in e, or add missing picks
            self._remap_arrivals_to_picks(preloc_origin, preloc_picks_list, e)
            e.origins.append(preloc_origin)

        e = deduplicate_picks(e)

        # Top-level call only: the preferred origin is now final.
        if pass_count == 0:
            if self.keep_scat:
                final_origin = e.preferred_origin()
                final_tmp_dir = self._origin_tmp_dirs.get(
                    final_origin.resource_id.id if final_origin else None
                )
                if final_tmp_dir is not None:
                    self._make_scatter_file(final_tmp_dir, final_origin)
            self._origin_tmp_dirs.clear()
        return cat

    def _make_scatter_file(self, tmp_path: str, origin: Origin) -> None:
        """Run scat2latlon on the NLLoc output of the retained origin.

        The scatter file is named after the origin (time, lat, lon) and
        recorded in self.scat_files / self.scat_file.
        """
        # scat2latlon <decim_factor> <output_dir> <hyp_file_list>
        cmde_args = [
            self.scat2latlon_bin,
            str(self.scat_decim),
            tmp_path,
            f"{tmp_path}/last",
        ]
        logger.debug(" ".join(map(str, cmde_args)))
        try:
            safe_subprocess_run(cmde_args)
        except Exception as e:
            logger.warning(f"scat2latlon failed to run: {e}")

        scat_path = os.path.join(tmp_path, "last.hyp.scat.xyz")
        if not os.path.exists(scat_path):
            logger.warning(f"scat2latlon did not produce expected output: {scat_path}")
            return
        self.scat_file = scat_path
        logger.debug("nll scat file is %s", self.scat_file)

        t = origin.time
        scat_name = (
            f"{t.year:04d}{t.month:02d}{t.day:02d}{t.hour:02d}{t.minute:02d}"
            f"{t.second:02d}{int(t.microsecond / 1000):03d}"
            f"_{origin.latitude:.4f}_{origin.longitude:.4f}"
        )
        self.scat_files.append((scat_path, scat_name))

    def _compute_ps_ratio(self, event, origin) -> tuple:
        """Compute the weighted PS ratio (stations with both P and S / total stations).

        Stations with both P and S count 1.0, except when the S pick was
        consolidated from the reserve pool: they count reserve_ps_count_weight.
        The weighted value feeds min_station_with_P_and_S, min_ps_ratio and
        the "no P+S station at all" sentinel (== 0).

        Returns (ps_with_both, total_stations, ps_ratio, n_reserve_stations).
        """
        station_phases, reserve_s_stations = _station_phase_sets_with_reserve(
            event, origin.arrivals, self.reserve_ps_count_weight
        )

        total_stations = len(station_phases)
        n_reserve = 0
        ps_with_both = 0.0
        for station_code, phases in station_phases.items():
            if "P" in phases and "S" in phases:
                if station_code in reserve_s_stations:
                    ps_with_both += reserve_s_stations[station_code]
                    n_reserve += 1
                else:
                    ps_with_both += 1.0
        ps_ratio = ps_with_both / total_stations if total_stations > 0 else 0.0
        return ps_with_both, total_stations, ps_ratio, n_reserve

    def _ps_native_count(self, event, origin) -> int:
        """Number of P+S stations whose S pick was NOT consolidated."""
        station_phases, reserve_s_stations = _station_phase_sets_with_reserve(
            event, origin.arrivals, self.reserve_ps_count_weight
        )
        return sum(
            1 for station_code, phases in station_phases.items()
            if "P" in phases and "S" in phases and station_code not in reserve_s_stations
        )

    @staticmethod
    def _wilson_high(n_ps: int, n: int, z: float) -> float:
        """Wilson score interval upper bound.
        Used to test if observed ps_ratio is statistically below threshold.
        """
        if n <= 0:
            return 1.0
        p = min(n_ps / n, 1.0)
        denom = 1 + z ** 2 / n
        center = p + z ** 2 / (2 * n)
        margin = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
        return (center + margin) / denom

    def _ps_ratio_ok(self, ps_with_both: int, ps_total: int) -> bool:
        """Return True if ps_ratio passes the configured threshold (disabled → always True).

        Uses the Wilson upper-bound test when min_ps_ratio_wilson_z is set,
        otherwise applies a fixed threshold on ps_with_both / ps_total.
        """
        if self.min_ps_ratio is None:
            return True
        if self.min_ps_ratio_wilson_z is not None:
            return self._wilson_high(ps_with_both, ps_total, self.min_ps_ratio_wilson_z) >= self.min_ps_ratio
        ratio = ps_with_both / ps_total if ps_total > 0 else 0.0
        return ratio >= self.min_ps_ratio

    def get_catalog_from_results(self, cat_results: List[Catalog]) -> Catalog:
        """Compute attributes and filter events from catalogs"""
        final_catalog = Catalog()
        all_event_ids_seen: set = set()
        accepted_event_ids: set = set()
        rejection_reason_by_event_id: dict = {}
        for cat in cat_results:
            if not cat or not cat.events:
                logger.debug("Empty catalog or missing events, skipping.")
                continue

            # Each catalog is expected to have exactly one event
            e = cat.events[0]
            o = e.preferred_origin()

            # Extract event_ids from picks (stored in creation_info.author)
            event_ids_in_picks = sorted(set(
                p.creation_info.author.split("/")[-1]
                for p in e.picks
                if p.creation_info and p.creation_info.author
            ))
            all_event_ids_seen.update(event_ids_in_picks)
            event_ids_str = f" [{', '.join(event_ids_in_picks)}]" if event_ids_in_picks else ""

            # Compute quality attributes
            o.quality.used_station_count = self.get_used_station_count(e, o)
            o.quality.used_phase_count = self.get_used_phase_count(e, o)
            ps_with_both, ps_total, ps_ratio, n_reserve = self._compute_ps_ratio(e, o)
            o.quality.ps_station_count = ps_with_both

            # Reserve traceability: mirror the reserve_consolidated pick
            # comments onto the final origin arrivals (single site covering
            # pass 2, pass 3 and the pass-1 fallback), and record the
            # native/reserve decomposition as an event comment (serialized
            # in QuakeML, unlike custom origin.quality attributes).
            if n_reserve:
                for arrival in o.arrivals:
                    pick = next(
                        (p for p in e.picks if p.resource_id == arrival.pick_id),
                        None,
                    )
                    if pick is None:
                        continue
                    info = _reserve_pick_comment(pick)
                    if info is None:
                        continue
                    if not any(
                        isinstance(c.text, str)
                        and RESERVE_CONSOLIDATED_KEY in c.text
                        for c in arrival.comments
                    ):
                        arrival.comments.append(Comment(text=json.dumps(info)))
                n_native = self._ps_native_count(e, o)
                e.comments.append(Comment(text=json.dumps({
                    "reserve_ps": {
                        "native": n_native,
                        "reserve": n_reserve,
                        "weighted": round(ps_with_both, 3),
                    }
                })))

            # Gather all criteria values upfront for consolidated logging
            closest_km = get_closest_station_dist_km(e) if self.closest_station_dist_km is not None else None
            station_score = self.get_origin_station_score(e, o)
            ps_str = f"ps={ps_with_both:g}/{ps_total}({ps_ratio:.2f})"
            if n_reserve:
                ps_str += f"(native={self._ps_native_count(e, o)}, reserve={n_reserve})"
            closest_str = f"closest={closest_km:.1f}km" if closest_km is not None else "closest=N/A"
            cluster_stability_str = ""
            cluster_stability = None
            nll_obs_file = None
            for _c in e.comments:
                try:
                    _meta = json.loads(_c.text)
                except (ValueError, TypeError):
                    continue
                if "cluster_stability" in _meta:
                    cluster_stability = float(_meta["cluster_stability"])
                    cluster_stability_str = f" | stability={cluster_stability:.3f}"
                if "nll_obs_file" in _meta:
                    nll_obs_file = _meta["nll_obs_file"]
            obs_file_str = f" [{nll_obs_file}]" if nll_obs_file else ""

            def _record_rejection(reason: str) -> None:
                tagged = f"{reason}{obs_file_str}" if obs_file_str else reason
                for eid in event_ids_in_picks:
                    rejection_reason_by_event_id[eid] = tagged

            summary = (
                f"score={station_score}/{self.min_station_score} | "
                f"phases={o.quality.used_phase_count} | "
                f"stations={o.quality.used_station_count} | "
                f"{ps_str} | "
                f"{closest_str}"
                f"{cluster_stability_str}"
                f"{obs_file_str}"
                f"{event_ids_str}"
            )

            # reject event if closest station after final relocation is too far
            if self.closest_station_dist_km is not None and closest_km is not None and closest_km > self.closest_station_dist_km:
                if event_ids_in_picks:
                    logger.warning(
                        f"Passed (override) | {summary} | "
                        f"reason: closest={closest_km:.1f}km > {self.closest_station_dist_km}km, "
                        f"overridden by known event_id support — next filters still apply"
                    )
                else:
                    reason = f"closest={closest_km:.1f}km > {self.closest_station_dist_km}km"
                    logger.warning(f"Rejected | {summary} | reason: {reason}")
                    _record_rejection(reason)
                    continue

            if self.min_station_score is not None:
                if station_score < self.min_station_score:
                    if event_ids_in_picks:
                        logger.warning(
                            f"Passed (override) | {summary} | "
                            f"reason: score < {self.min_station_score}, "
                            f"overridden by known event_id support — next filters still apply"
                        )
                    else:
                        reason = f"score < {self.min_station_score}"
                        logger.warning(f"Rejected | {summary} | reason: {reason}")
                        _record_rejection(reason)
                        continue

            # Pass 0 preloc failed (MAD filter skipped) AND no P+S station at
            # all: two cumulated weakness hints. The P-only low-RMS tolerance
            # below (p_only_max_rms) is not trusted for such an event: with a
            # handful of P phases a low RMS proves nothing. Batch only: the
            # relocate path does not go through this accept/reject loop.
            if ps_with_both == 0 and self._origin_pass0_failed(o):
                if event_ids_in_picks:
                    logger.warning(
                        f"Passed (override) | {summary} | "
                        f"reason: pass 0 preloc failed and no P+S station, "
                        f"overridden by known event_id support — next filters still apply"
                    )
                else:
                    reason = "pass 0 preloc failed and no P+S station"
                    logger.warning(f"Rejected | {summary} | reason: {reason}")
                    _record_rejection(reason)
                    continue

            accepted_with_warning = False
            if self.min_station_with_P_and_S and ps_with_both < self.min_station_with_P_and_S:
                # Mirror the pre-NLL overrides in Clusterize._check_pre_nll_filter():
                # a cluster stable/well-scored enough pre-NLL can still clear this
                # check post-NLL even with few dual-phase stations, e.g. after
                # NLL zeroes out several arrivals and leaves the event otherwise
                # well constrained (high station_score, high cluster stability).
                # Require at least one true P+S station though: with zero, the
                # location has no local depth/distance constraint at all and the
                # override tends to wave through garbage (RMS in the tens of
                # seconds) rather than genuine small events pre-NLL misjudged.
                # A P-only event can still be genuine (well-distributed P
                # stations pin the epicenter, only depth is unconstrained):
                # accept it on a low NLL RMS alone, which garbage locations
                # do not reach.
                # ps_with_both is a weighted count (reserve-completed P+S
                # stations count ps_count_weight, not 1.0): compare to 0,
                # not < 1, so a reserve-completed station is not mistaken
                # for "no P+S station at all" (it does provide a local
                # depth/distance constraint).
                if ps_with_both == 0:
                    rms = o.quality.standard_error if o.quality else None
                    # The low-RMS override is only trustworthy for a genuinely
                    # P-only event (no S phase at any station). A mixed event
                    # (P and S phases but no station holding both) has no local
                    # depth/distance constraint either, and its low RMS is
                    # typically manufactured by the pass-3 MAD filter
                    # amputating the incoherent picks — waving those through on
                    # RMS alone is how teleseism-train ghosts get accepted
                    # (2022-07-24 window, sihex2022BeSTFjA_EQ: ghost accepted
                    # with ps=0/11, 3 P + 8 S, RMS 0.52 s). Catalog-anchored
                    # events keep the historical behavior (known event_id
                    # support), like every other override in this loop.
                    station_phases, _reserve_s = _station_phase_sets_with_reserve(
                        e, o.arrivals, self.reserve_ps_count_weight
                    )
                    n_s_stations = sum(
                        1 for phases in station_phases.values() if "S" in phases
                    )
                    rms_ok = (
                        self.p_only_max_rms is not None
                        and rms is not None
                        and rms < self.p_only_max_rms
                    )
                    if (n_s_stations == 0 or event_ids_in_picks) and rms_ok:
                        logger.warning(
                            f"Passed (override) | {summary} | "
                            f"reason: no P+S station, overridden by NLL "
                            f"RMS={rms:.3f}s < {self.p_only_max_rms}s "
                            f"— next filters still apply"
                        )
                    elif (
                        n_s_stations > 0
                        and not event_ids_in_picks
                        and rms_ok
                        and self.ps0_mixed_min_stability > 0.0
                        and cluster_stability is not None
                        and cluster_stability >= self.ps0_mixed_min_stability
                        and self.min_station_with_P_and_S_score_override > 0.0
                        and station_score >= self.min_station_with_P_and_S_score_override
                    ):
                        # Mixed ps=0 event rescued by size + cluster coherence:
                        # enough P-equivalent stations to pin the epicenter and
                        # a dense enough clustering graph for the picks to be a
                        # single wavefront. RMS alone is not trusted here (the
                        # pass-3 MAD filter can manufacture it); the score and
                        # stability conditions are what separate the real mixed
                        # ps=0 events from the teleseism-train ghosts (bench
                        # evidence in ClusterConfig.ps0_mixed_min_stability).
                        logger.warning(
                            f"Passed (override) | {summary} | "
                            f"reason: mixed ps=0, overridden by score "
                            f"({station_score:g} >= {self.min_station_with_P_and_S_score_override}) "
                            f"and stability ({cluster_stability:.3f} >= "
                            f"{self.ps0_mixed_min_stability}) "
                            f"— next filters still apply"
                        )
                    else:
                        if n_s_stations > 0:
                            reason = (
                                f"stations with P and S ({ps_with_both}) < "
                                f"{self.min_station_with_P_and_S} (no P+S station "
                                f"at all but {n_s_stations} station(s) with S "
                                f"phases: p_only_max_rms override reserved for "
                                f"truly P-only events)"
                            )
                            if (
                                self.ps0_mixed_min_stability > 0.0
                                and not event_ids_in_picks
                            ):
                                reason += (
                                    f"; mixed ps=0 override needs score >= "
                                    f"{self.min_station_with_P_and_S_score_override} "
                                    f"and stability >= {self.ps0_mixed_min_stability}"
                                )
                        else:
                            reason = (
                                f"stations with P and S ({ps_with_both}) < "
                                f"{self.min_station_with_P_and_S} (no P+S station at all, "
                                f"RMS={rms} >= {self.p_only_max_rms}s)"
                            )
                        logger.warning(f"Rejected | {summary} | reason: {reason}")
                        _record_rejection(reason)
                        continue
                elif (
                    self.min_station_with_P_and_S_stability_override > 0.0
                    and cluster_stability is not None
                    and cluster_stability >= self.min_station_with_P_and_S_stability_override
                ):
                    logger.warning(
                        f"Passed (override) | {summary} | "
                        f"reason: too few P+S stations, overridden by stability "
                        f"(stability >= {self.min_station_with_P_and_S_stability_override}) "
                        f"— next filters still apply"
                    )
                elif (
                    self.min_station_with_P_and_S_score_override > 0.0
                    and station_score >= self.min_station_with_P_and_S_score_override
                ):
                    logger.warning(
                        f"Passed (override) | {summary} | "
                        f"reason: too few P+S stations, overridden by score "
                        f"(station_score >= {self.min_station_with_P_and_S_score_override}) "
                        f"— next filters still apply"
                    )
                elif event_ids_in_picks:
                    logger.warning(
                        f"Passed (override) | {summary} | "
                        f"reason: too few P+S stations, overridden by known event_id support "
                        f"— next filters still apply"
                    )
                    accepted_with_warning = True
                else:
                    reason = (
                        f"stations with P and S ({ps_with_both}) < "
                        f"{self.min_station_with_P_and_S}"
                    )
                    logger.warning(f"Rejected | {summary} | reason: {reason}")
                    _record_rejection(reason)
                    continue

            if not self._ps_ratio_ok(ps_with_both, ps_total):
                if event_ids_in_picks:
                    logger.warning(
                        f"Accepted | {summary} | "
                        f"reason: low ps_ratio overridden by known event_id support"
                    )
                    accepted_with_warning = True
                else:
                    reason = f"ps_ratio={ps_ratio:.2f} < {self.min_ps_ratio}"
                    logger.warning(f"Rejected | {summary} | reason: {reason}")
                    _record_rejection(reason)
                    continue

            # Small events (few stations) must also have a low NLL RMS: with
            # 3-4 stations a combination of noise picks still fits, but with
            # a larger RMS than a real event. Note: with the EDT methods the
            # NLL "RMS" is sqrt(origin-time variance), not a residual RMS.
            if self.small_event_max_rms is not None and (
                o.quality.used_station_count <= self.small_event_max_station_count
            ):
                rms = o.quality.standard_error if o.quality else None
                if rms is None or rms > self.small_event_max_rms:
                    if event_ids_in_picks:
                        logger.warning(
                            f"Accepted | {summary} | "
                            f"reason: small event RMS={rms} > {self.small_event_max_rms}s "
                            f"overridden by known event_id support"
                        )
                        accepted_with_warning = True
                    else:
                        reason = (
                            f"small event ({o.quality.used_station_count} stations "
                            f"<= {self.small_event_max_station_count}) "
                            f"RMS={rms} > {self.small_event_max_rms}s"
                        )
                        logger.warning(f"Rejected | {summary} | reason: {reason}")
                        _record_rejection(reason)
                        continue

            if not accepted_with_warning:
                logger.info(f"Accepted | {summary}")
            accepted_event_ids.update(event_ids_in_picks)
            final_catalog += cat

        # sort events by time
        final_catalog.events = sorted(
            final_catalog.events, key=lambda e: e.preferred_origin().time
        )
        logger.info(f"Total accepted events: {len(final_catalog)}")

        # Report known event_ids that did not make it into the final catalog,
        # each with the reason of the last rejection recorded for it above.
        lost_event_ids = all_event_ids_seen - accepted_event_ids
        if lost_event_ids:
            for eid in sorted(lost_event_ids):
                reason = rejection_reason_by_event_id.get(eid, "no candidate cluster reached NLL")
                logger.warning(f"Known event_id lost | {eid} | reason: {reason}")

        return final_catalog

    def get_localisations_from_nllobs_dir(
        self, OBS_PATH: str, picks: List[Pick] = None, append: bool = True,
        reserve_picks: List[Phase] = None,
    ) -> Catalog:
        """nll localisation and export to quakeml

        warning : network and channel are lost since they are not used by nll
        use Phase() to get them back.

        Args:
            OBS_PATH (string): directory where are the nll obs files
            append (bool, optional): append new origin to self.catalog. Defaults to True.
            reserve_picks (list, optional): reserve S-band pool for the current
                window, threaded to each event localization. Accepted candidates
                are consumed in place (single use per window); those an event
                does not keep, or of an event rejected by the post-NLL gate,
                are given back to the pool. Those of accepted events are
                recorded in self.reserve_consumed.

        Returns:
            Catalog: returns a catalog of all computed origins
        """
        fallback_loc_method = "GAU_ANALYTIC"  # "EDT_OT_WT_ML"
        obs_files_pattern = os.path.join(OBS_PATH, "cluster-*.obs")
        logger.debug(f"Localization of {obs_files_pattern}")

        cat_results = []
        # Reserve candidates consumed per localized event, keyed by id(event):
        # released if the post-NLL gate rejects the event, committed to
        # self.reserve_consumed if it is accepted.
        reserve_consumed_by_event: dict = {}

        nll_obs_files = sorted(glob.glob(obs_files_pattern), key=sort_by_cluster_file)
        n_total = len(nll_obs_files)
        for i, nll_obs_file in enumerate(nll_obs_files):
            picks_set = picks[i] if picks and i < len(picks) else None
            logger.info(f"--- Event #{i + 1}/{n_total} [{os.path.basename(nll_obs_file)}] ---")
            pool_before = list(reserve_picks) if reserve_picks else []

            try:
                cat = self.nll_localisation(
                    nll_obs_file, picks=picks_set, double_pass=self.double_pass,
                    reserve_picks=reserve_picks,
                )
            except FileNotFoundError as e:
                logger.error(f"{e} - skipping {nll_obs_file}")
                cat = None
            except LocalizationError as e:
                logger.warning(
                    f"{e} - trying with {fallback_loc_method} for {nll_obs_file}"
                )
                try:
                    cat = self.nll_localisation(
                        nll_obs_file,
                        picks=picks_set,
                        double_pass=self.double_pass,
                        force_loc_method=fallback_loc_method,
                        reserve_picks=reserve_picks,
                    )
                    logger.info(
                        f"Localization succeeded with {fallback_loc_method} for {nll_obs_file}"
                    )
                except Exception as e:
                    logger.error(
                        f"Localization failed even with {fallback_loc_method}: {e}"
                    )
                    cat = None
            except Exception as e:
                logger.exception(
                    f"Unexpected localization error for {nll_obs_file}: {e}"
                )
                cat = None

            # Reserve candidates consumed by this event (identity diff: Phase
            # __eq__ ignores proba/channel). Give back those it did not keep.
            if pool_before:
                remaining = {id(ph) for ph in reserve_picks}
                consumed = [ph for ph in pool_before if id(ph) not in remaining]
                consumed = self._release_unused_reserve_picks(
                    cat, consumed, reserve_picks
                )
                if consumed and cat and cat.events:
                    reserve_consumed_by_event[id(cat.events[0])] = consumed

            if not cat:
                logger.debug(f"No loc obtained for {nll_obs_file} :/")
                continue

            # Inject cluster stability from sidecar .meta file into the event comment
            meta_file = nll_obs_file.replace(".obs", ".meta")
            if os.path.exists(meta_file):
                try:
                    with open(meta_file) as _mf:
                        _meta = json.load(_mf)
                    for _e in cat.events:
                        _e.comments.append(Comment(text=json.dumps(_meta)))
                except Exception as e:
                    logger.warning(
                        f"Failed to inject meta file {meta_file} into event comments: {e}",
                        exc_info=True,
                    )

            # Tag each event with its source obs file so later accept/reject
            # log lines can be traced back to the "--- Event #i/n [...] ---"
            # and "--- cluster i [...] ---" lines that produced it.
            for _e in cat.events:
                _e.comments.append(Comment(
                    text=json.dumps({"nll_obs_file": os.path.basename(nll_obs_file)})
                ))

            cat_results.append(cat)

        logger.info(f"--- Accept/reject summary ({len(cat_results)} localized event(s)) ---")
        mycatalog = self.get_catalog_from_results(cat_results)

        # Reserve picks: commit those of accepted events, release those of
        # rejected ones (back into the rolling pool for the next window).
        if reserve_consumed_by_event:
            accepted = {id(ev) for ev in mycatalog.events}
            for event_key, consumed in reserve_consumed_by_event.items():
                if event_key in accepted:
                    self._commit_reserve_consumed(consumed)
                else:
                    reserve_picks.extend(consumed)
                    logger.info(
                        f"Reserve consolidation: {len(consumed)} S pick(s) "
                        f"released (event rejected by the post-NLL gate)."
                    )

        if append:
            self.catalog += mycatalog

        return mycatalog

    @staticmethod
    def _remap_arrivals_to_picks(
        origin: Origin,
        source_picks: List[Pick],
        target_event: Event,
        update_phase_hint: bool = False,
    ) -> None:
        """
        Remap arrivals in origin to reference picks in target_event, or add missing picks.

        For each arrival in origin:
        - If a matching pick exists in target_event (by station, time), remap to it
        - If no matching pick exists, add a clone of the source pick to target_event

        Args:
            origin: The origin whose arrivals need to be remapped
            source_picks: The list of picks that arrivals currently reference
            target_event: The event containing the picks that arrivals should reference
            update_phase_hint: If True, update target pick phase_hint when source has
                a more specific phase (e.g., Pg > P). Used for second pass relabeling.
        """
        # Build a lookup table from target picks: (station, time) -> target_pick
        # Note: We don't include phase in the key because relabeling may change it
        target_pick_map = {}
        for pick in target_event.picks:
            if pick.waveform_id is None:
                continue
            key = (
                pick.waveform_id.get_seed_string(),
                round(pick.time.timestamp, 6),
            )
            target_pick_map[key] = pick

        # Build a lookup table from source picks: pick_id -> (key, pick)
        source_pick_map = {}
        for pick in source_picks:
            if pick.waveform_id is None:
                continue
            key = (
                pick.waveform_id.get_seed_string(),
                round(pick.time.timestamp, 6),
            )
            source_pick_map[pick.resource_id.id] = (key, pick)

        # Remap each arrival
        for arrival in origin.arrivals:
            if arrival.pick_id is None:
                continue

            source_pick_id = arrival.pick_id.id
            if source_pick_id not in source_pick_map:
                logger.warning(
                    f"Arrival {arrival.resource_id} references unknown pick {source_pick_id}"
                )
                continue

            key, source_pick = source_pick_map[source_pick_id]
            if key in target_pick_map:
                target_pick = target_pick_map[key]
                arrival.pick_id = target_pick.resource_id
                # Update target pick phase_hint ONLY if requested and source has
                # a more specific phase (e.g., source has Pg/Sg from relabeling,
                # target has generic P/S)
                if (
                    update_phase_hint
                    and source_pick.phase_hint != target_pick.phase_hint
                    and len(source_pick.phase_hint) > len(target_pick.phase_hint)
                ):
                    target_pick.phase_hint = source_pick.phase_hint
            else:
                # No matching pick found (a reserve-consolidated pick, added
                # to the copy between passes 1 and 2): clone it with its own
                # id. The pass-3 filters look picks up in the source event by
                # arrival.pick_id; a fresh id made them miss it, so a flagged
                # reserve pick was never removed before pass 3 (M39). The id
                # cannot collide: reserve picks get a new uuid in to_pick().
                cloned_pick = copy.deepcopy(source_pick)
                target_event.picks.append(cloned_pick)
                target_pick_map[key] = cloned_pick
                arrival.pick_id = cloned_pick.resource_id
                logger.debug(
                    "Cloned missing pick %s into target event for %s",
                    source_pick_id,
                    key,
                )


    def _apply_relabel_info(self, origin: Origin, event: Event, relabel_dict: dict) -> None:
        """Copy the relabel comments of relabel_dict onto the arrivals of origin.

        1. add the relabel comment of each arrival listed in relabel_dict;
        2. deactivate (time_weight = 0) the arrivals whose action is
           "removed: already set" (not "ignored: already set (holder removed)",
           a conflicting pick kept because its holder was removed).

        Arrivals are matched through event.picks, so this must run while the
        arrivals still reference event's own picks (before the remap onto the
        picks of the first-pass event). Must be applied to every origin
        produced by NLL after the cleanup (pass 2 and pass 3).
        """
        if not (self.enable_cleanup_pick_zone and relabel_dict):
            return
        for arrival in origin.arrivals:
            pick = next(
                (p for p in event.picks if p.resource_id == arrival.pick_id), None
            )
            if pick is None:
                continue
            key = f"{pick.waveform_id.get_seed_string()}-{arrival.phase}-{pick.time}"
            if key in relabel_dict:
                arrival.comments.append(copy.deepcopy(relabel_dict[key]))
                info = json.loads(relabel_dict[key].text)
                # Exact match: "ignored: already set (holder removed)" also
                # contains "removed" but marks a pick deliberately kept.
                if info["relabel"]["action"] == "removed: already set":
                    arrival.time_weight = 0

    @staticmethod
    def _remap_arrivals_to_existing_picks(
        origin: Origin, source_event: Event, target_event: Event
    ) -> None:
        """
        Remap arrivals in origin to reference picks in target_event instead of source_event.

        Wrapper around _remap_arrivals_to_picks that extracts picks from source_event
        and enables phase_hint updates for second pass relabeling.

        Args:
            origin: The origin whose arrivals need to be remapped
            source_event: The event containing the picks that arrivals currently reference
            target_event: The event containing the picks that arrivals should reference
        """
        NllLoc._remap_arrivals_to_picks(
            origin, source_event.picks, target_event, update_phase_hint=True
        )

    def unset_arrival_gap_dist_km(self, event: Event, gap_dist_max_km) -> Event:
        """Unset arrival with gap in distance > dist_max

        Args:
            event (Event): event to work on

        Returns:
            Event: modified event with arrival time_weight set to 0 if gap_dist_max_km >= gap_dist_max_km
        """
        if gap_dist_max_km is None:
            logger.info("No gap_dist_max_km defined. Skip unset arrival.")
            return event

        arrivals_to_unset = get_arrival_with_distance_gap_greater_than(
            event, gap_dist_max_km
        )
        logger.info(
            f"Unset arrival time_weight due to gap_dist_max_km >= {gap_dist_max_km} km: {len(arrivals_to_unset)} arrivals."
        )

        for a in arrivals_to_unset:
            pick = get_pick_from_arrival(event, a)
            if pick is None:
                logger.error(f"Can't find pick for arrival {a.pick_id}")
                continue

            logger.debug(
                f"Unset arrival time_weight due to gap_dist_max_km >= ({gap_dist_max_km} km): "
                f"{pick.waveform_id.get_seed_string()} {a.phase} {pick.time}"
            )

            # find the corresponding arrival and set the weight to 0
            for arrival in event.preferred_origin().arrivals:
                if arrival.pick_id == pick.resource_id:
                    arrival.time_weight = 0
                    break

        return event

    def cleanup_pick_phase(self, event: Event) -> Event:
        """
        Remove picks/arrivals

        Remove picks/arrivals with:
            - time weight set to 0
            - abnormally low time_weight (MAD-based outlier detection, if enabled)
            - bad residual
            - duplicated phases (remove the one with highest residual)
            - distance > dist_km_cutoff (if defined)

        Keep (forced):
            - pick with evaluation_mode set "manual" if keep_manual_picks is True
            - bypass relabel steps

        MAD outlier detection (if enable_time_weight_outlier_filter=True):
            - Computes median and MAD of time_weight values
            - Removes picks with time_weight < median - k*MAD
            - Only applied if number of picks >= time_weight_outlier_min_picks

        Update "used_station_count" and "used_phase_count" in origin quality.

        Args:
            event (Event): event to work on

        Returns:
            Event: modified event

        """
        orig = event.preferred_origin()
        pick_to_delete = []
        arrival_to_delete = []
        
        # Detect time_weight outliers using MAD (Median Absolute Deviation)
        mad_outliers = self._detect_mad_outliers(event, orig)
        arrival_to_delete.extend(mad_outliers)
        for _a in mad_outliers:
            _p = get_pick_from_arrival(event, _a)
            if _p is not None and _p not in pick_to_delete:
                pick_to_delete.append(_p)
        for arrival in orig.arrivals:
            pick = next(
                (p for p in event.picks if p.resource_id == arrival.pick_id), None
            )
            if pick is None:
                logger.error(f"Can't find pick for arrival {arrival.pick_id}")
                continue

            if self.keep_manual_picks and pick.evaluation_mode == "manual":
                continue

            if "P" in arrival.phase.upper():
                time_residual_threshold = self.P_time_residual_threshold
            elif "S" in arrival.phase.upper():
                time_residual_threshold = self.S_time_residual_threshold
            else:
                logger.warning(f"cleanup_pick_phase: unknown phase {arrival.phase}")
                time_residual_threshold = None

            # A missing residual or weight (external arrivals) cannot be judged:
            # such an arrival is not removed on that criterion.
            bad_time_residual = (
                False
                if not time_residual_threshold or arrival.time_residual is None
                else (fabs(arrival.time_residual) > time_residual_threshold)
            )

            # arrival.time_weight here comes from the first pass, computed with the
            # generic/preloc velocity model. Only drop zero-weight arrivals when
            # use_deactivated_arrivals is False — otherwise let the second pass
            # (usually run with the correct zone-specific model) re-evaluate them,
            # since a bad residual under the wrong model doesn't mean the arrival
            # is bad under the right one.
            if (
                (
                    not self.use_deactivated_arrivals
                    and arrival.time_weight is not None
                    and isclose(arrival.time_weight, 0, abs_tol=time_weight_tolerance)
                )
                or bad_time_residual
                or (
                    self.dist_km_cutoff is not None
                    and arrival.distance > self.dist_km_cutoff / KM_PER_DEGREE
                )
            ):
                if pick not in pick_to_delete:
                    pick_to_delete.append(pick)
                if arrival not in arrival_to_delete:
                    arrival_to_delete.append(arrival)

        if arrival_to_delete:
            logger.info(
                f"cleanup_pick_phase: removed {len(arrival_to_delete)} arrivals "
                f"(time_weight=0, bad residual, or cutoff)"
            )
            for a in arrival_to_delete:
                p = next((pk for pk in pick_to_delete if pk.resource_id == a.pick_id), None)
                if p:
                    logger.debug(
                        f"  - {p.waveform_id.get_seed_string()} {a.phase} {p.time}"
                    )

        for a in arrival_to_delete:
            if a in orig.arrivals:
                orig.arrivals.remove(a)
        for p in pick_to_delete:
            if p in event.picks:
                event.picks.remove(p)

        # check duplicated picks
        duplicates_removed = 0
        pick_to_delete = []
        arrival_to_delete = []
        comb = combinations(orig.arrivals, 2)
        for a1, a2 in comb:
            p1 = get_pick_from_arrival(event, a1)
            p2 = get_pick_from_arrival(event, a2)
            if p1 is None or p2 is None or p1 == p2:
                continue

            if (
                a1.phase == a2.phase
                and p1.waveform_id.network_code == p2.waveform_id.network_code
                and p1.waveform_id.station_code == p2.waveform_id.station_code
            ):
                # Keep the smallest |residual| (a signed comparison kept -0.9 s
                # over +0.1 s); a missing residual counts as the worst one.
                r1 = fabs(a1.time_residual) if a1.time_residual is not None else float("inf")
                r2 = fabs(a2.time_residual) if a2.time_residual is not None else float("inf")
                if r1 < r2:
                    # remove a2 and p2
                    p = p2
                    a = a2
                else:
                    # remove a1 and p1
                    p = p1
                    a = a1
                logger.debug(
                    f"Duplicated pick detected [{p.waveform_id.get_seed_string()}, {a.phase}, {p.time}]... "
                    f"removing the one with highest residual"
                )
                if p not in pick_to_delete:
                    pick_to_delete.append(p)
                    duplicates_removed += 1
                if a not in arrival_to_delete:
                    arrival_to_delete.append(a)

        if duplicates_removed > 0:
            logger.info(
                f"cleanup_pick_phase: removed {duplicates_removed} duplicated arrivals"
            )

        for a in arrival_to_delete:
            orig.arrivals.remove(a)
        for p in pick_to_delete:
            event.picks.remove(p)

        # update "stations used" with weight > 0
        orig = event.preferred_origin()
        orig.quality.used_station_count = NllLoc.get_used_station_count(event, orig)
        orig.quality.used_phase_count = NllLoc.get_used_phase_count(event, orig)
        return event

    def cleanup_picks_and_relabel_picks(
        self, event: Event, zone: Zone, eval_threshold: float = 0.10
    ) -> Tuple[Event, dict]:
        """
        Cleans up picks and relabels them based on the defined zone and evaluation threshold.

        Parameters:
        -----------
        event : Event
            The seismic event containing picks and arrivals.
        zone : Zone
            The zone containing polygon definitions and sigma value for evaluation.
        eval_threshold : float, optional
            The threshold for evaluation score to determine if a pick should be relabeled or removed (default is 0.10).

        Returns:
        --------
        Tuple[Event, dict]
            A tuple containing the updated event and a dictionary of relabeled picks with their comments.


        List of status:
            * 'relabel': relabel done (ie. no conflicts, score above threshold)
            * 'set by user': already set by user in accordance with the polygon found (do not relabel it)
            * 'score too low': score is too low, nothing done
            * 'ignored: already set': pick is manual, conflicts with an already existing pick, do nothing
            * "removed: already set": pick is automatic, conflicts with an already existing pick, remove it
            * 'ignored: already set (holder removed)': automatic conflicting pick kept
              because the arrival holding the phase is itself removed
        """

        # Minimum distance to epicenter to consider an arrival to be relabeled
        min_distance_to_epicenter = self.min_dist_relabel_deg

        df_polygons = zone.picks_delimiter
        sigma = zone.sigma

        cleaned_by_polygon = 0
        cleaned_by_nll = 0
        cleaned_by_residual = 0
        cleaned_by_cutoff = 0

        arrival_to_delete = []
        pick_to_delete = []

        if df_polygons.empty:
            logger.warning("No polygon defined in zone. Can't cleanup picks.")
        else:
            region_name = df_polygons["region"].unique()[0]

        orig = event.preferred_origin()

        # Fraction of pass-1 arrivals NLLoc kept active (time_weight > 0).
        # When most arrivals were already zeroed out by pass 1 (small/marginal
        # cluster, generic preloc model), the resulting position is fit to too
        # few points to be geometrically trustworthy — RMS alone doesn't catch
        # this, since an under-determined fit can still look "clean". Below
        # this fraction, treat pass-1's (distance, travel-time) pair as too
        # unreliable to justify a cross-family (P<->S) relabel decision.
        _n_arrivals = len(orig.arrivals)
        _n_active = sum(
            1 for a in orig.arrivals
            if a.time_weight is not None
            and not isclose(a.time_weight, 0, abs_tol=time_weight_tolerance)
        )
        pass1_active_fraction = (_n_active / _n_arrivals) if _n_arrivals else 1.0

        # No time_weight MAD filter here (enable_time_weight_outlier_filter):
        # pass-1 weights come from the generic/preloc model, and pass 2 is
        # the one meant to judge low-weight arrivals (use_deactivated_arrivals).
        # The same filter runs where it is reliable: on the pass-0 preloc and
        # on the pass-2 result, which triggers pass 3. (It used to run here,
        # but a reset of pick_to_delete kept the outlier picks in the pass-2
        # NLLOC_OBS file, so it never acted on pass 2; making it effective
        # lost events on 2014-07-09, measured 2026-12-04.)

        # Deduplicate arrivals that point to the same station with the same phase
        # before relabeling (see dedup_same_station_phase_arrivals).
        dedup_same_station_phase_arrivals(event, orig)

        # Remove generic phase (S or P) when more specific phases of the same family
        # are present on the same station.
        #
        # Physics: S = first S arrival = min(t(Sg), t(Sn))
        #          P = first P arrival = min(t(Pg), t(Pn), t(Pb))
        #
        # Rules:
        #   - If S + Sg (no Sn): S is duplicate of Sg → keep best weight, remove other
        #   - If S + Sn (no Sg): S is duplicate of Sn → keep best weight, remove other
        #   - If S + Sg + Sn: S is duplicate of earliest specific phase (Sg or Sn)
        #     → compare weight(S) vs weight(earliest), keep best, remove other
        #   Same logic applies to P / Pg / Pn / Pb family.
        #
        # Note: if S (or P) has no specific counterpart, leave it alone — the zone
        # relabeling will rename it to Sg/Sn (or Pg/Pn) as appropriate.

        PHASE_FAMILIES = {
            "S": {"generic": "S", "specific": ["Sg", "Sn"]},
            "P": {"generic": "P", "specific": ["Pg", "Pn", "Pb"]},
        }

        # Build lookup: (net, sta, phase) -> (arrival, pick)
        arrival_pick_by_phase = {}
        for a in orig.arrivals:
            p = get_pick_from_arrival(event, a)
            if p is None:
                continue
            key = (
                p.waveform_id.network_code,
                p.waveform_id.station_code,
                str(a.phase),
            )
            arrival_pick_by_phase[key] = (a, p)

        generic_arrivals_to_remove = []
        specific_arrivals_to_remove = []

        for family in PHASE_FAMILIES.values():
            generic_phase = family["generic"]
            specific_phases = family["specific"]

            # Collect all stations that have the generic phase
            generic_keys = [
                k for k in arrival_pick_by_phase if k[2] == generic_phase
            ]

            for gkey in generic_keys:
                net, sta, _ = gkey
                generic_arrival, generic_pick = arrival_pick_by_phase[gkey]

                # Find specific phases present on this station
                specific_present = [
                    (arrival_pick_by_phase[(net, sta, sp)], sp)
                    for sp in specific_phases
                    if (net, sta, sp) in arrival_pick_by_phase
                ]

                if not specific_present:
                    # No specific phase → leave generic alone for zone relabeling
                    continue

                # Identify the earliest specific phase (S = min(t(Sg), t(Sn)))
                earliest_pair, earliest_phase = min(
                    specific_present,
                    key=lambda x: x[0][1].time,  # x[0] = (arrival, pick), [1] = pick
                )
                earliest_arrival, earliest_pick = earliest_pair

                gw = generic_arrival.time_weight or 0
                ew = earliest_arrival.time_weight or 0

                if gw > ew:
                    # Generic has better weight → remove the earliest specific phase
                    # (generic will be relabeled to that specific phase by zone relabeling)
                    logger.info(
                        f"Pre-relabel phase-family dedup: {net}.{sta} has {generic_phase} "
                        f"(w={gw}) + {earliest_phase} (w={ew}): removing {earliest_phase} "
                        f"(generic has better weight, will be relabeled)"
                    )
                    specific_arrivals_to_remove.append((earliest_arrival, earliest_pick))
                else:
                    # Specific has better or equal weight → remove generic
                    logger.info(
                        f"Pre-relabel phase-family dedup: {net}.{sta} has {generic_phase} "
                        f"(w={gw}) + {earliest_phase} (w={ew}): removing {generic_phase} "
                        f"(specific phase has better or equal weight)"
                    )
                    generic_arrivals_to_remove.append((generic_arrival, generic_pick))

        arrivals_to_remove_from_family_dedup = (
            generic_arrivals_to_remove + specific_arrivals_to_remove
        )
        if arrivals_to_remove_from_family_dedup:
            logger.info(
                f"Pre-relabel phase-family dedup: removing {len(arrivals_to_remove_from_family_dedup)} "
                f"redundant phase(s) from phase families"
            )
            for a, p in arrivals_to_remove_from_family_dedup:
                if a in orig.arrivals:
                    orig.arrivals.remove(a)
                if p in event.picks:
                    event.picks.remove(p)
        # Phase-family deduplication done            
        
        # After deduplication, relabel picks based on zone polygons
        # and remove picks/arrivals with:
        #   - time_weight set to 0
        #   - bad residual
        #   - duplicated phases (remove the one with highest residual)
        #   - distance > dist_km_cutoff (if defined)
        relabel = {}
        # (arrival, pick, conflicting arrival, relabel_key, comment) of automatic
        # picks whose target phase is already held on the same station.
        conflict_removals = []

        # for arrival in orig.arrivals:
        for arrival in sorted(orig.arrivals, key=sort_by_phase):
            pick = get_pick_from_arrival(event, arrival)
            if pick is None:
                logger.error(f"Can't find pick for arrival {arrival.pick_id}")
                continue

            # remove pick with time_weight set to 0
            # arrival.time_weight here comes from the first pass, computed with the
            # generic/preloc velocity model. Only drop zero-weight arrivals when
            # use_deactivated_arrivals is False — otherwise let the second pass
            # (usually run with the correct zone-specific model) re-evaluate them,
            # since a bad residual under the wrong model doesn't mean the arrival
            # is bad under the right one.
            if (
                not self.use_deactivated_arrivals
                and arrival.time_weight is not None
                and isclose(arrival.time_weight, 0, abs_tol=time_weight_tolerance)
            ):
                logger.debug(
                    f"Remove pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time} "
                    f"with time_weight set to 0"
                )
                pick_to_delete.append(pick)
                arrival_to_delete.append(arrival)
                cleaned_by_nll += 1
                continue

            # remove pick (including manual) with NLLoc time_weight below min_time_weight
            # catches clock-drift issues: NLLoc down-weights all phases from the affected station
            if (
                self.min_time_weight is not None
                and arrival.time_weight is not None
                and arrival.time_weight < self.min_time_weight
            ):
                logger.info(
                    f"Remove pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time} "
                    f"with time_weight={arrival.time_weight:.3f} < min_time_weight={self.min_time_weight} "
                    f"(possible clock issue)"
                )
                pick_to_delete.append(pick)
                arrival_to_delete.append(arrival)
                cleaned_by_nll += 1
                continue

            # remove pick with distance > dist_km_cutoff
            if (
                self.dist_km_cutoff is not None
                and arrival.distance is not None
                and arrival.distance > self.dist_km_cutoff / KM_PER_DEGREE
            ):
                logger.info(
                    f"Remove pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time} "
                    f"with distance > {self.dist_km_cutoff} km"
                )
                pick_to_delete.append(pick)
                arrival_to_delete.append(arrival)
                cleaned_by_cutoff += 1
                continue

            # Optionally filter by time residual even when using pick zones
            if self.enable_residual_threshold_with_pick_zone:
                if "P" in arrival.phase.upper():
                    time_residual_threshold = self.P_time_residual_threshold
                elif "S" in arrival.phase.upper():
                    time_residual_threshold = self.S_time_residual_threshold
                else:
                    time_residual_threshold = None
                if time_residual_threshold and fabs(arrival.time_residual) > time_residual_threshold:
                    logger.info(
                        f"Remove pick {pick.waveform_id.get_seed_string()} {arrival.phase} "
                        f"time_residual={arrival.time_residual:.2f}s > threshold={time_residual_threshold}s"
                    )
                    pick_to_delete.append(pick)
                    arrival_to_delete.append(arrival)
                    cleaned_by_residual += 1
                    continue

            if df_polygons.empty:
                # No polygon defined for this zone: fallback to residual filtering
                if "P" in arrival.phase.upper():
                    time_residual_threshold = self.P_time_residual_threshold
                elif "S" in arrival.phase.upper():
                    time_residual_threshold = self.S_time_residual_threshold
                else:
                    time_residual_threshold = None
                if time_residual_threshold and fabs(arrival.time_residual) > time_residual_threshold:
                    logger.info(
                        f"Remove pick {pick.waveform_id.get_seed_string()} {arrival.phase} "
                        f"time_residual={arrival.time_residual:.2f}s > threshold={time_residual_threshold}s "
                        f"(no polygon defined, fallback to residual filter)"
                    )
                    pick_to_delete.append(pick)
                    arrival_to_delete.append(arrival)
                    cleaned_by_residual += 1
                continue

            # check if pick is within zone
            if arrival.phase in ["P", "S", "Pg", "Pn", "Sg", "Sn"]:
                try:
                    _dist_check = float(arrival.distance)
                    _dist_invalid = arrival.distance is None or isnan(_dist_check)
                except (TypeError, ValueError):
                    _dist_invalid = True
                if _dist_invalid:
                    logger.debug(
                        f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase}: "
                        f"skipping polygon check (distance is None/NaN)"
                    )
                    continue
                key, score, polygons_score, evaluation_score = (
                    get_best_polygon_for_point(
                        Point(arrival.distance, pick.time - orig.time),
                        f"{pick.waveform_id.get_seed_string()} {arrival.phase}",
                        df_polygons,
                        sigma,
                        eval_threshold=eval_threshold,
                    )
                )

                # Check if pick is not within a polygon.
                #
                # arrival.distance and (pick.time - orig.time) here are still
                # pass-1 values, computed with the generic/preloc velocity
                # model — not yet the zone-specific model just selected for
                # pass 2. When pass 1 lands far from the true location (e.g.
                # small/marginal cluster, wrong initial model), those values
                # are meaningless and legitimate arrivals get judged against
                # the wrong distance/travel-time pair, wrongly landing outside
                # every polygon. Keep the pick instead of dropping it here:
                # pass 2 re-runs NLLoc with the correct regional model and
                # already has its own filters (time_weight=0 cleanup, MAD
                # outlier detection) to catch picks that are actually bad.
                if len(polygons_score) == 0:
                    logger.debug(
                        f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}. "
                        f"has no polygon defined in {region_name} (pass-1 geometry). "
                        f"Keeping it for pass 2 to judge with the correct model."
                    )
                    # add comment to arrival, and keep track of it
                    relabel_key, comment = relabel_phase_and_comment_arrival(
                        arrival,
                        pick,
                        key,
                        evaluation_score,
                        polygons_score,
                        "outside polygon (pass-1 geometry, kept for pass 2)",
                    )
                    relabel[relabel_key] = comment
                    cleaned_by_polygon += 1
                    continue

                # User wants to filter out not well tagged phases but does not want to relabel them
                if not self.enable_relabel_pick_zone:
                    continue

                # Check if the station is too close to the epicenter
                # and if there is multiple phases.
                if (
                    min_distance_to_epicenter > 0
                    and arrival.distance < min_distance_to_epicenter
                    and len(polygons_score) > 1
                ):
                    original_phase = arrival.phase
                    logger.debug(
                        f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}. "
                        f"has a distance < {min_distance_to_epicenter} deg. Do nothing."
                    )
                    # add comment to arrival, and keep track of it
                    relabel_key, comment = relabel_phase_and_comment_arrival(
                        arrival,
                        pick,
                        original_phase,
                        evaluation_score,
                        polygons_score,
                        f"ignored: distance < {min_distance_to_epicenter} deg",
                    )
                    relabel[relabel_key] = comment
                    continue

                # Can't decide what to do
                if (key is None) and (score is None):
                    logger.debug(
                        f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}. "
                        f"Can't decide what to do (proba threshold is set to {eval_threshold}). "
                        f"Nothing to do."
                    )
                    # add comment to arrival, and keep track of it
                    relabel_key, comment = relabel_phase_and_comment_arrival(
                        arrival,
                        pick,
                        key,
                        evaluation_score,
                        polygons_score,
                        "score too low",
                    )
                    relabel[relabel_key] = comment
                    continue

                # Already set by user in accordance with the polygon found (do not relabel it)
                if key == arrival.phase:
                    logger.debug(
                        f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}. "
                        f"Selecting {key} zone (already set by user). Noting to do."
                    )
                    # add comment to arrival, and keep track of it
                    relabel_key, comment = relabel_phase_and_comment_arrival(
                        arrival,
                        pick,
                        key,
                        evaluation_score,
                        polygons_score,
                        "set by user",
                    )
                    relabel[relabel_key] = comment
                    continue

                # Check if the new label will not be
                # in conflict with an already existing one
                conflict = False
                conflicting_arrival = None
                for a in orig.arrivals:
                    if a == arrival:
                        continue
                    p = get_pick_from_arrival(event, a)
                    if (p.waveform_id.network_code, p.waveform_id.station_code) == (
                        pick.waveform_id.network_code,
                        pick.waveform_id.station_code,
                    ):
                        logger.debug(
                            f"Conflict check: current={pick.waveform_id.get_seed_string()} {arrival.phase} "
                            f"wants key={key}, other arrival has phase={a.phase}"
                        )
                        if key == a.phase:
                            logger.debug(
                                f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}. "
                                f"has a conflict with an arrival already set. Noting to do."
                            )
                            conflict = True
                            conflicting_arrival = a
                            break

                if conflict:
                    original_phase = arrival.phase

                    # if the current arrival corresponds to an automatic pick, we remove it
                    # otherwise it is a manual so we just ignore it
                    if pick.evaluation_mode in [
                        "automatic",
                        None,
                    ] and arrival.phase in ["P", "S"]:
                        # Removed after the loop (see conflict_removals),
                        # before the pass-2 NLLOC_OBS file is written: the
                        # writer serialises every pick of the event, so a
                        # pick only "disabled later" (time_weight=0 on the
                        # pass-2 result) would still take part in pass 2.
                        action = "removed: already set"
                    else:
                        action = "ignored: already set"

                    # add comment to arrival, and keep track of it
                    relabel_key, comment = relabel_phase_and_comment_arrival(
                        arrival,
                        pick,
                        original_phase,
                        evaluation_score,
                        polygons_score,
                        force_status=action,
                    )
                    relabel[relabel_key] = comment
                    if action == "removed: already set":
                        conflict_removals.append(
                            (arrival, pick, conflicting_arrival, relabel_key, comment)
                        )
                    continue

                # Cross-family relabels (P<->S) are a real, legitimate case —
                # operators/pickers do mislabel phases. But key is chosen from
                # (distance, pick.time - orig.time), both pass-1 values: on an
                # under-determined pass-1 fit (few arrivals still active), a
                # genuine S can score best against a P polygon purely from
                # position noise. Only distrust the cross-family case there;
                # same-family refinement (S -> Sg/Sn, P -> Pg/Pn/Pb) stays
                # trusted regardless, since it doesn't flip the phase physics.
                same_family = (
                    arrival.phase.upper().startswith("P") == key.upper().startswith("P")
                )
                if not same_family and pass1_active_fraction < pass1_relabel_min_active_fraction:
                    logger.debug(
                        f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}. "
                        f"Best zone match {key} crosses phase family, but pass-1 kept only "
                        f"{pass1_active_fraction:.0%} of arrivals active (under-determined fit). "
                        f"Keeping original phase for pass 2 to judge with the correct model."
                    )
                    relabel_key, comment = relabel_phase_and_comment_arrival(
                        arrival,
                        pick,
                        arrival.phase,
                        evaluation_score,
                        polygons_score,
                        "cross-family match distrusted (under-determined pass-1 fit, kept original phase)",
                    )
                    relabel[relabel_key] = comment
                    continue

                # Relabel pick
                logger.debug(
                    f"Pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}. "
                    f"is within {key} zone. Relabeling it."
                )

                # add comment to arrival, and keep track of it
                relabel_key, comment = relabel_phase_and_comment_arrival(
                    arrival, pick, key, evaluation_score, polygons_score
                )
                relabel[relabel_key] = comment

        # Phase conflicts: drop the automatic duplicate only if the arrival
        # holding the target phase survives the other filters of this loop
        # (time_weight=0, cutoff, residual, MAD). Otherwise the station would
        # lose both picks; keep this one as is and downgrade its status so
        # _apply_relabel_info does not disable it after pass 2.
        cleaned_by_conflict = 0
        for arrival, pick, other, relabel_key, comment in conflict_removals:
            if other is not None and other not in arrival_to_delete:
                logger.debug(
                    f"Remove pick {pick.waveform_id.get_seed_string()} {arrival.phase} {pick.time}: "
                    f"phase already set on this station"
                )
                pick_to_delete.append(pick)
                arrival_to_delete.append(arrival)
                cleaned_by_conflict += 1
            else:
                info = json.loads(comment.text)
                info["relabel"]["action"] = "ignored: already set (holder removed)"
                comment.text = json.dumps(info)
                relabel[relabel_key] = comment

        # remove picks and arrivals
        for a in arrival_to_delete:
            if a in orig.arrivals:
                orig.arrivals.remove(a)
        for p in pick_to_delete:
            if p in event.picks:
                event.picks.remove(p)

        logger.info(
            f"Removed arrivals: nll/weight ({cleaned_by_nll}), residual ({cleaned_by_residual}), "
            f"cutoff ({cleaned_by_cutoff}), "
            f"phase conflict ({cleaned_by_conflict}): {len(arrival_to_delete)} total. "
            f"Outside zone polygon (kept for pass 2 to judge): {cleaned_by_polygon}"
        )

        # update "stations used" with weight > 0
        orig.quality.used_station_count = NllLoc.get_used_station_count(event, orig)
        orig.quality.used_phase_count = NllLoc.get_used_phase_count(event, orig)
        return event, relabel

    @staticmethod
    def get_used_station_count(event: Event, origin: Origin) -> int:
        """
        Calculates the number of unique stations used in the given origin.

        Parameters:
            event (Event): The event object.
            origin (Origin): The origin object.

        Returns:
            int: The number of unique stations used.
        """
        station_list = []
        for arrival in origin.arrivals:
            # if arrival.time_weight and arrival.time_residual:
            if arrival.time_weight is not None and not isclose(
                arrival.time_weight, 0, abs_tol=time_weight_tolerance
            ):
                pick = get_pick_from_arrival(event, arrival)
                if pick:
                    station_list.append(
                        f"{pick.waveform_id.network_code}.{pick.waveform_id.station_code}"
                    )
        return len(set(station_list))

    @staticmethod
    def get_used_phase_count(event: Event, origin: Origin) -> int:
        """
        Calculate the number of used phases for a given origin.

        Parameters:
            event (Event): The event object.
            origin (Origin): The origin object.

        Returns:
            int: The number of used phases.

        """
        nb_phase_used = 0
        for arrival in origin.arrivals:
            # if arrival.time_weight and arrival.time_residual:
            if arrival.time_weight is not None and not isclose(
                arrival.time_weight, 0, abs_tol=time_weight_tolerance
            ):
                pick = get_pick_from_arrival(event, arrival)
                if pick:
                    nb_phase_used += 1
        return nb_phase_used

    @staticmethod
    def replace(templatefile: str, outfilename: str, tags: dict) -> None:
        """
        Replace tags in a template file and write the result to an output file.

        Args:
            templatefile (str): The path to the template file.
            outfilename (str): The path to the output file.
            tags (dict): A dictionary containing the tags to be replaced in the template.

        Returns:
            None
        """
        try:
            with open(templatefile, encoding="utf-8") as file_:
                template = Template(file_.read())
        except FileNotFoundError:
            logger.error(f"Template file {templatefile} not found.")
            raise FileNotFoundError(
                f"Template file {templatefile} not found. Please check the path."
            )

        t = template.render(tags)
        with open(outfilename, "w") as out_fh:
            out_fh.write(t)
            logger.debug(f"Template {templatefile} rendered as {outfilename}")

    def _detect_polygon_outliers(
        self, picks: List[Pick], origin: Origin, zone: Zone, eval_threshold: float
    ) -> list:
        """Active arrivals lying outside every zone polygon, judged on `origin`.

        Used on the pass-2 origin, whose (distance, travel-time) pairs come
        from the zone-specific model and are reliable. Counterpart of the
        inter-pass cleanup, which deliberately keeps such arrivals because
        pass-1 geometry can be meaningless. Picks of a different event merged
        into the cluster typically fall outside every polygon here.

        Args:
            picks: picks that the origin's arrivals reference (by pick_id).
            origin: pass-2 origin.
            zone: zone providing the polygons (picks_delimiter) and sigma.
            eval_threshold: evaluation score threshold, as in the cleanup.

        Returns:
            Arrivals to remove (empty if the zone has no polygon).
        """
        df_polygons = zone.picks_delimiter
        if df_polygons.empty:
            return []

        picks_by_id = {p.resource_id: p for p in picks}
        outliers = []
        for arrival in origin.arrivals:
            if arrival.phase not in ["P", "S", "Pg", "Pn", "Sg", "Sn"]:
                continue
            if arrival.time_weight is None or isclose(
                arrival.time_weight, 0, abs_tol=time_weight_tolerance
            ):
                continue
            pick = picks_by_id.get(arrival.pick_id)
            if pick is None or arrival.distance is None or isnan(arrival.distance):
                continue
            _, _, polygons_score, _ = get_best_polygon_for_point(
                Point(arrival.distance, pick.time - origin.time),
                f"{pick.waveform_id.get_seed_string()} {arrival.phase}",
                df_polygons,
                zone.sigma,
                eval_threshold=eval_threshold,
            )
            if len(polygons_score) == 0:
                outliers.append(arrival)
        return outliers

    def _detect_mad_outliers(self, event: Event, origin: Origin) -> list:
        """
        Detect time_weight outliers using Median Absolute Deviation (MAD).

        Returns list of arrivals whose time_weight is anomalously low.
        Only active when enable_time_weight_outlier_filter=True and there
        are at least time_weight_outlier_min_picks arrivals.
        Manual picks are excluded from the removal candidates when
        keep_manual_picks=True, but still included in the statistics.
        """
        outlier_arrivals = []

        if not self.enable_time_weight_outlier_filter:
            return outlier_arrivals

        logger.debug(f"MAD filter enabled: checking {len(origin.arrivals)} arrivals")

        time_weights = []
        arrival_list = []
        for arr in origin.arrivals:
            pk = next((p for p in event.picks if p.resource_id == arr.pick_id), None)
            # External arrivals may carry no time_weight: neither in the
            # statistics nor a removal candidate (zero weights stay in both).
            if pk is None or arr.time_weight is None:
                continue
            time_weights.append(arr.time_weight)
            if not (self.keep_manual_picks and pk.evaluation_mode == "manual"):
                arrival_list.append(arr)

        if len(time_weights) < self.time_weight_outlier_min_picks:
            return outlier_arrivals

        time_weights_array = np.array(time_weights)
        median_tw = np.median(time_weights_array)
        mad = np.median(np.abs(time_weights_array - median_tw))
        logger.info(
            f"MAD stats: n={len(time_weights)}, median={median_tw:.3f}, MAD={mad:.3f}, "
            f"weights={sorted(time_weights)[:5]}...{sorted(time_weights)[-3:]}"
        )

        if mad <= 0:
            # Degenerate MAD (half the weights or more are equal): the MAD
            # rule cannot flag anything, but the absolute threshold still
            # applies, as it does when MAD > 0 (review 2026-12-08, M2).
            # Only when the median is above it, so that the flagged
            # arrivals are a minority: a majority of null weights is not
            # a set of outliers.
            abs_threshold = self.time_weight_outlier_absolute_threshold
            if abs_threshold is not None and median_tw >= abs_threshold:
                outlier_arrivals = [a for a in arrival_list if a.time_weight < abs_threshold]
                if outlier_arrivals:
                    logger.info(
                        f"MAD filter (MAD=0, absolute_threshold={abs_threshold:.3f}): "
                        f"{len(outlier_arrivals)} outlier(s) flagged"
                    )
            return outlier_arrivals

        mad_threshold = median_tw - self.time_weight_outlier_mad_factor * mad
        if self.time_weight_outlier_absolute_threshold is not None:
            threshold = max(mad_threshold, self.time_weight_outlier_absolute_threshold)
            logger.info(
                f"MAD outlier detection: median={median_tw:.3f}, MAD={mad:.3f}, "
                f"mad_threshold={mad_threshold:.3f}, absolute_threshold={self.time_weight_outlier_absolute_threshold:.3f}, "
                f"final_threshold={threshold:.3f}"
            )
        else:
            threshold = mad_threshold
            logger.info(
                f"MAD outlier detection: median={median_tw:.3f}, MAD={mad:.3f}, "
                f"threshold={threshold:.3f}"
            )

        for arr in arrival_list:
            if arr.time_weight < threshold:
                outlier_arrivals.append(arr)

        if outlier_arrivals:
            logger.info(f"MAD filter: {len(outlier_arrivals)} outlier(s) flagged")

        return outlier_arrivals

    def _detect_residual_outliers(self, event: Event, origin: Origin) -> list:
        """
        Detect time_residual outliers using Median Absolute Deviation (MAD).

        Complements _detect_mad_outliers, which operates on NLLoc time_weight.
        Two-source clusters (foreign picks merged into a dense swarm event)
        defeat the time_weight filter: NLLoc assigns "normal" weights to the
        whole mixed set and a compromise location that hides the split in the
        RMS. The pass-2 residuals, however, expose it: the minority group is
        offset by seconds while the majority fits within the model sigma.

        Rule (absolute value of the pass-2 time_residual, seconds):
        flag arrivals with |residual| > max(median(|r|) + k*MAD(|r|), floor),
        floor = residual_outlier_abs_floor_s (default 2.0 s).

        - Statistics (median, MAD, min_picks) use only the arrivals NLLoc
          actually weighted (time_weight > time_weight_tolerance): arrivals it
          already discarded carry arbitrary residuals that would inflate the
          MAD and raise the threshold above the floor.
        - Candidates are all arrivals (weighted or not), except manual picks
          when keep_manual_picks is set: a discarded arrival whose residual
          exceeds the threshold is still an outlier to drop from the event
          (it does not change the pass-3 location).
        - The floor makes a null MAD harmless (threshold = floor), so a null
          MAD does not disable the filter.
        - Majority guard: if more than half of the weighted candidates are
          flagged, no compact majority exists to trust the statistics on and
          nothing is flagged — the existing gates (RMS, ps, station score)
          keep judging such events.
        """
        outlier_arrivals = []

        if not self.enable_residual_outlier_filter:
            return outlier_arrivals

        picks_by_id = {p.resource_id: p for p in event.picks}
        weighted_abs_resid = []
        candidates = []
        for arr in origin.arrivals:
            pk = picks_by_id.get(arr.pick_id)
            if pk is None or arr.time_residual is None or not np.isfinite(arr.time_residual):
                continue
            if _is_weighted(arr):
                weighted_abs_resid.append(abs(arr.time_residual))
            if not (self.keep_manual_picks and pk.evaluation_mode == "manual"):
                candidates.append(arr)

        if len(weighted_abs_resid) < self.residual_outlier_min_picks:
            return outlier_arrivals

        arr_abs = np.array(weighted_abs_resid)
        median_r = float(np.median(arr_abs))
        mad = float(np.median(np.abs(arr_abs - median_r)))
        mad_threshold = median_r + self.residual_outlier_mad_factor * mad
        threshold = max(mad_threshold, self.residual_outlier_abs_floor_s)
        logger.info(
            f"Residual MAD filter: n={len(weighted_abs_resid)} weighted, "
            f"median={median_r:.3f}, MAD={mad:.3f}, mad_threshold={mad_threshold:.3f}s, "
            f"threshold={threshold:.3f}s (floor={self.residual_outlier_abs_floor_s}s)"
        )

        outlier_arrivals = [a for a in candidates if abs(a.time_residual) > threshold]

        # Majority guard on the arrivals the location actually relied on: a
        # flagged weighted majority means there is no compact group to trust
        # the statistics on — do not over-clean.
        weighted_candidates = [a for a in candidates if _is_weighted(a)]
        weighted_flagged = [a for a in outlier_arrivals if _is_weighted(a)]
        if weighted_candidates and len(weighted_flagged) > len(weighted_candidates) / 2:
            logger.info(
                f"Residual MAD filter: {len(weighted_flagged)}/{len(weighted_candidates)} "
                f"weighted arrivals flagged exceeds the majority guard — no arrival removed."
            )
            return []

        if outlier_arrivals:
            details = ", ".join(
                f"{_arrival_label(a, picks_by_id)} r={a.time_residual:+.2f}s "
                f"w={a.time_weight if a.time_weight is not None else float('nan'):.2f}"
                for a in outlier_arrivals
            )
            logger.info(
                f"Residual MAD filter: {len(outlier_arrivals)} outlier(s) flagged "
                f"({len(weighted_flagged)} weighted): {details}"
            )

        return outlier_arrivals


def _dedup_sort_key(arrival: Arrival):
    """Best first: highest time_weight, then smallest |time_residual|.

    Ties on weight (typically two null pass-1 weights: NLLoc used neither)
    used to keep the first arrival in .obs order, i.e. whatever order the
    picks were imported or merged in. The residual still tells which pointing
    fits the location (review 2026-12-10). A missing residual sorts last;
    full ties keep the .obs order (stable sort)."""
    w = arrival.time_weight or 0
    r = arrival.time_residual
    return (-w, abs(r) if r is not None else float("inf"))


def dedup_same_station_phase_arrivals(event: Event, orig: Origin) -> int:
    """Keep one arrival per (network, station, phase) in ``orig``.

    Several arrivals of one phase on one station (e.g. HHZ/BHZ channels, or
    origins of two agencies merged with pick times beyond the merge
    tolerance) would conflict at relabeling. The best arrival is kept (see
    _dedup_sort_key); the others are removed with their pick. Returns the
    number of arrivals removed.
    """
    seen_arrival_keys = {}
    deduplicated_arrivals = []
    picks_to_remove_from_dedup = []
    n_tie_by_residual = 0
    for a in sorted(orig.arrivals, key=_dedup_sort_key):
        p = get_pick_from_arrival(event, a)
        if p is None:
            continue
        # Key: (network, station, phase) - keep the best arrival for each
        arrival_key = (
            p.waveform_id.network_code,
            p.waveform_id.station_code,
            str(a.phase),
        )
        if arrival_key in seen_arrival_keys:
            kept = seen_arrival_keys[arrival_key]
            if (kept.time_weight or 0) == (a.time_weight or 0) and _dedup_sort_key(
                kept
            ) != _dedup_sort_key(a):
                n_tie_by_residual += 1
            logger.debug(
                f"Pre-relabel dedup: removing duplicate arrival for {arrival_key} "
                f"(w={a.time_weight}, r={a.time_residual}; kept w={kept.time_weight}, "
                f"r={kept.time_residual})"
            )
            picks_to_remove_from_dedup.append(p)
            continue
        seen_arrival_keys[arrival_key] = a
        deduplicated_arrivals.append(a)

    n_removed = len(orig.arrivals) - len(deduplicated_arrivals)
    if n_removed:
        logger.info(
            f"cleanup_picks_and_relabel_picks: deduplicated {n_removed} "
            f"arrivals with same station/phase before relabeling "
            f"({n_tie_by_residual} weight tie(s) decided by residual)"
        )
        orig.arrivals = deduplicated_arrivals
        for p in picks_to_remove_from_dedup:
            if p in event.picks:
                event.picks.remove(p)
    return n_removed


def get_pick_from_arrival(event: Event, arrival: Arrival) -> Pick:
    """
    Retrieve a Pick object from given Arrival in a given Event.
    This function searches through the picks associated with the given event
    and returns the pick that matches the resource ID specified in the arrival.
    Args:
        event (Event): The event containing a list of picks.
        arrival (Arrival): The arrival containing the pick ID to search for.
    Returns:
        Pick: The pick that matches the arrival's pick ID, or None if no match is found.
    """
    pick = next((p for p in event.picks if p.resource_id == arrival.pick_id), None)
    return pick


def format_event(event: Event, txt: str = "", header: bool = False) -> List[str]:
    """Format event information as a list of strings.

    Args:
        event: The event to format
        txt: Text prefix for the event
        header: Whether to include a header line

    Returns:
        List of formatted strings
    """
    lines = []
    if header:
        lines.append(
            "Text, T0, lat, lon, depth, RMS, erh, erz, sta_count, phase_count, gap1, gap2, model, locator"
        )

    o_pref = event.preferred_origin()

    if hasattr(event, "event_type") and event.event_type == "not existing":
        lines.append(format_origin(o_pref, "FAKE"))
    else:
        lines.append(format_origin(o_pref, txt))

    for o in event.origins:
        if o == o_pref:
            continue
        lines.append(format_origin(o, " |__"))

    return lines


def show_event(event: Event, txt: str = "", header: bool = False):
    """Print event information to stdout."""
    for line in format_event(event, txt, header):
        print(line)


def format_origin(o: Origin, txt: str) -> str:
    """Format origin information as a string.

    Args:
        o: The origin to format
        txt: Text prefix for the origin

    Returns:
        Formatted string
    """
    quality = o.quality  # None on origins that carry no quality block
    azimuthal_gap = quality.azimuthal_gap if quality else None
    if not azimuthal_gap:
        azimuths = [
            arrival.azimuth for arrival in o.arrivals if _is_weighted(arrival)
        ]
        azimuthal_gap = compute_azimuthal_gap(azimuths)
        if azimuthal_gap:
            azimuthal_gap = f"{azimuthal_gap:.1f}"
        else:
            azimuthal_gap = "-"
    else:
        azimuthal_gap = f"{azimuthal_gap:.1f}"

    secondary_azimuthal_gap = quality.secondary_azimuthal_gap if quality else None
    if not secondary_azimuthal_gap:
        azimuths = [
            arrival.azimuth for arrival in o.arrivals if _is_weighted(arrival)
        ]
        secondary_azimuthal_gap = compute_secondary_azimuthal_gap(azimuths)
        if secondary_azimuthal_gap:
            secondary_azimuthal_gap = f"{secondary_azimuthal_gap:.1f}"
        else:
            secondary_azimuthal_gap = "-"
    else:
        secondary_azimuthal_gap = f"{secondary_azimuthal_gap:.1f}"

    horizontal_uncertainty = None
    if o.origin_uncertainty:
        horizontal_uncertainty = (
            o.origin_uncertainty.horizontal_uncertainty
            if o.origin_uncertainty.horizontal_uncertainty is not None
            else o.origin_uncertainty.max_horizontal_uncertainty
        )
    erh = (
        f"{horizontal_uncertainty / 1000:.1f}"
        if horizontal_uncertainty is not None
        else "-"
    )
    erz = (
        f"{o.depth_errors.uncertainty / 1000:.1f}"
        if o.depth_errors and o.depth_errors.uncertainty is not None
        else "-"
    )

    return ", ".join(
        map(
            str,
            [
                txt,
                o.time,
                f"{o.latitude:.3f}",
                f"{o.longitude:.3f}",
                f"{o.depth:.1f}",
                (
                    f"{quality.standard_error:.3f}"
                    if quality and quality.standard_error
                    else "-"
                ),
                erh,
                erz,
                quality.used_station_count if quality else None,
                quality.used_phase_count if quality else None,
                azimuthal_gap,
                secondary_azimuthal_gap,
                o.earth_model_id.id.split("/")[-1] if o.earth_model_id else "",
                o.method_id.id.split("/")[-1] if o.method_id else "",
            ],
        )
    )


def show_bulletin(
    event: Event, origin_id: ResourceIdentifier = None, zones: Zones = None, plot=False
) -> None:
    """
    Display a bulletin containing information about event origins and arrivals.

    Parameters:
        event (Event): The event object.
        origin_id (ResourceIdentifier, optional): The ID of the origin. Defaults to None.
        zones (Zones, optional): The zones object. Defaults to None.
        plot (bool, optional): Whether to plot the arrival time. Defaults to False.
    """

    if not origin_id:
        origin = event.preferred_origin()
    else:
        for o in event.origins:
            if o.resource_id == origin_id:
                origin = o
                break
        else:
            raise ValueError(f"Origin with id {origin_id} not found")

    # get the region name and polygon
    if zones:
        zone, _ = zones.find_zone(origin.latitude, origin.longitude)
        if zone is not None and len(zone) > 0:
            df_polygons = zone.picks_delimiter
        else:
            df_polygons = pd.DataFrame()
    else:
        df_polygons = pd.DataFrame()

    table = PrettyTable()
    table.field_names = [
        "used",
        "station",
        "phase",
        "weight",
        "residual",
        "dist(deg)",
        "time",
        "uncertainty",
        "evaluation",
        "proba",
        "relabel",
    ]
    table.align["station"] = "l"
    table.align["phase"] = "l"
    table.align["relabel"] = "l"

    # print("station phase weight residual distance time evaluation")
    for arrival in origin.arrivals:
        pick = get_pick_from_arrival(event, arrival)
        if pick is None:
            logger.error(f"Can't find pick for arrival {arrival.pick_id}")
            logger.debug(f"arrival: {arrival}")
            continue

        if arrival.time_weight is not None and isclose(
            arrival.time_weight, 0, abs_tol=time_weight_tolerance
        ):
            used = False
        else:
            used = True

        wfid = pick.waveform_id
        station_name = f"{wfid.network_code}.{wfid.station_code}"
        phase_name = arrival.phase

        # Get from arrival comments:
        #  - relabel info
        # {
        #   "relabel": {
        #     "action": "set by user",
        #     "eval_score": "0.9970",
        #     "scores": {
        #       "Pn": "0.0003",
        #       "Sg": "0.9083",
        #       "Sn": "0.0028"
        #     }
        #   }
        # }

        # Get from pick comments:
        #  - pick probability
        # {"probability": {"name": "RENASS", "value": 0.92}}

        relabel = ""
        for c in arrival.comments:
            try:
                info = json.loads(c.text)
            except (json.JSONDecodeError, TypeError):
                continue
            relabel = ""
            if "relabel" in info.keys():
                phases_info = ""
                for k, v in info["relabel"]["scores"].items():
                    phases_info += f"{k}={v}, "
                relabel = (
                    f'action: {info["relabel"]["action"]} on {info["relabel"]["prev_phase"]},'
                    f'score: {info["relabel"]["eval_score"]}, {phases_info}'
                )

        probability = ""
        for c in pick.comments:
            try:
                info = json.loads(c.text)
            except (json.JSONDecodeError, TypeError):
                continue
            # decode : {'probability': {'name': 'RENASS', 'value': 0.68}}
            if "probability" in info.keys():
                probability = info["probability"]["value"]

        table.add_row(
            [
                used,
                station_name,
                phase_name,
                _fmt_or_dash(arrival.time_weight, ".2f"),
                _fmt_or_dash(arrival.time_residual, ".2f"),
                f"{arrival.distance:.3f}" if arrival.distance else "-",
                pick.time,
                pick.time_errors.uncertainty if hasattr(pick, "time_errors") else "-",
                pick.evaluation_mode,
                probability,
                relabel,
            ]
        )
        # print(f"{station_name} {phase_name} {arrival.time_weight} {arrival.time_residual} {arrival.distance} {pick.time} {pick.evaluation_mode}")

    # print(Event.__str__(event))
    
    print("\nQuality classification:")
    ########################
    # hypo7 classification
    #########################
    try:
        Q, QS, QD, classif_txt = classify_event(event, debug=True)
    except Exception as e:
        logger.error(f"\tError in classify_event: {e}")
        Q = 0
        QS = 0
        QD = 0
        classif_txt = "unknown"
    print(f"\thypo7 quality: {Q} ({classif_txt}), QS={QS}, QD={QD}")
    
    ########################
    # michele mod2 classification
    ########################
    try:
        mlq = classify_event_michele_mod2(event)
    except Exception as e:
        logger.error(f"\tError in classify_event_michele_mod2: {e}")
        mlq = ("N/A", "N/A")
    qf_str = f"{mlq[0]:.2f}" if mlq[0] is not None else "N/A"
    print(f"\tMichele mod2 quality: Q={mlq[1]}, QF={qf_str}")
    
    #########################
    # Gallacher GT5
    #########################
    origin = event.preferred_origin() if event.preferred_origin() else event.origins[0]
    try:
        gallacher_gt5  = compute_gallacher_gt5_score_obspy(origin)
    except Exception as e:
        logger.error(f"\tError in compute_gallacher_gt5_score_obspy: {e}")
        gallacher_gt5 = ("N/A", "N/A")
    print(f"\nGallacher GT5 score: {gallacher_gt5[0]}")
    pprint(gallacher_gt5[1])
    
    ########################
    # Table display
    ########################
    print("\n")
    print(table)

    # plot with plotext library arrival time with respect to distance
    title = f"lat={origin.latitude:.3f}, lon={origin.longitude:.3f}, depth={origin.depth/1000.:.1f} km"
    if zones and zone is not None and len(zone) > 0:
        title += f", {zone.velocity_profile} velocity model"

    if plot:
        plot_arrival_time(
            event=event, event_name=title, origin_id=origin_id, df_polygons=df_polygons
        )


def reloc_fdsn_event(
    locator: NllLoc,
    eventid: str = None,
    fdsnws: str = None,
    event: Event = None,
    zone_name: str = None,
) -> Catalog:
    """
    Retrieves earthquake event information from a FDSN web service or an event object
    and performs relocation using a locator object.

    Args:
        locator (Locator): The locator object used for event relocation.
        eventid (str): The ID of the earthquake event.
        fdsnws (str): The URL of the FDSN web service.
        event (Event): The earthquake event object.
        zone_name (str): The name of the zone to be used for relocation (forced).

    Returns:
        Catalog: A catalog object containing the relocated earthquake event.

    Raises:
        ValueError: If there is an error retrieving or reading the event information.
        ValueError: If the specified event ID does not exist.
        ValueError: If the specified model ID or template is not found.
    """

    if eventid is None and event is None:
        raise ValueError("No eventid or event provided.")

    if eventid:
        link = f"{fdsnws}/query?eventid={urllib.parse.quote(eventid, safe='')}&includearrivals=true"
        logger.debug(link)

        try:
            with urllib.request.urlopen(link, timeout=30) as f:
                cat = read_events(f.read())
        except Exception as e:
            raise ValueError(
                f"Error with {link}, can't get/read eventid {eventid} ({e})"
            ) from e

        if not cat:
            raise ValueError(f"[{eventid}] no such eventid !")

        event = cat[0]
    else:
        eventid = event.resource_id.id

    if locator.zones:
        # Set force_zone_name if provided
        if zone_name:
            logger.info(f"Forcing zone to {zone_name}.")
            locator.force_zone_name = zone_name

        origin = event.preferred_origin() or event.origins[0]
        zone, nll_template, model_id = locator._get_zone_and_template(
            origin.latitude, origin.longitude
        )

        if zone is None or len(zone) == 0:
            locator.zones.show_zones()
            raise ValueError(
                f"Zone not found for coordinates ({origin.latitude}, {origin.longitude})."
            )

        if locator.quakeml_settings and model_id:
            locator.quakeml_settings["model_id"] = model_id
        if nll_template:
            locator.nll_template = nll_template
        logger.info(f"Using zone '{zone['name']}' for event {eventid}.")
    else:
        default_model = (
            locator.quakeml_settings.get("model_id", "unknown")
            if locator.quakeml_settings
            else "unknown"
        )
        logger.warning(
            f"No zones defined, using default velocity model {default_model}."
        )

    try:
        cat = locator.reloc_event(event)
    except LocalizationError:
        raise
    except Exception as e:
        logger.exception(f"Unexpected localization error for event {eventid}: {e}")
        traceback.print_exc()
        raise

    return cat


def make_preloc_origin(
    o_parameters_file: str, picks_file: str, sta_file: str, quakeml_settings
) -> Tuple[Union[Origin, None], Union[Pick, None]]:
    """From PyOcto preliminary location build Origin/Arrivals/Picks

    Args:
        o_parameters_file (str): file with origin parameters
        picks_file (str): csv file with picks information
        sta_file (srt): csv file with station coordinates
        quakeml_settings (_type_): quakeml parameters to set up

    Returns:
        Tuple[Union[Origin, None], Union[Pick, None]]: Returns Origin, Picks objects
    """
    if not os.path.exists(o_parameters_file):
        logger.debug("Preloc: no preloc file")
        return None, None

    logger.debug(f"Preloc: reading {o_parameters_file} and {picks_file}")
    with open(o_parameters_file, encoding="utf-8") as vel:
        _ = vel.readline().strip()
        _ = vel.readline().strip()
        preloc_time = UTCDateTime(dateparser.parse(vel.readline().strip()))
        preloc_lat = float(vel.readline().strip())
        preloc_lon = float(vel.readline().strip())
        preloc_depth_m = float(vel.readline().strip())
        _ = float(vel.readline().strip())
        model_name_used = vel.readline().strip()
    logger.debug(
        f"Preloc: time={preloc_time}, lat={preloc_lat}, lon={preloc_lon}, "
        f"depth={preloc_depth_m}, model={model_name_used}"
    )

    preloc_origin = Origin()
    preloc_origin.evaluation_mode = "automatic"
    preloc_origin.evaluation_status = "preliminary"
    preloc_origin.method_id = ResourceIdentifier("PyOcto")
    preloc_origin.earth_model_id = ResourceIdentifier("haslach")
    # Origin has no agency_id attribute in the obspy schema: it lives in
    # creation_info (review 2026-12-08, L9).
    if quakeml_settings and "agency_id" in quakeml_settings:
        agency_id = quakeml_settings["agency_id"]
    else:
        agency_id = "MyAgencyId"

    preloc_origin.time = preloc_time
    preloc_origin.latitude = preloc_lat
    preloc_origin.longitude = preloc_lon
    preloc_origin.depth = preloc_depth_m  # in meters
    preloc_origin.depth_type = "from location"
    preloc_origin.earth_model_id = model_name_used

    if quakeml_settings and "author" in quakeml_settings:
        author = quakeml_settings["author"]
    else:
        author = "DBClust"

    preloc_origin.creation_info = CreationInfo(
        creation_time=UTCDateTime.now(),
        agency_id=agency_id,
        author=author,
        version="0",
    )

    # Read csv file and merge them on station column
    picks_df = pd.read_csv(picks_file)  # station, phase, time, residual
    coord_df = pd.read_csv(sta_file)  # id, latitude, longitude, elevation
    coord_df.drop_duplicates(inplace=True)
    coord_df.rename(columns={"id": "station"}, inplace=True)
    df = pd.merge(picks_df, coord_df, on="station", how="inner")
    # No sidecar pick matched a station: the NaN RMS (refused by obspy) and
    # min() of no distance raised, and the exception discarded the whole
    # event (review 2026-12-08, M5). Without a preloc origin, the event is
    # located as when PyOcto wrote none.
    if df.empty:
        logger.warning(
            f"Preloc: no PyOcto pick of {picks_file} matched a station of "
            f"{sta_file}; no preloc origin"
        )
        return None, None

    preloc_origin.quality = OriginQuality()

    # preloc_origin.quality.used_phase_count = preloc_phase_count
    preloc_origin.quality.used_phase_count = len(df)
    preloc_origin.quality.associated_phase_count = (
        preloc_origin.quality.used_phase_count
    )
    preloc_origin.quality.used_station_count = (
        df["station"].apply(lambda x: ".".join(x.split(".")[:2])).nunique()
    )
    preloc_origin.quality.associated_station_count = (
        preloc_origin.quality.used_station_count
    )

    # PyOcto can write a NaN residual. obspy refuses a non-finite
    # standard_error or time_residual (ValueError), and the exception
    # discarded the whole event ("Unexpected localization error", audit
    # 2026-12-12). A NaN residual is unknown: the RMS uses the finite ones,
    # and is left unset when there is none.
    residuals = pd.to_numeric(df["residual"], errors="coerce")
    finite = residuals[np.isfinite(residuals)]
    if len(finite) < len(residuals):
        logger.warning(
            f"Preloc: {len(residuals) - len(finite)}/{len(residuals)} PyOcto "
            f"residual(s) of {picks_file} not finite; set as unknown"
        )
    if len(finite):
        preloc_origin.quality.standard_error = float(
            np.round(np.sqrt((finite**2).mean()), 3)
        )

    picks_list = []
    for r, row in df.iterrows():
        pick = Pick()
        pick.creation_info = CreationInfo(agency_id=agency_id)
        # pick.evaluation_mode = "automatic"
        # pick.method_id = p.method
        parts = row["station"].split(".")
        net, sta = parts[:2] if len(parts) >= 2 else (parts[0] if parts else "", "")
        loc = parts[2] if len(parts) > 2 else ""
        chan = parts[3] if len(parts) > 3 else ""

        pick.waveform_id = WaveformStreamID(
            network_code=net,
            station_code=sta,
            location_code=loc,
            channel_code=chan,
        )
        pick.phase_hint = row["phase"]
        pick.time = row["time"]
        picks_list.append(pick)

        arrival = Arrival()
        arrival.phase = row["phase"]
        arrival.time_weight = 1
        residual = residuals[r]
        arrival.time_residual = float(residual) if np.isfinite(residual) else None
        arrival.distance, arrival.azimuth, _ = gps2dist_azimuth(
            preloc_lat,
            preloc_lon,
            row["latitude"],
            row["longitude"],
        )
        # approx : convert to degres as distance is in meter
        arrival.distance = kilometer2degrees(arrival.distance / 1000.0)
        arrival.pick_id = pick.resource_id
        arrival.creation_info = CreationInfo(agency_id=agency_id)
        preloc_origin.arrivals.append(arrival)

        # Fixme, add:
        # - pick manual|automatic

    distances = [a.distance for a in preloc_origin.arrivals]
    # OriginQuality holds these: set on Origin they were non-schema
    # attributes (obspy warnings), never written to QuakeML.
    preloc_origin.quality.minimum_distance = min(distances)
    preloc_origin.quality.maximum_distance = max(distances)
    preloc_origin.quality.median_distance = float(np.median(distances))
    azimuths = [a.azimuth for a in preloc_origin.arrivals]
    preloc_origin.quality.azimuthal_gap = compute_gap(azimuths)

    return preloc_origin, picks_list
