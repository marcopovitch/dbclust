#!/usr/bin/env python
import argparse
import logging
import math
import os
import pprint
import sys
import warnings
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from dataclasses import is_dataclass
from datetime import datetime
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union
from typing import get_args
from typing import get_origin
from typing import get_type_hints
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

import fastparquet
import geopandas as gpd
import pandas as pd
import pyproj
import yaml
from dacite import Config as DaciteConfig
from dacite import from_dict
from obspy import Inventory
from obspy import read_inventory
from obspy import UTCDateTime
from pyocto.associator import VelocityModel1D
from shapely.geometry import LineString
from shapely.geometry import Point
from shapely.geometry import Polygon

from dbclust.db import duckdb_init
from dbclust.db import duckdb_init_parquet
from dbclust.nll_binary import check_nll_patch
from dbclust.nll_binary import resolve_nll_binaries
from dbclust.read_yml import read_config

# default logger (uses hierarchical name for selective level control)
logger = logging.getLogger("dbclust.config")


@dataclass
class FilesConfig:
    """Check data path and create temporary directories

    Raises:
        NotADirectoryError: if data_path is not a directory
        e: returns os.makedirs() exception
    """

    data_path: str
    tmp_path: str
    obs_path: str
    automatic_cleanup_tmp: bool
    # YAML anchors only (run_id: &RUN_ID "...", run_root: &RUN_ROOT "..."),
    # reused by the output paths through !join; not read by the code. The
    # test harness (Utils/run_dbclust_windows.py) rewrites both lines.
    run_id: Optional[str] = None
    run_root: Optional[str] = None
    # Run tracking (formerly parallel.*).
    # Per-task application log directory (dbclust_task_*.log). Can be long and
    # nested (e.g. under a per-run directory): it is a plain directory, not
    # used for IPC sockets. Used by every executor.
    worker_log_dir: Optional[str] = "/tmp/dbclust_logs"
    task_profiles_path: Optional[str] = None  # Path to task_profiles.csv
    # Stable reference for the longest-first task sort
    task_profiles_reference_path: Optional[str] = None
    execution_summary_path: Optional[str] = None  # Path to execution_summary.csv

    def __post_init__(self):
        if not os.path.isdir(self.data_path):
            raise NotADirectoryError(f"{self.data_path} is not a directory.")

        for dir in [self.tmp_path, self.obs_path]:
            try:
                os.makedirs(dir, exist_ok=True)
            except OSError as e:
                raise OSError(f"Cannot create directory {dir}: {e}") from e


@dataclass
class PickConfig:
    """Manages and checks parameters associated with picks

    Raises:
        FileNotFoundError: if pick file is not found
        PermissionError: if pick file is not readable
        ValueError: if file type/format is not recognized
    """

    # path: str
    filenames: List[str]
    type: Union[str, None]
    P_uncertainty: float
    S_uncertainty: float
    P_proba_threshold: float
    S_proba_threshold: float
    P_proximity_threshold: float
    S_proximity_threshold: float
    start: Optional[Union[datetime, pd.Timestamp]] = None
    end: Optional[Union[datetime, pd.Timestamp]] = None
    # Geographic extent filter (optional)
    # bbox: {"min_lat": float, "max_lat": float, "min_lon": float, "max_lon": float}
    bbox: Optional[Dict[str, float]] = None
    # YAML anchor only (path: &PICK_PATH "..."), reused by filenames through
    # !join; not read by the code.
    path: Optional[str] = None

    def __post_init__(self) -> None:
        # Validate geographic extent parameters
        if self.bbox:
            required_keys = {"min_lat", "max_lat", "min_lon", "max_lon"}
            missing = required_keys - set(self.bbox.keys())
            if missing:
                raise ValueError(
                    f"bbox is missing required keys: {', '.join(sorted(missing))}. "
                    f"Required: min_lat, max_lat, min_lon, max_lon"
                )
            if self.bbox["min_lat"] >= self.bbox["max_lat"]:
                raise ValueError("bbox: min_lat must be less than max_lat")
            if self.bbox["min_lon"] >= self.bbox["max_lon"]:
                raise ValueError("bbox: min_lon must be less than max_lon")

        if self.type not in ["csv", "parquet", None]:
            raise ValueError(f"Pick file format {self.type} is not recognized !")

        if not self.type:
            return

        for f in self.filenames:
            if not os.path.exists(f):
                raise FileNotFoundError(f"File {f} does not exist !")

            if not os.access(f, os.R_OK):
                raise PermissionError(f"{f}.")

        if self.start:
            self.start = pd.to_datetime(self.start, utc=True).to_datetime64()

        if self.end:
            self.end = pd.to_datetime(self.end, utc=True).to_datetime64()

        # Check parquet or csv file
        if self.type == "parquet":
            for f in self.filenames:
                try:
                    fastparquet.ParquetFile(f)
                except Exception as e:
                    raise ValueError(f"{f} is not parquet formated: {e}")

            # expand directories to glob patterns for duckdb; keep individual
            # files as-is instead of silently dropping them
            self.filenames = [
                os.path.join(f, "**", "*.parquet") if os.path.isdir(f) else f
                for f in self.filenames
            ]
        else:
            # CSV columns (9) are:
            #   station_id, channel, phase_type, phase_time, phase_score,
            #   phase_evaluation, phase_method, event_id, agency
            # optional columns:
            #   month,year
            for f in self.filenames:
                with open(f, "r", encoding="utf-8") as file:
                    first_line = file.readline().strip()
                    nbcol = len(first_line.split(","))
                    if nbcol != 9 and nbcol != 11:
                        raise ValueError(
                            f"{f} is not a csv file or some columns are missing ({nbcol}) !\n"
                            f"{first_line}"
                        )

        # set min, max time from data, only when the config leaves one open.
        # The query reads phase_time from every pick file: each Parsl worker
        # rebuilds this config, and ~1400 workers scanning 22 datasets at once
        # on BeeGFS held a run's start for many minutes (HPC, 2026-12-14).
        if self.start is not None and self.end is not None:
            return

        if self.type == "parquet":
            conn = duckdb_init_parquet(self.filenames)
        else:
            conn = duckdb_init(self.filenames, self.type)

        rqt = "SELECT MIN(phase_time), MAX(phase_time) FROM PICKS"
        results = conn.sql(rqt).fetchall()
        if not results:
            conn.close()
            raise ValueError(f"No data found in {self.filenames}")
        min, max = results[0]
        conn.close()

        # check min, max time exists
        if not min or not max:  # pragma: no cover
            raise ValueError(f"Can't find min, max time in {self.filenames}, no data ?")

        if not self.start:
            self.start = min
        if not self.end:
            self.end = max


@dataclass
class FdsnConfig:
    """Manage different FDSN web services

    Attributes:
        debug (str): enable debug mode
        default(str): default FDSN web service URL
        url (str): FDSN web service URL dictionary

    Raises:
        URLError: if URL is not valid
    """

    default: Optional[str] = None
    hosts: Optional[Dict[str, str]] = None
    url: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.hosts:
            if self.default is not None:
                raise ValueError("FDSN default requires declared hosts !")
            # Configuration disabled: leave url unset.
            self.url = None
            return

        # check url validity for each service
        for key, value in self.hosts.items():
            if not is_valid_url(value, syntax_only=True):
                raise URLError(f"{key} URL {value} is not valid !")

        if self.default is None:
            self.url = None
        elif self.default not in self.hosts:
            raise ValueError(f"Service {self.default} not found in FDSN hosts !")
        else:
            self.url = self.hosts[self.default]

    def set_url_from_service_name(self, service: str) -> None:
        if not self.hosts:
            raise ValueError("Cannot set FDSN URL: no hosts configured !")
        if service not in self.hosts:
            raise ValueError(f"Service {service} not found in FDSN hosts !")
        self.url = self.hosts[service]

    def get_url(self) -> str:
        if self.url is None:
            raise ValueError("FDSN URL has not been configured !")
        return self.url


@dataclass
class RenameConfig:
    r"""Manage renaming rules for station codes with time-based conditions.

    example:

        rename:
            # Transformation applied systematically before the others
            before:
            - r"^([^\.]+\.[^\.]+\.[^\.]+)\.[^\.]*ZNE$": r"\1.Z"

            # Transformation applied systematically after the others
            after:
            - r"^([^\.]+\.[^\.]+\.[^\.]+)\.[^\.]*XXZ$": r"\1.SHZ"

            # Conditional transformations with date ranges
            time_windows:
            - time_window: "1970-01-01/2016-01-01"
                regex:
                - r"FR\.LBL\.00\.[H]SH.*": "FR.LBL..SH"
            - time_window: null  # Transformation with no time restriction
                regex:
                - r"FR\.AGO\.00\.[SE]H[ZNE]": "FR.AGO..SH"
                - ...
    """

    before: Optional[List[Dict[str, str]]] = None  # List of regex pattern: replacement
    after: Optional[List[Dict[str, str]]] = None  # Same for transformations after
    time_windows: List[Dict[str, Union[str, Optional[List[Dict[str, str]]]]]] = field(
        default_factory=list
    )

    def __post_init__(self):
        # Ensures structure is validated if needed
        # Explicit raises, not assert: asserts vanish under python -O.
        for time_window in self.time_windows:
            if "regex" not in time_window:
                raise ValueError(
                    "rename.time_windows: each entry must have a 'regex' key"
                )
            window = time_window.get("time_window")
            if window is not None and "/" not in window:
                raise ValueError(
                    f"rename.time_windows: invalid time_window {window!r}, "
                    "use 'YYYY-MM-DD/YYYY-MM-DD' (or null)"
                )


@dataclass
class StationConfig:
    """Configure how station coordinates are obtained.

    Coordinates can be sourced from on-disk inventories, an FDSN web service, or
    CSV fallback files providing minimal metadata. The configuration also handles
    optional blacklist/rename rules as well as thresholds for filtering stations.

    Attributes:
        fetch_method:
            Strategy used to retrieve stations ("inventory", "fdsnws" or None).
        fdsnws_url:
            Legacy URL field kept for backward compatibility; prefer ``fdsnws``.
        fdsnws:
            Configuration describing the remote FDSN endpoint to query.
        inventory_files:
            Paths to StationXML files loaded when ``fetch_method`` is "inventory".
        fallback:
            CSV files containing network/station/channel coordinates used as a
            last resort or to enrich partial inventories.
        blacklist:
            Optional list of station codes that must be ignored everywhere.
        rename:
            ``RenameConfig`` rules applied to station codes after loading.
        frequency_threshold:
            Minimum acceptable station frequency used for filtering.
        inventory:
            ``Inventory`` instance populated from StationXML files when relevant.
        info_sta:
            Reference to the loaded inventory or the FDSN URL to download.
        fallback_df:
            Pandas dataframe version of concatenated fallback CSV files.

    Raises:
        ValueError: If ``fetch_method`` does not match supported strategies.
        FileNotFoundError: If declared fallback CSV files are missing.
    """

    fetch_method: str | None
    fdsnws_url: Optional[str] = None
    fdsnws: Optional[FdsnConfig] = None
    inventory_files: Optional[List[str]] = None
    fallback: Optional[List[str]] = None
    blacklist: Optional[List[str]] = None
    rename: Optional[RenameConfig] = None
    frequency_threshold: Optional[float] = None
    inventory: Optional[Inventory] = None
    info_sta: Optional[Union[Inventory, str]] = None
    fallback_df: Optional[pd.DataFrame] = None

    def __post_init__(self) -> None:
        if self.fetch_method not in ["inventory", "fdsnws", None]:
            raise ValueError("Invalid fetch_method: should be 'inventory', 'fdsnws' or None !")

        if self.fetch_method is None and not self.fallback:
            raise ValueError("fetch_method None requires at least one fallback CSV file !")

        if self.fetch_method == "inventory":
            if not self.inventory_files:
                raise ValueError(
                    "fetch_method 'inventory' requires at least one file in inventory_files !"
                )
            self.inventory = Inventory()
            for f in self.inventory_files:
                logger.info(f"Reading inventory file {f}")
                self.inventory.extend(
                    read_inventory(
                        f,
                        level="channel",  # Don't load responses (memory optimization)
                    )
                )
                self.info_sta = self.inventory
        elif self.fetch_method == "fdsnws":
            if self.fdsnws is not None:
                try:
                    url = self.fdsnws.get_url()
                except ValueError as exc:
                    raise ValueError(
                        "fetch_method 'fdsnws' requires a configured FdsnConfig (hosts + default)."
                    ) from exc
                logger.debug(f"Using fdsnws {url} to get station coordinates.")
                self.info_sta = url
            elif self.fdsnws_url:
                logger.debug(
                    "Using legacy fdsnws_url configuration to get station coordinates."
                )
                self.info_sta = self.fdsnws_url
            else:
                raise ValueError(
                    "fetch_method 'fdsnws' requires either an FdsnConfig or legacy fdsnws_url."
                )
        else:
            logger.info("Station fetch disabled; relying on fallback CSV only.")
            self.info_sta = None
        

        if self.fallback:
            required_columns = {"network", "station", "latitude", "longitude"}
            optional_defaults = {
                "elevation": "",
                "location": "",
                "channel": "",
                "starttime": "",
                "endtime": "",
                "alias": "",
            }
            dtype_dict = {
                "network": "str",
                "station": "str",
                "location": "str",
                "channel": "str",
                "latitude": "float64",
                "longitude": "float64",
                "elevation": "float64",
                "starttime": "str",
                "endtime": "str",
                "alias": "str",
            }
            for f in self.fallback:
                logger.info(f"Reading fallback file {f}")
                if not os.path.exists(f):
                    raise FileNotFoundError(f"File {f} does not exist !")

                # Read only the columns present in the file to avoid dtype errors
                cols_in_file = pd.read_csv(f, nrows=0).columns.tolist()
                dtype_for_read = {k: v for k, v in dtype_dict.items() if k in cols_in_file}

                try:
                    df = pd.read_csv(f, dtype=dtype_for_read)
                except (TypeError, ValueError) as err:
                    raise ValueError(
                        "Fallback CSV parsing failed: ensure latitude/longitude/elevation "
                        "columns contain numeric values only."
                        f" File '{f}' raised: {err}"
                    ) from err

                missing_required = required_columns - set(df.columns)
                if missing_required:
                    raise ValueError(
                        "Fallback CSV is missing required columns: "
                        f"{', '.join(sorted(missing_required))}. "
                        f"Required: {', '.join(sorted(required_columns))}."
                    )

                # Add missing optional columns with default values
                for col, default in optional_defaults.items():
                    if col not in df.columns:
                        logger.info(
                            f"Fallback CSV '{f}': missing optional column '{col}', "
                            f"using default '{default or 'empty string'}'"
                        )
                        df[col] = default

                # if no elevation defined set to 0.0
                df["elevation"] = pd.to_numeric(df["elevation"], errors="coerce")
                df["elevation"] = df["elevation"].fillna(0.0)
                #  else set to empty string
                df = df.fillna("")

                # if "dateFrom" is empty, replace it with "1970-01-01"
                df["starttime"] = df["starttime"].replace("", "1970-01-01T00:00:00Z")
                # if "dateTo" is empty, replace it with "2100-01-01"
                df["endtime"] = df["endtime"].replace("", "2100-01-01T00:00:00Z")
                # Convert to UTCDateTime
                df["starttime"] = df["starttime"].apply(lambda x: UTCDateTime(x))
                df["endtime"] = df["endtime"].apply(lambda x: UTCDateTime(x))

                if self.fallback_df is None:
                    self.fallback_df = df
                else:
                    self.fallback_df = pd.concat(
                        [self.fallback_df, df], ignore_index=True
                    )


@dataclass
class TimeConfig:
    """
    Configuration class for time settings.
    """

    time_window: int  # minutes
    overlap_window: int  # seconds
    # Duration of each time partition (one task per partition), formerly
    # time.partition_duration. Part of the resume fingerprint.
    partition_duration: str = "1D"
    # Rule 1 (core.py window loop) deletes an accepted event whose first pick
    # falls in the window overlap zone, on the assumption that the next window
    # re-detects it with more picks. That re-detection can fail the post-NLL
    # gate, losing the event entirely (proof case 2026-12-23: an INGV-anchored
    # event accepted in window 1/6, deleted by Rule 1, re-detected in window
    # 2/6 as a deferred-phase mega-cluster and rejected at the mixed ps=0
    # gate). When True (default), an accepted event carrying a catalog anchor
    # (agency event_id in its picks) is kept as an in-memory fallback (***K,
    # excluded from intermediate flushes) instead of being deleted; its phases
    # are still deferred for next-window re-clustering. If a later window of
    # the same partition re-detects the event (shared catalog anchor, or
    # >= 3 shared picks covering >= half of the smaller pick set), the
    # fallback is superseded (***X) and dropped in favor of the new version;
    # otherwise it is written out by the partition's final save.
    keep_anchored_overlap_events: bool = True
    # Maximum preferred-origin time difference (s) for an anchor-only ***X
    # supersede match (Rule 1 ***K fallback re-detected in a later window):
    # two events sharing a single catalog event_id count as the same event
    # only if their preferred origins are this close, because one
    # mis-associated catalog pick can tag two DISTINCT events with the same
    # event_id (2017-11-17 aftershock case). The pick-overlap criterion
    # (>= 3 shared picks covering >= half of the smaller pick set) does not
    # need this constraint.
    fallback_supersede_max_origin_dt_s: float = 5.0
    # Computed by get_time_partitions(), not read from YAML
    time_partitions: Optional[List] = None

    def get_time_partitions(self, pick_cfg: "PickConfig") -> List:
        """Split [pick.start, pick.end] into partition_duration slices."""
        # Convert cleanly to Timestamp and round
        start = pd.to_datetime(pick_cfg.start).replace(second=0, microsecond=0)
        original_end = pd.to_datetime(pick_cfg.end)

        end = original_end.replace(second=0, microsecond=0)
        if original_end > end:
            end += pd.Timedelta(minutes=1)

        if start >= end:
            raise ValueError(
                f"Empty time range: pick start ({start}) must be before pick "
                f"end ({end})."
            )

        duration = pd.Timedelta(self.partition_duration)
        total_duration = end - start
        nb_full_partitions = math.floor(total_duration / duration)
        remainder = total_duration % duration

        if remainder > pd.Timedelta(0):
            nb_full_partitions = nb_full_partitions + 1
        end = start + nb_full_partitions * duration
        logger.info(
            f"start: {start}, end: {end}, duration: {duration}, nb_partitions: {nb_full_partitions}"
        )

        time_divisions = pd.date_range(
            start=start, end=end, freq=duration, inclusive="left"
        ).to_list()

        adjusted_time_divisions = [(s, s + duration) for s in time_divisions]
        return adjusted_time_divisions


@dataclass
class ClusterConfig:
    """Manages and checks parameters associated with cluster

    Raises:
        FileExistsError: if pre_computed_tt_matrix_file already exists
    """

    min_cluster_size: int
    min_station_count: int
    min_station_with_P_and_S: int
    average_velocity: float
    min_picks_common: int
    # Station score threshold to accept a localized event (None = disabled)
    min_station_score: Optional[float] = None
    max_search_dist: Optional[float] = None
    pre_computed_tt_matrix_file: Optional[str] = None
    # Include HDBSCAN noise picks in PyOcto aggregation (as an additional cluster)
    include_noise_in_aggregation: bool = False
    # Minimum S/P pick ratio to accept a localized event (None = disabled)
    min_ps_ratio: Optional[float] = None
    # Wilson upper-bound z for adaptive ps_ratio threshold (None = fixed threshold)
    # Reject only when wilson_high(n_ps, n_stations, z) < min_ps_ratio.
    # Recommended: 1.645 (90% confidence). None = legacy fixed threshold.
    min_ps_ratio_wilson_z: Optional[float] = None
    # Force clusters with known event_id through pre-NLL filters even if they fail thresholds
    force_keep_catalog_events: bool = False
    apparent_vp: Optional[float] = 6.0               # apparent P-wave velocity (km/s)
    apparent_vs: Optional[float] = 3.5               # apparent S-wave velocity (km/s)
    # HDBSCAN cluster selection method: "eom" (default) or "leaf"
    # "leaf" splits at finest granularity — better for separating co-located events
    # "eom" merges sub-clusters upward — better recall for small/isolated events
    cluster_selection_method: str = "eom"
    # If False, HDBSCAN puts all picks in noise when no multi-cluster structure is found.
    # Useful to avoid mega-clusters; noise picks are then passed to PyOcto.
    allow_single_cluster: bool = True
    # Clip the pseudo-TT matrix to this value (s) before HDBSCAN; 0 = no clip
    tt_clip_seconds: float = 0.0
    # HDBSCAN min_samples (density smoothing). 1 = historical behaviour;
    # None = HDBSCAN default (min_samples = min_cluster_size).
    hdbscan_min_samples: Optional[int] = 1
    # Event-ID merge guard: minimum picks per cluster for a shared event_id.
    # If None, defaults to min_picks_common.
    eventid_shared_min_picks_per_cluster: Optional[int] = None
    # Event-ID merge guard: minimum number of distinct shared event_ids.
    eventid_shared_min_distinct_ids: int = 2
    # Event-ID merge guard on PyOcto clusters, for a merge driven by a shared
    # event_id only (fewer than min_picks_common common picks):
    # - refused when the picks are moveout-INCOMPATIBLE, whatever the
    #   prelocation separation (two clusters whose picks cannot come from a
    #   single wavefront are distinct earthquakes; co-located repeaters have
    #   close prelocations but incompatible moveout -- without this veto one
    #   mis-associated catalog pick merges two distinct events);
    # - otherwise refused when the pseudo travel time between the two PyOcto
    #   prelocations, sqrt(dt_origin^2 + (epicentral_distance /
    #   average_velocity)^2), exceeds this value (s), unless the picks are
    #   moveout-compatible. None = disabled.
    # Not comparable with max_search_dist: that one bounds the pseudo travel
    # time between two *picks*, which spread over the network aperture, hence
    # a large value. Two prelocations of the same earthquake only differ by the
    # location error, hence a much smaller threshold (typically 20-40 s).
    eventid_merge_max_tt_s: Optional[float] = None
    # A far prelocation is not proof of two earthquakes: a cluster made of
    # distant stations only gets a poorly constrained one. A refusal is
    # overruled when the picks themselves are moveout-compatible: for each
    # cross pair of picks of the same family (P-P, S-S) at stations d km
    # apart, |dt| <= d / v (one wavefront cannot be seen with a larger delay).
    # The overrule needs at least eventid_merge_moveout_min_picks checkable
    # picks on each side and a fraction of compatible pairs of at least
    # eventid_merge_moveout_min_fraction; otherwise the refusal stands.
    # Symmetrically, a close prelocation is not proof of one earthquake:
    # moveout-INCOMPATIBLE picks veto the merge even when the prelocations
    # are close (co-located repeaters) — but only when the violations are
    # SEVERE (see eventid_merge_moveout_severe_median). Marginal violations
    # (ratio dt/(d/v) just above 1) come from velocity-model mismatch (the
    # bound uses vp/vs while real Pg/Sg can be slower) and pick noise: the
    # picks are still consistent with a single wavefront, so the merge
    # decision falls back to the prelocation separation (allowed when close,
    # refused when far), like an undetermined verdict.
    eventid_merge_moveout_min_fraction: float = 0.95  # 0.9 re-merged 3 real events (validated on 52 windows)
    eventid_merge_moveout_min_picks: int = 3
    eventid_merge_moveout_vp: float = 6.0  # km/s, P bound (independent from leiden_vp)
    eventid_merge_moveout_vs: float = 3.5  # km/s, S bound (independent from leiden_vs)
    # Severity threshold on the moveout violations of an event-id-only merge
    # whose compatible fraction is below eventid_merge_moveout_min_fraction.
    # The incompatibility vetoes the merge (whatever the prelocation
    # separation) only when it is severe: at least one checked pair with
    # ratio dt/(d/v) > 2 (delay beyond twice the inter-station travel time,
    # impossible for a single wavefront) OR a median violating ratio above
    # this value. Bench evidence 2026-12-26 (day 2014-07-09 + close_in_time +
    # 2017-11-17 repeater repro): the 02:45 fragments of sihex2014BP25s02j7Q
    # refused at fraction 0.88-0.94 have median 1.02-1.04, max <= 1.66 and
    # zero pair above 2 — marginal, merge allowed again; distinct-event
    # merges (repeaters, teleseism trains) show pairs above 2 or median
    # above 1.5 — veto kept.
    eventid_merge_moveout_severe_median: float = 1.5
    
    # Clustering algorithm: "hdbscan" (default) or "leiden"
    # Leiden uses graph community detection (CPM objective) instead of density-based
    # clustering. Requires: uv pip install leidenalg python-igraph
    clustering_method: str = "hdbscan"
    # Leiden CPM resolution γ: higher → more, smaller communities. Typical range 0.01–0.2.
    leiden_resolution: float = 0.05
    # Leiden edge weight σ (s) in exp(-d/σ). None → max_search_dist / 2.
    leiden_edge_weight_scale: Optional[float] = None
    # Multiplicative boost for same-station P-S edge weights.
    # Must be >> 1/leiden_resolution to guarantee P and S stay in the same community.
    leiden_ps_boost_factor: float = 100.0
    # Minimum edge weight threshold: edges below this value are dropped after boost.
    # Boosted P-S same-station edges are always kept.
    # 0.0 disables the filter.
    leiden_min_edge_weight: float = 0.0
    # Moveout compatibility filter: drop PP edges with |dt| > dist/vp and
    # SS edges with |dt| > dist/vs (PS pairs unfiltered). vp/vs must be
    # LOWER bounds on the source-depth velocity: raising them tightens the
    # bound and removes more edges. 0.0 = disabled.
    leiden_vp: float = 6.0  # P-wave velocity for moveout compatibility filter (km/s)
    leiden_vs: float = 3.5  # S-wave velocity for moveout compatibility filter (km/s)


    # Re-cluster oversized HDBSCAN clusters with Leiden as a fallback.
    # HDBSCAN-only: ignored when clustering_method = "leiden".
    mega_cluster_fallback_leiden: bool = False
    # A cluster is a "mega-cluster" if it holds more than this fraction of all picks …
    mega_cluster_threshold: float = 0.8
    # … AND has at least this many picks in absolute terms.
    mega_cluster_min_size: int = 150
    # Leiden resolution used specifically for mega-cluster fallback re-clustering.
    # Higher than leiden_resolution to produce coarser communities on mixed pools.
    mega_cluster_leiden_resolution: float = 0.1
    # After Leiden clustering, run HDBSCAN on Leiden noise picks to recover missed events.
    leiden_hdbscan_fallback: bool = False
    # Leiden clusters with stability below this threshold are dissolved into the HDBSCAN pool.
    # 0.0 = only noise goes to HDBSCAN (no unstable cluster dissolution).
    leiden_min_stability: float = 0.0
    # Stability threshold to override min_station_with_P_and_S rejection (pre-NLL).
    # If cluster stability > this value, the cluster is sent to NLL even with few P+S stations.
    # 0.0 = disabled.
    min_station_with_P_and_S_stability_override: float = 0.0
    # Station score threshold to override min_station_with_P_and_S rejection (pre-NLL).
    # station_score = sum(2.0 if P+S, 1.0 if P-only, 0.5 if S-only) per station.
    # If score >= this value, the cluster is sent to NLL even with few P+S stations.
    # 0.0 = disabled. Typical: 8.0 (e.g. event with 9 P-only stations → score ≈ 10.0).
    min_station_with_P_and_S_score_override: float = 0.0
    # Post-NLL: minimum cluster stability to rescue a MIXED ps=0 event (P and S
    # phases but no station holding both, no catalog event_id in its picks) that
    # also clears min_station_with_P_and_S_score_override and p_only_max_rms.
    # Default 0.10 = bench-validated value (see evidence below), so configs
    # that omit the key get the rescue instead of silently losing real
    # mixed ps=0 events; 0.0 explicitly disables the rescue (mixed ps=0
    # events are then always rejected).
    # Bench evidence 2026-12-26 (day 2014-07-09 + close_in_time, main vs
    # fix/eventid-merge-moveout): the three real mixed ps=0 events lost by the
    # d06b939 gate (sihex2014BP2-9lDMSw, sihex2014BP3BWc-9cQ,
    # sihex2014BP3Bzld_rQ) score 8.0-11.5 with stability 0.119-0.219, while the
    # 2022-07-24 teleseism-train ghost (sihex2022BeSTFjA_EQ, 3 P + 8 S) scores
    # 7.0/0.148 and the dubious Q=E close_in_time events (2019-09-24 00:57:18
    # and 00:59:59) score 8.0-8.5 with stability 0.080-0.086. score >= 8.0 AND
    # stability >= 0.10 separates all nine labelled cases cleanly.
    ps0_mixed_min_stability: float = 0.10
    # Post-NLL: accept an event with no P+S station at all if its NLL RMS is
    # below this value (s). null = such events are always rejected.
    p_only_max_rms: Optional[float] = 1.0
    # Post-NLL: reject an event with at most small_event_max_station_count
    # used stations if its NLL RMS exceeds small_event_max_rms (s). With 3-4
    # stations a combination of noise picks still fits, with a larger RMS
    # than a real event. With the EDT methods the NLL "RMS" is
    # sqrt(origin-time variance). null = disabled.
    small_event_max_station_count: int = 4
    small_event_max_rms: Optional[float] = None

    def __post_init__(self) -> None:
        if self.pre_computed_tt_matrix_file:
            self.tt_matrix_save = True
            if os.path.exists(self.pre_computed_tt_matrix_file):
                raise FileExistsError(
                    f"File {self.pre_computed_tt_matrix_file} already exists !"
                )
        else:
            self.tt_matrix_save = False


@dataclass
class ReservePickConfig:
    """Configure the reserve S-pick consolidation (see plan v6).

    Builds a "reserve pool" of S picks whose probability is below the main
    import threshold (``pick.S_proba_threshold``) but not below
    ``S_proba_threshold_low``. Between NLL pass 1 and pass 2, for each
    station of an event holding an active P and no S pick at all, exactly
    one reserve S candidate matching the S travel time predicted from the
    pass-1 origin (homogeneous Vp/Vs model) may be consolidated into the
    event. Only S picks are ever completed — never P.

    Requires ``relocation.double_pass`` (the consolidation hook lives in
    the pass 1 -> pass 2 branch of nll_localisation). Ignored (disabled
    with a warning) in "reloc" config mode: the relocate CLI paths have no
    reserve pool.

    Attributes:
        enable: opt-in switch (default False).
        S_proba_threshold_low: lower bound of the reserve S band
            (S_proba_threshold_low <= score < pick.S_proba_threshold).
        tt_tolerance_s: tolerance (s) around the predicted absolute S
            travel time. Must absorb the pass-1 origin depth error.
        ps_diff_tolerance_s: tolerance (s) around the predicted S-P
            difference d*(1/vs - 1/vp) vs the observed one.
        ps_count_weight: weight of a reserve-completed P+S station in
            ps_with_both (min_station_with_P_and_S gate, ps_ratio).
        max_station_dist_km: maximum epicenter-station distance (km) used
            to bound the S-P delay, max_station_dist_km * (1/vs - 1/vp), of
            the pre-NLL bypass window. None -> derived from
            cluster.max_search_dist (pseudo travel time, s) *
            cluster.average_velocity (km/s).
        vp, vs: homogeneous P / S velocities (km/s) used to predict the S
            time and the S-P delay. Independent from cluster.leiden_vp /
            leiden_vs, which are 0.0 when the Leiden moveout filter is
            disabled.
        include_orphan_picks: also put in the pool the window's ORPHAN
            picks — active picks (above the import thresholds) that PyOcto
            put in no event. An orphan S completes a station like a reserve
            S but counts fully (weight 1.0). Orphans are valid for their own
            localization round only (never carried in the rolling pool).
        complete_p: also complete P picks, from orphan P picks only (the
            reserve band holds no P): a station with no P in the event, no
            farther than its farthest active arrival, whose orphan P matches
            the predicted P time (and the S-P delay when it has an active S).
            Requires include_orphan_picks. Recovers an event PyOcto found
            with too few picks (e.g. 2012-10-05 19:18:45, rejected by the
            2 P+S stations rule without its orphan CT31 P).
        p_tt_tolerance_s: tolerance (s) around the predicted absolute P
            travel time for complete_p.
        tt_bias_correction: "none" (default), "median" or "linear". Shift
            the homogeneous-model predictions (P and S) by the event's own
            systematic offset, measured on its active arrivals: "median" a
            constant, "linear" a + b*distance (robust Theil-Sen fit, within
            the fitted distance range only), falling back to the median
            when it is not reliable. Absorbs the gap between the homogeneous
            vp/vs and NLL's 1D model plus the pass-1 depth error, so the
            tolerances can stay tight. Applies to reserve S too.
        tt_bias_min_picks: active picks of the phase needed for a correction.
        tt_bias_linear_min_picks, tt_bias_linear_min_span_km: picks and
            distance span needed for the linear fit.
        tt_bias_max_abs_s: no correction when the event's median bias
            exceeds it in absolute value (the linear fit, too, must stay
            within it at both ends of its range). A larger offset signals a
            bad pass-1 origin or a homogeneous model unfit for the event
            (regional Pn), not a model mismatch: on 2014-07-09 biases up to
            117 s were measured, and -2.4 s on a PHASENET-only D event it
            let in. Pair/half events completed by it stay under 1.4 s.
    """

    enable: bool = False
    S_proba_threshold_low: float = 0.3
    tt_tolerance_s: float = 1.0
    ps_diff_tolerance_s: float = 0.5
    ps_count_weight: float = 0.5
    max_station_dist_km: Optional[float] = None
    vp: float = 6.0
    vs: float = 3.5
    include_orphan_picks: bool = False
    complete_p: bool = False
    p_tt_tolerance_s: float = 0.5
    tt_bias_correction: str = "none"
    tt_bias_min_picks: int = 3
    tt_bias_linear_min_picks: int = 5
    tt_bias_linear_min_span_km: float = 20.0
    tt_bias_max_abs_s: float = 1.5


def validate_eventid_merge_config(cluster: Optional["ClusterConfig"]) -> None:
    """Validate the event-ID merge guard parameters (called by DBClustConfig).

    Free function so it can be unit-tested without a configuration file.

    Raises:
        ValueError: when a parameter is out of range.
    """
    if cluster is None:
        return
    if cluster.eventid_merge_max_tt_s is not None and cluster.eventid_merge_max_tt_s <= 0:
        raise ValueError(
            "cluster.eventid_merge_max_tt_s must be > 0 (or null to disable the guard)."
        )
    if not 0 < cluster.eventid_merge_moveout_min_fraction <= 1:
        raise ValueError(
            "cluster.eventid_merge_moveout_min_fraction must be in ]0, 1] "
            f"(got {cluster.eventid_merge_moveout_min_fraction})."
        )
    if cluster.eventid_merge_moveout_min_picks < 1:
        raise ValueError(
            "cluster.eventid_merge_moveout_min_picks must be >= 1 "
            f"(got {cluster.eventid_merge_moveout_min_picks})."
        )
    if not 0 < cluster.eventid_merge_moveout_vs < cluster.eventid_merge_moveout_vp:
        raise ValueError(
            "cluster.eventid_merge_moveout_vp and _vs must satisfy 0 < vs < vp "
            f"(got vp={cluster.eventid_merge_moveout_vp}, vs={cluster.eventid_merge_moveout_vs})."
        )


def warn_ignored_relocation_uncertainty(
    relocation: Optional["RelocationConfig"], config_type: str
) -> bool:
    """Warn when relocation.force_uncertainty/P_uncertainty/S_uncertainty are
    set in a dbclust (std) config, which ignores them.

    The dbclust pipeline sets every pick uncertainty from pick.P_uncertainty /
    pick.S_uncertainty at import; only `relocate` (config_type "reloc") applies
    the relocation.* values. Free function so it can be unit-tested without a
    configuration file.

    Returns:
        True if a warning was emitted.
    """
    if relocation is None or config_type == "reloc":
        return False
    if not (
        relocation.force_uncertainty
        or relocation.P_uncertainty is not None
        or relocation.S_uncertainty is not None
    ):
        return False
    logger.warning(
        "relocation.force_uncertainty / P_uncertainty / S_uncertainty are "
        "ignored by dbclust, which sets pick uncertainties from "
        "pick.P_uncertainty / pick.S_uncertainty; they only apply to `relocate`."
    )
    return True


def validate_reserve_pick_config(
    reserve_pick: Optional[ReservePickConfig],
    S_proba_threshold: Optional[float],
    double_pass: bool,
    config_type: str = "std",
) -> None:
    """Cross-section validation for reserve_pick (called by DBClustConfig).

    Kept as a free function so it can be unit-tested without loading a full
    configuration file.

    Raises:
        ValueError: when the reserve configuration is inconsistent.
    """
    if reserve_pick is None or not reserve_pick.enable:
        return

    if config_type == "reloc":
        # No reserve pool exists on the relocate CLI paths: warn and
        # disable instead of raising, so a single config file can serve
        # both the processing and the relocation pipelines.
        logger.warning(
            "reserve_pick.enable=true ignored in 'reloc' config mode "
            "(no reserve pool available) — disabling reserve consolidation."
        )
        reserve_pick.enable = False
        return

    if not double_pass:
        raise ValueError(
            "reserve_pick.enable requires relocation.double_pass: the "
            "consolidation hook lives between NLL pass 1 and pass 2."
        )

    if S_proba_threshold is None or (
        reserve_pick.S_proba_threshold_low >= S_proba_threshold
    ):
        raise ValueError(
            "reserve_pick.S_proba_threshold_low must be strictly lower than "
            "pick.S_proba_threshold (the global import threshold is never "
            "lowered — the reserve pool is an additional read-only band)."
        )

    if not 0 < reserve_pick.ps_count_weight <= 1:
        raise ValueError(
            "reserve_pick.ps_count_weight must be in ]0, 1] "
            f"(got {reserve_pick.ps_count_weight})."
        )

    if reserve_pick.tt_tolerance_s <= 0 or reserve_pick.ps_diff_tolerance_s <= 0:
        raise ValueError(
            "reserve_pick.tt_tolerance_s and ps_diff_tolerance_s must be > 0."
        )

    if (
        reserve_pick.max_station_dist_km is not None
        and reserve_pick.max_station_dist_km <= 0
    ):
        raise ValueError(
            "reserve_pick.max_station_dist_km must be > 0 (or unset)."
        )

    if reserve_pick.complete_p and not reserve_pick.include_orphan_picks:
        raise ValueError(
            "reserve_pick.complete_p requires reserve_pick.include_orphan_picks "
            "(P picks are only ever completed from orphan picks)."
        )

    if reserve_pick.p_tt_tolerance_s <= 0:
        raise ValueError("reserve_pick.p_tt_tolerance_s must be > 0.")

    if reserve_pick.tt_bias_correction not in ("none", "median", "linear"):
        raise ValueError(
            "reserve_pick.tt_bias_correction must be none, median or linear "
            f"(got {reserve_pick.tt_bias_correction!r})."
        )
    if reserve_pick.tt_bias_min_picks < 2:
        raise ValueError("reserve_pick.tt_bias_min_picks must be >= 2.")
    if reserve_pick.tt_bias_linear_min_picks < max(3, reserve_pick.tt_bias_min_picks):
        raise ValueError(
            "reserve_pick.tt_bias_linear_min_picks must be >= 3 and >= tt_bias_min_picks."
        )
    if reserve_pick.tt_bias_linear_min_span_km <= 0:
        raise ValueError("reserve_pick.tt_bias_linear_min_span_km must be > 0.")
    if reserve_pick.tt_bias_max_abs_s <= 0:
        raise ValueError("reserve_pick.tt_bias_max_abs_s must be > 0.")

    if not 0 < reserve_pick.vs < reserve_pick.vp:
        raise ValueError(
            "reserve_pick.vp and vs must satisfy 0 < vs < vp "
            f"(got vp={reserve_pick.vp}, vs={reserve_pick.vs})."
        )


@dataclass
class NonLinLocVelocityProfile:
    name: str
    template: str
    template_file: Optional[str] = None


@dataclass
class NonLinLocConfig:
    """Manages and checks parameters associated with NonLinLoc

    Raises:
        FileNotFoundError: when binaries, template can't be found
        NotADirectoryError: when time or template dir do not exist
        ValueError: when default_velocity_profile is not defined
    """

    loc_method: str
    time_path: str
    template_path: str
    default_velocity_profile: str
    velocity_profiles: List[NonLinLocVelocityProfile]
    verbose: bool
    enable_scatter: bool
    default_template_file: Optional[str] = None
    # NLL discards any location with fewer phases than this. Defaults to a flat
    # 4 regardless of cluster.min_station_count / min_station_with_P_and_S — on
    # the pre-refactor pipeline this was auto-derived as
    # min_station_count + min_station_with_P_and_S (often >4). Set this
    # explicitly in your config if you rely on that stricter behavior; the
    # post-localization min_station_with_P_and_S check (NllLoc) still applies
    # independently of this NLL-level cutoff.
    min_phase: Optional[int] = 4
    # Decimation factor given to scat2latlon when enable_scatter is on: 1 keeps every scatter sample NLLoc
    # wrote (LOCSEARCH's nScatterSample), 10 (the historical value) keeps one in ten.
    scatter_decim: int = 10
    # NLLoc LOCHYPOUT directive: which hypocenter NLLoc saves as the origin.
    # SAVE_NLLOC_ALL (default, historical behaviour) saves the maximum-likelihood
    # hypocenter (center of the best octree cell); SAVE_NLLOC_EXPECTATION saves
    # the probability-weighted expectation (sub-cell precision, never quantized,
    # residuals/RMS recomputed on the scatter points).
    hypout: str = "SAVE_NLLOC_ALL"
    # NonLinLoc binaries. Unset: $DBCLUST_NLL_BIN_DIR, then the PATH, then
    # ~/github/nll/bin (nll_install.sh); scat2latlon defaults to the directory
    # of NLLoc. See dbclust/nll_binary.py.
    nlloc_bin: Optional[str] = None
    scat2latlon_bin: Optional[str] = None
    # Refuse an NLLoc without the dbclust patch (patch/nll/NLLocLib.patch,
    # checked with "NLLoc -v"). false: accept it with a warning, for runs
    # that deliberately use stock NLLoc.
    require_patch: bool = True

    def __post_init__(self) -> None:
        if self.scatter_decim < 1:
            raise ValueError(f"nll.scatter_decim must be >= 1, got {self.scatter_decim}")
        self.hypout = str(self.hypout).strip().upper()
        if self.hypout not in ("SAVE_NLLOC_ALL", "SAVE_NLLOC_EXPECTATION"):
            raise ValueError(
                "nll.hypout must be SAVE_NLLOC_ALL or SAVE_NLLOC_EXPECTATION, "
                f"got {self.hypout!r}"
            )
        self.nlloc_bin, self.scat2latlon_bin = resolve_nll_binaries(
            self.nlloc_bin, self.scat2latlon_bin
        )
        check_nll_patch(self.nlloc_bin, require_patch=self.require_patch)

        if not os.path.isdir(self.time_path):
            raise NotADirectoryError(f"{self.time_path} is not a directory")

        if not os.path.isdir(self.template_path):
            raise NotADirectoryError(f"{self.template_path} is not a directory")

        for profile in self.velocity_profiles:
            # find default velocity profile
            if self.default_velocity_profile == profile.name:
                self.default_template_file = os.path.join(
                    self.template_path, profile.template
                )
            # update
            profile.template_file = os.path.join(self.template_path, profile.template)

        if not self.default_template_file:
            raise ValueError(
                f"Referenced template {self.default_velocity_profile} is not defined !"
            )

        if not os.path.exists(self.default_template_file):
            raise FileNotFoundError(
                f"File {self.default_template_file} does not exist !"
            )


@dataclass
class RelocationConfig:
    P_time_residual_threshold: Union[float, None]
    S_time_residual_threshold: Union[float, None]
    double_pass: bool
    keep_manual_picks: bool
    use_deactivated_arrivals: bool
    force_uncertainty: bool = False
    P_uncertainty: Optional[float] = None
    S_uncertainty: Optional[float] = None
    gap_dist_max_km: Optional[float] = None
    closest_station_dist_km: Optional[float] = None
    dist_km_cutoff: Optional[float] = None

    # enable pick relabeling based on pick zone and score threshold
    # supersed P and S time residual threshold
    # the pick zone is defined in the zones section
    use_pick_zone: Optional[bool] = False
    # only used if use_pick_zone is True
    # relabel pick if score is above this threshold
    min_score_threshold_pick_zone: Optional[float] = 1
    enable_relabel_pick_zone: Optional[bool] = False
    # remove outliers from pick zone
    enable_cleanup_pick_zone: Optional[bool] = False
    # minimum distance (degrees) to epicenter to allow pick relabeling
    # picks closer than this threshold are not relabeled (avoids polygon overlap near origin)
    min_dist_relabel_deg: Optional[float] = 0.0
    # remove all picks (including manual) with NLLoc time_weight below this threshold
    # catches clock-drift issues where NLLoc down-weights all phases from an affected station
    # set to null to disable
    min_time_weight: Optional[float] = None
    # apply P/S time residual thresholds even when use_pick_zone is True
    # picks inside a polygon but with large residuals will still be removed
    enable_residual_threshold_with_pick_zone: Optional[bool] = False
    # detect pass 2 degradation: warn if RMS_pass2 > RMS_pass1 * factor
    # set to null to disable detection entirely
    pass2_degradation_factor: Optional[float] = None
    # if True AND degradation is detected, revert to pass 1 as preferred origin
    pass2_fallback: Optional[bool] = False
    # --- Time weight outlier detection (MAD-based) ---
    # Enable statistical outlier detection for abnormally low time_weight values
    # Uses Median Absolute Deviation (MAD): removes picks with time_weight < median - k*MAD
    enable_time_weight_outlier_filter: Optional[bool] = False
    # MAD sensitivity factor: higher = less aggressive (3.0 ≈ 3-sigma equivalent)
    time_weight_outlier_mad_factor: Optional[float] = 3.0
    # Minimum number of picks required to compute MAD statistics
    time_weight_outlier_min_picks: Optional[int] = 5
    # Absolute threshold: remove picks with time_weight below this value (regardless of MAD)
    # Useful for extreme cases with many zero weights (e.g., 0.1)
    time_weight_outlier_absolute_threshold: Optional[float] = None
    # --- Time residual outlier detection (MAD-based) ---
    # Detects two-source clusters that a mixed NLL fit hides behind a
    # "good" RMS: a compact group of picks fits, the rest is offset by
    # seconds. The pass-2 (zone-model) residuals make the split visible
    # even though time_weight stays "normal" on both groups.
    # MAD rule on the pass-2 residuals (seconds, absolute value): flag
    # arrivals with |residual| > median + k*MAD, then feed them to the
    # existing pass-3 machine (relocate without them; reject the event
    # if it relied on them and too few consistent picks remain).
    # Off by default: on well-conditioned events the flag set is empty.
    enable_residual_outlier_filter: Optional[bool] = False
    # MAD sensitivity factor for the residual filter (higher = less aggressive)
    residual_outlier_mad_factor: Optional[float] = 3.0
    # minimum number of weighted arrivals (time_weight > 0) to compute the
    # residual statistics; null-weight arrivals are excluded from the stats
    residual_outlier_min_picks: Optional[int] = 5
    # absolute floor (s) of the residual threshold: on well-fitted events
    # median + k*MAD stays well below it, so in practice this floor is the
    # effective threshold; it also makes a null MAD harmless
    residual_outlier_abs_floor_s: Optional[float] = 2.0
    # --- Fixed depth ---
    # Force the hypocenter depth (km, 0 = surface) on any template: LOCGRID is
    # reduced to a thin depth interval at this depth and LOCSEARCH refined (see
    # apply_fixed_depth_to_conf). null = free depth.
    fixed_depth_km: Optional[float] = None
    # multiplier of LOCSEARCH OCT nx, ny when the depth is fixed (16 16 -> 32 32)
    fixed_depth_xy_refine: Optional[int] = 2
    # thickness (km) of the depth interval [D, D + thickness] searched by NLLoc when the depth is fixed
    fixed_depth_search_thickness_km: Optional[float] = 1.0


@dataclass
class QuakemlConfig:
    event_prefix: str
    smi_base: str
    agency_id: str
    author: str
    evaluation_mode: str
    method_id: str
    model_id: Optional[str] = None


@dataclass
class CatalogConfig:
    """Manages and checks parameters associated with catalog writing

    Raises:
        OSError: if path can't be created
        PermissionError: if path is not writable
    """

    keep_not_existing_event: bool
    enable_quakeml_file: bool
    qml_path: str
    qml_base_filename: str
    event_flush_count: int
    #
    enable_sqlite: bool
    sqlite_db_path: str
    sqlite_db_filename: str
    sqlite_db_fullpath: Optional[str] = None
    keep_temp_db_after_merge: bool = False
    temp_db_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if self.enable_quakeml_file:
            if not os.path.exists(self.qml_path) or not os.path.isdir(self.qml_path):
                try:
                    os.makedirs(self.qml_path, exist_ok=True)  # concurrent workers may create it first
                except OSError as e:
                    raise OSError(f"Can't create directory {self.qml_path}: {e}") from e

            if not os.access(self.qml_path, os.W_OK):
                raise PermissionError(f"Can't write in {self.qml_path} directory.")

        if self.enable_sqlite:
            if not os.path.exists(self.sqlite_db_path) or not os.path.isdir(
                self.sqlite_db_path
            ):
                try:
                    os.makedirs(self.sqlite_db_path, exist_ok=True)  # concurrent workers may create it first
                except OSError as e:
                    raise OSError(
                        f"Can't create directory {self.sqlite_db_path}: {e}"
                    ) from e

            if not os.access(self.sqlite_db_path, os.W_OK):
                raise PermissionError(
                    f"Can't write in {self.sqlite_db_path} directory."
                )
            self.sqlite_db_fullpath = os.path.join(
                self.sqlite_db_path, self.sqlite_db_filename
            )

        if self.temp_db_dir is not None:
            if not os.path.exists(self.temp_db_dir) or not os.path.isdir(
                self.temp_db_dir
            ):
                try:
                    os.makedirs(self.temp_db_dir, exist_ok=True)  # concurrent workers may create it first
                except OSError as e:
                    raise OSError(
                        f"Can't create directory {self.temp_db_dir}: {e}"
                    ) from e

            if not os.access(self.temp_db_dir, os.W_OK):
                raise PermissionError(
                    f"Can't write in {self.temp_db_dir} directory."
                )


@dataclass
class Zone:
    name: str
    velocity_profile: str
    polygon: List[List[float]]
    picks_delimiter: List[Dict[str, List[List[float]]]] = field(default_factory=list)
    mu: Optional[List[Dict[str, float]]] = None
    sigma: Optional[List[Dict[str, float]]] = None

    def __str__(self) -> str:
        txt = f"zone:\n\tname: '{self.name}'\n\tprofile: '{self.velocity_profile}'\n\tpolygon: {self.polygon}"
        txt += "\n\tpicks_delimiter:"
        for item in self.picks_delimiter:
            for key, value in item.items():
                txt += f"\n\t\t{key}: {value}"

        return txt


_WGS84_TO_LAMBERT2 = None


def _wgs84_to_lambert2_transformer() -> pyproj.Transformer:
    """WGS84 (lon, lat) -> Lambert II (x, y) transformer, built once per process."""
    global _WGS84_TO_LAMBERT2
    if _WGS84_TO_LAMBERT2 is None:
        _WGS84_TO_LAMBERT2 = pyproj.Transformer.from_crs(
            "EPSG:4326", "EPSG:27572", always_xy=True
        )
    return _WGS84_TO_LAMBERT2


@dataclass
class Zones:
    zones: List[Zone]
    polygons: Optional[gpd.GeoDataFrame] = None

    def load_zones(self, nll_cfg: NonLinLocConfig) -> None:
        records = []
        for z in self.zones:
            # sanity check
            found = False
            for vp in nll_cfg.velocity_profiles:
                if z.velocity_profile == vp.name:
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"Can't find zone velocity profile {z.velocity_profile}"
                )

            # create shapely polygon zone from list of coordinates
            polygon = Polygon(z.polygon)

            # get picks_delimiter polygons
            gdf_pick_delimiter = gpd.GeoDataFrame()
            if z.picks_delimiter:
                picks_delimiter_polygons = []
                names = []  # pick family name (Pn, Pg, Sn, Sg, ...)

                # iterate over Pg, Pn, Sg, Sn, ...
                for item in z.picks_delimiter:
                    for key, value in item.items():
                        picks_delimiter_polygons.append(Polygon(value))
                        names.append(key)

                df = pd.DataFrame({"name": names, "geometry": picks_delimiter_polygons})
                gdf = gpd.GeoDataFrame(df, geometry="geometry")
                gdf["region"] = z.name
                gdf["mu"] = z.mu
                gdf["sigma"] = z.sigma
                gdf_pick_delimiter = pd.concat(
                    [gdf_pick_delimiter, gdf],
                    ignore_index=True,
                )

            records.append(
                {
                    "name": z.name,
                    "velocity_profile": vp.name,
                    "template": vp.template_file,
                    "geometry": polygon,
                    "mu": z.mu,
                    "sigma": z.sigma,
                    "picks_delimiter": gdf_pick_delimiter,
                }
            )

        if not len(records):
            raise ValueError(f"Zones defined ... but empty !")

        self.polygons = gpd.GeoDataFrame(records)

    def get_velocity_profile_name(self, zone_name: str) -> str:
        """Get velocity profile name from zone name

        Args:
            zone_name (str): zone name

        Returns:
            str: velocity profile name
        """
        for zone in self.zones:
            if zone.name == zone_name:
                return zone.velocity_profile
        return ""

    def get_zone_from_name(self, name: str) -> gpd.GeoDataFrame:
        """Get zone given it's name

        Args:
            name (str): zone name to get

        Returns:
            gpd.GeoDataFrame: zone dataframe
        """
        for index, row in self.polygons.iterrows():
            if row["name"] == name:
                return row
        return gpd.GeoDataFrame()

    def find_zone(
        self, latitude: float = None, longitude: float = None
    ) -> Tuple[gpd.GeoDataFrame, float]:
        """Find zone

        Args:
            latitude (float, optional): Defaults to None.
            longitude (float, optional): Defaults to None.
            zones (gpd.GeoDataFrame, optional): Defaults to None.

        Returns:
            gpd.GeoDataFrame: geodataframe found or an empty one if nothing found.
        """
        point_shapely = Point(longitude, latitude)
        for index, row in self.polygons.iterrows():

            polygon = row["geometry"]
            if polygon.contains(point_shapely):

                # convert wgs84 coord to lambert II (metric)
                # always_xy: coordinates are passed as (lon, lat) below, whereas
                # EPSG:4326's native axis order is (lat, lon).
                transformer = _wgs84_to_lambert2_transformer()
                x_point, y_point = transformer.transform(longitude, latitude)
                lambert_vertices = [
                    transformer.transform(lon, lat)
                    for lon, lat in polygon.exterior.coords
                ]

                polygon = Polygon(lambert_vertices)
                point_shapely = Point(x_point, y_point)

                # Distance to the polygon boundary. (The previous per-segment
                # loop included the zero-length segment closing the ring, whose
                # distance raised a RuntimeWarning: the result was always None.)
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", category=RuntimeWarning)
                    try:
                        distance_km = polygon.exterior.distance(point_shapely) / 1000
                    except RuntimeWarning:
                        logger.debug(f"Can't compute distance(point, polygon): {row}")
                        distance_km = None
                return row, distance_km
        return gpd.GeoDataFrame(), None

    def show_zones(self):
        logger.info("Zone name: velocity profile")
        for index, row in self.polygons.iterrows():
            logger.info(f'\t{row["name"]}: {row["velocity_profile"]}')
        logger.info("")


@dataclass
class Associator:
    time_before: float
    max_pick_overlap: float
    min_pick_fraction: float
    zlim: List[float]
    min_node_size_location: float
    pick_match_tolerance: float
    n_picks: int
    n_p_picks: int
    n_s_picks: int
    n_p_and_s_picks: int
    # Optional parameters to limit lat/lon ranges calculated from station coordinates
    max_lat_range: Optional[List[float]] = None  # [lat_min, lat_max]
    max_lon_range: Optional[List[float]] = None  # [lon_min, lon_max]
    # Adaptive min_pick_fraction: reduce it for clusters with multiple known event_ids
    adaptive_min_pick_fraction: bool = False
    # Floor to avoid explosively low min_pick_fraction values when adaptive mode is on
    min_pick_fraction_floor: float = 0.10
    # Exponent applied to 1/n_event_ids when scaling min_pick_fraction down for
    # clusters with multiple known event_ids (see adaptive_min_pick_fraction).
    # Lower values decay more slowly, keeping median_proba's influence visible
    # up to higher event counts before saturating at the floor; higher values
    # (up to 0.5, equivalent to 1/sqrt(n)) decay faster and reach the floor sooner.
    min_pick_fraction_event_count_exponent: float = 0.3
    # DL picker method_ids used to compute median proba for adaptive scaling (case-insensitive)
    dl_method_ids: List[str] = field(default_factory=lambda: ["PHASENET"])
    # Minimum S/P pick ratio to accept a PyOcto cluster (None = disabled)
    min_ps_ratio: Optional[float] = None
    # Same-station P/S coherence check (filter_incoherent_ps_pairs): error
    # budget widening the expected S-P interval spanned by zlim.
    # PyOcto epicenter error (km)
    ps_coherence_epi_err_km: float = 10.0
    # Relative error on the S-P slowness (1/vs - 1/vp), i.e. on Vp/Vs
    ps_coherence_vel_err: float = 0.15
    # Absolute S-P pick error (s) for catalog-confirmed pairs (same event_id)
    ps_coherence_pick_err_hard: float = 0.5
    # Absolute S-P pick error (s) for unconfirmed/automatic pairs
    ps_coherence_pick_err_soft: float = 1.0
    # On the "hard, external" P-S coherence check (filter_incoherent_ps_pairs
    # pass 2), manual catalog picks are kept on a geometric mismatch ONLY if
    # their event_id is rare (see the two params below); manual picks of
    # well-covered event_ids keep the historical drop. Manual picks are
    # human-validated evidence of a real catalog event: dropping the last
    # copies destroyed ISTerre2017wmmfkh (2026-12-23, cannibalized by a
    # phantom origin), while keeping well-covered ones let a phantom steal
    # picks from the real event (ICGC/89701 A->B regression). Set to False to
    # restore the historical drop-all behavior (A/B bench comparisons).
    ps_coherence_keep_manual: bool = True
    # "Last evidence" guard bounds: an event_id is rare (protected) when at
    # most this many first-pass clusters carry its picks AND at most this many
    # distinct picks carry it in the window.
    ps_coherence_protect_max_clusters: int = 2
    ps_coherence_protect_max_picks: int = 8
    # Cross-event P-S coherence filter (filter_cross_event_ps_picks, "S too
    # early" direction only): drops S picks that an earlier same-station P
    # outside the cluster proves foreign to it (typically a local event's S
    # stolen by a teleseism-train origin, 2022-07-24 window). Default True =
    # active; set to False to disable the filter entirely (diagnostic / A/B
    # bench comparisons — disabling re-opens the 2022-07-24 ghost theft mode).
    ps_coherence_cross_event_enable: bool = True
    # Veto severity of the cross-event filter: the veto fires only when the
    # observed S-P is below this factor x the expected minimum S-P. 0.5 was
    # bench-validated (false positives at ratios 0.76-0.94 degraded real
    # events; confirmed thefts sit at 0.12-0.43). Previously hardcoded.
    ps_coherence_cross_event_severity_factor: float = 0.5
    # Same-event_id skip of the cross-event filter: when the external P and
    # the vetted S carry the SAME catalog event_id, the agency itself groups
    # the pair, so the P is not foreign to the S and the veto is skipped
    # (the cluster preloc is what is wrong). Fix for ev2 (LDG 5014529,
    # 2019-04-11: the veto fired on a wrong 120 km preloc and dropped a
    # coherent manual Sg, true S-P 1.4 s). Default True = fixed behavior
    # (repo commit 7b64d0d); False restores the pre-fix veto on same-event_id
    # pairs (A/B bench). Month 2019-04 A/B: True = +8 net events with 2 full
    # v2 recoveries, but 1 marginal E event lost (04-23) and 1 likely
    # degradation (04-29) from geometrically inconsistent catalog picks.
    ps_coherence_cross_event_skip_same_event_id: bool = True
    # Dominant-anchor refinement of the same-event_id skip: the skip also
    # requires the shared event_id to be the DOMINANT catalog anchor of the
    # S pick's cluster (the id carried by strictly the most picks of that
    # cluster; a tie = no unique dominant = skip does not apply). Fix for
    # the 2019-04-29 06:14 regression: minority-id picks (fr2019badiem,
    # 2 picks) rode along in a cluster dominated by another catalog event
    # (fr2019badids, 7 picks); the unrefined skip kept them and pass 2
    # jumped ~190 km away. The bench-validated gains of the skip
    # (ev1/ev2/ev4, LDG 5014364) all have the shared id as the unique
    # anchor of their cluster, so they are preserved. Default True =
    # refined behavior; False restores the unrefined skip (A/B bench).
    ps_coherence_cross_event_skip_require_dominant_anchor: bool = True
    # PyOcto splits a cluster's picks into time blocks of this length (s) and
    # processes them in parallel (n_threads). PyOcto's default (1200 s) is
    # longer than any DBClust window (~850 s), so each cluster is one block
    # and runs on one core whatever n_threads.
    time_slicing: float = 1200.0
    # PyOcto threads per associate() call; None = PyOcto default (all cores).
    # Fix it when time_slicing is shorter than a cluster, to not oversubscribe
    # the cores (associate_threads, Parsl workers).
    n_threads: Optional[int] = None
    # Not used: PyOcto's node size is derived per cluster from the search
    # volume, floored by min_node_size_location and capped at 30 km
    # (dbclust2pyocto.py). Still accepted so that existing configs load;
    # a value only logs a warning (review 2026-12-08, M6).
    min_node_size: Optional[float] = None

    def __post_init__(self):
        if self.min_node_size is not None:
            logger.warning(
                f"associator.min_node_size={self.min_node_size} is ignored: the "
                f"node size is derived per cluster (floor min_node_size_location="
                f"{self.min_node_size_location} km, cap 30 km). Remove the key."
            )


@dataclass
class VelocityModel:
    depth: List[float]
    vp: List[float]
    vs: List[float]
    tolerance: float
    grid_spacing_km: float
    max_horizontal_dist_km: float
    max_vertical_dist_km: float


@dataclass
class Model:
    name: str
    associator: Associator
    velocity_model: VelocityModel


@dataclass
class PyoctoConfig:
    """Manages and checks consistency pyocto parameters

    Raises:
        ValueError: when no model name exists
    """

    default_model_name: str
    path: str
    models: List[Model]
    enable: Optional[bool] = True
    # associator and velocity_model are in current_model.keys()
    current_model: Optional[Model] = None
    travel_time_grid_filename: Optional[str] = None
    velocity_model: Optional[VelocityModel1D] = None
    delegate_dbclust: Optional[bool] = False
    # Number of clusters whose PyOcto associate() may run at once, in threads
    # (one OctoAssociator each). 1 = sequential. Same catalogue whatever the
    # value; each associate() of a short cluster uses a single core, so only
    # raise it when cores are free (PERF_pyocto_tolerance_search.md).
    associate_threads: int = 1
    # Post-PyOcto attachment of orphan picks to the one emitted event
    # predicting them (_attach_orphan_picks). Off: on 2012-10-05 and
    # 2014-07-09 it gained one real event but added two doubtful ones.
    reinject_orphan_picks: bool = False
    # Tolerance search after the highest tolerance fails: "binary" (default,
    # assumes success is monotonic toward low tolerances) or "descending"
    # (try each lower tolerance in turn, keep the first without conflict).
    tolerance_search: str = "binary"
    # Resolve a same-agency event_id conflict inside one cluster by splitting
    # it locally (one event per event_id of that agency, the other picks
    # follow the event they fit), instead of rejecting the tolerance attempt
    # for the whole window. Bench 2026-12-08: no conflict on 2014-07-09 and
    # OF 2024-05-07 (catalogues identical); close_in_time 163 -> 167 events,
    # CPU / 2.3; Rittershoffen 2013 swarm 846 -> 944 events, CPU / 3.9.
    # False restores the window-wide rejection and tolerance search.
    split_clusters_local: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.associate_threads, int) or self.associate_threads < 1:
            raise ValueError(
                f"pyocto.associate_threads must be an integer >= 1, "
                f"got {self.associate_threads!r}"
            )
        if self.tolerance_search not in ("binary", "descending"):
            raise ValueError(
                f"pyocto.tolerance_search must be 'binary' or 'descending', "
                f"got {self.tolerance_search!r}"
            )
        if not isinstance(self.split_clusters_local, bool):
            raise ValueError(
                f"pyocto.split_clusters_local must be a boolean, "
                f"got {self.split_clusters_local!r}"
            )
        if not self.default_model_name:
            self.current_model = None
            return

        for model in self.models:
            if model.name == self.default_model_name:
                self.current_model = model
                break

        if not self.current_model:
            raise ValueError(
                f"Referenced model {self.default_model_name} is not defined !"
            )

        # create travel time grid file
        os.makedirs(self.path, exist_ok=True)
        self.travel_time_grid_filename = os.path.join(
            self.path, self.default_model_name
        )

        profil_model = self.create_travel_time_grid_file(
            self.current_model.velocity_model, self.travel_time_grid_filename
        )

        # get first P and S velocity from profil_model
        # to define velocity model above surface
        vp0 = profil_model["vp"].iloc[0]
        vs0 = profil_model["vs"].iloc[0]
        logger.info(
            f"Using P velocity {vp0} and S velocity {vs0} from model {self.default_model_name}"
        )

        # Create 1D velocity model
        self.velocity_model = self.create_velocity_model(vp0=vp0, vs0=vs0)
        # self.velocity_model = self.create_velocity_model()

    def create_velocity_model(self, vp0=None, vs0=None) -> VelocityModel1D:
        tolerance = self.current_model.velocity_model.tolerance
        velocity_model = VelocityModel1D(
            path=self.travel_time_grid_filename,
            tolerance=tolerance,
            # association_cutoff_distance=None,
            # location_cutoff_distance=None,
            surface_p_velocity=vp0,
            surface_s_velocity=vs0,
        )
        return velocity_model

    def create_travel_time_grid_file(
        self, vmodel: VelocityModel, filename: str
    ) -> pd.DataFrame:
        # create dataframe
        profil_model = pd.DataFrame(
            {
                "depth": vmodel.depth,
                "vp": vmodel.vp,
                "vs": vmodel.vs,
            }
        )

        # The grid is deterministic from the model, and every worker process
        # rebuilds the config. Skip regenerating it when a complete file from
        # an earlier build already exists: otherwise all workers rewrite this
        # shared file at startup and race the PyOcto reader on the cluster FS
        # ("Cannot open velocity model file" / "nx and nz must be positive").
        # The launcher builds the config before the workers start, so the file
        # is normally already present and correct here. Its size is fixed by
        # VelocityModel1D.create_model: a 16-byte "iid" header (nx, nz, delta)
        # followed by two float64 nx*nz grids.
        nx = int(vmodel.max_horizontal_dist_km / vmodel.grid_spacing_km) + 1
        nz = int(vmodel.max_vertical_dist_km / vmodel.grid_spacing_km) + 1
        try:
            if os.path.getsize(filename) == 16 + 2 * nx * nz * 8:
                return profil_model
        except OSError:
            pass  # missing: fall through and build it

        # Cold or mismatching file: write to a per-process temp file and rename
        # it into place atomically, so a concurrent reader sees either the old
        # complete file or the new complete one, never a partial write.
        tmp_filename = f"{filename}.{os.getpid()}.tmp"
        VelocityModel1D.create_model(
            profil_model,
            vmodel.grid_spacing_km,
            vmodel.max_horizontal_dist_km,
            vmodel.max_vertical_dist_km,
            tmp_filename,
        )
        os.replace(tmp_filename, filename)

        return profil_model


EXECUTORS = ("sequential", "parsl_thread", "parsl_hte", "ray", "dask", "parsl_slurm")

# parallel sub-sections each executor reads (the others are ignored, with a
# warning at startup when present in the YAML).
EXECUTOR_SUBSECTIONS = {
    "sequential": set(),
    "parsl_thread": {"local", "parsl"},
    "parsl_hte": {"local", "parsl"},
    "ray": {"local", "ray"},
    "dask": {"local"},
    "parsl_slurm": {"parsl", "slurm"},
}



def unused_parallel_subsections(yaml_data: dict, executor: str) -> List[str]:
    """parallel sub-sections present in the YAML that the executor does not read."""
    parallel = (yaml_data or {}).get("parallel") or {}
    used = EXECUTOR_SUBSECTIONS.get(executor, set())
    return [
        name
        for name in ("local", "parsl", "ray", "slurm")
        if name in parallel and name not in used
    ]


@dataclass
class SlurmConfig:
    """Slurm cluster settings (parallel.slurm), used by the parsl_slurm executor."""

    partition: str = "grant"
    account: Optional[str] = None
    nodes_per_block: int = 1
    # Cores requested per node (sbatch --cpus-per-task) and seen by Parsl
    # (PARSL_CORES). null: no request, Parsl counts the CPUs of the node it
    # gets (whole node, the provider submits with --exclusive), so mixed node
    # types (e.g. --constraint="broadwell|skylake") each get their own count.
    cores_per_node: Optional[int] = 32
    max_workers_per_node: int = 32
    # Cores Parsl counts per worker: workers per node =
    # min(max_workers_per_node, floor(cores / cores_per_worker)). Not a CPU
    # limit (no pinning); < 1 runs more workers than cores, which pays off
    # when workers mostly wait (pick I/O, NLLoc subprocess).
    cores_per_worker: float = 1.0
    walltime: str = "72:00:00"
    worker_init: str = "module load python; conda activate dbclust"
    scheduler_options: str = ""
    max_blocks: int = 10
    min_blocks: int = 0
    # Release (scancel) blocks whose workers have run no task for this many
    # seconds, once the remaining tasks need fewer blocks than are running
    # (end of run: a whole node is billed for nothing). Checked every 5 min
    # by the autoscale thread. null: keep every block until the end.
    scale_in_idle_s: Optional[float] = 120.0

    def __post_init__(self):
        if self.scale_in_idle_s is not None and self.scale_in_idle_s < 0:
            raise ValueError(
                f"slurm.scale_in_idle_s must be >= 0 or null (got {self.scale_in_idle_s})"
            )
        if self.cores_per_node is not None and self.cores_per_node <= 0:
            raise ValueError(
                f"parallel.slurm.cores_per_node must be > 0 or null "
                f"(got {self.cores_per_node})"
            )
        if self.cores_per_worker <= 0:
            raise ValueError(
                f"parallel.slurm.cores_per_worker must be > 0 "
                f"(got {self.cores_per_worker})"
            )


@dataclass
class LocalExecConfig:
    """Workers on this machine (parallel.local): parsl_thread, parsl_hte, ray, dask."""

    n_workers: Optional[int] = None
    oversubscription_factor: int = 5  # workers spend ~80% waiting for NLLoc subprocess

    def __post_init__(self):
        # null = one worker per CPU; 0 or a negative count is a config error
        # (it used to fall back to cpu_count() silently).
        if self.n_workers is None:
            self.n_workers = os.cpu_count()
            # debug: the default section also exists with executors that do
            # not read it (sequential, parsl_slurm)
            logger.debug(
                f"parallel.local.n_workers not set: using {self.n_workers} (CPU count)"
            )
        elif self.n_workers <= 0:
            raise ValueError(
                f"parallel.local.n_workers must be > 0, or null for one per CPU "
                f"(got {self.n_workers})."
            )
        # Ray divides by it (num_cpus = 1 / factor), other executors used
        # "or 1": same meaning everywhere, and 0 or a negative is an error.
        if self.oversubscription_factor is None:
            self.oversubscription_factor = 1
        elif self.oversubscription_factor <= 0:
            raise ValueError(
                f"parallel.local.oversubscription_factor must be > 0 "
                f"(got {self.oversubscription_factor})."
            )


@dataclass
class ParslExecConfig:
    """Parsl settings (parallel.parsl): parsl_thread, parsl_hte, parsl_slurm."""

    # Parsl's own run_dir (state files + ZMQ IPC Unix-domain sockets for HTE,
    # ~107-byte path length limit): keep it short and stable, and distinct per
    # run running at the same time.
    run_dir: Optional[str] = "/tmp/parsl"


@dataclass
class RayExecConfig:
    """Ray settings (parallel.ray)."""

    # ray.init(_temp_dir=...), used for AF_UNIX sockets (~107-byte path length
    # limit). Keep it short and stable: a long per-run path makes Ray init
    # fail on socket errors.
    temp_dir: Optional[str] = "/tmp/ray"
    dashboard: bool = False


@dataclass
class ParallelConfig:
    # sequential | parsl_thread | parsl_hte | ray | dask | parsl_slurm
    executor: str = "parsl_thread"
    local: LocalExecConfig = field(default_factory=LocalExecConfig)
    parsl: ParslExecConfig = field(default_factory=ParslExecConfig)
    ray: RayExecConfig = field(default_factory=RayExecConfig)
    slurm: Optional[SlurmConfig] = None
    # Copy pyproj's data (proj.db) to node-local storage in each worker
    # (dbclust/proj_local.py). auto: on for parsl_slurm only; true/false; or a
    # target directory. Results do not change.
    local_proj_data: Union[bool, str] = "auto"

    def __post_init__(self):
        if self.executor not in EXECUTORS:
            raise ValueError(
                f"parallel.executor must be one of {', '.join(EXECUTORS)} "
                f"(got {self.executor!r})."
            )
        if self.executor == "parsl_slurm" and self.slurm is None:
            raise ValueError("parallel.executor parsl_slurm needs a parallel.slurm section.")
        if not isinstance(self.local_proj_data, bool) and not (
            isinstance(self.local_proj_data, str) and self.local_proj_data.strip()
        ):
            raise ValueError(
                "parallel.local_proj_data must be auto, true, false or a directory "
                f"(got {self.local_proj_data!r})."
            )


# Keys moved by the 2026-12 restructuring of file/time/parallel/slurm.
# Old configs are not read any more: each old key is rejected with its new
# place (also used by Utils/migrate_config.py).
MOVED_KEYS = {
    "slurm": "parallel.slurm",
    "slurm.enabled": "parallel.executor: parsl_slurm",
    "parallel.n_workers": "parallel.local.n_workers",
    "parallel.oversubscription_factor": "parallel.local.oversubscription_factor",
    "parallel.parsl_run_dir": "parallel.parsl.run_dir",
    "parallel.ray_temp_dir": "parallel.ray.temp_dir",
    "parallel.dashboard": "parallel.ray.dashboard",
    "parallel.partition_duration": "time.partition_duration",
    "parallel.worker_log_dir": "file.worker_log_dir",
    "parallel.task_profiles_path": "file.task_profiles_path",
    "parallel.task_profiles_reference_path": "file.task_profiles_reference_path",
    "parallel.execution_summary_path": "file.execution_summary_path",
    "pick.data_path": "pick.path",
}


def moved_keys_in(yaml_data: dict) -> List[Tuple[str, str]]:
    """(old key, new place) for each moved key present in a raw config."""
    found = []
    for old, new in MOVED_KEYS.items():
        node = yaml_data
        for part in old.split("."):
            if not isinstance(node, dict) or part not in node:
                break
            node = node[part]
        else:
            found.append((old, new))
    return found


def _unknown_keys(tp, data, path: str, out: List[str]) -> None:
    """Append to out the full path of each key of data that tp does not declare."""
    origin = get_origin(tp)
    if origin is Union:
        for arg in get_args(tp):
            if arg is type(None):
                continue
            arg_origin = get_origin(arg) or arg
            if (is_dataclass(arg) and isinstance(data, dict)) or (
                arg_origin in (list, dict) and isinstance(data, arg_origin)
            ):
                _unknown_keys(arg, data, path, out)
                return
        return
    if origin is list and isinstance(data, list):
        for i, item in enumerate(data):
            _unknown_keys(get_args(tp)[0], item, f"{path}[{i}]", out)
        return
    if origin is dict and isinstance(data, dict):
        value_type = get_args(tp)[1] if get_args(tp) else None
        for k, v in data.items():
            _unknown_keys(value_type, v, f"{path}.{k}", out)
        return
    if is_dataclass(tp) and isinstance(data, dict):
        hints = get_type_hints(tp)
        declared = {f.name for f in fields(tp) if f.init}
        for k, v in data.items():
            if k not in declared:
                out.append(f"{path}.{k}")
            else:
                _unknown_keys(hints[k], v, f"{path}.{k}", out)



_STRICT = DaciteConfig(strict=True)


@dataclass
class DBClustConfig:
    file: FilesConfig
    pick: PickConfig
    station: StationConfig
    time: TimeConfig
    cluster: ClusterConfig
    nll: NonLinLocConfig
    relocation: RelocationConfig
    quakeml: QuakemlConfig
    catalog: CatalogConfig
    pyocto: PyoctoConfig
    zones: Zones
    parallel: ParallelConfig
    fdsnws_event: FdsnConfig
    # Reserve S-pick consolidation (opt-in, see ReservePickConfig)
    reserve_pick: Optional[ReservePickConfig] = None

    def __init__(
        self,
        filename,
        config_type="std",
        pick_start_override: Optional[str] = None,
        pick_end_override: Optional[str] = None,
    ) -> None:
        # config_type can be "std" or "reloc"
        # reloc is used for relocation only
        # std is used for standard processing
        self.reloc_no_required_keys = [
            "parallel",
            "pick",
            "time",
            "catalog",
            "station",
        ]
        # Optional config sections (not required in YAML)
        self.optional_keys = ["reserve_pick"]
        # Runtime attribute set by runner, not from YAML
        self.log_level = logging.INFO
        # Runtime attribute set by runner: node-local pyproj data directory
        # for the workers (None = off), see dbclust/proj_local.py
        self.local_proj_dir = None

        self.filename = filename
        # Overwritten below (config_type != "reloc") once yaml_data (with CLI
        # overrides baked in) has been written to a resolved config file.
        self.resolved_config_path = filename
        logger.info(filename)
        self.config_type = config_type

        if not os.path.exists(self.filename):
            raise FileNotFoundError(f"File {self.filename} does not exist !")
        self.yaml_data = read_config(self.filename)

        # CLI overrides take precedence over whatever start/end is in the YAML
        # (or its absence, which normally makes PickConfig derive them from
        # the min/max phase_time found in the pick data itself). PyYAML parses
        # start/end from the file straight into datetime objects (implicit ISO
        # 8601 resolver), so a raw CLI string must go through the same
        # conversion before landing in yaml_data, or dacite's Union[datetime,
        # Timestamp, None] match fails.
        if pick_start_override is not None:
            self.yaml_data.setdefault("pick", {})["start"] = pd.to_datetime(
                pick_start_override, utc=True
            ).to_pydatetime()
        if pick_end_override is not None:
            self.yaml_data.setdefault("pick", {})["end"] = pd.to_datetime(
                pick_end_override, utc=True
            ).to_pydatetime()

        self._check_keys()

        for key, data_class in self.__annotations__.items():
            if self.config_type == "reloc" and key in self.reloc_no_required_keys:
                # skip some config not needed for reloc
                logger.warning(f"Ignoring section '{key}' in yaml file !")
                continue
            elif key in self.optional_keys:
                # Optional sections: use defaults if not in YAML
                if key in self.yaml_data.keys():
                    # Extract inner type from Optional[X] -> X
                    inner_type = (
                        data_class.__args__[0]
                        if hasattr(data_class, "__args__")
                        else data_class
                    )
                    setattr(
                        self,
                        key,
                        from_dict(
                            data_class=inner_type,
                            data=self.yaml_data[key],
                            config=_STRICT,
                        ),
                    )
                else:
                    # Use default values from dataclass
                    inner_type = (
                        data_class.__args__[0]
                        if hasattr(data_class, "__args__")
                        else data_class
                    )
                    setattr(self, key, inner_type())
            else:
                if key not in self.yaml_data.keys():
                    raise ValueError(f"Missing section '{key}' in yaml file !")
                setattr(
                    self,
                    key,
                    from_dict(
                        data_class=data_class, data=self.yaml_data[key], config=_STRICT
                    ),
                )

        validate_eventid_merge_config(getattr(self, "cluster", None))
        warn_ignored_relocation_uncertainty(
            getattr(self, "relocation", None), self.config_type
        )

        # Reserve S-pick consolidation: cross-section validation
        # (disable in reloc mode, require double_pass, band/threshold coherence)
        validate_reserve_pick_config(
            getattr(self, "reserve_pick", None),
            getattr(getattr(self, "pick", None), "S_proba_threshold", None),
            getattr(getattr(self, "relocation", None), "double_pass", False),
            self.config_type,
        )

        # NLL will discard any location with number of phase < min_phase
        # take into account cluster parameters to set it accordingly
        # use -1 to not set a limit
        # self.nll.min_phase = (
        #     self.cluster.min_station_count + self.cluster.min_station_with_P_and_S
        # )

        if config_type != "reloc":
            # one task per time partition
            self.time.time_partitions = self.time.get_time_partitions(self.pick)

            # Write the fully-resolved config (yaml_data, including any CLI
            # overrides like --pick-start/--pick-end already applied above)
            # alongside this run's state files, instead of copying the
            # original file verbatim — otherwise a run driven by CLI overrides
            # would leave behind a trace that doesn't match what actually ran.
            # This resolved file is also what Parsl HTE workers load (see
            # self.resolved_config_path below): they run in separate processes
            # and reconstruct DBClustConfig from a file path rather than
            # receiving the in-memory object, so CLI overrides must be baked
            # into the file they read or they'd silently fall back to the
            # unmodified pick.start/end (or the full pick data range).
            run_dir = os.path.dirname(
                self.file.task_profiles_path or self.catalog.qml_path
            )
            self.resolved_config_path = os.path.join(run_dir, "dbclust-config.yml")
            try:
                # A worker loading the resolved file itself must not rewrite
                # it: other workers may be reading it at the same time.
                # Otherwise write to a temp file and rename it into place, so
                # a reader never sees a truncated file.
                if os.path.abspath(self.resolved_config_path) != os.path.abspath(
                    self.filename
                ):
                    os.makedirs(run_dir, exist_ok=True)
                    tmp_config_path = f"{self.resolved_config_path}.{os.getpid()}.tmp"
                    with open(tmp_config_path, "w") as f:
                        yaml.safe_dump(self.yaml_data, f)
                    os.replace(tmp_config_path, self.resolved_config_path)
            except OSError as e:
                # No fallback to self.filename: HTE workers would then rebuild
                # the config without the CLI overrides and process other time
                # partitions than the driver dispatched. An unwritable run
                # directory would also fail later (task profiles, QuakeML).
                raise RuntimeError(
                    f"Could not write resolved config to {run_dir}: {e}"
                ) from e

            # Apply geographic filtering on stations if bbox is defined
            if self.pick.bbox:
                from dbclust.db import filter_inventory_by_bbox
                from dbclust.db import filter_stations_by_bbox

                if self.station.inventory is not None:
                    self.station.inventory = filter_inventory_by_bbox(
                        self.station.inventory,
                        self.pick.bbox,
                    )
                    self.station.info_sta = self.station.inventory

                if self.station.fallback_df is not None:
                    self.station.fallback_df = filter_stations_by_bbox(
                        self.station.fallback_df,
                        self.pick.bbox,
                    )

        # Finalize zones
        self.zones.load_zones(self.nll)

        # Set default velocity model
        self.quakeml.model_id = self.nll.default_velocity_profile

    def _check_keys(self) -> None:
        """Reject moved keys (with their new place) and any unknown key.

        dacite ignores unknown keys silently: an old config would load and
        run with defaults (e.g. a top-level slurm: section ignored, the run
        starting locally on the login node). Moved keys are reported first,
        so that their message names the new place.
        """
        moved, unknown = config_key_errors(self.yaml_data)
        if moved:
            lines = "\n".join(f"  {old} -> {new}" for old, new in moved)
            raise ValueError(
                f"{self.filename}: config keys moved (see Utils/migrate_config.py):\n"
                f"{lines}"
            )
        if unknown:
            raise ValueError(
                f"{self.filename}: unknown config keys: {', '.join(unknown)}"
            )

    def show(self):
        for key, _ in self.__annotations__.items():
            if self.config_type == "reloc" and key in self.reloc_no_required_keys:
                continue
            logger.info(f"{key}=\n{pprint.pformat(getattr(self, key), indent=2)}")


def config_key_errors(yaml_data: dict) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Moved keys (old, new place) and unknown keys (full path) of a raw config.

    Used by DBClustConfig and by Utils/migrate_config.py, which checks a
    migrated file without building the whole config (no pick or station data
    needed).
    """
    moved = moved_keys_in(yaml_data)
    hints = get_type_hints(DBClustConfig)
    unknown = [key for key in yaml_data if key not in hints]
    for key, value in yaml_data.items():
        if key in hints:
            _unknown_keys(hints[key], value, key, unknown)
    return moved, unknown


_CONFIG_CACHE: Dict[tuple, "DBClustConfig"] = {}


def load_config_cached(filename: str, config_type: str = "std") -> "DBClustConfig":
    """Return the DBClustConfig for filename, built once per process.

    Used by executors whose workers rebuild the config from a file path
    (Parsl HTE / Slurm): reading the StationXML inventories and scanning the
    pick files for every task is expensive. The cache is keyed on the file's
    modification time, so an edited file is reloaded.
    """
    key = (os.path.abspath(filename), os.path.getmtime(filename), config_type)
    cfg = _CONFIG_CACHE.get(key)
    if cfg is None:
        cfg = DBClustConfig(filename, config_type=config_type)
        _CONFIG_CACHE.clear()  # keep a single config per process
        _CONFIG_CACHE[key] = cfg
    return cfg


def is_valid_url(url: str, syntax_only: bool = False) -> bool:
    """Check if url syntax is valid, and url is joinable

    Args:
        url (str): url string

    Returns:
        bool
    """
    try:
        parsed_url = urlparse(url)
        if parsed_url.scheme and parsed_url.netloc:
            if syntax_only:
                return True
            with urlopen(url, timeout=10):
                pass
            return True
    except (URLError, TimeoutError):
        pass

    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--conf_file",
        default=None,
        dest="config_file",
        help="yaml configuration file.",
        type=str,
    )

    parser.add_argument(
        "-t",
        "--conf_type",
        default=None,
        dest="config_type",
        help="std|reloc configuration type.",
        type=str,
    )

    args = parser.parse_args()
    if not args.config_file:
        parser.print_help()
        sys.exit(255)

    myconf = DBClustConfig(args.config_file, config_type=args.config_type)
    myconf.show()
