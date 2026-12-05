#!/usr/bin/env python
import bisect
import functools
import io
import logging
import time
from dataclasses import dataclass
from typing import Dict
from typing import List
from typing import Literal
from typing import Optional
from typing import Set
from typing import Union

import numpy as np
import pandas as pd
import requests
from obspy import Inventory
from obspy import UTCDateTime
from obspy.core.event import CreationInfo
from obspy.core.event import Pick
from obspy.core.event import ResourceIdentifier
from obspy.core.event.base import WaveformStreamID

# default logger (uses hierarchical name for selective level control)
logger = logging.getLogger("dbclust.phase")

# Track stations already warned about missing coordinates (to avoid log spam)
_warned_missing_coords: set = set()


@dataclass
class Phase:
    network: str
    station: str
    location: str
    channel: str
    phase: str
    time: UTCDateTime
    time_uncertainty: Optional[float]
    proba: float
    info_sta: Union[Inventory, str]
    provenance: Optional[str] = None
    fallback_df: Optional[pd.DataFrame] = None
    evaluation: Optional[Literal["automatic", "manual"]] = None
    method: Optional[str] = None
    event_id: Optional[str] = None
    agency: Optional[str] = None
    coord: Optional[Dict[str, float]] = None

    """
    Represents a seismic phase with associated metadata and methods for processing.

    Attributes:
        network (str): Network code.
        station (str): Station code.
        location (str): Location code.
        channel (str): Channel code.
        phase (str): Phase type.
        time (UTCDateTime): Time of the phase.
        time_uncertainty (Optional[float]): Uncertainty in the phase time.
        proba (float): Probability associated with the phase.
        info_sta (Union[Inventory, str]): Station information, either as an Inventory object or FDSNWS URL.
        provenance: (Optional[str]): Provenance of the station information.
        fallback_df (Optional[pd.DataFrame]): Fallback station info dataframe.
        evaluation (Optional[Literal["automatic", "manual"]]): Evaluation mode of the phase.
        method (Optional[str]): Method used for phase determination.
        event_id (Optional[str]): Event identifier.
        agency (Optional[str]): Agency responsible for the phase.
        coord (Optional[Dict[str, float]]): Coordinates of the station.
    """

    def __post_init__(self) -> None:
        self.time = UTCDateTime(self.time)  # Ensure UTCDateTime type

        if not self.coord:
            self._fetch_coordinates()

    def is_p(self) -> bool:
        return bool(self.phase) and self.phase.upper().startswith("P")

    def is_s(self) -> bool:
        return bool(self.phase) and self.phase.upper().startswith("S")

    def _fetch_coordinates(self) -> None:
        """
        Fetch coordinates and channel information for the station associated with this phase.
        Uses either an Inventory object or FDSNWS service, with a fallback to a predefined DataFrame.

        Raises:
            ValueError: If coordinates cannot be fetched from any source.
        """
        # Determine the appropriate function and time range for fetching station info
        if self.info_sta is None:
            # fetch_method: None — no primary source, fallback CSV only
            get_station_info = None
        elif isinstance(self.info_sta, Inventory):
            get_station_info = get_station_info_from_inventory
            time_search_begin = time_search_end = self.time
        else:
            get_station_info = get_station_info_from_fdsnws
            time_search_begin = UTCDateTime(
                self.time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            )
            time_search_end = UTCDateTime(
                time_search_begin.replace(year=time_search_begin.year + 1)
            )

        # Fetch coordinates and channels from the primary source
        lat, lon, elev, loc, chans = None, None, None, None, None
        try:
            if get_station_info is not None:
                lat, lon, elev, loc, chans = get_station_info(
                    self.network,
                    self.station,
                    str(time_search_begin),
                    str(time_search_end),
                    self.info_sta,
                    loc=self.location,
                    chan=self.channel,
                )
        except ValueError as e:
            logger.error(f"ValueError fetching coordinates: {e}")
            lat, lon, elev, loc, chans = None, None, None, None, None
        except Exception as e:
            logger.exception(f"Unexpected error during station info fetch: {e}")
            raise

        # If the primary source failed, use the fallback method
        if lat is None or lon is None:
            result = self._fallback_coordinates(
                self.network, self.station, self.time, self.fallback_df, chan=self.channel
            )
            if result is None:
                # No coordinates found, raise to skip this phase
                raise ValueError(f"No coordinates for {self.network}.{self.station}")
            lat, lon, elev, loc, chans = result
            self.provenance = "fallback"
        else:
            self.provenance = (
                "inventory" if isinstance(self.info_sta, Inventory) else "fdsnws"
            )

        # Update instance attributes with the fetched data
        self.coord = {"latitude": lat, "longitude": lon, "elevation": elev}
        self.location = loc or self.location
        if chans:
            new_chan = chans[-1] if "P" in self.phase.upper() else chans[0]
            if new_chan:  # Don't overwrite with empty string (e.g. from minimal CSV without channel column)
                self.channel = new_chan

    @staticmethod
    def _fallback_coordinates(
        network: str,
        station: str,
        time: UTCDateTime,
        fallback_df: Optional[pd.DataFrame] = None,
        chan: Optional[str] = None,
    ) -> Optional[tuple]:
        """
        Fetch fallback coordinates (latitude, longitude, elevation, location, channels)
        for a given station ID using a fallback DataFrame.

        Args:
            network (str): Network code of the station.
            station (str): Station code.
            time (UTCDateTime): Time of the query.
            fallback_df (Optional[pd.DataFrame]): Fallback DataFrame containing station information.
            chan (Optional[str]): Channel code hint; if provided, filters channels by the first
                two characters (e.g. "HHZ" → keeps only "HH?" channels).

        Returns:
            tuple: (latitude, longitude, elevation, location, channels) if found, None otherwise.
        """
        if fallback_df is not None:
            # Filter the DataFrame based on the station and time constraints
            df_filtered = fallback_df[
                (fallback_df["network"] == network)
                & (fallback_df["station"] == station)
                & (fallback_df["starttime"] <= time)
                & (fallback_df["endtime"] >= time)
            ]

            # Check if filtered DataFrame is not empty
            if not df_filtered.empty:
                # Extract required information from the first matching row
                lat, lon, elev, loc = df_filtered.iloc[0][
                    ["latitude", "longitude", "elevation", "location"]
                ]
                # Extract channels, optionally filtered by channel type prefix (first 2 chars)
                all_chans = df_filtered["channel"].tolist()
                if chan and len(chan) >= 2:
                    prefix = chan[:2]
                    filtered = [c for c in all_chans if c.startswith(prefix)]
                    all_chans = filtered if filtered else all_chans
                chans = sorted(all_chans)

                return lat, lon, elev, loc, chans

        # Log warning only once per station
        station_key = f"{network}.{station}"
        if station_key not in _warned_missing_coords:
            _warned_missing_coords.add(station_key)
            logger.warning(
                f"Cannot find coordinates for {station_key} in fallback dataframe [picks ignored]."
            )

        return None

    def to_pick(self) -> Pick:
        """Export the Phase object to an ObsPy Pick object."""
        waveform_id = WaveformStreamID(
            network_code=self.network,
            station_code=self.station,
            location_code=self.location,
            channel_code=self.channel,
        )

        # Build method_id only if method is a valid non-empty string
        method_id = None
        if self.method and isinstance(self.method, str) and self.method.strip():
            try:
                method_id = ResourceIdentifier(self.method)
            except (TypeError, ValueError) as e:
                logger.warning(
                    f"Invalid method_id '{self.method}' for {self.network}.{self.station}: {e}"
                )

        pick = Pick(
            time=self.time,
            waveform_id=waveform_id,
            phase_hint=self.phase,
            method_id=method_id,
        )
        if self.evaluation and isinstance(self.evaluation, str):
            pick.evaluation_mode = self.evaluation

        pick.time_errors.uncertainty = self.time_uncertainty
        pick.creation_info = CreationInfo(agency_id=self.agency, author=self.event_id)

        return pick

    # __eq__/__hash__ deliberately treat two picks as the "same physical pick"
    # when they share (network, station, phase family, time), ignoring
    # `location`/`channel` and the exact phase label (P vs Pg vs Pn, S vs Sg
    # vs Sn):
    #
    # - location/channel are ignored so cluster-merging code can tell whether
    #   a *station* contributed to an event regardless of which sensor fired,
    #   enabling broader merges than a strict channel match (see
    #   clusterize.merge_cluster_with_common_phases,
    #   clusterize.Clusterize.cluster_merge_based_on_eventid,
    #   dbclust2pyocto.cluster_merge_one_pass).
    # - the exact phase label is reduced to its family (first letter, P or S)
    #   because different agencies routinely disagree on the specific label
    #   for the same arrival (e.g. "P" vs "Pg" vs "Pn") without ever emitting
    #   two different specific labels for the same physical arrival themselves
    #   — confirmed on production data (2138 exact station+time collisions
    #   across the P family, >99.6% involving distinct agencies). This mirrors
    #   the fallback keys already used manually in clusterize.py.
    #
    # Time is still compared exactly: near-duplicate picks a few tens/hundreds
    # of ms apart across agencies are deduplicated upstream by
    # preprocessing_picks.deduplicate_picks_by_time() (DBSCAN with a
    # configurable time tolerance), before Phase objects are even created —
    # this hash is not the place to add time tolerance.
    #
    # Pitfall: this hash is safe for *counting/matching* shared picks (Counter
    # intersections) but NOT for deduplicating a merged pick list via set() —
    # doing so silently drops a physically distinct pick on another
    # channel/location. Use an explicit dict keyed on
    # (network, station, phase_family, time), preferring the pick with an
    # event_id, instead (see clusterize.py for the established pattern).
    def __eq__(self, obj: object) -> bool:
        return isinstance(obj, Phase) and hash(self) == hash(obj)

    def __hash__(self) -> int:
        return int(
            hash(
                (
                    self.network,
                    self.station,
                    self.phase[0].upper() if self.phase else "",
                    self.time.datetime,
                )
            )
        )

    def identity(self) -> tuple:
        """The canonical (network, station, phase_family, time) identity key.

        Equivalent to the tuple __hash__ hashes, exposed directly for callers
        that need the components (e.g. as a dict key) rather than a hash —
        see the __hash__/__eq__ docstring above for the collision caveat with
        set()/hash-based dedup.

        Callers outside the core clustering path (deferred/overlap carry-over,
        feed_picks_event_ids/feed_cluster_stability) previously used ad hoc
        keys such as (station, time, phase-exact) or (station, time) that
        drift out of sync with this identity — e.g. two different agencies
        sharing a station code, or the same arrival labeled "P" in one window
        and "Pg" in the next (see BUGS_COHERENCE_REVIEW_2026-09-17.md, D2, and
        the collision statistics noted in the __hash__ docstring above). Use
        this method instead of hand-rolling a similar-looking key.
        """
        return (
            self.network,
            self.station,
            self.phase[0].upper() if self.phase else "",
            self.time.datetime,
        )

    def __repr__(self) -> str:
        return f"{self.network}.{self.station}.{self.location}.{self.channel}: {self.phase} {self.time} {self.proba:.2f} {self.event_id}"

    def __lt__(self, obj: "Phase") -> bool:
        return self.time < obj.time

    def show_all(self) -> None:
        print(
            f"{self.network}.{self.station}.{self.location}.{self.channel}: "
            f"event_id={self.event_id or 'N/A'}, evaluation={self.evaluation or 'N/A'}, "
            f"method={self.method or 'N/A'}, agency={self.agency or 'N/A'}"
        )
        print(f"    Phase: {self.phase} at {self.time} with proba={self.proba:.3f}")
        if self.coord:
            print(
                f"    Coordinates: lat={self.coord['latitude']:.4f}, "
                f"lon={self.coord['longitude']:.4f}, elev={self.coord['elevation']:.1f}, "
                f"provenance={self.provenance}"
            )
        else:
            print("    No coordinates found.")


def quakeml_pick_identity(network: str, station: str, phase_hint: Optional[str], time) -> tuple:
    """The (network, station, phase_family, time) identity key for a QuakeML
    obspy Pick, in the same shape as Phase.identity().

    obspy Pick objects (event.picks, matched via origin.arrivals) aren't
    Phase instances, so they can't call Phase.identity() directly — this
    mirrors its family-extraction logic (first letter of the phase label,
    upper-cased) so QuakeML-side lookups stay consistent with Phase-side
    dict keys built from Phase.identity() (see feed_picks_event_ids,
    feed_cluster_stability in clusterize.py).
    """
    return (
        network,
        station,
        phase_hint[0].upper() if phase_hint else "",
        time.datetime,
    )


def inventory2df(inventory: Inventory) -> pd.DataFrame:
    """Convert inventory to dataframe

    Args:
        inventory (Inventory): inventory to convert

    Returns:
        pd.DataFrame: dataframe
    """
    channels_info = []
    for network in inventory:
        for station in network:
            for channel in station.channels:

                if channel.response and channel.response.instrument_sensitivity:
                    scale = channel.response.instrument_sensitivity.value
                    scale_freq = channel.response.instrument_sensitivity.frequency
                    scale_units = channel.response.instrument_sensitivity.input_units
                else:
                    scale = scale_freq = scale_units = None

                if channel.sensor:
                    sensor_description = channel.sensor.description
                else:
                    sensor_description = None

                channel_info = {
                    "Network": network.code,
                    "Station": station.code,
                    "Location": channel.location_code,
                    "Channel": channel.code,
                    "Latitude": station.latitude,
                    "Longitude": station.longitude,
                    "Elevation": station.elevation,
                    "Depth": channel.depth,
                    # "Azimuth": channel.azimuth,
                    # "Dip": channel.dip,
                    # "SensorDescription": sensor_description,
                    # "Scale": scale,
                    # "ScaleFreq": scale_freq,
                    # "ScaleUnits": scale_units,
                    "SampleRate": channel.sample_rate,
                    "StartTime": station.start_date,
                    "EndTime": station.end_date,
                }
                # Add channel information to the list
                channels_info.append(channel_info)

    # Create a pandas DataFrame from the list of dictionaries
    df = pd.DataFrame(channels_info, dtype=str)
    if df.empty:
        return df

    df["SampleRate"] = df["SampleRate"].apply(np.float32)
    df = df.fillna("")
    df["Latitude"] = df["Latitude"].apply(np.float32)
    df["Longitude"] = df["Longitude"].apply(np.float32)
    df["Elevation"] = df["Elevation"].apply(np.float32)
    df["Location"] = df["Location"].astype(str)
    df["Channel"] = df["Channel"].astype(str)

    df = df.drop_duplicates()

    return df


def extract_station_coords(
    inventory: Optional["Inventory"] = None,
    fallback_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Extract unique station coordinates from inventory and/or fallback CSV.

    This function combines station coordinates from an ObsPy Inventory object
    and a fallback DataFrame (from CSV files). Priority is given to inventory
    data when both sources contain the same station.

    Args:
        inventory: ObsPy Inventory object containing station metadata.
        fallback_df: DataFrame from fallback CSV with columns:
            network, station, latitude, longitude.

    Returns:
        DataFrame with columns: network, station, latitude, longitude.
        Each row represents a unique network.station combination.
    """
    coords_list = []

    # Extract from inventory if provided
    if inventory is not None:
        inv_df = inventory2df(inventory)
        if not inv_df.empty:
            # Keep only unique network.station with their coordinates
            inv_coords = (
                inv_df[["Network", "Station", "Latitude", "Longitude"]]
                .drop_duplicates(subset=["Network", "Station"])
                .rename(
                    columns={
                        "Network": "network",
                        "Station": "station",
                        "Latitude": "latitude",
                        "Longitude": "longitude",
                    }
                )
            )
            coords_list.append(inv_coords)

    # Extract from fallback DataFrame if provided
    if fallback_df is not None and not fallback_df.empty:
        fallback_coords = fallback_df[
            ["network", "station", "latitude", "longitude"]
        ].drop_duplicates(subset=["network", "station"])
        coords_list.append(fallback_coords)

    if not coords_list:
        return pd.DataFrame(columns=["network", "station", "latitude", "longitude"])

    # Combine all sources
    combined = pd.concat(coords_list, ignore_index=True)

    # Remove duplicates, keeping first occurrence (inventory has priority)
    combined = combined.drop_duplicates(subset=["network", "station"], keep="first")

    # Ensure numeric types for coordinates
    combined["latitude"] = pd.to_numeric(combined["latitude"], errors="coerce")
    combined["longitude"] = pd.to_numeric(combined["longitude"], errors="coerce")

    # Remove rows with invalid coordinates
    combined = combined.dropna(subset=["latitude", "longitude"])

    logger.info(f"Extracted coordinates for {len(combined)} unique stations")

    return combined.reset_index(drop=True)


def get_missing_info_from_df(
    df: pd.DataFrame, loc: Optional[str], chan: Optional[str]
) -> tuple:
    if loc is not None and chan is not None:
        df = df.loc[df["Location"] == loc, :]
        # channel is specified: use it to filter
        re_chan = f"^{chan}"
        df = df[df["Channel"].str.contains(re_chan, regex=True)]
    else:
        # Try to guess the channels choosing the highest sampling rate
        try:
            # sometimes SampleRate is not defined
            max_sample_rate = df["SampleRate"].max()
        except (KeyError, TypeError):
            pass
        else:
            df = df[df["SampleRate"] == max_sample_rate]
        df = df.sort_values(by="StartTime")[:3]

    df = df.sort_values(by=["StartTime", "Channel"])

    if len(df) == 0:
        return (None, None, None, None, None)
    elif len(df) < 3:
        rows = df["Channel"].iloc[0]
        new_chans = [rows]
    else:
        rows = df["Channel"].iloc[:3]
        new_chans = rows.tolist()

    new_loc = df["Location"].iloc[0]

    return (
        df.iloc[0]["Latitude"],
        df.iloc[0]["Longitude"],
        df.iloc[0]["Elevation"],
        new_loc,
        new_chans,
    )


def get_station_info_from_inventory(
    network: str,
    station: str,
    time_search_begin: str,
    time_search_end: str,
    inventory: Inventory,
    loc: Optional[str] = None,
    chan: Optional[str] = None,
) -> tuple:
    """
    Get station coordinates and channel information from an inventory object.

    Args:
        network (str): Station's network code.
        station (str): Station's name.
        time_search_begin (str): Start time of the search in ISO format.
        time_search_end (str): End time of the search in ISO format.
        inventory (Inventory): ObsPy inventory object containing station data.
        loc (Optional[str], optional): Location code. Defaults to None.
        chan (Optional[str], optional): Channel code. Defaults to None.

    Returns:
        List[Optional[float]]: A list containing:
            - Latitude (float)
            - Longitude (float)
            - Elevation (float)
            - Location code (str)
            - List of channel codes (List[str])
    """
    # This lookup runs once per pick (inventory.select + DataFrame building,
    # about 1 ms): cache it on the inventory object. For a given
    # (network, station, loc, chan), inventory.select(starttime=t) only
    # depends on t through "end_date < t" tests on the network / station /
    # channel epochs, so the result is constant between two consecutive end
    # dates: the cache key is the rank of t among them.
    cache = getattr(inventory, "_dbclust_station_info_cache", None)
    if cache is None:
        cache = {}
        try:
            inventory._dbclust_station_info_cache = cache
        except AttributeError:
            pass
    entry = cache.get((network, station, loc, chan))
    if entry is None:
        end_dates = set()
        for net in inventory.networks:
            if net.code != network:
                continue
            if net.end_date is not None:
                end_dates.add(net.end_date.timestamp)
            for sta in net.stations:
                if sta.code != station:
                    continue
                if sta.end_date is not None:
                    end_dates.add(sta.end_date.timestamp)
                for cha in sta.channels:
                    if cha.end_date is not None:
                        end_dates.add(cha.end_date.timestamp)
        entry = (sorted(end_dates), {})
        cache[(network, station, loc, chan)] = entry
    boundaries, results = entry
    epoch_rank = bisect.bisect_left(boundaries, UTCDateTime(time_search_begin).timestamp)
    if epoch_rank not in results:
        results[epoch_rank] = _get_station_info_from_inventory_uncached(
            network, station, time_search_begin, inventory, loc, chan
        )
    return results[epoch_rank]


def _get_station_info_from_inventory_uncached(
    network: str,
    station: str,
    time_search_begin: str,
    inventory: Inventory,
    loc: Optional[str] = None,
    chan: Optional[str] = None,
) -> tuple:
    """Uncached body of get_station_info_from_inventory()."""
    logger.debug(f"Fetching station info from inventory for {network}.{station}...")

    # Prepare regex pattern for channel and location for inventory.select()
    re_chan = chan[:2] + "?" if chan else "*"
    select_loc = loc if loc is not None else "*"

    try:
        # Select matching station entries from the inventory
        inv = inventory.select(
            network=network,
            station=station,
            location=select_loc,
            channel=re_chan,
            starttime=time_search_begin,
            # endtime=time_search_end,
        )
    except Exception as e:
        logger.error(f"Error selecting data from inventory: {e}")
        return (None, None, None, None, [])

    # Convert inventory to a DataFrame for easier processing
    df = inventory2df(inv)
    if df.empty:
        logger.debug(f"No matching data found in inventory for {network}.{station}.")
        return (None, None, None, None, [])

    # Use helper function to filter and extract required data
    return get_missing_info_from_df(df, loc, chan)


FDSNWS_TIMEOUT_S = 30
# A failed FDSNWS request (timeout, connection or server error) is not cached by
# lru_cache; it is only remembered for this long so that a dead server is not
# queried again for every pick, then retried.
FDSNWS_RETRY_AFTER_S = 300
_fdsnws_failures: Dict[str, float] = {}


class FdsnwsError(ValueError):
    """FDSNWS station request failed (transient: not cached)."""


@functools.lru_cache(maxsize=4096)
def get_station_info_from_fdsnws(
    network: str,
    station: str,
    time_search_begin: str,
    time_search_end: str,
    fdsnws_station_url: str,
    loc: Optional[str] = None,
    chan: Optional[str] = None,
) -> tuple:
    """Get station coordinates from fdsnws, find all channels

    Args:
        network (str): station's network
        station (str): stations's name
        time_search (Union[datetime, pd.Timestamp]): time
        fdsnws_station_url (str): station fdsnws url
        loc (Optional[str], optional): location code. Defaults to None.
        chan (Optional[str], optional): channel. Defaults to None.

    Returns:
        tuple: station's latitude, longitude, elevation, location, channels
    """
    logger.debug(f"Getting station info from fdsnws: {network}.{station}")
    # if not time_search:
    #     time_search = UTCDateTime.now()

    url = (
        f"{fdsnws_station_url}/fdsnws/station/1/query?"
        f"network={network}&"
        f"station={station}&"
        f"starttime={time_search_begin}&"
        f"endtime={time_search_end}&"
        f"format=text&"
        f"level=channel"
    )

    failed_at = _fdsnws_failures.get(url)
    if failed_at is not None and time.monotonic() - failed_at < FDSNWS_RETRY_AFTER_S:
        raise FdsnwsError(f"FDSNWS request failed recently, not retried yet: {url}")

    try:
        response = requests.get(url, timeout=FDSNWS_TIMEOUT_S)
        # 204 (default) or 404 (nodata=404): the station is unknown — a
        # definitive answer, cached like a success.
        if response.status_code in (204, 404) or not response.text.strip():
            logger.debug(f"No station metadata for {network}.{station} at {url}")
            return (None, None, None, None, None)
        response.raise_for_status()
        df = pd.read_csv(
            io.StringIO(response.text), sep="|", skipinitialspace=True, dtype=str
        )
    except Exception as e:
        _fdsnws_failures[url] = time.monotonic()
        logger.warning(f"Failed to load station map from {url}: {e}")
        # raising (instead of returning) keeps the failure out of lru_cache
        raise FdsnwsError(f"FDSNWS request failed: {url}: {e}") from e
    _fdsnws_failures.pop(url, None)

    # Network|Station|Location|Channel|Latitude|Longitude|Elevation|Depth|
    df.columns = df.columns.str.replace("#", "")
    df.columns = [x.strip() for x in df.columns]
    df = df.fillna("")
    df["Latitude"] = df["Latitude"].apply(np.float32)
    df["Longitude"] = df["Longitude"].apply(np.float32)
    df["Elevation"] = df["Elevation"].apply(np.float32)
    df["Location"] = df["Location"].astype(str)
    df["Channel"] = df["Channel"].astype(str)
    df["SampleRate"] = df["SampleRate"].apply(np.float32)

    return get_missing_info_from_df(df, loc, chan)


P_PHASE_TYPES = ("P", "Pg", "Pn")
S_PHASE_TYPES = ("S", "Sg", "Sn")


def _inside_bbox(coord: Optional[Dict[str, float]], bbox: Dict[str, float]) -> bool:
    """Same bounds (inclusive) as db.filter_stations_by_bbox."""
    if not coord or coord.get("latitude") is None or coord.get("longitude") is None:
        return False
    return (
        bbox["min_lat"] <= coord["latitude"] <= bbox["max_lat"]
        and bbox["min_lon"] <= coord["longitude"] <= bbox["max_lon"]
    )


def import_phases(
    df: Optional[pd.DataFrame] = None,
    P_proba_threshold: float = 0,
    S_proba_threshold: float = 0,
    P_uncertainty: Optional[float] = 0.1,
    S_uncertainty: Optional[float] = 0.2,
    info_sta: Optional[Union[Inventory, str]] = None,
    fallback_df: Optional[pd.DataFrame] = None,
    bbox: Optional[Dict[str, float]] = None,
) -> List[Phase]:
    """
    Import phases from a DataFrame and filter them based on given thresholds.

    Parameters:
        df (pd.DataFrame, optional): DataFrame containing phase information. Default is None.
        P_proba_threshold (float, optional): Probability threshold for P phases. Default is 0.
        S_proba_threshold (float, optional): Probability threshold for S phases. Default is 0.
        P_uncertainty (Optional[float], optional): Uncertainty for P phases. Default is 0.1.
        S_uncertainty (Optional[float], optional): Uncertainty for S phases. Default is 0.2.
        info_sta (Optional[Union[Inventory, str]], optional): Station information. Default is None.
        fallback_df (Optional[pd.DataFrame], optional): Fallback station information DataFrame. Default is None.
        bbox (Optional[Dict[str, float]], optional): Keep only picks whose
            station lies inside (min_lat, max_lat, min_lon, max_lon). Applied
            on the fetched coordinates, so it also covers fetch_method
            "fdsnws", whose stations are not filtered at config load.

    Returns:
        List[Phase]: List of Phase objects created from the DataFrame.
    """
    phases: List[Phase] = []
    outside_bbox: Set[str] = set()
    n_outside_bbox = 0

    # Validate DataFrame
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        logger.info("Input DataFrame is None, not a DataFrame, or empty.")
        return phases

    # Check required columns
    required_columns = ["station_id", "phase_type", "phase_time", "phase_score"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        logger.error(f"Available columns: {list(df.columns)}")
        return phases

    # Handle optional "channel" column
    if "channel" in df.columns:
        channel = df["channel"].fillna("").astype(str)

        # Append channel only if at least one non-empty value exists
        if (channel.str.strip() != "").any():
            # The positional split below needs station_id = NET.STA and
            # channel = LOC.CHA (LOC may be empty: ".SHZ"). Any other shape
            # (e.g. channel "HHZ") would put the channel code in the location
            # field; such rows are dropped, not silently mislabelled.
            station_id = df["station_id"].astype(str)
            n_sta_parts = station_id.str.count(r"\.") + 1
            n_chan_parts = channel.str.count(r"\.") + 1
            bad = (n_sta_parts != 2) | ((channel != "") & (n_chan_parts != 2))
            if bad.any():
                example = df.loc[bad].iloc[0]
                logger.warning(
                    f"{int(bad.sum())} pick(s) dropped: station_id must be "
                    f"NET.STA and channel LOC.CHA (e.g. station_id="
                    f"'{example['station_id']}', channel='{channel[bad].iloc[0]}')"
                )
                df, channel, station_id = df.loc[~bad], channel[~bad], station_id[~bad]
            df = df.copy()
            df["station_id"] = station_id.where(channel == "", station_id + "." + channel)

    # Filter by phase score thresholds
    # Same phase families as the SQL pick queries in core.py
    df = df.loc[
        ~(df["phase_type"].isin(P_PHASE_TYPES) & (df["phase_score"] < P_proba_threshold))
        & ~(df["phase_type"].isin(S_PHASE_TYPES) & (df["phase_score"] < S_proba_threshold))
    ]

    # Iterate through filtered rows
    for row in df.itertuples(index=False):
        try:
            # Split station ID into components
            components = str(row.station_id).split(".")
            net = components[0] if len(components) > 0 else None
            sta = components[1] if len(components) > 1 else None
            loc = components[2] if len(components) > 2 else None
            chan = components[3] if len(components) > 3 else None
        except ValueError as e:
            logger.error(f"Error parsing station_id: {row.station_id}. Error: {e}")
            continue

        # Extract optional fields
        evaluation = getattr(row, "phase_evaluation", None)
        method = getattr(row, "phase_method", None)
        event_id = getattr(row, "event_id", None)
        if pd.isna(event_id):
            event_id = None
        agency = getattr(row, "agency", None)
        if pd.isna(agency):
            agency = None

        # A malformed row (missing phase_type) must not abort the whole import.
        if pd.isna(row.phase_type) or not str(row.phase_type).strip():
            logger.debug(f"Skipping pick with missing phase_type: {row}")
            continue

        # Time uncertainty
        phase_type = str(row.phase_type).upper()
        time_uncertainty = (
            P_uncertainty if phase_type.startswith("P") else S_uncertainty
        )

        # Create Phase object
        try:
            myphase = Phase(
                network=net,
                station=sta,
                location=loc,
                channel=chan[:2] if chan else None,
                phase=row.phase_type,
                time=row.phase_time,
                time_uncertainty=time_uncertainty,
                proba=row.phase_score,
                evaluation=evaluation,
                method=method,
                event_id=event_id,
                agency=agency,
                info_sta=info_sta,
                fallback_df=fallback_df,
            )
        except ValueError as e:
            logger.debug(f"ValueError creating Phase object for row: {row}. Error: {e}")
            continue
        except Exception as e:
            logger.exception(f"Unexpected error creating Phase object: {e}")
            raise

        if bbox and not _inside_bbox(myphase.coord, bbox):
            outside_bbox.add(f"{myphase.network}.{myphase.station}")
            n_outside_bbox += 1
            continue

        # Append phase outside try blocks
        phases.append(myphase)

        # Optionally show phase details
        if logger.isEnabledFor(logging.DEBUG):
            myphase.show_all()

    if n_outside_bbox:
        logger.info(
            f"bbox: {n_outside_bbox} pick(s) from {len(outside_bbox)} station(s) "
            f"outside the area removed: {', '.join(sorted(outside_bbox))}"
        )

    # Log cache information if applicable
    if isinstance(info_sta, str):
        logger.info(get_station_info_from_fdsnws.cache_info())

    return phases
