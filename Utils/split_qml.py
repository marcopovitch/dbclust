#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import os
import sys
import warnings
from multiprocessing import Pool

from obspy import Catalog
from obspy import read_events
from obspy import UTCDateTime

try:  # imported as a package (Utils.xxx) or run as a script from Utils/
    from Utils.sc3ml_version import modify_sc3ml_version
except ImportError:
    from sc3ml_version import modify_sc3ml_version


def process_month(cat: Catalog, year: int, month: int, output_dir: str, split_by_event: bool=False) -> None:
    starttime = UTCDateTime(year, month, 1)
    if month == 12:
        endtime = UTCDateTime(year + 1, 1, 1)
    else:
        endtime = UTCDateTime(year, month + 1, 1)
    month_cat = cat.filter(f"time >= {starttime}", f"time < {endtime}")
    if len(month_cat) == 0:
        return

    if split_by_event:
        # split the catalog by events and write each event in year/month directory
        # Directory of the month cat.filter selected the event for (filter
        # uses the preferred origin; origins[0] may be another month).
        path = f"{output_dir}/{year}/{month:02d}"
        os.makedirs(path, exist_ok=True)
        for e in month_cat.events:
            event_id = e.resource_id.id.split("/")[-1]
            event_file = f"{path}/{event_id}.qml"
            e.write(event_file, format="QUAKEML")
    else:
        # split catalog by year and month in a single sc3ml file
        split_file = f"{output_dir}/{year}_{month}.sc3ml"
        print(split_file)
        os.makedirs(os.path.dirname(split_file), exist_ok=True)
        # suppress the warning about the version of QuakeML
        month_cat.write(split_file, format="SC3ML")
        modify_sc3ml_version(split_file)


def split(filename: str, output_dir: str, n_jobs: int = 4, split_by_event=False) -> None:
    # read quakeml
    print(f"Reading {filename} ...")
    cat = read_events(filename)

    # split catalog by year and month using cat.filter on time attribute
    # get the min and max years from the events in catalog
    # same origin as cat.filter (preferred, else the first); events without
    # origin are never selected by the time filter
    time_list = [
        (ev.preferred_origin() or ev.origins[0]).time for ev in cat if ev.origins
    ]
    if not time_list:
        print("No event with an origin, nothing to split")
        return
    min_year = min(time_list).year
    max_year = max(time_list).year

    warnings.filterwarnings("ignore", category=UserWarning)

    with Pool(n_jobs) as pool:
        pool.starmap(
            process_month,
            [
                (cat, year, month, output_dir, split_by_event)
                for year in range(min_year, max_year + 1)
                for month in range(1, 13)
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split QuakeML catalog by year and month"
    )
    parser.add_argument(
        "-f", "--catalog", type=str, help="Path to QuakeML catalog file"
    )
    parser.add_argument(
        "-d", "--directory", type=str, help="Output directory for split files"
    )
    parser.add_argument(
        "-j", "--n_jobs", type=int, default=4, help="Number of parallel jobs"
    )
    # add option to split by event
    parser.add_argument(
        "-e",
        "--split_by_event",
        action="store_true",
        help="Split catalog by event (default is by year and month)",
    )
    args = parser.parse_args()

    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    # Verify if catalog file exists
    if not os.path.isfile(args.catalog):
        raise FileNotFoundError(f"Catalog file '{args.catalog}' does not exist.")

    # Verify if directory does not exist
    # if os.path.exists(args.directory):
    #     raise FileExistsError(f"Output directory '{args.directory}' already exists.")
    # else:
    #     os.makedirs(args.directory, exist_ok=True) )

    split(args.catalog, args.directory, args.n_jobs, split_by_event=args.split_by_event)
