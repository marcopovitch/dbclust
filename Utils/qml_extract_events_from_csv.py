#!/usr/bin/env python
import argparse
import os
import sys

import pandas as pd
from obspy import Catalog
from obspy import read_events

try:  # imported as a package (Utils.xxx) or run as a script from Utils/
    from Utils.sc3ml_version import modify_sc3ml_version
except ImportError:
    from sc3ml_version import modify_sc3ml_version


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Process CSV and QML files")
    parser.add_argument(
        "--csv",
        "-c",
        required=True,
        dest="csvfile",
        help="CSV file containing event IDs",
    )
    parser.add_argument(
        "--qml",
        "-q",
        required=True,
        dest="qmlfile",
        help="QML file containing seismic events",
    )
    parser.add_argument(
        "--output", "-o", dest="outputfile", required=True, help="Output file name"
    )
    parser.add_argument(
        "--eventid_col",
        default="event_id",
        help="Name of the column in the CSV file containing event IDs",
    )

    args = parser.parse_args()

    if not os.path.exists(args.csvfile) or not os.path.isfile(args.csvfile):
        print(f"'{args.csvfile}' does not exist, or is not a file")
        sys.exit(1)

    if not os.path.exists(args.qmlfile) or not os.path.isfile(args.qmlfile):
        print(f"'{args.qmlfile}' does not exist, or is not a file")
        sys.exit(1)

    _, qml_ext = os.path.splitext(args.outputfile)
    if qml_ext not in [".qml", ".sc3ml"]:
        print(f"'{args.qmlfile}' should have '.qml' or 'sc3ml' extension !")
        sys.exit(1)

    if os.path.exists(args.outputfile):
        print(f"'{args.outputfile}' already exits !")
        sys.exit(1)

    print(f"Reading '{args.csvfile}'")
    df = pd.read_csv(args.csvfile)
    print(f"Reading '{args.qmlfile}'")
    cat = read_events(args.qmlfile)

    cat_keep = Catalog()
    to_keep = []

    for e in cat.events:
        if e.resource_id.id in df[args.eventid_col].values:
            to_keep.append(e)

    cat_keep.events = to_keep

    # Write the output file to QML format
    print(f"Writing to '{args.outputfile}'")
    cat_keep.write(args.outputfile, format="QUAKEML")

    # Write the output file to SC3ML format
    print(f"Writing to '{args.outputfile}'")
    output_sc3ml = args.outputfile.replace(".qml", ".sc3ml")
    cat_keep.write(output_sc3ml, format="SC3ML")
    modify_sc3ml_version(output_sc3ml)
