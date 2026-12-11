#!/usr/bin/env python
import argparse
import glob
import json
import logging
import os
import sys
from typing import Any
from typing import Dict
from typing import List

import pandas as pd
from obspy import Catalog
from obspy import read_events
from obspy.core.event import Event
from obspy.core.event import Origin

from dbclust.ldg import filter_LDG_P_S

logger = logging.getLogger("qml2dbclust")

"""
This script processes seismic event data from a QuakeML file and exports the picks to a CSV file in a format compatible with DBClust.

Functions:
    filter_LDG_P_S():
        Keeps Pn, Pg, Sn and Sg for LDG agency, plus a generic P (S) only when
        no Pn/Pg (Sn/Sg) is present for the same event and station.

    export_picks_to_phasenet_format():
        Exports picks from an event to a list of dictionaries in DBClust format.

Usage:
    Run the script with the following command-line arguments:
        -i, --input: Input QuakeML file (required)
        -o, --output: Output CSV file (required)
        -p, --probability: Set probability (default: the pick's own, else 1)
        -e, --evaluation: Override pick evaluation mode (automatic|manual)
        -m, --method: Override pick method_id (AIC|PHASENET|...)
        -a, --agency: Agency name
        -t, --event-type: Keep only events of these types (repeatable, e.g. -t earthquake "quarry blast")
        --from: Select start time window
        --to: Select end time window
        -l, --loglevel: Set log level (debug, warning, info, error)

Example:
    python qml2dbclust.py -i inputfile.qml -o outputfile.csv -p 0.9 -e manual -m PHASENET -a RENASS --from 2023-01-01T00:00:00 --to 2023-12-31T23:59:59 -l info

"""



def _pick_probability(pick, default: float = 1.0) -> float:
    """The pick's probability, stored by DBClust/PhaseNet as a JSON comment
    {"probability": {"name": ..., "value": ...}}; default when absent
    (review 2026-12-08, L7: it was always replaced by the CLI value)."""
    for c in pick.comments:
        try:
            info = json.loads(c.text)
            return float(info["probability"]["value"])
        except (json.JSONDecodeError, TypeError, KeyError, ValueError):
            continue
    return default

def export_picks_to_dbclust_format(
    event: Event,
    origin: Origin,
    probability: float = None,
    evaluation: str = None,
    method: str = None,
    agency: str = None,
    keep_manual_evaluation_only: bool = False,
    keep_disabled_picks: bool = False,
) -> List[Dict[str, Any]]:

    """
    station_id,channel,phase_type,phase_time,phase_score,phase_evaluation,phase_method,event_id,agency
    FR.ARTF,00.HH,P,2024-12-16T04:49:37.060000Z,0.30040574,automatic,PHASENET,,RENASS
    """

    lines = []
    for arrival in origin.arrivals:
        if not arrival.time_weight and not keep_disabled_picks:
            continue

        # if arrival.time_weight and arrival.time_residual:
        pick = next(
            (p for p in event.picks if p.resource_id == arrival.pick_id), None
        )
        if pick:
            if arrival.phase != pick.phase_hint:
                logger.warning(
                    f"[{event.resource_id.id}] {pick.waveform_id.get_seed_string()}: "
                    f"phase mismatch between arrival ({arrival.phase}) and pick ({pick.phase_hint}). "
                    "Using arrival phase."
                )
            line = {
                #"station_id": pick.waveform_id.get_seed_string().rstrip(".."),
                "station_id": ".".join(pick.waveform_id.get_seed_string().split(".")[0:2]),
                "channel": ".".join(pick.waveform_id.get_seed_string().split(".")[2:4]),
                "phase_type": arrival.phase,
                "phase_time": pick.time,
                "phase_score": (
                    probability if probability is not None else _pick_probability(pick)
                ),
                "phase_evaluation": pick.evaluation_mode,
                "phase_method": pick.method_id,
                # "eventid": event.resource_id.id.split("/")[-1],
                "event_id": event.resource_id.id,
            }

            if keep_manual_evaluation_only and pick.evaluation_mode != "manual":
                continue

            # override from command line args
            if evaluation:
                line["phase_evaluation"] = evaluation
            if method:
                line["phase_method"] = method
            if agency:
                line["agency"] = agency
            lines.append(line)

    if agency == "LDG":
        logger.info("Filtering out P and S phases for LDG")
        lines = filter_LDG_P_S(lines)

    return lines


def main():
    # default logger
    logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
    logger.setLevel(logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        dest="inputfile",
        help="input quakeml file",
        type=str,
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        dest="outputfile",
        help="output csv file",
        type=str,
    )
    parser.add_argument(
        "-p",
        "--probability",
        default=None,
        dest="probability",
        help="set probability (default: the pick's own probability comment, else 1)",
        type=float,
    )
    parser.add_argument(
        "-e",
        "--evaluation",
        default=None,
        dest="evaluation",
        help="override pick evaluation mode (automatic|manual)",
        type=str,
    )
    # keep manual evaluation only
    parser.add_argument(
        "-k",
        "--keep-manual",
        default=False,
        dest="keep_manual_evaluation_only",
        help="keep picks with manual evaluation only",
        action="store_true",
    )
    # add keep_disabled_picks
    parser.add_argument(
        "-d",
        "--keep-disabled",
        default=False,
        dest="keep_disabled_picks",
        help="keep disabled picks",
        action="store_true",
    )
    parser.add_argument(
        "-m",
        "--method",
        default=None,
        dest="method",
        help="override pick method_id (AIC|PHASENET|...)",
        type=str,
    )
    parser.add_argument(
        "-a",
        "--agency",
        default=None,
        dest="agency",
        help="agency name",
        type=str,
    )
    parser.add_argument(
        "-t",
        "--event-type",
        default=None,
        dest="event_types",
        help='keep only events of these QuakeML event types (several allowed, e.g. -t earthquake "quarry blast")',
        nargs="+",
        action="extend",
        type=str,
    )
    parser.add_argument(
        "--from",
        default=None,
        dest="from_time",
        help="select start time window",
        type=str,
    )
    parser.add_argument(
        "--to",
        default=None,
        dest="to_time",
        help="select end time window",
        type=str,
    )
    parser.add_argument(
        "-l",
        "--loglevel",
        default="INFO",
        dest="loglevel",
        help="loglevel (debug,warning,info,error)",
        type=str,
    )
    args = parser.parse_args()

    if not args.inputfile or not args.outputfile:
        parser.print_help()
        sys.exit(255)

    if os.path.isfile(args.outputfile):
        logger.error(f"outputfile {args.outputfile} already exists !")
        sys.exit(255)

    numeric_level = getattr(logging, args.loglevel.upper(), None)
    if not numeric_level:
        logger.error("Invalid loglevel '%s' !", args.loglevel.upper())
        logger.error("loglevel should be: debug,warning,info,error.")
        sys.exit(255)
    logger.setLevel(numeric_level)


    cat = Catalog()
    for f in glob.glob(args.inputfile):
        if not os.path.exists(f):
            logger.error(f"File {f} does not exist !")
        else:
            logger.info(f"Reading QuakeML file {f}")
            cat += read_events(f)

    rqt = []
    if args.from_time:
        rqt_from = f"time >= {args.from_time}"
        rqt.append(rqt_from)

    if args.to_time:
        rqt_to = f"time < {args.to_time}"
        rqt.append(rqt_to)

    if len(rqt):
        logger.info(f"Filtering in time {rqt}")
        cat = cat.filter(*rqt)

    if args.event_types:
        wanted = {t.strip().lower() for t in args.event_types}
        n_before = len(cat)
        cat = Catalog(
            events=[
                e for e in cat.events if str(e.event_type).lower() in wanted
            ]
        )
        logger.info(
            f"Filtering on event_type {sorted(wanted)}: {len(cat)}/{n_before} events kept"
        )

    df = pd.DataFrame(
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
    for event in cat.events:
        origin = event.preferred_origin()
        picks_list = export_picks_to_dbclust_format(
            event,
            origin,
            evaluation=args.evaluation,
            probability=args.probability,
            method=args.method,
            agency=args.agency,
            keep_manual_evaluation_only=args.keep_manual_evaluation_only,
            keep_disabled_picks=args.keep_disabled_picks,
        )

        # df = pd.concat([df, pd.DataFrame(picks_list)], ignore_index=True)
        picks_df = pd.DataFrame(picks_list)
        if not df.empty and not picks_df.empty:
            df = pd.concat([df, picks_df], ignore_index=True)
        elif not picks_df.empty:
            # df = picks_df.copy()
            df = picks_df

    df.to_csv(args.outputfile, index=False)


if __name__ == "__main__":
    main()
