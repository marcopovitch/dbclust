"""Pick filters specific to LDG (CEA) bulletins."""
from collections import defaultdict
from typing import Any, Dict, List


def filter_LDG_P_S(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop generic P (S) picks doubled by a Pn/Pg (Sn/Sg) of the same event.

    LDG bulletins may give both a generic P and a Pn/Pg for one station of
    one event: the generic one is dropped. The grouping key is
    (event_id, station_id): a station's Pn/Pg in another event must not
    remove its P here (db2dbclust used to filter over the whole database and
    lost ~8.6 % of the LDG picks, almost all P, on January 2016).

    Args:
        lines: pick dicts with "station_id", "phase_type" and "event_id".

    Returns:
        The filtered list, in the input order.
    """
    phases = defaultdict(set)
    for line in lines:
        phases[(line.get("event_id"), line["station_id"])].add(line["phase_type"])

    filtered_lines = []
    for line in lines:
        found = phases[(line.get("event_id"), line["station_id"])]
        if line["phase_type"] == "P" and found & {"Pn", "Pg"}:
            continue
        if line["phase_type"] == "S" and found & {"Sn", "Sg"}:
            continue
        filtered_lines.append(line)
    return filtered_lines
