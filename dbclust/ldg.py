"""Pick filters specific to LDG (CEA) bulletins."""
from collections import defaultdict
from typing import Any, Dict, List


# Phases the LDG bulletins carry that are useful downstream. Anything else
# (PKP1, PKIKP, pP, ...) is dropped.
_ALLOWED_PHASES = {"P", "Pn", "Pg", "S", "Sn", "Sg"}


def filter_LDG_P_S(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the useful LDG phases, per (event, station).

    Pn, Pg, Sn and Sg are always kept. A generic P (S) is kept only when no
    Pn/Pg (Sn/Sg) pick exists for the same event and station, since the
    bulletin may give both labels for one arrival. Every other phase is
    dropped. The grouping key is (event_id, station_id): a station's Pn/Pg
    in another event must not remove its P here (db2dbclust used to filter
    over the whole database and lost ~8.6 % of the LDG picks, almost all P,
    on January 2016).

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
        phase = line["phase_type"]
        if phase not in _ALLOWED_PHASES:
            continue
        found = phases[(line.get("event_id"), line["station_id"])]
        if phase == "P" and found & {"Pn", "Pg"}:
            continue
        if phase == "S" and found & {"Sn", "Sg"}:
            continue
        filtered_lines.append(line)
    return filtered_lines
