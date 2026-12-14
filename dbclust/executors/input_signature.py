"""Signature of a run's input files, checked when the run is resumed.

The checkpoint fingerprint (config_fingerprint) covers the config text, not
the content of the files it names. Picks corrected in place between an
interruption and its resume (a re-exported CSV, then csv2parquet-sync) would
give a catalogue built partly from the old and partly from the new picks.

A fresh run records (size, mtime_ns) of its input files next to the
checkpoint (<task_profiles>.inputs.json). A resume compares them with the
files on disk and warns about every difference, then resumes: deleting the
checkpoint makes the next run start afresh (the earlier catalogue is then set
aside, see runner.prepare_final_db).

Inputs covered: pick.filenames (for a dataset partitioned by
year=YYYY/month=M, only the months of the run, so that adding later months
does not concern an earlier run), station.inventory_files, station.fallback
and the NLL templates (nll.template_path). Not covered: the NLL travel-time
grids (nll.time_path), about 150 000 files whose listing would take minutes
on a parallel file system, and which seldom change.
"""

import glob
import json
import logging
import os
import re
import tempfile
from datetime import timedelta
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import pandas as pd

logger = logging.getLogger("dbclust")

_PARTITION_RE = re.compile(r"(?:^|/)year=(\d+)/month=(\d+)(?:/|$)")
#: Listed by name in a warning, the rest only counted.
_MAX_LISTED = 10


def _expand(path: str) -> List[str]:
    """Files named by a config entry: a file, a directory or a glob pattern."""
    if os.path.isdir(path):
        return [os.path.join(root, f) for root, _, files in os.walk(path) for f in files]
    if glob.has_magic(path):
        return [f for f in glob.glob(path, recursive=True) if os.path.isfile(f)]
    return [path] if os.path.isfile(path) else []


def _month(value, shift_days: int) -> Optional[Tuple[int, int]]:
    """(year, month) of value shifted by shift_days, None if unknown."""
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value) + timedelta(days=shift_days)
    except (ValueError, TypeError):
        return None
    return ts.year, ts.month


def _in_run_months(path: str, first, last) -> bool:
    """False only for a year=/month= partition outside [first, last]."""
    match = _PARTITION_RE.search(path.replace(os.sep, "/"))
    if not match or first is None or last is None:
        return True
    return first <= (int(match.group(1)), int(match.group(2))) <= last


def input_files(cfg) -> List[str]:
    """Absolute paths of the input files whose changes matter to this run."""
    files = []
    pick = getattr(cfg, "pick", None)
    if pick is not None:
        # One day of margin: the first time window reaches back by the overlap.
        first = _month(getattr(pick, "start", None), -1)
        last = _month(getattr(pick, "end", None), +1)
        for entry in getattr(pick, "filenames", None) or []:
            files += [f for f in _expand(entry) if _in_run_months(f, first, last)]
    station = getattr(cfg, "station", None)
    if station is not None:
        for entry in (getattr(station, "inventory_files", None) or []) + (
            getattr(station, "fallback", None) or []
        ):
            files += _expand(entry)
    nll = getattr(cfg, "nll", None)
    template_path = getattr(nll, "template_path", None) if nll is not None else None
    if template_path:
        files += _expand(template_path)
    return sorted({os.path.abspath(f) for f in files})


def input_signature(cfg) -> Dict[str, List[int]]:
    """{path: [size, mtime_ns]} of input_files(cfg)."""
    signature = {}
    for path in input_files(cfg):
        st = os.stat(path)
        signature[path] = [st.st_size, st.st_mtime_ns]
    return signature


def signature_path(checkpoint_path: str) -> str:
    return checkpoint_path.replace(".completed.json", ".inputs.json")


def compare_signatures(old: Dict, new: Dict) -> Tuple[List[str], List[str], List[str]]:
    """(changed, added, removed) paths between two signatures."""
    changed = sorted(p for p in old.keys() & new.keys() if list(old[p]) != list(new[p]))
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    return changed, added, removed


def record_inputs(checkpoint_path: str, cfg) -> None:
    """Fresh run: record the input signature next to the checkpoint."""
    path = signature_path(checkpoint_path)
    try:
        signature = input_signature(cfg)
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".inputs_", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(signature, f)
        os.replace(tmp_path, path)
    except Exception as e:  # never stop a run for this check
        logger.warning(f"Could not record the input file signature in {path}: {e}")


def check_inputs_on_resume(checkpoint_path: str, cfg) -> bool:
    """Resume: warn about input files changed since the run started.

    Returns:
        True if a difference was found.
    """
    path = signature_path(checkpoint_path)
    if not os.path.exists(path):
        logger.info(
            f"No input file signature ({path}): run started before it was recorded, "
            f"input changes cannot be checked."
        )
        return False
    try:
        with open(path) as f:
            old = json.load(f)
        changed, added, removed = compare_signatures(old, input_signature(cfg))
    except Exception as e:
        logger.warning(f"Could not check the input files against {path}: {e}")
        return False
    if not (changed or added or removed):
        logger.info(f"Input files unchanged since the run started ({len(old)} files).")
        return False

    lines = []
    for label, paths in (("changed", changed), ("added", added), ("removed", removed)):
        if paths:
            shown = ", ".join(paths[:_MAX_LISTED])
            more = f" (+{len(paths) - _MAX_LISTED} more)" if len(paths) > _MAX_LISTED else ""
            lines.append(f"  {len(paths)} {label}: {shown}{more}")
    logger.warning(
        "Input files differ from those the interrupted run started with; resuming "
        "anyway, so the catalogue may mix both versions. Delete "
        f"{checkpoint_path} to start afresh.\n" + "\n".join(lines)
    )
    return True
