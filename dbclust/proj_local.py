"""Node-local copy of pyproj's data directory (proj.db) for worker processes.

PyOcto builds two CRS and two Transformer objects for every cluster and every
pick_match_tolerance tried, and each one queries proj.db, a SQLite file in the
virtualenv. On a shared filesystem (BeeGFS on the HPC) hundreds of workers
reading it at once made a projection cost 820-1000 ms instead of 7-9 ms
(OF run, 2026-12-05). Copying the data directory to node-local storage and
pointing pyproj at it with set_data_dir() removes that contention; the copy
holds the same files, so results do not change.

PROJ_DATA cannot do this: pyproj looks at set_data_dir(), then its own
bundled directory (always present with pip wheels), then PROJ_DATA.
"""

from __future__ import annotations

import getpass
import logging
import os
import shutil
import tempfile
import threading
import time
from typing import Optional, Union

logger = logging.getLogger("dbclust")

# Executors whose workers share the virtualenv through a network filesystem.
_AUTO_EXECUTORS = {"parsl_slurm"}

_lock = threading.Lock()
_done = False
_dir: Optional[str] = None
_report: Optional[str] = None
_report_level = logging.INFO


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # no login name (e.g. some containers)
        return str(os.getuid())


def default_target() -> str:
    """/dev/shm/<user>-proj-<pyproj version>, or the same under the temp dir.

    The pyproj version keeps two installations on one node apart.
    """
    import pyproj

    name = f"{_user()}-proj-{pyproj.__version__}"
    shm = "/dev/shm"
    if os.path.isdir(shm) and os.access(shm, os.W_OK):
        return os.path.join(shm, name)
    return os.path.join(tempfile.gettempdir(), name)


def resolve_local_proj_data(
    option: Union[bool, str, None], executor_name: str
) -> Optional[str]:
    """Translate parallel.local_proj_data into a target directory (None = off).

    auto: on for parsl_slurm only; true: on; false/None: off; other string:
    that directory.
    """
    if option is None or option is False:
        return None
    if option is True:
        return default_target()
    if option == "auto":
        return default_target() if executor_name in _AUTO_EXECUTORS else None
    return str(option)


def _complete(target: str, source: str) -> bool:
    """The target holds a full copy (same proj.db size as the source)."""
    try:
        return os.path.getsize(os.path.join(target, "proj.db")) == os.path.getsize(
            os.path.join(source, "proj.db")
        )
    except OSError:
        return False


def _copy(source: str, target: str) -> str:
    """Copy source to target safely when several workers start at once.

    Each process copies into its own temporary directory next to the target,
    then renames it atomically. If another process won the race, its complete
    copy is used and ours is removed. Returns the directory to use.
    """
    if _complete(target, source):
        return target
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=os.path.basename(target) + ".tmp-", dir=parent)
    try:
        shutil.copytree(source, tmp, dirs_exist_ok=True)
        try:
            os.rename(tmp, target)
            return target
        except OSError:
            # The target appeared meanwhile (another worker).
            if _complete(target, source):
                shutil.rmtree(tmp, ignore_errors=True)
                return target
            # A broken target we cannot replace: keep our own full copy.
            logger.warning(
                f"local_proj_data: {target} is incomplete, using {tmp} instead"
            )
            return tmp
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def ensure_local_proj_data(target: Optional[str]) -> Optional[str]:
    """Point pyproj at a node-local copy of its data, once per process.

    Returns the directory in use, or None when the option is off or the copy
    failed (pyproj then keeps its original directory and the run goes on).
    Idempotent: later calls return the first result without copying again.
    """
    global _done, _dir, _report, _report_level
    if target is None:
        return None
    with _lock:
        if _done:
            return _dir
        _done = True
        from pyproj import datadir

        source = datadir.get_data_dir()
        t0 = time.perf_counter()
        try:
            used = _copy(source, target)
            datadir.set_data_dir(used)
        except Exception as e:
            _report = (
                f"local_proj_data: copy of {source} to {target} failed ({e}); "
                f"pyproj keeps {source}"
            )
            _report_level = logging.WARNING
            logger.warning(_report)
            return None
        _dir = used
        _report = (
            f"local_proj_data: pyproj data in {used} (from {source}, "
            f"{time.perf_counter() - t0:.2f} s)"
        )
        logger.info(_report)
        return _dir


def log_local_proj_report(log: logging.Logger) -> None:
    """Repeat in a task log what ensure_local_proj_data did in this process.

    Workers copy the data before their task log exists, so the first message
    would otherwise be lost.
    """
    if _report is not None:
        log.log(_report_level, _report)


def _reset_for_tests() -> None:
    global _done, _dir, _report, _report_level
    with _lock:
        _done, _dir, _report, _report_level = False, None, None, logging.INFO
