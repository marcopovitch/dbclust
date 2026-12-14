#!/usr/bin/env python
"""DBClust unified runner with pluggable executors.

This module provides a unified entry point for running DBClust with
different parallel execution backends (Parsl, Ray, Dask).

The executor is parallel.executor: sequential, parsl_thread (default),
parsl_hte, ray, dask or parsl_slurm. Each reads its own parallel sub-section
(local, parsl, ray, slurm).

Usage:
    python -m dbclust.runner -c config.yml
    python -m dbclust.runner -c config.yml -l debug
"""

import argparse
import glob
import logging
import os
import signal
import sys
import warnings
from typing import Tuple

# Prevent thread explosion with numerical libraries (must be set before other imports)
# Restricted to macOS: on Linux/HPC these are intentionally left unset so that
# numerical libraries can use all available cores.
if sys.platform == "darwin_disable":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

from dbclust.config import DBClustConfig
from dbclust.config import unused_parallel_subsections
from dbclust.core import dbclust
from dbclust.executors import get_executor
from dbclust.executors.base import config_fingerprint
from dbclust.executors.base import read_completed_checkpoint
from dbclust.parallel_import import merge_databases
from dbclust.proj_local import ensure_local_proj_data
from dbclust.proj_local import resolve_local_proj_data

warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger("dbclust")


def run_sequential(cfg: DBClustConfig) -> list:
    """Run DBClust sequentially for single-worker mode.

    Args:
        cfg: DBClust configuration object.

    Returns:
        List of results from all time partitions.
    """
    logger.info("Running in sequential mode")
    results = []
    for idx, (start, end) in enumerate(cfg.time.time_partitions):
        logger.info(f"Processing partition {idx}: {start} -- {end}")
        results.append(dbclust(cfg=cfg, df=None, job_index=idx))
    return results


def run_parallel(cfg: DBClustConfig) -> list:
    """Run DBClust in parallel using the configured executor.

    Installs SIGINT/SIGTERM handlers so that Ctrl+C cleanly shuts down the
    executor (Ray / Dask / Parsl) and then kills the entire process group to
    ensure no orphan worker processes survive.

    Args:
        cfg: DBClust configuration object.

    Returns:
        List of results from all time partitions.
    """
    executor = get_executor(cfg)
    logger.info(f"Using executor: {executor.name}")

    # Check if all partitions are already completed
    completed = _load_completed_indices(cfg)
    if completed:
        logger.info(f"Found {len(completed)} completed partitions from previous run")

    _shutdown_called = [False]
    _old_sigint = [signal.getsignal(signal.SIGINT)]
    _old_sigterm = [signal.getsignal(signal.SIGTERM)]

    def _install_handlers():
        def _shutdown(signum, _frame):
            if _shutdown_called[0]:
                return
            _shutdown_called[0] = True
            sig_name = signal.Signals(signum).name
            logger.warning(f"Received {sig_name} — shutting down executor...")
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            try:
                executor.cleanup()
            except Exception:
                pass
            os.kill(os.getpid(), signum)

        _old_sigint[0] = signal.signal(signal.SIGINT, _shutdown)
        _old_sigterm[0] = signal.signal(signal.SIGTERM, _shutdown)

    # Install signal handlers only after executor.initialize() completes,
    # so that Parsl/Ray process launches don't accidentally trigger shutdown.
    executor.on_initialized = _install_handlers
    try:
        logger.info("Calling executor.run()...")
        results = executor.run()
        logger.info(f"executor.run() returned {len(results)} results")
        return results
    finally:
        if not _shutdown_called[0]:
            signal.signal(signal.SIGINT, _old_sigint[0])
            signal.signal(signal.SIGTERM, _old_sigterm[0])


def run_processing(cfg: DBClustConfig) -> Tuple[list, bool]:
    """Run every time partition with parallel.executor.

    Returns the results and whether the run was sequential (no checkpoint).
    """
    executor_name = cfg.parallel.executor
    sequential = executor_name == "sequential"
    for section in unused_parallel_subsections(cfg.yaml_data, executor_name):
        logger.warning(f"executor {executor_name}: parallel.{section} is ignored")

    # Node-local copy of pyproj's data: resolved once here, applied by each
    # worker (parsl_hte/parsl_slurm get it as an argument, the others read it
    # from cfg), and in this process for executors that run tasks here.
    cfg.local_proj_dir = resolve_local_proj_data(
        cfg.parallel.local_proj_data, executor_name
    )
    if executor_name in ("sequential", "parsl_thread"):
        ensure_local_proj_data(cfg.local_proj_dir)

    if sequential:
        return run_sequential(cfg), True
    return run_parallel(cfg), False


def _checkpoint_path(cfg: DBClustConfig) -> str:
    profiles_path = cfg.file.task_profiles_path or os.path.join(
        cfg.catalog.qml_path, "task_profiles.csv"
    )
    return profiles_path.replace(".csv", ".completed.json")


def _load_completed_indices(cfg: DBClustConfig) -> set:
    """Load the set of successfully completed job indices from the checkpoint file.

    The checkpoint also stores a fingerprint of the temporal config; a stale,
    unreadable or missing checkpoint yields an empty set, so that no temp DB
    from an unknown or incompatible run gets merged.
    """
    checkpoint_path = _checkpoint_path(cfg)
    done, status = read_completed_checkpoint(checkpoint_path, config_fingerprint(cfg))
    if done is None:
        if status != "missing":
            logger.warning(f"Checkpoint {checkpoint_path} is {status}, no job considered completed.")
        return set()
    return done


def prepare_final_db(cfg: DBClustConfig, sequential: bool) -> bool:
    """Set the final DB of an earlier run aside before a fresh run.

    finalize_sqlite merges into the final DB with INSERT OR IGNORE. That is
    what a resume needs: the temp DBs of the jobs merged by the interrupted
    run are deleted, the final DB is their only copy. A fresh run must not
    merge into it: the earlier run's events would stay, and an event found
    again with the same origin time (hence the same event_id) would keep its
    old version.

    Fresh run = sequential (no checkpoint, every partition is re-run) or a
    checkpoint missing, stale (result-affecting config changed) or invalid.
    The final DB (and its -wal/-shm) is then renamed to <db>.prev, replacing
    an older .prev. Decided here, before the executor resets the checkpoint:
    a fresh run that crashes before its merge must not be resumed into the
    earlier catalogue.

    Returns:
        True if a final DB was set aside.
    """
    final_db = cfg.catalog.sqlite_db_fullpath
    if not cfg.catalog.enable_sqlite or not final_db or not os.path.exists(final_db):
        return False
    if not sequential:
        _, status = read_completed_checkpoint(_checkpoint_path(cfg), config_fingerprint(cfg))
        if status == "ok":
            logger.info(f"Resuming: merging into the existing {final_db}.")
            return False
        reason = f"checkpoint {status}"
    else:
        reason = "sequential run"
    prev = final_db + ".prev"
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(prev + suffix):
            os.remove(prev + suffix)
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(final_db + suffix):
            os.replace(final_db + suffix, prev + suffix)
    logger.warning(
        f"Fresh run ({reason}): the existing catalogue {final_db} comes from an "
        f"earlier run and was moved to {prev}; this run rebuilds it from its "
        f"own results only."
    )
    return True


def finalize_sqlite(cfg: DBClustConfig, completed_job_indices=None) -> bool:
    """Finalize SQLite database after processing.

    Merges all per-worker temporary databases into the final database,
    then refreshes the event coordinates view.

    Only temp DBs whose job_index appears in completed_job_indices are merged.
    This prevents partial results from failed/killed workers from polluting
    the final database.

    Args:
        cfg: DBClust configuration object.
        completed_job_indices: Set of job indices that completed successfully.
            If None, all temp DBs are merged (sequential mode, no checkpoint).

    Returns:
        True if finalization succeeded (or SQLite is disabled), False if the
        merge failed.
    """
    if not cfg.catalog.enable_sqlite:
        return True

    temp_dir = cfg.catalog.temp_db_dir or cfg.catalog.sqlite_db_path
    all_temp_db_paths = sorted(glob.glob(os.path.join(temp_dir, "tmp_worker_*.db")))

    if not all_temp_db_paths:
        final_db = cfg.catalog.sqlite_db_fullpath
        if final_db and os.path.exists(final_db):
            # Re-run of a run already merged (temp DBs removed after the
            # merge): nothing left to do, and nothing went wrong.
            logger.info(
                f"No temp DBs to merge and {final_db} already exists: nothing to finalize."
            )
            return True
        # No worker produced a temp DB: no event was found. That is a valid
        # outcome; crashed jobs are reported separately by the caller.
        logger.warning("No temp DBs found to merge, skipping SQLite finalization.")
        return True

    if completed_job_indices is not None:
        temp_db_paths = []
        skipped = []
        for p in all_temp_db_paths:
            basename = os.path.basename(p)  # tmp_worker_42.db
            try:
                idx = int(basename.replace("tmp_worker_", "").replace(".db", ""))
            except ValueError:
                skipped.append(p)
                continue
            if idx in completed_job_indices:
                temp_db_paths.append(p)
            else:
                skipped.append(p)
        if skipped:
            logger.warning(
                f"Skipping {len(skipped)} temp DB(s) from failed/incomplete jobs: "
                + ", ".join(os.path.basename(p) for p in skipped)
            )
    else:
        temp_db_paths = all_temp_db_paths

    if not temp_db_paths:
        logger.warning("No completed temp DBs to merge, skipping SQLite finalization.")
        return False

    logger.info(
        f"Merging {len(temp_db_paths)} temp DBs into {cfg.catalog.sqlite_db_fullpath}"
    )
    try:
        merge_databases(
            temp_db_paths,
            cfg.catalog.sqlite_db_fullpath,
            enable_quakeml=True,
            overlap_window_s=float(cfg.time.overlap_window),
        )
    except Exception as e:
        logger.error(f"Failed to merge temp databases: {e}")
        return False

    if not cfg.catalog.keep_temp_db_after_merge:
        for p in temp_db_paths:
            for suffix in ("", "-shm", "-wal"):
                path = p + suffix
                if not os.path.exists(path):
                    continue
                try:
                    os.remove(path)
                    logger.debug(f"Removed temp DB file: {path}")
                except OSError as e:
                    logger.warning(f"Could not remove temp DB file {path}: {e}")
    else:
        logger.info(f"Keeping temp DBs in {temp_dir} (keep_temp_db_after_merge=True)")

    return True


def main():
    """Main entry point for DBClust runner."""
    app_logger = logging.getLogger("dbclust")
    parser = argparse.ArgumentParser(
        description="DBClust - Seismic event detection and localization"
    )
    parser.add_argument(
        "-c",
        "--conf",
        default=None,
        dest="configfile",
        help="YAML configuration file.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "-p",
        "--profile",
        default=None,
        dest="velocity_profile_name",
        help="Velocity profile name to use.",
        type=str,
    )
    parser.add_argument(
        "-l",
        "--loglevel",
        default="INFO",
        dest="loglevel",
        help="Log level (debug, warning, info, error).",
        type=str,
    )
    parser.add_argument(
        "--pick-start",
        default=None,
        dest="pick_start",
        help="Override pick.start from the config file (ISO 8601, e.g. 2026-07-30T00:00:00).",
        type=str,
    )
    parser.add_argument(
        "--pick-end",
        default=None,
        dest="pick_end",
        help="Override pick.end from the config file (ISO 8601, e.g. 2026-07-31T00:00:00).",
        type=str,
    )

    args = parser.parse_args()

    # Set log level
    numeric_level = getattr(logging, args.loglevel.upper(), None)
    if not isinstance(numeric_level, int):
        app_logger.error(f"Invalid loglevel '{args.loglevel.upper()}'!")
        app_logger.error("loglevel should be: debug, warning, info, error.")
        sys.exit(255)

    logging.basicConfig(stream=sys.stdout, level=numeric_level, force=True)
    # Set level on the dbclust parent logger so all child loggers inherit it
    logging.getLogger("dbclust").setLevel(numeric_level)
    # Suppress pyocto's routine "Did not associate more events" WARNING — it fires
    # on every cluster that yields 0 events and is redundant with our own log.
    if numeric_level > logging.DEBUG:
        logging.getLogger("pyocto").setLevel(logging.ERROR)

    # Load configuration
    cfg = DBClustConfig(
        args.configfile,
        pick_start_override=args.pick_start,
        pick_end_override=args.pick_end,
    )
    cfg.log_level = numeric_level
    cfg.show()

    # A fresh run (not a resume) must not merge into an earlier run's catalogue.
    prepare_final_db(cfg, sequential=cfg.parallel.executor == "sequential")

    # Run processing
    results, sequential = run_processing(cfg)

    # Finalize SQLite database. In parallel mode only merge DBs from jobs
    # recorded in the checkpoint; the sequential runner writes no checkpoint
    # (exceptions propagate), so every temp DB it produced is merged.
    # Restricted to this run's partitions: a temp DB left by a previous run
    # with more partitions in the same directory must not be merged.
    completed_indices = (
        set(range(len(cfg.time.time_partitions)))
        if sequential
        else _load_completed_indices(cfg)
    )
    finalize_ok = finalize_sqlite(cfg, completed_job_indices=completed_indices)

    n_crashed = sum(1 for r in results if r is None)
    n_partial = sum(1 for r in results if r is False)
    app_logger.info(f"Processing complete. {len(results)} partitions processed.")
    if n_crashed:
        app_logger.error(
            f"{n_crashed} partition(s) crashed: not merged, will be re-run on resume."
        )
    if n_partial:
        # Picks dropped in some windows (bad station coordinates, association
        # exhausted at the last window) are not recoverable by a re-run: the
        # partition is merged and this is only reported, not treated as a failure.
        app_logger.warning(
            f"{n_partial} partition(s) completed with dropped picks "
            f"(see 'unrecoverable picks' in the worker logs)."
        )

    # Flush output and exit cleanly
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(0 if finalize_ok and not n_crashed else 1)


if __name__ == "__main__":
    main()
