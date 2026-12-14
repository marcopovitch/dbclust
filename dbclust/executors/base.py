"""Abstract base class for all DBClust executors.

This module defines the ExecutorBase class that all parallel execution
backends must inherit from.
"""

import csv
import json
import logging
import os
import random
import tempfile
import time
from pathlib import Path
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from dbclust.config import DBClustConfig
from dbclust.core import CSV_FIELDNAMES
from dbclust.executors.input_signature import check_inputs_on_resume
from dbclust.executors.input_signature import record_inputs

logger = logging.getLogger("dbclust")


#: Config entries that do not influence the catalog (execution resources, output
#: locations, logging): changing them must not invalidate a resume.
_FINGERPRINT_IGNORED = {
    "file": None,  # None = ignore the whole section, set = keep these keys
    "fdsnws_event": None,
    # executor and its settings: not result-affecting (time.partition_duration
    # is, and time stays entirely in the fingerprint)
    "parallel": None,
    "catalog": {"keep_not_existing_event"},
}



def _summary_worker_settings(parallel) -> List[Tuple[str, object]]:
    """Worker settings of the executor actually used, for execution_summary.csv.

    n_workers is not written for parsl_slurm: it is ignored there and was
    misleading in the summary.
    """
    rows = [("parallel_executor", parallel.executor)]
    if parallel.executor == "parsl_slurm":
        slurm = parallel.slurm
        rows += [
            ("max_blocks", slurm.max_blocks),
            ("max_workers_per_node", slurm.max_workers_per_node),
            ("cores_per_worker", slurm.cores_per_worker),
            ("cores_per_node", slurm.cores_per_node),
        ]
    elif parallel.executor != "sequential":
        rows += [
            ("n_workers", parallel.local.n_workers),
            ("oversubscription_factor", parallel.local.oversubscription_factor),
        ]
    return rows


def _result_affecting_config(yaml_data: dict) -> dict:
    """The part of the resolved YAML that determines the processing results."""
    kept = {}
    for section, value in yaml_data.items():
        if section in _FINGERPRINT_IGNORED:
            keep = _FINGERPRINT_IGNORED[section]
            if keep and isinstance(value, dict):
                kept[section] = {k: v for k, v in value.items() if k in keep}
            continue
        kept[section] = value
    nll = kept.get("nll")
    if isinstance(nll, dict):  # console output only
        kept["nll"] = {k: v for k, v in nll.items() if k not in ("verbose",)}
    return kept


def config_fingerprint(cfg: DBClustConfig) -> str:
    """Compute a short hash of the config parameters that define the results.

    The resolved YAML (CLI overrides included) is hashed, minus the entries that
    only concern execution (workers, Slurm), output locations and logging. If
    anything else changes between two runs (pick thresholds, clustering, NLL
    settings, zones, time window, period...), the checkpoint is invalidated and
    every task is reprocessed, instead of silently mixing two configurations
    in one catalog.

    Configs without a resolved YAML (e.g. built by hand) fall back to the
    temporal parameters only.
    """
    import hashlib
    import json

    yaml_data = getattr(cfg, "yaml_data", None)
    if isinstance(yaml_data, dict) and yaml_data:
        kept = _result_affecting_config(yaml_data)
        # pick.start/end absent from the YAML are derived from the pick data
        # (PickConfig.__post_init__) and never written back to yaml_data: hash
        # the effective values, or picks added outside the old time span
        # would resume on a checkpoint built for other time partitions.
        pick_yaml = kept.get("pick")
        if not isinstance(pick_yaml, dict):
            pick_yaml = {}
        pick_cfg = getattr(cfg, "pick", None)
        derived = {
            f"effective_{key}": str(getattr(pick_cfg, key, None))
            for key in ("start", "end")
            if pick_yaml.get(key) is None
        }
        if derived:
            kept["pick"] = {**pick_yaml, **derived}
        payload = json.dumps(kept, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    key = "|".join([
        str(cfg.pick.start),
        str(cfg.pick.end),
        str(cfg.time.partition_duration),
        str(cfg.time.time_window),
        str(cfg.time.overlap_window),
    ])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def read_completed_checkpoint(path: str, fingerprint: str) -> Tuple[Optional[Set[int]], str]:
    """Parse the completed-tasks checkpoint file.

    Single source of truth for the checkpoint format, shared by the executors
    (resume) and the runner (selecting which temp DBs to merge).

    Format (JSON-lines): first line {"fingerprint": ...}, then one
    {"done": <job_index>} per line. Any other content is "invalid".

    Returns:
        (done, status) where status is one of "missing", "ok", "stale"
        (fingerprint mismatch) or "invalid". ``done`` is None unless status
        is "ok".
    """
    if not os.path.exists(path):
        return None, "missing"

    try:
        with open(path) as f:
            first_line = f.readline()
            try:
                header = json.loads(first_line) if first_line else None
            except json.JSONDecodeError:
                header = None

            if not isinstance(header, dict) or set(header) != {"fingerprint"}:
                return None, "invalid"
            if header["fingerprint"] != fingerprint:
                return None, "stale"

            done: Set[int] = set()
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["done"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
            return done, "ok"
    except (OSError, ValueError, TypeError):
        return None, "invalid"


class ExecutorBase(ABC):
    """Abstract base class for parallel execution backends.

    All executor implementations (Ray, Parsl, Dask) must inherit from this
    class and implement the abstract methods.

    Attributes:
        cfg: DBClust configuration object.
        profile_csv_path: Path to the CSV file for task profiling.
    """

    def __init__(self, cfg: DBClustConfig):
        """Initialize the executor.

        Args:
            cfg: DBClust configuration containing parallel execution settings.
        """
        self.cfg = cfg
        self.profile_csv_path = cfg.file.task_profiles_path or os.path.join(
            cfg.catalog.qml_path, "task_profiles.csv"
        )
        self.summary_csv_path = cfg.file.execution_summary_path or os.path.join(
            cfg.catalog.qml_path, "execution_summary.csv"
        )
        self.run_start_time = None
        self.on_initialized: Optional[Callable] = None
        self._completed_cache: Optional[Set[int]] = None
        self._completed_fingerprint_written = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of this executor."""
        pass

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the executor (Ray init, Parsl load, etc.).

        This method should set up the parallel execution environment,
        including any necessary connections, worker pools, etc.
        """
        pass

    @abstractmethod
    def submit_task(self, job_index: int) -> Any:
        """Submit a single task and return a future.

        Args:
            job_index: The index of the time partition to process.

        Returns:
            A future object representing the pending task result.
        """
        pass

    @abstractmethod
    def wait_for_results(self, futures: List[Any]) -> Any:
        """Wait for futures and yield results as they complete.

        Args:
            futures: List of future objects from submit_task.

        Yields:
            Tuples of (job_index, result, duration, peak_memory_mb). ``result``
            is the dbclust() return value (True, or False when the job ran to
            completion but dropped picks) or None when the task crashed; use
            job_index -1 when the crashed task's index is unknown.
        """
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """Cleanup resources (shutdown, clear, etc.).

        This method should properly shutdown the parallel execution
        environment and release any resources.
        """
        pass

    def run(self) -> List[Any]:
        """Main execution loop - common for all executors.

        This method orchestrates the parallel execution of DBClust tasks:
        1. Initialize the executor
        2. Build and shuffle the partition map
        3. Submit all tasks
        4. Process results with progress tracking
        5. Cleanup resources

        Returns:
            List of results from all tasks.
        """
        self.run_start_time = datetime.now()
        logger.info(f"Starting parallel execution with {self.name}")
        logger.info(f"Number of workers: {self.cfg.parallel.local.n_workers}")
        logger.info(f"Number of time partitions: {len(self.cfg.time.time_partitions)}")

        self.initialize()
        try:
            results = self._run_initialized()
        finally:
            # Release workers/cluster even when submission or collection fails.
            self.cleanup()
        self._write_execution_summary(results)
        logger.info(f"Parallel execution completed with {self.name}")

        return results

    def _run_initialized(self) -> List[Any]:
        """Body of run() between initialize() and cleanup()."""
        if self.on_initialized:
            self.on_initialized()

        # Build partition map: job_index -> (start, end)
        indexed_partitions = list(enumerate(self.cfg.time.time_partitions))
        partition_map: Dict[int, Tuple] = {
            idx: (start, end) for idx, (start, end) in indexed_partitions
        }

        # Resume: skip already completed tasks
        done = self._load_completed()
        if done:
            indexed_partitions = [(idx, p) for idx, p in indexed_partitions if idx not in done]
            logger.info(f"Resuming: {len(done)} tasks already done, {len(indexed_partitions)} remaining")

        # Sort longest-first for load balancing (avoids slow stragglers at the end).
        # Falls back to random shuffle if no prior profile exists.
        indexed_partitions = self._sort_longest_first(indexed_partitions)

        # Initialize CSV file for progress tracking (append mode when resuming)
        if not done:
            self._init_csv()

        # Submit tasks with a sliding window to avoid exhausting file descriptors
        # when n_tasks is large (e.g. 10k+).  We keep at most max_inflight futures
        # alive at any time; new ones are submitted as old ones complete.
        n_submit = len(indexed_partitions)
        n_workers = self.cfg.parallel.local.n_workers or 1
        oversubscription = self.cfg.parallel.local.oversubscription_factor or 1
        max_inflight = n_workers * oversubscription
        logger.info(
            f"Submitting {n_submit} tasks (sliding window, max_inflight={max_inflight})..."
        )

        # Process results with progress tracking (windowed submission)
        return self._process_results_windowed(
            indexed_partitions, partition_map, max_inflight, done_offset=len(done)
        )

    def _sort_longest_first(self, indexed_partitions: List[Tuple]) -> List[Tuple]:
        """Sort partitions longest-first using durations from a previous task_profiles.csv.

        Unknown partitions (no prior record) are shuffled and appended after known ones.
        Falls back to random shuffle if no profile file exists.
        """
        ref = self.cfg.file.task_profiles_reference_path
        profile_path = Path(ref) if ref else Path(self.profile_csv_path)
        if not profile_path.exists():
            random.shuffle(indexed_partitions)
            return indexed_partitions

        durations: Dict[Tuple, float] = {}
        try:
            with open(profile_path, newline="") as f:
                for row in csv.DictReader(f):
                    key = (row["time_partition_start"], row["time_partition_end"])
                    try:
                        d = float(row["duration_sec"])
                        if key not in durations or d > durations[key]:
                            durations[key] = d
                    except (ValueError, KeyError):
                        pass
        except Exception:
            random.shuffle(indexed_partitions)
            return indexed_partitions

        known, unknown = [], []
        for idx, (start, end) in indexed_partitions:
            key = (str(start), str(end))
            if key in durations:
                known.append((idx, (start, end), durations[key]))
            else:
                unknown.append((idx, (start, end)))

        known.sort(key=lambda x: x[2], reverse=True)
        random.shuffle(unknown)

        if known:
            logger.info(
                f"Task order: {len(known)} sorted by prior duration (longest first), "
                f"{len(unknown)} unknown (shuffled)"
            )
        else:
            logger.info("No prior duration data found, using random shuffle")

        return [(idx, p) for idx, p, _ in known] + [(idx, p) for idx, p in unknown]

    @property
    def _completed_path(self) -> str:
        """Path to the completed-tasks checkpoint file."""
        return self.profile_csv_path.replace(".csv", ".completed.json")

    def _config_fingerprint(self) -> str:
        """Compute a short hash of the temporal config parameters that define partitions.

        If any of these parameters change (start, end, partition_duration,
        time_window, overlap_window), the checkpoint is automatically invalidated.
        """
        return config_fingerprint(self.cfg)

    def _load_completed(self) -> Set[int]:
        """Load set of already-completed task indices from checkpoint file.

        The checkpoint file stores a fingerprint of the temporal config alongside
        the completed indices. If the fingerprint doesn't match the current config
        (i.e. start/end/partition_duration changed), the checkpoint is invalidated
        and an empty set is returned so all tasks are re-processed.

        Populates ``self._completed_cache`` and ``self._completed_fingerprint_written``
        so that subsequent ``_mark_completed`` calls can append to disk without
        re-reading/re-writing the whole file each time.
        """
        current_fp = self._config_fingerprint()
        done, status = read_completed_checkpoint(self._completed_path, current_fp)

        # Input files: recorded by a fresh run, checked by a resume. Once per
        # run: parsl_hte calls this method several times, and after a reset
        # the checkpoint already reads "ok".
        first_call = not getattr(self, "_inputs_handled", False)
        self._inputs_handled = True

        if status == "ok":
            self._completed_cache = done
            self._completed_fingerprint_written = True
            if first_call:
                check_inputs_on_resume(self._completed_path, self.cfg)
            return set(done)

        if first_call:
            record_inputs(self._completed_path, self.cfg)
        self._completed_cache = set()
        self._completed_fingerprint_written = False
        if status == "stale":
            logger.info(
                "Configuration changed since the last run, "
                "checkpoint invalidated — all tasks will be reprocessed."
            )
        elif status == "invalid":
            logger.info(
                "Unreadable checkpoint, ignored — all tasks will be reprocessed."
            )
        if status in ("stale", "invalid"):
            # Reset the file: appending to it would leave the old header first
            # and keep the checkpoint unreadable on every subsequent run.
            self._reset_completed(current_fp)
            self._completed_fingerprint_written = True
        return set()

    def _reset_completed(self, fingerprint: str) -> None:
        """Atomically replace the checkpoint file with an empty one (header only).

        Writes to a temp file and renames it into place so a crash mid-write
        cannot leave a truncated checkpoint.
        """
        directory = os.path.dirname(self._completed_path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".completed_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"fingerprint": fingerprint}) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._completed_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def _mark_completed(self, job_index: int) -> None:
        """Durably record a completed task index, appending to the checkpoint file.

        Uses an in-memory cache to avoid re-reading the whole file on every call
        (unlike the old read-modify-write scheme), while still persisting each
        completion to disk immediately (one JSON object per line) so no progress
        is lost if the process crashes before the run finishes.
        """
        if self._completed_cache is None:
            self._load_completed()

        if job_index in self._completed_cache:
            return

        os.makedirs(os.path.dirname(self._completed_path) or ".", exist_ok=True)
        with open(self._completed_path, "a") as f:
            if not self._completed_fingerprint_written:
                f.write(json.dumps({"fingerprint": self._config_fingerprint()}) + "\n")
                self._completed_fingerprint_written = True
            f.write(json.dumps({"done": job_index}) + "\n")
            f.flush()
            os.fsync(f.fileno())

        self._completed_cache.add(job_index)

    def _init_csv(self) -> None:
        """Initialize the CSV file for progress tracking."""
        os.makedirs(os.path.dirname(self.profile_csv_path), exist_ok=True)
        with open(self.profile_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()

    def _process_results_windowed(
        self,
        indexed_partitions: List[Tuple],
        partition_map: Dict[int, Tuple],
        max_inflight: int,
        done_offset: int = 0,
    ) -> List[Any]:
        """Submit and collect tasks with a sliding window.

        Keeps at most *max_inflight* futures alive at any time so that the OS
        file-descriptor limit is never exhausted even with 10k+ total tasks.
        done_offset: tasks completed by an earlier run (resume), so that the
        progress reads [191/200] and not [1/10], as parsl_hte already did
        (audit 2026-12-12, #19).
        """
        from collections import deque

        total_tasks = len(indexed_partitions)
        submit_iter = iter(indexed_partitions)
        submitted = 0
        pending: deque = deque()
        completed_count = 0
        results = []
        log_every = max(1, total_tasks // 10)
        processing_start = datetime.now()

        def _fill():
            nonlocal submitted
            while len(pending) < max_inflight and submitted < total_tasks:
                idx, _ = next(submit_iter)
                pending.append(self.submit_task(idx))
                submitted += 1
                if submitted % log_every == 0 or submitted == total_tasks:
                    logger.info(
                        f"Submitted {submitted}/{total_tasks} tasks "
                        f"({submitted / total_tasks * 100:.0f}%)"
                    )

        _fill()

        # submitted_box wraps the counter in a list so _stream_results can
        # mutate it (integers are immutable in Python).
        submitted_box = [submitted]
        for job_index, result, duration, peak_memory_mb in self._stream_results(
            pending, submit_iter, submitted_box, total_tasks, log_every
        ):
            completed_count += 1
            self._record_task_result(
                job_index, result, duration, peak_memory_mb, results,
                partition_map=partition_map,
                run_completed=completed_count,
                run_total=total_tasks,
                processing_start=processing_start,
                done_offset=done_offset,
            )

        return results

    def _record_task_result(
        self,
        job_index: int,
        result: Any,
        duration: float,
        peak_memory_mb: Any,
        results: List[Any],
        *,
        partition_map: Dict[int, Tuple],
        run_completed: int,
        run_total: int,
        processing_start: datetime,
        done_offset: int = 0,
    ) -> None:
        """Book-keep one finished task: profile CSV row, progress/ETA log,
        checkpoint, and append to *results*.

        run_completed/run_total count this run's tasks (they drive the ETA);
        done_offset is the number of tasks already completed by a previous run
        (resume), added to the reported progress.
        """
        done = done_offset + run_completed
        total = done_offset + run_total
        progress_pct = (done / total) * 100 if total else 100.0
        partition_start, partition_end = partition_map.get(job_index, (None, None))
        completion_time = datetime.now()
        task_start_time = datetime.fromtimestamp(completion_time.timestamp() - duration)

        with open(self.profile_csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writerow({
                "task_index": job_index,
                "start_time": task_start_time.isoformat(),
                "completion_time": completion_time.isoformat(),
                "duration_sec": f"{duration:.2f}",
                "peak_memory_mb": f"{peak_memory_mb:.1f}" if peak_memory_mb else "N/A",
                "completed_count": done,
                "total_tasks": total,
                "progress_pct": f"{progress_pct:.1f}",
                "time_partition_start": str(partition_start) if partition_start else "N/A",
                "time_partition_end": str(partition_end) if partition_end else "N/A",
            })

        elapsed = (datetime.now() - processing_start).total_seconds()
        elapsed_str = f"{elapsed/3600:.1f}h" if elapsed > 3600 else f"{elapsed/60:.0f}min"
        rate = run_completed / elapsed if elapsed > 0 else 0
        remaining = run_total - run_completed
        eta_sec = remaining / rate if rate > 0 else 0
        eta_str = f"{eta_sec/3600:.1f}h" if eta_sec > 3600 else f"{eta_sec/60:.0f}min"
        msg = (
            f"[{done}/{total}] ({progress_pct:.1f}%) "
            f"task {job_index} done in {duration:.0f}s "
            f"— elapsed {elapsed_str} — ETA {eta_str}"
        )
        logger.info(msg)
        print(msg, flush=True)
        # result is None when the task crashed (worker lost, exception):
        # it must be re-run on resume and its temp DB must not be merged.
        if job_index >= 0 and result is not None:
            self._mark_completed(job_index)
        results.append(result)

    def _inject_future(self, pending, new_future: Any) -> None:
        """Add a refill future to the live wait set so it is actually collected.

        _stream_results() below calls wait_for_results(list(pending)) ONCE on
        a snapshot; appending to `pending` after that point would never be
        seen again by that call. Executors whose wait_for_results() consumes
        a live, mutable wait set (e.g. Dask's as_completed, Ray's wait list)
        must override this to inject into that same live set — see
        DaskExecutor / RayExecutor / ParslThreadExecutor. Executors that
        override run() with their own sliding-window collection
        (ParslHTEExecutor, ParslSlurmExecutor) never reach this method. The base implementation raises loudly
        instead of silently dropping refill futures.
        """
        raise NotImplementedError(
            f"{type(self).__name__} uses the generic ExecutorBase._stream_results() "
            "sliding window but does not implement _inject_future(): refill "
            "futures submitted after the initial batch would never be "
            "collected. Implement _inject_future() (see DaskExecutor/"
            "RayExecutor) or override run() with an executor-specific "
            "collection loop (see ParslHTEExecutor)."
        )

    def _stream_results(self, pending, submit_iter, submitted_box, total_tasks, log_every):
        """Yield results as futures complete, refilling the window one-for-one.

        Uses _inject_future() so all in-flight futures are processed in a
        single streaming pass with no artificial serialisation.

        submitted_box is a one-element list so the counter is passed by reference.
        """
        for job_index, result, duration, peak_memory_mb in self.wait_for_results(list(pending)):
            pending.clear()
            yield job_index, result, duration, peak_memory_mb
            # Submit one replacement and inject it into the live wait set
            if submitted_box[0] < total_tasks:
                try:
                    idx, _ = next(submit_iter)
                    new_future = self.submit_task(idx)
                    submitted_box[0] += 1
                    if submitted_box[0] % log_every == 0 or submitted_box[0] == total_tasks:
                        logger.info(
                            f"Submitted {submitted_box[0]}/{total_tasks} tasks "
                            f"({submitted_box[0] / total_tasks * 100:.0f}%)"
                        )
                    self._inject_future(pending, new_future)
                except StopIteration:
                    pass

    def _write_execution_summary(self, results: List[Any]) -> None:
        """Write the execution summary CSV file.

        Args:
            results: List of results from all completed tasks.
        """
        end_time = datetime.now()
        if self.run_start_time is None:
            self.run_start_time = end_time
        total_duration = (end_time - self.run_start_time).total_seconds()

        os.makedirs(os.path.dirname(self.summary_csv_path), exist_ok=True)
        with open(self.summary_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "value"])
            writer.writerow(["executor", self.name])
            writer.writerow(["start_time", self.run_start_time.isoformat()])
            writer.writerow(["end_time", end_time.isoformat()])
            writer.writerow(["total_duration_sec", f"{total_duration:.2f}"])
            for key, value in _summary_worker_settings(self.cfg.parallel):
                writer.writerow([key, value])
            writer.writerow(["total_tasks", len(results)])

        logger.info(f"Execution summary written to {self.summary_csv_path}")
