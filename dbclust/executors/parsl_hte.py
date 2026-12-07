"""Parsl HighThroughputExecutor implementation for DBClust.

This executor uses Parsl with HighThroughputExecutor for true multi-process
parallel execution on a single machine. It avoids GIL limitations and provides
better CPU utilization for CPU-bound tasks.
"""

import atexit
import logging
import os
from datetime import datetime
from typing import Any, Generator, List, Dict, Optional

import parsl
from parsl.app.app import python_app
from parsl.config import Config
from parsl.executors import HighThroughputExecutor
from parsl.providers import LocalProvider

from dbclust.executors.base import ExecutorBase

logger = logging.getLogger("dbclust")


@python_app
def _run_dbclust_task(
    cfg_file: str, log_level: int, job_index: int, proj_dir: Optional[str] = None
) -> Dict:
    """Parsl python_app wrapper for dbclust task execution.

    Accepts the YAML config path instead of a DBClustConfig object to avoid
    serializing large objects (StationXML inventories, DataFrames) over ZMQ
    for every task. DBClustConfig is reconstructed once per worker process
    (see dbclust.config.load_config_cached).

    Args:
        cfg_file: Path to the YAML config file.
        log_level: Logging level integer.
        job_index: Index of the time partition to process.
        proj_dir: Node-local pyproj data directory (None = keep pyproj's),
            resolved by runner.py from parallel.local_proj_data.

    Returns:
        Dictionary with task_index, duration_sec, peak_memory_mb, and result.
    """
    import logging
    import os
    import platform
    import socket
    import time

    from dbclust.config import load_config_cached
    from dbclust.core import dbclust
    from dbclust.proj_local import ensure_local_proj_data
    from dbclust.proj_local import log_local_proj_report

    # Before the config is built: it already creates pyproj objects.
    ensure_local_proj_data(proj_dir)
    cfg = load_config_cached(cfg_file)
    cfg.log_level = log_level

    log_dir = cfg.file.worker_log_dir if cfg.file.worker_log_dir else "runinfo"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"dbclust_task_{job_index}.log")

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    file_handler.setLevel(log_level)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.addHandler(file_handler)

    logging.getLogger("dbclust").info(
        f"Running on host={socket.gethostname()} "
        f"arch={platform.machine()} "
        f"processor={platform.processor()}"
    )

    start_time = time.time()
    try:
        log_local_proj_report(logging.getLogger("dbclust"))
        result = dbclust(cfg=cfg, job_index=job_index)
    finally:
        file_handler.close()
        root_logger.removeHandler(file_handler)

    return {
        "task_index": job_index,
        "duration_sec": time.time() - start_time,
        "peak_memory_mb": 0,
        "result": result,
    }


class ParslHTEExecutor(ExecutorBase):
    """Parsl executor using HighThroughputExecutor with LocalProvider.

    This executor provides true multi-process parallelism, avoiding Python's
    GIL limitations. It is suitable for CPU-bound tasks and provides better
    utilization of multi-core systems.

    Attributes:
        cfg: DBClust configuration object.
    """

    @property
    def name(self) -> str:
        return "Parsl HighThroughputExecutor"

    @property
    def _submit_all_upfront(self) -> bool:
        """Whether to submit all tasks before collecting results.

        False for local HTE (use sliding window to avoid ZMQ congestion).
        Slurm subclass overrides this to True so the scheduler sees the full workload.
        """
        return False

    def _target_blocks(self, n_tasks) -> int:
        """Blocks the autoscale thread keeps alive (Slurm overrides this)."""
        return self.cfg.parallel.slurm.max_blocks

    def _autoscale_thread(self, executor, stop_event, lock, futures=None) -> None:
        """Background thread: replace dead blocks, release idle ones.

        Runs every 5 minutes, counts active SLURM blocks via squeue, and calls
        scale_out_facade() to fill the deficit up to the blocks still needed
        by the unfinished futures (never above max_blocks). When more blocks
        run than needed (end of run), releases the surplus through
        _release_idle_blocks(). Only used for SLURM executor
        (_submit_all_upfront=True).
        """
        while not stop_event.wait(timeout=300):
            try:
                import subprocess
                result = subprocess.run(
                    ['squeue', '-u', os.environ.get('USER', ''), '-h',
                     '-t', 'RUNNING,PENDING', '-o', '%j'],
                    capture_output=True, text=True, timeout=30
                )
                n_active = sum(
                    1 for line in result.stdout.strip().split('\n')
                    if 'parsl.dbclust_slurm' in line
                )
                n_pending = (
                    sum(1 for f in futures if not f.done()) if futures else None
                )
                if n_pending == 0:
                    continue
                target = self._target_blocks(n_pending)
                deficit = target - n_active
                if deficit > 0:
                    logger.info(
                        f"Autoscale: {n_active}/{target} blocks active, "
                        f"submitting {deficit} replacement block(s)"
                    )
                    with lock:
                        executor.scale_out_facade(deficit)
                elif deficit < 0:
                    self._release_idle_blocks(executor, lock, n_active, target)
            except Exception as e:
                logger.warning(f"Autoscale check failed: {e}")

    def _release_idle_blocks(self, executor, lock, n_active: int, target: int) -> None:
        """Cancel up to n_active - target blocks that have no task.

        Parsl's own scale-in strategy stays disabled (strategy="none": it
        raised ZMQError mid-run). Here HTEX.scale_in(max_idletime=...) picks
        only blocks whose managers hold no task and have been idle longer
        than slurm.scale_in_idle_s, puts them on hold so the interchange
        sends them nothing more, then cancels their Slurm job. A block
        running a task is never chosen. target never exceeds the blocks
        still holding tasks (each holds at most max_workers_per_node of
        them), so a released block is not resubmitted on the next check.
        """
        slurm = self.cfg.parallel.slurm
        idle_s = getattr(slurm, "scale_in_idle_s", None)
        if idle_s is None:
            return
        surplus = n_active - max(target, getattr(slurm, "min_blocks", 0) or 0)
        if surplus <= 0:
            return
        with lock:
            # A task still waiting for a worker means every block is needed,
            # including those not started yet (Slurm PENDING, no task).
            running = sum(
                m["tasks"] for m in executor.connected_managers() if m["active"]
            )
            outstanding = executor.outstanding
            if callable(outstanding):  # a method in Parsl 2025.12
                outstanding = outstanding()
            if outstanding > running:
                return
            released = executor.scale_in_facade(surplus, max_idletime=idle_s)
        if released:
            logger.info(
                f"Autoscale: {n_active} blocks active, {target} needed, "
                f"released {len(released)} idle block(s): {', '.join(map(str, released))}"
            )

    def _warn_if_stale_rundir(self, run_dir: str) -> None:
        """Warn if run_dir contains state from a previous run (causes MISSING task replays)."""
        import glob
        stale = glob.glob(os.path.join(run_dir, "*/parsl.log"))
        if stale:
            logger.warning(
                f"Stale Parsl run directory detected: {run_dir} contains {len(stale)} previous run(s). "
                f"Tasks completed in prior runs may be replayed as MISSING. "
                f"To avoid this, delete the run directory before starting a new run: "
                f"rm -rf {run_dir}/[0-9]*"
            )

    def _get_provider(self):
        """Get the provider for HTE. Override in subclasses for different providers."""
        n_blocks = getattr(self, "_n_blocks", 1)
        return LocalProvider(
            init_blocks=n_blocks,
            min_blocks=n_blocks,
            max_blocks=n_blocks,
        )

    def initialize(self) -> None:
        """Initialize Parsl with HighThroughputExecutor."""
        import atexit
        import signal
        import psutil

        # Kill any orphaned process_worker_pool processes from a previous crashed run.
        # These hold ZMQ ports open and cause SIGSEGV (exit code -11) on the next launch.
        # Only those started with this run's parallel.parsl.run_dir (their --logdir) are
        # targeted, so a concurrent dbclust run using another parallel.parsl.run_dir on
        # the same machine is left alone.
        own_run_dir = os.path.abspath(self.cfg.parallel.parsl.run_dir or "runinfo")
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmdline = " ".join(proc.info["cmdline"] or [])
                if "process_worker_pool" in cmdline and own_run_dir in cmdline:
                    logger.warning(f"Killing orphaned Parsl worker (pid {proc.pid})")
                    proc.send_signal(signal.SIGTERM)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        # Clean up any leftover Parsl state from a previous crashed run.
        # Without this, stale ZMQ sockets/ports can cause SIGSEGV (exit code -11)
        # when launching a new block.
        try:
            parsl.dfk().cleanup()
            parsl.clear()
            logger.debug("Cleaned up existing Parsl DFK before re-initializing")
        except Exception:
            pass  # No active DFK, nothing to clean

        # Suppress Parsl KeyError spam on stale job IDs from previous runs.
        # parsl.utils logs these at ERROR level but explicitly says "proceeding anyway" — harmless.
        logging.getLogger("parsl.utils").setLevel(logging.CRITICAL)
        logging.getLogger("parsl.providers.slurm.slurm").setLevel(logging.CRITICAL)

        # Reduce Parsl logging noise - must be done BEFORE creating executor
        if hasattr(parsl, "set_stream_logger"):
            parsl.set_stream_logger(level=logging.WARNING)

        configured_workers = self.cfg.parallel.local.n_workers
        if isinstance(configured_workers, int) and configured_workers > 0:
            max_workers = configured_workers
            worker_source = "config"
        else:
            max_workers = os.cpu_count() or 1
            worker_source = "auto-detected"

        # Limit workers to number of tasks to avoid idle workers
        n_tasks = len(self.cfg.time.time_partitions)
        if max_workers > n_tasks:
            logger.info(
                f"Reducing workers from {max_workers} to {n_tasks} (number of tasks)"
            )
            max_workers = n_tasks

        # Each dbclust worker spends ~80% of its time waiting for NLLoc subprocess.
        # Oversubscribe so that idle-waiting workers don't leave CPUs unused.
        # This is equivalent to Ray's num_cpus=1/oversubscription_factor per task.
        cpu_count = os.cpu_count() or 1
        oversubscription_factor = self.cfg.parallel.local.oversubscription_factor
        oversubscribed_workers = min(max_workers * oversubscription_factor, n_tasks)
        logger.info(
            f"Oversubscribing: {max_workers} logical → {oversubscribed_workers} workers "
            f"(factor {oversubscription_factor}x, {cpu_count} physical CPUs)"
        )
        max_workers = oversubscribed_workers

        # Single block for local HTE: multiple blocks add ZMQ overhead (one interchange
        # + one process_worker_pool per block) with no benefit on a single machine.
        n_blocks = 1
        self._n_blocks = n_blocks
        logger.info(
            f"Using {n_blocks} block × {max_workers} workers/block"
        )

        # Silence all parsl loggers including HTE subloggers
        for logger_name in [
            "parsl",
            "parsl.dataflow.dflow",
            "parsl.dataflow.memoization",
            "parsl.process_loggers",
            "parsl.jobs.strategy",
            "parsl.usage_tracking.usage",
            "parsl.executors.high_throughput.executor",
            "parsl.executors.high_throughput.interchange",
            "parsl.executors.high_throughput.manager",
            "parsl.executors.high_throughput.process_worker_pool",
            "parsl.executors.high_throughput.zmq_pipes",
            "parsl.executors.status_handling",
            "parsl.serialize.facade",
            "parsl.providers",
            "parsl.channels",
            "parsl.utils",
        ]:
            logging.getLogger(logger_name).setLevel(logging.WARNING)

        # Configure HighThroughputExecutor for true multi-process parallelism.
        # run_dir/worker_logdir_root hold Parsl's own state + ZMQ IPC Unix-domain
        # sockets (~107-byte path length limit) — use parallel.parsl.run_dir, NOT the
        # (possibly long, per-run) application log dir in worker_log_dir.
        # Absolute, so that orphaned workers can be matched on it (see above).
        run_dir = own_run_dir
        executor = HighThroughputExecutor(
            label="dbclust_hte",
            max_workers_per_node=max_workers,
            cores_per_worker=1,
            provider=self._get_provider(),
            worker_debug=False,
            worker_logdir_root=run_dir,
            poll_period=100,  # ms, reduce polling overhead
            heartbeat_threshold=600,  # s, allow 10 min without heartbeat (default 120s)
            heartbeat_period=30,      # s, heartbeat frequency
        )

        self._warn_if_stale_rundir(run_dir)

        config = Config(
            executors=[executor],
            run_dir=run_dir,
            retries=0,  # no silent retries — propagate exceptions immediately for visibility
            strategy="none",  # disable auto scale-in which causes ZMQError mid-run
        )

        dfk = parsl.load(config)
        # We handle cleanup ourselves in cleanup(): drop Parsl's own atexit hook
        # to prevent the "DFK still running" warning on exit. (Replacing
        # atexit.register, as done before, disabled it for the whole process.)
        try:
            atexit.unregister(dfk.atexit_cleanup)
        except Exception:
            pass
        logger.info(
            "Parsl HighThroughputExecutor initialized with "
            f"{max_workers} workers ({worker_source})"
        )

    def submit_task(self, job_index: int) -> Any:
        """Submit a DBClust task to Parsl HTE.

        Args:
            job_index: Index of the time partition to process.

        Returns:
            Parsl AppFuture representing the pending task.
        """
        start, end = self.cfg.time.time_partitions[job_index]
        logger.debug(f"Submitting task {job_index} [{start} -- {end}]")
        # Workers reconstruct DBClustConfig from a file path (not the in-memory
        # object) to avoid serializing large objects over ZMQ — must be the
        # resolved config (CLI overrides like --pick-start/--pick-end already
        # baked in), not self.cfg.filename, or workers would recompute their
        # own time_partitions from the unmodified pick.start/end and end up
        # processing a different time range than what was actually dispatched.
        return _run_dbclust_task(
            self.cfg.resolved_config_path,
            self.cfg.log_level,
            job_index,
            getattr(self.cfg, "local_proj_dir", None),
        )

    def wait_for_results(self, futures: List[Any]) -> Generator:
        """Wait for Parsl futures and yield results as they complete.

        Args:
            futures: List of Parsl AppFuture objects.

        Yields:
            Tuples of (job_index, result, duration, peak_memory_mb).
        """
        from concurrent.futures import wait, FIRST_COMPLETED
        from parsl.executors.high_throughput.errors import ManagerLost, WorkerLost

        future_to_index = getattr(self, "_future_to_index", {})
        pending = set(futures)
        total = len(pending)

        logger.info(f"Waiting for {total} task(s) to complete...")

        try:
            while pending:
                # Wait with 30s timeout to avoid infinite hangs
                done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)

                if not done:
                    logger.warning(f"Timeout waiting for tasks, {len(pending)} still pending")
                    continue

                for completed_future in done:
                    job_index = future_to_index.get(completed_future, -1)
                    try:
                        r = completed_future.result()
                        logger.info(f"Task {job_index} completed successfully")
                        yield (
                            r["task_index"],
                            r["result"],
                            r["duration_sec"],
                            r["peak_memory_mb"],
                        )
                    except (ManagerLost, WorkerLost) as e:
                        logger.error(f"Parsl worker/manager lost, task {job_index} will be skipped: {e}")
                        yield (job_index, None, 0, 0)
                    except Exception as e:
                        import traceback
                        logger.error(f"Task {job_index} failed with error: {e}\n{traceback.format_exc()}")
                        yield (job_index, None, 0, 0)

            logger.info("All tasks completed, exiting wait loop")
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt in wait_for_results, exiting")
            return

    def _sliding_window_results(self, indexed_partitions, n_inflight):
        """Submit tasks with a sliding window and yield results as they complete.

        Keeps at most n_inflight futures alive at any time, submitting one new
        task for each completed one. Used for local HTE only.
        """
        from concurrent.futures import wait, FIRST_COMPLETED
        from parsl.executors.high_throughput.errors import ManagerLost, WorkerLost

        submit_iter = iter(indexed_partitions)
        pending = set()

        def _fill():
            while len(pending) < n_inflight:
                try:
                    idx, _ = next(submit_iter)
                    f = self.submit_task(idx)
                    self._future_to_index[f] = idx
                    pending.add(f)
                except StopIteration:
                    break

        _fill()
        logger.info(f"Initial batch of {len(pending)} tasks submitted.")

        while pending:
            done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not done:
                logger.warning(f"Timeout waiting for tasks, {len(pending)} still pending")
                continue
            for future in done:
                pending.discard(future)
                job_index = self._future_to_index.get(future, -1)
                try:
                    r = future.result()
                    yield (r["task_index"], r["result"], r["duration_sec"], r["peak_memory_mb"])
                except (ManagerLost, WorkerLost) as e:
                    logger.error(f"Parsl worker/manager lost, task {job_index} skipped: {e}")
                    yield (job_index, None, 0, 0)
                except Exception as e:
                    import traceback
                    logger.error(f"Task {job_index} failed: {e}\n{traceback.format_exc()}")
                    yield (job_index, None, 0, 0)
                _fill()

    def run(self) -> List[Any]:
        """Override run() to handle task submission and result collection.

        For Slurm (submit_all_upfront=True): submits all tasks at once so the
        scheduler sees the full workload. For local HTE: uses a sliding window
        to avoid flooding the ZMQ queue with thousands of pending tasks.
        """
        import signal

        self.run_start_time = datetime.now()
        logger.info(f"Starting parallel execution with {self.name}")
        logger.info(f"Number of workers: {self.cfg.parallel.local.n_workers}")
        logger.info(f"Number of time partitions: {len(self.cfg.time.time_partitions)}")

        # Compute remaining tasks before initialize() so subclasses (e.g. ParslSlurmExecutor)
        # can cap the number of Slurm blocks to the actual workload.
        _all_partitions = list(enumerate(self.cfg.time.time_partitions or []))
        _done_preview = self._load_completed()
        self._n_remaining_tasks = len(_all_partitions) - len(_done_preview)
        logger.info(f"Remaining tasks before initialize(): {self._n_remaining_tasks}")

        self.initialize()
        if self.on_initialized:
            self.on_initialized()

        # Register atexit handler to ensure cleanup on abnormal exit
        atexit.register(self.cleanup)

        # Install signal handlers so Ctrl-C / SIGTERM triggers a clean Parsl shutdown.
        # IMPORTANT: the handler must NOT call cleanup() directly — it is invoked from a
        # thread (inside threading.Condition.wait) and Parsl's ZMQ calls are not
        # re-entrant / thread-safe.  We only set a flag here and raise KeyboardInterrupt
        # to unblock as_completed(); the actual cleanup happens in the finally block
        # below, which runs in the main thread.
        _interrupted = [False]
        _orig_sigint = signal.getsignal(signal.SIGINT)
        _orig_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_signal(signum, frame):
            if not _interrupted[0]:
                _interrupted[0] = True
                print(
                    f"\n[dbclust] Signal {signum} received — shutting down workers...",
                    flush=True,
                )
            # Raise KeyboardInterrupt to unblock as_completed() in the main thread.
            raise KeyboardInterrupt()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        results: List[Any] = []
        _stop_autoscale = None
        _autoscale_t = None
        logger.info("=== run() started ===")
        try:
            indexed_partitions = list(enumerate(self.cfg.time.time_partitions or []))
            partition_map = {idx: (s, e) for idx, (s, e) in indexed_partitions}

            done = self._load_completed()
            already_done = len(done)
            if done:
                indexed_partitions = [(idx, p) for idx, p in indexed_partitions if idx not in done]
                logger.info(
                    f"Resuming: {already_done} tasks already done, {len(indexed_partitions)} remaining"
                )

            indexed_partitions = self._sort_longest_first(indexed_partitions)

            if not done:
                self._init_csv()

            total_tasks = len(indexed_partitions)

            if total_tasks == 0:
                logger.info("No tasks to run - all partitions already completed")
            else:
                self._future_to_index = {}
                if self._submit_all_upfront:
                    # Slurm: submit everything at once so the scheduler sees the full workload.
                    import threading
                    _autoscale_lock = threading.Lock()
                    _stop_autoscale = threading.Event()
                    import parsl as _parsl
                    _slurm_executor = _parsl.dfk().executors.get("dbclust_slurm")
                    # Filled below; the thread reads it to size its target.
                    futures = []
                    _autoscale_t = threading.Thread(
                        target=self._autoscale_thread,
                        args=(_slurm_executor, _stop_autoscale, _autoscale_lock, futures),
                        daemon=True,
                        name="dbclust-autoscale",
                    )
                    _autoscale_t.start()

                    logger.info(f"Submitting all {total_tasks} tasks to Parsl...")
                    for idx, _ in indexed_partitions:
                        f = self.submit_task(idx)
                        futures.append(f)
                        self._future_to_index[f] = idx
                    logger.info(f"All {total_tasks} tasks submitted.")
                    result_iter = self.wait_for_results(futures)
                else:
                    # Local HTE: sliding window — keep at most one future in flight
                    # per worker process (n_workers x oversubscription_factor, as
                    # sized in initialize() and as the other executors do) to avoid
                    # flooding the ZMQ queue with thousands of pending tasks.
                    n_inflight = (self.cfg.parallel.local.n_workers or 1) * (
                        self.cfg.parallel.local.oversubscription_factor or 1
                    )
                    logger.info(
                        f"Submitting tasks with sliding window (max_inflight={n_inflight})..."
                    )
                    result_iter = self._sliding_window_results(
                        indexed_partitions, n_inflight
                    )

                # Collect results as they complete.
                completed_count = 0
                processing_start = datetime.now()

                for job_index, result, duration, peak_memory_mb in result_iter:
                    completed_count += 1
                    self._record_task_result(
                        job_index, result, duration, peak_memory_mb, results,
                        partition_map=partition_map,
                        run_completed=completed_count,
                        run_total=total_tasks,
                        processing_start=processing_start,
                        done_offset=already_done,
                    )

                logger.info(f"Results loop completed - processed {completed_count} tasks")

                if self._submit_all_upfront:
                    n_done = len(self._load_completed())
                    n_total = len(self.cfg.time.time_partitions)
                    if n_done < n_total:
                        logger.warning(
                            f"{n_total - n_done} tasks incomplete after all blocks finished. "
                            f"Re-run dbclust to resume (checkpoint will skip completed tasks)."
                        )

        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt caught in run()")
            pass
        finally:
            # Stop autoscale thread if running (SLURM only)
            if _stop_autoscale is not None:
                try:
                    _stop_autoscale.set()
                    # a scale-in in progress (hold + scancel) must end before
                    # cleanup closes the interchange
                    _autoscale_t.join(timeout=60)
                except Exception:
                    pass
            # Unregister atexit handler to avoid double cleanup
            try:
                atexit.unregister(self.cleanup)
            except Exception:
                pass
            # Restore original signal handlers unconditionally.
            signal.signal(signal.SIGINT, _orig_sigint)
            signal.signal(signal.SIGTERM, _orig_sigterm)
            if _interrupted[0]:
                logger.warning("Interrupted — shutting down Parsl workers, please wait...")
            logger.info("Entering finally block - about to call cleanup()")
            self.cleanup()
            logger.info("Returned from cleanup()")
            if not _interrupted[0]:
                self._write_execution_summary(results)
                logger.info(f"Parallel execution completed with {self.name}")

        return results

    def cleanup(self) -> None:
        """Cleanup Parsl resources."""
        import psutil
        import signal

        logger.info("cleanup() started - shutting down Parsl resources")

        # Check if DFK is already cleaned
        try:
            dfk = parsl.dfk()
            if dfk is None:
                logger.info("DFK is None, already cleaned - skipping cleanup")
                return
        except Exception:
            logger.info("DFK not available, skipping cleanup")
            return

        # On interrupt, aggressively kill Parsl child processes first
        # to prevent ZMQ/interchange from printing stack traces
        try:
            # Only this run's own Parsl processes (descendants of this process):
            # another dbclust run on the same machine must not be killed.
            killed = 0
            for proc in psutil.Process(os.getpid()).children(recursive=True):
                try:
                    cmdline = " ".join(proc.cmdline() or [])
                    if (
                        "interchange" in cmdline
                        or "process_worker_pool" in cmdline
                        or "parsl" in cmdline.lower()
                    ):
                        proc.send_signal(signal.SIGTERM)
                        killed += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            logger.info(f"Sent SIGTERM to {killed} Parsl worker process(es)")
        except Exception as e:
            logger.warning(f"Error killing Parsl processes: {e}")

        try:
            # Zero out executor blocks before closing the poller: this prevents
            # scale_in_facade from calling connected_managers() on an already-closed
            # ZMQ socket, which would trigger a ZMQError logged as ERROR by Parsl.
            for executor in dfk.executors.values():
                try:
                    if hasattr(executor, 'blocks') and executor.blocks:
                        executor.blocks.clear()
                except Exception:
                    pass

            # Stop the job status poller first to prevent "Scaling in executor" hang.
            if hasattr(dfk, '_job_status_poller') and dfk._job_status_poller:
                logger.info("Stopping Parsl job status poller...")
                try:
                    dfk._job_status_poller.close()
                except Exception as e:
                    logger.debug(f"Error stopping poller (expected if ZMQ socket already closed): {e}")
            # Explicitly shutdown executors
            for executor in dfk.executors.values():
                logger.info(f"Shutting down executor: {executor.label}")
                try:
                    if hasattr(executor, 'shutdown'):
                        executor.shutdown()
                except Exception as e:
                    logger.warning(f"Error shutting down executor: {e}")
            logger.info("Calling Parsl DFK cleanup...")
            # Silence Parsl's process_loggers ERROR on ZMQError during scale_in
            import logging as _logging
            _parsl_proc_logger = _logging.getLogger("parsl.process_loggers")
            _saved_level = _parsl_proc_logger.level
            _parsl_proc_logger.setLevel(_logging.CRITICAL)
            try:
                dfk.cleanup()
            except Exception as e:
                if "already been cleaned-up" in str(e):
                    logger.info("DFK already cleaned, skipping")
                else:
                    raise
            finally:
                _parsl_proc_logger.setLevel(_saved_level)
            logger.info("Calling parsl.clear()...")
            parsl.clear()
            # Explicitly mark DFK as cleaned to prevent atexit warning
            if hasattr(parsl, '_DFK') and parsl._DFK is not None:
                parsl._DFK = None
            logger.info("Parsl HighThroughputExecutor cleaned up")
        except Exception as e:
            logger.warning(f"Error during Parsl cleanup: {e}")
