"""
Parsl ThreadPoolExecutor implementation for DBClust.

This executor uses Parsl with ThreadPoolExecutor for parallel execution
on a single machine. It is suitable for I/O-bound tasks but may be limited
by Python's GIL for CPU-bound tasks.
"""

import logging
import os
import sys
import threading
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import wait
from typing import Any, Dict, Generator, List

import parsl
from parsl.app.app import python_app
from parsl.config import Config
from parsl.executors import ThreadPoolExecutor

from dbclust.config import DBClustConfig
from dbclust.executors.base import ExecutorBase

logger = logging.getLogger("dbclust")


# --- Per-task log routing -----------------------------------------------------
# Tasks are threads of one process, so the shared logging/stdout state must not
# be changed per task (a task finishing would restore it under a running one).
# The executor installs the routing once (initialize) and removes it once
# (cleanup); a task only registers its thread -> log stream.
_task_streams: Dict[int, Any] = {}  # thread ident -> open task log file


class _NotTaskThread(logging.Filter):
    """Keep task-thread records out of the pre-existing (console) handlers."""

    def filter(self, record):
        return threading.get_ident() not in _task_streams


class _ThreadRoutedStream:
    """sys.stdout/stderr proxy: a task thread writes to its own log file,
    every other thread to the original stream."""

    def __init__(self, original):
        self._original = original

    def _target(self):
        return _task_streams.get(threading.get_ident(), self._original)

    def write(self, data):
        return self._target().write(data)

    def flush(self):
        self._target().flush()

    def __getattr__(self, name):
        return getattr(self._original, name)


@python_app
def _run_dbclust_task(cfg: DBClustConfig, job_index: int) -> Dict:
    """Parsl python_app wrapper for dbclust task execution.

    Logs and print() output of the task thread go to
    <worker_log_dir>/dbclust_task_<job_index>.log, through the routing that
    ParslThreadExecutor.initialize() installs.

    Args:
        cfg: DBClustConfig object with all parameters.
        job_index: Index of the time partition to process.

    Returns:
        Dictionary with task_index, duration_sec, peak_memory_mb, and result.
    """
    import logging
    import os
    import threading
    import time

    from dbclust.core import dbclust
    from dbclust.executors import parsl_thread as routing
    from dbclust.proj_local import ensure_local_proj_data
    from dbclust.proj_local import log_local_proj_report

    # Threads of the main process: runner.py already did it, this is a no-op.
    ensure_local_proj_data(getattr(cfg, "local_proj_dir", None))

    log_dir = cfg.file.worker_log_dir if cfg.file.worker_log_dir else "runinfo"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"dbclust_task_{job_index}.log")

    ident = threading.get_ident()
    stream = open(log_file, "w", buffering=1)

    class ThisThread(logging.Filter):
        # Records of every thread routed to this task's stream: the task
        # thread itself and the helper threads it starts (e.g. parallel PyOcto
        # associate(), see dbclust2pyocto._with_task_log_routing).
        def filter(self, record):
            return routing._task_streams.get(threading.get_ident()) is stream

    file_handler = logging.StreamHandler(stream)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    # Honour the level requested on the command line (-l)
    file_handler.setLevel(getattr(cfg, "log_level", logging.INFO))
    file_handler.addFilter(ThisThread())

    root_logger = logging.getLogger()
    routing._task_streams[ident] = stream
    root_logger.addHandler(file_handler)

    start_time = time.time()
    try:
        log_local_proj_report(logging.getLogger("dbclust"))
        result = dbclust(cfg=cfg, job_index=job_index)
    finally:
        root_logger.removeHandler(file_handler)
        routing._task_streams.pop(ident, None)
        file_handler.close()
        stream.close()

    duration_sec = time.time() - start_time

    return {
        "task_index": job_index,
        "duration_sec": duration_sec,
        "peak_memory_mb": 0,
        "result": result,
    }


class ParslThreadExecutor(ExecutorBase):
    """Parsl executor using ThreadPoolExecutor.

    This executor is the default for local parallel execution. It uses
    Python threads which work well for I/O-bound tasks but may be limited
    by the GIL for CPU-intensive processing.
    
    At least it works on macOS.

    Attributes:
        cfg: DBClust configuration object.
    """

    def __init__(self, cfg: DBClustConfig):
        super().__init__(cfg)
        self._future_index: Dict[Any, int] = {}
        self._pending_futures: set = set()
        self._routing_state = None

    def _install_task_routing(self) -> None:
        """Install, once for the whole run, the shared logging/stdout state
        the task threads rely on (see _task_streams)."""
        root_logger = logging.getLogger()
        block = _NotTaskThread()
        handlers = root_logger.handlers[:]
        for handler in handlers:
            handler.addFilter(block)
        self._routing_state = (
            root_logger.level, handlers, block, sys.stdout, sys.stderr
        )
        root_logger.setLevel(logging.INFO)
        sys.stdout = _ThreadRoutedStream(sys.stdout)
        sys.stderr = _ThreadRoutedStream(sys.stderr)

    def _remove_task_routing(self) -> None:
        if self._routing_state is None:
            return
        level, handlers, block, stdout, stderr = self._routing_state
        self._routing_state = None
        root_logger = logging.getLogger()
        for handler in handlers:
            handler.removeFilter(block)
        root_logger.setLevel(level)
        sys.stdout, sys.stderr = stdout, stderr

    @property
    def name(self) -> str:
        return "Parsl ThreadPoolExecutor"

    def initialize(self) -> None:
        """Initialize Parsl with ThreadPoolExecutor."""
        # Reduce Parsl logging noise
        if hasattr(parsl, "set_stream_logger"):
            parsl.set_stream_logger(level=logging.WARNING)

        configured_workers = self.cfg.parallel.local.n_workers
        if isinstance(configured_workers, int) and configured_workers > 0:
            max_threads = configured_workers
            worker_source = "config"
        else:
            max_threads = os.cpu_count() or 1
            worker_source = "auto-detected"

        for logger_name in [
            "parsl",
            "parsl.dataflow.dflow",
            "parsl.dataflow.memoization",
            "parsl.process_loggers",
            "parsl.jobs.strategy",
            "parsl.usage_tracking.usage",
        ]:
            logging.getLogger(logger_name).setLevel(logging.WARNING)

        # Configure ThreadPoolExecutor
        executor = ThreadPoolExecutor(
            label="dbclust_executor",
            max_threads=max_threads,
        )

        # run_dir holds Parsl's own state (no IPC sockets for ThreadPoolExecutor,
        # but kept consistent with parsl_hte.py's use of parallel.parsl.run_dir).
        config = Config(
            executors=[executor],
            run_dir=self.cfg.parallel.parsl.run_dir or "runinfo",
            retries=3,
        )

        parsl.load(config)
        self._install_task_routing()
        logger.info(
            "Parsl ThreadPoolExecutor initialized with "
            f"{max_threads} threads ({worker_source})"
        )

    def submit_task(self, job_index: int) -> Any:
        """Submit a DBClust task to Parsl.

        Args:
            job_index: Index of the time partition to process.

        Returns:
            Parsl AppFuture representing the pending task.
        """
        start, end = self.cfg.time.time_partitions[job_index]
        logger.info(f"Submitting task {job_index} [{start} -- {end}]")
        future = _run_dbclust_task(self.cfg, job_index)
        self._future_index[future] = job_index
        return future

    def _inject_future(self, pending, new_future: Any) -> None:
        """Inject a refill future into the live wait set of wait_for_results()."""
        self._pending_futures.add(new_future)

    def wait_for_results(self, futures: List[Any]) -> Generator:
        """Wait for Parsl futures and yield results as they complete.

        Args:
            futures: List of Parsl AppFuture objects.

        Futures injected by _inject_future() while iterating are collected
        too: self._pending_futures is the live wait set.

        Yields:
            Tuples of (job_index, result, duration, peak_memory_mb).
        """
        self._pending_futures = set(futures)
        while self._pending_futures:
            done, _ = wait(self._pending_futures, return_when=FIRST_COMPLETED)
            self._pending_futures -= done
            for completed_future in done:
                job_index = self._future_index.pop(completed_future, -1)
                try:
                    r = completed_future.result()
                    yield (
                        r["task_index"],
                        r["result"],
                        r["duration_sec"],
                        r["peak_memory_mb"],
                    )
                except Exception as e:
                    logger.error(f"Task {job_index} failed with error: {e}")
                    yield (job_index, None, 0, 0)

    def cleanup(self) -> None:
        """Cleanup Parsl resources."""
        try:
            parsl.dfk().cleanup()
            parsl.clear()
            logger.info("Parsl ThreadPoolExecutor cleaned up")
        except Exception as e:
            logger.warning(f"Error during Parsl cleanup: {e}")
        finally:
            self._remove_task_routing()
