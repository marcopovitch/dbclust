"""Parsl SLURM executor implementation for DBClust.

This executor uses Parsl with HighThroughputExecutor and SlurmProvider
for execution on SLURM-managed HPC clusters.
"""

import logging
import math
import subprocess
from typing import Any, Iterable, List

from parsl.addresses import address_by_hostname
from parsl.jobs.states import JobState, JobStatus
from parsl.launchers import SrunLauncher
from parsl.providers import SlurmProvider
from parsl.providers.slurm.slurm import squeue_translate_table

from dbclust.config import DBClustConfig
from dbclust.executors.parsl_hte import ParslHTEExecutor

logger = logging.getLogger("dbclust")


class SqueueSlurmProvider(SlurmProvider):
    """SlurmProvider that reads job states from squeue, never from sacct.

    Parsl uses sacct whenever Slurm accounting is enabled. sacct reads
    slurmdbd, which can lag behind a fresh submission: on the HPC
    (2026-12-07, partition full, jobs pending) its first answer was empty,
    Parsl took the three new jobs for finished ones whose workers never
    registered (MISSING), declared the executor failed and every task with
    it. squeue asks slurmctld, which knows a job as soon as sbatch returns.

    A job squeue no longer lists has ended (it keeps finished jobs for
    MinJobAge, 300 s on the HPC). When every queried job is gone, squeue
    exits 1 with "Invalid job id specified"; Parsl's own squeue fallback
    then updates nothing and the jobs stay "running" forever. Here they are
    marked completed, like any job missing from the answer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cmd = "squeue" + (f" --clusters={self.clusters}" if self.clusters else "")
        self._cmd = cmd + " --noheader --format='%i %t' --job '{0}'"
        self._translate_table = squeue_translate_table

    def _status(self):
        active = [jid for jid, job in self.resources.items() if not job["status"].terminal]
        if not active:
            return
        seen = {}
        for start in range(0, len(active), self.status_batch_size):
            batch = active[start:start + self.status_batch_size]
            retcode, stdout, stderr = self.execute_wait(self._cmd.format(",".join(batch)))
            if retcode != 0:
                if "Invalid job id" in (stderr or ""):
                    continue  # every job of the batch has left squeue
                logger.warning(f"squeue failed (exit {retcode}): {stderr.strip()}")
                return  # no update: keep the previous states
            for line in stdout.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    seen[parts[0]] = parts[1]
        for jid in active:
            job = self.resources[jid]
            state = (
                self._translate_table.get(seen[jid], JobState.UNKNOWN)
                if jid in seen
                else JobState.COMPLETED
            )
            job["status"] = JobStatus(
                state, stdout_path=job["job_stdout_path"], stderr_path=job["job_stderr_path"]
            )


# squeue states of a job that still holds or waits for nodes. CG
# (completing: already cancelled, nodes being released) is left out, so a
# block Parsl has just cancelled is not cancelled a second time.
ALIVE_STATES = {"PD", "CF", "R", "S", "RQ", "RH", "RS"}


def queued_jobs(job_ids: Iterable[str]) -> List[str]:
    """Job ids of job_ids that squeue lists as pending or running."""
    ids = [str(j) for j in job_ids]
    if not ids:
        return []
    out = subprocess.run(
        ["squeue", "--noheader", "--format=%i %t", "--job", ",".join(ids)],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:  # "Invalid job id": none is left
        return []
    alive = {
        parts[0]
        for parts in (line.split() for line in out.stdout.splitlines())
        if len(parts) >= 2 and parts[1] in ALIVE_STATES
    }
    return [j for j in ids if j in alive]


class ParslSlurmExecutor(ParslHTEExecutor):
    """Parsl executor using HighThroughputExecutor with SlurmProvider.

    This executor extends ParslHTEExecutor to provide SLURM cluster support.
    It uses SlurmProvider with SrunLauncher for job submission on HPC clusters.

    Attributes:
        cfg: DBClust configuration object with slurm settings.
    """

    @property
    def name(self) -> str:
        return "Parsl SLURM (HighThroughputExecutor)"

    @property
    def _submit_all_upfront(self) -> bool:
        return True

    def _target_blocks(self, n_tasks) -> int:
        """Blocks needed for n_tasks unfinished tasks, capped by max_blocks.

        Used at start-up and by the autoscale thread, so a dead block is
        only replaced while the remaining work still needs it.
        """
        slurm = self.cfg.parallel.slurm
        if n_tasks is None:
            return slurm.max_blocks
        workers_per_block = (slurm.nodes_per_block * slurm.max_workers_per_node) or 1
        needed_blocks = max(1, math.ceil(n_tasks / workers_per_block))
        return min(slurm.max_blocks, needed_blocks)

    def _get_provider(self):
        """Get the SLURM provider for HTE.

        Returns:
            SlurmProvider configured from cfg.parallel.slurm settings.
        """
        slurm = self.cfg.parallel.slurm

        self._provider = SqueueSlurmProvider(
            partition=slurm.partition,
            account=slurm.account,
            nodes_per_block=slurm.nodes_per_block,
            cores_per_node=slurm.cores_per_node,
            init_blocks=1,              # start with 1 to avoid SLURM array jobs (KeyError on _X suffix)
            min_blocks=slurm.min_blocks,
            max_blocks=slurm.max_blocks,
            walltime=slurm.walltime,
            worker_init=slurm.worker_init,
            # Parsl expects a str ('' by default) and rejects None
            scheduler_options=slurm.scheduler_options or "",
            launcher=SrunLauncher(),
            cmd_timeout=120,
        )
        return self._provider

    def initialize(self) -> None:
        """Initialize Parsl with HighThroughputExecutor and SlurmProvider."""
        import parsl
        from parsl.config import Config
        from parsl.executors import HighThroughputExecutor

        # Reduce Parsl logging noise
        if hasattr(parsl, "set_stream_logger"):
            parsl.set_stream_logger(level=logging.WARNING)

        for logger_name in [
            "parsl",
            "parsl.dataflow.memoization",
            "parsl.process_loggers",
            "parsl.jobs.strategy",
            "parsl.usage_tracking.usage",
        ]:
            logging.getLogger(logger_name).setLevel(logging.WARNING)
        # Keep dflow at INFO to log task retries with task_id and hostname
        logging.getLogger("parsl.dataflow.dflow").setLevel(logging.INFO)

        slurm = self.cfg.parallel.slurm

        # Configure HighThroughputExecutor with SLURM provider
        executor = HighThroughputExecutor(
            label="dbclust_slurm",
            address=address_by_hostname(),
            max_workers_per_node=slurm.max_workers_per_node,
            cores_per_worker=slurm.cores_per_worker,
            provider=self._get_provider(),
            heartbeat_threshold=600,  # 10 min — detect dead blocks quickly for autoscaling
            heartbeat_period=30,
            poll_period=100,
        )

        # run_dir holds Parsl's own state + ZMQ IPC Unix-domain sockets
        # (~107-byte path length limit) — use parallel.parsl.run_dir, same as parsl_hte.py.
        run_dir = self.cfg.parallel.parsl.run_dir or "runinfo"
        self._warn_if_stale_rundir(run_dir)

        config = Config(
            executors=[executor],
            run_dir=run_dir,
            retries=3,
            strategy="none",  # disable auto scale-in which causes ZMQError mid-run
        )

        parsl.load(config)

        # Cap blocks to the actual number of remaining tasks
        n_remaining = getattr(self, "_n_remaining_tasks", None)
        workers_per_block = (slurm.nodes_per_block * slurm.max_workers_per_node) or 1
        if slurm.cores_per_node is None:
            logger.info(
                f"cores_per_node not set: each node runs "
                f"min({slurm.max_workers_per_node}, floor(node CPUs / "
                f"{slurm.cores_per_worker})) workers (see 'Manager will spawn' "
                f"in the worker logs); block scaling uses max_workers_per_node"
            )
        else:
            expected = min(
                slurm.max_workers_per_node,
                math.floor(slurm.cores_per_node / slurm.cores_per_worker),
            )
            if expected != slurm.max_workers_per_node:
                logger.warning(
                    f"{expected} workers per node (cores_per_node "
                    f"{slurm.cores_per_node} / cores_per_worker "
                    f"{slurm.cores_per_worker}), not max_workers_per_node "
                    f"({slurm.max_workers_per_node}) — block scaling uses "
                    f"max_workers_per_node"
                )
        actual_blocks = self._target_blocks(n_remaining)
        if actual_blocks < slurm.max_blocks:
            logger.info(
                f"Capping Slurm blocks to {actual_blocks} (only {n_remaining} tasks remaining, "
                f"{workers_per_block} workers/block, max_blocks={slurm.max_blocks})"
            )

        # Scale out remaining blocks one at a time so each gets its own SLURM job ID
        # (init_blocks=1 avoids array jobs whose _X suffixes cause KeyError in Parsl _status)
        if actual_blocks > 1:
            executor.scale_out_facade(actual_blocks - 1)
            logger.info(f"Scaled out {actual_blocks - 1} additional SLURM blocks")

        logger.info(
            f"Parsl SLURM initialized: partition={slurm.partition}, "
            f"nodes_per_block={slurm.nodes_per_block}, "
            f"max_workers_per_node={slurm.max_workers_per_node}, "
            f"actual_blocks={actual_blocks}/{slurm.max_blocks}"
        )

    def cleanup(self) -> None:
        """Cleanup Parsl SLURM resources, then cancel this run's jobs still queued."""
        try:
            self._cleanup_parsl()
        finally:
            self._cancel_leftover_jobs()

    def _cleanup_parsl(self) -> None:
        import parsl

        try:
            dfk = parsl.dfk()
            if dfk is None:
                logger.info("DFK is None, already cleaned - skipping cleanup")
                return
        except Exception:
            logger.info("DFK not available, skipping cleanup")
            return

        try:
            dfk.cleanup()
            parsl.clear()
            if hasattr(parsl, '_DFK'):
                parsl._DFK = None
            logger.info("Parsl SLURM executor cleaned up")
        except Exception as e:
            logger.warning(f"Error during Parsl SLURM cleanup: {e}")

    def _cancel_leftover_jobs(self) -> None:
        """scancel the jobs this run submitted that are still queued.

        Parsl only cancels the blocks it believes alive: once its executor
        is in a failed state (HPC 2026-12-07) it left 4 pending jobs that
        would have started later on billed nodes with nothing to run. Only
        the job ids of this run's provider are touched.
        """
        provider = getattr(self, "_provider", None)
        if provider is None:
            return
        try:
            left = queued_jobs(provider.resources.keys())
            if left:
                subprocess.run(["scancel", *left], check=False, timeout=60)
                logger.warning(
                    f"Cancelled {len(left)} Slurm job(s) of this run still queued "
                    f"after shutdown: {' '.join(left)}"
                )
        except Exception as e:
            logger.warning(f"Could not cancel leftover Slurm jobs: {e}")
