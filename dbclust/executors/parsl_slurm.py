"""Parsl SLURM executor implementation for DBClust.

This executor uses Parsl with HighThroughputExecutor and SlurmProvider
for execution on SLURM-managed HPC clusters.
"""

import logging
import math
from typing import Any

from parsl.addresses import address_by_hostname
from parsl.launchers import SrunLauncher
from parsl.providers import SlurmProvider

from dbclust.config import DBClustConfig
from dbclust.executors.parsl_hte import ParslHTEExecutor

logger = logging.getLogger("dbclust")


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

        return SlurmProvider(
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
        """Cleanup Parsl SLURM resources."""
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
