"""DBClust executors package.

This package provides different parallel execution backends for DBClust:

- ParslThreadExecutor: Uses Parsl with ThreadPoolExecutor (default)
- ParslHTEExecutor: Uses Parsl with HighThroughputExecutor
- ParslSlurmExecutor: Uses Parsl with HighThroughputExecutor + SlurmProvider
- RayExecutor: Uses Ray distributed computing
- DaskExecutor: Uses Dask LocalCluster

Usage:
    from dbclust.executors import get_executor

    executor = get_executor(cfg)
    results = executor.run()
"""

from dbclust.executors.base import ExecutorBase

__all__ = ["ExecutorBase", "get_executor"]


def get_executor(cfg):
    """Factory function to select the executor named by parallel.executor.

    Args:
        cfg: DBClustConfig instance.

    Returns:
        An executor instance appropriate for the configuration.

    Raises:
        ValueError: If the executor is unknown or runs in the main process
            (sequential, see runner.run_sequential).
    """
    executor_type = cfg.parallel.executor

    if executor_type == 'parsl_slurm':
        from dbclust.executors.parsl_slurm import ParslSlurmExecutor
        return ParslSlurmExecutor(cfg)
    elif executor_type == 'ray':
        from dbclust.executors.ray_executor import RayExecutor
        return RayExecutor(cfg)
    elif executor_type == 'parsl_hte':
        from dbclust.executors.parsl_hte import ParslHTEExecutor
        return ParslHTEExecutor(cfg)
    elif executor_type == 'parsl_thread':
        from dbclust.executors.parsl_thread import ParslThreadExecutor
        return ParslThreadExecutor(cfg)
    elif executor_type == 'dask':
        from dbclust.executors.dask_executor import DaskExecutor
        return DaskExecutor(cfg)
    else:
        raise ValueError(f"No executor class for {executor_type!r}. "
                         f"Valid options: parsl_slurm, ray, parsl_hte, parsl_thread, dask "
                         f"(sequential runs without an executor)")
