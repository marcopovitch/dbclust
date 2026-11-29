"""parsl_thread: per-task logs/prints routed by thread, shared state set once (S2)."""
import logging
import sys
import threading
import time

from test_executor_checkpoint import make_cfg

import dbclust.core
from dbclust.executors import parsl_thread
from dbclust.executors.parsl_thread import ParslThreadExecutor


def test_concurrent_tasks_get_separate_logs_and_shared_state_is_untouched(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path, n_partitions=2)
    cfg.parallel.worker_log_dir = str(tmp_path / "logs")
    cfg.log_level = logging.INFO
    both_running = threading.Barrier(2)
    seen_levels = []

    def fake_dbclust(cfg, job_index):
        logging.getLogger("dbclust.core").info(f"log from task {job_index}")
        print(f"print from task {job_index}")
        both_running.wait(timeout=5)
        if job_index == 0:
            time.sleep(0.2)  # task 1 finishes first; task 0 keeps running
        seen_levels.append(logging.getLogger().level)
        logging.getLogger("dbclust.core").info(f"late log from task {job_index}")
        return job_index

    monkeypatch.setattr(dbclust.core, "dbclust", fake_dbclust)
    disabled_before = logging.root.manager.disable  # test_executor_checkpoint disables < WARNING
    logging.disable(logging.NOTSET)
    task = parsl_thread._run_dbclust_task.func  # undecorated function

    root = logging.getLogger()
    level_before, stdout_before = root.level, sys.stdout
    ex = ParslThreadExecutor(cfg)
    ex._install_task_routing()
    try:
        threads = [threading.Thread(target=task, args=(cfg, i)) for i in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
    finally:
        ex._remove_task_routing()
        logging.disable(disabled_before)

    for i in (0, 1):
        text = (tmp_path / "logs" / f"dbclust_task_{i}.log").read_text()
        assert f"log from task {i}" in text and f"late log from task {i}" in text
        assert f"print from task {i}" in text
        assert f"task {1 - i}" not in text
    assert seen_levels == [logging.INFO, logging.INFO]  # not reset by task 1 ending
    assert root.level == level_before and sys.stdout is stdout_before
    assert parsl_thread._task_streams == {}
