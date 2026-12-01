#!/usr/bin/env python3
"""Parallel PyOcto associate() inside one tolerance attempt.

dbclust2pyocto() may run the per-cluster associate() calls in worker threads
(pyocto.associate_threads > 1). The catalogue must not depend on it: prepare
and postprocess stay on the calling thread, in cluster order, whatever order
the associate() calls finish in.
"""
import threading
import time

import pytest

import dbclust.dbclust2pyocto as d2p


def _fake_steps(delays, fail_at=None, skip=()):
    """prepare/associate/postprocess stand-ins recording what ran where."""
    caller = threading.get_ident()
    log = {"prepare": [], "post": [], "assoc_threads": set()}

    def prepare(i, cluster):
        assert threading.get_ident() == caller
        log["prepare"].append(i)
        return None if i in skip else ("job", i, cluster)

    def associate(job):
        _, i, _ = job
        log["assoc_threads"].add(threading.get_ident())
        time.sleep(delays[i])  # later clusters finish first when delays decrease
        if i == fail_at:
            raise RuntimeError(f"cluster {i} failed")
        return f"events{i}", f"assign{i}"

    def postprocess(i, cluster, job, events, assignments):
        assert threading.get_ident() == caller
        assert (events, assignments) == (f"events{i}", f"assign{i}")
        log["post"].append(i)
        return [f"sub{i}"] if i % 2 == 0 else []

    return prepare, associate, postprocess, log


def test_batch_keeps_cluster_order_when_associate_finishes_out_of_order():
    delays = [0.20, 0.15, 0.10, 0.05, 0.0]
    prepare, associate, postprocess, log = _fake_steps(delays)

    produced = d2p._associate_batch(
        list("abcde"), 0, prepare, associate, postprocess, n_threads=4
    )

    assert log["prepare"] == [0, 1, 2, 3, 4]
    assert log["post"] == [0, 1, 2, 3, 4]
    assert produced == ["sub0", "sub2", "sub4"]
    assert len(log["assoc_threads"]) > 1  # did run concurrently


def test_batch_indexes_from_first_index_and_skips_unprepared():
    prepare, associate, postprocess, log = _fake_steps([0.0] * 10, skip={6})

    produced = d2p._associate_batch(
        ["x", "y", "z"], 5, prepare, associate, postprocess, n_threads=2
    )

    assert log["prepare"] == [5, 6, 7]
    assert log["post"] == [5, 7]  # #6 skipped, index kept
    assert produced == []  # 5 and 7 are odd


def test_batch_reraises_and_does_not_postprocess_on_failure():
    prepare, associate, postprocess, log = _fake_steps([0.0, 0.1, 0.0], fail_at=1)

    with pytest.raises(RuntimeError, match="cluster 1 failed"):
        d2p._associate_batch(
            list("abc"), 0, prepare, associate, postprocess, n_threads=3
        )
    assert log["post"] == []


def test_task_log_routing_is_inherited_by_worker_threads(monkeypatch):
    """Under parsl_thread, a worker thread logs to the task's stream."""
    import io
    import types
    import sys

    stream = io.StringIO()
    routing = types.SimpleNamespace(_task_streams={threading.get_ident(): stream})
    monkeypatch.setitem(sys.modules, "dbclust.executors.parsl_thread", routing)

    seen = {}

    def fn():
        seen["stream"] = routing._task_streams.get(threading.get_ident())

    wrapped = d2p._with_task_log_routing(fn)
    t = threading.Thread(target=wrapped)
    t.start()
    t.join()

    assert seen["stream"] is stream
    assert list(routing._task_streams) == [threading.get_ident()]  # cleaned up


def test_pooled_leftover_groups_needs_two_clusters_and_min_size():
    from types import SimpleNamespace
    from obspy import UTCDateTime

    t0 = UTCDateTime("2012-10-05T19:18:00")

    def p(dt, sta):
        return SimpleNamespace(time=t0 + dt, network="XX", station=sta)

    leftovers = [
        # group 1: 4 picks from clusters 0 and 1 within 30 s -> candidate
        (0, p(0, "A")), (0, p(2, "B")), (1, p(5, "C")), (1, p(9, "D")),
        # group 2: 4 picks but all from cluster 2 -> not a pooling candidate
        (2, p(100, "A")), (2, p(101, "B")), (2, p(102, "C")), (2, p(103, "D")),
        # group 3: 2 clusters but only 2 picks -> below min size
        (3, p(300, "A")), (4, p(301, "B")),
    ]
    groups = d2p._pooled_leftover_groups(leftovers, min_cluster_size=4)
    assert len(groups) == 1
    assert {i for i, _ in groups[0]} == {0, 1}


def test_task_log_routing_noop_outside_parsl_thread(monkeypatch):
    import sys

    monkeypatch.delitem(sys.modules, "dbclust.executors.parsl_thread", raising=False)

    def fn():
        return 42

    assert d2p._with_task_log_routing(fn) is fn
