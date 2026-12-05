"""I1 (BUG_REPORT_2026-12-05): a lock hit halfway through a multi-statement
operation must not replay the statements that already succeeded."""
import sqlite3

import pytest

import dbclust.inject_spatialite as inj


@pytest.fixture
def conn(monkeypatch):
    monkeypatch.setattr(inj.time, "sleep", lambda s: None)
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    c.commit()
    yield c
    c.close()


def _op_locked_once(conn):
    calls = {"n": 0}

    def op():
        calls["n"] += 1
        conn.execute("INSERT INTO t VALUES (1)")
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        conn.execute("INSERT INTO t VALUES (2)")

    return op, calls


def test_retry_inside_transaction_does_not_replay(conn):
    conn.execute("BEGIN IMMEDIATE;")
    conn.execute("SAVEPOINT sp_event;")
    op, calls = _op_locked_once(conn)
    inj.execute_with_retry(conn, op)
    conn.execute("RELEASE SAVEPOINT sp_event;")
    conn.commit()
    assert calls["n"] == 2
    assert [r[0] for r in conn.execute("SELECT id FROM t ORDER BY id")] == [1, 2]


def test_retry_outside_transaction_does_not_replay(conn):
    op, calls = _op_locked_once(conn)
    inj.execute_with_retry(conn, op)
    conn.commit()
    assert calls["n"] == 2
    assert [r[0] for r in conn.execute("SELECT id FROM t ORDER BY id")] == [1, 2]


def test_other_error_closes_savepoint_and_propagates(conn):
    conn.execute("BEGIN IMMEDIATE;")
    conn.execute("SAVEPOINT sp_event;")

    def op():
        conn.execute("INSERT INTO t VALUES (1)")
        conn.execute("INSERT INTO t VALUES (1)")  # IntegrityError

    with pytest.raises(sqlite3.IntegrityError):
        inj.execute_with_retry(conn, op)
    # The caller's savepoint is still the innermost one.
    conn.execute("ROLLBACK TO SAVEPOINT sp_event;")
    conn.execute("RELEASE SAVEPOINT sp_event;")
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
