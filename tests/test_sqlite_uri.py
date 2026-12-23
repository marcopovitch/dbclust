"""sqlite_ro_uri: a database whose path holds ?, #, % or a space opens read-only, as itself (audit 2026-12-21, #4)."""
import os
import sqlite3

import pytest

from dbclust.sqlite_uri import sqlite_ro_uri


@pytest.mark.parametrize("name", ["plain.db", "q?.db", "hash#.db", "pct%41.db", "with space.db"])
def test_opens_the_named_database_read_only(tmp_path, name):
    path = tmp_path / name
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE t (x)")
    before = sorted(os.listdir(tmp_path))

    conn = sqlite3.connect(sqlite_ro_uri(path), uri=True)
    try:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == [("t",)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO t VALUES (1)")
    finally:
        conn.close()
    assert sorted(os.listdir(tmp_path)) == before       # no stray file created


def test_relative_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with sqlite3.connect("rel?.db") as c:
        c.execute("CREATE TABLE t (x)")
    conn = sqlite3.connect(sqlite_ro_uri("rel?.db"), uri=True)
    try:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == [("t",)]
    finally:
        conn.close()
