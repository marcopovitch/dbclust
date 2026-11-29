"""An unexpected exception on one event must not abort the whole import."""

import sqlite3

import pytest
from obspy.core.event import Catalog, Event

from dbclust import inject_spatialite as inj


def _catalog(n=3):
    return Catalog(events=[Event() for _ in range(n)])


def _conn():
    return sqlite3.connect(":memory:", isolation_level=None)


def test_unexpected_error_skips_only_that_event(monkeypatch):
    calls = []

    def fake_inject(conn, event, quakeml_data, **kw):
        calls.append(event)
        if len(calls) == 2:
            raise AttributeError("boom")

    monkeypatch.setattr(inj, "inject_event", fake_inject)
    ok, dup, bad = inj.import_catalog_to_sqlite(_conn(), _catalog())
    assert (ok, dup, bad) == (2, 0, 1)
    assert len(calls) == 3


def test_structural_db_error_still_aborts(monkeypatch):
    def fake_inject(conn, event, quakeml_data, **kw):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(inj, "inject_event", fake_inject)
    with pytest.raises(sqlite3.OperationalError):
        inj.import_catalog_to_sqlite(_conn(), _catalog())
