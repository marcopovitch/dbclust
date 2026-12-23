#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Regression test for BUGS_COHERENCE_REVIEW_2026-10-09.md, D9.

deduplicate_cross_partition_events() deletes the losing event with
DELETE FROM events and relies on ON DELETE CASCADE for its origins and picks.
SQLite ignores the cascade unless foreign keys are enabled on the connection,
which is off by default (e.g. Utils/dedup_cross_partition.py).
"""
import logging
import sqlite3

from dbclust.parallel_import import deduplicate_cross_partition_events

logging.disable(logging.WARNING)


def make_db():
    conn = sqlite3.connect(":memory:")  # foreign keys OFF, as in sqlite3.connect()
    conn.executescript(
        """
        CREATE TABLE events (event_id TEXT PRIMARY KEY);
        CREATE TABLE origins (
            id TEXT PRIMARY KEY,
            event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
            time TEXT,
            used_phase_count INTEGER
        );
        CREATE TABLE picks (
            id TEXT PRIMARY KEY,
            event_id TEXT REFERENCES events(event_id) ON DELETE CASCADE,
            source_event_id TEXT,
            evaluation_mode TEXT,
            station_name TEXT,
            phase_hint TEXT,
            pick_time TEXT
        );
        """
    )
    # Same physical event localised by two jobs: manual picks share 2 catalog ids
    for ev, offset in (("ev_a", 0), ("ev_b", 1)):
        conn.execute("INSERT INTO events VALUES (?)", (ev,))
        conn.execute(
            "INSERT INTO origins VALUES (?, ?, '2020-01-01T00:00:00', 10)",
            (f"o_{ev}", ev),
        )
        for i, src in enumerate(("cat1", "cat2")):
            conn.execute(
                "INSERT INTO picks VALUES (?, ?, ?, 'manual', ?, 'P', ?)",
                (f"p_{ev}_{i}", ev, src, f"STA{i}", f"2020-01-01T00:00:0{i + offset}"),
            )
    conn.commit()
    return conn


def test_dedup_deletes_children_of_removed_event():
    conn = make_db()

    result = deduplicate_cross_partition_events(conn)

    assert result["n_removed"] == 1
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    orphans = conn.execute(
        """
        SELECT (SELECT COUNT(*) FROM picks WHERE event_id NOT IN (SELECT event_id FROM events))
             + (SELECT COUNT(*) FROM origins WHERE event_id NOT IN (SELECT event_id FROM events))
        """
    ).fetchone()[0]
    assert orphans == 0


def _add_event(conn, ev, origin_time, picks):
    """picks: (source_event_id or None, mode, station, phase, time)."""
    conn.execute("INSERT INTO events VALUES (?)", (ev,))
    conn.execute("INSERT INTO origins VALUES (?, ?, ?, 10)", (f"o_{ev}", ev, origin_time))
    for i, (src, mode, sta, phase, t) in enumerate(picks):
        conn.execute("INSERT INTO picks VALUES (?, ?, ?, ?, ?, ?, ?)", (f"p_{ev}_{i}", ev, src, mode, sta, phase, t))


def _auto(stations, second):
    return [(None, "automatic", s, "P", f"2020-01-01T00:00:{second + i:02d}") for i, s in enumerate(stations)]


def _remaining(conn):
    return sorted(r[0] for r in conn.execute("SELECT event_id FROM events"))


def test_chain_keeps_the_event_bridged_by_a_removed_one():
    """A-B share catalog ids, B-C share automatic picks, A-C nothing.

    Pair by pair, A beat B and B beat C: both were deleted although C shares
    nothing with the survivor A (C may be another earthquake B bridged).
    """
    conn = make_db()                                        # ev_a (first pick :00) and ev_b (:01)
    shared_bc = _auto(("X0", "X1", "X2"), 40)
    conn.executemany("INSERT INTO picks VALUES (?, 'ev_b', ?, ?, ?, ?, ?)",
                     [(f"pb{i}", *p) for i, p in enumerate(shared_bc)])
    _add_event(conn, "ev_c", "2020-01-01T00:00:30",
               shared_bc + [(None, "automatic", "Y", "S", "2020-01-01T00:00:35")])
    conn.commit()

    result = deduplicate_cross_partition_events(conn)

    assert _remaining(conn) == ["ev_a", "ev_c"]
    assert result["n_removed"] == 1
    assert [(p["kept"]["event_id"], p["removed"]["event_id"]) for p in result["removed_pairs"]] == [("ev_a", "ev_b")]
    assert conn.execute("SELECT COUNT(*) FROM picks WHERE event_id = 'ev_c'").fetchone()[0] == 4


def test_triangle_keeps_only_the_best_event():
    """Same earthquake seen by three jobs: each pair shares picks, one event stays."""
    conn = make_db()
    conn.execute("DELETE FROM picks")
    conn.execute("DELETE FROM origins")
    conn.execute("DELETE FROM events")
    shared = _auto(("X0", "X1", "X2"), 10)
    for ev, first in (("ev_a", 0), ("ev_b", 3), ("ev_c", 5)):
        _add_event(conn, ev, "2020-01-01T00:00:00",
                   shared + [(None, "automatic", f"F{ev}", "P", f"2020-01-01T00:00:{first:02d}")])
    conn.commit()

    result = deduplicate_cross_partition_events(conn)

    assert _remaining(conn) == ["ev_a"]
    assert result["n_removed"] == 2
    assert {(p["kept"]["event_id"], p["removed"]["event_id"]) for p in result["removed_pairs"]} == {
        ("ev_a", "ev_b"), ("ev_a", "ev_c")}


def test_suspicious_duplicates_found_in_both_orientations():
    """The automatic picks may be in either event of the pair (pairs are ordered by event_id)."""
    from dbclust.parallel_import import detect_suspicious_duplicates

    for auto_ev, manual_ev in (("evA", "evB"), ("evB", "evA")):
        conn = sqlite3.connect(":memory:")
        conn.executescript(
            """
            CREATE TABLE picks (event_id, station_name, phase_hint, pick_time, evaluation_mode);
            CREATE TABLE origins (event_id, time, latitude, longitude, used_phase_count, preferred);
            """
        )
        conn.executemany("INSERT INTO origins VALUES (?,?,?,?,?,?)", [
            ("evA", "2014-07-09T10:00:00Z", 48.00, 7.00, 9, 1),
            ("evB", "2014-07-09T10:00:02Z", 48.01, 7.01, 8, 1),
        ])
        for sta in ("S1", "S2"):
            conn.execute("INSERT INTO picks VALUES (?,?,'P','2014-07-09T10:00:05.0Z','automatic')", (auto_ev, sta))
            conn.execute("INSERT INTO picks VALUES (?,?,'P','2014-07-09T10:00:05.1Z','manual')", (manual_ev, sta))

        suspicious = detect_suspicious_duplicates(conn)
        assert [s["n_conflict_stations"] for s in suspicious] == [2], (auto_ev, manual_ev)
