"""Tests for injectdb --add-silence-score (provenance columns, migration, replace)."""

import sqlite3

import pandas as pd
import pytest

from dbclust.inject_spatialite import (
    SILENCE_SCORE_BASE_COLUMNS,
    SILENCE_SCORE_PROVENANCE_COLUMNS,
    add_silence_score,
)

OLD_SCHEMA = """
CREATE TABLE silence_scores (
    origin_id TEXT PRIMARY KEY,
    event_id TEXT,
    score DOUBLE, n_candidates INTEGER, n_excluded INTEGER, n_used INTEGER,
    n_used_outside_radius INTEGER, n_active INTEGER, n_active_missing INTEGER,
    expected_weight DOUBLE, missing_weight DOUBLE, effective_radius_km DOUBLE,
    reason TEXT, radius_km DOUBLE, threshold DOUBLE, decay_factor DOUBLE
);
"""


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE origins (id TEXT PRIMARY KEY, event_id TEXT, preferred INT)")
    c.executemany(
        "INSERT INTO origins VALUES (?, ?, ?)",
        [("o1", "e1", 1), ("o2", "e2", 1), ("o3", "e3", 1)],
    )
    c.execute(OLD_SCHEMA)
    yield c
    c.close()


def _csv(tmp_path, fp="fp1", with_prov=True, with_origin=True, name="s.csv"):
    rows = []
    for i, score in enumerate([0.5, None, 0.1], start=1):
        r = {"event_id": f"e{i}", "score": score}
        if with_origin:
            r["origin_id"] = f"o{i}"
        for c in SILENCE_SCORE_BASE_COLUMNS[1:]:
            r[c] = None if score is None else 1
        r["reason"] = "no_active_stations" if score is None else None
        if with_prov:
            r.update(
                search_radius_km=300.0,
                min_active_stations=10,
                max_radius_km=300.0,
                cache_fingerprint=fp,
                scored_at="2026-11-20T10:00:00",
                exclude_networks="XX",
                exclude_stations=None,
            )
        rows.append(r)
    p = tmp_path / name
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def _cols(conn):
    return {r[1] for r in conn.execute("PRAGMA table_info(silence_scores)")}


def test_migrates_old_table_and_stores_provenance(conn, tmp_path):
    assert not (set(SILENCE_SCORE_PROVENANCE_COLUMNS) & _cols(conn))
    add_silence_score(conn, _csv(tmp_path))
    assert set(SILENCE_SCORE_PROVENANCE_COLUMNS) <= _cols(conn)
    rows = conn.execute(
        "SELECT origin_id, score, cache_fingerprint, scored_at, exclude_networks "
        "FROM silence_scores ORDER BY origin_id"
    ).fetchall()
    assert rows[0] == ("o1", 0.5, "fp1", "2026-11-20T10:00:00", "XX")
    assert rows[1][1] is None  # NULL score preserved
    assert conn.execute(
        "SELECT search_radius_km, min_active_stations, max_radius_km "
        "FROM silence_scores WHERE origin_id = 'o1'"
    ).fetchone() == (300.0, 10, 300.0)


def test_csv_without_provenance_gives_null(conn, tmp_path):
    add_silence_score(conn, _csv(tmp_path, with_prov=False))
    n = conn.execute(
        "SELECT COUNT(*) FROM silence_scores WHERE cache_fingerprint IS NOT NULL"
    ).fetchone()[0]
    assert n == 0
    assert conn.execute("SELECT COUNT(*) FROM silence_scores").fetchone()[0] == 3


def test_fallback_on_preferred_origin_without_origin_id(conn, tmp_path):
    add_silence_score(conn, _csv(tmp_path, with_origin=False))
    ids = {r[0] for r in conn.execute("SELECT origin_id FROM silence_scores")}
    assert ids == {"o1", "o2", "o3"}


def test_unknown_origin_skipped(conn, tmp_path):
    p = _csv(tmp_path)
    df = pd.read_csv(p)
    df.loc[0, "origin_id"] = "ghost"
    df.to_csv(p, index=False)
    add_silence_score(conn, p)
    ids = {r[0] for r in conn.execute("SELECT origin_id FROM silence_scores")}
    assert ids == {"o2", "o3"}


def test_origin_of_another_event_skipped(conn, tmp_path):
    """Audit 2026-12-21 #6: the views join on origin_id only, so ('o1', 'e2') scored e1."""
    p = _csv(tmp_path)
    df = pd.read_csv(p)
    df.loc[0, "event_id"] = "e2"          # o1 belongs to e1
    df.to_csv(p, index=False)
    add_silence_score(conn, p)
    rows = sorted(conn.execute("SELECT origin_id, event_id FROM silence_scores"))
    assert rows == [("o2", "e2"), ("o3", "e3")]


def test_fingerprint_conflict_refused_then_replace(conn, tmp_path):
    add_silence_score(conn, _csv(tmp_path, fp="fp1"))
    with pytest.raises(ValueError, match="replace-silence-scores"):
        add_silence_score(conn, _csv(tmp_path, fp="fp2", name="b.csv"))
    # table untouched after refusal
    assert {r[0] for r in conn.execute("SELECT cache_fingerprint FROM silence_scores")} == {"fp1"}
    add_silence_score(conn, _csv(tmp_path, fp="fp2", name="b.csv"), replace=True)
    assert {r[0] for r in conn.execute("SELECT cache_fingerprint FROM silence_scores")} == {"fp2"}


def test_same_fingerprint_upsert_keeps_other_rows(conn, tmp_path):
    add_silence_score(conn, _csv(tmp_path, fp="fp1"))
    p = _csv(tmp_path, fp="fp1", name="partial.csv")
    df = pd.read_csv(p).iloc[:1]
    df.to_csv(p, index=False)
    add_silence_score(conn, p)
    assert conn.execute("SELECT COUNT(*) FROM silence_scores").fetchone()[0] == 3


def test_replace_empties_table(conn, tmp_path):
    add_silence_score(conn, _csv(tmp_path))
    p = _csv(tmp_path, name="partial.csv")
    pd.read_csv(p).iloc[:1].to_csv(p, index=False)
    add_silence_score(conn, p, replace=True)
    assert conn.execute("SELECT COUNT(*) FROM silence_scores").fetchone()[0] == 1


def test_missing_required_column_raises(conn, tmp_path):
    p = _csv(tmp_path)
    pd.read_csv(p).drop(columns=["decay_factor"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="decay_factor"):
        add_silence_score(conn, p)
