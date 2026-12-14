"""Small robustness fixes (audit 2026-12-12, #20)."""
import sqlite3
import xml.etree.ElementTree as ET

import pandas as pd

from dbclust.db import duckdb_init_csv, duckdb_init_parquet, sql_string_literal
from fdsnws.export_quakeml import generate_quake_response
from fdsnws.server import sqlite_to_iso_utc


def test_sql_string_literal_doubles_quotes():
    assert sql_string_literal("/data/l'été/picks.pq") == "'/data/l''été/picks.pq'"


def test_duckdb_reads_paths_with_an_apostrophe(tmp_path):
    folder = tmp_path / "l'été"
    folder.mkdir()
    df = pd.DataFrame({"station": ["FR.STR"], "phase": ["P"]})
    df.to_parquet(folder / "picks.parquet")
    df.to_csv(folder / "picks.csv", index=False)

    for con in (duckdb_init_parquet([str(folder / "picks.parquet")]),
                duckdb_init_csv([str(folder / "picks.csv")])):
        assert con.execute("SELECT station FROM PICKS").fetchall() == [("FR.STR",)]
        con.close()


def test_iso_utc_keeps_negative_offsets():
    assert sqlite_to_iso_utc("2014-07-09 10:00:00") == "2014-07-09T10:00:00Z"
    assert sqlite_to_iso_utc("2014-07-09 10:00:00+02:00") == "2014-07-09T10:00:00+02:00"
    assert sqlite_to_iso_utc("2014-07-09 10:00:00-02:00") == "2014-07-09T10:00:00-02:00"
    assert sqlite_to_iso_utc("2014-07-09 10:00:00.5") == "2014-07-09T10:00:00.5Z"


def test_missing_event_comment_stays_valid_xml(tmp_path):
    db = tmp_path / "events.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE quakeml (event_id TEXT, data BLOB)")
    response = generate_quake_response(["quakeml:franceseisme.fr/event/sihex2010BI4nlyp--w"], str(db))

    async def collect():
        return "".join([chunk async for chunk in response.body_iterator])

    import asyncio
    body = asyncio.run(collect())
    ET.fromstring(body)  # raised "not well-formed" with "--" in the comment
    assert "sihex2010BI4nlyp%2D%2Dw" in body
