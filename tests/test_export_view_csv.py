"""I2 (BUG_REPORT_2026-12-05): the CSV export must write every row exactly
once, even with many rows sharing the same time across batch borders."""
import csv
import sqlite3

import pytest

from dbclust.inject_spatialite import export_view_to_csv_exclude_geometry


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "events.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE ev (event_id TEXT, time TEXT, depth REAL, geometry BLOB)"
    )
    rows = [
        (f"e{i:02d}", f"2020-01-01 00:00:0{i % 3}", 10.123 + i, None)
        for i in range(20)
    ]
    conn.executemany("INSERT INTO ev VALUES (?, ?, ?, ?)", rows)
    conn.execute("CREATE VIEW v AS SELECT * FROM ev")
    conn.commit()
    conn.close()
    return path


def test_every_row_once_with_ties(db, tmp_path):
    out = str(tmp_path / "out.csv")
    try:
        export_view_to_csv_exclude_geometry(db, "v", out, batch_size=3)
    except Exception as e:  # pragma: no cover - SpatiaLite missing
        if "SpatiaLite" in str(e):
            pytest.skip("SpatiaLite not available")
        raise
    with open(out) as f:
        reader = list(csv.reader(f))
    assert reader[0] == ["event_id", "time", "depth"]
    ids = [r[0] for r in reader[1:]]
    assert sorted(ids) == [f"e{i:02d}" for i in range(20)]
    # time sorted, depth rounded to 1 decimal
    times = [r[1] for r in reader[1:]]
    assert times == sorted(times)
    assert reader[1][2] in {f"{10.123 + i:.1f}" for i in range(20)}
