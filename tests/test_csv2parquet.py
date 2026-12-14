"""csv2parquet must not merge batch files left by an interrupted conversion.

The merge reads every *.parquet of <output>.tmp.parquet. Batches left there
by an earlier, interrupted conversion with other inputs or another batch
size were merged too: duplicated picks, or picks from files not asked for
(audit 2026-12-12, #6).
"""

import sys

import duckdb

from Utils import csv2parquet

HEADER = "station_id,channel,phase_type,phase_time,phase_score,phase_evaluation,phase_method,event_id,agency"


def _csv(path, station, minute):
    path.write_text(
        f"{HEADER}\n{station},HHZ,P,2014-07-09 10:{minute:02d}:00,0.9,automatic,PHASENET,,\n"
    )
    return str(path)


def _stations(parquet_dir):
    rows = duckdb.sql(
        f"SELECT station_id FROM read_parquet('{parquet_dir}/**/*.parquet') ORDER BY 1"
    ).fetchall()
    return [r[0] for r in rows]


def test_leftover_batches_are_not_merged(tmp_path, monkeypatch):
    out = tmp_path / "out.parquet"
    tmp_dir = tmp_path / "out.parquet.tmp.parquet"
    tmp_dir.mkdir()
    # Interrupted conversion of four files, one per batch.
    for i in range(4):
        src = _csv(tmp_path / f"old{i}.csv", f"FR.OLD{i}", i)
        duckdb.sql(
            f"COPY (SELECT * FROM read_csv('{src}')) "
            f"TO '{tmp_dir}/batch_{i:06d}.parquet' (FORMAT parquet)"
        )

    new = [_csv(tmp_path / "a.csv", "FR.A", 10), _csv(tmp_path / "b.csv", "FR.B", 11)]
    monkeypatch.setattr(
        sys, "argv", ["csv2parquet", "-i", *new, "-o", str(out), "-b", "2"]
    )
    csv2parquet.main()

    assert _stations(out) == ["FR.A", "FR.B"]
    assert not tmp_dir.exists()
