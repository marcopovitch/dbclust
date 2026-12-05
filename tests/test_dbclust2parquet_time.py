"""U4/U5 (BUG_REPORT_2026-12-05): dbclust2parquet converts offsets to UTC
and drops unreadable phase_time with a warning instead of silent NaT."""
import logging

import pandas as pd
import pytest

pytest.importorskip("dask")

from Utils import dbclust2parquet as d2p  # noqa: E402


def test_phase_time_utc_and_unreadable_dropped(tmp_path, caplog):
    csv = tmp_path / "picks.csv"
    csv.write_text(
        "seedid,phasename,time,probability\n"
        "FR.AAA.00.HHZ,P,2024-05-07T12:00:00+02:00,0.9\n"
        "FR.BBB.00.HHZ,P,2024-05-07T10:00:01Z,0.9\n"
        "FR.CCC.00.HHZ,P,2024-05-07T10:00:02,0.9\n"
        "FR.DDD.00.HHZ,P,not-a-time,0.9\n"
    )
    with caplog.at_level(logging.WARNING, logger="phasenet2dbclust"):
        df = d2p.read_and_modify(str(csv)).compute()
    assert list(df["station_id"]) == ["FR.AAA", "FR.BBB", "FR.CCC"]
    assert list(df["phase_time"]) == [
        pd.Timestamp("2024-05-07 10:00:00"),
        pd.Timestamp("2024-05-07 10:00:01"),
        pd.Timestamp("2024-05-07 10:00:02"),
    ]
    assert "1 pick(s) with an unreadable phase_time dropped" in caplog.text
