"""CL2 (BUG_REPORT_2026-12-05): a channel column that is not LOC.CHA must
not end up as the location code; such rows are dropped with a warning."""
import logging

import pandas as pd

from dbclust.phase import Phase
from dbclust.phase import import_phases


def _fake_fetch(self):
    self.coord = {"latitude": 48.0, "longitude": 7.0, "elevation": 0.0}
    self.provenance = "fallback"


def _df(station_ids, channels):
    n = len(station_ids)
    return pd.DataFrame(
        {
            "station_id": station_ids,
            "channel": channels,
            "phase_type": ["P"] * n,
            "phase_time": pd.date_range("2020-01-01", periods=n, freq="10s", tz="UTC"),
            "phase_score": [0.9] * n,
        }
    )


def test_loc_cha_forms_are_split(monkeypatch):
    monkeypatch.setattr(Phase, "_fetch_coordinates", _fake_fetch)
    phases = import_phases(_df(["FR.AAA", "FR.BBB"], ["00.HH", ".SH"]))
    assert [(p.station, p.location, p.channel) for p in phases] == [
        ("AAA", "00", "HH"),
        ("BBB", "", "SH"),
    ]


def test_malformed_rows_are_dropped(monkeypatch, caplog):
    monkeypatch.setattr(Phase, "_fetch_coordinates", _fake_fetch)
    df = _df(["FR.AAA", "FR.BBB", "FR.CCC.00", "FR.DDD"], ["00.HH", "HHZ", "HH", "a.b.c"])
    with caplog.at_level(logging.WARNING, logger="dbclust"):
        phases = import_phases(df)
    assert [p.station for p in phases] == ["AAA"]
    assert "3 pick(s) dropped" in caplog.text
