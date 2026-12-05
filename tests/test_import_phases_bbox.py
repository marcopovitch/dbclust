"""C4 (BUG_REPORT_2026-12-05): pick.bbox must also apply when station
coordinates come from FDSNWS, i.e. on the coordinates fetched per pick."""
import pandas as pd

from dbclust.phase import Phase
from dbclust.phase import import_phases

COORDS = {"IN": (48.5, 7.5), "OUT": (43.0, 1.0)}
BBOX = {"min_lat": 47.0, "max_lat": 49.0, "min_lon": 6.0, "max_lon": 9.0}


def _fake_fetch(self):
    lat, lon = COORDS[self.station]
    self.coord = {"latitude": lat, "longitude": lon, "elevation": 0.0}
    self.provenance = "fdsnws"


def _df():
    return pd.DataFrame(
        {
            "station_id": ["FR.IN", "FR.OUT", "FR.OUT"],
            "channel": ["00.HH", "00.HH", "00.HH"],
            "phase_type": ["P", "P", "S"],
            "phase_time": pd.to_datetime(
                ["2020-01-01T00:00:00", "2020-01-01T00:00:05", "2020-01-01T00:00:09"],
                utc=True,
            ),
            "phase_score": [0.9, 0.9, 0.9],
        }
    )


def test_bbox_drops_stations_outside(monkeypatch):
    monkeypatch.setattr(Phase, "_fetch_coordinates", _fake_fetch)
    phases = import_phases(_df(), info_sta="http://fdsn.invalid", bbox=BBOX)
    assert [p.station for p in phases] == ["IN"]


def test_no_bbox_keeps_everything(monkeypatch):
    monkeypatch.setattr(Phase, "_fetch_coordinates", _fake_fetch)
    phases = import_phases(_df(), info_sta="http://fdsn.invalid")
    assert [p.station for p in phases] == ["IN", "OUT", "OUT"]
