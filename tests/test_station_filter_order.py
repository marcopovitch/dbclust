"""Window picks and backward overlap picks get the same station preparation.

Order (prepare_window_picks): blacklist -> rename -> proximity dedup ->
unload -> frequency threshold. The backward overlap picks used to be
frequency-filtered on their original station codes, before the rename and
the dedup, and kept stations found too noisy in the window.
"""
from types import SimpleNamespace

import duckdb
import pandas as pd

from dbclust.config import RenameConfig
from dbclust.core import (
    get_cross_partition_picks,
    prepare_backward_overlap_picks,
    prepare_window_picks,
)

T0 = pd.Timestamp("2014-07-09T10:00:00", tz="UTC")
# ECHE / ECHN / ECHZ components merged into one station ECH
RENAME = RenameConfig(before=[{r"^XX\.ECH[ENZ]\.(.*)$": r"XX.ECH.\1"}])


def _cfg(frequency_threshold=None, rename=RENAME, blacklist=None):
    return SimpleNamespace(
        station=SimpleNamespace(
            blacklist=blacklist, rename=rename, frequency_threshold=frequency_threshold
        ),
        pick=SimpleNamespace(P_proximity_threshold=0.1, S_proximity_threshold=0.2),
    )


def _picks(rows):
    """rows: (station_id, phase_type, seconds after T0)."""
    return pd.DataFrame(
        [
            {
                "station_id": sta, "channel": "00.HHZ", "phase_type": ph,
                "phase_time": T0 + pd.Timedelta(seconds=dt), "phase_score": 0.9,
                "phase_evaluation": "automatic", "phase_method": "PHASENET",
                "event_id": None, "agency": "X",
            }
            for sta, ph, dt in rows
        ]
    )


def test_dedup_runs_on_renamed_codes():
    df = _picks([("XX.ECHE", "P", 0.0), ("XX.ECHN", "P", 0.05)])
    out, noisy = prepare_window_picks(df, _cfg(), window_duration_minutes=1)
    assert list(out["station_id"]) == ["XX.ECH"]  # one physical pick
    assert noisy == set()


def test_frequency_threshold_counts_renamed_station():
    # 3 picks per component (< 5/min each), 6 once merged (>= 5/min)
    rows = [("XX.ECHE", "P", t) for t in (0, 20, 40)]
    rows += [("XX.ECHN", "P", t) for t in (10, 30, 50)]
    rows += [("XX.OTHER", "P", 5)]
    out, noisy = prepare_window_picks(
        _picks(rows), _cfg(frequency_threshold=5), window_duration_minutes=1
    )
    assert noisy == {"XX.ECH"}
    assert set(out["station_id"]) == {"XX.OTHER"}


def test_backward_overlap_drops_stations_noisy_in_the_window():
    df = _picks([("XX.ECHE", "P", 0), ("XX.OTHER", "P", 5)])
    out = prepare_backward_overlap_picks(
        df, _cfg(frequency_threshold=5), overlap_duration_minutes=4,
        window_noisy_station_ids={"XX.ECH"},
    )
    assert set(out["station_id"]) == {"XX.OTHER"}


def test_backward_overlap_frequency_uses_overlap_duration_and_renamed_codes():
    # 6 picks of ECH over a 1-minute overlap: noisy once merged
    rows = [("XX.ECHE", "P", t) for t in (0, 20, 40)]
    rows += [("XX.ECHN", "P", t) for t in (10, 30, 50)]
    out = prepare_backward_overlap_picks(
        _picks(rows), _cfg(frequency_threshold=5), overlap_duration_minutes=1
    )
    assert out.empty


def test_cross_partition_picks_can_skip_dedup():
    df = _picks([("XX.ECHE", "P", -10.0), ("XX.ECHE", "P", -9.95)])
    con = duckdb.connect(":memory:")
    con.register("PICKS", df)
    start = T0
    overlap = pd.Timedelta(60, "s")
    raw = get_cross_partition_picks(con, start, overlap, T0 - overlap, deduplicate=False)
    dedup = get_cross_partition_picks(con, start, overlap, T0 - overlap)
    assert len(raw) == 2 and len(dedup) == 1
