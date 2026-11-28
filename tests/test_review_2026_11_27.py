"""Regression tests for PLAN_CORRECTIF_review_2026-11-27.md."""
import logging

import numpy as np
import pandas as pd
from obspy import UTCDateTime

from dbclust.phase import import_phases

logging.disable(logging.WARNING)

T0 = UTCDateTime(2020, 6, 1)

FALLBACK = pd.DataFrame(
    [
        {
            "network": "FR", "station": "STR", "location": "00", "channel": "HHZ",
            "latitude": 48.5, "longitude": 7.7, "elevation": 150.0,
            "starttime": UTCDateTime(2010, 1, 1), "endtime": UTCDateTime(2030, 1, 1),
        }
    ]
)


# --- R2: import_phases skips rows with a missing phase_type -----------------------


def test_import_phases_skips_missing_phase_type():
    types = ["P", np.nan, None, "", "  ", "S"]
    df = pd.DataFrame(
        {
            "station_id": ["FR.STR.00.HHZ"] * len(types),
            "phase_type": types,
            "phase_time": [T0 + i for i in range(len(types))],
            "phase_score": [0.9] * len(types),
        }
    )

    phases = import_phases(df, info_sta=None, fallback_df=FALLBACK)

    assert sorted(p.phase for p in phases) == ["P", "S"]
