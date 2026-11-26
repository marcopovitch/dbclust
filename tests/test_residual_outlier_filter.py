"""Pass-2 time-residual MAD filter (NllLoc._detect_residual_outliers)."""
from types import SimpleNamespace

from obspy.core.event import Arrival, Event, Origin, Pick, ResourceIdentifier, WaveformStreamID

from dbclust.localization import NllLoc


def _nll(**kw):
    cfg = dict(
        enable_residual_outlier_filter=True,
        residual_outlier_mad_factor=3.0,
        residual_outlier_min_picks=5,
        residual_outlier_abs_floor_s=2.0,
        keep_manual_picks=True,
    )
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def _event(rows):
    """rows: (station, phase, residual, weight[, mode]) -> (event, origin)."""
    picks, arrivals = [], []
    for i, row in enumerate(rows):
        sta, phase, resid, weight = row[:4]
        mode = row[4] if len(row) > 4 else "automatic"
        rid = ResourceIdentifier(f"smi:test/pick/{i}")
        picks.append(
            Pick(
                resource_id=rid,
                waveform_id=WaveformStreamID("FR", sta),
                phase_hint=phase,
                evaluation_mode=mode,
            )
        )
        arrivals.append(
            Arrival(pick_id=rid, phase=phase, time_residual=resid, time_weight=weight)
        )
    return Event(picks=picks), Origin(arrivals=arrivals)


def _detect(nll, rows):
    ev, orig = _event(rows)
    flagged = NllLoc._detect_residual_outliers(nll, ev, orig)
    pick_index = {p.resource_id: p.waveform_id.station_code for p in ev.picks}
    return sorted(pick_index[a.pick_id] for a in flagged)


# Win-177-like two-source cluster: a compact majority fitting within the
# model sigma, a minority offset by +2..+5 s, all normally weighted.
TWO_SOURCE = [
    ("A1", "Pg", 0.10, 1.0),
    ("A2", "Pg", -0.20, 1.0),
    ("A3", "Sg", 0.30, 1.0),
    ("A4", "Pg", -0.35, 1.0),
    ("A5", "Sg", 0.25, 1.0),
    ("A6", "Pg", 0.05, 1.0),
    ("A7", "Sg", -0.40, 1.0),
    ("A8", "Pg", 0.15, 1.0),
    ("A9", "Pg", -0.10, 1.0),
    ("B1", "Pn", 2.30, 0.9),
    ("B2", "Pn", 3.10, 0.9),
    ("B3", "Sn", 4.20, 0.8),
    ("B4", "Pn", 4.80, 0.8),
    ("B5", "Sn", 5.00, 0.7),
]


def test_disabled_returns_nothing():
    assert _detect(_nll(enable_residual_outlier_filter=False), TWO_SOURCE) == []


def test_two_source_minority_flagged():
    assert _detect(_nll(), TWO_SOURCE) == ["B1", "B2", "B3", "B4", "B5"]


def test_well_fitted_event_flags_nothing():
    assert _detect(_nll(), TWO_SOURCE[:9]) == []


def test_null_weight_arrivals_excluded_from_statistics():
    # Weighted residuals: median 0.85, MAD 0.2 -> threshold = floor 2.0,
    # so C8 (2.6 s) is an outlier. Six null-weight arrivals with large
    # residuals would raise the threshold above 2.6 s if they entered the
    # statistics (previous behaviour); they stay removal candidates.
    rows = [
        ("C1", "Pg", 0.5, 1.0),
        ("C2", "Pg", 0.6, 1.0),
        ("C3", "Pg", 0.7, 1.0),
        ("C4", "Pg", 0.8, 1.0),
        ("C5", "Pg", 0.9, 1.0),
        ("C6", "Pg", 1.0, 1.0),
        ("C7", "Pg", 1.1, 1.0),
        ("C8", "Pg", 2.6, 1.0),
    ] + [(f"Z{i}", "Pg", 6.0 + i, 0.0) for i in range(6)]
    assert _detect(_nll(), rows) == ["C8"] + [f"Z{i}" for i in range(6)]


def test_null_mad_does_not_disable_filter():
    rows = [(f"D{i}", "Pg", 0.1, 1.0) for i in range(7)] + [("D9", "Pg", 3.0, 1.0)]
    assert _detect(_nll(), rows) == ["D9"]


def test_floor_is_configurable():
    rows = TWO_SOURCE[:9] + [("E1", "Pg", 1.8, 1.0)]
    assert _detect(_nll(), rows) == []
    assert _detect(_nll(residual_outlier_abs_floor_s=1.5), rows) == ["E1"]


def test_majority_guard():
    rows = [(f"F{i}", "Pg", 0.1, 1.0) for i in range(3)] + [
        (f"G{i}", "Pg", 5.0, 1.0) for i in range(4)
    ]
    # Median-based statistics cannot flag a strict majority of the weighted
    # arrivals they are computed on; the guard is exercised when manual picks
    # (statistics only) shrink the candidate set.
    rows += [(f"M{i}", "Pg", 0.1, 1.0, "manual") for i in range(2)]
    assert _detect(_nll(), rows) == []


def test_manual_picks_kept():
    rows = TWO_SOURCE[:9] + [("M1", "Pg", 4.0, 1.0, "manual")]
    assert _detect(_nll(), rows) == []
    assert _detect(_nll(keep_manual_picks=False), rows) == ["M1"]


def test_min_picks_counts_weighted_arrivals_only():
    rows = [(f"H{i}", "Pg", 0.1, 1.0) for i in range(4)] + [
        ("H8", "Pg", 4.0, 0.0),
        ("H9", "Pg", 5.0, 0.0),
    ]
    assert _detect(_nll(), rows) == []
    assert _detect(_nll(residual_outlier_min_picks=4), rows) == ["H8", "H9"]
