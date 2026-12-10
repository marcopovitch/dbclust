"""geodesic_distance_km returns None (never inf) on invalid coordinates
(audit 2026-12-10, findings 2 and 13)."""
import logging

import pytest

from dbclust.localization_quality import geodesic_distance_km, nll_ml_expectation_offset


def test_valid_distance():
    # 1 degree of latitude ~ 111 km on the WGS-84 ellipsoid
    assert geodesic_distance_km(45.0, 7.0, 46.0, 7.0) == pytest.approx(111.1, abs=0.2)


@pytest.mark.parametrize(
    "coords",
    [
        (95.0, 7.0, 45.0, 7.0),  # latitude out of range
        (None, 7.0, 45.0, 7.0),
        (float("nan"), 7.0, 45.0, 7.0),
        (45.0, float("inf"), 45.0, 7.0),
        ("x", 7.0, 45.0, 7.0),
    ],
)
def test_invalid_coordinates_give_none(coords, caplog):
    with caplog.at_level(logging.WARNING, logger="dbclust"):
        assert geodesic_distance_km(*coords) is None
    # The warning names the faulty coordinates (the point of the fix).
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(msgs) == 1
    assert msgs[0].startswith(f"No distance between ({coords[0]}, {coords[1]})")


def test_valid_distance_logs_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="dbclust"):
        geodesic_distance_km(45.0, 7.0, 46.0, 7.0)
    assert not caplog.records


def test_offset_is_none_when_distance_is_invalid():
    from obspy.core.event import Comment, Origin

    o = Origin(latitude=95.0, longitude=7.0, depth=5000.0)
    o.comments.append(
        Comment(text='{"expectation": {"latitude": 45.0, "longitude": 7.0, "depth": 5.0}}')
    )
    assert nll_ml_expectation_offset(o) is None


def test_quality_update_skips_invalid_coordinates():
    """add_compute_localization_quality used to store inf (and now would
    crash on None**2): an origin with invalid coordinates is skipped."""
    import sqlite3

    from dbclust.inject_spatialite import add_compute_localization_quality

    conn = sqlite3.connect(":memory:")
    cols = (
        "id TEXT, rms REAL, erh REAL, erz REAL, used_phase_count INTEGER, "
        "minimum_distance REAL, median_distance REAL, azimuthal_gap REAL, "
        "secondary_azimuthal_gap REAL, scatter_volume REAL, latitude REAL, "
        "longitude REAL, depth REAL, expectation_latitude REAL, "
        "expectation_longitude REAL, expectation_depth REAL, "
        "nll_epicenters_diff_km REAL, nll_hypocenters_diff_km REAL"
    )
    conn.execute(f"CREATE TABLE origins ({cols})")
    row = (0.2, 1.0, 2.0, 10, 0.1, 0.5, 90.0, 120.0, 5.0)
    conn.execute(
        "INSERT INTO origins VALUES ('ok', ?,?,?,?,?,?,?,?,?, 45.0, 7.0, 5000.0, 45.01, 7.0, 5500.0, NULL, NULL)",
        row,
    )
    # The quality SELECT reads the hypocenter and expectation columns, all set
    # here (the two NULL columns are outputs, not read): the 'bad' row passes
    # the "None in row" guard and reaches geodesic_distance_km with lat 95.
    # Without the None check after it, dloch**2 raises TypeError.
    conn.execute(
        "INSERT INTO origins VALUES ('bad', ?,?,?,?,?,?,?,?,?, 95.0, 7.0, 5000.0, 45.0, 7.0, 5000.0, NULL, NULL)",
        row,
    )
    add_compute_localization_quality(conn)
    got = dict(conn.execute("SELECT id, nll_epicenters_diff_km FROM origins").fetchall())
    assert got["ok"] == pytest.approx(1.11, abs=0.01)
    assert got["bad"] is None
