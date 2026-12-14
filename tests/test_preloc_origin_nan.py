"""A NaN PyOcto residual no longer discards the event (audit 2026-12-12).

make_preloc_origin built the preliminary origin with the raw residuals:
obspy refuses a NaN time_residual or standard_error (ValueError), and the
exception lost the event ("Unexpected localization error" in the logs).
"""

import math

import pytest

from dbclust.localization import make_preloc_origin


def _write_inputs(tmp_path, residuals):
    vel = tmp_path / "preloc.vel"
    vel.write_text(
        "header\nheader\n2014-07-09T10:00:00.000000Z\n45.5\n6.0\n8000.0\n0.0\nhaslach\n"
    )
    stations = ["FR.STA1.00.HHZ", "FR.STA2.00.HHZ", "FR.STA3.00.HHZ"]
    picks = tmp_path / "picks.csv"
    picks.write_text(
        "station,phase,time,residual\n"
        + "".join(
            f"{sta},P,2014-07-09T10:00:0{i + 2}.000000Z,{res}\n"
            for i, (sta, res) in enumerate(zip(stations, residuals))
        )
    )
    sta = tmp_path / "sta.csv"
    sta.write_text(
        "id,latitude,longitude,elevation\n"
        + "".join(
            f"{s},{45.6 + 0.1 * i},{6.1 + 0.1 * i},100\n" for i, s in enumerate(stations)
        )
    )
    return str(vel), str(picks), str(sta)


def test_finite_residuals_unchanged(tmp_path):
    origin, picks = make_preloc_origin(*_write_inputs(tmp_path, [0.1, -0.2, 0.2]), None)
    assert len(picks) == 3
    assert [a.time_residual for a in origin.arrivals] == [0.1, -0.2, 0.2]
    assert origin.quality.standard_error == pytest.approx(0.173, abs=1e-3)


def test_nan_residual_becomes_unknown(tmp_path):
    origin, picks = make_preloc_origin(*_write_inputs(tmp_path, [0.3, "nan", -0.4]), None)
    assert len(picks) == 3
    assert [a.time_residual for a in origin.arrivals] == [0.3, None, -0.4]
    # RMS of the finite residuals only: sqrt((0.09 + 0.16) / 2)
    assert origin.quality.standard_error == pytest.approx(math.sqrt(0.125), abs=1e-3)


def test_all_residuals_nan_leave_rms_unset(tmp_path):
    origin, picks = make_preloc_origin(*_write_inputs(tmp_path, ["nan", "", "inf"]), None)
    assert len(picks) == 3
    assert all(a.time_residual is None for a in origin.arrivals)
    assert origin.quality.standard_error is None
    assert origin.quality.minimum_distance is not None
