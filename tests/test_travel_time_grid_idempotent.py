#!/usr/bin/env python3
"""The velocity-model grid file must be built at most once (idempotent).

Every worker process rebuilds the DBClust config, hence calls
PyoctoConfig.create_travel_time_grid_file. Before this guard, each of them
rewrote the shared vmodels/<model> file at startup; on the cluster filesystem
the PyOcto C++ reader then hit a transient file and raised
"Cannot open velocity model file" / "nx and nz must be positive".

The method only uses its arguments (not self), so it is exercised with
self=None.
"""
import os

import pytest

pytest.importorskip("pyrocko")  # create_model needs pyrocko's eikonal solver

from dbclust.config import PyoctoConfig, VelocityModel

VMODEL = VelocityModel(
    depth=[0.0, 1.0],
    vp=[2.0, 3.0],
    vs=[1.0, 1.5],
    tolerance=0.5,
    grid_spacing_km=1,
    max_horizontal_dist_km=10,
    max_vertical_dist_km=5,
)
# nx = int(10/1) + 1 = 11, nz = int(5/1) + 1 = 6
EXPECTED_SIZE = 16 + 2 * 11 * 6 * 8


def _build(path):
    return PyoctoConfig.create_travel_time_grid_file(None, VMODEL, str(path))


def test_first_build_writes_complete_file(tmp_path):
    f = tmp_path / "rittershoffen"
    _build(f)
    assert f.stat().st_size == EXPECTED_SIZE


def test_second_build_skips_existing_file(tmp_path):
    f = tmp_path / "rittershoffen"
    _build(f)

    # A sentinel byte: if the file were regenerated, its size/mtime would change
    # and a value planted at offset 16 would be overwritten.
    with open(f, "r+b") as fh:
        fh.seek(16)
        fh.write(b"\xaa\xbb")
    mtime = f.stat().st_mtime_ns  # after our own write
    _build(f)
    assert f.stat().st_mtime_ns == mtime
    with open(f, "rb") as fh:
        fh.seek(16)
        assert fh.read(2) == b"\xaa\xbb"


def test_wrong_size_triggers_rebuild(tmp_path):
    f = tmp_path / "rittershoffen"
    _build(f)
    with open(f, "r+b") as fh:
        fh.truncate(10)  # simulate a truncated/partial file
    _build(f)
    assert f.stat().st_size == EXPECTED_SIZE
