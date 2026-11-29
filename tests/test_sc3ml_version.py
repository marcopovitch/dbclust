"""modify_sc3ml_version: shared, sed-free SC3ML 0.12 -> 0.11 downgrade."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from obspy import UTCDateTime
from obspy.core.event import Catalog, Event, Origin

from Utils.sc3ml_version import NEW_NS, OLD_NS, modify_sc3ml_version

REPO = Path(__file__).resolve().parent.parent


def test_rewrites_namespace_and_version(tmp_path):
    f = tmp_path / "a.sc3ml"
    f.write_text(f'<seiscomp xmlns="{OLD_NS}" version="0.12">\n<x version="0.12"/>\n</seiscomp>\n')
    modify_sc3ml_version(str(f))
    out = f.read_text()
    assert OLD_NS not in out and NEW_NS in out
    assert 'version="0.12"' not in out and out.count('version="0.11"') == 2


def test_other_content_untouched_and_crlf_preserved(tmp_path):
    f = tmp_path / "a.sc3ml"
    f.write_bytes(b'<a version="0.12">\r\n  <b version="1.12"/>\r\n</a>\r\n')
    modify_sc3ml_version(str(f))
    assert f.read_bytes() == b'<a version="0.11">\r\n  <b version="1.12"/>\r\n</a>\r\n'


def test_idempotent(tmp_path):
    f = tmp_path / "a.sc3ml"
    f.write_text(f'<s xmlns="{OLD_NS}" version="0.12"/>')
    modify_sc3ml_version(str(f))
    once = f.read_text()
    modify_sc3ml_version(str(f))
    assert f.read_text() == once


def test_no_temp_file_left(tmp_path):
    f = tmp_path / "a.sc3ml"
    f.write_text('version="0.12"')
    modify_sc3ml_version(str(f))
    assert os.listdir(tmp_path) == ["a.sc3ml"]


def test_missing_file_raises_and_leaves_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        modify_sc3ml_version(str(tmp_path / "nope.sc3ml"))
    assert os.listdir(tmp_path) == []  # old sed version failed silently


def test_real_obspy_sc3ml_file(tmp_path):
    cat = Catalog(events=[Event(origins=[Origin(
        time=UTCDateTime(2024, 1, 1), latitude=48.0, longitude=7.0, depth=5000.0)])])
    f = tmp_path / "e.sc3ml"
    cat.write(str(f), format="SC3ML")
    before = f.read_text()
    modify_sc3ml_version(str(f))
    after = f.read_text()
    if "seiscomp3-schema/0.12" in before:
        assert "seiscomp3-schema/0.11" in after and "seiscomp3-schema/0.12" not in after
    else:  # obspy wrote another version: file must be left semantically intact
        assert after == before


@pytest.mark.parametrize("script", ["split_qml.py", "qml_extract_events_from_csv.py"])
def test_scripts_import_as_package(script):
    mod = "Utils." + script[:-3]
    r = subprocess.run(
        [sys.executable, "-c", f"import {mod} as m; assert m.modify_sc3ml_version"],
        cwd=REPO, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("script", ["split_qml.py", "qml_extract_events_from_csv.py"])
def test_scripts_run_standalone(script):
    # script mode: sys.path[0] is Utils/, exercises the fallback import
    r = subprocess.run(
        [sys.executable, str(REPO / "Utils" / script), "-h"],
        cwd="/", capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "usage" in r.stdout.lower()
