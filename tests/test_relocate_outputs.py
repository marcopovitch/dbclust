"""relocate never overwrites its own outputs (audit 2026-12-12, #9).

- --dir with -o: every event wrote the same file (last one won): refused.
- --dir, two inputs with the same file name whose events fall in the same
  month: same <YYYY>/<MM>/<name>.qml, silently overwritten (or written
  concurrently). Duplicate input names (case ignored) are now refused
  before anything is relocated: names only, no file read.
"""

import os
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from obspy import Catalog
from obspy import UTCDateTime
from obspy.core.event import Event
from obspy.core.event import Origin

import dbclust.reprocess_event as reprocess
from dbclust.reprocess_event import DuplicateInputNames
from dbclust.reprocess_event import duplicate_input_names
from dbclust.reprocess_event import output_location
from dbclust.reprocess_event import parse_arguments


def test_dir_with_output_is_refused(capsys):
    with pytest.raises(SystemExit) as exc:
        parse_arguments(["-c", "cfg.yml", "--dir", "qml/", "-o", "all.qml"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "cannot be used with --dir" in err and "--output-dir" in err


def test_output_and_output_dir_are_exclusive(capsys):
    with pytest.raises(SystemExit):
        parse_arguments(["-c", "cfg.yml", "--event", "ev.qml", "-o", "x.qml", "--output-dir", "d"])
    assert "mutually exclusive" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["-c", "cfg.yml", "--dir", "qml/"],
    ["-c", "cfg.yml", "--event", "ev.qml", "-o", "out.qml"],
    ["-c", "cfg.yml", "--dir", "qml/", "--output-dir", "reloc"],
    ["-c", "cfg.yml", "--event", "ev.qml", "--output-dir", "reloc"],
])
def test_other_combinations_still_accepted(argv):
    parse_arguments(argv)


def test_output_location():
    t = UTCDateTime("2021-03-05T10:00:00")
    assert output_location("qml/a/ev1.qml", t, None, "QUAKEML") == (
        os.path.join("2021", "03", "ev1.quakeml"), os.path.join("2021", "03"), "ev1")
    assert output_location("qml/a/ev1.qml", t, "out/x.qml", "QUAKEML") == (
        "out/x.qml", "out", "x")
    assert output_location("qml/a/ev1.qml", t, None, "QUAKEML", "reloc") == (
        os.path.join("reloc", "2021", "03", "ev1.quakeml"), os.path.join("reloc", "2021", "03"), "ev1")


def test_duplicate_input_names_case_ignored():
    files = ["qml/a/ev1.qml", "qml/b/EV1.qml", "qml/c/ev2.qml", "qml/d/ev1.qml"]
    assert duplicate_input_names(files) == {
        "ev1.qml": ["qml/a/ev1.qml", "qml/b/EV1.qml", "qml/d/ev1.qml"],
    }
    assert duplicate_input_names(["qml/a/ev1.qml", "qml/a/ev2.qml"]) == {}


# --- process_directory end to end, NLLoc replaced by an identity locator -----


@dataclass
class _QuakeML:
    model_id: str = None


def _write_event(path, time):
    origin = Origin(time=UTCDateTime(time), latitude=48.0, longitude=7.0, depth=5000.0)
    event = Event(origins=[origin])
    event.preferred_origin_id = origin.resource_id
    path.parent.mkdir(parents=True, exist_ok=True)
    Catalog([event]).write(str(path), format="QUAKEML")


@pytest.fixture
def fake_relocation(monkeypatch):
    class FakeLocator:
        scat_file = None

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(reprocess, "NllLoc", FakeLocator)
    monkeypatch.setattr(
        reprocess, "reloc_fdsn_event",
        lambda locator, event, zone_name: Catalog([event.copy()]),
    )


def _cfg_args(tmp_path):
    cfg = SimpleNamespace(
        nll=MagicMock(loc_method="EDT_OT_WT"),
        relocation=MagicMock(),
        quakeml=_QuakeML(),
        zones=SimpleNamespace(find_zone=lambda lat, lon: ({"name": "z"}, None)),
        file=SimpleNamespace(tmp_path=str(tmp_path)),
    )
    args = SimpleNamespace(zone_name=None, relabel=False, fixed_depth=None, output_name=None)
    return cfg, args


def test_duplicate_names_refused_before_relocating(tmp_path, monkeypatch):
    qml = tmp_path / "qml"
    _write_event(qml / "a" / "ev1.qml", "2021-11-03T10:00:00")
    _write_event(qml / "b" / "ev1.qml", "2021-12-20T10:00:00")  # other month: refused too
    _write_event(qml / "c" / "ev2.qml", "2021-11-01T10:00:00")
    relocated = []

    class SpyLocator:
        def __init__(self, *args, **kwargs):
            relocated.append(1)

    monkeypatch.setattr(reprocess, "NllLoc", SpyLocator)
    monkeypatch.chdir(tmp_path)
    cfg, args = _cfg_args(tmp_path)

    with pytest.raises(DuplicateInputNames) as exc:
        reprocess.process_directory(str(qml), cfg, args, "QUAKEML", max_workers=4)

    assert list(exc.value.duplicates) == ["ev1.qml"]
    assert relocated == []
    assert not (tmp_path / "2021").exists()


def test_unique_names_all_written(tmp_path, monkeypatch, fake_relocation):
    qml = tmp_path / "qml"
    _write_event(qml / "a" / "ev1.qml", "2021-11-03T10:00:00")
    _write_event(qml / "b" / "ev2.qml", "2021-11-20T10:00:00")
    _write_event(qml / "c" / "ev3.qml", "2021-12-01T10:00:00")
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.chdir(out)
    cfg, args = _cfg_args(tmp_path)

    df = reprocess.process_directory(str(qml), cfg, args, "QUAKEML", max_workers=4)

    assert list(df["status"]) == ["OK"] * 3
    assert (out / "2021" / "11" / "ev1.quakeml").exists()
    assert (out / "2021" / "11" / "ev2.quakeml").exists()
    assert (out / "2021" / "12" / "ev3.quakeml").exists()


def test_output_dir_root(tmp_path, monkeypatch, fake_relocation):
    qml = tmp_path / "qml"
    _write_event(qml / "a" / "ev1.qml", "2021-11-03T10:00:00")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    cfg, args = _cfg_args(tmp_path)
    args.output_dir = str(tmp_path / "reloc")

    df = reprocess.process_directory(str(qml), cfg, args, "QUAKEML", max_workers=1)

    assert list(df["status"]) == ["OK"]
    assert (tmp_path / "reloc" / "2021" / "11" / "ev1.quakeml").exists()
    assert not any(cwd.iterdir())
