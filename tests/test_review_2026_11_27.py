"""Regression tests for PLAN_CORRECTIF_review_2026-11-27.md."""
import logging
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core.event import Arrival, Event, Origin, OriginQuality, Pick, WaveformStreamID

import dbclust.localization as loc
from dbclust.localization import NllLoc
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


# --- A5: NLL filters tolerate arrivals with None fields ----------------------------


def _pick(sta, dt, mode="automatic"):
    return Pick(
        time=T0 + dt, phase_hint="P", evaluation_mode=mode,
        waveform_id=WaveformStreamID(network_code="FR", station_code=sta),
    )


def _arrival(pick, residual=0.1, weight=1.0):
    return Arrival(pick_id=pick.resource_id, phase="P",
                   time_residual=residual, time_weight=weight)


def _event(picks, arrivals):
    origin = Origin(time=T0, latitude=48.0, longitude=7.0,
                    arrivals=arrivals, quality=OriginQuality())
    ev = Event(picks=picks, origins=[origin])
    ev.preferred_origin_id = origin.resource_id
    return ev


def test_mad_outlier_filter_ignores_none_time_weight():
    picks = [_pick(f"S{i}", i) for i in range(6)]
    weights = [1.0, 0.9, 1.1, 1.0, 0.05, None]
    ev = _event(picks, [_arrival(p, weight=w) for p, w in zip(picks, weights)])
    stub = SimpleNamespace(
        enable_time_weight_outlier_filter=True, keep_manual_picks=False,
        time_weight_outlier_min_picks=3, time_weight_outlier_mad_factor=3.0,
        time_weight_outlier_absolute_threshold=None,
    )

    out = NllLoc._detect_mad_outliers(stub, ev, ev.preferred_origin())

    assert [a.time_weight for a in out] == [0.05]


def _cleanup_stub():
    return SimpleNamespace(
        _detect_mad_outliers=lambda event, origin: [],
        keep_manual_picks=False, P_time_residual_threshold=1.0,
        S_time_residual_threshold=1.5, use_deactivated_arrivals=False,
        dist_km_cutoff=None,
    )


def test_cleanup_pick_phase_tolerates_none_residual_and_weight():
    picks = [_pick("S0", 0), _pick("S1", 1), _pick("S2", 2)]
    arrivals = [
        _arrival(picks[0], residual=None),
        _arrival(picks[1], weight=None),
        _arrival(picks[2]),
    ]
    ev = _event(picks, arrivals)

    NllLoc.cleanup_pick_phase(_cleanup_stub(), ev)

    assert len(ev.preferred_origin().arrivals) == 3  # nothing judged, nothing dropped


def test_cleanup_pick_phase_duplicates_with_missing_pick_or_residual():
    keep, drop = _pick("S0", 0.0), _pick("S0", 0.5)  # same station, same phase
    orphan = Arrival(pick_id=Pick().resource_id, phase="P", time_residual=0.1, time_weight=1.0)
    arrivals = [_arrival(keep, residual=0.2), _arrival(drop, residual=None), orphan]
    ev = _event([keep, drop], arrivals)

    NllLoc.cleanup_pick_phase(_cleanup_stub(), ev)

    assert ev.picks == [keep]  # the arrival without residual is the one removed


# --- A1: NLL tmp dir removed when the NLLoc call raises -----------------------------


def test_nll_tmp_dir_removed_when_nlloc_cannot_start(tmp_path, monkeypatch):
    obs = tmp_path / "cluster.obs"
    obs.write_text("")
    nll_tmp = tmp_path / "nll"
    nll_tmp.mkdir()

    stub = MagicMock()
    stub.double_pass = False
    stub.nll_template = stub.nll_default_template = "tpl.conf"
    stub.quakeml_settings = None
    stub.tmpdir = str(nll_tmp)
    stub.hypout = "SAVE_NLLOC_ALL"
    stub.fixed_depth_km = None
    stub.cleanup_tmp_on_error = True
    stub.nll_bin = "/nonexistent/NLLoc"

    def no_binary(*args, **kwargs):
        raise FileNotFoundError("/nonexistent/NLLoc")

    monkeypatch.setattr(loc, "safe_subprocess_run", no_binary)

    with pytest.raises(FileNotFoundError):
        NllLoc.nll_localisation(stub, str(obs), picks=[])

    assert list(nll_tmp.iterdir()) == []


# --- A2: executor cleanup runs even when result collection fails -------------------


def test_executor_run_cleans_up_on_exception(tmp_path):
    from test_executor_checkpoint import FakeExecutor, make_cfg  # tests/ is on sys.path

    calls = []

    class Failing(FakeExecutor):
        def wait_for_results(self, futures):
            raise RuntimeError("collection failed")
            yield  # pragma: no cover

        def cleanup(self):
            calls.append("cleanup")

    ex = Failing(make_cfg(tmp_path, n_partitions=2), outcomes={0: True, 1: True})

    with pytest.raises(RuntimeError, match="collection failed"):
        ex.run()

    assert calls == ["cleanup"]


# --- A6: an origin without coordinates skips the event, not the whole file ---------


def test_inject_event_rejects_origin_without_coordinates():
    from dbclust.inject_spatialite import inject_event

    origin = Origin(time=T0, latitude=None, longitude=None, quality=OriginQuality())
    ev = Event(origins=[origin])
    ev.preferred_origin_id = origin.resource_id

    with pytest.raises(ValueError, match="no coordinates"):
        inject_event(sqlite3.connect(":memory:"), ev, quakeml="")


# --- cleanup_pick_phase keeps the duplicate with the smallest |residual| -----------


@pytest.mark.parametrize(
    "r_keep, r_drop",
    # all below the 1 s P threshold, so they reach the duplicate detection
    [(0.1, -0.8), (-0.2, -0.9), (0.3, 0.6), (-0.1, 0.4)],
)
def test_cleanup_pick_phase_keeps_smallest_absolute_residual(r_keep, r_drop):
    keep, drop = _pick("S0", 0.0), _pick("S0", 0.5)  # same station, same phase
    arrivals = [_arrival(drop, residual=r_drop), _arrival(keep, residual=r_keep)]
    ev = _event([keep, drop], arrivals)

    NllLoc.cleanup_pick_phase(_cleanup_stub(), ev)

    assert ev.picks == [keep]


# --- injectdb CLI: --add-silence-score wiring matches the function signature ------


def test_injectdb_cli_add_silence_score_call_matches_signature(tmp_path, monkeypatch):
    import inspect
    import sys

    import dbclust.inject_spatialite as inj

    real = inj.add_silence_score
    calls = []

    def checked(*args, **kwargs):
        inspect.signature(real).bind(*args, **kwargs)  # TypeError on a bad call
        calls.append((args, kwargs))

    csv = tmp_path / "s.csv"
    csv.write_text("origin_id,score\n")
    db = tmp_path / "e.db"
    sqlite3.connect(db).close()
    monkeypatch.setattr(inj, "add_silence_score", checked)
    monkeypatch.setattr(
        sys, "argv", ["injectdb", "-d", str(db), "--add-silence-score", str(csv)]
    )

    inj.main()

    assert len(calls) == 1


# --- residual MAD filter / format_origin robustness --------------------------------


def test_residual_filter_ignores_nan_residuals():
    picks = [_pick(f"S{i}", i) for i in range(8)]
    resid = [0.1, -0.1, 0.2, 0.0, 0.1, float("nan"), 5.0, -0.2]
    # obspy's Arrival rejects NaN, so use plain objects (e.g. foreign origins)
    arrs = [
        SimpleNamespace(pick_id=p.resource_id, phase="P", time_residual=r, time_weight=1.0)
        for p, r in zip(picks, resid)
    ]
    ev = Event(picks=picks)
    origin = SimpleNamespace(arrivals=arrs)
    stub = SimpleNamespace(
        enable_residual_outlier_filter=True, keep_manual_picks=False,
        residual_outlier_min_picks=3, residual_outlier_mad_factor=3.0,
        residual_outlier_abs_floor_s=2.0,
    )

    out = NllLoc._detect_residual_outliers(stub, ev, origin)

    assert [a.time_residual for a in out] == [5.0]


def test_format_origin_tolerates_none_time_weight():
    picks = [_pick("S0", 0), _pick("S1", 1)]
    arr = [_arrival(picks[0], weight=1.0), _arrival(picks[1], weight=None)]
    for a, az in zip(arr, (10.0, 200.0)):
        a.azimuth = az
    ev = _event(picks, arr)
    origin = ev.preferred_origin()
    origin.depth = 5000.0

    assert isinstance(loc.format_origin(origin, "x"), str)


# --- silence score / readable ids / SQL: arrivals without time_weight --------------


def test_make_readable_id_origin_without_time_raises_clear_error():
    from obspy.core.event import Catalog

    from dbclust.quakeml import make_readable_id

    ev = _event([], [])
    ev.preferred_origin().time = None

    with pytest.raises(ValueError, match="no time"):
        make_readable_id(Catalog(events=[ev]), "p", "smi:x")


# --- A4: relocation.*_uncertainty — warning in dbclust, honored by relocate ----------

_UNSET = {"force_uncertainty": False, "P_uncertainty": None, "S_uncertainty": None}
_FORCED = {"force_uncertainty": True, "P_uncertainty": 0.05, "S_uncertainty": 0.1}


@pytest.mark.parametrize(
    "fields, config_type, warns",
    [
        (_UNSET, "std", False),
        (_FORCED, "std", True),
        ({**_UNSET, "P_uncertainty": 0.05}, "std", True),
        (_FORCED, "reloc", False),  # relocate applies them
    ],
)
def test_warn_ignored_relocation_uncertainty(fields, config_type, warns):
    from dbclust.config import warn_ignored_relocation_uncertainty

    assert warn_ignored_relocation_uncertainty(SimpleNamespace(**fields), config_type) is warns
    assert warn_ignored_relocation_uncertainty(None, config_type) is False


@pytest.mark.parametrize(
    "yaml_fields, cli, expected",
    [
        (_FORCED, None, (True, 0.05, 0.1)),  # YAML kept without the flag
        (_UNSET, None, (False, None, None)),
        (_FORCED, [0.2, 0.4], (True, 0.2, 0.4)),  # flag overrides YAML
        (_UNSET, [0.2, 0.4], (True, 0.2, 0.4)),
    ],
)
def test_relocate_force_uncertainty_yaml_and_cli(yaml_fields, cli, expected):
    from dbclust.reprocess_event import apply_force_uncertainty

    reloc = SimpleNamespace(**yaml_fields)
    apply_force_uncertainty(reloc, cli)

    assert (reloc.force_uncertainty, reloc.P_uncertainty, reloc.S_uncertainty) == expected


def test_relocate_force_uncertainty_without_values_is_rejected():
    from dbclust.reprocess_event import apply_force_uncertainty

    with pytest.raises(ValueError, match="force_uncertainty"):
        apply_force_uncertainty(SimpleNamespace(**{**_UNSET, "force_uncertainty": True}))


# --- S8: GT5 scores ignore arrivals without azimuth/distance -----------------------


def _gt5_origin(az_dist):
    picks = [_pick(f"S{i}", i) for i in range(len(az_dist))]
    arrivals = [
        Arrival(pick_id=p.resource_id, phase="P", time_weight=1.0, azimuth=az, distance=d)
        for p, (az, d) in zip(picks, az_dist)
    ]
    ev = _event(picks, arrivals)  # keeps picks referable
    return ev, ev.preferred_origin()


@pytest.mark.parametrize("fn_name", ["compute_gt5_score_obspy", "compute_gallacher_gt5_score_obspy"])
def test_gt5_scores_skip_none_azimuth_and_distance(fn_name):
    import dbclust.gt5 as gt5

    _ev, origin = _gt5_origin([(0.0, 0.5), (90.0, 0.5), (180.0, 0.5), (270.0, 0.5), (None, 0.5), (45.0, None)])
    ok, details = getattr(gt5, fn_name)(origin)

    assert isinstance(ok, bool) and isinstance(details, dict)
    assert "error" not in details


def test_gt5_score_too_few_stations_returns_tuple():
    from dbclust.gt5 import compute_gt5_score_obspy

    _ev, origin = _gt5_origin([(10.0, 0.5), (None, 0.5)])
    assert compute_gt5_score_obspy(origin) == (False, {"error": "Not enough stations for evaluation"})


# --- S5: config validation raises clear ValueErrors ---------------------------------


@pytest.mark.parametrize("n_workers", [0, -2])
def test_parallel_config_rejects_non_positive_n_workers(n_workers):
    from dbclust.config import LocalExecConfig

    with pytest.raises(ValueError, match="n_workers"):
        LocalExecConfig(n_workers=n_workers)


def test_parallel_config_null_n_workers_is_cpu_count():
    import os

    from dbclust.config import LocalExecConfig

    assert LocalExecConfig(n_workers=None).n_workers == os.cpu_count()


@pytest.mark.parametrize("start, end", [("2014-07-09", "2014-07-09"), ("2014-07-10", "2014-07-09")])
def test_time_partitions_empty_range_raises(start, end):
    from dbclust.config import TimeConfig

    pick_cfg = SimpleNamespace(start=start, end=end)
    with pytest.raises(ValueError, match="Empty time range"):
        TimeConfig(time_window=5, overlap_window=8).get_time_partitions(pick_cfg)


@pytest.mark.parametrize(
    "windows, match",
    [
        ([{"time_window": None}], "regex"),
        ([{"time_window": "2014-01-01", "regex": []}], "invalid time_window"),
    ],
)
def test_rename_config_invalid_time_windows_raise(windows, match):
    from dbclust.config import RenameConfig

    with pytest.raises(ValueError, match=match):
        RenameConfig(time_windows=windows)


# --- S4: shared task-result book-keeping (CSV row, checkpoint) ---------------------


def test_record_task_result_resume_offset(tmp_path):
    import csv
    from datetime import datetime

    from test_executor_checkpoint import FakeExecutor, make_cfg

    ex = FakeExecutor(make_cfg(tmp_path, n_partitions=4), outcomes={})
    ex._init_csv()
    results = []

    ex._record_task_result(
        2, {"ok": 1}, 3.0, None, results,
        partition_map={2: ("s", "e")}, run_completed=1, run_total=2,
        processing_start=datetime.now(), done_offset=2,
    )
    ex._record_task_result(
        3, None, 1.0, None, results,  # crashed task: not checkpointed
        partition_map={}, run_completed=2, run_total=2,
        processing_start=datetime.now(), done_offset=2,
    )

    with open(ex.profile_csv_path) as f:
        rows = list(csv.DictReader(f))
    assert [(r["completed_count"], r["total_tasks"], r["progress_pct"]) for r in rows] == [
        ("3", "4", "75.0"), ("4", "4", "100.0")
    ]
    assert results == [{"ok": 1}, None]
    assert ex._load_completed() == {2}
