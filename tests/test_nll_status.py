"""NLLoc failure status parsing, boundary decision, and Pass 0 preloc skip."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from obspy import Catalog

import dbclust.localization as loc
from dbclust.localization import NllLoc, parse_nll_status

# Real stdout format (NonLinLoc GridLib.c: NLLOC "<fileroot>" "<stat>" "<comment>")
REAL_REJECTED = (
    'NLLOC "/tmp/x y/cluster-1.obs" "REJECTED" '
    '"WARNING: max prob location on grid boundary 31, rejecting location."'
)


def _fixed(depth):
    return SimpleNamespace(fixed_depth_km=depth)


def _st(code, stat="REJECTED"):
    return parse_nll_status(f'NLLOC "f" "{stat}" "WARNING: on grid boundary {code}, x"')


def test_parse_real_line():
    s = parse_nll_status(REAL_REJECTED)
    assert (s.stat, s.boundary) == ("REJECTED", 31)
    assert s.message == "max prob location on grid boundary 31, rejecting location."


def test_parse_other_lines():
    assert parse_nll_status('NLLOC "f" "LOCATED" "Location completed."') is None
    assert parse_nll_status("INFO: all good") is None
    s = parse_nll_status("INFO: GetNLLoc_PdfGrid: amp_mag: 1 < 2 f : EVENT IGNORED")
    assert s.stat == "IGNORED" and s.boundary is None
    # a status word in the file name must not win over the real status
    s = parse_nll_status('NLLOC "/tmp/ABORTED/f" "REJECTED" "WARNING: boundary 10"')
    assert (s.stat, s.boundary) == ("REJECTED", 10)


def test_acceptable_only_rejected_fixed_depth_31():
    f = NllLoc._boundary_acceptable
    assert f(_fixed(0.0), _st(31))
    assert not f(_fixed(None), _st(31))
    assert not f(_fixed(0.0), _st(30))
    assert not f(_fixed(0.0), _st(31, stat="ABORTED"))


def test_hints():
    h = NllLoc._boundary_hint
    assert "shallower" in h(_fixed(1.0), _st(30))
    assert "above the grid top" in h(_fixed(None), _st(30))
    assert "deeper" in h(_fixed(None), _st(31))
    assert "north" in h(_fixed(None), _st(21))
    assert "west" in h(_fixed(None), _st(10))
    assert h(_fixed(None), parse_nll_status("x y z ABORTED")) == ""


def test_pass0_failure_does_not_abort_event(tmp_path, monkeypatch):
    """Pass 0 preloc failing must skip the MAD filter and still run pass 1."""
    obs = tmp_path / "cluster.obs"
    obs.write_text("")

    stub = MagicMock()
    stub.double_pass = True
    stub.nll_obs_file = str(obs)
    stub.nll_template = stub.nll_default_template = "tpl.conf"
    stub.quakeml_settings = None
    stub.tmpdir = str(tmp_path)
    stub.hypout = "SAVE_NLLOC_ALL"
    stub.fixed_depth_km = None
    stub.nll_localisation.return_value = Catalog()  # Pass 0 fails

    runs = []

    def fake_run(*args, **kwargs):  # pass 1 reaches NLLoc
        runs.append(args)
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(loc, "safe_subprocess_run", fake_run)

    NllLoc.nll_localisation(stub, str(obs), picks=[])

    assert stub.nll_localisation.call_count == 1
    assert stub.nll_localisation.call_args.kwargs["force_loc_method"] == "GAU_ANALYTIC"
    stub._detect_mad_outliers.assert_not_called()
    assert len(runs) == 1, "pass 1 must run NLLoc after a failed pass 0"
    assert stub._pass0_failed is True, "origins of this event must be flagged"


def test_origin_pass0_failed_flag():
    from obspy.core.event import Comment, Origin

    f = NllLoc._origin_pass0_failed
    assert not f(Origin())
    assert not f(Origin(comments=[Comment(text="free text"), Comment(text='{"scatter_volume": 1}')]))
    assert not f(Origin(comments=[Comment(text="[1, 2]")]))
    assert f(Origin(comments=[Comment(text='{"x": 1}'), Comment(text='{"pass0_failed": true}')]))


def test_wall_names():
    from dbclust.localization import BOUNDARY_NAMES

    assert BOUNDARY_NAMES == {
        10: "west", 11: "east", 20: "south", 21: "north",
        30: "depth_top", 31: "depth_bottom",
    }
    assert parse_nll_status(REAL_REJECTED).wall == "depth_bottom"
    assert parse_nll_status('NLLOC "f" "IGNORED" "no wall"').wall is None
