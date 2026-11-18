from types import SimpleNamespace

from dbclust.localization import NllLoc, parse_nll_status


def _loc(fixed):
    return SimpleNamespace(fixed_depth_km=fixed)


def test_parse_status():
    s = parse_nll_status(
        'WARNING: Localization was REJECTED: max prob location on grid boundary 31, rejecting location.'
    )
    assert s.stat == "REJECTED" and s.boundary == 31
    assert parse_nll_status("INFO: all good") is None
    assert parse_nll_status("ABORTED something").boundary is None


def test_acceptable_only_fixed_depth_31():
    f = NllLoc._boundary_acceptable
    s31 = parse_nll_status("WARNING: x REJECTED boundary 31")
    s30 = parse_nll_status("WARNING: x REJECTED boundary 30")
    assert f(_loc(0.0), s31)
    assert not f(_loc(None), s31)
    assert not f(_loc(0.0), s30)


def test_reasons():
    r = NllLoc._boundary_reason
    for code, txt in [(30, "shallower"), (21, "north"), (10, "west")]:
        s = parse_nll_status(f"WARNING: x REJECTED boundary {code}")
        assert txt in r(_loc(1.0), s)
    assert "deeper" in r(_loc(None), parse_nll_status("WARNING: x REJECTED boundary 31"))
