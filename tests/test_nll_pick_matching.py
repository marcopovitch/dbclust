"""read_nll_hyp attaches NLLoc arrivals to their original picks as the
patched obspy does (patch/obspy/obspy.io.nlloc.core.py.patch), whatever
obspy is installed. The case: two P picks on one station (origins of two
agencies merged with pick times beyond the merge tolerance)."""
import inspect
import types
import warnings
from pathlib import Path

import obspy.io.nlloc.core as nlloc_core
import pytest
from obspy import UTCDateTime, read_events
from obspy.core.event import Pick, WaveformStreamID

from dbclust.localization import read_nll_hyp

HYP_SRC = Path(nlloc_core.__file__).parent / "tests" / "data" / "nlloc.hyp"
T0 = UTCDateTime("2006-07-15T17:21:00")


def _patched_module():
    """obspy.io.nlloc.core with the repo's patch applied in memory."""
    src = inspect.getsource(nlloc_core)
    if "fabs(pick_.time" not in src:
        old = "if station == wid.station_code and phase == pick_.phase_hint:"
        assert src.count(old) == 1
        src = src.replace(
            old,
            "if station == wid.station_code and phase == pick_.phase_hint "
            "and np.fabs(pick_.time - pick.time) < 1e-3:",
        )
    mod = types.ModuleType("obspy_nlloc_core_patched")
    mod.__file__ = nlloc_core.__file__
    exec(compile(src, nlloc_core.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture
def hyp_two_p(tmp_path):
    """obspy's sample .hyp plus a second HM02 P at 21.33 s (0.70 s later)."""
    lines = HYP_SRC.read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("HM02 "))
    lines.insert(i + 1, lines[i].replace("     20.63 ", "     21.33 ", 1))
    path = tmp_path / "two_p.hyp"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _pick(sta, phase, sec, agency):
    p = Pick(
        time=T0 + sec,
        phase_hint=phase,
        waveform_id=WaveformStreamID(network_code="XX", station_code=sta),
    )
    p.creation_info = {"agency_id": agency}
    return p


def _original_picks():
    # SED's HM02 P first: unpatched obspy attaches both HM02 arrivals to it.
    return [
        _pick("HM02", "P", 21.33, "SED"),
        _pick("HM02", "P", 20.63, "RENASS"),
        _pick("HM04", "P", 20.64, "RENASS"),
        _pick("HM05", "P", 20.64, "RENASS"),
        # HM10 has no original pick (unmatched arrival)
        _pick("HM08", "P", 20.66, "RENASS"),
        _pick("HM08", "S", 20.66, "RENASS"),  # wrong phase, never attached
    ]


def _attachment(cat):
    """Per arrival: (station, phase, picked time, agency or None)."""
    ev = cat[0]
    out = []
    for arr in ev.origins[0].arrivals:
        p = arr.pick_id.get_referred_object()
        agency = p.creation_info.agency_id if p.creation_info else None
        out.append(
            (p.waveform_id.station_code, p.phase_hint, round(p.time - T0, 4), agency,
             arr.time_weight)
        )
    return out


def test_same_attachment_as_patched_obspy(hyp_two_p):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = _patched_module().read_nlloc_hyp(hyp_two_p, picks=_original_picks())
    new = read_nll_hyp(hyp_two_p, _original_picks())

    assert _attachment(new) == _attachment(ref)
    assert [
        (p.waveform_id.station_code, p.phase_hint, round(p.time - T0, 4))
        for p in new[0].picks
    ] == [
        (p.waveform_id.station_code, p.phase_hint, round(p.time - T0, 4))
        for p in ref[0].picks
    ]


def test_each_hm02_arrival_gets_its_own_pick(hyp_two_p):
    att = _attachment(read_nll_hyp(hyp_two_p, _original_picks()))
    hm02 = [a for a in att if a[0] == "HM02"]
    assert [(t, agency) for _, _, t, agency, _ in hm02] == [(20.63, "RENASS"), (21.33, "SED")]
    # HM10 has no original pick: the pick built from the .hyp line is kept
    hm10 = [a for a in att if a[0] == "HM10"]
    assert hm10 == [("HM10", "P", 20.66, None, hm10[0][4])]


def test_original_pick_objects_are_attached(hyp_two_p):
    picks = _original_picks()
    ev = read_nll_hyp(hyp_two_p, picks)[0]
    ids = {p.resource_id.id for p in picks}
    attached = [a.pick_id.id for a in ev.origins[0].arrivals]
    assert sum(i in ids for i in attached) == 5  # all but HM10
    assert all(a.pick_id.get_referred_object() in ev.picks for a in ev.origins[0].arrivals)


def test_no_picks_reads_like_obspy(hyp_two_p):
    new = read_nll_hyp(hyp_two_p, None)
    ref = read_events(hyp_two_p)
    assert _attachment(new) == _attachment(ref)


def test_unpatched_obspy_shows_the_bug(hyp_two_p):
    """Documents why read_nll_hyp exists (skipped on a patched obspy)."""
    if "fabs(pick_.time" in inspect.getsource(nlloc_core):
        pytest.skip("installed obspy is patched")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = read_events(hyp_two_p, picks=_original_picks())
    hm02 = [a for a in _attachment(cat) if a[0] == "HM02"]
    assert {(t, agency) for _, _, t, agency, _ in hm02} == {(21.33, "SED")}


# --- empty or truncated .hyp (audit 2026-12-12, #5) ----------------------------


@pytest.mark.parametrize("content", ["", "garbage\n"], ids=["empty", "no_NLLOC_line"])
def test_empty_hyp_is_a_failed_localization(tmp_path, content):
    from dbclust.localization import NllLoc

    hyp = tmp_path / "last.hyp"
    hyp.write_text(content)
    # Was an empty Catalog, then IndexError on cat.events[0] in the caller.
    assert NllLoc._load_nll_event(None, str(hyp), str(tmp_path), [], "stdout") is None


def test_valid_hyp_still_read(tmp_path):
    from dbclust.localization import NllLoc

    hyp = tmp_path / "last.hyp"
    hyp.write_text(HYP_SRC.read_text())
    cat = NllLoc._load_nll_event(None, str(hyp), str(tmp_path), [], "stdout")
    assert len(cat.events) == 1
