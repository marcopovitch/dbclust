"""recluster_mega_with_leiden: picks and TT sub-matrix must stay aligned."""
import numpy as np
import dbclust.leiden as L


class _P:
    pass


def test_pick_missing_from_phases_goes_to_noise(monkeypatch):
    a, b, c, orphan = _P(), _P(), _P(), _P()
    phases = [a, b, c]                       # orphan has no row in pseudo_tt
    tt = np.arange(9, dtype=float).reshape(3, 3)
    seen = {}

    def fake_leiden(picks, sub_tt, *args, **kw):
        seen["picks"], seen["shape"] = list(picks), sub_tt.shape
        return [list(picks)], [0.5], []

    monkeypatch.setattr(L, "leiden_cluster", fake_leiden)
    other = [_P()]
    clusters, stab, noise = L.recluster_mega_with_leiden(
        0, [[a, orphan, b, c], other], [1.0, 0.2], [], phases, tt,
        70.0, 5, 0.1, None, 100.0, 0.0,
    )
    assert seen["picks"] == [a, b, c]
    assert seen["shape"] == (3, 3)
    assert noise == [orphan]
    assert clusters == [other, [a, b, c]]
    assert stab == [0.2, 0.5]


def test_all_picks_present_unchanged(monkeypatch):
    a, b = _P(), _P()
    monkeypatch.setattr(L, "leiden_cluster", lambda p, t, *x, **k: ([list(p)], [0.3], [b]))
    clusters, stab, noise = L.recluster_mega_with_leiden(
        0, [[a, b]], [1.0], [], [a, b], np.zeros((2, 2)), 70.0, 5, 0.1, None, 100.0, 0.0,
    )
    assert noise == [b] and clusters == [[a, b]]
