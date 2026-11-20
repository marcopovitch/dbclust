"""S-P guard on the Leiden -> HDBSCAN fallback TT matrix."""
import numpy as np
from dbclust.clusterize import Clusterize, TT_FAR


class _Ph:
    def __init__(self, sta, phase, t):
        self.network, self.station, self.phase, self.time = "XX", sta, phase, t

    def is_p(self):
        return self.phase == "P"

    def is_s(self):
        return self.phase == "S"


def _dt(ph):
    t = np.array([p.time for p in ph])
    return t[:, None] - t[None, :]


def test_impossible_sp_pushed_apart():
    ph = [_Ph("A", "P", 0.0), _Ph("A", "S", 60.0), _Ph("A", "S", 5.0), _Ph("B", "P", 1.0)]
    tt = np.ones((4, 4))
    Clusterize._push_apart_impossible_sp(tt, ph, _dt(ph), 5.0, 5.5, 3.2, 70)
    assert tt[0, 1] == TT_FAR and tt[1, 0] == TT_FAR  # S-P = 60 s > sp_max
    assert tt[0, 2] == 1.0  # S-P = 5 s plausible
    assert tt[0, 3] == 1.0  # different station


def test_s_before_p_pushed_apart():
    ph = [_Ph("A", "P", 10.0), _Ph("A", "S", 5.0)]
    tt = np.ones((2, 2))
    Clusterize._push_apart_impossible_sp(tt, ph, _dt(ph), 5.0, 5.5, 3.2, 70)
    assert tt[0, 1] == TT_FAR
