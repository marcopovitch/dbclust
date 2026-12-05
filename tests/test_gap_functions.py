"""M15 (BUG_REPORT_2026-12-05): compute_gap and compute_azimuthal_gap agree;
the secondary gap ignores None azimuths."""
from dbclust.gap import compute_azimuthal_gap
from dbclust.gap import compute_gap
from dbclust.gap import compute_secondary_azimuthal_gap


def test_compute_gap_matches_compute_azimuthal_gap():
    for az in ([10, 100], [10, 100, 200], [0, 90, 180, 270], [5]):
        assert compute_gap(az) == compute_azimuthal_gap(az)
    assert compute_gap([10, None, 100, 200]) == 170


def test_secondary_gap_ignores_none():
    assert compute_secondary_azimuthal_gap([0, None, 90, 180, 270]) == 180
    assert compute_secondary_azimuthal_gap([0, None, 90]) is None
