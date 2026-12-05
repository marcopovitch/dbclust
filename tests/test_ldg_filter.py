"""U7 (BUG_REPORT_2026-12-05): the LDG P/S filter works per (event, station),
not across events."""
from dbclust.ldg import filter_LDG_P_S


def _l(event_id, station_id, phase_type):
    return {"event_id": event_id, "station_id": station_id, "phase_type": phase_type}


def test_generic_phase_dropped_only_when_doubled_in_same_event():
    lines = [
        _l("e1", "FR.A", "Pg"),
        _l("e1", "FR.A", "P"),   # doubled by Pg in e1: dropped
        _l("e1", "FR.A", "Sn"),
        _l("e1", "FR.A", "S"),   # doubled by Sn in e1: dropped
        _l("e2", "FR.A", "P"),   # e2 has no Pn/Pg at FR.A: kept (the old
                                 # filter dropped it because of e1's Pg)
        _l("e2", "FR.A", "S"),   # doubled by the Sg of e2 below: dropped
        _l("e1", "FR.B", "P"),   # other station: kept
        _l("e2", "FR.A", "Sg"),
    ]
    kept = filter_LDG_P_S(lines)
    assert kept == [
        _l("e1", "FR.A", "Pg"),
        _l("e1", "FR.A", "Sn"),
        _l("e2", "FR.A", "P"),
        _l("e1", "FR.B", "P"),
        _l("e2", "FR.A", "Sg"),
    ]
