import sqlite3

import pytest

from Utils.nll_station_delays import BEGIN_MARKER
from Utils.nll_station_delays import END_MARKER
from Utils.nll_station_delays import main
from Utils.nll_station_delays import nll_delay
from Utils.nll_station_delays import read_locdelays
from Utils.nll_station_delays import read_phase_ids
from Utils.nll_station_delays import strip_delays


def make_db(path, rows):
    """rows: (origin_id, origin_time, preferred, quality, model, station, phase, weight, residual)."""
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE origins (id TEXT, time TIMESTAMP, preferred BOOLEAN, quality TEXT, earth_model_id TEXT);
        CREATE TABLE picks (id TEXT, station_name TEXT);
        CREATE TABLE arrivals (id TEXT, origin_id TEXT, pick_id TEXT, name TEXT,
                               time_weight DOUBLE, time_residual DOUBLE);
        """
    )
    origins = {}
    for i, (oid, otime, pref, qual, model, sta, ph, w, res) in enumerate(rows):
        origins[oid] = (oid, otime, pref, qual, model)
        con.execute("INSERT INTO picks VALUES (?, ?)", (f"p{i}", sta))
        con.execute("INSERT INTO arrivals VALUES (?, ?, ?, ?, ?, ?)", (f"a{i}", oid, f"p{i}", ph, w, res))
    con.executemany("INSERT INTO origins VALUES (?, ?, ?, ?, ?)", origins.values())
    con.commit()
    con.close()


TEMPLATE = """CONTROL 1 54321
LOCDELAY OLD P 5 0.500
#LOCDELAY NEGI P 1 0.04
LOCGAU2 0.01 0.05 2.0
"""


@pytest.fixture
def db(tmp_path):
    rows = []
    # STA1 P: residuals 0.1, 0.2, 0.3 on good origins -> median 0.2
    for k, r in enumerate([0.1, 0.2, 0.3]):
        rows.append((f"o{k}", "2024-05-07 10:00:00", 1, "A", "ritt", "1K.STA1", "P", 1.0, r))
    # STA1 S: only 2 readings -> below min_n=3
    rows.append(("o0", "2024-05-07 10:00:00", 1, "A", "ritt", "1K.STA1", "S", 1.0, 0.4))
    rows.append(("o1", "2024-05-07 10:00:00", 1, "A", "ritt", "1K.STA1", "S", 1.0, 0.4))
    # Excluded arrivals: zero weight, non preferred, other day, other model, quality D
    rows.append(("o0", "2024-05-07 10:00:00", 1, "A", "ritt", "1K.STA1", "P", 0.0, 9.0))
    rows.append(("x1", "2024-05-07 10:00:00", 0, "A", "ritt", "1K.STA1", "P", 1.0, 9.0))
    rows.append(("x2", "2024-05-08 10:00:00", 1, "A", "ritt", "1K.STA1", "P", 1.0, 9.0))
    rows.append(("x3", "2024-05-07 10:00:00", 1, "A", "other", "1K.STA1", "P", 1.0, 9.0))
    rows.append(("x4", "2024-05-07 10:00:00", 1, "D", "ritt", "1K.STA1", "P", 1.0, 9.0))
    path = tmp_path / "dbclust.db"
    make_db(path, rows)
    return path


def run(tmp_path, db, *extra):
    tpl = tmp_path / "tpl.conf"
    tpl.write_text(TEMPLATE)
    out = tmp_path / "out.conf"
    argv = [
        "--db", str(db), "--start", "2024-05-07", "--end", "2024-05-08",
        "--earth-model", "ritt", "--quality", "A", "B", "C", "--min-n", "3",
        "--template", str(tpl), "--output", str(out), *extra,
    ]
    assert main(argv) == 0
    return out


def test_filters_and_median(tmp_path, db):
    out = run(tmp_path, db)
    delays = read_locdelays(out)
    # Only the 3 good STA1 P arrivals count; the network prefix is dropped.
    assert delays == {("STA1", "P"): pytest.approx(0.2)}
    text = out.read_text()
    # The old active LOCDELAY is removed, the commented one and other lines kept.
    assert "LOCDELAY OLD" not in text
    assert "#LOCDELAY NEGI P 1 0.04" in text
    assert "LOCGAU2 0.01 0.05 2.0" in text
    assert "LOCDELAY STA1 P 3 0.200" in text


def test_applied_delays_are_added_or_kept(tmp_path, db):
    applied = tmp_path / "applied.conf"
    applied.write_text("LOCDELAY STA1 P 10 0.050\nLOCDELAY STA1 S 10 -0.100\nLOCDELAY GONE P 10 0.300\n")
    out = run(tmp_path, db, "--applied-delays", str(applied))
    delays = read_locdelays(out)
    assert delays[("STA1", "P")] == pytest.approx(0.25)  # 0.05 + median 0.2
    assert delays[("STA1", "S")] == pytest.approx(-0.1)  # too few readings: kept
    assert delays[("GONE", "P")] == pytest.approx(0.3)  # no reading: kept


def test_regenerating_replaces_the_block(tmp_path, db):
    out = run(tmp_path, db)
    out2 = tmp_path / "out2.conf"
    assert main(["--db", str(db), "--min-n", "3", "--template", str(out), "--output", str(out2)]) == 0
    text = out2.read_text()
    assert text.count(BEGIN_MARKER) == 1 and text.count(END_MARKER) == 1


def test_strip_delays_rejects_unterminated_block():
    with pytest.raises(ValueError):
        strip_delays(f"CONTROL 1 1\n{BEGIN_MARKER}\nLOCDELAY A P 1 0.1\n")


def test_output_requires_template(tmp_path, db):
    with pytest.raises(SystemExit):
        main(["--db", str(db), "--output", str(tmp_path / "x.conf")])


def test_read_locdelays_keeps_the_first_line(tmp_path):
    f = tmp_path / "t.conf"
    f.write_text("LOCDELAY A P 1 0.1\nLOCDELAY A P 1 0.9\n")
    assert read_locdelays(f) == {("A", "P"): pytest.approx(0.1)}


def test_nll_delay_follows_nlloc_matching():
    ids = [("P", ["P", "p", "Pg"]), ("S", ["S", "Sg"])]
    delays = {("A", "P"): 0.1, ("A", "Pg"): 0.2, ("B", "Pg"): 0.3, ("B", "P"): 0.4}
    assert nll_delay(delays, "A", "Pg", ids) == 0.1  # the P line comes first and catches Pg
    assert nll_delay(delays, "B", "Pg", ids) == 0.3
    assert nll_delay(delays, "B", "P", ids) == 0.4
    assert nll_delay(delays, "A", "S", ids) is None
    assert nll_delay(delays, "A", "Pg", []) == 0.2  # no LOCPHASEID: exact label only


@pytest.fixture
def db_pg(tmp_path):
    rows = []
    for k, (rp, rpg) in enumerate([(0.1, 0.3), (0.2, 0.4), (0.3, 0.5)]):
        rows.append((f"o{k}", "2024-05-07 10:00:00", 1, "A", "ritt", "RT.STA1", "P", 1.0, rp))
        rows.append((f"o{k}", "2024-05-07 10:00:00", 1, "A", "ritt", "RT.STA1", "Pg", 1.0, rpg))
        rows.append((f"o{k}", "2024-05-07 10:00:00", 1, "A", "ritt", "RT.NEW", "P", 1.0, -rp))
    path = tmp_path / "pg.db"
    make_db(path, rows)
    return path


def test_pg_and_p_readings_give_one_p_delay(tmp_path, db_pg):
    tpl = tmp_path / "tpl.conf"
    tpl.write_text("LOCPHASEID P P Pg\nLOCDELAY STA1 P 10 0.050\n")
    out = tmp_path / "out.conf"
    assert main(["--db", str(db_pg), "--min-n", "3", "--applied-delays", str(tpl),
                 "--template", str(tpl), "--output", str(out)]) == 0
    delays = read_locdelays(out)
    # P residuals 0.1 0.2 0.3 and Pg 0.3 0.4 0.5, all corrected by the P line (0.05):
    # median of 0.15 0.25 0.35 0.35 0.45 0.55
    assert delays[("STA1", "P")] == pytest.approx(0.35)
    assert ("STA1", "Pg") not in delays
    assert delays[("NEW", "P")] == pytest.approx(-0.2)


def test_each_reading_counts_with_the_delay_nlloc_applied(tmp_path, db_pg):
    # a Pg line written before the P line catches the Pg readings
    tpl = tmp_path / "tpl.conf"
    tpl.write_text("LOCPHASEID P P Pg\nLOCDELAY STA1 Pg 10 0.150\nLOCDELAY STA1 P 10 0.050\n")
    out = tmp_path / "out.conf"
    assert main(["--db", str(db_pg), "--min-n", "3", "--applied-delays", str(tpl),
                 "--template", str(tpl), "--output", str(out)]) == 0
    delays = read_locdelays(out)
    # P: 0.15 0.25 0.35; Pg: 0.45 0.55 0.65 -> median 0.40
    assert delays[("STA1", "P")] == pytest.approx(0.40)
    # the applied Pg line has no reading of its own (grouped under P): kept as it was
    assert delays[("STA1", "Pg")] == pytest.approx(0.15)


def test_keep_applied_only_adds_missing_station_phases(tmp_path, db_pg):
    tpl = tmp_path / "tpl.conf"
    tpl.write_text("LOCPHASEID P P Pg\nLOCDELAY STA1 P 10 0.050\n")
    out = tmp_path / "out.conf"
    assert main(["--db", str(db_pg), "--min-n", "3", "--applied-delays", str(tpl),
                 "--keep-applied", "--template", str(tpl), "--output", str(out)]) == 0
    text = out.read_text()
    assert "LOCDELAY STA1 P 10 0.050" in text  # kept, with its own reading count
    assert read_locdelays(out)[("NEW", "P")] == pytest.approx(-0.2)  # added


def test_keep_applied_requires_applied_delays(tmp_path, db):
    with pytest.raises(SystemExit):
        main(["--db", str(db), "--keep-applied"])


def test_exclude_drops_or_keeps(tmp_path, db_pg):
    tpl = tmp_path / "tpl.conf"
    tpl.write_text("LOCPHASEID P P Pg\nLOCDELAY STA1 P 10 0.050\n")
    out = tmp_path / "out.conf"
    assert main(["--db", str(db_pg), "--min-n", "3", "--applied-delays", str(tpl),
                 "--exclude", "STA1:P", "NEW:P", "--template", str(tpl),
                 "--output", str(out)]) == 0
    delays = read_locdelays(out)
    assert delays == {("STA1", "P"): pytest.approx(0.05)}  # applied: kept; NEW: no line
    assert "excluded: STA1:P NEW:P" in out.read_text()


def test_exclude_rejects_bad_values(tmp_path, db):
    with pytest.raises(SystemExit):
        main(["--db", str(db), "--exclude", "KUHL"])


def test_stations_limits_the_computed_stations(tmp_path, db_pg):
    tpl = tmp_path / "tpl.conf"
    tpl.write_text("LOCPHASEID P P Pg\nLOCDELAY STA1 P 10 0.050\n")
    out = tmp_path / "out.conf"
    assert main(["--db", str(db_pg), "--min-n", "3", "--applied-delays", str(tpl),
                 "--stations", "NEW", "--template", str(tpl), "--output", str(out)]) == 0
    delays = read_locdelays(out)
    assert delays[("STA1", "P")] == pytest.approx(0.05)  # not computed: applied line kept
    assert delays[("NEW", "P")] == pytest.approx(-0.2)
