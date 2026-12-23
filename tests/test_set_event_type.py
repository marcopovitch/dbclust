"""injectdb --set-event-type: write event_type decisions made elsewhere, decide nothing."""
import json
import sqlite3

import pandas as pd
import pytest

from dbclust.inject_spatialite import SET_EVENT_TYPE_COLUMNS, create_tables, set_event_type

RUN = "spectrocnn-test"


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    create_tables(c.cursor())
    c.execute("INSERT INTO spectrocnn_runs (run_id, model, weights, imported_at) VALUES (?, 'v20', 'w', 'now')",
              (RUN,))
    c.executemany(
        "INSERT INTO events (event_id, event_type, event_type_source, event_type_agencies_json,"
        " spectrocnn_doubt_reason) VALUES (?,?,?,?,?)",
        [
            ("a", "earthquake", "single:LDG", '{"LDG": "earthquake"}', None),
            ("b", "earthquake", "spectrocnn", '{"SPECTROCNN": "earthquake"}', "small_event"),
            ("c", None, None, None, None),
            ("out", "quarry blast", "single:LDG", '{"LDG": "quarry blast"}', None),
        ],
    )
    c.executemany("INSERT INTO event_type_agencies VALUES (?,?,?)",
                  [("a", "LDG", "earthquake"), ("b", "SPECTROCNN", "earthquake"),
                   ("out", "LDG", "quarry blast")])
    c.commit()  # set_event_type opens its own transaction
    yield c
    c.close()


def _row(event_id, event_type, source="spectrocnn", certainty="known", agencies=None, **kw):
    r = dict.fromkeys(SET_EVENT_TYPE_COLUMNS)
    r.update(event_id=event_id, event_type=event_type, event_type_source=source,
             event_type_consensus="no_data", event_type_certainty=certainty,
             event_type_agencies_json=json.dumps(agencies if agencies is not None else {"SPECTROCNN": event_type}),
             spectrocnn_run_id=RUN, spectrocnn_class="QB", spectrocnn_noise_rule="fake_silence",
             spectrocnn_probability=0.99, spectrocnn_certainty=0.01, spectrocnn_station_count=5,
             event_type_rule="v20_rules[6]")   # a detail column: ignored
    r.update(kw)
    return r


def _csv(tmp_path, rows):
    p = tmp_path / "decisions.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


ROWS = [
    _row("a", "quarry blast", source="spectrocnn>single:LDG", certainty="suspected",
         agencies={"LDG": "earthquake", "SPECTROCNN": "quarry blast"}, spectrocnn_doubt_reason="v20_over_agency"),
    _row("b", "not existing", spectrocnn_class="NO", spectrocnn_fake_reason="noise_silent",
         spectrocnn_station_count=None),
    _row("c", None, source=None, certainty=None, agencies={}, spectrocnn_run_id=None, spectrocnn_class=None,
         spectrocnn_noise_rule=None, spectrocnn_probability=None, spectrocnn_certainty=None,
         spectrocnn_station_count=None, event_type_consensus=None),
]


def _events(conn):
    return {r[0]: r[1:] for r in conn.execute(
        "SELECT event_id, event_type, event_type_source, event_type_certainty, spectrocnn_doubt_reason,"
        " spectrocnn_fake_reason, spectrocnn_station_count, spectrocnn_probability FROM events")}


def _agencies(conn):
    return sorted(conn.execute("SELECT * FROM event_type_agencies"))


def test_dry_run_writes_nothing(conn, tmp_path):
    before, ag = _events(conn), _agencies(conn)
    res = set_event_type(conn, _csv(tmp_path, ROWS))
    assert res["dry_run"] and res["n_changed"] == 2
    assert res["event_type_after"]["quarry blast"] == 2
    assert _events(conn) == before and _agencies(conn) == ag


def test_commit_writes_the_columns_as_given(conn, tmp_path):
    report = tmp_path / "changes.csv"
    res = set_event_type(conn, _csv(tmp_path, ROWS), dry_run=False, report_csv=str(report))
    ev = _events(conn)
    assert ev["a"] == ("quarry blast", "spectrocnn>single:LDG", "suspected", "v20_over_agency", None, 5, 0.99)
    # an empty cell writes NULL: b's old doubt reason is gone
    assert ev["b"] == ("not existing", "spectrocnn", "known", None, "noise_silent", None, 0.99)
    assert ev["c"] == (None, None, None, None, None, None, None)
    assert ev["out"][:2] == ("quarry blast", "single:LDG")          # not listed: left alone
    assert res["events_not_listed"] == 1
    assert res["crosstab"] == {("earthquake", "quarry blast"): 1, ("earthquake", "not existing"): 1}
    assert set(pd.read_csv(report)["event_id"]) == {"a", "b"}
    # event_type_agencies of the listed events rebuilt from the JSON
    assert _agencies(conn) == [("a", "LDG", "earthquake"), ("a", "SPECTROCNN", "quarry blast"),
                               ("b", "SPECTROCNN", "not existing"), ("out", "LDG", "quarry blast")]


def test_rerun_is_idempotent(conn, tmp_path):
    csv = _csv(tmp_path, ROWS)
    set_event_type(conn, csv, dry_run=False)
    ev, ag = _events(conn), _agencies(conn)
    res = set_event_type(conn, csv, dry_run=False)
    assert res["n_changed"] == 0 and _events(conn) == ev and _agencies(conn) == ag


@pytest.mark.parametrize("row, message", [
    (_row("ghost", "earthquake"), "not in the database"),
    (_row("a", "earthquak"), "not in QuakeML"),
    (_row("a", "earthquake", certainty="sure"), "event_type_certainty"),
    (_row("a", "earthquake", spectrocnn_run_id="other"), "spectrocnn_run_id"),
    (_row("a", "earthquake", event_type_agencies_json="[1]"), "JSON object"),
    (_row("a", "earthquake", event_type_agencies_json="{"), "JSON object"),
    # every agency value becomes a row of event_type_agencies: SQLite would store true as '1',
    # and an empty or null value would stay in the JSON with no row in the table
    (_row("a", "earthquake", agencies={"LDG": True}), "agency types not in QuakeML"),
    (_row("a", "earthquake", agencies={"LDG": ""}), "agency types not in QuakeML"),
    (_row("a", "earthquake", agencies={"LDG": None}), "agency types not in QuakeML"),
    (_row("a", "earthquake", agencies={"LDG": "earthquak"}), "agency types not in QuakeML"),
    (_row("a", "earthquake", agencies={"LDG": {"x": 1}}), "agency types not in QuakeML"),
])
def test_refused_before_any_write(conn, tmp_path, row, message):
    before = _events(conn)
    with pytest.raises(ValueError, match=message):
        set_event_type(conn, _csv(tmp_path, [ROWS[1], row]), dry_run=False)
    assert _events(conn) == before


def test_report_failure_rolls_back(conn, tmp_path):
    before, ag = _events(conn), _agencies(conn)
    with pytest.raises(OSError):
        set_event_type(conn, _csv(tmp_path, ROWS), dry_run=False,
                       report_csv=str(tmp_path / "missing_dir" / "changes.csv"))
    assert _events(conn) == before and _agencies(conn) == ag


def test_derived_counts_match_the_database(conn, tmp_path):
    res = set_event_type(conn, _csv(tmp_path, ROWS), dry_run=False)
    db = {(r[0] or "NULL"): r[1] for r in conn.execute("SELECT event_type, COUNT(*) FROM events GROUP BY 1")}
    assert res["event_type_after"] == db
    assert res["event_type_before"] == {"earthquake": 2, "NULL": 1, "quarry blast": 1}
    assert res["events_not_listed"] == 1


def test_cli_refuses_enrichment_with_set_event_type(monkeypatch, capsys, tmp_path):
    from dbclust.inject_spatialite import parse_arguments

    enrichment, decisions = tmp_path / "e.csv", tmp_path / "d.csv"
    enrichment.write_text("x\n")
    decisions.write_text("x\n")
    monkeypatch.setattr("sys.argv", ["injectdb", "-d", str(tmp_path / "x.db"), "--add-event-type-enrichment",
                                     str(enrichment), "--set-event-type", str(decisions)])
    with pytest.raises(SystemExit):
        parse_arguments()
    assert "--add-event-type-enrichment and --set-event-type" in capsys.readouterr().err


def test_duplicated_event_and_missing_column_refused(conn, tmp_path):
    with pytest.raises(ValueError, match="duplicated"):
        set_event_type(conn, _csv(tmp_path, [ROWS[0], ROWS[0]]), dry_run=False)
    with pytest.raises(ValueError, match="missing columns"):
        set_event_type(conn, _csv(tmp_path, [{k: v for k, v in ROWS[0].items() if k != "spectrocnn_class"}]))
