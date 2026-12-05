"""I3 (BUG_REPORT_2026-12-05): a corrupted QuakeML blob is skipped, and an
export interrupted by an error leaves no truncated file behind."""
import sqlite3
import zlib

import pytest
from obspy import read_events

import dbclust.inject_spatialite as inj

QML = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<q:quakeml xmlns="http://quakeml.org/xmlns/bed/1.2" '
    'xmlns:q="http://quakeml.org/xmlns/quakeml/1.2">'
    '<eventParameters publicID="smi:local/cat">'
    '<event publicID="smi:local/ev1"><type>earthquake</type></event>'
    "</eventParameters></q:quakeml>"
)


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "events.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE quakeml (event_id TEXT, data BLOB)")
    conn.execute(
        "INSERT INTO quakeml VALUES (?, ?)", ("ev1", zlib.compress(QML.encode()))
    )
    conn.execute("INSERT INTO quakeml VALUES (?, ?)", ("bad", b"not zlib data"))
    conn.commit()
    conn.close()
    return path


def test_corrupted_blob_is_skipped(db, tmp_path):
    out = str(tmp_path / "out.qml")
    inj.export_sqlite_to_quakeml(db, out)
    cat = read_events(out)
    assert [e.resource_id.id for e in cat] == ["smi:local/ev1"]


def test_interrupted_export_leaves_no_file(db, tmp_path, monkeypatch):
    out = tmp_path / "out.qml"

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(inj, "process_quakeml_row", boom)
    with pytest.raises(RuntimeError):
        inj.export_sqlite_to_quakeml(db, str(out))
    assert list(tmp_path.glob("out.qml*")) == []
