"""Read-only SQLite URI of a database path."""
from pathlib import Path


def sqlite_ro_uri(db_path) -> str:
    """URI opening `db_path` read-only, for sqlite3.connect(..., uri=True).

    The path is percent-encoded: interpolated raw (f"file:{path}?mode=ro"), a
    '?' or '#' in it ends the path early, so SQLite opened (and, the mode
    being lost, created) another file, e.g. 'q' for 'q?.db'.
    """
    return Path(db_path).resolve().as_uri() + "?mode=ro"
