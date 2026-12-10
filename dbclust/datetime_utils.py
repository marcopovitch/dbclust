"""Time-string helpers shared by the database tools and the FDSN server."""

from datetime import datetime, timezone


def iso_to_sqlite(dtstr: str) -> str:
    """Convert an ISO-8601 string to the text format stored in the SQLite
    database (naive UTC, "YYYY-MM-DD HH:MM:SS[.ffffff]").

    Handles a "Z" suffix and offsets: an aware time is converted to UTC
    first (a naive strftime would keep the wall-clock time and drop the
    offset). The output matches sqlite3's datetime adapter, i.e.
    isoformat(" "): a "T" separator would compare greater than the stored
    " " and drop the whole first day from a ">=" filter, and a forced
    ".000000" would exclude a value stored at a whole second.
    """
    dt = datetime.fromisoformat(dtstr.replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.isoformat(sep=" ")
