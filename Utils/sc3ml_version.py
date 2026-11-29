"""Downgrade the SeisComP SC3ML schema version of a file from 0.12 to 0.11."""

import os
import tempfile

OLD_NS = "http://geofon.gfz-potsdam.de/ns/seiscomp3-schema/0.12"
NEW_NS = "http://geofon.gfz-potsdam.de/ns/seiscomp3-schema/0.11"
OLD_VERSION = 'version="0.12"'
NEW_VERSION = 'version="0.11"'


def modify_sc3ml_version(filename: str) -> None:
    """Rewrite ``filename`` in place: schema namespace and ``version`` 0.12 -> 0.11.

    Pure Python (no ``sed``), so it behaves the same on macOS and Linux and
    raises on failure instead of silently leaving the file unchanged. The
    file is streamed line by line and replaced atomically.
    """
    dirname = os.path.dirname(os.path.abspath(filename))
    fd, tmp = tempfile.mkstemp(dir=dirname, prefix=".tmp_sc3ml_")
    try:
        with open(filename, encoding="utf-8", newline="") as src, os.fdopen(
            fd, "w", encoding="utf-8", newline=""
        ) as dst:
            for line in src:
                dst.write(line.replace(OLD_NS, NEW_NS).replace(OLD_VERSION, NEW_VERSION))
        os.replace(tmp, filename)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
