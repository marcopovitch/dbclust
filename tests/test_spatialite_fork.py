"""Closing the last SpatiaLite connection must not break later forks (review R1).

Run in a child interpreter: a regression segfaults that process, not pytest.
"""
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent(
    """
    import sqlite3, subprocess, sys
    from dbclust.inject_spatialite import load_spatialite
    conn = sqlite3.connect(":memory:")
    if not load_spatialite(conn):
        sys.exit(77)  # SpatiaLite not installed
    conn.close()
    rc = subprocess.run([sys.executable, "-c", "pass"]).returncode
    sys.exit(0 if rc == 0 else 3)
    """
)


def test_fork_after_closing_spatialite_connection():
    rc = subprocess.run([sys.executable, "-c", SCRIPT]).returncode
    if rc == 77:
        pytest.skip("SpatiaLite not available")
    assert rc == 0, f"child interpreter exit code {rc} (negative = signal)"
