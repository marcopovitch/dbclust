import os

import pytest
from obspy.core.event import Catalog, Event

from dbclust.core import write_catalog_atomic


def test_writes_final_file_and_leaves_no_temp(tmp_path):
    out = tmp_path / "cat.xml"
    write_catalog_atomic(Catalog(events=[Event()]), str(out))
    assert out.exists() and out.stat().st_size > 0
    assert os.listdir(tmp_path) == ["cat.xml"]


def test_failure_keeps_previous_file_and_cleans_temp(tmp_path):
    out = tmp_path / "cat.xml"
    out.write_text("previous")
    with pytest.raises(Exception):
        write_catalog_atomic(Catalog(events=[Event()]), str(out), format="NOPE")
    assert out.read_text() == "previous"
    assert os.listdir(tmp_path) == ["cat.xml"]
