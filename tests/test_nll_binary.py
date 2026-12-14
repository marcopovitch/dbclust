"""NonLinLoc binary search and dbclust patch check (dbclust/nll_binary.py).

Configs pointed to six different NLLoc builds, some unpatched: an unpatched
NLLoc runs without error but changes the locations (station elevation). The
patch makes ``NLLoc -v`` print ``dbclust-patch: N``; dbclust checks it.
"""
import logging
import os
import re

import pytest

from dbclust import nll_binary
from dbclust.nll_binary import (
    NLL_PATCH_VERSION, NLLBinaryError, check_nll_patch, find_nlloc, resolve_nll_binaries,
)
from test_sample_configs import write_fake_nll

PATCH_FILE = os.path.join(os.path.dirname(__file__), "..", "patch", "nll", "NLLocLib.patch")


@pytest.fixture(autouse=True)
def isolated_search(monkeypatch, tmp_path):
    """No real NLLoc from the machine: empty PATH, HOME in tmp_path."""
    monkeypatch.delenv(nll_binary.ENV_BIN_DIR, raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    nll_binary._nll_version.cache_clear()
    # Other test modules call logging.disable() at import: undo it here.
    previous = logging.root.manager.disable
    logging.disable(logging.NOTSET)
    yield
    logging.disable(previous)


def test_patch_file_prints_the_expected_version():
    with open(PATCH_FILE) as f:
        numbers = re.findall(r'dbclust-patch: (\d+)', f.read())
    assert numbers == [str(NLL_PATCH_VERSION)]


def test_patched_binary_is_accepted(tmp_path, caplog):
    nlloc, _ = write_fake_nll(str(tmp_path))
    caplog.set_level(logging.INFO, logger="dbclust.nll_binary")
    assert check_nll_patch(nlloc) == NLL_PATCH_VERSION
    assert f"dbclust-patch {NLL_PATCH_VERSION}" in caplog.text


@pytest.mark.parametrize("version, expected", [(None, "is not patched"),
                                               (NLL_PATCH_VERSION - 1, "carries dbclust-patch")])
def test_unpatched_or_outdated_binary_is_refused(tmp_path, version, expected):
    nlloc, _ = write_fake_nll(str(tmp_path), patch_version=version)
    with pytest.raises(NLLBinaryError, match=expected):
        check_nll_patch(nlloc)


def test_require_patch_false_only_warns(tmp_path, caplog):
    nlloc, _ = write_fake_nll(str(tmp_path), patch_version=None)
    assert check_nll_patch(nlloc, require_patch=False) is None
    assert "nll.require_patch is false" in caplog.text


def test_rebuilt_binary_is_checked_again(tmp_path):
    root = str(tmp_path)
    nlloc, _ = write_fake_nll(root, patch_version=None)
    with pytest.raises(NLLBinaryError):
        check_nll_patch(nlloc)
    write_fake_nll(root)  # nll_install.sh rebuilt it
    os.utime(nlloc, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))
    assert check_nll_patch(nlloc) == NLL_PATCH_VERSION


def test_explicit_path_wins_and_scat2latlon_comes_from_its_directory(tmp_path):
    nlloc, scat = write_fake_nll(str(tmp_path / "build"))
    assert resolve_nll_binaries(nlloc, None) == (nlloc, scat)


def test_search_order_env_then_path_then_install_dir(tmp_path, monkeypatch):
    install_nlloc, _ = write_fake_nll(str(tmp_path / "home" / "github" / "nll"))
    # write_fake_nll puts them in <root>/fake_nll_bin: point the default there
    monkeypatch.setattr(nll_binary, "INSTALL_BIN_DIR", os.path.dirname(install_nlloc))
    assert find_nlloc(None) == install_nlloc

    path_nlloc, _ = write_fake_nll(str(tmp_path / "on_path"))
    monkeypatch.setenv("PATH", os.path.dirname(path_nlloc))
    assert find_nlloc(None) == path_nlloc

    env_nlloc, _ = write_fake_nll(str(tmp_path / "env"))
    monkeypatch.setenv(nll_binary.ENV_BIN_DIR, os.path.dirname(env_nlloc))
    assert find_nlloc(None) == env_nlloc


def test_nothing_found_lists_the_places_tried():
    with pytest.raises(FileNotFoundError, match="nll_install.sh") as e:
        find_nlloc(None)
    assert "github/nll/bin" in str(e.value)


def test_missing_explicit_path_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nll.nlloc_bin"):
        find_nlloc(str(tmp_path / "NLLoc"))
