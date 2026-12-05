"""C3 (BUG_REPORT_2026-12-05): failing to write the resolved config must stop
the run instead of silently pointing HTE workers at the original YAML (which
lacks the --pick-start/--pick-end overrides)."""
import os
import sys

import pytest

import dbclust.config as config_mod
from dbclust.config import DBClustConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_sample_configs import SAMPLES_DIR  # noqa: E402
from test_sample_configs import build_fake_tree  # noqa: E402
from test_sample_configs import rewrite_sample  # noqa: E402


def _sample(tmp_path):
    build_fake_tree(str(tmp_path))
    path = str(tmp_path / "config.yml")
    rewrite_sample(os.path.join(SAMPLES_DIR, "config.yml"), str(tmp_path), path)
    return path


def test_resolved_config_is_written(tmp_path):
    cfg = DBClustConfig(_sample(tmp_path))
    assert cfg.resolved_config_path != cfg.filename
    assert os.path.exists(cfg.resolved_config_path)


def test_unwritable_resolved_config_raises(tmp_path, monkeypatch):
    path = _sample(tmp_path)

    def fail(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(config_mod.yaml, "safe_dump", fail)
    with pytest.raises(RuntimeError, match="Could not write resolved config"):
        DBClustConfig(path)
