"""Regression: the PyOcto preloc .vel file must only guide the first pass."""

from dbclust.localization import _preloc_vel_file


def _make(tmp_path):
    obs = tmp_path / "cluster-3.obs"
    obs.write_text("")
    vel = tmp_path / "cluster-3.vel"
    vel.write_text("model\ntemplate\n")
    return obs, vel


def test_first_pass_uses_vel(tmp_path):
    obs, vel = _make(tmp_path)
    assert _preloc_vel_file(str(obs), 0) == str(vel)


def test_first_pass_without_vel(tmp_path):
    obs = tmp_path / "cluster-3.obs"
    assert _preloc_vel_file(str(obs), 0) is None


def test_nested_passes_ignore_vel(tmp_path):
    obs, _ = _make(tmp_path)
    assert _preloc_vel_file(str(obs) + ".2nd_pass", 1) is None
    assert _preloc_vel_file(str(obs) + ".3rd_pass", 1) is None


def test_nested_pass_ignores_vel_even_if_name_collides(tmp_path):
    # Even if a .vel exists at the path a nested obs file would resolve to,
    # pass_count != 0 must block the re-read.
    obs, _ = _make(tmp_path)
    (tmp_path / "cluster-3.obs.vel").write_text("stale\nstale\n")
    assert _preloc_vel_file(str(obs) + ".2nd_pass", 1) is None
