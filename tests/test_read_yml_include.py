"""read_yml: nested !include/!extend, paths relative to the including file (S6)."""
import pytest
import yaml

from dbclust.read_yml import read_config


def test_nested_include_and_extend_resolve_relative_to_including_file(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "rules.yml").write_text("- r2\n- r3\n")
    # sub/rename.yml includes rules.yml relative to sub/, not to the root file
    (sub / "rename.yml").write_text("before:\n  - r1\n  - !extend rules.yml\nname: !join [a, b]\n")
    root = tmp_path / "config.yml"
    root.write_text("rename: !include sub/rename.yml\n")

    cfg = read_config(str(root))

    assert cfg == {"rename": {"before": ["r1", "r2", "r3"], "name": "ab"}}


def test_circular_include_raises(tmp_path):
    (tmp_path / "a.yml").write_text("x: !include b.yml\n")
    (tmp_path / "b.yml").write_text("y: !include a.yml\n")

    with pytest.raises(ValueError, match="Circular !include"):
        read_config(str(tmp_path / "a.yml"))


def test_fullloader_seq_constructor_untouched(tmp_path):
    root = tmp_path / "config.yml"
    root.write_text("l: [1, 2]\n")
    read_config(str(root))

    assert yaml.load("l: [1, 2]", Loader=yaml.FullLoader) == {"l": [1, 2]}
    assert yaml.FullLoader.yaml_constructors["tag:yaml.org,2002:seq"] is (
        yaml.constructor.FullConstructor.yaml_constructors["tag:yaml.org,2002:seq"]
    )
