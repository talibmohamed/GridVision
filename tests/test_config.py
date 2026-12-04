import pytest

from gridvision.config import load_config


def test_defaults_and_root_relative_paths(config_factory, monkeypatch, tmp_path):
    config = config_factory()
    monkeypatch.chdir(tmp_path.parent)
    again = load_config(tmp_path, "config.yaml")
    assert again == config
    assert config.seed == 42
    assert config.determinism == "relaxed"
    assert config.run_root == tmp_path / "runs"
    assert len(config.raw_roots) == 2


@pytest.mark.parametrize(
    "values, field",
    [
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"device": "auto"}, "device"),
        ({"determinism": "always"}, "determinism"),
        ({"schema_version": 2}, "schema_version"),
        ({"typo": 1}, "Unknown"),
        ({"run_root": "data/raw/output"}, "raw storage"),
    ],
)
def test_invalid_configuration(config_factory, values, field):
    with pytest.raises(ValueError, match=field):
        config_factory(**values)


def test_missing_or_malformed_yaml(tmp_path):
    with pytest.raises(ValueError, match="Cannot load"):
        load_config(tmp_path, "missing.yaml")
    (tmp_path / "bad.yaml").write_text("seed: [", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot load"):
        load_config(tmp_path, "bad.yaml")
