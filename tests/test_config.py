"""Config loading and CLI override parsing."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from geohof.config import Config, load_config, parse_override


def test_defaults_and_overrides():
    config = load_config(None, ["train.epochs=2", "optim.lr=3e-5", "model.hof.hidden=[64,64]"])
    assert int(config.train.epochs) == 2
    assert abs(float(config.optim.lr) - 3e-5) < 1e-12
    assert list(config.model.hof.hidden) == [64, 64]
    # untouched defaults are still present
    assert int(config.train.num_points) == 1000
    assert float(config.loss.geodesic.weight) == pytest.approx(0.1)


def test_yaml_file_merge(tmp_path: Path):
    path = tmp_path / "cfg.yaml"
    path.write_text("train:\n  epochs: 3\ndata:\n  root: /tmp/x\n", encoding="utf-8")
    config = load_config(path, ["data.root=/data/y"])
    assert int(config.train.epochs) == 3
    assert config.data.root == "/data/y"


def test_parse_override_errors():
    with pytest.raises(ValueError):
        parse_override("no_equals_sign")
    with pytest.raises(ValueError):
        parse_override("=1")


def test_dotted_get_and_require():
    config = load_config(None, [])
    assert config.get("model.lifting_dim") == 9
    assert config.get("does.not.exist", 7) == 7
    with pytest.raises(KeyError):
        config.require("does.not.exist")


def test_config_is_read_only():
    config = load_config(None, [])
    with pytest.raises(AttributeError):
        config.train.epochs = 4  # type: ignore[misc]
