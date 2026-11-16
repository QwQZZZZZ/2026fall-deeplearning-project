"""Shared test fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geohof.config import Config, load_config  # noqa: E402


@pytest.fixture()
def tiny_config() -> Config:
    return load_config(
        None,
        [
            "data.name=synthetic",
            "data.synthetic.num_objects=2",
            "data.synthetic.views=3",
            "data.synthetic.shapes=[sphere, torus]",
            "data.image_size=48",
            "data.num_workers=0",
            "data.gt_points=400",
            "data.geo_points=200",
            "data.geo_knn=8",
            "data.geo_cache_size=2",
            "model.lifting_dim=5",
            "model.encoder.arch=smallcnn",
            "model.encoder.out_dim=64",
            "model.hof.hidden=[32, 32]",
            "model.mapping.hidden=[32, 32]",
            "train.num_points=64",
        ],
    )
