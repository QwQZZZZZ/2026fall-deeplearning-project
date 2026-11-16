"""Datasets, collation and the manifest format."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from geohof.data import build_dataloader, build_dataset, collate_fn


def test_synthetic_dataset_item(tiny_config):
    dataset = build_dataset(tiny_config, "train")
    item = dataset[0]
    assert item["image"].shape == (3, 48, 48)
    assert item["points"].shape == (400, 3)
    assert item["geo_points"].shape == (200, 3)
    assert item["geo_dist"].shape == (200, 200)
    # symmetric, zero diagonal
    torch.testing.assert_close(item["geo_dist"], item["geo_dist"].T, atol=1e-4, rtol=0)
    assert float(item["geo_dist"].diagonal().abs().max()) < 1e-4


def test_synthetic_dataloader_collation(tiny_config):
    loader = build_dataloader(tiny_config, "train", num_workers=0)
    batch = next(iter(loader))
    assert batch["image"].shape[0] == 1
    assert batch["geo_dist"].shape[1:] == (200, 200)
    assert isinstance(batch["ids"][0], str)


def test_manifest_dataset_roundtrip(tiny_config, tmp_path: Path):
    root = tmp_path / "data"
    (root / "manifest").mkdir(parents=True)
    (root / "gt").mkdir(parents=True)
    (root / "images").mkdir(parents=True)

    rng = np.random.default_rng(0)
    points = rng.normal(size=(500, 3)).astype(np.float32)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    normals = points.copy()
    np.savez(root / "gt" / "obj.npz", points=points, normals=normals)

    from PIL import Image

    for view in range(3):
        Image.fromarray((rng.random((48, 48, 3)) * 255).astype(np.uint8)).save(
            root / "images" / f"{view}.png"
        )
    records = [
        {
            "id": "cat/obj",
            "category": "cat",
            "images": [f"images/{view}.png" for view in range(3)],
            "gt": "gt/obj.npz",
        }
    ]
    (root / "manifest" / "train.json").write_text(json.dumps(records), encoding="utf-8")
    (root / "manifest" / "val.json").write_text(json.dumps(records), encoding="utf-8")

    config = tiny_config.to_dict()
    config["data"]["name"] = "manifest"
    config["data"]["root"] = str(root)
    config["data"]["num_views"] = 3
    config["eval"]["num_gt_points"] = 500
    from geohof.config import Config

    dataset = build_dataset(Config(config), "val", views=[0, 1, 2], need_normals=True)
    assert len(dataset) == 3
    item = dataset[0]
    assert item["image"].shape == (3, 48, 48)
    assert item["normals"].shape[0] == item["points"].shape[0]
    assert item["category"] == "cat"


def test_manifest_sharding(tiny_config, tmp_path: Path):
    root = tmp_path / "sharded"
    (root / "manifest").mkdir(parents=True)
    (root / "gt").mkdir()
    (root / "img").mkdir()
    rng = np.random.default_rng(0)
    points = rng.normal(size=(300, 3)).astype(np.float32)
    np.savez(root / "gt" / "obj.npz", points=points, normals=points)

    from PIL import Image

    Image.fromarray((rng.random((32, 32, 3)) * 255).astype(np.uint8)).save(root / "img" / "0.png")
    records = [
        {
            "id": f"cat/obj{i}",
            "category": "cat",
            "images": ["img/0.png"],
            "gt": "gt/obj.npz",
        }
        for i in range(6)
    ]
    for split in ("train", "val"):
        (root / "manifest" / f"{split}.json").write_text(json.dumps(records), encoding="utf-8")

    config = tiny_config.to_dict()
    config["data"]["name"] = "manifest"
    config["data"]["root"] = str(root)
    config["data"]["num_views"] = 1
    config["eval"]["num_gt_points"] = 300
    from geohof.config import Config

    shards = [build_dataset(Config(config), "val", shard=i, num_shards=2) for i in range(2)]
    sizes = [len(shard) for shard in shards]
    assert sum(sizes) == 6
    assert sizes == [3, 3]
    ids_0 = {records[i]["id"] for i in range(0, 6, 2)}
    ids_1 = {records[i]["id"] for i in range(1, 6, 2)}
    assert {shards[0][i]["id"] for i in range(len(shards[0]))} == ids_0
    assert {shards[1][i]["id"] for i in range(len(shards[1]))} == ids_1


def test_collate_keeps_metadata():
    batch = [
        {
            "image": torch.zeros(3, 4, 4),
            "points": torch.zeros(5, 3),
            "geo_points": torch.zeros(2, 3),
            "geo_dist": torch.zeros(2, 2),
            "normals": torch.zeros(5, 3),
            "id": "a",
            "category": "cat",
            "view": 0,
            "index": 0,
        }
    ]
    output = collate_fn(batch)
    assert output["image"].shape == (1, 3, 4, 4)
    assert output["ids"] == ["a"]
    assert output["views"] == [0]
