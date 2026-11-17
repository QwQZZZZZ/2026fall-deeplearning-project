"""Datasets, samplers and collation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from ..config import Config
from ..utils.misc import worker_init_fn
from .geodesic import GeodesicCache, all_pairs_geodesic, build_knn_graph, geodesic_matrix
from .manifest import ManifestDataset, load_manifest
from .sampler import ObjectViewSampler
from .synthetic import SyntheticDataset

__all__ = [
    "GeodesicCache",
    "ManifestDataset",
    "ObjectViewSampler",
    "SyntheticDataset",
    "all_pairs_geodesic",
    "build_dataloader",
    "build_dataset",
    "build_knn_graph",
    "collate_fn",
    "geodesic_matrix",
    "load_manifest",
]


def _split_views(config: Config, split: str, dataset_views: Optional[Sequence[int]]) -> List[int]:
    if dataset_views is not None:
        return list(dataset_views)
    if split == "train":
        configured = config.data.train_views
        if configured is not None:
            return [int(view) for view in configured]
        return list(range(int(config.data.num_views)))
    view = int(config.eval.view)
    return [view]


def build_dataset(
    config: Config,
    split: str,
    views: Optional[Sequence[int]] = None,
    need_geodesic: Optional[bool] = None,
    need_normals: Optional[bool] = None,
    num_objects: Optional[int] = None,
    shard: int = 0,
    num_shards: int = 1,
) -> Dataset:
    """Instantiate the training/validation/test dataset from the config.

    ``shard``/``num_shards`` split the object list into disjoint subsets, which
    lets several evaluation processes share the (slow) test-set evaluation.
    """
    name = str(config.data.name).lower()
    selected_views = _split_views(config, split, views)
    if need_geodesic is None:
        need_geodesic = (
            split == "train" and float(config.loss.geodesic.weight) > 0
        ) or bool(config.eval.geodesic_error)
    if need_normals is None:
        need_normals = split != "train"
    gt_points = int(config.data.gt_points) if split == "train" else int(config.eval.num_gt_points)
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not 0 <= shard < num_shards:
        raise ValueError("shard must satisfy 0 <= shard < num_shards")

    if name in ("synthetic", "primitives"):
        dataset = SyntheticDataset(
            config,
            split=split,
            views=selected_views,
            need_geodesic=need_geodesic,
            need_normals=need_normals,
            gt_points=gt_points,
            num_objects=num_objects,
        )
        if num_shards > 1:
            dataset.object_indices = dataset.object_indices[shard::num_shards]
            dataset.num_objects = len(dataset.object_indices)
            if dataset.num_objects == 0:
                raise ValueError("empty synthetic shard; use fewer shards")
        return dataset

    if name != "manifest":
        raise ValueError(f"unknown data.name {config.data.name!r}; expected 'manifest' or 'synthetic'")

    root = Path(config.data.root).expanduser()
    split_file = config.data.splits.get(split)
    if split_file is None:
        raise KeyError(f"no manifest configured for split {split!r}")
    manifest_dir = Path(config.data.manifest_dir).expanduser()
    manifest_path = manifest_dir / split_file
    if not manifest_path.is_file() and not manifest_dir.is_absolute():
        # Default semantics: data.manifest_dir is relative to data.root.  Also
        # accept a path relative to the current working directory.
        manifest_path = root / manifest_dir / split_file
    records = load_manifest(manifest_path)
    if num_objects is not None:
        records = records[: int(num_objects)]
    if num_shards > 1:
        records = records[shard::num_shards]
    if not records:
        raise ValueError(
            f"shard {shard}/{num_shards} of {split} is empty; use fewer shards"
        )
    return ManifestDataset(
        root,
        records,
        config,
        split=split,
        views=selected_views,
        need_geodesic=need_geodesic,
        need_normals=need_normals,
        gt_points=gt_points,
    )


def collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack tensors and keep metadata as python lists."""
    output: Dict[str, Any] = {}
    for key in ("image", "points", "geo_points", "geo_dist", "normals"):
        first = batch[0][key]
        if first.numel() == 0:
            output[key] = torch.empty(0)
        else:
            output[key] = torch.stack([item[key] for item in batch], dim=0)
    output["ids"] = [item["id"] for item in batch]
    output["categories"] = [item.get("category", "") for item in batch]
    output["views"] = [int(item["view"]) for item in batch]
    return output


def build_dataloader(
    config: Config,
    split: str,
    rank: int = 0,
    world_size: int = 1,
    num_objects: Optional[int] = None,
    views: Optional[Sequence[int]] = None,
    shuffle: Optional[bool] = None,
    num_workers: Optional[int] = None,
    shard: int = 0,
    num_shards: int = 1,
) -> DataLoader:
    dataset = build_dataset(
        config, split, views=views, num_objects=num_objects,
        shard=shard, num_shards=num_shards,
    )
    num_views = len(getattr(dataset, "views"))
    if shuffle is None:
        shuffle = split == "train"
    sampler = ObjectViewSampler(
        num_objects=getattr(dataset, "num_objects"),
        num_views=num_views,
        shuffle=shuffle,
        seed=int(config.run.seed),
        rank=rank,
        world_size=world_size,
        max_objects=config.eval.max_objects if split != "train" else None,
    )
    batch_size = int(config.train.batch_size) if split == "train" else int(config.eval.batch_size)
    workers = int(config.data.num_workers if num_workers is None else num_workers)
    loader_kwargs: Dict[str, Any] = {
        "dataset": dataset,
        "batch_size": max(1, batch_size),
        "sampler": sampler,
        "collate_fn": collate_fn,
        "num_workers": max(0, workers),
        "pin_memory": bool(config.data.pin_memory) and torch.cuda.is_available(),
        "drop_last": False,
        "worker_init_fn": worker_init_fn,
    }
    if workers > 0:
        loader_kwargs["persistent_workers"] = bool(config.data.persistent_workers)
        loader_kwargs["prefetch_factor"] = int(config.data.prefetch_factor)
    return DataLoader(**loader_kwargs)
