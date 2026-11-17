"""Dataset backed by a JSON manifest of (object, views, ground truth) records.

The manifest is produced by ``scripts/prepare_shapenet.py`` and looks like::

    [
      {
        "id": "02691156/1a04e3eab45ca15dd86060f189eb133",
        "category": "02691156",
        "images": ["ShapeNet/02691156/1a0.../img_choy2016/000.jpg", "..."],
        "gt": "gt/02691156/1a0....npz",
        "gt_normals": "gt_normals/02691156/1a0....npz"   # optional
      },
      ...
    ]

Paths are resolved against ``data.root`` unless absolute.  ``gt`` must be an
``.npz`` with a ``points`` array of shape ``(N, 3)`` (``N >= 100k`` is what the
paper's evaluation samples from).  ``gt_normals`` is an ``.npz`` with a
``normals`` array; if the ground-truth file already contains normals that key
is used instead.

Every item returns the GT surface points used by the Chamfer loss, the GT
geodesic graph points, and (optionally) the dense geodesic distance matrix.
All 24 views of an object share the same ground truth, so the per-object arrays
are cached in an LRU; the dense matrix is stored in shared memory so that
DataLoader workers do not copy it for every view.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import Config
from .geodesic import all_pairs_geodesic
from .transforms import ImageTransform, load_image
from ..utils.misc import stable_seed_from_string


def load_manifest(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"manifest not found: {path}\n"
            "Run scripts/prepare_shapenet.py (or scripts/make_synthetic.py) first."
        )
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    if isinstance(records, dict) and "objects" in records:
        records = records["objects"]
    if not isinstance(records, list) or not records:
        raise ValueError(f"manifest {path} must be a non-empty JSON list")
    validate_records(records, str(path))
    return records


def validate_records(records, source="manifest"):
    """Validate identities and the public manifest schema without loading files."""
    seen = set()
    for index, record in enumerate(records):
        label = f"{source}: record {index}"
        if not isinstance(record, dict):
            raise ValueError(f"{label}: expected an object")
        for key in ("id", "category", "gt"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"{label}: missing/non-string {key}")
        if record["id"] in seen:
            raise ValueError(f"{label}: duplicate id {record['id']}")
        seen.add(record["id"])
        images = record.get("images")
        if not isinstance(images, list) or not images or any(
            not isinstance(p, str) or not p.strip() for p in images
        ):
            raise ValueError(f"{label}: images must be a non-empty list of paths")
        if len(set(images)) != len(images):
            raise ValueError(f"{label}: duplicate image paths")
        if record.get("gt_normals") is not None and not isinstance(record["gt_normals"], str):
            raise ValueError(f"{label}: gt_normals must be a path")


def validate_geometry(points, normals=None, source="ground truth"):
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{source}: expected non-empty points of shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError(f"{source}: points contain NaN/Inf")
    if normals is not None:
        if normals.shape != points.shape or not np.isfinite(normals).all():
            raise ValueError(f"{source}: normals must be finite and match points shape")
        if (np.linalg.norm(normals, axis=1) < 1e-8).any():
            raise ValueError(f"{source}: zero-length normals")


class ManifestDataset(Dataset):
    """Single-view ShapeNet-style dataset.

    Parameters
    ----------
    root : dataset root; relative manifest paths resolve against it.
    records : manifest records.
    config : resolved run config.
    split : "train" | "val" | "test" (only affects view selection / caching).
    views : view indices used by this dataset instance.
    need_geodesic : compute and return the dense GT geodesic matrix.
    need_normals : load GT normals (needed for normal-consistency evaluation).
    """

    def __init__(
        self,
        root: str | Path,
        records: Sequence[Dict[str, Any]],
        config: Config,
        split: str = "train",
        views: Optional[Sequence[int]] = None,
        need_geodesic: bool = True,
        need_normals: bool = False,
        gt_points: Optional[int] = None,
    ):
        self.root = Path(root)
        self.records = list(records)
        self.config = config
        self.split = split
        self.views = list(views) if views is not None else list(range(int(config.data.num_views)))
        validate_records(self.records)
        if not self.views or min(self.views) < 0 or len(set(self.views)) != len(self.views):
            raise ValueError("views must be non-empty, non-negative and unique")
        for record in self.records:
            if max(self.views) >= len(record["images"]):
                raise ValueError(f"{record['id']}: requested view is missing")
        self.need_geodesic = bool(need_geodesic)
        self.need_normals = bool(need_normals)

        self.gt_points = int(gt_points if gt_points is not None else config.data.gt_points)
        self.geo_points = int(config.data.geo_points)
        self.geo_knn = int(config.data.geo_knn)
        self.transform = ImageTransform(
            size=int(config.data.image_size),
            mean=config.data.image_mean,
            std=config.data.image_std,
        )

        self._cache_size = max(1, int(config.data.geo_cache_size))
        self._cache: "OrderedDict[str, Dict[str, torch.Tensor]]" = OrderedDict()
        self._categories = sorted({str(record["category"]) for record in self.records})

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.records) * len(self.views)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        num_views = len(self.views)
        record_index, view_position = divmod(int(index), num_views)
        record = self.records[record_index]
        view = int(self.views[view_position])

        image_path = self._resolve(record["images"][view])
        image = self.transform(load_image(image_path))
        cached = self._get_object(record)
        item = {
            "image": image,
            "points": cached["points"],
            "geo_points": cached["geo_points"],
            "geo_dist": cached["geo_dist"] if self.need_geodesic else torch.empty(0),
            "normals": cached["normals"] if self.need_normals else torch.empty(0),
            "id": record["id"],
            "category": record.get("category", ""),
            "view": view,
            "index": int(index),
        }
        return item

    # ------------------------------------------------------------------
    def _resolve(self, path: str) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.root / path

    def _get_object(self, record: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        key = str(record["id"])
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        loaded = self._load_ground_truth(record)
        self._cache[key] = loaded
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return loaded

    def _load_ground_truth(self, record: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        gt_path = self._resolve(record["gt"])
        with np.load(gt_path) as data:
            points = np.asarray(data["points"], dtype=np.float32)
            normals: Optional[np.ndarray] = None
            if self.need_normals and "normals" in data.files:
                normals = np.asarray(data["normals"], dtype=np.float32)

        if normals is None and self.need_normals and record.get("gt_normals"):
            with np.load(self._resolve(record["gt_normals"])) as data:
                normals = np.asarray(data["normals"], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"{gt_path}: expected points of shape (N, 3), got {points.shape}")
        if self.need_normals and normals is None:
            raise ValueError(
                f"{gt_path} has no normals and record has no 'gt_normals'; "
                "normal-consistency evaluation needs GT normals"
            )
        validate_geometry(points, normals, str(gt_path))

        rng = np.random.default_rng(stable_seed_from_string(str(record["id"])))
        total = points.shape[0]
        needed = self.gt_points + (self.geo_points if self.need_geodesic else 0)
        if total < needed:
            # allow overlap rather than failing on small synthetic clouds
            selection = rng.choice(total, size=needed, replace=total < needed)
        else:
            selection = rng.permutation(total)[:needed]
        gt_selection = selection[: self.gt_points]
        geo_selection = selection[self.gt_points:]

        result: Dict[str, torch.Tensor] = {
            "points": torch.from_numpy(np.ascontiguousarray(points[gt_selection])),
            "geo_points": torch.from_numpy(np.ascontiguousarray(points[geo_selection])),
            "normals": torch.from_numpy(np.ascontiguousarray(normals[gt_selection]))
            if normals is not None
            else torch.empty(0),
            "geo_dist": torch.empty(0),
        }
        if self.need_geodesic:
            dense = all_pairs_geodesic(result["geo_points"].numpy(), k=self.geo_knn)
            tensor = torch.from_numpy(dense)
            tensor.share_memory_()
            result["geo_dist"] = tensor
        return result

    # ------------------------------------------------------------------
    @property
    def num_objects(self) -> int:
        return len(self.records)

    @property
    def categories(self) -> List[str]:
        return self._categories

    def object_categories(self) -> List[str]:
        """Category label for every object (used for per-category metrics)."""
        return [str(record.get("category", "")) for record in self.records]
