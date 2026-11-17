"""Synthetic primitive dataset for smoke tests and ablations.

Objects are random primitives (sphere / cube / torus / cone / cylinder) with
random anisotropy and rotation.  Ground-truth surface samples and normals come
from ``trimesh``; the 24 (configurable) views are rendered by
:mod:`geohof.data.render`.  The dataset mirrors :class:`ManifestDataset`'s
interface, including the dense geodesic matrix.

This is **not** part of the paper's experiments -- it exists so the pipeline can
be validated end-to-end without downloading ShapeNet.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import Config
from ..utils.misc import stable_seed_from_string
from .geodesic import all_pairs_geodesic
from .render import render_pointcloud
from .transforms import ImageTransform

SHAPES = ("sphere", "cube", "torus", "cone", "cylinder")


def _make_mesh(shape: str, rng: np.random.Generator):
    import trimesh

    if shape == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    elif shape == "cube":
        mesh = trimesh.creation.box(extents=rng.uniform(0.6, 1.2, size=3))
    elif shape == "torus":
        mesh = trimesh.creation.torus(
            major_radius=float(rng.uniform(0.3, 0.45)),
            minor_radius=float(rng.uniform(0.08, 0.15)),
            major_segments=64,
            minor_segments=24,
        )
    elif shape == "cone":
        mesh = trimesh.creation.cone(
            radius=float(rng.uniform(0.25, 0.45)),
            height=float(rng.uniform(0.6, 1.1)),
            sections=48,
        )
    elif shape == "cylinder":
        mesh = trimesh.creation.cylinder(
            radius=float(rng.uniform(0.2, 0.4)),
            height=float(rng.uniform(0.5, 1.0)),
            sections=48,
        )
    else:  # pragma: no cover - validated by config
        raise ValueError(f"unknown synthetic shape {shape!r}")

    # Anisotropic scaling makes the shapes less symmetric (harder for the
    # Euclidean baseline, more interesting for the geodesic loss).
    if shape in ("sphere", "cube"):
        mesh.apply_scale(rng.uniform(0.7, 1.15, size=3))
    rotation = np.eye(4)
    rotation[:3, :3] = _random_rotation(rng)
    mesh.apply_transform(rotation)

    bounds = mesh.bounds
    mesh.apply_translation(-0.5 * (bounds[0] + bounds[1]))
    extent = float(np.max(mesh.bounds[1] - mesh.bounds[0]))
    mesh.apply_scale(0.9 / max(extent, 1e-8))
    return mesh


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class SyntheticDataset(Dataset):
    """Random primitive shapes with rendered views and analytic GT geometry."""

    def __init__(
        self,
        config: Config,
        split: str = "train",
        views: Optional[Sequence[int]] = None,
        need_geodesic: bool = True,
        need_normals: bool = False,
        gt_points: Optional[int] = None,
        num_objects: Optional[int] = None,
    ):
        self.config = config
        synthetic = config.data.synthetic
        self.split = split
        self.shapes: List[str] = list(synthetic.shapes) or list(SHAPES)
        self.num_objects = int(num_objects if num_objects is not None else synthetic.num_objects)
        self.object_indices = list(range(self.num_objects))
        self.num_views = int(synthetic.views)
        self.views = list(views) if views is not None else list(range(self.num_views))
        self.need_geodesic = bool(need_geodesic)
        self.need_normals = bool(need_normals)
        self.gt_points = int(gt_points if gt_points is not None else config.data.gt_points)
        self.geo_points = int(config.data.geo_points)
        self.geo_knn = int(config.data.geo_knn)
        self.image_size = int(config.data.image_size)
        self.transform = ImageTransform(
            size=self.image_size, mean=config.data.image_mean, std=config.data.image_std
        )
        # Distinct objects for each split; the seed keeps them reproducible.
        self.seed = int(config.run.seed) + 10_000 * stable_seed_from_string(split) % 100_000
        self._cache_size = max(1, int(config.data.geo_cache_size))
        self._cache: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.num_objects * len(self.views)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        num_views = len(self.views)
        object_index, view_position = divmod(int(index), num_views)
        object_index = self.object_indices[object_index]
        view = int(self.views[view_position])
        cached = self._get_object(object_index)
        image = cached["images"].get(view)
        if image is None:
            image = render_pointcloud(
                cached["surface_points"],
                cached["surface_normals"],
                azimuth=2.0 * np.pi * view / max(1, self.num_views),
                elevation=0.35 + 0.15 * np.sin(2.0 * np.pi * view / max(1, self.num_views)),
                size=self.image_size,
            )
            cached["images"][view] = image
        return {
            "image": self.transform(image),
            "points": cached["points"],
            "geo_points": cached["geo_points"],
            "geo_dist": cached["geo_dist"] if self.need_geodesic else torch.empty(0),
            "normals": cached["normals"] if self.need_normals else torch.empty(0),
            "id": f"{self.split}/{object_index:05d}",
            "category": cached["category"],
            "view": view,
            "index": int(index),
        }

    # ------------------------------------------------------------------
    def _get_object(self, index: int) -> Dict[str, Any]:
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        cached = self._build_object(index)
        self._cache[index] = cached
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return cached

    def _build_object(self, index: int) -> Dict[str, Any]:
        import trimesh

        rng = np.random.default_rng(self.seed + index)
        shape = self.shapes[index % len(self.shapes)]
        mesh = _make_mesh(shape, rng)
        total = max(self.gt_points + self.geo_points, 100_000)
        samples, face_indices = trimesh.sample.sample_surface(mesh, total, seed=rng)
        normals = mesh.face_normals[face_indices]

        selection = rng.permutation(total)
        gt_index = selection[: self.gt_points]
        geo_index = selection[self.gt_points: self.gt_points + self.geo_points]

        points = torch.from_numpy(np.ascontiguousarray(samples[gt_index].astype(np.float32)))
        geo_points = torch.from_numpy(
            np.ascontiguousarray(samples[geo_index].astype(np.float32))
        )
        result: Dict[str, Any] = {
            "points": points,
            "geo_points": geo_points,
            "normals": torch.from_numpy(np.ascontiguousarray(normals[gt_index].astype(np.float32)))
            if self.need_normals
            else torch.empty(0),
            "geo_dist": torch.empty(0),
            "surface_points": samples,
            "surface_normals": normals,
            "category": shape,
            "images": {},
        }
        if self.need_geodesic:
            dense = all_pairs_geodesic(geo_points.numpy(), k=self.geo_knn)
            tensor = torch.from_numpy(dense)
            tensor.share_memory_()
            result["geo_dist"] = tensor
        return result

    @property
    def categories(self) -> List[str]:
        return list(self.shapes)
