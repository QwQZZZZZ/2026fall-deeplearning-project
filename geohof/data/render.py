"""Simple, dependency-free renderer for the synthetic smoke-test dataset.

The real experiments use the pre-rendered 3D-R2N2/OccNet images; the synthetic
data only exists so that the full pipeline (data -> training -> evaluation ->
applications) can be exercised on a laptop.  The renderer projects surface
samples with an orthographic camera and resolves occlusion with a painter's
algorithm, which is enough to give the encoder a meaningful shape signal.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["render_pointcloud"]


def render_pointcloud(
    points: np.ndarray,
    normals: Optional[np.ndarray],
    azimuth: float,
    elevation: float,
    size: int = 224,
    view_half_extent: float = 0.72,
    background: float = 1.0,
    ambient: float = 0.25,
) -> np.ndarray:
    """Render a shaded RGB image (``uint8``, HxWx3) of a surface point cloud."""
    points = np.asarray(points, dtype=np.float32)
    if normals is None:
        normals = np.zeros_like(points)
    normals = np.asarray(normals, dtype=np.float32)

    elevation = float(elevation)
    azimuth = float(azimuth)
    camera = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ],
        dtype=np.float32,
    )
    forward = -camera  # camera -> origin
    right = np.cross(forward, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    norm = np.linalg.norm(right)
    if norm < 1e-8:  # looking straight down
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right = right / norm
    up = np.cross(right, forward)

    x = points @ right
    y = points @ up
    depth = points @ camera  # larger -> closer to the camera

    half = float(view_half_extent)
    u = (x / half * 0.5 + 0.5) * (size - 1)
    v = (1.0 - (y / half * 0.5 + 0.5)) * (size - 1)
    keep = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    u = np.clip(np.rint(u[keep]).astype(np.int64), 0, size - 1)
    v = np.clip(np.rint(v[keep]).astype(np.int64), 0, size - 1)

    # Camera-attached light slightly offset from the viewing direction.
    light = camera.copy()
    light[2] += 0.35
    light /= np.linalg.norm(light) + 1e-8
    shade = np.clip(normals[keep] @ light, 0.0, 1.0)
    intensity = ambient + (1.0 - ambient) * shade

    image = np.full((size * size, 3), background, dtype=np.float32)
    flat_index = v * size + u
    order = np.argsort(depth[keep], kind="stable")  # far to near
    image[flat_index[order]] = intensity[order, None]
    return (np.clip(image, 0.0, 1.0).reshape(size, size, 3) * 255.0).astype(np.uint8)
