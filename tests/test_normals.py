"""Normal estimation and normal consistency."""
from __future__ import annotations

import numpy as np
import torch

from geohof.metrics.normals import estimate_normals, normal_consistency


def test_plane_normals():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, size=(500, 2))
    points = np.concatenate([xy, np.zeros((500, 1))], axis=1)
    points += rng.normal(scale=1e-4, size=points.shape)
    normals = estimate_normals(torch.from_numpy(points.astype(np.float32)), knn=16, space="euclid")
    alignment = normals[:, 2].abs()
    assert float(alignment.mean()) > 0.99


def test_geodesic_neighbourhood_avoids_short_circuit():
    """Points on two parallel sheets: a geodesic-space search must not mix them.

    The lifted coordinate encodes which sheet a point belongs to, so the
    estimated normal of a top-sheet point stays vertical instead of being
    tilted by bottom-sheet neighbours.
    """
    rng = np.random.default_rng(0)
    top = np.concatenate(
        [rng.uniform(-0.5, 0.5, size=(200, 2)), np.full((200, 1), 0.02)], axis=1
    )
    bottom = np.concatenate(
        [rng.uniform(-0.5, 0.5, size=(200, 2)), np.full((200, 1), -0.02)], axis=1
    )
    points = np.concatenate([top, bottom])
    embeddings = np.concatenate([points, np.where(points[:, 2:3] > 0, 1.0, -1.0)], axis=1)

    euclidean = estimate_normals(torch.from_numpy(points.astype(np.float32)), knn=8, space="euclid")
    geodesic = estimate_normals(
        torch.from_numpy(points.astype(np.float32)),
        embeddings=torch.from_numpy(embeddings.astype(np.float32)),
        knn=8,
        space="geo",
    )
    top_mask = torch.from_numpy(np.arange(len(points)) < 200)
    euclid_alignment = float(euclidean[top_mask, 2].abs().mean())
    geo_alignment = float(geodesic[top_mask, 2].abs().mean())
    assert geo_alignment > euclid_alignment
    assert geo_alignment > 0.95


def test_normal_consistency_range_and_sign_invariance():
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    normals = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    flipped = -normals
    assert abs(normal_consistency(points, normals, points, normals) - 1.0) < 1e-6
    assert abs(normal_consistency(points, flipped, points, normals) - 1.0) < 1e-6
    orthogonal = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert abs(normal_consistency(points, orthogonal, points, normals)) < 1e-6
