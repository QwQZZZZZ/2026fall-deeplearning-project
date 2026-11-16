"""Chamfer and soft geodesic losses (paper Eq. 1-7)."""
from __future__ import annotations

import numpy as np
import torch

from geohof.losses.chamfer import chamfer_distance
from geohof.losses.geodesic import GeodesicLoss, soft_geodesic_distances


def test_chamfer_analytic():
    pred = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    gt = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    # l2: pred->gt = (0 + 1)/2, gt->pred = (0 + 1)/2
    assert chamfer_distance(pred, gt, mode="l2").item() == 1.0
    # l1: pred->gt = (0 + 1)/2, gt->pred = (0 + 1)/2
    assert chamfer_distance(pred, gt, mode="l1").item() == 1.0

    identical = chamfer_distance(pred, pred, mode="l2")
    assert identical.item() == 0.0


def test_chamfer_gradient():
    pred = torch.zeros(8, 3, requires_grad=True)
    gt = torch.rand(16, 3)
    loss = chamfer_distance(pred, gt, mode="l2")
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0


def test_soft_geodesic_matches_brute_force():
    torch.manual_seed(0)
    num_points, num_geo, k = 30, 25, 4
    points = torch.randn(num_points, 3)
    geo = torch.randn(num_geo, 3)
    dense = torch.rand(num_geo, num_geo)
    dense = (dense + dense.T) / 2
    dense.fill_diagonal_(0)

    fast = soft_geodesic_distances(points, geo, dense, knn=k, sigma=1.0, chunk_size=7)

    squared = torch.cdist(points, geo).square()
    _, indices = torch.topk(squared, k=k, largest=False)
    brute = torch.zeros(num_points, num_points)
    for i in range(num_points):
        for j in range(num_points):
            numerator = 0.0
            denominator = 0.0
            for p in range(k):
                for q in range(k):
                    gamma = torch.exp(
                        -(squared[i, indices[i, p]] + squared[j, indices[j, q]])
                    )
                    numerator = numerator + gamma * dense[indices[i, p], indices[j, q]]
                    denominator = denominator + gamma
            brute[i, j] = numerator / denominator

    torch.testing.assert_close(fast, brute, atol=1e-5, rtol=1e-5)


def test_geodesic_loss_zero_when_embedding_is_isometric():
    """If ||z_i - z_j|| equals the target g exactly, the loss is zero.

    The GT points are far apart relative to the unit-bandwidth Gaussian so that
    the soft correspondence is effectively one-hot.
    """
    unit = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    )
    geo = unit * 30.0
    dense = torch.cdist(geo, geo)
    # Embed the four points with one extra zero coordinate: distances are
    # preserved exactly, and z[:, :3] equals the GT coordinates.
    embeddings = torch.cat([geo, torch.zeros(4, 1)], dim=1)
    loss = GeodesicLoss(knn=2, chunk_size=16)(embeddings, geo, dense)
    assert loss.item() < 1e-6
