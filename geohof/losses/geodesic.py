"""Soft geodesic loss (paper Eq. 2-7).

For each predicted point ``x_i`` we look up its ``k`` nearest ground-truth
samples ``Lambda(x_i)``.  The confidence of a path between ``x_i`` and ``x_j``
through ground-truth vertices ``v_i^p`` and ``v_j^q`` is

    gamma_pq = exp(-(||x_i - v_i^p||^2 + ||x_j - v_j^q||^2))          (Eq. 5-6)
    alpha_pq = gamma_pq / sum_{p', q'} gamma_p'q'                      (Eq. 4)

and the soft target distance is

    g(x_i, x_j) = sum_{p,q} alpha_pq * D(v_i^p, v_j^q)                  (Eq. 7)

where ``D`` is the ground-truth geodesic distance matrix.  The loss is

    L_G = 1/|Z|^2 sum_{i,j} ( ||z_i - z_j||_2 - g(x_i, x_j) )^2         (Eq. 2)

Implementation note
-------------------
Because ``gamma`` factorises into a product of the two independent kernels,
the normalisation also factorises:

    alpha_pq = softmax_p(-||x_i - v_i^p||^2) * softmax_q(-||x_j - v_j^q||^2)

so the (k x k) double sum collapses to two small matrix products.  This is the
same quantity as Eq. 7, computed in O(|Z|^2 k) instead of O(|Z|^2 k^2).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["soft_geodesic_distances", "GeodesicLoss"]


def _knn_in_ground_truth(
    points: torch.Tensor,
    geo_points: torch.Tensor,
    knn: int,
    sigma: float,
    chunk_size: int,
) -> tuple:
    """Return ``(indices, weights)`` of the k nearest GT samples per point."""
    num_points = points.shape[0]
    k = int(min(knn, geo_points.shape[0]))
    indices = torch.empty(num_points, k, dtype=torch.long, device=points.device)
    weights = torch.empty(num_points, k, dtype=torch.float32, device=points.device)
    for start in range(0, num_points, chunk_size):
        block = points[start:start + chunk_size]
        squared = torch.cdist(block, geo_points).square()
        values, neighbours = torch.topk(squared, k=k, dim=1, largest=False)
        indices[start:start + chunk_size] = neighbours
        weights[start:start + chunk_size] = torch.softmax(
            -float(sigma) * values, dim=1
        )
    return indices, weights


def soft_geodesic_distances(
    point_coords: torch.Tensor,
    geo_points: torch.Tensor,
    geo_dist: torch.Tensor,
    knn: int = 3,
    sigma: float = 1.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Matrix ``g(x_i, x_j)`` of shape ``(n, n)`` for predicted points.

    Parameters
    ----------
    point_coords : (n, 3) predicted point coordinates ``x_i``.
    geo_points : (G, 3) ground-truth samples forming the geodesic graph.
    geo_dist : (G, G) ground-truth geodesic distances ``D``.
    knn : number of nearest GT neighbours (``k`` in Eq. 4-7).
    sigma : bandwidth scale inside the Gaussian kernel (paper uses 1).
    """
    if point_coords.ndim != 2 or point_coords.shape[1] != 3:
        raise ValueError("point_coords must be (n, 3)")
    if geo_points.ndim != 2 or geo_dist.shape != (geo_points.shape[0], geo_points.shape[0]):
        raise ValueError("geo_dist must be (G, G) matching geo_points")

    point_coords = point_coords.float()
    geo_points = geo_points.float()
    geo_dist = geo_dist.float()
    num_points = point_coords.shape[0]

    indices, weights = _knn_in_ground_truth(
        point_coords, geo_points, knn, sigma, max(1, int(chunk_size))
    )

    out = point_coords.new_zeros((num_points, num_points))
    for start in range(0, num_points, chunk_size):
        end = min(start + int(chunk_size), num_points)
        weight_i = weights[start:end]  # (c, k)
        # D[v_i^p, v_j^q] for every j and q: gather rows for this block.
        rows = geo_dist[indices[start:end]]  # (c, k, G)
        partial = torch.einsum("ck,ckg->cg", weight_i, rows)  # (c, G)
        # g[i, j] = sum_q partial[i, idx_j[q]] * weight_j[q]
        gathered = partial[:, indices]  # (c, n, k)
        out[start:end] = (gathered * weights.unsqueeze(0)).sum(dim=-1)
    return out


class GeodesicLoss(torch.nn.Module):
    """``L_G`` of Eq. 2 given embeddings ``z = [x ; w]``."""

    def __init__(
        self,
        knn: int = 3,
        sigma: float = 1.0,
        chunk_size: int = 256,
    ):
        super().__init__()
        self.knn = int(knn)
        self.sigma = float(sigma)
        self.chunk_size = int(chunk_size)

    def forward(
        self,
        embeddings: torch.Tensor,
        geo_points: torch.Tensor,
        geo_dist: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        embeddings : (n, 3+K) predicted embeddings ``z_i`` for *one* image.
        geo_points : (G, 3) ground-truth geodesic-graph samples.
        geo_dist : (G, G) ground-truth geodesic distances.
        """
        if embeddings.ndim != 3:
            embeddings = embeddings.unsqueeze(0)
        if embeddings.shape[0] != 1:
            raise ValueError(
                "GeodesicLoss expects a single image's embeddings; loop over the "
                "batch in the training loop (paper uses batch size 1)"
            )
        embeddings = embeddings[0]
        point_coords = embeddings[:, :3]
        targets = soft_geodesic_distances(
            point_coords,
            geo_points,
            geo_dist,
            knn=self.knn,
            sigma=self.sigma,
            chunk_size=self.chunk_size,
        )
        predicted = torch.cdist(embeddings.float(), embeddings.float())
        return F.mse_loss(predicted, targets)
