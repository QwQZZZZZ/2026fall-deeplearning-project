"""Surface-normal estimation and normal consistency (paper Eq. 8-9, Table 2).

Two variants are reported in the paper:

* ``Ours (Euc)``: neighbours are found with Euclidean distance in R^3.
* ``Ours (Geo)``: neighbours are found with the learned geodesic embedding
  ``z = [x ; w]``, which avoids crossing thin structures / high-curvature
  regions; the plane itself is still fitted to the neighbours' 3D coordinates.

Both use a principal-axes analysis (smallest eigenvector of the neighbourhood
covariance), exactly as described in the paper.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from scipy.spatial import cKDTree

__all__ = ["estimate_normals", "normal_consistency", "NormalConsistencyMetric"]


def _to_numpy(points) -> np.ndarray:
    if isinstance(points, torch.Tensor):
        return points.detach().float().cpu().numpy()
    return np.asarray(points, dtype=np.float32)


def estimate_normals(
    points: torch.Tensor,
    embeddings: Optional[torch.Tensor] = None,
    knn: int = 30,
    space: str = "geo",
    device: Optional[torch.device] = None,
    chunk_size: int = 16384,
) -> torch.Tensor:
    """Estimate an unoriented normal per point from its neighbourhood.

    Parameters
    ----------
    points : (N, 3) point coordinates.
    embeddings : (N, 3+K) full embeddings; required when ``space="geo"``.
    knn : neighbourhood size for the PCA.
    space : ``"geo"`` (search in embedding space) or ``"euclid"`` (R^3).
    """
    space = space.lower()
    if space not in ("geo", "euclid"):
        raise ValueError("space must be 'geo' or 'euclid'")
    if space == "geo" and embeddings is None:
        raise ValueError("space='geo' requires embeddings")

    points_np = _to_numpy(points)
    search = points_np if space == "euclid" else _to_numpy(embeddings)
    if points_np.ndim != 2 or points_np.shape[1] != 3 or len(points_np) < 4:
        raise ValueError("normal estimation needs at least 4 points of shape (N, 3)")
    if knn < 3 or chunk_size < 1:
        raise ValueError("knn must be >= 3 and chunk_size must be positive")
    if search.ndim != 2 or len(search) != len(points_np) or not np.isfinite(search).all() or not np.isfinite(points_np).all():
        raise ValueError("points/embeddings must be finite with matching rows")
    num_points = points_np.shape[0]
    k = int(min(knn + 1, num_points))

    tree = cKDTree(search)
    _, indices = tree.query(search, k=k, workers=-1)
    indices = np.atleast_2d(indices)
    if indices.shape[1] == 1:  # pragma: no cover - degenerate
        raise ValueError("need at least 2 points for normal estimation")
    indices = indices[:, 1:]  # drop self

    device = device or (points.device if isinstance(points, torch.Tensor) else torch.device("cpu"))
    points_t = torch.as_tensor(points_np, dtype=torch.float32, device=device)
    index_t = torch.as_tensor(indices, dtype=torch.long, device=device)

    normals = torch.empty(num_points, 3, dtype=torch.float32, device=device)
    k_eff = index_t.shape[1]
    for start in range(0, num_points, chunk_size):
        end = min(start + chunk_size, num_points)
        neighbours = points_t[index_t[start:end]]  # (c, k, 3)
        centred = neighbours - neighbours.mean(dim=1, keepdim=True)
        covariance = torch.bmm(centred.transpose(1, 2), centred) / k_eff
        # Add a tiny ridge for numerical stability on degenerate neighbourhoods.
        covariance = covariance + 1e-12 * torch.eye(3, device=device, dtype=torch.float32)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        normals[start:end] = eigenvectors[..., 0]  # smallest eigenvalue
    return normals


def normal_consistency(
    pred_points: torch.Tensor,
    pred_normals: torch.Tensor,
    gt_points: torch.Tensor,
    gt_normals: torch.Tensor,
    chunk_size: int = 16384,
    symmetric: bool = True,
) -> float:
    """``Gamma(X_gt, X_pred)`` of Eq. 8 (mean absolute dot product).

    Every ground-truth point is paired with its nearest predicted point; the
    absolute dot product makes the metric insensitive to normal sign.  With
    ``symmetric=True`` the reverse direction (predicted points to their nearest
    GT point) is averaged in as well, which is the convention of OccNet's
    ``eval.py`` (``0.5 * completeness_normals + 0.5 * accuracy_normals``) and
    therefore the convention behind the paper's Table 2 numbers.
    """
    pred_np = _to_numpy(pred_points)
    gt_np = _to_numpy(gt_points)

    pred_normals = torch.as_tensor(_to_numpy(pred_normals), dtype=torch.float32)
    gt_normals = torch.as_tensor(_to_numpy(gt_normals), dtype=torch.float32)
    for name, coords, normals in (("pred", pred_np, pred_normals), ("gt", gt_np, gt_normals)):
        if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0 or not np.isfinite(coords).all():
            raise ValueError(f"{name}: expected non-empty finite points (N, 3)")
        if tuple(normals.shape) != coords.shape or not torch.isfinite(normals).all() or (normals.norm(dim=-1) < 1e-8).any():
            raise ValueError(f"{name}: normals must match points and be finite/nonzero")
    pred_normals = torch.nn.functional.normalize(pred_normals, dim=-1)
    gt_normals = torch.nn.functional.normalize(gt_normals, dim=-1)

    gt_to_pred = cKDTree(pred_np).query(gt_np, k=1, workers=-1)[1]
    dots = (gt_normals * pred_normals[torch.as_tensor(gt_to_pred, dtype=torch.long)]).sum(-1).abs()
    score = float(dots.mean())
    if not symmetric:
        return score

    pred_to_gt = cKDTree(gt_np).query(pred_np, k=1, workers=-1)[1]
    dots = (pred_normals * gt_normals[torch.as_tensor(pred_to_gt, dtype=torch.long)]).sum(-1).abs()
    return 0.5 * (score + float(dots.mean()))


class NormalConsistencyMetric:
    """Convenience wrapper evaluating both neighbour-search variants."""

    def __init__(self, knn: int = 30, space: str = "geo"):
        self.knn = int(knn)
        self.space = space

    def __call__(
        self,
        pred_points: torch.Tensor,
        gt_points: torch.Tensor,
        gt_normals: torch.Tensor,
        embeddings: Optional[torch.Tensor] = None,
        space: Optional[str] = None,
    ) -> Dict[str, float]:
        space = space or self.space
        pred_normals = estimate_normals(
            pred_points, embeddings=embeddings, knn=self.knn, space=space
        )
        score = normal_consistency(pred_points, pred_normals, gt_points, gt_normals)
        return {"normal": score, "space": space}
