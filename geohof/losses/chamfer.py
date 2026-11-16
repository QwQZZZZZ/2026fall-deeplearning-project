"""Chamfer loss (paper Eq. 1).

``L_C(X, Y) = 1/|X| sum_x min_y ||x-y||^2 + 1/|Y| sum_y min_x ||y-x||^2``

The two one-sided means are computed in chunks so that a 100k x 100k
evaluation never materialises a quadratically large matrix.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

__all__ = ["chamfer_distance", "chamfer_terms"]


def _as_float32(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.dtype == torch.float32 else tensor.float()


def chamfer_terms(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mode: str = "l2",
    chunk_size: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """One-sided nearest-neighbour means for ``pred`` and ``gt``.

    Parameters
    ----------
    pred : (N, 3) predicted point coordinates.
    gt : (M, 3) ground-truth surface points.
    mode : ``"l2"`` (squared distances, paper Eq. 1) or ``"l1"`` (Euclidean).
    chunk_size : number of predicted points processed at once (memory bound).

    Returns
    -------
    dict with ``pred2gt``, ``gt2pred`` and ``total`` (sum of the two means).
    """
    if pred.ndim != 2 or gt.ndim != 2:
        raise ValueError("chamfer_terms expects (N, 3) and (M, 3) tensors")
    pred = _as_float32(pred)
    gt = _as_float32(gt)
    if mode not in ("l1", "l2"):
        raise ValueError(f"mode must be 'l1' or 'l2', got {mode!r}")

    num_pred = pred.shape[0]
    chunk = int(chunk_size) if chunk_size else max(1, 4_000_000 // max(1, gt.shape[0]))
    chunk = max(1, min(chunk, num_pred))

    pred2gt_sum = pred.new_zeros(())
    gt2pred_min = gt.new_full((gt.shape[0],), float("inf"))
    for start in range(0, num_pred, chunk):
        block = pred[start:start + chunk]
        distances = torch.cdist(block, gt)  # (chunk, M) Euclidean
        if mode == "l2":
            distances = distances.square()  # squared distances before averaging
        pred2gt_sum = pred2gt_sum + distances.min(dim=1).values.sum()
        gt2pred_min = torch.minimum(gt2pred_min, distances.min(dim=0).values)

    pred2gt = pred2gt_sum / num_pred
    gt2pred = gt2pred_min.sum() / gt.shape[0]
    return {"pred2gt": pred2gt, "gt2pred": gt2pred, "total": pred2gt + gt2pred}


def chamfer_distance(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mode: str = "l2",
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Symmetric Chamfer distance (sum of the two one-sided means)."""
    return chamfer_terms(pred, gt, mode=mode, chunk_size=chunk_size)["total"]


class ChamferLoss(torch.nn.Module):
    """Module wrapper so the loss can be placed in a registry / logged uniformly."""

    def __init__(self, mode: str = "l2", chunk_size: Optional[int] = None):
        super().__init__()
        self.mode = mode
        self.chunk_size = chunk_size

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return chamfer_distance(pred, gt, mode=self.mode, chunk_size=self.chunk_size)
