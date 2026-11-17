"""Chamfer distance used for evaluation (paper Table 1).

The Geodesic-HOF paper inherits the evaluation protocol of Occupancy Networks
(Mescheder et al., CVPR 2019), which is explicit about the convention:

* sample 100,000 points from the prediction and from the ground truth;
* ``accuracy`` = mean distance from predicted points to their nearest GT point;
* ``completeness`` = mean distance from GT points to their nearest predicted point;
* ``Chamfer-L1 = 0.5 * (accuracy + completeness)`` (OccNet ``im2mesh/eval.py``);
* express distances in units of ``1/10 * max bbox edge``, i.e. multiply by 10
  for objects normalised to a unit bounding box.

This reproduction uses OccNet's comparison convention. The supplied arXiv v1
instead describes squared, summed distances in Eq. 2; see docs/B_EVALUATION.md
for that ambiguity. Metric agreement does not establish reproduction of any
published numerical result.

``mode="l2"`` returns the mean *squared* distances instead (OccNet's
``chamfer-L2``), in which case the natural unit is (1/10)^2 and the reported
value is multiplied by 100.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..losses.chamfer import chamfer_terms

__all__ = ["chamfer_metric", "ChamferMetric", "DEFAULT_SCALES"]

#: Reporting scale that converts unit-cube distances into the paper's units.
DEFAULT_SCALES = {"l1": 10.0, "l2": 100.0}


def _to_numpy(points) -> np.ndarray:
    if isinstance(points, torch.Tensor):
        return points.detach().float().cpu().numpy()
    return np.asarray(points, dtype=np.float32)


def chamfer_metric(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mode: str = "l1",
    scale: Optional[float] = None,
    chunk_size: Optional[int] = None,
) -> Dict[str, float]:
    """Raw and scaled symmetric Chamfer distance (OccNet convention)."""
    terms = chamfer_terms(pred, gt, mode=mode, chunk_size=chunk_size)
    scale = DEFAULT_SCALES[mode] if scale is None else float(scale)
    pred2gt = float(terms["pred2gt"].detach())
    gt2pred = float(terms["gt2pred"].detach())
    total = 0.5 * (pred2gt + gt2pred)
    return {
        "pred2gt": pred2gt,
        "gt2pred": gt2pred,
        "total": total,
        "scaled": total * scale,
    }


class ChamferMetric:
    """KD-tree based Chamfer distance (CPU, exact, 100k-scale friendly).

    For 100k x 100k evaluations a SciPy ``cKDTree`` is considerably cheaper than
    materialising the distance matrix; the result is identical.
    """

    def __init__(self, mode: str = "l1", scale: Optional[float] = None):
        if mode not in ("l1", "l2"):
            raise ValueError(f"mode must be 'l1' or 'l2', got {mode!r}")
        self.mode = mode
        self.scale = DEFAULT_SCALES[mode] if scale is None else float(scale)

    def __call__(self, pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
        pred_np = _to_numpy(pred)
        gt_np = _to_numpy(gt)
        for name, points in (("pred", pred_np), ("gt", gt_np)):
            if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all():
                raise ValueError(f"{name}: expected non-empty finite points (N, 3)")
        gt_tree = cKDTree(gt_np)
        pred_tree = cKDTree(pred_np)

        prediction_to_gt = gt_tree.query(pred_np, k=1, workers=-1)[0]
        gt_to_prediction = pred_tree.query(gt_np, k=1, workers=-1)[0]
        if self.mode == "l2":
            prediction_to_gt = np.square(prediction_to_gt)
            gt_to_prediction = np.square(gt_to_prediction)

        accuracy = float(prediction_to_gt.mean())
        completeness = float(gt_to_prediction.mean())
        total = 0.5 * (accuracy + completeness)
        return {
            "pred2gt": accuracy,
            "gt2pred": completeness,
            "total": total,
            "scaled": total * self.scale,
        }
