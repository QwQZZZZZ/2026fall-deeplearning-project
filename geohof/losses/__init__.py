"""Loss functions."""

from __future__ import annotations

from .chamfer import ChamferLoss, chamfer_distance, chamfer_terms
from .geodesic import GeodesicLoss, soft_geodesic_distances

__all__ = [
    "ChamferLoss",
    "GeodesicLoss",
    "chamfer_distance",
    "chamfer_terms",
    "soft_geodesic_distances",
]
