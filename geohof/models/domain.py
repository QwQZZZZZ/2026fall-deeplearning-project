"""Sampling from the canonical domain ``M`` that the mapping network deforms.

The paper uses the **unit solid sphere** (uniform in the interior), see HOF
Appendix A.2 and Geodesic-HOF Section 3.1.  Surface and cube samplers are kept
for ablations.
"""
from __future__ import annotations

from typing import Optional

import torch

__all__ = ["sample_domain", "DOMAINS"]

DOMAINS = ("sphere_volume", "sphere_surface", "cube_surface")


def sample_domain(
    domain: str,
    num_points: int,
    batch_size: int = 1,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Return points of shape ``(batch_size, num_points, 3)`` on/in ``M``."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; expected one of {DOMAINS}")
    if num_points <= 0:
        raise ValueError("num_points must be positive")

    shape = (batch_size, num_points, 3)
    kwargs = {"device": device, "dtype": torch.float32}
    if generator is not None:
        kwargs["generator"] = generator

    if domain == "sphere_volume":
        # Uniform in the solid ball of radius 1: direction * U(0,1)^(1/3).
        direction = torch.randn(shape, **kwargs)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        radius = torch.rand(batch_size, num_points, 1, **kwargs).pow(1.0 / 3.0)
        return direction * radius
    if domain == "sphere_surface":
        direction = torch.randn(shape, **kwargs)
        return direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # cube_surface: uniform on the six faces of the unit cube (a la AtlasNet).
    points = torch.rand(shape, **kwargs) * 2.0 - 1.0
    face = torch.randint(0, 6, (batch_size, num_points, 1), **kwargs)
    axis = face // 2
    value = torch.where(face % 2 == 0, 1.0, -1.0)
    return points.scatter_(-1, axis, value)
