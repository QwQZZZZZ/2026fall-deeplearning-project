"""Shared helpers for the training and evaluation loops."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import torch

__all__ = ["move_batch", "GeoCache", "amp_settings", "describe_amp"]


def move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move every tensor in a collated batch to ``device`` (non-blocking)."""
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


class GeoCache:
    """Tiny GPU-side cache for the dense geodesic matrix of the current object.

    The sampler visits all views of one object consecutively, so a single-entry
    cache avoids re-uploading a ``G x G`` matrix 24 times per object while
    keeping GPU memory bounded.
    """

    def __init__(self, capacity: int = 2):
        self.capacity = max(1, int(capacity))
        self._items: "OrderedDict[str, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()

    def get(
        self,
        key: str,
        geo_points: torch.Tensor,
        geo_dist: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cached = self._items.get(key)
        if cached is not None:
            self._items.move_to_end(key)
            return cached
        points_device = geo_points.to(device, non_blocking=True)
        dist_device = geo_dist.to(device, non_blocking=True)
        self._items[key] = (points_device, dist_device)
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)
        return points_device, dist_device


def amp_settings(config, device: torch.device) -> Tuple[bool, Optional[torch.dtype], bool]:
    """Return ``(enabled, dtype, use_grad_scaler)`` for the requested AMP mode."""
    requested = str(config.optim.amp).lower()
    if requested in ("off", "none", "false"):
        return False, None, False
    if device.type != "cuda":
        return False, None, False

    major = torch.cuda.get_device_capability(device)[0]
    if requested == "auto":
        if major >= 8:
            return True, torch.bfloat16, False  # Ampere+ (A100, RTX 30/40, L40, ...)
        return True, torch.float16, True  # V100/T4/...: fp16 + loss scaling
    if requested in ("bf16", "bfloat16"):
        if major < 8:  # pragma: no cover - depends on hardware
            raise RuntimeError("bf16 AMP needs an Ampere-or-newer GPU")
        return True, torch.bfloat16, False
    if requested in ("fp16", "float16", "half"):
        return True, torch.float16, True
    raise ValueError(f"unknown optim.amp mode {config.optim.amp!r}")


def describe_amp(enabled: bool, dtype: Optional[torch.dtype], scaler: bool) -> str:
    if not enabled:
        return "off"
    return f"{str(dtype).replace('torch.', '')}{' + grad scaler' if scaler else ''}"
