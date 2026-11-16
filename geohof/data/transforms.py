"""Image loading / normalisation without a hard torchvision dependency."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
from PIL import Image

try:  # torchvision is optional; only the fallback path is needed most of the time
    import torchvision.transforms as T  # type: ignore

    _HAS_TORCHVISION = True
except Exception:  # pragma: no cover - depends on environment
    T = None  # type: ignore
    _HAS_TORCHVISION = False


class ImageTransform:
    """Resize an image to ``size`` and normalise with dataset statistics.

    The paper uses the OccNet/3D-R2N2 renderings at their native resolution
    (224x224) and ImageNet normalisation for the ResNet encoder.
    """

    def __init__(
        self,
        size: int = 224,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ):
        self.size = int(size)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    def __call__(self, image: Image.Image | np.ndarray) -> torch.Tensor:
        if isinstance(image, Image.Image):
            image = image.convert("RGB")
            if image.size != (self.size, self.size):
                image = image.resize((self.size, self.size), Image.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
        else:
            array = np.asarray(image, dtype=np.float32)
            if array.max() > 1.0:
                array = array / 255.0
            if array.ndim == 2:
                array = np.stack([array] * 3, axis=-1)
            if array.shape[0] == 3 and array.shape[-1] != 3:  # CHW input
                array = array.transpose(1, 2, 0)
        array = array.transpose(2, 0, 1)  # HWC -> CHW
        return torch.from_numpy(np.ascontiguousarray((array - self.mean) / self.std))


def load_image(path: str) -> Image.Image:
    with Image.open(path) as handle:
        return handle.convert("RGB")
