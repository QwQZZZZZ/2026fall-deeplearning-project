"""Higher-Order Function network: image feature -> mapping-network parameters.

The HOF net is a small MLP whose output *is* the parameter vector of the
mapping network.  Geodesic-HOF's recovered Figure 5 shows
``512 -> 128 -> 128 -> 128 -> 128 -> theta``.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .mapping import get_activation


class HOFNetwork(nn.Module):
    """Hypernetwork producing ``theta`` from a 512-d image feature.

    Parameters
    ----------
    in_dim : image feature dimension (512 in the paper).
    hidden : widths of the hidden layers (four 128-wide layers in Figure 5).
    out_dim : dimension of ``theta`` (the mapping network's parameter count).
    dropout : optional dropout between hidden layers (0 in the paper).
    init_std : standard deviation of the last layer.  The mapping network
        rescales ``theta`` by ``1/sqrt(fan_in)``, so a small output layer keeps
        the initial deformation close to the origin while still leaving a
        gradient signal for the first layer's bias.
    """

    def __init__(
        self,
        in_dim: int = 512,
        hidden: Sequence[int] = (128, 128, 128, 128),
        out_dim: int = 1,
        activation: str = "relu",
        dropout: float = 0.0,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        act = get_activation(activation)

        layers = []
        current = self.in_dim
        for width in hidden:
            layers.extend([nn.Linear(current, int(width)), nn.ReLU(inplace=True)])
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            current = int(width)
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(current, self.out_dim)
        nn.init.normal_(self.head.weight, std=float(init_std))
        nn.init.zeros_(self.head.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(features))

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"in_dim={self.in_dim}, out_dim={self.out_dim}"
