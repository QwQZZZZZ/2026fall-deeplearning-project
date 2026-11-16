"""Image-conditioned mapping network whose weights are produced by the HOF net.

``f_I : R^3 -> R^{3+K}`` is an MLP applied pointwise to samples of the canonical
domain.  Its weights and biases are *not* learned directly: they are the output
``theta`` of the higher-order function network, i.e. a hypernetwork
(HOF Eq. 1: ``theta_I = g_phi(I)``).

The flat ``theta`` vector is split into per-layer ``(weight, bias)`` blocks in a
fixed order, so the same layout is used for parameter counting, initialisation
and the forward pass.  Because an object's weights depend on its image, the
linear layers are evaluated with batched matmuls over the batch dimension.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": torch.relu,
    "leaky_relu": lambda x: torch.nn.functional.leaky_relu(x, 0.1),
    "elu": torch.nn.functional.elu,
    "silu": torch.nn.functional.silu,
}


def get_activation(name: str):
    name = name.lower()
    if name not in ACTIVATIONS:
        raise ValueError(f"unknown activation {name!r}; expected one of {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[name]


class MappingNetwork(nn.Module):
    """MLP ``R^{in_dim} -> R^{out_dim}`` parameterised by a flat ``theta`` vector.

    Parameters
    ----------
    in_dim : dimensionality of the canonical domain (3 for the unit ball).
    hidden : hidden widths; one parameter block per hidden layer plus one for
        the output layer (4 blocks in Geodesic-HOF's Figure 5).
    out_dim : ``3 + K`` (3 point coordinates + K geodesic lifting coordinates).
    weight_scaling : ``"fan_in"`` divides generated weights/biases by
        ``sqrt(fan_in)`` (a Kaiming-style normalisation that keeps the network
        well conditioned when the hypernetwork is randomly initialised);
        ``"none"`` uses the raw hypernetwork output.
    """

    def __init__(
        self,
        in_dim: int = 3,
        hidden: Sequence[int] = (128, 128, 128),
        out_dim: int = 12,
        activation: str = "relu",
        weight_scaling: str = "fan_in",
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = [int(width) for width in hidden]
        self.out_dim = int(out_dim)
        self.dims = [self.in_dim] + self.hidden + [self.out_dim]
        self.act = get_activation(activation)
        self.weight_scaling = weight_scaling
        if weight_scaling not in ("fan_in", "none"):
            raise ValueError("weight_scaling must be 'fan_in' or 'none'")

        self.param_shapes: List[Tuple[int, int]] = []
        for index in range(len(self.dims) - 1):
            self.param_shapes.append((self.dims[index + 1], self.dims[index]))  # weight
            self.param_shapes.append((self.dims[index + 1],))  # bias
        self.param_sizes = [shape[0] * shape[1] if len(shape) == 2 else shape[0]
                            for shape in self.param_shapes]
        self.param_count = int(sum(self.param_sizes))

    # ------------------------------------------------------------------
    def split_theta(self, theta: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Turn ``(B, param_count)`` into a list of ``(weight, bias)`` tensors."""
        if theta.shape[-1] != self.param_count:
            raise ValueError(
                f"theta has {theta.shape[-1]} values but the mapping network "
                f"needs {self.param_count}"
            )
        batch_size = theta.shape[0]
        chunks = torch.split(theta, self.param_sizes, dim=1)
        layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for index in range(len(self.dims) - 1):
            in_features = self.dims[index]
            out_features = self.dims[index + 1]
            weight = chunks[2 * index].reshape(batch_size, out_features, in_features)
            bias = chunks[2 * index + 1].reshape(batch_size, out_features)
            if self.weight_scaling == "fan_in":
                scale = 1.0 / math.sqrt(in_features)
                weight = weight * scale
                bias = bias * scale
            layers.append((weight, bias))
        return layers

    def forward(self, points: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Map ``(B, N, in_dim)`` points with per-image parameters ``(B, P)``."""
        if points.shape[0] != theta.shape[0]:
            raise ValueError(
                f"points batch ({points.shape[0]}) and theta batch ({theta.shape[0]}) differ"
            )
        layers = self.split_theta(theta)
        features = points
        last = len(layers) - 1
        for index, (weight, bias) in enumerate(layers):
            features = torch.baddbmm(bias.unsqueeze(1), features, weight.transpose(1, 2))
            if index != last:
                features = self.act(features)
        return features

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"dims={self.dims}, param_count={self.param_count}, "
                f"weight_scaling={self.weight_scaling}")
