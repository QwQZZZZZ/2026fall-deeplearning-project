"""Full Geodesic-HOF model: encoder -> HOF net -> parameterised mapping network."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..config import Config
from .domain import sample_domain
from .encoder import build_encoder
from .hof import HOFNetwork
from .mapping import MappingNetwork


class GeodesicHOF(nn.Module):
    """Image-conditioned embedding network ``f_I : R^3 -> R^{3+K}``.

    ``forward`` returns the embedding ``z = [x ; w]`` where ``x`` (first three
    coordinates) is the predicted 3D point and ``w`` the ``K`` geodesic lifting
    coordinates.  Distances ``||z_i - z_j||_2`` estimate surface geodesics.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hof: HOFNetwork,
        mapping: MappingNetwork,
        domain: str = "sphere_volume",
        mapping_precision: str = "fp32",
    ):
        super().__init__()
        self.encoder = encoder
        self.hof = hof
        self.mapping = mapping
        self.domain = domain
        precision = str(mapping_precision).lower()
        if precision not in ("fp32", "amp"):
            raise ValueError("model.mapping.precision must be 'fp32' or 'amp'")
        self.mapping_precision = precision

    # ------------------------------------------------------------------
    @property
    def lifting_dim(self) -> int:
        return self.mapping.out_dim - 3

    @property
    def embedding_dim(self) -> int:
        return self.mapping.out_dim

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Image -> flat mapping-network parameters ``theta``."""
        return self.hof(self.encoder(images))

    def _map(self, points: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Apply the mapping network, optionally outside the autocast region.

        The final layer produces the 3D coordinates that are compared against
        the ground truth, so ``mapping.precision="fp32"`` keeps them in full
        precision even when the encoder runs under AMP.
        """
        if self.mapping_precision == "amp":
            return self.mapping(points, theta)
        points = points.float()
        theta = theta.float()
        try:
            context = torch.autocast(device_type=points.device.type, enabled=False)
        except (RuntimeError, ValueError):  # pragma: no cover - exotic devices
            return self.mapping(points, theta)
        with context:
            return self.mapping(points, theta)

    def forward(
        self,
        images: torch.Tensor,
        points: Optional[torch.Tensor] = None,
        num_points: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Return ``(B, N, 3+K)`` embeddings for ``B`` images.

        ``points`` (``(B, N, 3)``) may be supplied for reproducibility; otherwise
        ``num_points`` samples are drawn from the canonical domain ``M``.
        """
        if points is None:
            if num_points is None:
                raise ValueError("provide either `points` or `num_points`")
            points = sample_domain(
                self.domain,
                int(num_points),
                batch_size=images.shape[0],
                device=images.device,
                generator=generator,
            )
        return self._map(points, self.encode(images))

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        num_points: int,
        chunk_size: int = 8192,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample ``num_points`` surface points in chunks (for 100k-point eval)."""
        points = sample_domain(
            self.domain,
            int(num_points),
            batch_size=images.shape[0],
            device=images.device,
            generator=generator,
        )
        theta = self.encode(images)
        embeddings = []
        for start in range(0, points.shape[1], int(chunk_size)):
            block = points[:, start:start + int(chunk_size)]
            embeddings.append(self._map(block, theta))
        return torch.cat(embeddings, dim=1)

    # ------------------------------------------------------------------
    def parameter_summary(self) -> Dict[str, int]:
        summary = {
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "hof": sum(p.numel() for p in self.hof.parameters()),
            "mapping": 0,  # generated dynamically from theta
            "total_trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        summary["theta_dim"] = self.mapping.param_count
        return summary


def build_model(config: Config) -> GeodesicHOF:
    """Instantiate the model from a resolved config."""
    model_cfg = config.model
    encoder = build_encoder(
        model_cfg.encoder.arch,
        in_channels=3,
        out_dim=int(model_cfg.encoder.out_dim),
        pretrained=bool(model_cfg.encoder.pretrained),
        freeze=bool(model_cfg.encoder.freeze),
        bn_track_stats=bool(model_cfg.encoder.get("bn_track_stats", True)),
    )
    mapping = MappingNetwork(
        in_dim=3,
        hidden=model_cfg.mapping.hidden,
        out_dim=3 + int(model_cfg.lifting_dim),
        activation=model_cfg.mapping.activation,
        weight_scaling=model_cfg.mapping.weight_scaling,
    )
    hof = HOFNetwork(
        in_dim=int(model_cfg.encoder.out_dim),
        hidden=model_cfg.hof.hidden,
        out_dim=mapping.param_count,
        activation=model_cfg.hof.activation,
        dropout=float(model_cfg.hof.dropout),
    )
    return GeodesicHOF(
        encoder=encoder,
        hof=hof,
        mapping=mapping,
        domain=model_cfg.domain,
        mapping_precision=model_cfg.mapping.get("precision", "fp32"),
    )
