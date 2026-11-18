"""ResNet-18 image encoder producing a 512-d feature vector.

Geodesic-HOF's supplementary only states that an image encoder produces a
512-dimensional feature, and its patent (US11380061B2) says the encoder is
trained *from scratch* ("without using any pre-trained weights").  The exact
backbone is not specified, so this reproduction uses ResNet-18 (the standard
OccNet-style choice for this data pipeline), trained from scratch by default.

Set ``model.encoder.pretrained=true`` to initialise from ImageNet weights
(requires torchvision).

BatchNorm with batch size 1
---------------------------
The paper trains with batch size 1, so BatchNorm normalises each image with its
*own* spatial statistics during training but with running averages at inference.
That train/eval mismatch is amplified by the hypernetwork (theta controls the
mapping weights) and can make predictions explode on unseen images.  Setting
``model.encoder.bn_track_stats=false`` makes BN use batch statistics in both
modes, removing the mismatch; ``configs/paper_stable.yaml`` does this.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        bn_track_stats: bool = True,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels, track_running_stats=bn_track_stats)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels, track_running_stats=bn_track_stats)
        self.downsample: Optional[nn.Module] = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels, track_running_stats=bn_track_stats),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - trivial
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18Encoder(nn.Module):
    """ResNet-18 trunk with the classification head replaced by a 512-d feature."""

    def __init__(
        self,
        in_channels: int = 3,
        out_dim: int = 512,
        pretrained: bool = False,
        freeze: bool = False,
        bn_track_stats: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        self.bn_track_stats = bool(bn_track_stats)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64, track_running_stats=self.bn_track_stats),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Identity() if self.out_dim == 512 else nn.Linear(512, self.out_dim)

        self._init_weights()
        if pretrained:
            self._load_pretrained()
        if freeze:
            for parameter in self.parameters():
                parameter.requires_grad = False
            self.eval()

    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_channels, out_channels, stride, self.bn_track_stats)]
        layers += [BasicBlock(out_channels, out_channels, 1, self.bn_track_stats)
                   for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def _load_pretrained(self) -> None:  # pragma: no cover - needs torchvision/network
        try:
            import torchvision.models as models

            weights = models.ResNet18_Weights.IMAGENET1K_V1
            reference = models.resnet18(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                "model.encoder.pretrained=true needs torchvision with downloadable "
                "ImageNet weights; install torchvision or set it to false."
            ) from exc
        state = {key: value for key, value in reference.state_dict().items()
                 if not key.startswith("fc.")}
        if not self.bn_track_stats:
            # BN has no running buffers when track_running_stats=False.
            state = {key: value for key, value in state.items()
                     if ".running_" not in key and ".num_batches_tracked" not in key}
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys loading ImageNet encoder: {unexpected}")
        del missing

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.stem(images)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        features = self.pool(features).flatten(1)
        return self.proj(features)


class SmallCNNEncoder(nn.Module):
    """Lightweight 512-d encoder used by the CPU smoke tests.

    Keeps the same interface/output dimension as :class:`ResNet18Encoder` but is
    ~100x cheaper, which makes end-to-end tests runnable without a GPU.
    """

    def __init__(self, in_channels: int = 3, out_dim: int = 512, bn_track_stats: bool = True):
        super().__init__()
        channels = (32, 64, 128, 256)
        blocks = []
        current = in_channels
        for channel in channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(current, channel, 3, 2, 1, bias=False),
                nn.BatchNorm2d(channel, track_running_stats=bn_track_stats),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, 3, 1, 1, bias=False),
                nn.BatchNorm2d(channel, track_running_stats=bn_track_stats),
                nn.ReLU(inplace=True),
            ))
            current = channel
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(channels[-1], out_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # pragma: no cover - trivial
        return self.proj(self.pool(self.features(images)).flatten(1))


def build_encoder(arch: str = "resnet18", **kwargs) -> nn.Module:
    arch = arch.lower()
    if arch in ("resnet18", "resnet-18"):
        return ResNet18Encoder(**kwargs)
    if arch in ("smallcnn", "small_cnn", "tiny"):
        return SmallCNNEncoder(
            in_channels=kwargs.get("in_channels", 3),
            out_dim=kwargs.get("out_dim", 512),
            bn_track_stats=kwargs.get("bn_track_stats", True),
        )
    raise ValueError(f"unknown encoder architecture {arch!r}")
