"""Compact GroupNorm networks used in every experiment.

GroupNorm (rather than BatchNorm) keeps client-side statistics well defined
under label skew and makes single-example behaviour deterministic.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(channels: int, groups: int = 8) -> nn.GroupNorm:
    groups = min(groups, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class SmallCNN(nn.Module):
    """28x28 grayscale backbone (~0.2M parameters)."""

    def __init__(self, num_classes: int = 10, width: int = 32):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(1, w, 3, padding=1),
            _gn(w),
            nn.ReLU(inplace=True),
            nn.Conv2d(w, 2 * w, 3, padding=1, stride=2),
            _gn(2 * w),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * w, 4 * w, 3, padding=1, stride=2),
            _gn(4 * w),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(4 * w, num_classes)

    def forward(self, x):
        z = self.features(x).flatten(1)
        return self.classifier(z)


class CifarCNN(nn.Module):
    """32x32 RGB backbone (~1.2M parameters at width 64)."""

    def __init__(self, num_classes: int = 10, width: int = 64):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1),
            _gn(w),
            nn.ReLU(inplace=True),
            nn.Conv2d(w, w, 3, padding=1, stride=2),
            _gn(w),
            nn.ReLU(inplace=True),
            nn.Conv2d(w, 2 * w, 3, padding=1),
            _gn(2 * w),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * w, 2 * w, 3, padding=1, stride=2),
            _gn(2 * w),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(2 * w, num_classes)

    def forward(self, x):
        z = self.features(x).flatten(1)
        return self.classifier(z)


class MLP(nn.Module):
    """Two-hidden-layer perceptron, the standard FL benchmark backbone."""

    def __init__(self, in_dim: int, num_classes: int = 10, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_model(
    dataset: str, num_classes: int = 10, arch: str = "mlp"
) -> nn.Module:
    if arch == "mlp":
        in_dim = 784 if dataset in ("mnist", "fmnist") else 3072
        hidden = 256 if dataset in ("mnist", "fmnist") else 512
        return MLP(in_dim, num_classes, hidden)
    if dataset in ("mnist", "fmnist"):
        return SmallCNN(num_classes)
    if dataset == "cifar10":
        return CifarCNN(num_classes)
    raise ValueError(dataset)


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

