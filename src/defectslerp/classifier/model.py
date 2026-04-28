"""Classifier architecture helpers."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes: int = 4, pretrained: bool = True, dropout: float = 0.5) -> Any:
    """Build ImageNet-initialized ResNet-18 with a dropout + linear head."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model
