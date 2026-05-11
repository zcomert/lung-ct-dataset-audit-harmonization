"""Model factory built on `timm` (ImageNet pretrained)."""
from __future__ import annotations

import timm
import torch.nn as nn

SUPPORTED = {"resnet50", "efficientnet_b0", "densenet121"}


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch not in SUPPORTED:
        raise ValueError(f"Unsupported arch '{arch}'. Choose from {sorted(SUPPORTED)}")
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)


def head_parameters(model: nn.Module) -> list:
    """Return only the classifier-head parameters (for head-only warm-up phase)."""
    classifier = model.get_classifier()
    return list(classifier.parameters())


def freeze_backbone(model: nn.Module) -> None:
    head = model.get_classifier()
    head_param_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) not in head_param_ids:
            p.requires_grad_(False)


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(True)
