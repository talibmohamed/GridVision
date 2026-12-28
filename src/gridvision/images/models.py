"""Two explicit Torchvision models and their upper-layer training policies."""

from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
from torchvision import models, transforms

from gridvision.data.common import checksum

NAMES = ("resnet18", "efficientnet-b0")


def make_model(name, pretrained=True):
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights if pretrained else None)
        model.fc = nn.Linear(512, 10)
    elif name == "efficientnet-b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights if pretrained else None)
        model.classifier[1] = nn.Linear(1280, 10)
    else:
        raise ValueError(f"Unknown image model: {name}")
    return model, weights


def image_transforms(weights):
    validation = weights.transforms()
    training = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                224,
                scale=(0.85, 1.0),
                ratio=(0.9, 1.1),
                interpolation=validation.interpolation,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(validation.mean, validation.std),
        ]
    )
    return training, validation


def set_stage(model, name, stage):
    """Freeze everything, then explicitly enable the intended parameters."""
    model.requires_grad_(False)
    head = model.fc if name == "resnet18" else model.classifier
    head.requires_grad_(True)
    if stage == "finetune":
        upper = model.layer4 if name == "resnet18" else model.features[6:]
        upper.requires_grad_(True)
    elif stage != "head":
        raise ValueError("stage must be head or finetune")
    training_mode(model, name, stage)


def training_mode(model, name, stage):
    model.eval()
    (model.fc if name == "resnet18" else model.classifier).train()
    if stage == "finetune":
        (model.layer4 if name == "resnet18" else model.features[6:]).train()
    # Keep running statistics fixed even inside the trainable upper blocks.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def make_optimizer(model, name, stage, settings):
    head = model.fc if name == "resnet18" else model.classifier
    groups = [{"params": list(head.parameters()), "lr": settings.head_lr}]
    if stage == "finetune":
        groups[0]["lr"] = settings.finetune_head_lr
        upper = model.layer4 if name == "resnet18" else model.features[6:]
        groups.append({"params": list(upper.parameters()), "lr": settings.backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=settings.weight_decay)


def weight_record(weights):
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
    preset = weights.transforms()
    return {
        "enum": str(weights),
        "url": weights.url,
        "sha256": checksum(path),
        "validation_transform": str(preset),
        "training_scale": [0.85, 1.0],
        "training_ratio": [0.9, 1.1],
        "horizontal_flip_probability": 0.5,
    }
