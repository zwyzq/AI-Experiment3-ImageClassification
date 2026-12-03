#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CIFAR-10 模型：自建 CNN（含 SE 通道注意力）与适配 CIFAR 的预训练 ResNet18。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力。"""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class ConvStage(nn.Module):
    """两层 3x3 卷积 + BN + ReLU，可选 SE、池化与 Dropout。"""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool: bool = True,
        dropout: float = 0.0,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.se(x)
        x = self.pool(x)
        x = self.drop(x)
        return x


class CustomCNN(nn.Module):
    """面向 32x32 图像的自建 CNN。

    三个下采样阶段（64-128-256）后再接一个不下采样的 512 通道阶段，
    特征图由 32 -> 16 -> 8 -> 4，经全局平均池化进入分类头。
    每个阶段含 SE 注意力、BatchNorm 与 Dropout。
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3, use_se: bool = True) -> None:
        super().__init__()
        self.use_se = use_se
        self.stage1 = ConvStage(3, 64, pool=True, dropout=0.1, use_se=use_se)
        self.stage2 = ConvStage(64, 128, pool=True, dropout=0.2, use_se=use_se)
        self.stage3 = ConvStage(128, 256, pool=True, dropout=dropout, use_se=use_se)
        self.stage4 = ConvStage(256, 512, pool=False, dropout=0.0, use_se=use_se)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.classifier(x)

    def last_conv_layer(self) -> nn.Module:
        """Grad-CAM 作用的最后一层卷积。"""
        return self.stage4.conv[3]


def build_resnet18(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """将 ImageNet 预训练 ResNet18 适配到 CIFAR-10。

    用 3x3、stride=1 的 conv1 替换原 7x7、stride=2，去掉第一层 maxpool，
    以免 32x32 输入被过早下采样。新 conv1 的权重由 7x7 核双线性插值得到，
    其余层保留预训练参数；分类头改为 10 类。
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    old_weight = model.conv1.weight.data.clone()
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    if pretrained and old_weight.shape[-1] == 7:
        model.conv1.weight.data = F.interpolate(old_weight, size=(3, 3), mode="bilinear", align_corners=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def last_conv_resnet(model: nn.Module) -> nn.Module:
    return model.layer4[-1].conv2


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, **kwargs) -> nn.Module:
    name = name.lower()
    if name in {"custom", "custom_cnn", "cnn"}:
        return CustomCNN(**kwargs)
    if name in {"resnet18", "resnet"}:
        return build_resnet18(**kwargs)
    raise ValueError(f"Unknown model: {name}")
