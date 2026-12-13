"""Lightweight 3-Conv CNN architecture for 3-class TrashNet classification.
Owner: 毛宇航 (Model Architecture & Training Pipeline)
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn


class TrashCNN(nn.Module):
    """Lightweight 3-block CNN with BatchNorm, AdaptiveAvgPool, and Dropout."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.35):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.gap = nn.AdaptiveAvgPool2d((2, 2))
        self.drop1 = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(128 * 2 * 2, 128)
        self.relu4 = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(p=dropout * 0.7)
        self.fc_out = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.drop1(x)
        x = self.relu4(self.fc1(x))
        x = self.drop2(x)
        return self.fc_out(x)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def get_layer_spec_rows(model: TrashCNN) -> List[Dict[str, str]]:
    """Exact layer-by-layer specification for Report Table 4.2."""
    return [
        {
            "layer": "Input",
            "shape": "3×96×96 → 3×96×96",
            "kernel": "--",
            "stride": "--",
            "padding": "--",
            "channels": "3",
            "act": "--",
            "params": "--",
        },
        {
            "layer": "Conv 1 + BN 1",
            "shape": "3×96×96 → 32×96×96",
            "kernel": "3×3",
            "stride": "1",
            "padding": "1",
            "channels": "32",
            "act": "ReLU",
            "params": f"{count_params(model.conv1) + count_params(model.bn1):,}",
        },
        {
            "layer": "Pool 1 (MaxPool)",
            "shape": "32×96×96 → 32×48×48",
            "kernel": "2×2",
            "stride": "2",
            "padding": "0",
            "channels": "32",
            "act": "--",
            "params": "0",
        },
        {
            "layer": "Conv 2 + BN 2",
            "shape": "32×48×48 → 64×48×48",
            "kernel": "3×3",
            "stride": "1",
            "padding": "1",
            "channels": "64",
            "act": "ReLU",
            "params": f"{count_params(model.conv2) + count_params(model.bn2):,}",
        },
        {
            "layer": "Pool 2 (MaxPool)",
            "shape": "64×48×48 → 64×24×24",
            "kernel": "2×2",
            "stride": "2",
            "padding": "0",
            "channels": "64",
            "act": "--",
            "params": "0",
        },
        {
            "layer": "Conv 3 + BN 3",
            "shape": "64×24×24 → 128×24×24",
            "kernel": "3×3",
            "stride": "1",
            "padding": "1",
            "channels": "128",
            "act": "ReLU",
            "params": f"{count_params(model.conv3) + count_params(model.bn3):,}",
        },
        {
            "layer": "Pool 3 (MaxPool)",
            "shape": "128×24×24 → 128×12×12",
            "kernel": "2×2",
            "stride": "2",
            "padding": "0",
            "channels": "128",
            "act": "--",
            "params": "0",
        },
        {
            "layer": "AdaptiveAvgPool + Flatten",
            "shape": "128×12×12 → 512",
            "kernel": "输出2×2",
            "stride": "--",
            "padding": "--",
            "channels": "512",
            "act": "--",
            "params": "0",
        },
        {
            "layer": "Dropout 1 + FC 1",
            "shape": "512 → 128",
            "kernel": "--",
            "stride": "--",
            "padding": "--",
            "channels": "128",
            "act": "ReLU",
            "params": f"{count_params(model.fc1):,}",
        },
        {
            "layer": "Dropout 2 + Output",
            "shape": "128 → 3",
            "kernel": "--",
            "stride": "--",
            "padding": "--",
            "channels": "3",
            "act": "Softmax（推理）",
            "params": f"{count_params(model.fc_out):,}",
        },
    ]
