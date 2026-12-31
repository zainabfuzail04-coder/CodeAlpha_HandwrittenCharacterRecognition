"""Custom CNN architecture for MNIST digits and EMNIST Balanced characters."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two Conv-BN-ReLU layers followed by MaxPool and spatial Dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop = nn.Dropout2d(p=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.relu1(self.bn1(self.conv1(x)))
        feat = self.relu2(self.bn2(self.conv2(x)))
        out = self.drop(self.pool(feat))
        return out, feat


class CharacterCNN(nn.Module):
    """3-block custom CNN designed for 28x28 grayscale handwritten characters.

    Spatial dimensions:
      Input:  (B, 1, 28, 28)
      Block1: (B, c1, 14, 14)   [pre-pool feature map: 28x28]
      Block2: (B, c2, 7, 7)     [pre-pool feature map: 14x14]
      Block3: (B, c3, 3, 3)     [pre-pool feature map: 7x7 -> Grad-CAM target]
      Head:   Flatten + Linear -> BN -> ReLU -> Dropout -> Linear(num_classes)
    """

    def __init__(
        self,
        num_classes: int,
        channels: Tuple[int, int, int] = (32, 64, 128),
        hidden_dim: int = 256,
        conv_dropout: float = 0.15,
        fc_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.conv_dropout = conv_dropout
        self.fc_dropout = fc_dropout

        c1, c2, c3 = channels
        self.block1 = ConvBlock(1, c1, dropout=conv_dropout * 0.5)
        self.block2 = ConvBlock(c1, c2, dropout=conv_dropout)
        self.block3 = ConvBlock(c2, c3, dropout=conv_dropout)

        flat_dim = c3 * 3 * 3
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=fc_dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.block1(x)
        x, _ = self.block2(x)
        x, _ = self.block3(x)
        return self.classifier(x)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run forward pass returning logits and pre-pool feature maps for explainability."""
        x, f1 = self.block1(x)
        x, f2 = self.block2(x)
        x, f3 = self.block3(x)
        logits = self.classifier(x)
        return logits, {"block1": f1, "block2": f2, "block3": f3}

    def config_dict(self) -> Dict:
        return {
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "hidden_dim": self.hidden_dim,
            "conv_dropout": self.conv_dropout,
            "fc_dropout": self.fc_dropout,
        }


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def describe_architecture(model: CharacterCNN) -> List[Dict[str, str]]:
    """Return a clean human-readable layer table derived directly from the live PyTorch model."""
    c1, c2, c3 = model.channels
    return [
        {"stage": "Input", "layers": "Grayscale normalized tensor", "output_shape": "(1, 28, 28)", "params": "0"},
        {
            "stage": "Conv Block 1",
            "layers": f"2× [Conv2d(3×3, {c1}) + BN + ReLU] → MaxPool(2) → Dropout2d",
            "output_shape": f"({c1}, 14, 14)",
            "params": f"{sum(p.numel() for p in model.block1.parameters()):,}",
        },
        {
            "stage": "Conv Block 2",
            "layers": f"2× [Conv2d(3×3, {c2}) + BN + ReLU] → MaxPool(2) → Dropout2d",
            "output_shape": f"({c2}, 7, 7)",
            "params": f"{sum(p.numel() for p in model.block2.parameters()):,}",
        },
        {
            "stage": "Conv Block 3",
            "layers": f"2× [Conv2d(3×3, {c3}) + BN + ReLU] → MaxPool(2) → Dropout2d",
            "output_shape": f"({c3}, 3, 3)",
            "params": f"{sum(p.numel() for p in model.block3.parameters()):,}",
        },
        {
            "stage": "Classifier Head",
            "layers": f"Flatten({c3*9}) → Linear({model.hidden_dim}) + BN + ReLU + Dropout({model.fc_dropout}) → Linear({model.num_classes})",
            "output_shape": f"({model.num_classes},)",
            "params": f"{sum(p.numel() for p in model.classifier.parameters()):,}",
        },
    ]
