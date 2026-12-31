"""Experimental CRNN + CTC model for variable-length synthetic word recognition."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from src.constants import CRNN_BLANK_IDX, CRNN_CLASSES


class CRNN(nn.Module):
    """Compact CNN -> Bidirectional GRU -> CTC Linear head for 32px-tall grayscale words.

    Input shape:  (B, 1, 32, W)
    CNN output:   (B, 128, 1, W // 4)
    Sequence out: (T, B, num_classes) where T = W // 4
    """

    def __init__(self, num_classes: int = len(CRNN_CLASSES), hidden_size: int = 128) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16 x W/2

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8 x W/4

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 4 x W/4

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1)),  # 1 x W/4
        )
        self.rnn = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.2,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)  # (B, 128, 1, T)
        feat = feat.squeeze(2).permute(2, 0, 1)  # (T, B, 128)
        seq, _ = self.rnn(feat)  # (T, B, 2*H)
        logits = self.fc(seq)  # (T, B, C)
        return logits


def ctc_greedy_decode(logits: torch.Tensor, classes: List[str] = CRNN_CLASSES) -> List[Tuple[str, float]]:
    """Greedy CTC collapse decoder returning (decoded_text, mean_char_confidence) per batch item."""
    probs = torch.softmax(logits, dim=-1)  # (T, B, C)
    best_p, best_i = probs.max(dim=-1)  # (T, B)
    best_p = best_p.detach().cpu().numpy()
    best_i = best_i.detach().cpu().numpy()

    results: List[Tuple[str, float]] = []
    batch_size = best_i.shape[1]
    for b in range(batch_size):
        chars: List[str] = []
        confs: List[float] = []
        prev = -1
        for t in range(best_i.shape[0]):
            idx = int(best_i[t, b])
            if idx != CRNN_BLANK_IDX and idx != prev:
                if idx < len(classes):
                    chars.append(classes[idx])
                    confs.append(float(best_p[t, b]))
            prev = idx
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        results.append(("".join(chars), avg_conf))
    return results


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]
