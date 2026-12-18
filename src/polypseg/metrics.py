"""Görüntü başına hesaplanıp ortalaması alınan segmentasyon metrikleri (Kvasir-SEG literatüründeki gibi)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


def confusion(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """İkili tahmin ve hedef [B,1,H,W] için görüntü başına TP, FP, FN, TN."""
    pred = pred.bool()
    target = target.bool()
    dims = (1, 2, 3)
    tp = (pred & target).sum(dims).float()
    fp = (pred & ~target).sum(dims).float()
    fn = (~pred & target).sum(dims).float()
    tn = (~pred & ~target).sum(dims).float()
    return tp, fp, fn, tn


def per_image_scores(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> dict[str, torch.Tensor]:
    """Dice, IoU, precision, recall, piksel doğruluğu. İki maske de boşsa skor 1 kabul edilir."""
    tp, fp, fn, tn = confusion(pred, target)
    both_empty = (tp + fp + fn) == 0
    dice = torch.where(both_empty, torch.ones_like(tp), 2 * tp / (2 * tp + fp + fn + eps))
    iou = torch.where(both_empty, torch.ones_like(tp), tp / (tp + fp + fn + eps))
    precision = torch.where((tp + fp) == 0, both_empty.float(), tp / (tp + fp + eps))
    recall = torch.where((tp + fn) == 0, torch.ones_like(tp), tp / (tp + fn + eps))
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    return {"dice": dice, "iou": iou, "precision": precision, "recall": recall, "accuracy": accuracy}


@dataclass
class MetricTracker:
    """Partiler boyunca görüntü başına skorları biriktirir."""

    scores: dict[str, list[float]] = field(default_factory=dict)
    ids: list[str] = field(default_factory=list)

    def update(self, pred: torch.Tensor, target: torch.Tensor, ids: list[str] | None = None) -> None:
        for name, values in per_image_scores(pred, target).items():
            self.scores.setdefault(name, []).extend(values.cpu().tolist())
        if ids is not None:
            self.ids.extend(ids)

    def mean(self) -> dict[str, float]:
        return {name: float(np.mean(values)) for name, values in self.scores.items()}

    def std(self) -> dict[str, float]:
        return {name: float(np.std(values)) for name, values in self.scores.items()}
