"""Dice + BCE birleşik kaybı."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Görüntü başına yumuşak Dice kaybının ortalaması. logits/target: [B,1,H,W]."""
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * target).sum(dims)
    union = probs.sum(dims) + target.sum(dims)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


class DiceBCELoss(nn.Module):
    """BCE piksel düzeyinde kararlı gradyan verir; Dice ise sınıf dengesizliğine (küçük polipler) dayanıklıdır."""

    def __init__(self, dice_weight: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= dice_weight <= 1.0:
            raise ValueError("dice_weight 0 ile 1 arasında olmalı")
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        dice = soft_dice_loss(logits, target)
        return self.dice_weight * dice + (1 - self.dice_weight) * bce
