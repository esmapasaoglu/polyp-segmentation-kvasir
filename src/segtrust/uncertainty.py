"""Görüntü başına belirsizlik skorları. Hepsinde yüksek değer = daha şüpheli tahmin.

Skorlar uzman maskesi kullanmaz; yani sahada da hesaplanabilir.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

EPS = 1e-6


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = float(a.sum() + b.sum())
    return 1.0 if total == 0 else 2.0 * float((a * b).sum()) / total


def expected_dice_loss(prob: np.ndarray) -> float:
    """1 - modelin kendi olasılıklarına göre beklediği Dice (yumuşak Dice yaklaşımı)."""
    pred = prob > 0.5
    denom = float(prob.sum() + pred.sum())
    return 1.0 - 2.0 * float(prob[pred].sum()) / max(denom, EPS)


def mean_entropy(prob: np.ndarray) -> float:
    """Tüm görüntüde ortalama ikili entropi (bit)."""
    p = np.clip(prob, EPS, 1 - EPS)
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)).mean())


def normalized_entropy(prob: np.ndarray) -> float:
    """Toplam entropi / tahmin edilen polip alanı: polip boyutunun etkisini ayıklar."""
    return mean_entropy(prob) * prob.size / max(float((prob > 0.5).sum()), 1.0)


def disagreement(probs: np.ndarray) -> float:
    """Üyelerin (TTA görünümü veya model) ikili maskeleri arasındaki ortalama 1 - Dice."""
    masks = (probs > 0.5).astype(np.float32)
    return float(np.mean([1.0 - dice(masks[i], masks[j]) for i, j in combinations(range(len(masks)), 2)]))
