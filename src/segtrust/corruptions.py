"""Kolonoskopide karşılaşılan görüntü bozulmalarının sentetik karşılıkları (şiddet 1-3).

Hepsi uint8 RGB alır, uint8 RGB döndürür ve yalnızca görünümü değiştirir; maske aynı kalır.
"""
from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def _check(severity: int) -> int:
    if severity not in (1, 2, 3):
        raise ValueError("severity 1, 2 veya 3 olmalı")
    return severity - 1


def motion_blur(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Kamera hareketi: rastgele yönlü çizgisel bulanıklık."""
    k = (7, 13, 21)[_check(severity)]
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2] = 1.0
    rot = cv2.getRotationMatrix2D((k // 2, k // 2), float(rng.uniform(0, 180)), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    return cv2.filter2D(image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)


def low_light(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Yetersiz aydınlatma: doğrusal kısma ve gamma."""
    gain, gamma = ((0.7, 1.2), (0.5, 1.5), (0.35, 1.8))[_check(severity)]
    return np.clip(255.0 * gain * (image / 255.0) ** gamma, 0, 255).astype(np.uint8)


def gaussian_noise(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Sensör gürültüsü."""
    sigma = (10, 22, 38)[_check(severity)]
    return np.clip(image + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


def specular(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Islak mukozadaki parlamalar: yumuşak kenarlı beyaz elips lekeler."""
    count = (6, 14, 28)[_check(severity)]
    h, w = image.shape[:2]
    layer = np.zeros((h, w), np.float32)
    for _ in range(count):
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(2, max(3, w // 18))), int(rng.integers(2, max(3, h // 28))))
        cv2.ellipse(layer, center, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    layer = cv2.GaussianBlur(layer, (0, 0), 1.2)[..., None]
    return np.clip(image * (1 - layer) + 255.0 * layer, 0, 255).astype(np.uint8)


CORRUPTIONS: dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "motion_blur": motion_blur,
    "low_light": low_light,
    "gaussian_noise": gaussian_noise,
    "specular": specular,
}
