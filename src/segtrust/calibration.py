"""Piksel düzeyinde kalibrasyon: ECE, Brier, NLL ve sıcaklık ölçekleme."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

EPS = 1e-6


def to_logit(prob: np.ndarray) -> np.ndarray:
    return logit(np.clip(prob, EPS, 1 - EPS))


def nll(prob: np.ndarray, target: np.ndarray) -> float:
    p = np.clip(prob, EPS, 1 - EPS)
    return float(-np.mean(np.where(target > 0, np.log(p), np.log1p(-p))))


def brier(prob: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prob - target) ** 2))


def reliability(prob: np.ndarray, target: np.ndarray, bins: int = 15) -> dict[str, np.ndarray]:
    """Eşit genişlikli kutularda ortalama olasılık, gözlenen polip oranı ve piksel sayısı."""
    idx = np.minimum((prob.ravel() * bins).astype(int), bins - 1)
    count = np.bincount(idx, minlength=bins).astype(float)
    safe = np.maximum(count, 1)
    return {
        "confidence": np.bincount(idx, prob.ravel().astype(float), bins) / safe,
        "frequency": np.bincount(idx, target.ravel().astype(float), bins) / safe,
        "count": count,
    }


def ece(prob: np.ndarray, target: np.ndarray, bins: int = 15) -> float:
    """Expected Calibration Error: |olasılık - gözlenen oran| farkının piksel ağırlıklı ortalaması."""
    r = reliability(prob, target, bins)
    return float(np.sum(r["count"] * np.abs(r["confidence"] - r["frequency"])) / r["count"].sum())


def fit_temperature(prob: np.ndarray, target: np.ndarray) -> float:
    """Doğrulama kümesinde NLL'yi en aza indiren tek skaler sıcaklık."""
    z = to_logit(prob)
    result = minimize_scalar(lambda t: nll(expit(z / np.exp(t)), target), bounds=(-2.5, 2.5), method="bounded")
    return float(np.exp(result.x))


def apply_temperature(prob: np.ndarray, temperature: float) -> np.ndarray:
    return expit(to_logit(prob) / temperature)


def boundary_band(mask: np.ndarray, radius: int = 8) -> np.ndarray:
    """Uzman sınırının çevresindeki bant. Kolay arka plan pikselleri ECE'yi maskeler; asıl belirsizlik buradadır."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    m = mask.astype(np.uint8)
    return cv2.dilate(m, kernel).astype(bool) & ~cv2.erode(m, kernel).astype(bool)
