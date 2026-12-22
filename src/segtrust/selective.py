"""Seçici tahmin: belirsiz görüntüleri uzmana bırakmanın kazancı ve hata yakalama başarısı."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import rankdata


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney ile AUROC; eşit skorlar yarım sayılır. Tek sınıf varsa NaN."""
    labels = np.asarray(labels).astype(bool)
    pos, neg = int(labels.sum()), int((~labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    return float((rankdata(scores)[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def risk_coverage(risk: np.ndarray, uncertainty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """En güvenilirden başlayarak k görüntü tutulduğunda ortalama risk (1 - Dice)."""
    order = np.argsort(uncertainty, kind="stable")
    k = np.arange(1, len(order) + 1)
    return k / len(order), np.cumsum(np.asarray(risk)[order]) / k


def aurc(risk: np.ndarray, uncertainty: np.ndarray) -> float:
    """Risk-kapsama eğrisinin altındaki alan (düşük iyi)."""
    return float(risk_coverage(risk, uncertainty)[1].mean())


def normalized_aurc_gain(risk: np.ndarray, uncertainty: np.ndarray) -> float:
    """0 = rastgele sıralama, 1 = kusursuz (gerçek hataya göre) sıralama."""
    random, oracle = float(np.mean(risk)), aurc(risk, risk)
    return (random - aurc(risk, uncertainty)) / max(random - oracle, 1e-12)


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, seed: int = 0, n_boot: int = 2000) -> tuple[float, float]:
    """Görüntüler üzerinde yeniden örnekleme ile %95 güven aralığı; `stat` indeks dizisi alır."""
    rng = np.random.default_rng(seed)
    values = [stat(rng.integers(0, n, n)) for _ in range(n_boot)]
    return tuple(float(v) for v in np.nanpercentile(values, [2.5, 97.5]))  # type: ignore[return-value]
