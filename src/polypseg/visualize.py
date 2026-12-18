"""Tahmin görselleştirme: görüntü, gerçek maske, tahmin ve TP/FP/FN kaplaması."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# TP yeşil, FP kırmızı (fazladan işaretlenen), FN mavi (kaçırılan)
COLORS = {"tp": (40, 200, 90), "fp": (230, 50, 50), "fn": (40, 120, 255)}


def error_overlay(image: np.ndarray, pred: np.ndarray, target: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """RGB uint8 görüntü üzerine TP/FP/FN renklerini bindirir."""
    out = image.astype(np.float32).copy()
    pred, target = pred.astype(bool), target.astype(bool)
    for key, region in (("tp", pred & target), ("fp", pred & ~target), ("fn", ~pred & target)):
        out[region] = (1 - alpha) * out[region] + alpha * np.array(COLORS[key], dtype=np.float32)
    contours, _ = cv2.findContours(target.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = out.clip(0, 255).astype(np.uint8)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
    return out


def prediction_grid(
    rows: list[dict],
    path: str | Path,
    title: str | None = None,
) -> None:
    """rows: {'image','target','pred','dice','id'} sözlükleri. Her satır 4 panel."""
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n))
    axes = np.atleast_2d(axes)
    headers = ["Görüntü", "Uzman maskesi", "Tahmin", "Hata haritası"]
    for i, row in enumerate(rows):
        panels = [
            row["image"],
            row["target"],
            row["pred"],
            error_overlay(row["image"], row["pred"], row["target"]),
        ]
        for j, panel in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(panel, cmap="gray" if panel.ndim == 2 else None, vmin=0, vmax=1 if panel.ndim == 2 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(headers[j], fontsize=11)
        axes[i, 0].set_ylabel(f"Dice {row['dice']:.3f}", fontsize=11)
    if title:
        fig.suptitle(title, fontsize=13)
    fig.text(0.5, 0.005, "Yeşil: doğru  ·  Kırmızı: fazladan işaretlenen  ·  Mavi: kaçırılan  ·  Beyaz çizgi: uzman sınırı",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97 if title else 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
