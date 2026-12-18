"""README kapak görseli: farklı boyutlarda polipler, model tahmini ve hata haritası.

Test kümesinden polip alanına göre küçükten büyüğe dört örnek seçer (yalnızca Dice ≥ 0.85 olanlar arasından).

Kullanım:
    python scripts/make_hero.py --checkpoint runs/unetpp_r34_cpu/best.pth \
        --per-image results/unetpp_r34_cpu/per_image.csv --out docs/figures/hero.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import predict_full_res  # noqa: E402
from polypseg.data import load_image, load_mask  # noqa: E402
from polypseg.engine import load_checkpoint  # noqa: E402
from polypseg.visualize import error_overlay  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--per-image", required=True)
    parser.add_argument("--out", default="docs/figures/hero.png")
    parser.add_argument("--n", type=int, default=4)
    args = parser.parse_args()

    model, cfg = load_checkpoint(args.checkpoint)
    device = next(model.parameters()).device
    root = Path(cfg.data.root)
    scores = pd.read_csv(args.per_image)
    scores["area"] = [load_mask(root / "masks" / f"{i}.jpg").mean() for i in scores.id]
    good = scores[scores.dice >= 0.85].sort_values("area").reset_index(drop=True)
    picks = good.iloc[np.linspace(0, len(good) - 1, args.n).round().astype(int)]

    fig, axes = plt.subplots(2, args.n, figsize=(3.6 * args.n, 6.4))
    for col, row in enumerate(picks.itertuples()):
        image = load_image(root / "images" / f"{row.id}.jpg")
        target = load_mask(root / "masks" / f"{row.id}.jpg")
        with torch.no_grad():
            pred = (predict_full_res(model, image, cfg.data.image_size, device) > 0.5).astype(np.uint8)
        h = 320
        resize = lambda a: cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_AREA)  # noqa: E731
        axes[0, col].imshow(resize(image))
        axes[1, col].imshow(resize(error_overlay(image, pred, target)))
        axes[0, col].set_title(f"polip alanı %{100 * row.area:.1f} · Dice {row.dice:.3f}", fontsize=10)
        for r in range(2):
            axes[r, col].axis("off")
    fig.text(0.5, 0.01, "Alt satır — yeşil: doğru · kırmızı: fazladan işaretlenen · mavi: kaçırılan · beyaz çizgi: uzman sınırı",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
