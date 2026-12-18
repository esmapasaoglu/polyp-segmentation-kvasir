"""Tek görüntü veya klasör için tahmin maskesi ve kaplama üretir.

Örnek:
    python scripts/predict.py --checkpoint runs/unetpp_r34/best.pth --input ornek.jpg --out tahminler/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from polypseg.data import load_image  # noqa: E402
from polypseg.engine import load_checkpoint  # noqa: E402
from polypseg.utils import get_device  # noqa: E402

from evaluate import predict_full_res  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    color = np.zeros_like(image)
    color[mask > 0] = (0, 230, 120)
    out = cv2.addWeighted(out, 1.0, color, 0.45, 0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 120), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Görüntü dosyası veya klasör")
    parser.add_argument("--out", default="predictions")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    device = get_device()
    model, cfg = load_checkpoint(args.checkpoint, device)
    threshold = args.threshold if args.threshold is not None else cfg.train.threshold
    src = Path(args.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS) if src.is_dir() else [src]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in files:
        image = load_image(path)
        mask = (predict_full_res(model, image, cfg.data.image_size, device) > threshold).astype(np.uint8)
        cv2.imwrite(str(out / f"{path.stem}_mask.png"), mask * 255)
        cv2.imwrite(str(out / f"{path.stem}_overlay.jpg"), cv2.cvtColor(overlay(image, mask), cv2.COLOR_RGB2BGR))
        print(f"{path.name}: polip alanı %{100 * mask.mean():.1f}")


if __name__ == "__main__":
    main()
