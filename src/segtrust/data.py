"""Görüntü/maske okuma ve model girdisi hazırlama."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_split(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_pair(root: str | Path, image_id: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """RGB uint8 görüntü ve ikili maskeyi model çözünürlüğünde döndürür."""
    root = Path(root)
    image = cv2.imread(str(root / "images" / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(root / "masks" / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise FileNotFoundError(f"{image_id} bulunamadı: {root}")
    image = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize((mask > 127).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return image, mask


def to_input(image: np.ndarray) -> np.ndarray:
    """uint8 HWC -> normalize edilmiş float32 CHW."""
    return ((image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
