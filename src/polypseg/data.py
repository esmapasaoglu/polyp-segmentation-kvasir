"""Kvasir-SEG veri kümesi, sabit train/val/test bölünmesi ve augmentasyonlar."""
from __future__ import annotations

import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "val", "test")


def list_ids(root: str | Path) -> list[str]:
    """Hem görüntüsü hem maskesi olan örneklerin kimliklerini (dosya adı, uzantısız) döner."""
    root = Path(root)
    images = {p.stem for p in (root / "images").glob("*.jpg")}
    masks = {p.stem for p in (root / "masks").glob("*.jpg")}
    return sorted(images & masks)


def make_splits(ids: list[str], seed: int = 42, ratios: tuple[float, float] = (0.8, 0.1)) -> dict[str, list[str]]:
    """Kimlikleri sabit tohumla karıştırıp %80 / %10 / %10 böler."""
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    n_train = int(len(shuffled) * ratios[0])
    n_val = int(len(shuffled) * ratios[1])
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }


def write_splits(splits: dict[str, list[str]], split_dir: str | Path) -> None:
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (split_dir / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")


def read_split(split_dir: str | Path, name: str) -> list[str]:
    if name not in SPLITS:
        raise ValueError(f"Bilinmeyen bölüm: {name}")
    path = Path(split_dir) / f"{name}.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_transforms(image_size: int, train: bool) -> A.Compose:
    """Eğitimde geometrik + renk augmentasyonu; değerlendirmede yalnızca yeniden boyutlandırma."""
    common = [A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR)]
    if train:
        aug = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), rotate=(-20, 20), p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03, p=0.5),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        ]
        common = common + aug
    return A.Compose(common + [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def load_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_mask(path: str | Path) -> np.ndarray:
    """Maskeler JPEG olduğu için kenarlarda ara değerler bulunur; 127 eşiğiyle ikilileştirilir."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return (mask > 127).astype(np.uint8)


class KvasirSegDataset(Dataset):
    """(görüntü [3,H,W] float, maske [1,H,W] float, kimlik) döner."""

    def __init__(self, root: str | Path, ids: list[str], transform: A.Compose | None = None) -> None:
        self.root = Path(root)
        self.ids = ids
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample_id = self.ids[index]
        image = load_image(self.root / "images" / f"{sample_id}.jpg")
        mask = load_mask(self.root / "masks" / f"{sample_id}.jpg")
        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        image_t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
        return image_t, mask_t, sample_id
