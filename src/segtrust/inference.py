"""Eğitilmiş modelleri yükleme ve test zamanı augmentasyonu (TTA) ile logit üretme."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch

from .data import to_input

# Her görünüm kendi tersidir; bu yüzden aynı çevirme tahmini geri hizalar.
TTA_VIEWS: tuple[tuple[int, ...], ...] = ((), (-1,), (-2,), (-2, -1))


def load_model(path: str | Path, device: torch.device) -> torch.nn.Module:
    """polyp-segmentation-kvasir deposunun `best.pth` biçimini okur."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    m = ckpt["config"]["model"]
    model = getattr(smp, m["arch"])(encoder_name=m["encoder"], encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.inference_mode()
def tta_logits(model: torch.nn.Module, images: list[np.ndarray], device: torch.device) -> np.ndarray:
    """(N, görünüm, H, W) biçiminde, orijinal yöne geri çevrilmiş logitler."""
    x = torch.from_numpy(np.stack([to_input(im) for im in images])).to(device)
    views = []
    for dims in TTA_VIEWS:
        logits = model(torch.flip(x, dims) if dims else x)[:, 0]
        views.append(torch.flip(logits, dims) if dims else logits)
    return torch.stack(views, dim=1).float().cpu().numpy()
