"""segmentation_models_pytorch üzerinden mimari oluşturma."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch

from .config import ModelConfig

ARCHITECTURES = {
    "Unet": smp.Unet,
    "UnetPlusPlus": smp.UnetPlusPlus,
    "DeepLabV3Plus": smp.DeepLabV3Plus,
    "FPN": smp.FPN,
}


def build_model(cfg: ModelConfig) -> torch.nn.Module:
    """Tek kanallı (polip / arka plan) logit üreten segmentasyon modeli."""
    if cfg.arch not in ARCHITECTURES:
        raise ValueError(f"Desteklenmeyen mimari: {cfg.arch}. Seçenekler: {list(ARCHITECTURES)}")
    return ARCHITECTURES[cfg.arch](
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=3,
        classes=1,
    )


def param_groups(model: torch.nn.Module, lr: float, encoder_lr: float) -> list[dict]:
    """Önceden eğitilmiş kodlayıcıya daha düşük öğrenme oranı verir (ince ayar)."""
    encoder = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in encoder_ids]
    return [{"params": encoder, "lr": encoder_lr}, {"params": rest, "lr": lr}]
