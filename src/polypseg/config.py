"""YAML yapılandırmasını tip güvenli dataclass'lara dönüştürür."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data/Kvasir-SEG"
    split_dir: str = "splits"
    image_size: int = 256
    num_workers: int = 2


@dataclass
class ModelConfig:
    arch: str = "Unet"  # Unet | UnetPlusPlus | DeepLabV3Plus | FPN
    encoder: str = "resnet34"
    encoder_weights: str | None = "imagenet"


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 8
    lr: float = 3e-4
    encoder_lr: float = 1e-4
    weight_decay: float = 1e-4
    dice_weight: float = 0.5  # kayıp = dice_weight * Dice + (1 - dice_weight) * BCE
    amp: bool = True  # sadece CUDA'da etkin olur
    early_stop_patience: int = 10
    threshold: float = 0.5


@dataclass
class Config:
    name: str = "unet_r34"
    seed: int = 42
    output_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(dc_cls: type, values: dict[str, Any] | None) -> Any:
    values = values or {}
    known = {f for f in dc_cls.__dataclass_fields__}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"{dc_cls.__name__} için bilinmeyen alan(lar): {sorted(unknown)}")
    return dc_cls(**values)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """YAML dosyasını okur; `overrides` ile 'train.epochs' gibi noktalı anahtarlar ezilebilir."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return Config(
        name=raw.get("name", "run"),
        seed=raw.get("seed", 42),
        output_dir=raw.get("output_dir", "runs"),
        data=_merge(DataConfig, raw.get("data")),
        model=_merge(ModelConfig, raw.get("model")),
        train=_merge(TrainConfig, raw.get("train")),
    )
