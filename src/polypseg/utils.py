"""Tekrarlanabilirlik ve cihaz seçimi yardımcıları."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Python, NumPy ve PyTorch rastgeleliğini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def use_all_cpu_threads() -> None:
    """CPU'da PyTorch varsayılan olarak fiziksel çekirdek kadar iş parçacığı kullanır; tüm mantıksal
    çekirdekleri kullanmak eğitimde ölçülebilir hızlanma sağlar (bu projede ~2x)."""
    if not torch.cuda.is_available():
        torch.set_num_threads(os.cpu_count() or 1)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
