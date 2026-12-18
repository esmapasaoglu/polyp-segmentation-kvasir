import pytest
import torch

from polypseg.config import ModelConfig, load_config
from polypseg.models import build_model, param_groups


@pytest.mark.parametrize("arch", ["Unet", "UnetPlusPlus"])
def test_model_output_shape(arch: str) -> None:
    model = build_model(ModelConfig(arch=arch, encoder="resnet18", encoder_weights=None)).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 1, 64, 64)


def test_param_groups_cover_all_parameters() -> None:
    model = build_model(ModelConfig(encoder="resnet18", encoder_weights=None))
    groups = param_groups(model, 1e-3, 1e-4)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))


def test_unknown_arch_rejected() -> None:
    with pytest.raises(ValueError):
        build_model(ModelConfig(arch="Nope", encoder_weights=None))


def test_config_overrides(tmp_path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("name: x\ntrain:\n  epochs: 3\n", encoding="utf-8")
    cfg = load_config(path, {"train.batch_size": 4, "model.arch": "UnetPlusPlus"})
    assert cfg.train.epochs == 3 and cfg.train.batch_size == 4 and cfg.model.arch == "UnetPlusPlus"
    with pytest.raises(KeyError):
        load_config(path, {"train.typo": 1})
