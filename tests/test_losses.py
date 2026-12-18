import pytest
import torch

from polypseg.losses import DiceBCELoss, soft_dice_loss


def test_dice_loss_near_zero_for_confident_correct_logits() -> None:
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1
    logits = (target * 2 - 1) * 20
    assert soft_dice_loss(logits, target).item() < 1e-3


def test_combined_loss_is_differentiable_and_decreases() -> None:
    torch.manual_seed(0)
    target = (torch.rand(2, 1, 8, 8) > 0.5).float()
    logits = torch.zeros(2, 1, 8, 8, requires_grad=True)
    loss_fn = DiceBCELoss(0.5)
    first = loss_fn(logits, target)
    first.backward()
    with torch.no_grad():
        logits -= 5 * logits.grad
    assert loss_fn(logits, target).item() < first.item()


def test_invalid_weight_rejected() -> None:
    with pytest.raises(ValueError):
        DiceBCELoss(1.5)
