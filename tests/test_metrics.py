import torch

from polypseg.metrics import MetricTracker, per_image_scores


def _mask(values: list[list[int]]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.bool)[None, None]


def test_perfect_prediction_scores_one() -> None:
    m = _mask([[1, 0], [1, 1]])
    s = per_image_scores(m, m)
    for key in ("dice", "iou", "precision", "recall", "accuracy"):
        assert torch.isclose(s[key], torch.tensor([1.0])).all(), key


def test_known_overlap() -> None:
    pred = _mask([[1, 1], [0, 0]])
    target = _mask([[1, 0], [1, 0]])
    s = per_image_scores(pred, target)
    # TP=1, FP=1, FN=1 -> Dice=2/4, IoU=1/3
    assert torch.isclose(s["dice"], torch.tensor([0.5]), atol=1e-5).all()
    assert torch.isclose(s["iou"], torch.tensor([1 / 3]), atol=1e-5).all()
    assert torch.isclose(s["precision"], torch.tensor([0.5]), atol=1e-5).all()
    assert torch.isclose(s["recall"], torch.tensor([0.5]), atol=1e-5).all()


def test_both_empty_counts_as_perfect() -> None:
    empty = _mask([[0, 0], [0, 0]])
    s = per_image_scores(empty, empty)
    assert s["dice"].item() == 1.0 and s["iou"].item() == 1.0


def test_dice_iou_relation() -> None:
    torch.manual_seed(0)
    pred = torch.rand(6, 1, 16, 16) > 0.5
    target = torch.rand(6, 1, 16, 16) > 0.5
    s = per_image_scores(pred, target)
    # Dice = 2 IoU / (1 + IoU)
    assert torch.allclose(s["dice"], 2 * s["iou"] / (1 + s["iou"]), atol=1e-5)


def test_tracker_averages_per_image() -> None:
    tracker = MetricTracker()
    good = _mask([[1, 1], [1, 1]])
    bad = _mask([[0, 0], [0, 0]])
    tracker.update(torch.cat([good, bad]), torch.cat([good, good]), ["a", "b"])
    assert tracker.mean()["dice"] == 0.5
    assert tracker.ids == ["a", "b"]
