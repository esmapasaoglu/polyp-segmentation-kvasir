import numpy as np
import pytest
import torch
from scipy.special import expit

from segtrust import calibration as cal
from segtrust import selective as sel
from segtrust import uncertainty as unc
from segtrust.corruptions import CORRUPTIONS
from segtrust.inference import tta_logits


def test_ece_zero_when_calibrated_and_large_when_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(np.uint8)
    assert cal.ece(p, y) < 0.01
    assert cal.ece(np.full(1000, 0.99), np.tile([0, 1], 500)) == pytest.approx(0.49)


def test_temperature_recovers_known_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 200_000)
    y = (rng.uniform(size=z.size) < expit(z)).astype(np.uint8)
    overconfident = expit(3 * z)
    t = cal.fit_temperature(overconfident, y)
    assert t == pytest.approx(3, abs=0.1)
    scaled = cal.apply_temperature(overconfident, t)
    assert cal.nll(scaled, y) < cal.nll(overconfident, y)
    assert np.array_equal(scaled > 0.5, overconfident > 0.5)  # maske değişmez


def test_boundary_band_excludes_interior_and_background():
    m = np.zeros((60, 60), np.uint8)
    m[15:45, 15:45] = 1
    band = cal.boundary_band(m, 4)
    assert band[15, 30] and not band[30, 30] and not band[2, 2]


def test_uncertainty_scores_order_confident_before_ambiguous():
    sharp = np.full((32, 32), 0.01)
    sharp[8:24, 8:24] = 0.99
    vague = np.full((32, 32), 0.3)
    vague[8:24, 8:24] = 0.6
    for f in (unc.mean_entropy, unc.normalized_entropy, unc.expected_dice_loss):
        assert f(sharp) < f(vague)
    assert unc.disagreement(np.stack([sharp, sharp])) == 0
    assert unc.disagreement(np.stack([sharp, np.roll(sharp, 16, 1)])) > 0.9


def test_expected_dice_of_empty_prediction_is_fully_uncertain():
    assert unc.expected_dice_loss(np.full((8, 8), 0.1)) == pytest.approx(1.0)


def test_auroc_ties_and_single_class():
    assert sel.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1
    assert sel.auroc([0, 1], [0.5, 0.5]) == 0.5
    assert np.isnan(sel.auroc([0, 0], [0.1, 0.2]))


def test_aurc_gain_bounds():
    risk = np.array([0.9, 0.1, 0.5, 0.2])
    assert sel.normalized_aurc_gain(risk, risk) == pytest.approx(1)
    assert sel.normalized_aurc_gain(risk, -risk) < 0
    cov, r = sel.risk_coverage(risk, risk)
    assert cov[-1] == 1 and r[-1] == pytest.approx(risk.mean()) and r[0] == pytest.approx(0.1)


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruptions_grow_with_severity_and_are_reproducible(name):
    image = np.random.default_rng(0).integers(60, 180, (96, 96, 3), dtype=np.uint8)
    f = CORRUPTIONS[name]
    out = [f(image, s, np.random.default_rng(5)) for s in (1, 2, 3)]
    delta = [np.abs(o.astype(int) - image).mean() for o in out]
    assert all(o.dtype == np.uint8 and o.shape == image.shape for o in out)
    assert 0 < delta[0] < delta[2]
    assert np.array_equal(out[0], f(image, 1, np.random.default_rng(5)))
    with pytest.raises(ValueError):
        f(image, 4, np.random.default_rng(0))


def test_tta_views_are_mapped_back():
    """Noktasal bir modelde tüm TTA görünümleri geri çevrildiğinde aynı olmalı."""
    image = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    out = tta_logits(lambda x: x.sum(1, keepdim=True), [image], torch.device("cpu"))
    assert out.shape == (1, 4, 16, 16)
    assert np.allclose(out[0], out[0, :1], atol=1e-5)
