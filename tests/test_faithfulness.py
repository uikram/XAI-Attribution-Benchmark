"""The deletion/insertion benchmark and activation maximisation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xai_imgcls.explain import faithfulness_curves, maximise_class


def test_curves_have_matching_lengths(pixel_model, image):
    scores = faithfulness_curves(pixel_model, image, np.random.rand(32, 32), 0, step=0.1)
    assert len(scores.deletion_curve) == len(scores.insertion_curve) == len(scores.fractions)
    assert scores.fractions[0] == pytest.approx(0.0)
    assert scores.fractions[-1] == pytest.approx(1.0)


def test_curve_values_are_probabilities(pixel_model, image):
    scores = faithfulness_curves(pixel_model, image, np.random.rand(32, 32), 1, step=0.25)
    assert all(0.0 <= v <= 1.0 for v in scores.deletion_curve + scores.insertion_curve)
    assert 0.0 <= scores.deletion_auc <= 1.0
    assert 0.0 <= scores.insertion_auc <= 1.0


def test_curves_meet_at_the_endpoints(pixel_model, image):
    """Deleting nothing and inserting everything are both the original image."""
    scores = faithfulness_curves(pixel_model, image, np.random.rand(32, 32), 2, step=0.25)
    assert scores.deletion_curve[0] == pytest.approx(scores.insertion_curve[-1], abs=1e-5)


def test_an_informative_map_beats_a_random_one(pixel_model):
    """A map pointing at the pixels the model actually uses should delete faster."""
    torch.manual_seed(0)
    image = torch.rand(3, 32, 32)
    with torch.enable_grad():
        inputs = image.unsqueeze(0).clone().requires_grad_(True)
        target = int(pixel_model(inputs).argmax(1))
        pixel_model(inputs)[0, target].backward()
        gradient = inputs.grad.abs().sum(1).squeeze(0).numpy()

    informed = faithfulness_curves(pixel_model, image, gradient, target, step=0.05)
    rng = np.random.default_rng(0)
    random = faithfulness_curves(pixel_model, image, rng.random((32, 32)), target, step=0.05)
    assert informed.deletion_auc <= random.deletion_auc


def test_mismatched_attribution_shape_is_rejected(pixel_model, image):
    with pytest.raises(ValueError, match="does not match"):
        faithfulness_curves(pixel_model, image, np.zeros((16, 16)), 0)


@pytest.mark.parametrize("step", [0.0, 0.9, -0.1])
def test_invalid_step_is_rejected(pixel_model, image, step):
    with pytest.raises(ValueError, match="step"):
        faithfulness_curves(pixel_model, image, np.zeros((32, 32)), 0, step=step)


def test_activation_maximisation_returns_a_displayable_image(pixel_model):
    result = maximise_class(pixel_model, 2, iterations=6, seed=0)
    assert result.image.shape == (32, 32, 3)
    assert result.image.min() >= 0.0 and result.image.max() <= 1.0
    assert np.isfinite(result.final_logit)
    assert result.class_index == 2


def test_activation_maximisation_increases_the_target_logit(pixel_model):
    """Gradient ascent must actually raise the score it is maximising."""
    torch.manual_seed(0)
    start = (0.5 + 0.05 * torch.randn(1, 3, 32, 32)).clamp(0, 1)
    with torch.no_grad():
        before = float(pixel_model(start)[0, 3])
    result = maximise_class(pixel_model, 3, iterations=60, seed=0)
    assert result.final_logit > before


def test_activation_maximisation_is_reproducible(pixel_model):
    first = maximise_class(pixel_model, 1, iterations=8, seed=5).image
    second = maximise_class(pixel_model, 1, iterations=8, seed=5).image
    assert np.allclose(first, second)


def test_activation_maximisation_rejects_a_raw_model(simple_network):
    with pytest.raises(ValueError, match="PixelSpaceModel"):
        maximise_class(simple_network, 0, iterations=2)


def test_activation_maximisation_rejects_a_bad_class(pixel_model):
    with pytest.raises(ValueError, match="out of range"):
        maximise_class(pixel_model, 42, iterations=2)
