"""Every explainability method, its contract and its failure modes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xai_imgcls.explain import (
    Explanation,
    GradCAM,
    GradCAMPlusPlus,
    available_methods,
    build_explainer,
    build_explainers,
    method_info,
    normalize_map,
    sample_background,
)
from xai_imgcls.explain.base import ExplainerError


@pytest.fixture
def explainers(pixel_model, config, background):
    return build_explainers(
        available_methods(),
        pixel_model,
        config.explain,
        device="cpu",
        seed=0,
        background=background,
    )


@pytest.mark.parametrize("method", available_methods())
def test_every_method_returns_a_valid_map(method, explainers, image):
    explanation = explainers[method].explain(image, target=1)
    assert isinstance(explanation, Explanation)
    assert explanation.attribution.shape == (32, 32)
    assert np.isfinite(explanation.attribution).all()
    assert explanation.target == 1
    assert explanation.seconds > 0
    assert explanation.method == method


@pytest.mark.parametrize("method", available_methods())
def test_attribution_is_not_constant(method, explainers, image):
    """A flat map would mean the method produced no signal at all."""
    attribution = explainers[method].explain(image, target=1).attribution
    assert attribution.std() > 0


@pytest.mark.parametrize("method", ["gradcam", "gradcam_pp", "rise"])
def test_heatmap_methods_are_non_negative_and_scaled(method, explainers, image):
    attribution = explainers[method].explain(image, target=0).attribution
    assert attribution.min() >= 0.0
    assert attribution.max() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("method", ["integrated_gradients", "shap"])
def test_signed_methods_keep_both_signs_available(method, explainers, image):
    attribution = explainers[method].explain(image, target=0).attribution
    assert np.abs(attribution).max() == pytest.approx(1.0, abs=1e-5)


def test_target_defaults_to_the_prediction(explainers, image, pixel_model):
    with torch.no_grad():
        predicted = int(pixel_model(image.unsqueeze(0)).argmax(1))
    assert explainers["gradcam"].explain(image).target == predicted


def test_gradcam_and_gradcam_pp_differ(pixel_model, image):
    """Identical outputs would mean the ++ weighting rule was not applied."""
    plain = GradCAM(pixel_model).explain(image, 2).attribution
    plus = GradCAMPlusPlus(pixel_model).explain(image, 2).attribution
    assert plain.shape == plus.shape
    assert not np.allclose(plain, plus)


def test_rise_is_reproducible_for_a_fixed_seed(pixel_model, config):
    image = torch.rand(3, 32, 32)
    first = build_explainer("rise", pixel_model, config.explain, seed=11, num_masks=40)
    second = build_explainer("rise", pixel_model, config.explain, seed=11, num_masks=40)
    assert np.allclose(first.explain(image, 0).attribution, second.explain(image, 0).attribution)


def test_lime_exposes_segment_masks(explainers, image):
    extra = explainers["lime"].explain(image, 0).extra
    assert extra["num_segments"] >= 2
    assert extra["positive_mask"].shape == (32, 32)
    assert extra["signed_image"].shape == (32, 32, 3)


def test_integrated_gradients_reports_its_convergence_gap(explainers, image):
    extra = explainers["integrated_gradients"].explain(image, 0).extra
    assert np.isfinite(extra["convergence_delta"])
    assert extra["steps"] >= 2


def test_shap_records_which_backend_ran(explainers, image):
    assert explainers["shap"].explain(image, 0).extra["backend"] in {"shap", "captum"}


def test_shap_without_background_is_rejected(pixel_model, config):
    with pytest.raises(ExplainerError, match="background"):
        build_explainer("shap", pixel_model, config.explain)


def test_explainer_rejects_a_non_pixel_space_model(simple_network):
    with pytest.raises(ExplainerError, match="PixelSpaceModel"):
        GradCAM(simple_network)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (torch.rand(1, 32, 32), "3-channel"),
        (torch.rand(3, 32, 32) * 4, r"\[0, 1\]"),
    ],
)
def test_invalid_images_are_rejected(explainers, bad, match):
    with pytest.raises(ExplainerError, match=match):
        explainers["gradcam"].explain(bad, 0)


def test_out_of_range_target_is_rejected(explainers, image):
    with pytest.raises(ExplainerError, match="out of range"):
        explainers["gradcam"].explain(image, 99)


def test_unknown_method_lists_alternatives(pixel_model, config):
    with pytest.raises(KeyError, match="Available"):
        build_explainers(["gradcam", "nope"], pixel_model, config.explain)


def test_registry_metadata_is_complete():
    for info in method_info():
        assert info["kind"] in {"heatmap", "signed", "superpixel"}
        assert info["description"]


def test_explanation_rejects_non_two_dimensional_maps():
    with pytest.raises(ExplainerError, match="2-D"):
        Explanation("x", "X", np.zeros((3, 4, 5)), "heatmap", 0, 0.1)


def test_explanation_rejects_non_finite_maps():
    with pytest.raises(ExplainerError, match="NaN"):
        Explanation("x", "X", np.full((4, 4), np.nan), "heatmap", 0, 0.1)


def test_normalize_map_handles_a_constant_input():
    assert np.allclose(normalize_map(np.ones((4, 4))), 0.0)


def test_normalize_map_signed_keeps_sign():
    out = normalize_map(np.array([[-4.0, 2.0]]), signed=True)
    assert out.min() == pytest.approx(-1.0)
    assert out.max() == pytest.approx(0.5)


def test_positive_part_helper(explainers, image):
    explanation = explainers["integrated_gradients"].explain(image, 0)
    assert explanation.positive.min() >= 0.0


def test_sample_background_is_bounded(dataset):
    tensor = sample_background(dataset, 4, seed=0)
    assert tensor.shape == (4, 3, 32, 32)
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0


def test_sample_background_caps_at_dataset_size(dataset):
    assert sample_background(dataset, 10_000, seed=0).shape[0] == len(dataset)


def test_lime_produces_enough_superpixels(pixel_model, config, dataset):
    """LIME's own quickshift default yields 1-3 segments at 32x32.

    With so few segments the explanation carries almost no spatial information,
    so the project defaults to SLIC. This guards against the default drifting
    back.
    """
    explainer = build_explainer("lime", pixel_model, config.explain, seed=0)
    extra = explainer.explain(dataset.display_image(0), 0).extra
    assert extra["num_segments"] >= 8, "LIME segmentation is too coarse for 32x32 inputs"


@pytest.mark.parametrize("mode", ["slic", "quickshift"])
def test_both_lime_segmentations_work(pixel_model, config, dataset, mode):
    cfg = config.with_overrides([f"explain.lime_segmentation={mode}"]).explain
    explanation = build_explainer("lime", pixel_model, cfg, seed=0).explain(
        dataset.display_image(1), 0
    )
    assert explanation.extra["num_segments"] >= 4
    assert explanation.attribution.std() > 0


def test_unknown_lime_segmentation_is_rejected(pixel_model, config):
    from xai_imgcls.explain.perturbation import LimeExplainer

    with pytest.raises(ExplainerError, match="unsupported segmentation"):
        LimeExplainer(pixel_model, segmentation="watershed")
