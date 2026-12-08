"""The web interface's non-UI logic, and the shared figure style."""

from __future__ import annotations

import numpy as np
import pytest

from xai_imgcls.evaluation.style import (
    CATEGORICAL,
    apply_style,
    attribution_display,
    class_color,
    class_colors,
    format_percent,
    legend_labels,
    line_style,
    overlay_colormap,
)
from xai_imgcls.webapp import (
    AppError,
    _attribution_image,
    _overlay,
    _trained_models,
    build_interface,
)


def test_categorical_slots_are_distinct_hex_values():
    assert len(set(CATEGORICAL)) == len(CATEGORICAL)
    assert all(c.startswith("#") and len(c) == 7 for c in CATEGORICAL)


def test_class_colours_are_stable_and_ordered():
    """A class must keep its colour across figures, so the order is fixed."""
    assert class_colors(3) == list(CATEGORICAL[:3])
    assert class_color(0) == CATEGORICAL[0]
    assert class_color(len(CATEGORICAL)) == CATEGORICAL[0]


def test_line_styles_cycle():
    assert line_style(0) != line_style(1)


def test_apply_style_is_idempotent():
    apply_style()
    apply_style()


@pytest.mark.parametrize("kind", ["heatmap", "signed", "superpixel"])
def test_attribution_display_limits(kind):
    data = np.linspace(-1, 1, 64).reshape(8, 8).astype(np.float32)
    _, _, vmin, vmax = attribution_display(data, kind)
    if kind == "heatmap":
        assert vmin == 0.0
    else:
        assert vmin == pytest.approx(-vmax), "signed maps need limits symmetric about zero"


def test_overlay_colormap_has_a_rising_alpha_ramp():
    colours = overlay_colormap()(np.linspace(0, 1, 5))
    assert colours[0, -1] < colours[-1, -1]


def test_format_percent_handles_nan():
    assert format_percent(0.5) == "50.0%"
    assert format_percent(float("nan")) == "n/a"


def test_legend_labels_include_the_value():
    assert legend_labels(["Cat"], [0.9123])[0] == "Cat (0.912)"
    assert "n/a" in legend_labels(["Cat"], [float("nan")])[0]


def test_overlay_keeps_values_in_range(image):
    display = image.permute(1, 2, 0).numpy()
    rng = np.random.default_rng(0)
    for kind, data in (("heatmap", rng.random((32, 32))), ("signed", rng.normal(size=(32, 32)))):
        blended = _overlay(display, data, kind)
        assert blended.shape == (32, 32, 3)
        assert blended.min() >= 0.0 and blended.max() <= 1.0


def test_attribution_image_is_rgb():
    rendered = _attribution_image(np.random.default_rng(0).random((32, 32)), "heatmap")
    assert rendered.shape == (32, 32, 3)


def test_constant_attribution_does_not_divide_by_zero():
    assert np.isfinite(_attribution_image(np.zeros((8, 8)), "heatmap")).all()
    assert np.isfinite(_attribution_image(np.zeros((8, 8)), "signed")).all()


def test_no_trained_models_found_in_an_empty_project(config, paths):
    assert _trained_models(config, paths) == {}


def test_interface_refuses_to_start_without_checkpoints(config, paths):
    with pytest.raises(AppError, match="xai train"):
        build_interface(config, paths, __import__("torch").device("cpu"))


def test_interface_builds_with_a_checkpoint(config, paths, simple_network, class_names):
    import torch

    from xai_imgcls.training import save_checkpoint

    save_checkpoint(
        paths.artifacts / "simple_cnn.pt",
        model=simple_network,
        model_name="simple_cnn",
        cfg=config,
        class_names=class_names,
    )
    demo = build_interface(config, paths, torch.device("cpu"))
    assert demo is not None


# --------------------------------------------------- app callbacks, end to end


@pytest.fixture
def app_classifier(config, simple_network, paths, class_names):
    from xai_imgcls.inference import Classifier
    from xai_imgcls.training import save_checkpoint

    path = save_checkpoint(
        paths.artifacts / "simple_cnn.pt",
        model=simple_network,
        model_name="simple_cnn",
        cfg=config,
        class_names=class_names,
    )
    return Classifier.from_checkpoint(path)


def test_classify_callback_returns_a_full_distribution(app_classifier, config, class_names, image):
    import torch

    from xai_imgcls.webapp import classify_image

    table, caption = classify_image(
        image.permute(1, 2, 0).numpy(), app_classifier, config, torch.device("cpu")
    )
    assert set(table) == set(class_names)
    assert sum(table.values()) == pytest.approx(1.0, abs=1e-5)
    assert "confidence" in caption


def test_classify_callback_handles_no_upload(app_classifier, config):
    import torch

    from xai_imgcls.webapp import classify_image

    table, caption = classify_image(None, app_classifier, config, torch.device("cpu"))
    assert table == {}
    assert "Upload" in caption


def test_classify_callback_reports_a_bad_image(app_classifier, config, tmp_path):
    import torch

    from xai_imgcls.webapp import classify_image

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    table, caption = classify_image(bad, app_classifier, config, torch.device("cpu"))
    assert table == {}
    assert "Could not read" in caption


def test_explain_callback_produces_a_gallery(app_classifier, config, image, background):
    from xai_imgcls.webapp import explain_image

    methods = ["gradcam", "gradcam_pp", "integrated_gradients", "lime", "rise", "shap"]
    gallery, caption, timings = explain_image(
        image.permute(1, 2, 0).numpy(), app_classifier, config, methods, background=background
    )
    # One input tile, then an overlay and an attribution tile per method.
    assert len(gallery) == 1 + 2 * len(methods)
    assert gallery[0][1] == "Input"
    assert len(timings) == len(methods)
    assert all(v >= 0 for v in timings.values())
    assert "Explaining class" in caption
    for array, label in gallery:
        assert array.ndim == 3 and array.shape[2] == 3
        assert label


def test_explain_callback_can_target_a_chosen_class(app_classifier, config, image, class_names):
    from xai_imgcls.webapp import explain_image

    _, caption, _ = explain_image(
        image.permute(1, 2, 0).numpy(), app_classifier, config, ["gradcam"], class_names[2]
    )
    assert class_names[2] in caption


def test_explain_callback_rejects_an_unknown_class(app_classifier, config, image):
    from xai_imgcls.webapp import explain_image

    gallery, caption, _ = explain_image(
        image.permute(1, 2, 0).numpy(), app_classifier, config, ["gradcam"], "Submarine"
    )
    assert gallery == []
    assert "Unknown class" in caption


def test_explain_callback_skips_shap_without_a_background(app_classifier, config, image):
    """Without the dataset, SHAP cannot run; the user is told rather than shown an error."""
    from xai_imgcls.webapp import explain_image

    gallery, caption, timings = explain_image(
        image.permute(1, 2, 0).numpy(), app_classifier, config, ["gradcam", "shap"], background=None
    )
    assert "shap" not in {k.lower() for k in timings}
    assert "SHAP was skipped" in caption
    assert gallery


def test_explain_callback_with_no_methods(app_classifier, config, image):
    from xai_imgcls.webapp import explain_image

    gallery, caption, timings = explain_image(
        image.permute(1, 2, 0).numpy(), app_classifier, config, []
    )
    assert gallery == [] and timings == {}
    assert "at least one" in caption


def test_explain_callback_handles_no_upload(app_classifier, config):
    from xai_imgcls.webapp import explain_image

    gallery, caption, _ = explain_image(None, app_classifier, config, ["gradcam"])
    assert gallery == []
    assert "Upload" in caption
