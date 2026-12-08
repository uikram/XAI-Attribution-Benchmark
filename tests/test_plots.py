"""Every figure must actually be written to disk and be non-empty."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xai_imgcls.evaluation import (
    plot_class_visualisations,
    plot_confusion_matrices,
    plot_faithfulness,
    plot_lime_segments,
    plot_method_comparison,
    plot_method_grid,
    plot_per_class_metrics,
    plot_precision_recall_curves,
    plot_prediction,
    plot_roc_curves,
    plot_sample_images,
    plot_timing,
    plot_training_curves,
)
from xai_imgcls.evaluation.plots import PlotError
from xai_imgcls.explain import available_methods, build_explainers
from xai_imgcls.training import TrainingHistory
from xai_imgcls.training.history import EpochRecord


def _assert_written(path):
    assert path.is_file()
    assert path.stat().st_size > 1000, "figure looks empty"


@pytest.fixture
def instances(pixel_model, config, background, dataset, class_names):
    explainers = build_explainers(
        available_methods(), pixel_model, config.explain, seed=0, background=background
    )
    built = []
    for index in (0, 1):
        image = dataset.display_image(index)
        with torch.no_grad():
            probabilities = torch.softmax(pixel_model(image.unsqueeze(0)), dim=1)[0].numpy()
        predicted = int(probabilities.argmax())
        built.append(
            {
                "index": index,
                "image": image,
                "true_label": int(dataset.labels[index]),
                "pred_label": predicted,
                "confidence": float(probabilities[predicted]),
                "class_names": class_names,
                "explanations": {
                    name: explainer.explain(image, predicted)
                    for name, explainer in explainers.items()
                },
            }
        )
    return built


def test_sample_images(dataset, class_names, tmp_path):
    images = [dataset.display_image(i) for i in range(len(dataset))]
    _assert_written(
        plot_sample_images(images, dataset.labels, class_names, tmp_path / "samples.png", per_class=3)
    )


def test_sample_images_requires_every_class(dataset, class_names, tmp_path):
    images = [dataset.display_image(0)]
    with pytest.raises(PlotError, match="no sample images"):
        plot_sample_images(images, [0], class_names, tmp_path / "x.png")


def test_training_curves(tmp_path):
    histories = {}
    for name in ("Simple CNN", "Complex CNN"):
        history = TrainingHistory(model=name, metadata={"best_epoch": 2})
        for epoch in range(1, 5):
            history.append(
                EpochRecord(epoch, 1.0 / epoch, 50 + epoch, 1.1 / epoch, 48 + epoch, 1e-3, 1.0)
            )
        histories[name] = history
    _assert_written(plot_training_curves(histories, tmp_path / "curves.png"))


def test_training_curves_without_data_is_rejected(tmp_path):
    with pytest.raises(PlotError, match="no training history"):
        plot_training_curves({"m": TrainingHistory(model="m")}, tmp_path / "x.png")


def test_confusion_matrices(results, tmp_path):
    _assert_written(plot_confusion_matrices(results, tmp_path / "cm.png"))


def test_roc_and_pr_curves(results, tmp_path):
    _assert_written(plot_roc_curves(results, tmp_path / "roc.png"))
    _assert_written(plot_precision_recall_curves(results, tmp_path / "pr.png"))


def test_per_class_metrics(results, tmp_path):
    _assert_written(plot_per_class_metrics(results, tmp_path / "per_class.png"))


def test_empty_results_are_rejected(tmp_path):
    for plotter in (plot_confusion_matrices, plot_roc_curves, plot_precision_recall_curves):
        with pytest.raises(PlotError):
            plotter([], tmp_path / "x.png")


def test_prediction_panel(dataset, class_names, tmp_path):
    probabilities = np.array([0.6, 0.2, 0.1, 0.05, 0.05])
    _assert_written(
        plot_prediction(
            dataset.display_image(0), class_names, probabilities, tmp_path / "pred.png", true_label=0
        )
    )


@pytest.mark.parametrize("method", available_methods())
def test_method_grid_for_every_method(instances, method, tmp_path):
    _assert_written(
        plot_method_grid(instances, method, tmp_path / f"{method}.png", title=method)
    )


def test_method_grid_without_the_method_is_rejected(instances, tmp_path):
    for instance in instances:
        instance["explanations"] = {}
    with pytest.raises(PlotError, match="no instance"):
        plot_method_grid(instances, "gradcam", tmp_path / "x.png", title="t")


def test_lime_segment_figure(instances, tmp_path):
    _assert_written(plot_lime_segments(instances, tmp_path / "lime_seg.png", title="LIME"))


def test_method_comparison(instances, tmp_path):
    _assert_written(
        plot_method_comparison(
            instances, available_methods(), tmp_path / "comparison.png", title="all"
        )
    )


def test_method_comparison_tolerates_a_missing_method(instances, tmp_path):
    _assert_written(
        plot_method_comparison(
            instances, [*available_methods(), "not_run"], tmp_path / "c2.png", title="all"
        )
    )


def test_timing_figure(tmp_path):
    _assert_written(
        plot_timing(
            {"Simple CNN": 0.8, "Complex CNN": 3.4},
            {"Simple CNN": {"gradcam": 0.01, "lime": 1.2}, "Complex CNN": {"gradcam": 0.03, "lime": 2.5}},
            tmp_path / "timing.png",
        )
    )


def test_timing_without_data_is_rejected(tmp_path):
    with pytest.raises(PlotError, match="no timing"):
        plot_timing({}, {}, tmp_path / "x.png")


def test_faithfulness_figure(tmp_path):
    fractions = [0.0, 0.25, 0.5, 0.75, 1.0]
    scores = {
        "gradcam": {
            "display_name": "Grad-CAM",
            "fractions": fractions,
            "deletion_curve": [0.9, 0.6, 0.3, 0.2, 0.1],
            "insertion_curve": [0.1, 0.4, 0.7, 0.85, 0.9],
            "deletion_auc": 0.38,
            "insertion_auc": 0.61,
        },
        "rise": {
            "display_name": "RISE",
            "fractions": fractions,
            "deletion_curve": [0.9, 0.7, 0.5, 0.3, 0.1],
            "insertion_curve": [0.1, 0.3, 0.6, 0.8, 0.9],
            "deletion_auc": 0.49,
            "insertion_auc": 0.54,
        },
    }
    _assert_written(plot_faithfulness(scores, tmp_path / "faith.png", title="faithfulness"))


def test_faithfulness_without_data_is_rejected(tmp_path):
    with pytest.raises(PlotError, match="no faithfulness"):
        plot_faithfulness({}, tmp_path / "x.png", title="t")


def test_class_visualisations(class_names, tmp_path):
    rng = np.random.default_rng(0)
    grids = {name: [rng.random((32, 32, 3)) for _ in class_names] for name in ("A", "B")}
    _assert_written(plot_class_visualisations(grids, class_names, tmp_path / "actmax.png"))


def test_class_visualisations_checks_row_length(class_names, tmp_path):
    with pytest.raises(PlotError, match="expected"):
        plot_class_visualisations({"A": [np.zeros((32, 32, 3))]}, class_names, tmp_path / "x.png")
