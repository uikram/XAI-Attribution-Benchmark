"""Classification metrics and curve computation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from xai_imgcls.evaluation.metrics import compute_curves, evaluate, measure_latency


def test_perfect_model_scores_one(dataset, class_names, oracle):
    loader = DataLoader(dataset, batch_size=8)
    result = evaluate(
        oracle, loader, torch.device("cpu"), model_name="Oracle", class_names=class_names
    )
    assert result.accuracy == pytest.approx(1.0)
    assert result.f1_weighted == pytest.approx(1.0)
    assert result.curves.macro_roc_auc == pytest.approx(1.0)
    assert np.trace(np.asarray(result.confusion_matrix)) == result.num_samples


def test_metrics_cover_every_class(dataset, class_names, oracle):
    loader = DataLoader(dataset, batch_size=8)
    result = evaluate(
        oracle, loader, torch.device("cpu"), model_name="Oracle", class_names=class_names
    )
    assert set(result.per_class) == set(class_names)
    for stats in result.per_class.values():
        assert stats["support"] > 0
        assert 0.0 <= stats["recall"] <= 1.0


def test_timing_fields_are_measured(dataset, class_names, oracle):
    loader = DataLoader(dataset, batch_size=8)
    result = evaluate(
        oracle,
        loader,
        torch.device("cpu"),
        model_name="Oracle",
        class_names=class_names,
        latency_repeats=5,
    )
    assert result.inference_seconds > 0
    assert result.latency_ms_per_image > 0
    assert result.throughput_images_per_second > 0


def test_summary_is_json_serialisable(dataset, class_names, tmp_path, oracle):
    import json

    loader = DataLoader(dataset, batch_size=8)
    result = evaluate(
        oracle, loader, torch.device("cpu"), model_name="Oracle", class_names=class_names
    )
    path = result.save(tmp_path / "metrics.json")
    payload = json.loads(path.read_text())
    assert payload["accuracy"] == pytest.approx(1.0)
    assert "report_text" in payload


def test_curves_have_an_entry_per_class(class_names):
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 5, size=200)
    probabilities = rng.dirichlet(np.ones(5), size=200)
    curves = compute_curves(labels, probabilities, class_names)
    assert set(curves.roc) == set(class_names)
    for entry in curves.roc.values():
        assert len(entry["fpr"]) == len(entry["tpr"])
    assert 0.0 <= curves.macro_roc_auc <= 1.0


def test_absent_class_yields_nan_rather_than_a_crash(class_names):
    labels = np.zeros(20, dtype=int)
    probabilities = np.tile([0.6, 0.1, 0.1, 0.1, 0.1], (20, 1))
    curves = compute_curves(labels, probabilities, class_names)
    assert np.isnan(curves.roc[class_names[1]]["auc"])
    assert np.isnan(curves.macro_roc_auc)


def test_measure_latency_is_positive(pixel_model, image):
    assert measure_latency(pixel_model, image, torch.device("cpu"), repeats=3, warmup=1) > 0


def test_empty_loader_is_rejected(class_names, oracle):
    from torch.utils.data import TensorDataset

    empty = DataLoader(TensorDataset(torch.empty(0, 3, 32, 32), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="no batches"):
        evaluate(oracle, empty, torch.device("cpu"), model_name="x", class_names=class_names)
