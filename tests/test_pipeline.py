"""Instance selection, explanation sweeps and the faithfulness benchmark."""

from __future__ import annotations

import pytest
import torch

from xai_imgcls.explain import available_methods, build_explainers
from xai_imgcls.inference import Classifier
from xai_imgcls.pipeline import (
    benchmark_faithfulness,
    build_explainer_set,
    explain_instances,
    prepare_session,
    select_instances,
    summarise_timings,
    write_json,
)
from xai_imgcls.training import save_checkpoint


@pytest.fixture
def classifier(config, simple_network, tmp_path, class_names):
    path = save_checkpoint(
        tmp_path / "m.pt",
        model=simple_network,
        model_name="simple_cnn",
        cfg=config,
        class_names=class_names,
    )
    return Classifier.from_checkpoint(path)


def test_select_instances_returns_records(classifier, dataset):
    chosen = select_instances(classifier, dataset, per_class=1, misclassified=1, seed=0)
    assert chosen
    assert all(0 <= i.index < len(dataset) for i in chosen)
    assert all(i.probabilities.shape == (5,) for i in chosen)
    assert all(i.class_names == classifier.class_names for i in chosen)


def test_select_instances_is_deterministic(classifier, dataset):
    first = [i.index for i in select_instances(classifier, dataset, seed=7)]
    second = [i.index for i in select_instances(classifier, dataset, seed=7)]
    assert first == second


def test_select_instances_rejects_an_empty_dataset(classifier):
    class Empty:
        labels = []

        def __len__(self):
            return 0

        def display_image(self, index):  # pragma: no cover
            raise AssertionError

    with pytest.raises(ValueError, match="empty dataset"):
        select_instances(classifier, Empty())


def test_explain_instances_fills_in_every_method(classifier, dataset, config, background):
    chosen = select_instances(classifier, dataset, per_class=1, misclassified=0, seed=0)[:2]
    explainers = build_explainers(
        available_methods(), classifier.pixel_model, config.explain, seed=0, background=background
    )
    timings = explain_instances(chosen, explainers)
    assert set(timings) == set(available_methods())
    for instance in chosen:
        assert set(instance.explanations) == set(available_methods())
    assert all(len(v) == len(chosen) for v in timings.values())


def test_explain_instances_rejects_a_bad_target(classifier, dataset, config, background):
    chosen = select_instances(classifier, dataset, per_class=1, misclassified=0, seed=0)[:1]
    explainers = build_explainers(["gradcam"], classifier.pixel_model, config.explain)
    with pytest.raises(ValueError, match="predicted"):
        explain_instances(chosen, explainers, target="whatever")


def test_benchmark_faithfulness_summarises_every_method(classifier, dataset, config, background):
    explainers = build_explainers(
        ["gradcam", "rise"], classifier.pixel_model, config.explain, seed=0, background=background
    )
    scores = benchmark_faithfulness(
        classifier, dataset, explainers, num_samples=2, step=0.25, seed=0
    )
    assert set(scores) == {"gradcam", "rise"}
    for entry in scores.values():
        assert entry["num_images"] == 2
        assert 0.0 <= entry["deletion_auc"] <= 1.0
        assert len(entry["deletion_curve"]) == len(entry["fractions"])


def test_benchmark_rejects_zero_samples(classifier, dataset, config):
    explainers = build_explainers(["gradcam"], classifier.pixel_model, config.explain)
    with pytest.raises(ValueError, match="positive"):
        benchmark_faithfulness(classifier, dataset, explainers, num_samples=0)


def test_build_explainer_set_requires_a_background_for_shap(classifier, config):
    with pytest.raises(ValueError, match="background"):
        build_explainer_set(classifier, config, ["shap"], None)


def test_build_explainer_set_draws_its_own_background(classifier, config, dataset):
    explainers = build_explainer_set(classifier, config, ["shap", "gradcam"], dataset)
    assert set(explainers) == {"shap", "gradcam"}


def test_summarise_timings():
    summary = summarise_timings({"gradcam": [0.1, 0.3, 0.2], "lime": []})
    assert summary["gradcam"]["runs"] == 3
    assert summary["gradcam"]["mean_seconds"] == pytest.approx(0.2)
    assert summary["gradcam"]["max_seconds"] == pytest.approx(0.3)
    assert "lime" not in summary


def test_prepare_session_seeds_and_resolves(tmp_path):
    cfg, paths, device = prepare_session(None, ["device=cpu", "seed=99"], root=tmp_path)
    assert cfg.seed == 99
    assert device.type == "cpu"
    assert paths.outputs.is_dir()
    first = torch.rand(3)
    prepare_session(None, ["device=cpu", "seed=99"], root=tmp_path)
    assert torch.equal(first, torch.rand(3))


def test_write_json_handles_numpy(tmp_path):
    import json

    import numpy as np

    path = write_json({"a": np.float32(1.5), "b": np.arange(3)}, tmp_path / "x.json")
    payload = json.loads(path.read_text())
    assert payload["a"] == pytest.approx(1.5)
    assert payload["b"] == [0, 1, 2]
