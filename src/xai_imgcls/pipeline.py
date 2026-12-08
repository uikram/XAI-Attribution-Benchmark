"""End-to-end workflows shared by the CLI and the web interface.

Keeping orchestration here means ``xai evaluate``, ``xai explain`` and the
Gradio app run exactly the same code, so a result shown in the interface and a
result written to ``outputs/`` cannot disagree.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import DataBundle, RemappedSubset
from .evaluation.metrics import EvaluationResult, evaluate
from .explain import (
    Explainer,
    Explanation,
    build_explainers,
    faithfulness_curves,
    sample_background,
)
from .inference import Classifier
from .models import display_name as model_display_name
from .paths import ProjectPaths
from .runtime import resolve_device, set_seed

LOGGER = logging.getLogger(__name__)


@dataclass
class ExplainedInstance:
    """One image with its prediction and every explanation computed for it."""

    index: int
    image: torch.Tensor
    true_label: int
    pred_label: int
    confidence: float
    probabilities: np.ndarray
    class_names: list[str]
    explanations: dict[str, Explanation] = field(default_factory=dict)

    @property
    def correct(self) -> bool:
        """Whether the model classified this instance correctly."""
        return self.true_label == self.pred_label

    def as_plot_input(self) -> dict[str, Any]:
        """Return the mapping expected by the plotting helpers."""
        return {
            "index": self.index,
            "image": self.image,
            "true_label": self.true_label,
            "pred_label": self.pred_label,
            "confidence": self.confidence,
            "class_names": self.class_names,
            "explanations": self.explanations,
        }


def select_instances(
    classifier: Classifier,
    dataset: RemappedSubset,
    *,
    per_class: int = 1,
    misclassified: int = 1,
    batch_size: int = 256,
    seed: int = 42,
) -> list[ExplainedInstance]:
    """Pick correctly classified and misclassified examples for the figures.

    Predictions are gathered in batches over the whole split first, so the
    selection reflects the model's behaviour on the entire set rather than on
    whichever images happen to come first.

    Args:
        classifier: Model used to make the predictions.
        dataset: Split to draw from.
        per_class: Correctly classified examples wanted per class.
        misclassified: Misclassified examples wanted, with distinct
            (true, predicted) pairs where possible.
        batch_size: Batch size for the prediction sweep.
        seed: Seed for the random choice among equally valid candidates.

    Returns:
        Instances in class order, with the misclassified examples last.

    Raises:
        ValueError: If the dataset is empty.

    """
    if len(dataset) == 0:
        raise ValueError("cannot select instances from an empty dataset")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, _ in loader:
            logits = classifier.network(inputs.to(classifier.device))
            batch_probs = torch.softmax(logits, dim=1)
            preds.append(logits.argmax(1).cpu().numpy())
            probs.append(batch_probs.cpu().numpy())
    predictions = np.concatenate(preds)
    probabilities = np.concatenate(probs)
    truths = dataset.labels

    rng = np.random.default_rng(seed)
    chosen: list[ExplainedInstance] = []

    def make(index: int) -> ExplainedInstance:
        """Build an instance record for one dataset position."""
        return ExplainedInstance(
            index=int(index),
            image=dataset.display_image(int(index)),
            true_label=int(truths[index]),
            pred_label=int(predictions[index]),
            confidence=float(probabilities[index].max()),
            probabilities=probabilities[index],
            class_names=list(classifier.class_names),
        )

    for class_index in range(len(classifier.class_names)):
        hits = np.flatnonzero((truths == class_index) & (predictions == class_index))
        if hits.size == 0:
            LOGGER.warning(
                "no correctly classified example of class %s; the figures will omit it",
                classifier.class_names[class_index],
            )
            continue
        # Prefer confidently correct examples: they show what the model keys on
        # when it is working, which is the point of the "correct" rows.
        ranked = hits[np.argsort(probabilities[hits, class_index])[::-1]]
        chosen.extend(make(i) for i in ranked[: max(0, per_class)])

    if misclassified > 0:
        errors = np.flatnonzero(truths != predictions)
        if errors.size == 0:
            LOGGER.info("model made no errors on this split; no misclassified examples to show")
        else:
            seen: set[tuple[int, int]] = set()
            picked: list[int] = []
            for index in rng.permutation(errors):
                pair = (int(truths[index]), int(predictions[index]))
                if pair in seen:
                    continue
                seen.add(pair)
                picked.append(int(index))
                if len(picked) >= misclassified:
                    break
            for index in rng.permutation(errors):
                if len(picked) >= misclassified:
                    break
                if int(index) not in picked:
                    picked.append(int(index))
            chosen.extend(make(i) for i in picked[:misclassified])

    return chosen


def explain_instances(
    instances: Sequence[ExplainedInstance],
    explainers: Mapping[str, Explainer],
    *,
    target: str = "predicted",
    progress: bool = False,
) -> dict[str, list[float]]:
    """Run every explainer over every instance, recording elapsed time.

    Args:
        instances: Instances to annotate in place.
        explainers: Mapping of method name to explainer.
        target: ``"predicted"`` explains the model's own choice (the usual
            question); ``"true"`` explains the ground-truth class, which is
            informative for errors.
        progress: Print a line per instance.

    Returns:
        ``{method: [seconds, ...]}`` across instances, for the timing figure.

    Raises:
        ValueError: If ``target`` is not recognised.

    """
    if target not in {"predicted", "true"}:
        raise ValueError(f"target must be 'predicted' or 'true', got {target!r}")
    timings: dict[str, list[float]] = {name: [] for name in explainers}
    for position, instance in enumerate(instances, start=1):
        wanted = instance.pred_label if target == "predicted" else instance.true_label
        for name, explainer in explainers.items():
            explanation = explainer.explain(instance.image, wanted)
            instance.explanations[name] = explanation
            timings[name].append(explanation.seconds)
        if progress:
            print(
                f"  explained instance {position}/{len(instances)} "
                f"(index {instance.index}, true {instance.class_names[instance.true_label]}, "
                f"pred {instance.class_names[instance.pred_label]})",
                flush=True,
            )
    return timings


def benchmark_faithfulness(
    classifier: Classifier,
    dataset: RemappedSubset,
    explainers: Mapping[str, Explainer],
    *,
    num_samples: int = 50,
    step: float = 0.05,
    seed: int = 42,
    progress: bool = False,
) -> dict[str, dict[str, Any]]:
    """Score every method with deletion and insertion curves over a sample.

    Args:
        classifier: Model whose explanations are being scored.
        dataset: Split to draw evaluation images from.
        explainers: Methods to score.
        num_samples: Images to average over.
        step: Fraction of pixels perturbed per curve point.
        seed: Seed for drawing the sample.
        progress: Print progress per image.

    Returns:
        ``{method: {deletion_auc, insertion_auc, curves, display_name, n}}``
        where the curves are averaged over the sampled images.

    Raises:
        ValueError: If the dataset is empty or ``num_samples`` is not positive.

    """
    if len(dataset) == 0:
        raise ValueError("cannot benchmark faithfulness on an empty dataset")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")

    rng = np.random.default_rng(seed)
    count = min(int(num_samples), len(dataset))
    indices = rng.choice(len(dataset), size=count, replace=False)

    accumulated: dict[str, dict[str, list]] = {
        name: {"deletion": [], "insertion": [], "fractions": None, "del_auc": [], "ins_auc": []}
        for name in explainers
    }

    for position, index in enumerate(indices, start=1):
        image = dataset.display_image(int(index))
        prediction = classifier.predict(image)
        for name, explainer in explainers.items():
            explanation = explainer.explain(image, prediction.label_index)
            scores = faithfulness_curves(
                classifier.pixel_model,
                image,
                explanation.attribution,
                prediction.label_index,
                step=step,
                device=classifier.device,
            )
            bucket = accumulated[name]
            bucket["deletion"].append(scores.deletion_curve)
            bucket["insertion"].append(scores.insertion_curve)
            bucket["fractions"] = scores.fractions
            bucket["del_auc"].append(scores.deletion_auc)
            bucket["ins_auc"].append(scores.insertion_auc)
        if progress and (position % 5 == 0 or position == count):
            print(f"  faithfulness: {position}/{count} images", flush=True)

    summary: dict[str, dict[str, Any]] = {}
    for name, bucket in accumulated.items():
        summary[name] = {
            "display_name": explainers[name].display_name,
            "deletion_auc": float(np.mean(bucket["del_auc"])),
            "insertion_auc": float(np.mean(bucket["ins_auc"])),
            "deletion_auc_std": float(np.std(bucket["del_auc"])),
            "insertion_auc_std": float(np.std(bucket["ins_auc"])),
            "deletion_curve": np.mean(np.asarray(bucket["deletion"]), axis=0).tolist(),
            "insertion_curve": np.mean(np.asarray(bucket["insertion"]), axis=0).tolist(),
            "fractions": bucket["fractions"],
            "num_images": count,
            "step": step,
        }
    return summary


def summarise_timings(timings: Mapping[str, Sequence[float]]) -> dict[str, dict[str, float]]:
    """Reduce per-instance timings to mean, median and spread per method."""
    summary: dict[str, dict[str, float]] = {}
    for method, values in timings.items():
        series = [float(v) for v in values]
        if not series:
            continue
        summary[method] = {
            "mean_seconds": statistics.fmean(series),
            "median_seconds": statistics.median(series),
            "min_seconds": min(series),
            "max_seconds": max(series),
            "runs": len(series),
        }
    return summary


def build_explainer_set(
    classifier: Classifier,
    cfg: Config,
    methods: Sequence[str],
    background_source: RemappedSubset | None = None,
) -> dict[str, Explainer]:
    """Instantiate the requested explainers, drawing a SHAP background if needed.

    Args:
        classifier: Model to explain.
        cfg: Full configuration.
        methods: Method names in the order they should appear.
        background_source: Dataset the SHAP background is sampled from; the
            training split is the right choice, since SHAP's reference
            population should match the distribution the model learned.

    Returns:
        Mapping of method name to explainer.

    Raises:
        ValueError: If SHAP is requested without a background source.

    """
    background = None
    if "shap" in methods:
        if background_source is None:
            raise ValueError(
                "SHAP is in the requested methods but no background dataset was supplied"
            )
        background = sample_background(
            background_source, cfg.explain.shap_background_size, seed=cfg.seed
        )
    return build_explainers(
        list(methods),
        classifier.pixel_model,
        cfg.explain,
        device=classifier.device,
        seed=cfg.seed,
        image_size=cfg.data.image_size,
        background=background,
    )


def evaluate_model(
    classifier: Classifier,
    bundle: DataBundle,
    *,
    split: str = "test",
    latency_repeats: int = 50,
) -> EvaluationResult:
    """Evaluate one classifier on one split of a prepared data bundle.

    Raises:
        ValueError: If ``split`` is unknown.

    """
    loaders = {"train": bundle.train_loader, "val": bundle.val_loader, "test": bundle.test_loader}
    if split not in loaders:
        raise ValueError(f"unknown split {split!r}; choose from {', '.join(loaders)}")
    return evaluate(
        classifier.network,
        loaders[split],
        classifier.device,
        model_name=model_display_name(classifier.name),
        class_names=bundle.class_names,
        split=split,
        latency_repeats=latency_repeats,
    )


def prepare_session(
    config_path: Path | str | None,
    overrides: Sequence[str] | None = None,
    *,
    root: Path | str | None = None,
) -> tuple[Config, ProjectPaths, torch.device]:
    """Load configuration, resolve paths and the device, and seed everything.

    This is the common prologue for every command, which is what makes runs
    reproducible: the seed is set before any model or loader exists.

    Returns:
        ``(config, paths, device)``.

    """
    cfg = Config.load(config_path).with_overrides(overrides)
    paths = ProjectPaths.from_root(root).ensure()
    device = resolve_device(cfg.device)
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    return cfg, paths, device


def write_json(payload: Any, path: Path | str) -> Path:
    """Write ``payload`` as indented JSON, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return target


def _json_default(value: Any) -> Any:
    """Serialise NumPy scalars and arrays that json cannot handle natively."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialise {type(value).__name__} to JSON")
