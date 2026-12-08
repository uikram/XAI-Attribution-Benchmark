"""Classification metrics computed from actual model predictions."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class CurveSet:
    """One-vs-rest ROC and precision-recall curves."""

    #: Per-class ROC: class name -> (fpr, tpr, auc)
    roc: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Per-class PR: class name -> (recall, precision, average_precision)
    pr: dict[str, dict[str, Any]] = field(default_factory=dict)
    macro_roc_auc: float = float("nan")
    micro_roc_auc: float = float("nan")
    macro_average_precision: float = float("nan")


@dataclass
class EvaluationResult:
    """Everything measured for one model on one split."""

    model: str
    split: str
    class_names: list[str]
    accuracy: float
    balanced_accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    top2_accuracy: float
    cross_entropy: float
    cohen_kappa: float
    matthews_corrcoef: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    report_text: str
    curves: CurveSet
    num_samples: int
    inference_seconds: float
    #: Mean single-image latency, measured separately from the batched pass.
    latency_ms_per_image: float
    predictions: np.ndarray | None = None
    labels: np.ndarray | None = None
    probabilities: np.ndarray | None = None

    @property
    def throughput_images_per_second(self) -> float:
        """Images classified per second during the batched evaluation pass."""
        return self.num_samples / self.inference_seconds if self.inference_seconds else float("nan")

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary without the raw arrays."""
        payload = {
            k: v
            for k, v in asdict(self).items()
            if k not in {"predictions", "labels", "probabilities", "curves", "report_text"}
        }
        payload["throughput_images_per_second"] = self.throughput_images_per_second
        payload["macro_roc_auc"] = self.curves.macro_roc_auc
        payload["micro_roc_auc"] = self.curves.micro_roc_auc
        payload["macro_average_precision"] = self.curves.macro_average_precision
        return payload

    def save(self, path: Path | str) -> Path:
        """Write :meth:`summary` plus the text report to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summary()
        payload["report_text"] = self.report_text
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target


@torch.no_grad()
def collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run a model over a loader and gather labels, predictions and probabilities.

    Args:
        model: Model expecting the loader's (normalised) tensors.
        loader: Loader over the split to evaluate.
        device: Device to run on.

    Returns:
        ``(labels, predictions, probabilities, seconds)``.

    Raises:
        ValueError: If the loader yields no samples.

    """
    model = model.to(device).eval()
    labels: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    started = time.perf_counter()
    for inputs, batch_labels in loader:
        outputs = model(inputs.to(device))
        batch_probs = torch.softmax(outputs, dim=1)
        preds.append(outputs.argmax(1).cpu().numpy())
        probs.append(batch_probs.cpu().numpy())
        labels.append(batch_labels.numpy())
    elapsed = time.perf_counter() - started
    if not labels:
        raise ValueError("the evaluation loader produced no batches")
    return (
        np.concatenate(labels),
        np.concatenate(preds),
        np.concatenate(probs),
        elapsed,
    )


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    *,
    repeats: int = 50,
    warmup: int = 5,
) -> float:
    """Measure mean single-image inference latency in milliseconds.

    Batched throughput and single-image latency answer different deployment
    questions, so both are reported.

    Args:
        model: Model to time.
        sample: One example input, ``3xHxW`` or ``1x3xHxW``.
        device: Device to time on.
        repeats: Timed iterations.
        warmup: Untimed iterations run first, so lazy initialisation and
            autotuning do not land in the measurement.

    Returns:
        Mean latency per image in milliseconds.

    """
    model = model.to(device).eval()
    batch = (sample if sample.dim() == 4 else sample.unsqueeze(0)).to(device)
    for _ in range(max(0, warmup)):
        model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(max(1, repeats)):
        model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - started) / max(1, repeats)


def compute_curves(labels: np.ndarray, probabilities: np.ndarray, class_names: list[str]) -> CurveSet:
    """Compute one-vs-rest ROC and precision-recall curves.

    Args:
        labels: True class indices.
        probabilities: ``N x K`` predicted probabilities.
        class_names: Display names in class-index order.

    Returns:
        Per-class curves plus macro and micro summaries.

    """
    num_classes = probabilities.shape[1]
    one_hot = np.eye(num_classes, dtype=int)[labels]
    curves = CurveSet()

    for index, name in enumerate(class_names):
        if one_hot[:, index].sum() == 0:
            # A class absent from the split has no defined ROC; recording NaN is
            # more honest than silently dropping or imputing it.
            curves.roc[name] = {"fpr": [], "tpr": [], "auc": float("nan")}
            curves.pr[name] = {"recall": [], "precision": [], "average_precision": float("nan")}
            continue
        fpr, tpr, _ = roc_curve(one_hot[:, index], probabilities[:, index])
        precision, recall, _ = precision_recall_curve(one_hot[:, index], probabilities[:, index])
        curves.roc[name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(auc(fpr, tpr)),
        }
        curves.pr[name] = {
            "recall": recall.tolist(),
            "precision": precision.tolist(),
            "average_precision": float(
                average_precision_score(one_hot[:, index], probabilities[:, index])
            ),
        }

    present = len(np.unique(labels))
    if present == num_classes:
        curves.macro_roc_auc = float(
            roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
        )
        micro_fpr, micro_tpr, _ = roc_curve(one_hot.ravel(), probabilities.ravel())
        curves.micro_roc_auc = float(auc(micro_fpr, micro_tpr))
        curves.macro_average_precision = float(
            average_precision_score(one_hot, probabilities, average="macro")
        )
    return curves


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    model_name: str,
    class_names: list[str],
    split: str = "test",
    keep_arrays: bool = True,
    latency_repeats: int = 50,
) -> EvaluationResult:
    """Evaluate a model and return the full metric set.

    Args:
        model: Model expecting the loader's normalised tensors.
        loader: Loader over the split to evaluate.
        device: Device to run on.
        model_name: Name recorded in the result and used in figure titles.
        class_names: Display names in class-index order.
        split: Split label recorded in the result.
        keep_arrays: Retain predictions/labels/probabilities on the result.
        latency_repeats: Iterations for the single-image latency measurement.

    Returns:
        The populated :class:`EvaluationResult`.

    """
    labels, preds, probs, elapsed = collect_predictions(model, loader, device)

    sample, _ = next(iter(loader))
    latency = measure_latency(model, sample[:1], device, repeats=latency_repeats)

    matrix = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    per_class: dict[str, dict[str, float]] = {}
    report_dict = classification_report(
        labels,
        preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    for index, name in enumerate(class_names):
        support = int(matrix[index].sum())
        stats = report_dict.get(name, {})
        per_class[name] = {
            "precision": float(stats.get("precision", float("nan"))),
            "recall": float(stats.get("recall", float("nan"))),
            "f1": float(stats.get("f1-score", float("nan"))),
            "support": support,
            "accuracy": float(matrix[index, index] / support) if support else float("nan"),
            "roc_auc": float("nan"),
        }

    curves = compute_curves(labels, probs, class_names)
    for name in class_names:
        per_class[name]["roc_auc"] = float(curves.roc.get(name, {}).get("auc", float("nan")))

    return EvaluationResult(
        model=model_name,
        split=split,
        class_names=list(class_names),
        accuracy=float(accuracy_score(labels, preds)),
        balanced_accuracy=float(balanced_accuracy_score(labels, preds)),
        precision_weighted=float(precision_score(labels, preds, average="weighted", zero_division=0)),
        recall_weighted=float(recall_score(labels, preds, average="weighted", zero_division=0)),
        f1_weighted=float(f1_score(labels, preds, average="weighted", zero_division=0)),
        precision_macro=float(precision_score(labels, preds, average="macro", zero_division=0)),
        recall_macro=float(recall_score(labels, preds, average="macro", zero_division=0)),
        f1_macro=float(f1_score(labels, preds, average="macro", zero_division=0)),
        top2_accuracy=float(
            top_k_accuracy_score(labels, probs, k=2, labels=list(range(len(class_names))))
        ),
        cross_entropy=float(log_loss(labels, probs, labels=list(range(len(class_names))))),
        cohen_kappa=float(cohen_kappa_score(labels, preds)),
        matthews_corrcoef=float(matthews_corrcoef(labels, preds)),
        per_class=per_class,
        confusion_matrix=matrix.tolist(),
        report_text=classification_report(
            labels,
            preds,
            labels=list(range(len(class_names))),
            target_names=class_names,
            digits=4,
            zero_division=0,
        ),
        curves=curves,
        num_samples=int(labels.size),
        inference_seconds=float(elapsed),
        latency_ms_per_image=float(latency),
        predictions=preds if keep_arrays else None,
        labels=labels if keep_arrays else None,
        probabilities=probs if keep_arrays else None,
    )
