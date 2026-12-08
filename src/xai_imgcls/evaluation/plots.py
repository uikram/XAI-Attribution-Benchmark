"""Figure generation.

Every figure here is drawn from measured values passed in by the caller; no
function invents, smooths or hard-codes a data point.  Each one returns the
path it wrote so callers can verify the file exists.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are written to files, never shown interactively

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..explain.base import Explanation
from ..training.history import TrainingHistory
from .metrics import EvaluationResult
from .style import (
    SEQUENTIAL_BLUE,
    TEXT_SECONDARY,
    apply_style,
    attribution_display,
    class_color,
    class_colors,
    legend_labels,
    line_style,
    overlay_colormap,
)

LOGGER = logging.getLogger(__name__)


class PlotError(RuntimeError):
    """Raised when a figure cannot be produced from the data supplied."""


def _save(fig: Figure, path: Path | str) -> Path:
    """Write a figure to ``path``, creating parents, and verify it landed.

    Raises:
        PlotError: If the file is missing or empty after saving, which catches
            silent failures from a read-only or full output directory.

    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target)
    plt.close(fig)
    if not target.is_file() or target.stat().st_size == 0:
        raise PlotError(f"figure was not written to {target}")
    LOGGER.info("wrote figure %s", target)
    return target


def _as_image(tensor) -> np.ndarray:
    """Convert a ``3xHxW`` tensor or ``HxWx3`` array to a displayable array."""
    array = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
    if array.ndim == 3 and array.shape[0] == 3:
        array = array.transpose(1, 2, 0)
    return np.clip(array, 0.0, 1.0)


# --------------------------------------------------------------------- dataset


def plot_sample_images(
    images: Sequence,
    labels: Sequence[int],
    class_names: Sequence[str],
    path: Path | str,
    *,
    per_class: int = 4,
) -> Path:
    """Draw a grid of example images, one row per class.

    Args:
        images: Display images in ``[0, 1]``.
        labels: Class index per image.
        class_names: Display names in class-index order.
        path: Output file.
        per_class: Columns per class row.

    Returns:
        The written path.

    Raises:
        PlotError: If no image is available for some class.

    """
    apply_style()
    labels = np.asarray(labels)
    rows = len(class_names)
    fig, axes = plt.subplots(rows, per_class, figsize=(1.5 * per_class + 1.2, 1.5 * rows))
    axes = np.atleast_2d(axes)
    for row, name in enumerate(class_names):
        positions = np.flatnonzero(labels == row)[:per_class]
        if positions.size == 0:
            raise PlotError(f"no sample images available for class {name!r}")
        for col in range(per_class):
            ax = axes[row, col]
            ax.set_axis_off()
            if col < positions.size:
                ax.imshow(_as_image(images[positions[col]]))
        axes[row, 0].set_axis_on()
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        for spine in axes[row, 0].spines.values():
            spine.set_visible(False)
        axes[row, 0].set_ylabel(
            name, rotation=0, ha="right", va="center", labelpad=10, fontsize=10, color=class_color(row)
        )
    fig.suptitle("Dataset samples by class", y=0.995)
    fig.tight_layout()
    return _save(fig, path)


# -------------------------------------------------------------------- training


def plot_training_curves(
    histories: Mapping[str, TrainingHistory], path: Path | str
) -> Path:
    """Plot loss and accuracy against epoch for every trained model.

    Loss and accuracy are given separate panels rather than a shared twin axis:
    two y-scales on one frame make the crossing point of the two curves an
    artefact of the scaling rather than a fact about the run.

    Args:
        histories: Mapping of model name to its training history.
        path: Output file.

    Returns:
        The written path.

    Raises:
        PlotError: If no history contains any epoch.

    """
    apply_style()
    usable = {name: h for name, h in histories.items() if h.records}
    if not usable:
        raise PlotError("no training history to plot; train a model first")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = class_colors(len(usable))
    for index, (name, history) in enumerate(usable.items()):
        epochs = history.series("epoch")
        color = colors[index]
        axes[0].plot(epochs, history.series("train_loss"), color=color, linestyle="-", label=f"{name} train")
        axes[0].plot(
            epochs, history.series("val_loss"), color=color, linestyle="--", label=f"{name} validation"
        )
        axes[1].plot(epochs, history.series("train_acc"), color=color, linestyle="-", label=f"{name} train")
        axes[1].plot(
            epochs, history.series("val_acc"), color=color, linestyle="--", label=f"{name} validation"
        )
        best = history.metadata.get("best_epoch")
        if best:
            axes[1].axvline(best, color=color, alpha=0.25, linewidth=1.2)
            axes[1].annotate(
                f"best epoch {best}",
                xy=(best, min(history.series("val_acc"))),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )

    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.legend(loc="best")
    fig.suptitle("Training and validation curves", y=1.0)
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------------------ evaluation


def plot_confusion_matrices(
    results: Sequence[EvaluationResult], path: Path | str, *, normalize: bool = True
) -> Path:
    """Plot one confusion matrix per model.

    Args:
        results: Evaluation results to render.
        path: Output file.
        normalize: Shade cells by row-normalised rate while printing raw counts,
            so a class with fewer samples is not visually penalised.

    Returns:
        The written path.

    Raises:
        PlotError: If ``results`` is empty.

    """
    apply_style()
    if not results:
        raise PlotError("no evaluation results to plot")
    cols = len(results)
    fig, axes = plt.subplots(1, cols, figsize=(5.4 * cols, 5.0), squeeze=False)
    for index, result in enumerate(results):
        ax = axes[0, index]
        counts = np.asarray(result.confusion_matrix, dtype=float)
        totals = counts.sum(axis=1, keepdims=True)
        rates = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        shown = rates if normalize else counts
        image = ax.imshow(shown, cmap=SEQUENTIAL_BLUE, vmin=0.0, vmax=1.0 if normalize else counts.max())
        names = result.class_names
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{result.model} - accuracy {100 * result.accuracy:.2f}%")
        ax.grid(False)
        threshold = 0.55 if normalize else counts.max() * 0.55
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(
                    j,
                    i,
                    f"{int(counts[i, j])}\n{100 * rates[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#ffffff" if shown[i, j] > threshold else "#191919",
                )
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("Row-normalised rate" if normalize else "Count", fontsize=9)
    fig.suptitle("Confusion matrices (counts and per-class rates)", y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_roc_curves(results: Sequence[EvaluationResult], path: Path | str) -> Path:
    """Plot one-vs-rest ROC curves, one panel per model.

    Returns:
        The written path.

    Raises:
        PlotError: If ``results`` is empty.

    """
    apply_style()
    if not results:
        raise PlotError("no evaluation results to plot")
    fig, axes = plt.subplots(1, len(results), figsize=(5.6 * len(results), 5.0), squeeze=False)
    for index, result in enumerate(results):
        ax = axes[0, index]
        names = result.class_names
        aucs = [result.curves.roc.get(n, {}).get("auc", float("nan")) for n in names]
        for class_index, name in enumerate(names):
            curve = result.curves.roc.get(name, {})
            if not curve.get("fpr"):
                continue
            ax.plot(
                curve["fpr"],
                curve["tpr"],
                color=class_color(class_index),
                linestyle=line_style(class_index),
                label=legend_labels([name], [curve["auc"]], unit=" AUC")[0],
            )
        ax.plot([0, 1], [0, 1], color=TEXT_SECONDARY, linewidth=1.0, linestyle=(0, (2, 3)), label="Chance")
        ax.set_xlim(-0.01, 1.0)
        ax.set_ylim(0.0, 1.01)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        macro = result.curves.macro_roc_auc
        ax.set_title(f"{result.model} - macro AUC {macro:.4f}" if np.isfinite(macro) else result.model)
        ax.legend(loc="lower right", frameon=True, framealpha=0.85, edgecolor="none")
        del aucs
    fig.suptitle("ROC curves (one-vs-rest)", y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_precision_recall_curves(results: Sequence[EvaluationResult], path: Path | str) -> Path:
    """Plot one-vs-rest precision-recall curves, one panel per model.

    Returns:
        The written path.

    Raises:
        PlotError: If ``results`` is empty.

    """
    apply_style()
    if not results:
        raise PlotError("no evaluation results to plot")
    fig, axes = plt.subplots(1, len(results), figsize=(5.6 * len(results), 5.0), squeeze=False)
    for index, result in enumerate(results):
        ax = axes[0, index]
        for class_index, name in enumerate(result.class_names):
            curve = result.curves.pr.get(name, {})
            if not curve.get("recall"):
                continue
            ax.plot(
                curve["recall"],
                curve["precision"],
                color=class_color(class_index),
                linestyle=line_style(class_index),
                label=legend_labels([name], [curve["average_precision"]], unit=" AP")[0],
            )
        baseline = 1.0 / max(1, len(result.class_names))
        ax.axhline(
            baseline,
            color=TEXT_SECONDARY,
            linewidth=1.0,
            linestyle=(0, (2, 3)),
            label=f"Chance ({baseline:.2f})",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        mean_ap = result.curves.macro_average_precision
        ax.set_title(
            f"{result.model} - macro AP {mean_ap:.4f}" if np.isfinite(mean_ap) else result.model
        )
        ax.legend(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none")
    fig.suptitle("Precision-recall curves (one-vs-rest)", y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_per_class_metrics(results: Sequence[EvaluationResult], path: Path | str) -> Path:
    """Plot per-class recall for every model as grouped bars.

    Returns:
        The written path.

    Raises:
        PlotError: If ``results`` is empty.

    """
    apply_style()
    if not results:
        raise PlotError("no evaluation results to plot")
    names = results[0].class_names
    positions = np.arange(len(names), dtype=float)
    width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 3.0, 4.6))
    for index, result in enumerate(results):
        values = [result.per_class[n]["recall"] for n in names]
        offset = (index - (len(results) - 1) / 2) * width
        bars = ax.bar(
            positions + offset,
            values,
            width=width * 0.92,  # leaves a surface gap between adjacent bars
            color=class_color(index),
            label=f"{result.model} (accuracy {100 * result.accuracy:.2f}%)",
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(positions, names)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Recall")
    ax.set_xlabel("Class")
    ax.set_title("Per-class recall by model")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def plot_timing(
    inference: Mapping[str, float],
    explanation: Mapping[str, Mapping[str, float]],
    path: Path | str,
) -> Path:
    """Plot measured inference latency and per-method explanation time.

    Args:
        inference: Model name to mean single-image latency in milliseconds.
        explanation: Model name to ``{method: mean seconds}``.
        path: Output file.

    Returns:
        The written path.

    Raises:
        PlotError: If both inputs are empty.

    """
    apply_style()
    if not inference and not explanation:
        raise PlotError("no timing measurements to plot")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    models = list(inference)
    bars = axes[0].bar(
        models,
        [inference[m] for m in models],
        color=[class_color(i) for i in range(len(models))],
        width=0.55,
    )
    axes[0].bar_label(bars, fmt="%.2f ms", fontsize=9, padding=2)
    axes[0].set_ylabel("Latency (ms per image)")
    axes[0].set_title("Single-image inference latency")
    axes[0].set_xlabel("Model")

    methods = sorted({m for per_model in explanation.values() for m in per_model})
    positions = np.arange(len(methods), dtype=float)
    model_names = list(explanation)
    width = 0.8 / max(1, len(model_names))
    for index, model in enumerate(model_names):
        values = [explanation[model].get(method, float("nan")) for method in methods]
        offset = (index - (len(model_names) - 1) / 2) * width
        axes[1].bar(
            positions + offset,
            values,
            width=width * 0.92,
            color=class_color(index),
            label=model,
        )
    axes[1].set_xticks(positions, methods, rotation=20, ha="right")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Seconds per explanation (log scale)")
    axes[1].set_xlabel("Explainability method")
    axes[1].set_title("Explanation generation time")
    if model_names:
        axes[1].legend(loc="best")
    fig.suptitle("Measured runtime cost", y=1.0)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- explanations


def plot_prediction(
    image,
    class_names: Sequence[str],
    probabilities: np.ndarray,
    path: Path | str,
    *,
    true_label: int | None = None,
) -> Path:
    """Plot one image beside its predicted class and probability bars.

    Args:
        image: Display image in ``[0, 1]``.
        class_names: Display names in class-index order.
        probabilities: Predicted probability per class.
        path: Output file.
        true_label: Ground-truth index, annotated when known.

    Returns:
        The written path.

    """
    apply_style()
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = int(probabilities.argmax())
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), gridspec_kw={"width_ratios": [1, 1.5]})
    axes[0].imshow(_as_image(image))
    axes[0].set_axis_off()
    heading = f"Predicted: {class_names[predicted]} ({100 * probabilities[predicted]:.1f}%)"
    if true_label is not None:
        correct = true_label == predicted
        heading += f"\nTrue: {class_names[true_label]} - {'correct' if correct else 'incorrect'}"
    axes[0].set_title(heading, fontsize=10)

    order = np.argsort(probabilities)[::-1]
    names = [class_names[i] for i in order]
    bars = axes[1].barh(
        range(len(order)),
        probabilities[order],
        color=[class_color(int(i)) for i in order],
        height=0.62,
    )
    axes[1].bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
    axes[1].set_yticks(range(len(order)), names)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.12)
    axes[1].set_xlabel("Predicted probability")
    axes[1].set_title("Class probabilities")
    fig.tight_layout()
    return _save(fig, path)


def plot_method_panel(
    image,
    explanation: Explanation,
    path: Path | str,
    *,
    title: str = "",
) -> Path:
    """Plot one explanation as image, raw attribution and overlay.

    Returns:
        The written path.

    """
    apply_style()
    fig = _method_row_figure(image, [explanation], title=title)
    return _save(fig, path)


def _method_row_figure(image, explanations: Sequence[Explanation], *, title: str) -> Figure:
    """Build a figure with one row per explanation: image, attribution, overlay."""
    rows = len(explanations)
    fig, axes = plt.subplots(rows, 3, figsize=(8.4, 2.9 * rows), squeeze=False)
    display = _as_image(image)
    for row, explanation in enumerate(explanations):
        data, cmap, vmin, vmax = attribution_display(explanation.attribution, explanation.kind)
        axes[row, 0].imshow(display)
        axes[row, 0].set_ylabel(explanation.display_name, fontsize=9)
        mapped = axes[row, 1].imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[row, 2].imshow(display)
        axes[row, 2].imshow(
            np.abs(data) if explanation.kind != "heatmap" else data,
            cmap=overlay_colormap(),
            vmin=0.0,
            vmax=max(abs(vmin), abs(vmax)),
        )
        fig.colorbar(mapped, ax=axes[row, 1], fraction=0.046, pad=0.04)
        for col in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            axes[row, col].grid(False)
        axes[row, 1].set_xlabel(f"{explanation.seconds * 1000:.0f} ms", fontsize=8, color=TEXT_SECONDARY)
    axes[0, 0].set_title("Input")
    axes[0, 1].set_title("Attribution")
    axes[0, 2].set_title("Overlay")
    if title:
        fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return fig


def plot_method_grid(
    instances: Sequence[Mapping[str, object]],
    method: str,
    path: Path | str,
    *,
    title: str,
) -> Path:
    """Plot one explainability method across several instances.

    Args:
        instances: Each item needs ``image``, ``explanations`` (method ->
            :class:`Explanation`), ``true_label``, ``pred_label``, ``confidence``
            and ``class_names``.
        method: Method key to render.
        path: Output file.
        title: Figure title.

    Returns:
        The written path.

    Raises:
        PlotError: If no instance carries an explanation for ``method``.

    """
    apply_style()
    usable = [i for i in instances if method in i["explanations"]]  # type: ignore[index]
    if not usable:
        raise PlotError(f"no instance has an explanation for method {method!r}")
    rows = len(usable)
    fig, axes = plt.subplots(rows, 3, figsize=(8.6, 2.85 * rows), squeeze=False)
    for row, instance in enumerate(usable):
        explanation: Explanation = instance["explanations"][method]  # type: ignore[index]
        names = instance["class_names"]  # type: ignore[index]
        true_label = int(instance["true_label"])  # type: ignore[index]
        pred_label = int(instance["pred_label"])  # type: ignore[index]
        confidence = float(instance["confidence"])  # type: ignore[index]
        display = _as_image(instance["image"])
        data, cmap, vmin, vmax = attribution_display(explanation.attribution, explanation.kind)

        axes[row, 0].imshow(display)
        correct = true_label == pred_label
        axes[row, 0].set_ylabel(
            f"true {names[true_label]}\npred {names[pred_label]}\n{100 * confidence:.1f}%"
            + ("" if correct else "  (error)"),
            fontsize=8,
            rotation=0,
            ha="right",
            va="center",
            labelpad=38,
            color="#008a17" if correct else "#ec4647",
        )
        mapped = axes[row, 1].imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[row, 2].imshow(display)
        axes[row, 2].imshow(
            np.abs(data) if explanation.kind != "heatmap" else data,
            cmap=overlay_colormap(),
            vmin=0.0,
            vmax=max(abs(vmin), abs(vmax)),
        )
        fig.colorbar(mapped, ax=axes[row, 1], fraction=0.046, pad=0.04)
        for col in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            axes[row, col].grid(False)
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)
        axes[row, 0].set_axis_on()
    axes[0, 0].set_title("Input")
    axes[0, 1].set_title("Attribution")
    axes[0, 2].set_title("Overlay")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_lime_segments(
    instances: Sequence[Mapping[str, object]], path: Path | str, *, title: str
) -> Path:
    """Plot LIME's superpixel view: positive regions and signed regions.

    Returns:
        The written path.

    Raises:
        PlotError: If no instance carries a LIME explanation with segment masks.

    """
    from skimage.segmentation import mark_boundaries

    apply_style()
    usable = [
        i
        for i in instances
        if "lime" in i["explanations"] and "positive_mask" in i["explanations"]["lime"].extra  # type: ignore[index]
    ]
    if not usable:
        raise PlotError("no LIME explanation with segment masks is available")
    rows = len(usable)
    fig, axes = plt.subplots(rows, 3, figsize=(8.6, 2.85 * rows), squeeze=False)
    for row, instance in enumerate(usable):
        explanation: Explanation = instance["explanations"]["lime"]  # type: ignore[index]
        names = instance["class_names"]  # type: ignore[index]
        extra = explanation.extra
        display = _as_image(instance["image"])
        axes[row, 0].imshow(display)
        axes[row, 1].imshow(
            mark_boundaries(extra["positive_image"], extra["positive_mask"], color=(0, 0.54, 0.09))
        )
        axes[row, 2].imshow(
            mark_boundaries(extra["signed_image"], extra["signed_mask"], color=(0.92, 0.27, 0.28))
        )
        axes[row, 0].set_ylabel(
            f"true {names[int(instance['true_label'])]}\npred {names[int(instance['pred_label'])]}",  # type: ignore[index]
            fontsize=8,
            rotation=0,
            ha="right",
            va="center",
            labelpad=38,
        )
        for col in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            axes[row, col].grid(False)
    axes[0, 0].set_title("Input")
    axes[0, 1].set_title("Supporting superpixels")
    axes[0, 2].set_title("Supporting and opposing")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_method_comparison(
    instances: Sequence[Mapping[str, object]],
    methods: Sequence[str],
    path: Path | str,
    *,
    title: str,
) -> Path:
    """Plot every method side by side, one row per instance.

    Args:
        instances: As for :func:`plot_method_grid`.
        methods: Method keys to show, in column order.
        path: Output file.
        title: Figure title.

    Returns:
        The written path.

    Raises:
        PlotError: If ``instances`` or ``methods`` is empty.

    """
    apply_style()
    if not instances or not methods:
        raise PlotError("method comparison needs at least one instance and one method")
    rows = len(instances)
    cols = len(methods) + 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.05 * cols + 1.4, 2.35 * rows), squeeze=False)
    for row, instance in enumerate(instances):
        names = instance["class_names"]  # type: ignore[index]
        true_label = int(instance["true_label"])  # type: ignore[index]
        pred_label = int(instance["pred_label"])  # type: ignore[index]
        display = _as_image(instance["image"])
        axes[row, 0].imshow(display)
        correct = true_label == pred_label
        axes[row, 0].set_ylabel(
            f"true {names[true_label]}\npred {names[pred_label]}",
            fontsize=8,
            rotation=0,
            ha="right",
            va="center",
            labelpad=36,
            color="#008a17" if correct else "#ec4647",
        )
        for col, method in enumerate(methods, start=1):
            ax = axes[row, col]
            explanation = instance["explanations"].get(method)  # type: ignore[index]
            if explanation is None:
                ax.text(0.5, 0.5, "not available", ha="center", va="center", fontsize=8)
            else:
                data, _, vmin, vmax = attribution_display(explanation.attribution, explanation.kind)
                ax.imshow(display)
                ax.imshow(
                    np.abs(data) if explanation.kind != "heatmap" else data,
                    cmap=overlay_colormap(),
                    vmin=0.0,
                    vmax=max(abs(vmin), abs(vmax)),
                )
        for col in range(cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            axes[row, col].grid(False)
    axes[0, 0].set_title("Input", fontsize=10)
    for col, method in enumerate(methods, start=1):
        label = next(
            (
                i["explanations"][method].display_name  # type: ignore[index]
                for i in instances
                if method in i["explanations"]  # type: ignore[index]
            ),
            method,
        )
        axes[0, col].set_title(label, fontsize=10)
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_faithfulness(
    scores: Mapping[str, Mapping[str, object]], path: Path | str, *, title: str
) -> Path:
    """Plot deletion/insertion curves and their areas for every method.

    Args:
        scores: ``{method: {"fractions": [...], "deletion_curve": [...],
            "insertion_curve": [...], "deletion_auc": float,
            "insertion_auc": float, "display_name": str}}``.
        path: Output file.
        title: Figure title.

    Returns:
        The written path.

    Raises:
        PlotError: If ``scores`` is empty.

    """
    apply_style()
    if not scores:
        raise PlotError("no faithfulness scores to plot")
    methods = list(scores)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    for index, method in enumerate(methods):
        entry = scores[method]
        label = str(entry.get("display_name", method))
        color = class_color(index)
        axes[0].plot(
            entry["fractions"],  # type: ignore[index]
            entry["deletion_curve"],  # type: ignore[index]
            color=color,
            linestyle=line_style(index),
            label=f"{label} ({float(entry['deletion_auc']):.3f})",
        )
        axes[1].plot(
            entry["fractions"],  # type: ignore[index]
            entry["insertion_curve"],  # type: ignore[index]
            color=color,
            linestyle=line_style(index),
            label=f"{label} ({float(entry['insertion_auc']):.3f})",
        )
    axes[0].set_title("Deletion - lower is better")
    axes[0].set_xlabel("Fraction of most-important pixels removed")
    axes[0].set_ylabel("Mean target-class probability")
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.85, edgecolor="none")
    axes[1].set_title("Insertion - higher is better")
    axes[1].set_xlabel("Fraction of most-important pixels restored")
    axes[1].set_ylabel("Mean target-class probability")
    axes[1].legend(loc="lower right")

    positions = np.arange(len(methods), dtype=float)
    width = 0.38
    deletion = [float(scores[m]["deletion_auc"]) for m in methods]
    insertion = [float(scores[m]["insertion_auc"]) for m in methods]
    bars_d = axes[2].bar(
        positions - width / 2, deletion, width=width * 0.94, color=class_color(0), label="Deletion AUC (lower better)"
    )
    bars_i = axes[2].bar(
        positions + width / 2, insertion, width=width * 0.94, color=class_color(1), label="Insertion AUC (higher better)"
    )
    axes[2].bar_label(bars_d, fmt="%.3f", fontsize=8, padding=2)
    axes[2].bar_label(bars_i, fmt="%.3f", fontsize=8, padding=2)
    axes[2].set_xticks(
        positions, [str(scores[m].get("display_name", m)) for m in methods], rotation=20, ha="right"
    )
    axes[2].set_ylabel("Area under curve")
    axes[2].set_title("Faithfulness summary")
    axes[2].legend(loc="upper center", ncols=1, frameon=True, framealpha=0.85, edgecolor="none")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_class_visualisations(
    images: Mapping[str, Sequence[np.ndarray]],
    class_names: Sequence[str],
    path: Path | str,
    *,
    title: str = "Class model visualisation (activation maximisation)",
) -> Path:
    """Plot synthesised class prototypes, one row per model.

    Args:
        images: Model name to one prototype image per class.
        class_names: Display names in class-index order.
        path: Output file.
        title: Figure title.

    Returns:
        The written path.

    Raises:
        PlotError: If ``images`` is empty or a row has the wrong length.

    """
    apply_style()
    if not images:
        raise PlotError("no class visualisations to plot")
    rows = len(images)
    cols = len(class_names)
    fig, axes = plt.subplots(rows, cols, figsize=(1.85 * cols + 1.6, 2.0 * rows), squeeze=False)
    for row, (model, row_images) in enumerate(images.items()):
        if len(row_images) != cols:
            raise PlotError(
                f"{model}: expected {cols} prototypes, got {len(row_images)}"
            )
        for col in range(cols):
            ax = axes[row, col]
            ax.imshow(np.clip(np.asarray(row_images[col]), 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if row == 0:
                ax.set_title(class_names[col], fontsize=10, color=class_color(col))
        axes[row, 0].set_ylabel(model, fontsize=10, rotation=0, ha="right", va="center", labelpad=34)
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return _save(fig, path)
