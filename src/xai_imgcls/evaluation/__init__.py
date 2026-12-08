"""Metrics, figures and the shared figure style."""

from __future__ import annotations

from .metrics import (
    CurveSet,
    EvaluationResult,
    collect_predictions,
    compute_curves,
    evaluate,
    measure_latency,
)
from .plots import (
    PlotError,
    plot_class_visualisations,
    plot_confusion_matrices,
    plot_faithfulness,
    plot_lime_segments,
    plot_method_comparison,
    plot_method_grid,
    plot_method_panel,
    plot_per_class_metrics,
    plot_precision_recall_curves,
    plot_prediction,
    plot_roc_curves,
    plot_sample_images,
    plot_timing,
    plot_training_curves,
)
from .style import apply_style

__all__ = [
    "CurveSet",
    "EvaluationResult",
    "PlotError",
    "apply_style",
    "collect_predictions",
    "compute_curves",
    "evaluate",
    "measure_latency",
    "plot_class_visualisations",
    "plot_confusion_matrices",
    "plot_faithfulness",
    "plot_lime_segments",
    "plot_method_comparison",
    "plot_method_grid",
    "plot_method_panel",
    "plot_per_class_metrics",
    "plot_precision_recall_curves",
    "plot_prediction",
    "plot_roc_curves",
    "plot_sample_images",
    "plot_timing",
    "plot_training_curves",
]
