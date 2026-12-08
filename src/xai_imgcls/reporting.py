"""Markdown and CSV summaries of measured results.

Every figure is accompanied by a machine-readable table so the numbers behind
it can be checked, which is also what satisfies the "a table view exists"
requirement for accessibility.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .evaluation.metrics import EvaluationResult


def metrics_table(results: Sequence[EvaluationResult]) -> list[dict[str, Any]]:
    """Return one row of headline metrics per evaluated model."""
    return [
        {
            "model": r.model,
            "split": r.split,
            "samples": r.num_samples,
            "accuracy": round(r.accuracy, 6),
            "balanced_accuracy": round(r.balanced_accuracy, 6),
            "precision_weighted": round(r.precision_weighted, 6),
            "recall_weighted": round(r.recall_weighted, 6),
            "f1_weighted": round(r.f1_weighted, 6),
            "f1_macro": round(r.f1_macro, 6),
            "top2_accuracy": round(r.top2_accuracy, 6),
            "macro_roc_auc": round(r.curves.macro_roc_auc, 6),
            "macro_average_precision": round(r.curves.macro_average_precision, 6),
            "cross_entropy": round(r.cross_entropy, 6),
            "cohen_kappa": round(r.cohen_kappa, 6),
            "matthews_corrcoef": round(r.matthews_corrcoef, 6),
            "latency_ms_per_image": round(r.latency_ms_per_image, 4),
            "throughput_images_per_second": round(r.throughput_images_per_second, 2),
        }
        for r in results
    ]


def per_class_table(results: Sequence[EvaluationResult]) -> list[dict[str, Any]]:
    """Return one row per (model, class) with that class's metrics."""
    rows: list[dict[str, Any]] = []
    for result in results:
        for name, stats in result.per_class.items():
            rows.append(
                {
                    "model": result.model,
                    "class": name,
                    "support": stats["support"],
                    "accuracy": round(stats["accuracy"], 6),
                    "precision": round(stats["precision"], 6),
                    "recall": round(stats["recall"], 6),
                    "f1": round(stats["f1"], 6),
                    "roc_auc": round(stats["roc_auc"], 6),
                }
            )
    return rows


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path | str) -> Path:
    """Write rows of uniform keys to a CSV file.

    Raises:
        ValueError: If ``rows`` is empty, since the header could not be inferred.

    """
    if not rows:
        raise ValueError(f"refusing to write an empty CSV to {path}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return target


def _markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> str:
    """Render rows as a GitHub-flavoured Markdown table."""
    if not rows:
        return "_no data_\n"
    keys = list(columns or rows[0].keys())
    header = "| " + " | ".join(keys) + " |"
    divider = "|" + "|".join("---:" if k not in {"model", "class", "method", "split"} else "---" for k in keys) + "|"
    body = [
        "| " + " | ".join(_format_cell(row.get(k, "")) for k in keys) + " |" for row in rows
    ]
    return "\n".join([header, divider, *body]) + "\n"


def _format_cell(value: Any) -> str:
    """Format one table cell for Markdown."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_report(
    results: Sequence[EvaluationResult],
    *,
    faithfulness: Mapping[str, Mapping[str, Any]] | None = None,
    timings: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
    figures: Sequence[Path] | None = None,
    environment: Mapping[str, Any] | None = None,
) -> str:
    """Compose a Markdown evaluation report from measured results only.

    Args:
        results: Evaluation results, one per model.
        faithfulness: ``{model: {method: scores}}`` from the benchmark.
        timings: ``{model: {method: timing summary}}``.
        figures: Figure paths to list.
        environment: Device, seed and library versions.

    Returns:
        The report as Markdown.

    """
    lines: list[str] = ["# Evaluation report", ""]
    if environment:
        lines += ["## Run environment", ""]
        lines += [f"- **{key}**: {value}" for key, value in environment.items()]
        lines.append("")

    lines += ["## Headline metrics", "", _markdown_table(metrics_table(results)), ""]
    lines += ["## Per-class metrics", "", _markdown_table(per_class_table(results)), ""]

    for result in results:
        lines += [
            f"### Classification report - {result.model} ({result.split} split)",
            "",
            "```",
            result.report_text.rstrip(),
            "```",
            "",
        ]

    if faithfulness:
        lines += [
            "## Explanation faithfulness",
            "",
            "Deletion AUC is lower-is-better; insertion AUC is higher-is-better. "
            "Both are mean target-class probability under progressive perturbation, "
            "averaged over the sampled images.",
            "",
        ]
        rows: list[dict[str, Any]] = []
        for model, per_method in faithfulness.items():
            for method, scores in per_method.items():
                rows.append(
                    {
                        "model": model,
                        "method": scores.get("display_name", method),
                        "images": scores.get("num_images", ""),
                        "deletion_auc": scores.get("deletion_auc", float("nan")),
                        "deletion_sd": scores.get("deletion_auc_std", float("nan")),
                        "insertion_auc": scores.get("insertion_auc", float("nan")),
                        "insertion_sd": scores.get("insertion_auc_std", float("nan")),
                    }
                )
        lines += [_markdown_table(rows), ""]

    if timings:
        lines += ["## Explanation generation time", ""]
        rows = []
        for model, per_method in timings.items():
            for method, stats in per_method.items():
                rows.append(
                    {
                        "model": model,
                        "method": method,
                        "runs": stats.get("runs", ""),
                        "mean_seconds": stats.get("mean_seconds", float("nan")),
                        "median_seconds": stats.get("median_seconds", float("nan")),
                        "max_seconds": stats.get("max_seconds", float("nan")),
                    }
                )
        lines += [_markdown_table(rows), ""]

    if figures:
        lines += ["## Figures", ""]
        lines += [f"- `{Path(f).name}`" for f in figures]
        lines.append("")

    lines += [
        "---",
        "",
        "All numbers in this report were produced by the run that wrote it; "
        "none are copied from a previous run or from the literature.",
        "",
    ]
    return "\n".join(lines)
