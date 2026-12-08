"""Implementations of the CLI subcommands.

Each handler returns a process exit status and raises
:class:`UserFacingError` for conditions the user can fix, so the CLI can show a
one-line message instead of a traceback.  Unexpected exceptions are left to
propagate: a genuine bug should be visible, not swallowed.
"""

from __future__ import annotations

import logging
import platform
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from .config import ConfigError
from .data import DataError, build_data
from .evaluation import (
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
from .evaluation.metrics import EvaluationResult
from .evaluation.plots import PlotError, plot_method_panel
from .explain import ExplainerError, available_methods, maximise_class, method_info
from .inference import Classifier, ImageLoadError, load_image
from .models import available_models, count_parameters, display_name
from .paths import ProjectPaths
from .pipeline import (
    benchmark_faithfulness,
    build_explainer_set,
    evaluate_model,
    explain_instances,
    prepare_session,
    select_instances,
    summarise_timings,
    write_json,
)
from .reporting import build_report, metrics_table, per_class_table, write_csv
from .runtime import describe_device
from .training import CheckpointError, TrainingHistory, train_model

LOGGER = logging.getLogger(__name__)


class UserFacingError(RuntimeError):
    """An error the user can act on, reported without a traceback."""


def _session(args: Namespace):
    """Build the configuration, paths and device for a command.

    Raises:
        UserFacingError: If the configuration or device request is invalid.

    """
    try:
        cfg, paths, device = prepare_session(args.config, args.overrides, root=args.root)
    except (ConfigError, ValueError) as exc:
        raise UserFacingError(str(exc)) from exc
    paths = ProjectPaths.from_root(
        paths.root,
        data=getattr(args, "data", None),
        artifacts=getattr(args, "artifacts", None),
        outputs=getattr(args, "outputs", None),
    ).ensure()
    return cfg, paths, device


def _model_names(args: Namespace, cfg) -> list[str]:
    """Resolve which models a command should act on.

    Raises:
        UserFacingError: If an unknown model name was requested.

    """
    names = list(getattr(args, "models", None) or cfg.models)
    unknown = [n for n in names if n not in available_models()]
    if unknown:
        raise UserFacingError(
            f"unknown model(s): {', '.join(unknown)}. Available: {', '.join(available_models())}"
        )
    return names


def _method_names(args: Namespace, cfg) -> list[str]:
    """Resolve which explainability methods a command should run.

    Raises:
        UserFacingError: If an unknown method name was requested.

    """
    names = list(getattr(args, "methods", None) or cfg.explain.methods)
    unknown = [n for n in names if n not in available_methods()]
    if unknown:
        raise UserFacingError(
            f"unknown method(s): {', '.join(unknown)}. Available: {', '.join(available_methods())}"
        )
    return names


def _checkpoint_path(paths: ProjectPaths, model: str) -> Path:
    """Return the conventional checkpoint location for a model."""
    return paths.artifacts / f"{model}.pt"


def _require_checkpoints(paths: ProjectPaths, models: Sequence[str]) -> None:
    """Fail before any expensive work if a checkpoint is missing.

    Dataset preparation downloads ~170 MB, so commands check for the weights
    they need first; otherwise a user who forgot to train waits for a download
    only to hit a missing-checkpoint error.

    Raises:
        UserFacingError: Naming every model that has not been trained.

    """
    missing = [m for m in models if not _checkpoint_path(paths, m).is_file()]
    if missing:
        raise UserFacingError(
            f"no checkpoint for {', '.join(missing)} in {paths.artifacts}. "
            f"Train first:  xai train --models {' '.join(missing)}"
        )


def _load_classifier(paths: ProjectPaths, model: str, device) -> Classifier:
    """Load a trained classifier.

    Raises:
        UserFacingError: If the checkpoint is missing or unreadable.

    """
    try:
        return Classifier.from_checkpoint(_checkpoint_path(paths, model), device=device)
    except CheckpointError as exc:
        raise UserFacingError(str(exc)) from exc


def _build_bundle(cfg, paths: ProjectPaths, *, download: bool | None = None):
    """Prepare the data bundle.

    Raises:
        UserFacingError: If the dataset cannot be prepared.

    """
    try:
        return build_data(cfg, paths.data, download=download)
    except DataError as exc:
        raise UserFacingError(str(exc)) from exc


def _environment(cfg, device) -> dict[str, Any]:
    """Collect the run metadata recorded in reports."""
    import numpy
    import sklearn

    return {
        "device": describe_device(device),
        "seed": cfg.seed,
        "deterministic": cfg.deterministic,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
    }


# ------------------------------------------------------------------- commands


def cmd_prepare_data(args: Namespace) -> int:
    """Download the dataset and print the resulting split sizes."""
    cfg, paths, _ = _session(args)
    bundle = _build_bundle(cfg, paths, download=True)
    sizes = bundle.sizes()
    print(f"dataset cache: {paths.data}")
    print(f"classes: {', '.join(bundle.class_names)}")
    for split, count in sizes.items():
        print(f"  {split:5s}: {count:,} images")
    print(
        "note: the validation split is carved out of the official CIFAR-10 training "
        "split, so the official test split stays held out."
    )
    write_json(
        {"classes": bundle.class_names, "sizes": sizes, "root": str(paths.data)},
        paths.artifacts / "dataset_summary.json",
    )
    return 0


def cmd_train(args: Namespace) -> int:
    """Train the configured models and save checkpoints plus histories."""
    cfg, paths, device = _session(args)
    if getattr(args, "epochs", None):
        cfg = cfg.with_overrides([f"training.epochs={args.epochs}"])
    models = _model_names(args, cfg)
    bundle = _build_bundle(cfg, paths)

    print(f"device: {describe_device(device)}")
    print(f"splits: {bundle.sizes()}")
    histories: dict[str, TrainingHistory] = {}
    for name in models:
        print(f"\ntraining {display_name(name)} for up to {cfg.training.epochs} epochs")
        model, history = train_model(
            name,
            cfg,
            bundle.train_loader,
            bundle.val_loader,
            device,
            checkpoint_path=_checkpoint_path(paths, name),
            class_names=bundle.class_names,
        )
        history.metadata["display_name"] = display_name(name)
        history.save(paths.artifacts / f"{name}_history.json")
        histories[display_name(name)] = history
        print(
            f"  parameters: {count_parameters(model):,} | "
            f"best epoch {history.metadata['best_epoch']} "
            f"({history.metadata['best_metric']}={history.metadata['best_score']:.4f})"
        )
        print(f"  checkpoint: {_checkpoint_path(paths, name)}")

    if not args.no_figures and histories:
        path = plot_training_curves(histories, paths.outputs / "training_curves.png")
        print(f"\nfigure: {path}")
        labels = bundle.test.labels
        images = [bundle.test.display_image(i) for i in range(min(600, len(bundle.test)))]
        plot_sample_images(
            images, labels[: len(images)], bundle.class_names, paths.outputs / "sample_images.png"
        )
    cfg.save(paths.artifacts / "resolved_config.yaml")
    return 0


def cmd_evaluate(args: Namespace) -> int:
    """Evaluate trained models, write metrics, tables and figures."""
    cfg, paths, device = _session(args)
    models = _model_names(args, cfg)
    _require_checkpoints(paths, models)
    bundle = _build_bundle(cfg, paths)

    results: list[EvaluationResult] = []
    for name in models:
        classifier = _load_classifier(paths, name, device)
        result = evaluate_model(classifier, bundle, split=args.split)
        result.save(paths.artifacts / f"{name}_metrics_{args.split}.json")
        results.append(result)
        print(f"\n{result.model} - {args.split} split ({result.num_samples:,} images)")
        print(result.report_text)
        print(
            f"accuracy {result.accuracy:.4f} | balanced {result.balanced_accuracy:.4f} | "
            f"weighted F1 {result.f1_weighted:.4f} | macro ROC AUC {result.curves.macro_roc_auc:.4f}"
        )
        print(
            f"latency {result.latency_ms_per_image:.2f} ms/image | "
            f"throughput {result.throughput_images_per_second:,.0f} images/s"
        )

    write_csv(metrics_table(results), paths.outputs / f"metrics_{args.split}.csv")
    write_csv(per_class_table(results), paths.outputs / f"metrics_per_class_{args.split}.csv")

    figures: list[Path] = []
    if not args.no_figures:
        figures.append(
            plot_confusion_matrices(results, paths.outputs / f"confusion_matrices_{args.split}.png")
        )
        figures.append(plot_roc_curves(results, paths.outputs / f"roc_curves_{args.split}.png"))
        figures.append(
            plot_precision_recall_curves(
                results, paths.outputs / f"precision_recall_{args.split}.png"
            )
        )
        figures.append(
            plot_per_class_metrics(results, paths.outputs / f"per_class_metrics_{args.split}.png")
        )
        print("\nfigures:")
        for figure in figures:
            print(f"  {figure}")

    report = build_report(results, figures=figures, environment=_environment(cfg, device))
    report_path = paths.outputs / f"evaluation_report_{args.split}.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nreport: {report_path}")
    return 0


def cmd_explain(args: Namespace) -> int:
    """Explain one image file with the requested methods."""
    cfg, paths, device = _session(args)
    models = [args.model] if args.model in available_models() else []
    if not models:
        raise UserFacingError(
            f"unknown model {args.model!r}. Available: {', '.join(available_models())}"
        )
    methods = _method_names(args, cfg)
    _require_checkpoints(paths, [args.model])
    classifier = _load_classifier(paths, args.model, device)

    try:
        image = load_image(args.image, image_size=cfg.data.image_size)
    except ImageLoadError as exc:
        raise UserFacingError(str(exc)) from exc

    prediction = classifier.predict(image)
    print(f"image: {args.image}")
    print(f"model: {display_name(classifier.name)}")
    print(f"prediction: {prediction.label} ({100 * prediction.confidence:.2f}% confidence)")
    for name, probability in prediction.top_k(len(prediction.class_names)):
        print(f"  {name:12s} {probability:.4f}")

    background = None
    if "shap" in methods:
        bundle = _build_bundle(cfg, paths)
        background = bundle.train
    try:
        explainers = build_explainer_set(classifier, cfg, methods, background)
    except (ValueError, ExplainerError) as exc:
        raise UserFacingError(str(exc)) from exc

    target = args.target if args.target is not None else prediction.label_index
    explanations = {}
    print("\nexplanations:")
    for name, explainer in explainers.items():
        try:
            explanation = explainer.explain(image, target)
        except ExplainerError as exc:
            raise UserFacingError(f"{name}: {exc}") from exc
        explanations[name] = explanation
        print(f"  {explanation.display_name:28s} {explanation.seconds * 1000:8.1f} ms")

    stem = Path(args.image).stem
    prediction_path = plot_prediction(
        image,
        prediction.class_names,
        prediction.probabilities,
        paths.outputs / f"predict_{args.model}_{stem}.png",
    )
    instance = {
        "index": -1,
        "image": image,
        "true_label": target,
        "pred_label": prediction.label_index,
        "confidence": prediction.confidence,
        "class_names": prediction.class_names,
        "explanations": explanations,
    }
    comparison_path = plot_method_comparison(
        [instance],
        list(explanations),
        paths.outputs / f"explain_{args.model}_{stem}.png",
        title=(
            f"{display_name(classifier.name)} - {stem} - "
            f"explaining '{prediction.class_names[target]}'"
        ),
    )
    out = Path(args.out) if args.out else None
    if out is not None:
        panel = plot_method_panel(
            image, list(explanations.values())[0], out, title=f"{display_name(classifier.name)} - {stem}"
        )
        print(f"\nfigure: {panel}")
    print(f"figure: {prediction_path}")
    print(f"figure: {comparison_path}")
    write_json(
        {
            "image": str(args.image),
            "model": classifier.name,
            "prediction": {
                "label": prediction.label,
                "label_index": prediction.label_index,
                "confidence": prediction.confidence,
                "probabilities": prediction.probabilities.tolist(),
            },
            "explained_class": prediction.class_names[target],
            "methods": {
                name: {"seconds": e.seconds, "kind": e.kind, "extra": _jsonable(e.extra)}
                for name, e in explanations.items()
            },
        },
        paths.artifacts / f"explanation_{args.model}_{stem}.json",
    )
    return 0


def _jsonable(extra: dict[str, Any]) -> dict[str, Any]:
    """Drop array payloads from an explanation's extra data before serialising."""
    import numpy as np

    return {
        key: value
        for key, value in extra.items()
        if not isinstance(value, np.ndarray) and not isinstance(value, tuple)
    }


def cmd_compare(args: Namespace) -> int:
    """Build the explanation figures over selected instances of a split."""
    cfg, paths, device = _session(args)
    models = _model_names(args, cfg)
    methods = _method_names(args, cfg)
    _require_checkpoints(paths, models)
    bundle = _build_bundle(cfg, paths)
    datasets = {"train": bundle.train, "val": bundle.val, "test": bundle.test}
    dataset = datasets[args.split]

    all_timings: dict[str, dict[str, dict[str, float]]] = {}
    inference_latency: dict[str, float] = {}
    for name in models:
        classifier = _load_classifier(paths, name, device)
        label = display_name(name)
        print(f"\n{label}: selecting instances from the {args.split} split")
        instances = select_instances(
            classifier,
            dataset,
            per_class=cfg.explain.instances_per_class,
            misclassified=cfg.explain.misclassified_instances,
            seed=cfg.seed,
        )
        print(
            f"  {len(instances)} instances "
            f"({sum(i.correct for i in instances)} correct, "
            f"{sum(not i.correct for i in instances)} misclassified)"
        )
        try:
            explainers = build_explainer_set(classifier, cfg, methods, bundle.train)
        except (ValueError, ExplainerError) as exc:
            raise UserFacingError(str(exc)) from exc

        timings = explain_instances(instances, explainers, progress=True)
        all_timings[label] = summarise_timings(timings)
        inference_latency[label] = classifier.predict(instances[0].image).latency_ms

        plot_inputs = [i.as_plot_input() for i in instances]
        for method in methods:
            try:
                plot_method_grid(
                    plot_inputs,
                    method,
                    paths.outputs / f"{method}_{name}.png",
                    title=f"{explainers[method].display_name} - {label}",
                )
            except PlotError as exc:
                LOGGER.warning("skipped %s figure for %s: %s", method, name, exc)
        if "lime" in methods:
            plot_lime_segments(
                plot_inputs,
                paths.outputs / f"lime_segments_{name}.png",
                title=f"LIME superpixels - {label}",
            )
        plot_method_comparison(
            plot_inputs,
            methods,
            paths.outputs / f"comparison_{name}.png",
            title=f"Explainability methods side by side - {label}",
        )
        print(f"  figures written to {paths.outputs}")

    if all_timings:
        timing_path = plot_timing(
            inference_latency,
            {m: {k: v["mean_seconds"] for k, v in t.items()} for m, t in all_timings.items()},
            paths.outputs / "timing.png",
        )
        write_json(all_timings, paths.artifacts / "explanation_timings.json")
        print(f"\nfigure: {timing_path}")
    return 0


def cmd_faithfulness(args: Namespace) -> int:
    """Score every method's explanations by deletion and insertion AUC."""
    cfg, paths, device = _session(args)
    models = _model_names(args, cfg)
    methods = _method_names(args, cfg)
    samples = args.samples or cfg.explain.faithfulness_samples
    _require_checkpoints(paths, models)
    bundle = _build_bundle(cfg, paths)

    all_scores: dict[str, dict[str, Any]] = {}
    for name in models:
        classifier = _load_classifier(paths, name, device)
        label = display_name(name)
        print(f"\n{label}: scoring {len(methods)} methods over {samples} test images")
        try:
            explainers = build_explainer_set(classifier, cfg, methods, bundle.train)
        except (ValueError, ExplainerError) as exc:
            raise UserFacingError(str(exc)) from exc
        scores = benchmark_faithfulness(
            classifier,
            bundle.test,
            explainers,
            num_samples=samples,
            step=cfg.explain.faithfulness_step,
            seed=cfg.seed,
            progress=True,
        )
        all_scores[label] = scores
        print(f"  {'method':28s} {'deletion AUC':>14s} {'insertion AUC':>15s}")
        for entry in scores.values():
            print(
                f"  {entry['display_name']:28s} {entry['deletion_auc']:14.4f} "
                f"{entry['insertion_auc']:15.4f}"
            )
        plot_faithfulness(
            scores,
            paths.outputs / f"faithfulness_{name}.png",
            title=f"Explanation faithfulness - {label} ({samples} test images)",
        )

    write_json(all_scores, paths.artifacts / "faithfulness.json")
    rows = [
        {
            "model": model,
            "method": entry["display_name"],
            "images": entry["num_images"],
            "deletion_auc": round(entry["deletion_auc"], 6),
            "deletion_auc_std": round(entry["deletion_auc_std"], 6),
            "insertion_auc": round(entry["insertion_auc"], 6),
            "insertion_auc_std": round(entry["insertion_auc_std"], 6),
        }
        for model, per_method in all_scores.items()
        for entry in per_method.values()
    ]
    write_csv(rows, paths.outputs / "faithfulness.csv")
    print(f"\nscores: {paths.artifacts / 'faithfulness.json'}")
    return 0


def cmd_activation_max(args: Namespace) -> int:
    """Synthesise one class prototype per class for each model."""
    cfg, paths, device = _session(args)
    models = _model_names(args, cfg)
    _require_checkpoints(paths, models)
    iterations = args.iterations or cfg.activation_max.iterations

    grids: dict[str, list] = {}
    for name in models:
        classifier = _load_classifier(paths, name, device)
        label = display_name(name)
        print(f"{label}: {iterations} gradient-ascent steps per class")
        row = []
        for class_index, class_name in enumerate(classifier.class_names):
            result = maximise_class(
                classifier.pixel_model,
                class_index,
                image_size=cfg.data.image_size,
                iterations=iterations,
                learning_rate=cfg.activation_max.learning_rate,
                l2_decay=cfg.activation_max.l2_decay,
                blur_every=cfg.activation_max.blur_every,
                blur_sigma=cfg.activation_max.blur_sigma,
                device=device,
                seed=cfg.seed + class_index,
            )
            row.append(result.image)
            print(f"  {class_name:12s} final logit {result.final_logit:8.3f}")
        grids[label] = row

    path = plot_class_visualisations(
        grids, list(classifier.class_names), paths.outputs / "class_visualisations.png"
    )
    print(f"figure: {path}")
    return 0


def cmd_report(args: Namespace) -> int:
    """Rebuild the Markdown report from saved metrics and scores."""
    import json

    cfg, paths, device = _session(args)
    models = _model_names(args, cfg)
    results: list[EvaluationResult] = []
    for name in models:
        path = paths.artifacts / f"{name}_metrics_test.json"
        if not path.is_file():
            raise UserFacingError(f"missing metrics for {name}: run 'xai evaluate' first ({path})")
        payload = json.loads(path.read_text(encoding="utf-8"))
        results.append(_result_from_summary(payload))

    faithfulness = None
    faith_path = paths.artifacts / "faithfulness.json"
    if faith_path.is_file():
        faithfulness = json.loads(faith_path.read_text(encoding="utf-8"))
    timings = None
    timing_path = paths.artifacts / "explanation_timings.json"
    if timing_path.is_file():
        timings = json.loads(timing_path.read_text(encoding="utf-8"))

    report = build_report(
        results,
        faithfulness=faithfulness,
        timings=timings,
        figures=sorted(paths.outputs.glob("*.png")),
        environment=_environment(cfg, device),
    )
    target = paths.outputs / "evaluation_report.md"
    target.write_text(report, encoding="utf-8")
    print(f"report: {target}")
    return 0


def _result_from_summary(payload: dict[str, Any]) -> EvaluationResult:
    """Rehydrate an :class:`EvaluationResult` from a saved summary JSON."""
    from .evaluation.metrics import CurveSet

    curves = CurveSet(
        macro_roc_auc=payload.get("macro_roc_auc", float("nan")),
        micro_roc_auc=payload.get("micro_roc_auc", float("nan")),
        macro_average_precision=payload.get("macro_average_precision", float("nan")),
    )
    known = {
        field: payload[field]
        for field in (
            "model",
            "split",
            "class_names",
            "accuracy",
            "balanced_accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "top2_accuracy",
            "cross_entropy",
            "cohen_kappa",
            "matthews_corrcoef",
            "per_class",
            "confusion_matrix",
            "num_samples",
            "inference_seconds",
            "latency_ms_per_image",
        )
    }
    return EvaluationResult(
        **known, report_text=payload.get("report_text", ""), curves=curves
    )


def cmd_all(args: Namespace) -> int:
    """Run the whole pipeline in order."""
    steps: Sequence[tuple[str, Any]] = (
        ("train", cmd_train),
        ("evaluate", cmd_evaluate),
        ("compare", cmd_compare),
        ("faithfulness", cmd_faithfulness),
        ("activation-max", cmd_activation_max),
        ("report", cmd_report),
    )
    for label, handler in steps:
        print(f"\n{'=' * 72}\n{label}\n{'=' * 72}")
        namespace = Namespace(**vars(args))
        # Fill in the per-command defaults the "all" parser does not define.
        for attribute, value in (
            ("split", "test"),
            ("no_figures", False),
            ("methods", None),
            ("samples", None),
            ("iterations", None),
            ("epochs", None),
        ):
            if not hasattr(namespace, attribute):
                setattr(namespace, attribute, value)
        status = handler(namespace)
        if status != 0:
            return status
    return 0


def cmd_app(args: Namespace) -> int:
    """Launch the Gradio web interface."""
    cfg, paths, device = _session(args)
    try:
        from .webapp import AppError, launch
    except ImportError as exc:
        raise UserFacingError(
            "the web interface needs Gradio: install it with 'pip install gradio' "
            f"(import failed: {exc})"
        ) from exc
    try:
        launch(cfg, paths, device, host=args.host, port=args.port, share=args.share)
    except AppError as exc:
        raise UserFacingError(str(exc)) from exc
    return 0


def cmd_list_models(_args: Namespace) -> int:
    """Print the registered architectures with their parameter counts."""
    from .models import build_model

    print(f"{'name':16s} {'parameters':>12s}  display name")
    for name in available_models():
        model = build_model(name, 5)
        print(f"{name:16s} {count_parameters(model):12,}  {display_name(name)}")
    return 0


def cmd_list_methods(_args: Namespace) -> int:
    """Print the registered explainability methods."""
    print(f"{'name':24s} {'kind':12s} description")
    for info in method_info():
        print(f"{info['name']:24s} {info['kind']:12s} {info['description']}")
    return 0


def cmd_info(args: Namespace) -> int:
    """Print resolved paths, device, configuration and checkpoint status."""
    cfg, paths, device = _session(args)
    print("paths:")
    print(f"  root      {paths.root}")
    print(f"  data      {paths.data}")
    print(f"  artifacts {paths.artifacts}")
    print(f"  outputs   {paths.outputs}")
    print("\nenvironment:")
    for key, value in _environment(cfg, device).items():
        print(f"  {key:14s} {value}")
    print("\nmodels:")
    for name in cfg.models:
        checkpoint = _checkpoint_path(paths, name)
        state = "trained" if checkpoint.is_file() else "not trained"
        print(f"  {name:16s} {state:12s} {checkpoint}")
    print("\nconfigured methods:", ", ".join(cfg.explain.methods))
    cifar = paths.data / "cifar-10-batches-py"
    print(f"dataset cache:      {'present' if cifar.is_dir() else 'absent'} ({cifar})")
    return 0
