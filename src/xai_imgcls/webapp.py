"""Gradio web interface.

The interface is deliberately thin: it loads checkpoints, calls the same
pipeline functions the CLI uses, and renders the results.  No metric is
computed here that is not computed identically on the command line.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Config
from .explain import ExplainerError, available_methods, method_info
from .inference import Classifier, ImageLoadError, load_image
from .models import display_name
from .paths import ProjectPaths
from .training import CheckpointError

LOGGER = logging.getLogger(__name__)


class AppError(RuntimeError):
    """Raised when the interface cannot start."""


def _trained_models(cfg: Config, paths: ProjectPaths) -> dict[str, Path]:
    """Return ``{display name: checkpoint path}`` for every trained model."""
    found: dict[str, Path] = {}
    for name in cfg.models:
        path = paths.artifacts / f"{name}.pt"
        if path.is_file():
            found[display_name(name)] = path
    return found


def _overlay(image: np.ndarray, attribution: np.ndarray, kind: str) -> np.ndarray:
    """Blend an attribution map over an image for display in the browser.

    Magnitude controls opacity as well as colour, so regions the explanation
    does not claim stay close to the original pixels.
    """
    from .evaluation.style import DIVERGING, SEQUENTIAL_ORANGE

    data = np.asarray(attribution, dtype=np.float32)
    if kind in {"signed", "superpixel"}:
        limit = float(np.abs(data).max()) or 1.0
        normalised = (data / limit + 1.0) / 2.0
        colours = DIVERGING(normalised)[..., :3]
        alpha = (np.abs(data) / limit)[..., None]
    else:
        peak = float(data.max()) or 1.0
        colours = SEQUENTIAL_ORANGE(data / peak)[..., :3]
        alpha = (data / peak)[..., None]
    alpha = np.clip(alpha * 0.8, 0.0, 0.8)
    blended = image * (1.0 - alpha) + colours * alpha
    return np.clip(blended, 0.0, 1.0)


def _attribution_image(attribution: np.ndarray, kind: str) -> np.ndarray:
    """Render an attribution map on its own, as an RGB array."""
    from .evaluation.style import DIVERGING, SEQUENTIAL_ORANGE

    data = np.asarray(attribution, dtype=np.float32)
    if kind in {"signed", "superpixel"}:
        limit = float(np.abs(data).max()) or 1.0
        return DIVERGING((data / limit + 1.0) / 2.0)[..., :3]
    peak = float(data.max()) or 1.0
    return SEQUENTIAL_ORANGE(data / peak)[..., :3]


class _BackgroundAdapter:
    """Adapts a pre-sampled background tensor to the dataset interface.

    ``build_explainer_set`` samples from a dataset; in the interface the sample
    has already been drawn and cached, so this exposes it through the same two
    methods rather than duplicating the construction logic.
    """

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor

    def __len__(self) -> int:
        return int(self.tensor.shape[0])

    def display_image(self, index: int) -> torch.Tensor:
        """Return one background image."""
        return self.tensor[index]


def classify_image(
    image: Any,
    classifier: Classifier,
    cfg: Config,
    device: torch.device,
) -> tuple[dict[str, float], str]:
    """Classify an uploaded image for the interface.

    Args:
        image: Anything :func:`~xai_imgcls.inference.load_image` accepts, or ``None``.
        classifier: Model to use.
        cfg: Project configuration, for the input resolution.
        device: Device the model runs on, mentioned in the caption.

    Returns:
        ``(probabilities by class name, Markdown caption)``. A bad upload gives
        an empty table and a caption explaining the problem, rather than raising
        into the Gradio event loop where the user would see only "Error".

    """
    if image is None:
        return {}, "Upload an image to classify."
    try:
        tensor = load_image(image, image_size=cfg.data.image_size)
    except ImageLoadError as exc:
        return {}, f"**Could not read that image.** {exc}"
    prediction = classifier.predict(tensor)
    table = {
        name: float(prediction.probabilities[i]) for i, name in enumerate(prediction.class_names)
    }
    caption = (
        f"**{prediction.label}** with {100 * prediction.confidence:.2f}% confidence, "
        f"{prediction.latency_ms:.2f} ms on {device.type}.\n\n"
        f"Images are resized to {cfg.data.image_size}x{cfg.data.image_size} to match the "
        f"training resolution. This model only knows {', '.join(prediction.class_names)}, "
        "so anything else is forced into one of those classes."
    )
    return table, caption


def explain_image(
    image: Any,
    classifier: Classifier,
    cfg: Config,
    methods: list[str],
    explain_target: str = "Predicted class",
    background: torch.Tensor | None = None,
) -> tuple[list[tuple[np.ndarray, str]], str, dict[str, float]]:
    """Run the selected explainability methods for the interface.

    Args:
        image: Uploaded image, or ``None``.
        classifier: Model to explain.
        cfg: Project configuration.
        methods: Method names to run.
        explain_target: ``"Predicted class"`` or a class name.
        background: Pre-sampled SHAP background, or ``None`` to skip SHAP.

    Returns:
        ``(gallery items, Markdown caption, seconds per method)``.

    """
    from .pipeline import build_explainer_set

    if image is None:
        return [], "Upload an image first.", {}
    if not methods:
        return [], "Select at least one explainability method.", {}
    try:
        tensor = load_image(image, image_size=cfg.data.image_size)
    except ImageLoadError as exc:
        return [], f"**Could not read that image.** {exc}", {}

    prediction = classifier.predict(tensor)
    target = prediction.label_index
    if explain_target != "Predicted class":
        if explain_target not in prediction.class_names:
            return [], f"**Unknown class {explain_target!r}.**", {}
        target = prediction.class_names.index(explain_target)

    note_suffix = ""
    wanted = list(methods)
    if "shap" in wanted and background is None:
        wanted = [m for m in wanted if m != "shap"]
        note_suffix = (
            "\n\n_SHAP was skipped: it needs the CIFAR-10 training split for its background "
            "sample. Run `xai prepare-data` on this machine to enable it._"
        )
        if not wanted:
            return [], "Only SHAP was selected, and it is unavailable." + note_suffix, {}

    try:
        explainers = build_explainer_set(
            classifier,
            cfg,
            wanted,
            background_source=None if background is None else _BackgroundAdapter(background),
        )
    except (ValueError, ExplainerError) as exc:
        return [], f"**Could not build the explainers.** {exc}", {}

    display = tensor.permute(1, 2, 0).cpu().numpy()
    gallery: list[tuple[np.ndarray, str]] = [(display, "Input")]
    timings: dict[str, float] = {}
    for name, explainer in explainers.items():
        try:
            explanation = explainer.explain(tensor, target)
        except ExplainerError as exc:
            LOGGER.warning("%s failed: %s", name, exc)
            continue
        timings[explanation.display_name] = round(explanation.seconds, 4)
        gallery.append(
            (
                _overlay(display, explanation.attribution, explanation.kind),
                f"{explanation.display_name}, {explanation.seconds * 1000:.0f} ms",
            )
        )
        gallery.append(
            (
                _attribution_image(explanation.attribution, explanation.kind),
                f"{explanation.display_name} (attribution)",
            )
        )

    caption = (
        f"Explaining class **{prediction.class_names[target]}**. The prediction was "
        f"**{prediction.label}** ({100 * prediction.confidence:.2f}%).\n\n"
        "Warm colours mark pixels that push the score towards the explained class. For the "
        "signed methods (Integrated Gradients, SHAP, LIME) blue marks pixels that push it "
        "away and grey means no contribution." + note_suffix
    )
    return gallery, caption, timings


def build_interface(cfg: Config, paths: ProjectPaths, device: torch.device):
    """Build the Gradio Blocks interface.

    Args:
        cfg: Project configuration.
        paths: Resolved project paths.
        device: Device to run inference on.

    Returns:
        The assembled ``gradio.Blocks`` application.

    Raises:
        AppError: If no checkpoint exists, since there would be nothing to show.

    """
    import gradio as gr

    checkpoints = _trained_models(cfg, paths)
    if not checkpoints:
        raise AppError(
            f"no trained checkpoints found in {paths.artifacts}. "
            "Run 'xai train' first, then start the interface again."
        )

    # Checkpoints are loaded once and reused; reloading per request would make
    # the first explanation of every click several seconds slower.
    classifiers: dict[str, Classifier] = {}
    for label, path in checkpoints.items():
        try:
            classifiers[label] = Classifier.from_checkpoint(path, device=device)
        except CheckpointError as exc:  # pragma: no cover - corrupt checkpoint
            LOGGER.error("skipping %s: %s", label, exc)
    if not classifiers:
        raise AppError("every checkpoint failed to load; retrain with 'xai train'")

    background_cache: dict[str, torch.Tensor] = {}

    def _background() -> torch.Tensor | None:
        """Lazily sample the SHAP background from the training split."""
        if "tensor" in background_cache:
            return background_cache["tensor"]
        try:
            from .data import build_data
            from .explain import sample_background

            bundle = build_data(cfg, paths.data, download=False)
            tensor = sample_background(
                bundle.train, cfg.explain.shap_background_size, seed=cfg.seed
            )
        except Exception as exc:  # the dataset may be absent on a deploy box
            LOGGER.warning("SHAP background unavailable: %s", exc)
            tensor = None  # type: ignore[assignment]
        background_cache["tensor"] = tensor  # type: ignore[assignment]
        return tensor

    def classify(image: Any, model_label: str) -> tuple[dict[str, float], str]:
        """Interface wrapper: resolve the chosen model, then classify."""
        return classify_image(image, classifiers[model_label], cfg, device)

    def explain(image: Any, model_label: str, methods: list[str], explain_target: str):
        """Interface wrapper: resolve the chosen model, then explain."""
        return explain_image(
            image,
            classifiers[model_label],
            cfg,
            list(methods),
            explain_target,
            background=_background() if "shap" in methods else None,
        )

    def load_metrics() -> tuple[str, list[Any]]:
        """Load the saved evaluation report and figures, if a run produced them."""
        report = paths.outputs / "evaluation_report_test.md"
        text = (
            report.read_text(encoding="utf-8")
            if report.is_file()
            else (
                "No evaluation report found yet. Run `xai evaluate` (and optionally "
                "`xai faithfulness`) to produce one; this tab reads it from "
                f"`{paths.outputs}`."
            )
        )
        figures = sorted(str(p) for p in paths.outputs.glob("*.png"))
        return text, figures

    method_choices = [(info["display_name"], info["name"]) for info in method_info()]
    class_names = next(iter(classifiers.values())).class_names

    with gr.Blocks(title="Explainable image classification", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Explainable image classification\n"
            f"Two CNNs trained on a five-class CIFAR-10 subset "
            f"({', '.join(class_names)}), with six explainability methods.\n\n"
            f"Running on **{device.type}**. Inputs are resized to "
            f"{cfg.data.image_size}x{cfg.data.image_size}."
        )
        with gr.Tab("Classify and explain"):
            with gr.Row():
                with gr.Column(scale=1):
                    image_input = gr.Image(type="numpy", label="Image", height=240)
                    model_choice = gr.Dropdown(
                        choices=list(classifiers),
                        value=next(iter(classifiers)),
                        label="Model",
                    )
                    method_choice = gr.CheckboxGroup(
                        choices=method_choices,
                        value=[m for m in ("gradcam", "gradcam_pp", "integrated_gradients") if m in available_methods()],
                        label="Explainability methods",
                    )
                    target_choice = gr.Dropdown(
                        choices=["Predicted class", *class_names],
                        value="Predicted class",
                        label="Explain which class",
                    )
                    classify_button = gr.Button("Classify", variant="secondary")
                    explain_button = gr.Button("Generate explanations", variant="primary")
                with gr.Column(scale=2):
                    probabilities = gr.Label(label="Class probabilities", num_top_classes=5)
                    prediction_note = gr.Markdown()
            gallery = gr.Gallery(label="Explanations", columns=4, height=460, object_fit="contain")
            explanation_note = gr.Markdown()
            timing_table = gr.JSON(label="Seconds per explanation")

            classify_button.click(
                classify, [image_input, model_choice], [probabilities, prediction_note]
            )
            image_input.change(
                classify, [image_input, model_choice], [probabilities, prediction_note]
            )
            explain_button.click(
                explain,
                [image_input, model_choice, method_choice, target_choice],
                [gallery, explanation_note, timing_table],
            )

        with gr.Tab("Evaluation and metrics"):
            gr.Markdown(
                "Figures and the report below are read from the project's `outputs/` "
                "directory; they are whatever the last evaluation run measured."
            )
            refresh = gr.Button("Reload from disk")
            report_view = gr.Markdown()
            figure_gallery = gr.Gallery(label="Saved figures", columns=2, height=620)
            refresh.click(load_metrics, None, [report_view, figure_gallery])
            demo.load(load_metrics, None, [report_view, figure_gallery])

        with gr.Tab("Methods"):
            gr.Markdown(
                "\n".join(
                    [
                        "| Method | Kind | Uses gradients | What it does |",
                        "|---|---|---|---|",
                        *[
                            f"| {i['display_name']} | {i['kind']} | "
                            f"{'yes' if i['requires_gradients'] else 'no'} | {i['description']} |"
                            for i in method_info()
                        ],
                    ]
                )
            )

    return demo


def launch(
    cfg: Config,
    paths: ProjectPaths,
    device: torch.device,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
) -> None:
    """Build and serve the interface.

    Raises:
        AppError: If no usable checkpoint is available.

    """
    demo = build_interface(cfg, paths, device)
    print(f"serving on http://{host}:{port}")
    # Only arguments that every Gradio 4/5/6 release accepts are passed here;
    # show_api, for instance, was removed in Gradio 6.
    demo.launch(server_name=host, server_port=port, share=share)
