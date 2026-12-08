"""Explainability methods and their registry.

Methods are constructed by name through :func:`build_explainer` so that the
CLI, the web interface and the test suite all refer to them as plain strings
and all receive consistently configured instances.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from ..config import ExplainConfig
from .activation_max import ClassVisualisation, maximise_class
from .base import Explainer, ExplainerError, Explanation, normalize_map
from .faithfulness import FaithfulnessScores, faithfulness_curves
from .gradcam import GradCAM, GradCAMBase, GradCAMPlusPlus
from .gradients import IntegratedGradientsExplainer, ShapExplainer
from .perturbation import LimeExplainer, RiseExplainer

__all__ = [
    "ClassVisualisation",
    "Explainer",
    "ExplainerError",
    "Explanation",
    "FaithfulnessScores",
    "GradCAM",
    "GradCAMBase",
    "GradCAMPlusPlus",
    "IntegratedGradientsExplainer",
    "LimeExplainer",
    "RiseExplainer",
    "ShapExplainer",
    "available_methods",
    "build_explainer",
    "build_explainers",
    "display_name",
    "faithfulness_curves",
    "maximise_class",
    "method_info",
    "normalize_map",
    "register_explainer",
    "sample_background",
]

_REGISTRY: dict[str, type[Explainer]] = {
    GradCAM.name: GradCAM,
    GradCAMPlusPlus.name: GradCAMPlusPlus,
    IntegratedGradientsExplainer.name: IntegratedGradientsExplainer,
    ShapExplainer.name: ShapExplainer,
    LimeExplainer.name: LimeExplainer,
    RiseExplainer.name: RiseExplainer,
}

#: Short descriptions used by the CLI's ``list-methods`` command and the web UI.
_DESCRIPTIONS: dict[str, str] = {
    "gradcam": "Gradient-weighted class activation map from the last conv layer.",
    "gradcam_pp": "Grad-CAM with pixel-wise gradient weighting (Grad-CAM++).",
    "integrated_gradients": "Path integral of gradients from a black baseline.",
    "shap": "SHAP values via expected gradients over a training background set.",
    "lime": "Local linear surrogate fitted on superpixel perturbations.",
    "rise": "Saliency from randomly masked copies of the input.",
}


def available_methods() -> list[str]:
    """Return every registered method name, sorted."""
    return sorted(_REGISTRY)


def display_name(method: str) -> str:
    """Return the figure-friendly name of a registered method."""
    try:
        return _REGISTRY[method].display_name
    except KeyError as exc:
        raise KeyError(_unknown_message(method)) from exc


def method_info() -> list[dict[str, Any]]:
    """Return name, display name, kind and description for every method."""
    return [
        {
            "name": name,
            "display_name": cls.display_name,
            "kind": cls.kind,
            "requires_gradients": cls.requires_gradients,
            "description": _DESCRIPTIONS.get(name, ""),
        }
        for name, cls in sorted(_REGISTRY.items())
    ]


def _unknown_message(method: str) -> str:
    """Build the error text listing valid method names."""
    return f"unknown explainability method {method!r}; available: {', '.join(available_methods())}"


def register_explainer(cls: type[Explainer], description: str = "") -> None:
    """Add an explainer class to the registry.

    Args:
        cls: Explainer subclass with a unique ``name``.
        description: One-line summary shown by ``xai list-methods``.

    Raises:
        ValueError: If the name is already taken.

    """
    if cls.name in _REGISTRY:
        raise ValueError(f"explainer {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    if description:
        _DESCRIPTIONS[cls.name] = description


def build_explainer(
    method: str,
    model: nn.Module,
    cfg: ExplainConfig,
    *,
    device: torch.device | str = "cpu",
    seed: int = 42,
    image_size: int = 32,
    background: torch.Tensor | None = None,
    **overrides: Any,
) -> Explainer:
    """Instantiate one explainer with the configured hyper-parameters.

    Args:
        method: Registry key, for example ``"gradcam_pp"``.
        model: Pixel-space model to explain.
        cfg: Explainability section of the configuration.
        device: Device the model lives on.
        seed: Seed for the stochastic methods (LIME, RISE, SHAP).
        image_size: Side length of the square input.
        background: Reference images for SHAP, ``Nx3xHxW`` in ``[0, 1]``.
        **overrides: Extra keyword arguments passed to the explainer.

    Returns:
        A ready-to-use explainer.

    Raises:
        KeyError: If ``method`` is not registered.
        ExplainerError: If SHAP is requested without a background set.

    """
    if method not in _REGISTRY:
        raise KeyError(_unknown_message(method))
    cls = _REGISTRY[method]
    kwargs = dict(_default_kwargs(method, cfg, seed=seed, image_size=image_size, background=background))
    kwargs.update(overrides)
    return cls(model, device, **kwargs)  # type: ignore[arg-type]


def _default_kwargs(
    method: str,
    cfg: ExplainConfig,
    *,
    seed: int,
    image_size: int,
    background: torch.Tensor | None,
) -> dict[str, Any]:
    """Map the configuration onto each explainer's constructor arguments."""
    if method in {"gradcam", "gradcam_pp"}:
        return {}
    if method == "integrated_gradients":
        return {"steps": cfg.ig_steps}
    if method == "shap":
        if background is None:
            raise ExplainerError(
                "SHAP needs a background sample. Pass background=<tensor> or use "
                "build_explainers(), which draws one from the training split."
            )
        return {
            "background": background[: cfg.shap_background_size],
            "num_samples": cfg.shap_num_samples,
        }
    if method == "lime":
        return {
            "num_samples": cfg.lime_num_samples,
            "num_features": cfg.lime_num_features,
            "batch_size": cfg.lime_batch_size,
            "segmentation": cfg.lime_segmentation,
            "slic_segments": cfg.lime_slic_segments,
            "random_state": seed,
        }
    if method == "rise":
        return {
            "num_masks": cfg.rise_num_masks,
            "mask_resolution": cfg.rise_mask_resolution,
            "probability": cfg.rise_probability,
            "batch_size": cfg.rise_batch_size,
            "image_size": image_size,
            "seed": seed,
        }
    return {}  # pragma: no cover - reached only by a custom registration


def build_explainers(
    methods: Sequence[str],
    model: nn.Module,
    cfg: ExplainConfig,
    *,
    device: torch.device | str = "cpu",
    seed: int = 42,
    image_size: int = 32,
    background: torch.Tensor | None = None,
) -> dict[str, Explainer]:
    """Instantiate several explainers, keeping the requested order.

    Raises:
        KeyError: If any name is unknown; the message lists valid names.

    """
    unknown = [m for m in methods if m not in _REGISTRY]
    if unknown:
        raise KeyError(
            f"unknown explainability method(s): {', '.join(unknown)}. "
            f"Available: {', '.join(available_methods())}"
        )
    return {
        method: build_explainer(
            method,
            model,
            cfg,
            device=device,
            seed=seed,
            image_size=image_size,
            background=background,
        )
        for method in methods
    }


def sample_background(
    dataset: Any, size: int, *, seed: int = 42
) -> torch.Tensor:
    """Draw a background batch of display images for SHAP.

    Args:
        dataset: Object exposing ``__len__`` and ``display_image(index)``.
        size: Number of images to draw.
        seed: Seed for the sampling.

    Returns:
        An ``Nx3xHxW`` tensor in ``[0, 1]``.

    Raises:
        ValueError: If the dataset is empty.

    """
    import numpy as np

    length = len(dataset)
    if length == 0:
        raise ValueError("cannot draw a SHAP background from an empty dataset")
    rng = np.random.default_rng(seed)
    count = min(int(size), length)
    indices = rng.choice(length, size=count, replace=False)
    return torch.stack([dataset.display_image(int(i)) for i in indices])
