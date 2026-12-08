"""Gradient-based attribution: Integrated Gradients and SHAP.

Integrated Gradients uses Captum's reference implementation.  For SHAP the
project prefers the ``shap`` package's :class:`~shap.GradientExplainer`
(expected gradients over a background sample); if that package is unavailable
the equivalent Captum estimator is used instead and the substitution is
recorded in the explanation's ``extra`` payload rather than hidden.

References:
    Sundararajan et al., "Axiomatic Attribution for Deep Networks", ICML 2017.
    Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions",
    NeurIPS 2017.

"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from torch import nn

from .base import Explainer, ExplainerError, normalize_map

LOGGER = logging.getLogger(__name__)


class IntegratedGradientsExplainer(Explainer):
    """Integrated Gradients against a black-image baseline.

    Attributions are summed over colour channels so the result is a single
    signed map: positive where a pixel pushed the model towards the target
    class, negative where it pushed away.
    """

    name = "integrated_gradients"
    display_name = "Integrated Gradients"
    kind = "signed"
    requires_gradients = True

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cpu",
        *,
        steps: int = 64,
        baseline: str = "black",
        internal_batch_size: int = 32,
    ) -> None:
        """Initialise the explainer.

        Args:
            model: Pixel-space model to explain.
            device: Device the model lives on.
            steps: Number of Riemann steps along the path.
            baseline: ``"black"`` (zeros), ``"white"`` (ones) or ``"grey"``.
            internal_batch_size: Path points evaluated per forward pass.

        Raises:
            ExplainerError: If ``steps`` or ``baseline`` is invalid.

        """
        super().__init__(model, device)
        if steps < 2:
            raise ExplainerError("integrated gradients needs at least 2 steps")
        if baseline not in {"black", "white", "grey"}:
            raise ExplainerError(f"unsupported baseline {baseline!r}")
        self.steps = int(steps)
        self.baseline = baseline
        self.internal_batch_size = max(1, int(internal_batch_size))

    def _baseline_tensor(self, image: torch.Tensor) -> torch.Tensor:
        """Return the reference input the path integral starts from."""
        if self.baseline == "black":
            return torch.zeros_like(image)
        if self.baseline == "white":
            return torch.ones_like(image)
        return torch.full_like(image, 0.5)

    def _explain(self, image: torch.Tensor, target: int) -> tuple[np.ndarray, dict[str, Any]]:
        from captum.attr import IntegratedGradients

        attributor = IntegratedGradients(self.model)
        with torch.enable_grad():
            attribution, delta = attributor.attribute(
                image,
                baselines=self._baseline_tensor(image),
                target=target,
                n_steps=self.steps,
                internal_batch_size=self.internal_batch_size,
                return_convergence_delta=True,
            )
        channel_sum = attribution.squeeze(0).sum(dim=0).detach().cpu().numpy()
        return normalize_map(channel_sum, signed=True), {
            "steps": self.steps,
            "baseline": self.baseline,
            # The completeness gap: how far the summed attribution is from the
            # difference in model output. Small values indicate a converged estimate.
            "convergence_delta": float(delta.abs().max().item()),
        }


class ShapExplainer(Explainer):
    """SHAP values estimated with expected gradients over a background sample.

    A background set drawn from the training distribution acts as the reference
    population, which is what distinguishes this from a single-baseline method
    like Integrated Gradients.
    """

    name = "shap"
    display_name = "SHAP (expected gradients)"
    kind = "signed"
    requires_gradients = True

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cpu",
        *,
        background: torch.Tensor | None = None,
        num_samples: int = 64,
        backend: str = "auto",
    ) -> None:
        """Initialise the explainer.

        Args:
            model: Pixel-space model to explain.
            device: Device the model lives on.
            background: ``Nx3xHxW`` reference images in ``[0, 1]``. Required;
                drawing it from the training split is handled by
                :func:`xai_imgcls.explain.build_explainer`.
            num_samples: Background draws per explanation.
            backend: ``"auto"``, ``"shap"`` or ``"captum"``.

        Raises:
            ExplainerError: If no background set is supplied or ``backend`` is
                unknown.

        """
        super().__init__(model, device)
        if background is None or background.numel() == 0:
            raise ExplainerError(
                "SHAP needs a background sample; pass background=<Nx3xHxW tensor in [0, 1]>"
            )
        if background.dim() != 4 or background.shape[1] != 3:
            raise ExplainerError(
                f"background must be (N, 3, H, W), got {tuple(background.shape)}"
            )
        if backend not in {"auto", "shap", "captum"}:
            raise ExplainerError(f"unsupported SHAP backend {backend!r}")
        self.background = background.to(self.device, dtype=torch.float32)
        self.num_samples = max(2, int(num_samples))
        self.backend = backend
        self._resolved_backend = self._resolve_backend(backend)

    @staticmethod
    def _resolve_backend(requested: str) -> str:
        """Pick the estimator implementation, preferring the ``shap`` package."""
        if requested == "captum":
            return "captum"
        try:
            import shap  # noqa: F401
        except ImportError:
            if requested == "shap":
                raise ExplainerError(
                    "backend='shap' was requested but the 'shap' package is not installed; "
                    "install it with 'pip install shap' or use backend='captum'"
                ) from None
            LOGGER.warning("shap package unavailable; using Captum's expected-gradients estimator")
            return "captum"
        return "shap"

    def _explain(self, image: torch.Tensor, target: int) -> tuple[np.ndarray, dict[str, Any]]:
        if self._resolved_backend == "shap":
            values = self._explain_with_shap(image, target)
        else:
            values = self._explain_with_captum(image, target)
        return normalize_map(values, signed=True), {
            "backend": self._resolved_backend,
            "background_size": int(self.background.shape[0]),
            "num_samples": self.num_samples,
        }

    def _explain_with_shap(self, image: torch.Tensor, target: int) -> np.ndarray:
        """Estimate SHAP values with ``shap.GradientExplainer``."""
        import shap

        explainer = shap.GradientExplainer(self.model, self.background)
        with torch.enable_grad():
            raw = explainer.shap_values(image, nsamples=self.num_samples)
        array = np.asarray(raw[0] if isinstance(raw, list) else raw)
        # Layouts seen in the wild: (N, C, H, W, classes) for a single array,
        # or (N, C, H, W) per class when a list is returned.
        if array.ndim == 5:
            selected = array[0, :, :, :, target]
        elif array.ndim == 4:
            selected = array[0]
        else:  # pragma: no cover - guards a future shap layout change
            raise ExplainerError(f"unexpected SHAP value shape {array.shape}")
        return selected.sum(axis=0)

    def _explain_with_captum(self, image: torch.Tensor, target: int) -> np.ndarray:
        """Estimate SHAP values with Captum's ``GradientShap``."""
        from captum.attr import GradientShap

        attributor = GradientShap(self.model)
        with torch.enable_grad():
            attribution = attributor.attribute(
                image,
                baselines=self.background,
                target=target,
                n_samples=self.num_samples,
                stdevs=0.09,
            )
        return attribution.squeeze(0).sum(dim=0).detach().cpu().numpy()
