"""Grad-CAM and Grad-CAM++.

Both methods are implemented directly on top of autograd rather than through a
third-party wrapper: Grad-CAM++ needs the second- and third-order activation
terms, and computing them here keeps the two methods sharing one code path, so
a difference between their outputs can only come from the weighting rule.

References:
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
    Gradient-based Localization", ICCV 2017.
    Chattopadhay et al., "Grad-CAM++: Generalized Gradient-based Visual
    Explanations for Deep Convolutional Networks", WACV 2018.

"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..models import target_layer as resolve_target_layer
from .base import Explainer, ExplainerError, normalize_map


class _ActivationCapture:
    """Context manager that records a layer's forward activation."""

    def __init__(self, layer: nn.Module) -> None:
        self.layer = layer
        self.activation: torch.Tensor | None = None
        self._handle = None

    def __enter__(self) -> _ActivationCapture:
        def hook(_module, _inputs, output: torch.Tensor) -> None:
            # retain_grad is not enough here: the tensor is kept so that
            # torch.autograd.grad can differentiate the score with respect to it.
            self.activation = output

        self._handle = self.layer.register_forward_hook(hook)
        return self

    def __exit__(self, *exc_info) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class GradCAMBase(Explainer):
    """Shared machinery for Grad-CAM-style class activation maps."""

    kind = "heatmap"
    requires_gradients = True

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cpu",
        *,
        layer: nn.Module | None = None,
    ) -> None:
        """Initialise the explainer.

        Args:
            model: Pixel-space model to explain.
            device: Device the model lives on.
            layer: Convolution to hook. Defaults to the model's declared
                ``target_layer_name``, else its last ``nn.Conv2d``.

        """
        super().__init__(model, device)
        self.layer = layer if layer is not None else resolve_target_layer(self.model)

    def _activations_and_grads(
        self, image: torch.Tensor, target: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(activations, gradients)`` of the target layer for one image."""
        self.model.zero_grad(set_to_none=True)
        with _ActivationCapture(self.layer) as capture, torch.enable_grad():
            logits = self.model(image.requires_grad_(False))
            activation = capture.activation
            if activation is None:
                raise ExplainerError(
                    "the target layer did not fire during the forward pass; "
                    "check that the chosen layer belongs to this model"
                )
            score = logits[0, target]
            (gradient,) = torch.autograd.grad(score, activation, retain_graph=False)
        return activation.detach(), gradient.detach()

    def _project(self, activation: torch.Tensor, weights: torch.Tensor, size: tuple[int, int]):
        """Weight channels, rectify, upsample to ``size`` and scale to ``[0, 1]``."""
        cam = (weights.view(1, -1, 1, 1) * activation).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
        return normalize_map(cam.squeeze().cpu().numpy())


class GradCAM(GradCAMBase):
    """Grad-CAM: channels weighted by their globally average-pooled gradient."""

    name = "gradcam"
    display_name = "Grad-CAM"

    def _explain(self, image: torch.Tensor, target: int) -> tuple[np.ndarray, dict[str, Any]]:
        activation, gradient = self._activations_and_grads(image, target)
        weights = gradient.mean(dim=(2, 3)).squeeze(0)
        cam = self._project(activation, weights, image.shape[-2:])
        return cam, {"layer": type(self.layer).__name__, "feature_shape": tuple(activation.shape[1:])}


class GradCAMPlusPlus(GradCAMBase):
    r"""Grad-CAM++: pixel-wise gradient weighting for better multi-instance maps.

    The per-location coefficients are

    .. math:: \\alpha_{ij}^{c} = \\frac{g_{ij}^2}{2 g_{ij}^2 + \\sum_{ab} A_{ab} g_{ij}^3}

    and the channel weight is :math:`\\sum_{ij} \\alpha_{ij}^{c}\\,\\mathrm{ReLU}(g_{ij})`,
    which reduces to Grad-CAM's average pooling when the gradient is constant
    across the feature map.
    """

    name = "gradcam_pp"
    display_name = "Grad-CAM++"

    #: Guard against division by zero where the gradient vanishes.
    EPS = 1e-8

    def _explain(self, image: torch.Tensor, target: int) -> tuple[np.ndarray, dict[str, Any]]:
        activation, gradient = self._activations_and_grads(image, target)
        grad2 = gradient.pow(2)
        grad3 = grad2 * gradient
        sum_activation = activation.sum(dim=(2, 3), keepdim=True)
        denominator = 2.0 * grad2 + sum_activation * grad3
        alpha = grad2 / torch.where(
            denominator.abs() < self.EPS, torch.full_like(denominator, self.EPS), denominator
        )
        weights = (alpha * F.relu(gradient)).sum(dim=(2, 3)).squeeze(0)
        cam = self._project(activation, weights, image.shape[-2:])
        return cam, {"layer": type(self.layer).__name__, "feature_shape": tuple(activation.shape[1:])}
