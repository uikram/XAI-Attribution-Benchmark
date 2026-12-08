"""Common interface for every explainability method.

All explainers consume a single image in ``[0, 1]`` pixel space and return an
:class:`Explanation` whose ``attribution`` is a ``HxW`` map on the same grid as
the image.  A uniform contract is what makes side-by-side comparison, the
faithfulness benchmark and the web interface possible without special cases.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from ..models import PixelSpaceModel


class ExplainerError(RuntimeError):
    """Raised when an explanation cannot be produced."""


@dataclass
class Explanation:
    """The result of applying one explainability method to one image.

    Attributes:
        method: Registry key of the method that produced this result.
        display_name: Human-readable method name for figure titles.
        attribution: ``HxW`` float array. For ``kind="heatmap"`` it is scaled to
            ``[0, 1]``; for ``kind="signed"`` it keeps its sign and is scaled so
            the largest magnitude is 1.
        kind: ``"heatmap"``, ``"signed"`` or ``"superpixel"``.
        target: Class index the explanation was computed for.
        seconds: Wall-clock time spent producing the explanation.
        extra: Method-specific payload, e.g. LIME segment masks.

    """

    method: str
    display_name: str
    attribution: np.ndarray
    kind: str
    target: int
    seconds: float
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.attribution.ndim != 2:
            raise ExplainerError(
                f"{self.method}: attribution must be a 2-D map, got shape {self.attribution.shape}"
            )
        if not np.isfinite(self.attribution).all():
            raise ExplainerError(f"{self.method}: attribution contains NaN or infinite values")

    @property
    def positive(self) -> np.ndarray:
        """Return the non-negative part of the attribution, scaled to ``[0, 1]``."""
        pos = np.maximum(self.attribution, 0.0)
        peak = float(pos.max())
        return pos / peak if peak > 0 else pos


def normalize_map(array: np.ndarray, *, signed: bool = False) -> np.ndarray:
    """Scale an attribution map for display.

    Args:
        array: Raw attribution of any shape ``HxW``.
        signed: Keep the sign and divide by the largest magnitude. Otherwise
            clamp negatives to zero and min-max scale into ``[0, 1]``.

    Returns:
        The scaled map as ``float32``. A constant input maps to all zeros,
        which avoids dividing by zero and is the honest rendering of "no signal".

    """
    data = np.nan_to_num(np.asarray(array, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if signed:
        peak = float(np.abs(data).max())
        return data / peak if peak > 0 else data
    data = np.maximum(data, 0.0)
    low, high = float(data.min()), float(data.max())
    if high - low <= 0:
        return np.zeros_like(data)
    return (data - low) / (high - low)


class Explainer(ABC):
    """Base class for explainability methods.

    Subclasses implement :meth:`_explain`; :meth:`explain` adds input
    validation and timing so every method is measured the same way.
    """

    #: Registry key.
    name: str = "base"
    #: Name used in figure titles.
    display_name: str = "Base"
    #: One of ``"heatmap"``, ``"signed"``, ``"superpixel"``.
    kind: str = "heatmap"
    #: Whether the method needs gradients (used only for documentation/reports).
    requires_gradients: bool = False

    def __init__(self, model: nn.Module, device: torch.device | str = "cpu") -> None:
        """Initialise the explainer.

        Args:
            model: A :class:`~xai_imgcls.models.PixelSpaceModel` accepting
                ``[0, 1]`` input.
            device: Device the model lives on.

        Raises:
            ExplainerError: If ``model`` is not a pixel-space model, which would
                silently mis-scale every attribution.

        """
        if not isinstance(model, PixelSpaceModel):
            raise ExplainerError(
                f"{type(self).__name__} expects a PixelSpaceModel so attributions are "
                "computed in [0, 1] pixel space; wrap the classifier first"
            )
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------ public

    def explain(self, image: torch.Tensor, target: int | None = None) -> Explanation:
        """Explain one image.

        Args:
            image: ``3xHxW`` tensor in ``[0, 1]`` (a ``1x3xHxW`` batch is accepted).
            target: Class index to explain. ``None`` uses the predicted class.

        Returns:
            The explanation, including the time it took.

        Raises:
            ExplainerError: If the image shape or value range is invalid, or if
                ``target`` is out of range.

        """
        tensor = self._validate_image(image)
        if target is None:
            target = self.predict(tensor)[0]
        target = int(target)
        num_classes = self._num_classes(tensor)
        if not 0 <= target < num_classes:
            raise ExplainerError(
                f"target {target} is out of range for a {num_classes}-class model"
            )
        started = time.perf_counter()
        attribution, extra = self._explain(tensor, target)
        elapsed = time.perf_counter() - started
        return Explanation(
            method=self.name,
            display_name=self.display_name,
            attribution=np.asarray(attribution, dtype=np.float32),
            kind=self.kind,
            target=target,
            seconds=elapsed,
            extra=extra,
        )

    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> tuple[int, np.ndarray]:
        """Return ``(predicted class, probabilities)`` for a ``[0, 1]`` image."""
        tensor = self._validate_image(image)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        return int(probs.argmax()), probs

    # ----------------------------------------------------------------- helpers

    def _validate_image(self, image: torch.Tensor) -> torch.Tensor:
        """Coerce an image to a validated ``1x3xHxW`` batch on the right device."""
        if not isinstance(image, torch.Tensor):
            raise ExplainerError(f"expected a torch.Tensor image, got {type(image).__name__}")
        tensor = image.detach()
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
            raise ExplainerError(
                f"expected a single 3-channel image (3, H, W), got shape {tuple(image.shape)}"
            )
        tensor = tensor.to(device=self.device, dtype=torch.float32)
        low, high = float(tensor.min()), float(tensor.max())
        if low < -1e-3 or high > 1.0 + 1e-3:
            raise ExplainerError(
                f"image values must lie in [0, 1]; got [{low:.3f}, {high:.3f}]. "
                "Pass the un-normalised display image, not the normalised model input."
            )
        return tensor.clamp(0.0, 1.0)

    @torch.no_grad()
    def _num_classes(self, tensor: torch.Tensor) -> int:
        """Return the model's output dimensionality."""
        return int(self.model(tensor).shape[1])

    @abstractmethod
    def _explain(
        self, image: torch.Tensor, target: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute the raw attribution for a validated ``1x3xHxW`` batch.

        Returns:
            ``(attribution, extra)`` where ``attribution`` is ``HxW``.

        """
        raise NotImplementedError
