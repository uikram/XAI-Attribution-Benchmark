"""Quantitative evaluation of explanation quality.

Visual plausibility is not evidence that an attribution map reflects the
model's behaviour, so explanations are scored with the two standard causal
checks used alongside RISE: *deletion* removes the highest-ranked pixels and
expects the target-class score to fall quickly, while *insertion* adds them to
a blurred image and expects the score to rise quickly.  Both are summarised as
the area under the resulting score curve, so lower deletion AUC and higher
insertion AUC both mean a better-localised explanation.

Reference:
    Petsiuk et al., "RISE: Randomized Input Sampling for Explanation of
    Black-box Models", BMVC 2018, Section 4.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class FaithfulnessScores:
    """Deletion and insertion curves for one explanation."""

    deletion_auc: float
    insertion_auc: float
    deletion_curve: list[float] = field(default_factory=list)
    insertion_curve: list[float] = field(default_factory=list)
    fractions: list[float] = field(default_factory=list)

    @property
    def score_gap(self) -> float:
        """Insertion AUC minus deletion AUC; larger is better."""
        return self.insertion_auc - self.deletion_auc


def _blurred_reference(image: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    """Return a heavily blurred copy of ``image``, used as the insertion base.

    A blurred image is preferred to a black one because it preserves low
    frequency colour layout; score increases then reflect the inserted detail
    rather than the removal of a large black region.
    """
    radius = max(1, int(round(3 * sigma)))
    size = 2 * radius + 1
    coords = torch.arange(size, dtype=torch.float32) - radius
    kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = torch.outer(kernel_1d, kernel_1d).to(image.device)
    kernel = kernel.expand(image.shape[1], 1, size, size)
    padded = F.pad(image, (radius,) * 4, mode="reflect")
    return F.conv2d(padded, kernel, groups=image.shape[1])


@torch.no_grad()
def faithfulness_curves(
    model: nn.Module,
    image: torch.Tensor,
    attribution: np.ndarray,
    target: int,
    *,
    step: float = 0.05,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> FaithfulnessScores:
    """Score an attribution map by deletion and insertion.

    Args:
        model: Pixel-space model returning logits for ``[0, 1]`` input.
        image: ``3xHxW`` or ``1x3xHxW`` image in ``[0, 1]``.
        attribution: ``HxW`` importance map; only the ranking of values matters.
        target: Class index whose score is tracked.
        step: Fraction of pixels changed per step.
        batch_size: Perturbed images evaluated per forward pass.
        device: Device to run on.

    Returns:
        The two curves and their areas under the curve.

    Raises:
        ValueError: If the attribution shape does not match the image, or
            ``step`` is outside ``(0, 0.5]``.

    """
    if not 0.0 < step <= 0.5:
        raise ValueError("step must lie in (0, 0.5]")
    tensor = image if image.dim() == 4 else image.unsqueeze(0)
    tensor = tensor.to(device=torch.device(device), dtype=torch.float32)
    height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
    if attribution.shape != (height, width):
        raise ValueError(
            f"attribution shape {attribution.shape} does not match image {(height, width)}"
        )

    model = model.to(device).eval()
    # Rank pixels by importance; use the magnitude so signed maps are handled.
    order = np.argsort(np.abs(np.asarray(attribution, dtype=np.float64)).ravel())[::-1]
    total = height * width
    per_step = max(1, int(round(step * total)))
    checkpoints = list(range(0, total + 1, per_step))
    if checkpoints[-1] != total:
        checkpoints.append(total)

    reference = _blurred_reference(tensor)

    def run(build) -> list[float]:
        """Evaluate the target-class probability at every checkpoint."""
        scores: list[float] = []
        for start in range(0, len(checkpoints), batch_size):
            batch = torch.cat([build(k) for k in checkpoints[start : start + batch_size]], dim=0)
            probs = torch.softmax(model(batch), dim=1)[:, target]
            scores.extend(probs.detach().cpu().tolist())
        return scores

    flat_mask_template = torch.ones(total, device=tensor.device)

    def deleted(k: int) -> torch.Tensor:
        """Image with the ``k`` most important pixels replaced by the reference."""
        mask = flat_mask_template.clone()
        if k:
            mask[torch.as_tensor(order[:k].copy(), device=tensor.device)] = 0.0
        mask = mask.view(1, 1, height, width)
        return tensor * mask + reference * (1 - mask)

    def inserted(k: int) -> torch.Tensor:
        """Blurred image with the ``k`` most important pixels restored."""
        mask = torch.zeros(total, device=tensor.device)
        if k:
            mask[torch.as_tensor(order[:k].copy(), device=tensor.device)] = 1.0
        mask = mask.view(1, 1, height, width)
        return tensor * mask + reference * (1 - mask)

    deletion = run(deleted)
    insertion = run(inserted)
    fractions = [k / total for k in checkpoints]
    return FaithfulnessScores(
        deletion_auc=float(np.trapezoid(deletion, fractions)),
        insertion_auc=float(np.trapezoid(insertion, fractions)),
        deletion_curve=[float(v) for v in deletion],
        insertion_curve=[float(v) for v in insertion],
        fractions=[float(f) for f in fractions],
    )
