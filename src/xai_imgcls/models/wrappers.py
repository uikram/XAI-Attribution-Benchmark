"""Input-space adapters shared by every explainability method."""

from __future__ import annotations

import torch
from torch import nn


class PixelSpaceModel(nn.Module):
    """Wrap a model so it accepts images in ``[0, 1]`` instead of normalised ones.

    The classifiers are trained on normalised tensors, but explainers are far
    easier to reason about in pixel space: a zero baseline is a black image,
    LIME and RISE can mask raw pixels, and attribution maps line up with what
    the user sees.  Folding normalisation into the forward pass means every
    method in :mod:`xai_imgcls.explain` shares one convention, and gradients
    flow through the normalisation as they should.
    """

    def __init__(
        self,
        model: nn.Module,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
    ) -> None:
        """Initialise the wrapper.

        Args:
            model: Trained classifier expecting normalised input.
            mean: Per-channel normalisation mean used during training.
            std: Per-channel normalisation standard deviation.

        """
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise a ``[0, 1]`` batch and return the wrapped model's logits."""
        if x.dim() != 4 or x.shape[1] != 3:
            raise ValueError(f"expected an (N, 3, H, W) batch, got {tuple(x.shape)}")
        return self.model((x - self.mean) / self.std)
