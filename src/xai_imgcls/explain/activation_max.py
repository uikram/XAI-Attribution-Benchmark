"""Class model visualisation by activation maximisation.

Gradient ascent on the input synthesises an image that maximally activates one
class logit, which shows what the network has learned to associate with that
class independently of any particular test image.

Reference:
    Simonyan et al., "Deep Inside Convolutional Networks: Visualising Image
    Classification Models and Saliency Maps", ICLR Workshop 2014.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..models import PixelSpaceModel


@dataclass
class ClassVisualisation:
    """A synthesised class prototype and the score it reached."""

    class_index: int
    image: np.ndarray  # HxWx3 in [0, 1]
    final_logit: float
    iterations: int


def _gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur an image batch channel-wise with a separable Gaussian kernel."""
    radius = max(1, int(round(2 * sigma)))
    size = 2 * radius + 1
    coords = torch.arange(size, dtype=torch.float32, device=image.device) - radius
    kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = torch.outer(kernel_1d, kernel_1d).expand(image.shape[1], 1, size, size)
    padded = F.pad(image, (radius,) * 4, mode="reflect")
    return F.conv2d(padded, kernel, groups=image.shape[1])


def maximise_class(
    model: nn.Module,
    class_index: int,
    *,
    image_size: int = 32,
    iterations: int = 500,
    learning_rate: float = 0.1,
    l2_decay: float = 0.01,
    blur_every: int = 0,
    blur_sigma: float = 0.5,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> ClassVisualisation:
    """Synthesise an image that maximises one class logit.

    Optimisation happens in pixel space and the image is clamped to ``[0, 1]``
    after every step, so the result is always a displayable image rather than an
    out-of-gamut tensor.

    Args:
        model: Pixel-space model to probe.
        class_index: Logit index to maximise.
        image_size: Side length of the square image to synthesise.
        iterations: Gradient-ascent steps.
        learning_rate: Adam step size on the image.
        l2_decay: Weight of the L2 penalty that discourages extreme pixels.
        blur_every: Apply a Gaussian prior every N steps; 0 disables it.
        blur_sigma: Standard deviation of that blur.
        device: Device to optimise on.
        seed: Seed for the random starting image, making results reproducible.

    Returns:
        The synthesised prototype.

    Raises:
        ValueError: If the model is not a pixel-space model, or ``class_index``
            is out of range.

    """
    if not isinstance(model, PixelSpaceModel):
        raise ValueError(
            "activation maximisation expects a PixelSpaceModel so the optimised "
            "tensor can be clamped to the displayable [0, 1] range"
        )
    if iterations < 1:
        raise ValueError("iterations must be positive")
    device = torch.device(device)
    model = model.to(device).eval()

    with torch.no_grad():
        num_classes = int(model(torch.zeros(1, 3, image_size, image_size, device=device)).shape[1])
    if not 0 <= class_index < num_classes:
        raise ValueError(f"class_index {class_index} is out of range for {num_classes} classes")

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    start = 0.5 + 0.05 * torch.randn(1, 3, image_size, image_size, generator=generator)
    image = start.to(device).clamp(0.0, 1.0).requires_grad_(True)
    optimizer = torch.optim.Adam([image], lr=learning_rate)

    final_logit = float("nan")
    for step in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        logit = logits[0, class_index]
        loss = -logit + l2_decay * image.pow(2).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            if blur_every and (step + 1) % blur_every == 0:
                image.data = _gaussian_blur(image.data, blur_sigma)
            image.data.clamp_(0.0, 1.0)
        final_logit = float(logit.detach().item())

    result = image.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
    return ClassVisualisation(
        class_index=class_index,
        image=np.clip(result, 0.0, 1.0),
        final_logit=final_logit,
        iterations=iterations,
    )
