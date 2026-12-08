"""Model registry.

Models are looked up by name so that configuration files, the CLI and the web
interface can all refer to them as plain strings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from torch import nn

from .complex_cnn import ComplexCNN
from .simple_cnn import SimpleCNN
from .wrappers import PixelSpaceModel

__all__ = [
    "ComplexCNN",
    "PixelSpaceModel",
    "SimpleCNN",
    "available_models",
    "build_model",
    "display_name",
    "register_model",
    "target_layer",
]

_REGISTRY: dict[str, Callable[..., nn.Module]] = {
    "simple_cnn": SimpleCNN,
    "complex_cnn": ComplexCNN,
}

_DISPLAY_NAMES: dict[str, str] = {
    "simple_cnn": "Simple CNN",
    "complex_cnn": "Complex CNN",
}


def register_model(name: str, factory: Callable[..., nn.Module], display: str | None = None) -> None:
    """Add a model factory to the registry.

    Args:
        name: Key used in configuration files and on the command line.
        factory: Callable accepting ``num_classes`` and ``image_size``.
        display: Human-readable name used in figure titles.

    Raises:
        ValueError: If ``name`` is already registered.

    """
    if name in _REGISTRY:
        raise ValueError(f"model {name!r} is already registered")
    _REGISTRY[name] = factory
    _DISPLAY_NAMES[name] = display or name.replace("_", " ").title()


def available_models() -> list[str]:
    """Return the registered model names, sorted."""
    return sorted(_REGISTRY)


def build_model(name: str, num_classes: int, image_size: int = 32) -> nn.Module:
    """Instantiate a registered model.

    Args:
        name: Registry key, for example ``"simple_cnn"``.
        num_classes: Number of output logits.
        image_size: Side length of the square input.

    Returns:
        A freshly initialised model on the CPU.

    Raises:
        KeyError: If ``name`` is not registered.

    """
    try:
        factory = _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(
            f"unknown model {name!r}; available: {', '.join(available_models())}"
        ) from exc
    return factory(num_classes=num_classes, image_size=image_size)


def display_name(name: str) -> str:
    """Return the figure-friendly name for a registered model."""
    return _DISPLAY_NAMES.get(name, name.replace("_", " ").title())


def target_layer(model: nn.Module) -> nn.Module:
    """Return the convolution that Grad-CAM-style methods should hook.

    The layer is read from the model's ``target_layer_name`` attribute when
    present; otherwise the last ``nn.Conv2d`` in module order is used.

    Args:
        model: Model (or :class:`PixelSpaceModel`) to inspect.

    Returns:
        The convolutional module to attach hooks to.

    Raises:
        ValueError: If the model contains no convolutional layer.

    """
    inner = model.model if isinstance(model, PixelSpaceModel) else model
    name = getattr(inner, "target_layer_name", None)
    if name is not None:
        layer = getattr(inner, name, None)
        if isinstance(layer, nn.Module):
            return layer
        raise ValueError(
            f"{type(inner).__name__}.target_layer_name points at {name!r}, which is not a module"
        )
    convs: Iterable[nn.Module] = [m for m in inner.modules() if isinstance(m, nn.Conv2d)]
    convs = list(convs)
    if not convs:
        raise ValueError(f"{type(inner).__name__} has no Conv2d layer to attach Grad-CAM to")
    return convs[-1]


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count parameters in ``model``."""
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
