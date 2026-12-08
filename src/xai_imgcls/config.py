"""Typed configuration objects loaded from YAML.

All tunable values live in one place so that scripts, the CLI, the test suite
and the web interface share a single source of truth.  Nothing in the codebase
reads magic numbers directly.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

T = TypeVar("T")

# CIFAR-10 class index -> display name for the five classes used here.
DEFAULT_CLASS_MAP: dict[int, str] = {
    0: "Airplane",
    1: "Automobile",
    2: "Bird",
    3: "Cat",
    4: "Deer",
}


class ConfigError(ValueError):
    """Raised when a configuration file or override is invalid."""


@dataclass
class DataConfig:
    """Dataset selection, splitting and normalisation."""

    dataset: str = "cifar10"
    #: Original CIFAR-10 label indices to keep, in display order.
    selected_classes: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    class_names: list[str] = field(
        default_factory=lambda: [DEFAULT_CLASS_MAP[i] for i in (0, 1, 2, 3, 4)]
    )
    image_size: int = 32
    #: Fraction of the official *training* split held out for validation.
    val_fraction: float = 0.1
    batch_size: int = 128
    eval_batch_size: int = 256
    num_workers: int = 2
    download: bool = True
    mean: list[float] = field(default_factory=lambda: [0.4914, 0.4822, 0.4465])
    std: list[float] = field(default_factory=lambda: [0.2470, 0.2435, 0.2616])
    augment: bool = True

    def __post_init__(self) -> None:
        if len(self.selected_classes) != len(self.class_names):
            raise ConfigError(
                "selected_classes and class_names must have the same length "
                f"(got {len(self.selected_classes)} and {len(self.class_names)})"
            )
        if len(set(self.selected_classes)) != len(self.selected_classes):
            raise ConfigError("selected_classes must not contain duplicates")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ConfigError("val_fraction must lie in [0, 1)")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ConfigError("batch sizes must be positive")
        if self.num_workers < 0:
            raise ConfigError("num_workers must not be negative")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ConfigError("mean and std must each have three channel values")
        if any(s <= 0 for s in self.std):
            raise ConfigError("std values must be positive")

    @property
    def num_classes(self) -> int:
        """Number of classes after remapping to a contiguous range."""
        return len(self.selected_classes)


@dataclass
class TrainingConfig:
    """Optimisation schedule and checkpoint selection."""

    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"
    scheduler: str = "reduce_on_plateau"
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    #: Metric used to pick the checkpoint that is kept: ``val_loss`` or ``val_acc``.
    model_selection: str = "val_acc"
    early_stopping_patience: int = 0  # 0 disables early stopping
    grad_clip_norm: float = 0.0  # 0 disables clipping

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ConfigError("epochs must be at least 1")
        if self.learning_rate <= 0:
            raise ConfigError("learning_rate must be positive")
        if self.optimizer not in {"adam", "adamw", "sgd"}:
            raise ConfigError(f"unsupported optimizer: {self.optimizer!r}")
        if self.scheduler not in {"reduce_on_plateau", "cosine", "none"}:
            raise ConfigError(f"unsupported scheduler: {self.scheduler!r}")
        if self.model_selection not in {"val_loss", "val_acc"}:
            raise ConfigError(f"unsupported model_selection: {self.model_selection!r}")


@dataclass
class ExplainConfig:
    """Hyper-parameters for the explainability methods."""

    #: Methods run by ``xai explain``/``xai compare`` when none are named.
    methods: list[str] = field(
        default_factory=lambda: [
            "gradcam",
            "gradcam_pp",
            "integrated_gradients",
            "lime",
            "shap",
            "rise",
        ]
    )
    lime_num_samples: int = 1000
    lime_num_features: int = 5
    lime_batch_size: int = 128
    #: "slic" or "quickshift". See LimeExplainer for why SLIC is the default.
    lime_segmentation: str = "slic"
    lime_slic_segments: int = 24
    rise_num_masks: int = 2000
    rise_mask_resolution: int = 8
    rise_probability: float = 0.5
    rise_batch_size: int = 128
    ig_steps: int = 64
    shap_background_size: int = 64
    shap_num_samples: int = 64
    #: Correctly classified examples per class picked for the figure grids.
    instances_per_class: int = 1
    #: Misclassified examples added for contrast.
    misclassified_instances: int = 1
    #: Number of test images used by the faithfulness benchmark.
    faithfulness_samples: int = 50
    #: Fraction of pixels removed per deletion/insertion step.
    faithfulness_step: float = 0.05

    def __post_init__(self) -> None:
        if not self.methods:
            raise ConfigError("at least one explainability method must be configured")
        if not 0.0 < self.rise_probability < 1.0:
            raise ConfigError("rise_probability must lie in (0, 1)")
        if self.ig_steps < 2:
            raise ConfigError("ig_steps must be at least 2")
        if self.lime_segmentation not in {"slic", "quickshift"}:
            raise ConfigError(
                f"lime_segmentation must be 'slic' or 'quickshift', got {self.lime_segmentation!r}"
            )
        if self.lime_slic_segments < 2:
            raise ConfigError("lime_slic_segments must be at least 2")
        if not 0.0 < self.faithfulness_step <= 0.5:
            raise ConfigError("faithfulness_step must lie in (0, 0.5]")


@dataclass
class ActivationMaxConfig:
    """Gradient-ascent settings for class model visualisation."""

    iterations: int = 500
    learning_rate: float = 0.1
    l2_decay: float = 0.01
    blur_every: int = 0  # 0 disables the Gaussian smoothing prior
    blur_sigma: float = 0.5
    samples_per_class: int = 2


@dataclass
class Config:
    """Top-level configuration."""

    seed: int = 42
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "cuda:N" | "mps"
    deterministic: bool = True
    models: list[str] = field(default_factory=lambda: ["simple_cnn", "complex_cnn"])
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    activation_max: ActivationMaxConfig = field(default_factory=ActivationMaxConfig)

    def __post_init__(self) -> None:
        if not self.models:
            raise ConfigError("at least one model must be configured")

    # ---------------------------------------------------------------- loading

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Config:
        """Build a configuration from a nested mapping, rejecting unknown keys."""
        return _build(cls, payload)

    @classmethod
    def load(cls, path: Path | str | None = None) -> Config:
        """Load configuration from a YAML file.

        Args:
            path: YAML file to read. ``None`` returns the built-in defaults.

        Returns:
            The parsed configuration.

        Raises:
            ConfigError: If the file is missing, unreadable or malformed.

        """
        if path is None:
            return cls()
        file = Path(path).expanduser()
        if not file.is_file():
            raise ConfigError(f"configuration file not found: {file}")
        try:
            payload = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:  # pragma: no cover - depends on file content
            raise ConfigError(f"could not parse {file}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ConfigError(f"{file} must contain a YAML mapping at the top level")
        return cls.from_dict(payload)

    def with_overrides(self, overrides: Sequence[str] | None) -> Config:
        """Return a copy with ``dotted.key=value`` overrides applied.

        Args:
            overrides: Strings such as ``training.epochs=5``. Values are parsed
                as YAML, so numbers, booleans and lists all work.

        Returns:
            A new configuration; the original is left untouched.

        """
        if not overrides:
            return self
        payload = self.to_dict()
        for item in overrides:
            if "=" not in item:
                raise ConfigError(
                    f"override {item!r} is not of the form 'section.key=value'"
                )
            dotted, raw = item.split("=", 1)
            keys = [k for k in dotted.strip().split(".") if k]
            if not keys:
                raise ConfigError(f"override {item!r} has an empty key")
            try:
                value = yaml.safe_load(raw)
            except yaml.YAMLError as exc:
                raise ConfigError(f"could not parse value in {item!r}: {exc}") from exc
            node: Any = payload
            for key in keys[:-1]:
                if key not in node or not isinstance(node[key], dict):
                    raise ConfigError(f"unknown configuration section: {dotted!r}")
                node = node[key]
            if keys[-1] not in node:
                raise ConfigError(f"unknown configuration key: {dotted!r}")
            node[keys[-1]] = value
        return Config.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        """Return a deep-copied plain-dict view, suitable for YAML or JSON."""
        return copy.deepcopy(asdict(self))

    def save(self, path: Path | str) -> Path:
        """Write the configuration to ``path`` as YAML and return the path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )
        return target


def _build(cls: type[T], payload: Mapping[str, Any]) -> T:
    """Recursively instantiate a nested dataclass from a mapping.

    ``from __future__ import annotations`` turns every annotation into a string,
    so field types are resolved with :func:`typing.get_type_hints` rather than
    read off ``Field.type``.

    Args:
        cls: Dataclass to instantiate.
        payload: Mapping of field names to values.

    Returns:
        An instance of ``cls``.

    Raises:
        ConfigError: If ``payload`` is not a mapping or contains unknown keys.

    """
    if not isinstance(payload, Mapping):
        raise ConfigError(
            f"expected a mapping for {cls.__name__}, got {type(payload).__name__}"
        )
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(payload) - known
    if unknown:
        raise ConfigError(
            f"unknown key(s) for {cls.__name__}: {', '.join(sorted(unknown))}"
        )
    kwargs: dict[str, Any] = {}
    for name, value in payload.items():
        target = hints.get(name)
        if is_dataclass(target) and isinstance(target, type):
            kwargs[name] = _build(target, value)
        else:
            kwargs[name] = value
    try:
        return cls(**kwargs)  # type: ignore[return-value]
    except TypeError as exc:  # pragma: no cover - guards malformed YAML
        raise ConfigError(f"could not build {cls.__name__}: {exc}") from exc
