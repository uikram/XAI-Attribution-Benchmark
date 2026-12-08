"""Single-image inference, including validation of user-supplied files.

The web interface and the ``xai predict``/``xai explain`` commands accept
arbitrary uploads, so image loading is defensive: unsupported formats, corrupt
files and wrong-sized inputs produce explicit errors instead of a confident
prediction on garbage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from .models import PixelSpaceModel
from .training import LoadedModel, load_checkpoint

LOGGER = logging.getLogger(__name__)

#: Extensions Pillow reads reliably and that make sense for this classifier.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".ppm", ".pgm"}
)

#: Refuse files larger than this, so a mis-selected archive fails fast.
MAX_FILE_BYTES = 64 * 1024 * 1024


class ImageLoadError(ValueError):
    """Raised when an input image cannot be used."""


@dataclass
class Prediction:
    """The outcome of classifying one image."""

    label_index: int
    label: str
    confidence: float
    probabilities: np.ndarray
    class_names: list[str]
    latency_ms: float

    def top_k(self, k: int = 3) -> list[tuple[str, float]]:
        """Return the ``k`` highest-probability classes as ``(name, probability)``."""
        k = max(1, min(int(k), len(self.class_names)))
        order = np.argsort(self.probabilities)[::-1][:k]
        return [(self.class_names[int(i)], float(self.probabilities[int(i)])) for i in order]


def load_image(
    source: str | Path | Image.Image | np.ndarray,
    *,
    image_size: int = 32,
    resample: int = Image.BILINEAR,
) -> torch.Tensor:
    """Load an image and return it as a ``3xHxW`` tensor in ``[0, 1]``.

    Args:
        source: File path, PIL image, or ``HxWx3``/``HxW`` array.
        image_size: Side length the image is resized to.
        resample: Pillow resampling filter used when resizing.

    Returns:
        The validated, resized image.

    Raises:
        ImageLoadError: If the path is missing, the extension is unsupported,
            the file is too large, the bytes are not a readable image, or the
            array has an unusable shape or dtype.

    """
    if isinstance(source, (str, Path)):
        image = _open_path(Path(source))
    elif isinstance(source, Image.Image):
        image = source
    elif isinstance(source, np.ndarray):
        image = _from_array(source)
    else:
        raise ImageLoadError(
            f"cannot load an image from {type(source).__name__}; "
            "pass a path, a PIL image or a NumPy array"
        )

    image = image.convert("RGB")
    if image.size != (image_size, image_size):
        LOGGER.debug("resizing input from %s to %dx%d", image.size, image_size, image_size)
        image = image.resize((image_size, image_size), resample)

    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
    if not torch.isfinite(tensor).all():
        raise ImageLoadError("image contains non-finite pixel values")
    return tensor.clamp(0.0, 1.0)


def _open_path(path: Path) -> Image.Image:
    """Open an image file after checking extension, size and readability."""
    if not path.exists():
        raise ImageLoadError(f"image not found: {path}")
    if not path.is_file():
        raise ImageLoadError(f"not a file: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(
            f"unsupported image format {suffix or '(no extension)'!r}; "
            f"supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    size = path.stat().st_size
    if size == 0:
        raise ImageLoadError(f"{path} is empty")
    if size > MAX_FILE_BYTES:
        raise ImageLoadError(
            f"{path} is {size / 1e6:.1f} MB, above the {MAX_FILE_BYTES / 1e6:.0f} MB limit"
        )
    try:
        image = Image.open(path)
        image.load()
    except UnidentifiedImageError as exc:
        raise ImageLoadError(f"{path} is not a readable image file") from exc
    except OSError as exc:
        raise ImageLoadError(f"could not read {path}: {exc}") from exc
    return image


def _from_array(array: np.ndarray) -> Image.Image:
    """Convert a NumPy array to a PIL image, validating shape and range."""
    data = np.asarray(array)
    if data.ndim == 2:
        data = np.stack([data] * 3, axis=-1)
    if data.ndim == 3 and data.shape[0] in {1, 3} and data.shape[-1] not in {1, 3}:
        data = data.transpose(1, 2, 0)  # accept channel-first input too
    if data.ndim != 3 or data.shape[-1] not in {1, 3, 4}:
        raise ImageLoadError(
            f"expected an (H, W), (H, W, 3) or (H, W, 4) array, got shape {data.shape}"
        )
    if data.shape[-1] == 1:
        data = np.repeat(data, 3, axis=-1)
    if np.issubdtype(data.dtype, np.floating):
        if float(np.nanmax(data)) <= 1.0 + 1e-6:
            data = data * 255.0
        data = np.nan_to_num(data, nan=0.0)
        data = np.clip(data, 0, 255).astype(np.uint8)
    elif data.dtype != np.uint8:
        data = np.clip(data, 0, 255).astype(np.uint8)
    return Image.fromarray(data[..., :3])


class Classifier:
    """A loaded checkpoint ready for prediction and explanation.

    The classifier keeps both views of the model: the raw network for plain
    inference and a :class:`~xai_imgcls.models.PixelSpaceModel` for explainers,
    so callers never have to repeat the normalisation statistics.
    """

    def __init__(self, loaded: LoadedModel, device: torch.device | str = "cpu") -> None:
        """Wrap an already-loaded checkpoint.

        Args:
            loaded: Result of :func:`~xai_imgcls.training.load_checkpoint`.
            device: Device to run on.

        """
        self.device = torch.device(device)
        self.name = loaded.name
        self.class_names = list(loaded.class_names)
        self.mean = loaded.mean
        self.std = loaded.std
        self.metadata = dict(loaded.metadata)
        self.network = loaded.model.to(self.device).eval()
        self.pixel_model = PixelSpaceModel(self.network, self.mean, self.std).to(self.device).eval()
        self.image_size = int(self.metadata.get("image_size", 32)) if self.metadata else 32

    @classmethod
    def from_checkpoint(
        cls, path: Path | str, device: torch.device | str = "cpu"
    ) -> Classifier:
        """Load a checkpoint from disk and wrap it.

        Raises:
            CheckpointError: If the checkpoint is missing or unreadable.

        """
        return cls(load_checkpoint(path, device=device), device=device)

    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> Prediction:
        """Classify one ``[0, 1]`` image.

        Args:
            image: ``3xHxW`` or ``1x3xHxW`` tensor in ``[0, 1]``.

        Returns:
            The prediction, including measured latency.

        Raises:
            ImageLoadError: If the tensor shape or value range is wrong.

        """
        import time

        tensor = image if image.dim() == 4 else image.unsqueeze(0)
        if tensor.dim() != 4 or tensor.shape[1] != 3:
            raise ImageLoadError(
                f"expected a 3-channel image, got shape {tuple(image.shape)}"
            )
        low, high = float(tensor.min()), float(tensor.max())
        if low < -1e-3 or high > 1.0 + 1e-3:
            raise ImageLoadError(
                f"image values must lie in [0, 1]; got [{low:.3f}, {high:.3f}]"
            )
        tensor = tensor.to(self.device, dtype=torch.float32).clamp(0.0, 1.0)

        started = time.perf_counter()
        logits = self.pixel_model(tensor)
        latency = 1000.0 * (time.perf_counter() - started)
        probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        index = int(probabilities.argmax())
        return Prediction(
            label_index=index,
            label=self.class_names[index],
            confidence=float(probabilities[index]),
            probabilities=probabilities,
            class_names=list(self.class_names),
            latency_ms=latency,
        )

    def predict_file(self, path: Path | str) -> tuple[Prediction, torch.Tensor]:
        """Load an image file and classify it.

        Returns:
            ``(prediction, image)`` where ``image`` is the loaded ``[0, 1]`` tensor.

        """
        image = load_image(path, image_size=self.image_size)
        return self.predict(image), image
