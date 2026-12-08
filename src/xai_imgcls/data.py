"""CIFAR-10 subset preparation.

The project uses a five-class subset of CIFAR-10.  The official *training*
split is divided into a training and a validation part; the official *test*
split is never used for scheduling, early stopping or checkpoint selection, so
reported test metrics are measured on genuinely held-out data.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import Config, DataConfig
from .runtime import safe_num_workers, seed_worker

LOGGER = logging.getLogger(__name__)

#: Dataset download/cache errors are surfaced rather than swallowed.
class DataError(RuntimeError):
    """Raised when the dataset cannot be prepared."""


class RemappedSubset(Dataset):
    """A subset of a labelled dataset whose labels are remapped to ``0..K-1``.

    Two views of the same underlying image are exposed: the model view (with
    normalisation, and augmentation during training) and the display view in
    ``[0, 1]`` used for plotting and for perturbation-based explainers.
    """

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
        label_remap: dict[int, int],
        *,
        display_transform: Callable | None = None,
    ) -> None:
        """Initialise the subset.

        Args:
            dataset: Base dataset returning ``(PIL.Image, int)`` pairs.
            indices: Indices into ``dataset`` to keep.
            label_remap: Mapping from original to contiguous label.
            display_transform: Transform producing the ``[0, 1]`` display view.

        """
        self.dataset = dataset
        self.indices = list(indices)
        self.label_remap = dict(label_remap)
        self.display_transform = display_transform or transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self._raw(index)
        return self.dataset.transform(image), self.label_remap[label]  # type: ignore[misc]

    def _raw(self, index: int):
        """Return the untransformed ``(image, original_label)`` pair."""
        if not 0 <= index < len(self.indices):
            raise IndexError(f"index {index} out of range for subset of size {len(self)}")
        base = self.dataset
        image, label = base.data[self.indices[index]], base.targets[self.indices[index]]  # type: ignore[attr-defined]
        from PIL import Image

        return Image.fromarray(image), int(label)

    def display_image(self, index: int) -> torch.Tensor:
        """Return the un-normalised ``CxHxW`` image in ``[0, 1]`` for plotting."""
        image, _ = self._raw(index)
        return self.display_transform(image)

    @property
    def labels(self) -> np.ndarray:
        """Remapped labels for every element, in subset order."""
        targets = self.dataset.targets  # type: ignore[attr-defined]
        return np.array([self.label_remap[int(targets[i])] for i in self.indices], dtype=np.int64)


@dataclass
class DataBundle:
    """Datasets, loaders and metadata for one experiment."""

    train: RemappedSubset
    val: RemappedSubset
    test: RemappedSubset
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: list[str]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @property
    def num_classes(self) -> int:
        """Number of classes in the subset."""
        return len(self.class_names)

    def sizes(self) -> dict[str, int]:
        """Return the number of images in each split."""
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def build_transforms(cfg: DataConfig) -> tuple[transforms.Compose, transforms.Compose, transforms.Compose]:
    """Return the ``(train, eval, display)`` transforms for a data config."""
    normalize = transforms.Normalize(tuple(cfg.mean), tuple(cfg.std))
    train_steps: list = []
    if cfg.augment:
        train_steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(cfg.image_size, padding=4),
        ]
    train_steps += [transforms.ToTensor(), normalize]
    eval_steps = [transforms.ToTensor(), normalize]
    return (
        transforms.Compose(train_steps),
        transforms.Compose(eval_steps),
        transforms.Compose([transforms.ToTensor()]),
    )


def _cifar10(root: Path, *, train: bool, download: bool, transform) -> torchvision.datasets.CIFAR10:
    """Load CIFAR-10, turning download failures into a clear error."""
    try:
        return torchvision.datasets.CIFAR10(
            root=str(root), train=train, download=download, transform=transform
        )
    except RuntimeError as exc:
        raise DataError(
            f"CIFAR-10 ({'train' if train else 'test'} split) is not available under {root}. "
            "Run 'xai prepare-data' once on a machine with network access, or copy the "
            "'cifar-10-batches-py' directory into that location."
        ) from exc


def _stratified_split(
    labels: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into train/validation parts with per-class proportions kept.

    Args:
        labels: Label per index.
        val_fraction: Share of each class routed to validation.
        seed: Seed for the shuffling permutation.

    Returns:
        ``(train_positions, val_positions)`` as positions into ``labels``.

    """
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        rng.shuffle(positions)
        n_val = int(round(len(positions) * val_fraction))
        if val_fraction > 0:
            n_val = max(1, min(n_val, len(positions) - 1))
        val_parts.append(positions[:n_val])
        train_parts.append(positions[n_val:])
    train_idx = np.sort(np.concatenate(train_parts)) if train_parts else np.array([], dtype=int)
    val_idx = np.sort(np.concatenate(val_parts)) if val_parts else np.array([], dtype=int)
    return train_idx, val_idx


def build_data(
    cfg: Config,
    data_root: Path | str,
    *,
    download: bool | None = None,
    shuffle_train: bool = True,
) -> DataBundle:
    """Prepare the five-class CIFAR-10 subset and its data loaders.

    Args:
        cfg: Full project configuration.
        data_root: Directory holding (or to hold) the CIFAR-10 cache.
        download: Override ``cfg.data.download``.
        shuffle_train: Disable to iterate the training split in a fixed order.

    Returns:
        A :class:`DataBundle` with all three splits.

    Raises:
        DataError: If the dataset is missing and cannot be downloaded, or if a
            requested class is not present in CIFAR-10.

    """
    data_cfg = cfg.data
    if data_cfg.dataset != "cifar10":
        raise DataError(
            f"dataset {data_cfg.dataset!r} is not supported; this project ships CIFAR-10 only"
        )
    unknown = [c for c in data_cfg.selected_classes if not 0 <= c <= 9]
    if unknown:
        raise DataError(f"CIFAR-10 has labels 0-9; got {unknown}")

    root = Path(data_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    do_download = data_cfg.download if download is None else download

    train_tf, eval_tf, display_tf = build_transforms(data_cfg)
    base_train = _cifar10(root, train=True, download=do_download, transform=train_tf)
    base_train_eval = _cifar10(root, train=False, download=False, transform=eval_tf)
    # A second handle on the training split that applies the *eval* transform,
    # used for the validation part so that validation sees no augmentation.
    base_train_clean = _cifar10(root, train=True, download=False, transform=eval_tf)
    base_test = _cifar10(root, train=False, download=do_download, transform=eval_tf)
    del base_train_eval

    label_remap = {orig: new for new, orig in enumerate(data_cfg.selected_classes)}
    keep = set(data_cfg.selected_classes)

    train_targets = np.asarray(base_train.targets)
    test_targets = np.asarray(base_test.targets)
    train_pool = np.flatnonzero(np.isin(train_targets, list(keep)))
    test_pool = np.flatnonzero(np.isin(test_targets, list(keep)))
    if train_pool.size == 0 or test_pool.size == 0:
        raise DataError("no images remain after class filtering; check selected_classes")

    pool_labels = np.array([label_remap[int(t)] for t in train_targets[train_pool]])
    tr_pos, va_pos = _stratified_split(pool_labels, data_cfg.val_fraction, cfg.seed)

    train_subset = RemappedSubset(
        base_train, train_pool[tr_pos], label_remap, display_transform=display_tf
    )
    val_subset = RemappedSubset(
        base_train_clean, train_pool[va_pos], label_remap, display_transform=display_tf
    )
    test_subset = RemappedSubset(
        base_test, test_pool, label_remap, display_transform=display_tf
    )

    workers = safe_num_workers(data_cfg.num_workers)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    common = {
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_subset,
        batch_size=data_cfg.batch_size,
        shuffle=shuffle_train,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(
        val_subset, batch_size=data_cfg.eval_batch_size, shuffle=False, **common
    )
    test_loader = DataLoader(
        test_subset, batch_size=data_cfg.eval_batch_size, shuffle=False, **common
    )

    LOGGER.info(
        "prepared %s: train=%d val=%d test=%d classes=%s",
        data_cfg.dataset,
        len(train_subset),
        len(val_subset),
        len(test_subset),
        data_cfg.class_names,
    )
    return DataBundle(
        train=train_subset,
        val=val_subset,
        test=test_subset,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=list(data_cfg.class_names),
        mean=tuple(data_cfg.mean),  # type: ignore[arg-type]
        std=tuple(data_cfg.std),  # type: ignore[arg-type]
    )
