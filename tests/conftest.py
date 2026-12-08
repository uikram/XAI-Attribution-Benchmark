"""Shared fixtures.

Most tests run against small synthetic data so the suite stays fast and does
not need the CIFAR-10 download.  Tests that genuinely need the real dataset are
marked ``needs_dataset`` and skip cleanly when the cache is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset

from xai_imgcls.config import Config
from xai_imgcls.models import PixelSpaceModel, build_model
from xai_imgcls.paths import ProjectPaths

CLASS_NAMES = ["Airplane", "Automobile", "Bird", "Cat", "Deer"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class SyntheticDataset(Dataset):
    """A tiny learnable dataset: class k is encoded by a bright patch position.

    Using a signal the models can actually fit means training tests assert real
    learning rather than just "the loop ran".
    """

    def __init__(self, samples_per_class: int = 8, num_classes: int = 5, size: int = 32, seed: int = 0):
        self.size = size
        self.num_classes = num_classes
        rng = np.random.default_rng(seed)
        images: list[np.ndarray] = []
        labels: list[int] = []
        for label in range(num_classes):
            for _ in range(samples_per_class):
                # A smoothed background rather than pure noise, so superpixel
                # segmentation behaves as it does on photographs; LIME on white
                # noise degenerates to a single segment and would not exercise
                # the code path that matters.
                canvas = gaussian_filter(
                    rng.uniform(0.0, 1.0, size=(3, size, size)).astype(np.float32),
                    sigma=(0.0, 2.5, 2.5),
                )
                canvas = (canvas - canvas.min()) / max(canvas.max() - canvas.min(), 1e-6)
                canvas *= 0.55
                step = size // num_classes
                start = label * step
                canvas[label % 3, start : start + step, start : start + step] += 0.45
                images.append(np.clip(canvas, 0.0, 1.0))
                labels.append(label)
        self._images = np.stack(images)
        self._labels = np.asarray(labels, dtype=np.int64)
        order = rng.permutation(len(self._labels))
        self._images = self._images[order]
        self._labels = self._labels[order]

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Return the normalised model input and its label."""
        display = torch.from_numpy(self._images[index])
        mean = torch.tensor(MEAN).view(3, 1, 1)
        std = torch.tensor(STD).view(3, 1, 1)
        return (display - mean) / std, int(self._labels[index])

    def display_image(self, index: int) -> torch.Tensor:
        """Return the un-normalised image in ``[0, 1]``."""
        return torch.from_numpy(self._images[index])

    @property
    def labels(self) -> np.ndarray:
        """Labels in dataset order."""
        return self._labels


@pytest.fixture
def class_names() -> list[str]:
    return list(CLASS_NAMES)


@pytest.fixture
def config() -> Config:
    """A cheap configuration suitable for tests."""
    return Config().with_overrides(
        [
            "device=cpu",
            "training.epochs=2",
            "data.batch_size=16",
            "data.eval_batch_size=16",
            "data.num_workers=0",
            "explain.lime_num_samples=60",
            "explain.rise_num_masks=60",
            "explain.ig_steps=8",
            "explain.shap_background_size=8",
            "explain.shap_num_samples=8",
            "explain.faithfulness_samples=2",
            "explain.faithfulness_step=0.25",
            "activation_max.iterations=5",
        ]
    )


@pytest.fixture
def dataset() -> SyntheticDataset:
    return SyntheticDataset(samples_per_class=8, seed=1)


@pytest.fixture
def loader(dataset: SyntheticDataset) -> DataLoader:
    return DataLoader(dataset, batch_size=16, shuffle=False)


@pytest.fixture
def simple_network() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_model("simple_cnn", len(CLASS_NAMES)).eval()


@pytest.fixture
def pixel_model(simple_network: torch.nn.Module) -> PixelSpaceModel:
    return PixelSpaceModel(simple_network, MEAN, STD).eval()


@pytest.fixture
def background(dataset: SyntheticDataset) -> torch.Tensor:
    """A reference sample for SHAP, drawn from the same distribution as the data."""
    return torch.stack([dataset.display_image(i) for i in range(8)])


@pytest.fixture
def image(dataset: SyntheticDataset) -> torch.Tensor:
    """One photo-like test image.

    White noise is avoided here: superpixel segmentation collapses it to a
    single region, so LIME would never be exercised properly.
    """
    return dataset.display_image(0)


@pytest.fixture
def paths(tmp_path: Path) -> ProjectPaths:
    return ProjectPaths.from_root(tmp_path).ensure()


@pytest.fixture
def dataset_root() -> Path | None:
    """Return the CIFAR-10 cache directory if it exists, else ``None``."""
    candidate = ProjectPaths.from_root().data
    return candidate if (candidate / "cifar-10-batches-py").is_dir() else None


class Oracle(torch.nn.Module):
    """A model that is always right about :class:`SyntheticDataset`.

    Several test modules need a classifier with known-perfect behaviour so the
    metric and reporting code can be checked against values that are not in
    doubt. It lives here rather than in one test module because pytest only
    guarantees that ``conftest`` is importable from every other test file.
    """

    def __init__(self, num_classes: int = 5, size: int = 32) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score each class by the brightness of its own patch location."""
        scores = torch.full((x.shape[0], self.num_classes), -5.0)
        step = self.size // self.num_classes
        for label in range(self.num_classes):
            start = label * step
            patch = x[:, label % 3, start : start + step, start : start + step]
            scores[:, label] = patch.mean(dim=(1, 2))
        return scores * 10


@pytest.fixture
def oracle() -> Oracle:
    """A perfect classifier for the synthetic dataset."""
    return Oracle()


@pytest.fixture
def results(dataset: SyntheticDataset, class_names: list[str], oracle: Oracle):
    """Evaluation results from the perfect classifier, for plot and report tests."""
    from torch.utils.data import DataLoader

    from xai_imgcls.evaluation.metrics import evaluate

    loader = DataLoader(dataset, batch_size=8)
    return [
        evaluate(
            oracle,
            loader,
            torch.device("cpu"),
            model_name="Oracle",
            class_names=class_names,
        )
    ]
