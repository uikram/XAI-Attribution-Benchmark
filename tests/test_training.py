"""Training loop, checkpoint round-trip and model selection."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from xai_imgcls.training import (
    CHECKPOINT_FORMAT,
    CheckpointError,
    TrainingHistory,
    evaluate_loss_acc,
    load_checkpoint,
    train_model,
)
from xai_imgcls.training.history import EpochRecord


@pytest.fixture
def loaders(dataset):
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    return loader, loader


def test_training_records_every_epoch(config, loaders):
    _, history = train_model(
        "simple_cnn", config, *loaders, torch.device("cpu"), class_names=["a", "b", "c", "d", "e"],
        progress=False,
    )
    assert len(history.records) == config.training.epochs
    assert history.metadata["parameters"] == 136_549
    assert 1 <= history.metadata["best_epoch"] <= config.training.epochs


def test_training_reduces_the_loss(loaders, config):
    cfg = config.with_overrides(["training.epochs=12"])
    _, history = train_model(
        "simple_cnn", cfg, *loaders, torch.device("cpu"), class_names=list("abcde"), progress=False
    )
    losses = history.series("train_loss")
    assert losses[-1] < losses[0]


def test_checkpoint_round_trip(config, loaders, tmp_path):
    path = tmp_path / "model.pt"
    model, _ = train_model(
        "simple_cnn", config, *loaders, torch.device("cpu"),
        checkpoint_path=path, class_names=list("abcde"), progress=False,
    )
    assert path.is_file()
    loaded = load_checkpoint(path)
    assert loaded.name == "simple_cnn"
    assert loaded.class_names == list("abcde")
    assert loaded.mean == tuple(config.data.mean)
    image = torch.randn(1, 3, 32, 32)
    model.eval()
    assert torch.allclose(model(image), loaded.model(image), atol=1e-6)


def test_missing_checkpoint_suggests_training(tmp_path):
    with pytest.raises(CheckpointError, match="xai train"):
        load_checkpoint(tmp_path / "absent.pt")


def test_corrupt_checkpoint_is_reported(tmp_path):
    path = tmp_path / "broken.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError):
        load_checkpoint(path)


def test_checkpoint_format_mismatch_is_detected(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"format": CHECKPOINT_FORMAT - 1, "state_dict": {}}, path)
    with pytest.raises(CheckpointError, match="format"):
        load_checkpoint(path)


def test_early_stopping_shortens_the_run(config, loaders):
    cfg = config.with_overrides(["training.epochs=30", "training.early_stopping_patience=1"])
    _, history = train_model(
        "simple_cnn", cfg, *loaders, torch.device("cpu"), class_names=list("abcde"), progress=False
    )
    assert len(history.records) < 30


def test_empty_loader_is_rejected(config, loaders):
    from torch.utils.data import TensorDataset

    empty = DataLoader(TensorDataset(torch.empty(0, 3, 32, 32), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="non-empty"):
        train_model("simple_cnn", config, empty, loaders[1], torch.device("cpu"), progress=False)


def test_evaluate_loss_acc_on_a_perfect_model(dataset):
    loader = DataLoader(dataset, batch_size=8)

    class Oracle(torch.nn.Module):
        """Returns the correct class for the synthetic dataset's patch layout."""

        def forward(self, x):
            scores = torch.zeros(x.shape[0], 5)
            for label in range(5):
                step = 32 // 5
                start = label * step
                patch = x[:, label % 3, start : start + step, start : start + step]
                scores[:, label] = patch.mean(dim=(1, 2))
            return scores

    _, accuracy = evaluate_loss_acc(Oracle(), loader, torch.device("cpu"), torch.nn.CrossEntropyLoss())
    assert accuracy == pytest.approx(100.0)


def test_history_save_and_load(tmp_path):
    history = TrainingHistory(model="simple_cnn")
    history.append(EpochRecord(1, 1.0, 50.0, 0.9, 55.0, 1e-3, 0.5))
    path = history.save(tmp_path / "h.json")
    restored = TrainingHistory.load(path)
    assert restored.series("val_acc") == [55.0]
    assert restored.model == "simple_cnn"


def test_history_rejects_unknown_fields(tmp_path):
    history = TrainingHistory(model="m")
    history.append(EpochRecord(1, 1.0, 1.0, 1.0, 1.0, 1e-3, 0.1))
    with pytest.raises(KeyError):
        history.series("nope")


def test_history_load_rejects_garbage(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="not a valid training history"):
        TrainingHistory.load(path)
