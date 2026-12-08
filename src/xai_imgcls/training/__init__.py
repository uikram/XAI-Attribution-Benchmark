"""Training loop, history tracking and checkpoint I/O."""

from __future__ import annotations

from .history import EpochRecord, TrainingHistory
from .trainer import (
    CHECKPOINT_FORMAT,
    CheckpointError,
    LoadedModel,
    evaluate_loss_acc,
    load_checkpoint,
    save_checkpoint,
    train_model,
)

__all__ = [
    "CHECKPOINT_FORMAT",
    "CheckpointError",
    "EpochRecord",
    "LoadedModel",
    "TrainingHistory",
    "evaluate_loss_acc",
    "load_checkpoint",
    "save_checkpoint",
    "train_model",
]
