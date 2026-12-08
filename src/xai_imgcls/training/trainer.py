"""Training loop, checkpointing and model loading.

The validation split drives the learning-rate schedule, early stopping and
checkpoint selection.  The test split is untouched here, which is what makes
the numbers reported by :mod:`xai_imgcls.evaluation` a held-out estimate.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import Config
from ..models import build_model, count_parameters
from ..runtime import describe_device
from .history import EpochRecord, TrainingHistory

LOGGER = logging.getLogger(__name__)

#: Version tag written into checkpoints so loaders can detect format drift.
CHECKPOINT_FORMAT = 2


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be read or does not match the config."""


@dataclass
class LoadedModel:
    """A model restored from disk together with the metadata it was saved with."""

    model: nn.Module
    name: str
    class_names: list[str]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    metadata: dict[str, Any]


def _build_optimizer(cfg: Config, model: nn.Module) -> torch.optim.Optimizer:
    """Create the optimiser named in the configuration."""
    params = model.parameters()
    tc = cfg.training
    if tc.optimizer == "adam":
        return torch.optim.Adam(params, lr=tc.learning_rate, weight_decay=tc.weight_decay)
    if tc.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=tc.learning_rate, weight_decay=tc.weight_decay)
    return torch.optim.SGD(
        params, lr=tc.learning_rate, momentum=0.9, weight_decay=tc.weight_decay
    )


def _build_scheduler(cfg: Config, optimizer: torch.optim.Optimizer):
    """Create the LR scheduler named in the configuration, or ``None``."""
    tc = cfg.training
    if tc.scheduler == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=tc.scheduler_patience, factor=tc.scheduler_factor
        )
    if tc.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc.epochs)
    return None


@torch.no_grad()
def evaluate_loss_acc(
    model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module
) -> tuple[float, float]:
    """Return ``(mean loss, accuracy %)`` for ``model`` over ``loader``."""
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        total_loss += criterion(outputs, labels).item() * inputs.size(0)
        correct += int(outputs.argmax(1).eq(labels).sum().item())
        seen += labels.size(0)
    if seen == 0:
        raise ValueError("cannot evaluate on an empty loader")
    return total_loss / seen, 100.0 * correct / seen


def train_model(
    model_name: str,
    cfg: Config,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    *,
    checkpoint_path: Path | str | None = None,
    class_names: list[str] | None = None,
    progress: bool = True,
) -> tuple[nn.Module, TrainingHistory]:
    """Train one model and keep the best checkpoint by validation metric.

    Args:
        model_name: Registry key of the architecture to train.
        cfg: Full project configuration.
        train_loader: Loader over the training split.
        val_loader: Loader over the validation split.
        device: Device to train on.
        checkpoint_path: Where to write the best checkpoint. ``None`` skips saving.
        class_names: Class names stored in the checkpoint for later inference.
        progress: Print a line per epoch.

    Returns:
        ``(model, history)`` where ``model`` holds the best-validation weights.

    Raises:
        ValueError: If a loader is empty.

    """
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("training requires non-empty train and validation loaders")

    names = class_names or list(cfg.data.class_names)
    model = build_model(model_name, len(names), cfg.data.image_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(cfg, model)
    scheduler = _build_scheduler(cfg, optimizer)

    history = TrainingHistory(
        model=model_name,
        metadata={
            "display_name": model_name,
            "parameters": count_parameters(model),
            "device": describe_device(device),
            "seed": cfg.seed,
            "epochs_requested": cfg.training.epochs,
            "config": cfg.to_dict(),
            "class_names": names,
        },
    )

    selection = cfg.training.model_selection
    best_score = float("inf") if selection == "val_loss" else float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, cfg.training.epochs + 1):
        started = time.perf_counter()
        model.train()
        running = 0.0
        correct = 0
        seen = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            if cfg.training.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
            optimizer.step()
            running += loss.item() * inputs.size(0)
            correct += int(outputs.argmax(1).eq(labels).sum().item())
            seen += labels.size(0)

        train_loss = running / seen
        train_acc = 100.0 * correct / seen
        val_loss, val_acc = evaluate_loss_acc(model, val_loader, device, criterion)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        record = EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            learning_rate=optimizer.param_groups[0]["lr"],
            seconds=time.perf_counter() - started,
        )
        history.append(record)

        score = val_loss if selection == "val_loss" else val_acc
        improved = score < best_score if selection == "val_loss" else score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if progress:
            flag = " *" if improved else ""
            print(
                f"[{model_name}] epoch {epoch:3d}/{cfg.training.epochs} "
                f"train loss {train_loss:.4f} acc {train_acc:5.2f}% | "
                f"val loss {val_loss:.4f} acc {val_acc:5.2f}% | "
                f"lr {record.learning_rate:.2e} | {record.seconds:5.1f}s{flag}",
                flush=True,
            )

        patience = cfg.training.early_stopping_patience
        if patience and stale >= patience:
            LOGGER.info("early stopping %s after %d epochs without improvement", model_name, stale)
            if progress:
                print(f"[{model_name}] early stop at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history.metadata.update(
        {
            "best_epoch": best_epoch,
            "best_metric": selection,
            "best_score": best_score,
            "epochs_completed": len(history.records),
        }
    )

    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            model=model,
            model_name=model_name,
            cfg=cfg,
            class_names=names,
            extra=history.metadata,
        )
    return model, history


def save_checkpoint(
    path: Path | str,
    *,
    model: nn.Module,
    model_name: str,
    cfg: Config,
    class_names: list[str],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a self-describing checkpoint.

    The checkpoint stores the normalisation statistics and class names alongside
    the weights, so inference and explanation never have to guess them.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "model_name": model_name,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "class_names": list(class_names),
            "image_size": cfg.data.image_size,
            "mean": list(cfg.data.mean),
            "std": list(cfg.data.std),
            "metadata": extra or {},
        },
        target,
    )
    LOGGER.info("wrote checkpoint %s", target)
    return target


def load_checkpoint(
    path: Path | str, device: torch.device | str = "cpu", *, eval_mode: bool = True
) -> LoadedModel:
    """Restore a model saved by :func:`save_checkpoint`.

    Args:
        path: Checkpoint file.
        device: Device to place the model on.
        eval_mode: Put the model in evaluation mode (disables dropout/BN updates).

    Returns:
        A :class:`LoadedModel`.

    Raises:
        CheckpointError: If the file is missing, of an unknown format, or the
            weights do not match the architecture it names.

    """
    file = Path(path)
    if not file.is_file():
        raise CheckpointError(
            f"checkpoint not found: {file}. Train a model first with 'xai train'."
        )
    try:
        payload = torch.load(file, map_location="cpu", weights_only=False)
    except Exception as exc:  # torch raises a variety of types here
        raise CheckpointError(f"could not read checkpoint {file}: {exc}") from exc
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise CheckpointError(f"{file} does not look like a checkpoint from this project")
    if int(payload.get("format", 0)) != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"{file} was written in checkpoint format {payload.get('format')}, "
            f"but this version expects {CHECKPOINT_FORMAT}; retrain to refresh it"
        )

    class_names = list(payload["class_names"])
    model = build_model(
        payload["model_name"], len(class_names), int(payload.get("image_size", 32))
    )
    try:
        model.load_state_dict(payload["state_dict"])
    except RuntimeError as exc:
        raise CheckpointError(
            f"weights in {file} do not match architecture {payload['model_name']!r}: {exc}"
        ) from exc
    model.to(device)
    if eval_mode:
        model.eval()
    return LoadedModel(
        model=model,
        name=payload["model_name"],
        class_names=class_names,
        mean=tuple(payload["mean"]),  # type: ignore[arg-type]
        std=tuple(payload["std"]),  # type: ignore[arg-type]
        metadata=payload.get("metadata", {}),
    )
