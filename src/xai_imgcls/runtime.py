"""Seeding and device selection.

Reproducibility is a requirement of this project rather than a nicety: every
entry point seeds Python, NumPy and PyTorch from the configuration before
touching a model, and records the resolved device in its output metadata.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed every random number generator the project relies on.

    Args:
        seed: Seed shared by ``random``, NumPy and PyTorch.
        deterministic: When true, ask cuDNN for deterministic kernels and set
            ``CUBLAS_WORKSPACE_CONFIG`` so that CUDA matrix multiplications are
            reproducible. This costs some speed.

    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (RuntimeError, AttributeError):  # pragma: no cover - old torch
            LOGGER.warning("deterministic algorithms unavailable in this torch build")
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - DataLoader passes it positionally
    """Seed a DataLoader worker so augmentation order is reproducible.

    Args:
        worker_id: Worker index supplied by the DataLoader; unused, because the
            per-worker seed is already derived from ``torch.initial_seed()``.

    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a configuration device string to a concrete ``torch.device``.

    Args:
        requested: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:N"`` or ``"mps"``.

    Returns:
        The device to run on. ``"auto"`` prefers CUDA, then Apple MPS, then CPU.

    Raises:
        ValueError: If a specific accelerator was requested but is unavailable.

    """
    choice = (requested or "auto").strip().lower()
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if choice == "cpu":
        return torch.device("cpu")
    if choice.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(
                f"device {requested!r} was requested but no CUDA device is visible; "
                "use device: cpu or device: auto"
            )
        return torch.device(choice)
    if choice == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise ValueError(f"device {requested!r} was requested but MPS is unavailable")
        return torch.device("mps")
    raise ValueError(f"unrecognised device string: {requested!r}")


def describe_device(device: torch.device) -> str:
    """Return a human-readable description of ``device`` for logs and reports."""
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return f"cuda:{index} ({torch.cuda.get_device_name(index)})"
    if device.type == "mps":
        return "mps (Apple Metal)"
    return f"cpu ({os.cpu_count()} cores, {torch.get_num_threads()} torch threads)"


def safe_num_workers(requested: int) -> int:
    """Clamp ``num_workers`` to something the host can actually support.

    Windows and macOS spawn (rather than fork) worker processes, which makes a
    high worker count counter-productive for a dataset this small; CPU count is
    also respected so the project behaves the same on a laptop and a server.
    """
    if requested <= 0:
        return 0
    cpu = os.cpu_count() or 1
    if os.name == "nt":
        return min(requested, 2, max(cpu - 1, 0))
    return min(requested, max(cpu - 1, 1))
