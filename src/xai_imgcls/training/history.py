"""Per-epoch training history with JSON persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EpochRecord:
    """Metrics for a single epoch."""

    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    learning_rate: float
    seconds: float


@dataclass
class TrainingHistory:
    """Ordered epoch records plus run metadata."""

    model: str
    records: list[EpochRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def append(self, record: EpochRecord) -> None:
        """Add one epoch's metrics."""
        self.records.append(record)

    def series(self, key: str) -> list[float]:
        """Return one metric across every epoch.

        Args:
            key: Field name of :class:`EpochRecord`, e.g. ``"val_acc"``.

        Returns:
            The values in epoch order.

        Raises:
            KeyError: If ``key`` is not a recorded metric.

        """
        if not self.records:
            return []
        if not hasattr(self.records[0], key):
            raise KeyError(f"unknown history field: {key!r}")
        return [float(getattr(r, key)) for r in self.records]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view."""
        return {
            "model": self.model,
            "metadata": self.metadata,
            "records": [asdict(r) for r in self.records],
        }

    def save(self, path: Path | str) -> Path:
        """Write the history to ``path`` as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> TrainingHistory:
        """Read a history previously written by :meth:`save`.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the file is not a valid history document.

        """
        file = Path(path)
        if not file.is_file():
            raise FileNotFoundError(f"training history not found: {file}")
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
            return cls(
                model=payload["model"],
                records=[EpochRecord(**r) for r in payload["records"]],
                metadata=payload.get("metadata", {}),
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{file} is not a valid training history: {exc}") from exc
