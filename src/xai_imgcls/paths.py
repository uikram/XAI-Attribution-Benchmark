"""Filesystem layout.

Every path used by the project is derived from a single project root so that
nothing is hard-coded to one machine.  The root is resolved in this order:

1. the ``XAI_PROJECT_ROOT`` environment variable, if set;
2. the repository root inferred from this file's location (``src`` layout);
3. the current working directory, as a last resort.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_ENV_VAR = "XAI_PROJECT_ROOT"


def project_root() -> Path:
    """Return the project root directory.

    Returns:
        Absolute path to the project root.

    """
    env = os.environ.get(_ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()

    # <root>/src/xai_imgcls/paths.py -> parents[2] == <root>
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved locations for data, artifacts and figures."""

    root: Path
    data: Path
    artifacts: Path
    outputs: Path

    @classmethod
    def from_root(
        cls,
        root: Path | str | None = None,
        *,
        data: Path | str | None = None,
        artifacts: Path | str | None = None,
        outputs: Path | str | None = None,
    ) -> ProjectPaths:
        """Build a path bundle, allowing each location to be overridden.

        Args:
            root: Project root; defaults to :func:`project_root`.
            data: Dataset cache directory. Defaults to ``<root>/data``.
            artifacts: Checkpoints and metrics. Defaults to ``<root>/artifacts``.
            outputs: Figures. Defaults to ``<root>/outputs``.

        Returns:
            A frozen :class:`ProjectPaths` instance with absolute paths.

        """
        base = Path(root).expanduser().resolve() if root else project_root()
        return cls(
            root=base,
            data=Path(data).expanduser().resolve() if data else base / "data",
            artifacts=(
                Path(artifacts).expanduser().resolve() if artifacts else base / "artifacts"
            ),
            outputs=Path(outputs).expanduser().resolve() if outputs else base / "outputs",
        )

    def ensure(self) -> ProjectPaths:
        """Create the data, artifact and output directories if absent."""
        for path in (self.data, self.artifacts, self.outputs):
            path.mkdir(parents=True, exist_ok=True)
        return self
