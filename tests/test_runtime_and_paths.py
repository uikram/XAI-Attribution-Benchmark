"""Reproducibility helpers, device resolution and path layout."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from xai_imgcls.paths import ProjectPaths, project_root
from xai_imgcls.runtime import describe_device, resolve_device, safe_num_workers, set_seed


def test_seeding_makes_draws_repeatable():
    set_seed(1234)
    first = (torch.rand(5), np.random.rand(5))
    set_seed(1234)
    second = (torch.rand(5), np.random.rand(5))
    assert torch.equal(first[0], second[0])
    assert np.allclose(first[1], second[1])


def test_different_seeds_differ():
    set_seed(1)
    first = torch.rand(5)
    set_seed(2)
    assert not torch.equal(first, torch.rand(5))


def test_cpu_is_always_resolvable():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}


def test_unavailable_accelerator_raises_rather_than_falling_back():
    """Silently running on CPU after a CUDA request would hide a deploy problem."""
    if torch.cuda.is_available():
        pytest.skip("CUDA is present on this host")
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda")


def test_unknown_device_string_raises():
    with pytest.raises(ValueError, match="unrecognised"):
        resolve_device("tpu")


def test_describe_device_mentions_the_type():
    assert "cpu" in describe_device(torch.device("cpu"))


def test_worker_count_is_clamped():
    assert safe_num_workers(0) == 0
    assert safe_num_workers(64) <= max(1, (os.cpu_count() or 1))


def test_paths_default_under_root(tmp_path):
    paths = ProjectPaths.from_root(tmp_path)
    assert paths.data == tmp_path / "data"
    assert paths.artifacts == tmp_path / "artifacts"
    assert paths.outputs == tmp_path / "outputs"


def test_paths_can_be_overridden_individually(tmp_path):
    paths = ProjectPaths.from_root(tmp_path, outputs=tmp_path / "figs")
    assert paths.outputs == tmp_path / "figs"
    assert paths.data == tmp_path / "data"


def test_ensure_creates_directories(tmp_path):
    paths = ProjectPaths.from_root(tmp_path).ensure()
    assert paths.data.is_dir() and paths.artifacts.is_dir() and paths.outputs.is_dir()


def test_project_root_is_absolute():
    assert project_root().is_absolute()


def test_environment_variable_overrides_root(tmp_path, monkeypatch):
    monkeypatch.setenv("XAI_PROJECT_ROOT", str(tmp_path))
    assert project_root() == tmp_path.resolve()
