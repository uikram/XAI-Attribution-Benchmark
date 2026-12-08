"""Configuration loading, overriding and validation."""

from __future__ import annotations

import pytest
import yaml

from xai_imgcls.config import Config, ConfigError, DataConfig, TrainingConfig


def test_defaults_are_self_consistent():
    cfg = Config()
    assert cfg.data.num_classes == len(cfg.data.class_names) == 5
    assert cfg.training.epochs > 0
    assert cfg.explain.methods


def test_overrides_do_not_mutate_the_original():
    cfg = Config()
    updated = cfg.with_overrides(["training.epochs=7"])
    assert updated.training.epochs == 7
    assert cfg.training.epochs != 7
    assert isinstance(updated.training, TrainingConfig)


def test_override_parses_yaml_values():
    cfg = Config().with_overrides(
        ["explain.methods=[gradcam, rise]", "deterministic=false", "data.val_fraction=0.2"]
    )
    assert cfg.explain.methods == ["gradcam", "rise"]
    assert cfg.deterministic is False
    assert cfg.data.val_fraction == pytest.approx(0.2)


@pytest.mark.parametrize(
    "override",
    ["training.nope=1", "nosuchsection.key=1", "malformed", "=5"],
)
def test_bad_overrides_are_rejected(override):
    with pytest.raises(ConfigError):
        Config().with_overrides([override])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("val_fraction", 1.0),
        ("val_fraction", -0.1),
        ("batch_size", 0),
        ("num_workers", -1),
    ],
)
def test_data_config_validates_ranges(field, value):
    with pytest.raises(ConfigError):
        DataConfig(**{field: value})


def test_mismatched_class_names_are_rejected():
    with pytest.raises(ConfigError):
        DataConfig(selected_classes=[0, 1], class_names=["Only one"])


def test_duplicate_classes_are_rejected():
    with pytest.raises(ConfigError):
        DataConfig(selected_classes=[0, 0], class_names=["a", "b"])


def test_unsupported_optimizer_is_rejected():
    with pytest.raises(ConfigError):
        TrainingConfig(optimizer="rmsprop")


def test_unknown_keys_are_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        Config.from_dict({"training": {"epochs": 1, "typo": 2}})


def test_save_and_load_round_trip(tmp_path):
    cfg = Config().with_overrides(["seed=123", "training.epochs=4"])
    path = cfg.save(tmp_path / "cfg.yaml")
    assert yaml.safe_load(path.read_text())["seed"] == 123
    assert Config.load(path).training.epochs == 4


def test_missing_file_raises():
    with pytest.raises(ConfigError, match="not found"):
        Config.load("/nonexistent/config.yaml")


def test_shipped_configs_load():
    from xai_imgcls.paths import project_root

    for name in ("default.yaml", "fast.yaml"):
        path = project_root() / "configs" / name
        if path.is_file():
            assert Config.load(path).data.num_classes >= 2
