"""Dataset filtering, splitting and loader construction."""

from __future__ import annotations

import numpy as np
import pytest

from xai_imgcls.config import Config
from xai_imgcls.data import DataError, _stratified_split, build_data, build_transforms


def test_stratified_split_preserves_class_proportions():
    labels = np.repeat(np.arange(5), 100)
    train_idx, val_idx = _stratified_split(labels, 0.2, seed=0)
    assert train_idx.size + val_idx.size == labels.size
    assert not set(train_idx) & set(val_idx)
    for label in range(5):
        assert (labels[val_idx] == label).sum() == 20
        assert (labels[train_idx] == label).sum() == 80


def test_stratified_split_is_deterministic():
    labels = np.repeat(np.arange(3), 30)
    first = _stratified_split(labels, 0.1, seed=7)
    second = _stratified_split(labels, 0.1, seed=7)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_stratified_split_with_zero_validation_keeps_everything_in_train():
    labels = np.repeat(np.arange(4), 10)
    train_idx, val_idx = _stratified_split(labels, 0.0, seed=0)
    assert val_idx.size == 0
    assert train_idx.size == labels.size


def test_stratified_split_always_leaves_one_training_example():
    """A tiny class must not be swallowed entirely by the validation split."""
    labels = np.array([0, 0, 1, 1])
    train_idx, val_idx = _stratified_split(labels, 0.9, seed=0)
    assert train_idx.size >= 2
    assert val_idx.size >= 2 - 1


def test_transforms_differ_between_train_and_eval():
    train_tf, eval_tf, display_tf = build_transforms(Config().data)
    assert len(train_tf.transforms) > len(eval_tf.transforms)
    assert len(display_tf.transforms) == 1


def test_augmentation_can_be_disabled():
    cfg = Config().with_overrides(["data.augment=false"]).data
    train_tf, eval_tf, _ = build_transforms(cfg)
    assert len(train_tf.transforms) == len(eval_tf.transforms)


def test_out_of_range_class_is_rejected(tmp_path):
    cfg = Config.from_dict(
        {"data": {"selected_classes": [0, 42], "class_names": ["a", "b"], "download": False}}
    )
    with pytest.raises(DataError, match="0-9"):
        build_data(cfg, tmp_path)


def test_unsupported_dataset_is_rejected(tmp_path):
    cfg = Config.from_dict({"data": {"dataset": "imagenet"}})
    with pytest.raises(DataError, match="not supported"):
        build_data(cfg, tmp_path)


def test_missing_cache_gives_actionable_error(tmp_path):
    cfg = Config.from_dict({"data": {"download": False}})
    with pytest.raises(DataError, match="prepare-data"):
        build_data(cfg, tmp_path / "empty")


@pytest.mark.needs_dataset
def test_real_dataset_splits_are_disjoint_and_sized(dataset_root, config):
    if dataset_root is None:
        pytest.skip("CIFAR-10 cache is not present")
    bundle = build_data(config, dataset_root, download=False)
    sizes = bundle.sizes()
    assert sizes["test"] == 5000
    assert sizes["train"] + sizes["val"] == 25000
    assert set(bundle.train.indices).isdisjoint(bundle.val.indices)
    assert sorted(set(bundle.train.labels)) == list(range(5))
    image, label = bundle.test[0]
    assert image.shape == (3, 32, 32)
    assert 0 <= label < 5
    display = bundle.test.display_image(0)
    assert float(display.min()) >= 0.0 and float(display.max()) <= 1.0
