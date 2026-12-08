"""Image loading, validation and single-image prediction."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from xai_imgcls.inference import Classifier, ImageLoadError, load_image
from xai_imgcls.training import save_checkpoint


@pytest.fixture
def png(tmp_path):
    path = tmp_path / "sample.png"
    Image.fromarray((np.random.default_rng(0).random((64, 48, 3)) * 255).astype("uint8")).save(path)
    return path


@pytest.fixture
def classifier(config, simple_network, tmp_path, class_names):
    path = save_checkpoint(
        tmp_path / "model.pt",
        model=simple_network,
        model_name="simple_cnn",
        cfg=config,
        class_names=class_names,
    )
    return Classifier.from_checkpoint(path)


def test_png_is_resized_and_scaled(png):
    tensor = load_image(png)
    assert tensor.shape == (3, 32, 32)
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0


@pytest.mark.parametrize("suffix", [".jpg", ".bmp", ".webp", ".tiff"])
def test_other_supported_formats_load(tmp_path, suffix):
    path = tmp_path / f"img{suffix}"
    Image.fromarray(np.zeros((40, 40, 3), dtype="uint8")).save(path)
    assert load_image(path).shape == (3, 32, 32)


def test_greyscale_is_expanded_to_three_channels(tmp_path):
    path = tmp_path / "grey.png"
    Image.fromarray(np.zeros((40, 40), dtype="uint8"), mode="L").save(path)
    assert load_image(path).shape == (3, 32, 32)


def test_rgba_is_flattened(tmp_path):
    path = tmp_path / "rgba.png"
    Image.fromarray(np.zeros((40, 40, 4), dtype="uint8"), mode="RGBA").save(path)
    assert load_image(path).shape == (3, 32, 32)


@pytest.mark.parametrize(
    "array",
    [np.random.rand(20, 20), np.random.rand(20, 20, 3), np.random.rand(3, 20, 20),
     (np.random.rand(20, 20, 3) * 255).astype("uint8")],
)
def test_arrays_in_several_layouts_load(array):
    assert load_image(array).shape == (3, 32, 32)


def test_pil_image_loads():
    assert load_image(Image.new("RGB", (10, 10))).shape == (3, 32, 32)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ImageLoadError, match="not found"):
        load_image(tmp_path / "absent.png")


def test_unsupported_extension_is_reported(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(ImageLoadError, match="unsupported image format"):
        load_image(path)


def test_empty_file_is_reported(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(ImageLoadError, match="empty"):
        load_image(path)


def test_corrupt_file_is_reported(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"definitely not a PNG")
    with pytest.raises(ImageLoadError, match="not a readable image"):
        load_image(path)


def test_directory_is_reported(tmp_path):
    (tmp_path / "folder.png").mkdir()
    with pytest.raises(ImageLoadError, match="not a file"):
        load_image(tmp_path / "folder.png")


def test_bad_array_shape_is_reported():
    with pytest.raises(ImageLoadError, match="expected an"):
        load_image(np.random.rand(5, 5, 7))


def test_unsupported_type_is_reported():
    with pytest.raises(ImageLoadError, match="cannot load an image"):
        load_image(42)


def test_classifier_predicts(classifier, png):
    prediction, image = classifier.predict_file(png)
    assert prediction.label in classifier.class_names
    assert 0.0 <= prediction.confidence <= 1.0
    assert prediction.probabilities.shape == (5,)
    assert prediction.probabilities.sum() == pytest.approx(1.0, abs=1e-5)
    assert prediction.latency_ms > 0
    assert image.shape == (3, 32, 32)


def test_top_k_is_ordered(classifier, png):
    prediction, _ = classifier.predict_file(png)
    top = prediction.top_k(3)
    assert len(top) == 3
    assert [p for _, p in top] == sorted((p for _, p in top), reverse=True)


def test_top_k_is_clamped(classifier, png):
    prediction, _ = classifier.predict_file(png)
    assert len(prediction.top_k(99)) == len(classifier.class_names)


def test_predict_rejects_out_of_range_tensors(classifier):
    with pytest.raises(ImageLoadError, match=r"\[0, 1\]"):
        classifier.predict(torch.rand(3, 32, 32) * 7)


def test_predict_rejects_wrong_channel_count(classifier):
    with pytest.raises(ImageLoadError, match="3-channel"):
        classifier.predict(torch.rand(1, 32, 32))


def test_classifier_exposes_a_pixel_space_model(classifier):
    from xai_imgcls.models import PixelSpaceModel

    assert isinstance(classifier.pixel_model, PixelSpaceModel)
