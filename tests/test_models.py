"""Model construction, shapes and the pixel-space wrapper."""

from __future__ import annotations

import pytest
import torch

from xai_imgcls.models import (
    PixelSpaceModel,
    available_models,
    build_model,
    count_parameters,
    display_name,
    target_layer,
)


@pytest.mark.parametrize("name", available_models())
def test_forward_shape(name):
    model = build_model(name, 5)
    output = model(torch.randn(4, 3, 32, 32))
    assert output.shape == (4, 5)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(("name", "expected"), [("simple_cnn", 136_549), ("complex_cnn", 3_143_941)])
def test_parameter_counts_match_the_original_study(name, expected):
    """The architectures must not drift: published comparisons depend on them."""
    assert count_parameters(build_model(name, 5)) == expected


def test_unknown_model_lists_alternatives():
    with pytest.raises(KeyError, match="available"):
        build_model("resnet152", 5)


@pytest.mark.parametrize("name", available_models())
def test_target_layer_is_a_conv(name):
    assert isinstance(target_layer(build_model(name, 5)), torch.nn.Conv2d)


def test_target_layer_resolves_through_the_wrapper(pixel_model):
    assert isinstance(target_layer(pixel_model), torch.nn.Conv2d)


def test_pixel_space_wrapper_applies_normalisation(simple_network):
    mean, std = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)
    wrapped = PixelSpaceModel(simple_network, mean, std).eval()
    image = torch.rand(1, 3, 32, 32)
    expected = simple_network(
        (image - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    )
    assert torch.allclose(wrapped(image), expected, atol=1e-6)


def test_pixel_space_wrapper_rejects_bad_shapes(pixel_model):
    with pytest.raises(ValueError, match=r"\(N, 3, H, W\)"):
        pixel_model(torch.rand(1, 1, 32, 32))


def test_invalid_image_size_is_rejected():
    with pytest.raises(ValueError, match="divisible"):
        build_model("complex_cnn", 5, image_size=30)


def test_display_names_are_human_readable():
    assert display_name("simple_cnn") == "Simple CNN"
    assert display_name("unregistered_thing") == "Unregistered Thing"
