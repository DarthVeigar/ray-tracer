"""Tests for image output encoders."""

from pathlib import Path

import pytest
from PIL import Image as PillowImage

from ray_tracer.framebuffer import FrameBuffer


def test_framebuffer_rejects_wrong_pixel_count() -> None:
    """Dimensions and pixel storage must describe the same image."""
    with pytest.raises(ValueError, match="expected 4 pixels"):
        FrameBuffer(width=2, height=2, pixels=((0, 0, 0),))


def test_framebuffer_repr_omits_pixel_data() -> None:
    """The generated representation remains useful for large images."""
    framebuffer = FrameBuffer(width=1, height=1, pixels=((0, 0, 0),))

    assert repr(framebuffer) == "FrameBuffer(width=1, height=1)"


def test_framebuffer_saves_ppm(tmp_path: Path) -> None:
    """PPM output contains its header and row-major pixel values."""
    framebuffer = FrameBuffer(
        width=2,
        height=1,
        pixels=((255, 0, 0), (0, 128, 255)),
    )
    destination = tmp_path / "test.ppm"

    framebuffer.to_ppm(destination)

    assert destination.read_text(encoding="ascii").splitlines() == [
        "P3",
        "2 1",
        "255",
        "255 0 0",
        "0 128 255",
    ]


def test_framebuffer_saves_png_with_pillow(tmp_path: Path) -> None:
    """PNG output preserves framebuffer dimensions and pixels."""
    framebuffer = FrameBuffer(
        width=2,
        height=1,
        pixels=((255, 0, 0), (0, 128, 255)),
    )
    destination = tmp_path / "test.png"

    framebuffer.to_png(destination)

    with PillowImage.open(destination) as image:
        assert image.format == "PNG"
        assert image.mode == "RGB"
        assert image.size == (2, 1)
        assert image.getpixel((0, 0)) == (255, 0, 0)
        assert image.getpixel((1, 0)) == (0, 128, 255)
