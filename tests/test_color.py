"""Tests for encoding linear light into 8-bit display values."""

import pytest

from ray_tracer.color import Color, ColorEncoding, encode, to_rgb8


@pytest.mark.parametrize(
    ("color_encoding", "expected"),
    [
        (ColorEncoding.LINEAR, 128),
        (ColorEncoding.GAMMA_2, 180),
        (ColorEncoding.GAMMA_2_2, 186),
        (ColorEncoding.SRGB, 188),
    ],
)
def test_half_linear_light_encodes_to_expected_byte(
    color_encoding: ColorEncoding,
    expected: int,
) -> None:
    """Encoding lifts half the light of white well above the midpoint byte."""
    assert to_rgb8(Color(0.5, 0.5, 0.5), color_encoding) == (
        expected,
        expected,
        expected,
    )


@pytest.mark.parametrize("color_encoding", list(ColorEncoding))
def test_black_and_white_are_encoding_independent(
    color_encoding: ColorEncoding,
) -> None:
    """Every encoding fixes both endpoints of the range."""
    assert to_rgb8(Color(0.0, 0.0, 0.0), color_encoding) == (0, 0, 0)
    assert to_rgb8(Color(1.0, 1.0, 1.0), color_encoding) == (255, 255, 255)


@pytest.mark.parametrize("color_encoding", list(ColorEncoding))
def test_components_outside_the_unit_range_are_clamped(
    color_encoding: ColorEncoding,
) -> None:
    """Clamping precedes encoding, so negative components never reach a power."""
    assert to_rgb8(Color(-0.5, 2.0, -1e-9), color_encoding) == (0, 255, 0)


@pytest.mark.parametrize("color_encoding", list(ColorEncoding))
def test_encoding_is_monotonic(color_encoding: ColorEncoding) -> None:
    """Brighter linear light never produces a darker byte."""
    bytes_by_brightness = [
        to_rgb8(Color(step / 64.0, 0.0, 0.0), color_encoding)[0] for step in range(65)
    ]

    assert bytes_by_brightness == sorted(bytes_by_brightness)


def test_linear_encoding_leaves_components_untouched() -> None:
    """The linear encoding is the identity, reproducing the uncorrected output."""
    assert encode(0.25, ColorEncoding.LINEAR) == 0.25


def test_gamma_2_encoding_is_a_square_root() -> None:
    """The book's gamma of 2 encodes with a plain square root."""
    assert encode(0.25, ColorEncoding.GAMMA_2) == pytest.approx(0.5)


def test_srgb_uses_its_linear_segment_near_black() -> None:
    """Values below the threshold take the straight segment, not the power."""
    assert encode(0.002, ColorEncoding.SRGB) == pytest.approx(0.002 * 12.92)


def test_srgb_and_gamma_2_2_stay_close_above_black() -> None:
    """The sRGB curve approximates a gamma of 2.2 across the visible range."""
    for step in range(1, 65):
        component = step / 64.0
        assert encode(component, ColorEncoding.SRGB) == pytest.approx(
            encode(component, ColorEncoding.GAMMA_2_2),
            abs=0.03,
        )
