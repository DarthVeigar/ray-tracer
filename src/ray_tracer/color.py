"""Color representation and display encoding.

The renderer works in linear light, where a value is proportional to energy so
that averaging samples and attenuating bounces stay physically meaningful. Image
files instead store display-referred values: viewers assume an sRGB encoding and
apply a decoding curve of roughly ``x ** 2.2`` before emitting light. Writing
linear values straight to disk therefore renders far too dark, so an encoding
pre-applies the inverse curve as the last step before quantization.

See https://www.youtube.com/watch?v=wFx0d9c8WMs for a visual walkthrough.
"""

from __future__ import annotations

import math
from enum import StrEnum

from ray_tracer.constants import MAX_CHANNEL
from ray_tracer.vec3 import Vec3

Color = Vec3
type Pixel = tuple[int, int, int]

_GAMMA_2_2_EXPONENT = 1.0 / 2.2

# The sRGB curve is a piecewise power function with a short linear segment near
# black, where the power function's slope would otherwise be unbounded.
_SRGB_LINEAR_THRESHOLD = 0.0031308
_SRGB_LINEAR_SLOPE = 12.92
_SRGB_EXPONENT = 1.0 / 2.4
_SRGB_SCALE = 1.055
_SRGB_OFFSET = 0.055


class ColorEncoding(StrEnum):
    """Available encodings from linear light to display-referred values."""

    LINEAR = "linear"
    GAMMA_2 = "gamma-2"
    GAMMA_2_2 = "gamma-2.2"
    SRGB = "srgb"


def encode(component: float, color_encoding: ColorEncoding) -> float:
    """Encode one linear component in the range [0, 1] for a display."""
    match color_encoding:
        case ColorEncoding.LINEAR:
            return component
        case ColorEncoding.GAMMA_2:
            return math.sqrt(component)
        case ColorEncoding.GAMMA_2_2:
            return math.pow(component, _GAMMA_2_2_EXPONENT)
        case ColorEncoding.SRGB:
            if component <= _SRGB_LINEAR_THRESHOLD:
                return _SRGB_LINEAR_SLOPE * component
            return _SRGB_SCALE * math.pow(component, _SRGB_EXPONENT) - _SRGB_OFFSET

    message = f"Unsupported color encoding: {color_encoding!r}"
    raise ValueError(message)


def to_rgb8(
    color: Color,
    color_encoding: ColorEncoding = ColorEncoding.SRGB,
) -> Pixel:
    """Convert a linear color to three encoded, clamped 8-bit components."""
    red, green, blue = color
    return (
        _to_byte(red, color_encoding),
        _to_byte(green, color_encoding),
        _to_byte(blue, color_encoding),
    )


def _to_byte(component: float, color_encoding: ColorEncoding) -> int:
    # Clamping precedes encoding because fractional powers reject the negative
    # components that accumulated floating-point error can produce.
    clamped = min(max(component, 0.0), 1.0)
    return round(MAX_CHANNEL * encode(clamped, color_encoding))
