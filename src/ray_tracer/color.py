"""Color representation and PPM serialization."""

from __future__ import annotations

from ray_tracer.vec3 import Vec3

Color = Vec3
type Pixel = tuple[int, int, int]

_COLOR_SCALE = 255.999


def to_rgb8(color: Color) -> Pixel:
    """Convert a linear color to three clamped 8-bit components."""
    red, green, blue = color
    return (
        _to_byte(red),
        _to_byte(green),
        _to_byte(blue),
    )


def _to_byte(component: float) -> int:
    return int(_COLOR_SCALE * min(max(component, 0.0), 1.0))
