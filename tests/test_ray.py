"""Tests for rays."""

import pytest

from ray_tracer.ray import Ray
from ray_tracer.vec3 import Point3, Vec3


def test_ray_returns_point_at_parameter() -> None:
    """A ray evaluates its parametric line equation."""
    ray = Ray(
        source=Point3(1.0, 2.0, 3.0),
        direction=Vec3(-1.0, 0.5, 2.0),
    )

    assert ray.at(2.0) == Point3(-1.0, 3.0, 7.0)


def test_ray_rejects_zero_direction() -> None:
    """A zero direction cannot define a ray."""
    with pytest.raises(ValueError, match="direction"):
        Ray(
            source=Point3(0.0, 0.0, 0.0),
            direction=Vec3(0.0, 0.0, 0.0),
        )
