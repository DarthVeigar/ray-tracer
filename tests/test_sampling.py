"""Tests for random geometric sampling."""

import pytest

from ray_tracer.sampling import (
    random_generator,
    random_hemisphere_direction,
    random_unit_direction,
)
from ray_tracer.vec3 import Vec3


def test_random_unit_direction_has_unit_norm() -> None:
    """Rejection sampling produces normalized directions."""
    random_generator.seed(42)

    directions = [random_unit_direction() for _ in range(100)]

    assert all(direction.norm() == pytest.approx(1.0) for direction in directions)


def test_random_direction_stays_on_selected_hemisphere() -> None:
    """Sampled directions never point behind the surface."""
    random_generator.seed(42)
    normal = Vec3(0.0, 1.0, 0.0)

    directions = [random_hemisphere_direction(normal) for _ in range(100)]

    assert all(direction @ normal >= 0.0 for direction in directions)


def test_seed_reproduces_random_directions() -> None:
    """Reseeding repeats the same geometric samples."""
    random_generator.seed(42)
    first = [random_unit_direction() for _ in range(10)]

    random_generator.seed(42)
    second = [random_unit_direction() for _ in range(10)]

    assert first == second
