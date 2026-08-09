"""Shared random sampling utilities."""

from __future__ import annotations

import math
from random import Random

from ray_tracer.constants import MIN_NORM_SQUARED
from ray_tracer.vec3 import Vec3

random_generator = Random()


def random_unit_direction() -> Vec3:
    """Return a uniformly distributed direction on the unit sphere."""
    while True:
        candidate = Vec3(
            2.0 * random_generator.random() - 1.0,
            2.0 * random_generator.random() - 1.0,
            2.0 * random_generator.random() - 1.0,
        )
        norm_squared = candidate.norm_squared()

        # Normalizing the whole cube would bias directions toward its corners.
        # Rejecting its exterior restores rotational symmetry before normalization.
        if MIN_NORM_SQUARED < norm_squared <= 1.0:
            return candidate / math.sqrt(norm_squared)


def random_disk_offset(radius_u: Vec3, radius_v: Vec3) -> Vec3:
    """Return a random offset inside the disk two radius vectors span."""
    while True:
        u = 2.0 * random_generator.random() - 1.0
        v = 2.0 * random_generator.random() - 1.0

        # Rejecting the square's corners keeps the disk uniformly covered.
        if u * u + v * v < 1.0:
            return u * radius_u + v * radius_v


def random_hemisphere_direction(normal: Vec3) -> Vec3:
    """Return a uniform unit direction on the side selected by the normal."""
    direction = random_unit_direction()

    # Flip directions behind the tangent plane into the normal-facing half.
    return direction if direction @ normal > 0.0 else -direction
