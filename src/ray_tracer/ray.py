"""Ray representation."""

from __future__ import annotations

from dataclasses import dataclass

from ray_tracer.vec3 import Point3, Vec3


@dataclass(frozen=True)
class Ray:
    """A half-line defined by a source point and a non-zero direction."""

    source: Point3
    direction: Vec3

    def __post_init__(self) -> None:
        """Validate that the ray has a direction."""
        if self.direction.norm_squared() == 0.0:
            msg = "a ray's direction must be non-zero"
            raise ValueError(msg)

    def at(self, parameter: float) -> Point3:
        """Return the point at ``source + parameter * direction``."""
        return self.source + parameter * self.direction
