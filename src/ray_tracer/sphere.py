"""Sphere geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ray_tracer.interval import Interval
from ray_tracer.material import Material
from ray_tracer.ray import Ray
from ray_tracer.shape import Intersection, Shape
from ray_tracer.vec3 import Point3


@dataclass(frozen=True)
class Sphere(Shape):
    """A sphere with a fixed center, positive radius, and surface material."""

    center: Point3
    radius: float
    material: Material

    def __post_init__(self) -> None:
        """Validate the sphere's radius."""
        if self.radius <= 0.0:
            msg = "a sphere's radius must be positive"
            raise ValueError(msg)

    def intersect(
        self,
        ray: Ray,
        ray_interval: Interval,
    ) -> Intersection | None:
        """Return the closest intersection inside ``ray_interval``."""
        # Expand the sphere equation with C is the center, P is the point on the sphere,
        # and r is the radius: (P - C) · (P - C) = r^2
        # substituting the ray equation P = S + tD gives: (S + tD - C) · (S + tD - C)
        # and solving for t gives a quadratic equation in t. If this system has no real
        # roots, the ray misses the sphere. If it has one root or two roots, the ray
        # grazes or hits the sphere. The determinant gives the number of real roots.
        center_offset = self.center - ray.source
        a = ray.direction.norm_squared()
        h = ray.direction @ center_offset
        c = center_offset.norm_squared() - self.radius * self.radius
        discriminant = h * h - a * c

        # No real roots means the ray misses the sphere.
        if discriminant < 0.0:
            return None

        root_offset = math.sqrt(discriminant)

        # Try the nearer root, then the farther root.
        root = (h - root_offset) / a
        if root not in ray_interval:
            root = (h + root_offset) / a
            if root not in ray_interval:
                return None

        point_of_intersection = ray.at(root)

        # Point away from the center to make the normal outward-facing.
        outward_normal = (point_of_intersection - self.center) / self.radius
        return Intersection.from_outward_normal(
            ray=ray,
            point=point_of_intersection,
            t=root,
            outward_normal=outward_normal,
            material=self.material,
        )
