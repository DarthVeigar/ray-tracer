"""Interfaces and results for ray-shape intersections."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ray_tracer.interval import Interval
from ray_tracer.material import Material
from ray_tracer.ray import Ray
from ray_tracer.vec3 import Point3, Vec3


@dataclass(frozen=True)
class Intersection:
    """Information about one ray-shape intersection.

    ``normal`` always points against the incoming ray. ``front_face`` preserves
    whether that normal is also the geometry's outward normal. For a back-face
    hit, the outward normal is ``-normal``.
    """

    point: Point3
    normal: Vec3
    t: float
    front_face: bool
    material: Material

    @classmethod
    def from_outward_normal(
        cls,
        *,
        ray: Ray,
        point: Point3,
        t: float,
        outward_normal: Vec3,
        material: Material,
    ) -> Intersection:
        """Build an intersection and orient its normal against ``ray``.

        Args:
            ray: The ray that reached the surface.
            point: The intersection point.
            t: The ray parameter at the intersection.
            outward_normal: A unit normal pointing away from the geometry.
            material: The surface material that scatters the ray.

        Returns:
            A complete intersection with a consistently oriented normal.

        Raises:
            ValueError: If ``outward_normal`` is not a unit vector.

        """
        if not math.isclose(outward_normal.norm_squared(), 1.0):
            msg = "outward_normal must have unit length"
            raise ValueError(msg)

        # If ray and outward normal point in opposite directions, the ray is entering
        front_face = ray.direction @ outward_normal < 0.0

        # Normal always points against the incoming ray.
        normal = outward_normal if front_face else -outward_normal
        return cls(
            point=point,
            normal=normal,
            t=t,
            front_face=front_face,
            material=material,
        )


class Shape(ABC):
    """Abstract shape that can be intersected by a ray."""

    @abstractmethod
    def intersect(
        self,
        ray: Ray,
        ray_interval: Interval,
    ) -> Intersection | None:
        """Return the nearest intersection inside the requested interval."""
