"""Surface materials and how they scatter incoming light.

A material owns both halves of a bounce: the direction light continues in, and
the fraction of each color channel that survives. Returning ``None`` from
``scatter`` absorbs the ray, which ends the path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ray_tracer.color import Color
from ray_tracer.constants import MIN_NORM_SQUARED
from ray_tracer.ray import Ray
from ray_tracer.sampling import random_hemisphere_direction, random_unit_direction
from ray_tracer.vec3 import Vec3

if TYPE_CHECKING:  # Materials and intersections refer to each other.
    from ray_tracer.shape import Intersection

_MAX_FUZZ = 1.0


def reflect(direction: Vec3, normal: Vec3) -> Vec3:
    """Mirror a direction about a surface normal."""
    return direction - 2.0 * (direction @ normal) * normal


@dataclass(frozen=True)
class Scatter:
    """One scattered ray and the attenuation applied to the light it gathers."""

    ray: Ray
    attenuation: Color


class Material(ABC):
    """Abstract material that decides how a surface scatters light."""

    @abstractmethod
    def scatter(self, incoming: Ray, intersection: Intersection) -> Scatter | None:
        """Return the scattered ray, or ``None`` when the surface absorbs it."""


@dataclass(frozen=True)
class LambertianDiffuse(Material):
    """A matte surface scattering with cosine-weighted probability."""

    albedo: Color

    def scatter(self, incoming: Ray, intersection: Intersection) -> Scatter | None:
        """Scatter around the normal, favouring directions close to it."""
        del incoming

        # Centering the random unit sphere on the normal keeps rays outward and
        # makes directions near the normal more likely than grazing directions.
        direction = intersection.normal + random_unit_direction()
        if direction.norm_squared() <= MIN_NORM_SQUARED:
            direction = intersection.normal

        return Scatter(
            ray=Ray(source=intersection.point, direction=direction),
            attenuation=self.albedo,
        )


@dataclass(frozen=True)
class UniformDiffuse(Material):
    """A matte surface scattering uniformly over the outward hemisphere."""

    albedo: Color

    def scatter(self, incoming: Ray, intersection: Intersection) -> Scatter | None:
        """Scatter with equal probability across the visible hemisphere."""
        del incoming

        return Scatter(
            ray=Ray(
                source=intersection.point,
                direction=random_hemisphere_direction(intersection.normal),
            ),
            attenuation=self.albedo,
        )


@dataclass(frozen=True)
class Metal(Material):
    """A mirror whose reflection blurs as ``fuzz`` grows."""

    albedo: Color
    fuzz: float = 0.0

    def __post_init__(self) -> None:
        """Validate the fuzz radius."""
        if not 0.0 <= self.fuzz <= _MAX_FUZZ:
            msg = f"fuzz must be in the range [0, {_MAX_FUZZ}]"
            raise ValueError(msg)

    def scatter(self, incoming: Ray, intersection: Intersection) -> Scatter | None:
        """Reflect about the normal, perturbed by the fuzz radius."""
        reflected = reflect(incoming.direction, intersection.normal)

        # Normalizing first makes the fuzz radius independent of ray length.
        direction = reflected.normalized() + self.fuzz * random_unit_direction()
        if direction.norm_squared() <= MIN_NORM_SQUARED:
            return None

        # Fuzz can push a reflection below the surface, which absorbs it.
        if direction @ intersection.normal <= 0.0:
            return None

        return Scatter(
            ray=Ray(source=intersection.point, direction=direction),
            attenuation=self.albedo,
        )
