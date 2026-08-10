"""Surface materials and how they scatter incoming light.

A material owns both halves of a bounce: the direction light continues in, and
the fraction of each color channel that survives. Returning ``None`` from
``scatter`` absorbs the ray, which ends the path.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ray_tracer.color import Color
from ray_tracer.constants import MIN_NORM_SQUARED
from ray_tracer.ray import Ray
from ray_tracer.sampling import (
    random_generator,
    random_hemisphere_direction,
    random_unit_direction,
)
from ray_tracer.vec3 import Vec3

if TYPE_CHECKING:  # Materials and intersections refer to each other.
    from ray_tracer.shape import Intersection

_MAX_SMOOTHNESS = 1.0
_MAX_PROBABILITY = 1.0

_WHITE = Color(1.0, 1.0, 1.0)


def reflect(direction: Vec3, normal: Vec3) -> Vec3:
    """Mirror a direction about a surface normal."""
    return direction - 2.0 * (direction @ normal) * normal


def refract(direction: Vec3, normal: Vec3, index_ratio: float) -> Vec3:
    """Bend a unit direction crossing between media, following Snell's law.

    Args:
        direction: The unit direction arriving at the surface.
        normal: The unit surface normal, oriented against ``direction``.
        index_ratio: The incoming refractive index over the outgoing one.

    Returns:
        The unit direction continuing on the far side of the surface.

    """
    cos_theta = min(-direction @ normal, 1.0)

    # Snell's law fixes the component across the normal; the one along it
    # is whatever keeps the result a unit vector.
    perpendicular = index_ratio * (direction + cos_theta * normal)
    parallel = -math.sqrt(abs(1.0 - perpendicular.norm_squared())) * normal
    return perpendicular + parallel


def schlick_reflectance(cos_theta: float, index_ratio: float) -> float:
    """Approximate the fraction of light a clear surface reflects."""
    # Reflectance at head-on incidence, rising to 1 at grazing angles.
    straight_on = ((1.0 - index_ratio) / (1.0 + index_ratio)) ** 2
    return straight_on + (1.0 - straight_on) * (1.0 - cos_theta) ** 5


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

        # Centering the random sphere on the normal keeps rays outward and
        # favours directions near the normal over grazing ones.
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
class Glossy(Material):
    """A surface blending between matte scattering and mirror reflection.

    ``smoothness`` of 0 scatters exactly as ``LambertianDiffuse`` does, and 1
    reflects as a perfect mirror. Values between mix the two directions, which
    is an artistic control rather than a physically derived one.

    ``specular_probability`` is how often a bounce reflects off an imaginary
    clear coating rather than penetrating to the pigment beneath. Metals
    reflect every time and tint what they reflect, so both defaults suit them.
    A painted or waxed surface reflects rarely and untinted, which is why a
    tomato is red but its highlights are white: give it a low probability and
    a white ``specular_color``.
    """

    # TODO: Phong's specular exponent would add shininess as a highlight falloff.
    # TODO: Disney's principled BRDF squares roughness so the ramp reads linear.
    albedo: Color
    smoothness: float = 0.0
    specular_probability: float = 1.0
    specular_color: Color | None = None

    def __post_init__(self) -> None:
        """Validate the blend weights."""
        if not 0.0 <= self.smoothness <= _MAX_SMOOTHNESS:
            msg = f"smoothness must be in the range [0, {_MAX_SMOOTHNESS}]"
            raise ValueError(msg)
        if not 0.0 <= self.specular_probability <= _MAX_PROBABILITY:
            msg = f"specular_probability must be in [0, {_MAX_PROBABILITY}]"
            raise ValueError(msg)

    def scatter(self, incoming: Ray, intersection: Intersection) -> Scatter | None:
        """Reflect off the coating, or scatter matte through it."""
        matte = intersection.normal + random_unit_direction()
        if matte.norm_squared() <= MIN_NORM_SQUARED:
            matte = intersection.normal
        matte = matte.normalized()

        # Light that misses the coating reaches the pigment and picks up its
        # color, so smoothness only shapes the bounces that do hit the coating.
        if self.specular_probability <= random_generator.random():
            return Scatter(
                ray=Ray(source=intersection.point, direction=matte),
                attenuation=self.albedo,
            )

        # Both ends are unit length, so the blend sweeps evenly between them.
        mirror = reflect(incoming.direction, intersection.normal).normalized()
        direction = self.smoothness * mirror + (1.0 - self.smoothness) * matte
        if direction.norm_squared() <= MIN_NORM_SQUARED:
            return None

        coating = self.albedo if self.specular_color is None else self.specular_color
        return Scatter(
            ray=Ray(source=intersection.point, direction=direction),
            attenuation=coating,
        )


@dataclass(frozen=True)
class Dielectric(Material):
    """A clear surface such as glass, which refracts and partly reflects.

    ``refraction_index`` is measured *relative to whatever encloses the
    surface*, not to a vacuum. Glass in air is ``1.5``, while a bubble of air
    inside that glass is ``1.0 / 1.5``.
    """

    refraction_index: float

    def __post_init__(self) -> None:
        """Validate the refractive index."""
        if self.refraction_index <= 0.0:
            msg = "refraction_index must be positive"
            raise ValueError(msg)

    def scatter(self, incoming: Ray, intersection: Intersection) -> Scatter | None:
        """Refract through the surface, or reflect when refraction cannot."""
        # Entering divides by the index; leaving multiplies by it again.
        index_ratio = (
            1.0 / self.refraction_index
            if intersection.front_face
            else self.refraction_index
        )

        # Snell's law is stated for unit directions, but camera rays are not.
        direction = incoming.direction.normalized()
        cos_theta = min(-direction @ intersection.normal, 1.0)
        sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)

        # Past the critical angle Snell's law has no solution and everything
        # reflects; below it, Schlick's share decides which branch to sample.
        beyond_critical_angle = index_ratio * sin_theta > 1.0
        reflects = (
            schlick_reflectance(cos_theta, index_ratio) > random_generator.random()
        )

        scattered = (
            reflect(direction, intersection.normal)
            if beyond_critical_angle or reflects
            else refract(direction, intersection.normal, index_ratio)
        )

        # Clear surfaces bend light without dimming it; tinting glass by depth
        # would need volumetric absorption.
        return Scatter(
            ray=Ray(source=intersection.point, direction=scattered),
            attenuation=_WHITE,
        )
