"""Tests for how surface materials scatter incoming light."""

import pytest

from ray_tracer.color import Color
from ray_tracer.material import (
    LambertianDiffuse,
    Material,
    Metal,
    UniformDiffuse,
    reflect,
)
from ray_tracer.ray import Ray
from ray_tracer.sampling import random_generator
from ray_tracer.shape import Intersection
from ray_tracer.vec3 import Point3, Vec3

_ALBEDO = Color(0.8, 0.6, 0.2)
_UPWARD = Vec3(0.0, 1.0, 0.0)


def _intersection(material: Material, ray: Ray) -> Intersection:
    """Build an intersection at the origin on an upward-facing surface."""
    return Intersection.from_outward_normal(
        ray=ray,
        point=Point3(0.0, 0.0, 0.0),
        t=1.0,
        outward_normal=_UPWARD,
        material=material,
    )


def test_reflect_preserves_incident_angle() -> None:
    """A reflection keeps its tangent part and flips its normal part."""
    incoming = Vec3(1.0, -1.0, 0.0)

    outgoing = reflect(incoming, _UPWARD)

    assert outgoing == Vec3(1.0, 1.0, 0.0)
    assert outgoing.norm() == pytest.approx(incoming.norm())
    assert outgoing @ _UPWARD == pytest.approx(-(incoming @ _UPWARD))


@pytest.mark.parametrize("material_type", [LambertianDiffuse, UniformDiffuse])
def test_diffuse_materials_scatter_outward(
    material_type: type[LambertianDiffuse] | type[UniformDiffuse],
) -> None:
    """Matte scattering never sends a ray into the surface it came from."""
    random_generator.seed(42)
    material = material_type(_ALBEDO)
    incoming = Ray(Point3(0.0, 1.0, 0.0), Vec3(0.0, -1.0, 0.0))
    intersection = _intersection(material, incoming)

    scatters = [material.scatter(incoming, intersection) for _ in range(100)]

    assert all(scatter is not None for scatter in scatters)
    assert all(
        scatter.ray.direction @ _UPWARD >= 0.0
        for scatter in scatters
        if scatter is not None
    )


@pytest.mark.parametrize("material_type", [LambertianDiffuse, UniformDiffuse])
def test_diffuse_materials_attenuate_by_albedo(
    material_type: type[LambertianDiffuse] | type[UniformDiffuse],
) -> None:
    """A matte surface tints reflected light by its own albedo."""
    random_generator.seed(42)
    material = material_type(_ALBEDO)
    incoming = Ray(Point3(0.0, 1.0, 0.0), Vec3(0.0, -1.0, 0.0))

    scatter = material.scatter(incoming, _intersection(material, incoming))

    assert scatter is not None
    assert scatter.attenuation == _ALBEDO
    assert scatter.ray.source == Point3(0.0, 0.0, 0.0)


def test_polished_metal_reflects_like_a_mirror() -> None:
    """Zero fuzz reproduces an exact mirror reflection."""
    metal = Metal(_ALBEDO)
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))

    scatter = metal.scatter(incoming, _intersection(metal, incoming))

    assert scatter is not None
    assert scatter.attenuation == _ALBEDO
    assert tuple(scatter.ray.direction) == pytest.approx(
        tuple(Vec3(1.0, 1.0, 0.0).normalized())
    )


def test_fuzz_spreads_reflections_around_the_mirror_direction() -> None:
    """Fuzz perturbs the reflection without collapsing it to one direction."""
    random_generator.seed(42)
    polished = Metal(_ALBEDO)
    fuzzy = Metal(_ALBEDO, fuzz=0.5)
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))

    mirror = polished.scatter(incoming, _intersection(polished, incoming))
    scatters = [
        fuzzy.scatter(incoming, _intersection(fuzzy, incoming)) for _ in range(50)
    ]
    directions = {scatter.ray.direction for scatter in scatters if scatter is not None}

    assert mirror is not None
    assert len(directions) > 1

    # Each fuzzy direction sits on a sphere of radius `fuzz` around the mirror.
    assert all(
        (direction - mirror.ray.direction).norm() == pytest.approx(0.5)
        for direction in directions
    )


def test_fuzz_below_the_surface_absorbs_the_ray() -> None:
    """A grazing reflection scattered into the surface is absorbed."""
    random_generator.seed(42)
    metal = Metal(_ALBEDO, fuzz=1.0)

    # A near-grazing ray leaves the mirror direction barely above the surface,
    # so the fuzz sphere reaches below it about half the time.
    incoming = Ray(Point3(-1.0, 0.01, 0.0), Vec3(1.0, -0.01, 0.0))
    scatters = [
        metal.scatter(incoming, _intersection(metal, incoming)) for _ in range(100)
    ]

    assert any(scatter is None for scatter in scatters)
    assert any(scatter is not None for scatter in scatters)
    assert all(
        scatter.ray.direction @ _UPWARD > 0.0
        for scatter in scatters
        if scatter is not None
    )


@pytest.mark.parametrize("fuzz", [-0.1, 1.1])
def test_metal_rejects_fuzz_outside_the_unit_range(fuzz: float) -> None:
    """Fuzz is a radius on the unit sphere, so it cannot leave [0, 1]."""
    with pytest.raises(ValueError, match="fuzz"):
        Metal(_ALBEDO, fuzz=fuzz)
