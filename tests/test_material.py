"""Tests for how surface materials scatter incoming light."""

import math

import pytest

from ray_tracer.color import Color
from ray_tracer.material import (
    Dielectric,
    Glossy,
    LambertianDiffuse,
    Material,
    UniformDiffuse,
    reflect,
    refract,
    schlick_reflectance,
)
from ray_tracer.ray import Ray
from ray_tracer.sampling import random_generator
from ray_tracer.shape import Intersection
from ray_tracer.vec3 import Point3, Vec3

_ALBEDO = Color(0.8, 0.6, 0.2)
_UPWARD = Vec3(0.0, 1.0, 0.0)
_GLASS_INDEX = 1.5


def _intersection(material: Material, ray: Ray) -> Intersection:
    """Build an intersection at the origin on an upward-facing surface."""
    return Intersection.from_outward_normal(
        ray=ray,
        point=Point3(0.0, 0.0, 0.0),
        t=1.0,
        outward_normal=_UPWARD,
        material=material,
    )


def _direction_at(angle_from_normal: float, *, downward: bool) -> Vec3:
    """Return a unit direction that many radians off the vertical axis."""
    vertical = math.cos(angle_from_normal)
    if downward:
        vertical = -vertical
    return Vec3(math.sin(angle_from_normal), vertical, 0.0)


def _sine_from_normal(direction: Vec3, normal: Vec3) -> float:
    """Return the sine of the angle between a unit direction and a normal."""
    return (direction - (direction @ normal) * normal).norm()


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


def test_a_mirror_reflects_deterministically() -> None:
    """Full smoothness leaves no randomness, so every ray departs alike."""
    random_generator.seed(42)
    mirror = Glossy(_ALBEDO, smoothness=1.0)
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))
    intersection = _intersection(mirror, incoming)

    scatters = [mirror.scatter(incoming, intersection) for _ in range(20)]
    directions = {scatter.ray.direction for scatter in scatters if scatter is not None}

    assert all(scatter is not None for scatter in scatters)
    assert len(directions) == 1


def test_full_smoothness_matches_a_mirror() -> None:
    """Smoothness of 1 discards the matte term entirely."""
    random_generator.seed(42)
    glossy = Glossy(_ALBEDO, smoothness=1.0)
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))

    scatter = glossy.scatter(incoming, _intersection(glossy, incoming))

    assert scatter is not None
    assert scatter.attenuation == _ALBEDO
    assert tuple(scatter.ray.direction) == pytest.approx(
        tuple(Vec3(1.0, 1.0, 0.0).normalized())
    )


def test_zero_smoothness_scatters_like_lambertian() -> None:
    """Smoothness of 0 reproduces the matte lobe, seed for seed."""
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))
    matte = LambertianDiffuse(_ALBEDO)
    glossy = Glossy(_ALBEDO, smoothness=0.0)

    random_generator.seed(7)
    expected = matte.scatter(incoming, _intersection(matte, incoming))
    random_generator.seed(7)
    actual = glossy.scatter(incoming, _intersection(glossy, incoming))

    assert expected is not None
    assert actual is not None

    # Glossy normalizes the matte lobe, so compare directions not lengths.
    assert tuple(actual.ray.direction) == pytest.approx(
        tuple(expected.ray.direction.normalized())
    )


def test_smoothness_moves_scattering_towards_the_mirror() -> None:
    """Raising smoothness tightens the spread around the mirror direction."""
    random_generator.seed(42)
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))
    mirror = Vec3(1.0, 1.0, 0.0).normalized()

    def mean_deviation(smoothness: float) -> float:
        material = Glossy(_ALBEDO, smoothness=smoothness)
        intersection = _intersection(material, incoming)
        scatters = [material.scatter(incoming, intersection) for _ in range(200)]
        deviations = [
            (scatter.ray.direction.normalized() - mirror).norm()
            for scatter in scatters
            if scatter is not None
        ]
        return sum(deviations) / len(deviations)

    assert mean_deviation(0.0) > mean_deviation(0.5) > mean_deviation(1.0)
    assert mean_deviation(1.0) == pytest.approx(0.0)


@pytest.mark.parametrize("smoothness", [-0.1, 1.1])
def test_glossy_rejects_smoothness_outside_the_unit_range(
    smoothness: float,
) -> None:
    """Smoothness is a blend weight, so it cannot leave [0, 1]."""
    with pytest.raises(ValueError, match="smoothness"):
        Glossy(_ALBEDO, smoothness=smoothness)


@pytest.mark.parametrize("specular_probability", [-0.1, 1.1])
def test_glossy_rejects_a_probability_outside_the_unit_range(
    specular_probability: float,
) -> None:
    """A probability cannot leave [0, 1]."""
    with pytest.raises(ValueError, match="specular_probability"):
        Glossy(_ALBEDO, specular_probability=specular_probability)


def test_a_coating_that_never_reflects_scatters_matte() -> None:
    """Zero specular probability ignores smoothness entirely."""
    random_generator.seed(42)
    coated = Glossy(_ALBEDO, smoothness=1.0, specular_probability=0.0)
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))
    intersection = _intersection(coated, incoming)

    scatters = [coated.scatter(incoming, intersection) for _ in range(50)]
    directions = {scatter.ray.direction for scatter in scatters if scatter is not None}

    assert all(scatter is not None for scatter in scatters)
    assert all(
        scatter.attenuation == _ALBEDO for scatter in scatters if scatter is not None
    )
    # A mirror would give one direction every time; the matte lobe spreads.
    assert len(directions) > 1
    assert all(direction @ _UPWARD >= 0.0 for direction in directions)


def test_a_coating_reflects_untinted_while_the_pigment_tints() -> None:
    """The tomato case: white highlights over a coloured body."""
    random_generator.seed(42)
    white = Color(1.0, 1.0, 1.0)
    tomato = Glossy(
        _ALBEDO,
        smoothness=1.0,
        specular_probability=0.5,
        specular_color=white,
    )
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))
    intersection = _intersection(tomato, incoming)

    attenuations = [
        scatter.attenuation
        for _ in range(400)
        if (scatter := tomato.scatter(incoming, intersection)) is not None
    ]

    assert set(attenuations) == {white, _ALBEDO}
    # Both branches are reachable at roughly the stated probability.
    assert 0.3 < attenuations.count(white) / len(attenuations) < 0.7


def test_a_metal_tints_its_own_reflections() -> None:
    """Leaving specular_color unset reflects the albedo, as metals do."""
    random_generator.seed(42)
    metal = Glossy(_ALBEDO, smoothness=1.0)
    incoming = Ray(Point3(-1.0, 1.0, 0.0), Vec3(1.0, -1.0, 0.0))
    intersection = _intersection(metal, incoming)

    scatters = [metal.scatter(incoming, intersection) for _ in range(50)]

    assert all(scatter is not None for scatter in scatters)
    assert all(
        scatter.attenuation == _ALBEDO for scatter in scatters if scatter is not None
    )


@pytest.mark.parametrize("angle_degrees", [15.0, 30.0, 45.0, 60.0])
def test_refract_obeys_snells_law(angle_degrees: float) -> None:
    """The sines of the two angles stay in proportion to the index ratio."""
    index_ratio = 1.0 / _GLASS_INDEX
    incoming = _direction_at(math.radians(angle_degrees), downward=True)

    refracted = refract(incoming, _UPWARD, index_ratio)

    assert refracted.norm() == pytest.approx(1.0)
    assert _sine_from_normal(refracted, _UPWARD) == pytest.approx(
        index_ratio * _sine_from_normal(incoming, _UPWARD)
    )


def test_refract_bends_towards_the_normal_entering_denser_glass() -> None:
    """Light slowing down turns to travel closer to the surface normal."""
    incoming = _direction_at(math.radians(45.0), downward=True)

    refracted = refract(incoming, _UPWARD, 1.0 / _GLASS_INDEX)

    assert _sine_from_normal(refracted, _UPWARD) < _sine_from_normal(incoming, _UPWARD)


def test_refract_leaves_a_head_on_ray_undeviated() -> None:
    """A ray arriving along the normal crosses without bending."""
    incoming = Vec3(0.0, -1.0, 0.0)

    refracted = refract(incoming, _UPWARD, 1.0 / _GLASS_INDEX)

    assert tuple(refracted) == pytest.approx(tuple(incoming))


def test_schlick_reaches_total_reflection_at_grazing_angles() -> None:
    """Reflectance rises from a small head-on value to 1 along the surface."""
    index_ratio = 1.0 / _GLASS_INDEX
    head_on = schlick_reflectance(1.0, index_ratio)
    grazing = schlick_reflectance(0.0, index_ratio)

    assert head_on == pytest.approx(0.04, abs=0.005)
    assert grazing == pytest.approx(1.0)
    assert head_on < schlick_reflectance(0.5, index_ratio) < grazing


def test_dielectric_passes_every_channel_through() -> None:
    """Clear glass bends light without dimming or tinting it."""
    random_generator.seed(42)
    glass = Dielectric(_GLASS_INDEX)
    incoming = Ray(Point3(0.0, 1.0, 0.0), Vec3(0.0, -1.0, 0.0))

    scatter = glass.scatter(incoming, _intersection(glass, incoming))

    assert scatter is not None
    assert scatter.attenuation == Color(1.0, 1.0, 1.0)


def test_dielectric_refracts_a_head_on_ray_into_the_surface() -> None:
    """Entering glass straight on continues straight on."""
    random_generator.seed(42)
    glass = Dielectric(_GLASS_INDEX)
    incoming = Ray(Point3(0.0, 1.0, 0.0), Vec3(0.0, -1.0, 0.0))

    scatter = glass.scatter(incoming, _intersection(glass, incoming))

    assert scatter is not None
    assert tuple(scatter.ray.direction) == pytest.approx((0.0, -1.0, 0.0))


def test_dielectric_reflects_beyond_the_critical_angle() -> None:
    """A steep enough ray leaving glass cannot escape, so it mirrors back."""
    random_generator.seed(42)
    glass = Dielectric(_GLASS_INDEX)

    # 60 degrees from inside glass exceeds the roughly 42 degree critical angle.
    direction = _direction_at(math.radians(60.0), downward=False)
    incoming = Ray(Point3(0.0, -1.0, 0.0), direction)
    intersection = _intersection(glass, incoming)

    scatter = glass.scatter(incoming, intersection)

    assert not intersection.front_face
    assert scatter is not None
    assert tuple(scatter.ray.direction) == pytest.approx(
        tuple(reflect(direction, intersection.normal))
    )


def test_dielectric_below_the_critical_angle_can_still_escape() -> None:
    """A shallow ray leaving glass refracts at least some of the time."""
    random_generator.seed(42)
    glass = Dielectric(_GLASS_INDEX)

    # 20 degrees is well inside the critical angle, so Schlick alone decides.
    direction = _direction_at(math.radians(20.0), downward=False)
    incoming = Ray(Point3(0.0, -1.0, 0.0), direction)
    intersection = _intersection(glass, incoming)

    scatters = [glass.scatter(incoming, intersection) for _ in range(100)]
    escaped = [
        scatter
        for scatter in scatters
        if scatter is not None and scatter.ray.direction.y > 0.0
    ]

    assert len(escaped) > 0


def test_air_bubble_inverts_the_index_of_the_glass_around_it() -> None:
    """A bubble entered from glass bends light exactly as glass exited to air."""
    bubble = Dielectric(1.0 / _GLASS_INDEX)
    direction = _direction_at(math.radians(20.0), downward=True)
    entering_bubble = Ray(Point3(0.0, 1.0, 0.0), direction)

    # Entering the bubble is a glass-to-air crossing, so it uses the ratio 1.5.
    refracted = refract(direction, _UPWARD, _GLASS_INDEX)

    assert bubble.refraction_index == pytest.approx(1.0 / _GLASS_INDEX)
    assert _intersection(bubble, entering_bubble).front_face
    assert _sine_from_normal(refracted, _UPWARD) == pytest.approx(
        _GLASS_INDEX * _sine_from_normal(direction, _UPWARD)
    )


@pytest.mark.parametrize("index", [0.0, -1.5])
def test_dielectric_rejects_a_non_positive_index(index: float) -> None:
    """A refractive index is a ratio of speeds, so it must be positive."""
    with pytest.raises(ValueError, match="refraction_index"):
        Dielectric(index)
