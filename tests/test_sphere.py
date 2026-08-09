"""Tests for ray-sphere intersections and face-normal orientation."""

import math

import pytest

from ray_tracer.color import Color
from ray_tracer.interval import Interval
from ray_tracer.material import LambertianDiffuse
from ray_tracer.ray import Ray
from ray_tracer.sphere import Sphere
from ray_tracer.vec3 import Point3, Vec3

_MATTE = LambertianDiffuse(Color(0.5, 0.5, 0.5))


def test_ray_hits_sphere_from_outside() -> None:
    """An entering ray records a front-face hit and outward normal."""
    sphere = Sphere(Point3(0.0, 0.0, -1.0), 0.5, _MATTE)
    ray = Ray(Point3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))

    intersection = sphere.intersect(ray, Interval(0.0, math.inf))

    assert intersection is not None
    assert intersection.t == pytest.approx(0.5)
    assert intersection.point == Point3(0.0, 0.0, -0.5)
    assert intersection.normal == Vec3(0.0, 0.0, 1.0)
    assert intersection.front_face
    assert intersection.material is _MATTE
    assert ray.direction @ intersection.normal < 0.0


def test_ray_hits_sphere_from_inside() -> None:
    """An exiting ray records a back-face hit and flips its normal."""
    sphere = Sphere(Point3(0.0, 0.0, 0.0), 0.5, _MATTE)
    ray = Ray(Point3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0))

    intersection = sphere.intersect(ray, Interval(0.0, math.inf))

    assert intersection is not None
    assert intersection.t == pytest.approx(0.5)
    assert intersection.point == Point3(0.0, 0.0, 0.5)
    assert intersection.normal == Vec3(0.0, 0.0, -1.0)
    assert not intersection.front_face
    assert ray.direction @ intersection.normal < 0.0


def test_sphere_returns_nearest_root_in_open_interval() -> None:
    """The farther root is used when the nearest one is below the range."""
    sphere = Sphere(Point3(0.0, 0.0, -1.0), 0.5, _MATTE)
    ray = Ray(Point3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))

    intersection = sphere.intersect(ray, Interval(0.5, math.inf))

    assert intersection is not None
    assert intersection.t == pytest.approx(1.5)
    assert not intersection.front_face


def test_ray_can_miss_sphere() -> None:
    """A negative discriminant means there is no hit."""
    sphere = Sphere(Point3(0.0, 0.0, -1.0), 0.5, _MATTE)
    ray = Ray(Point3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0))

    assert sphere.intersect(ray, Interval(0.0, math.inf)) is None


def test_sphere_requires_positive_radius() -> None:
    """Degenerate and negative-radius spheres are rejected."""
    with pytest.raises(ValueError, match="radius"):
        Sphere(Point3(0.0, 0.0, 0.0), 0.0, _MATTE)
