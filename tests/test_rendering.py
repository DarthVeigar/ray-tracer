"""Tests for rendering camera rays into images."""

import math

import pytest

from ray_tracer.camera import Camera
from ray_tracer.color import Color, ColorEncoding, to_rgb8
from ray_tracer.interval import Interval
from ray_tracer.ray import Ray
from ray_tracer.rendering import (
    RenderSettings,
    lambertian_diffuse_direction,
    nearest_intersection,
    ray_color,
    render,
    specular_reflection_direction,
    uniform_diffuse_direction,
)
from ray_tracer.sampling import random_generator
from ray_tracer.shape import Intersection, Shape
from ray_tracer.sphere import Sphere
from ray_tracer.vec3 import Point3, Vec3


class IntervalSpy(Shape):
    """A shape that records the interval used to query it."""

    interval: Interval | None = None

    def intersect(
        self,
        _ray: Ray,
        ray_interval: Interval,
    ) -> Intersection | None:
        """Record the interval and report no intersection."""
        self.interval = ray_interval
        return None


def test_render_returns_complete_framebuffer() -> None:
    """A render has the right dimensions, pixel count, and component range."""
    camera = Camera(image_width=8, image_height=4)
    sphere = Sphere(Point3(0.0, 0.0, -1.0), 0.5)

    framebuffer = render(camera, [sphere])

    assert framebuffer.width == 8
    assert framebuffer.height == 4
    assert len(framebuffer.pixels) == 8 * 4
    components = [component for pixel in framebuffer.pixels for component in pixel]
    assert all(0 <= component <= 255 for component in components)


def test_nearest_intersection_selects_closest_shape() -> None:
    """The front sphere wins where two sphere silhouettes overlap."""
    ray = Ray(Point3(0.0, 0.0, 0.0), Vec3(0.4, 0.0, -1.0))
    near_sphere = Sphere(Point3(0.0, 0.0, -1.0), 0.5)
    far_sphere = Sphere(Point3(1.1, 0.0, -1.5), 0.5)
    ray_interval = Interval(0.0, math.inf)

    intersection = nearest_intersection(
        ray,
        [far_sphere, near_sphere],
        ray_interval,
    )
    near_intersection = near_sphere.intersect(ray, ray_interval)
    far_intersection = far_sphere.intersect(ray, ray_interval)

    assert near_intersection is not None
    assert far_intersection is not None
    assert intersection == near_intersection


def test_one_sample_uses_pixel_center() -> None:
    """One sample preserves the original point-sampling demonstration."""
    camera = Camera(image_width=1, image_height=1)
    expected = to_rgb8(ray_color(camera.ray_through_pixel(0, 0), [], 50))

    framebuffer = render(camera, [], RenderSettings(samples_per_pixel=1))

    assert framebuffer.pixels == (expected,)


def test_render_applies_the_selected_color_encoding() -> None:
    """Encoding linear light for a display brightens every non-black pixel."""
    camera = Camera(image_width=8, image_height=4)

    linear = render(camera, [], RenderSettings(color_encoding=ColorEncoding.LINEAR))
    encoded = render(camera, [], RenderSettings(color_encoding=ColorEncoding.SRGB))

    pairs = list(zip(linear.pixels, encoded.pixels, strict=True))
    assert all(
        linear_component <= encoded_component
        for linear_pixel, encoded_pixel in pairs
        for linear_component, encoded_component in zip(
            linear_pixel,
            encoded_pixel,
            strict=True,
        )
    )
    assert linear.pixels != encoded.pixels


def test_render_encodes_after_averaging_samples() -> None:
    """Encoding applies once to the averaged color, never to each sample."""
    camera = Camera(image_width=1, image_height=1)
    samples_per_pixel = 8

    random_generator.seed(42)
    framebuffer = render(
        camera,
        [],
        RenderSettings(
            samples_per_pixel=samples_per_pixel,
            color_encoding=ColorEncoding.GAMMA_2,
        ),
    )

    # Replay the same samples, averaging in linear light before encoding once.
    random_generator.seed(42)
    color_sum = Color(0.0, 0.0, 0.0)
    for _ in range(samples_per_pixel):
        ray = camera.ray_through_pixel(
            0,
            0,
            offset_u=random_generator.random() - 0.5,
            offset_v=random_generator.random() - 0.5,
        )
        color_sum += ray_color(ray, [], 50)
    expected = to_rgb8(color_sum / samples_per_pixel, ColorEncoding.GAMMA_2)

    assert framebuffer.pixels == (expected,)


def test_seed_reproduces_multiple_samples() -> None:
    """A seed makes stochastic supersampling reproducible."""
    camera = Camera(image_width=1, image_height=1)
    random_generator.seed(42)
    first_render = render(camera, [], RenderSettings(samples_per_pixel=4))

    random_generator.seed(42)
    second_render = render(camera, [], RenderSettings(samples_per_pixel=4))

    assert first_render == second_render


def test_settings_require_at_least_one_sample() -> None:
    """A pixel cannot be rendered from an empty sample set."""
    with pytest.raises(ValueError, match="samples_per_pixel"):
        RenderSettings(samples_per_pixel=0)


def test_ray_color_stops_at_depth_limit() -> None:
    """A depleted ray contributes no additional light."""
    ray = Ray(Point3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))

    assert ray_color(ray, [], remaining_depth=0) == Color(0.0, 0.0, 0.0)


def test_ray_color_ignores_hits_close_to_ray_source() -> None:
    """The ray interval excludes rounding artifacts that cause shadow acne."""
    shape = IntervalSpy()
    ray = Ray(Point3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))

    ray_color(ray, [shape], remaining_depth=1)

    assert shape.interval is not None
    assert shape.interval.lower == pytest.approx(0.001)


def test_settings_require_positive_max_depth() -> None:
    """Rendering requires capacity for at least one ray."""
    with pytest.raises(ValueError, match="max_depth"):
        RenderSettings(max_depth=0)


def test_settings_are_immutable() -> None:
    """Settings cannot drift midway through a render."""
    settings = RenderSettings()

    with pytest.raises(AttributeError):
        settings.samples_per_pixel = 4  # type: ignore[misc]


def test_uniform_diffuse_direction_is_on_outward_unit_hemisphere() -> None:
    """Uniform diffuse reflection returns outward unit directions."""
    random_generator.seed(42)
    incoming = Vec3(0.0, -1.0, 0.0)
    normal = Vec3(0.0, 1.0, 0.0)

    directions = [uniform_diffuse_direction(incoming, normal) for _ in range(100)]

    assert all(direction.norm() == pytest.approx(1.0) for direction in directions)
    assert all(direction @ normal >= 0.0 for direction in directions)


def test_lambertian_direction_is_on_outward_hemisphere() -> None:
    """Lambertian reflection returns cosine-weighted outward directions."""
    random_generator.seed(42)
    incoming = Vec3(0.0, -1.0, 0.0)
    normal = Vec3(0.0, 1.0, 0.0)

    directions = [lambertian_diffuse_direction(incoming, normal) for _ in range(100)]

    assert all(direction @ normal >= 0.0 for direction in directions)


def test_specular_reflection_preserves_incident_angle() -> None:
    """A perfect reflection keeps its tangent part and flips its normal part."""
    incoming = Vec3(1.0, -1.0, 0.0)
    normal = Vec3(0.0, 1.0, 0.0)

    outgoing = specular_reflection_direction(incoming, normal)

    assert outgoing == Vec3(1.0, 1.0, 0.0)
    assert outgoing.norm() == pytest.approx(incoming.norm())
    assert outgoing @ normal == pytest.approx(-(incoming @ normal))
