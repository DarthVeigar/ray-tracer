"""Tests for camera geometry."""

import pytest

from ray_tracer.camera import Camera
from ray_tracer.vec3 import Vec3


def test_camera_uses_requested_aspect_ratio() -> None:
    """The image height is rounded down and remains at least one."""
    camera = Camera.from_width_and_aspect_ratio(
        image_width=16,
        aspect_ratio=16.0 / 9.0,
    )

    assert camera.image_height == 9


def test_camera_derives_width_from_height_and_aspect_ratio() -> None:
    """Height and aspect ratio can determine the image width."""
    camera = Camera.from_height_and_aspect_ratio(
        image_height=9,
        aspect_ratio=16.0 / 9.0,
    )

    assert camera.image_width == 16
    assert camera.image_height == 9


def test_camera_accepts_exact_dimensions() -> None:
    """Width and height can be supplied without deriving either dimension."""
    camera = Camera(image_width=16, image_height=7)

    assert camera.image_width == 16
    assert camera.image_height == 7


def test_camera_rejects_pixel_outside_image() -> None:
    """Pixel coordinates must address the configured image."""
    camera = Camera(image_width=16, image_height=9)

    with pytest.raises(IndexError, match="column"):
        camera.ray_through_pixel(16, 0)
    with pytest.raises(IndexError, match="row"):
        camera.ray_through_pixel(0, camera.image_height)


def test_camera_axes_match_world_and_image_conventions() -> None:
    """Pixels move right in x and downward against the world y-axis."""
    camera = Camera(image_width=16, image_height=9)

    assert camera.pixel_delta_u.x > 0.0
    assert camera.pixel_delta_v.y < 0.0
    assert camera.upper_left_pixel_center.x < 0.0
    assert camera.upper_left_pixel_center.y > 0.0


def test_camera_offsets_ray_within_pixel() -> None:
    """Sample offsets are measured in horizontal and vertical pixel widths."""
    camera = Camera(image_width=16, image_height=9)
    center_ray = camera.ray_through_pixel(4, 3)

    sampled_ray = camera.ray_through_pixel(
        4,
        3,
        offset_u=0.25,
        offset_v=-0.25,
    )

    expected_offset = 0.25 * camera.pixel_delta_u - 0.25 * camera.pixel_delta_v
    assert sampled_ray.direction == center_ray.direction + expected_offset
    assert sampled_ray.source == Vec3(0.0, 0.0, 0.0)
