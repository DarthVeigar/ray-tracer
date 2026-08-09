"""Tests for camera geometry."""

import math

import pytest

from ray_tracer.camera import Camera, View
from ray_tracer.sampling import random_generator
from ray_tracer.vec3 import Point3, Vec3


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


def test_camera_aims_its_centre_pixel_at_the_target() -> None:
    """The ray through the middle of an odd-sized image hits ``look_at``."""
    view = View(
        look_from=Point3(3.0, 2.0, 4.0),
        look_at=Point3(-1.0, 0.5, -2.0),
        vertical_fov=40.0,
    )
    camera = Camera(image_width=11, image_height=11, view=view)

    ray = camera.ray_through_pixel(5, 5)

    assert camera.center == view.look_from
    assert tuple(ray.direction.normalized()) == pytest.approx(
        tuple((view.look_at - view.look_from).normalized())
    )


def test_wider_field_of_view_sees_more() -> None:
    """Opening the angle stretches the viewport across the same image."""
    narrow = Camera(16, 9, View(vertical_fov=30.0))
    wide = Camera(16, 9, View(vertical_fov=90.0))

    assert wide.pixel_delta_u.norm() > narrow.pixel_delta_u.norm()
    assert wide.pixel_delta_v.norm() > narrow.pixel_delta_v.norm()


def test_field_of_view_spans_the_requested_angle() -> None:
    """The corners-to-corner vertical angle matches ``vertical_fov``."""
    vertical_fov = 40.0
    camera = Camera(1, 101, View(vertical_fov=vertical_fov))

    top = camera.ray_through_pixel(0, 0, offset_v=-0.5).direction.normalized()
    bottom = camera.ray_through_pixel(0, 100, offset_v=0.5).direction.normalized()

    assert math.degrees(math.acos(top @ bottom)) == pytest.approx(vertical_fov)


def test_rolling_the_up_vector_rotates_the_image() -> None:
    """Tilting ``world_up`` by 90 degrees swaps the image axes."""
    upright = Camera(16, 16, View())
    rolled = Camera(16, 16, View(world_up=Vec3(1.0, 0.0, 0.0)))

    assert upright.pixel_delta_u.x != pytest.approx(0.0)
    assert rolled.pixel_delta_u.x == pytest.approx(0.0)
    assert rolled.pixel_delta_u.y != pytest.approx(0.0)


def test_view_rejects_a_degenerate_direction() -> None:
    """A camera cannot look at the point it sits on."""
    with pytest.raises(ValueError, match="look_from and look_at"):
        View(look_from=Point3(1.0, 1.0, 1.0), look_at=Point3(1.0, 1.0, 1.0))


def test_view_rejects_an_up_vector_along_the_view_direction() -> None:
    """An up vector parallel to the view leaves the camera basis undefined."""
    with pytest.raises(ValueError, match="world_up"):
        View(
            look_from=Point3(0.0, 0.0, 0.0),
            look_at=Point3(0.0, -1.0, 0.0),
            world_up=Vec3(0.0, 1.0, 0.0),
        )


@pytest.mark.parametrize("vertical_fov", [0.0, -10.0, 180.0, 200.0])
def test_view_rejects_an_impossible_field_of_view(vertical_fov: float) -> None:
    """A viewing angle has to be a positive angle short of a straight line."""
    with pytest.raises(ValueError, match="vertical_fov"):
        View(vertical_fov=vertical_fov)


def test_a_pinhole_starts_every_ray_at_the_camera() -> None:
    """Without defocus there is no lens, so all rays share one source."""
    random_generator.seed(42)
    camera = Camera(16, 9, View())

    sources = {camera.ray_through_pixel(4, 3).source for _ in range(50)}

    assert sources == {camera.center}


def test_defocus_spreads_ray_sources_over_a_lens_disk() -> None:
    """Widening the lens scatters ray origins across a disk facing the view."""
    random_generator.seed(42)
    lens_radius = 0.35
    view = View(vertical_fov=40.0, lens_radius=lens_radius, focus_distance=4.0)
    camera = Camera(16, 9, view)
    forward = -view.backward.normalized()

    sources = [camera.ray_through_pixel(4, 3).source for _ in range(200)]
    offsets = [source - camera.center for source in sources]

    assert len({tuple(source) for source in sources}) > 1
    # The disk is flat against the viewing direction and never exceeds its radius.
    assert all(offset @ forward == pytest.approx(0.0) for offset in offsets)
    assert all(offset.norm() <= lens_radius for offset in offsets)
    assert max(offset.norm() for offset in offsets) > 0.5 * lens_radius


def test_defocused_rays_still_converge_on_the_focus_plane() -> None:
    """However far apart rays start, they meet at the point they aim through."""
    random_generator.seed(42)
    focus_distance = 6.0
    camera = Camera(
        16,
        9,
        View(vertical_fov=40.0, lens_radius=1.0, focus_distance=focus_distance),
    )
    forward = -camera.view.backward.normalized()

    rays = [camera.ray_through_pixel(2, 7) for _ in range(50)]
    # Walk each ray out to where it crosses the focus plane.
    crossings = [
        ray.source + ray.direction * (focus_distance / (ray.direction @ forward))
        for ray in rays
    ]

    assert len({tuple(ray.source) for ray in rays}) > 1
    for crossing in crossings:
        assert tuple(crossing) == pytest.approx(tuple(crossings[0]))


def test_focus_distance_defaults_to_the_look_at_target() -> None:
    """Leaving the focus distance out focuses on whatever is being aimed at."""
    view = View(look_from=Point3(0.0, 0.0, 5.0), look_at=Point3(0.0, 0.0, -1.0))

    assert view.focus_plane_distance == pytest.approx(6.0)
    assert View(focus_distance=2.5).focus_plane_distance == pytest.approx(2.5)


@pytest.mark.parametrize("lens_radius", [-1.0, -0.001, math.inf])
def test_view_rejects_an_impossible_lens_radius(lens_radius: float) -> None:
    """A lens cannot have negative or unbounded width."""
    with pytest.raises(ValueError, match="lens_radius"):
        View(lens_radius=lens_radius)


@pytest.mark.parametrize("focus_distance", [0.0, -3.0])
def test_view_rejects_a_non_positive_focus_distance(focus_distance: float) -> None:
    """The focus plane has to sit in front of the camera."""
    with pytest.raises(ValueError, match="focus_distance"):
        View(focus_distance=focus_distance)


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
    assert tuple(sampled_ray.direction) == pytest.approx(
        tuple(center_ray.direction + expected_offset)
    )
    assert sampled_ray.source == Vec3(0.0, 0.0, 0.0)
