"""Render camera rays into image colors."""

from __future__ import annotations

import math
from collections.abc import Sequence

from tqdm import tqdm

from ray_tracer.camera import Camera
from ray_tracer.color import Color, Pixel, to_rgb8
from ray_tracer.framebuffer import FrameBuffer
from ray_tracer.interval import Interval
from ray_tracer.ray import Ray
from ray_tracer.sampling import random_generator, random_hemisphere_direction
from ray_tracer.shape import Intersection, Shape

_BLACK = Color(0.0, 0.0, 0.0)
_WHITE = Color(1.0, 1.0, 1.0)
_SKY_BLUE = Color(0.5, 0.7, 1.0)

# Ignore near-zero hits caused by rounding when a ray starts on a surface.
_RAY_INTERVAL = Interval(0.001, math.inf)


def nearest_intersection(
    ray: Ray,
    world: Sequence[Shape],
    ray_interval: Interval,
) -> Intersection | None:
    """Return the closest shape intersection inside an interval."""
    closest: Intersection | None = None
    closest_t = ray_interval.upper

    for shape in world:
        # Restrict later shapes to hits closer than the closest one so far.
        candidate = shape.intersect(
            ray,
            Interval(ray_interval.lower, closest_t),
        )
        if candidate is not None:
            closest = candidate
            closest_t = candidate.t

    return closest


def ray_color(
    ray: Ray,
    world: Sequence[Shape],
    remaining_depth: int,
) -> Color:
    """Trace a ray recursively, returning the light it gathers."""
    if remaining_depth <= 0:
        return _BLACK

    intersection = nearest_intersection(ray, world, _RAY_INTERVAL)
    if intersection is not None:
        scatter_direction = random_hemisphere_direction(intersection.normal)
        scattered_ray = Ray(
            source=intersection.point,
            direction=scatter_direction,
        )
        return 0.5 * ray_color(
            scattered_ray,
            world,
            remaining_depth - 1,
        )

    unit_direction = ray.direction.normalized()
    blend = 0.5 * (unit_direction.y + 1.0)
    return (1.0 - blend) * _WHITE + blend * _SKY_BLUE


def _pixel_color(
    camera: Camera,
    world: Sequence[Shape],
    pixel: tuple[int, int],
    *,
    samples_per_pixel: int,
    max_depth: int,
) -> Color:
    column, row = pixel

    if samples_per_pixel == 1:
        # Point sampling traces one ray through the pixel center.
        return ray_color(
            camera.ray_through_pixel(column, row),
            world,
            max_depth,
        )

    color_sum = Color(0.0, 0.0, 0.0)

    # Uniform stochastic supersampling averages random rays over a pixel box.
    for _ in range(samples_per_pixel):
        ray = camera.ray_through_pixel(
            column,
            row,
            offset_u=random_generator.random() - 0.5,
            offset_v=random_generator.random() - 0.5,
        )
        color_sum += ray_color(ray, world, max_depth)

    return color_sum / samples_per_pixel


def render(
    camera: Camera,
    world: Sequence[Shape],
    *,
    samples_per_pixel: int = 1,
    max_depth: int = 50,
    show_progress: bool = False,
) -> FrameBuffer:
    """Render shapes from a camera into an in-memory framebuffer."""
    if samples_per_pixel < 1:
        msg = "samples_per_pixel must be at least 1"
        raise ValueError(msg)
    if max_depth < 1:
        msg = "max_depth must be at least 1"
        raise ValueError(msg)

    pixels: list[Pixel] = []
    rows = tqdm(
        range(camera.image_height),
        desc="Rendering",
        unit="row",
        disable=not show_progress,
        dynamic_ncols=True,
    )

    for row in rows:
        for column in range(camera.image_width):
            color = _pixel_color(
                camera,
                world,
                (column, row),
                samples_per_pixel=samples_per_pixel,
                max_depth=max_depth,
            )
            pixels.append(to_rgb8(color))

    return FrameBuffer(
        width=camera.image_width,
        height=camera.image_height,
        pixels=tuple(pixels),
    )
