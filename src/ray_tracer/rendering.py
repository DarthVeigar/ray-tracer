"""Render camera rays into image colors."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from tqdm import tqdm

from ray_tracer.camera import Camera
from ray_tracer.color import Color, ColorEncoding, Pixel, to_rgb8
from ray_tracer.framebuffer import FrameBuffer
from ray_tracer.interval import Interval
from ray_tracer.ray import Ray
from ray_tracer.sampling import random_generator
from ray_tracer.shape import Intersection, Shape


@dataclass(frozen=True)
class RenderSettings:
    """How a scene is sampled, traced, and encoded for output."""

    samples_per_pixel: int = 1
    max_depth: int = 50
    color_encoding: ColorEncoding = ColorEncoding.SRGB

    def __post_init__(self) -> None:
        """Validate the sampling and recursion limits."""
        if self.samples_per_pixel < 1:
            msg = "samples_per_pixel must be at least 1"
            raise ValueError(msg)
        if self.max_depth < 1:
            msg = "max_depth must be at least 1"
            raise ValueError(msg)


_DEFAULT_SETTINGS = RenderSettings()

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


def sky_color(ray: Ray) -> Color:
    """Return the background gradient seen along a ray that hits nothing."""
    unit_direction = ray.direction.normalized()
    blend = 0.5 * (unit_direction.y + 1.0)
    return (1.0 - blend) * _WHITE + blend * _SKY_BLUE


def ray_color(
    ray: Ray,
    world: Sequence[Shape],
    remaining_depth: int,
) -> Color:
    """Trace a ray recursively, returning the light it gathers."""
    if remaining_depth <= 0:
        return _BLACK

    intersection = nearest_intersection(ray, world, _RAY_INTERVAL)
    if intersection is None:
        return sky_color(ray)

    scatter = intersection.material.scatter(ray, intersection)
    if scatter is None:
        return _BLACK

    # Attenuation multiplies channel-wise, so a surface tints what it reflects.
    return scatter.attenuation * ray_color(
        scatter.ray,
        world,
        remaining_depth - 1,
    )


def _pixel_color(
    camera: Camera,
    world: Sequence[Shape],
    pixel: tuple[int, int],
    settings: RenderSettings,
) -> Color:
    # Sampling reads only the light-transport settings: the result stays linear
    # so that the caller can average and encode it.
    column, row = pixel

    if settings.samples_per_pixel == 1:
        # Point sampling traces one ray through the pixel center.
        return ray_color(
            camera.ray_through_pixel(column, row),
            world,
            settings.max_depth,
        )

    color_sum = Color(0.0, 0.0, 0.0)

    # Uniform stochastic supersampling averages random rays over a pixel box.
    for _ in range(settings.samples_per_pixel):
        ray = camera.ray_through_pixel(
            column,
            row,
            offset_u=random_generator.random() - 0.5,
            offset_v=random_generator.random() - 0.5,
        )
        color_sum += ray_color(ray, world, settings.max_depth)

    return color_sum / settings.samples_per_pixel


def render(
    camera: Camera,
    world: Sequence[Shape],
    settings: RenderSettings = _DEFAULT_SETTINGS,
    *,
    show_progress: bool = False,
) -> FrameBuffer:
    """Render shapes from a camera into an in-memory framebuffer."""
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
            color = _pixel_color(camera, world, (column, row), settings)
            # Encode once, after sampling has averaged linear radiance.
            pixels.append(to_rgb8(color, settings.color_encoding))

    return FrameBuffer(
        width=camera.image_width,
        height=camera.image_height,
        pixels=tuple(pixels),
    )
