"""Pinhole camera geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Self

from ray_tracer.constants import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_IMAGE_WIDTH,
    MIN_NORM_SQUARED,
)
from ray_tracer.ray import Ray
from ray_tracer.sampling import random_disk_offset
from ray_tracer.vec3 import Point3, Vec3

_STRAIGHT_ANGLE = 180.0


def _validate_aspect_ratio(aspect_ratio: float) -> None:
    if not math.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        msg = "aspect_ratio must be a finite positive number"
        raise ValueError(msg)


@dataclass(frozen=True)
class View:
    """Where a camera sits, what it points at, and how much it takes in.

    ``world_up`` only has to lie in the plane the camera should call vertical;
    it is squared against the viewing direction rather than used directly, so
    its length and its component along that direction are both discarded. It is
    a scene-wide convention, and only changes to roll the camera.
    """

    look_from: Point3 = field(default_factory=lambda: Point3(0.0, 0.0, 0.0))
    look_at: Point3 = field(default_factory=lambda: Point3(0.0, 0.0, -1.0))
    world_up: Vec3 = field(default_factory=lambda: Vec3(0.0, 1.0, 0.0))
    vertical_fov: float = 90.0

    # Widening the lens blurs everything off the focus plane. Zero is a
    # pinhole, where every ray for a pixel starts at ``look_from``.
    lens_radius: float = 0.0
    focus_distance: float | None = None

    def __post_init__(self) -> None:
        """Validate the viewing angle and the basis the view implies."""
        if not 0.0 < self.vertical_fov < _STRAIGHT_ANGLE:
            msg = f"vertical_fov must be between 0 and {_STRAIGHT_ANGLE} degrees"
            raise ValueError(msg)
        if not math.isfinite(self.lens_radius) or self.lens_radius < 0.0:
            msg = "lens_radius cannot be negative"
            raise ValueError(msg)
        if self.focus_distance is not None and self.focus_distance <= 0.0:
            msg = "focus_distance must be positive"
            raise ValueError(msg)
        if self.backward.norm_squared() <= MIN_NORM_SQUARED:
            msg = "look_from and look_at must differ"
            raise ValueError(msg)
        if self.world_up.cross(self.backward).norm_squared() <= MIN_NORM_SQUARED:
            msg = "world_up must not be parallel to the viewing direction"
            raise ValueError(msg)

    @property
    def backward(self) -> Vec3:
        """Return the vector from the target back towards the camera."""
        return self.look_from - self.look_at

    @property
    def focus_plane_distance(self) -> float:
        """Return how far ahead the plane in perfect focus sits.

        This doubles as the distance to the viewport, because the viewport is
        where every ray for a pixel converges no matter where on the lens it
        started. Defaults to whatever ``look_at`` is aimed at.
        """
        if self.focus_distance is None:
            return self.backward.norm()
        return self.focus_distance


_DEFAULT_VIEW = View()


class Camera:
    """A pinhole camera that projects a view onto a pixel grid.

    Image columns increase to the right and image rows increase downward,
    opposite to the camera's own up direction.
    """

    center: Point3
    upper_left_pixel_center: Point3
    pixel_delta_u: Vec3
    pixel_delta_v: Vec3
    lens_radius_u: Vec3
    lens_radius_v: Vec3

    def __init__(
        self,
        image_width: int,
        image_height: int,
        view: View = _DEFAULT_VIEW,
    ) -> None:
        """Initialize a camera with exact image dimensions."""
        if image_width < 1:
            msg = "image_width must be at least 1"
            raise ValueError(msg)
        if image_height < 1:
            msg = "image_height must be at least 1"
            raise ValueError(msg)

        self.image_width = image_width
        self.image_height = image_height
        self.view = view
        self._initialize_viewport()

    @classmethod
    def from_width_and_aspect_ratio(
        cls,
        *,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        aspect_ratio: float = DEFAULT_ASPECT_RATIO,
        view: View = _DEFAULT_VIEW,
    ) -> Self:
        """Create a camera whose height is derived from an aspect ratio."""
        _validate_aspect_ratio(aspect_ratio)

        image_height = max(1, int(image_width / aspect_ratio))
        return cls(image_width=image_width, image_height=image_height, view=view)

    @classmethod
    def from_height_and_aspect_ratio(
        cls,
        *,
        image_height: int,
        aspect_ratio: float = DEFAULT_ASPECT_RATIO,
        view: View = _DEFAULT_VIEW,
    ) -> Self:
        """Create a camera whose width is derived from an aspect ratio."""
        _validate_aspect_ratio(aspect_ratio)

        image_width = max(1, int(image_height * aspect_ratio))
        return cls(image_width=image_width, image_height=image_height, view=view)

    def _initialize_viewport(self) -> None:
        """Derive the viewport geometry from the view and image dimensions."""
        view = self.view

        # The viewport sits on the focus plane, so every ray for a pixel meets
        # there. That convergence is what keeps the plane sharp.
        focus_plane_distance = view.focus_plane_distance

        # The angle is fixed, so the viewport's world size grows with distance.
        half_height = math.tan(math.radians(view.vertical_fov) / 2.0)
        viewport_height = 2.0 * half_height * focus_plane_distance
        viewport_width = viewport_height * (self.image_width / self.image_height)

        # Orthonormal basis: w back from the target, u right, v up. Deriving v
        # from w and u projects out any part of world_up along the view.
        w = view.backward.normalized()
        u = view.world_up.cross(w).normalized()
        v = w.cross(u)

        # Vectors along the viewport edges, pointing right and down.
        viewport_u = viewport_width * u
        viewport_v = viewport_height * -v

        pixel_delta_u = viewport_u / self.image_width
        pixel_delta_v = viewport_v / self.image_height

        # Step out to the focus plane from the camera, then left and up.
        viewport_upper_left = (
            view.look_from
            - focus_plane_distance * w
            - viewport_u / 2.0
            - viewport_v / 2.0
        )

        # Move half a pixel right and down to reach the first pixel's center.
        upper_left_pixel_center = viewport_upper_left + 0.5 * (
            pixel_delta_u + pixel_delta_v
        )

        self.center = view.look_from
        self.pixel_delta_u = pixel_delta_u
        self.pixel_delta_v = pixel_delta_v
        self.upper_left_pixel_center = upper_left_pixel_center

        # The lens is a disk of this radius in the camera's own u-v plane.
        self.lens_radius_u = view.lens_radius * u
        self.lens_radius_v = view.lens_radius * v

    def ray_through_pixel(
        self,
        column: int,
        row: int,
        *,
        offset_u: float = 0.0,
        offset_v: float = 0.0,
    ) -> Ray:
        """Return a ray through a position relative to one pixel's center."""
        if not 0 <= column < self.image_width:
            msg = f"column must be in [0, {self.image_width})"
            raise IndexError(msg)
        if not 0 <= row < self.image_height:
            msg = f"row must be in [0, {self.image_height})"
            raise IndexError(msg)

        # This point is on the focus plane, so rays converge there whatever
        # part of the lens they started from.
        pixel_sample = (
            self.upper_left_pixel_center
            + (column + offset_u) * self.pixel_delta_u
            + (row + offset_v) * self.pixel_delta_v
        )
        source = self._lens_sample()
        return Ray(source=source, direction=pixel_sample - source)

    def _lens_sample(self) -> Point3:
        """Return a random point on the lens, or its centre for a pinhole."""
        if self.view.lens_radius <= 0.0:
            return self.center

        return self.center + random_disk_offset(self.lens_radius_u, self.lens_radius_v)
