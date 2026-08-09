"""Pinhole camera geometry."""

from __future__ import annotations

import math
from typing import Self

from ray_tracer.constants import DEFAULT_ASPECT_RATIO, DEFAULT_IMAGE_WIDTH
from ray_tracer.ray import Ray
from ray_tracer.vec3 import Point3, Vec3


def _validate_aspect_ratio(aspect_ratio: float) -> None:
    if not math.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        msg = "aspect_ratio must be a finite positive number"
        raise ValueError(msg)


class Camera:
    """A fixed pinhole camera aimed down the negative z-axis.

    World-space positive x points right, positive y points up, and negative z
    points forward into the scene. Image columns increase to the right, while
    image rows increase downward, opposite to the world-space y direction.
    """

    center: Point3
    upper_left_pixel_center: Point3
    pixel_delta_u: Vec3
    pixel_delta_v: Vec3

    def __init__(
        self,
        image_width: int,
        image_height: int,
        focal_length: float = 1.0,
        viewport_height: float = 2.0,
    ) -> None:
        """Initialize a camera with exact image dimensions."""
        if image_width < 1:
            msg = "image_width must be at least 1"
            raise ValueError(msg)
        if image_height < 1:
            msg = "image_height must be at least 1"
            raise ValueError(msg)
        if focal_length <= 0.0:
            msg = "focal_length must be positive"
            raise ValueError(msg)
        if viewport_height <= 0.0:
            msg = "viewport_height must be positive"
            raise ValueError(msg)

        self.image_width = image_width
        self.image_height = image_height
        self.focal_length = focal_length
        self.viewport_height = viewport_height
        self._initialize_viewport()

    @classmethod
    def from_width_and_aspect_ratio(
        cls,
        *,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        aspect_ratio: float = DEFAULT_ASPECT_RATIO,
        focal_length: float = 1.0,  # Distance from camera to viewport.
        viewport_height: float = 2.0,
    ) -> Self:
        """Create a camera whose height is derived from an aspect ratio."""
        _validate_aspect_ratio(aspect_ratio)

        image_height = max(1, int(image_width / aspect_ratio))
        return cls(
            image_width=image_width,
            image_height=image_height,
            focal_length=focal_length,
            viewport_height=viewport_height,
        )

    @classmethod
    def from_height_and_aspect_ratio(
        cls,
        *,
        image_height: int,
        aspect_ratio: float = DEFAULT_ASPECT_RATIO,
        focal_length: float = 1.0,
        viewport_height: float = 2.0,
    ) -> Self:
        """Create a camera whose width is derived from an aspect ratio."""
        _validate_aspect_ratio(aspect_ratio)

        image_width = max(1, int(image_height * aspect_ratio))
        return cls(
            image_width=image_width,
            image_height=image_height,
            focal_length=focal_length,
            viewport_height=viewport_height,
        )

    def _initialize_viewport(self) -> None:
        """Derive the viewport geometry from the camera settings."""
        center = Point3(0.0, 0.0, 0.0)
        actual_aspect_ratio = self.image_width / self.image_height
        viewport_width = self.viewport_height * actual_aspect_ratio

        # Vectors parallel to the viewport edges, pointing right and down.
        viewport_u = Vec3(viewport_width, 0.0, 0.0)
        viewport_v = Vec3(0.0, -self.viewport_height, 0.0)

        pixel_delta_u = viewport_u / self.image_width
        pixel_delta_v = viewport_v / self.image_height

        # Move one focal length forward from the camera, then left and up.
        viewport_upper_left = (
            center
            - Vec3(0.0, 0.0, self.focal_length)
            - viewport_u / 2.0
            - viewport_v / 2.0
        )

        # Move half a pixel right and down to reach the first pixel's center.
        upper_left_pixel_center = viewport_upper_left + 0.5 * (
            pixel_delta_u + pixel_delta_v
        )

        self.center = center
        self.pixel_delta_u = pixel_delta_u
        self.pixel_delta_v = pixel_delta_v
        self.upper_left_pixel_center = upper_left_pixel_center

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

        pixel_sample = (
            self.upper_left_pixel_center
            + (column + offset_u) * self.pixel_delta_u
            + (row + offset_v) * self.pixel_delta_v
        )
        return Ray(source=self.center, direction=pixel_sample - self.center)
