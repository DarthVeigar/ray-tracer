"""Core types for the ray tracer."""

from ray_tracer.camera import Camera
from ray_tracer.color import Color, ColorEncoding, Pixel, to_rgb8
from ray_tracer.framebuffer import FrameBuffer
from ray_tracer.interval import Interval
from ray_tracer.material import (
    LambertianDiffuse,
    Material,
    Metal,
    Scatter,
    UniformDiffuse,
    reflect,
)
from ray_tracer.ray import Ray
from ray_tracer.rendering import RenderSettings, ray_color, render, sky_color
from ray_tracer.shape import Intersection, Shape
from ray_tracer.sphere import Sphere
from ray_tracer.vec3 import Point3, Vec3

__all__ = [
    "Camera",
    "Color",
    "ColorEncoding",
    "FrameBuffer",
    "Intersection",
    "Interval",
    "LambertianDiffuse",
    "Material",
    "Metal",
    "Pixel",
    "Point3",
    "Ray",
    "RenderSettings",
    "Scatter",
    "Shape",
    "Sphere",
    "UniformDiffuse",
    "Vec3",
    "ray_color",
    "reflect",
    "render",
    "sky_color",
    "to_rgb8",
]
