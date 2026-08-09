"""Core types for the ray tracer."""

from ray_tracer.camera import Camera
from ray_tracer.color import Color, ColorEncoding, Pixel, to_rgb8
from ray_tracer.framebuffer import FrameBuffer
from ray_tracer.interval import Interval
from ray_tracer.ray import Ray
from ray_tracer.rendering import ReflectionModel, RenderSettings, ray_color, render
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
    "Pixel",
    "Point3",
    "Ray",
    "ReflectionModel",
    "RenderSettings",
    "Shape",
    "Sphere",
    "Vec3",
    "ray_color",
    "render",
    "to_rgb8",
]
