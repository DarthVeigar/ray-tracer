"""Core types for the ray tracer."""

from ray_tracer.camera import Camera, View
from ray_tracer.color import Color, ColorEncoding, Pixel, to_rgb8
from ray_tracer.framebuffer import FrameBuffer
from ray_tracer.interval import Interval
from ray_tracer.material import (
    Dielectric,
    Glossy,
    LambertianDiffuse,
    Material,
    Scatter,
    UniformDiffuse,
    reflect,
    refract,
    schlick_reflectance,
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
    "Dielectric",
    "FrameBuffer",
    "Glossy",
    "Intersection",
    "Interval",
    "LambertianDiffuse",
    "Material",
    "Pixel",
    "Point3",
    "Ray",
    "RenderSettings",
    "Scatter",
    "Shape",
    "Sphere",
    "UniformDiffuse",
    "Vec3",
    "View",
    "ray_color",
    "reflect",
    "refract",
    "render",
    "schlick_reflectance",
    "sky_color",
    "to_rgb8",
]
