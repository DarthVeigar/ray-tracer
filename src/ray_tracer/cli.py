"""Command-line interface for rendering the current scene."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

from ray_tracer.camera import Camera, View
from ray_tracer.color import Color, ColorEncoding
from ray_tracer.constants import DEFAULT_ASPECT_RATIO, DEFAULT_IMAGE_WIDTH
from ray_tracer.framebuffer import FrameBuffer
from ray_tracer.material import (
    Dielectric,
    Glossy,
    LambertianDiffuse,
    UniformDiffuse,
)
from ray_tracer.rendering import RenderSettings, render
from ray_tracer.sampling import random_generator
from ray_tracer.shape import Shape
from ray_tracer.sphere import Sphere
from ray_tracer.vec3 import Point3

_DEFAULT_SAMPLES_PER_PIXEL = 10
_DEFAULT_MAX_DEPTH = 10


def _positive_integer(value: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        msg = f"{value!r} is not an integer"
        raise argparse.ArgumentTypeError(msg) from error

    if result < 1:
        msg = "value must be at least 1"
        raise argparse.ArgumentTypeError(msg)
    return result


def _aspect_ratio(value: str) -> float:
    try:
        if ":" in value:
            width, height = value.split(":")
            result = float(width) / float(height)
        else:
            result = float(value)
    except (ValueError, ZeroDivisionError) as error:
        msg = "aspect ratio must be a positive decimal or WIDTH:HEIGHT"
        raise argparse.ArgumentTypeError(msg) from error

    if not math.isfinite(result) or result <= 0.0:
        msg = "aspect ratio must be a finite positive number"
        raise argparse.ArgumentTypeError(msg)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a scene of matte, glossy, and glass spheres.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="image.png",
        type=_output_destination,
        help="destination ending in .png or .ppm (default: image.png)",
    )
    dimensions = parser.add_argument_group("image dimensions")
    dimensions.add_argument(
        "-w",
        "--width",
        type=_positive_integer,
        help=f"image width; defaults to {DEFAULT_IMAGE_WIDTH} when not derived",
    )
    dimensions.add_argument(
        "--height",
        type=_positive_integer,
        help="image height; derived from width and ratio when omitted",
    )
    dimensions.add_argument(
        "-a",
        "--aspect-ratio",
        type=_aspect_ratio,
        metavar="RATIO",
        help="WIDTH:HEIGHT or decimal; defaults to 16:9 when needed",
    )
    parser.add_argument(
        "-s",
        "--samples-per-pixel",
        type=_positive_integer,
        default=_DEFAULT_SAMPLES_PER_PIXEL,
        help=(
            "rays sampled per pixel; use 1 for point sampling "
            f"(default: {_DEFAULT_SAMPLES_PER_PIXEL})"
        ),
    )
    parser.add_argument(
        "--max-depth",
        type=_positive_integer,
        default=_DEFAULT_MAX_DEPTH,
        help=f"maximum scattered-ray depth (default: {_DEFAULT_MAX_DEPTH})",
    )
    parser.add_argument(
        "--pinhole",
        action="store_true",
        help="close the lens to a pinhole, disabling depth of field",
    )
    parser.add_argument(
        "--color-encoding",
        type=ColorEncoding,
        choices=ColorEncoding,
        default=ColorEncoding.SRGB,
        help="encoding applied to linear light on output (default: srgb)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="random seed for reproducible sampling",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="hide scanline progress",
    )
    return parser


def _output_destination(value: str) -> str:
    if Path(value).suffix.lower() not in {".png", ".ppm"}:
        msg = "output must end in .png or .ppm"
        raise argparse.ArgumentTypeError(msg)
    return value


def _save(framebuffer: FrameBuffer, destination: str) -> None:
    path = Path(destination)
    if path.suffix.lower() == ".png":
        framebuffer.to_png(path)
        return

    framebuffer.to_ppm(path)


def _get_world() -> list[Shape]:
    """Build a scene showcasing every material."""
    stone = LambertianDiffuse(Color(0.35, 0.35, 0.36))
    crimson = LambertianDiffuse(Color(0.75, 0.12, 0.15))
    teal = UniformDiffuse(Color(0.10, 0.55, 0.50))
    silver = Glossy(Color(0.95, 0.95, 0.95), smoothness=1.0)
    gold = Glossy(Color(0.90, 0.72, 0.28), smoothness=0.6)
    copper = Color(0.85, 0.45, 0.25)

    # The same red as the matte sphere, under a clear coating. Its highlights
    # stay white where the metals beside it tint their reflections.
    tomato = Glossy(
        Color(0.75, 0.12, 0.15),
        smoothness=0.94,
        specular_probability=0.14,
        specular_color=Color(1.0, 1.0, 1.0),
    )

    world: list[Shape] = [
        Sphere(Point3(0.0, -100.5, 0.0), 100.0, stone),
        # Mostly out of frame; they give the mirrors something to reflect.
        Sphere(Point3(-5.4, 0.9, 0.8), 1.4, LambertianDiffuse(Color(0.85, 0.35, 0.1))),
        Sphere(Point3(5.4, 0.9, 0.8), 1.4, LambertianDiffuse(Color(0.15, 0.3, 0.8))),
    ]

    # Back row: matte red, the same red coated, then metals that tint what
    # they reflect, then a uniformly scattering matte.
    world += [
        Sphere(Point3(-2.8, 0.0, -2.4), 0.5, crimson),
        Sphere(Point3(-1.4, 0.0, -2.4), 0.5, tomato),
        Sphere(Point3(0.0, 0.0, -2.4), 0.5, silver),
        Sphere(Point3(1.4, 0.0, -2.4), 0.5, gold),
        Sphere(Point3(2.8, 0.0, -2.4), 0.5, teal),
    ]

    # Middle row: water, glass, a hollow glass shell, then diamond. The shell's
    # inner sphere holds air's index relative to the glass around it.
    world += [
        Sphere(Point3(-1.95, 0.0, 0.1), 0.5, Dielectric(1.33)),
        Sphere(Point3(-0.65, 0.0, 0.1), 0.5, Dielectric(1.5)),
        Sphere(Point3(0.65, 0.0, 0.1), 0.5, Dielectric(1.5)),
        Sphere(Point3(0.65, 0.0, 0.1), 0.38, Dielectric(1.0 / 1.5)),
        Sphere(Point3(1.95, 0.0, 0.1), 0.5, Dielectric(2.42)),
    ]

    # Front row: one albedo swept from fully matte to a perfect mirror.
    world += [
        Sphere(
            Point3(-2.6 + 1.3 * step, 0.0, 2.4),
            0.5,
            Glossy(copper, smoothness=0.25 * step),
        )
        for step in range(5)
    ]

    return world


def _get_view(*, pinhole: bool = False) -> View:
    """Look down on the scene from the front, narrow enough to stay undistorted."""
    return View(
        look_from=Point3(0.0, 4.4, 9.2),
        look_at=Point3(0.0, 0.0, -0.2),
        vertical_fov=30.0,
        # Hold the glass row sharp and let the rows either side of it soften,
        # gently enough that the smoothness ramp in front stays readable.
        lens_radius=0.0 if pinhole else 0.2,
        focus_distance=10.1,
    )


def _camera(
    *,
    image_width: int | None,
    image_height: int | None,
    aspect_ratio: float | None,
    pinhole: bool,
) -> Camera:
    view = _get_view(pinhole=pinhole)
    if image_width is not None and image_height is not None:
        return Camera(
            image_width=image_width,
            image_height=image_height,
            view=view,
        )

    resolved_ratio = aspect_ratio if aspect_ratio is not None else DEFAULT_ASPECT_RATIO
    if image_height is not None:
        return Camera.from_height_and_aspect_ratio(
            image_height=image_height,
            aspect_ratio=resolved_ratio,
            view=view,
        )

    resolved_width = image_width if image_width is not None else DEFAULT_IMAGE_WIDTH
    return Camera.from_width_and_aspect_ratio(
        image_width=resolved_width,
        aspect_ratio=resolved_ratio,
        view=view,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Render the diffuse sphere scene."""
    parser = _parser()
    args = parser.parse_args(argv)
    if (
        args.width is not None
        and args.height is not None
        and args.aspect_ratio is not None
    ):
        parser.error("provide at most two of --width, --height, and --aspect-ratio")

    camera = _camera(
        image_width=args.width,
        image_height=args.height,
        aspect_ratio=args.aspect_ratio,
        pinhole=args.pinhole,
    )

    random_generator.seed(args.seed)
    framebuffer = render(
        camera,
        _get_world(),
        RenderSettings(
            samples_per_pixel=args.samples_per_pixel,
            max_depth=args.max_depth,
            color_encoding=args.color_encoding,
        ),
        show_progress=not args.quiet,
    )
    _save(framebuffer, args.output)
