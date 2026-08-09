"""Command-line interface for rendering the current scene."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

from ray_tracer.camera import Camera
from ray_tracer.color import Color, ColorEncoding
from ray_tracer.constants import DEFAULT_ASPECT_RATIO, DEFAULT_IMAGE_WIDTH
from ray_tracer.framebuffer import FrameBuffer
from ray_tracer.material import LambertianDiffuse, Metal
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
        description="Render matte and metal spheres against a sky gradient.",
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
    """Build the book's metal-sphere scene."""
    return [
        Sphere(
            center=Point3(0.0, -100.5, -1.0),
            radius=100.0,
            material=LambertianDiffuse(Color(0.8, 0.8, 0.0)),
        ),
        Sphere(
            center=Point3(0.0, 0.0, -1.2),
            radius=0.5,
            material=LambertianDiffuse(Color(0.1, 0.2, 0.5)),
        ),
        Sphere(
            center=Point3(-1.0, 0.0, -1.0),
            radius=0.5,
            material=Metal(Color(0.8, 0.8, 0.8), 0.3),
        ),
        Sphere(
            center=Point3(1.0, 0.0, -1.0),
            radius=0.5,
            material=Metal(Color(0.8, 0.6, 0.2), 1.0),
        ),
    ]


def _camera(
    *,
    image_width: int | None,
    image_height: int | None,
    aspect_ratio: float | None,
) -> Camera:
    if image_width is not None and image_height is not None:
        return Camera(image_width=image_width, image_height=image_height)

    resolved_ratio = aspect_ratio if aspect_ratio is not None else DEFAULT_ASPECT_RATIO
    if image_height is not None:
        return Camera.from_height_and_aspect_ratio(
            image_height=image_height,
            aspect_ratio=resolved_ratio,
        )

    resolved_width = image_width if image_width is not None else DEFAULT_IMAGE_WIDTH
    return Camera.from_width_and_aspect_ratio(
        image_width=resolved_width,
        aspect_ratio=resolved_ratio,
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
