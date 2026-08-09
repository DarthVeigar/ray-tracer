"""In-memory rendered image and output encoders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image as PillowImage

from ray_tracer.color import Pixel
from ray_tracer.constants import MAX_CHANNEL


@dataclass(frozen=True)
class FrameBuffer:
    """A row-major, 8-bit RGB image independent of its file format."""

    width: int
    height: int
    pixels: tuple[Pixel, ...] = field(repr=False)

    def __post_init__(self) -> None:
        """Validate the dimensions and number of pixels."""
        if self.width < 1 or self.height < 1:
            msg = "framebuffer dimensions must be positive"
            raise ValueError(msg)
        if len(self.pixels) != self.width * self.height:
            msg = (
                f"expected {self.width * self.height} pixels, "
                f"received {len(self.pixels)}"
            )
            raise ValueError(msg)
        if any(
            not 0 <= component <= MAX_CHANNEL
            for pixel in self.pixels
            for component in pixel
        ):
            msg = f"pixel components must be in the range [0, {MAX_CHANNEL}]"
            raise ValueError(msg)

    def to_ppm(self, destination: Path) -> None:
        """Save the image using the plain-text PPM format."""
        with destination.open("w", encoding="ascii", newline="\n") as output:
            output.write(f"P3\n{self.width} {self.height}\n{MAX_CHANNEL}\n")
            output.writelines(
                f"{red} {green} {blue}\n" for red, green, blue in self.pixels
            )

    def to_png(self, destination: Path) -> None:
        """Save the image as a PNG using Pillow."""
        with PillowImage.new("RGB", (self.width, self.height)) as image:
            image.putdata(self.pixels)
            image.save(destination, format="PNG")
