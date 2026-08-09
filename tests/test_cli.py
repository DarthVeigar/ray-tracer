"""Tests for command-line rendering options."""

from pathlib import Path

import pytest
from PIL import Image as PillowImage

from ray_tracer.cli import main


@pytest.mark.parametrize("reflection", ["uniform", "lambertian", "specular"])
def test_cli_accepts_reflection_strategy(
    tmp_path: Path,
    reflection: str,
) -> None:
    """Every named reflection strategy can render an image."""
    destination = tmp_path / f"{reflection}.png"

    main(
        [
            "--output",
            str(destination),
            "--width",
            "4",
            "--height",
            "2",
            "--samples-per-pixel",
            "1",
            "--max-depth",
            "2",
            "--reflection",
            reflection,
            "--seed",
            "42",
            "--quiet",
        ]
    )

    assert destination.is_file()


@pytest.mark.parametrize(
    "color_encoding",
    ["linear", "gamma-2", "gamma-2.2", "srgb"],
)
def test_cli_accepts_color_encoding(tmp_path: Path, color_encoding: str) -> None:
    """Every named color encoding can render an image."""
    destination = tmp_path / f"{color_encoding}.png"

    main(
        [
            "--output",
            str(destination),
            "--width",
            "4",
            "--height",
            "2",
            "--samples-per-pixel",
            "1",
            "--color-encoding",
            color_encoding,
            "--quiet",
        ]
    )

    assert destination.is_file()


def test_cli_rejects_unknown_color_encoding() -> None:
    """An unrecognised encoding name is a usage error."""
    with pytest.raises(SystemExit) as error:
        main(["--color-encoding", "rec709"])

    assert error.value.code == 2


def test_cli_accepts_exact_height(tmp_path: Path) -> None:
    """An explicit height produces the requested dimensions."""
    destination = tmp_path / "exact.png"

    main(
        [
            "--output",
            str(destination),
            "--width",
            "16",
            "--height",
            "7",
            "--quiet",
        ]
    )

    with PillowImage.open(destination) as image:
        assert image.size == (16, 7)


def test_cli_accepts_colon_aspect_ratio(tmp_path: Path) -> None:
    """A colon-separated aspect ratio derives the image height."""
    destination = tmp_path / "ratio.png"

    main(
        [
            "--output",
            str(destination),
            "--width",
            "16",
            "--aspect-ratio",
            "16:9",
            "--quiet",
        ]
    )

    with PillowImage.open(destination) as image:
        assert image.size == (16, 9)


def test_cli_combines_height_and_aspect_ratio(tmp_path: Path) -> None:
    """Height and aspect ratio derive the image width."""
    destination = tmp_path / "height-ratio.png"

    main(
        [
            "--output",
            str(destination),
            "--height",
            "9",
            "--aspect-ratio",
            "16:9",
            "--quiet",
        ]
    )

    with PillowImage.open(destination) as image:
        assert image.size == (16, 9)


def test_cli_rejects_all_three_dimension_inputs() -> None:
    """Width, height, and ratio together over-specify the image."""
    with pytest.raises(SystemExit) as error:
        main(["--width", "160", "--height", "90", "--aspect-ratio", "16:9"])

    assert error.value.code == 2


def test_cli_rejects_stdout_destination() -> None:
    """Every render must target a PNG or PPM file."""
    with pytest.raises(SystemExit) as error:
        main(["--output", "-"])

    assert error.value.code == 2


def test_cli_rejects_zero_samples_per_pixel() -> None:
    """Every pixel requires at least one ray sample."""
    with pytest.raises(SystemExit) as error:
        main(["--samples-per-pixel", "0"])

    assert error.value.code == 2


def test_cli_rejects_zero_max_depth() -> None:
    """Recursive rendering requires at least one permitted ray."""
    with pytest.raises(SystemExit) as error:
        main(["--max-depth", "0"])

    assert error.value.code == 2


def test_cli_seed_reproduces_random_samples(tmp_path: Path) -> None:
    """The same seed produces the same antialiased image."""
    first_destination = tmp_path / "first.png"
    second_destination = tmp_path / "second.png"
    options = [
        "--width",
        "8",
        "--height",
        "4",
        "--samples-per-pixel",
        "4",
        "--seed",
        "42",
        "--quiet",
    ]

    main(["--output", str(first_destination), *options])
    main(["--output", str(second_destination), *options])

    assert first_destination.read_bytes() == second_destination.read_bytes()
