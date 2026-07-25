"""Tests for numeric intervals."""

import math

import pytest

from ray_tracer.interval import Interval


def test_interval_contains_only_values_strictly_between_its_bounds() -> None:
    """Open interval bounds are excluded."""
    interval = Interval(1.0, 2.0)

    assert 1.5 in interval
    assert 1.0 not in interval
    assert 2.0 not in interval


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (math.nan, 1.0),
        (0.0, math.nan),
        (2.0, 1.0),
    ],
)
def test_interval_rejects_invalid_bounds(lower: float, upper: float) -> None:
    """Bounds must be ordered real values."""
    with pytest.raises(ValueError, match="bound"):
        Interval(lower, upper)
