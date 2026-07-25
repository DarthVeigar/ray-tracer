"""Numeric intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    """An open interval between two numeric bounds."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        """Validate the interval bounds."""
        if math.isnan(self.lower) or math.isnan(self.upper):
            msg = "interval bounds cannot be NaN"
            raise ValueError(msg)
        if self.lower > self.upper:
            msg = "the lower bound cannot exceed the upper bound"
            raise ValueError(msg)

    def __contains__(self, value: object) -> bool:
        """Return whether a number lies strictly between the bounds."""
        return (
            isinstance(value, int | float) and self.lower < value and value < self.upper
        )
