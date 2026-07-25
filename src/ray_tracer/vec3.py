"""Three-dimensional vector and point types."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Vec3:
    """An immutable three-dimensional vector."""

    x: float
    y: float
    z: float

    def __iter__(self) -> Iterator[float]:
        """Iterate over the x, y, and z components in order."""
        yield self.x
        yield self.y
        yield self.z

    def __add__(self, other: Vec3) -> Vec3:
        """Return the component-wise sum."""
        if not isinstance(other, Vec3):
            return NotImplemented
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        """Return the component-wise difference."""
        if not isinstance(other, Vec3):
            return NotImplemented
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> Vec3:
        """Return the vector pointing in the opposite direction."""
        return Vec3(-self.x, -self.y, -self.z)

    def __mul__(self, other: float | Vec3) -> Vec3:
        """Scale by a number or multiply two vectors component-wise."""
        if isinstance(other, Vec3):
            return Vec3(self.x * other.x, self.y * other.y, self.z * other.z)
        if isinstance(other, int | float):
            return Vec3(self.x * other, self.y * other, self.z * other)
        return NotImplemented

    def __rmul__(self, scalar: float) -> Vec3:
        """Scale the vector by a number on its left."""
        return self * scalar

    def __truediv__(self, scalar: float) -> Vec3:
        """Divide every component by a number."""
        return self * (1.0 / scalar)

    def norm_squared(self) -> float:
        """Return the squared Euclidean norm."""
        return self @ self

    def norm(self) -> float:
        """Return the Euclidean norm."""
        return math.sqrt(self.norm_squared())

    def dot(self, other: Vec3) -> float:
        """Return the dot product with another vector."""
        return self.x * other.x + self.y * other.y + self.z * other.z

    def __matmul__(self, other: Vec3) -> float:
        """Return the dot product using the ``@`` operator."""
        if not isinstance(other, Vec3):
            return NotImplemented
        return self.dot(other)

    def cross(self, other: Vec3) -> Vec3:
        """Return the cross product with another vector."""
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def normalized(self) -> Vec3:
        """Return a normalized vector pointing in the same direction.

        Raises:
            ValueError: If this is the zero vector.

        """
        norm = self.norm()
        if norm == 0.0:
            msg = "the zero vector has no direction"
            raise ValueError(msg)
        return self / norm


Point3 = Vec3
