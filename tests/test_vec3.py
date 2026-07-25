"""Tests for three-dimensional vector arithmetic."""

import math

import pytest

from ray_tracer.vec3 import Vec3


def test_vector_arithmetic() -> None:
    """Vector operators follow their component-wise definitions."""
    left = Vec3(1.0, 2.0, 3.0)
    right = Vec3(-2.0, 0.5, 4.0)

    assert left + right == Vec3(-1.0, 2.5, 7.0)
    assert left - right == Vec3(3.0, 1.5, -1.0)
    assert -left == Vec3(-1.0, -2.0, -3.0)
    assert left * 2.0 == Vec3(2.0, 4.0, 6.0)
    assert 2.0 * left == Vec3(2.0, 4.0, 6.0)
    assert left * right == Vec3(-2.0, 1.0, 12.0)
    assert left / 2.0 == Vec3(0.5, 1.0, 1.5)


def test_vector_products_and_norm() -> None:
    """Dot, cross, and norm calculations agree with known values."""
    x_axis = Vec3(1.0, 0.0, 0.0)
    y_axis = Vec3(0.0, 1.0, 0.0)
    vector = Vec3(2.0, 3.0, 6.0)

    assert x_axis.dot(y_axis) == 0.0
    assert x_axis @ y_axis == 0.0
    assert x_axis.cross(y_axis) == Vec3(0.0, 0.0, 1.0)
    assert vector.norm_squared() == 49.0
    assert vector.norm() == 7.0
    assert math.isclose(vector.normalized().norm(), 1.0)


def test_vector_can_be_unpacked() -> None:
    """Iteration exposes components in coordinate order."""
    vector = Vec3(1.0, 2.0, 3.0)

    x, y, z = vector

    assert (x, y, z) == (1.0, 2.0, 3.0)
    assert tuple(vector) == (1.0, 2.0, 3.0)


def test_zero_vector_cannot_be_normalized() -> None:
    """The zero vector has no well-defined direction."""
    with pytest.raises(ValueError, match="zero vector"):
        Vec3(0.0, 0.0, 0.0).normalized()


def test_dataclass_provides_useful_repr() -> None:
    """The generated representation includes every named component."""
    assert repr(Vec3(1.0, 2.0, 3.0)) == "Vec3(x=1.0, y=2.0, z=3.0)"
