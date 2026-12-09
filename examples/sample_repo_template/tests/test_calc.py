"""Tests for mathutils.calc."""

from mathutils.calc import add, divide, multiply, subtract


def test_add() -> None:
    assert add(2, 3) == 5


def test_subtract() -> None:
    assert subtract(7, 4) == 3


def test_multiply() -> None:
    assert multiply(3, 5) == 15


def test_divide() -> None:
    assert divide(10, 2) == 5
