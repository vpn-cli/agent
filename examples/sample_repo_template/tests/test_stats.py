"""Tests for mathutils.stats."""

from mathutils.stats import mean, median


def test_mean() -> None:
    assert mean([2, 4, 6]) == 4.0


def test_median_odd() -> None:
    assert median([3, 1, 2]) == 2.0


def test_median_even() -> None:
    assert median([10, 20, 30, 40]) == 25.0
