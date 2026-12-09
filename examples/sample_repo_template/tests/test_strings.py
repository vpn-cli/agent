"""Tests for textutils.strings."""

from textutils.strings import is_palindrome, slugify


def test_slugify_basic() -> None:
    assert slugify("Hello World") == "hello-world"


def test_is_palindrome_true() -> None:
    assert is_palindrome("racecar") is True


def test_is_palindrome_false() -> None:
    assert is_palindrome("hello") is False
