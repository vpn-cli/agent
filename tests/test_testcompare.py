"""Tests for miniagent.testcompare."""

from __future__ import annotations

import pytest

from miniagent.runner import CommandResult
from miniagent.testcompare import compare, from_command_result, harness_test_command, parse_test_count


def _make_result(
    stdout: str = "",
    stderr: str = "",
    exit_code: int | None = 0,
    command: str = "python -m pytest -q",
    argv: list[str] | None = None,
    timed_out: bool = False,
    refused_reason: str | None = None,
) -> CommandResult:
    return CommandResult(
        command=command,
        argv=argv or ["python", "-m", "pytest", "-q"],
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        duration_s=0.1,
        timed_out=timed_out,
        truncated=False,
        refused_reason=refused_reason,
    )


def test_windows_backslash_ids_normalized_and_baseline_failure_stays() -> None:
    baseline_out = (
        "......F...\n"
        "=========================== short test summary info ===========================\n"
        r"FAILED tests\test_x.py::test_old - AssertionError: assert 1 == 2"
        "\n"
        "1 failed, 9 passed in 0.12s\n"
    )
    after_out = (
        "......F...\n"
        "=========================== short test summary info ===========================\n"
        r"FAILED tests\test_x.py::test_old - AssertionError: assert 1 == 2"
        "\n"
        "1 failed, 9 passed in 0.14s\n"
    )

    baseline = from_command_result(_make_result(stdout=baseline_out, exit_code=1))
    after = from_command_result(_make_result(stdout=after_out, exit_code=1))
    comp = compare(baseline, after)

    assert baseline.parsed is True
    assert baseline.failed == {"tests/test_x.py::test_old"}
    assert baseline.summary == "1 failed, 9 passed in 0.12s"
    assert comp.verdict == "no_new_failures"
    assert comp.introduced == set()
    assert comp.still_failing == {"tests/test_x.py::test_old"}
    assert "already failing" in comp.explanation


def test_new_failure_gives_new_failures_verdict() -> None:
    baseline_out = "10 passed in 0.08s\n"
    after_out = (
        "=========================== short test summary info ===========================\n"
        "FAILED tests/test_calc.py::test_divide - ZeroDivisionError\n"
        "ERROR tests/test_new.py::test_setup - RuntimeError\n"
        "1 failed, 9 passed, 1 error in 0.11s\n"
    )

    baseline = from_command_result(_make_result(stdout=baseline_out, exit_code=0))
    after = from_command_result(_make_result(stdout=after_out, exit_code=1))
    comp = compare(baseline, after)

    assert comp.verdict == "new_failures"
    assert comp.introduced == {"tests/test_calc.py::test_divide", "tests/test_new.py::test_setup"}


def test_fixed_test_lands_in_fixed() -> None:
    baseline_out = (
        "PASSED tests/test_stats.py::test_mean\n"
        "FAILED tests/test_stats.py::test_median_even - AssertionError\n"
        "1 failed, 9 passed in 0.10s\n"
    )
    after_out = (
        "PASSED tests/test_stats.py::test_mean\n"
        "PASSED tests/test_stats.py::test_median_even\n"
        "10 passed in 0.09s\n"
    )

    baseline = from_command_result(_make_result(stdout=baseline_out, exit_code=1))
    after = from_command_result(_make_result(stdout=after_out, exit_code=0))
    comp = compare(baseline, after)

    assert comp.verdict == "no_new_failures"
    assert comp.fixed == {"tests/test_stats.py::test_median_even"}
    assert comp.missing == set()
    assert comp.introduced == set()
    assert comp.still_failing == set()


def test_deleted_failing_test_lands_in_missing_not_fixed() -> None:
    baseline_out = (
        "PASSED tests/test_stats.py::test_mean\n"
        "FAILED tests/test_stats.py::test_median_even - AssertionError\n"
        "1 failed, 1 passed in 0.10s\n"
    )
    after_out = (
        "PASSED tests/test_stats.py::test_mean\n"
        "1 passed in 0.05s\n"
    )

    baseline = from_command_result(_make_result(stdout=baseline_out, exit_code=1))
    after = from_command_result(_make_result(stdout=after_out, exit_code=0))
    comp = compare(baseline, after)

    assert comp.fixed == set()
    assert comp.missing == {"tests/test_stats.py::test_median_even"}
    assert "no longer run" in comp.explanation


def test_harness_test_command_adds_rA_only_for_pytest() -> None:
    assert harness_test_command("python -m pytest -q") == "python -m pytest -q -rA"
    assert harness_test_command("pytest") == "pytest -rA"
    assert harness_test_command("python -m pytest -q -rA") == "python -m pytest -q -rA"
    assert harness_test_command("npm test") == "npm test"
    assert harness_test_command("go test ./...") == "go test ./..."


def test_exit_code_5_means_no_tests_collected() -> None:
    run = from_command_result(
        _make_result(stdout="no tests ran in 0.01s\n", exit_code=5)
    )

    assert run.parsed is True
    assert run.failed == set()
    assert run.summary == "no tests collected"


def test_timed_out_run_gives_unknown() -> None:
    baseline = from_command_result(_make_result(stdout="5 passed in 0.05s\n", exit_code=0))
    after = from_command_result(_make_result(stdout="running...", exit_code=None, timed_out=True))
    comp = compare(baseline, after)

    assert after.timed_out is True
    assert after.parsed is False
    assert comp.verdict == "unknown"


def test_non_pytest_output_falls_back_to_exit_codes() -> None:
    base_res = _make_result(
        command="npm test",
        argv=["npm", "test"],
        stdout="running 4 tests\n2 failing\n",
        exit_code=1,
    )
    after_fail = _make_result(
        command="npm test",
        argv=["npm", "test"],
        stdout="running 4 tests\nstill 2 failing\n",
        exit_code=1,
    )
    after_pass = _make_result(
        command="npm test",
        argv=["npm", "test"],
        stdout="all 4 tests passed\n",
        exit_code=0,
    )

    baseline = from_command_result(base_res)
    assert baseline.parsed is False
    assert baseline.summary == "2 failing"

    comp_fail = compare(baseline, from_command_result(after_fail))
    assert comp_fail.verdict == "failed_unparsed"
    assert "already failing" in comp_fail.explanation

    comp_pass = compare(baseline, from_command_result(after_pass))
    assert comp_pass.verdict == "passed_unparsed"


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("10 passed in 0.08s", 10),
        ("1 failed, 9 passed in 0.12s", 10),
        ("1 failed, 9 passed, 1 error in 0.11s", 11),
        ("2 errors in 0.05s", 2),
        ("1 failed, 8 passed, 1 skipped in 0.10s", 9),
        ("no tests collected", 0),
        ("no tests ran in 0.01s", 0),
        ("2 skipped in 0.01s", 0),
        ("2 failing", None),
        ("", None),
    ],
)
def test_parse_test_count(summary: str, expected: int | None) -> None:
    assert parse_test_count(summary) == expected
