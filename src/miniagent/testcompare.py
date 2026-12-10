"""Parse test runner outputs and compare baseline vs post-edit results."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

from miniagent.runner import CommandResult

_PYTEST_SUMMARY_RE = re.compile(
    r"^(?:\d+\s+(?:failed|passed|errors?|skipped|xfailed|xpassed|warnings?|deselected|rerun)"
    r"(?:,\s*\d+\s+(?:failed|passed|errors?|skipped|xfailed|xpassed|warnings?|deselected|rerun))*"
    r"|no tests ran)"
    r"(?:\s+in\s+\S+(?:\s+\([^)]+\))?)?$",
    re.IGNORECASE,
)
_TEST_COUNT_TOKEN_RE = re.compile(r"(\d+)\s+(passed|failed|errors?)\b", re.IGNORECASE)


def parse_test_count(summary: str) -> int | None:
    """Parse total (passed + failed + errors) count from a pytest summary line."""
    cleaned = summary.strip().strip("=").strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower == "no tests collected" or lower.startswith("no tests ran"):
        return 0
    matches = _TEST_COUNT_TOKEN_RE.findall(cleaned)
    if matches:
        return sum(int(num) for num, _kind in matches)
    if _PYTEST_SUMMARY_RE.match(cleaned):
        return 0
    return None


@dataclass
class TestRun:
    """Structured summary of a single test command execution."""

    command: str
    exit_code: int | None
    failed: set[str] = field(default_factory=set)
    passed: set[str] = field(default_factory=set)
    summary: str = ""
    parsed: bool = False
    timed_out: bool = False
    refused: bool = False


@dataclass
class Comparison:
    """Diff between baseline and post-change test runs."""

    introduced: set[str]
    fixed: set[str]
    still_failing: set[str]
    verdict: str
    explanation: str
    missing: set[str] = field(default_factory=set)


def harness_test_command(command: str) -> str:
    """Return command with -rA added for pytest runs so PASSED IDs are listed."""
    try:
        tokens = shlex.split(command.replace("\\", "/"))
    except ValueError:
        tokens = command.split()
    if any("pytest" in tok.lower() for tok in tokens) and "-rA" not in tokens:
        return f"{command.rstrip()} -rA"
    return command


def _looks_like_pytest_command(result: CommandResult) -> bool:
    """Return True if the command or argv refers to pytest."""
    if "pytest" in result.command.lower():
        return True
    return any("pytest" in arg.lower() for arg in result.argv)


def _extract_pytest_summary(lines: list[str]) -> str | None:
    """Return the last cleaned line matching pytest's final summary, or None."""
    last_match: str | None = None
    for raw_line in lines:
        cleaned = raw_line.strip().strip("=").strip()
        if cleaned and _PYTEST_SUMMARY_RE.match(cleaned):
            last_match = cleaned
    return last_match


def from_command_result(result: CommandResult) -> TestRun:
    """Parse a Runner CommandResult into a structured TestRun."""
    if result.refused_reason is not None:
        return TestRun(
            command=result.command,
            exit_code=result.exit_code,
            failed=set(),
            summary=f"refused: {result.refused_reason}",
            parsed=False,
            timed_out=False,
            refused=True,
        )

    if result.timed_out:
        return TestRun(
            command=result.command,
            exit_code=result.exit_code,
            failed=set(),
            summary="timed out",
            parsed=False,
            timed_out=True,
            refused=False,
        )

    combined = "\n".join(part for part in (result.stdout, result.stderr) if part)
    lines = combined.splitlines()

    if result.exit_code == 5 and (
        _looks_like_pytest_command(result) or "no tests ran" in combined.lower()
    ):
        return TestRun(
            command=result.command,
            exit_code=5,
            failed=set(),
            summary="no tests collected",
            parsed=True,
            timed_out=False,
            refused=False,
        )

    summary_line = _extract_pytest_summary(lines)
    if summary_line is not None:
        failed: set[str] = set()
        passed: set[str] = set()
        for line in lines:
            if line.startswith("PASSED "):
                test_id = line[len("PASSED ") :].strip().replace("\\", "/")
                if test_id:
                    passed.add(test_id)
            elif line.startswith("FAILED "):
                rest = line[len("FAILED ") :]
                test_id = rest.split(" - ", 1)[0].strip().replace("\\", "/")
                if test_id:
                    failed.add(test_id)
            elif line.startswith("ERROR "):
                rest = line[len("ERROR ") :]
                test_id = rest.split(" - ", 1)[0].strip().replace("\\", "/")
                if test_id:
                    failed.add(test_id)
        return TestRun(
            command=result.command,
            exit_code=result.exit_code,
            failed=failed,
            passed=passed,
            summary=summary_line,
            parsed=True,
            timed_out=False,
            refused=False,
        )

    non_empty = [line.strip() for line in lines if line.strip()]
    fallback_summary = non_empty[-1] if non_empty else f"exit code {result.exit_code}"
    return TestRun(
        command=result.command,
        exit_code=result.exit_code,
        failed=set(),
        summary=fallback_summary,
        parsed=False,
        timed_out=False,
        refused=False,
    )


def compare(baseline: TestRun | None, after: TestRun) -> Comparison:
    """Compare a baseline TestRun against an after TestRun and explain the verdict."""
    if after.timed_out:
        return Comparison(
            introduced=set(),
            fixed=set(),
            still_failing=set(),
            verdict="unknown",
            explanation="Verification timed out; test status is unknown.",
        )

    if after.refused:
        return Comparison(
            introduced=set(),
            fixed=set(),
            still_failing=set(),
            verdict="unknown",
            explanation="Verification command was refused; test status is unknown.",
        )

    if not after.command.strip() or after.exit_code is None:
        return Comparison(
            introduced=set(),
            fixed=set(),
            still_failing=set(),
            verdict="unknown",
            explanation="No test command was available to run; test status is unknown.",
        )

    if baseline is not None and baseline.parsed and after.parsed:
        introduced = after.failed - baseline.failed
        fixed = baseline.failed & after.passed
        still_failing = after.failed & baseline.failed
        missing = (baseline.passed | baseline.failed) - (after.passed | after.failed)

        if introduced:
            intro_list = ", ".join(sorted(introduced))
            noun = "failure" if len(introduced) == 1 else "failures"
            explanation = f"{len(introduced)} new test {noun} introduced ({intro_list})."
            if still_failing:
                explanation += f" {len(still_failing)} baseline failure(s) remain."
            if missing:
                explanation += f" {len(missing)} baseline test(s) no longer run."
            return Comparison(
                introduced=introduced,
                fixed=fixed,
                still_failing=still_failing,
                verdict="new_failures",
                explanation=explanation,
                missing=missing,
            )

        if still_failing and not fixed:
            still_list = ", ".join(sorted(still_failing))
            verb = "test was" if len(still_failing) == 1 else "tests were"
            explanation = (
                f"{len(still_failing)} {verb} already failing before the change "
                f"({still_list}); no new failures."
            )
        elif fixed and not still_failing:
            fixed_list = ", ".join(sorted(fixed))
            noun = "test" if len(fixed) == 1 else "tests"
            explanation = (
                f"All tests pass; {len(fixed)} previously failing {noun} fixed ({fixed_list})."
            )
        elif fixed and still_failing:
            still_list = ", ".join(sorted(still_failing))
            explanation = (
                f"{len(fixed)} previously failing test(s) fixed and {len(still_failing)} "
                f"still failing ({still_list}); no new failures."
            )
        elif missing:
            missing_list = ", ".join(sorted(missing))
            explanation = f"{len(missing)} test(s) from the baseline no longer run ({missing_list})."
        else:
            explanation = "All tests passed; no new failures."

        if missing and (still_failing or fixed):
            missing_list = ", ".join(sorted(missing))
            explanation += f" {len(missing)} test(s) from the baseline no longer run ({missing_list})."

        return Comparison(
            introduced=introduced,
            fixed=fixed,
            still_failing=still_failing,
            verdict="no_new_failures",
            explanation=explanation,
            missing=missing,
        )

    if after.exit_code == 0:
        return Comparison(
            introduced=set(),
            fixed=set(),
            still_failing=set(),
            verdict="passed_unparsed",
            explanation="Tests exited with code 0 (per-test output could not be parsed).",
        )

    if baseline is not None and baseline.exit_code is not None:
        if baseline.exit_code != 0:
            explanation = (
                f"Tests exited with code {after.exit_code}; "
                f"tests were already failing before the change (exit code {baseline.exit_code})."
            )
        else:
            explanation = (
                f"Tests exited with code {after.exit_code}, "
                "whereas baseline passed (exit code 0); per-test output could not be parsed."
            )
    else:
        explanation = (
            f"Tests exited with code {after.exit_code} with no baseline run for comparison."
        )

    return Comparison(
        introduced=set(),
        fixed=set(),
        still_failing=set(),
        verdict="failed_unparsed",
        explanation=explanation,
    )
