"""Tests for miniagent.report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from miniagent.agent import Agent
from miniagent.config import Config
from miniagent.logger import RunLogger
from miniagent.preflight import run_preflight
from miniagent.report import build_report
from miniagent.runner import CommandResult
from scripts.make_sample_repo import make_sample_repo
from tests.fakes import FakeLLM, make_tool_response

if shutil.which("git") is None:
    pytest.skip("git executable is not installed", allow_module_level=True)


REQUIRED_HEADINGS = [
    "## Task",
    "## Result",
    "## Plan",
    "## Files changed",
    "## What changed and why",
    "## Commands run",
    "## Test comparison",
    "## Repair rounds used",
    "## Unresolved issues, assumptions and limitations",
    "## Artifacts",
]


def test_report_has_all_10_sections_and_commands_from_harness_and_agent(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    make_sample_repo(repo)
    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="secret-xyz")
    preflight = run_preflight(repo, cfg)
    run_dir = tmp_path / "runs" / "r1"
    logger = RunLogger(run_dir, cfg)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Raise ValueError when dividing by zero.",
                    "files_to_change": ["mathutils/calc.py", "tests/test_divide_zero.py"],
                    "steps": ["Edit calc.py", "Add tests", "Run tests"],
                    "assumptions": ["Zero divisor raises ValueError"],
                    "check_command": "python -m pytest -q tests/test_divide_zero.py",
                },
                call_id="c1",
            ),
            make_tool_response(
                "edit_file",
                {
                    "path": "mathutils/calc.py",
                    "old_text": "return a / b",
                    "new_text": 'if b == 0:\n        raise ValueError("Cannot divide by zero")\n    return a / b',
                },
                call_id="c2",
            ),
            make_tool_response(
                "write_file",
                {
                    "path": "tests/test_divide_zero.py",
                    "content": (
                        "import pytest\n"
                        "from mathutils.calc import divide\n\n\n"
                        "def test_divide_zero() -> None:\n"
                        "    with pytest.raises(ValueError):\n"
                        "        divide(10, 0)\n"
                    ),
                },
                call_id="c3",
            ),
            make_tool_response(
                "run_check",
                {"command": "python -m pytest -q tests/test_divide_zero.py"},
                call_id="c4",
            ),
            make_tool_response(
                "finish",
                {"summary": "Added zero guard in divide() and test_divide_zero."},
                call_id="c5",
            ),
        ]
    )

    result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run(
        "Make divide raise ValueError on zero and add tests."
    )

    summary_path = run_dir / "summary.md"
    assert summary_path.is_file()
    report_text = summary_path.read_text(encoding="utf-8")

    # All 10 headings appear in strict order
    positions = [report_text.index(h) for h in REQUIRED_HEADINGS]
    assert positions == sorted(positions)

    assert "**VERIFIED**" in report_text
    assert "Tests:" in report_text
    assert "->" in report_text
    assert "(agent's explanation; the status above comes from the harness)" in report_text
    assert "mathutils/calc.py" in report_text
    assert "tests/test_divide_zero.py" in report_text
    assert "| new |" in report_text
    assert "| modified |" in report_text

    # Commands table includes both harness and agent commands
    commands_section = report_text.split("## Commands run", 1)[1].split("## Test comparison", 1)[0]
    assert "| harness |" in commands_section
    assert "python -m pytest -q -rA" in commands_section
    assert "| agent |" in commands_section
    assert "python -m pytest -q tests/test_divide_zero.py" in commands_section
    assert "- Missing:" in report_text

    assert "Pre-existing failure still failing: tests/test_stats.py::test_median_even" in report_text
    assert "0 of 3" in report_text
    assert "changes.patch" in report_text
    assert "log.jsonl" in report_text

    events = [json.loads(line) for line in logger.log_path.read_text(encoding="utf-8").splitlines()]
    run_end = [e for e in events if e["kind"] == "run_end"][-1]
    assert run_end["data"]["status"] == "VERIFIED"
    assert run_end["data"]["stop_reason"] == "finished"


def test_build_report_formats_timed_out_and_refused_commands(tmp_path: Path) -> None:
    from miniagent.agent import RunResult

    repo = tmp_path / "repo"
    make_sample_repo(repo)
    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="secret-xyz")
    preflight = run_preflight(repo, cfg)
    run_dir = tmp_path / "runs" / "r2"
    run_dir.mkdir(parents=True)

    result = RunResult(
        status="UNVERIFIED",
        status_reason="Verification timed out; test status is unknown.",
        stop_reason="finished",
        plan=None,
        summary="Done",
        tool_calls_used=1,
        repair_rounds=0,
        commands=[
            CommandResult(
                command="rm -rf .",
                argv=["rm", "-rf", "."],
                exit_code=None,
                stdout="",
                stderr="",
                duration_s=0.0,
                timed_out=False,
                truncated=False,
                refused_reason="Command is not allowlisted",
                origin="agent",
            ),
            CommandResult(
                command="python -m pytest -q",
                argv=["python", "-m", "pytest", "-q"],
                exit_code=None,
                stdout="",
                stderr="",
                duration_s=120.0,
                timed_out=True,
                truncated=False,
                refused_reason=None,
                origin="harness",
            ),
        ],
    )

    md = build_report("Fix bug with secret-xyz", preflight, result, run_dir)
    assert "secret-xyz" not in md
    assert "| REFUSED |" in md
    assert "| TIMED OUT |" in md
