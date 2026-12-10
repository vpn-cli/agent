"""Tests for miniagent.logger."""

from __future__ import annotations

import io
import json
from pathlib import Path

from rich.console import Console

from miniagent.config import Config
from miniagent.logger import MAX_LOG_STRING_CHARS, RunLogger


def test_logger_writes_redacted_and_truncated_jsonl(tmp_path: Path) -> None:
    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="top-secret-key")
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    run_dir = tmp_path / "runs" / "20261210-120000"
    logger = RunLogger(run_dir, cfg, console=console)

    long_payload = "secret=top-secret-key " + ("x" * 5000)
    logger.event("custom_test", payload=long_payload)

    assert logger.log_path.is_file()
    lines = logger.log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["kind"] == "custom_test"
    assert "timestamp" in entry
    saved = entry["data"]["payload"]
    assert "top-secret-key" not in saved
    assert "***" in saved
    assert len(saved) <= MAX_LOG_STRING_CHARS


def test_logger_console_formatting_for_tools_plan_and_run_check(tmp_path: Path) -> None:
    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="secret-1")
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    logger = RunLogger(tmp_path / "run", cfg, console=console)

    long_output = "\n".join(f"line {i}" for i in range(1, 22))
    logger.log_tool_result(
        step=3,
        max_steps=40,
        name="read_file",
        args={"path": "mathutils/calc.py"},
        ok=True,
        content=long_output,
        data={"start_line": 1, "end_line": 21, "total_lines": 21},
    )
    logger.log_plan(
        {
            "summary": "Fix divide",
            "files_to_change": ["mathutils/calc.py"],
            "steps": ["Raise ValueError on zero"],
            "assumptions": ["Zero divisor is invalid"],
        }
    )
    logger.log_tool_result(
        step=4,
        max_steps=40,
        name="run_check",
        args={"command": "python -m pytest -q"},
        ok=True,
        content="\n".join(f"test line {i}" for i in range(1, 21)),
        data={"command": "python -m pytest -q", "exit_code": 0, "timed_out": False},
    )
    logger.log_assistant_text("Checking calc.py next.")

    out = buf.getvalue()
    assert "[step 3/40] read_file" in out
    assert "path=mathutils/calc.py" in out
    assert "ok (21 lines)" in out
    assert "... (6 more lines)" in out
    assert "Fix divide" in out
    assert "Raise ValueError on zero" in out
    assert "exit 0" in out
    assert "test line 20" in out
    assert "Checking calc.py next." in out


def test_logger_logs_repair_round_and_verification_round(tmp_path: Path) -> None:
    from miniagent.testcompare import Comparison, TestRun

    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="secret-1")
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    logger = RunLogger(tmp_path / "run", cfg, console=console)

    comp = Comparison(
        introduced={"tests/test_calc.py::test_divide"},
        fixed=set(),
        still_failing=set(),
        verdict="new_failures",
        explanation="1 new test failure introduced (tests/test_calc.py::test_divide).",
    )
    after = TestRun(
        command="python -m pytest -q",
        exit_code=1,
        failed={"tests/test_calc.py::test_divide"},
        summary="1 failed, 9 passed in 0.10s",
        parsed=True,
    )
    logger.log_verification(comp, after, round_num=1)
    logger.log_repair_round(1, 3, "Fix divide with secret-1 redacted.")

    out = buf.getvalue()
    assert "Verification (round 1):" in out
    assert "Repair round 1 of 3" in out
    assert "secret-1" not in out
    assert "***" in out

    events = [json.loads(line) for line in logger.log_path.read_text(encoding="utf-8").splitlines()]
    assert events[0]["kind"] == "verification"
    assert events[0]["data"]["round"] == 1
    assert events[1]["kind"] == "repair_round"
    assert events[1]["data"]["round"] == 1


def test_logger_default_console_saves_redacted_console_txt(tmp_path: Path) -> None:
    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="secret-console-key")
    run_dir = tmp_path / "run_console"
    logger = RunLogger(run_dir, cfg)
    assert logger.console.record is True

    logger.log_assistant_text("Using key secret-console-key")
    logger.log_run_end(
        status="NO_CHANGE",
        tool_calls_used=0,
        changed_files=set(),
        created_files=set(),
        patch_path=None,
        notes=[],
    )

    console_path = run_dir / "console.txt"
    assert console_path.is_file()
    text = console_path.read_text(encoding="utf-8")
    assert "Using key ***" in text
    assert "secret-console-key" not in text
