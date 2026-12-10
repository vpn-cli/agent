"""Tests for miniagent.prompts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from miniagent.config import Config
from miniagent.preflight import run_preflight
from miniagent.prompts import MAX_INSTRUCTION_CHARS, SYSTEM_PROMPT, build_context_message
from scripts.make_sample_repo import make_sample_repo

if shutil.which("git") is None:
    pytest.skip("git executable is not installed", allow_module_level=True)


def test_system_prompt_contains_core_rules() -> None:
    for phrase in (
        "submit_plan",
        "run_check",
        "finish",
        "Editing tools are locked",
        "protected files",
        "ask_user",
        "Do not claim tests pass",
        "Do not re-run the tests before you have made a change",
        "Do not re-read a file you have already read",
        "Prefer running only the relevant test file",
    ):
        assert phrase in SYSTEM_PROMPT


def test_build_context_message_includes_facts_tree_docs_and_task_bookends(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "target"
    make_sample_repo(repo)
    (repo / "notes.txt").write_text("user work\n", encoding="utf-8")
    (repo / "README.md").write_text("A" * 2000, encoding="utf-8")
    (repo / "CONTRIBUTING.md").write_text("B" * 2000, encoding="utf-8")
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "add", "README.md", "CONTRIBUTING.md"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "docs"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="secret")
    preflight = run_preflight(repo, cfg)
    task = "Fix divide by zero in mathutils/calc.py"

    msg = build_context_message(task, preflight, interactive=False)

    assert msg.startswith(f"Task:\n{task}")
    assert msg.endswith(f"Task Reminder:\n{task}")
    assert "Python" in msg
    assert "python -m pytest -q" in msg
    assert "Pre-existing failures (OUT OF SCOPE unless the task explicitly asks for them):" in msg
    assert "tests/test_stats.py::test_median_even" in msg
    assert "notes.txt" in msg
    assert "mathutils/" in msg
    assert "Interactive mode: disabled" in msg

    # Instruction files snippet should be capped to MAX_INSTRUCTION_CHARS total content
    docs_section = msg.split("Instruction Files", 1)[1].split("Task Reminder:", 1)[0]
    assert "... [truncated]" in docs_section
    assert len(docs_section) < MAX_INSTRUCTION_CHARS + 300
