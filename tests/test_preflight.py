"""Tests for miniagent.preflight."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from miniagent.config import Config
from miniagent.preflight import build_tool_context, run_preflight
from miniagent.tools import edit_file, write_file
from scripts.make_sample_repo import make_sample_repo

if shutil.which("git") is None:
    pytest.skip("git executable is not installed", allow_module_level=True)


def test_preflight_on_sample_repo(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    make_sample_repo(repo)
    # Add an untracked file to verify protected_paths flows into ToolContext.
    (repo / "notes.txt").write_text("user notes\n", encoding="utf-8")

    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="test-key")
    preflight = run_preflight(repo, cfg)

    assert preflight.project.test_command == "python -m pytest -q"
    assert preflight.baseline is not None
    assert preflight.baseline.parsed is True
    assert preflight.baseline.failed == {"tests/test_stats.py::test_median_even"}
    assert "tests/test_calc.py::test_add" in preflight.baseline.passed
    assert preflight.baseline_command is not None
    assert preflight.baseline_command.command == "python -m pytest -q -rA"
    assert preflight.baseline_command.origin == "harness"

    ctx = build_tool_context(preflight, cfg)
    assert "notes.txt" in ctx.protected_paths

    res_write = write_file(ctx, "notes.txt", "overwrite")
    assert res_write.ok is False
    assert "protected" in res_write.content.lower()

    res_edit = edit_file(ctx, "notes.txt", "user notes", "hacked")
    assert res_edit.ok is False
    assert "protected" in res_edit.content.lower()
