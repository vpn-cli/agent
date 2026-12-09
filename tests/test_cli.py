"""Tests for miniagent.cli."""

from __future__ import annotations

from pathlib import Path

import pytest

from miniagent.cli import main
from miniagent.llm import LLMResponse


def test_nonexistent_repo_exits_with_code_2(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    code = main(["--repo", str(missing), "--task", "fix bug"])
    assert code == 2


def test_file_as_repo_exits_with_code_2(tmp_path: Path) -> None:
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi", encoding="utf-8")
    code = main(["--repo", str(file_path), "--ping"])
    assert code == 2


def test_ping_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class FakeClient:
        def __init__(self, cfg: object) -> None:
            self.cfg = cfg

        def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
            return LLMResponse(
                text="pong",
                tool_calls=[],
                provider="gemini",
                model="gemini-2.5-flash",
            )

    monkeypatch.setattr("miniagent.cli.LLMClient", FakeClient)

    code = main(["--repo", str(tmp_path), "--ping"])
    captured = capsys.readouterr()

    assert code == 0
    assert "gemini" in captured.out
    assert "pong" in captured.out


def test_non_ping_prints_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    code = main(["--repo", str(tmp_path), "--task", "fix median bug"])
    captured = capsys.readouterr()

    assert code == 0
    assert "Agent loop not implemented yet (Phase 4)" in captured.out
