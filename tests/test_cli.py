"""Tests for miniagent.cli."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from miniagent.cli import main
from miniagent.config import DEFAULT_GEMINI_MODEL, DEFAULT_GROQ_MODEL, Config
from miniagent.llm import LLMResponse


def _init_git_repo(repo: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git executable is not installed")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )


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


def test_non_ping_runs_agent_and_prints_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.make_sample_repo import make_sample_repo
    from tests.fakes import FakeLLM, make_tool_response

    repo = tmp_path / "repo"
    make_sample_repo(repo)
    run_dir = tmp_path / "runs" / "r1"

    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("miniagent.cli.default_run_dir", lambda: run_dir)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "No-op check",
                    "files_to_change": [],
                    "steps": ["Finish"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
            ),
            make_tool_response("finish", {"summary": "Checked."}, call_id="c2"),
        ]
    )
    monkeypatch.setattr("miniagent.cli.LLMClient", lambda _cfg: fake_llm)

    code = main(["--repo", str(repo), "--task", "check repo", "--max-steps", "5"])
    captured = capsys.readouterr()

    assert code == 3
    assert "working tree clean" in captured.out
    assert "Max steps: 5" in captured.out
    assert "NO_CHANGE" in captured.out
    assert "Verification: no_new_failures" in captured.out
    assert (run_dir / "log.jsonl").is_file()
    assert (run_dir / "summary.md").is_file()
    assert (run_dir / "console.txt").is_file()
    console_text = (run_dir / "console.txt").read_text(encoding="utf-8")
    assert "Task:" in console_text
    assert "NO_CHANGE" in console_text


def test_non_ping_stalled_returns_exit_code_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.make_sample_repo import make_sample_repo
    from tests.fakes import FakeLLM, make_text_response

    repo = tmp_path / "repo"
    make_sample_repo(repo)
    run_dir = tmp_path / "runs" / "r2"

    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("miniagent.cli.default_run_dir", lambda: run_dir)

    fake_llm = FakeLLM([make_text_response("one"), make_text_response("two")])
    monkeypatch.setattr("miniagent.cli.LLMClient", lambda _cfg: fake_llm)

    code = main(["--repo", str(repo), "--task", "stall"])
    captured = capsys.readouterr()

    assert code == 3
    assert "NO_CHANGE" in captured.out


def test_cli_verified_returns_0_and_failed_returns_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.make_sample_repo import make_sample_repo
    from tests.fakes import FakeLLM, make_tool_response

    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    # VERIFIED -> exit 0
    repo1 = tmp_path / "repo_ok"
    make_sample_repo(repo1)
    run_dir1 = tmp_path / "runs" / "ok"
    monkeypatch.setattr("miniagent.cli.default_run_dir", lambda: run_dir1)
    monkeypatch.setattr(
        "miniagent.cli.LLMClient",
        lambda _cfg: FakeLLM(
            [
                make_tool_response(
                    "submit_plan",
                    {
                        "summary": "Fix divide",
                        "files_to_change": ["mathutils/calc.py"],
                        "steps": ["Edit divide"],
                        "assumptions": [],
                        "check_command": "python -m pytest -q",
                    },
                    call_id="c1",
                ),
                make_tool_response(
                    "edit_file",
                    {
                        "path": "mathutils/calc.py",
                        "old_text": "return a / b",
                        "new_text": "if b == 0:\n        raise ValueError('zero')\n    return a / b",
                    },
                    call_id="c2",
                ),
                make_tool_response("finish", {"summary": "Fixed"}, call_id="c3"),
            ]
        ),
    )
    code_ok = main(["--repo", str(repo1), "--task", "fix divide"])
    out_ok = capsys.readouterr().out
    assert code_ok == 0
    assert "VERIFIED" in out_ok

    # FAILED -> exit 1 (max_repair_rounds=0 or 3 failed repairs; use Config max_repair_rounds=1 via monkeypatch or 3 finishes)
    repo2 = tmp_path / "repo_fail"
    make_sample_repo(repo2)
    run_dir2 = tmp_path / "runs" / "fail"
    monkeypatch.setattr("miniagent.cli.default_run_dir", lambda: run_dir2)
    monkeypatch.setattr(
        "miniagent.cli.LLMClient",
        lambda _cfg: FakeLLM(
            [
                make_tool_response(
                    "submit_plan",
                    {
                        "summary": "Break divide",
                        "files_to_change": ["mathutils/calc.py"],
                        "steps": ["Edit divide"],
                        "assumptions": [],
                        "check_command": "python -m pytest -q",
                    },
                    call_id="c1",
                ),
                make_tool_response(
                    "edit_file",
                    {
                        "path": "mathutils/calc.py",
                        "old_text": "return a / b",
                        "new_text": "return a + b",
                    },
                    call_id="c2",
                ),
                make_tool_response("finish", {"summary": "f0"}, call_id="f0"),
                make_tool_response("finish", {"summary": "f1"}, call_id="f1"),
                make_tool_response("finish", {"summary": "f2"}, call_id="f2"),
                make_tool_response("finish", {"summary": "f3"}, call_id="f3"),
            ]
        ),
    )
    code_fail = main(["--repo", str(repo2), "--task", "break divide"])
    out_fail = capsys.readouterr().out
    assert code_fail == 1
    assert "FAILED" in out_fail


def test_missing_api_key_in_non_ping_exits_with_code_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MINIAGENT_PROVIDER", raising=False)
    code = main(["--repo", str(tmp_path), "--task", "fix bug"])
    assert code == 2


def test_non_git_repo_exits_with_code_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    code = main(["--repo", str(tmp_path), "--task", "fix bug"])
    captured = capsys.readouterr()

    assert code == 2
    assert "Error:" in captured.out


def test_cli_provider_groq_uses_default_groq_model_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("MINIAGENT_PROVIDER", "gemini")
    monkeypatch.setenv("MINIAGENT_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MINIAGENT_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")

    seen_cfgs: list[Config] = []

    class FakeClient:
        def __init__(self, cfg: Config) -> None:
            seen_cfgs.append(cfg)

        def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
            return LLMResponse(
                text="pong",
                tool_calls=[],
                provider=seen_cfgs[-1].provider,
                model=seen_cfgs[-1].model,
            )

    monkeypatch.setattr("miniagent.cli.LLMClient", FakeClient)

    code = main(["--repo", str(tmp_path), "--ping", "--provider", "groq"])
    captured = capsys.readouterr()

    assert code == 0
    assert len(seen_cfgs) == 1
    assert seen_cfgs[0].provider == "groq"
    assert seen_cfgs[0].model == DEFAULT_GROQ_MODEL
    assert seen_cfgs[0].fallback_provider == "gemini"
    assert seen_cfgs[0].fallback_model == DEFAULT_GEMINI_MODEL
    assert DEFAULT_GROQ_MODEL in captured.out


def test_cli_non_ping_provider_groq_ignores_mismatched_env_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.make_sample_repo import make_sample_repo
    from tests.fakes import FakeLLM, make_tool_response

    repo = tmp_path / "repo"
    make_sample_repo(repo)
    run_dir = tmp_path / "runs" / "r_groq"

    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("MINIAGENT_PROVIDER", "gemini")
    monkeypatch.setenv("MINIAGENT_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setattr("miniagent.cli.default_run_dir", lambda: run_dir)

    fake_llm = FakeLLM(
        [
            make_tool_response(
                "submit_plan",
                {
                    "summary": "Check",
                    "files_to_change": [],
                    "steps": ["Finish"],
                    "assumptions": [],
                    "check_command": "python -m pytest -q",
                },
                call_id="c1",
                provider="groq",
                model=DEFAULT_GROQ_MODEL,
            ),
            make_tool_response(
                "finish",
                {"summary": "Done"},
                call_id="c2",
                provider="groq",
                model=DEFAULT_GROQ_MODEL,
            ),
        ]
    )
    monkeypatch.setattr("miniagent.cli.LLMClient", lambda _cfg: fake_llm)

    code = main(["--repo", str(repo), "--task", "fix bug", "--provider", "groq"])
    captured = capsys.readouterr()

    assert code == 3
    assert "groq" in captured.out
    assert DEFAULT_GROQ_MODEL in captured.out
    assert "gemini-3.8-flash" not in captured.out


def test_preflight_report_shows_generated_files_ignored(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "mod.pyc").write_bytes(b"\x00")
    (tmp_path / "extra.pyo").write_bytes(b"\x00")

    from rich.console import Console
    from miniagent.cli import _print_preflight_report
    from miniagent.preflight import run_preflight

    preflight = run_preflight(tmp_path, Config(provider="gemini", model="gemini-3.8-flash", api_key=""))
    _print_preflight_report(Console(), preflight)
    captured = capsys.readouterr()

    assert "2 generated files ignored" in captured.out
    assert "__pycache__/mod.pyc" not in captured.out
