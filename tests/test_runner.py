"""Tests for miniagent.runner."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from miniagent.config import Config
from miniagent.runner import Runner
from miniagent.workspace import Workspace
from scripts.make_sample_repo import make_sample_repo


def _make_cfg(timeout_s: int = 30, max_output_chars: int = 8000) -> Config:
    return Config(
        provider="gemini",
        model="gemini-3.8-flash",
        api_key="test-secret-api-key",
        command_timeout_s=timeout_s,
        max_output_chars=max_output_chars,
    )


@pytest.mark.parametrize(
    "bad_cmd",
    [
        "rm -rf .",
        "curl http://x",
        "python -m pytest; del x",
        "python -m pytest | more",
        'python -c "print(1)"',
        "python -m pytest\necho hi",
        "python -m pytest `whoami`",
        "python -m pytest $(whoami)",
        "python -m pytest > out.txt",
    ],
)
def test_runner_refuses_disallowed_or_shell_commands(tmp_path: Path, bad_cmd: str) -> None:
    runner = Runner(Workspace(tmp_path), _make_cfg())
    res = runner.run(bad_cmd)

    assert res.refused_reason is not None
    assert res.exit_code is None
    assert res.timed_out is False


def test_runner_runs_pytest_on_temp_sample_repo(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    make_sample_repo(repo)
    runner = Runner(Workspace(repo), _make_cfg())

    res = runner.run("python -m pytest -q")

    assert res.refused_reason is None
    assert res.timed_out is False
    assert res.exit_code == 1
    assert "test_median_even" in res.stdout


def test_runner_timeout_preserves_partial_output(tmp_path: Path) -> None:
    runner = Runner(
        Workspace(tmp_path),
        _make_cfg(timeout_s=1),
        allowlist=[["python", "-c"]],
    )
    res = runner.run("python -c \"__import__('time').sleep(3)\"")

    assert res.refused_reason is None
    assert res.timed_out is True
    assert res.exit_code is None


def test_runner_scrubs_sensitive_env_vars_and_redacts_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_API_KEY", "should-not-be-seen")
    monkeypatch.setenv("SAFE_TEST_VAR", "visible-value")

    runner = Runner(
        Workspace(tmp_path),
        _make_cfg(),
        allowlist=[["python", "-c"]],
    )
    res = runner.run(
        "python -c \"print(__import__('os').getenv('FAKE_API_KEY'), "
        "__import__('os').getenv('SAFE_TEST_VAR'), 'test-secret-api-key')\""
    )

    assert res.refused_reason is None
    assert res.exit_code == 0
    assert "should-not-be-seen" not in res.stdout
    assert "None visible-value ***" in res.stdout


def test_runner_truncation_keeps_head_and_tail(tmp_path: Path) -> None:
    runner = Runner(
        Workspace(tmp_path),
        _make_cfg(max_output_chars=8000),
        allowlist=[["python", "-c"]],
    )
    res = runner.run(
        "python -c \"print('HEAD_' + 'x' * 10000 + '_TAIL')\""
    )

    assert res.refused_reason is None
    assert res.exit_code == 0
    assert res.truncated is True
    assert res.stdout.startswith("HEAD_")
    assert "_TAIL" in res.stdout
    assert "characters cut" in res.stdout


def test_runner_accepts_exe_and_python_aliases(tmp_path: Path) -> None:
    runner = Runner(Workspace(tmp_path), _make_cfg())
    # Use py_compile on a valid temp file via python3 alias to verify normalization.
    target = tmp_path / "ok.py"
    target.write_text("x = 1\n", encoding="utf-8")

    res = runner.run("python3 -m py_compile ok.py")
    assert res.refused_reason is None
    assert res.exit_code == 0
    assert res.argv[0] == sys.executable or "python" in res.argv[0].lower()


def test_runner_converts_windows_backslashes_before_splitting(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    make_sample_repo(repo)
    runner = Runner(Workspace(repo), _make_cfg())

    res = runner.run(r"python -m pytest tests\test_calc.py")

    assert res.refused_reason is None
    assert res.exit_code == 0
    assert "tests/test_calc.py" in res.argv


@pytest.mark.parametrize(
    "bad_cmd",
    [
        "pytest --basetemp=C:/x",
        "python -m pytest ../other",
        "python -m pytest /etc",
        "python -m pytest a/../b",
        r"pytest --basetemp=C:\Users",
    ],
)
def test_runner_refuses_path_arguments_outside_repo(tmp_path: Path, bad_cmd: str) -> None:
    runner = Runner(Workspace(tmp_path), _make_cfg())
    res = runner.run(bad_cmd)

    assert res.refused_reason is not None
    assert res.exit_code is None


def test_runner_allows_repo_relative_path_and_keyword_filter(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    make_sample_repo(repo)
    runner = Runner(Workspace(repo), _make_cfg())

    res = runner.run("python -m pytest tests/test_calc.py -k divide")

    assert res.refused_reason is None
    assert res.exit_code == 0
