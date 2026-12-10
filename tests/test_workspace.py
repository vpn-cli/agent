"""Tests for miniagent.workspace."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from miniagent.workspace import (
    Workspace,
    WorkspaceError,
    is_ignored_dir,
    is_text_file,
)


def test_workspace_requires_existing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(WorkspaceError):
        Workspace(missing)

    file_path = tmp_path / "file.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(WorkspaceError):
        Workspace(file_path)


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.txt",
        ".git/config",
        ".env",
        "sub/.env.local",
        "keys/server.pem",
        "keys/private.key",
        "ssh/id_rsa",
        "ssh/id_ed25519.pub",
        "secrets/credentials.json",
    ],
)
def test_resolve_refuses_escape_git_and_secrets(tmp_path: Path, bad_path: str) -> None:
    ws = Workspace(tmp_path)
    with pytest.raises(WorkspaceError):
        ws.resolve(bad_path)


def test_resolve_refuses_absolute_path_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    ws = Workspace(root)
    with pytest.raises(WorkspaceError):
        ws.resolve(str(outside))


def test_resolve_allows_env_example_and_source_files(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")

    ws = Workspace(tmp_path)
    env_example = ws.resolve(".env.example")
    src_a = ws.resolve("src/a.py")

    assert ws.rel(env_example) == ".env.example"
    assert ws.rel(src_a) == "src/a.py"

    # Absolute path inside root is also allowed.
    assert ws.resolve(str(src_a)) == src_a


def test_resolve_handles_windows_case_differences(tmp_path: Path) -> None:
    sub = tmp_path / "Src"
    sub.mkdir()
    target = sub / "Module.py"
    target.write_text("pass\n", encoding="utf-8")

    ws = Workspace(tmp_path)
    alt_case = str(target).swapcase() if os.name == "nt" else str(target)
    resolved = ws.resolve(alt_case)
    assert ws.rel(resolved).lower() == "src/module.py"


def test_resolve_refuses_symlink_pointing_outside(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = root / "escape.txt"

    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"OS does not allow creating symlinks in tests: {exc}")

    ws = Workspace(root)
    with pytest.raises(WorkspaceError):
        ws.resolve("escape.txt")


def test_ignored_dirs_and_is_text_file(tmp_path: Path) -> None:
    assert is_ignored_dir(".git")
    assert is_ignored_dir("__pycache__")
    assert is_ignored_dir("miniagent.egg-info")
    assert not is_ignored_dir("src")

    text_file = tmp_path / "ok.txt"
    text_file.write_text("hello\n", encoding="utf-8")
    assert is_text_file(text_file)

    nul_file = tmp_path / "bin.dat"
    nul_file.write_bytes(b"abc\x00def")
    assert not is_text_file(nul_file)

    big_file = tmp_path / "big.txt"
    big_file.write_bytes(b"a" * (200 * 1024 + 1))
    assert not is_text_file(big_file)
