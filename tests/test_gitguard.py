"""Tests for miniagent.gitguard."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from miniagent.gitguard import ALLOWED_GIT_SUBCOMMANDS, GitError, GitGuard

if shutil.which("git") is None:
    pytest.skip("git executable is not installed", allow_module_level=True)


def _run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "user.name=Test User", "-c", "user.email=test@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _init_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _run_git(repo, "init")
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "user_dirty.py").write_text("u = 1\n", encoding="utf-8")
    _run_git(repo, "add", "-A")
    _run_git(repo, "commit", "-m", "initial")
    return repo


def test_non_git_folder_raises_git_error(tmp_path: Path) -> None:
    guard = GitGuard(tmp_path)
    with pytest.raises(GitError):
        guard.ensure_repo()


def test_subdirectory_of_git_repo_raises_git_error(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    sub = repo / "sub"
    sub.mkdir()
    guard = GitGuard(sub)
    with pytest.raises(GitError):
        guard.ensure_repo()


def test_clean_repo_has_head_and_no_protected_paths(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    guard = GitGuard(repo)
    snap = guard.snapshot()

    assert snap.head is not None
    assert len(snap.head) >= 7
    assert snap.dirty == {}
    assert guard.protected_paths(snap) == set()


def test_unborn_repo_has_none_head(tmp_path: Path) -> None:
    repo = tmp_path / "empty_repo"
    repo.mkdir()
    _run_git(repo, "init")

    guard = GitGuard(repo)
    snap = guard.snapshot()
    assert snap.head is None
    assert snap.dirty == {}


def test_snapshot_protects_modified_staged_untracked_and_spaces(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")

    (repo / "user_dirty.py").write_text("u = 2\n", encoding="utf-8")
    (repo / "staged.py").write_text("s = 1\n", encoding="utf-8")
    _run_git(repo, "add", "staged.py")
    (repo / "untracked.txt").write_text("notes\n", encoding="utf-8")
    (repo / "my notes file.txt").write_text("with spaces\n", encoding="utf-8")

    guard = GitGuard(repo)
    snap = guard.snapshot()
    protected = guard.protected_paths(snap)

    assert "user_dirty.py" in protected
    assert "staged.py" in protected
    assert "untracked.txt" in protected
    assert "my notes file.txt" in protected
    assert snap.dirty["untracked.txt"] == "??"


def test_snapshot_handles_rename_with_z(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    _run_git(repo, "mv", "tracked.py", "renamed file.py")
    (repo / "after.txt").write_text("ok\n", encoding="utf-8")

    guard = GitGuard(repo)
    snap = guard.snapshot()
    assert "renamed file.py" in snap.dirty
    assert "after.txt" in snap.dirty


def test_diff_for_includes_agent_changes_only(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    # Pre-existing user modification
    (repo / "user_dirty.py").write_text("u = 999\n", encoding="utf-8")
    # Agent tracked edit
    (repo / "tracked.py").write_text("x = 42\n", encoding="utf-8")
    # Agent created file
    (repo / "new_agent.py").write_text("a = 1\nb = 2\n", encoding="utf-8")

    guard = GitGuard(repo)
    diff = guard.diff_for(paths={"tracked.py", "new_agent.py"}, created={"new_agent.py"})

    assert "tracked.py" in diff
    assert "+x = 42" in diff
    assert "--- /dev/null" in diff
    assert "+++ b/new_agent.py" in diff
    assert "+a = 1" in diff
    assert "user_dirty.py" not in diff
    assert "999" not in diff

    patch_dest = tmp_path / "runs" / "changes.patch"
    guard.write_patch(diff, patch_dest)
    assert patch_dest.read_text(encoding="utf-8") == diff


def test_generated_files_stay_in_dirty_but_excluded_from_protected_paths(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "tracked.cpython-314.pyc").write_bytes(b"\x00pyc")
    (repo / "temp.pyo").write_bytes(b"\x00pyo")
    (repo / "Main.class").write_bytes(b"\x00cls")
    (repo / ".pytest_cache").mkdir()
    (repo / ".pytest_cache" / "README.md").write_text("cache\n", encoding="utf-8")
    (repo / "user_dirty.py").write_text("u = 2\n", encoding="utf-8")

    guard = GitGuard(repo)
    snap = guard.snapshot()

    assert "__pycache__/tracked.cpython-314.pyc" in snap.dirty
    assert "temp.pyo" in snap.dirty
    assert "Main.class" in snap.dirty
    assert ".pytest_cache/README.md" in snap.dirty
    assert "user_dirty.py" in snap.dirty

    protected = guard.protected_paths(snap)
    assert protected == {"user_dirty.py"}


@pytest.mark.parametrize(
    "subcmd",
    ["reset", "checkout", "stash", "clean", "commit", "add", "restore"],
)
def test_disallowed_git_subcommands_raise(tmp_path: Path, subcmd: str) -> None:
    repo = _init_repo(tmp_path / "repo")
    guard = GitGuard(repo)
    assert ALLOWED_GIT_SUBCOMMANDS == {"rev-parse", "status", "diff", "ls-files"}
    with pytest.raises(GitError):
        guard._git(subcmd)


def test_diff_numstat_for_tracked_and_created_files(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    # Pre-existing user modification must not appear
    (repo / "user_dirty.py").write_text("u = 999\n", encoding="utf-8")
    # Tracked modification: replace 1 line with 2 lines
    (repo / "tracked.py").write_text("x = 42\ny = 99\n", encoding="utf-8")
    # Created file: 3 lines
    (repo / "new_agent.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    guard = GitGuard(repo)
    numstat = guard.diff_numstat(paths={"tracked.py", "new_agent.py"}, created={"new_agent.py"})

    assert numstat == [
        ("new_agent.py", 3, 0),
        ("tracked.py", 2, 1),
    ]
    assert guard.diff_numstat(set(), set()) == []
