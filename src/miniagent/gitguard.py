"""Read-only git guard for protecting user work and generating scoped patches."""

from __future__ import annotations

import difflib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from miniagent.workspace import Workspace, is_ignored_dir

ALLOWED_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {"rev-parse", "status", "diff", "ls-files"}
)
_GENERATED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".class")


def is_generated_path(rel_path: str) -> bool:
    """Return True if rel_path is inside an ignored directory or is a compiled artifact."""
    norm = rel_path.replace("\\", "/")
    if norm.lower().endswith(_GENERATED_SUFFIXES):
        return True
    return any(part and is_ignored_dir(part) for part in norm.split("/"))


class GitError(Exception):
    """Raised when git validation fails or a disallowed git operation is attempted."""


@dataclass
class GitSnapshot:
    """Point-in-time snapshot of repository HEAD and dirty working-tree paths."""

    head: str | None
    dirty: dict[str, str]


class GitGuard:
    """Read-only git interface protecting pre-existing uncommitted work."""

    def __init__(self, workspace: Workspace | Path | str) -> None:
        if isinstance(workspace, Workspace):
            self.root: Path = workspace.root
        else:
            self.root = Path(workspace).resolve()

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        """Run an allowlisted read-only git subcommand inside self.root."""
        if not args or args[0] not in ALLOWED_GIT_SUBCOMMANDS:
            subcmd = args[0] if args else ""
            raise GitError(f"Disallowed git subcommand: {subcmd!r}")

        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=self.root,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            raise GitError(f"Failed to execute git: {exc}") from exc

        if check and completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise GitError(f"git {args[0]} failed: {detail}" if detail else f"git {args[0]} failed")

        return completed

    def ensure_repo(self) -> None:
        """Verify self.root is the top-level directory of a git repository."""
        res = self._git("rev-parse", "--show-toplevel", check=False)
        if res.returncode != 0:
            raise GitError(f"Not a git repository: {self.root}")

        toplevel_raw = res.stdout.strip()
        if not toplevel_raw:
            raise GitError(f"Not a git repository: {self.root}")

        toplevel = Path(toplevel_raw).resolve()
        if os.path.normcase(str(toplevel)) != os.path.normcase(str(self.root)):
            raise GitError(
                f"Workspace root {self.root} is not the git repository root ({toplevel})."
            )

    def snapshot(self) -> GitSnapshot:
        """Capture HEAD SHA (or None if unborn) and all dirty/untracked paths."""
        self.ensure_repo()

        head_res = self._git("rev-parse", "--verify", "HEAD", check=False)
        head = head_res.stdout.strip() if head_res.returncode == 0 and head_res.stdout.strip() else None

        status_res = self._git("status", "--porcelain=v1", "-z", "--untracked-files=all")
        dirty: dict[str, str] = {}
        entries = status_res.stdout.split("\x00")
        i = 0
        while i < len(entries):
            entry = entries[i]
            if not entry:
                i += 1
                continue
            if len(entry) < 4 or entry[2] != " ":
                i += 1
                continue
            xy = entry[:2]
            rel_path = entry[3:].replace("\\", "/")
            status = xy.strip() or xy
            dirty[rel_path] = status
            if "R" in xy or "C" in xy:
                i += 2
            else:
                i += 1

        return GitSnapshot(head=head, dirty=dirty)

    def protected_paths(self, snapshot: GitSnapshot) -> set[str]:
        """Return the set of dirty paths that the agent must not modify."""
        return {path for path in snapshot.dirty if not is_generated_path(path)}

    def diff_for(self, paths: set[str], created: set[str]) -> str:
        """Build a unified diff containing only the tracked edits and new files in paths/created."""
        norm_created = {p.replace("\\", "/") for p in created}
        norm_paths = {p.replace("\\", "/") for p in paths}
        tracked = sorted(p for p in norm_paths if p not in norm_created)
        untracked = sorted(norm_created)

        chunks: list[str] = []
        if tracked:
            diff_res = self._git("diff", "--", *tracked)
            if diff_res.stdout:
                chunk = diff_res.stdout
                if not chunk.endswith("\n"):
                    chunk += "\n"
                chunks.append(chunk)

        for rel_path in untracked:
            target = self.root / rel_path
            if not target.is_file():
                continue
            text = target.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines(keepends=True)
            diff_lines = list(
                difflib.unified_diff(
                    [],
                    lines,
                    fromfile="/dev/null",
                    tofile=f"b/{rel_path}",
                )
            )
            if diff_lines:
                chunk = "".join(diff_lines)
                if not chunk.endswith("\n"):
                    chunk += "\n"
                chunks.append(chunk)

        return "".join(chunks)

    def diff_numstat(self, paths: set[str], created: set[str]) -> list[tuple[str, int, int]]:
        """Return (path, added_lines, deleted_lines) for tracked edits and created files."""
        norm_created = {p.replace("\\", "/") for p in created}
        norm_paths = {p.replace("\\", "/") for p in paths}
        all_paths = norm_paths | norm_created
        if not all_paths:
            return []

        tracked = sorted(p for p in norm_paths if p not in norm_created)
        stats: dict[str, tuple[int, int]] = {}

        if tracked:
            res = self._git("diff", "--numstat", "--", *tracked)
            for line in res.stdout.splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t", 2)
                if len(parts) != 3:
                    continue
                added_s, deleted_s, raw_path = parts
                added = int(added_s) if added_s.isdigit() else 0
                deleted = int(deleted_s) if deleted_s.isdigit() else 0
                rel_path = raw_path.strip().strip('"').replace("\\", "/")
                stats[rel_path] = (added, deleted)

        for rel_path in sorted(norm_created):
            target = self.root / rel_path
            if target.is_file():
                text = target.read_text(encoding="utf-8", errors="replace")
                stats[rel_path] = (len(text.splitlines()), 0)
            else:
                stats[rel_path] = (0, 0)

        return [(p, *stats.get(p, (0, 0))) for p in sorted(all_paths)]

    def write_patch(self, diff: str, dest: Path) -> None:
        """Write a generated diff string to dest, creating parent directories if needed."""
        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(diff, encoding="utf-8")
