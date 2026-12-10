"""Safe workspace path jail and file filtering helpers."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
    }
)

MAX_TEXT_FILE_BYTES = 200 * 1024
TEXT_SNIFF_BYTES = 8 * 1024


class WorkspaceError(Exception):
    """Raised when a path escapes the workspace or targets a forbidden file."""


def is_ignored_dir(name: str) -> bool:
    """Return True if a directory name should be skipped during traversal."""
    return name in IGNORED_DIRS or name.endswith(".egg-info")


def _is_secret_name(name: str) -> bool:
    """Return True if a filename matches a sensitive secret pattern."""
    lower = name.lower()
    if lower == ".env":
        return True
    if lower.startswith(".env.") and lower != ".env.example":
        return True
    if lower.endswith(".pem") or lower.endswith(".key"):
        return True
    if lower.startswith("id_rsa") or lower.startswith("id_ed25519"):
        return True
    if lower == "credentials.json":
        return True
    return False


def is_text_file(path: Path) -> bool:
    """Return True if path is a regular file <= 200 KB with no NUL byte in the first 8 KB."""
    try:
        if not path.is_file():
            return False
        if path.stat().st_size > MAX_TEXT_FILE_BYTES:
            return False
        with path.open("rb") as handle:
            chunk = handle.read(TEXT_SNIFF_BYTES)
    except OSError:
        return False
    return b"\x00" not in chunk


class Workspace:
    """Path jail confining all file access to a validated root directory."""

    def __init__(self, root: str | Path) -> None:
        try:
            resolved_root = Path(root).resolve(strict=True)
        except OSError as exc:
            raise WorkspaceError(f"Workspace root does not exist: {root}") from exc
        if not resolved_root.is_dir():
            raise WorkspaceError(f"Workspace root is not a directory: {root}")
        self.root: Path = resolved_root
        self._norm_root: Path = Path(os.path.normcase(str(resolved_root)))

    def resolve(self, path: str) -> Path:
        """Resolve a relative or in-workspace absolute path, refusing escapes and secrets."""
        if not isinstance(path, str) or not path.strip():
            raise WorkspaceError("Path must be a non-empty string.")
        if "\x00" in path:
            raise WorkspaceError("Path contains NUL byte.")

        candidate = self.root / path
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"Cannot resolve path {path!r}: {exc}") from exc

        norm_resolved = Path(os.path.normcase(str(resolved)))
        if not norm_resolved.is_relative_to(self._norm_root):
            raise WorkspaceError(f"Path escapes workspace root: {path!r}")

        rel_parts = resolved.parts[len(self.root.parts) :]
        for part in rel_parts:
            if part.lower() == ".git":
                raise WorkspaceError(f"Access to .git is forbidden: {path!r}")
            if _is_secret_name(part):
                raise WorkspaceError(f"Access to secret file is forbidden: {path!r}")

        return resolved

    def rel(self, path: Path) -> str:
        """Return path relative to workspace root using forward slashes."""
        resolved = path.resolve(strict=False)
        norm_resolved = Path(os.path.normcase(str(resolved)))
        if not norm_resolved.is_relative_to(self._norm_root):
            raise WorkspaceError(f"Path is outside workspace root: {path}")

        rel_parts = resolved.parts[len(self.root.parts) :]
        if not rel_parts:
            return "."
        return PurePosixPath(*rel_parts).as_posix()
