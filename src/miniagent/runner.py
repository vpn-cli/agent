"""Safe allowlisted command runner with env scrubbing, timeout, and truncation."""

from __future__ import annotations

import os
import posixpath
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Sequence

from miniagent.config import Config, redact
from miniagent.workspace import Workspace

DEFAULT_ALLOWLIST: tuple[tuple[str, ...], ...] = (
    ("python", "-m", "pytest"),
    ("pytest",),
    ("python", "-m", "unittest"),
    ("python", "-m", "py_compile"),
    ("npm", "test"),
    ("npm", "run", "test"),
    ("go", "test"),
    ("cargo", "test"),
    ("ruff", "check"),
    ("mypy",),
)

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (";", "|", "&", ">", "<", "`", "$(", "\n", "\r")
_SENSITIVE_ENV_PARTS: tuple[str, ...] = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
_HEAD_CHARS = 2000


@dataclass
class CommandResult:
    """Structured outcome of a runner command execution or refusal."""

    command: str
    argv: list[str]
    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool
    truncated: bool
    refused_reason: str | None
    origin: str = "agent"


def _normalize_token(token: str) -> str:
    """Normalize a command token by stripping .exe and mapping python3/py to python."""
    lower = token.lower()
    if lower.endswith(".exe"):
        lower = lower[:-4]
    if lower in ("python3", "py"):
        return "python"
    return lower


def _scrubbed_env() -> dict[str, str]:
    """Return a copy of os.environ without sensitive credential variables."""
    return {
        key: value
        for key, value in os.environ.items()
        if not any(part in key.upper() for part in _SENSITIVE_ENV_PARTS)
    }


def _coerce_output(value: str | bytes | None) -> str:
    """Decode subprocess output bytes/str/None safely to a str."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _truncate_output(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text keeping head and tail, returning (text, was_truncated)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    if max_chars >= 8000:
        head_len = _HEAD_CHARS
        tail_len = max_chars - head_len
    else:
        head_len = max_chars // 4
        tail_len = max_chars - head_len

    cut = len(text) - head_len - tail_len
    if cut <= 0:
        return text, False
    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    marker = f"\n... [{cut} characters cut] ...\n"
    return f"{head}{marker}{tail}", True


def _is_unsafe_path_value(value: str) -> bool:
    """Return True if value is an absolute path, has a drive letter, or contains a '..' segment."""
    if not value:
        return False
    if os.path.isabs(value) or posixpath.isabs(value):
        return True
    if len(value) >= 2 and value[0].isalpha() and value[1] == ":":
        return True
    return ".." in value.replace("\\", "/").split("/")


class Runner:
    """Execute allowlisted verification commands inside a Workspace."""

    def __init__(
        self,
        workspace: Workspace,
        cfg: Config,
        allowlist: Sequence[Sequence[str]] = DEFAULT_ALLOWLIST,
    ) -> None:
        self.workspace = workspace
        self.cfg = cfg
        self.allowlist: tuple[tuple[str, ...], ...] = tuple(
            tuple(prefix) for prefix in allowlist
        )

    def _matched_prefix_len(self, argv: list[str]) -> int | None:
        """Return the length of the longest matching allowlist prefix, or None."""
        norm_argv = [_normalize_token(tok) for tok in argv]
        best: int | None = None
        for prefix in self.allowlist:
            norm_prefix = [_normalize_token(tok) for tok in prefix]
            if len(norm_argv) >= len(norm_prefix) and norm_argv[: len(norm_prefix)] == norm_prefix:
                if best is None or len(norm_prefix) > best:
                    best = len(norm_prefix)
        return best

    def _is_allowlisted(self, argv: list[str]) -> bool:
        """Return True if argv starts with any configured allowlist prefix."""
        return self._matched_prefix_len(argv) is not None

    def _resolve_python(self) -> str:
        """Return the target repo's venv python if present, otherwise sys.executable."""
        for env_dir in (".venv", "venv"):
            if os.name == "nt":
                candidate = self.workspace.root / env_dir / "Scripts" / "python.exe"
            else:
                candidate = self.workspace.root / env_dir / "bin" / "python"
            if candidate.is_file():
                return str(candidate)
        return sys.executable

    def _refused(self, command: str, argv: list[str], reason: str) -> CommandResult:
        """Build a refused CommandResult with secrets redacted."""
        return CommandResult(
            command=redact(command, self.cfg),
            argv=[redact(arg, self.cfg) for arg in argv],
            exit_code=None,
            stdout="",
            stderr="",
            duration_s=0.0,
            timed_out=False,
            truncated=False,
            refused_reason=redact(reason, self.cfg),
        )

    def run(self, command: str) -> CommandResult:
        """Validate and execute command in workspace.root; never raises on bad commands."""
        if not isinstance(command, str) or not command.strip():
            return self._refused(str(command), [], "Command must be a non-empty string.")

        for forbidden in _FORBIDDEN_SUBSTRINGS:
            if forbidden in command:
                label = "newline" if forbidden in ("\n", "\r") else repr(forbidden)
                return self._refused(command, [], f"Forbidden shell syntax {label} in command.")

        try:
            argv = shlex.split(command.replace("\\", "/"))
        except ValueError as exc:
            return self._refused(command, [], f"Invalid command syntax: {exc}")

        if not argv:
            return self._refused(command, [], "Command is empty.")

        prefix_len = self._matched_prefix_len(argv)
        if prefix_len is None:
            return self._refused(command, argv, f"Command is not allowlisted: {argv[0]!r}")

        for arg in argv[prefix_len:]:
            check_val = arg.split("=", 1)[1] if arg.startswith("--") and "=" in arg else arg
            if _is_unsafe_path_value(check_val):
                return self._refused(
                    command,
                    argv,
                    f"Command argument points outside repository: {arg!r}",
                )

        exec_argv = list(argv)
        if _normalize_token(exec_argv[0]) == "python":
            exec_argv[0] = self._resolve_python()

        started = time.monotonic()
        timed_out = False
        exit_code: int | None = None

        try:
            completed = subprocess.run(
                exec_argv,
                cwd=self.workspace.root,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.cfg.command_timeout_s,
                env=_scrubbed_env(),
            )
            raw_stdout = completed.stdout or ""
            raw_stderr = completed.stderr or ""
            exit_code = completed.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            raw_stdout = _coerce_output(exc.stdout)
            raw_stderr = _coerce_output(exc.stderr)
        except OSError as exc:
            return self._refused(command, exec_argv, f"Failed to start command: {exc}")

        duration_s = time.monotonic() - started
        redacted_stdout = redact(raw_stdout, self.cfg)
        redacted_stderr = redact(raw_stderr, self.cfg)

        stdout, stdout_trunc = _truncate_output(redacted_stdout, self.cfg.max_output_chars)
        stderr, stderr_trunc = _truncate_output(redacted_stderr, self.cfg.max_output_chars)

        return CommandResult(
            command=redact(command, self.cfg),
            argv=[redact(arg, self.cfg) for arg in exec_argv],
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration_s,
            timed_out=timed_out,
            truncated=stdout_trunc or stderr_trunc,
            refused_reason=None,
        )
