"""Check that no tracked files contain API keys and .env is not tracked."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from miniagent.workspace import is_text_file

if shutil.which("git") is None:
    pytest.skip("git executable is not installed", allow_module_level=True)

REPO_ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Gemini API key", re.compile(r"AIza[0-9A-Za-z_-]{30,}")),
    ("Groq API key", re.compile(r"gsk_[0-9A-Za-z]{20,}")),
)


def _tracked_files() -> list[str]:
    res = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    raw = res.stdout.decode("utf-8", errors="replace")
    return [entry for entry in raw.split("\x00") if entry]


def test_dotenv_is_not_tracked() -> None:
    tracked = _tracked_files()
    assert ".env" not in tracked


def test_no_api_keys_in_tracked_files() -> None:
    findings: list[str] = []
    for rel_path in _tracked_files():
        full_path = REPO_ROOT / rel_path
        if not is_text_file(full_path):
            continue
        content = full_path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(content):
                findings.append(f"{rel_path}: matched {label}")

    assert not findings, "Potential secret(s) found in tracked files:\n" + "\n".join(findings)
