"""Lightweight project language, test command, and instruction-file detection."""

from __future__ import annotations

import configparser
import json
import re
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from miniagent.workspace import Workspace, WorkspaceError, is_ignored_dir

_EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".rb": "Ruby",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++",
    ".cs": "C#",
    ".php": "PHP",
    ".sh": "Shell",
    ".bash": "Shell",
}

_NPM_DEFAULT_TEST = 'echo "Error: no test specified" && exit 1'
_MAKEFILE_TEST_RE = re.compile(r"^test\s*:")


@dataclass
class ProjectInfo:
    """Detected repository metadata used to configure verification and context."""

    languages: list[str] = field(default_factory=list)
    test_command: str | None = None
    evidence: list[str] = field(default_factory=list)
    instruction_files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _walk_repo(ws: Workspace, root: Path) -> list[Path]:
    """Walk non-ignored files inside ws without following escapes or secrets."""
    collected: list[Path] = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return collected

    for entry in entries:
        is_dir = entry.is_dir()
        if is_dir and is_ignored_dir(entry.name):
            continue
        try:
            resolved = ws.resolve(str(entry))
        except WorkspaceError:
            continue
        if is_dir:
            collected.extend(_walk_repo(ws, resolved))
        elif resolved.is_file():
            collected.append(resolved)
    return collected


def _has_ini_pytest_section(path: Path) -> str | None:
    """Return the matching pytest section name in setup.cfg or tox.ini, if present."""
    parser = configparser.ConfigParser()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        parser.read_string(text)
    except (OSError, configparser.Error):
        return None
    for section in ("pytest", "tool:pytest"):
        if parser.has_section(section):
            return section
    return None


def _has_pyproject_pytest(path: Path) -> bool:
    """Return True if pyproject.toml defines [tool.pytest.ini_options]."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return False
    pytest_cfg = tool.get("pytest")
    return isinstance(pytest_cfg, dict) and "ini_options" in pytest_cfg


def _has_real_npm_test_script(path: Path) -> tuple[bool, bool]:
    """Return (has_real_test_script, had_default_placeholder) for package.json."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return False, False
    if not isinstance(data, dict):
        return False, False
    scripts = data.get("scripts")
    if not isinstance(scripts, dict):
        return False, False
    test_script = scripts.get("test")
    if not isinstance(test_script, str) or not test_script.strip():
        return False, False
    normalized = " ".join(test_script.split())
    if normalized == _NPM_DEFAULT_TEST or "Error: no test specified" in test_script:
        return False, True
    return True, False


def _collect_instruction_files(ws: Workspace) -> list[str]:
    """Collect README/CONTRIBUTING/agent instruction files and up to 5 docs/*.md files."""
    found: list[str] = []
    seen: set[str] = set()

    def _add_if_safe(candidate: Path) -> None:
        if not candidate.is_file():
            return
        try:
            resolved = ws.resolve(str(candidate))
        except WorkspaceError:
            return
        rel_path = ws.rel(resolved)
        if rel_path not in seen:
            seen.add(rel_path)
            found.append(rel_path)

    try:
        root_entries = sorted(ws.root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        root_entries = []

    for entry in root_entries:
        if not entry.is_file():
            continue
        upper = entry.name.upper()
        if upper.startswith("README") or upper.startswith("CONTRIBUTING"):
            _add_if_safe(entry)
        elif entry.name in ("AGENTS.md", "CLAUDE.md"):
            _add_if_safe(entry)

    _add_if_safe(ws.root / ".github" / "copilot-instructions.md")

    docs_dir = ws.root / "docs"
    if docs_dir.is_dir():
        try:
            docs_entries = sorted(docs_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            docs_entries = []
        added_docs = 0
        for entry in docs_entries:
            if entry.is_file() and entry.suffix.lower() == ".md":
                before = len(found)
                _add_if_safe(entry)
                if len(found) > before:
                    added_docs += 1
                    if added_docs >= 5:
                        break

    return found


def detect(ws: Workspace | Path | str) -> ProjectInfo:
    """Inspect a repository and return detected languages, test command, and docs."""
    workspace = ws if isinstance(ws, Workspace) else Workspace(ws)
    files = _walk_repo(workspace, workspace.root)

    lang_counts: Counter[str] = Counter()
    python_test_files: list[str] = []
    for file_path in files:
        lang = _EXTENSION_LANGUAGES.get(file_path.suffix.lower())
        if lang:
            lang_counts[lang] += 1
        name = file_path.name
        if (name.startswith("test_") and name.endswith(".py")) or name.endswith("_test.py"):
            python_test_files.append(workspace.rel(file_path))

    languages = [
        lang for lang, _count in sorted(lang_counts.items(), key=lambda item: (-item[1], item[0]))
    ]

    test_command: str | None = None
    evidence: list[str] = []
    notes: list[str] = []

    # 1. Python
    py_evidence: list[str] = []
    if (workspace.root / "pytest.ini").is_file():
        py_evidence.append("pytest.ini found")
    pyproject_path = workspace.root / "pyproject.toml"
    if pyproject_path.is_file() and _has_pyproject_pytest(pyproject_path):
        py_evidence.append("pyproject.toml has [tool.pytest.ini_options]")
    for ini_name in ("setup.cfg", "tox.ini"):
        ini_path = workspace.root / ini_name
        if ini_path.is_file():
            section = _has_ini_pytest_section(ini_path)
            if section is not None:
                py_evidence.append(f"{ini_name} has [{section}]")
    if python_test_files:
        py_evidence.append(f"Python test file found ({python_test_files[0]})")

    if py_evidence:
        test_command = "python -m pytest -q"
        evidence.extend(py_evidence)
    else:
        # 2. Node
        pkg_path = workspace.root / "package.json"
        if pkg_path.is_file():
            has_npm_test, is_placeholder = _has_real_npm_test_script(pkg_path)
            if has_npm_test:
                test_command = "npm test"
                evidence.append("package.json defines scripts.test")
            elif is_placeholder:
                notes.append("package.json only contains npm's default placeholder test script.")

        # 3. Go
        if test_command is None and (workspace.root / "go.mod").is_file():
            test_command = "go test ./..."
            evidence.append("go.mod found")

        # 4. Rust
        if test_command is None and (workspace.root / "Cargo.toml").is_file():
            test_command = "cargo test"
            evidence.append("Cargo.toml found")

    for makefile_name in ("Makefile", "makefile"):
        mk_path = workspace.root / makefile_name
        if mk_path.is_file():
            try:
                lines = mk_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                lines = []
            if any(_MAKEFILE_TEST_RE.match(line) for line in lines):
                notes.append(f"{makefile_name} defines a 'test:' target, but make is not allowlisted.")
                break

    if test_command is None:
        notes.append("No supported test command was found.")

    instruction_files = _collect_instruction_files(workspace)
    return ProjectInfo(
        languages=languages,
        test_command=test_command,
        evidence=evidence,
        instruction_files=instruction_files,
        notes=notes,
    )
