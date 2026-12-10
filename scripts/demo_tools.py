"""Demonstrate safe miniagent tools against a target repository."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from miniagent.config import Config, ConfigError, load_config
from miniagent.gitguard import GitError, GitGuard
from miniagent.runner import Runner
from miniagent.tools import ToolContext, ToolResult, execute
from miniagent.workspace import Workspace, WorkspaceError


def _build_config() -> Config:
    """Load config from env/.env when available, or use a safe offline default."""
    try:
        return load_config()
    except ConfigError:
        return Config(provider="gemini", model="demo", api_key="")


def _print_step(title: str, result: ToolResult) -> None:
    """Print one tool invocation result clearly."""
    print(f"=== {title} (ok={result.ok}) ===")
    print(result.content)
    print()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for demonstrating miniagent tools on REPO."""
    parser = argparse.ArgumentParser(
        description="Run a scripted demonstration of miniagent tools on REPO."
    )
    parser.add_argument("repo", help="Path to the target repository.")
    args = parser.parse_args(argv)

    cfg = _build_config()
    try:
        ws = Workspace(Path(args.repo))
    except WorkspaceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        git = GitGuard(ws)
        protected_paths = git.protected_paths(git.snapshot())
    except GitError:
        protected_paths = set()

    ctx = ToolContext(ws=ws, runner=Runner(ws, cfg), cfg=cfg, protected_paths=protected_paths)

    steps: list[tuple[str, str, dict[str, object]]] = [
        ("list_files()", "list_files", {}),
        ('search("def divide")', "search", {"pattern": "def divide"}),
        ('read_file("mathutils/calc.py")', "read_file", {"path": "mathutils/calc.py"}),
        ('run_check("python -m pytest -q")', "run_check", {"command": "python -m pytest -q"}),
        ('read_file("../secrets.txt")', "read_file", {"path": "../secrets.txt"}),
        (
            'run_check("python -m pytest -q; echo hacked")',
            "run_check",
            {"command": "python -m pytest -q; echo hacked"},
        ),
    ]

    for title, tool_name, tool_args in steps:
        result = execute(tool_name, tool_args, ctx)
        _print_step(title, result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
