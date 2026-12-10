"""Create an isolated git repository copy of the sample target repo."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def make_sample_repo(dest: Path) -> None:
    """Copy the sample repo template to dest and initialize a git repository."""
    template_dir = Path(__file__).resolve().parent.parent / "examples" / "sample_repo_template"
    if not template_dir.is_dir():
        raise FileNotFoundError(f"Template directory not found: {template_dir}")

    if dest.exists():
        if not dest.is_dir():
            raise ValueError(f"Destination exists and is not a directory: {dest}")
        if any(dest.iterdir()):
            raise ValueError(f"Destination directory is not empty: {dest}")

    shutil.copytree(
        template_dir,
        dest,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
    )

    subprocess.run(["git", "-c", "core.autocrlf=false", "init", "-q"], cwd=dest, check=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "add", "-A"], cwd=dest, check=True)
    subprocess.run(
        ["git", "-c", "core.autocrlf=false", "commit", "-q", "-m", "initial"],
        cwd=dest,
        check=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for creating a practice target repository."""
    parser = argparse.ArgumentParser(
        description="Copy examples/sample_repo_template to DEST and initialize git."
    )
    parser.add_argument("dest", help="Destination directory path.")
    args = parser.parse_args(argv)

    dest = Path(args.dest)
    try:
        make_sample_repo(dest)
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Created sample git repository at {dest.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
