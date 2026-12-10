"""Export a miniagent run directory to a clean submission or example folder."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

ARTIFACT_FILES: tuple[str, ...] = (
    "console.txt",
    "log.jsonl",
    "summary.md",
    "changes.patch",
)


def _read_run_metadata(log_path: Path) -> tuple[str, str, str]:
    """Extract (task, status, date) from log.jsonl events."""
    task = "(unknown)"
    status = "(unknown)"
    date = "(unknown)"

    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        event: dict[str, Any] = json.loads(line)
        kind = event.get("kind")
        data = event.get("data") or {}
        timestamp = str(event.get("timestamp") or "")
        if kind == "run_start":
            if data.get("task"):
                task = str(data["task"])
            if timestamp:
                date = timestamp.split("T", 1)[0]
        elif kind == "run_end":
            if data.get("status"):
                status = str(data["status"])
            if date == "(unknown)" and timestamp:
                date = timestamp.split("T", 1)[0]

    return task, status, date


def export_run(run_dir: Path, dest: Path) -> list[str]:
    """Copy run artifacts from run_dir into dest and write dest/README.md."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    log_path = run_dir / "log.jsonl"
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing log.jsonl in {run_dir}")

    task, status, date = _read_run_metadata(log_path)
    dest.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for name in ARTIFACT_FILES:
        src = run_dir / name
        if src.is_file():
            shutil.copy2(src, dest / name)
            copied.append(name)

    readme_lines = [
        "# Exported Run",
        "",
        f"- **Task:** {task}",
        f"- **Status:** {status}",
        f"- **Date:** {date}",
        "",
        "## Files",
        "",
    ]
    for name in copied:
        readme_lines.append(f"- `{name}`")

    (dest / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    return copied


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for exporting a run directory."""
    parser = argparse.ArgumentParser(
        description="Copy run artifacts (console.txt, log.jsonl, summary.md, changes.patch) into DEST."
    )
    parser.add_argument("run_dir", help="Source run directory (for example runs/20261210-120000).")
    parser.add_argument("dest", help="Destination directory.")
    args = parser.parse_args(argv)

    try:
        copied = export_run(Path(args.run_dir), Path(args.dest))
    except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Exported {', '.join(copied)} and README.md to {Path(args.dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
