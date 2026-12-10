"""Tests for scripts.export_run."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.export_run import export_run


def test_export_run_copies_artifacts_and_writes_readme(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "20261210-160000"
    run_dir.mkdir(parents=True)
    (run_dir / "console.txt").write_text("console log\n", encoding="utf-8")
    (run_dir / "summary.md").write_text("## Task\n\nFix bug\n", encoding="utf-8")
    (run_dir / "changes.patch").write_text("--- a/a.py\n+++ b/a.py\n", encoding="utf-8")
    log_lines = [
        json.dumps(
            {
                "timestamp": "2026-12-10T10:30:00+00:00",
                "kind": "run_start",
                "data": {"task": "Fix divide bug"},
            }
        ),
        json.dumps(
            {
                "timestamp": "2026-12-10T10:31:00+00:00",
                "kind": "run_end",
                "data": {"status": "VERIFIED"},
            }
        ),
    ]
    (run_dir / "log.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    dest = tmp_path / "exported"
    copied = export_run(run_dir, dest)

    assert copied == ["console.txt", "log.jsonl", "summary.md", "changes.patch"]
    for name in copied:
        assert (dest / name).is_file()

    readme = (dest / "README.md").read_text(encoding="utf-8")
    assert "Fix divide bug" in readme
    assert "VERIFIED" in readme
    assert "2026-12-10" in readme
