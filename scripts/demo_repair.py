"""Repeatable offline demo showing harness verification failure and round-1 repair."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
src_dir = REPO_ROOT / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from rich.console import Console
from rich.markdown import Markdown

from miniagent.agent import Agent
from miniagent.config import Config
from miniagent.logger import RunLogger
from miniagent.preflight import run_preflight
from scripts.make_sample_repo import make_sample_repo
from tests.fakes import FakeLLM, make_tool_response


def main() -> int:
    """Run an offline repair demonstration in a fresh temporary repository."""
    console = Console()
    task = "Make divide raise ValueError on zero and verify float division with tests."

    with tempfile.TemporaryDirectory(prefix="miniagent-demo-repair-") as tmp:
        tmp_path = Path(tmp)
        repo_dir = tmp_path / "sample_repo"
        run_dir = tmp_path / "run"

        make_sample_repo(repo_dir)
        cfg = Config(provider="gemini", model="demo-fake", api_key="")
        preflight = run_preflight(repo_dir, cfg)
        logger = RunLogger(run_dir, cfg, console=console)

        fake_llm = FakeLLM(
            [
                make_tool_response(
                    "submit_plan",
                    {
                        "summary": "Make divide raise ValueError on zero and add tests.",
                        "files_to_change": ["mathutils/calc.py", "tests/test_calc.py"],
                        "steps": [
                            "Guard against b == 0 in mathutils/calc.py:divide.",
                            "Update tests/test_calc.py to check float division and zero division.",
                            "Call finish for harness verification.",
                        ],
                        "assumptions": ["Zero divisor raises ValueError."],
                        "check_command": "python -m pytest -q",
                    },
                    call_id="c1",
                    model="demo-fake",
                ),
                make_tool_response(
                    "edit_file",
                    {
                        "path": "mathutils/calc.py",
                        "old_text": "    return a / b",
                        "new_text": (
                            '    if b == 0:\n'
                            '        raise ValueError("Cannot divide by zero")\n'
                            '    return a // b'
                        ),
                    },
                    call_id="c2",
                    model="demo-fake",
                ),
                make_tool_response(
                    "edit_file",
                    {
                        "path": "tests/test_calc.py",
                        "old_text": "def test_divide() -> None:\n    assert divide(10, 2) == 5",
                        "new_text": (
                            "import pytest\n\n\n"
                            "def test_divide() -> None:\n"
                            "    assert divide(10, 2) == 5\n"
                            "    assert divide(7, 2) == 3.5\n\n\n"
                            "def test_divide_by_zero() -> None:\n"
                            "    with pytest.raises(ValueError):\n"
                            "        divide(10, 0)"
                        ),
                    },
                    call_id="c3",
                    model="demo-fake",
                ),
                make_tool_response(
                    "finish",
                    {"summary": "Added zero guard in divide() and updated tests."},
                    call_id="c4",
                    model="demo-fake",
                ),
                # After harness repair message, fix integer division -> true division
                make_tool_response(
                    "edit_file",
                    {
                        "path": "mathutils/calc.py",
                        "old_text": (
                            '    if b == 0:\n'
                            '        raise ValueError("Cannot divide by zero")\n'
                            '    return a // b'
                        ),
                        "new_text": (
                            '    if b == 0:\n'
                            '        raise ValueError("Cannot divide by zero")\n'
                            '    return a / b'
                        ),
                    },
                    call_id="c5",
                    model="demo-fake",
                ),
                make_tool_response(
                    "finish",
                    {
                        "summary": (
                            "Fixed divide() to use true division (a / b) while raising "
                            "ValueError on zero, and verified tests pass."
                        )
                    },
                    call_id="c6",
                    model="demo-fake",
                ),
            ]
        )

        console.print(f"[bold]Task:[/bold] {task}")
        result = Agent(cfg, preflight, fake_llm, logger, interactive=False).run(task)

        summary_path = run_dir / "summary.md"
        console.print("")
        console.print(Markdown(summary_path.read_text(encoding="utf-8")))
        return 0 if result.status == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
