"""System prompt and initial repository context builder for miniagent."""

from __future__ import annotations

from miniagent.config import redact
from miniagent.preflight import Preflight, build_tool_context
from miniagent.tools import list_files
from miniagent.workspace import WorkspaceError, is_text_file

MAX_INSTRUCTION_CHARS = 3000

SYSTEM_PROMPT = """You are a careful coding agent working in one git repository through tools only.
Workflow: explore the relevant code and tests, then call submit_plan, then make the smallest focused change, add or update tests when behaviour changes, run the tests with run_check, then call finish.
Editing tools are locked until submit_plan is accepted.
Never edit protected files (the user's uncommitted work). Do not touch files unrelated to the task.
If the task is ambiguous or information is missing, write the assumption in the plan's assumptions (or use ask_user when it's available). Do not guess silently.
Some tests may already fail before your change. They are listed in the context. Do not try to fix unrelated pre-existing failures unless the task asks.
Do not claim tests pass. The harness verifies independently.
Be efficient: you have a limited number of tool calls.
The baseline test results are already in the context. Do not re-run the tests before you have made a change.
Read only the files relevant to the task. Do not re-read a file you have already read unless it has changed since.
Prefer running only the relevant test file (for example python -m pytest -q tests/test_x.py) while you work. The harness runs the full suite at the end."""


def _read_instruction_snippets(preflight: Preflight, max_chars: int = MAX_INSTRUCTION_CHARS) -> str:
    """Read up to max_chars total across detected instruction files."""
    files = preflight.project.instruction_files
    if not files:
        return "(none)"

    cfg = preflight.runner.cfg
    remaining = max_chars
    sections: list[str] = []

    for rel_path in files:
        if remaining <= 0:
            break
        try:
            resolved = preflight.ws.resolve(rel_path)
        except WorkspaceError:
            continue
        if not is_text_file(resolved):
            continue
        try:
            raw = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        cleaned = redact(raw, cfg).strip()
        if not cleaned:
            continue

        if len(cleaned) > remaining:
            snippet = cleaned[:remaining].rstrip() + "\n... [truncated]"
            remaining = 0
        else:
            snippet = cleaned
            remaining -= len(cleaned)

        sections.append(f"### {rel_path}\n{snippet}")

    return "\n\n".join(sections) if sections else "(none)"


def build_context_message(task: str, preflight: Preflight, interactive: bool) -> str:
    """Build the initial user message containing task, repo facts, tree, and docs."""
    cfg = preflight.runner.cfg
    proj = preflight.project
    snap = preflight.snapshot

    languages = ", ".join(proj.languages) if proj.languages else "(none detected)"
    if proj.test_command:
        evidence = "; ".join(proj.evidence) if proj.evidence else "detected"
        test_info = f"{proj.test_command} ({evidence})"
    else:
        test_info = "(none)"

    protected = sorted(preflight.git.protected_paths(snap))
    protected_block = "\n".join(f"- {p}" for p in protected) if protected else "(none)"

    if preflight.baseline is not None:
        base = preflight.baseline
        baseline_summary = f"{base.summary} (exit code: {base.exit_code})"
        if base.failed:
            failing_block = "\n".join(f"- {tid}" for tid in sorted(base.failed))
        else:
            failing_block = "(none)"
    else:
        baseline_summary = "(skipped; no test command)"
        failing_block = "(none)"

    ctx = build_tool_context(preflight, cfg)
    tree_res = list_files(ctx, path=".", max_depth=2)
    tree_text = tree_res.content if tree_res.ok else "(unavailable)"

    docs_text = _read_instruction_snippets(preflight, max_chars=MAX_INSTRUCTION_CHARS)
    mode_note = (
        "Interactive mode: enabled (ask_user is available)."
        if interactive
        else "Interactive mode: disabled (ask_user is unavailable; record assumptions in your plan)."
    )

    parts = [
        f"Task:\n{task}",
        (
            "Repository Facts:\n"
            f"- Languages: {languages}\n"
            f"- Test command: {test_info}\n"
            f"- {mode_note}\n"
            f"- Baseline summary: {baseline_summary}"
        ),
        f"Pre-existing failures (OUT OF SCOPE unless the task explicitly asks for them):\n{failing_block}",
        f"Protected Files (do NOT edit):\n{protected_block}",
        f"Top-Level Tree (depth 2):\n{tree_text}",
        f"Instruction Files (first {MAX_INSTRUCTION_CHARS} chars total):\n{docs_text}",
        f"Task Reminder:\n{task}",
    ]
    return "\n\n".join(parts)
