"""Build factual Markdown run reports from recorded harness and agent data."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from miniagent import testcompare
from miniagent.config import redact
from miniagent.preflight import Preflight

if TYPE_CHECKING:
    from miniagent.agent import RunResult


def _md_cell(text: str) -> str:
    """Escape text for safe single-line Markdown table cells."""
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()


def _format_id_list(ids: set[str]) -> str:
    """Format a set of test IDs deterministically."""
    if not ids:
        return "(none)"
    return ", ".join(f"`{item}`" for item in sorted(ids))


def build_report(
    task: str,
    preflight: Preflight,
    result: RunResult,
    run_dir: Path,
) -> str:
    """Build the 10-section factual Markdown report from recorded run data."""
    cfg = preflight.runner.cfg
    sections: list[str] = []

    # 1. Task
    sections.append(f"## Task\n\n{redact(task, cfg)}")

    # 2. Result
    if preflight.baseline is not None:
        base_summary = f"{preflight.baseline.summary} (exit {preflight.baseline.exit_code})"
    else:
        base_summary = "none (no test command)"

    if result.final_test_run is not None:
        final_run = result.final_test_run
        if final_run.timed_out:
            final_summary = "timed out"
        elif final_run.refused:
            final_summary = final_run.summary
        else:
            final_summary = f"{final_run.summary} (exit {final_run.exit_code})"
    else:
        final_summary = "not run"

    sections.append(
        "## Result\n\n"
        f"**{result.status}**: {redact(result.status_reason, cfg)}\n\n"
        f"Tests: {redact(base_summary, cfg)} -> {redact(final_summary, cfg)}"
    )

    # 3. Plan
    if result.plan:
        plan_lines = [
            "## Plan",
            "",
            f"**Summary:** {redact(str(result.plan.get('summary', '')), cfg)}",
            "",
            "**Steps:**",
        ]
        steps = [redact(str(s), cfg) for s in (result.plan.get("steps") or [])]
        if steps:
            for idx, step in enumerate(steps, start=1):
                plan_lines.append(f"{idx}. {step}")
        else:
            plan_lines.append("1. (none)")

        assumptions = [redact(str(a), cfg) for a in (result.plan.get("assumptions") or []) if str(a).strip()]
        plan_lines.append("")
        plan_lines.append("**Assumptions:**")
        if assumptions:
            for item in assumptions:
                plan_lines.append(f"- {item}")
        else:
            plan_lines.append("- (none)")
        sections.append("\n".join(plan_lines))
    else:
        sections.append("## Plan\n\n(No plan submitted.)")

    # 4. Files changed
    numstat = preflight.git.diff_numstat(result.changed_files, result.created_files)
    if numstat:
        file_lines = [
            "## Files changed",
            "",
            "| Path | +Lines | -Lines | Change |",
            "| --- | ---: | ---: | --- |",
        ]
        for rel_path, added, deleted in numstat:
            kind = "new" if rel_path in result.created_files else "modified"
            file_lines.append(f"| `{_md_cell(rel_path)}` | +{added} | -{deleted} | {kind} |")
        sections.append("\n".join(file_lines))
    else:
        sections.append("## Files changed\n\n(No files changed.)")

    # 5. What changed and why
    summary_body = (
        redact(result.summary, cfg)
        if result.summary
        else "(No finish summary provided.)"
    )
    sections.append(
        "## What changed and why\n\n"
        "*(agent's explanation; the status above comes from the harness)*\n\n"
        f"{summary_body}"
    )

    # 6. Commands run
    if result.commands:
        cmd_lines = [
            "## Commands run",
            "",
            "| # | Origin | Command | Exit Code | Result |",
            "| ---: | --- | --- | --- | --- |",
        ]
        for idx, cmd in enumerate(result.commands, start=1):
            if cmd.refused_reason is not None:
                exit_cell = "REFUSED"
                short_res = f"refused: {cmd.refused_reason}"
            elif cmd.timed_out:
                exit_cell = "TIMED OUT"
                short_res = "timed out"
            else:
                exit_cell = str(cmd.exit_code) if cmd.exit_code is not None else "unknown"
                short_res = testcompare.from_command_result(cmd).summary

            cmd_cell = _md_cell(redact(cmd.command, cfg))
            res_cell = _md_cell(redact(short_res, cfg))
            cmd_lines.append(f"| {idx} | {cmd.origin} | `{cmd_cell}` | {exit_cell} | {res_cell} |")
        sections.append("\n".join(cmd_lines))
    else:
        sections.append("## Commands run\n\n(No commands run.)")

    # 7. Test comparison
    if result.verification is not None:
        comp = result.verification
        sections.append(
            "## Test comparison\n\n"
            f"- Verdict: `{comp.verdict}` — {redact(comp.explanation, cfg)}\n"
            f"- Introduced: {_format_id_list(comp.introduced)}\n"
            f"- Fixed: {_format_id_list(comp.fixed)}\n"
            f"- Still failing: {_format_id_list(comp.still_failing)}\n"
            f"- Missing: {_format_id_list(comp.missing)}"
        )
    else:
        sections.append("## Test comparison\n\n(No test comparison available.)")

    # 8. Repair rounds used
    sections.append(
        f"## Repair rounds used\n\n{result.repair_rounds} of {cfg.max_repair_rounds}"
    )

    # 9. Unresolved issues, assumptions and limitations
    unresolved: list[str] = []
    seen: set[str] = set()

    def _add_issue(text: str) -> None:
        cleaned = redact(text, cfg).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unresolved.append(cleaned)

    for note in result.notes:
        _add_issue(note)

    if result.plan:
        for item in result.plan.get("assumptions") or []:
            if str(item).strip():
                _add_issue(f"Plan assumption: {item}")

    if result.verification is None and preflight.baseline is not None:
        for test_id in sorted(preflight.baseline.failed):
            _add_issue(f"Pre-existing baseline failure: {test_id}")

    if unresolved:
        issue_lines = ["## Unresolved issues, assumptions and limitations", ""]
        for item in unresolved:
            issue_lines.append(f"- {item}")
        sections.append("\n".join(issue_lines))
    else:
        sections.append("## Unresolved issues, assumptions and limitations\n\n(none)")

    # 10. Artifacts
    patch_str = str(result.patch_path) if result.patch_path else "(none)"
    log_str = str(run_dir / "log.jsonl")
    sections.append(
        "## Artifacts\n\n"
        f"- Patch: `{patch_str}`\n"
        f"- Log: `{log_str}`\n"
        f"- Summary: `{run_dir / 'summary.md'}`"
    )

    return "\n\n".join(sections) + "\n"
