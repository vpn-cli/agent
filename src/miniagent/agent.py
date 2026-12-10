"""Two-stage coding agent loop (explore -> plan -> edit -> finish)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from rich.markup import escape

from miniagent import report, testcompare, tools
from miniagent.config import Config, redact
from miniagent.llm import LLMClient, LLMError
from miniagent.logger import RunLogger
from miniagent.preflight import Preflight, build_tool_context
from miniagent.prompts import SYSTEM_PROMPT, build_context_message
from miniagent.runner import CommandResult
from miniagent.testcompare import Comparison, TestRun
from miniagent.workspace import WorkspaceError

EXPLORE_TOOLS: tuple[str, ...] = (
    "list_files",
    "search",
    "read_file",
    "run_check",
    "submit_plan",
)
EDIT_TOOLS: tuple[str, ...] = (
    "list_files",
    "search",
    "read_file",
    "edit_file",
    "write_file",
    "run_check",
    "finish",
)
_LOCKED_BEFORE_PLAN: frozenset[str] = frozenset({"edit_file", "write_file", "finish"})
_NUDGE_MESSAGE = (
    "You replied with text. You must call a tool now. "
    "If the work is complete, call the finish tool (as a function call, not as text)."
)


@dataclass
class RunResult:
    """Complete outcome of one agent run."""

    status: str
    status_reason: str
    stop_reason: str
    plan: dict[str, Any] | None
    summary: str | None
    tool_calls_used: int
    repair_rounds: int = 0
    changed_files: set[str] = field(default_factory=set)
    created_files: set[str] = field(default_factory=set)
    commands: list[CommandResult] = field(default_factory=list)
    verification: Comparison | None = None
    final_test_run: TestRun | None = None
    patch_path: Path | None = None
    notes: list[str] = field(default_factory=list)


def decide_status(
    *,
    stop_reason: str,
    changed_files: set[str],
    created_files: set[str],
    verification: Comparison | None,
    baseline: TestRun | None,
    has_test_command: bool,
    repair_rounds: int,
    max_repair_rounds: int,
    budget_exhausted: bool = False,
) -> tuple[str, str]:
    """Compute the final (status, status_reason) strictly from recorded facts."""
    if not changed_files and not created_files:
        reasons = {
            "finished": "No files were changed or created (agent finished without edits).",
            "stalled": "No files were changed or created (agent stalled before making edits).",
            "budget_exhausted": "No files were changed or created (tool budget exhausted before edits).",
            "llm_error": "No files were changed or created (run stopped due to an LLM error).",
        }
        return "NO_CHANGE", reasons.get(stop_reason, "No files were changed or created.")

    if stop_reason == "llm_error":
        return "UNVERIFIED", "Run stopped due to an LLM error before verification completed."

    if stop_reason == "stalled":
        return "UNVERIFIED", "Agent stalled before calling finish."

    baseline_passed = baseline is not None and baseline.exit_code == 0

    if stop_reason == "budget_exhausted":
        if verification is not None and (
            verification.verdict == "new_failures"
            or (verification.verdict == "failed_unparsed" and baseline_passed)
        ):
            return (
                "FAILED",
                f"Tests failed after tool budget was exhausted: {verification.explanation}",
            )
        return (
            "UNVERIFIED",
            "Tool budget exhausted before finish (changes may be incomplete).",
        )

    if not has_test_command or verification is None:
        return "UNVERIFIED", "No test command was detected to verify changes."

    if verification.verdict in ("no_new_failures", "passed_unparsed"):
        if verification.missing:
            ids = ", ".join(sorted(verification.missing))
            return (
                "UNVERIFIED",
                f"{len(verification.missing)} test(s) from the baseline no longer run: {ids}",
            )
        return "VERIFIED", verification.explanation

    if verification.verdict == "new_failures":
        if budget_exhausted and repair_rounds < max_repair_rounds:
            return (
                "FAILED",
                f"Tests failed and tool budget was exhausted before further repair: {verification.explanation}",
            )
        return (
            "FAILED",
            f"Tests still failing after {repair_rounds} of {max_repair_rounds} repair round(s): {verification.explanation}",
        )

    if verification.verdict == "failed_unparsed":
        if baseline_passed:
            if budget_exhausted and repair_rounds < max_repair_rounds:
                return (
                    "FAILED",
                    f"Tests failed (baseline exit code 0) and tool budget was exhausted before further repair: {verification.explanation}",
                )
            return (
                "FAILED",
                f"Tests failed (baseline exit code 0) after {repair_rounds} of {max_repair_rounds} repair round(s): {verification.explanation}",
            )
        return (
            "UNVERIFIED",
            "Test output could not be parsed and baseline tests were already failing or unavailable.",
        )

    return "UNVERIFIED", verification.explanation


def _append_skipped_tool_results(
    messages: list[dict[str, Any]],
    skipped_calls: list[Any],
    reason: str,
) -> None:
    """Append a skipped tool message for each unanswered tool call id."""
    for skipped in skipped_calls:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": skipped.id,
                "content": f"Skipped: {reason}",
            }
        )


def _last_n_lines(cmd_result: CommandResult, count: int = 40) -> str:
    """Return the last count lines of combined stdout/stderr from a command result."""
    combined = "\n".join(part for part in (cmd_result.stdout, cmd_result.stderr) if part)
    lines = combined.splitlines()
    if not lines:
        return "(no output)"
    return "\n".join(lines[-count:])


def _build_repair_message(
    command: str,
    repair_round: int,
    max_repair_rounds: int,
    verification: Comparison,
    after_run: TestRun,
    after_cmd: CommandResult,
) -> str:
    """Format the harness repair instruction appended after a failing verification."""
    if verification.introduced:
        new_failures = ", ".join(sorted(verification.introduced))
    elif verification.verdict == "failed_unparsed":
        new_failures = f"exit code changed from 0 to {after_run.exit_code}"
    else:
        new_failures = "none"

    still_failing = (
        ", ".join(sorted(verification.still_failing))
        if verification.still_failing
        else "none"
    )
    missing_line = ""
    if verification.missing:
        missing_ids = ", ".join(sorted(verification.missing))
        missing_line = (
            f"Missing baseline tests (no longer run): {missing_ids}. "
            "Restore them unless the task asked to remove them.\n"
        )
    tail = _last_n_lines(after_cmd, 40)
    return (
        f"The harness ran `{command}` after your change. "
        f"Repair round {repair_round} of {max_repair_rounds}.\n"
        f"New failures caused by your change: {new_failures}.\n"
        f"Already failing before your change (ignore unless the task is about them): {still_failing}.\n"
        f"{missing_line}"
        "Last 40 lines of output:\n"
        f"{tail}\n"
        "Fix the cause in the code. Do not delete or weaken tests to make them pass, "
        "unless the test you wrote yourself is wrong. Call finish when done."
    )


def _is_test_mentioned(test_id: str, task_lower: str) -> bool:
    """Return True if a test ID or its test function name appears in task_lower."""
    if test_id.lower() in task_lower:
        return True
    node_part = test_id.split("::")[-1]
    if node_part and node_part.lower() in task_lower:
        return True
    func_name = node_part.split("[", 1)[0]
    return bool(func_name and func_name.lower() in task_lower)


def _append_extra_notes(
    notes: list[str],
    task: str,
    changed_files: set[str],
    created_files: set[str],
    baseline: TestRun | None,
    final_test_run: TestRun | None,
    verification: Comparison | None,
) -> None:
    """Add factual diagnostic notes to notes without altering the final status."""
    all_touched = changed_files | created_files
    test_files_changed = any("test" in path.lower() for path in all_touched)

    if "test" in task.lower() and not test_files_changed:
        notes.append("The task asked for tests but no test file was changed.")

    if (
        test_files_changed
        and baseline is not None
        and final_test_run is not None
        and baseline.parsed
        and final_test_run.parsed
    ):
        base_count = testcompare.parse_test_count(baseline.summary)
        final_count = testcompare.parse_test_count(final_test_run.summary)
        if base_count is not None and final_count is not None and final_count <= base_count:
            notes.append("New tests may not have been collected.")

    if verification is not None and verification.still_failing:
        for test_id in sorted(verification.still_failing):
            notes.append(f"Pre-existing failure still failing: {test_id}")

    if verification is not None and verification.fixed:
        task_lower = task.lower()
        if not any(_is_test_mentioned(test_id, task_lower) for test_id in verification.fixed):
            ids = ", ".join(sorted(verification.fixed))
            notes.append(
                f"The change also fixed pre-existing failure(s) the task did not mention: {ids}. "
                "Review for scope creep."
            )


def _normalize_plan_path(preflight: Preflight, raw_path: str) -> str:
    """Normalize a plan path to a workspace-relative POSIX path when possible."""
    try:
        resolved = preflight.ws.resolve(raw_path)
        return preflight.ws.rel(resolved)
    except WorkspaceError:
        return raw_path.replace("\\", "/").removeprefix("./")


def _find_protected_in_plan(
    preflight: Preflight,
    files_to_change: Any,
    protected_paths: set[str],
) -> list[str]:
    """Return any paths in files_to_change that match protected_paths."""
    if not isinstance(files_to_change, list):
        return []
    protected_norm = {os.path.normcase(p.replace("\\", "/")) for p in protected_paths}
    conflicts: list[str] = []
    for item in files_to_change:
        if not isinstance(item, str):
            continue
        rel = _normalize_plan_path(preflight, item)
        if os.path.normcase(rel) in protected_norm:
            conflicts.append(rel)
    return conflicts


_STEP_NUMBER_RE = re.compile(
    r"^\s*(?:step\s+\d+\s*[:.)\-]?\s*|\d+\s*[.):]\s*|\d+\s*-\s+)",
    re.IGNORECASE,
)


def _strip_step_numbering(step: str) -> str:
    """Strip leading numbering like '1.', '1)', or 'Step 1:' from a plan step."""
    cleaned = step.strip()
    while True:
        updated = _STEP_NUMBER_RE.sub("", cleaned, count=1).strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


class Agent:
    """Executes the explore-plan-edit loop for a single coding task."""

    def __init__(
        self,
        cfg: Config,
        preflight: Preflight,
        llm: LLMClient,
        logger: RunLogger,
        interactive: bool = False,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self.cfg = cfg
        self.preflight = preflight
        self.llm = llm
        self.logger = logger
        self.interactive = interactive
        self.input_fn = input_fn

    def _tools_for_stage(self, stage: str) -> list[str]:
        """Return the tool names exposed to the model for the given stage."""
        base = list(EXPLORE_TOOLS if stage == "explore" else EDIT_TOOLS)
        if self.interactive:
            base.append("ask_user")
        return base

    def _handle_submit_plan(
        self,
        args: dict[str, Any],
        protected_paths: set[str],
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Validate a submitted plan against required fields and protected files."""
        if not isinstance(args, dict):
            return False, "Plan rejected: arguments must be a JSON object.", None

        summary = args.get("summary")
        steps = args.get("steps")
        if not isinstance(summary, str) or not summary.strip():
            return False, "Plan rejected: summary must be a non-empty string.", None
        if not isinstance(steps, list):
            return False, "Plan rejected: steps must be a non-empty list.", None
        cleaned_steps = [
            _strip_step_numbering(s)
            for s in steps
            if isinstance(s, str) and _strip_step_numbering(s)
        ]
        if not cleaned_steps:
            return False, "Plan rejected: steps must be a non-empty list.", None

        conflicts = _find_protected_in_plan(
            self.preflight,
            args.get("files_to_change"),
            protected_paths,
        )
        if conflicts:
            listed = ", ".join(conflicts)
            return (
                False,
                f"Plan rejected: files_to_change includes protected file(s): {listed}. "
                "Do not modify the user's uncommitted work.",
                None,
            )

        plan = dict(args)
        plan["steps"] = cleaned_steps
        return (
            True,
            "Plan accepted. Editing tools are now available. "
            "Reminder: implement only what the task asks. "
            "Do not fix unrelated pre-existing failures.",
            plan,
        )

    def _handle_ask_user(
        self,
        args: dict[str, Any],
        notes: list[str],
    ) -> tuple[bool, str]:
        """Handle ask_user in interactive or non-interactive mode."""
        question = str(args.get("question") or "").strip() if isinstance(args, dict) else ""
        if not question:
            return False, "ask_user requires a non-empty question."

        if self.interactive:
            safe_q = redact(question, self.cfg)
            self.logger.console.print(f"[bold yellow]Question:[/bold yellow] {escape(safe_q)}")
            answer = self.input_fn("Answer: ")
            return True, redact(str(answer), self.cfg)

        notes.append(f"ask_user (non-interactive): {redact(question, self.cfg)}")
        return (
            False,
            "No user is available. State your assumption in the plan or summary and continue.",
        )

    def run(self, task: str) -> RunResult:
        """Run the agent loop until finished, stalled, budget_exhausted, or llm_error."""
        max_steps = self.cfg.max_tool_calls
        ctx = build_tool_context(self.preflight, self.cfg)
        if self.preflight.baseline_command is not None:
            ctx.commands.append(replace(self.preflight.baseline_command, origin="harness"))

        self.logger.log_run_start(
            task=task,
            repo=self.preflight.ws.root,
            provider=self.cfg.provider,
            model=self.cfg.model,
            max_steps=max_steps,
            interactive=self.interactive,
        )
        self.logger.log_preflight(self.preflight)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_context_message(task, self.preflight, self.interactive)},
        ]

        stage = "explore"
        plan: dict[str, Any] | None = None
        summary: str | None = None
        tool_calls_used = 0
        text_only_streak = 0
        tool_choice = "auto"
        repair_rounds = 0
        stop_reason: str | None = None
        notes: list[str] = []
        error_msg: str | None = None
        verification: Comparison | None = None
        final_test_run: TestRun | None = None
        verified_after_last_step = False

        baseline_exit = (
            self.preflight.baseline.exit_code
            if self.preflight.baseline is not None
            else None
        )

        while tool_calls_used < max_steps:
            allowed_names = self._tools_for_stage(stage)
            schemas = tools.openai_schemas(allowed_names)

            try:
                response = self.llm.chat(messages, schemas, tool_choice=tool_choice)
            except LLMError as exc:
                error_msg = redact(str(exc), self.cfg)
                self.logger.event("error", message=error_msg)
                self.logger.console.print(f"[red]LLM Error:[/red] {escape(error_msg)}")
                stop_reason = "llm_error"
                break

            self.logger.log_llm_call(tool_calls_used, max_steps, response)
            if response.assistant_message:
                messages.append(response.assistant_message)
            else:
                messages.append({"role": "assistant", "content": response.text or ""})

            if not response.tool_calls:
                if response.text:
                    self.logger.log_assistant_text(response.text)
                text_only_streak += 1
                if text_only_streak >= 2:
                    stop_reason = "stalled"
                    break
                tool_choice = "required"
                messages.append({"role": "user", "content": _NUDGE_MESSAGE})
                continue

            text_only_streak = 0
            tool_choice = "auto"
            if response.text and response.text.strip():
                self.logger.log_assistant_text(response.text)

            finished = False
            for idx, call in enumerate(response.tool_calls):
                if tool_calls_used >= max_steps:
                    stop_reason = "budget_exhausted"
                    _append_skipped_tool_results(
                        messages,
                        response.tool_calls[idx:],
                        "tool budget exhausted.",
                    )
                    break

                tool_calls_used += 1
                self.logger.log_tool_call(tool_calls_used, max_steps, call.name, call.arguments)

                ok = False
                result_text = ""
                result_data: dict[str, Any] | None = None

                if call.parse_error is not None:
                    result_text = (
                        f"Invalid JSON arguments for {call.name}: {call.parse_error}. "
                        "Please resend valid JSON arguments."
                    )
                elif call.name == "ask_user":
                    ok, result_text = self._handle_ask_user(call.arguments, notes)
                elif call.name not in allowed_names:
                    if stage == "explore" and call.name in _LOCKED_BEFORE_PLAN:
                        result_text = (
                            f"{call.name} is locked until you call submit_plan with a plan."
                        )
                    elif call.name not in tools.TOOLS:
                        result_text = f"Unknown tool: {call.name}"
                    else:
                        result_text = f"{call.name} is not available in the {stage} stage."
                elif call.name == "submit_plan":
                    ok, result_text, accepted_plan = self._handle_submit_plan(
                        call.arguments,
                        ctx.protected_paths,
                    )
                    if ok and accepted_plan is not None:
                        plan = accepted_plan
                        stage = "edit"
                        self.logger.log_plan(plan)
                elif call.name == "finish":
                    raw_summary = call.arguments.get("summary") if isinstance(call.arguments, dict) else None
                    summary = str(raw_summary).strip() if raw_summary is not None else None
                    if summary == "":
                        summary = None
                    ok = True
                    result_text = "Finished."
                    finished = True
                else:
                    tool_res = tools.execute(call.name, call.arguments, ctx)
                    ok = tool_res.ok
                    result_text = tool_res.content
                    result_data = tool_res.data
                    if call.name in ("edit_file", "write_file") and ok:
                        verified_after_last_step = False

                self.logger.log_tool_result(
                    tool_calls_used,
                    max_steps,
                    call.name,
                    call.arguments,
                    ok,
                    result_text,
                    result_data,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result_text,
                    }
                )

                if finished:
                    _append_skipped_tool_results(
                        messages,
                        response.tool_calls[idx + 1 :],
                        "finish was already called.",
                    )
                    break

            if stop_reason is not None:
                break

            if finished:
                if self.preflight.project.test_command:
                    harness_cmd = testcompare.harness_test_command(
                        self.preflight.project.test_command
                    )
                    after_cmd = replace(
                        self.preflight.runner.run(harness_cmd),
                        origin="harness",
                    )
                    ctx.commands.append(after_cmd)
                    final_test_run = testcompare.from_command_result(after_cmd)
                    verification = testcompare.compare(self.preflight.baseline, final_test_run)
                    self.logger.log_verification(
                        verification,
                        final_test_run,
                        round_num=repair_rounds,
                    )
                    verified_after_last_step = True

                    has_edits = bool(ctx.changed_files or ctx.created_files)
                    repair_needed = has_edits and (
                        verification.verdict == "new_failures"
                        or (verification.verdict == "failed_unparsed" and baseline_exit == 0)
                        or bool(verification.missing)
                    )
                    if (
                        repair_needed
                        and repair_rounds < self.cfg.max_repair_rounds
                        and tool_calls_used < max_steps
                    ):
                        repair_rounds += 1
                        repair_msg = _build_repair_message(
                            command=after_cmd.command,
                            repair_round=repair_rounds,
                            max_repair_rounds=self.cfg.max_repair_rounds,
                            verification=verification,
                            after_run=final_test_run,
                            after_cmd=after_cmd,
                        )
                        self.logger.log_repair_round(
                            repair_rounds,
                            self.cfg.max_repair_rounds,
                            repair_msg,
                        )
                        messages.append({"role": "user", "content": repair_msg})
                        verified_after_last_step = False
                        continue

                stop_reason = "finished"
                break

        if stop_reason is None:
            stop_reason = "budget_exhausted"

        if stop_reason == "finished" and not ctx.changed_files and not ctx.created_files:
            notes.append("Model finished without changing any file.")

        if (
            stop_reason != "llm_error"
            and not verified_after_last_step
            and self.preflight.project.test_command
        ):
            harness_cmd = testcompare.harness_test_command(
                self.preflight.project.test_command
            )
            after_cmd = replace(
                self.preflight.runner.run(harness_cmd),
                origin="harness",
            )
            ctx.commands.append(after_cmd)
            final_test_run = testcompare.from_command_result(after_cmd)
            verification = testcompare.compare(self.preflight.baseline, final_test_run)
            self.logger.log_verification(verification, final_test_run, round_num=repair_rounds)

        status, status_reason = decide_status(
            stop_reason=stop_reason,
            changed_files=ctx.changed_files,
            created_files=ctx.created_files,
            verification=verification,
            baseline=self.preflight.baseline,
            has_test_command=bool(self.preflight.project.test_command),
            repair_rounds=repair_rounds,
            max_repair_rounds=self.cfg.max_repair_rounds,
            budget_exhausted=tool_calls_used >= max_steps,
        )

        _append_extra_notes(
            notes=notes,
            task=task,
            changed_files=ctx.changed_files,
            created_files=ctx.created_files,
            baseline=self.preflight.baseline,
            final_test_run=final_test_run,
            verification=verification,
        )

        patch_path: Path | None = None
        if ctx.changed_files or ctx.created_files:
            diff = self.preflight.git.diff_for(ctx.changed_files, ctx.created_files)
            if diff:
                dest = self.logger.run_dir / "changes.patch"
                self.preflight.git.write_patch(diff, dest)
                patch_path = dest

        result = RunResult(
            status=status,
            status_reason=status_reason,
            stop_reason=stop_reason,
            plan=plan,
            summary=summary,
            tool_calls_used=tool_calls_used,
            repair_rounds=repair_rounds,
            changed_files=ctx.changed_files,
            created_files=ctx.created_files,
            commands=ctx.commands,
            verification=verification,
            final_test_run=final_test_run,
            patch_path=patch_path,
            notes=notes,
        )

        report_text = report.build_report(task, self.preflight, result, self.logger.run_dir)
        report_path = self.logger.run_dir / "summary.md"
        report_path.write_text(report_text, encoding="utf-8")

        self.logger.log_run_end(
            status=status,
            stop_reason=stop_reason,
            status_reason=status_reason,
            repair_rounds=repair_rounds,
            tool_calls_used=tool_calls_used,
            changed_files=ctx.changed_files,
            created_files=ctx.created_files,
            patch_path=patch_path,
            report_path=report_path,
            notes=notes,
            error=error_msg,
        )

        return result
