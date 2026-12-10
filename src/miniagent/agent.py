"""Two-stage coding agent loop (explore -> plan -> edit -> finish)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rich.markup import escape

from miniagent import testcompare, tools
from miniagent.config import Config, redact
from miniagent.llm import LLMClient, LLMError
from miniagent.logger import RunLogger
from miniagent.preflight import Preflight, build_tool_context
from miniagent.prompts import SYSTEM_PROMPT, build_context_message
from miniagent.runner import CommandResult
from miniagent.testcompare import Comparison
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
    "Continue by calling a tool. If you are done, call finish "
    "(or submit_plan if you have not planned yet)."
)


@dataclass
class RunResult:
    """Complete outcome of one agent run."""

    status: str
    plan: dict[str, Any] | None
    summary: str | None
    tool_calls_used: int
    changed_files: set[str] = field(default_factory=set)
    created_files: set[str] = field(default_factory=set)
    commands: list[CommandResult] = field(default_factory=list)
    verification: Comparison | None = None
    patch_path: Path | None = None
    notes: list[str] = field(default_factory=list)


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
        if not isinstance(steps, list) or not any(isinstance(s, str) and s.strip() for s in steps):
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
        return True, "Plan accepted. Editing tools are now available.", plan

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
        status: str | None = None
        notes: list[str] = []
        error_msg: str | None = None

        while tool_calls_used < max_steps:
            allowed_names = self._tools_for_stage(stage)
            schemas = tools.openai_schemas(allowed_names)

            try:
                response = self.llm.chat(messages, schemas)
            except LLMError as exc:
                error_msg = redact(str(exc), self.cfg)
                self.logger.event("error", message=error_msg)
                self.logger.console.print(f"[red]LLM Error:[/red] {escape(error_msg)}")
                status = "llm_error"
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
                    status = "stalled"
                    break
                messages.append({"role": "user", "content": _NUDGE_MESSAGE})
                continue

            text_only_streak = 0
            if response.text and response.text.strip():
                self.logger.log_assistant_text(response.text)

            finished = False
            for idx, call in enumerate(response.tool_calls):
                if tool_calls_used >= max_steps:
                    status = "budget_exhausted"
                    for skipped in response.tool_calls[idx:]:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": skipped.id,
                                "content": "Skipped: tool budget exhausted.",
                            }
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
                    if not ctx.changed_files and not ctx.created_files:
                        notes.append("Model finished without changing any file.")
                    ok = True
                    result_text = "Finished."
                    finished = True
                else:
                    tool_res = tools.execute(call.name, call.arguments, ctx)
                    ok = tool_res.ok
                    result_text = tool_res.content
                    result_data = tool_res.data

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
                    status = "finished"
                    for skipped in response.tool_calls[idx + 1 :]:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": skipped.id,
                                "content": "Skipped: finish was already called.",
                            }
                        )
                    break

            if finished or status is not None:
                break

        if status is None:
            status = "budget_exhausted"

        verification: Comparison | None = None
        if status != "llm_error" and self.preflight.project.test_command:
            after_cmd = self.preflight.runner.run(self.preflight.project.test_command)
            ctx.commands.append(after_cmd)
            after_run = testcompare.from_command_result(after_cmd)
            verification = testcompare.compare(self.preflight.baseline, after_run)
            self.logger.log_verification(verification, after_run)

        patch_path: Path | None = None
        if ctx.changed_files or ctx.created_files:
            diff = self.preflight.git.diff_for(ctx.changed_files, ctx.created_files)
            if diff:
                dest = self.logger.run_dir / "changes.patch"
                self.preflight.git.write_patch(diff, dest)
                patch_path = dest

        self.logger.log_run_end(
            status=status,
            tool_calls_used=tool_calls_used,
            changed_files=ctx.changed_files,
            created_files=ctx.created_files,
            patch_path=patch_path,
            notes=notes,
            error=error_msg,
        )

        return RunResult(
            status=status,
            plan=plan,
            summary=summary,
            tool_calls_used=tool_calls_used,
            changed_files=ctx.changed_files,
            created_files=ctx.created_files,
            commands=ctx.commands,
            verification=verification,
            patch_path=patch_path,
            notes=notes,
        )
