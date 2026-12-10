"""Structured JSONL event logger and readable Rich console logger."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from miniagent.config import Config, redact
from miniagent.llm import LLMResponse
from miniagent.preflight import Preflight
from miniagent.testcompare import Comparison, TestRun

MAX_LOG_STRING_CHARS = 4000
MAX_PREVIEW_LINES = 15
_TRUNCATION_SUFFIX = "... [truncated]"


def default_run_dir(base: Path | None = None) -> Path:
    """Return a timestamped run directory path under base/runs/ (default cwd/runs/)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = base if base is not None else Path.cwd()
    return root / "runs" / stamp


def _truncate_and_redact(text: str, cfg: Config, limit: int = MAX_LOG_STRING_CHARS) -> str:
    """Redact secrets from text and cap length to limit characters."""
    safe = redact(text, cfg)
    if len(safe) <= limit:
        return safe
    keep = max(0, limit - len(_TRUNCATION_SUFFIX))
    return safe[:keep] + _TRUNCATION_SUFFIX


def _sanitize_data(value: Any, cfg: Config) -> Any:
    """Recursively redact and cap strings inside arbitrary event payloads."""
    if isinstance(value, str):
        return _truncate_and_redact(value, cfg)
    if isinstance(value, Path):
        return _truncate_and_redact(str(value), cfg)
    if isinstance(value, dict):
        return {str(k): _sanitize_data(v, cfg) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_data(item, cfg) for item in value]
    if isinstance(value, set):
        return [_sanitize_data(item, cfg) for item in sorted(value, key=str)]
    return value


def _format_arg_summary(args: dict[str, Any], cfg: Config) -> str:
    """Format compact single-line key=value summary of tool arguments."""
    if not args:
        return ""
    parts: list[str] = []
    for key, val in args.items():
        if isinstance(val, str):
            cleaned = redact(val, cfg).replace("\r", " ").replace("\n", " ")
            if len(cleaned) > 60:
                cleaned = cleaned[:57] + "..."
            parts.append(f"{key}={cleaned}")
        elif isinstance(val, (list, dict)):
            rendered = redact(json.dumps(val, ensure_ascii=False), cfg)
            if len(rendered) > 60:
                rendered = rendered[:57] + "..."
            parts.append(f"{key}={rendered}")
        else:
            parts.append(f"{key}={val}")
    return " ".join(parts)


class RunLogger:
    """Writes redacted JSONL events to log.jsonl and prints readable Rich console output."""

    def __init__(
        self,
        run_dir: Path | str | None,
        cfg: Config,
        console: Console | None = None,
    ) -> None:
        self.run_dir = Path(run_dir) if run_dir is not None else default_run_dir()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "log.jsonl"
        self.cfg = cfg
        self.console = console or Console(record=True)

    def event(self, kind: str, **data: Any) -> None:
        """Append a single redacted JSONL event line to log.jsonl."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "data": _sanitize_data(data, self.cfg),
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def log_run_start(
        self,
        task: str,
        repo: Path,
        provider: str,
        model: str,
        max_steps: int,
        interactive: bool,
    ) -> None:
        """Record run_start event."""
        self.event(
            "run_start",
            task=task,
            repo=str(repo),
            provider=provider,
            model=model,
            max_steps=max_steps,
            interactive=interactive,
        )

    def log_preflight(self, preflight: Preflight) -> None:
        """Record preflight metadata event."""
        protected = sorted(preflight.git.protected_paths(preflight.snapshot))
        ignored = len(preflight.snapshot.dirty) - len(protected)
        self.event(
            "preflight",
            repo=str(preflight.ws.root),
            head=preflight.snapshot.head,
            protected_files=protected,
            generated_files_ignored=ignored,
            languages=preflight.project.languages,
            test_command=preflight.project.test_command,
            instruction_files=preflight.project.instruction_files,
            baseline_summary=preflight.baseline.summary if preflight.baseline else None,
            baseline_exit_code=preflight.baseline.exit_code if preflight.baseline else None,
            baseline_failed=sorted(preflight.baseline.failed) if preflight.baseline else [],
        )

    def log_llm_call(self, step: int, max_steps: int, response: LLMResponse) -> None:
        """Record llm_call event with provider, model, and token usage."""
        self.event(
            "llm_call",
            step=step,
            max_steps=max_steps,
            provider=response.provider,
            model=response.model,
            usage=response.usage,
            tool_call_count=len(response.tool_calls),
        )

    def log_assistant_text(self, text: str) -> None:
        """Log model free text to JSONL and display it in a distinct Rich style."""
        safe = redact(text, self.cfg).strip()
        self.event("assistant_text", text=safe)
        if safe:
            self.console.print(f"[italic cyan]Model:[/italic cyan] [cyan]{escape(safe)}[/cyan]")

    def log_tool_call(
        self,
        step: int,
        max_steps: int,
        name: str,
        args: dict[str, Any],
    ) -> None:
        """Record tool_call event."""
        self.event("tool_call", step=step, max_steps=max_steps, name=name, args=args)

    def log_tool_result(
        self,
        step: int,
        max_steps: int,
        name: str,
        args: dict[str, Any],
        ok: bool,
        content: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Record tool_result event and print a concise, reviewer-friendly console block."""
        safe_content = redact(content, self.cfg)
        self.event(
            "tool_result",
            step=step,
            max_steps=max_steps,
            name=name,
            ok=ok,
            content=safe_content,
            data=data,
        )

        if name == "run_check":
            self._print_run_check_result(step, max_steps, args, ok, safe_content, data)
            return

        arg_text = _format_arg_summary(args, self.cfg)
        status_label = self._format_outcome_label(name, ok, safe_content, data)
        status_style = "green" if ok else "red"
        step_tag = escape(f"[step {step}/{max_steps}]")
        prefix = f"[bold]{step_tag}[/bold] [bold]{escape(name)}[/bold]"
        if arg_text:
            prefix += f"  {escape(arg_text)}"
        self.console.print(f"{prefix}  -> [{status_style}]{escape(status_label)}[/{status_style}]")

        if name == "submit_plan" and ok:
            # Panel is printed separately by log_plan
            return

        lines = safe_content.splitlines()
        if lines:
            preview = lines[:MAX_PREVIEW_LINES]
            for line in preview:
                self.console.print(f"    [dim]{escape(line)}[/dim]")
            if len(lines) > MAX_PREVIEW_LINES:
                remaining = len(lines) - MAX_PREVIEW_LINES
                self.console.print(f"    [dim]... ({remaining} more lines)[/dim]")

    def _format_outcome_label(
        self,
        name: str,
        ok: bool,
        safe_content: str,
        data: dict[str, Any] | None,
    ) -> str:
        if not ok:
            return "error"
        if name == "read_file" and data and "total_lines" in data:
            start = data.get("start_line", 1)
            end = data.get("end_line", data["total_lines"])
            shown = max(0, int(end) - int(start) + 1)
            return f"ok ({shown} lines)"
        if name == "write_file" and data and "lines" in data:
            return f"ok ({data['lines']} lines)"
        if name == "search" and data and "matches" in data:
            return f"ok ({data['matches']} matches)"
        return "ok"

    def _print_run_check_result(
        self,
        step: int,
        max_steps: int,
        args: dict[str, Any],
        ok: bool,
        safe_content: str,
        data: dict[str, Any] | None,
    ) -> None:
        cmd = redact(str((data or {}).get("command") or args.get("command") or ""), self.cfg)
        exit_code = (data or {}).get("exit_code")
        timed_out = bool((data or {}).get("timed_out"))
        refused = (data or {}).get("refused_reason")

        if refused is not None:
            badge = f"[red]refused ({escape(str(refused))})[/red]"
        elif timed_out:
            badge = "[red]timed out[/red]"
        elif exit_code == 0:
            badge = f"[green]exit 0[/green]"
        else:
            badge = f"[red]exit {exit_code}[/red]"

        step_tag = escape(f"[step {step}/{max_steps}]")
        self.console.print(
            f"[bold]{step_tag}[/bold] [bold]run_check[/bold]  "
            f"command={escape(cmd)}  -> {badge}"
        )

        lines = safe_content.splitlines()
        if lines:
            if len(lines) > MAX_PREVIEW_LINES:
                skipped = len(lines) - MAX_PREVIEW_LINES
                self.console.print(f"    [dim]... ({skipped} earlier lines)[/dim]")
                tail = lines[-MAX_PREVIEW_LINES:]
            else:
                tail = lines
            for line in tail:
                self.console.print(f"    [dim]{escape(line)}[/dim]")

    def log_plan(self, plan: dict[str, Any]) -> None:
        """Record plan event and print the plan inside a Rich Panel."""
        self.event("plan", **plan)

        summary = redact(str(plan.get("summary", "")), self.cfg)
        files = [redact(str(f), self.cfg) for f in (plan.get("files_to_change") or [])]
        steps = [redact(str(s), self.cfg) for s in (plan.get("steps") or [])]
        assumptions = [redact(str(a), self.cfg) for a in (plan.get("assumptions") or [])]

        body_lines = [f"[bold]Summary:[/bold] {escape(summary)}"]
        body_lines.append(
            "[bold]Files:[/bold] " + (", ".join(escape(f) for f in files) if files else "(none)")
        )
        body_lines.append("[bold]Steps:[/bold]")
        for idx, item in enumerate(steps, start=1):
            body_lines.append(f"  {idx}. {escape(item)}")
        if assumptions:
            body_lines.append("[bold]Assumptions:[/bold]")
            for item in assumptions:
                body_lines.append(f"  - {escape(item)}")
        else:
            body_lines.append("[bold]Assumptions:[/bold] (none)")

        self.console.print(Panel("\n".join(body_lines), title="Plan", border_style="blue"))

    def log_verification(
        self,
        comparison: Comparison,
        after: TestRun,
        round_num: int = 0,
    ) -> None:
        """Record verification event and print verdict summary."""
        self.event(
            "verification",
            round=round_num,
            command=after.command,
            exit_code=after.exit_code,
            summary=after.summary,
            verdict=comparison.verdict,
            explanation=comparison.explanation,
            introduced=sorted(comparison.introduced),
            fixed=sorted(comparison.fixed),
            still_failing=sorted(comparison.still_failing),
            missing=sorted(comparison.missing),
        )
        color = "green" if comparison.verdict in ("no_new_failures", "passed_unparsed") else "red"
        round_label = f" (round {round_num})" if round_num > 0 else ""
        self.console.print(
            f"[bold]Verification{escape(round_label)}:[/bold] "
            f"[{color}]{escape(comparison.verdict)}[/{color}] "
            f"- {escape(comparison.explanation)}"
        )

    def log_repair_round(self, round_num: int, max_rounds: int, message: str) -> None:
        """Record repair_round event and print the repair prompt sent to the model."""
        safe_msg = redact(message, self.cfg)
        self.event(
            "repair_round",
            round=round_num,
            max_rounds=max_rounds,
            message=safe_msg,
        )
        self.console.print(
            Panel(
                escape(safe_msg),
                title=f"Repair round {round_num} of {max_rounds}",
                border_style="yellow",
            )
        )

    def save_console(self) -> Path | None:
        """Save recorded console output to run_dir/console.txt when recording is enabled."""
        if not getattr(self.console, "record", False):
            return None
        dest = self.run_dir / "console.txt"
        self.console.save_text(str(dest), clear=False)
        raw = dest.read_text(encoding="utf-8")
        safe = redact(raw, self.cfg)
        if safe != raw:
            dest.write_text(safe, encoding="utf-8")
        return dest

    def log_run_end(
        self,
        status: str,
        tool_calls_used: int,
        changed_files: set[str],
        created_files: set[str],
        patch_path: Path | None,
        notes: list[str],
        error: str | None = None,
        stop_reason: str | None = None,
        status_reason: str | None = None,
        repair_rounds: int = 0,
        report_path: Path | None = None,
    ) -> None:
        """Record run_end event."""
        self.event(
            "run_end",
            status=status,
            stop_reason=stop_reason,
            status_reason=status_reason,
            repair_rounds=repair_rounds,
            tool_calls_used=tool_calls_used,
            changed_files=sorted(changed_files),
            created_files=sorted(created_files),
            patch_path=str(patch_path) if patch_path else None,
            report_path=str(report_path) if report_path else None,
            notes=notes,
            error=error,
        )
        self.save_console()
