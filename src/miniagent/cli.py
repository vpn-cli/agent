"""Command-line interface for miniagent."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape

from miniagent.agent import Agent
from miniagent.config import (
    PROVIDERS,
    ConfigError,
    load_config,
    redact,
)
from miniagent.gitguard import GitError
from miniagent.llm import LLMClient, LLMError
from miniagent.logger import RunLogger, default_run_dir
from miniagent.preflight import Preflight, run_preflight
from miniagent.workspace import WorkspaceError


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for miniagent."""
    parser = argparse.ArgumentParser(
        prog="miniagent",
        description="A small command-line AI coding agent.",
    )
    parser.add_argument("--repo", required=True, help="Path to the target local git repository.")
    parser.add_argument("--task", help="Natural-language coding task (required unless --ping).")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        help="LLM provider to use (overrides MINIAGENT_PROVIDER).",
    )
    parser.add_argument("--model", help="Model ID to use (overrides MINIAGENT_MODEL).")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum tool-calling steps (defaults to config max_tool_calls).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enable interactive confirmation mode (used in later phases).",
    )
    parser.add_argument(
        "--ping",
        action="store_true",
        help="Send a single ping prompt to verify provider connectivity.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for miniagent."""
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console(record=True)

    repo_path = Path(args.repo)
    if not repo_path.exists() or not repo_path.is_dir():
        console.print(
            f"[red]Error:[/red] --repo path does not exist or is not a directory: {args.repo}"
        )
        return 2

    if not args.ping and not args.task:
        parser.error("--task is required unless --ping is set.")

    if args.ping:
        try:
            cfg = load_config(args.provider, args.model)
            client = LLMClient(cfg)
            response = client.chat(
                [{"role": "user", "content": "Reply with the single word: pong"}]
            )
        except (ConfigError, LLMError) as exc:
            console.print(f"[red]Error:[/red] {exc}")
            return 1

        reply = redact((response.text or "").strip(), cfg)
        console.print(f"[bold]Provider:[/bold] {response.provider}")
        console.print(f"[bold]Model:[/bold] {response.model}")
        console.print(f"[bold]Reply:[/bold] {reply}")
        return 0

    if args.max_steps is not None and args.max_steps < 1:
        console.print("[red]Error:[/red] --max-steps must be at least 1.")
        return 2

    try:
        cfg = load_config(args.provider, args.model)
    except ConfigError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 2

    if args.max_steps is not None:
        cfg = replace(cfg, max_tool_calls=args.max_steps)

    try:
        preflight = run_preflight(repo_path, cfg)
    except (GitError, WorkspaceError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 2

    _print_preflight_report(console, preflight)
    console.print(f"[bold]Task:[/bold] {escape(args.task)}")
    console.print(f"[bold]Provider:[/bold] {cfg.provider}")
    console.print(f"[bold]Model:[/bold] {cfg.model}")
    console.print(f"[bold]Max steps:[/bold] {cfg.max_tool_calls}")
    console.print(f"[bold]Interactive:[/bold] {args.interactive}")

    logger = RunLogger(default_run_dir(), cfg, console=console)
    llm = LLMClient(cfg)
    agent = Agent(
        cfg=cfg,
        preflight=preflight,
        llm=llm,
        logger=logger,
        interactive=args.interactive,
    )
    result = agent.run(args.task)
    report_path = logger.run_dir / "summary.md"
    if report_path.is_file():
        console.print("")
        console.print(Markdown(report_path.read_text(encoding="utf-8")))
    logger.save_console()

    exit_codes = {
        "VERIFIED": 0,
        "FAILED": 1,
        "UNVERIFIED": 3,
        "NO_CHANGE": 3,
    }
    return exit_codes.get(result.status, 3)


def _print_preflight_report(console: Console, preflight: Preflight) -> None:
    """Print a readable rich summary of git state, detected stack, and baseline tests."""
    snap = preflight.snapshot
    proj = preflight.project
    protected = sorted(preflight.git.protected_paths(snap))
    ignored_count = len(snap.dirty) - len(protected)

    console.print(f"[bold]Repo:[/bold] {preflight.ws.root}")
    console.print(f"[bold]HEAD:[/bold] {snap.head or '(no commits)'}")
    if protected:
        console.print(f"[bold]Protected files ({len(protected)}):[/bold]")
        for rel_path in protected:
            status = snap.dirty.get(rel_path, "")
            console.print(f"  - {rel_path} [{status}]")
    elif ignored_count > 0:
        console.print("[bold]Protected files:[/bold] (none)")
    else:
        console.print("[bold]Protected files:[/bold] working tree clean")
    if ignored_count > 0:
        console.print(f"[dim]{ignored_count} generated files ignored[/dim]")

    langs = ", ".join(proj.languages) if proj.languages else "(none detected)"
    console.print(f"[bold]Languages:[/bold] {langs}")

    if proj.test_command:
        evidence_text = "; ".join(proj.evidence) if proj.evidence else "detected"
        console.print(f"[bold]Test command:[/bold] {proj.test_command} ({evidence_text})")
    else:
        console.print("[bold]Test command:[/bold] (none)")

    for note in proj.notes:
        console.print(f"[bold]Note:[/bold] {note}")

    instructions = ", ".join(proj.instruction_files) if proj.instruction_files else "(none)"
    console.print(f"[bold]Instruction files:[/bold] {instructions}")

    if preflight.baseline is not None:
        base = preflight.baseline
        console.print(f"[bold]Baseline summary:[/bold] {base.summary} (exit code: {base.exit_code})")
        if base.failed:
            console.print(f"[bold]Baseline failing tests ({len(base.failed)}):[/bold]")
            for test_id in sorted(base.failed):
                console.print(f"  - {test_id}")
        else:
            console.print("[bold]Baseline failing tests:[/bold] (none)")
    else:
        console.print("[bold]Baseline summary:[/bold] (skipped; no test command)")


if __name__ == "__main__":
    sys.exit(main())
