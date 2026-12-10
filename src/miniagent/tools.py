"""Tool specifications, OpenAI schemas, and safe handler implementations."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from miniagent.config import Config, redact
from miniagent.runner import CommandResult, Runner
from miniagent.workspace import Workspace, WorkspaceError, is_ignored_dir, is_text_file

_MAX_TREE_ENTRIES = 300
_MAX_READ_LINES = 400
_MAX_SEARCH_LINE_CHARS = 200
_MAX_DIFF_LINES = 80


@dataclass
class ToolContext:
    """Mutable per-run context shared across tool invocations."""

    ws: Workspace
    runner: Runner
    cfg: Config
    protected_paths: set[str] = field(default_factory=set)
    created_files: set[str] = field(default_factory=set)
    changed_files: set[str] = field(default_factory=set)
    commands: list[CommandResult] = field(default_factory=list)


@dataclass
class ToolResult:
    """Outcome of executing a tool call."""

    ok: bool
    content: str
    data: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolSpec:
    """Metadata, JSON schema, and optional handler for a model-callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    group: str
    handler: Callable[..., ToolResult] | None


def _is_path_in_set(rel_path: str, path_set: set[str]) -> bool:
    """Compare relative paths cleanly across Windows and POSIX."""
    norm_target = os.path.normcase(rel_path)
    return any(os.path.normcase(p) == norm_target for p in path_set)


def _walk_workspace_files(ctx: ToolContext, root: Path) -> list[Path]:
    """Recursively collect safe, non-ignored files under root."""
    files: list[Path] = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return files

    for entry in entries:
        is_dir = entry.is_dir()
        if is_dir and is_ignored_dir(entry.name):
            continue
        try:
            resolved = ctx.ws.resolve(str(entry))
        except WorkspaceError:
            continue
        if is_dir:
            files.extend(_walk_workspace_files(ctx, resolved))
        elif resolved.is_file():
            files.append(resolved)
    return files


def _matches_glob(rel_path: str, file_name: str, pattern: str) -> bool:
    """Match a glob against either a filename or a workspace-relative POSIX path."""
    norm_pattern = pattern.replace("\\", "/")
    if "/" in norm_pattern:
        return fnmatch.fnmatch(rel_path, norm_pattern)
    return fnmatch.fnmatch(file_name, norm_pattern)


def list_files(ctx: ToolContext, path: str | None = ".", max_depth: int = 3) -> ToolResult:
    """Return an indented directory tree inside the workspace, skipping ignored dirs."""
    if path is None or (isinstance(path, str) and not path.strip()):
        path = "."
    try:
        target = ctx.ws.resolve(path)
    except WorkspaceError as exc:
        return ToolResult(ok=False, content=str(exc))

    if not target.exists():
        return ToolResult(ok=False, content=f"Directory not found: {path}")
    if not target.is_dir():
        return ToolResult(ok=False, content=f"Not a directory: {ctx.ws.rel(target)}")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        return ToolResult(ok=False, content="max_depth must be an integer >= 1.")

    lines: list[str] = []
    shown = 0
    omitted = 0

    def _visit(current: Path, depth: int) -> None:
        nonlocal shown, omitted
        try:
            entries = sorted(
                current.iterdir(),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError:
            return

        for entry in entries:
            is_dir = entry.is_dir()
            if is_dir and is_ignored_dir(entry.name):
                continue
            try:
                resolved = ctx.ws.resolve(str(entry))
            except WorkspaceError:
                continue

            if shown < _MAX_TREE_ENTRIES:
                suffix = "/" if is_dir else ""
                lines.append(f"{'  ' * depth}{entry.name}{suffix}")
                shown += 1
            else:
                omitted += 1

            if is_dir and depth + 1 < max_depth:
                _visit(resolved, depth + 1)

    _visit(target, 0)
    rel_root = ctx.ws.rel(target)
    header = "./" if rel_root == "." else f"{rel_root}/"
    if not lines:
        output = f"{header}\n(empty)"
    else:
        if omitted > 0:
            lines.append(f"... ({omitted} more)")
        output = f"{header}\n" + "\n".join(lines)

    return ToolResult(ok=True, content=output, data={"shown": shown, "omitted": omitted})


def search(
    ctx: ToolContext,
    pattern: str,
    path: str | None = ".",
    glob: str | None = None,
    ignore_case: bool = True,
    max_results: int = 50,
) -> ToolResult:
    """Search text files in the workspace using a Python regular expression."""
    if path is None or (isinstance(path, str) and not path.strip()):
        path = "."
    flags = re.IGNORECASE if ignore_case else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return ToolResult(ok=False, content=f"Invalid regular expression {pattern!r}: {exc}")

    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
        return ToolResult(ok=False, content="max_results must be an integer >= 1.")

    try:
        target = ctx.ws.resolve(path)
    except WorkspaceError as exc:
        return ToolResult(ok=False, content=str(exc))

    if not target.exists():
        return ToolResult(ok=False, content=f"Path not found: {path}")

    candidates = [target] if target.is_file() else _walk_workspace_files(ctx, target)
    matches: list[str] = []
    capped = False

    for file_path in candidates:
        rel_path = ctx.ws.rel(file_path)
        if glob and not _matches_glob(rel_path, file_path.name, glob):
            continue
        if not is_text_file(file_path):
            continue
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{rel_path}:{lineno}: {line[:_MAX_SEARCH_LINE_CHARS]}")
                if len(matches) >= max_results:
                    capped = True
                    break
        if capped:
            break

    if not matches:
        return ToolResult(ok=True, content="No matches found.", data={"matches": 0, "capped": False})

    output = "\n".join(matches)
    if capped:
        output += f"\n... (stopped at {max_results} results; narrow path, glob, or pattern)"

    return ToolResult(
        ok=True,
        content=output,
        data={"matches": len(matches), "capped": capped},
    )


def read_file(
    ctx: ToolContext,
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> ToolResult:
    """Read numbered lines from a text file inside the workspace (max 400 lines per call)."""
    try:
        resolved = ctx.ws.resolve(path)
    except WorkspaceError as exc:
        return ToolResult(ok=False, content=str(exc))

    if not resolved.exists():
        return ToolResult(ok=False, content=f"File not found: {path}")
    if not resolved.is_file():
        return ToolResult(ok=False, content=f"Not a file: {ctx.ws.rel(resolved)}")

    rel_path = ctx.ws.rel(resolved)
    if not is_text_file(resolved):
        return ToolResult(
            ok=False,
            content=f"Refused: {rel_path} is a binary file or exceeds 200 KB.",
        )

    if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
        return ToolResult(ok=False, content="start_line must be an integer >= 1.")
    if end_line is not None and (
        isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < start_line
    ):
        return ToolResult(ok=False, content="end_line must be an integer >= start_line.")

    try:
        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return ToolResult(ok=False, content=f"Failed to read {rel_path}: {exc}")

    total_lines = len(lines)
    if total_lines == 0:
        return ToolResult(
            ok=True,
            content=f"{rel_path} (empty file)",
            data={"path": rel_path, "total_lines": 0, "truncated": False},
        )
    if start_line > total_lines:
        return ToolResult(
            ok=False,
            content=f"start_line {start_line} exceeds file length ({total_lines} lines) in {rel_path}.",
        )

    max_end = start_line + _MAX_READ_LINES - 1
    requested_end = end_line if end_line is not None else total_lines
    actual_end = min(total_lines, requested_end, max_end)

    numbered = [f"{idx:4d} | {lines[idx - 1]}" for idx in range(start_line, actual_end + 1)]
    header = f"{rel_path} (lines {start_line}-{actual_end} of {total_lines}):"
    parts = [header, *numbered]

    truncated = actual_end < total_lines
    if truncated:
        parts.append(
            f"... (cut at line {actual_end} of {total_lines}; continue from line {actual_end + 1})"
        )

    return ToolResult(
        ok=True,
        content="\n".join(parts),
        data={
            "path": rel_path,
            "start_line": start_line,
            "end_line": actual_end,
            "total_lines": total_lines,
            "truncated": truncated,
        },
    )


def edit_file(ctx: ToolContext, path: str, old_text: str, new_text: str) -> ToolResult:
    """Replace an exact unique block of text in an existing workspace file."""
    try:
        resolved = ctx.ws.resolve(path)
    except WorkspaceError as exc:
        return ToolResult(ok=False, content=str(exc))

    rel_path = ctx.ws.rel(resolved)
    if _is_path_in_set(rel_path, ctx.protected_paths):
        return ToolResult(
            ok=False,
            content=f"Refused: {rel_path} is a protected path and must not be edited.",
        )

    if not resolved.exists():
        return ToolResult(ok=False, content=f"File not found: {rel_path}")
    if not resolved.is_file():
        return ToolResult(ok=False, content=f"Not a file: {rel_path}")
    if not is_text_file(resolved):
        return ToolResult(
            ok=False,
            content=f"Refused: {rel_path} is a binary file or exceeds 200 KB.",
        )
    if not old_text:
        return ToolResult(ok=False, content="old_text must not be empty.")

    try:
        raw_content = resolved.read_bytes().decode("utf-8", errors="strict")
    except (OSError, UnicodeDecodeError) as exc:
        return ToolResult(ok=False, content=f"Failed to read {rel_path}: {exc}")

    newline_style = "\r\n" if "\r\n" in raw_content else "\n"
    norm_content = raw_content.replace("\r\n", "\n")
    norm_old = old_text.replace("\r\n", "\n")
    norm_new = new_text.replace("\r\n", "\n")

    matches = norm_content.count(norm_old)
    if matches != 1:
        return ToolResult(
            ok=False,
            content=(
                f"Found {matches} matches for old_text in {rel_path}; "
                "old_text must match exactly once. Include a few more surrounding lines."
            ),
            data={"path": rel_path, "matches": matches},
        )

    updated_norm = norm_content.replace(norm_old, norm_new, 1)
    diff_lines = list(
        difflib.unified_diff(
            norm_content.splitlines(keepends=True),
            updated_norm.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )
    if len(diff_lines) > _MAX_DIFF_LINES:
        diff_text = "".join(diff_lines[:_MAX_DIFF_LINES]).rstrip() + "\n... (diff truncated)"
    else:
        diff_text = "".join(diff_lines).rstrip()

    final_content = (
        updated_norm.replace("\n", "\r\n") if newline_style == "\r\n" else updated_norm
    )
    try:
        resolved.write_bytes(final_content.encode("utf-8"))
    except OSError as exc:
        return ToolResult(ok=False, content=f"Failed to write {rel_path}: {exc}")

    ctx.changed_files.add(rel_path)
    summary = f"Edited {rel_path}:\n{diff_text}" if diff_text else f"Edited {rel_path} (no diff)."
    return ToolResult(ok=True, content=summary, data={"path": rel_path})


def write_file(ctx: ToolContext, path: str, content: str) -> ToolResult:
    """Create a new file (or overwrite one created earlier in this run)."""
    try:
        resolved = ctx.ws.resolve(path)
    except WorkspaceError as exc:
        return ToolResult(ok=False, content=str(exc))

    rel_path = ctx.ws.rel(resolved)
    if _is_path_in_set(rel_path, ctx.protected_paths):
        return ToolResult(
            ok=False,
            content=f"Refused: {rel_path} is a protected path and must not be edited.",
        )

    if resolved.exists():
        if resolved.is_dir():
            return ToolResult(ok=False, content=f"Cannot write to directory: {rel_path}")
        if not _is_path_in_set(rel_path, ctx.created_files):
            return ToolResult(
                ok=False,
                content=(
                    f"Refused: {rel_path} already exists. "
                    "Use edit_file to modify existing files."
                ),
            )

    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_bytes(content.encode("utf-8"))
    except OSError as exc:
        return ToolResult(ok=False, content=f"Failed to write {rel_path}: {exc}")

    ctx.created_files.add(rel_path)
    ctx.changed_files.add(rel_path)
    line_count = len(content.splitlines())
    return ToolResult(
        ok=True,
        content=f"Wrote {rel_path} ({line_count} lines).",
        data={"path": rel_path, "lines": line_count},
    )


def run_check(ctx: ToolContext, command: str) -> ToolResult:
    """Run an allowlisted verification command and format its result."""
    res = ctx.runner.run(command)
    ctx.commands.append(res)

    lines = [f"$ {res.command}"]
    if res.refused_reason is not None:
        lines.append(f"REFUSED: {res.refused_reason}")
        ok = False
    elif res.timed_out:
        lines.append(f"TIMED OUT after {res.duration_s:.2f}s")
        ok = False
    else:
        lines.append(f"exit code: {res.exit_code} ({res.duration_s:.2f}s)")
        ok = True

    if res.stdout:
        lines.append(f"stdout:\n{res.stdout.rstrip()}")
    if res.stderr:
        lines.append(f"stderr:\n{res.stderr.rstrip()}")
    if not res.stdout and not res.stderr and res.refused_reason is None:
        lines.append("(no output)")
    if res.truncated:
        lines.append("[output truncated]")

    return ToolResult(
        ok=ok,
        content="\n".join(lines),
        data={
            "command": res.command,
            "exit_code": res.exit_code,
            "timed_out": res.timed_out,
            "truncated": res.truncated,
            "refused_reason": res.refused_reason,
            "duration_s": res.duration_s,
        },
    )


TOOLS: dict[str, ToolSpec] = {
    "list_files": ToolSpec(
        name="list_files",
        description=(
            "List files and directories inside the repository as an indented tree. "
            "Use this first to understand project layout. Skips ignored directories "
            "like .git, .venv, and __pycache__, and stops at 300 entries."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative directory path to list (default '.').",
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum directory depth to traverse (default 3, min 1).",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        group="read",
        handler=list_files,
    ),
    "search": ToolSpec(
        name="search",
        description=(
            "Search text files in the repository with a Python regex. "
            "Use this to find symbol definitions, references, or error messages. "
            "Returns up to max_results (default 50) formatted as path:line: text."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Python regular expression to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Relative directory or file path to search (default '.').",
                },
                "glob": {
                    "type": "string",
                    "description": "Optional filename or path glob filter such as '*.py'.",
                },
                "ignore_case": {
                    "type": "boolean",
                    "description": "Case-insensitive matching (default true).",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matches to return (default 50).",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        group="read",
        handler=search,
    ),
    "read_file": ToolSpec(
        name="read_file",
        description=(
            "Read numbered lines from a text file in the repository. "
            "Use this before editing any file. Returns at most 400 lines per call; "
            "if truncated, call again with start_line set to the indicated continuation line."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path of the file to read.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based starting line number (default 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive ending line number (optional).",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        group="read",
        handler=read_file,
    ),
    "edit_file": ToolSpec(
        name="edit_file",
        description=(
            "Edit an existing file by replacing old_text with new_text. "
            "Use only after reading the file. old_text must match exactly once; "
            "include a few surrounding lines so the match is unique. Cannot edit protected paths."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path of the existing file to edit.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing snippet to replace (must occur once).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement snippet.",
                },
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
        group="write",
        handler=edit_file,
    ),
    "write_file": ToolSpec(
        name="write_file",
        description=(
            "Create a brand-new file in the repository (or overwrite a file created earlier "
            "in this same run). Refuses to overwrite pre-existing files; use edit_file for those."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path of the new file to write.",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to write to the file.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        group="write",
        handler=write_file,
    ),
    "run_check": ToolSpec(
        name="run_check",
        description=(
            "Run an allowlisted test or lint command in the repository root (such as "
            "'python -m pytest -q', 'ruff check', or 'mypy'). Shell operators like ; | & > < "
            "are forbidden. Returns exit code, stdout, and stderr."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Allowlisted command string to run.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        group="read",
        handler=run_check,
    ),
    "submit_plan": ToolSpec(
        name="submit_plan",
        description=(
            "Submit a concise implementation plan before making any file edits. "
            "Use after exploring the repository and reproducing existing test behavior."
        ),
        parameters={
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Brief summary of the proposed fix or change.",
                },
                "files_to_change": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Relative paths of files expected to be modified or created.",
                },
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered implementation steps.",
                },
                "assumptions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Key assumptions or edge cases to watch.",
                },
                "check_command": {
                    "type": "string",
                    "description": "Allowlisted command to verify the change.",
                },
            },
            "required": [
                "summary",
                "files_to_change",
                "steps",
                "assumptions",
                "check_command",
            ],
            "additionalProperties": False,
        },
        group="control",
        handler=None,
    ),
    "ask_user": ToolSpec(
        name="ask_user",
        description=(
            "Ask the user a clarifying question when requirements are ambiguous or blocked "
            "and cannot be resolved from the repository."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Clear, specific question for the user.",
                },
            },
            "required": ["question"],
            "additionalProperties": False,
        },
        group="control",
        handler=None,
    ),
    "finish": ToolSpec(
        name="finish",
        description=(
            "Finish the task and present a final summary after edits and verification "
            "checks are complete."
        ),
        parameters={
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Summary of changes made and verification results.",
                },
            },
            "required": ["summary"],
            "additionalProperties": False,
        },
        group="control",
        handler=None,
    ),
}


def openai_schemas(names: list[str]) -> list[dict[str, Any]]:
    """Return OpenAI chat-completions tool definitions for the requested tool names."""
    schemas: list[dict[str, Any]] = []
    for name in names:
        if name not in TOOLS:
            raise KeyError(f"Unknown tool: {name!r}")
        spec = TOOLS[name]
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
        )
    return schemas


def execute(name: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Validate and execute a named tool, turning any error into ToolResult(ok=False)."""
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(ok=False, content=f"Unknown tool: {name}")
    if spec.handler is None:
        return ToolResult(
            ok=False,
            content=f"Tool {name!r} is a control tool and cannot be executed directly.",
        )
    if not isinstance(args, dict):
        return ToolResult(
            ok=False,
            content=f"Invalid arguments for {name}: expected an object.",
        )

    required = spec.parameters.get("required", [])
    missing = [key for key in required if key not in args or args[key] is None]
    if missing:
        return ToolResult(
            ok=False,
            content=f"Missing required argument(s) for {name}: {', '.join(missing)}",
        )

    allowed_props = spec.parameters.get("properties", {})
    unexpected = [key for key in args if key not in allowed_props]
    if unexpected:
        return ToolResult(
            ok=False,
            content=f"Unexpected argument(s) for {name}: {', '.join(unexpected)}",
        )

    try:
        result = spec.handler(ctx, **args)
    except Exception as exc:
        msg = redact(f"Tool {name} failed: {type(exc).__name__}: {exc}".splitlines()[0], ctx.cfg)
        return ToolResult(ok=False, content=msg)

    return ToolResult(
        ok=result.ok,
        content=redact(result.content, ctx.cfg),
        data=result.data,
    )
