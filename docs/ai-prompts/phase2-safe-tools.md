# Phase 2 prompt for Antigravity: safe workspace, command runner, tools

Paste everything below the line into Antigravity.

---

Phase 1 of miniagent is done and reviewed. Now build Phase 2 only: the safety layer and the tools the model will call. Same hard rules as before (own loop, no agent frameworks, no coding-agent CLIs, no secrets in code or logs, small readable modules). The agent loop itself is NOT part of this phase. Note: development is on Windows, so all path logic must work on Windows and Linux.

## 0. Housekeeping
Move `phase1-skeleton.md` from the repo root to `docs/ai-prompts/phase1-skeleton.md` (we keep prompts as a record of AI assistance). Save this prompt as `docs/ai-prompts/phase2-safe-tools.md`.

## 1. `src/miniagent/workspace.py`: the path jail
- `class WorkspaceError(Exception)`.
- `class Workspace(root)`: `self.root = Path(root).resolve(strict=True)`; must be a directory.
- `resolve(path: str) -> Path`: accepts relative paths (and absolute ones only if inside root). Join with root, `resolve()`, then check it is inside root using `Path.is_relative_to` on normalised paths (use `os.path.normcase` so Windows case differences don't break it). This also catches symlinks that point outside. Refuse with `WorkspaceError` if:
  - it is outside root;
  - any path part is `.git`;
  - the name looks secret: `.env` and `.env.*` (but allow `.env.example`), `*.pem`, `*.key`, `id_rsa*`, `id_ed25519*`, `credentials.json`.
- `rel(path: Path) -> str`: path relative to root with forward slashes (used in every message shown to the model or user).
- `IGNORED_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", "dist", "build"}` plus anything ending in `.egg-info`.
- `is_text_file(path)`: false if the first 8 KB contain a NUL byte or the file is over 200 KB.

## 2. `src/miniagent/runner.py`: safe command execution
- `@dataclass CommandResult`: `command: str`, `argv: list[str]`, `exit_code: int | None`, `stdout: str`, `stderr: str`, `duration_s: float`, `timed_out: bool`, `truncated: bool`, `refused_reason: str | None`.
- `DEFAULT_ALLOWLIST` of argv prefixes: `["python","-m","pytest"]`, `["pytest"]`, `["python","-m","unittest"]`, `["python","-m","py_compile"]`, `["npm","test"]`, `["npm","run","test"]`, `["go","test"]`, `["cargo","test"]`, `["ruff","check"]`, `["mypy"]`. Comparison ignores a trailing `.exe` and treats `python3` and `py` as `python`. The allowlist is a constructor argument so Phase 3 can add the detected test command.
- `class Runner(workspace, cfg, allowlist=DEFAULT_ALLOWLIST)` with `run(command: str) -> CommandResult`. It never raises for a bad command; it returns a result with `refused_reason` set instead.
  - Refuse if the raw string contains any of: `;` `|` `&` `>` `<` `` ` `` `$(` or a newline.
  - Split with `shlex.split`. Refuse if the argv does not start with an allowlisted prefix.
  - Replace `python` with the right interpreter: the target repo's own `.venv` or `venv` Python if it exists (`Scripts/python.exe` on Windows, `bin/python` elsewhere), otherwise `sys.executable`.
  - `subprocess.run(argv, cwd=workspace.root, shell=False, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=cfg.command_timeout_s, env=scrubbed_env)`.
  - `scrubbed_env`: copy of `os.environ` with every variable removed whose name contains `KEY`, `TOKEN`, `SECRET`, `PASSWORD` or `CREDENTIAL` (case-insensitive).
  - On timeout: `timed_out=True`, `exit_code=None`, keep any partial output.
  - Truncate stdout and stderr to `cfg.max_output_chars`, keeping the first 2,000 and the last 6,000 characters with a `\n... [N characters cut] ...\n` marker in between (test summaries live at the end). Set `truncated=True` when that happens.
  - Run every output string through `config.redact` before returning.

## 3. `src/miniagent/tools.py`: tool definitions and implementations
- `@dataclass ToolContext`: `ws: Workspace`, `runner: Runner`, `cfg: Config`, `protected_paths: set[str]` (relative paths the agent must not edit; filled from git in Phase 3, empty for now), `created_files: set[str]`, `changed_files: set[str]`, `commands: list[CommandResult]`.
- `@dataclass ToolResult`: `ok: bool`, `content: str` (what the model will see), `data: dict | None = None` (optional structured info for logs).
- `@dataclass ToolSpec`: `name`, `description`, `parameters` (JSON Schema dict), `group` (`"read"`, `"write"` or `"control"`), `handler` (callable or `None`).
- Implement these handlers. Each returns a `ToolResult`, never raises, and all paths go through `ws.resolve`:
  - `list_files(path=".", max_depth=3)`: indented tree, directories end with `/`, skips `IGNORED_DIRS`, max 300 entries then `... (N more)`.
  - `search(pattern, path=".", glob=None, ignore_case=True, max_results=50)`: Python regex over text files; results as `rel/path.py:LINE: text` (line text cut to 200 chars). An invalid regex gives `ok=False` with the regex error.
  - `read_file(path, start_line=1, end_line=None)`: numbered lines (`  12 | code`), at most 400 lines per call; when cut, say which line to continue from. Refuse non-text files.
  - `edit_file(path, old_text, new_text)`: file must exist and must not be in `protected_paths`. `old_text` must occur exactly once; if 0 or more than 1 times, return `ok=False` and say how many matches and to include more surrounding lines. Keep the file's existing newline style (`\r\n` vs `\n`). On success add to `changed_files` and return a short unified diff of the change (`difflib.unified_diff`).
  - `write_file(path, content)`: only for NEW files, or files this run created itself (`created_files`). Refuse to overwrite any other existing file and tell the model to use `edit_file`. Create parent folders inside the workspace if needed. Add to `created_files` and `changed_files`.
  - `run_check(command)`: calls `runner.run`, appends the result to `ctx.commands`, and returns a readable block: the command, `exit code: N` (or `TIMED OUT` / `REFUSED: reason`), then stdout and stderr. `ok` is `True` only if the command actually ran (even if tests failed); the exit code is what tells pass from fail.
- Also define the specs (schemas only, `handler=None`; the loop handles them in Phase 4) for:
  - `submit_plan(summary, files_to_change: list[str], steps: list[str], assumptions: list[str], check_command)` (group `"control"`)
  - `ask_user(question)` (group `"control"`)
  - `finish(summary)` (group `"control"`)
- `TOOLS: dict[str, ToolSpec]`, `openai_schemas(names: list[str]) -> list[dict]` returning OpenAI-format tool definitions, and `execute(name, args, ctx) -> ToolResult` that checks the tool exists, checks required args, calls the handler, and turns any unexpected exception into `ok=False` with a one-line error.
- Write tool descriptions for a model: say what the tool does, when to use it, and its limits (for example `edit_file`: "old_text must match exactly once; include a few surrounding lines").

## 4. Tests (`tests/`), no network
- `test_workspace.py`: `../outside.txt`, an absolute path outside root, `.git/config`, `.env` and `sub/.env.local` are refused; `.env.example` and `src/a.py` are allowed; a symlink pointing outside is refused (skip the symlink test if the OS won't let us create one).
- `test_runner.py`: refused: `rm -rf .`, `curl http://x`, `python -m pytest; del x`, `python -m pytest | more`, `python -c "print(1)"`. Allowed: `python -m pytest -q` on a temp copy of the sample repo returns exit code 1 with `test_median_even` in the output. Timeout works (use a custom allowlist with `["python","-c"]` and a sleep longer than a 1-second timeout). An env var named `FAKE_API_KEY` is not visible to the child process. Truncation keeps head and tail.
- `test_tools.py`: `list_files` skips `.git` and `__pycache__`; `search` finds `def divide`; `read_file` numbers lines and cuts at 400; `edit_file` success returns a diff, 0 matches and 2 matches fail with counts, a protected path is refused, CRLF files stay CRLF; `write_file` creates a new file but refuses to overwrite an existing one; `execute` with an unknown tool or a missing argument returns `ok=False`. Use `tmp_path` and `scripts/make_sample_repo.py` (or a copy of the template) for fixtures. Never touch the real `examples/` folder in tests.

## 5. Demo script
`scripts/demo_tools.py REPO`: builds a context for `REPO` and prints, one after another: `list_files`, `search("def divide")`, `read_file("mathutils/calc.py")`, `run_check("python -m pytest -q")`, `read_file("../secrets.txt")` (must be refused), `run_check("python -m pytest -q; echo hacked")` (must be refused).

## When done, show me
1. `pytest -q` output for the agent repo.
2. Full output of `python scripts/demo_tools.py D:\tmp\sample_target`.
3. The full contents of `workspace.py` and `runner.py` (these are the safety-critical files, I want to review them line by line).

Do not start Phase 3.
