# Phase 3 prompt for Antigravity: two Phase 2 fixes, then git guard, project detection, baseline tests

Paste everything below the line into Antigravity.

---

Phase 2 is reviewed and approved, with two fixes to make first. Then build Phase 3 only. Same hard rules as before: our own loop, no agent frameworks, no coding-agent CLIs, no secrets in code or logs, small readable modules, and everything must work on Windows. Save this prompt as docs/ai-prompts/phase3-repo-awareness.md.

## Part A: fixes to runner.py

A1. **Windows backslashes.** `shlex.split` in POSIX mode treats `\` as an escape, so `python -m pytest tests\test_calc.py` becomes `teststest_calc.py`. Before splitting, replace every `\` in the command with `/`. Python, pytest and git on Windows all accept forward slashes. Add a test for this.

A2. **Path arguments must stay inside the repo.** An allowlisted command can still point outside the repo through its arguments. For example, `pytest --basetemp=C:/Users` makes pytest delete that folder. After the allowlist check, look at every argument after the allowlisted prefix. If it is an option of the form `--opt=value`, check only the value. Refuse the command if the argument (or value) is:

- an absolute path (`os.path.isabs`, or it starts with a drive letter like `C:`), or
- a path containing a `..` segment.

Do not check whether the path exists; that would be a different rule. Add tests: `pytest --basetemp=C:/x`, `python -m pytest ../other` and `python -m pytest /etc` are refused, and `python -m pytest tests/test_calc.py -k divide` is allowed.

## Part B: Phase 3

B1. **`src/miniagent/gitguard.py`**: protect the user's existing work

This module runs git itself through `subprocess.run` with a list of arguments. It is not a tool the model can call. It may only use read-only git subcommands: put `ALLOWED_GIT_SUBCOMMANDS = {"rev-parse", "status", "diff", "ls-files"}` in a constant, and have one private `_git(*args)` helper that refuses anything else. It must never run `reset`, `checkout`, `stash`, `clean`, `commit`, `add` or `restore`.

- `class GitError(Exception)`.
- `@dataclass GitSnapshot`: `head: str | None` (`None` for a repo with no commits), `dirty: dict[str, str]` (relative path with forward slashes, mapped to a status like `M`, `A`, `D`, `??`).
- `class GitGuard(workspace)`:
  - `ensure_repo()`: run `git rev-parse --show-toplevel`. Raise `GitError("Not a git repository: ...")` if git fails. Also raise if the toplevel is not the workspace root (compare normalised paths), because then paths would not line up.
  - `snapshot() -> GitSnapshot`: run `git status --porcelain=v1 -z --untracked-files=all` and parse it. The `-z` output is NUL-separated, and renames take two entries. Every file listed (modified, staged, deleted, untracked) counts as dirty.
  - `protected_paths(snapshot) -> set[str]`: the dirty paths. These are the user's uncommitted work, and the agent must not edit them.
  - `diff_for(paths: set[str], created: set[str]) -> str`: a unified diff of only the files the agent touched. For tracked files use `git diff -- <paths>`. For files the agent created (untracked), build a new-file diff with `difflib.unified_diff` against an empty file, with headers `--- /dev/null` and `+++ b/<path>`. Never include files outside these sets, so the user's earlier changes never appear in our patch.
  - `write_patch(diff: str, dest: Path)`: writes the patch file. The caller decides where; it will be `runs/<timestamp>/changes.patch` in the AGENT repo, not inside the target repo.

B2. **`src/miniagent/detect.py`**: understand the project without hard-coded paths

- `@dataclass ProjectInfo`: `languages: list[str]` (most files first), `test_command: str | None`, `evidence: list[str]` (human-readable reasons, for example `"pytest.ini found"`), `instruction_files: list[str]` (relative paths), `notes: list[str]`.
- `detect(ws) -> ProjectInfo`. Walk the repo with the Phase 2 ignore rules, count file extensions to guess languages, then pick the test command with these rules, first match wins:
  - Python: `pytest.ini`, a `[tool.pytest.ini_options]` section in `pyproject.toml`, `setup.cfg` or `tox.ini` with a `[pytest]`/`[tool:pytest]` section, or any `test_*.py` / `*_test.py` file. Command: `python -m pytest -q`.
  - Node: `package.json` whose `scripts.test` exists and is not npm's default `echo "Error: no test specified" && exit 1`. Command: `npm test`.
  - Go: `go.mod`. Command: `go test ./...`.
  - Rust: `Cargo.toml`. Command: `cargo test`.
  - Otherwise `None`, with a note saying no test command was found. If a `Makefile` has a `test:` target, add a note but do not use it (`make` is not allowlisted).
  - Instruction files: collect any that exist from `README*`, `CONTRIBUTING*`, `AGENTS.md`, `CLAUDE.md`, `.github/copilot-instructions.md`, `docs/*.md` (max 5 from docs). The loop will show them to the model in Phase 4.

B3. **`src/miniagent/testcompare.py`**: before vs after, per test

- `@dataclass TestRun`: `command`, `exit_code: int | None`, `failed: set[str]` (test ids that failed or errored), `summary: str` (for example `1 failed, 9 passed`), `parsed: bool` (True if we could read per-test results), `timed_out: bool`, `refused: bool`.
- `from_command_result(result: CommandResult) -> TestRun`:
  - If the output looks like pytest, collect ids from lines starting with `FAILED ` and `ERROR ` in the short summary (the id is the text up to ` - `, with `\` changed to `/`). Take the last line matching pytest's summary (`N failed`, `N passed`, `N error`, `no tests ran`, ...) as summary. `parsed=True`. If you add flags, keep the command the user sees; `-q` output already includes the short summary.
  - Exit code 5 from pytest means "no tests collected": `parsed=True`, empty `failed`, summary `"no tests collected"`.
  - Any other runner: `parsed=False`, `failed` empty, `summary` is the last non-empty output line.
- `@dataclass Comparison`: `introduced: set[str]`, `fixed: set[str]`, `still_failing: set[str]`, `verdict: str`, `explanation: str`.
- `compare(baseline: TestRun | None, after: TestRun) -> Comparison` with these verdicts:
  - `"no_new_failures"`: both parsed and `after.failed - baseline.failed` is empty, and `after` did not time out.
  - `"new_failures"`: both parsed and there are introduced failures. A test the agent added that fails counts as introduced.
  - `"passed_unparsed"`: not parsed, but exit code 0.
  - `"failed_unparsed"`: not parsed and exit code not 0. Use the baseline exit code to say in explanation whether it was already failing before.
  - `"unknown"`: after timed out or was refused, or there is no test command. The explanation is one or two plain sentences, for example `"1 test was already failing before the change (tests/test_stats.py::test_median_even); no new failures."`

B4. **`src/miniagent/preflight.py`**: tie it together

- `@dataclass Preflight`: `ws`, `git: GitGuard`, `snapshot: GitSnapshot`, `project: ProjectInfo`, `runner: Runner`, `baseline: TestRun | None`.
- `run_preflight(repo_path, cfg) -> Preflight`: `Workspace`, then `ensure_repo`, `snapshot`, `detect`, then a `Runner` whose allowlist is `DEFAULT_ALLOWLIST` plus the detected test command's argv, then run the baseline tests once (if there is a test command). No model calls in this module.
- Update `ToolContext` creation so that `protected_paths` comes from the snapshot. `write_file` must also refuse protected paths (an untracked file the user created counts as theirs).
- In `cli.py`, without `--ping`, run preflight and print a readable rich report: repo, HEAD, protected files (or `"working tree clean"`), languages, test command plus evidence, instruction files, baseline summary and baseline failing test ids. Then print `"Agent loop not implemented yet (Phase 4)"`. A `GitError` or `WorkspaceError` gives a clear message and exit code 2.

B5. **Tests, no network**

- `test_gitguard.py`: build temp git repos in `tmp_path` (set `user.name`/`user.email` with `git -c` options so it works on any machine; skip the module if `git` isn't installed). Check that a non-git folder raises `GitError`; a clean repo has no protected paths; a modified tracked file, a staged file and an untracked file all show up as protected; a filename with spaces parses correctly; `diff_for` includes the agent's edit and an agent-created file but not a file the user had already modified; `_git("reset", ...)` raises.
- `test_detect.py`: small fixture folders for Python (`pytest.ini`), Node with a real test script, Node with npm's default "no test specified" script (gives `None`), Go, and an empty repo (gives `None` with a note). `README` is found as an instruction file.
- `test_testcompare.py`: use captured pytest outputs as strings (include a Windows-style `tests\test_x.py` id). Cover: a baseline failure that stays failing gives `no_new_failures`; a new failure gives `new_failures`; a fixed test lands in `fixed`; exit code 5; a timed-out run gives `unknown`; non-pytest output falls back to exit codes.
- `test_preflight.py`: on a fresh sample repo (from `scripts/make_sample_repo.py`), preflight finds `python -m pytest -q` and a baseline with exactly `tests/test_stats.py::test_median_even` failing.

## When done, show me

1. `pytest -q` output for the agent repo.
2. In `D:\tmp\sample_target`, add a line to `README.md` and create an untracked `notes.txt` (this simulates the user's own unsaved work). Then show the output of `.venv\Scripts\miniagent.exe --repo D:\tmp\sample_target --task "test"`. I expect both files listed as protected and one baseline failure.
3. Full contents of `gitguard.py` and `testcompare.py`.
4. The diff of `runner.py` for the two Part A fixes.

Do not start Phase 4.
