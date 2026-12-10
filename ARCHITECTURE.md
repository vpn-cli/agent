# Architecture

## Overview

**miniagent** is a single-process, two-stage coding agent implemented directly in Python without an external agent framework. Before any model call runs, a deterministic preflight phase validates the target git repository, snapshots pre-existing uncommitted files, detects the language and test command, and captures a per-test baseline. The agent loop then runs in an explore-and-plan stage until `submit_plan` is accepted, unlocks file-editing tools for the edit stage, verifies changes independently through the harness after `finish` (with up to 3 bounded repair rounds on failures or missing baseline tests), and writes a factual report and scoped patch to the agent's own `runs/` directory.

```mermaid
flowchart TD
    A[Preflight: Workspace, GitGuard snapshot, detect, baseline run] --> B[Explore Stage: read-only tools + submit_plan]
    B -->|submit_plan rejected| B
    B -->|submit_plan accepted| C[Edit Stage: read + edit_file/write_file + finish]
    C -->|text-only reply| N[Nudge + next call tool_choice='required']
    N -->|2nd text reply| S[Stop: stalled]
    N -->|tool call| C
    C -->|budget or LLM error| H[Final check if needed + decide_status]
    C -->|finish called| V[Harness verification: run test command with -rA]
    V -->|new_failures or missing tests and rounds < 3| R[Append repair message, repair_rounds += 1]
    R --> C
    V -->|pass, max rounds, or non-repairable| H
    S --> H
    H --> P[Write changes.patch, summary.md, log.jsonl, console.txt]
```

## The Agent Loop Step by Step

1. **Initialization (`Agent.run` in `src/miniagent/agent.py`):**
   - Builds `ToolContext` from `Preflight` (including `protected_paths`) and seeds `ctx.commands` with the harness baseline command (`origin="harness"`).
   - Initializes `messages` with `[SYSTEM_PROMPT, build_context_message(task, preflight, interactive)]`.
   - Starts in `stage = "explore"` with `tool_choice = "auto"`.
2. **Stage-Specific Tool Lists:**
   - `EXPLORE_TOOLS`: `list_files`, `search`, `read_file`, `run_check`, `submit_plan` (plus `ask_user` if `--interactive`).
   - `EDIT_TOOLS`: `list_files`, `search`, `read_file`, `edit_file`, `write_file`, `run_check`, `finish` (plus `ask_user` if `--interactive`).
   - Only the schemas for the active stage are sent to the model. Calling a locked tool (such as `edit_file` before `submit_plan`) returns an explicit error message and never touches disk.
3. **The Plan Gate (`_handle_submit_plan`):**
   - Validates non-empty `summary` and `steps` (stripping leading numbering like `1.`, `1)`, or `Step 1:`).
   - Normalizes `files_to_change` and rejects the plan if any path matches `protected_paths`.
   - On acceptance, logs the plan panel, switches to `stage = "edit"`, and reminds the model to implement only what the task asks.
4. **Budgets & Limits (`Config` in `src/miniagent/config.py`):**
   - `max_tool_calls`: `40` (overridable via `--max-steps`).
   - `max_repair_rounds`: `3`.
   - `command_timeout_s`: `120`.
   - `max_output_chars`: `8000` (truncation keeps first `2000` and last `6000` chars).
5. **Stall Handling (`tool_choice="required"`):**
   - When the model returns no tool calls, `text_only_streak` increments.
   - After the first text-only reply, the harness appends an explicit nudge (`"You replied with text. You must call a tool now. If the work is complete, call the finish tool (as a function call, not as text)."`) and sets `tool_choice = "required"` for the next `LLMClient.chat` call (falling back to `"auto"` with a warning if a provider rejects it with HTTP 400).
   - Once any tool call arrives, `text_only_streak` resets to `0` and `tool_choice` resets to `"auto"`.
   - Two consecutive text-only replies end the loop with `stop_reason = "stalled"`.
6. **Early Breaks & OpenAI Tool-Call Invariant:**
   - When `finish` is called or the tool budget hits `max_tool_calls` mid-message, `_append_skipped_tool_results` emits `{"role": "tool", "tool_call_id": ..., "content": "Skipped: ..."}` for every remaining tool call so subsequent repair or inspection calls remain valid.
7. **What Ends a Run (`stop_reason`):**
   - `finished`: model called `finish` and harness verification completed (or repair rounds exhausted).
   - `stalled`: two consecutive text-only replies.
   - `budget_exhausted`: `tool_calls_used >= max_tool_calls`.
   - `llm_error`: unrecoverable provider error after retries and fallback.

## Tools

| Tool | Stage | What it does | Safety rule |
| --- | --- | --- | --- |
| `list_files` | explore, edit | Indented directory tree (empty/missing path defaults to `.`), max 300 entries. | Resolves via `Workspace.resolve`; skips `.git`, `.venv`, `__pycache__`, etc. |
| `search` | explore, edit | Python regex search over text files (empty/missing path defaults to `.`), max 50 matches. | Resolves via `Workspace.resolve`; skips ignored dirs and binary/oversized (>200 KB) files. |
| `read_file` | explore, edit | Numbered lines up to 400 lines per call. | Resolves via `Workspace.resolve`; refuses binary/oversized files and `.git`/secret paths. |
| `run_check` | explore, edit | Executes a check command in repo root and records `CommandResult` (`origin="agent"`). | Runs through `Runner.run` (`shell=False`, allowlist, scrubbed env, path-arg check, timeout). |
| `submit_plan` | explore | Submits summary, `files_to_change`, steps, assumptions, and `check_command`. | Rejects plans listing any path in `protected_paths`; unlocks edit stage only when valid. |
| `edit_file` | edit | Replaces one exact unique `old_text` block with `new_text`, preserving CRLF/LF. | Refuses `protected_paths`, missing/non-text files, and 0 or >1 matches. |
| `write_file` | edit | Creates a new file or overwrites one created earlier in the same run. | Refuses `protected_paths` and any pre-existing file not in `created_files`. |
| `ask_user` | explore, edit (`--interactive`) | Prints question and reads user input in interactive mode. | In non-interactive mode, logs the question to `notes` and refuses without blocking. |
| `finish` | edit | Signals completion with an agent explanation summary. | Does not set final status; triggers mandatory harness verification. |

## Verification Design

1. **Harness `-rA` pytest runs:** `testcompare.harness_test_command` appends `-rA` to pytest commands for the baseline and every post-`finish` verification run so pytest prints `PASSED <id>` lines alongside `FAILED` and `ERROR` lines. The agent-facing `ProjectInfo.test_command` remains unchanged, while the report's command table records the exact command executed.
2. **Per-test parsing (`testcompare.from_command_result`):**
   - For pytest runs, populates `TestRun.passed` and `TestRun.failed` (normalizing `\` to `/`) and extracts the pytest summary line (`parsed=True`). Exit code 5 produces `summary="no tests collected"`, `parsed=True`.
   - Non-pytest commands (`npm test`, `go test ./...`, `cargo test`) fall back to `parsed=False` with the last non-empty output line.
3. **Comparison (`testcompare.compare`):** When both baseline and after are parsed:
   - `introduced = after.failed - baseline.failed`
   - `fixed = baseline.failed & after.passed` (requires the test to actually pass, so deleting a failing test never counts as fixed)
   - `still_failing = after.failed & baseline.failed`
   - `missing = (baseline.passed | baseline.failed) - (after.passed | after.failed)`
   - Verdicts: `"new_failures"`, `"no_new_failures"`, `"passed_unparsed"`, `"failed_unparsed"`, or `"unknown"`.
4. **Repair loop:** If edits occurred and `verdict == "new_failures"`, `verdict == "failed_unparsed"` with `baseline.exit_code == 0`, or `missing` is non-empty (and `repair_rounds < max_repair_rounds` and budget remains), the harness appends a structured repair message with the failing/missing IDs and last 40 lines of output and re-enters the edit loop.
5. **Final status (`decide_status` in `src/miniagent/agent.py`):**
   - `NO_CHANGE`: `changed_files` and `created_files` are both empty.
   - `UNVERIFIED`: `stop_reason` is `llm_error` or `stalled`; or `budget_exhausted` without failing verification; or no test command; or `verdict == "unknown"` / `failed_unparsed` on an already-failing/missing baseline; or `missing` is non-empty (`"N test(s) from the baseline no longer run: <ids>"`).
   - `FAILED`: files changed and `verdict == "new_failures"` (or `failed_unparsed` when baseline exited `0`) after repair rounds or budget ran out.
   - `VERIFIED`: files changed, `stop_reason == "finished"`, `verdict` is `"no_new_failures"` or `"passed_unparsed"`, and `missing` is empty.
   - Model `finish` claims and `run_check` invocations are logged for transparency, never used to decide `RunResult.status`.

## Safety Boundaries and Enforcement

| Boundary | Enforcement |
| --- | --- |
| Path jail & secret file blocking | `Workspace.resolve`, `_is_secret_name`, and `Workspace.rel` in [src/miniagent/workspace.py](src/miniagent/workspace.py) |
| Protected user work (tracked + untracked) | `GitGuard.snapshot`, `GitGuard.protected_paths`, and `is_generated_path` in [src/miniagent/gitguard.py](src/miniagent/gitguard.py); checked in `edit_file`, `write_file`, and `Agent._handle_submit_plan` |
| Read-only git access | `ALLOWED_GIT_SUBCOMMANDS` and `GitGuard._git` in [src/miniagent/gitguard.py](src/miniagent/gitguard.py) |
| Command allowlist & no shell | `DEFAULT_ALLOWLIST`, `_FORBIDDEN_SUBSTRINGS`, `_is_unsafe_path_value`, and `Runner.run` (`shell=False`) in [src/miniagent/runner.py](src/miniagent/runner.py) |
| Environment scrubbing & output redaction | `_scrubbed_env` in [src/miniagent/runner.py](src/miniagent/runner.py); `redact` in [src/miniagent/config.py](src/miniagent/config.py); `RunLogger._sanitize_data` and `RunLogger.save_console` in [src/miniagent/logger.py](src/miniagent/logger.py) |
| Plan gate & tool-call budgets | `Agent._tools_for_stage`, `_LOCKED_BEFORE_PLAN`, and loop counters in [src/miniagent/agent.py](src/miniagent/agent.py) |
| Independent status verdict | `decide_status` in [src/miniagent/agent.py](src/miniagent/agent.py) and `build_report` in [src/miniagent/report.py](src/miniagent/report.py) |

## Model and Framework Choice

- **Custom loop over frameworks:** Writing our own ~600-line loop in `agent.py` avoids hidden prompts, dependency weight, and opaque retry behavior, making every tool schema, budget check, and verification rule easy to inspect and modify live.
- **Single OpenAI-compatible adapter (`LLMClient` in `src/miniagent/llm.py`):** Both Gemini (`generativelanguage.googleapis.com/v1beta/openai/`) and Groq (`api.groq.com/openai/v1`) expose OpenAI-compatible chat-completions endpoints, so one `openai.OpenAI` adapter serves both providers without importing `openai` anywhere else.
- **Sticky fallback:** Once retries on the primary provider fail and fallback succeeds, `LLMClient` switches `_active_provider`, `_active_model`, and `_active_api_key` to the fallback provider for the rest of the run rather than repeatedly paying primary retry delays on every turn.
- **Gemini thought signatures:** Gemini models attach `extra_content.google.thought_signature` to tool calls and reject follow-up requests with HTTP 400 if those fields are altered or dropped. `_dump_assistant_message` preserves the raw `model_dump(exclude_none=True)` payload as `LLMResponse.assistant_message`, and `Agent.run` replays it verbatim into `messages`. When sending history to non-Gemini providers (such as Groq after fallback), `_prepare_messages` deep-copies the list and strips `extra_content` without mutating the stored history.

## Key Design Decisions and Trade-Offs

- **Exact-match `edit_file` vs whole-file writes:** Requiring a unique `old_text` match prevents accidental deletions in large files and produces minimal diffs, while `write_file` is restricted to new files (or files created in the same run). Trade-off: models occasionally misquote whitespace and need a retry.
- **Protecting untracked files too:** Treating untracked files from `git status` (except ignored build/cache artifacts via `is_generated_path`) as protected avoids clobbering a user's unsaved notes or WIP files. Trade-off: the agent cannot overwrite an existing untracked file unless it created it itself.
- **Refusing command path arguments outside the repo:** Checking arguments after the allowlisted command prefix prevents commands like `pytest --basetemp=C:/...` or `../other` from touching outside directories. Trade-off: legitimate cross-repo arguments are intentionally blocked.
- **Harness verification vs trusting the model:** The model's `run_check` calls and `finish` summary never determine `RunResult.status`; only the harness's baseline-vs-after `compare` + `decide_status` does. This guarantees `VERIFIED` is grounded in observed test execution.
- **Fixed tool budget vs adaptive budget:** A hard cap (`max_tool_calls=40`, `max_repair_rounds=3`) bounds latency and API cost predictably. Trade-off: large multi-file tasks may hit `budget_exhausted` (`UNVERIFIED`) rather than extending dynamically.

## How to Extend

- **Add a new tool:** Define its handler and `ToolSpec` in [src/miniagent/tools.py](src/miniagent/tools.py) and add its name to `EXPLORE_TOOLS` and/or `EDIT_TOOLS` in [src/miniagent/agent.py](src/miniagent/agent.py).
- **Add a new language or test runner:** Add detection rules in [src/miniagent/detect.py](src/miniagent/detect.py), allowlist the runner prefix in [src/miniagent/runner.py](src/miniagent/runner.py) (if not already in `DEFAULT_ALLOWLIST`), and add per-test output parsing in [src/miniagent/testcompare.py](src/miniagent/testcompare.py).
- **Add a new model provider:** Add its `base_url`, `key_env`, and `default_model` entry to `PROVIDERS` in [src/miniagent/config.py](src/miniagent/config.py) (and any provider-specific message normalization in `_prepare_messages` in [src/miniagent/llm.py](src/miniagent/llm.py)).
- **Add or adjust a runtime limit:** Add the field and default to `Config` in [src/miniagent/config.py](src/miniagent/config.py).
