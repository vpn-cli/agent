# AI Usage and Transparency

## Development Workflow

- **Code generation & editing:** The source code, tests, scripts, and documentation in this repository were written using **Antigravity** (Google's AI IDE), guided by phase-by-phase specifications.
- **Architecture & review prompts:** Each phase specification was drafted and reviewed with **Claude** acting as architect and reviewer. All phase prompts are preserved verbatim in [docs/ai-prompts/](ai-prompts/):
  - [phase1-skeleton.md](ai-prompts/phase1-skeleton.md)
  - [phase2-safe-tools.md](ai-prompts/phase2-safe-tools.md)
  - [phase3-repo-awareness.md](ai-prompts/phase3-repo-awareness.md)
  - [phase4-agent-loop.md](ai-prompts/phase4-agent-loop.md)
  - [phase5-verify-repair.md](ai-prompts/phase5-verify-repair.md)
  - [phase6-hardening-and-submission.md](ai-prompts/phase6-hardening-and-submission.md)
- **Human developer review:** The developer reviewed every phase's generated code and diffs, ran the test suite and live target-repo trials, inspected real logs and reports, and fed findings back into subsequent prompts and fixes.

## Review Findings That Led to Changes

1. **Windows backslashes in `shlex.split` (`src/miniagent/runner.py`):** POSIX-mode `shlex.split` treated `\` as an escape character, mangling paths like `tests\test_calc.py`. Fixed by converting `\` to `/` before splitting.
2. **Command path arguments outside the repo (`src/miniagent/runner.py`):** Allowlisted tools like `pytest --basetemp=C:/Users` or `../other` could still access paths outside the repository. Added argument validation rejecting absolute paths, drive letters, and `..` segments after the allowlisted prefix.
3. **`__pycache__` showing as protected (`src/miniagent/gitguard.py`):** Compiled cache artifacts in `git status` were initially treated as user uncommitted work. Added `is_generated_path` filtering so `protected_paths()` excludes ignored directories and `.pyc`/`.pyo`/`.class` files while reporting the ignored count.
4. **Gemini thought signatures (`src/miniagent/llm.py`):** Gemini models attach `extra_content.google.thought_signature` to tool calls and reject follow-up calls with HTTP 400 if dropped. Preserved the raw `assistant_message` (`model_dump(exclude_none=True)`) verbatim for replay, stripped `extra_content` when targeting non-Gemini providers, and made fallback sticky.
5. **Unanswered tool calls & plan path prefix (`src/miniagent/agent.py`):** Breaking early on `finish` or budget exhaustion left trailing `tool_call_id`s unanswered, breaking follow-up repair calls; fixed via `_append_skipped_tool_results`. Also replaced `lstrip("./")` with `removeprefix("./")` in `_normalize_plan_path` so `.github/x.yml` is not mangled.
6. **Stall handling on text-only `finish` (`src/miniagent/llm.py`, `src/miniagent/agent.py`):** In the Phase 5 real run, the model wrote its finish summary as text instead of calling `finish`. Added `tool_choice="required"` after a text-only reply (with 400 fallback to `"auto"`) and an explicit nudge naming `finish`.
7. **Scope creep (`src/miniagent/prompts.py`, `src/miniagent/agent.py`):** The model fixed an unrelated pre-existing failure (`test_median_even`) during a `mean()` task. Marked baseline failures explicitly as out of scope, added a scope reminder on `submit_plan` acceptance, and added a scope-creep note when unmentioned tests are fixed.
8. **Deleted tests looking fixed (`src/miniagent/testcompare.py`, `src/miniagent/preflight.py`, `src/miniagent/agent.py`):** Deleting a failing baseline test made it vanish from `after.failed`. Harness pytest runs now pass `-rA` to collect `PASSED` IDs, compute `fixed = baseline.failed & after.passed` and `missing`, require restoration during repair, and block `VERIFIED` (`UNVERIFIED`) when baseline tests are missing.

## Runtime Architecture

The `miniagent` tool itself uses **no** coding-agent product, CLI wrapper, or agent framework at runtime. It executes its own Python tool-calling loop calling the Gemini and Groq OpenAI-compatible HTTP APIs directly via the `openai` SDK.
