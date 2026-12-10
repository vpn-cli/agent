# Limitations and Real-Run Failure Analysis

This note examines a real Phase 5 run of `miniagent` against a fresh practice repository (`D:\tmp\target_b`, logged in `runs/20261210-153853/log.jsonl` and `runs/20261210-153853/summary.md`), how the harness handled the failures, the Phase 6 fixes built from those observations, and the limitations that remain.

## 1. What Happened in the Real Phase 5 Run

**Task:** `"mean() crashes on an empty list. Make it raise a ValueError with a clear message instead, and add tests."`

In `runs/20261210-153853`:

1. **Provider fallback:** Primary Gemini (`gemini-3.8-flash`) fell back to Groq (`openai/gpt-oss-120b`), which executed 20 tool calls.
2. **Empty-path search error (step 1):** The model called `search(pattern="def mean", path="")`, which failed with `"Path must be a non-empty string."`.
3. **Scope creep (steps 5, 10):** Although the task asked only about `mean()` and the baseline listed `tests/test_stats.py::test_median_even` as pre-existing, the model's `submit_plan` included `"2. Fix median function's even case"` (also prefixed with `"1. "`, `"2. "` so the report printed `"1. 1. ..."`), and at step 10 it edited `median()` in `mathutils/stats.py`.
4. **Mid-run deletion of a baseline test (steps 13–17):** At step 13, an `edit_file` call accidentally replaced `test_median_even` with `test_mean_empty`. The model later noticed and restored `test_median_even` at step 15 (cleaning up duplicate lines at step 17). Had it not restored the test, `test_median_even` would have disappeared from `after.failed` and looked like a fixed test under `baseline.failed - after.failed`.
5. **Stall instead of calling `finish` (after step 20):** After running `python -m pytest -q tests/test_stats.py` and `python -m pytest -q` (both exit 0), the model emitted two text-only replies instead of calling the `finish` tool — first a prose summary, and second a raw JSON object `{"summary": "..."}` in assistant text. After two consecutive text-only replies, the loop stopped with `stop_reason = "stalled"`.

## 2. How the Harness Behaved

Despite the model's missteps, the harness's independent checks held:

- It still ran final verification (`python -m pytest -q`) after the loop stalled.
- It refused to trust the model's text claim (`"All 11 tests now pass."`) and reported **`UNVERIFIED**: Agent stalled before calling finish.` instead of `VERIFIED`.
- It surfaced the unexpected fix (`Fixed: tests/test_stats.py::test_median_even`) in `summary.md` rather than hiding it.

## 3. What We Changed (Phase 6 Hardening)

- **Forced tool calls after text-only replies (A1):** Added `tool_choice` to `LLMClient.chat` (default `"auto"`). After a text-only reply, the agent sends an explicit nudge (`"You replied with text. You must call a tool now. If the work is complete, call the finish tool (as a function call, not as text)."`) and sets `tool_choice="required"` on the next request, resetting to `"auto"` once a tool call arrives (and falling back to `"auto"` with a warning if a provider returns HTTP 400).
- **Stronger scope-creep guardrails and reporting (A2):** Renamed the baseline failure section in `build_context_message` to `"Pre-existing failures (OUT OF SCOPE unless the task explicitly asks for them)"`, added a scope reminder to the `submit_plan` acceptance reply, and added a factual report note whenever `fixed` contains test IDs whose names do not appear in the task text.
- **Distinguishing passed vs deleted tests (A3):** Harness pytest runs now append `-rA` (keeping the agent-visible `test_command` unchanged), `TestRun` records `passed: set[str]`, `compare` computes `fixed = baseline.failed & after.passed` and `missing = (baseline.passed | baseline.failed) - (after.passed | after.failed)`, repair rounds ask the model to restore missing baseline tests, and `decide_status` returns `UNVERIFIED` whenever `missing` is non-empty.
- **Small ergonomics fixes (A4):** `list_files` and `search` treat empty or missing `path` as `"."`; `submit_plan` strips leading step numbering (`1.`, `1)`, `Step 1:`); `scripts/make_sample_repo.py` passes `-c core.autocrlf=false -q` to git; and `RunLogger` records console output to `run_dir/console.txt`.

## 4. Remaining Limitations and Planned Improvements

- **Scope creep is flagged, not blocked:** Checking whether a fixed test name appears in the task prompt is a heuristic and produces an informational note rather than rejecting out-of-scope edits. *Next step:* compare the actual `git diff` file paths and modified symbol names against the accepted plan's `files_to_change` and refuse or warn before verification if unrelated symbols were edited.
- **Per-test parsing is pytest-only:** `npm test`, `go test ./...`, and `cargo test` fall back to exit-code verdicts (`passed_unparsed` / `failed_unparsed`), so individual introduced, fixed, or missing test IDs cannot be tracked for non-pytest suites. *Next step:* add parsers for Node test / Jest JSON output, `go test -json`, and `cargo test` summaries.
- **Unbounded conversation context on long runs:** Every tool call and result stays in `messages` for the full run, increasing prompt tokens as steps accumulate. *Next step:* summarize or trim older read-only tool outputs while keeping recent turns and raw assistant tool-call metadata intact.
- **No OS/container sandbox:** Commands run directly on the host via `subprocess.run` guarded by `Workspace.resolve`, `Runner`'s command allowlist (`shell=False`), path-argument checks, and `_scrubbed_env`. *Next step:* execute target commands inside an ephemeral container or VM sandbox with read-only mounts outside the workspace.
- **`npm test` trust boundary:** In Node repositories, `npm test` executes whatever `scripts.test` the target repository defines in `package.json`. *Next step:* require explicit confirmation or containerized execution when running arbitrary project scripts in untrusted repositories.
