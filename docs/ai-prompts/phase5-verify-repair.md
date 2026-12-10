# Phase 5 prompt for Antigravity: three fixes, then verification, bounded repair and the final report

Paste everything below the line into Antigravity.

---

Phase 4 is reviewed and approved: the first real run worked end to end. Make three small fixes first, then build Phase 5 only. Same hard rules as before: our own loop, no agent frameworks, no coding-agent CLIs, no secrets in code or logs, small readable modules, Windows-safe. Save this prompt as docs/ai-prompts/phase5-verify-repair.md.

Part A: fixes
A1. Every tool call must get an answer (agent.py). When the loop breaks out of a response early (because of finish or the budget), the remaining tool calls in that same assistant message get no tool message. The OpenAI format requires one tool message per tool_call_id. In Phase 5 we continue the conversation after finish, so an unanswered call would cause an API error. Fix: for every tool call you skip, append {"role": "tool", "tool_call_id": id, "content": "Skipped: <reason>"}. Add a test.

A2. _normalize_plan_path bug. raw_path.lstrip("./") strips characters, not a prefix, so .github/x.yml becomes github/x.yml. Only remove a leading ./, with removeprefix("./"). Add a test.

A3. Fewer wasted steps (prompts.py). In the first real run the model re-ran the full test suite before editing (the baseline is already in its context), read two unrelated test files, and re-read files it had just read. Add these lines to SYSTEM_PROMPT:

"The baseline test results are already in the context. Do not re-run the tests before you have made a change."
"Read only the files relevant to the task. Do not re-read a file you have already read unless it has changed since."
"Prefer running only the relevant test file (for example python -m pytest -q tests/test_x.py) while you work. The harness runs the full suite at the end."
Part B: Phase 5
B1. Record who ran each command
Add origin: str = "agent" to CommandResult. Commands the harness runs (the baseline and every verification run) are recorded with origin="harness" in ctx.commands, in order. Add the baseline command to ctx.commands at the start of the run.

B2. The verify and repair loop (agent.py)
After the model calls finish:

The harness runs the detected test command, then from_command_result, then compare(baseline, after). Log it as a verification event with the round number.
A repair is needed if the verdict is new_failures, or the verdict is failed_unparsed while the baseline exit code was 0.
If a repair is needed and repair_rounds < cfg.max_repair_rounds (3) and the tool budget isn't used up: repair_rounds += 1, then append a user message and continue the same loop in the edit stage. The message, written in code:
The harness ran `<command>` after your change. Repair round <n> of <max>.
New failures caused by your change: <ids, or "exit code changed from 0 to N" when unparsed>.
Already failing before your change (ignore unless the task is about them): <ids or "none">.
Last 40 lines of output:
<tail>
Fix the cause in the code. Do not delete or weaken tests to make them pass, unless the test you wrote yourself is wrong. Call finish when done.
Otherwise stop and compute the final status.
The model's own run_check calls while it works are allowed and logged, but they never decide the status. Only the harness verification after finish does.

B3. Final status (one function, decide_status(...), unit-tested on its own)
NO_CHANGE: no file was changed or created.
VERIFIED: files changed, the last harness verdict is no_new_failures or passed_unparsed, and the loop ended with finish.
FAILED: files changed, and the last verdict is new_failures (or failed_unparsed with a passing baseline) after the repair rounds ran out or the budget ran out.
UNVERIFIED: everything else. That includes no test command, a timed-out or refused verification, failed_unparsed with an already-failing baseline, a stall, an LLM error, or the budget running out before finish (even if the tests pass, the change may be incomplete). The report must give the specific reason. Keep the Phase 4 run statuses (finished, stalled, budget_exhausted, llm_error) as RunResult.stop_reason. Add RunResult.status (the final status above), status_reason: str, repair_rounds: int, and final_test_run: TestRun | None.
Extra checks that only add notes to the report and never change the status:

If the task text mentions "test" and no changed or created path contains "test", add the note "The task asked for tests but no test file was changed."
Parse the total test count (passed + failed + errors) from the baseline and final summaries. If test files were changed but the count did not go up, add the note "New tests may not have been collected."
Every baseline failure that still fails: "Pre-existing failure still failing: <id>".
B4. src/miniagent/report.py: a summary built from facts
Add diff_numstat(paths, created) -> list[tuple[str, int, int]] to gitguard (using git diff --numstat -- <paths> for tracked files, and the line count for created files).
build_report(task, preflight, result, run_dir) -> str returns Markdown with these sections, in this order:
Task
Result: the status word in bold plus status_reason, then one line: "Tests: baseline -> final ".
Plan: summary, steps, assumptions.
Files changed: a table with path, +lines, -lines, new or modified.
What changed and why: the model's finish summary, under the heading note "(agent's explanation; the status above comes from the harness)".
Commands run: a table with #, origin (agent/harness), command, exit code (or TIMED OUT / REFUSED), and a short result (the pytest summary line or the last output line).
Test comparison: introduced, fixed and still-failing ids.
Repair rounds used: n of max.
Unresolved issues, assumptions and limitations: notes, unanswered ask_user questions, plan assumptions, and pre-existing failures.
Artifacts: patch path and log path.
Every number and status comes from recorded data. Never from the model's text.
Write it to run_dir/summary.md. Print it in the console with rich.markdown.Markdown. Log a run_end event with the status.
Exit codes in cli.py: VERIFIED 0, FAILED 1, UNVERIFIED and NO_CHANGE 3 (2 stays for config, git and path errors).
B5. A repeatable repair demo for the live review
scripts/demo_repair.py: creates a fresh sample repo in a temp folder and runs the real Agent with a scripted FakeLLM (reuse tests/fakes.py). The fake model:

submits a plan to make divide raise ValueError on zero and add a test;
first makes a buggy edit that breaks test_divide, for example by returning a // b, and calls finish;
then, after the harness repair message, fixes it properly and calls finish again. The output must show the verification failure, the repair message, round 1 of 3, the second verification, and a final VERIFIED report. No network. This is how we will demonstrate recovery live, the same way every time.
B6. Tests (no network, using FakeLLM)
Repair succeeds in round 1: VERIFIED, repair_rounds == 1, and the second request's messages include the repair message with the failing id.
Repair never succeeds: stops after exactly 3 repair rounds with FAILED. The report says FAILED and never says VERIFIED.
No test command (empty repo with one file): UNVERIFIED with the reason.
The model finishes without edits: NO_CHANGE.
Budget runs out before finish: UNVERIFIED.
A pre-existing failure stays failing while new tests pass: VERIFIED, with the pre-existing note.
decide_status table test covering every branch.
The report has all 10 section headings, and its commands table includes both harness and agent commands.
When done, show me
pytest -q output.
A real run on a fresh target, python scripts\make_sample_repo.py D:\tmp\target_b, then .venv\Scripts\miniagent.exe --repo D:\tmp\target_b --task "mean() crashes on an empty list. Make it raise a ValueError with a clear message instead, and add tests." Send the full console output, including the printed report.
Full output of python scripts\demo_repair.py.
The summary.md from the real run.
Do not start Phase 6.
