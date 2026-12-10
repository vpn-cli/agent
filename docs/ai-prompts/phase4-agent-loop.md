# Phase 4 prompt for Antigravity: two fixes, then the agent loop and execution log

Paste everything below the line into Antigravity.

---

Phase 3 is reviewed and approved. Make two fixes first, then build Phase 4 only: the agent loop. Same hard rules as before: our own loop, no agent frameworks, no coding-agent CLIs, no secrets in code or logs, small readable modules, Windows-safe. Save this prompt as docs/ai-prompts/phase4-agent-loop.md.

Part A: fixes
A1. Generated files must not count as user work (gitguard.py). Right now the __pycache__/*.pyc files show up as protected. In snapshot(), keep every entry in dirty. In protected_paths(), leave out any path with a part that is_ignored_dir() matches, and any file ending in .pyc, .pyo or .class. The preflight report should show those as "N generated files ignored" instead of listing them. Add a test.

A2. Gemini thought signatures (llm.py). This one is critical. Gemini 3 models return a thought_signature on tool calls, inside extra_content.google.thought_signature. That signature must be sent back exactly as received in the next request, or the API answers 400. This is documented at https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures. So the loop must never rebuild the assistant message from our own dataclasses. The fix:

Add assistant_message: dict to LLMResponse. It is the raw message, response.choices[0].message.model_dump(exclude_none=True), and keeps any extra fields such as extra_content. The loop appends exactly this dict to the history.
Make the fallback sticky. Once a call falls back to the other provider, LLMClient uses that provider for the rest of the run. Do not switch back.
Before sending to a provider other than Gemini, remove extra_content from every message and tool call in a copy of the history. Groq doesn't know that field.
Tests: a fake Gemini response with extra_content on a tool call is preserved in assistant_message and sent back unchanged on the next call; for Groq the field is removed; after one fallback, the next call goes straight to the fallback.
Part B: Phase 4
B1. src/miniagent/prompts.py
SYSTEM_PROMPT: a clear, compact system prompt. It must say:
You are a careful coding agent working in one git repository through tools only.
Workflow: explore the relevant code and tests, then call submit_plan, then make the smallest focused change, add or update tests when behaviour changes, run the tests with run_check, then call finish.
Editing tools are locked until submit_plan is accepted.
Never edit protected files (the user's uncommitted work). Do not touch files unrelated to the task.
If the task is ambiguous or information is missing, write the assumption in the plan's assumptions (or use ask_user when it's available). Do not guess silently.
Some tests may already fail before your change. They are listed in the context. Do not try to fix unrelated pre-existing failures unless the task asks.
Do not claim tests pass. The harness verifies independently.
Be efficient: you have a limited number of tool calls.
build_context_message(task, preflight, interactive) -> str: the first user message. It contains the task; repo facts (languages, test command and evidence, protected files, baseline summary and baseline failing test ids); the top-level tree (list_files depth 2); and the README or other instruction files (first 3,000 characters in total). Put the task at the top and again at the bottom.
B2. src/miniagent/logger.py
class RunLogger(run_dir: Path, cfg): creates run_dir (default runs/<YYYYmmdd-HHMMSS>/ in the current directory, which is the agent repo, never inside the target repo). Writes a JSONL event file log.jsonl and prints a readable console log with rich.
event(kind: str, **data): one JSON line with timestamp, kind and data. Every string goes through redact, and long strings are cut to 4,000 characters in the file.
Console formatting, one line per action, readable for a reviewer:
[step 3/40] read_file  path=mathutils/calc.py  -> ok (21 lines)
tool results: first 15 lines dimmed, then ... (N more lines)
the plan as a rich Panel with summary, files, steps and assumptions
run_check results: the command, the exit code in green or red, and the last 15 lines
the model's free text (when it writes any) in a separate style
Event kinds at minimum: run_start, preflight, llm_call (provider, model, token usage), assistant_text, tool_call, tool_result, plan, verification, run_end.
B3. src/miniagent/agent.py: the loop
@dataclass RunResult: status: str, plan: dict | None, summary: str | None (the model's finish text), tool_calls_used: int, changed_files: set[str], created_files: set[str], commands: list[CommandResult], verification: Comparison | None, patch_path: Path | None, notes: list[str].
class Agent(cfg, preflight, llm, logger, interactive: bool, input_fn=input) with a run(task) -> RunResult method.
Stages and which tools each one offers (only send the schemas for the current stage):
explore: list_files, search, read_file, run_check, submit_plan, plus ask_user when interactive.
edit: list_files, search, read_file, edit_file, write_file, run_check, finish, plus ask_user when interactive.
The loop:
Messages start as [system, context].
Repeat while tool_calls_used < cfg.max_tool_calls (or --max-steps if given): call llm.chat(messages, schemas_for_stage) and append response.assistant_message as is.
If there are no tool calls: log the text, then add a user message: "Continue by calling a tool. If you are done, call finish (or submit_plan if you have not planned yet)." After 2 text-only replies in a row, stop with status stalled.
For each tool call, in order: count it, log it, handle it, log the result, and append {"role": "tool", "tool_call_id": call.id, "content": result_text}.
parse_error set: the result is an error that asks the model to resend valid JSON arguments.
A tool not available in this stage, for example edit_file before the plan: the result is "edit_file is locked until you call submit_plan with a plan." Do not run it.
submit_plan: check it has a non-empty summary and steps. If files_to_change includes protected files, reject it and say which. Otherwise store the plan, log it as a panel, switch to edit, and reply "Plan accepted. Editing tools are now available."
ask_user: in interactive mode, print the question and read the answer with input_fn. In non-interactive mode, reply "No user is available. State your assumption in the plan or summary and continue." and record the question in notes.
finish: store the summary and end the loop. If no file changed, add a note "Model finished without changing any file."
Anything else: tools.execute(...).
If the budget runs out, the status is budget_exhausted.
After the loop, unless the run errored: if a test command exists, run it once through the runner, parse it with testcompare.from_command_result, and compare it against the preflight baseline. Store and log the result as verification. (Phase 5 will add repair rounds and the final status rules. For now, the status is finished, stalled or budget_exhausted.)
Write the patch with gitguard.diff_for(changed_files, created_files) to run_dir/changes.patch when anything changed.
LLMError during the loop: log it and stop with status llm_error. Keep everything gathered so far.
B4. cli.py
Without --ping: preflight, then the Agent run, then print a short end block: status, tool calls used, changed files, verification verdict and explanation, patch path and log path. Exit code 0 for finished with verdict no_new_failures or passed_unparsed, otherwise 1.
--max-steps overrides cfg.max_tool_calls.
B5. Tests (no network): add tests/fakes.py with a FakeLLM that returns scripted LLMResponses and records the messages it received
An edit_file call before submit_plan gets the locked message and the file is unchanged.
Happy path on a fresh sample repo: list_files, read_file calc.py, submit_plan, edit_file (divide raises ValueError on zero), write_file of a new test file, run_check, finish. The status is finished, the verification verdict is no_new_failures with test_median_even still failing, and changes.patch contains the edit.
A plan that lists a protected file is rejected.
Budget: a FakeLLM that keeps calling list_files stops at max_tool_calls with budget_exhausted.
Two text-only replies give stalled.
A tool call with bad JSON gets an error result and the loop continues.
The assistant_message dict, including an extra_content field, appears unchanged in the next request's messages.
When done, show me
pytest -q output.
Make a fresh target: python scripts\make_sample_repo.py D:\tmp\target_a, then run: .venv\Scripts\miniagent.exe --repo D:\tmp\target_a --task "is_palindrome should ignore letter case and spaces, so 'Never odd or even' counts as a palindrome. Add tests for this." Send me the full console output and the changes.patch.
The full contents of agent.py.
Do not start Phase 5.
