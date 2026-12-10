# Phase 6 prompt for Antigravity: hardening from the real run, then the submission package

Paste everything below the line into Antigravity.

---

Phase 5 is reviewed. The scripted repair demo works, and the report was honest: the real run ended as UNVERIFIED because the model never called finish. That real run also showed four agent weaknesses, which Part A fixes. Part B then builds the submission package. Same hard rules as before. Save this prompt as docs/ai-prompts/phase6-hardening-and-submission.md.

Part A: hardening (from what the real run showed)
A1. The model wrote finish as text instead of calling the tool. In the run on target_b, Gemini replied twice with text (the second was a JSON object {"summary": ...}) and so stalled.

Add an optional tool_choice parameter to LLMClient.chat (default "auto"). After a text-only reply, the next request uses tool_choice="required", so the model must call a tool. Reset it to "auto" once a tool call arrives. Both Gemini's and Groq's OpenAI-compatible APIs accept "required". If a provider rejects it with a 400, retry that one request with "auto" and log a warning.
Make the nudge message explicit: "You replied with text. You must call a tool now. If the work is complete, call the finish tool (as a function call, not as text)."
Tests: the request after a text-only reply has tool_choice == "required", and the run then finishes normally.
A2. Scope creep: the model fixed the unrelated median bug. The task was only about mean(), but the plan also "fixed" median, even though the prompt told it not to.

In build_context_message, show the baseline failures under the heading "Pre-existing failures (OUT OF SCOPE unless the task explicitly asks for them)".
When submit_plan is accepted, add to the reply: "Reminder: implement only what the task asks. Do not fix unrelated pre-existing failures."
Report: if fixed is non-empty and none of the fixed test names (or their function names) appear in the task text, add the note "The change also fixed pre-existing failure(s) the task did not mention: <ids>. Review for scope creep." This is a note only. The harness cannot judge intent, so it flags the case for a human.
A3. A deleted test can look like a "fixed" test. At step 13 the model overwrote test_median_even with a new test, and only restored it later. Today a deleted failing test would land in fixed. To tell "now passes" apart from "no longer exists":

For pytest commands, the harness runs with -rA added (the baseline and every verification run), so the short summary lists PASSED ids too. Keep the command the agent sees unchanged. Only harness runs get -rA, and the report shows the exact command run.
TestRun gets passed: set[str]. compare returns fixed = baseline.failed & after.passed, and a new set missing = (baseline.passed | baseline.failed) - (after.passed | after.failed).
In decide_status: if missing is non-empty, the status cannot be VERIFIED. It becomes UNVERIFIED with the reason "N test(s) from the baseline no longer run: <ids>". The repair message also lists missing tests and asks the model to restore them unless the task asked to remove them.
Tests: a deleted failing test shows up in missing, not fixed, and the status is UNVERIFIED.
A4. Small fixes.

list_files and search: treat an empty or missing path as "." (the model sent path="").
submit_plan: strip leading numbering like 1., 1) or Step 1: from each step before storing it (the report showed "1. 1. ...").
scripts/make_sample_repo.py: run git with -c core.autocrlf=false and -q so the demo output isn't buried in CRLF warnings.
RunLogger: create its rich.Console with record=True, and at the end of the run save the full console output to run_dir/console.txt (console.save_text). That file is the human-readable sample log for the submission.
Part B: submission package
The brief requires: agent source, README, an architecture note, a sample execution log, a note on one failure or limitation, the final patch for the starter repo, and transparency about AI assistance. The starter repo from Live2.ai hasn't arrived yet, so we prepare everything now and add the starter-repo run later with one script.

B1. README.md (replace the placeholder)
Sections, written for a reviewer setting it up from scratch on Windows, macOS or Linux:

What it is (2 to 3 sentences) and a one-line example.
Prerequisites: Python 3.11+, git on PATH, a Gemini API key (Google AI Studio) and/or a Groq API key.
Install: create a venv, pip install -e ".[dev]". Show the commands for Windows PowerShell and for bash.
Configuration: the .env variables table (GEMINI_API_KEY, GROQ_API_KEY, MINIAGENT_PROVIDER, MINIAGENT_MODEL, MINIAGENT_FALLBACK_PROVIDER), the default models, and how the fallback works. State that keys are only read from the environment and redacted from logs.
Cost: both providers have free tiers suitable for this. A typical run makes about 10 to 30 model calls. Say that a paid tier is not needed for evaluation, and do not invent prices.
Usage: miniagent --repo PATH --task "...", every flag, --ping to test the connection, --interactive for clarifying questions, and the exit codes table (0 VERIFIED, 1 FAILED, 2 setup error, 3 UNVERIFIED/NO_CHANGE).
What a run produces: runs/<timestamp>/ with console.txt, log.jsonl, summary.md and changes.patch. The patch is written to the agent's folder, and the target repo is only changed in its working tree, never committed.
Safety in one short list: path jail, protected uncommitted files, read-only git, command allowlist without a shell, scrubbed environment, budgets, status decided by the harness.
Running the agent's own tests (pytest -q) and the offline repair demo (python scripts/demo_repair.py).
Links to ARCHITECTURE.md, docs/LIMITATIONS.md and docs/AI_USAGE.md.
B2. ARCHITECTURE.md
Overview: one paragraph plus a Mermaid flowchart of preflight, explore and plan, edit, harness verification, the repair loop (max 3) and the report.
The agent loop step by step, including the plan gate, the stage-specific tool lists, the budgets, the stall handling (tool_choice="required"), and what ends a run.
Tools table: name, stage, what it does, and its safety rule.
Verification design: the baseline vs after comparison per test id, -rA, the introduced/fixed/still-failing/missing sets, decide_status with every rule, and why the model's own claims never set the status.
Safety boundaries and how each one is enforced (the file and function names).
Model and framework choice: our own loop instead of a framework (transparent, small, easy to change live); Gemini and Groq through their OpenAI-compatible APIs with one adapter; sticky fallback; Gemini thought signatures and why we replay the raw assistant message.
Key design decisions and trade-offs: exact-match edits vs whole-file writes, protecting untracked files too, refusing path arguments outside the repo, harness verification vs trusting the model, and a fixed tool budget vs adaptive.
How to extend: where a new tool, a new language or test runner, a new model provider, or a new limit would go (one file each).
B3. docs/LIMITATIONS.md: one real failure and how we'd improve it
Write it from the real Phase 5 run on target_b, using its actual log:

What happened: Gemini stalled by writing the finish call as text; it also fixed an unrelated pre-existing failure (scope creep); and mid-run it overwrote an existing test before restoring it.
How the harness behaved: it still verified independently, reported UNVERIFIED instead of claiming success, and the report showed the extra fix.
What we changed: A1 to A3 above.
What remains, and how we'd improve it further: scope can only be flagged, not enforced, so we'd compare the diff against the plan's file and function list; only pytest gets per-test parsing; context grows with long runs, so we'd summarise old tool results; there is no real sandbox (a container would be the next step); npm test runs whatever script the repo defines.
B4. docs/AI_USAGE.md
The agent's code was written with Antigravity (Google's AI IDE), from phase prompts written with Claude acting as architect and reviewer. Every prompt is in docs/ai-prompts/.
The developer (me) reviewed each phase's output, ran the checks, and fed findings back as fixes. List the review findings that led to changes: Windows backslashes in shlex, path arguments outside the repo, __pycache__ showing as protected, Gemini thought signatures, unanswered tool calls, stall handling, scope creep, deleted tests looking fixed.
The agent itself uses no coding-agent product. It's our own loop calling the model APIs directly.
B5. Sample run and starter-repo export
scripts/export_run.py RUN_DIR DEST: copies console.txt, log.jsonl, summary.md and changes.patch into DEST and writes a short README.md there with the task, status and date (taken from log.jsonl).
Run the agent on a fresh practice repo (make_sample_repo.py D:\tmp\target_c) with the same task as target_b: mean() crashes on an empty list. Make it raise a ValueError with a clear message instead, and add tests. Export it to examples/sample_run/.
Create submission/README.md explaining the layout: the agent source is the repo itself; examples/sample_run/ is a practice run; submission/starter_repo_run/ will hold the export of the run on the Live2.ai starter repo (patch + logs). Leave that folder with a .gitkeep for now.
Make sure runs/ stays git-ignored, while examples/sample_run/ is committed.
B6. Secret check
Add tests/test_no_secrets.py. It scans every tracked text file (git ls-files) for strings that look like API keys (for example AIza[0-9A-Za-z_-]{30,} and gsk_[0-9A-Za-z]{20,}) and fails if it finds one. It also asserts that .env is not tracked.

When done, show me
pytest -q output.
The full console output of the target_c run, or examples/sample_run/console.txt.
The full README.md and ARCHITECTURE.md.
git ls-files output.
