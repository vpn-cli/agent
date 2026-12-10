# miniagent

**miniagent** is a small, transparent command-line AI coding agent in Python 3.11+ built with its own tool-calling loop (no agent frameworks or external coding-agent CLIs). Given a local git repository and a natural-language task, it explores the codebase, submits a plan before editing, applies focused changes, runs bounded verification and repair rounds, and writes a factual Markdown report and patch file.

```bash
miniagent --repo /path/to/repo --task "mean() crashes on an empty list. Make it raise a ValueError with a clear message instead, and add tests."
```

## Prerequisites

- **Python 3.11+**
- **git** available on `PATH`
- A **Gemini API key** (Google AI Studio) and/or a **Groq API key**

## Installation

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
# Edit .env and add your GEMINI_API_KEY and/or GROQ_API_KEY
```

### macOS / Linux (bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY and/or GROQ_API_KEY
```

## Configuration

Settings are loaded from `.env` (via `python-dotenv`) and environment variables. CLI flags (`--provider`, `--model`) override environment settings.

| Variable | Description | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | Google AI Studio API key for Gemini | *(required when using `gemini`)* |
| `GROQ_API_KEY` | Groq API key | *(required when using `groq`)* |
| `MINIAGENT_PROVIDER` | Primary provider (`gemini` or `groq`) | `gemini` |
| `MINIAGENT_MODEL` | Override model ID for the matching primary provider | Provider default |
| `MINIAGENT_FALLBACK_PROVIDER` | Secondary provider used if primary retries fail (`gemini` or `groq`) | `groq` |

**Default models:**

- `gemini`: `gemini-3.5-flash-lite` (`DEFAULT_GEMINI_MODEL` in [src/miniagent/config.py](src/miniagent/config.py))
- `groq`: `openai/gpt-oss-120b` (`DEFAULT_GROQ_MODEL` in [src/miniagent/config.py](src/miniagent/config.py))

**How fallback works:** On rate limits (HTTP 429), timeouts, or 5xx errors, `LLMClient` retries the primary provider up to 3 times with exponential backoff (1s, 2s, 4s). If all retries fail and `MINIAGENT_FALLBACK_PROVIDER` has its API key set, the client tries the fallback provider using that provider's default model and stays on the fallback provider for the rest of the run (sticky fallback). If the fallback provider's key is not set, fallback is disabled.

API keys are read only from environment variables / `.env` (never hard-coded) and are automatically redacted (`***`) from console output, JSONL logs, tool output, error messages, and Markdown reports.

## Cost

Both Google AI Studio (Gemini) and Groq offer free tiers suitable for evaluating and running `miniagent`. A typical task run makes roughly 10 to 30 model calls, so a paid tier is not required for evaluation.

## Usage

Run the agent against a target git repository:

```bash
miniagent --repo PATH --task "Describe the change to make"
```

### Flags

| Flag | Description |
| --- | --- |
| `--repo PATH` | Path to the target local git repository (required). |
| `--task TEXT` | Natural-language coding task (required unless `--ping` is set). |
| `--provider {gemini,groq}` | LLM provider to use (overrides `MINIAGENT_PROVIDER`). |
| `--model MODEL` | Model ID to use (overrides `MINIAGENT_MODEL`). |
| `--max-steps INT` | Maximum tool-calling steps (default `40`). |
| `--interactive` | Enable `ask_user` so the model can ask clarifying questions on stdin. |
| `--ping` | Send a single `"Reply with the single word: pong"` check and exit. |

### Connectivity check and interactive mode

```bash
# Test provider credentials and connectivity
miniagent --repo /path/to/repo --ping
miniagent --repo /path/to/repo --ping --provider groq

# Allow the agent to ask clarifying questions during the run
miniagent --repo /path/to/repo --task "Fix input validation" --interactive
```

### Exit codes

| Exit Code | Meaning |
| --- | --- |
| `0` | `VERIFIED` — files changed, the agent called `finish`, and harness verification passed with no new failures and no missing baseline tests. |
| `1` | `FAILED` — files changed, and harness verification still had new failures (or a failing unparsed exit code against a passing baseline) after repair rounds or budget ran out (also used for `--ping` errors). |
| `2` | Setup error — invalid `--repo` path, non-git directory, invalid `--max-steps`, or missing/invalid configuration. |
| `3` | `UNVERIFIED` or `NO_CHANGE` — no files changed, no test command detected, agent stalled, budget exhausted before `finish`, LLM error, or baseline tests went missing. |

## What a run produces

Each run writes its artifacts to `runs/<YYYYmmdd-HHMMSS>/` inside the **miniagent** repository (never inside the target repo):

- `console.txt`: full human-readable Rich console transcript of preflight, steps, verification, and final report.
- `log.jsonl`: structured, secret-redacted JSONL event log (`run_start`, `preflight`, `llm_call`, `tool_call`, `tool_result`, `plan`, `verification`, `repair_round`, `run_end`).
- `summary.md`: factual 10-section Markdown report built solely from recorded harness and tool data.
- `changes.patch`: unified diff of only the files the agent modified or created (when any changed).

The target repository is only modified in its working tree; `miniagent` never stages or commits changes in the target repository.

## Safety

- **Path jail:** All file tools resolve paths through `Workspace.resolve`, blocking escapes (`..`), `.git`, symlinks outside the root, and secret files (`.env`, `*.pem`, `*.key`, `id_rsa*`, `id_ed25519*`, `credentials.json`).
- **Protected uncommitted files:** `GitGuard` snapshots modified, staged, and untracked files before the run (excluding generated artifacts like `__pycache__` and `*.pyc`) and refuses edits or writes to them.
- **Read-only git:** `GitGuard` only permits `rev-parse`, `status`, `diff`, and `ls-files`.
- **Command allowlist without a shell:** `Runner` executes commands with `shell=False`, rejects shell metacharacters (`; | & > < \` $( \n`), enforces an allowlist prefix, and blocks path arguments outside the repo.
- **Scrubbed environment:** Subprocesses receive an environment stripped of variables containing `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, or `CREDENTIAL`, plus secret redaction on output.
- **Bounded budgets:** Tool calls (`40`), repair rounds (`3`), command timeout (`120s`), and output length (`8000` chars) are capped.
- **Harness-decided status:** Only post-`finish` harness verification (`decide_status`) determines `VERIFIED`, `FAILED`, `UNVERIFIED`, or `NO_CHANGE` — never the model's claims or its `run_check` calls.

## Tests and offline demo

Run `miniagent`'s own unit and integration test suite (no network calls required):

```bash
pytest -q
```

Run the repeatable offline repair demonstration (creates a temporary repo, injects a deliberate bug, triggers round-1 harness repair, and reaches `VERIFIED`):

```bash
python scripts/demo_repair.py
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system flow, tools, verification logic, safety boundaries, and extension points.
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — real Phase 5 failure analysis, Phase 6 hardening, and remaining limitations.
- [docs/AI_USAGE.md](docs/AI_USAGE.md) — AI assistance transparency and review-driven fixes.
