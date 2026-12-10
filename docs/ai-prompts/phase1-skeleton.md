# Phase 1 prompt for Antigravity: skeleton, model adapter, practice repo

Paste everything below the line into Antigravity.

---

We are building **miniagent**, a small command-line AI coding agent in Python 3.11+. Given a path to a local git repository and a natural-language task, it will (in later phases) explore the repo, plan, edit files, run tests, repair, and report. It is a take-home assignment, so the code must be small, readable and easy to explain. Hard rules for the whole project:

- Write our own tool-calling loop. Do NOT use LangChain, LlamaIndex, CrewAI, AutoGen, smolagents or any agent framework. Do NOT call any coding-agent CLI (Claude Code, Codex, Aider, Gemini CLI, etc.) from our code.
- Never hard-code API keys. Keys come only from environment variables (a `.env` file is allowed for local dev and must be git-ignored).
- Keep each module focused and short. Type hints and docstrings on public functions. No features beyond what this phase asks for.

## Build ONLY Phase 1 now

### 1. Project layout
```
miniagent/                 (repo root)
  pyproject.toml           (package "miniagent", console script `miniagent = miniagent.cli:main`)
  .gitignore               (.env, .venv, __pycache__, runs/, *.egg-info, .pytest_cache)
  .env.example             (GEMINI_API_KEY=, GROQ_API_KEY=, MINIAGENT_PROVIDER=gemini, MINIAGENT_MODEL=, MINIAGENT_FALLBACK_PROVIDER=groq)
  README.md                (short placeholder: install + ping command; we expand it in Phase 6)
  src/miniagent/__init__.py
  src/miniagent/cli.py
  src/miniagent/config.py
  src/miniagent/llm.py
  tests/                   (pytest tests of the agent itself)
  examples/sample_repo_template/   (practice target, see section 5)
  scripts/make_sample_repo.py
```
Dependencies: `openai`, `python-dotenv`, `rich`. Dev: `pytest`.

### 2. config.py
- A frozen dataclass `Config` with: `provider` ("gemini" or "groq"), `model`, `api_key`, `fallback_provider` (optional), `fallback_model`, `fallback_api_key`, `max_tool_calls=40`, `max_repair_rounds=3`, `command_timeout_s=120`, `max_output_chars=8000`.
- A `PROVIDERS` dict with presets:
  - gemini: base_url `https://generativelanguage.googleapis.com/v1beta/openai/`, key env `GEMINI_API_KEY`, default model in a constant `DEFAULT_GEMINI_MODEL` (put a current Gemini Flash model id there and add a comment "verify the current model id in Google AI Studio").
  - groq: base_url `https://api.groq.com/openai/v1`, key env `GROQ_API_KEY`, default model `openai/gpt-oss-120b` in `DEFAULT_GROQ_MODEL`.
- `load_config(provider: str | None, model: str | None) -> Config`: loads `.env` with python-dotenv, then CLI args override env vars (`MINIAGENT_PROVIDER`, `MINIAGENT_MODEL`, `MINIAGENT_FALLBACK_PROVIDER`). If the chosen provider's key is missing, raise a `ConfigError` with a clear message naming the env var. A fallback is only enabled if its key exists.
- A helper `redact(text: str, cfg: Config) -> str` that replaces any configured API key in a string with `***`. We will use it on every log line later.

### 3. llm.py: one OpenAI-compatible adapter
- Dataclasses: `ToolCall(id: str, name: str, arguments: dict, raw_arguments: str, parse_error: str | None)` and `LLMResponse(text: str | None, tool_calls: list[ToolCall], provider: str, model: str, usage: dict | None)`.
- Class `LLMClient(cfg: Config)` with one public method `chat(messages: list[dict], tools: list[dict] | None = None) -> LLMResponse`.
  - Messages and tools use the OpenAI chat-completions format (`{"type": "function", "function": {name, description, parameters}}`).
  - Uses the `openai` package: `OpenAI(api_key=..., base_url=...)`, `client.chat.completions.create(model=..., messages=..., tools=..., tool_choice="auto" when tools given)`. Do not request parallel tool calls; temperature 0.2.
  - Parse each tool call's `arguments` JSON. If parsing fails, do NOT crash: set `arguments={}` and `parse_error` to the error text, so the loop can tell the model later.
  - Retries: on rate limit (429), timeouts and 5xx, retry up to 3 times with exponential backoff (1s, 2s, 4s). If it still fails and a fallback provider is configured, try the fallback once and record which provider answered in `LLMResponse.provider`. Other errors raise an `LLMError` with a short message (never include the API key).
- Keep provider differences inside this file only. No other module may import `openai`.

### 4. cli.py
- `argparse` with: `--repo PATH` (required), `--task TEXT` (required unless `--ping`), `--provider {gemini,groq}`, `--model`, `--max-steps INT` (default from config), `--interactive` (flag, used later), `--ping` (flag).
- Validate `--repo` exists and is a directory; print a clear error and exit code 2 otherwise.
- `--ping`: send one message "Reply with the single word: pong" and print provider, model and the reply, using `rich`. Exit 0 on success, 1 on `LLMError`/`ConfigError` with the message.
- Without `--ping`: print the parsed settings and "Agent loop not implemented yet (Phase 4)", exit 0.

### 5. Practice target repo (NOT part of the agent)
The real starter repo will come from the assessors later, so we need our own small practice target. Create `examples/sample_repo_template/` containing a tiny Python project:
- `README.md` (one paragraph: "A small utilities library. Run tests with `python -m pytest`.")
- `mathutils/calc.py`: `add`, `subtract`, `multiply`, `divide(a, b)` where `divide` does not handle `b == 0` (raises a bare ZeroDivisionError).
- `mathutils/stats.py`: `mean(values)` that crashes on an empty list, and `median(values)` with an off-by-one bug for even-length lists.
- `textutils/strings.py`: `slugify(text)` that does not collapse repeated hyphens, and `is_palindrome(text)` that is case-sensitive.
- `tests/test_calc.py`, `tests/test_stats.py`, `tests/test_strings.py`: tests for the normal behaviour, plus exactly ONE already-failing test for the median bug (this lets us later prove the agent tells pre-existing failures apart from new ones). The other bugs have no tests yet.
- `pyproject.toml` or `pytest.ini` so `python -m pytest` works from the repo root.

`scripts/make_sample_repo.py DEST`: copies the template to `DEST` (refuse if DEST exists and is not empty), runs `git init`, `git add -A`, `git commit -m "initial"` there (use `subprocess.run` with a list of args, `check=True`). This keeps the target repo a separate git repo from the agent repo.

### 6. Tests (tests/)
No network in tests.
- `test_config.py`: missing key raises `ConfigError` naming the env var; CLI args override env; `redact` hides the key.
- `test_llm.py`: use a fake object in place of the OpenAI client (monkeypatch or dependency injection) to check that tool calls are parsed, that bad JSON arguments produce `parse_error` instead of an exception, and that a 429 triggers retry then fallback.
- `test_cli.py`: a non-existent `--repo` exits with code 2.

### When done, show me
1. The file tree.
2. Output of `pytest -q` in the agent repo.
3. Output of `python scripts/make_sample_repo.py /tmp/sample_target` and then `cd /tmp/sample_target && python -m pytest -q` (expected: exactly one failing test, the median one).
4. Output of `miniagent --repo /tmp/sample_target --ping` and `miniagent --repo /tmp/sample_target --ping --provider groq`.

Do not start Phase 2.
