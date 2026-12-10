# Submission Package Layout

This repository contains the **miniagent** source code, documentation, tests, and exported run artifacts for submission:

- **Agent source:** Repository root (`src/miniagent/`, `scripts/`, `tests/`, [README.md](../README.md), [ARCHITECTURE.md](../ARCHITECTURE.md), [docs/LIMITATIONS.md](../docs/LIMITATIONS.md), [docs/AI_USAGE.md](../docs/AI_USAGE.md), and [docs/ai-prompts/](../docs/ai-prompts/)).
- **Practice run:** [examples/sample_run/](../examples/sample_run/) holds an exported run on a fresh copy of `examples/sample_repo_template`.
- **Starter repo run:** [submission/starter_repo_run/](starter_repo_run/) is reserved for the exported run (`console.txt`, `log.jsonl`, `summary.md`, `changes.patch`, `README.md`) against the Live2.ai starter repository once it arrives:

```bash
python scripts/export_run.py runs/<timestamp> submission/starter_repo_run
```
