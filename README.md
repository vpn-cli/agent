# miniagent

A small command-line AI coding agent in Python 3.11+.

## Setup

```bash
python -m venv .venv
# Activate your virtual environment, then:
pip install -e ".[dev]"
cp .env.example .env
# Add your GEMINI_API_KEY and/or GROQ_API_KEY to .env
```

## Quick Check

```bash
miniagent --repo path/to/repo --ping
miniagent --repo path/to/repo --ping --provider groq
```
