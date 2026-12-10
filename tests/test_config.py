"""Tests for miniagent.config."""

from __future__ import annotations

import pytest

from miniagent.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    Config,
    ConfigError,
    load_config,
    redact,
)


def test_missing_key_raises_config_error_naming_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("MINIAGENT_PROVIDER", raising=False)

    with pytest.raises(ConfigError) as exc_info:
        load_config(provider=None, model=None)

    assert "GEMINI_API_KEY" in str(exc_info.value)


def test_missing_groq_key_raises_naming_groq_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ConfigError) as exc_info:
        load_config(provider="groq", model=None)

    assert "GROQ_API_KEY" in str(exc_info.value)


def test_cli_args_override_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("MINIAGENT_PROVIDER", "gemini")
    monkeypatch.setenv("MINIAGENT_MODEL", "env-model")
    monkeypatch.setenv("MINIAGENT_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret")

    cfg = load_config(provider="groq", model="cli-model")

    assert cfg.provider == "groq"
    assert cfg.model == "cli-model"
    assert cfg.api_key == "groq-secret"
    assert cfg.fallback_provider == "gemini"
    assert cfg.fallback_model == DEFAULT_GEMINI_MODEL
    assert cfg.fallback_api_key == "gem-secret"


def test_fallback_disabled_when_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("MINIAGENT_PROVIDER", "gemini")
    monkeypatch.setenv("MINIAGENT_FALLBACK_PROVIDER", "groq")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    cfg = load_config()

    assert cfg.provider == "gemini"
    assert cfg.model == DEFAULT_GEMINI_MODEL
    assert cfg.fallback_provider is None
    assert cfg.fallback_model is None
    assert cfg.fallback_api_key is None


def test_default_groq_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret")
    monkeypatch.delenv("MINIAGENT_MODEL", raising=False)

    cfg = load_config(provider="groq")
    assert cfg.model == DEFAULT_GROQ_MODEL


def test_redact_hides_primary_and_fallback_keys() -> None:
    cfg = Config(
        provider="gemini",
        model="m",
        api_key="super-secret-gemini-key",
        fallback_provider="groq",
        fallback_model="fm",
        fallback_api_key="super-secret-groq-key",
    )
    msg = "failed with key=super-secret-gemini-key and fallback=super-secret-groq-key"
    assert redact(msg, cfg) == "failed with key=*** and fallback=***"


def test_provider_groq_ignores_mismatched_env_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("MINIAGENT_PROVIDER", "gemini")
    monkeypatch.setenv("MINIAGENT_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("MINIAGENT_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret")

    cfg = load_config(provider="groq")

    assert cfg.provider == "groq"
    assert cfg.model == DEFAULT_GROQ_MODEL
    assert cfg.fallback_provider == "gemini"
    assert cfg.fallback_model == DEFAULT_GEMINI_MODEL


def test_provider_matching_env_provider_uses_env_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("MINIAGENT_PROVIDER", "groq")
    monkeypatch.setenv("MINIAGENT_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret")

    cfg = load_config(provider="groq")

    assert cfg.provider == "groq"
    assert cfg.model == "llama-3.3-70b-versatile"


def test_fallback_always_uses_own_default_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("miniagent.config.load_dotenv", lambda: None)
    monkeypatch.setenv("MINIAGENT_PROVIDER", "gemini")
    monkeypatch.setenv("MINIAGENT_MODEL", "custom-gemini-model")
    monkeypatch.setenv("MINIAGENT_FALLBACK_PROVIDER", "groq")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret")

    cfg = load_config(provider="gemini", model="cli-gemini-model")

    assert cfg.provider == "gemini"
    assert cfg.model == "cli-gemini-model"
    assert cfg.fallback_provider == "groq"
    assert cfg.fallback_model == DEFAULT_GROQ_MODEL
