"""Configuration loading, provider presets, and secret redaction."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"  # verify the current model id in Google AI Studio
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

PROVIDERS: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "default_model": DEFAULT_GEMINI_MODEL,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "default_model": DEFAULT_GROQ_MODEL,
    },
}


class ConfigError(Exception):
    """Raised when configuration or required API credentials are invalid."""


@dataclass(frozen=True)
class Config:
    """Immutable runtime configuration for miniagent."""

    provider: str
    model: str
    api_key: str
    fallback_provider: str | None = None
    fallback_model: str | None = None
    fallback_api_key: str | None = None
    max_tool_calls: int = 40
    max_repair_rounds: int = 3
    command_timeout_s: int = 120
    max_output_chars: int = 8000


def resolve_model(provider: str, model: str | None = None) -> str:
    """Resolve the model for a provider: CLI --model, matching env model, or default."""
    if model and model.strip():
        return model.strip()
    env_provider = (os.getenv("MINIAGENT_PROVIDER") or "gemini").strip().lower()
    env_model = (os.getenv("MINIAGENT_MODEL") or "").strip()
    if env_model and provider == env_provider:
        return env_model
    return PROVIDERS[provider]["default_model"]


def load_config(provider: str | None = None, model: str | None = None) -> Config:
    """Load configuration from .env, environment variables, and CLI overrides.

    CLI arguments take precedence over environment variables. Raises
    ConfigError if the chosen provider is unknown or its API key is missing.
    A fallback provider is enabled only when its API key is present, and always
    uses its own default model.
    """
    load_dotenv()

    chosen_provider = (provider or os.getenv("MINIAGENT_PROVIDER") or "gemini").strip().lower()
    if chosen_provider not in PROVIDERS:
        valid = ", ".join(sorted(PROVIDERS))
        raise ConfigError(f"Unknown provider {chosen_provider!r}. Expected one of: {valid}.")

    preset = PROVIDERS[chosen_provider]
    key_env = preset["key_env"]
    api_key = (os.getenv(key_env) or "").strip()
    if not api_key:
        raise ConfigError(
            f"Missing API key for provider {chosen_provider!r}: "
            f"please set {key_env} in your environment or .env file."
        )

    chosen_model = resolve_model(chosen_provider, model)

    fallback_provider: str | None = None
    fallback_model: str | None = None
    fallback_api_key: str | None = None

    raw_fallback = (os.getenv("MINIAGENT_FALLBACK_PROVIDER") or "").strip().lower()
    if raw_fallback and raw_fallback != chosen_provider:
        if raw_fallback not in PROVIDERS:
            valid = ", ".join(sorted(PROVIDERS))
            raise ConfigError(
                f"Unknown fallback provider {raw_fallback!r}. Expected one of: {valid}."
            )
        fb_preset = PROVIDERS[raw_fallback]
        fb_key = (os.getenv(fb_preset["key_env"]) or "").strip()
        if fb_key:
            fallback_provider = raw_fallback
            fallback_model = fb_preset["default_model"]
            fallback_api_key = fb_key

    return Config(
        provider=chosen_provider,
        model=chosen_model,
        api_key=api_key,
        fallback_provider=fallback_provider,
        fallback_model=fallback_model,
        fallback_api_key=fallback_api_key,
    )


def redact(text: str, cfg: Config) -> str:
    """Replace any configured API key appearing in text with '***'."""
    if not text:
        return text
    secrets = [s for s in (cfg.api_key, cfg.fallback_api_key) if s]
    for secret in sorted(set(secrets), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text
