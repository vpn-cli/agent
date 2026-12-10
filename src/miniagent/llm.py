"""OpenAI-compatible LLM adapter with retry and fallback support."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from openai import APITimeoutError, OpenAI, RateLimitError

from miniagent.config import PROVIDERS, Config, redact

BACKOFF_SECONDS = (1, 2, 4)
TEMPERATURE = 0.2
MAX_ERROR_CHARS = 300


class LLMError(Exception):
    """Raised when an LLM request fails without recovery."""


@dataclass
class ToolCall:
    """Represents a single tool call parsed from an LLM response."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    parse_error: str | None = None


@dataclass
class LLMResponse:
    """Normalized response returned by LLMClient.chat."""

    text: str | None
    tool_calls: list[ToolCall]
    provider: str
    model: str
    usage: dict[str, int] | None = None


def _is_retryable(exc: Exception) -> bool:
    """Return True for rate limits (429), timeouts, and 5xx server errors."""
    if isinstance(exc, (RateLimitError, APITimeoutError, TimeoutError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code == 429 or status_code >= 500):
        return True
    return False


def _parse_tool_call(raw_call: Any) -> ToolCall:
    """Parse an OpenAI tool call object, recording JSON errors without raising."""
    raw_args = getattr(raw_call.function, "arguments", None)
    if raw_args is None:
        raw_args = ""
    parse_error: str | None = None
    arguments: dict[str, Any] = {}

    if raw_args.strip():
        try:
            decoded = json.loads(raw_args)
            if isinstance(decoded, dict):
                arguments = decoded
            else:
                parse_error = f"Expected JSON object for tool arguments, got {type(decoded).__name__}"
        except json.JSONDecodeError as exc:
            parse_error = str(exc)

    return ToolCall(
        id=raw_call.id,
        name=raw_call.function.name,
        arguments=arguments,
        raw_arguments=raw_args,
        parse_error=parse_error,
    )


def _extract_usage(raw_usage: Any) -> dict[str, int] | None:
    """Extract token usage counts when present on an OpenAI response."""
    if raw_usage is None:
        return None
    usage: dict[str, int] = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = getattr(raw_usage, field, None)
        if isinstance(val, int):
            usage[field] = val
    return usage or None


def _extract_body_message(body: Any) -> str | None:
    """Extract the message field from a provider error response body."""
    if isinstance(body, str):
        stripped = body.strip()
        if not stripped:
            return None
        try:
            body = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped

    if isinstance(body, list) and body:
        return _extract_body_message(body[0])

    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"]).strip()
        if isinstance(err, str) and err.strip():
            return err.strip()
        if body.get("message"):
            return str(body["message"]).strip()

    return None


def _format_provider_error(exc: Exception, cfg: Config) -> str:
    """Format HTTP status and response message from exc, redacted and capped."""
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)

    body_msg = _extract_body_message(getattr(exc, "body", None))
    if body_msg is None and response is not None:
        try:
            body_msg = _extract_body_message(response.json())
        except Exception:
            raw_text = getattr(response, "text", None)
            if isinstance(raw_text, str):
                body_msg = _extract_body_message(raw_text)

    if not body_msg:
        body_msg = str(exc).strip() or type(exc).__name__

    raw_detail = f"HTTP {status_code}: {body_msg}" if status_code is not None else body_msg
    redacted = redact(raw_detail, cfg)
    if len(redacted) > MAX_ERROR_CHARS:
        return redacted[: MAX_ERROR_CHARS - 3] + "..."
    return redacted


class LLMClient:
    """Single OpenAI-compatible client adapter for Gemini and Groq providers."""

    def __init__(
        self,
        cfg: Config,
        client_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        """Initialize the client with configuration and an optional client factory."""
        self.cfg = cfg
        self._client_factory = client_factory or self._default_client_factory

    @staticmethod
    def _default_client_factory(api_key: str, base_url: str) -> Any:
        return OpenAI(api_key=api_key, base_url=base_url)

    def _call_once(
        self,
        provider: str,
        model: str,
        api_key: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        base_url = PROVIDERS[provider]["base_url"]
        client = self._client_factory(api_key, base_url)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": TEMPERATURE,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        text = getattr(message, "content", None)
        raw_calls = getattr(message, "tool_calls", None) or []
        tool_calls = [_parse_tool_call(tc) for tc in raw_calls]
        usage = _extract_usage(getattr(response, "usage", None))

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            provider=provider,
            model=model,
            usage=usage,
        )

    def _safe_error_message(self, prefix: str, exc: Exception) -> str:
        detail = _format_provider_error(exc, self.cfg)
        return f"{prefix}: {detail}"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send chat messages to the configured provider with retry and fallback.

        Retries up to 3 times (1s, 2s, 4s) on 429, timeout, or 5xx errors.
        Falls back once to the configured fallback provider if retries fail.
        """
        last_exc: Exception | None = None
        for attempt in range(len(BACKOFF_SECONDS) + 1):
            try:
                return self._call_once(
                    self.cfg.provider,
                    self.cfg.model,
                    self.cfg.api_key,
                    messages,
                    tools,
                )
            except Exception as exc:
                if not _is_retryable(exc):
                    raise LLMError(
                        self._safe_error_message(
                            f"LLM request failed ({self.cfg.provider})", exc
                        )
                    ) from exc
                last_exc = exc
                if attempt < len(BACKOFF_SECONDS):
                    time.sleep(BACKOFF_SECONDS[attempt])

        if (
            self.cfg.fallback_provider
            and self.cfg.fallback_model
            and self.cfg.fallback_api_key
        ):
            try:
                return self._call_once(
                    self.cfg.fallback_provider,
                    self.cfg.fallback_model,
                    self.cfg.fallback_api_key,
                    messages,
                    tools,
                )
            except Exception as fb_exc:
                raise LLMError(
                    self._safe_error_message(
                        f"Primary ({self.cfg.provider}) and fallback ({self.cfg.fallback_provider}) failed",
                        fb_exc,
                    )
                ) from fb_exc

        assert last_exc is not None
        raise LLMError(
            self._safe_error_message(
                f"LLM request failed after retries ({self.cfg.provider})", last_exc
            )
        ) from last_exc
