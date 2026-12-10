"""Tests for miniagent.llm."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from miniagent.config import Config
from miniagent.llm import LLMClient, LLMError


class FakeRateLimitError(Exception):
    """Fake 429 error carrying status_code."""

    def __init__(self, message: str = "rate limited") -> None:
        super().__init__(message)
        self.status_code = 429


def _make_completion(
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    usage: dict[str, int] | None = None,
) -> SimpleNamespace:
    raw_usage = SimpleNamespace(**usage) if usage else None
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=raw_usage)


def _make_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_tool_calls_are_parsed() -> None:
    recorded_kwargs: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            recorded_kwargs.append(kwargs)
            tc = _make_tool_call("call_1", "read_file", '{"path": "README.md"}')
            return _make_completion(
                content=None,
                tool_calls=[tc],
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(provider="gemini", model="gemini-2.5-flash", api_key="secret-1")
    client = LLMClient(cfg, client_factory=factory)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    resp = client.chat([{"role": "user", "content": "hi"}], tools=tools)

    assert resp.provider == "gemini"
    assert resp.model == "gemini-2.5-flash"
    assert resp.text is None
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_1"
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "README.md"}
    assert resp.tool_calls[0].parse_error is None
    assert resp.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert recorded_kwargs[0]["temperature"] == 0.2
    assert recorded_kwargs[0]["tool_choice"] == "auto"
    assert "parallel_tool_calls" not in recorded_kwargs[0]


def test_bad_json_arguments_produce_parse_error() -> None:
    class FakeCompletions:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            tc = _make_tool_call("call_bad", "edit_file", '{"path": "a.py",')
            return _make_completion(content=None, tool_calls=[tc])

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(provider="gemini", model="gemini-2.5-flash", api_key="secret-1")
    client = LLMClient(cfg, client_factory=factory)

    resp = client.chat([{"role": "user", "content": "edit"}])

    assert len(resp.tool_calls) == 1
    tc = resp.tool_calls[0]
    assert tc.arguments == {}
    assert tc.raw_arguments == '{"path": "a.py",'
    assert tc.parse_error is not None


def test_429_triggers_retry_then_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr("miniagent.llm.time.sleep", lambda s: sleep_calls.append(s))

    call_log: list[tuple[str, str]] = []

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        class FakeCompletions:
            def create(self, **kwargs: Any) -> SimpleNamespace:
                call_log.append((api_key, kwargs["model"]))
                if api_key == "gem-key":
                    raise FakeRateLimitError("429 too many requests")
                return _make_completion(content="pong")

        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="gem-key",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-120b",
        fallback_api_key="groq-key",
    )
    client = LLMClient(cfg, client_factory=factory)
    resp = client.chat([{"role": "user", "content": "ping"}])

    assert sleep_calls == [1, 2, 4]
    assert call_log == [
        ("gem-key", "gemini-2.5-flash"),
        ("gem-key", "gemini-2.5-flash"),
        ("gem-key", "gemini-2.5-flash"),
        ("gem-key", "gemini-2.5-flash"),
        ("groq-key", "openai/gpt-oss-120b"),
    ]
    assert resp.provider == "groq"
    assert resp.model == "openai/gpt-oss-120b"
    assert resp.text == "pong"


def test_non_retryable_error_redacts_api_key() -> None:
    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        class FakeCompletions:
            def create(self, **kwargs: Any) -> SimpleNamespace:
                raise RuntimeError(f"bad request using {api_key}")

        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(provider="gemini", model="gemini-2.5-flash", api_key="top-secret-value")
    client = LLMClient(cfg, client_factory=factory)

    with pytest.raises(LLMError) as exc_info:
        client.chat([{"role": "user", "content": "ping"}])

    assert "top-secret-value" not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_api_error_includes_status_body_message_truncated_and_redacted() -> None:
    class FakeAPIStatusError(Exception):
        def __init__(self, status_code: int, body: dict[str, Any]) -> None:
            super().__init__("raw sdk error")
            self.status_code = status_code
            self.body = body

    long_msg = "Invalid key top-secret-value: " + ("x" * 400)

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        class FakeCompletions:
            def create(self, **kwargs: Any) -> SimpleNamespace:
                raise FakeAPIStatusError(
                    400,
                    {"error": {"message": long_msg, "type": "invalid_request_error"}},
                )

        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(provider="gemini", model="gemini-2.5-flash", api_key="top-secret-value")
    client = LLMClient(cfg, client_factory=factory)

    with pytest.raises(LLMError) as exc_info:
        client.chat([{"role": "user", "content": "ping"}])

    err_text = str(exc_info.value)
    assert "400" in err_text
    assert "Invalid key ***:" in err_text
    assert "top-secret-value" not in err_text
    detail = err_text.split("LLM request failed (gemini): ", 1)[1]
    assert len(detail) == 300
    assert detail.endswith("...")
