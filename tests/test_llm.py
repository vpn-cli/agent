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


def test_gemini_thought_signature_preserved_and_sent_back_unchanged() -> None:
    recorded_messages: list[list[dict[str, Any]]] = []

    class FakeToolCallObj:
        def __init__(self) -> None:
            self.id = "call_sig_1"
            self.type = "function"
            self.function = SimpleNamespace(name="list_files", arguments='{"path": "."}')
            self.extra_content = {"google": {"thought_signature": "sig-12345"}}

        def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
            return {
                "id": self.id,
                "type": self.type,
                "function": {"name": self.function.name, "arguments": self.function.arguments},
                "extra_content": self.extra_content,
            }

    class FakeMessageObj:
        def __init__(self, content: str | None, tool_calls: list[Any] | None) -> None:
            self.role = "assistant"
            self.content = content
            self.tool_calls = tool_calls

        def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
            data: dict[str, Any] = {"role": self.role}
            if not exclude_none or self.content is not None:
                data["content"] = self.content
            if self.tool_calls is not None:
                data["tool_calls"] = [tc.model_dump(exclude_none=exclude_none) for tc in self.tool_calls]
            return data

    class FakeCompletions:
        def __init__(self) -> None:
            self.turn = 0

        def create(self, **kwargs: Any) -> SimpleNamespace:
            recorded_messages.append(kwargs["messages"])
            self.turn += 1
            if self.turn == 1:
                msg = FakeMessageObj(content=None, tool_calls=[FakeToolCallObj()])
            else:
                msg = FakeMessageObj(content="done", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    completions = FakeCompletions()

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        return SimpleNamespace(chat=SimpleNamespace(completions=completions))

    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="gem-key")
    client = LLMClient(cfg, client_factory=factory)

    history: list[dict[str, Any]] = [{"role": "user", "content": "explore"}]
    resp1 = client.chat(history)
    assert resp1.assistant_message["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-12345"}
    }

    history.append(resp1.assistant_message)
    history.append({"role": "tool", "tool_call_id": "call_sig_1", "content": "./\nREADME.md"})
    resp2 = client.chat(history)

    assert resp2.text == "done"
    sent_assistant = recorded_messages[1][1]
    assert sent_assistant == resp1.assistant_message
    assert sent_assistant["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-12345"}
    }


def test_extra_content_stripped_for_groq_without_mutating_history() -> None:
    recorded_messages: list[list[dict[str, Any]]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            recorded_messages.append(kwargs["messages"])
            return _make_completion(content="ok")

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(provider="groq", model="openai/gpt-oss-120b", api_key="groq-key")
    client = LLMClient(cfg, client_factory=factory)

    history: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "extra_content": {"google": {"thought": "hidden"}},
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "list_files", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "sig-xyz"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "ok"},
    ]

    client.chat(history)

    sent_assistant = recorded_messages[0][1]
    assert "extra_content" not in sent_assistant
    assert "extra_content" not in sent_assistant["tool_calls"][0]
    # Original history must remain untouched
    assert "extra_content" in history[1]
    assert "extra_content" in history[1]["tool_calls"][0]


def test_fallback_is_sticky_across_subsequent_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("miniagent.llm.time.sleep", lambda s: None)
    call_log: list[tuple[str, str]] = []

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        class FakeCompletions:
            def create(self, **kwargs: Any) -> SimpleNamespace:
                call_log.append((api_key, kwargs["model"]))
                if api_key == "gem-key":
                    raise FakeRateLimitError("429")
                return _make_completion(content="from-groq")

        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(
        provider="gemini",
        model="gemini-3.8-flash",
        api_key="gem-key",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-120b",
        fallback_api_key="groq-key",
    )
    client = LLMClient(cfg, client_factory=factory)

    resp1 = client.chat([{"role": "user", "content": "first"}])
    resp2 = client.chat([{"role": "user", "content": "second"}])

    assert resp1.provider == "groq"
    assert resp2.provider == "groq"
    # First call: 4 Gemini attempts + 1 Groq fallback; second call: straight to Groq
    assert call_log == [
        ("gem-key", "gemini-3.8-flash"),
        ("gem-key", "gemini-3.8-flash"),
        ("gem-key", "gemini-3.8-flash"),
        ("gem-key", "gemini-3.8-flash"),
        ("groq-key", "openai/gpt-oss-120b"),
        ("groq-key", "openai/gpt-oss-120b"),
    ]


def test_tool_choice_required_forwarded_and_400_falls_back_to_auto(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen_choices: list[str] = []

    class FakeBadRequestError(Exception):
        def __init__(self) -> None:
            super().__init__("unsupported tool_choice")
            self.status_code = 400

    class FakeCompletions:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            seen_choices.append(kwargs["tool_choice"])
            if kwargs["tool_choice"] == "required":
                raise FakeBadRequestError()
            return _make_completion(content="ok")

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(provider="gemini", model="gemini-3.8-flash", api_key="gem-key")
    client = LLMClient(cfg, client_factory=factory)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Finish",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    with caplog.at_level("WARNING", logger="miniagent.llm"):
        resp = client.chat(
            [{"role": "user", "content": "done"}],
            tools=tools,
            tool_choice="required",
        )

    assert resp.text == "ok"
    assert seen_choices == ["required", "auto"]
    assert any("400" in rec.message and "auto" in rec.message for rec in caplog.records)


def test_primary_and_fallback_both_fail_includes_both_errors_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("miniagent.llm.time.sleep", lambda _s: None)

    class FakeForbiddenError(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.status_code = 403

    def factory(api_key: str, base_url: str) -> SimpleNamespace:
        class FakeCompletions:
            def create(self, **kwargs: Any) -> SimpleNamespace:
                if api_key == "gem-secret-key":
                    raise FakeRateLimitError("Gemini quota exhausted for gem-secret-key")
                raise FakeForbiddenError("Groq blocked network for groq-secret-key")

        return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    cfg = Config(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        api_key="gem-secret-key",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-120b",
        fallback_api_key="groq-secret-key",
    )
    client = LLMClient(cfg, client_factory=factory)

    with pytest.raises(LLMError) as exc_info:
        client.chat([{"role": "user", "content": "ping"}])

    err = str(exc_info.value)
    assert "gemini" in err
    assert "Gemini quota exhausted" in err
    assert "groq" in err
    assert "Groq blocked network" in err
    assert "gem-secret-key" not in err
    assert "groq-secret-key" not in err
