"""Test doubles for scripted LLM responses in offline tests."""

from __future__ import annotations

import copy
import json
from typing import Any, Iterable

from miniagent.llm import LLMResponse, ToolCall


def make_tool_response(
    name: str,
    arguments: dict[str, Any] | str,
    *,
    call_id: str = "call_1",
    extra_content: dict[str, Any] | None = None,
    text: str | None = None,
    provider: str = "gemini",
    model: str = "gemini-3.8-flash",
    usage: dict[str, int] | None = None,
    parse_error: str | None = None,
) -> LLMResponse:
    """Create a scripted LLMResponse containing a single tool call."""
    if isinstance(arguments, str):
        raw_args = arguments
        parsed_args: dict[str, Any] = {}
        if parse_error is None:
            try:
                decoded = json.loads(raw_args)
                if isinstance(decoded, dict):
                    parsed_args = decoded
                else:
                    parse_error = f"Expected JSON object, got {type(decoded).__name__}"
            except json.JSONDecodeError as exc:
                parse_error = str(exc)
    else:
        parsed_args = dict(arguments)
        raw_args = json.dumps(parsed_args)

    tc = ToolCall(
        id=call_id,
        name=name,
        arguments=parsed_args,
        raw_arguments=raw_args,
        parse_error=parse_error,
    )
    tc_dict: dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": raw_args},
    }
    if extra_content is not None:
        tc_dict["extra_content"] = copy.deepcopy(extra_content)

    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": [tc_dict],
    }
    if text is not None:
        assistant_message["content"] = text

    return LLMResponse(
        text=text,
        tool_calls=[tc],
        provider=provider,
        model=model,
        usage=usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        assistant_message=assistant_message,
    )


def make_multi_tool_response(
    calls: list[tuple[str, dict[str, Any] | str, str]],
    *,
    text: str | None = None,
    provider: str = "gemini",
    model: str = "gemini-3.8-flash",
    usage: dict[str, int] | None = None,
) -> LLMResponse:
    """Create a scripted LLMResponse containing multiple tool calls in one message."""
    tool_calls: list[ToolCall] = []
    tc_dicts: list[dict[str, Any]] = []
    for name, arguments, call_id in calls:
        if isinstance(arguments, str):
            raw_args = arguments
            parsed_args: dict[str, Any] = {}
            parse_error: str | None = None
            try:
                decoded = json.loads(raw_args)
                if isinstance(decoded, dict):
                    parsed_args = decoded
                else:
                    parse_error = f"Expected JSON object, got {type(decoded).__name__}"
            except json.JSONDecodeError as exc:
                parse_error = str(exc)
        else:
            parsed_args = dict(arguments)
            raw_args = json.dumps(parsed_args)
            parse_error = None

        tool_calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=parsed_args,
                raw_arguments=raw_args,
                parse_error=parse_error,
            )
        )
        tc_dicts.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_args},
            }
        )

    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": tc_dicts,
    }
    if text is not None:
        assistant_message["content"] = text

    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        provider=provider,
        model=model,
        usage=usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        assistant_message=assistant_message,
    )


def make_text_response(
    text: str,
    *,
    provider: str = "gemini",
    model: str = "gemini-3.8-flash",
    usage: dict[str, int] | None = None,
) -> LLMResponse:
    """Create a scripted text-only LLMResponse with no tool calls."""
    return LLMResponse(
        text=text,
        tool_calls=[],
        provider=provider,
        model=model,
        usage=usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        assistant_message={"role": "assistant", "content": text},
    )


class FakeLLM:
    """Scripted LLM client stand-in that records every chat call offline."""

    def __init__(self, responses: Iterable[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.received_messages: list[list[dict[str, Any]]] = []
        self.received_tools: list[list[dict[str, Any]] | None] = []
        self.received_tool_choices: list[str] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> LLMResponse:
        self.received_messages.append(copy.deepcopy(messages))
        self.received_tools.append(copy.deepcopy(tools))
        self.received_tool_choices.append(tool_choice)

        if self._index >= len(self._responses):
            raise AssertionError(
                f"FakeLLM ran out of scripted responses after {self._index} calls."
            )
        item = self._responses[self._index]
        self._index += 1
        if isinstance(item, Exception):
            raise item
        return item
