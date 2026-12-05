from __future__ import annotations

import json
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .engine import GenerationResult, GenerationSettings
from .tools import ToolCall, definition_name, normalized_definition, tool_call_text


class ToolFunction(BaseModel):
    name: str
    arguments: str | dict[str, Any] = "{}"


class ToolCallItem(BaseModel):
    id: str | None = None
    type: Literal["function"] = "function"
    function: ToolFunction


ROLE_ALIASES = {"developer": "system", "function": "tool"}


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool", "function"]
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[ToolCallItem] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @field_validator("content")
    @classmethod
    def _content_as_text(cls, value: str | list[dict[str, Any]] | None) -> str | None:
        if value is None or isinstance(value, str):
            return value
        parts = []
        for part in value:
            if part.get("type") != "text":
                raise ValueError("only text content parts are supported")
            parts.append(str(part.get("text", "")))
        return "".join(parts)

    @model_validator(mode="after")
    def _content_is_present(self) -> ChatMessage:
        if self.content is None and not (self.role == "assistant" and self.tool_calls):
            raise ValueError("a message needs content")
        return self

    def rendered(self) -> dict[str, str]:
        content = str(self.content or "")
        role = ROLE_ALIASES.get(self.role, self.role)
        if role == "assistant" and self.tool_calls:
            blocks = "\n".join(tool_call_text(call.function.name, call.function.arguments) for call in self.tool_calls)
            content = f"{content.strip()}\n{blocks}" if content.strip() else blocks
        return {"role": role, "content": content}


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    repetition_penalty: float | None = None
    no_repeat_ngram_size: int | None = Field(default=None, ge=0, le=64)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    builtin_tools: list[str] | None = None

    @field_validator("stop")
    @classmethod
    def _stop_as_list(cls, value: str | list[str] | None) -> list[str] | None:
        if value is None:
            return None
        items = [value] if isinstance(value, str) else list(value)
        if len(items) > 4:
            raise ValueError("at most four stop strings are supported")
        return items

    @field_validator("tools")
    @classmethod
    def _tools_are_functions(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if value is None:
            return None
        names = [definition_name(normalized_definition(tool)) for tool in value]
        if len(set(names)) != len(names):
            raise ValueError("tool names must be unique")
        return value

    @field_validator("tool_choice")
    @classmethod
    def _known_tool_choice(cls, value: str | dict[str, Any] | None) -> str | dict[str, Any] | None:
        if isinstance(value, str) and value not in {"none", "auto", "required"}:
            raise ValueError('tool_choice must be "none", "auto", "required" or a function')
        if isinstance(value, dict):
            function = value.get("function")
            if value.get("type") != "function" or not isinstance(function, dict) or not function.get("name"):
                raise ValueError('a tool_choice object needs {"type": "function", "function": {"name": ...}}')
        return value

    def settings(self, defaults: GenerationSettings) -> GenerationSettings:
        limit = self.max_tokens if self.max_tokens is not None else self.max_completion_tokens
        return GenerationSettings(
            max_tokens=limit if limit is not None else defaults.max_tokens,
            temperature=self.temperature if self.temperature is not None else defaults.temperature,
            top_k=self.top_k if self.top_k is not None else defaults.top_k,
            repetition_penalty=(
                self.repetition_penalty if self.repetition_penalty is not None else defaults.repetition_penalty
            ),
            stop=tuple(self.stop) if self.stop else defaults.stop,
            no_repeat_ngram_size=(
                self.no_repeat_ngram_size if self.no_repeat_ngram_size is not None else defaults.no_repeat_ngram_size
            ),
        )

    def client_tools(self) -> list[dict[str, Any]]:
        if self.tool_choice == "none":
            return []
        return list(self.tools or [])

    def tool_prefix(self) -> str:
        if self.tool_choice == "none" or not (self.tools or self.builtin_tools):
            return ""
        if self.tool_choice == "required":
            return "<tool_call>\n"
        if isinstance(self.tool_choice, dict):
            name = json.dumps(str(self.tool_choice["function"]["name"]), ensure_ascii=False)
            return '<tool_call>\n{"name": ' + name + ', "arguments": '
        return ""

    def rendered_messages(self) -> list[dict[str, str]]:
        rendered = [message.rendered() for message in self.messages]
        system = [message["content"].strip() for message in rendered if message["role"] == "system"]
        others = [message for message in rendered if message["role"] != "system"]
        if not system:
            return others
        return [{"role": "system", "content": "\n\n".join(part for part in system if part)}, *others]


def completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def model_card(model_id: str) -> dict[str, object]:
    return {"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "ivonar"}


def completion_payload(
    request_id: str,
    model_id: str,
    result: GenerationResult,
    content: str | None = None,
    tool_calls: tuple[ToolCall, ...] = (),
) -> dict[str, object]:
    message: dict[str, object] = {"role": "assistant", "content": result.text if content is None else content}
    if tool_calls:
        message["content"] = message["content"] or None
        message["tool_calls"] = [call.as_openai() for call in tool_calls]
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        },
    }


def tool_call_deltas(calls: tuple[ToolCall, ...]) -> list[dict[str, object]]:
    return [{"index": index, **call.as_openai()} for index, call in enumerate(calls)]


def chunk_payload(
    request_id: str,
    model_id: str,
    created: int,
    delta: dict[str, object],
    finish_reason: str | None = None,
) -> dict[str, object]:
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
