from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ivonar_inference.engine import Engine, GenerationSettings, ModelInfo, ToolCallsEvent, ToolResultEvent
from ivonar_inference.server import create_app
from ivonar_inference.store import ChatStore
from ivonar_inference.tools import CALCULATOR_DEFINITION, FINAL_ANSWER_DEFINITION, ToolConfig, Toolbox, tool_line

from conftest import FakeTokenizer

CALL_1 = 'Let me work it out.\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "12 * 7"}}\n</tool_call>\nignored'
CALL_2 = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "84 + 16"}}\n</tool_call>'
ANSWER = "The result is 100."
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


class ScriptedStream:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs) -> Iterator[str]:
        self.calls.append(kwargs)
        text = self.answers.pop(0) if self.answers else "Nothing more."
        for index in range(0, len(text), 5):
            yield text[index : index + 5]

    @property
    def prompts(self) -> list[str]:
        return [str(call["prompt"]) for call in self.calls]


def scripted_engine(*answers: str) -> tuple[Engine, ScriptedStream]:
    script = ScriptedStream(*answers)
    info = ModelInfo(model_id="ivonar-mini", path=Path("model.pt"), context_tokens=4096, device="cpu")
    return Engine(object(), FakeTokenizer(), info, GenerationSettings(max_tokens=64), stream_fn=script), script


def test_two_tool_rounds_then_a_final_answer() -> None:
    engine, script = scripted_engine(CALL_1, CALL_2, ANSWER)
    toolbox = ToolConfig(clock=False).toolbox()
    events = list(engine.run([{"role": "user", "content": "What is 12 * 7 + 16?"}], None, toolbox))
    text = "".join(item for item in events if isinstance(item, str))
    assert text == CALL_1.replace("\nignored", "") + CALL_2 + ANSWER
    calls = [item for item in events if isinstance(item, ToolCallsEvent)]
    results = [item for item in events if isinstance(item, ToolResultEvent)]
    assert [event.calls[0].arguments["expression"] for event in calls] == ["12 * 7", "84 + 16"]
    assert [event.content for event in results] == ['{"result": "84"}', '{"result": "100"}']

    line = tool_line(CALCULATOR_DEFINITION)
    first, second, third = script.prompts
    assert first == (
        f"<|im_start|><|system|>XML tools:\n{line}<|im_end|>"
        "<|im_start|><|user|>What is 12 * 7 + 16?<|im_end|><|im_start|><|assistant|>"
    )
    assert second == first + (
        'Let me work it out.\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "12 * 7"}}\n</tool_call>'
        '<|im_end|><|im_start|><|tool_call|>{"result": "84"}<|im_end|><|im_start|><|assistant|>'
    )
    assert third == second + (
        CALL_2 + '<|im_end|><|im_start|><|tool_call|>{"result": "100"}<|im_end|><|im_start|><|assistant|>'
    )
    result = engine.last_generation
    assert result.finish_reason == "stop"
    assert result.rounds == 3
    assert result.text == ANSWER
    assert [turn["role"] for turn in result.turns] == ["assistant", "tool", "assistant", "tool", "assistant"]
    assert result.turns[-1]["content"] == ANSWER
    assert result.completion_tokens == sum(engine.count_tokens(part) for part in (CALL_1.replace("\nignored", ""), CALL_2, ANSWER))


def test_the_loop_stops_after_the_round_limit() -> None:
    calls = [CALL_2.replace("84 + 16", f"84 + {index}") for index in range(10)]
    engine, script = scripted_engine(*calls)
    toolbox = ToolConfig(max_rounds=5).toolbox()
    events = list(engine.run([{"role": "user", "content": "Loop forever"}], None, toolbox))
    assert len([item for item in events if isinstance(item, ToolResultEvent)]) == 5
    assert len(script.calls) == 6
    assert engine.last_generation.finish_reason == "stop"
    assert engine.last_generation.rounds == 6


def test_an_unreadable_call_returns_an_error_to_the_model() -> None:
    engine, script = scripted_engine('<tool_call>\n{"name": "calculator", "arguments": {expression}}\n</tool_call>', ANSWER)
    events = list(engine.run([{"role": "user", "content": "Compute"}], None, ToolConfig().toolbox()))
    result = next(item for item in events if isinstance(item, ToolResultEvent))
    assert "error" in json.loads(result.content)
    assert script.prompts[1].endswith(f"<|im_start|><|tool_call|>{result.content}<|im_end|><|im_start|><|assistant|>")
    assert engine.last_generation.text == ANSWER


def test_a_client_tool_ends_the_answer_with_tool_calls() -> None:
    engine, script = scripted_engine('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>')
    toolbox = ToolConfig(calculator=False).toolbox(client=[WEATHER_TOOL])
    events = list(engine.run([{"role": "user", "content": "Weather in Paris?"}], None, toolbox))
    pending = [item for item in events if isinstance(item, ToolCallsEvent)]
    assert len(pending) == 1 and pending[0].pending
    result = engine.last_generation
    assert result.finish_reason == "tool_calls"
    assert [(call.name, dict(call.arguments)) for call in result.tool_calls] == [("get_weather", {"city": "Paris"})]
    assert len(script.calls) == 1
    assert json.dumps(WEATHER_TOOL, ensure_ascii=False) in script.prompts[0]


def test_final_answer_ends_the_loop_with_its_answer() -> None:
    engine, script = scripted_engine('<tool_call>\n{"name": "final_answer", "arguments": {"answer": "Paris."}}\n</tool_call>')
    engine.complete([{"role": "user", "content": "Capital of France?"}], None, Toolbox(definitions=(FINAL_ANSWER_DEFINITION,)))
    assert engine.last_generation.final_answer == "Paris."
    assert engine.last_generation.finish_reason == "stop"
    assert len(script.calls) == 1


def test_reasoning_tokens_are_kept_as_reasoning_in_the_next_round() -> None:
    engine, script = scripted_engine("<|think|>Use the tool.<|/think|>" + CALL_2, ANSWER)
    list(engine.run([{"role": "user", "content": "Sum"}], None, ToolConfig().toolbox()))
    assert "<|im_start|><|assistant|><|think|>Use the tool.<|/think|><tool_call>" in script.prompts[1]
    assert engine.last_generation.turns[0]["content"].startswith("<think>Use the tool.</think>")


def test_large_tool_results_shrink_to_fit_the_context() -> None:
    engine, script = scripted_engine(CALL_2, ANSWER)
    engine.info = ModelInfo(model_id="m", path=Path("m.pt"), context_tokens=200, device="cpu")
    huge = replace(ToolConfig().toolbox(), handlers={"calculator": lambda arguments: "word " * 1000})
    list(engine.run([{"role": "user", "content": "Go"}], GenerationSettings(max_tokens=32), huge))
    assert "_truncated_" in script.prompts[1]
    assert engine.count_tokens(script.prompts[1]) + 32 <= 200


@pytest.fixture
def api_client() -> tuple[TestClient, ScriptedStream]:
    engine, script = scripted_engine()
    return TestClient(create_app(engine, default_system="", tools=ToolConfig())), script


def test_api_returns_client_tool_calls(api_client) -> None:
    client, script = api_client
    script.answers = ['Checking.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>']
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER_TOOL]},
    )
    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Checking."
    call = choice["message"]["tool_calls"][0]
    assert call["type"] == "function" and call["id"].startswith("call_")
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}
    assert script.prompts[0].startswith("<|im_start|><|system|>XML tools:\n" + json.dumps(WEATHER_TOOL) + "<|im_end|>")


def test_api_renders_tool_results_from_the_client(api_client) -> None:
    client, script = api_client
    script.answers = ["It is sunny in Paris."]
    response = client.post(
        "/v1/chat/completions",
        json={
            "tools": [WEATHER_TOOL],
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"sky": "sunny"}'},
            ],
        },
    )
    assert response.status_code == 200
    payload = response.json()["choices"][0]
    assert payload["finish_reason"] == "stop"
    assert payload["message"] == {"role": "assistant", "content": "It is sunny in Paris."}
    assert script.prompts[0].endswith(
        '<|im_start|><|assistant|><tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call><|im_end|>'
        '<|im_start|><|tool_call|>{"sky": "sunny"}<|im_end|><|im_start|><|assistant|>'
    )


def test_api_streams_tool_calls_as_deltas(api_client) -> None:
    client, script = api_client
    script.answers = ['<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome"}}\n</tool_call>']
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Rome?"}], "tools": [WEATHER_TOOL], "stream": True},
    ) as response:
        lines = [line for line in response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks) == ""
    deltas = [chunk["choices"][0]["delta"]["tool_calls"] for chunk in chunks if "tool_calls" in chunk["choices"][0]["delta"]]
    assert deltas[0][0]["index"] == 0
    assert deltas[0][0]["function"] == {"name": "get_weather", "arguments": '{"city": "Rome"}'}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_api_runs_named_builtin_tools_on_the_server(api_client) -> None:
    client, script = api_client
    script.answers = [CALL_2, ANSWER]
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "84 + 16?"}], "builtin_tools": ["calculator"]},
    )
    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": ANSWER}
    assert choice["finish_reason"] == "stop"
    assert '<|tool_call|>{"result": "100"}<|im_end|>' in script.prompts[1]
    plain = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]})
    assert "XML tools" not in script.prompts[-1] and plain.status_code == 200


def test_api_refuses_unknown_builtin_tools(api_client) -> None:
    client, _ = api_client
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "News?"}], "builtin_tools": ["web_search"]},
    )
    assert response.status_code == 400
    assert "unknown built-in tool: web_search" in response.json()["detail"]
    bad = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "bad name"}}]},
    )
    assert bad.status_code == 422


def test_tool_choice_shapes_the_prompt(api_client) -> None:
    client, script = api_client
    script.answers = ['{"city": "Oslo"}}\n</tool_call>', "Plain answer."]
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Oslo?"}],
            "tools": [WEATHER_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        },
    )
    assert script.prompts[0].endswith('<|im_start|><|assistant|><tool_call>\n{"name": "get_weather", "arguments": ')
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"city": "Oslo"}'
    client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Oslo?"}], "tools": [WEATHER_TOOL], "tool_choice": "none"},
    )
    assert "XML tools" not in script.prompts[-1]


def _events(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]


def test_chat_page_answers_show_and_store_tool_rounds(tmp_path: Path) -> None:
    engine, script = scripted_engine(CALL_2, ANSWER)
    client = TestClient(create_app(engine, default_system="Be brief.", store=ChatStore(tmp_path / "chats"), tools=ToolConfig()))
    status = client.get("/api/status").json()
    assert status["tools"] == {
        "calculator": True,
        "clock": True,
        "max_rounds": 5,
        "enabled": ["calculator", "get_current_datetime"],
    }
    chat_id = client.post("/api/chats").json()["id"]
    with client.stream("POST", f"/api/chats/{chat_id}/messages", json={"content": "84 + 16?"}) as response:
        events = _events(response)
    kinds = [next(iter(event)) for event in events]
    assert "tool_call" in kinds and "tool_result" in kinds and events[-1]["done"]
    assert next(event for event in events if "tool_call" in event)["tool_call"]["name"] == "calculator"
    assert next(event for event in events if "tool_result" in event)["tool_result"]["content"] == '{"result": "100"}'
    assert events[-1]["rounds"] == 2
    assert script.prompts[0].startswith("<|im_start|><|system|>Be brief.\n\nXML tools:\n")
    messages = client.get(f"/api/chats/{chat_id}").json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["content"] == CALL_2 and messages[3]["content"] == ANSWER

    script.answers = ["Again: 100."]
    with client.stream("POST", f"/api/chats/{chat_id}/regenerate", json={}) as response:
        _events(response)
    messages = client.get(f"/api/chats/{chat_id}").json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "Again: 100."


def test_a_final_answer_the_engine_refused_is_not_shown_as_the_answer(tmp_path: Path) -> None:
    turn = '<tool_call>\n{"name": "final_answer", "arguments": {"answer": "Paris"}}\n</tool_call>'
    engine, _ = scripted_engine(turn, "Paris.")
    client = TestClient(create_app(engine, store=ChatStore(tmp_path / "chats"), tools=ToolConfig()))
    chat_id = client.post("/api/chats").json()["id"]
    with client.stream("POST", f"/api/chats/{chat_id}/messages", json={"content": "Capital of France?"}) as response:
        events = _events(response)
    calls = [event["tool_call"] for event in events if "tool_call" in event]
    assert calls[0]["error"].startswith('unknown tool "final_answer"') and "answer" not in calls[0]
    messages = client.get(f"/api/chats/{chat_id}").json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "assistant"]
    assert not any("answer" in message for message in messages)


def test_settings_switch_tools_and_the_ngram_block(tmp_path: Path) -> None:
    engine, _ = scripted_engine()
    client = TestClient(create_app(engine, store=ChatStore(tmp_path / "chats"), tools=ToolConfig()))
    status = client.post("/api/settings", json={"calculator": False, "no_repeat_ngram_size": 3}).json()
    assert status["tools"]["enabled"] == ["get_current_datetime"]
    assert status["defaults"]["no_repeat_ngram_size"] == 3
    assert engine.defaults.no_repeat_ngram_size == 3
    assert client.post("/api/settings", json={"no_repeat_ngram_size": -1}).status_code == 422
