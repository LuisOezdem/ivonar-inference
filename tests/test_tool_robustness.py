from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ivonar_inference.engine import (
    Engine,
    GenerationSettings,
    ModelInfo,
    ToolResultEvent,
    _cut_after_tool_calls,
)
from ivonar_inference.generation import SpanGuard, stream_text
from ivonar_inference.protocol import ChatCompletionRequest
from ivonar_inference.tokenizer import TernaryTokenizer, format_chat_messages
from ivonar_inference.tools import (
    CALCULATOR_DEFINITION,
    ToolCall,
    ToolConfig,
    calculator,
    normalize_expression,
    parse_tool_calls,
    tool_line,
)

from conftest import FakeTokenizer

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}


class Script:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs) -> Iterator[str]:
        self.calls.append(kwargs)
        text = self.answers.pop(0) if self.answers else "Done."
        for index in range(0, len(text), 3):
            yield text[index : index + 3]


def engine_with(*answers: str, tokenizer=None) -> tuple[Engine, Script]:
    script = Script(*answers)
    info = ModelInfo(model_id="ivonar-mini", path=Path("model.pt"), context_tokens=4096, device="cpu")
    return Engine(object(), tokenizer or FakeTokenizer(), info, GenerationSettings(max_tokens=128), stream_fn=script), script


@pytest.mark.parametrize(
    ("text", "name", "arguments"),
    [
        ('<tool_call>\n{"name": "calculator", "arguments": {"expression": "17.5%*2480"}}\n</tool_call>', "calculator", {"expression": "17.5%*2480"}),
        ("<tool_call>{'name': 'get_weather', 'arguments': {'city': 'Paris',}}</tool_call>", "get_weather", {"city": "Paris"}),
        ('<tool_call>{"name": "get_weather", "arguments": {"city": "Paris", "metric": True}}</tool_call>', "get_weather", {"city": "Paris", "metric": True}),
        ('<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"},}</tool_call>', "get_weather", {"city": "Paris"}),
        ('<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}</tool_call>', "get_weather", {"city": "Paris"}),
        ('<tool_call>{"name": "get_weather", "arguments": "{\\"city\\": \\"Rome\\"}"}</tool_call>', "get_weather", {"city": "Rome"}),
        ('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome"}} I will wait.\n</tool_call>', "get_weather", {"city": "Rome"}),
        ('<tool_call>{"type": "function", "function": {"name": "get_weather", "arguments": "{\\"city\\": \\"Oslo\\"}"}}</tool_call>', "get_weather", {"city": "Oslo"}),
        ("<tool_call>{'name': 'search', 'arguments': {'query': 'it\\'s \"quoted\"'}}</tool_call>", "search", {"query": "it's \"quoted\""}),
    ],
)
def test_lenient_parsing_reads_what_small_models_write(text: str, name: str, arguments: dict) -> None:
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].error is None, calls[0].error
    assert (calls[0].name, dict(calls[0].arguments)) == (name, arguments)


def test_several_objects_in_one_block_and_lists_become_several_calls() -> None:
    calls = parse_tool_calls('<tool_call>\n{"name": "a", "arguments": {}}\n{"name": "b", "arguments": {"x": 1}}\n</tool_call>')
    assert [call.name for call in calls] == ["a", "b"]
    listed = parse_tool_calls('<tool_call>[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]</tool_call>')
    assert [call.name for call in listed] == ["a", "b"]


def test_unclosed_calls_count_only_when_asked() -> None:
    text = 'Sure.\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "2+2"}}\n'
    assert parse_tool_calls(text) == []
    calls = parse_tool_calls(text, allow_unclosed=True)
    assert [(call.name, call.error) for call in calls] == [("calculator", None)]
    broken = parse_tool_calls('<tool_call>{"name": "calculator", "argum', allow_unclosed=True)
    assert broken[0].error


def test_ambiguous_bodies_are_refused_not_guessed() -> None:
    for body in ('{"name": "x", "arguments": {"a": }}', '{"name": "x", "arguments": {"a": "open', "name: x", '{"name": "x"]'):
        call = parse_tool_calls(f"<tool_call>{body}</tool_call>")[0]
        assert call.error, body


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("17.5%*2480", "434"),
        ("2480 * 17.5%", "434"),
        ("15% of 80", "12"),
        ("(5+5)% of 50", "5"),
        ("200 + 10%", "200.1"),
        ("17 % 5", "2"),
        ("3 x 4", "12"),
        ("$1,200 × 3", "3600"),
        ("−5 + 2", "-3"),
        ("10 – 4", "6"),
        ("2(3+4)", "14"),
        ("2pi", "6.283185307"),
        ("x = 5*3", "15"),
        ("12*7=", "84"),
        ("√16 + 5²", "29"),
        ("[2 + 3] * 4", "20"),
        ("max(3, 9, 4) - min(2, 8)", "7"),
        ("factorial(5)", "120"),
        ("1,234,567 + 1", "1234568"),
        ("log(100, 10)", "2"),
    ],
)
def test_the_calculator_reads_what_the_model_writes(expression: str, expected: str) -> None:
    assert json.loads(calculator(expression)) == {"result": expected}


@pytest.mark.parametrize(
    "expression",
    ['__import__("os")', "(1).__class__", "9 ** 9 ** 9", "factorial(10000)", "open('x')", "a.b", "1 +", "lambda: 1", "2 ** 5000"],
)
def test_the_calculator_stays_safe_after_normalisation(expression: str) -> None:
    assert set(json.loads(calculator(expression))) == {"error"}


def test_percent_normalisation_keeps_precedence() -> None:
    assert normalize_expression("5%**2") == "(5/100) ** 2"
    assert normalize_expression("(1+2)%") == "( ( 1 + 2 ) /100 )"


def test_prepare_repairs_what_can_be_read_and_explains_the_rest() -> None:
    box = ToolConfig(calculator=True).toolbox(client=[WEATHER])
    assert box.prepare(ToolCall("Get_Weather", {"city": "Paris"})).name == "get_weather"
    assert box.prepare(ToolCall("functions.get_weather", {"city": "Paris"})).name == "get_weather"
    assert dict(box.prepare(ToolCall("get_weather", {"city": "Paris", "days": "3"})).arguments) == {"city": "Paris", "days": 3}
    assert dict(box.prepare(ToolCall("calculator", {"expr": "2+2"})).arguments) == {"expression": "2+2"}
    assert dict(box.prepare(ToolCall("calculator", {"expression": 12})).arguments) == {"expression": "12"}
    text_arguments = parse_tool_calls('<tool_call>{"name": "calculator", "arguments": "17.5%*2480"}</tool_call>')[0]
    assert text_arguments.error and text_arguments.raw_arguments == "17.5%*2480"
    repaired = box.prepare(text_arguments)
    assert repaired.error is None and dict(repaired.arguments) == {"expression": "17.5%*2480"}
    unknown = box.prepare(ToolCall("get_time", {}))
    assert unknown.error == 'unknown tool "get_time"; the available tools are: calculator, get_current_datetime, get_weather'
    missing = box.prepare(ToolCall("get_weather", {"unit": "celsius"}))
    assert missing.error.startswith('missing the required argument "city"') and '"unit" (optional)' in missing.error
    assert box.prepare(ToolCall("get_weather", {"city": "Rome", "unit": "kelvin"})).error == '"unit" must be one of "celsius", "fahrenheit"'
    assert json.loads(box.execute(ToolCall("calculator", {"input": "6*7"}))) == {"result": "42"}
    assert "unknown tool" in json.loads(box.execute(ToolCall("rm", {})))["error"]


def test_the_cutter_keeps_parallel_calls_and_drops_invented_text() -> None:
    def run(text: str) -> tuple[str, list[str]]:
        hits: list[str] = []
        out = "".join(_cut_after_tool_calls(iter([text[i : i + 2] for i in range(0, len(text), 2)]), hits))
        return out, hits

    one = '<tool_call>\n{"name": "a"}\n</tool_call>'
    two = one + "\n" + one
    assert run(one + "\nThe result is 4.") == (one, ["</tool_call>"])
    assert run(two + "\n\nI called both.") == (two, ["</tool_call>"])
    assert run(two) == (two, ["</tool_call>"])
    assert run("No call here.") == ("No call here.", [])
    assert run(one + "\n<tool_") == (one, ["</tool_call>"])


def test_parallel_calls_run_in_one_round() -> None:
    engine, script = engine_with(
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2*3"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "4*5"}}\n</tool_call>\nThe answers are',
        "6 and 20.",
    )
    events = list(engine.run([{"role": "user", "content": "2*3 and 4*5?"}], None, ToolConfig().toolbox()))
    results = [event.content for event in events if isinstance(event, ToolResultEvent)]
    assert results == ['{"result": "6"}', '{"result": "20"}']
    assert script.calls[1]["prompt"].endswith(
        '</tool_call><|im_end|><|im_start|><|tool_call|>{"result": "6"}<|im_end|>'
        '<|im_start|><|tool_call|>{"result": "20"}<|im_end|><|im_start|><|assistant|>'
    )
    assert "The answers are" not in script.calls[1]["prompt"]
    assert engine.last_generation.text == "6 and 20."


def test_a_call_left_open_at_the_end_of_the_turn_still_runs() -> None:
    engine, script = engine_with('<tool_call>\n{"name": "calculator", "arguments": {"expression": "17.5%*2480"}}', "It is 434.")
    events = list(engine.run([{"role": "user", "content": "17.5% of 2480?"}], None, ToolConfig().toolbox()))
    assert [event.content for event in events if isinstance(event, ToolResultEvent)] == ['{"result": "434"}']
    assert '"17.5%*2480"}}\n</tool_call><|im_end|>' in script.calls[1]["prompt"]
    assert engine.last_generation.text == "It is 434."


def test_an_undeclared_tool_gets_an_error_turn_and_the_model_recovers() -> None:
    engine, script = engine_with(
        '<tool_call>\n{"name": "weather", "arguments": {"city": "Paris"}}\n</tool_call>',
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
    )
    box = ToolConfig(calculator=False, clock=False).toolbox(client=[WEATHER])
    events = list(engine.run([{"role": "user", "content": "Paris weather?"}], None, box))
    error = next(event for event in events if isinstance(event, ToolResultEvent))
    assert json.loads(error.content) == {"error": 'unknown tool "weather"; the available tools are: get_weather'}
    assert engine.last_generation.finish_reason == "tool_calls"
    assert [(call.name, dict(call.arguments)) for call in engine.last_generation.tool_calls] == [("get_weather", {"city": "Paris"})]


def test_the_last_round_cannot_call_again() -> None:
    call = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "1+1"}}\n</tool_call>'
    engine, script = engine_with(call, "So it is 2." + call)
    box = ToolConfig(max_rounds=1).toolbox()
    events = list(engine.run([{"role": "user", "content": "1+1"}], None, box))
    assert len([event for event in events if isinstance(event, ToolResultEvent)]) == 1
    assert engine.last_generation.text == "So it is 2."


def test_answers_stop_at_reserved_turn_tokens() -> None:
    tokenizer = TernaryTokenizer()
    engine, script = engine_with("x", tokenizer=tokenizer)
    list(engine.stream([{"role": "user", "content": "hi"}]))
    special = tokenizer.special_tokens
    assert set(script.calls[0]["stop_token_ids"]) == {
        special[token] for token in ("<|im_end|>", "<|im_start|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool_call|>")
    }
    assert script.calls[0]["tool_calls"] is False


class Decoder:
    def __init__(self, tokens: list[int], vocab: int) -> None:
        self.script = list(tokens)
        self.max_len = 4096
        self.device = torch.device("cpu")
        self.burst_size = 16
        self.logits = torch.zeros(1, vocab)
        self.seen = torch.zeros(1, vocab, dtype=torch.bool)
        self.temperature = torch.ones(1)
        self.penalty = torch.ones(1)
        self.inverse_penalty = torch.ones(1)
        self.top_k = torch.ones(1, dtype=torch.int64)
        self.token = torch.zeros(1, dtype=torch.int64)
        self.steps: list[tuple[str, float]] = []

    def prefill(self, ids):
        return self.logits

    def configure_sampling(self, temperature, top_k, repetition_penalty, penalized_ids=()) -> None:
        self.penalty.fill_(repetition_penalty)
        self.inverse_penalty.fill_(1.0 / repetition_penalty)

    def _next(self, kind: str) -> int:
        self.steps.append((kind, float(self.penalty[0])))
        token = self.script.pop(0)
        self.token.fill_(token)
        return token

    def sample(self) -> int:
        return self._next("sample")

    def advance(self) -> int:
        return self._next("single")

    def advance_many(self, count: int) -> list[int]:
        return [self._next("burst") for _ in range(count)]


def test_ngram_blocking_spares_tool_calls_and_code() -> None:
    tokenizer = TernaryTokenizer()
    call = '<tool_call>\n{"name": "a", "arguments": {}}\n</tool_call>'
    text = call + "\n" + call
    decoder = Decoder(tokenizer.encode(text), len(tokenizer))
    out = "".join(stream_text(tokenizer, decoder, "p", max_new_tokens=len(tokenizer.encode(text)), temperature=1.0, top_k=1,
                              no_repeat_ngram_size=3, tool_calls=True))
    assert out == text
    code = "```\nx = 1\nx = 1\n```"
    decoder = Decoder(tokenizer.encode(code), len(tokenizer))
    out = "".join(stream_text(tokenizer, decoder, "p", max_new_tokens=len(tokenizer.encode(code)), temperature=1.0, top_k=1,
                              no_repeat_ngram_size=3))
    assert out == code


def test_the_penalty_is_off_inside_a_call_and_steps_are_single_near_it() -> None:
    tokenizer = TernaryTokenizer()
    text = 'Let me check.\n<tool_call>\n{"name": "a"}\n</tool_call>'
    ids = tokenizer.encode(text)
    decoder = Decoder(ids + tokenizer.encode(" tail"), len(tokenizer))
    out = "".join(stream_text(tokenizer, decoder, "p", max_new_tokens=len(ids), temperature=1.0, top_k=1,
                              repetition_penalty=1.25, tool_calls=True))
    assert out == text
    inside = [penalty for (kind, penalty), token in zip(decoder.steps, ids) if kind != "sample"]
    assert 1.0 in inside and 1.25 in inside
    assert all(kind != "burst" for kind, _ in decoder.steps)
    plain = Decoder(ids + ids, len(tokenizer))
    list(stream_text(tokenizer, plain, "p", max_new_tokens=len(ids), temperature=1.0, top_k=1, repetition_penalty=1.25))
    assert any(kind == "burst" for kind, _ in plain.steps)


def test_a_forced_call_opening_counts_as_inside_a_call() -> None:
    guard = SpanGuard('<tool_call>\n{"name": "a", "arguments": ', tool_calls=True)
    assert guard.inside and guard.wants_single_steps(0)
    guard.feed('{}}\n</tool_call>')
    assert not guard.inside


def test_openai_roles_and_late_system_messages_map_onto_the_chat_format() -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
                {"role": "system", "content": "Answer in English."},
                {"role": "assistant", "content": "Hello."},
                {"role": "function", "name": "x", "content": "{}"},
            ],
            "max_completion_tokens": 9,
            "parallel_tool_calls": True,
        }
    )
    assert request.rendered_messages() == [
        {"role": "system", "content": "Be brief.\n\nAnswer in English."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
        {"role": "tool", "content": "{}"},
    ]
    assert request.settings(GenerationSettings()).max_tokens == 9


def test_the_system_turn_matches_the_training_layout_with_instructions_and_tools() -> None:
    line = tool_line(CALCULATOR_DEFINITION)
    prompt = format_chat_messages(
        [{"role": "system", "content": "Answer as the configured specialist."}, {"role": "user", "content": "2+2?"}],
        tools=[line, json.dumps(WEATHER)],
    )
    assert prompt == (
        "<|im_start|><|system|>Answer as the configured specialist.\n\nXML tools:\n"
        + line + "\n" + json.dumps(WEATHER)
        + "<|im_end|><|im_start|><|user|>2+2?<|im_end|><|im_start|><|assistant|>"
    )


def test_the_terminal_chat_shows_calls_and_results(capsys) -> None:
    from ivonar_inference import cli

    engine, _ = engine_with('<tool_call>\n{"name": "calculator", "arguments": {"expression": "17.5%*2480"}}\n</tool_call>', "It is 434.")
    answer = cli._answer_in_terminal(engine, [{"role": "user", "content": "17.5% of 2480?"}], ToolConfig().toolbox())
    printed = capsys.readouterr().out
    assert answer == "It is 434."
    assert '[tool] calculator {"expression": "17.5%*2480"}' in printed and '[tool] -> {"result": "434"}' in printed
    assert "<tool_call>" not in printed
    assert [turn["role"] for turn in engine.last_generation.turns] == ["assistant", "tool", "assistant"]


def test_mini_starts_from_its_own_sampling_unless_settings_are_given() -> None:
    from ivonar_inference.engine import MINI_DEFAULTS, model_defaults

    assert model_defaults("mini") == MINI_DEFAULTS
    assert model_defaults("MINI", GenerationSettings()) == MINI_DEFAULTS
    assert model_defaults("nano", GenerationSettings()) == GenerationSettings()
    chosen = GenerationSettings(temperature=0.9)
    assert model_defaults("mini", chosen) == replace(MINI_DEFAULTS, temperature=0.9)
    assert model_defaults("nano", chosen) == chosen
    assert MINI_DEFAULTS.repetition_penalty == 1.1 and MINI_DEFAULTS.max_tokens == 1024


def test_each_chosen_setting_replaces_only_its_own_default() -> None:
    from ivonar_inference.engine import MINI_DEFAULTS, model_defaults

    generic = GenerationSettings()
    assert model_defaults("mini", generic, {"temperature"}) == replace(MINI_DEFAULTS, temperature=0.5)
    assert model_defaults("mini", replace(generic, max_tokens=2048), {"max_tokens"}) == replace(MINI_DEFAULTS, max_tokens=2048)
    assert model_defaults("mini", replace(generic, temperature=0.6), {"temperature"}) == replace(
        MINI_DEFAULTS, temperature=0.6
    )
    assert model_defaults("mini", replace(generic, temperature=0.6), ()) == MINI_DEFAULTS
    assert model_defaults("nano", replace(MINI_DEFAULTS, top_k=5), {"top_k"}) == replace(generic, top_k=5)
    assert model_defaults("mini", replace(generic, stop=("END",)), ()) == replace(MINI_DEFAULTS, stop=("END",))
