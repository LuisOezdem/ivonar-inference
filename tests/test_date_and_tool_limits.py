from __future__ import annotations

import argparse
import json
import socket
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import torch

from ivonar_inference import cli, tools
from ivonar_inference.clock import BASE_SYSTEM, DATE_LINE, DEFAULT_SYSTEM, date_fields, date_line, fill_date, without_date
from ivonar_inference.engine import (
    EMPTY_ANSWER,
    REPEATED_CALL_ERROR,
    REPEATED_CALL_NOTE,
    Engine,
    GenerationSettings,
    ModelInfo,
    ToolCallsEvent,
    ToolResultEvent,
)
from ivonar_inference.generation import CallBan, SpanGuard, stream_text
from ivonar_inference.registry import ModelRegistry, default_system
from ivonar_inference.tokenizer import TernaryTokenizer
from ivonar_inference.tools import (
    DATETIME_DEFINITION,
    DATETIME_TOOL,
    ToolConfig,
    calculator,
    current_datetime,
    is_failed_result,
    tool_line,
)

from conftest import FakeTokenizer

NOW = datetime(2026, 12, 2, 14, 5, 59, tzinfo=timezone.utc)


class Script:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs) -> Iterator[str]:
        self.calls.append(kwargs)
        text = self.answers.pop(0) if self.answers else "Done."
        for index in range(0, len(text), 4):
            yield text[index : index + 4]


def engine_with(*answers: str) -> tuple[Engine, Script]:
    script = Script(*answers)
    info = ModelInfo(model_id="ivonar-mini", path=Path("model.pt"), context_tokens=4096, device="cpu")
    engine = Engine(object(), FakeTokenizer(), info, GenerationSettings(max_tokens=128), stream_fn=script)
    engine.clock = lambda: NOW
    return engine, script


def test_the_default_system_message_ends_with_the_date_line() -> None:
    assert DEFAULT_SYSTEM == (
        "Your name is Ivonar. Give a helpful answer to what the user writes.\n"
        "Current date: {date} ({weekday}), time {time} UTC"
    )
    assert date_line(NOW) == "Current date: 2026-12-02 (Wednesday), time 14:05 UTC"
    assert fill_date(DEFAULT_SYSTEM, NOW) == BASE_SYSTEM + "\nCurrent date: 2026-12-02 (Wednesday), time 14:05 UTC"
    assert without_date(DEFAULT_SYSTEM) == BASE_SYSTEM
    assert default_system() == DEFAULT_SYSTEM and default_system(date=False) == BASE_SYSTEM


def test_only_the_template_is_filled_and_times_are_utc() -> None:
    written = "Answer in {language}. Current date: {date}"
    assert fill_date(written, NOW) == written
    own_clock = DEFAULT_SYSTEM + "\nCurrent date: 2026-12-03 (Thursday), time 09:30 UTC"
    assert fill_date(own_clock, NOW) == BASE_SYSTEM + "\nCurrent date: 2026-12-03 (Thursday), time 09:30 UTC"
    berlin = NOW.astimezone(timezone(timedelta(hours=1)))
    assert date_fields(berlin) == {"date": "2026-12-02", "weekday": "Wednesday", "time_utc": "14:05"}
    assert date_fields(datetime(2026, 12, 6, 23, 59)) == {"date": "2026-12-06", "weekday": "Sunday", "time_utc": "23:59"}


def test_the_engine_fills_the_date_of_the_request_into_the_prompt() -> None:
    engine, script = engine_with("Hello.")
    list(engine.stream([{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": "What day is it?"}]))
    prompt = str(script.calls[0]["prompt"])
    assert "Current date: 2026-12-02 (Wednesday), time 14:05 UTC<|im_end|>" in prompt
    assert DATE_LINE not in prompt
    later = NOW + timedelta(days=1, minutes=3)
    engine.clock = lambda: later
    list(engine.stream([{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": "And now?"}]))
    assert "Current date: 2026-12-03 (Thursday), time 14:08 UTC" in str(script.calls[1]["prompt"])


def test_the_registry_and_the_command_line_turn_the_date_off() -> None:
    assert ModelRegistry().system == DEFAULT_SYSTEM
    assert ModelRegistry(date=False).system == BASE_SYSTEM
    assert ModelRegistry(system=DEFAULT_SYSTEM, date=False).system == BASE_SYSTEM
    assert ModelRegistry(system="Be brief.").system == "Be brief."
    parser = argparse.ArgumentParser()
    cli._add_model_arguments(parser)
    cli._add_tool_arguments(parser)
    args = parser.parse_args([])
    assert args.system is None and not args.no_date and not args.no_datetime and args.max_tool_rounds == 5
    args = parser.parse_args(["--no-date", "--no-datetime", "--max-tool-rounds", "2"])
    assert args.no_date and args.no_datetime and args.max_tool_rounds == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["--max-tool-rounds", "-1"])


def test_the_datetime_tool_is_on_by_default_and_answers_in_utc() -> None:
    config = ToolConfig(now=lambda: NOW)
    assert config.enabled() == ("calculator", DATETIME_TOOL)
    box = config.toolbox()
    assert tool_line(DATETIME_DEFINITION) in box.lines
    assert tool_line(DATETIME_DEFINITION) == (
        '{"type": "function", "function": {"name": "get_current_datetime", "description": "Returns the current date, '
        'the weekday and the current time in UTC.", "parameters": {"type": "object", "properties": {}, "required": []}}}'
    )
    result = box.execute(tools.ToolCall(name=DATETIME_TOOL, arguments={}))
    assert json.loads(result) == {
        "date": "2026-12-02",
        "weekday": "Wednesday",
        "time_utc": "14:05",
    }
    assert list(json.loads(result)) == ["date", "weekday", "time_utc"]
    assert box.execute(tools.ToolCall(name=DATETIME_TOOL, arguments={"timezone": "CET"})) == result
    assert json.loads(current_datetime(lambda: NOW)) == json.loads(result)
    assert ToolConfig(clock=False).enabled() == ("calculator",)


def test_the_model_can_call_the_datetime_tool_in_the_loop() -> None:
    call = f'<tool_call>\n{{"name": "{DATETIME_TOOL}", "arguments": {{}}}}\n</tool_call>'
    engine, script = engine_with(call, "It is Wednesday.")
    box = ToolConfig(calculator=False, now=lambda: NOW).toolbox()
    events = list(engine.run([{"role": "user", "content": "Which weekday is it?"}], None, box))
    result = next(item for item in events if isinstance(item, ToolResultEvent))
    assert json.loads(result.content)["weekday"] == "Wednesday"
    assert engine.last_generation.text == "It is Wednesday."


CALL = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "1+1"}}\n</tool_call>'


def test_the_last_round_is_told_to_forbid_calls_and_never_ends_blank() -> None:
    engine, script = engine_with(CALL, CALL)
    box = ToolConfig(max_rounds=1).toolbox()
    events = list(engine.run([{"role": "user", "content": "1+1"}], None, box))
    assert [call["forbid_tool_calls"] for call in script.calls] == [False, True]
    assert [call["tool_calls"] for call in script.calls] == [True, False]
    assert engine.last_generation.text == EMPTY_ANSWER
    assert "".join(item for item in events if isinstance(item, str)).endswith(EMPTY_ANSWER)
    assert engine.last_generation.turns[-1] == {"role": "assistant", "content": EMPTY_ANSWER}


def test_max_rounds_zero_answers_at_once() -> None:
    engine, script = engine_with("Two.")
    box = ToolConfig(max_rounds=0).toolbox()
    list(engine.run([{"role": "user", "content": "1+1"}], None, box))
    assert len(script.calls) == 1 and script.calls[0]["forbid_tool_calls"] is True
    assert engine.last_generation.text == "Two."


class Decoder:
    def __init__(self, tokens: list[int], vocab: int, preferred: list[int]) -> None:
        self.script = list(tokens)
        self.max_len = 4096
        self.device = torch.device("cpu")
        self.burst_size = 16
        self.logits = torch.zeros(1, vocab)
        for rank, token in enumerate(preferred):
            self.logits[0, token] = 10.0 - rank
        self.seen = torch.zeros(1, vocab, dtype=torch.bool)
        self.temperature = torch.ones(1)
        self.penalty = torch.ones(1)
        self.inverse_penalty = torch.ones(1)
        self.top_k = torch.ones(1, dtype=torch.int64)
        self.token = torch.zeros(1, dtype=torch.int64)
        self.kinds: list[str] = []

    def prefill(self, ids):
        return self.logits

    def configure_sampling(self, temperature, top_k, repetition_penalty, penalized_ids=()) -> None:
        pass

    def _next(self, kind: str) -> int:
        self.kinds.append(kind)
        token = self.script.pop(0)
        self.token.fill_(token)
        return token

    def sample(self) -> int:
        return self._next("sample")

    def advance(self) -> int:
        return self._next("single")

    def advance_many(self, count: int) -> list[int]:
        return [self._next("burst") for _ in range(count)]


def test_a_forbidden_round_cannot_open_a_call_or_end_blank() -> None:
    tokenizer = TernaryTokenizer()
    end = tokenizer.endoftext_id
    answer = tokenizer.encode("A")
    opening = tokenizer.encode("<tool_call>")
    script = [end, *opening[1:], *tokenizer.encode(" ok"), *[end] * 32]
    decoder = Decoder(script, len(tokenizer), [end, opening[0], answer[0]])
    out = "".join(stream_text(tokenizer, decoder, "p", max_new_tokens=32, temperature=1.0, top_k=1, forbid_tool_calls=True))
    assert out.startswith("A") and "<tool" not in out
    assert decoder.kinds[0] == "sample"
    plain = Decoder([*opening, *[end] * 32], len(tokenizer), [])
    assert "".join(stream_text(tokenizer, plain, "p", max_new_tokens=32, temperature=1.0, top_k=1)) == "<tool_call>"


def test_the_call_ban_spares_markup_and_waits_on_partial_tags() -> None:
    tokenizer = TernaryTokenizer()
    guard = SpanGuard()
    ban = CallBan(guard, {tokenizer.endoftext_id}, tokenizer.decode)
    first = tokenizer.encode("<")[0]
    assert ban.blank and ban.wants_single_steps() and ban.rejects(first) and ban.rejects(tokenizer.endoftext_id)
    guard.feed("Use <b>bold</b> here ")
    assert not ban.rejects(first) and not ban.rejects(tokenizer.endoftext_id)
    guard.feed("<tool")
    assert ban.wants_single_steps() and ban.rejects(tokenizer.encode("_")[0])
    assert not ban.rejects(tokenizer.encode("s")[0])


def test_a_call_that_keeps_failing_stops_running_and_the_model_must_answer() -> None:
    bad = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2 +* 2"}}\n</tool_call>'
    engine, script = engine_with(bad, bad, bad, "I cannot compute that.")
    box = ToolConfig(max_rounds=5).toolbox()
    events = list(engine.run([{"role": "user", "content": "2 +* 2"}], None, box))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert len(results) == 3
    assert all(is_failed_result(content) for content in results)
    assert json.loads(results[2]) == {"error": REPEATED_CALL_ERROR.format(count=2)}
    assert [call["forbid_tool_calls"] for call in script.calls] == [False, False, False, True]
    assert engine.last_generation.text == "I cannot compute that."


def test_different_failing_calls_and_successes_do_not_count_as_repeats() -> None:
    calls = [
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "1 +* 1"}}\n</tool_call>',
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2 +* 2"}}\n</tool_call>',
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "3 +* 3"}}\n</tool_call>',
        CALL,
        CALL,
    ]
    engine, script = engine_with(*calls, "Done.")
    box = ToolConfig(max_rounds=6).toolbox()
    events = list(engine.run([{"role": "user", "content": "go"}], None, box))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert len(results) == 5 and not any("does not run again" in content for content in results)
    assert results[3] == '{"result": "2"}'
    assert results[4] == REPEATED_CALL_NOTE.format(name="calculator") + '{"result": "2"}'
    assert len([item for item in events if isinstance(item, ToolCallsEvent)]) == 5
    assert [call["forbid_tool_calls"] for call in script.calls] == [False] * 5 + [True]
    assert engine.last_generation.text == "Done."


def test_failed_results_are_recognised() -> None:
    assert is_failed_result('{"error": "x"}')
    assert not is_failed_result('{"result": "2"}') and not is_failed_result("plain text")
    assert not is_failed_result("{not json")


def _resolver(host, port, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def test_a_repeated_successful_call_returns_the_earlier_result_without_running() -> None:
    clock_call = f'<tool_call>\n{{"name": "{DATETIME_TOOL}", "arguments": {{}}}}\n</tool_call>'
    engine, script = engine_with(clock_call, clock_call, "Today is Wednesday.")
    ticks: list[datetime] = []

    def counting_clock() -> datetime:
        ticks.append(NOW)
        return NOW

    box = ToolConfig(now=counting_clock, max_rounds=5).toolbox()
    events = list(engine.run([{"role": "user", "content": "What day is it?"}], None, box))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert len(ticks) == 1 and len(results) == 2
    assert results[1] == REPEATED_CALL_NOTE.format(name=DATETIME_TOOL) + results[0]
    assert results[1].startswith(
        "You already called get_current_datetime with these arguments; here is the same result again. "
        "The tools are now closed: answer the user from the results above.\n"
    )
    assert not is_failed_result(results[1])
    assert engine.last_generation.rounds == 3 and engine.last_generation.text == "Today is Wednesday."
    assert [call["forbid_tool_calls"] for call in script.calls] == [False, False, True]


def test_repeats_are_matched_on_the_arguments_and_close_the_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    searched: list[str] = []
    monkeypatch.setattr(tools, "calculator", lambda expression: searched.append(expression) or f"hits for {expression}")
    first = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "Bundeskanzler"}}\n</tool_call>'
    other = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "Bundeskanzler 2026"}}\n</tool_call>'
    engine, script = engine_with(first, other, first, "Answer.")
    box = ToolConfig(max_rounds=5).toolbox()
    events = list(engine.run([{"role": "user", "content": "Wer ist Bundeskanzler?"}], None, box))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert searched == ["Bundeskanzler", "Bundeskanzler 2026"]
    assert results[2] == REPEATED_CALL_NOTE.format(name="calculator") + "hits for Bundeskanzler"
    assert len(results) == 3 and [call["forbid_tool_calls"] for call in script.calls] == [False, False, False, True]
    assert engine.last_generation.text == "Answer."


def test_repeats_ignore_padding_and_plain_text_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    searched: list[str] = []
    monkeypatch.setattr(tools, "calculator", lambda expression: searched.append(expression) or f"hits for {expression}")
    first = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "Merz"}}\n</tool_call>'
    padded = '<tool_call>\n{"name": "calculator", "arguments": {"expression": " Merz  "}}\n</tool_call>'
    plain = '<tool_call>\n{"name": "calculator", "arguments": "Merz"}\n</tool_call>'
    for repeat in (padded, plain):
        searched.clear()
        engine, script = engine_with(first, repeat, "Answer.")
        box = ToolConfig(max_rounds=3).toolbox()
        events = list(engine.run([{"role": "user", "content": "Merz?"}], None, box))
        results = [item.content for item in events if isinstance(item, ToolResultEvent)]
        assert searched == ["Merz"]
        assert results[1:] == [REPEATED_CALL_NOTE.format(name="calculator") + "hits for Merz"]
        assert [call["forbid_tool_calls"] for call in script.calls] == [False, False, True]


def test_a_repeat_returns_the_result_as_the_conversation_holds_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "calculator", lambda expression: "x" * 400)
    call = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "Merz"}}\n</tool_call>'
    engine, _ = engine_with(call, call, "Answer.")
    shrinks: list[int] = []

    def shrink_once(conversation, settings, lines) -> None:
        tool_turns = [message for message in conversation if message.get("role") == "tool"]
        if not shrinks:
            shrinks.append(1)
            tool_turns[0]["content"] = tool_turns[0]["content"][:20] + "\n..._truncated_..."

    monkeypatch.setattr(engine, "_shrink_tool_results", shrink_once)
    box = ToolConfig(max_rounds=3).toolbox()
    events = list(engine.run([{"role": "user", "content": "Merz?"}], None, box))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert results[1] == REPEATED_CALL_NOTE.format(name="calculator") + ("x" * 400)[:20] + "\n..._truncated_..."


def test_a_call_written_twice_in_one_round_runs_once_and_keeps_the_tools_open() -> None:
    first = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "17.5% of 2480"}}\n</tool_call>'
    second = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "434 + 12"}}\n</tool_call>'
    engine, script = engine_with(first + "\n" + first, second, "It is 446.")
    events = list(engine.run([{"role": "user", "content": "17.5% of 2480, plus 12"}], None, ToolConfig(max_rounds=5).toolbox()))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert results == ['{"result": "434"}', '{"result": "434"}', '{"result": "446"}']
    assert [call["forbid_tool_calls"] for call in script.calls] == [False, False, False]
    assert engine.last_generation.text == "It is 446."


def test_a_duplicate_in_one_round_does_not_run_the_tool_again() -> None:
    clock_call = f'<tool_call>\n{{"name": "{DATETIME_TOOL}", "arguments": {{}}}}\n</tool_call>'
    engine, script = engine_with(clock_call + clock_call, "Today is Wednesday.")
    ticks: list[datetime] = []

    def counting_clock() -> datetime:
        ticks.append(NOW)
        return NOW

    box = ToolConfig(now=counting_clock, max_rounds=5).toolbox()
    events = list(engine.run([{"role": "user", "content": "What day is it?"}], None, box))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert len(ticks) == 1 and len(results) == 2 and results[0] == results[1]
    assert not results[1].startswith("You already called")
    assert [call["forbid_tool_calls"] for call in script.calls] == [False, False]


def test_failing_copies_in_one_round_count_as_one_failure() -> None:
    bad = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2 +* 2"}}\n</tool_call>'
    engine, script = engine_with(bad * 3, bad, bad, "I cannot compute that.")
    box = ToolConfig(max_rounds=5).toolbox()
    events = list(engine.run([{"role": "user", "content": "2 +* 2"}], None, box))
    results = [item.content for item in events if isinstance(item, ToolResultEvent)]
    assert len(results) == 5
    assert results[0] == results[1] == results[2] and "does not run again" not in results[2]
    assert "does not run again" not in results[3]
    assert json.loads(results[4]) == {"error": REPEATED_CALL_ERROR.format(count=2)}
    assert [call["forbid_tool_calls"] for call in script.calls] == [False, False, False, True]
    assert engine.last_generation.text == "I cannot compute that."


def test_the_datetime_result_has_only_the_date_weekday_and_time() -> None:
    january = json.loads(current_datetime(lambda: datetime(2027, 1, 1, tzinfo=timezone.utc)))
    assert january == {"date": "2027-01-01", "weekday": "Friday", "time_utc": "00:00"}
    today = current_datetime(lambda: datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc))
    assert not any(word in today for word in ("day_of_year", "days_left", "days_in_year", "iso_week"))
    assert json.loads(calculator("days_between(2026-12-03, 2026-12-25)")) == {"result": "22"}


@pytest.mark.parametrize(
    "expression",
    [
        "days_between(2026-12-03, 2026-12-25)",
        "days_between('2026-12-03','2026-12-25')",
        'days_between("2026-12-03", "2026-12-25")',
        "2026-12-25 - 2026-12-03",
        "'2026-12-25' - '2026-12-03'",
    ],
)
def test_the_calculator_counts_days_between_iso_dates(expression: str) -> None:
    assert json.loads(tools.calculator(expression)) == {"result": "22"}


def test_date_differences_cross_years_and_reject_impossible_dates() -> None:
    assert json.loads(tools.calculator("days_between(2026-12-25, 2026-12-03)")) == {"result": "-22"}
    assert json.loads(tools.calculator("days_between(2028-02-28, 2028-03-01)")) == {"result": "2"}
    assert json.loads(tools.calculator("2027-01-01 - 2026-01-01")) == {"result": "365"}
    assert json.loads(tools.calculator("(2026-12-25 - 2026-12-03) / 7")) == {"result": "3.142857143"}
    assert "not a valid date" in json.loads(tools.calculator("2026-02-30 - 2026-01-01"))["error"]
    assert "days_between takes exactly two dates" in json.loads(tools.calculator("days_between(2026-12-03)"))["error"]
    assert "days_between takes exactly two dates" in json.loads(tools.calculator("days_between(1, 2, 3)"))["error"]
    assert "days_between(2026-12-03, 2026-12-25)" in json.dumps(tools.CALCULATOR_DEFINITION)


@pytest.mark.parametrize(
    "expression",
    [
        "days_between(2026-12-3, 2026-12-25)",
        "2026-12-25 - 2026-12-3",
        "2026-12-25 - 2026-12-03 =",
        "days = 2026-12-25 - 2026-12-03",
        "max(0, 2026-12-25 - 2026-12-03)",
    ],
)
def test_dates_without_leading_zeros_and_in_written_forms_still_count_days(expression: str) -> None:
    assert json.loads(tools.calculator(expression)) == {"result": "22"}


@pytest.mark.parametrize(
    "expression",
    ["2026-12-3", "2026-12-25 + 1", "2026-12-25 - 2026-12-03 / 7", "1 - 2026-12-25 - 2026-12-03", "2000-10-20"],
)
def test_a_date_outside_a_difference_is_an_error_not_a_day_number(expression: str) -> None:
    error = json.loads(tools.calculator(expression))["error"]
    assert tools.DATE_USAGE in error


def test_arithmetic_that_only_looks_like_a_date_stays_arithmetic() -> None:
    assert json.loads(tools.calculator("1000-20-30")) == {"result": "950"}
    assert json.loads(tools.calculator("1234-56-78")) == {"result": "1100"}
    assert "not a valid date" in json.loads(tools.calculator("days_between(2026-13-01, 2026-12-25)"))["error"]
