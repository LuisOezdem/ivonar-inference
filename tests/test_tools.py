from __future__ import annotations

import json

import pytest

from ivonar_inference import tools
from ivonar_inference.tokenizer import format_chat_messages
from ivonar_inference.tools import (
    CALCULATOR_DEFINITION,
    ToolCall,
    ToolConfig,
    VisibleText,
    calculator,
    format_number,
    parse_tool_calls,
    tool_call_text,
    tool_line,
)

CALCULATOR_LINE = (
    '{"type": "function", "function": {"name": "calculator", "description": "Evaluates an arithmetic expression '
    "and returns the numeric result. Supports + - * / // % ** and parentheses, the constants pi and e, and the "
    'functions sqrt, log, log10, exp, sin, cos, tan, abs, round, floor and ceil. Days between two dates: '
    'days_between(2026-12-03, 2026-12-25) or 2026-12-25 - 2026-12-03.", "parameters": {"type": "object", '
    '"properties": {"expression": {"type": "string", "description": "The expression to evaluate, for example '
    '\\"(12.5 * 4) / 3\\"."}}, "required": ["expression"]}}}'
)


def _result(expression: str) -> dict[str, str]:
    return json.loads(calculator(expression))


def test_the_calculator_definition_matches_the_training_line() -> None:
    assert tool_line(CALCULATOR_DEFINITION) == CALCULATOR_LINE
    prompt = format_chat_messages(
        [{"role": "user", "content": "What is 12 * 7?"}], tools=[tool_line(CALCULATOR_DEFINITION)]
    )
    assert prompt.startswith("<|im_start|><|system|>XML tools:\n" + CALCULATOR_LINE + "<|im_end|>")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("7 / 2", "3.5"),
        ("8 / 2", "4"),
        ("2^10", "1024"),
        ("3 × 4 ÷ 2", "6"),
        ("1,234,567 + 1", "1234568"),
        ("-(3 - 5) ** 2", "-4"),
        ("17 // 5 + 17 % 5", "5"),
        ("sqrt(16)", "4"),
        ("10 / 3", "3.333333333"),
        ("pi", "3.141592654"),
        ("log(100, 10)", "2"),
        ("log10(1000) + floor(2.7) + ceil(2.1) + abs(-1)", "9"),
        ("round(2.567, 2)", "2.57"),
        ("1e20", "1e+20"),
        ("2 ** 100", "1267650600228229401496703205376"),
        ("cos(0) + sin(0) + exp(0)", "2"),
    ],
)
def test_the_calculator_evaluates_arithmetic(expression: str, expected: str) -> None:
    assert _result(expression) == {"result": expected}


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "(1).__class__",
        "().__class__.__bases__[0].__subclasses__()",
        "open('x')",
        "eval('1')",
        "x + 1",
        "'a' * 3",
        "True + 1",
        "[1, 2]",
        "lambda: 1",
        "9 ** 9 ** 9",
        "10 ** 100000",
        "2 ** 5000",
        "(10 ** 900) * (10 ** 900)",
        "1e308 * 10",
        "1 / 0",
        "5 % 0",
        "sqrt(-1)",
        "(-8) ** 0.5",
        "sqrt(x=4)",
        "1 +",
        "",
        "1 + " * 200 + "1",
    ],
)
def test_the_calculator_refuses_unsafe_or_unbounded_input(expression: str) -> None:
    result = _result(expression)
    assert set(result) == {"error"}
    assert result["error"]


def test_numbers_are_formatted_like_the_training_results() -> None:
    assert format_number(7) == "7"
    assert format_number(4.0) == "4"
    assert format_number(1e15) == "1e+15"
    assert format_number(0.1 + 0.2) == "0.3"
    assert format_number(-2.5) == "-2.5"
    assert calculator("2 + 2") == '{"result": "4"}'
    assert calculator("1 / 0") == '{"error": "division by zero"}'


def test_tool_calls_parse_with_whitespace_and_several_blocks() -> None:
    text = (
        "I will compute both.\n<tool_call>\n"
        '{"name": "calculator", "arguments": {"expression": "1+1"}}\n</tool_call>\n'
        '<tool_call>  {"name":"web_search","arguments":"{\\"query\\": \\"Ivonar\\"}"}  </tool_call>'
        "<TOOL_CALL>\n```json\n{'name': 'visit_webpage', 'arguments': {'url': 'https://example.org'}}\n```\n</tool_call>"
    )
    calls = parse_tool_calls(text)
    assert [call.name for call in calls] == ["calculator", "web_search", "visit_webpage"]
    assert calls[0].arguments == {"expression": "1+1"}
    assert calls[1].arguments == {"query": "Ivonar"}
    assert calls[2].arguments == {"url": "https://example.org"}
    assert all(call.error is None for call in calls)
    assert len({call.id for call in calls}) == 3


def test_unreadable_tool_calls_carry_an_error() -> None:
    calls = parse_tool_calls(
        '<tool_call>{"name": "calculator", "arguments": {"expression": </tool_call>'
        '<tool_call>{"arguments": {}}</tool_call>'
        '<tool_call>{"name": "calculator", "arguments": [1, 2]}</tool_call>'
        "<tool_call>not json at all</tool_call>"
    )
    assert len(calls) == 4
    assert all(call.error for call in calls)
    assert parse_tool_calls("no call here") == []
    assert parse_tool_calls("<tool_call>{\"name\": \"calculator\"") == []
    assert tools.has_open_call('text <tool_call>{"name"')
    assert not tools.has_open_call("text <tool_call>{}</tool_call>")


def test_calls_render_in_the_training_layout() -> None:
    assert tool_call_text("calculator", '{"expression": "2+2"}') == (
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "2+2"}}\n</tool_call>'
    )
    call = ToolCall(name="calculator", arguments={"expression": "2+2"}, id="call_1")
    assert call.as_openai() == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'},
    }


def test_visible_text_holds_back_tool_calls_across_deltas() -> None:
    visible = VisibleText()
    raw = 'Let me check. <tool_call>\n{"name": "calculator"}\n</tool_call> done'
    shown = "".join(visible.feed(raw[index : index + 3]) for index in range(0, len(raw), 3))
    shown += visible.next_round()
    assert shown == "Let me check.  done"
    shown += visible.feed("It is 4.")
    shown += visible.next_round()
    assert visible.shown == "Let me check.  done\n\nIt is 4."
    tail = VisibleText()
    assert tail.feed("a <tool_") == "a "
    assert tail.next_round() == "<tool_"


def test_toolboxes_declare_and_route_tools() -> None:
    config = ToolConfig(clock=False)
    box = config.toolbox()
    assert box.lines == (CALCULATOR_LINE,)
    assert json.loads(box.execute(ToolCall("calculator", {"expression": "6*7"}))) == {"result": "42"}
    assert "unknown tool" in json.loads(box.execute(ToolCall("missing", {})))["error"]
    with pytest.raises(ValueError, match="unknown built-in tool"):
        config.toolbox(builtin=["web_search"])
    with pytest.raises(ValueError, match="turned off"):
        config.toolbox(builtin=["get_current_datetime"])
    full = ToolConfig().toolbox()
    assert full.is_final("final_answer")
    assert set(full.handlers) == {"calculator", "get_current_datetime"}
    client_tool = {"type": "function", "function": {"name": "calculator", "description": "Client math", "parameters": {"type": "object"}}}
    mixed = ToolConfig(clock=False).toolbox(client=[client_tool])
    assert [tools.definition_name(definition) for definition in mixed.definitions] == ["calculator"]
    assert mixed.is_client("calculator") and "calculator" not in mixed.handlers
    assert not ToolConfig(calculator=False, clock=False).toolbox().active


@pytest.mark.parametrize(
    "block",
    [
        '{"name": "days_between", "arguments": {"start": "2026-12-03", "end": "2026-12-25"}}',
        '{"name": "days_between", "arguments": {"date1": "2026-12-03", "date2": "2026-12-25"}}',
        '{"name": "days_between", "arguments": ["2026-12-03", "2026-12-25"]}',
        '{"name": "days_between", "arguments": {"dates": ["2026-12-03", "2026-12-25"]}}',
        '{"name": "days_between", "arguments": "2026-12-03, 2026-12-25"}',
        '{"name": "Days-Between", "arguments": {"a": "\'2026-12-03\'", "b": "2026-12-25"}}',
    ],
)
def test_an_undeclared_days_between_call_goes_to_the_calculator(block: str) -> None:
    box = ToolConfig(clock=False).toolbox()
    (call,) = parse_tool_calls(f"<tool_call>\n{block}\n</tool_call>")
    prepared = box.prepare(call)
    assert prepared.error is None
    assert prepared.name == "calculator"
    assert prepared.arguments == {"expression": "days_between(2026-12-03, 2026-12-25)"}
    assert prepared.id == call.id
    assert json.loads(box.execute(call)) == {"result": "22"}


def test_days_between_stays_unknown_without_the_calculator_or_two_dates() -> None:
    call = ToolCall("days_between", {"start": "2026-12-03", "end": "2026-12-25"})
    for box in (
        ToolConfig(calculator=False, clock=True).toolbox(),
        ToolConfig(clock=False).toolbox(client=[{"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}]),
    ):
        assert box.prepare(call).error.startswith('unknown tool "days_between"')
    box = ToolConfig(clock=False).toolbox()
    for arguments in ({"start": "2026-12-03"}, {"start": "today", "end": "2026-12-25"}, {"a": "2026-12-03", "b": "2026-12-04", "c": "2026-12-05"}):
        assert box.prepare(ToolCall("days_between", arguments)).error.startswith('unknown tool "days_between"')
    client = {"type": "function", "function": {"name": "days_between", "parameters": {"type": "object"}}}
    declared = ToolConfig(clock=False).toolbox(client=[client]).prepare(call)
    assert declared.name == "days_between" and declared.error is None


@pytest.mark.parametrize("calculator_on", [True, False])
def test_a_declared_days_between_keeps_list_arguments_an_error(calculator_on: bool) -> None:
    client = {
        "type": "function",
        "function": {
            "name": "days_between",
            "parameters": {
                "type": "object",
                "properties": {"dates": {"type": "array", "items": {"type": "string"}}},
                "required": ["dates"],
            },
        },
    }
    box = ToolConfig(calculator=calculator_on, clock=False).toolbox(client=[client])
    (call,) = parse_tool_calls('<tool_call>\n{"name": "days_between", "arguments": ["2026-12-03", "2026-12-25"]}\n</tool_call>')
    assert call.raw_arguments is None and call.argument_list == ("2026-12-03", "2026-12-25")
    prepared = box.prepare(call)
    assert prepared.name == "days_between" and prepared.arguments == {}
    assert prepared.error == '"arguments" must be a JSON object'


@pytest.mark.parametrize(
    "arguments",
    [
        {"end": "2026-12-25", "start": "2026-12-03"},
        {"to": "2026-12-25", "from": "2026-12-03"},
        {"end_date": "2026-12-25", "start_date": "2026-12-03"},
        {"endDate": "2026-12-25", "startDate": "2026-12-03"},
        {"date2": "2026-12-25", "date1": "2026-12-03"},
        {"until": "2026-12-25", "since": "2026-12-03"},
        {"to_date": "2026-12-25", "date": "2026-12-03"},
        {"date": "2026-12-25", "from_date": "2026-12-03"},
        {"start": "2026-12-03", "end": "2026-12-25"},
    ],
)
def test_named_dates_reach_days_between_in_start_end_order(arguments: dict[str, str]) -> None:
    box = ToolConfig(clock=False).toolbox()
    prepared = box.prepare(ToolCall("days_between", arguments))
    assert prepared.arguments == {"expression": "days_between(2026-12-03, 2026-12-25)"}
    assert json.loads(box.execute(ToolCall("days_between", arguments))) == {"result": "22"}


def test_unnamed_dates_keep_the_order_they_were_given_in() -> None:
    box = ToolConfig(clock=False).toolbox()
    for arguments in ({"b": "2026-12-25", "a": "2026-12-03"}, {"start": "2026-12-25", "begin": "2026-12-03"}):
        prepared = box.prepare(ToolCall("days_between", arguments))
        assert prepared.arguments == {"expression": "days_between(2026-12-25, 2026-12-03)"}
