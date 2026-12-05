from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from .engine import Engine, GenerationSettings, ToolCallsEvent, ToolResultEvent
from .tools import (
    BUILTIN_TOOLS,
    TOOLS_HEADER,
    ToolCall,
    ToolConfig,
    Toolbox,
    definition_name,
    normalized_definition,
    parse_tool_calls,
    tool_line,
)


@dataclass
class ToolCase:
    id: str
    messages: list[dict[str, str]]
    system: str | None = None
    tools: list[dict[str, object]] = field(default_factory=list)
    expected: list[dict[str, object]] | None = None
    builtin: tuple[str, ...] = ()
    answer: str | None = None


def load_cases(path: str | Path, limit: int | None = None) -> list[ToolCase]:
    cases: list[ToolCase] = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            cases.append(case_from_row(json.loads(line), f"line{number}"))
            if limit is not None and len(cases) >= limit:
                break
    return cases


def case_from_row(row: Mapping[str, object], default_id: str = "case") -> ToolCase:
    messages = [
        {"role": str(message.get("role", "user")), "content": str(message.get("content") or "")}
        for message in row.get("messages") or []
        if isinstance(message, Mapping)
    ]
    if not messages:
        raise ValueError(f"case {row.get('id', default_id)} has no messages")
    expected = row.get("expected_tool_calls", row.get("expected"))
    return ToolCase(
        id=str(row.get("id", default_id)),
        messages=messages,
        system=str(row["system"]) if row.get("system") else None,
        tools=[dict(tool) for tool in row.get("tools") or []],
        expected=[dict(call) for call in expected] if isinstance(expected, list) else None,
        builtin=tuple(str(name) for name in row.get("builtin_tools") or ()),
        answer=None if row.get("answer") is None else str(row["answer"]),
    )


def split_system(system: str | None) -> tuple[str, list[str]]:
    if not system:
        return "", []
    head, marker, tail = system.partition(TOOLS_HEADER)
    if not marker:
        return system.strip(), []
    lines = [line for line in tail.split("\n") if line.strip()]
    return head.strip(), lines


def _definition_of_line(line: str) -> dict[str, object] | None:
    try:
        value = json.loads(line)
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    function = value.get("function", value)
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return None
    try:
        return normalized_definition({"type": "function", "function": function})
    except ValueError:
        return None


def case_toolbox(case: ToolCase, config: ToolConfig, max_rounds: int) -> tuple[list[dict[str, str]], Toolbox]:
    system, lines = split_system(case.system)
    messages = [dict(message) for message in case.messages]
    extra = ""
    if messages and messages[0]["role"] == "system":
        extra = messages.pop(0)["content"].strip()
    builtin = [name for name in case.builtin if name in BUILTIN_TOOLS]
    box = replace(
        config.toolbox(builtin=builtin, client=[normalized_definition(tool) for tool in case.tools]),
        max_rounds=max_rounds,
    )
    if not lines:
        text = "\n\n".join(part for part in (system, extra) if part)
        if text:
            messages.insert(0, {"role": "system", "content": text})
        return messages, box
    definitions = [definition for definition in (_definition_of_line(line) for line in lines) if definition is not None]
    names = {definition_name(definition) for definition in definitions}
    added = [d for d in box.definitions if definition_name(d) not in names]
    raw = case.system.rstrip() if case.system else ""
    raw += "".join("\n" + tool_line(definition) for definition in added)
    if extra:
        raw = extra + "\n\n" + raw
    messages.insert(0, {"role": "system", "content": raw})
    listed = _ListedToolbox(
        definitions=tuple(definitions) + tuple(added),
        handlers={name: handler for name, handler in box.handlers.items() if name not in names or name in builtin},
        client_names=frozenset((names - set(builtin)) | set(box.client_names)),
        max_rounds=max_rounds,
        listed=(),
    )
    return messages, listed


@dataclass(frozen=True)
class _ListedToolbox(Toolbox):
    listed: tuple[str, ...] = ()

    @property
    def lines(self) -> tuple[str, ...]:
        return self.listed


def _normalized(value: object) -> object:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return int(value) if math.isfinite(value) and float(value).is_integer() else float(value)
    if isinstance(value, Mapping):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(item) for item in value]
    return str(value)


def canonical_call(name: str, arguments: Mapping[str, object] | None) -> str:
    return json.dumps({"name": name, "arguments": _normalized(dict(arguments or {}))}, sort_keys=True, ensure_ascii=False)


def calls_match(calls: Sequence[ToolCall], expected: Sequence[Mapping[str, object]]) -> bool:
    if len(calls) != len(expected):
        return False
    predicted = sorted(canonical_call(call.name, call.arguments) for call in calls)
    wanted = sorted(canonical_call(str(item.get("name")), item.get("arguments") or {}) for item in expected)
    return predicted == wanted


_STRICT_BLOCK = re.compile(r"<tool_call>\n(.*?)\n</tool_call>", re.DOTALL)


def strict_format(text: str) -> bool:
    opened = len(re.findall(r"<tool_call\b", text, flags=re.IGNORECASE))
    blocks = _STRICT_BLOCK.findall(text)
    if not blocks or len(blocks) != opened:
        return False
    for body in blocks:
        try:
            value = json.loads(body)
        except ValueError:
            return False
        if not isinstance(value, dict) or set(value) - {"name", "arguments"} or not isinstance(value.get("name"), str):
            return False
        if not isinstance(value.get("arguments", {}), dict):
            return False
    return True


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def answer_matches(text: str, answer: str) -> bool:
    wanted = answer.strip().replace(",", "")
    try:
        target = float(wanted)
    except ValueError:
        return wanted.lower() in text.lower()
    numbers = _NUMBER.findall(text.replace("**", ""))
    if not numbers:
        return False
    try:
        value = float(numbers[-1].replace(",", ""))
    except ValueError:
        return False
    return math.isclose(value, target, rel_tol=1e-6, abs_tol=1e-9)


@dataclass
class CaseRecord:
    id: str
    first_text: str = ""
    final_text: str = ""
    format_valid: bool = False
    json_strict: bool = False
    name_match: bool = False
    schema_valid: bool = False
    first_exact_match: bool = False
    exact_match: bool = False
    no_call_correct: bool | None = None
    answer_correct: bool | None = None
    rounds: int = 0
    tool_errors: int = 0
    recovered: bool | None = None
    finish_reason: str = ""
    completion_tokens: int = 0
    seconds: float = 0.0
    calls: list[dict[str, object]] = field(default_factory=list)
    called: bool = False
    expects_calls: bool = False
    error: str | None = None

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


def run_case(engine: Engine, case: ToolCase, settings: GenerationSettings, config: ToolConfig, max_rounds: int = 2) -> CaseRecord:
    record = CaseRecord(id=case.id, expects_calls=bool(case.expected))
    try:
        messages, box = case_toolbox(case, config, max_rounds)
        rounds: list[ToolCallsEvent] = []
        errors = 0
        started = time.perf_counter()
        for event in engine.run(messages, settings, box):
            if isinstance(event, ToolCallsEvent):
                rounds.append(event)
            elif isinstance(event, ToolResultEvent) and '"error"' in event.content[:20]:
                errors += 1
        record.seconds = time.perf_counter() - started
    except Exception as exc:
        record.error = f"{type(exc).__name__}: {exc}"
        return record
    result = engine.last_generation
    record.rounds = result.rounds
    record.finish_reason = result.finish_reason
    record.completion_tokens = result.completion_tokens
    record.final_text = result.final_answer if result.final_answer is not None else result.text
    record.tool_errors = errors
    record.called = bool(rounds)
    first_text = rounds[0].text if rounds else result.text
    record.first_text = first_text
    raw_first = parse_tool_calls(first_text)
    first_calls = [box.prepare(call) for call in raw_first]
    final_calls = list(rounds[-1].calls) if rounds else []
    record.calls = [{"name": call.name, "arguments": dict(call.arguments), "error": call.error} for call in final_calls]
    record.format_valid = bool(raw_first) and all(call.error is None for call in raw_first)
    record.json_strict = strict_format(first_text)
    record.schema_valid = bool(first_calls) and all(call.error is None for call in first_calls)
    if errors:
        record.recovered = bool(final_calls) and all(call.error is None for call in final_calls)
    if case.expected is not None:
        if not case.expected:
            record.no_call_correct = not rounds
        else:
            wanted_names = sorted(str(item.get("name")) for item in case.expected)
            usable = [call for call in final_calls if call.error is None]
            record.name_match = sorted(call.name for call in usable) == wanted_names
            record.first_exact_match = record.schema_valid and calls_match(first_calls, case.expected)
            record.exact_match = calls_match(usable, case.expected) and len(usable) == len(final_calls)
    if case.answer is not None:
        record.answer_correct = answer_matches(record.final_text, case.answer)
    return record


def summarize(records: Sequence[CaseRecord]) -> dict[str, object]:
    def rate(values: Iterable[bool | None]) -> dict[str, object]:
        kept = [bool(value) for value in values if value is not None]
        return {"rate": round(sum(kept) / len(kept), 4) if kept else None, "n": len(kept)}

    ran = [record for record in records if record.error is None]
    calling = [record for record in ran if "<tool_call" in record.first_text.lower()]
    expecting = [record for record in ran if record.expects_calls]
    return {
        "cases": len(records),
        "failed": sum(record.error is not None for record in records),
        "format_valid": rate(record.format_valid for record in calling),
        "json_strict": rate(record.json_strict for record in calling),
        "schema_valid": rate(record.schema_valid for record in calling),
        "call_rate": rate(record.called for record in ran),
        "name_match": rate(record.name_match for record in expecting),
        "first_exact_match": rate(record.first_exact_match for record in expecting),
        "exact_match": rate(record.exact_match for record in expecting),
        "no_call_correct": rate(record.no_call_correct for record in records),
        "answer_correct": rate(record.answer_correct for record in records),
        "recovered_after_error": rate(record.recovered for record in records),
        "mean_rounds": round(sum(record.rounds for record in records) / len(records), 3) if records else 0.0,
        "mean_completion_tokens": round(sum(record.completion_tokens for record in records) / len(records), 1) if records else 0.0,
    }


def evaluate(
    engine: Engine,
    cases: Sequence[ToolCase],
    settings: GenerationSettings,
    config: ToolConfig | None = None,
    max_rounds: int = 2,
    progress=None,
) -> tuple[list[CaseRecord], dict[str, object]]:
    config = config or ToolConfig(calculator=True)
    records = []
    for index, case in enumerate(cases):
        record = run_case(engine, case, settings, config, max_rounds)
        records.append(record)
        if progress is not None:
            progress(index + 1, len(cases), record)
    return records, summarize(records)


def tool_lines(tools: Sequence[Mapping[str, object]]) -> list[str]:
    return [tool_line(normalized_definition(tool)) for tool in tools]
