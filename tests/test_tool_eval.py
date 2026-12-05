from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from ivonar_inference.engine import Engine, GenerationSettings, ModelInfo
from ivonar_inference.tool_eval import (
    answer_matches,
    case_from_row,
    evaluate,
    load_cases,
    split_system,
    strict_format,
)
from ivonar_inference.tools import ToolConfig

from conftest import FakeTokenizer

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "scripts" / "tool_eval_cases.jsonl"
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
WEATHER_LINE = json.dumps(WEATHER, ensure_ascii=False)


class Script:
    def __init__(self, answers: dict[str, list[str]]) -> None:
        self.answers = answers
        self.prompts: list[str] = []

    def __call__(self, **kwargs) -> Iterator[str]:
        prompt = str(kwargs["prompt"])
        self.prompts.append(prompt)
        key = next((key for key in self.answers if key in prompt and self.answers[key]), None)
        text = self.answers[key].pop(0) if key else "I do not know."
        for index in range(0, len(text), 4):
            yield text[index : index + 4]


def scripted(answers: dict[str, list[str]]) -> tuple[Engine, Script]:
    script = Script(answers)
    info = ModelInfo(model_id="ivonar-mini", path=Path("model.pt"), context_tokens=8192, device="cpu")
    return Engine(object(), FakeTokenizer(), info, GenerationSettings(max_tokens=256), stream_fn=script), script


def call(name: str, arguments: dict) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


CASES = [
    {"id": "exact", "tools": [WEATHER], "messages": [{"role": "user", "content": "Paris weather?"}],
     "expected_tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]},
    {"id": "loose", "tools": [WEATHER], "messages": [{"role": "user", "content": "Lyon weather?"}],
     "expected_tool_calls": [{"name": "get_weather", "arguments": {"city": "Lyon"}}]},
    {"id": "wrong", "tools": [WEATHER], "messages": [{"role": "user", "content": "Nice weather?"}],
     "expected_tool_calls": [{"name": "get_weather", "arguments": {"city": "Nice"}}]},
    {"id": "parallel", "tools": [WEATHER], "messages": [{"role": "user", "content": "Rome and Oslo?"}],
     "expected_tool_calls": [{"name": "get_weather", "arguments": {"city": "Oslo"}}, {"name": "get_weather", "arguments": {"city": "Rome"}}]},
    {"id": "recover", "tools": [WEATHER], "messages": [{"role": "user", "content": "Bern weather?"}],
     "expected_tool_calls": [{"name": "get_weather", "arguments": {"city": "Bern"}}]},
    {"id": "none", "tools": [WEATHER], "messages": [{"role": "user", "content": "A poem please."}], "expected_tool_calls": []},
    {"id": "calc", "builtin_tools": ["calculator"], "answer": "434", "messages": [{"role": "user", "content": "17.5% of 2480?"}]},
    {"id": "lines", "system": "Be precise.\n\nXML tools:\n" + WEATHER_LINE, "messages": [{"role": "user", "content": "Graz weather?"}],
     "expected_tool_calls": [{"name": "get_weather", "arguments": {"city": "Graz"}}]},
]

ANSWERS = {
    "Paris weather?": [call("get_weather", {"city": "Paris"})],
    "Lyon weather?": ["<tool_call>{'name': 'get_weather', 'arguments': {'city': 'Lyon',}}</tool_call>"],
    "Nice weather?": [call("get_weather", {"city": "Cannes"})],
    "Rome and Oslo?": [call("get_weather", {"city": "Rome"}) + "\n" + call("get_weather", {"city": "Oslo"})],
    "Bern weather?": [call("weather_now", {"city": "Bern"}), call("get_weather", {"city": "Bern"})],
    "A poem please.": ["Waves fold into light."],
    "17.5% of 2480?": [call("calculator", {"expression": "17.5%*2480"}), "So the answer is \\boxed{434}."],
    "Graz weather?": [call("get_weather", {"city": "Graz"})],
}


def test_the_evaluation_scores_format_names_arguments_loops_and_recovery() -> None:
    engine, script = scripted({key: list(value) for key, value in ANSWERS.items()})
    cases = [case_from_row(row) for row in CASES]
    records, summary = evaluate(engine, cases, GenerationSettings(max_tokens=128, top_k=1), ToolConfig(), max_rounds=2)
    by_id = {record.id: record for record in records}
    assert by_id["exact"].exact_match and by_id["exact"].first_exact_match and by_id["exact"].json_strict
    assert by_id["loose"].exact_match and by_id["loose"].format_valid and not by_id["loose"].json_strict
    assert not by_id["wrong"].exact_match and by_id["wrong"].name_match
    assert by_id["parallel"].exact_match and len(by_id["parallel"].calls) == 2
    assert by_id["recover"].exact_match and not by_id["recover"].first_exact_match
    assert by_id["recover"].recovered and by_id["recover"].tool_errors == 1
    assert by_id["none"].no_call_correct
    assert by_id["calc"].answer_correct and by_id["calc"].rounds == 2
    assert by_id["lines"].exact_match
    assert summary["exact_match"] == {"rate": round(5 / 6, 4), "n": 6}
    assert summary["first_exact_match"] == {"rate": round(4 / 6, 4), "n": 6}
    assert summary["no_call_correct"] == {"rate": 1.0, "n": 1}
    assert summary["answer_correct"] == {"rate": 1.0, "n": 1}
    assert summary["recovered_after_error"] == {"rate": 1.0, "n": 1}
    assert summary["failed"] == 0


def test_tool_lines_in_the_system_text_stay_byte_for_byte() -> None:
    engine, script = scripted({"Graz weather?": [call("get_weather", {"city": "Graz"})]})
    evaluate(engine, [case_from_row(CASES[-1])], GenerationSettings(max_tokens=64), ToolConfig(calculator=False))
    assert script.prompts[0] == (
        "<|im_start|><|system|>Be precise.\n\nXML tools:\n" + WEATHER_LINE
        + "<|im_end|><|im_start|><|user|>Graz weather?<|im_end|><|im_start|><|assistant|>"
    )
    calc_engine, calc_script = scripted({"17.5% of 2480?": [call("calculator", {"expression": "17.5%*2480"}), "434"]})
    evaluate(calc_engine, [case_from_row(CASES[6])], GenerationSettings(max_tokens=64), ToolConfig())
    from ivonar_inference.tools import CALCULATOR_DEFINITION, tool_line

    assert calc_script.prompts[0].startswith("<|im_start|><|system|>XML tools:\n" + tool_line(CALCULATOR_DEFINITION) + "<|im_end|>")


def test_helpers_split_score_and_match() -> None:
    assert split_system("Hi.\n\nXML tools:\n{\"a\": 1}\n{\"b\": 2}\n") == ("Hi.", ['{"a": 1}', '{"b": 2}'])
    assert split_system(None) == ("", [])
    assert strict_format(call("a", {"x": 1}))
    assert not strict_format("<tool_call>{'name': 'a'}</tool_call>")
    assert not strict_format(call("a", {}) + "<tool_call>")
    assert answer_matches("The total is \\boxed{1,234.0}.", "1234")
    assert not answer_matches("It is 12.", "13")
    assert answer_matches("The capital is Paris.", "paris")


def test_the_sample_cases_load() -> None:
    cases = load_cases(SAMPLE)
    assert len(cases) >= 10
    assert any(case.builtin for case in cases) and any(case.expected == [] for case in cases)
    assert any(case.system and "XML tools:" in case.system for case in cases)
    assert load_cases(SAMPLE, limit=3)[2].id == cases[2].id


def test_the_script_runs_against_a_scripted_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    spec = importlib.util.spec_from_file_location("tool_eval_script", ROOT / "scripts" / "tool_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine, _ = scripted({key: list(value) for key, value in ANSWERS.items()})
    loaded: dict[str, object] = {}

    def fake_load(cls, model_path, **options):
        loaded.update(path=model_path, **options)
        return engine

    monkeypatch.setattr(Engine, "load", classmethod(fake_load))
    data = tmp_path / "cases.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in CASES), encoding="utf-8")
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "packed.pt").write_bytes(b"")
    out = tmp_path / "out"
    assert module.main(["--model", str(tmp_path / "model"), "--data", str(data), "--device", "cpu", "--out", str(out), "--quiet"]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["cases"] == len(CASES) and summary["exact_match"]["n"] == 6
    assert summary["settings"]["top_k"] == 1
    assert len((out / "cases.jsonl").read_text(encoding="utf-8").splitlines()) == len(CASES)
    assert loaded["device"] == "cpu" and loaded["kernels"] is True and str(loaded["path"]).endswith("packed.pt")


def test_the_script_help_describes_the_case_format(capsys) -> None:
    spec = importlib.util.spec_from_file_location("tool_eval_help", ROOT / "scripts" / "tool_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit) as stopped:
        module.main(["--help"])
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    for field_name in ("``id``", "``messages``", "``system``", "``tools``", "``expected_tool_calls`` (or ``expected``)", "``builtin_tools``", "``answer``"):
        assert field_name in shown
    assert "``first_exact_match``" in shown and "``exact_match``" in shown
    assert "see ``ivonar_inference.tool_eval``" not in shown
    row = {
        "id": "weather",
        "system": "XML tools:\n" + json.dumps({"type": "function", "function": {"name": "get_weather", "parameters": {}}}),
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [],
        "expected": [],
        "builtin_tools": ["calculator"],
        "answer": "4",
    }
    case = case_from_row(row)
    assert (case.id, case.expected, case.builtin, case.answer) == ("weather", [], ("calculator",), "4")
    assert case.system is not None and "XML tools:" in case.system and case.tools == []
