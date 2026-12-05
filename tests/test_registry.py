from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ivonar_inference import cli
from ivonar_inference.engine import MINI_DEFAULTS, Engine, GenerationSettings, ModelInfo, model_defaults
from ivonar_inference.registry import BASE_SYSTEM, DEFAULT_SYSTEM, ModelRegistry
from ivonar_inference.server import create_app
from ivonar_inference.store import ChatStore
from ivonar_inference.tools import ToolConfig
from conftest import FakeTokenizer, fake_stream


def _engine(name: str, context: int = 64) -> Engine:
    info = ModelInfo(model_id=name, path=Path(f"{name}.pt"), context_tokens=context, device="cpu", stage="sft", step=1)
    return Engine(object(), FakeTokenizer(), info, GenerationSettings(max_tokens=32), stream_fn=fake_stream)


class FakeRegistry(ModelRegistry):
    def __init__(self, root: Path, engines: dict[str, Engine], current: str) -> None:
        for name in engines:
            folder = root / "models" / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "packed_inference_checkpoint.pt").write_bytes(b"x")
            (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
        super().__init__(
            engines[current],
            root / "models" / current / "packed_inference_checkpoint.pt",
            root=root,
            defaults=engines[current].defaults,
        )
        self.engines = engines
        self.loads = 0

    def switch(self, name: str) -> Engine:
        if name not in self.engines:
            raise FileNotFoundError(f"model not found: {name}")
        self.loads += 1
        self._engine = self.engines[name]
        self._path = self.root / "models" / name / "packed_inference_checkpoint.pt"
        return self._engine


@pytest.fixture
def registry(tmp_path: Path) -> FakeRegistry:
    fake_stream.calls.clear()
    return FakeRegistry(tmp_path, {"nano": _engine("nano"), "mini": _engine("mini", context=56)}, current="nano")


@pytest.fixture
def client(registry: FakeRegistry, tmp_path: Path) -> TestClient:
    app = create_app(
        registry.engine, default_system=DEFAULT_SYSTEM, store=ChatStore(tmp_path / "chats"), registry=registry
    )
    return TestClient(app)


def test_registry_lists_every_model_and_marks_the_loaded_one(registry: FakeRegistry) -> None:
    names = [entry.name for entry in registry.entries()]
    assert names == ["mini", "nano"]
    assert [entry.loaded for entry in registry.entries()] == [False, True]
    assert registry.current == "nano"
    registry.switch("mini")
    assert registry.current == "mini"
    assert [entry.loaded for entry in registry.entries()] == [True, False]


def test_status_reports_models_and_settings(client: TestClient) -> None:
    status = client.get("/api/status").json()
    assert status["model"] == "nano"
    assert status["system"] == DEFAULT_SYSTEM
    assert [item["name"] for item in status["models"]] == ["mini", "nano"]
    assert status["defaults"]["max_tokens"] == 32
    assert client.get("/v1/models").json()["data"][0]["id"] == "mini"


def test_switching_models_through_the_api(client: TestClient, registry: FakeRegistry) -> None:
    status = client.post("/api/model", json={"name": "mini"}).json()
    assert status["model"] == "mini"
    assert status["context_tokens"] == 56
    assert registry.loads == 1
    missing = client.post("/api/model", json={"name": "nope"})
    assert missing.status_code == 404


def test_settings_change_the_system_message_and_defaults(client: TestClient, registry: FakeRegistry) -> None:
    status = client.post("/api/settings", json={"system": "Answer in one line.", "temperature": 0.9, "top_k": 5}).json()
    assert status["system"] == "Answer in one line."
    assert status["defaults"]["temperature"] == 0.9 and status["defaults"]["top_k"] == 5
    assert registry.engine.defaults.temperature == 0.9
    chat = client.post("/api/chats").json()
    with client.stream("POST", f"/api/chats/{chat['id']}/messages", json={"content": "hi"}) as response:
        list(response.iter_lines())
    assert fake_stream.calls[-1]["temperature"] == 0.9
    assert client.post("/api/settings", json={"temperature": 0}).status_code == 422


def test_a_request_may_switch_the_model(client: TestClient, registry: FakeRegistry) -> None:
    payload = {"model": "mini", "messages": [{"role": "user", "content": "hi"}]}
    body = client.post("/v1/chat/completions", json=payload).json()
    assert body["model"] == "mini"
    assert registry.current == "mini"
    assert client.post("/v1/chat/completions", json={**payload, "model": "ghost"}).status_code == 404


def _send(client: TestClient, chat_id: str, content: str) -> dict:
    with client.stream("POST", f"/api/chats/{chat_id}/messages", json={"content": content}) as response:
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    return events[-1]


def test_the_stream_reports_context_use_and_drops_old_turns(client: TestClient) -> None:
    chat = client.post("/api/chats").json()["id"]
    first = _send(client, chat, "one two three")
    assert first["done"] is True and first["context_tokens"] == 64
    assert first["dropped_messages"] == 0 and first["prompt_tokens"] > 0
    dropped = 0
    for _ in range(6):
        dropped += _send(client, chat, "another question about the topic")["dropped_messages"]
    assert dropped > 0
    assert client.post(f"/api/chats/{chat}/messages", json={"content": "word " * 60}).status_code == 400


def _lineup_loader(model_path, device: str = "cpu", model_id: str = "model", defaults=None, chosen=None, **options) -> Engine:
    lineup = "mini" if "mini" in model_id else "nano"
    info = ModelInfo(model_id=model_id, path=Path(model_path), context_tokens=4096, device=device, lineup=lineup)
    return Engine(object(), FakeTokenizer(), info, model_defaults(lineup, defaults, chosen), stream_fn=fake_stream)


def _two_models(tmp_path: Path, **options) -> ModelRegistry:
    for name in ("ivonar-mini", "ivonar-nano"):
        folder = tmp_path / "models" / name
        folder.mkdir(parents=True)
        (folder / "packed_inference_checkpoint.pt").write_bytes(b"x")
        (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    registry = ModelRegistry(root=tmp_path, loader=_lineup_loader, **options)
    registry.load_first()
    return registry


def _switch(client: TestClient, name: str) -> dict:
    status = client.post("/api/model", json={"name": name}).json()
    assert status["model"] == name
    return status


def test_a_tool_switch_does_not_carry_the_current_models_settings_over(tmp_path: Path) -> None:
    registry = _two_models(tmp_path)
    assert registry.current == "ivonar-mini" and registry.engine.defaults == MINI_DEFAULTS
    client = TestClient(create_app(registry=registry, tools=ToolConfig()))
    assert client.post("/api/settings", json={"calculator": False}).json()["tools"]["calculator"] is False
    assert registry.engine.defaults == MINI_DEFAULTS
    assert _switch(client, "ivonar-nano")["defaults"] == {
        "temperature": 0.5,
        "top_k": 40,
        "max_tokens": 512,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 0,
    }
    assert registry.engine.defaults == GenerationSettings()
    assert _switch(client, "ivonar-mini")["defaults"]["temperature"] == 0.7


def test_a_changed_setting_follows_to_the_next_model_alone(tmp_path: Path) -> None:
    registry = _two_models(tmp_path)
    client = TestClient(create_app(registry=registry, tools=ToolConfig()))
    client.post("/api/settings", json={"temperature": 0.9})
    assert registry.engine.defaults == replace(MINI_DEFAULTS, temperature=0.9)
    _switch(client, "ivonar-nano")
    assert registry.engine.defaults == replace(GenerationSettings(), temperature=0.9)
    client.post("/api/settings", json={"temperature": 0.5})
    assert registry.chosen == frozenset()
    _switch(client, "ivonar-mini")
    assert registry.engine.defaults == MINI_DEFAULTS


def test_status_recommends_the_loaded_models_values(tmp_path: Path) -> None:
    registry = _two_models(tmp_path)
    client = TestClient(create_app(registry=registry, default_system=registry.system))
    client.post("/api/settings", json={"system": "Be brief.", "max_tokens": 64})
    status = client.get("/api/status").json()
    assert status["system"] == "Be brief." and status["defaults"]["max_tokens"] == 64
    assert status["recommended"] == {
        "system": DEFAULT_SYSTEM,
        "temperature": 0.7,
        "top_k": 1,
        "max_tokens": 1024,
        "repetition_penalty": 1.1,
        "no_repeat_ngram_size": 0,
    }
    recommended = _switch(client, "ivonar-nano")["recommended"]
    assert (recommended["temperature"], recommended["max_tokens"], recommended["repetition_penalty"]) == (0.5, 512, 1.15)
    plain = _two_models(tmp_path / "plain", date=False)
    assert TestClient(create_app(registry=plain)).get("/api/status").json()["recommended"]["system"] == BASE_SYSTEM


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], MINI_DEFAULTS),
        (["--temperature", "0.5"], replace(MINI_DEFAULTS, temperature=0.5)),
        (["--temperature", "0.6"], replace(MINI_DEFAULTS, temperature=0.6)),
        (["--max-tokens", "2048"], replace(MINI_DEFAULTS, max_tokens=2048)),
        (["--repetition-penalty", "1.15", "--no-repeat-ngram", "3"], replace(MINI_DEFAULTS, repetition_penalty=1.15, no_repeat_ngram_size=3)),
    ],
)
def test_command_line_flags_replace_only_their_own_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: GenerationSettings
) -> None:
    parser = argparse.ArgumentParser()
    cli._add_model_arguments(parser)
    args = parser.parse_args(["--device", "cpu", *argv])
    monkeypatch.setattr(Engine, "load", classmethod(lambda cls, model_path, **options: _lineup_loader(model_path, **options)))
    monkeypatch.chdir(tmp_path)
    for name in ("ivonar-mini", "ivonar-nano"):
        folder = tmp_path / "models" / name
        folder.mkdir(parents=True)
        (folder / "packed_inference_checkpoint.pt").write_bytes(b"x")
        (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    registry, failure = cli._registry(args)
    assert failure is None and registry.current == "ivonar-mini"
    assert registry.engine.defaults == expected
    registry.switch("ivonar-nano")
    assert registry.engine.defaults == model_defaults("nano", expected, cli._given_settings(args))
