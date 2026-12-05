from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue

import torch

from .clock import Clock, fill_date, utc_now
from .decoder import DEFAULT_CACHE_MODE, StaticDecoder, build_decoder
from .generation import stream_text
from .loader import load_model
from .tokenizer import (
    IM_END,
    IM_START,
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_USER,
    TOOL_CALL,
    TernaryTokenizer,
    format_chat_messages,
    literal_reasoning_delimiters,
    tokenizer_file_sha256,
)
from .tools import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    ToolCall,
    Toolbox,
    error_result,
    final_answer_text,
    has_open_call,
    is_failed_result,
    parse_tool_calls,
)

Message = Mapping[str, str]
StreamFn = Callable[..., Iterator[str]]
ANSWER_STOP_TOKENS = (IM_END, IM_START, ROLE_SYSTEM, ROLE_USER, ROLE_ASSISTANT, TOOL_CALL)
CALL_GAP = 64
REPEATED_FAILURES = 2
REPEATED_CALL_ERROR = (
    "this exact call already failed {count} times and does not run again; "
    "do not call any tool now, answer the user with what you already know"
)
REPEATED_CALL_NOTE = (
    "You already called {name} with these arguments; here is the same result again. "
    "The tools are now closed: answer the user from the results above.\n"
)
EMPTY_ANSWER = "I could not complete the answer with the tools available."


@dataclass(frozen=True)
class GenerationSettings:
    max_tokens: int = 512
    temperature: float = 0.5
    top_k: int = 40
    repetition_penalty: float = 1.15
    stop: tuple[str, ...] = ()
    no_repeat_ngram_size: int = 0

    def validated(self, context_tokens: int) -> GenerationSettings:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.top_k < 0:
            raise ValueError("top_k cannot be negative")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if any(not item for item in self.stop):
            raise ValueError("stop strings cannot be empty")
        if not 0 <= self.no_repeat_ngram_size <= 64:
            raise ValueError("no_repeat_ngram_size must lie between 0 (off) and 64")
        ceiling = max(1, context_tokens - 1)
        if self.max_tokens > ceiling:
            return replace(self, max_tokens=ceiling)
        return self


MINI_DEFAULTS = GenerationSettings(max_tokens=1024, temperature=0.7, top_k=1, repetition_penalty=1.1)
SETTING_FIELDS = ("max_tokens", "temperature", "top_k", "repetition_penalty", "no_repeat_ngram_size")


def changed_settings(settings: GenerationSettings) -> frozenset[str]:
    generic = GenerationSettings()
    return frozenset(name for name in SETTING_FIELDS if getattr(settings, name) != getattr(generic, name))


def model_defaults(
    lineup: str | None, requested: GenerationSettings | None = None, chosen: Iterable[str] | None = None
) -> GenerationSettings:
    base = MINI_DEFAULTS if (lineup or "").strip().lower() == "mini" else GenerationSettings()
    if requested is None:
        return base
    names = changed_settings(requested) if chosen is None else frozenset(chosen) & frozenset(SETTING_FIELDS)
    return replace(base, stop=requested.stop, **{name: getattr(requested, name) for name in sorted(names)})


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    path: Path
    context_tokens: int
    device: str
    lineup: str | None = None
    stage: str | None = None
    phase: str | None = None
    step: int = 0
    graph: bool = False
    backend: str = "torch"
    notes: tuple[str, ...] = ()
    speculative: bool = False
    cache_mode: str = "full"
    kv_bytes_per_token: int = 0
    cache_note: str | None = None


@dataclass
class GenerationResult:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    seconds: float = 0.0
    text: str = ""
    dropped_messages: int = 0
    first_token_seconds: float = 0.0
    stop_hit: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    final_answer: str | None = None
    turns: list[dict[str, str]] = field(default_factory=list)
    rounds: int = 1

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.seconds if self.seconds > 0 else 0.0

    @property
    def decode_tokens_per_second(self) -> float:
        remaining = self.seconds - self.first_token_seconds
        if self.completion_tokens > 1 and remaining > 0:
            return (self.completion_tokens - 1) / remaining
        return self.tokens_per_second


class Engine:
    def __init__(
        self,
        model: object,
        tokenizer: TernaryTokenizer,
        info: ModelInfo,
        defaults: GenerationSettings | None = None,
        stream_fn: StreamFn = stream_text,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.info = info
        self.defaults = defaults or GenerationSettings()
        self._stream_fn = stream_fn
        self._lock = threading.Lock()
        self.last_generation = GenerationResult()
        self.decoder: StaticDecoder | None = None
        self.clock: Clock = utc_now

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        tokenizer_path: str | Path | None = None,
        device: str = "cpu",
        model_id: str = "ivonar-mini",
        defaults: GenerationSettings | None = None,
        graph: bool = True,
        kernels: bool = True,
        speculative: bool = True,
        cache_mode: str = DEFAULT_CACHE_MODE,
        chosen: Iterable[str] | None = None,
    ) -> Engine:
        model_file = Path(model_path)
        tokenizer_file = Path(tokenizer_path) if tokenizer_path is not None else model_file.parent / "tokenizer.json"
        if not model_file.is_file():
            raise FileNotFoundError(f"model file does not exist: {model_file}")
        if not tokenizer_file.is_file():
            raise FileNotFoundError(f"tokenizer file does not exist: {tokenizer_file}")
        tokenizer = TernaryTokenizer.load(tokenizer_file)
        loaded = load_model(
            model_file,
            device=device,
            expected_tokenizer_sha256=tokenizer_file_sha256(tokenizer_file),
            materialize=not (kernels and torch.device(device).type == "cuda"),
        )
        if len(tokenizer) != loaded.config.vocab_size:
            raise RuntimeError(
                f"tokenizer vocabulary {len(tokenizer)} does not match the model vocabulary {loaded.config.vocab_size}"
            )
        info = ModelInfo(
            model_id=model_id,
            path=model_file,
            context_tokens=int(loaded.config.seq_len),
            device=device,
            lineup=loaded.lineup,
            stage=loaded.stage,
            phase=loaded.phase,
            step=loaded.step,
        )
        engine = cls(loaded.model, tokenizer, info, model_defaults(loaded.lineup, defaults, chosen))
        decoder, backend, note = build_decoder(
            loaded.model, device, sampling=True, kernels=kernels, speculative=speculative, cache_mode=cache_mode
        )
        engine.decoder = decoder
        captured = bool(graph and torch.device(device).type == "cuda" and decoder.capture())
        engine.info = replace(
            info,
            graph=captured,
            backend=backend,
            notes=(note,) if note else (),
            speculative=bool(getattr(decoder, "speculative", False)),
            cache_mode=str(getattr(decoder, "cache_mode", "full")),
            kv_bytes_per_token=int(getattr(decoder, "kv_bytes_per_token", 0)),
            cache_note=getattr(decoder, "cache_note", None),
        )
        return engine

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text)) if text else 0

    def fit_messages(
        self,
        messages: Sequence[Message],
        settings: GenerationSettings,
        tools: Sequence[str] = (),
        prefix: str = "",
    ) -> tuple[list[dict[str, str]], str, int, int]:
        now = self.clock()
        kept = [_with_date(message, now) for message in messages]
        dropped = 0
        while True:
            prompt = format_chat_messages(kept, tools=tools, prefix=prefix)
            prompt_tokens = self.count_tokens(prompt)
            if prompt_tokens + settings.max_tokens <= self.info.context_tokens:
                return kept, prompt, prompt_tokens, dropped
            newest = _last_user_index(kept)
            droppable = [index for index, message in enumerate(kept[:newest]) if message.get("role") != "system"]
            if not droppable:
                raise ValueError(
                    f"the last message alone needs {prompt_tokens} tokens, which leaves no room "
                    f"for {settings.max_tokens} answer tokens in a {self.info.context_tokens}-token context"
                )
            first = droppable[0]
            del kept[first]
            dropped += 1
            while first < _last_user_index(kept) and kept[first].get("role") in {"assistant", "tool"}:
                del kept[first]
                dropped += 1

    def build_prompt(self, messages: Sequence[Message], settings: GenerationSettings) -> tuple[str, int]:
        _, prompt, prompt_tokens, _ = self.fit_messages(messages, settings)
        return prompt, prompt_tokens

    def stream(
        self,
        messages: Sequence[Message],
        settings: GenerationSettings | None = None,
        tools: Sequence[str] = (),
        prefix: str = "",
        record: list[GenerationResult] | None = None,
        tool_calls: bool = False,
        forbid_tool_calls: bool = False,
    ) -> Iterator[str]:
        active = (settings or self.defaults).validated(self.info.context_tokens)
        kept, prompt, prompt_tokens, dropped = self.fit_messages(messages, active, tools, prefix)
        special = self.tokenizer.special_tokens
        stop_ids = tuple(int(special[token]) for token in ANSWER_STOP_TOKENS if token in special)
        earlier = kept[: _last_user_index(kept)]
        previous = next((m["content"] for m in reversed(earlier) if m.get("role") == "assistant"), "")
        hits: list[str] = []
        queue: SimpleQueue[object] = SimpleQueue()
        abandoned = threading.Event()

        def produce() -> None:
            try:
                with self._lock:
                    result = GenerationResult(prompt_tokens=prompt_tokens, dropped_messages=dropped)
                    started = time.perf_counter()
                    pieces: list[str] = []
                    deltas = self._stream_fn(
                        tokenizer=self.tokenizer,
                        decoder=self.decoder,
                        prompt=prompt,
                        max_new_tokens=active.max_tokens,
                        temperature=active.temperature,
                        top_k=active.top_k,
                        repetition_penalty=active.repetition_penalty,
                        stop_token_ids=stop_ids,
                        penalized_text=previous[:2000],
                        no_repeat_ngram_size=active.no_repeat_ngram_size,
                        tool_calls=tool_calls,
                        answer_prefix=prefix,
                        forbid_tool_calls=forbid_tool_calls,
                    )
                    if tool_calls:
                        deltas = _cut_after_tool_calls(deltas, hits)
                    for delta in _cut_at_stop_strings(deltas, active.stop, hits):
                        if abandoned.is_set():
                            break
                        if not pieces:
                            result.first_token_seconds = time.perf_counter() - started
                        pieces.append(delta)
                        queue.put(delta)
                    result.seconds = time.perf_counter() - started
                    result.text = "".join(pieces)
                    result.completion_tokens = self.count_tokens(result.text)
                    result.stop_hit = hits[0] if hits else None
                    if result.stop_hit is None and result.completion_tokens >= active.max_tokens:
                        result.finish_reason = "length"
                    self.last_generation = result
                    if record is not None:
                        record.append(result)
            except BaseException as exc:
                queue.put(exc)
                return
            queue.put(_END_OF_STREAM)

        worker = threading.Thread(target=produce, name="ivonar-generation", daemon=True)
        worker.start()
        try:
            while True:
                item = queue.get()
                if item is _END_OF_STREAM:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            abandoned.set()

    def complete(
        self,
        messages: Sequence[Message],
        settings: GenerationSettings | None = None,
        toolbox: Toolbox | None = None,
    ) -> GenerationResult:
        if toolbox is not None and toolbox.active:
            for _ in self.run(messages, settings, toolbox):
                pass
            return self.last_generation
        text = "".join(self.stream(messages, settings, forbid_tool_calls=True))
        return replace(self.last_generation, text=text)

    def run(
        self,
        messages: Sequence[Message],
        settings: GenerationSettings | None = None,
        toolbox: Toolbox | None = None,
    ) -> Iterator[str | ToolCallsEvent | ToolResultEvent]:
        if toolbox is None or not toolbox.active:
            yield from self.stream(messages, settings, forbid_tool_calls=True)
            return
        active = settings or self.defaults
        now = self.clock()
        conversation = [_with_date(message, now) for message in messages]
        total = GenerationResult()
        prefix = toolbox.prefix
        failures: dict[str, int] = {}
        successes: dict[str, dict[str, str]] = {}
        answer_now = False
        for round_index in range(toolbox.max_rounds + 1):
            last = answer_now or round_index == toolbox.max_rounds
            if round_index:
                self._shrink_tool_results(conversation, active, toolbox.lines)
            round_settings = replace(active, stop=(*active.stop, TOOL_CALL_OPEN)) if last else active
            pieces = [prefix] if prefix else []
            if prefix:
                yield prefix
            record: list[GenerationResult] = []
            for delta in self.stream(
                conversation,
                round_settings,
                toolbox.lines,
                prefix,
                record,
                tool_calls=not last,
                forbid_tool_calls=last,
            ):
                pieces.append(delta)
                yield delta
            prefix = ""
            part = record[0]
            _add_round(total, part, round_index)
            text = "".join(pieces)
            called = part.stop_hit == TOOL_CALL_CLOSE
            if not called and not last and part.finish_reason != "length" and has_open_call(text):
                unclosed = parse_tool_calls(text, allow_unclosed=True)
                if unclosed and unclosed[-1].error is None:
                    closing = ("" if text.endswith("\n") else "\n") + TOOL_CALL_CLOSE
                    yield closing
                    text += closing
                    called = True
            if not called:
                if last and not text.strip():
                    yield EMPTY_ANSWER
                    text = EMPTY_ANSWER
                total.text = text
                total.finish_reason = part.finish_reason
                if text.strip():
                    total.turns.append({"role": "assistant", "content": literal_reasoning_delimiters(text)})
                break
            turn = literal_reasoning_delimiters(text)
            calls = [toolbox.prepare(call) for call in parse_tool_calls(turn)] or [
                ToolCall(name="", arguments={}, error="the tool call has no opening <tool_call> tag")
            ]
            conversation.append({"role": "assistant", "content": turn})
            total.turns.append({"role": "assistant", "content": turn})
            total.text = text
            client_calls = tuple(call for call in calls if call.error is None and toolbox.is_client(call.name))
            if client_calls:
                total.tool_calls = client_calls
                total.finish_reason = "tool_calls"
                yield ToolCallsEvent(client_calls, turn, pending=True)
                break
            yield ToolCallsEvent(tuple(calls), turn)
            final = next((call for call in calls if call.error is None and toolbox.is_final(call.name)), None)
            if final is not None:
                total.final_answer = final_answer_text(final)
                total.finish_reason = "stop"
                break
            handled: dict[str, str] = {}
            for call in calls:
                key = _call_key(call)
                succeeded = False
                if key in handled:
                    content = handled[key]
                elif failures.get(key, 0) >= REPEATED_FAILURES:
                    content = error_result(REPEATED_CALL_ERROR.format(count=failures[key]))
                    answer_now = True
                elif key in successes:
                    content = REPEATED_CALL_NOTE.format(name=call.name) + successes[key]["content"]
                    answer_now = True
                else:
                    content = toolbox.execute(call)
                    if call.error is not None or is_failed_result(content):
                        failures[key] = failures.get(key, 0) + 1
                    else:
                        succeeded = True
                handled[key] = content
                message = {"role": "tool", "content": content}
                if succeeded:
                    successes[key] = message
                conversation.append(message)
                total.turns.append({"role": "tool", "content": content})
                yield ToolResultEvent(call, content)
        self.last_generation = total

    def _shrink_tool_results(
        self, conversation: list[dict[str, str]], settings: GenerationSettings, tools: Sequence[str]
    ) -> None:
        checked = settings.validated(self.info.context_tokens)
        for _ in range(8):
            try:
                self.fit_messages(conversation, checked, tools)
                return
            except ValueError:
                newest = _last_user_index(conversation)
                results = [
                    message
                    for message in conversation[newest + 1 :]
                    if message.get("role") == "tool" and len(message["content"]) > 64
                ]
                if not results:
                    raise
                for message in results:
                    content = message["content"]
                    message["content"] = content[: len(content) // 2].rstrip() + "\n..._truncated_..."


@dataclass(frozen=True)
class ToolCallsEvent:
    calls: tuple[ToolCall, ...]
    text: str
    pending: bool = False


@dataclass(frozen=True)
class ToolResultEvent:
    call: ToolCall
    content: str


_END_OF_STREAM = object()


def _with_date(message: Message, now: datetime) -> dict[str, str]:
    copy = dict(message)
    if copy.get("role") == "system" and isinstance(copy.get("content"), str):
        copy["content"] = fill_date(copy["content"], now)
    return copy


def _call_key(call: ToolCall) -> str:
    if call.error is None or call.raw_arguments is None:
        arguments: object = _normalized(call.arguments)
    else:
        arguments = call.raw_arguments
    try:
        shown = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        shown = repr(arguments)
    return "\n".join((call.name, shown, call.error or ""))


def _normalized(value: object) -> object:
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, Mapping):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(item) for item in value]
    return value


def _last_user_index(messages: Sequence[Message]) -> int:
    return max((index for index, message in enumerate(messages) if message.get("role") == "user"), default=0)


def _add_round(total: GenerationResult, part: GenerationResult, round_index: int) -> None:
    if round_index == 0:
        total.first_token_seconds = part.first_token_seconds
        total.dropped_messages = part.dropped_messages
    total.prompt_tokens += part.prompt_tokens
    total.completion_tokens += part.completion_tokens
    total.seconds += part.seconds
    total.rounds = round_index + 1


def _cut_after_tool_calls(deltas: Iterator[str], hits: list[str]) -> Iterator[str]:
    pending = ""
    closed = False
    for delta in deltas:
        pending += delta
        while True:
            if not closed:
                index = pending.find(TOOL_CALL_CLOSE)
                if index < 0:
                    keep = _partial_suffix(pending, TOOL_CALL_CLOSE)
                    if len(pending) > keep:
                        yield pending[: len(pending) - keep]
                        pending = pending[len(pending) - keep :]
                    break
                cut = index + len(TOOL_CALL_CLOSE)
                yield pending[:cut]
                pending = pending[cut:]
                closed = True
                continue
            rest = pending.lstrip().lower()
            if rest.startswith("<tool_call"):
                closed = False
                continue
            if (not rest and len(pending) <= CALL_GAP) or (rest and "<tool_call".startswith(rest)):
                break
            hits.append(TOOL_CALL_CLOSE)
            return
    if closed:
        hits.append(TOOL_CALL_CLOSE)
        return
    if pending:
        yield pending


def _partial_suffix(text: str, token: str) -> int:
    for size in range(min(len(text), len(token) - 1), 0, -1):
        if token.startswith(text[-size:]):
            return size
    return 0


def _cut_at_stop_strings(deltas: Iterator[str], stop: Sequence[str], hits: list[str] | None = None) -> Iterator[str]:
    if not stop:
        yield from deltas
        return
    hold = max(len(item) for item in stop) - 1
    buffer = ""
    for delta in deltas:
        buffer += delta
        found = [(index, item) for item, index in ((item, buffer.find(item)) for item in stop) if index >= 0]
        if found:
            cut, item = min(found, key=lambda pair: pair[0])
            if hits is not None:
                hits.append(item)
            if cut > 0:
                yield buffer[:cut]
            return
        if len(buffer) > hold:
            yield buffer[: len(buffer) - hold] if hold else buffer
            buffer = buffer[len(buffer) - hold :] if hold else ""
    if buffer:
        yield buffer
