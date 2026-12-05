from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator

import torch

from .decoder import StaticDecoder
from .tokenizer import TernaryTokenizer


def stream_text(
    tokenizer: TernaryTokenizer,
    decoder: StaticDecoder,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float = 1.0,
    stop_token_ids: Iterable[int] = (),
    penalized_text: str = "",
    no_repeat_ngram_size: int = 0,
    tool_calls: bool = False,
    answer_prefix: str = "",
    forbid_tool_calls: bool = False,
) -> Iterator[str]:
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    token_ids = tokenizer.encode(prompt) or [tokenizer.endoftext_id]
    max_context = decoder.max_len
    if len(token_ids) > max_context:
        token_ids = token_ids[-max_context:]
    stop_ids = {int(tokenizer.endoftext_id), *(int(token_id) for token_id in stop_token_ids)}
    decoder.prefill(torch.tensor([token_ids], device=decoder.device, dtype=torch.long))
    decoder.configure_sampling(
        temperature,
        top_k,
        repetition_penalty,
        penalized_ids=tokenizer.encode(penalized_text) if penalized_text else (),
    )
    generated: list[int] = []
    prefix_offset = read_offset = 0
    context_tokens = len(token_ids)
    blocker = NgramBlocker(no_repeat_ngram_size)
    guard = SpanGuard(answer_prefix, tool_calls=tool_calls)
    penalty = _PenaltySwitch(decoder, repetition_penalty)
    penalty.apply(guard.inside)
    calls = CallBan(guard, stop_ids, tokenizer.decode) if forbid_tool_calls else None

    def checked(token: int) -> int:
        if calls is not None:
            token = calls.checked(decoder, token)
        if not blocker.active or guard.inside:
            return token
        banned = blocker.banned()
        if token not in banned or guard.exempts(tokenizer.decode([token])):
            return token
        replacement = blocker.redraw(decoder, token, banned)
        if calls is not None and replacement != token and calls.rejects(replacement):
            return token
        return replacement

    pending = deque([checked(decoder.sample())])
    for token_index in range(max_new_tokens):
        next_id = pending.popleft()
        if context_tokens >= max_context or next_id in stop_ids:
            break
        generated.append(next_id)
        blocker.add(next_id)
        context_tokens += 1
        shown = tokenizer.decode(generated[prefix_offset:read_offset])
        text = tokenizer.decode(generated[prefix_offset:])
        if len(text) > len(shown) and not text.endswith("\uFFFD"):
            piece = text[len(shown) :]
            guard.feed(piece)
            yield piece
            prefix_offset, read_offset = read_offset, len(generated)
        remaining = min(max_new_tokens - token_index - 1, max_context - context_tokens)
        if remaining <= 0:
            break
        if not pending:
            penalty.apply(guard.inside)
            single = (
                blocker.active
                or (penalty.active and guard.wants_single_steps(len(generated)))
                or (calls is not None and calls.wants_single_steps())
            )
            if single:
                pending.append(checked(decoder.advance()))
            else:
                pending.extend(decoder.advance_many(min(decoder.burst_size, remaining)))
    shown = tokenizer.decode(generated[prefix_offset:read_offset])
    text = tokenizer.decode(generated[prefix_offset:])
    if text.startswith(shown) and len(text) > len(shown):
        yield text[len(shown) :]


class NgramBlocker:
    def __init__(self, size: int) -> None:
        if size < 0:
            raise ValueError("no_repeat_ngram_size cannot be negative")
        self.size = int(size)
        self.tokens: list[int] = []
        self._followers: dict[tuple[int, ...], set[int]] = {}

    @property
    def active(self) -> bool:
        return self.size > 0

    def add(self, token: int) -> None:
        if not self.active:
            return
        self.tokens.append(int(token))
        if len(self.tokens) >= self.size:
            gram = self.tokens[-self.size :]
            self._followers.setdefault(tuple(gram[:-1]), set()).add(gram[-1])

    def banned(self) -> set[int]:
        if not self.active or len(self.tokens) < self.size - 1:
            return set()
        key = tuple(self.tokens[len(self.tokens) - self.size + 1 :]) if self.size > 1 else ()
        return set(self._followers.get(key, ()))

    def checked(self, decoder: StaticDecoder, token: int) -> int:
        if not self.active:
            return token
        banned = self.banned()
        if token not in banned:
            return token
        return self.redraw(decoder, token, banned)

    @staticmethod
    def redraw(decoder: StaticDecoder, token: int, banned: set[int]) -> int:
        replacement = resample_without(decoder, banned)
        return token if replacement is None else replacement


TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
CODE_FENCE = "```"
_MARKERS = (TOOL_OPEN, TOOL_CLOSE, CODE_FENCE)
CALL_WINDOW = 48


class SpanGuard:
    def __init__(self, prefix: str = "", tool_calls: bool = False) -> None:
        self.text = ""
        self._lower = ""
        self.tool_calls = tool_calls
        self.feed(prefix)

    def feed(self, piece: str) -> None:
        self.text += piece
        self._lower += piece.lower()

    @staticmethod
    def _in_call(lowered: str) -> bool:
        opened = lowered.rfind("<tool_call")
        return opened >= 0 and lowered.find(TOOL_CLOSE, opened) < 0

    @staticmethod
    def _in_code(text: str) -> bool:
        return text.count(CODE_FENCE) % 2 == 1

    @property
    def in_call(self) -> bool:
        return self._in_call(self._lower)

    @property
    def inside(self) -> bool:
        return self._in_call(self._lower) or self._in_code(self.text)

    def exempts(self, piece: str) -> bool:
        if self.inside:
            return True
        text = self.text + piece
        if self._in_call(self._lower + piece.lower()) or self._in_code(text):
            return True
        tail = text[-16:]
        if any(marker in tail for marker in _MARKERS):
            return True
        return any(
            marker.startswith(tail[-size:]) for marker in _MARKERS for size in range(1, min(len(tail), len(marker)) + 1)
        )

    def wants_single_steps(self, generated: int) -> bool:
        if not self.tool_calls:
            return False
        if self.in_call or self._lower.rstrip().endswith(TOOL_CLOSE):
            return True
        return generated < CALL_WINDOW and "<tool_call" not in self._lower


OPEN_TAG = "<tool_call"
OPEN_TAG_COMMITTED = len("<tool_")
MAX_REDRAWS = 64


class CallBan:
    def __init__(self, guard: SpanGuard, stop_ids: Iterable[int], decode) -> None:
        self.guard = guard
        self.stop_ids = frozenset(int(token) for token in stop_ids)
        self.decode = decode

    @property
    def blank(self) -> bool:
        return not self.guard.text.strip()

    def _opens(self, text: str) -> bool:
        lowered = text.lower()
        if not lowered.strip():
            return False
        start = lowered.lstrip()
        if start == lowered.strip() and len(start) <= len(OPEN_TAG) and OPEN_TAG.startswith(start):
            return True
        tail = lowered[lowered.rfind("<") :] if "<" in lowered else ""
        if len(tail) >= OPEN_TAG_COMMITTED:
            return tail.startswith(OPEN_TAG) or OPEN_TAG.startswith(tail)
        return False

    def rejects(self, token: int) -> bool:
        if int(token) in self.stop_ids:
            return self.blank
        text = self.guard.text
        if self._opens(text):
            return False
        return self._opens(text + self.decode([int(token)]))

    def checked(self, decoder: StaticDecoder, token: int) -> int:
        banned: set[int] = set()
        while self.rejects(token) and len(banned) < MAX_REDRAWS:
            banned.add(int(token))
            replacement = resample_without(decoder, banned)
            if replacement is None:
                return token
            token = replacement
        return token

    def wants_single_steps(self) -> bool:
        if self.blank:
            return True
        lowered = self.guard.text.lower()
        if "<" not in lowered:
            return False
        tail = lowered[lowered.rfind("<") :]
        return OPEN_TAG.startswith(tail[: len(OPEN_TAG)])


class _PenaltySwitch:
    def __init__(self, decoder: StaticDecoder, penalty: float) -> None:
        self.decoder = decoder
        self.penalty = float(penalty)
        self.active = self.penalty != 1.0 and hasattr(decoder, "penalty") and hasattr(decoder, "inverse_penalty")
        self._plain = False

    def apply(self, plain: bool) -> None:
        if not self.active or plain == self._plain:
            return
        value = 1.0 if plain else self.penalty
        self.decoder.penalty.fill_(value)
        self.decoder.inverse_penalty.fill_(1.0 / value)
        self._plain = plain


@torch.no_grad()
def resample_without(decoder: StaticDecoder, banned: Iterable[int]) -> int | None:
    logits = decoder.logits[0].to(dtype=torch.float32)
    scores = logits / decoder.temperature.to(logits.device)
    seen = decoder.seen[0].to(dtype=torch.bool, device=logits.device)
    multiplier = torch.where(scores > 0, decoder.inverse_penalty.to(logits.device), decoder.penalty.to(logits.device))
    scores = torch.where(seen, scores * multiplier, scores)
    index = torch.tensor(sorted(int(token) for token in banned), dtype=torch.long, device=logits.device)
    scores = scores.index_fill(0, index, float("-inf"))
    top_k = int(decoder.top_k.reshape(-1)[0])
    count = min(top_k if top_k > 0 else scores.numel(), scores.numel())
    values, indices = torch.topk(scores, count)
    if not bool(torch.isfinite(values[0])):
        return None
    choice = indices[torch.multinomial(torch.softmax(values, dim=-1), 1)[0]]
    token = int(choice)
    decoder.seen[0, token] = True
    decoder.token.fill_(token)
    return token
