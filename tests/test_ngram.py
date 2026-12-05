from __future__ import annotations

import pytest
import torch

from ivonar_inference.engine import Engine, GenerationSettings
from ivonar_inference.generation import NgramBlocker, resample_without, stream_text
from ivonar_inference.protocol import ChatCompletionRequest
from ivonar_inference.tokenizer import TernaryTokenizer

from conftest import fake_stream


class ScriptedDecoder:
    def __init__(self, tokens: list[int], vocab: int, favourites: dict[int, float]) -> None:
        self.script = list(tokens)
        self.max_len = 256
        self.device = torch.device("cpu")
        self.burst_size = 16
        self.logits = torch.zeros(1, vocab)
        for token, score in favourites.items():
            self.logits[0, token] = score
        self.seen = torch.zeros(1, vocab, dtype=torch.bool)
        self.temperature = torch.ones(1)
        self.penalty = torch.ones(1)
        self.inverse_penalty = torch.ones(1)
        self.top_k = torch.ones(1, dtype=torch.int64)
        self.token = torch.zeros(1, dtype=torch.int64)
        self.bursts: list[int] = []

    def prefill(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits

    def configure_sampling(self, temperature, top_k, repetition_penalty, penalized_ids=()) -> None:
        self.top_k.fill_(top_k)

    def _next(self) -> int:
        token = self.script.pop(0)
        self.token.fill_(token)
        return token

    def sample(self) -> int:
        return self._next()

    def advance(self) -> int:
        return self._next()

    def advance_many(self, count: int) -> list[int]:
        self.bursts.append(count)
        return [self._next() for _ in range(count)]


def _ids(tokenizer: TernaryTokenizer, text: str) -> list[int]:
    return tokenizer.encode(text)


def test_the_blocker_bans_tokens_that_repeat_an_ngram() -> None:
    blocker = NgramBlocker(3)
    for token in (1, 2, 3, 1, 2):
        blocker.add(token)
    assert blocker.banned() == {3}
    blocker.add(4)
    assert blocker.banned() == set()
    unigram = NgramBlocker(1)
    for token in (5, 6):
        unigram.add(token)
    assert unigram.banned() == {5, 6}
    assert NgramBlocker(0).banned() == set() and not NgramBlocker(0).active
    with pytest.raises(ValueError):
        NgramBlocker(-1)


def test_a_banned_token_is_drawn_again_without_it() -> None:
    tokenizer = TernaryTokenizer()
    c, z = _ids(tokenizer, "c")[0], _ids(tokenizer, "z")[0]
    decoder = ScriptedDecoder([], len(tokenizer), {c: 9.0, z: 5.0})
    assert resample_without(decoder, {c}) == z
    assert int(decoder.token[0]) == z and bool(decoder.seen[0, z])
    decoder.top_k.fill_(0)
    everything = set(range(len(tokenizer)))
    assert resample_without(decoder, everything) is None


def test_stream_text_never_repeats_an_ngram_when_the_block_is_on() -> None:
    tokenizer = TernaryTokenizer()
    script = _ids(tokenizer, "abcabcabc")
    c, y, z = (_ids(tokenizer, letter)[0] for letter in "cyz")
    blocked = ScriptedDecoder(script, len(tokenizer), {c: 9.0, z: 5.0, y: 3.0})
    text = "".join(
        stream_text(tokenizer, blocked, "prompt", max_new_tokens=9, temperature=1.0, top_k=1, no_repeat_ngram_size=3)
    )
    assert text == "abcabzaby"
    grams = [text[index : index + 3] for index in range(len(text) - 2)]
    assert len(grams) == len(set(grams))
    assert blocked.bursts == []

    free = ScriptedDecoder(_ids(tokenizer, "abcabcabc"), len(tokenizer), {c: 9.0, z: 5.0})
    plain = "".join(stream_text(tokenizer, free, "prompt", max_new_tokens=9, temperature=1.0, top_k=1))
    assert plain == "abcabcabc"
    assert free.bursts


def test_the_setting_reaches_the_generation_and_is_validated(engine: Engine) -> None:
    engine.complete([{"role": "user", "content": "Where is Paris?"}], GenerationSettings(max_tokens=8, no_repeat_ngram_size=4))
    assert fake_stream.calls[-1]["no_repeat_ngram_size"] == 4
    engine.complete([{"role": "user", "content": "Where is Paris?"}])
    assert fake_stream.calls[-1]["no_repeat_ngram_size"] == 0
    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        GenerationSettings(no_repeat_ngram_size=-1).validated(64)
    request = ChatCompletionRequest.model_validate(
        {"messages": [{"role": "user", "content": "hi"}], "no_repeat_ngram_size": 3}
    )
    assert request.settings(GenerationSettings()).no_repeat_ngram_size == 3
