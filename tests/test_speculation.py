from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import torch

from ivonar_inference.config import ModelConfig
from ivonar_inference.engine import Engine, GenerationSettings
from ivonar_inference.loader import build_model, materialize_weights
from ivonar_inference.tokenizer import tokenizer_file_sha256
from conftest import tiny_state, tiny_tokenizer_file, tiny_v2_config
from test_model import _write_checkpoint

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="speculative decoding runs on the ternary kernels")


def _config(seq_len: int = 96, **overrides) -> ModelConfig:
    options = dict(hidden_dim=64, mla_latent_dim=24, seq_len=seq_len, base_context=seq_len, final_context=seq_len)
    return tiny_v2_config(**{**options, **overrides})


def _decoder(config: ModelConfig, seed: int, **options):
    from ivonar_inference.kernel_decoder import KernelDecoder

    model = build_model(config, tiny_state(config, seed=seed)).to("cuda").eval()
    return KernelDecoder(model, device="cuda", sampling=True, **options)


def _single_steps(decoder, prompt: torch.Tensor, count: int, penalty: float) -> tuple[list[int], list[torch.Tensor]]:
    decoder.prefill(prompt)
    decoder.configure_sampling(1.0, 1, penalty)
    tokens = [decoder.sample()]
    logits = []
    for _ in range(count):
        tokens.append(decoder.advance())
        logits.append(decoder.logits[0].clone())
    return tokens, logits


def test_a_version_2_model_keeps_its_draft_head_and_scores_the_token_after_next() -> None:
    config = tiny_v2_config()
    model = build_model(config, tiny_state(config, seed=3)).eval()
    materialize_weights(model, torch.float32)
    ids = torch.randint(2, 300, (1, 12), generator=torch.Generator().manual_seed(3))
    drafts = model.draft_logits(ids)
    assert drafts.shape == (1, 11, config.vocab_size)
    assert bool(torch.isfinite(drafts).all())
    changed = ids.clone()
    changed[0, -1] = (int(ids[0, -1]) + 1) % 300
    torch.testing.assert_close(model.draft_logits(changed)[:, :-1], drafts[:, :-1], rtol=0, atol=1e-6)
    assert not torch.equal(model.draft_logits(changed)[:, -1], drafts[:, -1])
    plain = tiny_v2_config(draft=False)
    assert build_model(plain, tiny_state(plain)).draft is None
    with pytest.raises(RuntimeError, match="no draft head"):
        build_model(plain, tiny_state(plain)).draft_logits(ids)


@cuda
@pytest.mark.parametrize(
    ("length", "penalty", "wide"),
    [(1, 1.0, False), (5, 1.3, False), (33, 1.0, False), (33, 1.3, False), (40, 1.15, True)],
)
def test_a_pair_step_gives_the_logits_of_two_single_steps_bit_for_bit(length: int, penalty: float, wide: bool) -> None:
    config = _config(hidden_dim=128, mla_latent_dim=32, dense_intermediate_dim=4096) if wide else _config()
    decoder = _decoder(config, seed=3)
    assert decoder.speculative
    vocab = decoder.model.config.vocab_size
    prompt = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(length)).cuda()
    count = decoder.max_len - length - 4
    oracle, reference = _single_steps(decoder, prompt, count, penalty)
    for pattern in ([True], [False], [True, False, False, True, True]):
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, penalty)
        kept = [decoder.sample()]
        decoder._bootstrap()
        step = 0
        compared = 0
        while len(kept) < count:
            current = len(kept) - 1
            truth = oracle[len(kept)]
            decoder.pair_tokens[1].fill_(truth if pattern[step % len(pattern)] else (truth + 1) % vocab)
            decoder.emitted.zero_()
            decoder._launch_all(decoder._spec_launches)
            produced = decoder.emitted.tolist()
            new = produced[1 : 1 + produced[0]]
            assert len(new) == (2 if pattern[step % len(pattern)] else 1)
            for offset in range(len(new)):
                if current + offset < len(reference):
                    assert torch.equal(decoder.logits_pair[offset, :vocab], reference[current + offset])
                    compared += 1
            kept.extend(new)
            step += 1
        assert kept[:count] == oracle[:count]
        assert compared >= count - 2


@cuda
@pytest.mark.parametrize("cache_mode", ["full", "latent"])
@pytest.mark.parametrize("prequant", [False, True])
def test_every_way_of_quantizing_the_pair_inputs_is_bit_exact(prequant: bool, cache_mode: str, monkeypatch) -> None:
    from ivonar_inference import kernel_decoder

    for name in ("PAIR_PREQUANT_ATTENTION", "PAIR_PREQUANT_WIDE", "PAIR_PREQUANT_NORM"):
        monkeypatch.setattr(kernel_decoder, name, prequant)
    config = _config(hidden_dim=128, mla_latent_dim=32, dense_intermediate_dim=4096)
    decoder = _decoder(config, seed=6, cache_mode=cache_mode)
    assert decoder.cache_mode == cache_mode
    names = {launch.kernel.name for launch in decoder._spec_launches}
    attention = "quantize_pair_attn" if cache_mode == "full" else "quantize_pair_plain"
    assert ("gemv_pair_prequant_silu_pair" in names) == prequant and (attention in names) == prequant
    vocab = decoder.model.config.vocab_size
    prompt = torch.randint(2, vocab, (1, 35), generator=torch.Generator().manual_seed(35)).cuda()
    count = 40
    oracle, reference = _single_steps(decoder, prompt, count, 1.15)
    decoder.prefill(prompt)
    decoder.configure_sampling(1.0, 1, 1.15)
    kept = [decoder.sample()]
    decoder._bootstrap()
    step = 0
    while len(kept) < count:
        current = len(kept) - 1
        truth = oracle[len(kept)]
        decoder.pair_tokens[1] = truth if step % 3 != 1 else (truth + 1) % vocab
        decoder.emitted.zero_()
        decoder._launch_all(decoder._spec_launches)
        produced = decoder.emitted.tolist()
        new = produced[1 : 1 + produced[0]]
        for offset in range(len(new)):
            if current + offset < len(reference):
                assert torch.equal(decoder.logits_pair[offset, :vocab], reference[current + offset])
        kept.extend(new)
        step += 1
    assert kept[:count] == oracle[:count]


@cuda
@pytest.mark.parametrize("graphs", [False, True])
def test_speculative_greedy_decoding_gives_the_single_step_tokens(graphs: bool) -> None:
    decoder = _decoder(_config(), seed=5)
    assert decoder.speculative and decoder.speculation_note is None
    if graphs:
        assert decoder.capture()
        assert sorted(decoder._spec_graphs) == [(mode, steps) for mode in ("greedy", "sampled") for steps in (1, 2, 4, 8)]
        assert set(decoder._draft_graphs) == {"greedy", "sampled"}
    vocab = decoder.model.config.vocab_size
    for length, penalty in ((3, 1.0), (40, 1.15)):
        prompt = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(length)).cuda()
        count = decoder.max_len - length - 3
        oracle, _ = _single_steps(decoder, prompt, count, penalty)
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, penalty)
        produced = [decoder.sample()]
        steps = decoder.spec_steps
        while len(produced) <= count:
            produced.extend(decoder.advance_many(min(16, count + 1 - len(produced))))
        assert produced[: count + 1] == oracle
        assert decoder.spec_steps > steps
        assert decoder.host_position == length + len(produced) - 1


@cuda
def test_speculative_sampling_keeps_the_distribution_of_single_steps() -> None:
    decoder = _decoder(_config(), seed=3)
    assert decoder._sampled_launches
    prompt = torch.randint(2, 300, (1, 6), generator=torch.Generator().manual_seed(6)).cuda()
    first, top_k, penalty, trials = 17, 3, 1.3, 1500
    torch.manual_seed(2)

    def start() -> None:
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, top_k, penalty)
        decoder.token.fill_(first)
        decoder.seen[0, first] = True

    decoder.speculative = False
    single, speculative = Counter(), Counter()
    for _ in range(trials):
        start()
        single[tuple(decoder.advance_many(2)[:2])] += 1
    decoder.speculative = True
    start()
    decoder._bootstrap()
    decoder._spec_burst(1, "sampled")
    target = decoder.target_list.clone()
    count, top = int(target[0]), (target.numel() - 1) // 2
    choices, probabilities = target[1 : 1 + count].cpu(), target[1 + top : 1 + top + count].view(torch.float32).cpu()
    assert abs(float(probabilities.sum()) - 1.0) < 1e-5 and count == top_k
    for _ in range(trials):
        start()
        decoder._bootstrap()
        decoder.draft_list.copy_(target)
        decoder.pair_tokens[1] = int(choices[int(torch.multinomial(probabilities, 1))])
        decoder._spec_burst(1, "sampled")
        produced = decoder.emitted.tolist()
        assert produced[0] == 2
        assert int(decoder.position) == prompt.shape[1] + 2 and int(decoder.accepted) == 1
        speculative[tuple(produced[1:3])] += 1
    keys = set(single) | set(speculative)
    distance = 0.5 * sum(abs(single[key] - speculative[key]) / trials for key in keys)
    assert distance < 0.08, (distance, len(keys))


@cuda
def test_the_kernel_draft_head_matches_the_one_pass_reference() -> None:
    config = _config()
    state = tiny_state(config, seed=8)
    reference = build_model(config, state).eval()
    materialize_weights(reference, torch.float32)
    from ivonar_inference.kernel_decoder import KernelDecoder

    decoder = KernelDecoder(build_model(config, state).to("cuda").eval(), device="cuda", sampling=True)
    for length in (1, 32, 50):
        prompt = torch.randint(2, 300, (1, length), generator=torch.Generator().manual_seed(length))
        decoder.prefill(prompt.cuda())
        decoder.configure_sampling(1.0, 1, 1.0)
        sequence = prompt[0].tolist() + [decoder.sample()]
        decoder._bootstrap()
        for step in range(5):
            position = decoder.host_position
            expected = reference.draft_logits(torch.tensor([sequence]))[0, position - 1]
            actual = decoder.draft_logits[0].float().cpu()
            assert float((actual - expected).abs().max()) < 0.05
            assert int(actual.argmax()) == int(expected.argmax())
            if step % 2 == 0:
                decoder.pair_tokens[1].fill_(int(reference(torch.tensor([sequence]))[0, -1].argmax()))
            decoder.emitted.zero_()
            decoder._launch_all(decoder._spec_launches)
            produced = decoder.emitted.tolist()
            kept = produced[1 : 1 + produced[0]]
            assert len(kept) in (1, 2)
            decoder.host_position += len(kept)
            sequence += kept


@cuda
def test_single_steps_continue_where_speculation_stops() -> None:
    decoder = _decoder(_config(seq_len=64), seed=9)
    assert decoder.capture()
    prompt = torch.randint(2, 300, (1, 6), generator=torch.Generator().manual_seed(9)).cuda()
    count = decoder.max_len - 6
    oracle, _ = _single_steps(decoder, prompt, count - 1, 1.0)
    decoder.prefill(prompt)
    decoder.configure_sampling(1.0, 1, 1.0)
    produced = [decoder.sample()]
    produced.extend(decoder.advance_many(11))
    produced.extend(decoder.advance() for _ in range(3))
    produced.extend(decoder.advance_many(9))
    while len(produced) < count:
        produced.extend(decoder.advance_many(count - len(produced)))
    assert produced[:count] == oracle
    assert decoder.host_position == decoder.max_len - 1


@cuda
def test_speculation_needs_a_draft_head_and_the_option_and_switches_between_greedy_and_sampling() -> None:
    plain = _decoder(tiny_v2_config(hidden_dim=64, mla_latent_dim=24, draft=False), seed=1)
    assert not plain.speculative
    off = _decoder(_config(), seed=1, speculative=False)
    assert not off.speculative
    decoder = _decoder(_config(), seed=1)
    assert decoder.speculative
    prompt = torch.randint(2, 300, (1, 4), generator=torch.Generator().manual_seed(1)).cuda()
    for top_k in (4, 1, 4):
        decoder.prefill(prompt)
        decoder.configure_sampling(0.7, top_k, 1.1)
        decoder.sample()
        steps = decoder.spec_steps
        produced = decoder.advance_many(6)
        assert len(produced) >= 6 and all(0 <= token < 300 for token in produced)
        assert decoder.spec_steps > steps
        assert decoder._spec_mode == ("greedy" if top_k == 1 else "sampled")
    produced.append(decoder.advance())
    assert not decoder._spec_live


def _cpu_decoder(config: ModelConfig, seed: int, **options):
    CpuDecoder = pytest.importorskip("ivonar_inference.cpu_decoder").CpuDecoder
    model = build_model(config, tiny_state(config, seed=seed)).eval()
    materialize_weights(model, torch.float32)
    decoder = CpuDecoder(model, sampling=True, **options)
    decoder.self_check()
    return decoder


@pytest.mark.parametrize(("length", "penalty"), [(1, 1.0), (70, 1.3)])
def test_the_numba_pair_step_gives_the_logits_of_two_single_steps_bit_for_bit(length: int, penalty: float) -> None:
    decoder = _cpu_decoder(_config(seq_len=110, hidden_dim=128, mla_latent_dim=32, dense_intermediate_dim=640), seed=4)
    assert decoder.speculative and decoder.speculation_note is None
    vocab = decoder.model.config.vocab_size
    prompt = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(length))
    count = decoder.max_len - length - 3
    oracle, reference = _single_steps(decoder, prompt, count, penalty)
    for pattern in ([True], [False], [True, False, False, True, True]):
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, penalty)
        kept = [decoder.sample()]
        decoder._bootstrap()
        step = 0
        while len(kept) < count:
            current = len(kept) - 1
            truth = oracle[len(kept)]
            decoder.pair_tokens[1] = truth if pattern[step % len(pattern)] else (truth + 1) % vocab
            new = decoder._speculate(1)
            assert len(new) == (2 if pattern[step % len(pattern)] else 1)
            for offset in range(len(new)):
                if current + offset < len(reference):
                    assert torch.equal(torch.from_numpy(decoder.pair_logits[offset]), reference[current + offset])
            kept.extend(new)
            step += 1
        assert kept[:count] == oracle[:count]


def test_numba_speculation_gives_the_single_step_tokens_and_the_reference_drafts() -> None:
    config = _config(seq_len=150)
    state = tiny_state(config, seed=8)
    reference = build_model(config, state).eval()
    materialize_weights(reference, torch.float32)
    decoder = _cpu_decoder(config, seed=8)
    for length in (1, 64, 65):
        prompt = torch.randint(2, 300, (1, length), generator=torch.Generator().manual_seed(length))
        count = 40
        oracle, _ = _single_steps(decoder, prompt, count, 1.15)
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, 1.15)
        produced = [decoder.sample()]
        while len(produced) <= count:
            produced.extend(decoder.advance_many(count + 1 - len(produced)))
        assert produced[: count + 1] == oracle
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, 1.0)
        sequence = prompt[0].tolist() + [decoder.sample()]
        decoder._bootstrap()
        for _ in range(4):
            expected = reference.draft_logits(torch.tensor([sequence]))[0, decoder.host_position - 1]
            assert float((torch.from_numpy(decoder.draft_logits) - expected).abs().max()) < 1e-3
            sequence += decoder._speculate(1)
    assert decoder.spec_steps > 0
    produced.extend(decoder.advance() for _ in range(2))
    assert not decoder._spec_live


@cuda
def test_the_engine_gives_the_same_greedy_answer_with_and_without_the_draft_head(tmp_path: Path) -> None:
    tokenizer_file = tiny_tokenizer_file(tmp_path / "tokenizer.json")
    config = tiny_v2_config(vocab_size=266, hidden_dim=64, mla_latent_dim=24, seq_len=96, base_context=96, final_context=96)
    model_file = _write_checkpoint(
        tmp_path / "packed_inference_checkpoint.pt",
        config,
        tokenizer_file_sha256(tokenizer_file),
        model_state=tiny_state(config, seed=3),
    )
    engine = Engine.load(model_file, device="cuda")
    assert engine.info.speculative and engine.info.graph
    plain = Engine.load(model_file, device="cuda", speculative=False)
    assert not plain.info.speculative
    settings = GenerationSettings(max_tokens=40, temperature=1.0, top_k=1, repetition_penalty=1.15)
    for question in ("hi", "tell me more"):
        messages = [{"role": "user", "content": question}]
        answer = "".join(engine.stream(messages, settings))
        assert answer and answer == "".join(plain.stream(messages, settings))
    assert engine.decoder.spec_steps > 0
    assert plain.decoder.spec_steps == 0
