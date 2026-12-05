from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ivonar_inference.cli import main as cli_main
from ivonar_inference.config import ModelConfig
from ivonar_inference.decoder import CACHE_MODES, build_decoder
from ivonar_inference.engine import Engine, GenerationSettings
from ivonar_inference.loader import build_model, materialize_weights
from ivonar_inference.tokenizer import tokenizer_file_sha256
from conftest import CONTRACT, tiny_config, tiny_state, tiny_tokenizer_file, tiny_v2_config
from test_model import _write_checkpoint

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the latent cache runs on the ternary kernels")
tensor_cores = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="the MMA attention needs compute capability 8.0",
)
KERNELS = [
    pytest.param((True, True), marks=tensor_cores, id="mma"),
    pytest.param((False, True), marks=tensor_cores, id="simt-mma-prefill"),
    pytest.param((False, False), id="simt"),
]


@pytest.fixture
def kernel(request, monkeypatch) -> bool:
    from ivonar_inference import kernel_decoder

    decode, prefill = request.param
    monkeypatch.setattr(kernel_decoder, "LATENT_TENSOR_CORES", decode)
    monkeypatch.setattr(kernel_decoder, "LATENT_PREFILL_TENSOR_CORES", prefill)
    return decode


def _config(seq_len: int = 96, **overrides) -> ModelConfig:
    options = dict(hidden_dim=64, mla_latent_dim=32, seq_len=seq_len, base_context=seq_len, final_context=seq_len)
    return tiny_v2_config(**{**options, **overrides})


def _v1_config(seq_len: int = 96) -> ModelConfig:
    return ModelConfig.from_payload(
        {
            **CONTRACT,
            "name": "TINY",
            "vocab_size": 300,
            "seq_len": seq_len,
            "hidden_dim": 64,
            "num_layers": 3,
            "num_heads": 4,
            "state_dim": 3,
            "layer_types": ["mamba", "mamba", "mla"],
            "dense_intermediate_dim": 96,
            "mla_latent_dim": 48,
            "base_context": seq_len,
            "final_context": seq_len,
            "num_experts": 0,
        }
    )


CONFIGS = {
    "shared_keys": lambda seq_len=96: _config(seq_len),
    "key_per_head": _v1_config,
    "wide": lambda seq_len=96: _config(seq_len, hidden_dim=128, mla_latent_dim=64, dense_intermediate_dim=4096),
}
LATENT8_CONFIGS = {
    "wide": CONFIGS["wide"],
    "rope32_shared": lambda seq_len=96: _config(
        seq_len, hidden_dim=128, num_heads=2, rope_keys=1, mla_latent_dim=64, dense_intermediate_dim=256
    ),
}
MODE_CASES = [pytest.param("latent", name, id=f"latent-{name}") for name in sorted(CONFIGS)] + [
    pytest.param("latent8", name, id=f"latent8-{name}") for name in sorted(LATENT8_CONFIGS)
]
PAIR_CASES = [
    pytest.param("latent", "shared_keys", id="latent-shared_keys"),
    pytest.param("latent", "wide", id="latent-wide"),
    pytest.param("latent8", "wide", id="latent8-wide"),
    pytest.param("latent8", "rope32_shared", id="latent8-rope32_shared"),
]


def _mode_config(mode: str, name: str, seq_len: int = 96) -> ModelConfig:
    return (LATENT8_CONFIGS if mode == "latent8" else CONFIGS)[name](seq_len)


def _cached_keys(decoder, index: int) -> torch.Tensor:
    caches = decoder.attention_caches[index]
    keys = caches[1].double()
    if len(caches) == 4:
        keys = keys * caches[3].double().repeat_interleave(decoder.key_group, dim=1)
    return keys


LATENT8_MARGIN = 1.5


def _decoder(config: ModelConfig, seed: int, cache_mode: str = "latent", **options):
    from ivonar_inference.kernel_decoder import KernelDecoder

    from ivonar_inference import kernel_decoder

    model = build_model(config, tiny_state(config, seed=seed)).to("cuda").eval()
    decoder = KernelDecoder(model, device="cuda", sampling=True, cache_mode=cache_mode, **options)
    assert decoder.cache_mode == cache_mode, decoder.cache_note
    if cache_mode in ("latent", "latent8"):
        assert decoder.latent_kernel == ("tensor cores" if kernel_decoder.LATENT_TENSOR_CORES else "cuda cores")
        mma = kernel_decoder.LATENT_PREFILL_TENSOR_CORES and torch.cuda.get_device_capability() >= (8, 0)
        assert decoder.latent_prefill_kernel == ("tensor cores" if mma else "cuda cores")
    return decoder


def _last_attention(decoder) -> int:
    blocks = decoder.model.blocks
    index = len(blocks) - 1
    assert blocks[index].mixer_type == "mla", "the reference reads the last block's inputs"
    return index


@torch.no_grad()
def _reference_attention(decoder, index: int, qlk: torch.Tensor, position: int) -> torch.Tensor:
    mixer = decoder.model.blocks[index].mixer if index < len(decoder.model.blocks) else decoder.model.draft.block.mixer
    heads, head_dim, nope, rope = mixer.num_heads, mixer.head_dim, mixer.nope_dim, mixer.rope_dim
    hidden = mixer.hidden_dim
    codes, _, steps = decoder.attention_caches[index][:3]
    keys = _cached_keys(decoder, index)
    count = position + 1
    latent = codes[:count].double() * steps[:count].double()[:, None]
    k_up = mixer.k_nope_up_proj.unpacked_weight(torch.float64, "cuda")
    v_up = mixer.v_up_proj.unpacked_weight(torch.float64, "cuda")
    k_bias = mixer.k_nope_up_proj.bias.double().cuda()
    v_bias = mixer.v_up_proj.bias.double().cuda()
    k_nope = (latent @ k_up.T + k_bias).view(count, heads, nope)
    values = (latent @ v_up.T + v_bias).view(count, heads, head_dim)
    k_rope = mixer.rope_keys_per_head(keys[:count].double().view(count, mixer.rope_keys, rope))
    q = qlk[:hidden].double().view(heads, head_dim)
    rotation = decoder.rope_tables[index][position, nope // 2 :].to(torch.complex128)
    q_rope = torch.view_as_real(torch.view_as_complex(q[:, nope:].contiguous().view(heads, -1, 2)) * rotation).flatten(-2)
    scores = (torch.einsum("hd,thd->ht", q[:, :nope], k_nope) + torch.einsum("hd,thd->ht", q_rope, k_rope)) / math.sqrt(
        head_dim
    )
    return torch.einsum("ht,thd->hd", torch.softmax(scores, dim=-1), values).reshape(hidden)


def _quantized_latent(latent: torch.Tensor) -> tuple[torch.Tensor, float]:
    values = latent.float().cpu().numpy()
    scale = max(np.float32(np.abs(values).max()) / np.float32(127.0), np.float32(1e-5))
    return torch.from_numpy(np.rint(values / scale).astype(np.int8)).to(latent.device), float(scale)


@cuda
@pytest.mark.parametrize("kernel", KERNELS, indirect=True)
@pytest.mark.parametrize(("mode", "name"), MODE_CASES)
def test_latent_kernels_match_the_float64_reference_in_steps_and_prompt_tiles(mode: str, name: str, kernel: bool) -> None:
    from ivonar_inference.kernel_decoder import LATENT8_GROUP

    config = _mode_config(mode, name)
    decoder = _decoder(config, seed=4, cache_mode=mode)
    index = _last_attention(decoder)
    mixer = decoder.model.blocks[index].mixer
    hidden = mixer.hidden_dim
    prompt = torch.randint(2, 300, (1, 30), generator=torch.Generator().manual_seed(4)).cuda()
    decoder.prefill(prompt)
    tile_index = decoder.draft_index if decoder._draft_prefill else index
    for row in (0, 13, 29):
        expected = _reference_attention(decoder, tile_index, decoder.mixer_in_tile[row], row)
        torch.testing.assert_close(decoder.attn_out_tile[row].double(), expected, rtol=2e-5, atol=2e-6)
    token = int(decoder.logits.argmax())
    for _ in range(40):
        decoder.step(torch.tensor([token], device="cuda"))
        token = int(decoder.logits.argmax())
        position = int(decoder.position) - 1
        qlk = decoder.mixer_in
        codes, keys, steps = decoder.attention_caches[index][:3]
        expected_codes, expected_scale = _quantized_latent(qlk[hidden : hidden + mixer.latent_dim])
        assert torch.equal(codes[position], expected_codes)
        assert float(steps[position]) == float(expected_scale)
        raw = qlk[hidden + mixer.latent_dim : hidden + mixer.latent_dim + mixer.rope_keys * mixer.rope_dim]
        rotation = decoder.rope_tables[index][position, mixer.nope_dim // 2 :]
        rotated = torch.view_as_real(torch.view_as_complex(raw.view(mixer.rope_keys, -1, 2).contiguous()) * rotation)
        if mode == "latent8":
            groups = rotated.flatten().view(-1, LATENT8_GROUP)
            scales = (groups.abs().amax(dim=1) / 127).clamp_min(1e-5).half()
            torch.testing.assert_close(decoder.attention_caches[index][3][position], scales, rtol=1e-3, atol=0)
            assert int(keys[position].abs().max()) <= 127
            error = (_cached_keys(decoder, index)[position].view(-1, LATENT8_GROUP) - groups.double()).abs()
            assert bool((error <= 0.5 * scales.double()[:, None] * 1.01 + 1e-6).all())
        else:
            torch.testing.assert_close(keys[position].float(), rotated.flatten().half().float(), rtol=1e-3, atol=1e-6)
        expected = _reference_attention(decoder, index, qlk, position)
        torch.testing.assert_close(decoder.attn_out.double(), expected, rtol=2e-5, atol=2e-6)


@torch.no_grad()
def _greedy(decoder, prompt: torch.Tensor, count: int) -> tuple[list[int], torch.Tensor]:
    logits = [decoder.prefill(prompt)[0].clone()]
    tokens = [int(logits[0].argmax())]
    for _ in range(count - 1):
        logits.append(decoder.step(torch.tensor([tokens[-1]], device="cuda"))[0].clone())
        tokens.append(int(logits[-1].argmax()))
    return tokens, torch.stack(logits)


@torch.no_grad()
def _forced(decoder, prompt: torch.Tensor, tokens: list[int]) -> torch.Tensor:
    logits = [decoder.prefill(prompt)[0].clone()]
    for token in tokens[:-1]:
        logits.append(decoder.step(torch.tensor([token], device="cuda"))[0].clone())
    return torch.stack(logits)


@cuda
@pytest.mark.parametrize("kernel", KERNELS, indirect=True)
@pytest.mark.parametrize(("mode", "name"), MODE_CASES)
def test_latent_and_full_caches_agree_across_tiles_growth_and_graphs(mode: str, name: str, kernel: bool, monkeypatch) -> None:
    from ivonar_inference import kernel_decoder

    config = _mode_config(mode, name, 160)
    full = _decoder(config, seed=7, cache_mode="full")
    monkeypatch.setattr(kernel_decoder, "INITIAL_CACHE_ROWS", 8)
    latent = _decoder(config, seed=7, cache_mode=mode)
    assert latent.cache_rows == 8
    assert full.capture() and latent.capture()
    forward = build_model(config, tiny_state(config, seed=7)).eval()
    materialize_weights(forward, torch.float32)
    errors = {"full": [], "latent": [], "between": []}
    agreement = []
    same_greedy = 0
    for length in (1, 31, 33, 70):
        prompt = torch.randint(2, 300, (1, length), generator=torch.Generator().manual_seed(length)).cuda()
        count = 150 - length
        reference_tokens, full_logits = _greedy(full, prompt, count)
        latent_logits = _forced(latent, prompt, reference_tokens)
        ids = torch.cat((prompt[0].cpu(), torch.tensor(reference_tokens[:-1]))).view(1, -1)
        expected = forward(ids)[0, length - 1 :].float()
        scale = float(expected.abs().mean())
        for key, (first, second) in {
            "full": (full_logits, expected), "latent": (latent_logits, expected), "between": (latent_logits, full_logits),
        }.items():
            errors[key].append(float((first.cpu() - second.cpu()).abs().mean()) / scale)
        assert float((latent_logits - full_logits).abs().max()) / scale < 0.35
        agreement.append(float((latent_logits.argmax(-1) == full_logits.argmax(-1)).float().mean()))
        latent_tokens, _ = _greedy(latent, prompt, count)
        same_greedy += latent_tokens == reference_tokens
    assert latent.cache_rows == latent.max_len
    margin = 1.1 if mode == "latent" else LATENT8_MARGIN
    assert sum(errors["latent"]) <= margin * sum(errors["full"]) + 1e-4, errors
    assert max(errors["between"]) < 0.03, errors
    assert min(agreement) >= 0.97, agreement
    assert same_greedy >= 2


@cuda
@pytest.mark.parametrize("kernel", KERNELS, indirect=True)
@pytest.mark.parametrize(("mode", "name"), PAIR_CASES)
@pytest.mark.parametrize("prequant", [False, True])
def test_a_latent_pair_step_gives_the_logits_of_two_single_steps_bit_for_bit(
    mode: str, name: str, prequant: bool, kernel: bool, monkeypatch
) -> None:
    from ivonar_inference import kernel_decoder

    for flag in ("PAIR_PREQUANT_ATTENTION", "PAIR_PREQUANT_WIDE", "PAIR_PREQUANT_NORM"):
        monkeypatch.setattr(kernel_decoder, flag, prequant)
    decoder = _decoder(_mode_config(mode, name), seed=3, cache_mode=mode)
    assert decoder.speculative
    vocab = decoder.model.config.vocab_size
    for length in (5, 33):
        prompt = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(length)).cuda()
        count = decoder.max_len - length - 4
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, 1.15)
        oracle = [decoder.sample()]
        reference = []
        for _ in range(count):
            oracle.append(decoder.advance())
            reference.append(decoder.logits[0].clone())
        for pattern in ([True], [False], [True, False, False, True, True]):
            decoder.prefill(prompt)
            decoder.configure_sampling(1.0, 1, 1.15)
            kept = [decoder.sample()]
            decoder._bootstrap()
            step = 0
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
                kept.extend(new)
                step += 1
            assert kept[:count] == oracle[:count]


@cuda
@pytest.mark.parametrize("kernel", KERNELS, indirect=True)
@pytest.mark.parametrize("rows", [8, 4096])
@pytest.mark.parametrize("mode", ["latent", "latent8"])
def test_latent_speculative_greedy_gives_the_single_step_tokens_with_graphs(
    mode: str, rows: int, kernel: bool, monkeypatch
) -> None:
    from ivonar_inference import kernel_decoder

    monkeypatch.setattr(kernel_decoder, "INITIAL_CACHE_ROWS", rows)
    config = _config(seq_len=128) if mode == "latent" else LATENT8_CONFIGS["rope32_shared"](128)
    decoder = _decoder(config, seed=5, cache_mode=mode)
    assert decoder.speculative and decoder.speculation_note is None
    assert decoder.capture()
    bursts = [steps for steps in (1, 2, 4, 8) if 2 * steps + 2 <= min(rows, decoder.max_len)]
    assert sorted(decoder._spec_graphs) == [(mode, steps) for mode in ("greedy", "sampled") for steps in bursts]
    vocab = decoder.model.config.vocab_size
    for length, penalty in ((3, 1.0), (40, 1.15)):
        prompt = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(length)).cuda()
        count = decoder.max_len - length - 3
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, penalty)
        oracle = [decoder.sample(), *[decoder.advance() for _ in range(count)]]
        decoder.prefill(prompt)
        decoder.configure_sampling(1.0, 1, penalty)
        produced = [decoder.sample()]
        steps = decoder.spec_steps
        while len(produced) <= count:
            produced.extend(decoder.advance_many(min(16, count + 1 - len(produced))))
        assert produced[: count + 1] == oracle
        assert decoder.spec_steps > steps


@cuda
@pytest.mark.parametrize("kernel", KERNELS, indirect=True)
@pytest.mark.parametrize("mode", ["latent", "latent8"])
def test_growing_latent_caches_keep_every_logit_bit_for_bit(mode: str, kernel: bool, monkeypatch) -> None:
    from ivonar_inference import kernel_decoder

    prompt = torch.randint(2, 300, (1, 5), generator=torch.Generator().manual_seed(7)).cuda()
    runs = []
    for rows in (160, 8):
        monkeypatch.setattr(kernel_decoder, "INITIAL_CACHE_ROWS", rows)
        config = _config(seq_len=160) if mode == "latent" else LATENT8_CONFIGS["wide"](160)
        decoder = _decoder(config, seed=2, cache_mode=mode)
        assert decoder.capture()
        decoder.prefill(prompt)
        decoder.configure_sampling(temperature=1.0, top_k=1, repetition_penalty=1.0)
        decoder.speculative = False
        tokens = [decoder.sample(), *decoder.advance_many(100), *[decoder.advance() for _ in range(3)]]
        assert decoder.cache_rows == (160 if rows == 160 else 128)
        runs.append((tokens, decoder.logits.clone()))
    assert runs[0][0] == runs[1][0]
    assert torch.equal(runs[0][1], runs[1][1])


@cuda
@pytest.mark.parametrize("kernel", KERNELS, indirect=True)
def test_the_latent_cache_keeps_fewer_bytes_per_token_on_minis_shape(kernel: bool) -> None:
    from ivonar_inference.kernel_decoder import KernelDecoder

    config = ModelConfig.from_payload(
        {
            **CONTRACT,
            "architecture_version": 2,
            "name": "MINI",
            "vocab_size": 512,
            "seq_len": 64,
            "hidden_dim": 1536,
            "num_layers": 2,
            "num_heads": 24,
            "state_dim": 16,
            "layer_types": ["mamba", "mla"],
            "dense_intermediate_dim": 256,
            "mla_latent_dim": 384,
            "mla_rope_keys": 8,
            "mtp_depth": 0,
            "base_context": 64,
            "final_context": 64,
            "num_experts": 0,
        }
    )
    model = build_model(config, tiny_state(config, seed=1)).to("cuda").eval()
    sizes = {}
    for mode in CACHE_MODES:
        decoder = KernelDecoder(model, device="cuda", cache_mode=mode)
        assert decoder.cache_mode == mode
        sizes[mode] = decoder.kv_bytes_per_token
        decoder.self_check()
    assert sizes == {"full": 2 * 1536 * 2, "latent": 384 + 4 + 8 * 32 * 2, "latent8": 384 + 4 + 8 * 32 + 8 * 4 * 2}


@cuda
def test_shapes_the_latent_kernels_do_not_fit_keep_full_caches_and_say_why() -> None:
    from ivonar_inference.kernel_decoder import KernelDecoder

    model = build_model(tiny_config(), tiny_state(tiny_config(), seed=1)).to("cuda").eval()
    decoder = KernelDecoder(model, device="cuda", cache_mode="latent")
    assert decoder.cache_mode == "full"
    assert "latent width 8 is not a multiple of 16" in decoder.cache_note
    served, backend, note = build_decoder(model, "cuda", cache_mode="latent")
    assert backend == "ternary" and note is None and served.cache_mode == "full"
    assert "latent cache does not fit" in served.cache_note
    with pytest.raises(ValueError, match="cache_mode"):
        build_decoder(model, "cuda", cache_mode="compressed")


@cuda
def test_rotary_keys_the_int8_codes_do_not_fit_stay_float16_and_say_why() -> None:
    from ivonar_inference.kernel_decoder import KernelDecoder, latent8_problem

    config = _config()
    model = build_model(config, tiny_state(config, seed=1)).to("cuda").eval()
    decoder = KernelDecoder(model, device="cuda", sampling=True, cache_mode="latent8")
    assert decoder.cache_mode == "latent"
    assert "rotary width 8 is not a multiple of 16" in decoder.cache_note
    assert latent8_problem(32) is None and latent8_problem(32, 16) is None and latent8_problem(32, 32) is None
    assert "groups of 8 or a multiple of 16" in latent8_problem(32, 4)


@cuda
def test_the_engine_and_the_command_line_take_the_cache_mode(tmp_path: Path) -> None:
    tokenizer_file = tiny_tokenizer_file(tmp_path / "tokenizer.json")
    config = _config(vocab_size=266, num_heads=2)
    model_file = _write_checkpoint(
        tmp_path / "packed_inference_checkpoint.pt",
        config,
        tokenizer_file_sha256(tokenizer_file),
        model_state=tiny_state(config, seed=3),
    )
    settings = GenerationSettings(max_tokens=40, temperature=1.0, top_k=1, repetition_penalty=1.15)
    messages = [{"role": "user", "content": "hi"}]
    answers = {}
    for mode in CACHE_MODES:
        engine = Engine.load(model_file, device="cuda", cache_mode=mode)
        assert engine.info.cache_mode == mode and engine.info.graph and engine.info.speculative
        assert engine.info.kv_bytes_per_token == engine.decoder.kv_bytes_per_token
        answers[mode] = "".join(engine.stream(messages, settings))
        plain = Engine.load(model_file, device="cuda", cache_mode=mode, speculative=False)
        assert "".join(plain.stream(messages, settings)) == answers[mode]
    assert answers["latent"] and answers["latent8"]
    assert cli_main(["verify", "--model", str(model_file), "--device", "cuda", "--cache-mode", "latent"]) in (0, 1)
    assert cli_main(["verify", "--model", str(model_file), "--device", "cuda", "--cache-mode", "latent8"]) in (0, 1)
