from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ivonar_inference.config import ModelConfig
from ivonar_inference.decoder import StaticDecoder
from ivonar_inference.engine import MINI_DEFAULTS, Engine, GenerationSettings
from ivonar_inference.loader import build_model, load_model, materialize_weights
from ivonar_inference.tokenizer import tokenizer_file_sha256
from ivonar_inference.verify import check_decoder
from conftest import CONTRACT, tiny_config, tiny_state, tiny_tokenizer_file, tiny_v2_config
from test_model import _write_checkpoint

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="ternary kernels need a GPU")


def _payload(**overrides) -> dict:
    return {
        **CONTRACT,
        "architecture_version": 2,
        "vocab_size": 10,
        "seq_len": 4,
        "hidden_dim": 8,
        "num_layers": 1,
        "num_heads": 4,
        "state_dim": 1,
        **overrides,
    }


def test_config_reads_the_version_2_fields() -> None:
    config = tiny_v2_config()
    assert config.architecture_version == 2
    assert config.rope_keys == 2
    assert config.draft_depth == 1
    shared_off = ModelConfig.from_payload(_payload(mla_rope_keys=0, mtp_depth=0))
    assert shared_off.rope_keys == 4 and shared_off.draft_depth == 0
    first = tiny_config()
    assert first.architecture_version == 1 and first.rope_keys == first.num_heads and first.draft_depth == 0
    with pytest.raises(ValueError, match="mla_rope_keys"):
        ModelConfig.from_payload(_payload(mla_rope_keys=3))
    with pytest.raises(ValueError, match="mtp_depth"):
        ModelConfig.from_payload(_payload(mtp_depth=2))
    for version in (0, 3, "2", True):
        with pytest.raises(ValueError, match="architecture_version"):
            ModelConfig.from_payload(_payload(architecture_version=version))


def test_version_2_state_loads_and_the_draft_head_is_checked_and_kept() -> None:
    config = tiny_v2_config()
    state = tiny_state(config)
    assert any(key.startswith("mtp.") for key in state)
    model = build_model(config, state)
    assert len(model.blocks) == config.num_layers
    assert model.draft is not None
    assert model.draft.block.mixer.rope_keys == 2
    assert model.draft.combine.in_features == 2 * config.hidden_dim
    attention = model.blocks[1].mixer
    assert attention.rope_keys == 2 and attention.rope_group == 2
    assert attention.k_rope_proj.out_features == 2 * attention.rope_dim

    without_draft = {key: value for key, value in state.items() if not key.startswith("mtp.")}
    with pytest.raises(RuntimeError, match="no mtp entries"):
        build_model(config, without_draft)
    with pytest.raises(RuntimeError, match="does not name"):
        build_model(replace(config, draft_depth=0), state)
    assert build_model(replace(config, draft_depth=0), without_draft).draft is None

    broken = dict(state)
    broken["mtp.hidden_norm.weight"] = torch.ones(config.hidden_dim + 1)
    with pytest.raises(RuntimeError, match="mtp.hidden_norm.weight"):
        build_model(config, broken)
    incomplete = dict(state)
    del incomplete["mtp.block.ffn.down_proj.weight_scales"]
    with pytest.raises(RuntimeError, match="missing mtp.block.ffn.down_proj.weight_scales"):
        build_model(config, incomplete)
    stray = dict(state)
    stray["mtp.extra"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="does not use"):
        build_model(config, stray)


def _expanded_rope_state(config: ModelConfig, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    group = config.num_heads // config.rope_keys
    expanded = dict(state)
    for key, value in state.items():
        if ".k_rope_proj." not in key:
            continue
        rows = value.shape[0] // config.rope_keys
        blocks = value.reshape(config.rope_keys, rows, *value.shape[1:])
        expanded[key] = blocks.repeat_interleave(group, dim=0).reshape(config.num_heads * rows, *value.shape[1:])
    return expanded


@torch.no_grad()
def test_shared_rotary_keys_equal_per_head_keys_copied_to_their_group() -> None:
    config = tiny_v2_config(rope_keys=2)
    state = tiny_state(config, seed=4)
    shared = build_model(config, state).eval()
    per_head_config = replace(config, rope_keys=config.num_heads)
    per_head = build_model(per_head_config, _expanded_rope_state(config, state)).eval()
    for model in (shared, per_head):
        materialize_weights(model, torch.float32)
    ids = torch.randint(2, 300, (1, 24), generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(shared(ids), per_head(ids), rtol=0, atol=1e-5)
    _, shared_states = shared.prefill(ids)
    _, per_head_states = per_head.prefill(ids)
    torch.testing.assert_close(shared_states[1]["k_rope"], per_head_states[1]["k_rope"], rtol=0, atol=1e-6)
    assert shared_states[1]["k_rope"].shape == (1, 24, config.num_heads, shared.blocks[1].mixer.rope_dim)

    swapped = dict(state)
    for key in [key for key in state if key.startswith("blocks.1.mixer.k_rope_proj.")]:
        value = state[key]
        swapped[key] = value.reshape(2, -1, *value.shape[1:]).flip(0).reshape(value.shape)
    other = build_model(config, swapped).eval()
    materialize_weights(other, torch.float32)
    assert not torch.allclose(other(ids), shared(ids), atol=1e-4)


def _v2_model(seed: int, device: str, rope_keys: int = 2, **overrides):
    config = tiny_v2_config(rope_keys=rope_keys, **overrides)
    state = tiny_state(config, seed=seed)
    reference = build_model(config, state).eval()
    materialize_weights(reference, torch.float32)
    served = build_model(config, state).to(device).eval()
    materialize_weights(served, torch.float16 if device == "cuda" else torch.float32)
    return reference, served


@pytest.mark.parametrize("rope_keys", [1, 2, 4])
def test_torch_decoder_matches_the_one_pass_forward_with_shared_keys(rope_keys: int) -> None:
    reference, served = _v2_model(seed=11, device="cpu", rope_keys=rope_keys)
    ids = torch.randint(2, 300, (26,), generator=torch.Generator().manual_seed(11)).tolist()
    result = check_decoder(reference, StaticDecoder(served, max_len=32, device="cpu"), ids, split=9)
    assert result.max_abs_diff < 1e-3
    assert result.top1_agreement == 1.0


@pytest.mark.parametrize("rope_keys", [1, 2])
def test_numba_decoder_matches_the_torch_decoder_with_shared_keys(rope_keys: int) -> None:
    CpuDecoder = pytest.importorskip("ivonar_inference.cpu_decoder").CpuDecoder
    reference, served = _v2_model(seed=12, device="cpu", rope_keys=rope_keys)
    ids = torch.randint(2, 300, (26,), generator=torch.Generator().manual_seed(12)).tolist()
    exact = check_decoder(reference, StaticDecoder(served, max_len=32, device="cpu"), ids, split=9)
    numba = check_decoder(reference, CpuDecoder(served, max_len=32), ids, split=9)
    assert numba.max_abs_diff < 0.05
    assert numba.mean_abs_diff <= 3 * exact.mean_abs_diff + 5e-3
    assert numba.top1_agreement >= 0.9


@cuda
@pytest.mark.parametrize("rope_keys", [1, 2, 4])
def test_kernel_decoder_matches_the_one_pass_forward_with_shared_keys(rope_keys: int) -> None:
    from ivonar_inference.kernel_decoder import KernelDecoder

    reference, served = _v2_model(seed=13, device="cuda", rope_keys=rope_keys, hidden_dim=64, mla_latent_dim=24)
    ids = torch.randint(2, 300, (30,), generator=torch.Generator().manual_seed(13)).tolist()
    for split in (1, 9):
        decoder = KernelDecoder(served, max_len=32, device="cuda")
        assert decoder.tile_prefill
        kernel = check_decoder(reference, decoder, ids, split=split)
        torch_check = check_decoder(reference, StaticDecoder(served, max_len=32, device="cuda"), ids, split=split)
        assert kernel.max_abs_diff < 0.05
        assert kernel.mean_abs_diff <= 3 * torch_check.mean_abs_diff + 2e-3
        assert kernel.top1_agreement >= 0.9


@cuda
def test_wide_feed_forward_runs_the_tile_prefill_and_the_kernel_steps() -> None:
    from ivonar_inference.decoder import build_decoder
    from ivonar_inference.kernel_decoder import KernelDecoder

    reference, served = _v2_model(
        seed=14, device="cuda", hidden_dim=64, mla_latent_dim=24, dense_intermediate_dim=11008
    )
    decoder, backend, note = build_decoder(served, "cuda")
    assert backend == "ternary" and isinstance(decoder, KernelDecoder)
    assert decoder.tile_prefill
    assert note is None
    ids = torch.randint(2, 300, (30,), generator=torch.Generator().manual_seed(14)).tolist()
    kernel = check_decoder(reference, decoder, ids, split=9)
    torch_check = check_decoder(reference, StaticDecoder(served, max_len=32, device="cuda"), ids, split=9)
    assert kernel.mean_abs_diff <= 3 * torch_check.mean_abs_diff + 2e-3
    assert kernel.top1_agreement >= 0.9
    assert decoder.capture() is True
    assert check_decoder(reference, decoder, ids, split=9).decoder_log_prob == kernel.decoder_log_prob


def _decoders() -> list:
    kinds = [pytest.param("torch-cpu", id="torch-cpu")]
    try:
        import ivonar_inference.cpu_decoder

        kinds.append(pytest.param("numba", id="numba"))
    except ImportError:
        pass
    kinds.append(pytest.param("torch-cuda", id="torch-cuda", marks=cuda))
    kinds.append(pytest.param("kernels", id="kernels", marks=cuda))
    return kinds


def _decode(kind: str, config: ModelConfig, state: dict[str, torch.Tensor], ids: torch.Tensor) -> torch.Tensor:
    device = "cuda" if kind in {"torch-cuda", "kernels"} else "cpu"
    model = build_model(config, state).to(device).eval()
    materialize_weights(model, torch.float16 if device == "cuda" else torch.float32)
    if kind == "kernels":
        from ivonar_inference.kernel_decoder import KernelDecoder

        decoder = KernelDecoder(model, max_len=32, device=device)
    elif kind == "numba":
        from ivonar_inference.cpu_decoder import CpuDecoder

        decoder = CpuDecoder(model, max_len=32)
    else:
        decoder = StaticDecoder(model, max_len=32, device=device)
    logits = [decoder.prefill(ids[:, :9].to(device))[0].float().cpu().clone()]
    for index in range(9, ids.shape[1]):
        logits.append(decoder.step(ids[:, index].to(device))[0].float().cpu().clone())
    return torch.stack(logits)


@torch.no_grad()
@pytest.mark.parametrize("kind", _decoders())
def test_every_decoder_reads_each_head_its_group_key(kind: str) -> None:
    config = tiny_v2_config(rope_keys=2, hidden_dim=64, mla_latent_dim=24)
    state = tiny_state(config, seed=13)
    ids = torch.randint(2, 300, (1, 30), generator=torch.Generator().manual_seed(13))
    shared = _decode(kind, config, state, ids)
    per_head = _decode(kind, replace(config, rope_keys=config.num_heads), _expanded_rope_state(config, state), ids)
    assert bool(torch.isfinite(shared).all())
    torch.testing.assert_close(shared, per_head, rtol=0, atol=1e-5)


def _v2_checkpoint(tmp_path: Path) -> Path:
    tokenizer_file = tiny_tokenizer_file(tmp_path / "tokenizer.json")
    config = tiny_v2_config(vocab_size=266)
    return _write_checkpoint(
        tmp_path / "packed_inference_checkpoint.pt", config, tokenizer_file_sha256(tokenizer_file), lineup="mini"
    )


def test_a_version_2_file_loads_and_serves_on_the_cpu(tmp_path: Path) -> None:
    model_file = _v2_checkpoint(tmp_path)
    loaded = load_model(model_file)
    assert loaded.config.architecture_version == 2
    assert loaded.config.rope_keys == 2 and loaded.config.draft_depth == 1
    assert loaded.lineup == "mini"
    for kernels in (True, False):
        engine = Engine.load(model_file, device="cpu", kernels=kernels)
        result = engine.complete([{"role": "user", "content": "hi"}], GenerationSettings(max_tokens=6))
        assert isinstance(result.text, str)
        assert result.finish_reason in {"stop", "length"}


def test_a_mini_file_keeps_its_defaults_beside_the_chosen_settings(tmp_path: Path) -> None:
    model_file = _v2_checkpoint(tmp_path)
    assert Engine.load(model_file, device="cpu", kernels=False).defaults == MINI_DEFAULTS
    chosen = Engine.load(
        model_file, device="cpu", kernels=False, defaults=GenerationSettings(temperature=0.5), chosen={"temperature"}
    )
    assert chosen.defaults == replace(MINI_DEFAULTS, temperature=0.5)
    longer = Engine.load(model_file, device="cpu", kernels=False, defaults=GenerationSettings(max_tokens=2048))
    assert longer.defaults == replace(MINI_DEFAULTS, max_tokens=2048)


@cuda
def test_a_version_2_file_serves_on_the_ternary_kernels(tmp_path: Path) -> None:
    engine = Engine.load(_v2_checkpoint(tmp_path), device="cuda")
    assert engine.info.backend == "ternary"
    assert engine.info.notes == ()
    assert engine.decoder.tile_prefill
    result = engine.complete([{"role": "user", "content": "hi"}], GenerationSettings(max_tokens=6))
    assert result.finish_reason in {"stop", "length"}
