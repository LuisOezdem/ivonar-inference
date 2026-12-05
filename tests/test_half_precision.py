from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ivonar_inference.decoder import StaticDecoder, _cache_values, _half_scores
from ivonar_inference.loader import build_model, materialize_weights
from ivonar_inference.quantization import quantize_activations, quantized_linear
from conftest import tiny_model, tiny_state, tiny_v2_config

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]


def _naive_half_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    bound = x.abs().amax(dim=-1, keepdim=True).clamp_min(127e-5)
    codes = (x / bound * 127.0).round().to(dtype=weight.dtype)
    return F.linear(codes, weight).float() * bound / 127.0


@pytest.mark.parametrize("device", DEVICES)
def test_half_weights_do_not_overflow_on_large_rows(device: str) -> None:
    generator = torch.Generator().manual_seed(0)
    signs = torch.randint(0, 2, (1, 2048), generator=generator).float() * 2 - 1
    x = (signs * 3.0).to(device)
    weight = (signs * 0.5).repeat(4, 1).to(device=device, dtype=torch.float16)
    assert not torch.isfinite(_naive_half_linear(x, weight)).all()
    out = quantized_linear(x, weight, None)
    expected = F.linear(quantize_activations(x), weight.float())
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_the_code_shift_leaves_ordinary_products_unchanged(device: str) -> None:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(1, 512, generator=generator).to(device)
    weight = ((torch.randint(-1, 2, (64, 512), generator=generator).float()) * 0.03).to(device=device, dtype=torch.float16)
    bias = torch.randn(64, generator=generator).to(device)
    bound = x.abs().amax(dim=-1, keepdim=True).clamp_min(127e-5)
    codes = torch.empty_like(x, dtype=torch.float16)
    torch.addcdiv(torch.zeros(1, device=device), x, bound, value=127.0, out=codes)
    plain = torch.addcmul(bias, F.linear(codes.round_(), weight), bound, value=1.0 / 127.0)
    torch.testing.assert_close(quantized_linear(x, weight, bias), plain, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_half_attention_scores_stay_finite_and_accurate(device: str) -> None:
    generator = torch.Generator().manual_seed(2)
    q = torch.randn(1, 4, 1, 64, generator=generator) * 300.0
    k = torch.randn(1, 4, 40, 64, generator=generator) * 300.0
    expected = torch.matmul(q, k.transpose(-1, -2))
    naive = torch.matmul(q.to(device=device, dtype=torch.float16), k.to(device=device, dtype=torch.float16).transpose(-1, -2))
    assert not torch.isfinite(naive).all()
    scores = _half_scores(q.to(device), k.to(device=device, dtype=torch.float16)).cpu()
    assert scores.dtype == torch.float32 and torch.isfinite(scores).all()
    torch.testing.assert_close(scores, expected, rtol=5e-3, atol=expected.abs().max().item() * 2e-3)
    small = torch.randn(1, 2, 1, 16, generator=generator)
    keys = torch.randn(1, 2, 8, 16, generator=generator).half()
    torch.testing.assert_close(
        _half_scores(small.to(device), keys.to(device)).cpu(),
        torch.matmul(small, keys.float().transpose(-1, -2)),
        rtol=2e-3,
        atol=2e-3,
    )


def test_cache_values_saturate_in_half_precision() -> None:
    values = torch.tensor([1.0, -1e6, 1e6, 3.5])
    assert _cache_values(values, torch.float16).tolist() == [1.0, -65504.0, 65504.0, 3.5]
    assert _cache_values(values, torch.float32).tolist() == values.tolist()


def test_non_finite_logits_raise_a_clear_error_instead_of_a_device_assert() -> None:
    decoder = StaticDecoder(tiny_model(seed=5), max_len=32, device="cpu", sampling=True)
    decoder.prefill(torch.tensor([[5, 6, 7]]))
    decoder.configure_sampling(0.7, 10, 1.1)
    assert isinstance(decoder.sample(), int)
    decoder.logits[0, 4] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite logits"):
        decoder.sample()
    decoder.configure_sampling(0.7, 10, 1.1)
    decoder.logits.fill_(float("inf"))
    with pytest.raises(RuntimeError, match="non-finite logits"):
        decoder.sample()
    decoder.configure_sampling(0.7, 10, 1.1)
    decoder.prefill(torch.tensor([[5, 6, 7]]))
    assert isinstance(decoder.sample(), int)


def _large_model(device: str):
    config = tiny_v2_config(
        vocab_size=1024,
        rope_keys=4,
        hidden_dim=512,
        num_heads=8,
        state_dim=16,
        num_layers=4,
        layer_types=["mamba", "mla", "mamba", "mla"],
        dense_intermediate_dim=2048,
        mla_latent_dim=128,
        seq_len=64,
        base_context=64,
        final_context=64,
        mtp_depth=0,
    )
    state = tiny_state(config, seed=1)
    for key in list(state):
        if key.endswith("weight_scales"):
            state[key] = (state[key].float() * 300.0).half()
    model = build_model(config, state).to(device).eval()
    materialize_weights(model, torch.float16 if device == "cuda" else torch.float32)
    return model


@cuda
@pytest.mark.parametrize("graph", [False, True])
@torch.no_grad()
def test_the_cuda_torch_decoder_stays_finite_with_large_activations(graph: bool) -> None:
    model = _large_model("cuda")
    reference = _large_model("cpu")
    ids = torch.randint(2, 1024, (24,), generator=torch.Generator().manual_seed(2)).tolist()
    expected = reference(torch.tensor([ids]))[0][15:-1]
    decoder = StaticDecoder(model, max_len=64, device="cuda", sampling=True)
    if graph:
        assert decoder.capture()
    logits = [decoder.prefill(torch.tensor([ids[:16]], device="cuda"))[0].float().cpu().clone()]
    for token in ids[16:-1]:
        logits.append(decoder.step(torch.tensor([token], device="cuda"))[0].float().cpu().clone())
    got = torch.stack(logits)
    assert torch.isfinite(got).all()
    correlation = torch.corrcoef(torch.stack((got.flatten(), expected.flatten())))[0, 1]
    assert correlation > 0.9
    decoder.prefill(torch.tensor([ids[:16]], device="cuda"))
    decoder.configure_sampling(0.7, 40, 1.15)
    tokens = [decoder.sample()] + decoder.advance_many(20)
    assert all(0 <= token < 1024 for token in tokens)
    assert torch.isfinite(decoder.logits).all()
