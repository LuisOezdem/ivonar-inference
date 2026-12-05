from __future__ import annotations

import numpy as np
import pytest
import torch

from ivonar_inference.config import ModelConfig
from ivonar_inference.decoder import StaticDecoder
from ivonar_inference.loader import build_model, materialize_weights
from ivonar_inference.verify import check_decoder
from conftest import CONTRACT, tiny_state

numba = pytest.importorskip("numba")
cpu_decoder = pytest.importorskip("ivonar_inference.cpu_decoder")
cpu_vector = pytest.importorskip("ivonar_inference.cpu_vector")
CpuDecoder = cpu_decoder.CpuDecoder
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="ternary kernels need a GPU")

SHAPES = {
    "nano": dict(
        hidden_dim=768, num_heads=12, state_dim=16, dense_intermediate_dim=4480, mla_latent_dim=192,
        architecture_version=1,
    ),
    "mini": dict(
        hidden_dim=1536, num_heads=24, state_dim=16, dense_intermediate_dim=11008, mla_latent_dim=384,
        mla_rope_keys=8, architecture_version=2, mtp_depth=0,
    ),
}


def _shaped_config(name: str, seq_len: int = 128) -> ModelConfig:
    return ModelConfig.from_payload(
        {
            **CONTRACT,
            **SHAPES[name],
            "name": name.upper(),
            "vocab_size": 2048,
            "seq_len": seq_len,
            "num_layers": 4,
            "layer_types": ["mamba", "mamba", "mamba", "mla"],
            "base_context": seq_len,
            "final_context": seq_len,
            "num_experts": 0,
        }
    )


_STATES: dict[str, dict[str, torch.Tensor]] = {}


def _shaped_state(name: str) -> dict[str, torch.Tensor]:
    if name not in _STATES:
        _STATES[name] = tiny_state(_shaped_config(name), seed=21)
    return _STATES[name]


def _shaped_model(name: str, device: str = "cpu", materialize: bool = True, seq_len: int = 128):
    model = build_model(_shaped_config(name, seq_len), _shaped_state(name)).to(device).eval()
    if materialize:
        materialize_weights(model, torch.float32 if device == "cpu" else torch.float16)
    return model


@numba.njit
def _rows_avx2(planes, q, gsum, scales):
    out = np.zeros(planes.shape[0], dtype=np.float32)
    for r in range(planes.shape[0]):
        out[r] = cpu_vector.row_dot_avx2(planes, r, q, gsum, scales)
    return out


@numba.njit
def _rows_portable(planes, q, gsum, scales):
    out = np.zeros(planes.shape[0], dtype=np.float32)
    for r in range(planes.shape[0]):
        out[r] = cpu_vector.row_dot_portable(planes, r, q, gsum, scales)
    return out


@pytest.mark.parametrize("groups", [1, 3, 12, 86])
def test_vector_row_dots_sum_the_codes_exactly(groups: int) -> None:
    rng = np.random.default_rng(groups)
    rows = 37
    codes = rng.integers(0, 3, (rows, groups, 4, cpu_vector.PLANE), dtype=np.uint8)
    planes = np.ascontiguousarray((codes[:, :, 0] | codes[:, :, 1] << 2 | codes[:, :, 2] << 4 | codes[:, :, 3] << 6).reshape(rows, -1))
    q = rng.integers(-127, 128, groups * cpu_vector.GROUP).astype(np.int8)
    q[:7] = 127
    q[7:14] = -127
    gsum = q.astype(np.int32).reshape(groups, -1).sum(axis=1).astype(np.int32)
    scales = rng.random((rows, groups), dtype=np.float32) + 0.5
    weights = codes.reshape(rows, groups, cpu_vector.GROUP).astype(np.int64) - 1
    sums = (weights * q.astype(np.int64).reshape(groups, -1)).sum(axis=2)
    expected = (scales.astype(np.float64) * sums).sum(axis=1)
    portable = _rows_portable(planes, q, gsum, scales)
    np.testing.assert_allclose(portable, expected, rtol=1e-5, atol=1e-3)
    if cpu_vector.HAS_AVX2:
        assert np.array_equal(_rows_avx2(planes, q, gsum, scales), portable)


def test_quantization_rounds_like_the_torch_reference() -> None:
    values = np.zeros(300, dtype=np.float32)
    values[:8] = [127.0, 2.5, -3.5, 0.5, -0.5, 1.5, 126.5, -127.0]
    values[8:] = np.random.default_rng(0).uniform(-120, 120, 292).astype(np.float32)
    q = np.full(384, 99, dtype=np.int8)
    gsum = np.zeros(3, dtype=np.int32)
    scale = cpu_decoder.quantize_into(values, 300, q, gsum)
    assert scale == np.float32(1.0)
    expected = torch.round(torch.from_numpy(values) / scale).clamp(-127, 127).to(torch.int8).numpy()
    assert np.array_equal(q[:300], expected)
    assert list(q[:7]) == [127, 2, -4, 0, 0, 2, 126]
    assert not q[300:].any()
    assert list(gsum) == [int(q[i * 128 : i * 128 + 128].astype(np.int32).sum()) for i in range(3)]
    zeros = np.zeros(10, dtype=np.float32)
    assert cpu_decoder.quantize_into(zeros, 10, q, gsum) == np.float32(1e-5)


@torch.no_grad()
@pytest.mark.parametrize("name", ["nano", "mini"])
def test_numba_prefill_equals_stepping_through_the_prompt(name: str) -> None:
    model = _shaped_model(name, materialize=False)
    ids = torch.randint(2, 2048, (1, 70), generator=torch.Generator().manual_seed(5))
    decoder = CpuDecoder(model, max_len=96)
    whole = decoder.prefill(ids).clone()
    decoder.prefill(ids[:, :1])
    for index in range(1, ids.shape[1]):
        stepped = decoder.step(ids[:, index])
    assert torch.equal(whole, stepped)
    assert all(module.cached_runtime_weight("cpu") is None for module in model.modules() if hasattr(module, "packed_weight"))


@torch.no_grad()
@pytest.mark.parametrize("name", ["nano", "mini"])
def test_numba_decoder_matches_the_one_pass_forward_on_model_shapes(name: str) -> None:
    reference = _shaped_model(name)
    ids = torch.randint(2, 2048, (48,), generator=torch.Generator().manual_seed(3)).tolist()
    torch_check = check_decoder(reference, StaticDecoder(reference, max_len=64, device="cpu"), ids, split=20)
    numba_check = check_decoder(reference, CpuDecoder(reference, max_len=64), ids, split=20)
    assert numba_check.mean_abs_diff <= 2 * torch_check.mean_abs_diff + 1e-2
    assert numba_check.top1_agreement >= 0.85
    assert abs(numba_check.decoder_log_prob - numba_check.reference_log_prob) < 0.02


@torch.no_grad()
def test_growing_cpu_caches_keep_every_logit(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _shaped_model("nano", materialize=False)
    ids = torch.randint(2, 2048, (1, 40), generator=torch.Generator().manual_seed(6))
    outputs = []
    for rows in (64, 4):
        monkeypatch.setattr(cpu_decoder, "INITIAL_CACHE_ROWS", rows)
        decoder = CpuDecoder(model, max_len=64)
        assert decoder.cache_rows == rows
        logits = [decoder.prefill(ids[:, :6]).clone()]
        for index in range(6, ids.shape[1]):
            logits.append(decoder.step(ids[:, index]).clone())
        assert decoder.cache_rows == 64
        outputs.append(torch.cat(logits))
    assert torch.equal(outputs[0], outputs[1])


@cuda
@torch.no_grad()
@pytest.mark.parametrize("name", ["nano", "mini"])
def test_kernel_decoder_matches_the_one_pass_forward_on_model_shapes(name: str) -> None:
    from ivonar_inference.kernel_decoder import KernelDecoder

    reference = _shaped_model(name)
    served = _shaped_model(name, device="cuda", materialize=False)
    ids = torch.randint(2, 2048, (48,), generator=torch.Generator().manual_seed(3)).tolist()
    torch_check = check_decoder(reference, StaticDecoder(reference, max_len=64, device="cpu"), ids, split=20)
    decoder = KernelDecoder(served, max_len=64, device="cuda")
    assert decoder.tile_prefill
    eager = check_decoder(reference, decoder, ids, split=20)
    assert eager.mean_abs_diff <= 2 * torch_check.mean_abs_diff + 1e-2
    assert eager.top1_agreement >= 0.85
    assert decoder.capture()
    graphed = check_decoder(reference, decoder, ids, split=20)
    assert graphed.decoder_log_prob == eager.decoder_log_prob


@cuda
@torch.no_grad()
def test_growing_gpu_caches_keep_graphs_and_bursts_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    from ivonar_inference import kernel_decoder

    model = _shaped_model("nano", device="cuda", materialize=False)
    prompt = torch.randint(2, 2048, (1, 5), generator=torch.Generator().manual_seed(7)).cuda()
    runs = []
    for rows in (128, 8):
        monkeypatch.setattr(kernel_decoder, "INITIAL_CACHE_ROWS", rows)
        decoder = kernel_decoder.KernelDecoder(model, max_len=128, device="cuda", sampling=True)
        assert decoder.cache_rows == rows
        assert decoder.capture()
        decoder.prefill(prompt)
        decoder.configure_sampling(temperature=1.0, top_k=1, repetition_penalty=1.0)
        tokens = [decoder.sample(), *decoder.advance_many(40), *[decoder.advance() for _ in range(3)]]
        assert decoder.cache_rows == max(rows, 64)
        runs.append((tokens, decoder.logits.clone()))
    assert runs[0][0] == runs[1][0]
    assert torch.equal(runs[0][1], runs[1][1])


@cuda
def test_wide_inputs_fit_the_kernels_without_torch_weights() -> None:
    from ivonar_inference.decoder import build_decoder

    model = _shaped_model("mini", device="cuda", materialize=False)
    decoder, backend, note = build_decoder(model, "cuda")
    assert backend == "ternary" and note is None and decoder.tile_prefill
    assert all(module.cached_runtime_weight("cuda") is None for module in model.modules() if hasattr(module, "packed_weight"))
