from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from ivonar_inference.decoder import StaticDecoder
from ivonar_inference.loader import build_model, materialize_weights
from ivonar_inference.recurrent import RecurrentMixer
from ivonar_inference.verify import check_decoder
from conftest import tiny_state, tiny_v2_config

PEAK_DECAY = 10.5


def _large_decay_state(config, seed: int) -> dict[str, torch.Tensor]:
    state = tiny_state(config, seed=seed)
    generator = torch.Generator().manual_seed(seed + 100)
    for index, kind in enumerate(config.layer_types):
        if kind != "mamba":
            continue
        decay = torch.rand(config.num_heads, config.state_dim, generator=generator) * PEAK_DECAY + 0.05
        decay.view(-1)[0] = PEAK_DECAY
        state[f"blocks.{index}.mixer.log_decay"] = decay + torch.log(-torch.expm1(-decay))
    return state


def _config(seq_len: int):
    return tiny_v2_config(
        hidden_dim=32, num_heads=4, state_dim=4, seq_len=seq_len, base_context=seq_len, final_context=seq_len
    )


@torch.no_grad()
def _stepped(mixer: RecurrentMixer, drive, b_coeff, c_coeff, dt):
    decay = -F.softplus(mixer.log_decay.double()).unsqueeze(-1)
    theta = mixer.theta.double().unsqueeze(-1)
    batch_size, seq_len, heads, head_dim = drive.shape
    state_re = torch.zeros(batch_size, heads, mixer.state_dim, head_dim, dtype=torch.float64)
    state_im = torch.zeros_like(state_re)
    prev_force = torch.zeros_like(state_re)
    outputs = []
    for t in range(seq_len):
        u = drive[:, t].double()
        b = b_coeff[:, t].double().unsqueeze(-1)
        c = c_coeff[:, t].double().unsqueeze(-1)
        step = dt[:, t].double().unsqueeze(-1)
        magnitude = torch.exp((step * decay).clamp(min=-60.0, max=0.0))
        alpha_re, alpha_im = magnitude * torch.cos(step * theta), magnitude * torch.sin(step * theta)
        force = b * u.unsqueeze(2)
        drive_re = 0.5 * step * (alpha_re * prev_force + force)
        drive_im = 0.5 * step * (alpha_im * prev_force)
        state_re, state_im = (
            alpha_re * state_re - alpha_im * state_im + drive_re,
            alpha_re * state_im + alpha_im * state_re + drive_im,
        )
        prev_force = force
        outputs.append((c * state_re).sum(dim=2))
    return torch.stack(outputs, dim=1), torch.stack((state_re, state_im), dim=-1), prev_force


@torch.no_grad()
@pytest.mark.parametrize("seq_len", [1, 31, 32, 33, 300])
def test_the_chunked_scan_is_exact_for_decays_like_minis(seq_len: int) -> None:
    config = _config(320)
    model = build_model(config, _large_decay_state(config, seed=21))
    mixer = model.blocks[0].mixer
    assert float(F.softplus(mixer.log_decay).max()) == pytest.approx(PEAK_DECAY, rel=1e-5)
    assert (mixer.chunk_length // 2) * PEAK_DECAY * mixer.dt_max <= 30.0
    generator = torch.Generator().manual_seed(seq_len)
    shape = (2, seq_len, mixer.num_heads)
    drive = torch.randn(*shape, mixer.head_dim, generator=generator)
    b_coeff = torch.tanh(torch.randn(*shape, mixer.state_dim, generator=generator))
    c_coeff = torch.tanh(torch.randn(*shape, mixer.state_dim, generator=generator))
    dt = torch.full((*shape, mixer.state_dim), mixer.dt_max)
    dt[1] = mixer.dt_min + (mixer.dt_max - mixer.dt_min) * torch.rand(*shape[1:], mixer.state_dim, generator=generator)
    zeros = mixer.initial_state(2, torch.device("cpu"))
    y, ssm_state, prev_force = mixer._forward_ssd(drive, b_coeff, c_coeff, dt, zeros["ssm_state"], zeros["prev_force"])
    expected_y, expected_state, expected_force = _stepped(mixer, drive, b_coeff, c_coeff, dt)
    assert bool(torch.isfinite(y).all()) and bool(torch.isfinite(ssm_state).all())
    scale = float(expected_y.abs().max())
    assert float((y.double() - expected_y).abs().max()) <= 1e-5 * max(scale, 1.0)
    assert float((ssm_state.double() - expected_state).abs().max()) <= 1e-5 * max(float(expected_state.abs().max()), 1.0)
    torch.testing.assert_close(prev_force.double(), expected_force, rtol=1e-6, atol=1e-6)


def test_chunk_lengths_shrink_with_the_decay_and_never_run_out() -> None:
    config = _config(64)
    state = tiny_state(config, seed=3)
    for peak, longest in ((0.5, 256), (2.0, 256), (PEAK_DECAY, 32), (600.0, 1)):
        state["blocks.0.mixer.log_decay"] = torch.full((config.num_heads, config.state_dim), peak) + math.log(
            -math.expm1(-peak)
        )
        mixer = build_model(config, state).blocks[0].mixer
        assert mixer.chunk_length == longest


@torch.no_grad()
def test_prefill_matches_step_by_step_decode_for_decays_like_minis() -> None:
    config = _config(320)
    model = build_model(config, _large_decay_state(config, seed=22)).eval()
    materialize_weights(model, torch.float32)
    ids = torch.randint(2, 300, (300,), generator=torch.Generator().manual_seed(22)).tolist()
    stepped = check_decoder(model, StaticDecoder(model, max_len=320, device="cpu"), ids, split=1)
    assert stepped.max_abs_diff < 1e-3
    assert stepped.top1_agreement == 1.0
    prefilled = check_decoder(model, StaticDecoder(model, max_len=320, device="cpu"), ids, split=250)
    assert prefilled.max_abs_diff < 1e-3


@torch.no_grad()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="ternary kernels need a GPU")
def test_the_kernel_decoder_matches_the_one_pass_forward_for_decays_like_minis() -> None:
    from ivonar_inference.kernel_decoder import KernelDecoder

    config = _config(96)
    state = _large_decay_state(config, seed=23)
    reference = build_model(config, state).eval()
    materialize_weights(reference, torch.float32)
    served = build_model(config, state).to("cuda").eval()
    materialize_weights(served, torch.float16)
    ids = torch.randint(2, 300, (90,), generator=torch.Generator().manual_seed(23)).tolist()
    decoder = KernelDecoder(served, max_len=96, device="cuda")
    assert decoder.tile_prefill
    kernel = check_decoder(reference, decoder, ids, split=70)
    torch_check = check_decoder(reference, StaticDecoder(served, max_len=96, device="cuda"), ids, split=70)
    assert kernel.max_abs_diff < 0.05
    assert kernel.mean_abs_diff <= 3 * torch_check.mean_abs_diff + 2e-3
