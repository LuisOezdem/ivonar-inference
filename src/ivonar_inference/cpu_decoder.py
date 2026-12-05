from __future__ import annotations

import os
import threading
import time

import numpy as np
import torch
from torch import Tensor

from .attention import LatentAttention
from .decoder import StaticDecoder
from .model import IvonarModel
from .paths import ivonar_home
from .quantization import TERNARY_GROUP_SIZE, TernaryLinear
from .recurrent import RecurrentMixer

os.environ.setdefault("NUMBA_CACHE_DIR", str(ivonar_home() / "numba"))

import numba

from .cpu_vector import row_dot, row_dot_pair

GROUP = TERNARY_GROUP_SIZE
PLANE = GROUP // 4
_lock = threading.Lock()
_f32 = np.float32
SUMS = {"reassoc", "contract", "nsz"}
FINITE_SUMS = SUMS | {"nnan", "ninf"}
KIND_RECURRENT = 0
KIND_ATTENTION = 1
INITIAL_CACHE_ROWS = 4096
PREFILL_CHUNK = 64


@numba.njit(fastmath=FINITE_SUMS, cache=True)
def quantize_into(values, n, q, gsum):
    amax = _f32(0.0)
    for i in range(n):
        amax = max(amax, abs(values[i]))
    scale = amax / _f32(127.0)
    if scale < _f32(1e-5):
        scale = _f32(1e-5)
    for i in range(n):
        level = np.rint(values[i] / scale)
        q[i] = np.int8(min(max(level, _f32(-127.0)), _f32(127.0)))
    groups = (n + GROUP - 1) // GROUP
    for i in range(n, groups * GROUP):
        q[i] = 0
    for g in range(groups):
        total = np.int32(0)
        for i in range(g * GROUP, g * GROUP + GROUP):
            total += np.int32(q[i])
        gsum[g] = total
    return scale


@numba.njit(fastmath=FINITE_SUMS, cache=True)
def rms_norm_into(x, weight, eps, clip, out):
    n = x.shape[0]
    squares = _f32(0.0)
    for i in range(n):
        squares += x[i] * x[i]
    inverse = _f32(1.0) / np.sqrt(squares / _f32(n) + eps)
    for i in range(n):
        out[i] = min(max(x[i] * inverse, -clip), clip) * weight[i]


@numba.njit(parallel=True, cache=True)
def _norm_quantize_parallel(x, count, weight, eps, clip, work, q, gsum, act):
    for t in numba.prange(count):
        rms_norm_into(x[t], weight, eps, clip, work[t])
        act[t] = quantize_into(work[t], x.shape[1], q[t], gsum[t])


@numba.njit(cache=True)
def norm_quantize_rows(x, count, weight, eps, clip, work, q, gsum, act):
    if count > 1:
        _norm_quantize_parallel(x, count, weight, eps, clip, work, q, gsum, act)
        return
    rms_norm_into(x[0], weight, eps, clip, work[0])
    act[0] = quantize_into(work[0], x.shape[1], q[0], gsum[0])


@numba.njit(parallel=True, cache=True)
def _quantize_parallel(x, count, first, n, q, gsum, act):
    for t in numba.prange(count):
        act[t] = quantize_into(x[t, first : first + n], n, q[t], gsum[t])


@numba.njit(cache=True)
def quantize_rows(x, count, first, n, q, gsum, act):
    if count > 1:
        _quantize_parallel(x, count, first, n, q, gsum, act)
        return
    act[0] = quantize_into(x[0, first : first + n], n, q[0], gsum[0])


@numba.njit(parallel=True, cache=True)
def gemm(q, gsum, act, count, planes, scales, bias, out, accumulate):
    for r in numba.prange(planes.shape[0]):
        offset = bias[r]
        if count == 2:
            first, second = row_dot_pair(planes, r, q[0], gsum[0], q[1], gsum[1], scales)
            first = first * act[0] + offset
            second = second * act[1] + offset
            if accumulate:
                out[0, r] += first
                out[1, r] += second
            else:
                out[0, r] = first
                out[1, r] = second
        else:
            for t in range(count):
                result = row_dot(planes, r, q[t], gsum[t], scales) * act[t] + offset
                if accumulate:
                    out[t, r] += result
                else:
                    out[t, r] = result


@numba.njit(parallel=True, cache=True)
def gemm_silu_pair(q, gsum, act, count, planes, scales, bias, out):
    dense = out.shape[1]
    for r in numba.prange(dense):
        if count == 2:
            gates = row_dot_pair(planes, r, q[0], gsum[0], q[1], gsum[1], scales)
            ups = row_dot_pair(planes, dense + r, q[0], gsum[0], q[1], gsum[1], scales)
            for t in range(2):
                gate = gates[t] * act[t] + bias[r]
                up = ups[t] * act[t] + bias[dense + r]
                out[t, r] = gate / (_f32(1.0) + np.exp(-gate)) * up
        else:
            for t in range(count):
                gate = row_dot(planes, r, q[t], gsum[t], scales) * act[t] + bias[r]
                up = row_dot(planes, dense + r, q[t], gsum[t], scales) * act[t] + bias[dense + r]
                out[t, r] = gate / (_f32(1.0) + np.exp(-gate)) * up


@numba.njit(parallel=True, cache=True)
def head_logits(q, gsum, act_scale, planes, scales, bias, out):
    for r in numba.prange(planes.shape[0]):
        out[r] = row_dot(planes, r, q, gsum, scales) * act_scale + bias[r]


@numba.njit(cache=True)
def embed_row(planes, scales, token, out):
    n = out.shape[0]
    for i in range(n):
        byte = np.int32(planes[token, (i >> 7) * PLANE + (i & 31)])
        code = (byte >> (2 * ((i >> 5) & 3))) & 3
        out[i] = _f32(code - 1) * scales[token, i >> 7]


@numba.njit(cache=True)
def _recurrent_head(
    h, mixer_in, count, hidden, state_dim, head_dim, conv_taps, conv_bias, conv_state, decay, theta, skip,
    ssm_state, prev_force, half_dt_min, half_dt_range, out, saved_conv, saved_ssm, saved_force, save_after,
):
    taps = conv_taps.shape[1]
    bc_base = 2 * hidden
    first = h * head_dim
    values = np.empty(head_dim, dtype=np.float32)
    for token in range(count):
        row_in = mixer_in[token]
        row_out = out[token]
        for d in range(head_dim):
            c = first + d
            convolved = conv_bias[c]
            for t in range(taps - 1):
                convolved += conv_state[c, t] * conv_taps[c, t]
            fresh = row_in[c]
            convolved += fresh * conv_taps[c, taps - 1]
            for t in range(taps - 2):
                conv_state[c, t] = conv_state[c, t + 1]
            if taps > 1:
                conv_state[c, taps - 2] = fresh
            values[d] = convolved / (_f32(1.0) + np.exp(-convolved))
            row_out[c] = _f32(0.0)
        row = bc_base + h * 3 * state_dim
        for s in range(state_dim):
            b_t = np.tanh(row_in[row + s])
            c_t = np.tanh(row_in[row + state_dim + s])
            gate_dt = row_in[row + 2 * state_dim + s]
            half_dt = half_dt_min + half_dt_range / (_f32(1.0) + np.exp(-gate_dt))
            magnitude = np.exp(_f32(2.0) * half_dt * decay[h, s])
            angle = _f32(2.0) * half_dt * theta[h, s]
            alpha_re = magnitude * np.cos(angle)
            alpha_im = magnitude * np.sin(angle)
            for d in range(head_dim):
                force = b_t * values[d]
                previous = prev_force[h, s, d]
                drive_re = (force + alpha_re * previous) * half_dt
                drive_im = alpha_im * previous * half_dt
                state_re = ssm_state[h, s, d, 0]
                state_im = ssm_state[h, s, d, 1]
                new_re = state_re * alpha_re - state_im * alpha_im + drive_re
                ssm_state[h, s, d, 0] = new_re
                ssm_state[h, s, d, 1] = state_re * alpha_im + state_im * alpha_re + drive_im
                prev_force[h, s, d] = force
                row_out[first + d] += c_t * new_re
        for d in range(head_dim):
            index = first + d
            gate = row_in[hidden + index]
            row_out[index] = (row_out[index] + skip[h, d] * values[d]) / (_f32(1.0) + np.exp(-gate))
        if token == save_after:
            saved_conv[first : first + head_dim] = conv_state[first : first + head_dim]
            saved_ssm[h] = ssm_state[h]
            saved_force[h] = prev_force[h]


@numba.njit(parallel=True, cache=True)
def recurrent_tokens(
    mixer_in, count, hidden, heads, state_dim, head_dim, conv_taps, conv_bias, conv_state, decay, theta, skip,
    ssm_state, prev_force, half_dt_min, half_dt_range, out,
):
    saved_conv = np.empty((0, conv_state.shape[1]), dtype=np.float32)
    saved_ssm = np.empty((0, 0, 0, 2), dtype=np.float32)
    saved_force = np.empty((0, 0, 0), dtype=np.float32)
    for h in numba.prange(heads):
        _recurrent_head(
            h, mixer_in, count, hidden, state_dim, head_dim, conv_taps, conv_bias, conv_state, decay, theta, skip,
            ssm_state, prev_force, half_dt_min, half_dt_range, out, saved_conv, saved_ssm, saved_force, -1,
        )


@numba.njit(parallel=True, cache=True)
def recurrent_tokens_saving(
    mixer_in, count, hidden, heads, state_dim, head_dim, conv_taps, conv_bias, conv_state, decay, theta, skip,
    ssm_state, prev_force, half_dt_min, half_dt_range, out, saved_conv, saved_ssm, saved_force,
):
    for h in numba.prange(heads):
        _recurrent_head(
            h, mixer_in, count, hidden, state_dim, head_dim, conv_taps, conv_bias, conv_state, decay, theta, skip,
            ssm_state, prev_force, half_dt_min, half_dt_range, out, saved_conv, saved_ssm, saved_force, 0,
        )


@numba.njit(parallel=True, fastmath=SUMS, cache=True)
def attention_tokens(
    mixer_in, kv, rope, position, count, k_cache, v_cache, out, heads, head_dim, nope_dim, rope_dim, latent_dim,
    scale, rope_group,
):
    hidden = heads * head_dim
    half = head_dim // 2
    for h in numba.prange(heads):
        rotated_q = np.empty(head_dim, dtype=np.float32)
        key = np.empty(head_dim, dtype=np.float32)
        accumulated = np.empty(head_dim, dtype=np.float32)
        scores = np.empty(position + count, dtype=np.float32)
        for token in range(count):
            pos = position + token
            row_in = mixer_in[token]
            row_kv = kv[token]
            for d in range(nope_dim):
                key[d] = row_kv[h * nope_dim + d]
            for d in range(rope_dim):
                key[nope_dim + d] = row_in[hidden + latent_dim + (h // rope_group) * rope_dim + d]
            for pair in range(half):
                cos = rope[pos, pair, 0]
                sin = rope[pos, pair, 1]
                q_re = row_in[h * head_dim + 2 * pair]
                q_im = row_in[h * head_dim + 2 * pair + 1]
                rotated_q[2 * pair] = (q_re * cos - q_im * sin) * scale
                rotated_q[2 * pair + 1] = (q_re * sin + q_im * cos) * scale
                k_re = key[2 * pair]
                k_im = key[2 * pair + 1]
                k_cache[h, pos, 2 * pair] = k_re * cos - k_im * sin
                k_cache[h, pos, 2 * pair + 1] = k_re * sin + k_im * cos
            for d in range(head_dim):
                v_cache[h, pos, d] = row_kv[heads * nope_dim + h * head_dim + d]
            peak = _f32(0.0)
            for t in range(pos + 1):
                total = _f32(0.0)
                for d in range(head_dim):
                    total += rotated_q[d] * k_cache[h, t, d]
                scores[t] = total
                if t == 0 or total > peak:
                    peak = total
            norm = _f32(0.0)
            for t in range(pos + 1):
                weight = np.exp(scores[t] - peak)
                scores[t] = weight
                norm += weight
            for d in range(head_dim):
                accumulated[d] = _f32(0.0)
            for t in range(pos + 1):
                weight = scores[t] / norm
                for d in range(head_dim):
                    accumulated[d] += weight * v_cache[h, t, d]
            for d in range(head_dim):
                out[token, h * head_dim + d] = accumulated[d]


@numba.njit(cache=True)
def run_tokens(tokens, count, position, layers, norms, weights, recurrent, attention, head, buffers):
    unused = (
        np.empty((1, 1, 1), dtype=np.float32),
        np.empty((1, 1, 1, 1, 2), dtype=np.float32),
        np.empty((1, 1, 1, 1), dtype=np.float32),
    )
    _run_blocks(tokens, count, position, layers, norms, weights, recurrent, attention, head, buffers, unused, False)
    head_planes, head_scales, head_bias, final_weight, final_constants = head
    residual, work, q, gsum = buffers[0], buffers[1], buffers[2], buffers[3]
    rms_norm_into(residual[count - 1], final_weight, final_constants[0], final_constants[1], work[0])
    scale = quantize_into(work[0], residual.shape[1], q[0], gsum[0])
    head_logits(q[0], gsum[0], scale, head_planes, head_scales, head_bias, buffers[-1])


@numba.njit(parallel=True, cache=True)
def head_rows(q, gsum, act, planes, scales, bias, out):
    for r in numba.prange(planes.shape[0]):
        first, second = row_dot_pair(planes, r, q[0], gsum[0], q[1], gsum[1], scales)
        out[0, r] = first * act[0] + bias[r]
        out[1, r] = second * act[1] + bias[r]


@numba.njit(cache=True)
def run_pair(tokens, position, layers, norms, weights, recurrent, saved, attention, head, buffers, logits):
    _run_blocks(tokens, 2, position, layers, norms, weights, recurrent, attention, head, buffers, saved, True)
    head_planes, head_scales, head_bias, final_weight, final_constants = head
    residual, work, q, gsum, act = buffers[0], buffers[1], buffers[2], buffers[3], buffers[4]
    for t in range(2):
        rms_norm_into(residual[t], final_weight, final_constants[0], final_constants[1], work[t])
        act[t] = quantize_into(work[t], residual.shape[1], q[t], gsum[t])
    head_rows(q, gsum, act, head_planes, head_scales, head_bias, logits)


@numba.njit(cache=True)
def _run_blocks(tokens, count, position, layers, norms, weights, recurrent, attention, head, buffers, saved, save):
    norm_weights, norm_constants = norms
    entry_r, out_r, entry_a, up_a, out_a, gate_up, down = weights
    conv_taps, conv_bias, conv_state, decay, theta, skip, ssm_state, prev_force, dt_constants, recurrent_shape = recurrent
    saved_conv, saved_ssm, saved_force = saved
    rope, k_cache, v_cache, attention_scales, attention_shape = attention
    head_planes, head_scales = head[0], head[1]
    residual, work, q, gsum, act, mixer_in, mixer_out, kv, ffn_mid = buffers[:9]
    hidden = residual.shape[1]
    dense = ffn_mid.shape[1]
    heads_r, state_dim, head_dim_r = recurrent_shape[0], recurrent_shape[1], recurrent_shape[2]
    heads_a, head_dim_a, nope_dim = attention_shape[0], attention_shape[1], attention_shape[2]
    rope_dim, latent_dim, rope_group = attention_shape[3], attention_shape[4], attention_shape[5]
    for t in range(count):
        embed_row(head_planes, head_scales, tokens[t], residual[t])
    for index in range(layers.shape[0]):
        slot = layers[index, 1]
        weight, eps, clip = norm_weights[index, 0], norm_constants[index, 0], norm_constants[index, 1]
        norm_quantize_rows(residual, count, weight, eps, clip, work, q, gsum, act)
        if layers[index, 0] == KIND_RECURRENT:
            planes, scales, bias = entry_r
            gemm(q, gsum, act, count, planes[slot], scales[slot], bias[slot], mixer_in, False)
            if save:
                recurrent_tokens_saving(
                    mixer_in, count, hidden, heads_r, state_dim, head_dim_r, conv_taps[slot], conv_bias[slot],
                    conv_state[slot], decay[slot], theta[slot], skip[slot], ssm_state[slot], prev_force[slot],
                    dt_constants[slot, 0], dt_constants[slot, 1], mixer_out, saved_conv[slot], saved_ssm[slot],
                    saved_force[slot],
                )
            else:
                recurrent_tokens(
                    mixer_in, count, hidden, heads_r, state_dim, head_dim_r, conv_taps[slot], conv_bias[slot],
                    conv_state[slot], decay[slot], theta[slot], skip[slot], ssm_state[slot], prev_force[slot],
                    dt_constants[slot, 0], dt_constants[slot, 1], mixer_out,
                )
            planes, scales, bias = out_r
        else:
            planes, scales, bias = entry_a
            gemm(q, gsum, act, count, planes[slot], scales[slot], bias[slot], mixer_in, False)
            quantize_rows(mixer_in, count, hidden, latent_dim, q, gsum, act)
            planes, scales, bias = up_a
            gemm(q, gsum, act, count, planes[slot], scales[slot], bias[slot], kv, False)
            attention_tokens(
                mixer_in, kv, rope[slot], position, count, k_cache[slot], v_cache[slot], mixer_out, heads_a,
                head_dim_a, nope_dim, rope_dim, latent_dim, attention_scales[slot], rope_group,
            )
            planes, scales, bias = out_a
        quantize_rows(mixer_out, count, 0, hidden, q, gsum, act)
        gemm(q, gsum, act, count, planes[slot], scales[slot], bias[slot], residual, True)
        weight, eps, clip = norm_weights[index, 1], norm_constants[index, 2], norm_constants[index, 3]
        norm_quantize_rows(residual, count, weight, eps, clip, work, q, gsum, act)
        planes, scales, bias = gate_up
        gemm_silu_pair(q, gsum, act, count, planes[index], scales[index], bias[index], ffn_mid)
        quantize_rows(ffn_mid, count, 0, dense, q, gsum, act)
        planes, scales, bias = down
        gemm(q, gsum, act, count, planes[index], scales[index], bias[index], residual, True)


@numba.njit(cache=True)
def run_draft(residual, count, tokens, position, draft, head, buffers):
    inputs, matrices, block_norms, attention = draft[0], draft[1], draft[2], draft[3]
    final_weight, final_constants, hidden_weight, hidden_constants, embed_weight, embed_constants = inputs
    combine, entry, up, out, gate_up, down = matrices
    mixer_weight, mixer_constants, ffn_weight, ffn_constants = block_norms
    rope, k_cache, v_cache, scale, shape = attention
    combined, state = draft[5], draft[6]
    head_planes, head_scales = head[0], head[1]
    work, q, gsum, act, mixer_in, mixer_out, kv, ffn_mid = buffers[1:9]
    hidden = residual.shape[1]
    for t in range(count):
        rms_norm_into(residual[t], final_weight, final_constants[0], final_constants[1], work[t])
        rms_norm_into(work[t, :hidden], hidden_weight, hidden_constants[0], hidden_constants[1], combined[t])
        embed_row(head_planes, head_scales, tokens[t], work[t, :hidden])
        rms_norm_into(work[t, :hidden], embed_weight, embed_constants[0], embed_constants[1], combined[t, hidden:])
    quantize_rows(combined, count, 0, 2 * hidden, q, gsum, act)
    gemm(q, gsum, act, count, combine[0], combine[1], combine[2], state, False)
    norm_quantize_rows(state, count, mixer_weight, mixer_constants[0], mixer_constants[1], work, q, gsum, act)
    gemm(q, gsum, act, count, entry[0], entry[1], entry[2], mixer_in, False)
    quantize_rows(mixer_in, count, hidden, shape[4], q, gsum, act)
    gemm(q, gsum, act, count, up[0], up[1], up[2], kv, False)
    attention_tokens(
        mixer_in, kv, rope, position, count, k_cache, v_cache, mixer_out, shape[0], shape[1], shape[2], shape[3],
        shape[4], scale, shape[5],
    )
    quantize_rows(mixer_out, count, 0, hidden, q, gsum, act)
    gemm(q, gsum, act, count, out[0], out[1], out[2], state, True)
    norm_quantize_rows(state, count, ffn_weight, ffn_constants[0], ffn_constants[1], work, q, gsum, act)
    gemm_silu_pair(q, gsum, act, count, gate_up[0], gate_up[1], gate_up[2], ffn_mid)
    quantize_rows(ffn_mid, count, 0, ffn_mid.shape[1], q, gsum, act)
    gemm(q, gsum, act, count, down[0], down[1], down[2], state, True)


@numba.njit(cache=True)
def draft_logits(row, draft, head, buffers, logits):
    final_weight, final_constants = draft[4]
    state = draft[6]
    work, q, gsum = buffers[1], buffers[2], buffers[3]
    rms_norm_into(state[row], final_weight, final_constants[0], final_constants[1], work[0])
    scale = quantize_into(work[0], state.shape[1], q[0], gsum[0])
    head_logits(q[0], gsum[0], scale, head[0], head[1], head[2], logits)


@numba.njit(cache=True)
def greedy_token(logits, seen, extra, temperature, penalty, inverse_penalty):
    best = -np.inf
    chosen = 0
    for i in range(logits.shape[0]):
        score = logits[i] / temperature
        if seen[i] or i == extra:
            score = score * inverse_penalty if score > _f32(0.0) else score * penalty
        if score > best:
            best = score
            chosen = i
    return chosen


@numba.njit(cache=True)
def sample_token(logits, seen, temperature, penalty, inverse_penalty, top_k, heap_values, heap_indices):
    count = min(top_k, heap_values.shape[0])
    size = 0
    for i in range(logits.shape[0]):
        score = logits[i] / temperature
        if seen[i]:
            score = score * inverse_penalty if score > _f32(0.0) else score * penalty
        if size < count:
            j = size
            size += 1
            while j > 0:
                parent = (j - 1) >> 1
                if heap_values[parent] <= score:
                    break
                heap_values[j] = heap_values[parent]
                heap_indices[j] = heap_indices[parent]
                j = parent
            heap_values[j] = score
            heap_indices[j] = i
        elif score > heap_values[0]:
            j = 0
            while True:
                child = 2 * j + 1
                if child >= size:
                    break
                if child + 1 < size and heap_values[child + 1] < heap_values[child]:
                    child += 1
                if heap_values[child] >= score:
                    break
                heap_values[j] = heap_values[child]
                heap_indices[j] = heap_indices[child]
                j = child
            heap_values[j] = score
            heap_indices[j] = i
    peak = heap_values[0]
    for j in range(size):
        if heap_values[j] > peak:
            peak = heap_values[j]
    total = _f32(0.0)
    for j in range(size):
        total += np.exp(heap_values[j] - peak)
    target = _f32(np.random.random()) * total
    chosen = heap_indices[size - 1]
    running = _f32(0.0)
    for j in range(size):
        running += np.exp(heap_values[j] - peak)
        if running > target:
            chosen = heap_indices[j]
            break
    seen[chosen] = True
    return chosen


def planes_of(projections: list[TernaryLinear]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    in_features = int(projections[0].in_features)
    groups = (in_features + GROUP - 1) // GROUP
    codes = []
    scales = []
    biases = []
    for projection in projections:
        if int(projection.in_features) != in_features:
            raise ValueError("stacked projections must share their input width")
        packed = projection.packed_weight.cpu()
        unpacked = torch.stack([(packed >> shift) & 3 for shift in (0, 2, 4, 6)], dim=-1).reshape(packed.shape[0], -1)
        padded = torch.ones(packed.shape[0], groups * GROUP, dtype=torch.uint8)
        padded[:, :in_features] = unpacked[:, :in_features]
        codes.append(padded)
        scales.append(projection.weight_scales.cpu().float())
        bias = projection.bias
        biases.append(torch.zeros(packed.shape[0]) if bias is None else bias.detach().cpu().float())
    stacked = torch.cat(codes, dim=0).reshape(-1, groups, 4, PLANE)
    planes = stacked[:, :, 0] | stacked[:, :, 1] << 2 | stacked[:, :, 2] << 4 | stacked[:, :, 3] << 6
    return (
        np.ascontiguousarray(planes.reshape(-1, groups * PLANE).numpy()),
        np.ascontiguousarray(torch.cat(scales, dim=0).numpy()),
        np.ascontiguousarray(torch.cat(biases).numpy(), dtype=np.float32),
    )


def _stack_matrices(groups: list[list[TernaryLinear]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not groups:
        return np.zeros((0, 0, 0), np.uint8), np.zeros((0, 0, 0), np.float32), np.zeros((0, 0), np.float32)
    parts = [planes_of(projections) for projections in groups]
    if len({part[0].shape for part in parts}) != 1:
        raise ValueError("the numba decoder needs every block of one kind to share its shapes")
    planes, scales, bias = (np.ascontiguousarray(np.stack([part[index] for part in parts])) for index in range(3))
    return planes, scales, bias


def _array(tensor: Tensor) -> np.ndarray:
    return tensor.detach().numpy()


def _stacked(tensors: list[Tensor], shape: tuple[int, ...]) -> np.ndarray:
    if not tensors:
        return np.zeros((0, *shape), dtype=np.float32)
    return np.ascontiguousarray(torch.stack([tensor.detach().float().cpu() for tensor in tensors]).numpy())


def _shared_shape(items: list, shape_of) -> tuple:
    shapes = {shape_of(item) for item in items}
    if len(shapes) > 1:
        raise ValueError("the numba decoder needs every block of one kind to share its shapes")
    return shapes.pop()


class CpuDecoder(StaticDecoder):
    def __init__(
        self,
        model: IvonarModel,
        max_len: int | None = None,
        sampling: bool = False,
        max_top_k: int = 256,
        speculative: bool = True,
    ) -> None:
        super().__init__(model, max_len=max_len, device="cpu", sampling=sampling, max_top_k=max_top_k)
        if self.batch_size != 1:
            raise ValueError("the numba decoder runs one sequence")
        if self.cache_dtype != torch.float32:
            raise ValueError("the numba decoder needs a float32 attention cache")
        config = model.config
        hidden = int(config.hidden_dim)
        dense = int(config.dense_dim)
        recurrent_blocks: list[tuple[int, RecurrentMixer]] = []
        attention_blocks: list[tuple[int, LatentAttention]] = []
        self.layers = np.zeros((len(model.blocks), 2), dtype=np.int64)
        for index, block in enumerate(model.blocks):
            mixer = block.mixer
            if isinstance(mixer, RecurrentMixer):
                self.layers[index] = (KIND_RECURRENT, len(recurrent_blocks))
                recurrent_blocks.append((index, mixer))
            elif isinstance(mixer, LatentAttention):
                self.layers[index] = (KIND_ATTENTION, len(attention_blocks))
                attention_blocks.append((index, mixer))
            else:
                raise TypeError(f"unsupported mixer for the numba decoder: {type(mixer).__name__}")
        blocks = list(model.blocks)
        self.norms = (
            _stacked([torch.stack([b.mixer_norm.weight, b.ffn_norm.weight]) for b in blocks], (2, hidden)),
            np.array([[b.mixer_norm.eps, b.mixer_norm.clip, b.ffn_norm.eps, b.ffn_norm.clip] for b in blocks], np.float32),
        )
        recurrent_mixers = [mixer for _, mixer in recurrent_blocks]
        attention_mixers = [mixer for _, mixer in attention_blocks]
        self.weights = (
            _stack_matrices([[m.in_proj, m.bc_dt_proj] for m in recurrent_mixers]),
            _stack_matrices([[m.out_proj] for m in recurrent_mixers]),
            _stack_matrices([[m.q_proj, m.kv_down_proj, m.k_rope_proj] for m in attention_mixers]),
            _stack_matrices([[m.k_nope_up_proj, m.v_up_proj] for m in attention_mixers]),
            _stack_matrices([[m.out_proj] for m in attention_mixers]),
            _stack_matrices([[b.ffn.gate_proj, b.ffn.up_proj] for b in blocks]),
            _stack_matrices([[b.ffn.down_proj] for b in blocks]),
        )
        mixer_width = hidden
        kv_width = 1
        widths = [hidden, dense]
        recurrent_shape = np.zeros(3, dtype=np.int64)
        if recurrent_mixers:
            heads, state_dim, head_dim, _ = _shared_shape(
                recurrent_mixers, lambda m: (m.num_heads, m.state_dim, m.head_dim, m.conv_kernel_size)
            )
            recurrent_shape[:] = (heads, state_dim, head_dim)
            mixer_width = max(mixer_width, 2 * hidden + 3 * heads * state_dim)
        self.recurrent = self._stack_recurrent(recurrent_blocks, recurrent_shape)
        attention_shape = np.zeros(6, dtype=np.int64)
        if attention_mixers:
            first = attention_mixers[0]
            attention_shape[:] = _shared_shape(
                attention_mixers, lambda m: (m.num_heads, m.head_dim, m.nope_dim, m.rope_dim, m.latent_dim, m.rope_group)
            )
            mixer_width = max(mixer_width, hidden + first.latent_dim + first.rope_keys * first.rope_dim)
            kv_width = max(kv_width, first.num_heads * first.nope_dim + hidden)
            widths.append(int(first.latent_dim))
        self.attention = self._stack_attention(attention_blocks, attention_shape)
        self.head = (
            *planes_of([model.token_io.projection]),
            _array(model.final_norm.weight.float()),
            np.array([model.final_norm.eps, model.final_norm.clip], dtype=np.float32),
        )
        drafting = speculative and sampling and model.draft is not None
        if drafting:
            widths.append(2 * hidden)
        padded = (max(widths) + GROUP - 1) // GROUP * GROUP
        rows = PREFILL_CHUNK
        self.logits_np = _array(self.logits[0])
        self.buffers = (
            np.zeros((rows, hidden), dtype=np.float32),
            np.zeros((rows, padded), dtype=np.float32),
            np.zeros((rows, padded), dtype=np.int8),
            np.zeros((rows, padded // GROUP), dtype=np.int32),
            np.zeros(rows, dtype=np.float32),
            np.zeros((rows, mixer_width), dtype=np.float32),
            np.zeros((rows, hidden), dtype=np.float32),
            np.zeros((rows, kv_width), dtype=np.float32),
            np.zeros((rows, dense), dtype=np.float32),
            self.logits_np,
        )
        self.token_np = _array(self.token)
        self.position_np = _array(self.position)
        self.seen_np = _array(self.seen[0])
        self.temperature_np = _array(self.temperature)
        self.penalty_np = _array(self.penalty)
        self.inverse_penalty_np = _array(self.inverse_penalty)
        self.top_k_np = _array(self.top_k)
        self.heap_values = np.zeros(self.max_top_k, dtype=np.float32)
        self.heap_indices = np.zeros(self.max_top_k, dtype=np.int64)
        self.threads = torch.get_num_threads()
        self._last_row = 0
        self.speculative = False
        self.speculation_note: str | None = None
        self._spec_live = False
        self._greedy = False
        self.spec_steps = 0
        self.spec_tokens = 0
        if drafting:
            self._prepare_draft(model.draft, hidden, int(model.config.vocab_size))
            self.speculative = True

    def _prepare_draft(self, draft, hidden: int, vocab: int) -> None:
        mixer, ffn = draft.block.mixer, draft.block.ffn

        def norm(module) -> tuple[np.ndarray, np.ndarray]:
            return _array(module.weight.float()), np.array([module.eps, module.clip], dtype=np.float32)

        self._draft_parts = (
            (*norm(self.model.final_norm), *norm(draft.hidden_norm), *norm(draft.embedding_norm)),
            (
                planes_of([draft.combine]),
                planes_of([mixer.q_proj, mixer.kv_down_proj, mixer.k_rope_proj]),
                planes_of([mixer.k_nope_up_proj, mixer.v_up_proj]),
                planes_of([mixer.out_proj]),
                planes_of([ffn.gate_proj, ffn.up_proj]),
                planes_of([ffn.down_proj]),
            ),
            (*norm(draft.block.mixer_norm), *norm(draft.block.ffn_norm)),
            norm(draft.final_norm),
        )
        self._draft_rope = np.ascontiguousarray(torch.view_as_real(self._rope_table(mixer)).numpy())
        self._draft_shape = np.array(
            [mixer.num_heads, mixer.head_dim, mixer.nope_dim, mixer.rope_dim, mixer.latent_dim, mixer.rope_group],
            dtype=np.int64,
        )
        self._draft_scale = np.float32(1.0 / np.sqrt(mixer.head_dim))
        rows = self.buffers[0].shape[0]
        self._draft_cache = tuple(
            np.zeros((mixer.num_heads, self.cache_rows, mixer.head_dim), dtype=np.float32) for _ in range(2)
        )
        self._draft_combined = np.zeros((rows, 2 * hidden), dtype=np.float32)
        self._draft_state = np.zeros((rows, hidden), dtype=np.float32)
        self._draft = self._draft_tuple()
        self.pair_tokens = np.zeros(2, dtype=np.int64)
        self.draft_tokens = np.zeros(2, dtype=np.int64)
        self.pair_logits = np.zeros((2, vocab), dtype=np.float32)
        self.draft_logits = np.zeros(vocab, dtype=np.float32)
        self._original_states = (self.recurrent[2], self.recurrent[6], self.recurrent[7])
        self._saved = tuple(np.zeros_like(state) for state in self._original_states)

    def _draft_tuple(self) -> tuple:
        inputs, matrices, block_norms, final = self._draft_parts
        attention = (self._draft_rope, self._draft_cache[0], self._draft_cache[1], self._draft_scale, self._draft_shape)
        return (inputs, matrices, block_norms, attention, final, self._draft_combined, self._draft_state)

    def _stack_recurrent(self, blocks: list[tuple[int, RecurrentMixer]], shape: np.ndarray) -> tuple:
        heads, state_dim, head_dim = (int(value) for value in shape)
        mixers = [mixer for _, mixer in blocks]
        taps = mixers[0].conv_kernel_size if mixers else 1
        width = heads * head_dim
        count = len(blocks)
        conv_state = torch.zeros(count, width, max(taps - 1, 0), dtype=torch.float32)
        ssm_state = torch.zeros(count, heads, state_dim, head_dim, 2, dtype=torch.float32)
        prev_force = torch.zeros(count, heads, state_dim, head_dim, dtype=torch.float32)
        for slot, (index, _) in enumerate(blocks):
            state = {
                "ssm_state": ssm_state[slot : slot + 1],
                "prev_force": prev_force[slot : slot + 1],
                "conv_state": conv_state[slot : slot + 1],
            }
            self.recurrent_states[index] = state
            self.recurrent_complex[index] = torch.view_as_complex(state["ssm_state"])
        dt_constants = np.array([[0.5 * m.dt_min, 0.5 * (m.dt_max - m.dt_min)] for m in mixers], np.float32)
        return (
            _stacked([m.conv_weight[:, 0, :] for m in mixers], (width, taps)),
            _stacked([m.conv_bias for m in mixers], (width,)),
            conv_state.numpy(),
            _stacked([-torch.nn.functional.softplus(m.log_decay.float()) for m in mixers], (heads, state_dim)),
            _stacked([m.theta for m in mixers], (heads, state_dim)),
            _stacked([m.skip.reshape(m.num_heads, m.head_dim) for m in mixers], (heads, head_dim)),
            ssm_state.numpy(),
            prev_force.numpy(),
            dt_constants.reshape(count, 2),
            shape,
        )

    def _stack_attention(self, blocks: list[tuple[int, LatentAttention]], shape: np.ndarray) -> tuple:
        heads, head_dim = int(shape[0]), int(shape[1])
        self._attention_indices = [index for index, _ in blocks]
        k_cache, v_cache = self._share_caches(torch.zeros((len(blocks), heads, self._cache_rows(), head_dim)))
        ropes = [torch.view_as_real(self.rope_tables[index]) for index in self._attention_indices]
        scales = [self.attention_scales[index] for index in self._attention_indices]
        return (
            _stacked(ropes, (self.max_len, max(head_dim // 2, 1), 2)),
            k_cache,
            v_cache,
            np.array(scales, dtype=np.float32),
            shape,
        )

    def _share_caches(self, k_cache: Tensor, v_cache: Tensor | None = None) -> tuple[np.ndarray, np.ndarray]:
        v_cache = torch.zeros_like(k_cache) if v_cache is None else v_cache
        for slot, index in enumerate(self._attention_indices):
            self.attention_caches[index] = (k_cache[slot : slot + 1], v_cache[slot : slot + 1])
        return k_cache.numpy(), v_cache.numpy()

    def _cache_rows(self) -> int:
        return min(self.max_len, INITIAL_CACHE_ROWS)

    @property
    def cache_rows(self) -> int:
        return int(self.attention[1].shape[2])

    def ensure_positions(self, positions: int) -> None:
        rows = self.cache_rows
        if positions <= rows:
            return
        if positions > self.max_len:
            raise ValueError("the decoder has no free position left")
        while rows < positions:
            rows = min(2 * rows, self.max_len)
        rope, k_cache, v_cache, scales, shape = self.attention
        grown = []
        for cache in (k_cache, v_cache):
            larger = torch.zeros((cache.shape[0], cache.shape[1], rows, cache.shape[3]))
            larger[:, :, : cache.shape[2]].copy_(torch.from_numpy(cache))
            grown.append(larger)
        self.attention = (rope, *self._share_caches(grown[0], grown[1]), scales, shape)
        if self.speculative:
            draft_grown = []
            for cache in self._draft_cache:
                larger = np.zeros((cache.shape[0], rows, cache.shape[2]), dtype=np.float32)
                larger[:, : cache.shape[1]] = cache
                draft_grown.append(larger)
            self._draft_cache = (draft_grown[0], draft_grown[1])
            self._draft = self._draft_tuple()

    @torch.no_grad()
    def prefill(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2 or input_ids.shape[0] != self.batch_size:
            raise ValueError(f"input_ids must have shape [{self.batch_size}, seq_len]")
        length = int(input_ids.shape[1])
        if length == 0 or length > self.max_len:
            raise ValueError("prompt length must lie within the decoder capacity")
        vocab = int(self.model.config.vocab_size)
        ids = np.ascontiguousarray(input_ids[0].cpu().numpy(), dtype=np.int64)
        if int(ids.min()) < 0 or int(ids.max()) >= vocab:
            raise IndexError(f"token id is out of range for vocab_size={vocab}")
        self.ensure_positions(min(length + 1, self.max_len))
        self._spec_live = False
        self._restore_states()
        for state in self.recurrent[2], self.recurrent[6], self.recurrent[7]:
            state.fill(0.0)
        with _lock:
            for start in range(0, length, PREFILL_CHUNK):
                chunk = ids[start : start + PREFILL_CHUNK]
                self._run(chunk, start)
                if self.speculative:
                    following = np.zeros(len(chunk), dtype=np.int64)
                    after = ids[start + 1 : start + 1 + len(chunk)]
                    following[: len(after)] = after
                    run_draft(self.buffers[0], len(chunk), following, start, self._draft, self.head, self.buffers)
                self._last_row = len(chunk) - 1
        self.position_np[0] = length
        self.host_position = length
        return self.logits

    def _run_step(self) -> None:
        self._settle()
        self.ensure_positions(self.host_position + 1)
        super()._run_step()

    def _step(self, length: int) -> None:
        with _lock:
            self._numba_step()
            self.position_np[0] += 1
        if self.sampling:
            self._sample()

    def _sample(self) -> None:
        with _lock:
            self.token_np[0] = sample_token(
                self.logits_np, self.seen_np, self.temperature_np[0], self.penalty_np[0],
                self.inverse_penalty_np[0], int(self.top_k_np[0]), self.heap_values, self.heap_indices,
            )

    def _numba_step(self) -> None:
        self._run(self.token_np, int(self.position_np[0]))
        self._last_row = 0

    def _run(self, tokens: np.ndarray, position: int) -> None:
        set_threads(self.threads)
        run_tokens(
            tokens, len(tokens), position, self.layers, self.norms, self.weights, self.recurrent, self.attention,
            self.head, self.buffers,
        )

    @torch.no_grad()
    def self_check(self, steps: int = 3) -> None:
        vocab = int(self.model.config.vocab_size)
        ids = torch.randint(2, vocab, (1, 6 + steps), generator=torch.Generator().manual_seed(0))
        torch_step = lambda length: StaticDecoder._step(self, self.cache_rows)
        results: dict[str, tuple[Tensor, float]] = {}
        sampling, self.sampling = self.sampling, False
        try:
            for name, step in (("numba", self._step), ("torch", torch_step)):
                self.prefill(ids[:, :5])
                self.token.copy_(ids[:, 5])
                step(self.max_len)
                logits = self.logits.clone()
                started = time.perf_counter()
                for index in range(steps):
                    self.token.copy_(ids[:, 6 + index])
                    step(self.max_len)
                results[name] = (logits, time.perf_counter() - started)
        finally:
            self.sampling = sampling
            self.reset()
        actual, numba_seconds = results["numba"]
        expected, torch_seconds = results["torch"]
        scale = float(expected.norm())
        if not bool(torch.isfinite(actual).all()) or scale == 0.0:
            raise RuntimeError("the numba decoder produced invalid numbers")
        difference = float((actual - expected).norm()) / scale
        if difference > 0.25:
            raise RuntimeError(f"the numba decoder disagrees with the torch decoder ({difference:.1e})")
        if numba_seconds >= torch_seconds:
            raise RuntimeError("the numba decoder is not faster than the torch decoder on this CPU")
        self._release_torch_weights()
        if self.speculative:
            self._check_speculation()

    def configure_sampling(
        self,
        temperature: float,
        top_k: int,
        repetition_penalty: float = 1.0,
        penalized_ids=(),
    ) -> None:
        super().configure_sampling(temperature, top_k, repetition_penalty, penalized_ids)
        effective = int(top_k) if 0 < int(top_k) <= self.max_top_k else self.max_top_k
        self._greedy = effective == 1

    def reset(self) -> None:
        super().reset()
        self._spec_live = False

    @torch.no_grad()
    def advance_many(self, count: int) -> list[int]:
        if not self.sampling:
            raise RuntimeError("this decoder was created without sampling")
        if self.speculative and self._greedy and 1 <= self.host_position and self.host_position + 2 <= self.max_len:
            return self._speculate(count)
        return super().advance_many(count)

    def _speculate(self, count: int) -> list[int]:
        tokens: list[int] = []
        with _lock:
            set_threads(self.threads)
            if not self._spec_live:
                self._bootstrap()
            temperature, penalty = self.temperature_np[0], self.penalty_np[0]
            inverse = self.inverse_penalty_np[0]
            while len(tokens) < count and self.host_position + 2 <= self.max_len:
                position = self.host_position
                self.ensure_positions(position + 2)
                run_pair(
                    self.pair_tokens, position, self.layers, self.norms, self.weights, self.recurrent, self._saved,
                    self.attention, self.head, self.buffers, self.pair_logits,
                )
                first = greedy_token(self.pair_logits[0], self.seen_np, -1, temperature, penalty, inverse)
                accepted = first == int(self.pair_tokens[1])
                second = greedy_token(self.pair_logits[1], self.seen_np, first, temperature, penalty, inverse) if accepted else first
                self.seen_np[first] = True
                self.seen_np[second] = True
                if not accepted:
                    self._swap_states()
                self.draft_tokens[0], self.draft_tokens[1] = first, second
                run_draft(self.buffers[0], 2, self.draft_tokens, position, self._draft, self.head, self.buffers)
                draft_logits(1 if accepted else 0, self._draft, self.head, self.buffers, self.draft_logits)
                kept = [first, second] if accepted else [first]
                self.pair_tokens[0] = kept[-1]
                self.pair_tokens[1] = greedy_token(self.draft_logits, self.seen_np, -1, temperature, penalty, inverse)
                self.host_position = position + len(kept)
                self.position_np[0] = self.host_position
                self.spec_steps += 1
                self.spec_tokens += len(kept)
                tokens.extend(kept)
        while len(tokens) < count:
            tokens.append(self.advance())
        return tokens

    def _bootstrap(self) -> None:
        row = self._last_row
        self.draft_tokens[0] = self.token_np[0]
        position = self.host_position - 1
        run_draft(self.buffers[0][row : row + 1], 1, self.draft_tokens, position, self._draft, self.head, self.buffers)
        draft_logits(0, self._draft, self.head, self.buffers, self.draft_logits)
        self.pair_tokens[0] = self.token_np[0]
        self.pair_tokens[1] = greedy_token(
            self.draft_logits, self.seen_np, -1, self.temperature_np[0], self.penalty_np[0], self.inverse_penalty_np[0]
        )
        self._spec_live = True

    def _swap_states(self) -> None:
        state = self.recurrent
        conv, ssm, force = self._saved
        self._saved = (state[2], state[6], state[7])
        self.recurrent = (state[0], state[1], conv, state[3], state[4], state[5], ssm, force, state[8], state[9])

    def _restore_states(self) -> None:
        if not self.speculative:
            return
        conv, ssm, force = self._original_states
        state = self.recurrent
        if state[2] is conv:
            return
        np.copyto(conv, state[2])
        np.copyto(ssm, state[6])
        np.copyto(force, state[7])
        self._saved = (state[2], state[6], state[7])
        self.recurrent = (state[0], state[1], conv, state[3], state[4], state[5], ssm, force, state[8], state[9])

    def _settle(self) -> None:
        if not self._spec_live:
            return
        self._restore_states()
        self.token_np[0] = self.pair_tokens[0]
        self._spec_live = False

    @torch.no_grad()
    def _check_speculation(self, tokens: int = 12) -> None:
        vocab = int(self.model.config.vocab_size)
        length = min(9, self.max_len - tokens - 3)
        if length < 1:
            self.speculative = False
            return
        ids = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(1))
        runs: list[list[int]] = []
        try:
            for speculate in (False, True):
                self.prefill(ids)
                self.configure_sampling(1.0, 1, 1.0)
                first = self.sample()
                rest = self._speculate(tokens) if speculate else [self.advance() for _ in range(tokens)]
                runs.append([first, *rest[:tokens]])
        finally:
            self._settle()
            self.reset()
            self._greedy = False
            self.spec_steps = self.spec_tokens = 0
        if runs[0] != runs[1]:
            self.speculative = False
            self.speculation_note = "speculative decoding disagreed with single steps on this CPU, so it is off"

    def _release_torch_weights(self) -> None:
        for projections in (
            self.recurrent_projections, self.attention_in_projections, self.attention_up_projections,
            self.ffn_projections,
        ):
            projections.clear()
        for module in self.model.modules():
            if isinstance(module, TernaryLinear):
                module._runtime_weight = None


def set_threads(count: int) -> None:
    numba.set_num_threads(max(1, min(int(count), numba.config.NUMBA_NUM_THREADS)))
