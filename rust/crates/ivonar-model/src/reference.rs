use crate::config::{Config, RopeScaling};
use crate::weights::{Block, Ffn, Mamba, Mixer, Mla, Ternary, Weights, GROUP};
use rayon::prelude::*;

pub const ACT_EPS: f32 = 1e-5;
pub const NORM_EPS: f32 = 1e-6;
pub const NORM_CLIP: f32 = 8.0;
pub const DT_MIN: f32 = 1e-3;
pub const DT_MAX: f32 = 0.1;

pub fn quantize(x: &[f32]) -> (Vec<i8>, f32) {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = (amax / 127.0).max(ACT_EPS);
    let codes = x.iter().map(|v| (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8).collect();
    (codes, scale)
}

pub fn row_dot(layer: &Ternary, row: usize, codes: &[i8]) -> f32 {
    let bytes = &layer.packed[row * layer.row_bytes..(row + 1) * layer.row_bytes];
    let scales = &layer.scales[row * layer.groups..(row + 1) * layer.groups];
    let mut total = 0.0f32;
    for (group, scale) in scales.iter().enumerate() {
        let start = group * GROUP;
        let end = (start + GROUP).min(layer.in_features);
        let mut sum = 0i32;
        for column in start..end {
            let code = (bytes[column >> 2] >> ((column & 3) * 2)) & 3;
            sum += (code as i32 - 1) * codes[column] as i32;
        }
        total += sum as f32 * scale;
    }
    total
}

pub fn linear(layer: &Ternary, x: &[f32]) -> Vec<f32> {
    let (codes, scale) = quantize(x);
    let mut out = vec![0.0f32; layer.out_features];
    out.par_iter_mut().enumerate().with_min_len(64).for_each(|(row, value)| {
        *value = row_dot(layer, row, &codes) * scale + layer.bias.as_ref().map_or(0.0, |b| b[row]);
    });
    out
}

pub fn rms_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inverse = 1.0 / (mean + NORM_EPS).sqrt();
    x.iter().zip(weight).map(|(v, w)| (v * inverse).clamp(-NORM_CLIP, NORM_CLIP) * w).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct Rope {
    pub inv_freq: Vec<f32>,
    pub ratio: f32,
}

impl Rope {
    pub fn new(config: &Config) -> Self {
        let rope_dim = config.rope_dim();
        let pairs = rope_dim / 2;
        let mut inv_freq: Vec<f32> = (0..pairs)
            .map(|j| 1.0 / config.rope_base.powf((2 * j) as f32 / rope_dim as f32))
            .collect();
        let ratio = if config.seq_len > config.base_context {
            config.seq_len as f32 / config.base_context as f32
        } else {
            1.0
        };
        let mut position_ratio = 1.0;
        if ratio > 1.0 {
            match config.rope_scaling {
                RopeScaling::Linear => position_ratio = ratio,
                RopeScaling::YarnLike => {
                    for (j, value) in inv_freq.iter_mut().enumerate() {
                        let ramp = if pairs > 1 { j as f32 / (pairs - 1) as f32 } else { 0.0 };
                        *value /= 1.0 + (ratio - 1.0) * ramp * ramp;
                    }
                }
                RopeScaling::None => {}
            }
        }
        Self { inv_freq, ratio: position_ratio }
    }

    pub fn rotate(&self, values: &mut [f32], position: usize) {
        let scaled = if self.ratio == 1.0 { position as f32 } else { position as f32 / self.ratio };
        for (pair, inv) in self.inv_freq.iter().enumerate() {
            let angle = scaled * inv;
            let (sin, cos) = angle.sin_cos();
            let even = values[2 * pair];
            let odd = values[2 * pair + 1];
            values[2 * pair] = even * cos - odd * sin;
            values[2 * pair + 1] = even * sin + odd * cos;
        }
    }
}

pub struct MambaState {
    pub conv: Vec<f32>,
    pub real: Vec<f32>,
    pub imag: Vec<f32>,
    pub prev_force: Vec<f32>,
}

pub struct AttentionState {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

pub enum LayerState {
    Mamba(MambaState),
    Attention(AttentionState),
}

pub struct Decoder<'a> {
    pub weights: &'a Weights,
    pub rope: Rope,
    pub states: Vec<LayerState>,
    pub position: usize,
}

fn mamba_step(config: &Config, mixer: &Mamba, state: &mut MambaState, h: &[f32]) -> Vec<f32> {
    let hidden = config.hidden_dim;
    let heads = config.num_heads;
    let head_dim = config.head_dim();
    let state_dim = config.state_dim;
    let width = mixer.conv_width;
    let value_gate = linear(&mixer.in_proj, h);
    let bc_dt = linear(&mixer.bc_dt_proj, h);
    let mut value = vec![0.0f32; hidden];
    for channel in 0..hidden {
        let taps = &mixer.conv_taps[channel * width..(channel + 1) * width];
        let history = &mut state.conv[channel * (width - 1)..(channel + 1) * (width - 1)];
        let mut acc = 0.0f32;
        for tap in 0..width - 1 {
            acc += history[tap] * taps[tap];
        }
        acc += value_gate[channel] * taps[width - 1];
        acc += mixer.conv_bias[channel];
        history.rotate_left(1);
        history[width - 2] = value_gate[channel];
        value[channel] = silu(acc);
    }
    let mut y = vec![0.0f32; hidden];
    for head in 0..heads {
        for s in 0..state_dim {
            let base = head * 3 * state_dim;
            let b = bc_dt[base + s].tanh();
            let c = bc_dt[base + state_dim + s].tanh();
            let half_dt = 0.5 * DT_MIN + sigmoid(bc_dt[base + 2 * state_dim + s]) * (0.5 * (DT_MAX - DT_MIN));
            let index = head * state_dim + s;
            let exponent_real = half_dt * 2.0 * mixer.decay[index];
            let exponent_imag = half_dt * 2.0 * mixer.theta[index];
            let magnitude = exponent_real.exp();
            let (sin, cos) = exponent_imag.sin_cos();
            let alpha_real = magnitude * cos;
            let alpha_imag = magnitude * sin;
            for d in 0..head_dim {
                let cell = (index) * head_dim + d;
                let force = b * value[head * head_dim + d];
                let prev = state.prev_force[cell];
                let drive_real = (force + alpha_real * prev) * half_dt;
                let drive_imag = (alpha_imag * prev) * half_dt;
                let real = state.real[cell];
                let imag = state.imag[cell];
                state.real[cell] = real * alpha_real - imag * alpha_imag + drive_real;
                state.imag[cell] = real * alpha_imag + imag * alpha_real + drive_imag;
                state.prev_force[cell] = force;
                y[head * head_dim + d] += c * state.real[cell];
            }
        }
    }
    for channel in 0..hidden {
        let gate = sigmoid(value_gate[hidden + channel]);
        y[channel] = (y[channel] + mixer.skip[channel] * value[channel]) * gate;
    }
    linear(&mixer.out_proj, &y)
}

fn attention_step(config: &Config, rope: &Rope, mixer: &Mla, state: &mut AttentionState, h: &[f32], position: usize) -> Vec<f32> {
    let heads = config.num_heads;
    let head_dim = config.head_dim();
    let nope = config.nope_dim();
    let rope_dim = config.rope_dim();
    let group = heads / config.rope_keys;
    let mut q = linear(&mixer.q_proj, h);
    let latent = linear(&mixer.kv_down_proj, h);
    let k_rope = linear(&mixer.k_rope_proj, h);
    let k_nope = linear(&mixer.k_nope_up_proj, &latent);
    let v = linear(&mixer.v_up_proj, &latent);
    let mut key = vec![0.0f32; heads * head_dim];
    for head in 0..heads {
        let out = &mut key[head * head_dim..(head + 1) * head_dim];
        out[..nope].copy_from_slice(&k_nope[head * nope..(head + 1) * nope]);
        let shared = head / group;
        out[nope..].copy_from_slice(&k_rope[shared * rope_dim..(shared + 1) * rope_dim]);
        rope.rotate(&mut out[nope..], position);
        rope.rotate(&mut q[head * head_dim + nope..(head + 1) * head_dim], position);
    }
    state.keys.extend_from_slice(&key);
    state.values.extend_from_slice(&v);
    let length = position + 1;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut y = vec![0.0f32; heads * head_dim];
    y.par_chunks_mut(head_dim).enumerate().for_each(|(head, out)| {
        let query = &q[head * head_dim..(head + 1) * head_dim];
        let mut scores = Vec::with_capacity(length);
        let mut peak = f32::NEG_INFINITY;
        for row in 0..length {
            let k = &state.keys[(row * heads + head) * head_dim..(row * heads + head + 1) * head_dim];
            let score = query.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
            peak = peak.max(score);
            scores.push(score);
        }
        let mut total = 0.0f32;
        for score in scores.iter_mut() {
            *score = (*score - peak).exp();
            total += *score;
        }
        for (row, weight) in scores.iter().enumerate() {
            let values = &state.values[(row * heads + head) * head_dim..(row * heads + head + 1) * head_dim];
            let weight = weight / total;
            for (o, value) in out.iter_mut().zip(values) {
                *o += weight * value;
            }
        }
    });
    linear(&mixer.out_proj, &y)
}

fn ffn_step(ffn: &Ffn, h: &[f32]) -> Vec<f32> {
    let gate = linear(&ffn.gate_proj, h);
    let up = linear(&ffn.up_proj, h);
    let product: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
    linear(&ffn.down_proj, &product)
}

pub fn embed(weights: &Weights, token: u32) -> Vec<f32> {
    weights.token_io.dequantized_row(token as usize)
}

fn new_state(config: &Config, block: &Block) -> LayerState {
    match &block.mixer {
        Mixer::Mamba(mixer) => {
            let cells = config.num_heads * config.state_dim * config.head_dim();
            LayerState::Mamba(MambaState {
                conv: vec![0.0; config.hidden_dim * (mixer.conv_width - 1)],
                real: vec![0.0; cells],
                imag: vec![0.0; cells],
                prev_force: vec![0.0; cells],
            })
        }
        Mixer::Mla(_) => LayerState::Attention(AttentionState { keys: Vec::new(), values: Vec::new() }),
    }
}

impl<'a> Decoder<'a> {
    pub fn new(weights: &'a Weights) -> Self {
        let config = &weights.config;
        Self {
            weights,
            rope: Rope::new(config),
            states: weights.blocks.iter().map(|block| new_state(config, block)).collect(),
            position: 0,
        }
    }

    pub fn hidden(&mut self, token: u32) -> Vec<f32> {
        let weights = self.weights;
        let config = &weights.config;
        let mut x = embed(weights, token);
        for (block, state) in weights.blocks.iter().zip(self.states.iter_mut()) {
            let h = rms_norm(&x, &block.mixer_norm);
            let mixed = match (&block.mixer, state) {
                (Mixer::Mamba(mixer), LayerState::Mamba(state)) => mamba_step(config, mixer, state, &h),
                (Mixer::Mla(mixer), LayerState::Attention(state)) => {
                    attention_step(config, &self.rope, mixer, state, &h, self.position)
                }
                _ => unreachable!(),
            };
            for (a, b) in x.iter_mut().zip(&mixed) {
                *a += b;
            }
            let h = rms_norm(&x, &block.ffn_norm);
            let out = ffn_step(&block.ffn, &h);
            for (a, b) in x.iter_mut().zip(&out) {
                *a += b;
            }
        }
        self.position += 1;
        x
    }

    pub fn step(&mut self, token: u32) -> Vec<f32> {
        let x = self.hidden(token);
        let normed = rms_norm(&x, &self.weights.final_norm);
        linear(&self.weights.token_io, &normed)
    }
}
