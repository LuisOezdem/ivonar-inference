pub mod pack;
pub mod pool;

use anyhow::Result;
use ivonar_model::config::Config;
use ivonar_model::reference::{Rope, DT_MAX, DT_MIN, NORM_CLIP, NORM_EPS};
use ivonar_model::weights::{Block, Mixer, Ternary, Weights, GROUP};
use pack::{detect, quantize, Activation, Kernel, Packed};
use pool::{parallel_for, SendPtr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub static LINEAR_NS: AtomicU64 = AtomicU64::new(0);
pub static MAMBA_NS: AtomicU64 = AtomicU64::new(0);
pub static ATTENTION_NS: AtomicU64 = AtomicU64::new(0);
pub static HEAD_NS: AtomicU64 = AtomicU64::new(0);

fn add(counter: &AtomicU64, start: Instant) {
    counter.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn rms_norm(x: &[f32], weight: &[f32], out: &mut [f32]) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inverse = 1.0 / (mean + NORM_EPS).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = (v * inverse).clamp(-NORM_CLIP, NORM_CLIP) * w;
    }
}

fn dense(layer: &Ternary) -> Vec<f32> {
    (0..layer.out_features).flat_map(|row| layer.dequantized_row(row)).collect()
}

struct CpuMamba {
    proj: Packed,
    out_proj: Packed,
    decay: Vec<f32>,
    theta: Vec<f32>,
    skip: Vec<f32>,
    conv_taps: Vec<f32>,
    conv_bias: Vec<f32>,
    width: usize,
}

struct CpuMla {
    proj: Packed,
    k_up: Vec<f32>,
    v_up: Vec<f32>,
    v_bias: Vec<f32>,
    out_proj: Packed,
}

enum CpuMixer {
    Mamba(CpuMamba),
    Mla(CpuMla),
}

struct CpuBlock {
    mixer_norm: Vec<f32>,
    mixer: CpuMixer,
    ffn_norm: Vec<f32>,
    gate_up: Packed,
    down: Packed,
}

struct CpuDraft {
    hidden_norm: Vec<f32>,
    embedding_norm: Vec<f32>,
    combine: Packed,
    block: CpuBlock,
    final_norm: Vec<f32>,
}

pub struct CpuModel {
    pub config: Config,
    pub kernel: Kernel,
    token_io: Packed,
    blocks: Vec<CpuBlock>,
    final_norm: Vec<f32>,
    draft: Option<CpuDraft>,
    rope: Rope,
}

fn convert_block(config: &Config, block: Block) -> CpuBlock {
    let mixer = match block.mixer {
        Mixer::Mamba(m) => CpuMixer::Mamba(CpuMamba {
            proj: Packed::from_layers(&[&m.in_proj, &m.bc_dt_proj]),
            out_proj: Packed::from_layers(&[&m.out_proj]),
            decay: m.decay,
            theta: m.theta,
            skip: m.skip,
            conv_taps: m.conv_taps,
            conv_bias: m.conv_bias,
            width: m.conv_width,
        }),
        Mixer::Mla(m) => {
            let _ = config;
            CpuMixer::Mla(CpuMla {
                proj: Packed::from_layers(&[&m.q_proj, &m.kv_down_proj, &m.k_rope_proj]),
                k_up: dense(&m.k_nope_up_proj),
                v_up: dense(&m.v_up_proj),
                v_bias: m.v_up_proj.bias.clone().unwrap_or_else(|| vec![0.0; m.v_up_proj.out_features]),
                out_proj: Packed::from_layers(&[&m.out_proj]),
            })
        }
    };
    CpuBlock {
        mixer_norm: block.mixer_norm,
        mixer,
        ffn_norm: block.ffn_norm,
        gate_up: Packed::from_layers(&[&block.ffn.gate_proj, &block.ffn.up_proj]),
        down: Packed::from_layers(&[&block.ffn.down_proj]),
    }
}

#[derive(Clone)]
struct MambaState {
    conv: Vec<f32>,
    real: Vec<f32>,
    imag: Vec<f32>,
    prev_force: Vec<f32>,
    mid: Option<[Vec<f32>; 4]>,
}

#[derive(Clone)]
struct LatentCache {
    codes: Vec<i8>,
    scales: Vec<f32>,
    rope: Vec<f32>,
}

#[derive(Clone)]
enum LayerState {
    Mamba(MambaState),
    Latent(LatentCache),
}

#[derive(Clone)]
pub struct Session {
    states: Vec<LayerState>,
    draft_cache: Option<LatentCache>,
    pub position: usize,
    pub draft_position: usize,
}

pub struct Forward {
    pub hidden: Vec<f32>,
    pub logits: Vec<Vec<f32>>,
}

impl CpuModel {
    pub fn new(weights: Weights) -> Self {
        let kernel = detect();
        let config = weights.config.clone();
        let rope = Rope::new(&config);
        let token_io = Packed::from_layers(&[&weights.token_io]);
        let blocks = weights.blocks.into_iter().map(|block| convert_block(&config, block)).collect();
        let draft = weights.draft.map(|draft| CpuDraft {
            hidden_norm: draft.hidden_norm,
            embedding_norm: draft.embedding_norm,
            combine: Packed::from_layers(&[&draft.combine]),
            block: convert_block(&config, draft.block),
            final_norm: draft.final_norm,
        });
        Self { config, kernel, token_io, blocks, final_norm: weights.final_norm, draft, rope }
    }

    pub fn kernel_bench(&self, tokens: usize, repeats: usize) -> (f64, f64) {
        let block = &self.blocks[0];
        let layer = &block.gate_up;
        let x: Vec<f32> = (0..tokens * layer.in_features).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let acts = self.quantize_rows(&x, layer.in_features);
        let mut out = vec![0.0f32; tokens * layer.out_features];
        layer.run(self.kernel, &acts, &mut out);
        let start = Instant::now();
        for _ in 0..repeats {
            layer.run(self.kernel, &acts, &mut out);
        }
        let seconds = start.elapsed().as_secs_f64() / repeats as f64;
        (seconds * 1e3, layer.planes.len() as f64 / seconds / 1e9)
    }

    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    pub fn weight_bytes(&self) -> usize {
        let mut total = self.token_io.bytes();
        let block_bytes = |block: &CpuBlock| {
            let mixer = match &block.mixer {
                CpuMixer::Mamba(m) => m.proj.bytes() + m.out_proj.bytes(),
                CpuMixer::Mla(m) => m.proj.bytes() + m.out_proj.bytes() + 4 * (m.k_up.len() + m.v_up.len()),
            };
            mixer + block.gate_up.bytes() + block.down.bytes()
        };
        for block in &self.blocks {
            total += block_bytes(block);
        }
        if let Some(draft) = &self.draft {
            total += draft.combine.bytes() + block_bytes(&draft.block);
        }
        total
    }

    pub fn session(&self) -> Session {
        let config = &self.config;
        let cells = config.num_heads * config.state_dim * config.head_dim();
        let states = self
            .blocks
            .iter()
            .map(|block| match &block.mixer {
                CpuMixer::Mamba(m) => LayerState::Mamba(MambaState {
                    conv: vec![0.0; config.hidden_dim * (m.width - 1)],
                    real: vec![0.0; cells],
                    imag: vec![0.0; cells],
                    prev_force: vec![0.0; cells],
                    mid: None,
                }),
                CpuMixer::Mla(_) => LayerState::Latent(LatentCache { codes: Vec::new(), scales: Vec::new(), rope: Vec::new() }),
            })
            .collect();
        let draft_cache = self.draft.as_ref().map(|_| LatentCache { codes: Vec::new(), scales: Vec::new(), rope: Vec::new() });
        Session { states, draft_cache, position: 0, draft_position: 0 }
    }

    fn embed(&self, token: u32) -> Vec<f32> {
        self.token_io.row(token as usize)
    }

    fn quantize_rows(&self, rows: &[f32], width: usize) -> Vec<Activation> {
        let groups = width.div_ceil(GROUP);
        let count = rows.len() / width;
        if count <= 1 {
            return vec![pack::quantize_parallel(rows, groups)];
        }
        let mut slots: Vec<Option<Activation>> = (0..count).map(|_| None).collect();
        let slot_ptr = SendPtr::new(&mut slots);
        parallel_for(count, |row| {
            let act = quantize(&rows[row * width..(row + 1) * width], groups);
            unsafe { slot_ptr.slice(row, 1)[0] = Some(act) };
        });
        slots.into_iter().map(|slot| slot.expect("quantized row")).collect()
    }

    fn linear(&self, layer: &Packed, rows: &[f32], tokens: usize) -> Vec<f32> {
        let start = Instant::now();
        let acts = self.quantize_rows(rows, layer.in_features);
        let mut out = vec![0.0f32; tokens * layer.out_features];
        layer.run(self.kernel, &acts, &mut out);
        add(&LINEAR_NS, start);
        out
    }

    fn norm_rows(&self, x: &[f32], weight: &[f32]) -> Vec<f32> {
        let hidden = weight.len();
        let mut out = vec![0.0f32; x.len()];
        let count = x.len() / hidden;
        if count <= 1 {
            rms_norm(x, weight, &mut out);
            return out;
        }
        let out_ptr = SendPtr::new(&mut out);
        parallel_for(count, |row| {
            rms_norm(&x[row * hidden..(row + 1) * hidden], weight, unsafe { out_ptr.slice(row * hidden, hidden) });
        });
        out
    }

    fn mamba(&self, mixer: &CpuMamba, state: &mut MambaState, h: &[f32], tokens: usize, capture: bool) -> Vec<f32> {
        let config = &self.config;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let head_dim = config.head_dim();
        let state_dim = config.state_dim;
        let width = mixer.width;
        let proj = self.linear(&mixer.proj, h, tokens);
        let stride = mixer.proj.out_features;
        let timer = Instant::now();
        let capture = capture && tokens > 1;
        let mut values = vec![0.0f32; tokens * hidden];
        let mut mid_conv = if capture { vec![0.0f32; state.conv.len()] } else { Vec::new() };
        {
            let values_ptr = SendPtr::new(&mut values);
            let conv_ptr = SendPtr::new(&mut state.conv);
            let mid_ptr = SendPtr::new(&mut mid_conv);
            let pieces = hidden.div_ceil(64);
            parallel_for(pieces, |piece| {
                let first = piece * 64;
                let last = (first + 64).min(hidden);
                for channel in first..last {
                    let taps = &mixer.conv_taps[channel * width..(channel + 1) * width];
                    let history = unsafe { conv_ptr.slice(channel * (width - 1), width - 1) };
                    for t in 0..tokens {
                        let input = proj[t * stride + channel];
                        let mut acc = 0.0f32;
                        for tap in 0..width - 1 {
                            acc += history[tap] * taps[tap];
                        }
                        acc += input * taps[width - 1] + mixer.conv_bias[channel];
                        history.rotate_left(1);
                        history[width - 2] = input;
                        unsafe { values_ptr.slice(t * hidden + channel, 1)[0] = silu(acc) };
                        if capture && t == 0 {
                            unsafe { mid_ptr.slice(channel * (width - 1), width - 1) }.copy_from_slice(history);
                        }
                    }
                }
            });
        }
        let cells = state.real.len();
        let mut mid_real = if capture { vec![0.0f32; cells] } else { Vec::new() };
        let mut mid_imag = if capture { vec![0.0f32; cells] } else { Vec::new() };
        let mut mid_prev = if capture { vec![0.0f32; cells] } else { Vec::new() };
        let mut y_all = vec![0.0f32; tokens * hidden];
        {
            let cell_block = state_dim * head_dim;
            let y_ptr = SendPtr::new(&mut y_all);
            let real_ptr = SendPtr::new(&mut state.real);
            let imag_ptr = SendPtr::new(&mut state.imag);
            let prev_ptr = SendPtr::new(&mut state.prev_force);
            let mid_real_ptr = SendPtr::new(&mut mid_real);
            let mid_imag_ptr = SendPtr::new(&mut mid_imag);
            let mid_prev_ptr = SendPtr::new(&mut mid_prev);
            let values_ref = &values;
            parallel_for(heads, |head| {
                let real = unsafe { real_ptr.slice(head * cell_block, cell_block) };
                let imag = unsafe { imag_ptr.slice(head * cell_block, cell_block) };
                let prev = unsafe { prev_ptr.slice(head * cell_block, cell_block) };
                for t in 0..tokens {
                    let bc_dt = &proj[t * stride + 2 * hidden..(t + 1) * stride];
                    let y = unsafe { y_ptr.slice(t * hidden + head * head_dim, head_dim) };
                    let v = &values_ref[t * hidden + head * head_dim..t * hidden + (head + 1) * head_dim];
                    let base = head * 3 * state_dim;
                    for s in 0..state_dim {
                        let b = bc_dt[base + s].tanh();
                        let c = bc_dt[base + state_dim + s].tanh();
                        let half_dt = 0.5 * DT_MIN + sigmoid(bc_dt[base + 2 * state_dim + s]) * (0.5 * (DT_MAX - DT_MIN));
                        let index = head * state_dim + s;
                        let magnitude = (half_dt * 2.0 * mixer.decay[index]).exp();
                        let (sin, cos) = (half_dt * 2.0 * mixer.theta[index]).sin_cos();
                        let ar = magnitude * cos;
                        let ai = magnitude * sin;
                        let real = &mut real[s * head_dim..(s + 1) * head_dim];
                        let imag = &mut imag[s * head_dim..(s + 1) * head_dim];
                        let prev = &mut prev[s * head_dim..(s + 1) * head_dim];
                        for d in 0..head_dim {
                            let force = b * v[d];
                            let p = prev[d];
                            let dr = (force + ar * p) * half_dt;
                            let di = ai * p * half_dt;
                            let r = real[d];
                            let i = imag[d];
                            let nr = r * ar - i * ai + dr;
                            real[d] = nr;
                            imag[d] = r * ai + i * ar + di;
                            prev[d] = force;
                            y[d] += c * nr;
                        }
                    }
                    if capture && t == 0 {
                        unsafe { mid_real_ptr.slice(head * cell_block, cell_block) }.copy_from_slice(real);
                        unsafe { mid_imag_ptr.slice(head * cell_block, cell_block) }.copy_from_slice(imag);
                        unsafe { mid_prev_ptr.slice(head * cell_block, cell_block) }.copy_from_slice(prev);
                    }
                }
            });
        }
        for t in 0..tokens {
            let gates = &proj[t * stride + hidden..t * stride + 2 * hidden];
            let y = &mut y_all[t * hidden..(t + 1) * hidden];
            let v = &values[t * hidden..(t + 1) * hidden];
            for channel in 0..hidden {
                y[channel] = (y[channel] + mixer.skip[channel] * v[channel]) * sigmoid(gates[channel]);
            }
        }
        if capture {
            state.mid = Some([mid_conv, mid_real, mid_imag, mid_prev]);
        }
        add(&MAMBA_NS, timer);
        self.linear(&mixer.out_proj, &y_all, tokens)
    }

    fn attention(&self, mixer: &CpuMla, cache: &mut LatentCache, h: &[f32], tokens: usize, start: usize) -> Vec<f32> {
        let config = &self.config;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let head_dim = config.head_dim();
        let nope = config.nope_dim();
        let rope_dim = config.rope_dim();
        let latent_dim = config.latent_dim;
        let rope_keys = config.rope_keys;
        let group = heads / rope_keys;
        let latent_groups = latent_dim.div_ceil(GROUP);
        let proj = self.linear(&mixer.proj, h, tokens);
        let stride = mixer.proj.out_features;
        let mut queries = vec![0.0f32; tokens * hidden];
        for t in 0..tokens {
            let row = &proj[t * stride..(t + 1) * stride];
            let q = &mut queries[t * hidden..(t + 1) * hidden];
            q.copy_from_slice(&row[..hidden]);
            let latent = &row[hidden..hidden + latent_dim];
            let act = quantize(latent, latent_groups);
            cache.codes.extend_from_slice(&act.codes[..latent_dim]);
            cache.scales.push(act.scale);
            let mut keys = row[hidden + latent_dim..].to_vec();
            for key in 0..rope_keys {
                self.rope.rotate(&mut keys[key * rope_dim..(key + 1) * rope_dim], start + t);
            }
            cache.rope.extend_from_slice(&keys);
            for head in 0..heads {
                self.rope.rotate(&mut q[head * head_dim + nope..(head + 1) * head_dim], start + t);
            }
        }
        let scale = 1.0 / (head_dim as f32).sqrt();
        let timer = Instant::now();
        let mut mixed = vec![0.0f32; tokens * hidden];
        let cache_ref = &*cache;
        let mixed_ptr = SendPtr::new(&mut mixed);
        parallel_for(tokens * heads, |slot| {
            let out = unsafe { mixed_ptr.slice(slot * head_dim, head_dim) };
            let t = slot / heads;
            let head = slot % heads;
            let q = &queries[t * hidden + head * head_dim..t * hidden + (head + 1) * head_dim];
            let mut absorbed = vec![0.0f32; latent_dim];
            for r in 0..nope {
                let weight = q[r];
                let row = &mixer.k_up[(head * nope + r) * latent_dim..(head * nope + r + 1) * latent_dim];
                for (a, w) in absorbed.iter_mut().zip(row) {
                    *a += weight * w;
                }
            }
            let q_rope = &q[nope..];
            let key = head / group;
            let length = start + t + 1;
            let mut scores = Vec::with_capacity(length);
            let mut peak = f32::NEG_INFINITY;
            for position in 0..length {
                let codes = &cache_ref.codes[position * latent_dim..(position + 1) * latent_dim];
                let mut latent_dot = 0.0f32;
                for (a, c) in absorbed.iter().zip(codes) {
                    latent_dot += a * *c as f32;
                }
                let k = &cache_ref.rope[(position * rope_keys + key) * rope_dim..(position * rope_keys + key + 1) * rope_dim];
                let rope_dot: f32 = q_rope.iter().zip(k).map(|(a, b)| a * b).sum();
                let score = (latent_dot * cache_ref.scales[position] + rope_dot) * scale;
                peak = peak.max(score);
                scores.push(score);
            }
            let mut total = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - peak).exp();
                total += *score;
            }
            let mut weighted = vec![0.0f32; latent_dim];
            for (position, weight) in scores.iter().enumerate() {
                let factor = weight / total * cache_ref.scales[position];
                let codes = &cache_ref.codes[position * latent_dim..(position + 1) * latent_dim];
                for (w, c) in weighted.iter_mut().zip(codes) {
                    *w += factor * *c as f32;
                }
            }
            for (d, o) in out.iter_mut().enumerate() {
                let row = &mixer.v_up[(head * head_dim + d) * latent_dim..(head * head_dim + d + 1) * latent_dim];
                *o = row.iter().zip(&weighted).map(|(a, b)| a * b).sum::<f32>() + mixer.v_bias[head * head_dim + d];
            }
        });
        add(&ATTENTION_NS, timer);
        self.linear(&mixer.out_proj, &mixed, tokens)
    }

    fn ffn(&self, block: &CpuBlock, x: &[f32], tokens: usize) -> Vec<f32> {
        let h = self.norm_rows(x, &block.ffn_norm);
        let gate_up = self.linear(&block.gate_up, &h, tokens);
        let dense = self.config.dense_dim;
        let mut product = vec![0.0f32; tokens * dense];
        let product_ptr = SendPtr::new(&mut product);
        let pieces = (tokens * dense).div_ceil(2048);
        parallel_for(pieces, |piece| {
            let start = piece * 2048;
            let end = (start + 2048).min(tokens * dense);
            let out = unsafe { product_ptr.slice(start, end - start) };
            for (offset, o) in out.iter_mut().enumerate() {
                let index = start + offset;
                let t = index / dense;
                let i = index % dense;
                let row = &gate_up[t * 2 * dense..];
                *o = silu(row[i]) * row[dense + i];
            }
        });
        self.linear(&block.down, &product, tokens)
    }

    fn run_block(&self, block: &CpuBlock, state: &mut LayerState, x: &mut [f32], tokens: usize, start: usize, capture: bool) {
        let h = self.norm_rows(x, &block.mixer_norm);
        let mixed = match (&block.mixer, state) {
            (CpuMixer::Mamba(m), LayerState::Mamba(s)) => self.mamba(m, s, &h, tokens, capture),
            (CpuMixer::Mla(m), LayerState::Latent(c)) => self.attention(m, c, &h, tokens, start),
            _ => unreachable!(),
        };
        for (a, b) in x.iter_mut().zip(&mixed) {
            *a += b;
        }
        let out = self.ffn(block, x, tokens);
        for (a, b) in x.iter_mut().zip(&out) {
            *a += b;
        }
    }

    pub fn forward(&self, session: &mut Session, tokens: &[u32], all_logits: bool, capture: bool) -> Forward {
        let hidden = self.config.hidden_dim;
        let count = tokens.len();
        let mut x: Vec<f32> = tokens.iter().flat_map(|t| self.embed(*t)).collect();
        let start = session.position;
        for (block, state) in self.blocks.iter().zip(session.states.iter_mut()) {
            self.run_block(block, state, &mut x, count, start, capture);
        }
        session.position += count;
        let normed = self.norm_rows(&x, &self.final_norm);
        let first = if all_logits { 0 } else { count - 1 };
        let timer = Instant::now();
        let logits = self.linear(&self.token_io, &normed[first * hidden..], count - first);
        add(&HEAD_NS, timer);
        let vocab = self.config.vocab_size;
        Forward { hidden: normed, logits: logits.chunks(vocab).map(|c| c.to_vec()).collect() }
    }

    pub fn draft(&self, session: &mut Session, hidden_states: &[f32], next_tokens: &[u32]) -> Result<Vec<f32>> {
        let draft = self.draft.as_ref().ok_or_else(|| anyhow::anyhow!("this model has no draft head"))?;
        let hidden = self.config.hidden_dim;
        let count = next_tokens.len();
        let mut combined = vec![0.0f32; count * 2 * hidden];
        for t in 0..count {
            let row = &mut combined[t * 2 * hidden..(t + 1) * 2 * hidden];
            rms_norm(&hidden_states[t * hidden..(t + 1) * hidden], &draft.hidden_norm, &mut row[..hidden]);
            rms_norm(&self.embed(next_tokens[t]), &draft.embedding_norm, &mut row[hidden..]);
        }
        let mut x = self.linear(&draft.combine, &combined, count);
        let start = session.draft_position;
        let mut state = LayerState::Latent(session.draft_cache.take().expect("draft cache"));
        self.run_block(&draft.block, &mut state, &mut x, count, start, false);
        if let LayerState::Latent(cache) = state {
            session.draft_cache = Some(cache);
        }
        session.draft_position += count;
        let last = self.norm_rows(&x[(count - 1) * hidden..], &draft.final_norm);
        Ok(self.linear(&self.token_io, &last, 1))
    }
}

impl Session {
    pub fn rollback_to_mid(&mut self, position: usize, latent_dim: usize, rope_width: usize) {
        for state in self.states.iter_mut() {
            match state {
                LayerState::Mamba(m) => {
                    if let Some([conv, real, imag, prev]) = m.mid.take() {
                        m.conv = conv;
                        m.real = real;
                        m.imag = imag;
                        m.prev_force = prev;
                    }
                }
                LayerState::Latent(cache) => {
                    cache.codes.truncate(position * latent_dim);
                    cache.scales.truncate(position);
                    cache.rope.truncate(position * rope_width);
                }
            }
        }
        self.position = position;
    }

    pub fn drop_mid(&mut self) {
        for state in self.states.iter_mut() {
            if let LayerState::Mamba(m) = state {
                m.mid = None;
            }
        }
    }
}
