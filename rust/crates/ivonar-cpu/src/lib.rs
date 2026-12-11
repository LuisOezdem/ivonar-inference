pub mod pack;
pub mod pool;

use anyhow::Result;
use ivonar_model::config::Config;
use ivonar_model::reference::{Rope, DT_MAX, DT_MIN, NORM_CLIP, NORM_EPS};
use ivonar_model::weights::{Block, Mixer, Ternary, Weights, GROUP};
use pack::{detect, quantize, Activation, Kernel, Packed};
use pool::{parallel_for, pool, SendPtr};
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

thread_local! {
    static ATTEND: std::cell::RefCell<[Vec<f32>; 2]> = const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
}

const BATCH: usize = 192;
const TILE: usize = 6;
const SCORE_FLOATS: usize = 1 << 20;
const SCORE_SPAN: usize = 16;
#[cfg(target_arch = "x86_64")]
const SWEEP: usize = 6;
#[cfg(target_arch = "x86_64")]
const BLEND_SPAN: usize = 32;

fn aligned(buffer: &mut Vec<f32>, length: usize) -> &mut [f32] {
    if buffer.len() < length + 15 {
        buffer.resize(length + 15, 0.0);
    }
    let skip = buffer.as_ptr().align_offset(64).min(15);
    &mut buffer[skip..skip + length]
}

thread_local! {
    static SPARE: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

const SPARE_LIMIT: usize = 24;
const SPARE_FLOATS: usize = 1 << 20;

fn lease(length: usize) -> Vec<f32> {
    let mut buffer = SPARE.with(|spare| spare.borrow_mut().pop()).unwrap_or_default();
    if buffer.len() < length {
        buffer.resize(length, 0.0);
    } else {
        buffer.truncate(length);
    }
    buffer
}

fn lease_zeroed(length: usize) -> Vec<f32> {
    let mut buffer = SPARE.with(|spare| spare.borrow_mut().pop()).unwrap_or_default();
    buffer.clear();
    buffer.resize(length, 0.0);
    buffer
}

fn recycle(buffer: Vec<f32>) {
    if buffer.capacity() == 0 || buffer.capacity() > SPARE_FLOATS {
        return;
    }
    SPARE.with(|spare| {
        let mut spare = spare.borrow_mut();
        if spare.len() < SPARE_LIMIT {
            spare.push(buffer);
        }
    });
}

fn wide_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn empty_sum() -> f32 {
    std::iter::empty::<f32>().sum()
}

fn spin(values: &mut [f32], table: &[(f32, f32)]) {
    for (pair, (sin, cos)) in table.iter().enumerate() {
        let even = values[2 * pair];
        let odd = values[2 * pair + 1];
        values[2 * pair] = even * cos - odd * sin;
        values[2 * pair + 1] = even * sin + odd * cos;
    }
}

fn scores_scalar(absorbed: &[f32], codes: &[i8], q_rope: &[f32], rope: &[f32], rope_stride: usize, scales: &[f32], scale: f32, first: usize, scores: &mut [f32]) {
    let latent = absorbed.len();
    let width = q_rope.len();
    for position in first..scores.len() {
        let row = &codes[position * latent..(position + 1) * latent];
        let mut latent_dot = 0.0f32;
        for (a, c) in absorbed.iter().zip(row) {
            latent_dot += a * *c as f32;
        }
        let k = &rope[position * rope_stride..position * rope_stride + width];
        let rope_dot: f32 = q_rope.iter().zip(k).map(|(a, b)| a * b).sum();
        scores[position] = (latent_dot * scales[position] + rope_dot) * scale;
    }
}

fn spread_scalar<T: Copy + Into<f32>>(rows: &[T], stride: usize, first: usize, out: &mut [f32]) {
    for (column, lanes) in out.chunks_exact_mut(SCORE_SPAN).enumerate().skip(first) {
        for (lane, value) in lanes.iter_mut().enumerate() {
            *value = rows[lane * stride + column].into();
        }
    }
}

fn dots_scalar(columns: &[f32], weights: &[f32], init: f32) -> [f32; SCORE_SPAN] {
    let mut dots = [init; SCORE_SPAN];
    for (weight, column) in weights.iter().zip(columns.chunks_exact(SCORE_SPAN)) {
        for (dot, value) in dots.iter_mut().zip(column) {
            *dot += weight * value;
        }
    }
    dots
}

fn blend_scalar(weighted: &mut [f32], codes: &[i8], factors: &[f32]) {
    let latent = weighted.len();
    for (position, factor) in factors.iter().enumerate() {
        let row = &codes[position * latent..(position + 1) * latent];
        for (w, c) in weighted.iter_mut().zip(row) {
            *w += factor * *c as f32;
        }
    }
}

fn trit(bytes: &[u8], index: usize) -> f32 {
    ((bytes[index >> 2] >> ((index & 3) * 2)) & 3) as f32 - 1.0
}

fn project_scalar(columns: &Columns, head: usize, shared: &[f32], bias: &[f32], first: usize, out: &mut [f32]) {
    let codes = columns.codes(head);
    let scales = columns.scales(head);
    let lanes = columns.lanes;
    let stride = columns.column_bytes;
    for d in first..out.len() {
        let dot: f32 = shared
            .iter()
            .enumerate()
            .map(|(column, b)| (trit(&codes[column * stride..(column + 1) * stride], d) * scales[column / GROUP * lanes + d]) * b)
            .sum();
        out[d] = dot + bias[d];
    }
}

struct Columns {
    codes: Vec<u8>,
    scales: Vec<f32>,
    width: usize,
    groups: usize,
    lanes: usize,
    column_bytes: usize,
}

impl Columns {
    fn new(layer: &Ternary, lanes: usize) -> Self {
        let width = layer.in_features;
        let groups = layer.groups;
        let heads = layer.out_features / lanes.max(1);
        let column_bytes = lanes.div_ceil(4);
        let mut codes = vec![0u8; heads * width * column_bytes];
        let mut scales = Vec::with_capacity(heads * groups * lanes);
        for head in 0..heads {
            for column in 0..width {
                let bytes = &mut codes[(head * width + column) * column_bytes..(head * width + column + 1) * column_bytes];
                for d in 0..lanes {
                    bytes[d >> 2] |= layer.code(head * lanes + d, column) << ((d & 3) * 2);
                }
            }
            for group in 0..groups {
                scales.extend((0..lanes).map(|d| layer.scales[(head * lanes + d) * groups + group]));
            }
        }
        Self { codes, scales, width, groups, lanes, column_bytes }
    }

    fn codes(&self, head: usize) -> &[u8] {
        let block = self.width * self.column_bytes;
        &self.codes[head * block..(head + 1) * block]
    }

    fn scales(&self, head: usize) -> &[f32] {
        let block = self.groups * self.lanes;
        &self.scales[head * block..(head + 1) * block]
    }

    fn bytes(&self) -> usize {
        self.codes.len() + 4 * self.scales.len()
    }
}

struct Signs {
    codes: Vec<u8>,
    scales: Vec<f32>,
    row_bytes: usize,
    groups: usize,
}

impl Signs {
    fn new(layer: &Ternary) -> Self {
        Self { codes: layer.packed.clone(), scales: layer.scales.clone(), row_bytes: layer.row_bytes, groups: layer.groups }
    }

    fn row(&self, row: usize) -> &[u8] {
        &self.codes[row * self.row_bytes..(row + 1) * self.row_bytes]
    }

    fn row_scales(&self, row: usize) -> &[f32] {
        &self.scales[row * self.groups..(row + 1) * self.groups]
    }

    fn bytes(&self) -> usize {
        self.codes.len() + 4 * self.scales.len()
    }
}

fn axpy_scalar(target: &mut [f32], codes: &[u8], scales: &[f32], weight: f32, first: usize) {
    for column in first..target.len() {
        target[column] += weight * (trit(codes, column) * scales[column / GROUP]);
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose(rows: &mut [__m256; 8]) {
        let t0 = _mm256_unpacklo_ps(rows[0], rows[1]);
        let t1 = _mm256_unpackhi_ps(rows[0], rows[1]);
        let t2 = _mm256_unpacklo_ps(rows[2], rows[3]);
        let t3 = _mm256_unpackhi_ps(rows[2], rows[3]);
        let t4 = _mm256_unpacklo_ps(rows[4], rows[5]);
        let t5 = _mm256_unpackhi_ps(rows[4], rows[5]);
        let t6 = _mm256_unpacklo_ps(rows[6], rows[7]);
        let t7 = _mm256_unpackhi_ps(rows[6], rows[7]);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        rows[0] = _mm256_permute2f128_ps::<0x20>(u0, u4);
        rows[1] = _mm256_permute2f128_ps::<0x20>(u1, u5);
        rows[2] = _mm256_permute2f128_ps::<0x20>(u2, u6);
        rows[3] = _mm256_permute2f128_ps::<0x20>(u3, u7);
        rows[4] = _mm256_permute2f128_ps::<0x31>(u0, u4);
        rows[5] = _mm256_permute2f128_ps::<0x31>(u1, u5);
        rows[6] = _mm256_permute2f128_ps::<0x31>(u2, u6);
        rows[7] = _mm256_permute2f128_ps::<0x31>(u3, u7);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn codes(pointer: *const i8) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(pointer as *const __m128i)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn turn(block: &mut [__m256; 8], out: *mut f32) {
        transpose(block);
        for (offset, values) in block.iter().enumerate() {
            _mm256_storeu_ps(out.add(offset * super::SCORE_SPAN), *values);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn spread_i8(rows: *const i8, stride: usize, count: usize, out: *mut f32) -> usize {
        let whole = count / 8 * 8;
        for half in 0..super::SCORE_SPAN / 8 {
            let mut column = 0;
            while column < whole {
                let mut block = [_mm256_setzero_ps(); 8];
                for (lane, slot) in block.iter_mut().enumerate() {
                    *slot = codes(rows.add((half * 8 + lane) * stride + column));
                }
                turn(&mut block, out.add(column * super::SCORE_SPAN + half * 8));
                column += 8;
            }
        }
        whole
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn spread_f32(rows: *const f32, stride: usize, count: usize, out: *mut f32) -> usize {
        let whole = count / 8 * 8;
        for half in 0..super::SCORE_SPAN / 8 {
            let mut column = 0;
            while column < whole {
                let mut block = [_mm256_setzero_ps(); 8];
                for (lane, slot) in block.iter_mut().enumerate() {
                    *slot = _mm256_loadu_ps(rows.add((half * 8 + lane) * stride + column));
                }
                turn(&mut block, out.add(column * super::SCORE_SPAN + half * 8));
                column += 8;
            }
        }
        whole
    }

    const SPAN: usize = super::SCORE_SPAN;
    const HALVES: usize = SPAN / 8;

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn score<const N: usize>(columns: *const f32, absorbed: [*const f32; N], latent: usize, keys: [*const f32; N], q_rope: [*const f32; N], rope_dim: usize, scales: *const f32, scale: f32, init: f32, out: [*mut f32; N]) {
        let mut latent_dots = [[_mm256_setzero_ps(); HALVES]; N];
        for column in 0..latent {
            let mut lanes = [_mm256_setzero_ps(); HALVES];
            for (half, lane) in lanes.iter_mut().enumerate() {
                *lane = _mm256_loadu_ps(columns.add(column * SPAN + half * 8));
            }
            for (dots, weights) in latent_dots.iter_mut().zip(&absorbed) {
                let weight = _mm256_set1_ps(*weights.add(column));
                for (dot, lane) in dots.iter_mut().zip(&lanes) {
                    *dot = _mm256_add_ps(*dot, _mm256_mul_ps(weight, *lane));
                }
            }
        }
        let mut rope_dots = [[_mm256_set1_ps(init); HALVES]; N];
        for column in 0..rope_dim {
            for ((dots, weights), key) in rope_dots.iter_mut().zip(&q_rope).zip(&keys) {
                let weight = _mm256_set1_ps(*weights.add(column));
                for (half, dot) in dots.iter_mut().enumerate() {
                    *dot = _mm256_add_ps(*dot, _mm256_mul_ps(_mm256_loadu_ps(key.add(column * SPAN + half * 8)), weight));
                }
            }
        }
        let factor = _mm256_set1_ps(scale);
        for ((latent_dot, rope_dot), target) in latent_dots.iter().zip(&rope_dots).zip(&out) {
            for half in 0..HALVES {
                let scaled = _mm256_mul_ps(latent_dot[half], _mm256_loadu_ps(scales.add(half * 8)));
                _mm256_storeu_ps(target.add(half * 8), _mm256_mul_ps(_mm256_add_ps(scaled, rope_dot[half]), factor));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn trits(pointer: *const u8) -> __m256 {
        let bits = _mm256_set1_epi32((pointer as *const u16).read_unaligned() as i32);
        let shifted = _mm256_srlv_epi32(bits, _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
        let code = _mm256_and_si256(shifted, _mm256_set1_epi32(3));
        _mm256_cvtepi32_ps(_mm256_sub_epi32(code, _mm256_set1_epi32(1)))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy(target: &mut [f32], row: &[u8], scales: &[f32], weight: f32) -> usize {
        let whole = target.len() / 8 * 8;
        let factor = _mm256_set1_ps(weight);
        let pointer = target.as_mut_ptr();
        let mut column = 0;
        while column < whole {
            let scale = _mm256_set1_ps(*scales.get_unchecked(column / super::GROUP));
            let value = _mm256_mul_ps(factor, _mm256_mul_ps(trits(row.as_ptr().add(column / 4)), scale));
            _mm256_storeu_ps(pointer.add(column), _mm256_add_ps(_mm256_loadu_ps(pointer.add(column)), value));
            column += 8;
        }
        whole
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn grid<const S: usize, const V: usize>(sums: *mut f32, width: usize, first: usize, whole: usize, rows: *const i8, factors: *const f32, stride: usize, count: usize) -> usize {
        let mut column = first;
        while column + 8 * V <= whole {
            let mut acc = [[_mm256_setzero_ps(); V]; S];
            for (s, row) in acc.iter_mut().enumerate() {
                for (v, sum) in row.iter_mut().enumerate() {
                    *sum = _mm256_loadu_ps(sums.add(s * width + column + 8 * v));
                }
            }
            for position in 0..count {
                let mut lanes = [_mm256_setzero_ps(); V];
                for (v, lane) in lanes.iter_mut().enumerate() {
                    *lane = codes(rows.add(position * width + column + 8 * v));
                }
                for (s, row) in acc.iter_mut().enumerate() {
                    let factor = _mm256_set1_ps(*factors.add(s * stride + position));
                    for (sum, lane) in row.iter_mut().zip(&lanes) {
                        *sum = _mm256_add_ps(*sum, _mm256_mul_ps(factor, *lane));
                    }
                }
            }
            for (s, row) in acc.iter().enumerate() {
                for (v, sum) in row.iter().enumerate() {
                    _mm256_storeu_ps(sums.add(s * width + column + 8 * v), *sum);
                }
            }
            column += 8 * V;
        }
        column
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn strip<const S: usize, const V: usize>(sums: *mut f32, width: usize, rows: *const i8, factors: *const f32, stride: usize, count: usize) {
        let whole = width / 8 * 8;
        let column = grid::<S, V>(sums, width, 0, whole, rows, factors, stride, count);
        grid::<S, 1>(sums, width, column, whole, rows, factors, stride, count);
        for s in 0..S {
            for column in whole..width {
                for position in 0..count {
                    *sums.add(s * width + column) += *factors.add(s * stride + position) * *rows.add(position * width + column) as f32;
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn blend(sums: &mut [f32], width: usize, codes_start: *const i8, factors: *const f32, stride: usize, count: usize) {
        let slots = sums.len() / width;
        let mut position = 0;
        while position < count {
            let span = super::BLEND_SPAN.min(count - position);
            let rows = codes_start.add(position * width);
            let mut slot = 0;
            while slot < slots {
                let group = (slots - slot).min(6);
                let target = sums.as_mut_ptr().add(slot * width);
                let weights = factors.add(slot * stride + position);
                match group {
                    6 => strip::<6, 2>(target, width, rows, weights, stride, span),
                    5 => strip::<5, 2>(target, width, rows, weights, stride, span),
                    4 => strip::<4, 2>(target, width, rows, weights, stride, span),
                    3 => strip::<3, 3>(target, width, rows, weights, stride, span),
                    2 => strip::<2, 4>(target, width, rows, weights, stride, span),
                    _ => strip::<1, 6>(target, width, rows, weights, stride, span),
                }
                slot += group;
            }
            position += span;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn columns<const N: usize>(codes_start: *const u8, stride: usize, scales: *const f32, lanes: usize, shared: &[f32], init: f32, bias: *const f32, out: *mut f32) {
        let mut acc = [_mm256_set1_ps(init); N];
        let mut factors = [_mm256_setzero_ps(); N];
        for (column, weight) in shared.iter().enumerate() {
            if column % super::GROUP == 0 {
                for (k, factor) in factors.iter_mut().enumerate() {
                    *factor = _mm256_loadu_ps(scales.add(column / super::GROUP * lanes + 8 * k));
                }
            }
            let weight = _mm256_set1_ps(*weight);
            let row = codes_start.add(column * stride);
            for k in 0..N {
                acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(_mm256_mul_ps(trits(row.add(2 * k)), factors[k]), weight));
            }
        }
        for (k, total) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.add(8 * k), _mm256_add_ps(*total, _mm256_loadu_ps(bias.add(8 * k))));
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn project(codes_start: *const u8, stride: usize, scales: *const f32, lanes: usize, shared: &[f32], init: f32, bias: &[f32], out: &mut [f32]) -> usize {
        let count = out.len().min(lanes).min(bias.len());
        let mut d = 0;
        while d + 64 <= count {
            columns::<8>(codes_start.add(d / 4), stride, scales.add(d), lanes, shared, init, bias.as_ptr().add(d), out.as_mut_ptr().add(d));
            d += 64;
        }
        while d + 8 <= count {
            columns::<1>(codes_start.add(d / 4), stride, scales.add(d), lanes, shared, init, bias.as_ptr().add(d), out.as_mut_ptr().add(d));
            d += 8;
        }
        d
    }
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
    k_up: Signs,
    v_up: Columns,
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
    wide: bool,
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
            CpuMixer::Mla(CpuMla {
                proj: Packed::from_layers(&[&m.q_proj, &m.kv_down_proj, &m.k_rope_proj]),
                k_up: Signs::new(&m.k_nope_up_proj),
                v_up: Columns::new(&m.v_up_proj, config.head_dim()),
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
    spare: Option<[Vec<f32>; 4]>,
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

#[derive(Clone, Copy)]
enum Head {
    All,
    Last,
    Skip,
}

pub const PREFILL_SLICE: usize = 32;

struct Lookup<'a> {
    cache: &'a LatentCache,
    queries: &'a [f32],
    start: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    nope: usize,
    latent: usize,
    rope_dim: usize,
    rope_stride: usize,
    group: usize,
    scale: f32,
    init: f32,
    wide: bool,
}

impl Lookup<'_> {
    fn query(&self, slot: usize) -> &[f32] {
        let offset = slot / self.heads * self.hidden + slot % self.heads * self.head_dim;
        &self.queries[offset..offset + self.head_dim]
    }

    fn key(&self, slot: usize) -> usize {
        slot % self.heads / self.group
    }

    fn length(&self, slot: usize) -> usize {
        self.start + slot / self.heads + 1
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sweep<const N: usize>(&self, slot: usize, base: usize, low: usize, origin: usize, absorbed: &[f32], columns: &[f32], scores: &SendPtr<f32>, stride: usize) {
        let latent = self.latent;
        let weights = std::array::from_fn(|n| absorbed.as_ptr().add((slot + n) * latent));
        let keys = std::array::from_fn(|n| columns.as_ptr().add((latent + (self.key(slot + n) - low) * self.rope_dim) * SCORE_SPAN));
        let turned = std::array::from_fn(|n| self.query(slot + n).as_ptr().add(self.nope));
        let out = std::array::from_fn(|n| scores.0.add((slot + n - base) * stride + origin));
        wide::score::<N>(columns.as_ptr(), weights, latent, keys, turned, self.rope_dim, self.cache.scales.as_ptr().add(origin), self.scale, self.init, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn score(&self, slots: std::ops::Range<usize>, base: usize, first: usize, last: usize, absorbed: &[f32], columns: &mut [f32], scores: &SendPtr<f32>, stride: usize) {
        let latent = self.latent;
        let rope_dim = self.rope_dim;
        let cache = self.cache;
        if last < SCORE_SPAN {
            for slot in slots {
                let row = unsafe { scores.slice((slot - base) * stride, last) };
                scores_scalar(&absorbed[slot * latent..(slot + 1) * latent], &cache.codes, &self.query(slot)[self.nope..], &cache.rope[self.key(slot) * rope_dim..], self.rope_stride, &cache.scales, self.scale, first, row);
            }
            return;
        }
        let (low, high) = if slots.start / self.heads == (slots.end - 1) / self.heads { (self.key(slots.start), self.key(slots.end - 1)) } else { (0, self.key(self.heads - 1)) };
        let mut position = first;
        while position < last {
            let origin = position.min(last - SCORE_SPAN);
            let rows = &cache.codes[origin * latent..(origin + SCORE_SPAN) * latent];
            let mut spread = 0;
            #[cfg(target_arch = "x86_64")]
            if self.wide {
                spread = unsafe { wide::spread_i8(rows.as_ptr(), latent, latent, columns.as_mut_ptr()) };
            }
            spread_scalar(rows, latent, spread, &mut columns[..latent * SCORE_SPAN]);
            for key in low..=high {
                let rows = &cache.rope[origin * self.rope_stride + key * rope_dim..];
                let offset = (latent + (key - low) * rope_dim) * SCORE_SPAN;
                let target = &mut columns[offset..offset + rope_dim * SCORE_SPAN];
                let mut spread = 0;
                #[cfg(target_arch = "x86_64")]
                if self.wide {
                    spread = unsafe { wide::spread_f32(rows.as_ptr(), self.rope_stride, rope_dim, target.as_mut_ptr()) };
                }
                spread_scalar(rows, self.rope_stride, spread, target);
            }
            let mut slot = slots.start;
            #[cfg(target_arch = "x86_64")]
            if self.wide {
                while slot < slots.end {
                    let left = slots.end - slot;
                    unsafe {
                        if left >= SWEEP {
                            self.sweep::<SWEEP>(slot, base, low, origin, absorbed, columns, scores, stride);
                            slot += SWEEP;
                        } else if left >= 4 {
                            self.sweep::<4>(slot, base, low, origin, absorbed, columns, scores, stride);
                            slot += 4;
                        } else if left >= 2 {
                            self.sweep::<2>(slot, base, low, origin, absorbed, columns, scores, stride);
                            slot += 2;
                        } else {
                            self.sweep::<1>(slot, base, low, origin, absorbed, columns, scores, stride);
                            slot += 1;
                        }
                    }
                }
            }
            for slot in slot..slots.end {
                let dots = dots_scalar(&columns[..latent * SCORE_SPAN], &absorbed[slot * latent..(slot + 1) * latent], 0.0);
                let offset = (latent + (self.key(slot) - low) * rope_dim) * SCORE_SPAN;
                let turned = dots_scalar(&columns[offset..offset + rope_dim * SCORE_SPAN], &self.query(slot)[self.nope..], self.init);
                let row = unsafe { scores.slice((slot - base) * stride + origin, SCORE_SPAN) };
                for (lane, score) in row.iter_mut().enumerate() {
                    *score = (dots[lane] * cache.scales[origin + lane] + turned[lane]) * self.scale;
                }
            }
            position = origin + SCORE_SPAN;
        }
    }

    fn blend(&self, slots: std::ops::Range<usize>, base: usize, scores: &SendPtr<f32>, stride: usize, sums: &mut [f32]) {
        let latent = self.latent;
        let earliest = slots.start / self.heads;
        for token in earliest..(slots.end - 1) / self.heads + 1 {
            let run = if token == earliest { slots.clone() } else { token * self.heads..slots.end.min((token + 1) * self.heads) };
            let first = if token == earliest { 0 } else { self.start + earliest + 1 };
            let count = self.start + token + 1 - first;
            let target = &mut sums[(run.start - slots.start) * latent..(run.end - slots.start) * latent];
            let codes = &self.cache.codes[first * latent..(first + count) * latent];
            let mut blended = false;
            #[cfg(target_arch = "x86_64")]
            if self.wide {
                unsafe { wide::blend(target, latent, codes.as_ptr(), scores.0.add((run.start - base) * stride + first), stride, count) };
                blended = true;
            }
            if !blended {
                for (slot, weighted) in run.clone().zip(target.chunks_exact_mut(latent)) {
                    blend_scalar(weighted, codes, unsafe { scores.slice((slot - base) * stride + first, count) });
                }
            }
        }
    }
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
        Self { config, kernel, token_io, blocks, final_norm: weights.final_norm, draft, rope, wide: wide_supported() }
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
                CpuMixer::Mla(m) => m.proj.bytes() + m.out_proj.bytes() + m.k_up.bytes() + m.v_up.bytes(),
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
                    spare: None,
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
        let mut out = lease(tokens * layer.out_features);
        layer.run(self.kernel, &acts, &mut out);
        add(&LINEAR_NS, start);
        out
    }

    fn norm_rows(&self, x: &[f32], weight: &[f32]) -> Vec<f32> {
        let hidden = weight.len();
        let mut out = lease(x.len());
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
        let cells = state.real.len();
        let cell_block = state_dim * head_dim;
        let history_width = width - 1;
        let mut mid = if capture {
            let sizes = [state.conv.len(), cells, cells, cells];
            let mut buffers = state.mid.take().or_else(|| state.spare.take()).unwrap_or_default();
            for (buffer, size) in buffers.iter_mut().zip(sizes) {
                buffer.resize(size, 0.0);
            }
            Some(buffers)
        } else {
            None
        };
        let mut values = lease(tokens * hidden);
        let mut y_all = lease_zeroed(tokens * hidden);
        {
            let values_ptr = SendPtr::new(&mut values);
            let conv_ptr = SendPtr::new(&mut state.conv);
            let y_ptr = SendPtr::new(&mut y_all);
            let real_ptr = SendPtr::new(&mut state.real);
            let imag_ptr = SendPtr::new(&mut state.imag);
            let prev_ptr = SendPtr::new(&mut state.prev_force);
            let empty: &mut [f32] = &mut [];
            let [mid_conv, mid_real, mid_imag, mid_prev] = match mid.as_mut() {
                Some([a, b, c, d]) => [SendPtr::new(a), SendPtr::new(b), SendPtr::new(c), SendPtr::new(d)],
                None => [SendPtr::new(empty), SendPtr::new(empty), SendPtr::new(empty), SendPtr::new(empty)],
            };
            let proj = &proj;
            let convolve = |first: usize, last: usize| {
                for channel in first..last {
                    let taps = &mixer.conv_taps[channel * width..(channel + 1) * width];
                    let history = unsafe { conv_ptr.slice(channel * history_width, history_width) };
                    for t in 0..tokens {
                        let input = proj[t * stride + channel];
                        let mut acc = 0.0f32;
                        for tap in 0..history_width {
                            acc += history[tap] * taps[tap];
                        }
                        acc += input * taps[width - 1] + mixer.conv_bias[channel];
                        history.rotate_left(1);
                        history[width - 2] = input;
                        unsafe { values_ptr.slice(t * hidden + channel, 1)[0] = silu(acc) };
                        if capture && t == 0 {
                            unsafe { mid_conv.slice(channel * history_width, history_width) }.copy_from_slice(history);
                        }
                    }
                }
            };
            let gate = |first: usize, last: usize| {
                for t in 0..tokens {
                    let gates = &proj[t * stride + hidden + first..t * stride + hidden + last];
                    let y = unsafe { y_ptr.slice(t * hidden + first, last - first) };
                    let v = unsafe { values_ptr.slice(t * hidden + first, last - first) };
                    let skip = &mixer.skip[first..last];
                    for index in 0..last - first {
                        y[index] = (y[index] + skip[index] * v[index]) * sigmoid(gates[index]);
                    }
                }
            };
            parallel_for(heads, |head| {
                convolve(head * head_dim, (head + 1) * head_dim);
                let real = unsafe { real_ptr.slice(head * cell_block, cell_block) };
                let imag = unsafe { imag_ptr.slice(head * cell_block, cell_block) };
                let prev = unsafe { prev_ptr.slice(head * cell_block, cell_block) };
                for t in 0..tokens {
                    let bc_dt = &proj[t * stride + 2 * hidden..(t + 1) * stride];
                    let y = unsafe { y_ptr.slice(t * hidden + head * head_dim, head_dim) };
                    let v = unsafe { values_ptr.slice(t * hidden + head * head_dim, head_dim) };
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
                        unsafe { mid_real.slice(head * cell_block, cell_block) }.copy_from_slice(real);
                        unsafe { mid_imag.slice(head * cell_block, cell_block) }.copy_from_slice(imag);
                        unsafe { mid_prev.slice(head * cell_block, cell_block) }.copy_from_slice(prev);
                    }
                }
                gate(head * head_dim, (head + 1) * head_dim);
            });
            if heads * head_dim < hidden {
                convolve(heads * head_dim, hidden);
                gate(heads * head_dim, hidden);
            }
        }
        if capture {
            state.mid = mid;
        }
        add(&MAMBA_NS, timer);
        let out = self.linear(&mixer.out_proj, &y_all, tokens);
        recycle(proj);
        recycle(values);
        recycle(y_all);
        out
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
        let latent_groups = latent_dim.div_ceil(GROUP);
        let proj = self.linear(&mixer.proj, h, tokens);
        let stride = mixer.proj.out_features;
        let mut queries = lease(tokens * hidden);
        let mut table: Vec<(f32, f32)> = Vec::with_capacity(self.rope.inv_freq.len());
        for t in 0..tokens {
            let row = &proj[t * stride..(t + 1) * stride];
            let q = &mut queries[t * hidden..(t + 1) * hidden];
            q.copy_from_slice(&row[..hidden]);
            let latent = &row[hidden..hidden + latent_dim];
            let act = quantize(latent, latent_groups);
            cache.codes.extend_from_slice(&act.codes[..latent_dim]);
            cache.scales.push(act.scale);
            let position = start + t;
            let scaled = if self.rope.ratio == 1.0 { position as f32 } else { position as f32 / self.rope.ratio };
            table.clear();
            table.extend(self.rope.inv_freq.iter().map(|inv| (scaled * inv).sin_cos()));
            let filled = cache.rope.len();
            cache.rope.extend_from_slice(&row[hidden + latent_dim..]);
            let keys = &mut cache.rope[filled..];
            for key in 0..rope_keys {
                spin(&mut keys[key * rope_dim..(key + 1) * rope_dim], &table);
            }
            for head in 0..heads {
                spin(&mut q[head * head_dim + nope..(head + 1) * head_dim], &table);
            }
        }
        let timer = Instant::now();
        let mut mixed = lease_zeroed(tokens * hidden);
        self.attend(mixer, cache, &queries, tokens, start, &mut mixed);
        add(&ATTENTION_NS, timer);
        let out = self.linear(&mixer.out_proj, &mixed, tokens);
        recycle(proj);
        recycle(queries);
        recycle(mixed);
        out
    }

    fn attend(&self, mixer: &CpuMla, cache: &LatentCache, queries: &[f32], tokens: usize, start: usize, mixed: &mut [f32]) {
        let config = &self.config;
        let heads = config.num_heads;
        let head_dim = config.head_dim();
        let nope = config.nope_dim();
        let latent = config.latent_dim;
        let rope_stride = config.rope_keys * config.rope_dim();
        let wide = self.wide;
        let init = empty_sum();
        let lookup = Lookup {
            cache,
            queries,
            start,
            hidden: config.hidden_dim,
            heads,
            head_dim,
            nope,
            latent,
            rope_dim: config.rope_dim(),
            rope_stride,
            group: heads / config.rope_keys,
            scale: 1.0 / (head_dim as f32).sqrt(),
            init,
            wide,
        };
        let total = tokens * heads;
        let mut absorbed = lease_zeroed(total * latent);
        let absorbed_ptr = SendPtr::new(&mut absorbed);
        parallel_for(total, |slot| {
            let head = slot % heads;
            let q = lookup.query(slot);
            let target = unsafe { absorbed_ptr.slice(slot * latent, latent) };
            for r in 0..nope {
                let row = mixer.k_up.row(head * nope + r);
                let row_scales = mixer.k_up.row_scales(head * nope + r);
                let mut absorbed_columns = 0;
                #[cfg(target_arch = "x86_64")]
                if wide {
                    absorbed_columns = unsafe { wide::axpy(target, row, row_scales, q[r]) };
                }
                axpy_scalar(target, row, row_scales, q[r], absorbed_columns);
            }
        });
        let stride = (start + tokens).next_multiple_of(SCORE_SPAN);
        let batch = (SCORE_FLOATS / stride).clamp(1, BATCH).min(total);
        let mut score_buffer = lease(batch * stride + 15);
        let scores = SendPtr::new(aligned(&mut score_buffer, batch * stride));
        let mixed_ptr = SendPtr::new(mixed);
        let tile = (batch / (2 * pool().threads())).clamp(2, TILE);
        let mut base = 0;
        while base < total {
            let end = (base + batch).min(total);
            let longest = lookup.length(end - 1);
            let blocks = if longest < SCORE_SPAN { 0 } else { longest / SCORE_SPAN };
            parallel_for(blocks, |block| {
                let first = block * SCORE_SPAN;
                let last = if block + 1 == blocks { longest } else { first + SCORE_SPAN };
                ATTEND.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    let columns = aligned(&mut scratch[0], (latent + rope_stride) * SCORE_SPAN);
                    lookup.score(base..end, base, first, last, &absorbed, columns, &scores, stride);
                });
            });
            parallel_for((end - base).div_ceil(tile), |item| {
                let slots = base + item * tile..end.min(base + (item + 1) * tile);
                for slot in slots.clone() {
                    let length = lookup.length(slot);
                    if blocks == 0 {
                        lookup.score(slot..slot + 1, base, 0, length, &absorbed, &mut [], &scores, stride);
                    }
                    let row = unsafe { scores.slice((slot - base) * stride, length) };
                    let mut peak = f32::NEG_INFINITY;
                    for score in row.iter() {
                        peak = peak.max(*score);
                    }
                    let mut total = 0.0f32;
                    for score in row.iter_mut() {
                        *score = (*score - peak).exp();
                        total += *score;
                    }
                    for (score, scale) in row.iter_mut().zip(&cache.scales) {
                        *score = *score / total * scale;
                    }
                }
                ATTEND.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    let sums = aligned(&mut scratch[1], slots.len() * latent);
                    sums.fill(0.0);
                    lookup.blend(slots.clone(), base, &scores, stride, sums);
                    for (slot, shared) in slots.clone().zip(sums.chunks_exact(latent)) {
                        let head = slot % heads;
                        let out = unsafe { mixed_ptr.slice(slot * head_dim, head_dim) };
                        let bias = &mixer.v_bias[head * head_dim..(head + 1) * head_dim];
                        let mut projected = 0;
                        #[cfg(target_arch = "x86_64")]
                        if wide {
                            projected = unsafe { wide::project(mixer.v_up.codes(head).as_ptr(), mixer.v_up.column_bytes, mixer.v_up.scales(head).as_ptr(), head_dim, shared, init, bias, out) };
                        }
                        project_scalar(&mixer.v_up, head, shared, bias, projected, out);
                    }
                });
            });
            base = end;
        }
        recycle(absorbed);
        recycle(score_buffer);
    }

    fn ffn(&self, block: &CpuBlock, x: &[f32], tokens: usize) -> Vec<f32> {
        let h = self.norm_rows(x, &block.ffn_norm);
        let gate_up = self.linear(&block.gate_up, &h, tokens);
        let dense = self.config.dense_dim;
        let mut product = lease(tokens * dense);
        let product_ptr = SendPtr::new(&mut product);
        let span = 512;
        let pieces = (tokens * dense).div_ceil(span);
        parallel_for(pieces, |piece| {
            let start = piece * span;
            let end = (start + span).min(tokens * dense);
            let out = unsafe { product_ptr.slice(start, end - start) };
            for (offset, o) in out.iter_mut().enumerate() {
                let index = start + offset;
                let t = index / dense;
                let i = index % dense;
                let row = &gate_up[t * 2 * dense..];
                *o = silu(row[i]) * row[dense + i];
            }
        });
        let out = self.linear(&block.down, &product, tokens);
        recycle(h);
        recycle(gate_up);
        recycle(product);
        out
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
        recycle(h);
        recycle(mixed);
        recycle(out);
    }

    fn forward_slice(&self, session: &mut Session, tokens: &[u32], head: Head, capture: bool) -> Forward {
        let hidden = self.config.hidden_dim;
        let count = tokens.len();
        let mut x = lease(count * hidden);
        for (row, token) in x.chunks_mut(hidden).zip(tokens) {
            row.copy_from_slice(&self.embed(*token));
        }
        let start = session.position;
        for (block, state) in self.blocks.iter().zip(session.states.iter_mut()) {
            self.run_block(block, state, &mut x, count, start, capture);
        }
        session.position += count;
        let normed = self.norm_rows(&x, &self.final_norm);
        recycle(x);
        let first = match head {
            Head::All => 0,
            Head::Last => count - 1,
            Head::Skip => count,
        };
        if first >= count {
            return Forward { hidden: normed, logits: Vec::new() };
        }
        let timer = Instant::now();
        let logits = self.linear(&self.token_io, &normed[first * hidden..], count - first);
        add(&HEAD_NS, timer);
        let vocab = self.config.vocab_size;
        let rows = logits.chunks(vocab).map(|c| c.to_vec()).collect();
        recycle(logits);
        Forward { hidden: normed, logits: rows }
    }

    pub fn forward(&self, session: &mut Session, tokens: &[u32], all_logits: bool, capture: bool) -> Forward {
        let count = tokens.len();
        let slice = PREFILL_SLICE;
        if count <= slice {
            return self.forward_slice(session, tokens, if all_logits { Head::All } else { Head::Last }, capture);
        }
        let mut hidden = Vec::with_capacity(count * self.config.hidden_dim);
        let mut logits = Vec::new();
        let mut done = 0;
        while done < count {
            let end = (done + slice).min(count);
            let head = if all_logits {
                Head::All
            } else if end == count {
                Head::Last
            } else {
                Head::Skip
            };
            let part = self.forward_slice(session, &tokens[done..end], head, false);
            hidden.extend_from_slice(&part.hidden);
            logits.extend(part.logits);
            recycle(part.hidden);
            done = end;
        }
        Forward { hidden, logits }
    }

    fn draft_slice(&self, draft: &CpuDraft, session: &mut Session, hidden_states: &[f32], next_tokens: &[u32], head: bool) -> Vec<f32> {
        let hidden = self.config.hidden_dim;
        let count = next_tokens.len();
        let mut combined = lease(count * 2 * hidden);
        for t in 0..count {
            let row = &mut combined[t * 2 * hidden..(t + 1) * 2 * hidden];
            rms_norm(&hidden_states[t * hidden..(t + 1) * hidden], &draft.hidden_norm, &mut row[..hidden]);
            rms_norm(&self.embed(next_tokens[t]), &draft.embedding_norm, &mut row[hidden..]);
        }
        let mut x = self.linear(&draft.combine, &combined, count);
        recycle(combined);
        let start = session.draft_position;
        let mut state = LayerState::Latent(session.draft_cache.take().expect("draft cache"));
        self.run_block(&draft.block, &mut state, &mut x, count, start, false);
        if let LayerState::Latent(cache) = state {
            session.draft_cache = Some(cache);
        }
        session.draft_position += count;
        if !head {
            recycle(x);
            return Vec::new();
        }
        let last = self.norm_rows(&x[(count - 1) * hidden..], &draft.final_norm);
        recycle(x);
        let logits = self.linear(&self.token_io, &last, 1);
        recycle(last);
        logits
    }

    pub fn draft(&self, session: &mut Session, hidden_states: &[f32], next_tokens: &[u32]) -> Result<Vec<f32>> {
        let draft = self.draft.as_ref().ok_or_else(|| anyhow::anyhow!("this model has no draft head"))?;
        let hidden = self.config.hidden_dim;
        let count = next_tokens.len();
        let slice = PREFILL_SLICE;
        let mut done = 0;
        let mut logits = Vec::new();
        while done < count {
            let end = (done + slice).min(count);
            logits = self.draft_slice(draft, session, &hidden_states[done * hidden..end * hidden], &next_tokens[done..end], end == count);
            done = end;
        }
        Ok(logits)
    }
}

impl Session {
    pub fn rollback_to_mid(&mut self, position: usize, latent_dim: usize, rope_width: usize) {
        for state in self.states.iter_mut() {
            match state {
                LayerState::Mamba(m) => {
                    if let Some([mut conv, mut real, mut imag, mut prev]) = m.mid.take() {
                        std::mem::swap(&mut m.conv, &mut conv);
                        std::mem::swap(&mut m.real, &mut real);
                        std::mem::swap(&mut m.imag, &mut imag);
                        std::mem::swap(&mut m.prev_force, &mut prev);
                        m.spare = Some([conv, real, imag, prev]);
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
                if let Some(buffers) = m.mid.take() {
                    m.spare = Some(buffers);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ivonar_model::config::{LayerKind, RopeScaling};
    use ivonar_model::weights::{Draft, Ffn, Mamba, Mla};

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }

        fn floats(&mut self, count: usize, low: f32, high: f32) -> Vec<f32> {
            (0..count).map(|_| low + (high - low) * self.unit()).collect()
        }

        fn ternary(&mut self, in_features: usize, out_features: usize, bias: bool) -> Ternary {
            let row_bytes = in_features.div_ceil(4);
            let groups = in_features.div_ceil(GROUP);
            let mut packed = vec![0u8; out_features * row_bytes];
            for row in 0..out_features {
                for column in 0..in_features {
                    packed[row * row_bytes + (column >> 2)] |= ((self.next() % 3) as u8) << ((column & 3) * 2);
                }
            }
            let scales = self.floats(out_features * groups, 0.02, 0.08);
            let bias = bias.then(|| self.floats(out_features, -0.1, 0.1));
            Ternary { in_features, out_features, row_bytes, groups, packed, scales, bias }
        }

        fn block(&mut self, config: &Config, kind: LayerKind) -> Block {
            let hidden = config.hidden_dim;
            let mixer = match kind {
                LayerKind::Mamba => Mixer::Mamba(Mamba {
                    in_proj: self.ternary(hidden, 2 * hidden, false),
                    bc_dt_proj: self.ternary(hidden, config.num_heads * 3 * config.state_dim, true),
                    out_proj: self.ternary(hidden, hidden, false),
                    decay: self.floats(config.num_heads * config.state_dim, -2.0, -0.1),
                    theta: self.floats(config.num_heads * config.state_dim, -3.0, 3.0),
                    skip: self.floats(hidden, -1.0, 1.0),
                    conv_taps: self.floats(hidden * 4, -0.5, 0.5),
                    conv_bias: self.floats(hidden, -0.1, 0.1),
                    conv_width: 4,
                }),
                LayerKind::Mla => Mixer::Mla(Mla {
                    q_proj: self.ternary(hidden, hidden, false),
                    kv_down_proj: self.ternary(hidden, config.latent_dim, false),
                    k_nope_up_proj: self.ternary(config.latent_dim, config.num_heads * config.nope_dim(), false),
                    k_rope_proj: self.ternary(hidden, config.rope_keys * config.rope_dim(), false),
                    v_up_proj: self.ternary(config.latent_dim, hidden, true),
                    out_proj: self.ternary(hidden, hidden, false),
                }),
            };
            Block {
                mixer_norm: self.floats(hidden, 0.5, 1.5),
                mixer,
                ffn_norm: self.floats(hidden, 0.5, 1.5),
                ffn: Ffn {
                    gate_proj: self.ternary(hidden, config.dense_dim, false),
                    up_proj: self.ternary(hidden, config.dense_dim, false),
                    down_proj: self.ternary(config.dense_dim, hidden, false),
                },
            }
        }
    }

    fn model(seed: u64, hidden: usize, heads: usize, latent: usize, rope_keys: usize) -> CpuModel {
        let layer_types = vec![LayerKind::Mamba, LayerKind::Mla, LayerKind::Mamba, LayerKind::Mla];
        let config = Config {
            name: "synthetic".into(),
            vocab_size: 96,
            seq_len: 512,
            hidden_dim: hidden,
            num_layers: layer_types.len(),
            num_heads: heads,
            state_dim: 4,
            layer_types: layer_types.clone(),
            dense_dim: 2 * hidden + 40,
            latent_dim: latent,
            base_context: 512,
            final_context: 512,
            rope_base: 10000.0,
            rope_scaling: RopeScaling::None,
            architecture_version: 2,
            rope_keys,
            draft_depth: 1,
        };
        let mut random = Random(seed);
        let token_io = random.ternary(hidden, config.vocab_size, false);
        let blocks = layer_types.iter().map(|kind| random.block(&config, *kind)).collect();
        let final_norm = random.floats(hidden, 0.5, 1.5);
        let draft = Draft {
            hidden_norm: random.floats(hidden, 0.5, 1.5),
            embedding_norm: random.floats(hidden, 0.5, 1.5),
            combine: random.ternary(2 * hidden, hidden, false),
            block: random.block(&config, LayerKind::Mla),
            final_norm: random.floats(hidden, 0.5, 1.5),
        };
        CpuModel::new(Weights { config, token_io, blocks, final_norm, draft: Some(draft) })
    }

    fn shapes() -> Vec<CpuModel> {
        vec![model(11, 64, 4, 20, 2), model(12, 256, 4, 136, 4), model(13, 96, 2, 40, 1)]
    }

    fn tokens(count: usize, vocab: usize) -> Vec<u32> {
        let mut random = Random(77);
        (0..count).map(|_| (random.next() % vocab as u64) as u32).collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn sliced_prefill_matches_single_tokens_bitwise() {
        for model in shapes() {
            let ids = tokens(2 * PREFILL_SLICE + 7, model.config.vocab_size);
            let mut batched = model.session();
            let whole = model.forward(&mut batched, &ids, false, false);
            let mut stepped = model.session();
            let mut hidden = Vec::new();
            let mut last = Vec::new();
            for id in &ids {
                let step = model.forward(&mut stepped, &[*id], false, false);
                hidden.extend_from_slice(&step.hidden);
                last = step.logits.into_iter().last().unwrap();
            }
            assert_eq!(bits(&whole.hidden), bits(&hidden));
            assert_eq!(bits(whole.logits.last().unwrap()), bits(&last));
            assert_eq!(batched.position, stepped.position);
            let a = model.forward(&mut batched, &[3], false, false);
            let b = model.forward(&mut stepped, &[3], false, false);
            assert_eq!(bits(&a.logits[0]), bits(&b.logits[0]));
        }
    }

    #[test]
    fn all_logits_cover_every_position_across_slices() {
        let model = model(21, 64, 4, 20, 2);
        let ids = tokens(PREFILL_SLICE + 5, model.config.vocab_size);
        let mut batched = model.session();
        let whole = model.forward(&mut batched, &ids, true, false);
        assert_eq!(whole.logits.len(), ids.len());
        let mut stepped = model.session();
        for (id, row) in ids.iter().zip(&whole.logits) {
            let step = model.forward(&mut stepped, &[*id], false, false);
            assert_eq!(bits(row), bits(&step.logits[0]));
        }
    }

    #[test]
    fn pair_with_rollback_or_keep_matches_single_steps() {
        for model in shapes() {
            let config = &model.config;
            let ids = tokens(12, config.vocab_size);
            let rope_width = config.rope_keys * config.rope_dim();
            let mut paired = model.session();
            let mut single = model.session();
            model.forward(&mut paired, &ids, false, false);
            model.forward(&mut single, &ids, false, false);
            for round in 0..6u32 {
                let first = 5 + round;
                let guess = 40 + round;
                let position = paired.position;
                let pair = model.forward(&mut paired, &[first, guess], true, true);
                let reference = model.forward(&mut single, &[first], false, false);
                assert_eq!(bits(&pair.logits[0]), bits(&reference.logits[0]));
                assert_eq!(bits(&pair.hidden[..config.hidden_dim]), bits(&reference.hidden));
                if round % 2 == 0 {
                    paired.drop_mid();
                    let kept = model.forward(&mut single, &[guess], false, false);
                    assert_eq!(bits(&pair.logits[1]), bits(&kept.logits[0]));
                    assert_eq!(bits(&pair.hidden[config.hidden_dim..]), bits(&kept.hidden));
                } else {
                    paired.rollback_to_mid(position + 1, config.latent_dim, rope_width);
                }
                assert_eq!(paired.position, single.position);
                let a = model.forward(&mut paired, &[9], false, false);
                let b = model.forward(&mut single, &[9], false, false);
                assert_eq!(bits(&a.logits[0]), bits(&b.logits[0]));
            }
        }
    }

    #[test]
    fn draft_backlog_matches_single_calls() {
        for model in shapes() {
            let hidden = model.config.hidden_dim;
            let ids = tokens(PREFILL_SLICE + 9, model.config.vocab_size);
            let mut session = model.session();
            let states = model.forward(&mut session, &ids, false, false).hidden;
            let pairs = ids.len() - 1;
            let mut batched = model.session();
            let together = model.draft(&mut batched, &states[..pairs * hidden], &ids[1..]).unwrap();
            let mut stepped = model.session();
            let mut last = Vec::new();
            for t in 0..pairs {
                last = model.draft(&mut stepped, &states[t * hidden..(t + 1) * hidden], &ids[t + 1..t + 2]).unwrap();
            }
            assert_eq!(bits(&together), bits(&last));
            assert_eq!(batched.draft_position, stepped.draft_position);
        }
    }

    #[test]
    fn wide_and_scalar_paths_agree_bitwise() {
        for (index, mut model) in shapes().into_iter().enumerate() {
            let hidden = model.config.hidden_dim;
            let ids = tokens(45, model.config.vocab_size);
            let run = |model: &CpuModel| {
                let mut session = model.session();
                let out = model.forward(&mut session, &ids, true, false);
                let draft = model.draft(&mut session, &out.hidden[..44 * hidden], &ids[1..]).unwrap();
                (bits(&out.hidden), out.logits.iter().map(|row| bits(row)).collect::<Vec<_>>(), bits(&draft))
            };
            let detected = run(&model);
            model.wide = false;
            let scalar = run(&model);
            assert!(detected == scalar, "shape {index}");
        }
    }

    #[test]
    fn scalar_attention_matches_dequantized_weights() {
        let mut random = Random(5);
        let layer = random.ternary(136, 24, false);
        let signs = Signs::new(&layer);
        let columns = Columns::new(&layer, 8);
        let shared = random.floats(136, -1.0, 1.0);
        let bias = random.floats(24, -1.0, 1.0);
        for row in 0..24 {
            let reference = layer.dequantized_row(row);
            let mut absorbed = vec![0.0f32; 136];
            axpy_scalar(&mut absorbed, signs.row(row), signs.row_scales(row), 0.37, 0);
            let expected: Vec<f32> = reference.iter().map(|w| 0.0 + 0.37 * w).collect();
            assert_eq!(bits(&absorbed), bits(&expected));
        }
        for head in 0..3 {
            let mut out = vec![0.0f32; 8];
            project_scalar(&columns, head, &shared, &bias[head * 8..(head + 1) * 8], 0, &mut out);
            for d in 0..8 {
                let row = layer.dequantized_row(head * 8 + d);
                let expected = row.iter().zip(&shared).map(|(a, b)| a * b).sum::<f32>() + bias[head * 8 + d];
                assert_eq!(out[d].to_bits(), expected.to_bits());
            }
        }
    }

    fn slot_reference(model: &CpuModel, mixer: &CpuMla, cache: &LatentCache, queries: &[f32], tokens: usize, start: usize) -> Vec<f32> {
        let config = &model.config;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let head_dim = config.head_dim();
        let nope = config.nope_dim();
        let rope_dim = config.rope_dim();
        let latent = config.latent_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut mixed = vec![0.0f32; tokens * hidden];
        for slot in 0..tokens * heads {
            let t = slot / heads;
            let head = slot % heads;
            let q = &queries[t * hidden + head * head_dim..t * hidden + (head + 1) * head_dim];
            let length = start + t + 1;
            let mut absorbed = vec![0.0f32; latent];
            for r in 0..nope {
                axpy_scalar(&mut absorbed, mixer.k_up.row(head * nope + r), mixer.k_up.row_scales(head * nope + r), q[r], 0);
            }
            let rope = &cache.rope[head / (heads / config.rope_keys) * rope_dim..];
            let mut scores = vec![0.0f32; length];
            scores_scalar(&absorbed, &cache.codes, &q[nope..], rope, config.rope_keys * rope_dim, &cache.scales, scale, 0, &mut scores);
            let mut peak = f32::NEG_INFINITY;
            for score in scores.iter() {
                peak = peak.max(*score);
            }
            let mut total = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - peak).exp();
                total += *score;
            }
            let mut weighted = vec![0.0f32; latent];
            for (position, score) in scores.iter().enumerate() {
                let factor = score / total * cache.scales[position];
                for (w, c) in weighted.iter_mut().zip(&cache.codes[position * latent..(position + 1) * latent]) {
                    *w += factor * *c as f32;
                }
            }
            project_scalar(&mixer.v_up, head, &weighted, &mixer.v_bias[head * head_dim..(head + 1) * head_dim], 0, &mut mixed[slot * head_dim..(slot + 1) * head_dim]);
        }
        mixed
    }

    fn filled_cache(random: &mut Random, config: &Config, positions: usize) -> LatentCache {
        LatentCache {
            codes: (0..positions * config.latent_dim).map(|_| (random.next() % 255) as i32 as i8).map(|code| code.max(-127)).collect(),
            scales: random.floats(positions, 0.002, 0.02),
            rope: random.floats(positions * config.rope_keys * config.rope_dim(), -1.0, 1.0),
        }
    }

    fn attend_matches_reference(model: &mut CpuModel, start: usize, tokens: usize, random: &mut Random) {
        let detected = model.wide;
        let cache = filled_cache(random, &model.config, start + tokens);
        let queries = random.floats(tokens * model.config.hidden_dim, -1.0, 1.0);
        for wide in [detected, false] {
            model.wide = wide;
            for block in &model.blocks {
                if let CpuMixer::Mla(mixer) = &block.mixer {
                    let mut mixed = vec![0.0f32; queries.len()];
                    model.attend(mixer, &cache, &queries, tokens, start, &mut mixed);
                    let expected = slot_reference(model, mixer, &cache, &queries, tokens, start);
                    assert!(bits(&mixed) == bits(&expected), "start {start}, tokens {tokens}, wide {wide}");
                }
            }
        }
        model.wide = detected;
    }

    #[test]
    fn tiled_attention_matches_slots_bitwise_at_short_contexts() {
        let mut random = Random(41);
        for mut model in shapes().into_iter().chain([model(14, 48, 6, 23, 6)]) {
            for start in [0, 1, 2, 5, 6, 7, 8, 9, 14, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 100] {
                for tokens in [1, 2, 3, PREFILL_SLICE - 1, PREFILL_SLICE, PREFILL_SLICE + 9] {
                    attend_matches_reference(&mut model, start, tokens, &mut random);
                }
            }
        }
    }

    #[test]
    fn tiled_attention_matches_slots_bitwise_at_long_contexts() {
        let mut random = Random(43);
        for mut model in shapes().into_iter().chain([model(14, 48, 6, 23, 6)]) {
            for (start, tokens) in [(2500, 1), (3001, 2), (4096, PREFILL_SLICE), (5003, PREFILL_SLICE + 3), (9000, PREFILL_SLICE + 3)] {
                attend_matches_reference(&mut model, start, tokens, &mut random);
            }
        }
    }
}
