use ivonar_model::weights::{Ternary, GROUP};
use rayon::prelude::*;


pub struct Packed {
    pub in_features: usize,
    pub out_features: usize,
    pub groups: usize,
    pub planes: Vec<u8>,
    pub scales: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct Activation {
    pub codes: Vec<i8>,
    pub sums: Vec<i32>,
    pub scale: f32,
}

impl Packed {
    pub fn from_layers(layers: &[&Ternary]) -> Self {
        let in_features = layers[0].in_features;
        let groups = in_features.div_ceil(GROUP);
        let out_features: usize = layers.iter().map(|l| l.out_features).sum();
        let mut planes = vec![0u8; out_features * groups * 32];
        let mut scales = Vec::with_capacity(out_features * groups);
        let mut bias = Vec::with_capacity(out_features);
        let mut row_offset = 0;
        for layer in layers {
            assert_eq!(layer.in_features, in_features);
            let rows = &mut planes[row_offset * groups * 32..(row_offset + layer.out_features) * groups * 32];
            rows.par_chunks_mut(groups * 32).enumerate().for_each(|(row, out)| {
                for group in 0..groups {
                    for j in 0..32 {
                        let mut byte = 0u8;
                        for k in 0..4 {
                            let column = group * GROUP + k * 32 + j;
                            let code = if column < in_features { layer.code(row, column) } else { 1 };
                            byte |= code << (2 * k);
                        }
                        out[group * 32 + j] = byte;
                    }
                }
            });
            scales.extend_from_slice(&layer.scales);
            match &layer.bias {
                Some(values) => bias.extend_from_slice(values),
                None => bias.extend(std::iter::repeat(0.0).take(layer.out_features)),
            }
            row_offset += layer.out_features;
        }
        Self { in_features, out_features, groups, planes, scales, bias }
    }

    pub fn row(&self, row: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.in_features];
        let planes = &self.planes[row * self.groups * 32..(row + 1) * self.groups * 32];
        for (column, value) in out.iter_mut().enumerate() {
            let group = column / GROUP;
            let within = column % GROUP;
            let code = (planes[group * 32 + within % 32] >> (2 * (within / 32))) & 3;
            *value = (code as f32 - 1.0) * self.scales[row * self.groups + group];
        }
        out
    }

    pub fn bytes(&self) -> usize {
        self.planes.len() + 4 * (self.scales.len() + self.bias.len())
    }
}

pub fn quantize(x: &[f32], groups: usize) -> Activation {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    quantize_with(x, groups, amax)
}

fn quantize_with(x: &[f32], groups: usize, amax: f32) -> Activation {
    let scale = (amax / 127.0).max(1e-5);
    let mut codes = vec![0i8; groups * GROUP];
    encode(x, scale, &mut codes[..x.len()]);
    let sums = codes.chunks_exact(GROUP).map(|c| c.iter().map(|v| *v as i32).sum()).collect();
    Activation { codes, sums, scale }
}

fn encode(x: &[f32], scale: f32, codes: &mut [i8]) {
    for (code, value) in codes.iter_mut().zip(x) {
        *code = (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
}

pub fn quantize_parallel(x: &[f32], groups: usize) -> Activation {
    use crate::pool::{pool, Pool, SendPtr};
    if x.len() < 4096 {
        return quantize(x, groups);
    }
    let threads = pool().threads();
    let mut partial = vec![0.0f32; threads];
    let partial_ptr = SendPtr::new(&mut partial);
    pool().run(|index, count| {
        let range = Pool::split(x.len(), index, count);
        let value = x[range].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        unsafe { partial_ptr.slice(index, 1)[0] = value };
    });
    let amax = partial.iter().fold(0.0f32, |m, v| m.max(*v));
    let scale = (amax / 127.0).max(1e-5);
    let mut codes = vec![0i8; groups * GROUP];
    let mut sums = vec![0i32; groups];
    let codes_ptr = SendPtr::new(&mut codes);
    let sums_ptr = SendPtr::new(&mut sums);
    pool().run(|index, count| {
        let range = Pool::split(groups, index, count);
        for group in range {
            let start = group * GROUP;
            let end = (start + GROUP).min(x.len());
            let out = unsafe { codes_ptr.slice(start, GROUP) };
            if start < end {
                encode(&x[start..end], scale, &mut out[..end - start]);
            }
            let total: i32 = out.iter().map(|v| *v as i32).sum();
            unsafe { sums_ptr.slice(group, 1)[0] = total };
        }
    });
    Activation { codes, sums, scale }
}

fn dot_scalar(planes: &[u8], codes: &[i8], scales: &[f32], sums: &[i32]) -> f32 {
    let mut total = 0.0f32;
    for (group, scale) in scales.iter().enumerate() {
        let bytes = &planes[group * 32..group * 32 + 32];
        let q = &codes[group * GROUP..group * GROUP + GROUP];
        let mut sum = 0i32;
        for k in 0..4 {
            let shift = 2 * k;
            for j in 0..32 {
                sum += ((bytes[j] >> shift) & 3) as i32 * q[k * 32 + j] as i32;
            }
        }
        total += (sum - sums[group]) as f32 * scale;
    }
    total
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Scalar,
    Avx2,
    AvxVnni,
    Avx512Vnni,
    Neon,
    NeonDot,
}

impl Kernel {
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Scalar => "scalar",
            Kernel::Avx2 => "avx2",
            Kernel::AvxVnni => "avxvnni",
            Kernel::Avx512Vnni => "avx512vnni",
            Kernel::Neon => "neon",
            Kernel::NeonDot => "neondot",
        }
    }
}

pub fn available() -> Vec<Kernel> {
    let mut kernels = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        if avx2 && std::is_x86_feature_detected!("avxvnni") {
            kernels.push(Kernel::AvxVnni);
        }
        if avx2
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            kernels.push(Kernel::Avx512Vnni);
        }
        if avx2 {
            kernels.push(Kernel::Avx2);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            kernels.push(Kernel::NeonDot);
        }
        kernels.push(Kernel::Neon);
    }
    kernels.push(Kernel::Scalar);
    kernels
}

pub fn detect() -> Kernel {
    let kernels = available();
    if let Ok(name) = std::env::var("IVONAR_KERNEL") {
        if let Some(kernel) = kernels.iter().find(|k| k.name() == name.trim().to_ascii_lowercase()) {
            return *kernel;
        }
    }
    kernels[0]
}

struct OutPtr(*mut f32);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_avx2<const N: usize>(packed: &Packed, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(3);
    let ones = _mm256_set1_epi16(1);
    let groups = packed.groups;
    let rows = packed.out_features;
    for row in start..end {
        let planes = packed.planes.as_ptr().add(row * groups * 32);
        let scales = packed.scales.as_ptr().add(row * groups);
        let mut acc = [_mm256_setzero_ps(); N];
        let mut correction = [0.0f32; N];
        for group in 0..groups {
            let bytes = _mm256_loadu_si256(planes.add(group * 32) as *const __m256i);
            let c0 = _mm256_and_si256(bytes, mask);
            let c1 = _mm256_and_si256(_mm256_srli_epi16(bytes, 2), mask);
            let c2 = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
            let c3 = _mm256_and_si256(_mm256_srli_epi16(bytes, 6), mask);
            let scale = *scales.add(group);
            let scale_vector = _mm256_set1_ps(scale);
            for t in 0..N {
                let act = acts.get_unchecked(t);
                let base = act.codes.as_ptr().add(group * GROUP);
                let a0 = _mm256_loadu_si256(base as *const __m256i);
                let a1 = _mm256_loadu_si256(base.add(32) as *const __m256i);
                let a2 = _mm256_loadu_si256(base.add(64) as *const __m256i);
                let a3 = _mm256_loadu_si256(base.add(96) as *const __m256i);
                let s01 = _mm256_add_epi16(_mm256_maddubs_epi16(c0, a0), _mm256_maddubs_epi16(c1, a1));
                let s23 = _mm256_add_epi16(_mm256_maddubs_epi16(c2, a2), _mm256_maddubs_epi16(c3, a3));
                let s32 = _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), scale_vector, acc[t]);
                correction[t] += *act.sums.get_unchecked(group) as f32 * scale;
            }
        }
        let bias = *packed.bias.get_unchecked(row);
        for t in 0..N {
            let high = _mm256_extractf128_ps(acc[t], 1);
            let low = _mm256_castps256_ps128(acc[t]);
            let quad = _mm_add_ps(high, low);
            let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
            let single = _mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1));
            let act = acts.get_unchecked(t);
            *out.add((token0 + t) * rows + row) = (_mm_cvtss_f32(single) - correction[t]) * act.scale + bias;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn sum_lanes(acc: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let high = _mm256_extractf128_ps(acc, 1);
    let low = _mm256_castps256_ps128(acc);
    let quad = _mm_add_ps(high, low);
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    let single = _mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1));
    _mm_cvtss_f32(single)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn rows_avxvnni<const N: usize>(packed: &Packed, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(3);
    let groups = packed.groups;
    let rows = packed.out_features;
    for row in start..end {
        let planes = packed.planes.as_ptr().add(row * groups * 32);
        let scales = packed.scales.as_ptr().add(row * groups);
        let mut acc = [_mm256_setzero_ps(); N];
        let mut correction = [0.0f32; N];
        for group in 0..groups {
            let bytes = _mm256_loadu_si256(planes.add(group * 32) as *const __m256i);
            let c0 = _mm256_and_si256(bytes, mask);
            let c1 = _mm256_and_si256(_mm256_srli_epi16(bytes, 2), mask);
            let c2 = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
            let c3 = _mm256_and_si256(_mm256_srli_epi16(bytes, 6), mask);
            let scale = *scales.add(group);
            let scale_vector = _mm256_set1_ps(scale);
            for t in 0..N {
                let act = acts.get_unchecked(t);
                let base = act.codes.as_ptr().add(group * GROUP);
                let a0 = _mm256_loadu_si256(base as *const __m256i);
                let a1 = _mm256_loadu_si256(base.add(32) as *const __m256i);
                let a2 = _mm256_loadu_si256(base.add(64) as *const __m256i);
                let a3 = _mm256_loadu_si256(base.add(96) as *const __m256i);
                let s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), c0, a0);
                let s = _mm256_dpbusd_avx_epi32(s, c1, a1);
                let s = _mm256_dpbusd_avx_epi32(s, c2, a2);
                let s = _mm256_dpbusd_avx_epi32(s, c3, a3);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), scale_vector, acc[t]);
                correction[t] += *act.sums.get_unchecked(group) as f32 * scale;
            }
        }
        let bias = *packed.bias.get_unchecked(row);
        for t in 0..N {
            let act = acts.get_unchecked(t);
            *out.add((token0 + t) * rows + row) = (sum_lanes(acc[t]) - correction[t]) * act.scale + bias;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn rows_avx512vnni<const N: usize>(packed: &Packed, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
    use std::arch::x86_64::*;
    let mask = _mm512_set1_epi8(3);
    let shift01 = _mm512_inserti64x4::<1>(_mm512_setzero_si512(), _mm256_set1_epi16(2));
    let shift23 = _mm512_add_epi16(shift01, _mm512_set1_epi16(4));
    let groups = packed.groups;
    let rows = packed.out_features;
    for row in start..end {
        let planes = packed.planes.as_ptr().add(row * groups * 32);
        let scales = packed.scales.as_ptr().add(row * groups);
        let mut acc = [_mm256_setzero_ps(); N];
        let mut correction = [0.0f32; N];
        for group in 0..groups {
            let raw = _mm512_broadcast_i64x4(_mm256_loadu_si256(planes.add(group * 32) as *const __m256i));
            let c01 = _mm512_and_si512(_mm512_srlv_epi16(raw, shift01), mask);
            let c23 = _mm512_and_si512(_mm512_srlv_epi16(raw, shift23), mask);
            let scale = *scales.add(group);
            let scale_vector = _mm256_set1_ps(scale);
            for t in 0..N {
                let act = acts.get_unchecked(t);
                let base = act.codes.as_ptr().add(group * GROUP);
                let a01 = _mm512_loadu_si512(base as *const _);
                let a23 = _mm512_loadu_si512(base.add(64) as *const _);
                let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c01, a01);
                let s = _mm512_dpbusd_epi32(s, c23, a23);
                let folded = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(folded), scale_vector, acc[t]);
                correction[t] += *act.sums.get_unchecked(group) as f32 * scale;
            }
        }
        let bias = *packed.bias.get_unchecked(row);
        for t in 0..N {
            let act = acts.get_unchecked(t);
            *out.add((token0 + t) * rows + row) = (sum_lanes(acc[t]) - correction[t]) * act.scale + bias;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn sum_lanes_neon(low: std::arch::aarch64::float32x4_t, high: std::arch::aarch64::float32x4_t) -> f32 {
    use std::arch::aarch64::*;
    let quad = vaddq_f32(high, low);
    let first = vgetq_lane_f32::<0>(quad) + vgetq_lane_f32::<2>(quad);
    let second = vgetq_lane_f32::<1>(quad) + vgetq_lane_f32::<3>(quad);
    first + second
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn sdot(acc: std::arch::aarch64::int32x4_t, a: std::arch::aarch64::int8x16_t, b: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    let mut acc = acc;
    std::arch::asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn unpack_neon(bytes: std::arch::aarch64::uint8x16_t) -> [std::arch::aarch64::int8x16_t; 4] {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(3);
    [
        vreinterpretq_s8_u8(vandq_u8(bytes, mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(bytes), mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(bytes), mask)),
        vreinterpretq_s8_u8(vshrq_n_u8::<6>(bytes)),
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn quads_neon(c: &[std::arch::aarch64::int8x16_t; 4], a: &[std::arch::aarch64::int8x16_t; 4]) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let mut low = vmull_s8(vget_low_s8(c[0]), vget_low_s8(a[0]));
    let mut high = vmull_high_s8(c[0], a[0]);
    for k in 1..4 {
        low = vmlal_s8(low, vget_low_s8(c[k]), vget_low_s8(a[k]));
        high = vmlal_high_s8(high, c[k], a[k]);
    }
    vpaddq_s32(vpaddlq_s16(low), vpaddlq_s16(high))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn quads_dot(c: &[std::arch::aarch64::int8x16_t; 4], a: &[std::arch::aarch64::int8x16_t; 4]) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let mut s = vdupq_n_s32(0);
    for k in 0..4 {
        s = sdot(s, c[k], a[k]);
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn rows_neon_body<const N: usize, const DOT: bool>(packed: &Packed, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
    use std::arch::aarch64::*;
    let groups = packed.groups;
    let rows = packed.out_features;
    for row in start..end {
        let planes = packed.planes.as_ptr().add(row * groups * 32);
        let scales = packed.scales.as_ptr().add(row * groups);
        let mut acc_low = [vdupq_n_f32(0.0); N];
        let mut acc_high = [vdupq_n_f32(0.0); N];
        let mut correction = [0.0f32; N];
        for group in 0..groups {
            let c_low = unpack_neon(vld1q_u8(planes.add(group * 32)));
            let c_high = unpack_neon(vld1q_u8(planes.add(group * 32 + 16)));
            let scale = *scales.add(group);
            let scale_vector = vdupq_n_f32(scale);
            for t in 0..N {
                let act = acts.get_unchecked(t);
                let base = act.codes.as_ptr().add(group * GROUP);
                let a_low = [vld1q_s8(base), vld1q_s8(base.add(32)), vld1q_s8(base.add(64)), vld1q_s8(base.add(96))];
                let a_high = [vld1q_s8(base.add(16)), vld1q_s8(base.add(48)), vld1q_s8(base.add(80)), vld1q_s8(base.add(112))];
                let (s_low, s_high) = if DOT {
                    (quads_dot(&c_low, &a_low), quads_dot(&c_high, &a_high))
                } else {
                    (quads_neon(&c_low, &a_low), quads_neon(&c_high, &a_high))
                };
                acc_low[t] = vfmaq_f32(acc_low[t], vcvtq_f32_s32(s_low), scale_vector);
                acc_high[t] = vfmaq_f32(acc_high[t], vcvtq_f32_s32(s_high), scale_vector);
                correction[t] += *act.sums.get_unchecked(group) as f32 * scale;
            }
        }
        let bias = *packed.bias.get_unchecked(row);
        for t in 0..N {
            let act = acts.get_unchecked(t);
            *out.add((token0 + t) * rows + row) = (sum_lanes_neon(acc_low[t], acc_high[t]) - correction[t]) * act.scale + bias;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rows_neon<const N: usize>(packed: &Packed, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
    rows_neon_body::<N, false>(packed, start, end, acts, token0, out)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_neondot<const N: usize>(packed: &Packed, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
    rows_neon_body::<N, true>(packed, start, end, acts, token0, out)
}

macro_rules! by_tokens {
    ($kernel:ident, $packed:expr, $start:expr, $end:expr, $acts:expr, $token0:expr, $out:expr) => {
        match $acts.len() {
            1 => $kernel::<1>($packed, $start, $end, $acts, $token0, $out),
            2 => $kernel::<2>($packed, $start, $end, $acts, $token0, $out),
            3 => $kernel::<3>($packed, $start, $end, $acts, $token0, $out),
            _ => $kernel::<4>($packed, $start, $end, $acts, $token0, $out),
        }
    };
}

fn rows_scalar(packed: &Packed, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
    let groups = packed.groups;
    let rows = packed.out_features;
    for row in start..end {
        let planes = &packed.planes[row * groups * 32..(row + 1) * groups * 32];
        let scales = &packed.scales[row * groups..(row + 1) * groups];
        for (t, act) in acts.iter().enumerate() {
            let value = dot_scalar(planes, &act.codes, scales, &act.sums) * act.scale + packed.bias[row];
            unsafe { *out.add((token0 + t) * rows + row) = value };
        }
    }
}

impl Packed {
    fn rows(&self, kernel: Kernel, start: usize, end: usize, acts: &[Activation], token0: usize, out: *mut f32) {
        match kernel {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { by_tokens!(rows_avx2, self, start, end, acts, token0, out) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxVnni => unsafe { by_tokens!(rows_avxvnni, self, start, end, acts, token0, out) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512Vnni => unsafe { by_tokens!(rows_avx512vnni, self, start, end, acts, token0, out) },
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { by_tokens!(rows_neon, self, start, end, acts, token0, out) },
            #[cfg(target_arch = "aarch64")]
            Kernel::NeonDot => unsafe { by_tokens!(rows_neondot, self, start, end, acts, token0, out) },
            _ => rows_scalar(self, start, end, acts, token0, out),
        }
    }

    pub fn run(&self, kernel: Kernel, acts: &[Activation], out: &mut [f32]) {
        let rows = self.out_features;
        assert!(out.len() >= rows * acts.len());
        let pointer = OutPtr(out.as_mut_ptr());
        let pointer = &pointer;
        crate::pool::pool().run(|index, count| {
            let range = crate::pool::Pool::split(rows, index, count);
            if range.is_empty() {
                return;
            }
            for (batch, group) in acts.chunks(4).enumerate() {
                self.rows(kernel, range.start, range.end, group, batch * 4, pointer.0);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    fn packed(random: &mut Random, rows: usize, groups: usize, exact: bool) -> Packed {
        let planes = (0..rows * groups * 32)
            .map(|_| (0..4).fold(0u8, |byte, k| byte | ((random.below(3) as u8) << (2 * k))))
            .collect();
        let scales = (0..rows * groups)
            .map(|_| if exact { [0.5f32, 1.0, 2.0][random.below(3) as usize] } else { (random.below(1 << 20) as f32 + 1.0) / (1 << 22) as f32 })
            .collect();
        let bias = (0..rows).map(|_| if exact { random.below(64) as f32 - 32.0 } else { (random.below(1 << 16) as f32 - 32768.0) / 4096.0 }).collect();
        Packed { in_features: groups * GROUP, out_features: rows, groups, planes, scales, bias }
    }

    fn activation(random: &mut Random, groups: usize, exact: bool) -> Activation {
        let codes: Vec<i8> = (0..groups * GROUP).map(|_| (random.below(255) as i32 - 127) as i8).collect();
        let sums = codes.chunks_exact(GROUP).map(|c| c.iter().map(|v| *v as i32).sum()).collect();
        let scale = if exact { 1.0 } else { (random.below(1 << 16) as f32 + 1.0) / (1 << 20) as f32 };
        Activation { codes, sums, scale }
    }

    fn outputs(packed: &Packed, kernel: Kernel, acts: &[Activation]) -> Vec<f32> {
        let mut out = vec![f32::NAN; packed.out_features * acts.len()];
        packed.run(kernel, acts, &mut out);
        out
    }

    fn reference(packed: &Packed, acts: &[Activation]) -> Vec<f32> {
        let mut out = Vec::with_capacity(packed.out_features * acts.len());
        for act in acts {
            for row in 0..packed.out_features {
                let planes = &packed.planes[row * packed.groups * 32..(row + 1) * packed.groups * 32];
                let scales = &packed.scales[row * packed.groups..(row + 1) * packed.groups];
                out.push(dot_scalar(planes, &act.codes, scales, &act.sums) * act.scale + packed.bias[row]);
            }
        }
        out
    }

    #[test]
    fn every_kernel_matches_scalar_exactly_on_exact_data() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for &(rows, groups) in &[(1usize, 1usize), (37, 3), (128, 12), (257, 20)] {
            let packed = packed(&mut random, rows, groups, true);
            for tokens in 1..=9 {
                let acts: Vec<Activation> = (0..tokens).map(|_| activation(&mut random, groups, true)).collect();
                let expected = reference(&packed, &acts);
                for kernel in available() {
                    let got = outputs(&packed, kernel, &acts);
                    for (index, (a, b)) in got.iter().zip(&expected).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{:?} rows {rows} groups {groups} tokens {tokens} index {index}: {a} vs {b}", kernel);
                    }
                }
            }
        }
    }

    #[test]
    fn simd_kernels_agree_bitwise_and_match_scalar() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        for &(rows, groups) in &[(5usize, 2usize), (96, 16), (300, 7)] {
            let packed = packed(&mut random, rows, groups, false);
            for tokens in 1..=6 {
                let acts: Vec<Activation> = (0..tokens).map(|_| activation(&mut random, groups, false)).collect();
                let expected = reference(&packed, &acts);
                let kernels: Vec<Kernel> = available().into_iter().filter(|k| *k != Kernel::Scalar).collect();
                let first = kernels.first().map(|k| outputs(&packed, *k, &acts));
                for kernel in &kernels {
                    let got = outputs(&packed, *kernel, &acts);
                    for (index, (a, b)) in got.iter().zip(&expected).enumerate() {
                        assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "{:?} index {index}: {a} vs {b}", kernel);
                    }
                    let first = first.as_ref().unwrap();
                    for (index, (a, b)) in got.iter().zip(first).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{:?} vs {:?} index {index}", kernel, kernels[0]);
                    }
                }
                let scalar = outputs(&packed, Kernel::Scalar, &acts);
                assert_eq!(scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn detect_returns_an_available_kernel() {
        assert!(available().contains(&detect()));
        assert_eq!(*available().last().unwrap(), Kernel::Scalar);
    }
}
