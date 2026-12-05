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
    quantize_with(x, groups, absmax(x))
}

fn absmax(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { absmax_avx2(x) };
        }
    }
    x.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn absmax_avx2(x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_ps(-0.0);
    let mut lanes = [_mm256_setzero_ps(); 4];
    let blocks = x.len() / 32;
    let pointer = x.as_ptr();
    for block in 0..blocks {
        for (k, lane) in lanes.iter_mut().enumerate() {
            let value = _mm256_andnot_ps(sign, _mm256_loadu_ps(pointer.add(block * 32 + k * 8)));
            *lane = _mm256_max_ps(value, *lane);
        }
    }
    let combined = _mm256_max_ps(_mm256_max_ps(lanes[0], lanes[1]), _mm256_max_ps(lanes[2], lanes[3]));
    let mut values = [0.0f32; 8];
    _mm256_storeu_ps(values.as_mut_ptr(), combined);
    let partial = values.iter().fold(0.0f32, |m, v| m.max(*v));
    x[blocks * 32..].iter().fold(partial, |m, v| m.max(v.abs()))
}

fn quantize_with(x: &[f32], groups: usize, amax: f32) -> Activation {
    let scale = (amax / 127.0).max(1e-5);
    let mut codes = vec![0i8; groups * GROUP];
    encode(x, scale, &mut codes[..x.len()]);
    let sums = codes.chunks_exact(GROUP).map(|c| c.iter().map(|v| *v as i32).sum()).collect();
    Activation { codes, sums, scale }
}

fn encode(x: &[f32], scale: f32, codes: &mut [i8]) {
    #[cfg(target_arch = "x86_64")]
    let done = if std::is_x86_feature_detected!("avx2") { unsafe { encode_avx2(x, scale, codes) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (code, value) in codes[done..].iter_mut().zip(&x[done..]) {
        *code = (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_avx2(x: &[f32], scale: f32, codes: &mut [i8]) -> usize {
    use std::arch::x86_64::*;
    let blocks = x.len().min(codes.len()) / 32;
    let divisor = _mm256_set1_ps(scale);
    let low = _mm256_set1_ps(-127.0);
    let high = _mm256_set1_ps(127.0);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let source = x.as_ptr();
    let target = codes.as_mut_ptr();
    for block in 0..blocks {
        let mut ints = [_mm256_setzero_si256(); 4];
        for (k, int) in ints.iter_mut().enumerate() {
            let value = _mm256_div_ps(_mm256_loadu_ps(source.add(block * 32 + k * 8)), divisor);
            let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(value);
            let clamped = _mm256_min_ps(_mm256_max_ps(rounded, low), high);
            let ordered = _mm256_cmp_ps::<_CMP_ORD_Q>(value, value);
            *int = _mm256_cvtps_epi32(_mm256_and_ps(clamped, ordered));
        }
        let packed = _mm256_packs_epi16(_mm256_packs_epi32(ints[0], ints[1]), _mm256_packs_epi32(ints[2], ints[3]));
        _mm256_storeu_si256(target.add(block * 32) as *mut __m256i, _mm256_permutevar8x32_epi32(packed, order));
    }
    blocks * 32
}

pub fn quantize_parallel(x: &[f32], groups: usize) -> Activation {
    use crate::pool::{pool, Pool, SendPtr};
    if x.len() < 1 << 16 {
        return quantize(x, groups);
    }
    let threads = pool().threads();
    let mut partial = vec![0.0f32; threads];
    let partial_ptr = SendPtr::new(&mut partial);
    pool().run(|index, count| {
        let range = Pool::split(x.len(), index, count);
        let value = absmax(&x[range]);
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

const BLOCK: usize = 8;
const PREFETCH: usize = 2048;

struct OutPtr(*mut f32);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

struct Batch {
    codes: [*const i8; BLOCK],
    tokens: usize,
    token0: usize,
    sums: *const f32,
    scales: [f32; BLOCK],
}

unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

struct Prepared {
    _sums: Vec<f32>,
    batches: Vec<Batch>,
}

impl Prepared {
    fn new(acts: &[Activation], groups: usize) -> Self {
        let blocks = acts.len().div_ceil(BLOCK);
        let mut sums = vec![0.0f32; blocks * groups * BLOCK];
        let mut batches = Vec::with_capacity(blocks);
        for block in 0..blocks {
            let token0 = block * BLOCK;
            let tokens = (acts.len() - token0).min(BLOCK);
            let mut scales = [0.0f32; BLOCK];
            let mut codes = [acts[token0].codes.as_ptr(); BLOCK];
            let sums_block = &mut sums[block * groups * BLOCK..(block + 1) * groups * BLOCK];
            for (t, act) in acts[token0..token0 + tokens].iter().enumerate() {
                scales[t] = act.scale;
                codes[t] = act.codes.as_ptr();
                for group in 0..groups {
                    sums_block[group * BLOCK + t] = act.sums[group] as f32;
                }
            }
            batches.push(Batch { codes, tokens, token0, sums: unsafe { sums.as_ptr().add(block * groups * BLOCK) }, scales });
        }
        Self { _sums: sums, batches }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Batch, Packed, BLOCK, GROUP, PREFETCH};
    use std::arch::x86_64::*;

    pub trait Isa {
        type Codes: Copy;
        unsafe fn decode(bytes: *const u8) -> Self::Codes;
        unsafe fn dot(codes: Self::Codes, acts: *const i8) -> __m256i;
    }

    pub struct Avx2;
    pub struct AvxVnni;
    pub struct Avx512Vnni;

    #[inline(always)]
    unsafe fn decode_quads(bytes: *const u8) -> [__m256i; 4] {
        let mask = _mm256_set1_epi8(3);
        let bytes = _mm256_loadu_si256(bytes as *const __m256i);
        [
            _mm256_and_si256(bytes, mask),
            _mm256_and_si256(_mm256_srli_epi16::<2>(bytes), mask),
            _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask),
            _mm256_and_si256(_mm256_srli_epi16::<6>(bytes), mask),
        ]
    }

    impl Isa for Avx2 {
        type Codes = [__m256i; 4];

        #[inline(always)]
        unsafe fn decode(bytes: *const u8) -> Self::Codes {
            decode_quads(bytes)
        }

        #[inline(always)]
        unsafe fn dot(c: Self::Codes, base: *const i8) -> __m256i {
            let a0 = _mm256_loadu_si256(base as *const __m256i);
            let a1 = _mm256_loadu_si256(base.add(32) as *const __m256i);
            let a2 = _mm256_loadu_si256(base.add(64) as *const __m256i);
            let a3 = _mm256_loadu_si256(base.add(96) as *const __m256i);
            let s01 = _mm256_add_epi16(_mm256_maddubs_epi16(c[0], a0), _mm256_maddubs_epi16(c[1], a1));
            let s23 = _mm256_add_epi16(_mm256_maddubs_epi16(c[2], a2), _mm256_maddubs_epi16(c[3], a3));
            _mm256_madd_epi16(_mm256_add_epi16(s01, s23), _mm256_set1_epi16(1))
        }
    }

    impl Isa for AvxVnni {
        type Codes = [__m256i; 4];

        #[inline(always)]
        unsafe fn decode(bytes: *const u8) -> Self::Codes {
            decode_quads(bytes)
        }

        #[inline(always)]
        unsafe fn dot(c: Self::Codes, base: *const i8) -> __m256i {
            let s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), c[0], _mm256_loadu_si256(base as *const __m256i));
            let s = _mm256_dpbusd_avx_epi32(s, c[1], _mm256_loadu_si256(base.add(32) as *const __m256i));
            let s = _mm256_dpbusd_avx_epi32(s, c[2], _mm256_loadu_si256(base.add(64) as *const __m256i));
            _mm256_dpbusd_avx_epi32(s, c[3], _mm256_loadu_si256(base.add(96) as *const __m256i))
        }
    }

    impl Isa for Avx512Vnni {
        type Codes = [__m512i; 2];

        #[inline(always)]
        unsafe fn decode(bytes: *const u8) -> Self::Codes {
            let mask = _mm512_set1_epi8(3);
            let shift01 = _mm512_inserti64x4::<1>(_mm512_setzero_si512(), _mm256_set1_epi16(2));
            let shift23 = _mm512_add_epi16(shift01, _mm512_set1_epi16(4));
            let raw = _mm512_broadcast_i64x4(_mm256_loadu_si256(bytes as *const __m256i));
            [_mm512_and_si512(_mm512_srlv_epi16(raw, shift01), mask), _mm512_and_si512(_mm512_srlv_epi16(raw, shift23), mask)]
        }

        #[inline(always)]
        unsafe fn dot(c: Self::Codes, base: *const i8) -> __m256i {
            let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c[0], _mm512_loadu_si512(base as *const _));
            let s = _mm512_dpbusd_epi32(s, c[1], _mm512_loadu_si512(base.add(64) as *const _));
            _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s))
        }
    }

    #[inline(always)]
    unsafe fn sum_lanes(acc: __m256) -> f32 {
        let high = _mm256_extractf128_ps(acc, 1);
        let low = _mm256_castps256_ps128(acc);
        let quad = _mm_add_ps(high, low);
        let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
        let single = _mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair));
        _mm_cvtss_f32(single)
    }

    #[inline(always)]
    unsafe fn tile<I: Isa, const R: usize, const T: usize>(packed: &Packed, row: usize, batch: &Batch, out: *mut f32) {
        let groups = packed.groups;
        let row_bytes = groups * 32;
        let planes = packed.planes.as_ptr().add(row * row_bytes);
        let scales = packed.scales.as_ptr().add(row * groups);
        let ahead = planes.wrapping_add(PREFETCH);
        let mut acc = [[_mm256_setzero_ps(); T]; R];
        for group in 0..groups {
            let fetch = ahead.wrapping_add(group * 32 * R);
            for line in 0..(32 * R).div_ceil(64) {
                _mm_prefetch::<_MM_HINT_T0>(fetch.wrapping_add(line * 64) as *const i8);
            }
            let codes: [I::Codes; R] = std::array::from_fn(|r| unsafe { I::decode(planes.add(r * row_bytes + group * 32)) });
            let scale: [__m256; R] = std::array::from_fn(|r| unsafe { _mm256_set1_ps(*scales.add(r * groups + group)) });
            for t in 0..T {
                let a = batch.codes.get_unchecked(t).add(group * GROUP);
                for r in 0..R {
                    let s = I::dot(codes[r], a);
                    acc[r][t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), scale[r], acc[r][t]);
                }
            }
        }
        let mut correction = [_mm256_setzero_ps(); R];
        for group in 0..groups {
            let sums = _mm256_loadu_ps(batch.sums.add(group * BLOCK));
            for r in 0..R {
                correction[r] = _mm256_add_ps(correction[r], _mm256_mul_ps(sums, _mm256_set1_ps(*scales.add(r * groups + group))));
            }
        }
        let rows = packed.out_features;
        for r in 0..R {
            let mut values = [0.0f32; BLOCK];
            _mm256_storeu_ps(values.as_mut_ptr(), correction[r]);
            let bias = *packed.bias.get_unchecked(row + r);
            for t in 0..T {
                *out.add((batch.token0 + t) * rows + row + r) = (sum_lanes(acc[r][t]) - values[t]) * batch.scales[t] + bias;
            }
        }
    }

    #[inline(always)]
    pub unsafe fn span<I: Isa, const R: usize, const T: usize>(packed: &Packed, start: usize, end: usize, batch: &Batch, out: *mut f32) {
        let mut row = start;
        while row + R <= end {
            tile::<I, R, T>(packed, row, batch, out);
            row += R;
        }
        while row < end {
            tile::<I, 1, T>(packed, row, batch, out);
            row += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn span_avx2<const R: usize, const T: usize>(packed: &Packed, start: usize, end: usize, batch: &Batch, out: *mut f32) {
        span::<Avx2, R, T>(packed, start, end, batch, out)
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn span_avxvnni<const R: usize, const T: usize>(packed: &Packed, start: usize, end: usize, batch: &Batch, out: *mut f32) {
        span::<AvxVnni, R, T>(packed, start, end, batch, out)
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
    pub unsafe fn span_avx512vnni<const R: usize, const T: usize>(packed: &Packed, start: usize, end: usize, batch: &Batch, out: *mut f32) {
        span::<Avx512Vnni, R, T>(packed, start, end, batch, out)
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{Batch, Packed, BLOCK, GROUP, PREFETCH};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn prefetch(pointer: *const u8) {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) pointer, options(nostack, readonly, preserves_flags));
    }

    #[inline(always)]
    unsafe fn sum_lanes(low: float32x4_t, high: float32x4_t) -> f32 {
        let quad = vaddq_f32(high, low);
        let first = vgetq_lane_f32::<0>(quad) + vgetq_lane_f32::<2>(quad);
        let second = vgetq_lane_f32::<1>(quad) + vgetq_lane_f32::<3>(quad);
        first + second
    }

    #[inline(always)]
    unsafe fn unpack(bytes: uint8x16_t) -> [int8x16_t; 4] {
        let mask = vdupq_n_u8(3);
        [
            vreinterpretq_s8_u8(vandq_u8(bytes, mask)),
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(bytes), mask)),
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(bytes), mask)),
            vreinterpretq_s8_u8(vshrq_n_u8::<6>(bytes)),
        ]
    }

    #[inline(always)]
    unsafe fn quads_neon(c: &[int8x16_t; 4], a: &[int8x16_t; 4]) -> int32x4_t {
        let mut low = vmull_s8(vget_low_s8(c[0]), vget_low_s8(a[0]));
        let mut high = vmull_high_s8(c[0], a[0]);
        for k in 1..4 {
            low = vmlal_s8(low, vget_low_s8(c[k]), vget_low_s8(a[k]));
            high = vmlal_high_s8(high, c[k], a[k]);
        }
        vpaddq_s32(vpaddlq_s16(low), vpaddlq_s16(high))
    }

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        std::arch::asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
        acc
    }

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn quads_dot(c: &[int8x16_t; 4], a: &[int8x16_t; 4]) -> int32x4_t {
        let mut s = vdupq_n_s32(0);
        for k in 0..4 {
            s = sdot(s, c[k], a[k]);
        }
        s
    }

    #[inline(always)]
    unsafe fn tile<const DOT: bool, const R: usize, const T: usize>(packed: &Packed, row: usize, batch: &Batch, out: *mut f32) {
        let groups = packed.groups;
        let row_bytes = groups * 32;
        let planes = packed.planes.as_ptr().add(row * row_bytes);
        let scales = packed.scales.as_ptr().add(row * groups);
        let ahead = planes.wrapping_add(PREFETCH);
        let mut acc_low = [[vdupq_n_f32(0.0); T]; R];
        let mut acc_high = [[vdupq_n_f32(0.0); T]; R];
        for group in 0..groups {
            let fetch = ahead.wrapping_add(group * 32 * R);
            for line in 0..(32 * R).div_ceil(64) {
                prefetch(fetch.wrapping_add(line * 64));
            }
            let codes: [[[int8x16_t; 4]; 2]; R] = std::array::from_fn(|r| unsafe {
                let bytes = planes.add(r * row_bytes + group * 32);
                [unpack(vld1q_u8(bytes)), unpack(vld1q_u8(bytes.add(16)))]
            });
            let scale: [float32x4_t; R] = std::array::from_fn(|r| unsafe { vdupq_n_f32(*scales.add(r * groups + group)) });
            for t in 0..T {
                let a = batch.codes.get_unchecked(t).add(group * GROUP);
                let a_low = [vld1q_s8(a), vld1q_s8(a.add(32)), vld1q_s8(a.add(64)), vld1q_s8(a.add(96))];
                let a_high = [vld1q_s8(a.add(16)), vld1q_s8(a.add(48)), vld1q_s8(a.add(80)), vld1q_s8(a.add(112))];
                for r in 0..R {
                    let (s_low, s_high) = if DOT {
                        (quads_dot(&codes[r][0], &a_low), quads_dot(&codes[r][1], &a_high))
                    } else {
                        (quads_neon(&codes[r][0], &a_low), quads_neon(&codes[r][1], &a_high))
                    };
                    acc_low[r][t] = vfmaq_f32(acc_low[r][t], vcvtq_f32_s32(s_low), scale[r]);
                    acc_high[r][t] = vfmaq_f32(acc_high[r][t], vcvtq_f32_s32(s_high), scale[r]);
                }
            }
        }
        let mut correction = [[vdupq_n_f32(0.0); 2]; R];
        for group in 0..groups {
            let low = vld1q_f32(batch.sums.add(group * BLOCK));
            let high = vld1q_f32(batch.sums.add(group * BLOCK + 4));
            for r in 0..R {
                let scale = vdupq_n_f32(*scales.add(r * groups + group));
                correction[r][0] = vaddq_f32(correction[r][0], vmulq_f32(low, scale));
                correction[r][1] = vaddq_f32(correction[r][1], vmulq_f32(high, scale));
            }
        }
        let rows = packed.out_features;
        for r in 0..R {
            let mut values = [0.0f32; BLOCK];
            vst1q_f32(values.as_mut_ptr(), correction[r][0]);
            vst1q_f32(values.as_mut_ptr().add(4), correction[r][1]);
            let bias = *packed.bias.get_unchecked(row + r);
            for t in 0..T {
                *out.add((batch.token0 + t) * rows + row + r) = (sum_lanes(acc_low[r][t], acc_high[r][t]) - values[t]) * batch.scales[t] + bias;
            }
        }
    }

    #[inline(always)]
    unsafe fn span<const DOT: bool, const R: usize, const T: usize>(packed: &Packed, start: usize, end: usize, batch: &Batch, out: *mut f32) {
        let mut row = start;
        while row + R <= end {
            tile::<DOT, R, T>(packed, row, batch, out);
            row += R;
        }
        while row < end {
            tile::<DOT, 1, T>(packed, row, batch, out);
            row += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn span_neon<const R: usize, const T: usize>(packed: &Packed, start: usize, end: usize, batch: &Batch, out: *mut f32) {
        span::<false, R, T>(packed, start, end, batch, out)
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn span_neondot<const R: usize, const T: usize>(packed: &Packed, start: usize, end: usize, batch: &Batch, out: *mut f32) {
        span::<true, R, T>(packed, start, end, batch, out)
    }
}

macro_rules! by_tokens {
    ($module:ident, $span:ident, $packed:expr, $start:expr, $end:expr, $batch:expr, $out:expr, $($t:literal => $r:literal),*) => {
        match $batch.tokens {
            $($t => $module::$span::<$r, $t>($packed, $start, $end, $batch, $out),)*
            _ => unreachable!(),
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
    fn span(&self, kernel: Kernel, start: usize, end: usize, batch: &Batch, acts: &[Activation], out: *mut f32) {
        match kernel {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { by_tokens!(x86, span_avx2, self, start, end, batch, out, 1 => 2, 2 => 2, 3 => 1, 4 => 1, 5 => 1, 6 => 1, 7 => 1, 8 => 1) },
            #[cfg(target_arch = "x86_64")]
            Kernel::AvxVnni => unsafe { by_tokens!(x86, span_avxvnni, self, start, end, batch, out, 1 => 2, 2 => 2, 3 => 1, 4 => 1, 5 => 1, 6 => 1, 7 => 1, 8 => 1) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512Vnni => unsafe { by_tokens!(x86, span_avx512vnni, self, start, end, batch, out, 1 => 4, 2 => 4, 3 => 2, 4 => 2, 5 => 2, 6 => 2, 7 => 2, 8 => 2) },
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { by_tokens!(arm, span_neon, self, start, end, batch, out, 1 => 2, 2 => 2, 3 => 1, 4 => 1, 5 => 1, 6 => 1, 7 => 1, 8 => 1) },
            #[cfg(target_arch = "aarch64")]
            Kernel::NeonDot => unsafe { by_tokens!(arm, span_neondot, self, start, end, batch, out, 1 => 2, 2 => 2, 3 => 1, 4 => 1, 5 => 1, 6 => 1, 7 => 1, 8 => 1) },
            _ => rows_scalar(self, start, end, &acts[batch.token0..batch.token0 + batch.tokens], batch.token0, out),
        }
    }

    fn chunk_rows(&self, tokens: usize, threads: usize) -> usize {
        let rows = self.out_features;
        let row_bytes = (self.groups * 32).max(1);
        let mut chunk = rows.div_ceil(threads * 4).next_multiple_of(16).max(16);
        if tokens > BLOCK {
            chunk = chunk.min((CACHE_CHUNK / row_bytes / 16 * 16).max(16));
        }
        chunk
    }

    pub fn run(&self, kernel: Kernel, acts: &[Activation], out: &mut [f32]) {
        let rows = self.out_features;
        assert!(out.len() >= rows * acts.len());
        if rows == 0 || acts.is_empty() {
            return;
        }
        for act in acts {
            assert!(act.codes.len() >= self.groups * GROUP && act.sums.len() >= self.groups);
        }
        let prepared = Prepared::new(acts, self.groups);
        let pointer = OutPtr(out.as_mut_ptr());
        let pointer = &pointer;
        let pool = crate::pool::pool();
        let chunk = self.chunk_rows(acts.len(), pool.threads());
        pool.steal(rows.div_ceil(chunk), |index| {
            let start = index * chunk;
            let end = (start + chunk).min(rows);
            for batch in &prepared.batches {
                self.span(kernel, start, end, batch, acts, pointer.0);
            }
        });
    }
}

const CACHE_CHUNK: usize = 192 * 1024;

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
            for tokens in [1usize, 2, 3, 4, 5, 7, 8, 9, 13, 17] {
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
            for tokens in [1usize, 2, 3, 6, 8, 10, 19] {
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

    fn lane_reference(packed: &Packed, acts: &[Activation]) -> Vec<f32> {
        let mut out = Vec::with_capacity(packed.out_features * acts.len());
        for act in acts {
            for row in 0..packed.out_features {
                let mut lanes = [0.0f32; 8];
                let mut correction = 0.0f32;
                for group in 0..packed.groups {
                    let bytes = &packed.planes[(row * packed.groups + group) * 32..(row * packed.groups + group + 1) * 32];
                    let q = &act.codes[group * GROUP..(group + 1) * GROUP];
                    let scale = packed.scales[row * packed.groups + group];
                    for (lane, value) in lanes.iter_mut().enumerate() {
                        let mut sum = 0i32;
                        for j in 4 * lane..4 * lane + 4 {
                            for k in 0..4 {
                                sum += ((bytes[j] >> (2 * k)) & 3) as i32 * q[k * 32 + j] as i32;
                            }
                        }
                        *value = (sum as f32).mul_add(scale, *value);
                    }
                    correction += act.sums[group] as f32 * scale;
                }
                let quad: Vec<f32> = (0..4).map(|i| lanes[4 + i] + lanes[i]).collect();
                let single = (quad[0] + quad[2]) + (quad[1] + quad[3]);
                out.push((single - correction) * act.scale + packed.bias[row]);
            }
        }
        out
    }

    #[test]
    fn blocked_simd_kernels_match_lane_reference_bitwise() {
        let mut random = Random(0x1234_5678_9abc_def1);
        let kernels: Vec<Kernel> = available().into_iter().filter(|k| *k != Kernel::Scalar).collect();
        for &(rows, groups) in &[(1usize, 1usize), (2, 3), (3, 2), (5, 7), (17, 4), (33, 9), (130, 16), (301, 5), (1000, 2)] {
            let packed = packed(&mut random, rows, groups, false);
            for tokens in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 17, 19, 24, 33] {
                let acts: Vec<Activation> = (0..tokens).map(|_| activation(&mut random, groups, false)).collect();
                let expected = lane_reference(&packed, &acts);
                for kernel in &kernels {
                    let got = outputs(&packed, *kernel, &acts);
                    for (index, (a, b)) in got.iter().zip(&expected).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{:?} rows {rows} groups {groups} tokens {tokens} index {index}: {a} vs {b}", kernel);
                    }
                }
                let scalar = outputs(&packed, Kernel::Scalar, &acts);
                let reference = reference(&packed, &acts);
                assert_eq!(scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
        }
    }

    fn quantize_reference(x: &[f32], groups: usize) -> Activation {
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = (amax / 127.0).max(1e-5);
        let mut codes = vec![0i8; groups * GROUP];
        for (code, value) in codes.iter_mut().zip(x) {
            *code = (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        let sums = codes.chunks_exact(GROUP).map(|c| c.iter().map(|v| *v as i32).sum()).collect();
        Activation { codes, sums, scale }
    }

    fn assert_same(a: &Activation, b: &Activation, label: &str) {
        assert_eq!(a.scale.to_bits(), b.scale.to_bits(), "{label} scale");
        assert_eq!(a.codes, b.codes, "{label} codes");
        assert_eq!(a.sums, b.sums, "{label} sums");
    }

    #[test]
    fn fast_quantize_matches_scalar_reference() {
        let mut random = Random(0x5151_7a7a_0303_c0c0);
        for &width in &[1usize, 7, 31, 32, 33, 127, 128, 200, 2048, 2083, 8192, 70_000, 140_001] {
            let groups = width.div_ceil(GROUP);
            for case in 0..4 {
                let mut x: Vec<f32> = (0..width).map(|_| (random.below(1 << 24) as f32 - (1 << 23) as f32) / (1 << 16) as f32).collect();
                if case == 1 {
                    let peak = 127.0 * 0.25;
                    x[0] = peak;
                    for (i, v) in x.iter_mut().enumerate().skip(1) {
                        *v = (i % 255) as f32 * 0.125 - 15.875;
                    }
                }
                if case == 2 && width > 40 {
                    x[3] = f32::NAN;
                    x[35] = -0.0;
                    x[36] = f32::INFINITY;
                }
                if case == 3 {
                    for v in x.iter_mut() {
                        *v *= 1e-9;
                    }
                }
                let expected = quantize_reference(&x, groups);
                assert_same(&quantize(&x, groups), &expected, &format!("quantize width {width} case {case}"));
                assert_same(&quantize_parallel(&x, groups), &expected, &format!("parallel width {width} case {case}"));
            }
        }
    }

    #[test]
    fn detect_returns_an_available_kernel() {
        assert!(available().contains(&detect()));
        assert_eq!(*available().last().unwrap(), Kernel::Scalar);
    }
}
