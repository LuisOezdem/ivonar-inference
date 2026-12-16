#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif
#ifndef MAX_CHUNKS
#define MAX_CHUNKS 70
#endif
#ifndef MAX_TOPK
#define MAX_TOPK 256
#endif
#ifndef ROPE_GROUP
#define ROPE_GROUP 1
#endif
#ifndef THREADS
#define THREADS 256
#endif
#ifndef PREFETCH
#define PREFETCH 4
#endif
#define NARROW_PER_THREAD 4
#define MID_PER_THREAD 8
#define STREAM_PER_THREAD (-1)
#define ATTN_THREADS 64
#define HALF_DIM (HEAD_DIM / 2)
#define PARTIAL_STRIDE (HEAD_DIM + 2)
#define RECURRENT_MAX_THREADS 1024
#define RECURRENT_MAX_STATE 512
#ifndef TILE
#define TILE 64
#endif
#define TILE_STATE 16
#define TILE_HEAD 128
#define TILE_TAPS 8
#define TILE_PHASE 4
#define RECURRENT_SPAN 32
#ifndef GEMM_MIN_BLOCKS
#define GEMM_MIN_BLOCKS 2
#endif
#ifndef TILE_GROUP_NARROW
#define TILE_GROUP_NARROW 8
#endif
#ifndef TILE_GROUP_WIDE
#define TILE_GROUP_WIDE 8
#endif
#define NARROW_CHUNKS (NARROW_PER_THREAD * THREADS / 64)
#define WINDOW_CHUNKS 32
#define SAMPLE_THREADS 1024
#define SAMPLE_WARPS (SAMPLE_THREADS / 32)
#define SAMPLE_BATCH 4
#define SAMPLE_DELTAS 6
#define BOUND_GROUP 64
#define SAMPLE_GROUPS 1024
#define BOUND_BUCKETS 16
#define NEG_INF __int_as_float(0xff800000)

typedef unsigned short half_t;
typedef unsigned char u8;

enum { MODE_PLAIN = 0, MODE_NORM = 1, MODE_ATTN = 2 };
enum { EPI_STORE = 0, EPI_RESIDUAL = 1, EPI_SILU_PAIR = 2 };

__device__ __forceinline__ int dp4a(int a, int b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ float h2f(half_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

__device__ __forceinline__ half_t f2h(float f) {
  half_t h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_max(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

__device__ __forceinline__ float block_max(float v, float* slots) {
  v = warp_max(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (lane == 0) slots[warp] = v;
  __syncthreads();
  float peak = slots[0];
  for (int w = 1; w < warps; ++w) peak = fmaxf(peak, slots[w]);
  return peak;
}

__device__ __forceinline__ float block_sum(float v, float* slots) {
  v = warp_sum(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (lane == 0) slots[warp] = v;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < warps; ++w) total += slots[w];
  return total;
}

__device__ __forceinline__ void prefetch_l2(const u8* __restrict__ next, int next_bytes) {
  if (next == nullptr) return;
  const int lines = (next_bytes + 127) >> 7;
  const int blocks = gridDim.x * gridDim.y;
  const int block = blockIdx.x + blockIdx.y * gridDim.x;
  for (int line = block * blockDim.x + threadIdx.x; line < lines; line += blocks * blockDim.x) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(next + ((size_t)line << 7)));
  }
}

__device__ __forceinline__ int q8_offset(int i) {
  const int u = i >> 6;
  const int quad = (i >> 4) & 3;
  const int slot = (quad + (u >> 1)) & 3;
  return u * 64 + slot * 16 + (i & 3) * 4 + ((i >> 2) & 3);
}

__device__ __forceinline__ int q8_lane_offset(int i) {
  return (i >> 6) * 64 + (i & 3) * 16 + ((i >> 4) & 3) * 4 + ((i >> 2) & 3);
}

template <bool LANED>
__device__ __forceinline__ int q8_slot(int i) {
  return LANED ? q8_lane_offset(i) : q8_offset(i);
}

template <int MODE>
__device__ __forceinline__ float source_value(
    const float* __restrict__ input, const float* __restrict__ aux, int i, int n, int splits) {
  if (MODE == MODE_ATTN) {
    const int head = i / HEAD_DIM, dim = i - head * HEAD_DIM;
    const float* base = input + (size_t)head * splits * PARTIAL_STRIDE;
    float peak = NEG_INF;
    for (int s = 0; s < splits; ++s) peak = fmaxf(peak, base[s * PARTIAL_STRIDE]);
    float total = 0.0f, value = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const float* part = base + s * PARTIAL_STRIDE;
      const float weight = part[0] == NEG_INF ? 0.0f : expf(part[0] - peak);
      total += weight * part[1];
      value += weight * part[2 + dim];
    }
    return value / total;
  }
  return input[i];
}

template <int MODE, int PER_THREAD, bool LANED = false>
__device__ __forceinline__ float quantize_source(
    const float* __restrict__ input, const float* __restrict__ aux, int n, float eps, int splits,
    signed char* q8, int* xsum, float* slots) {
  const int tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  float values[PER_THREAD];
  float weights[PER_THREAD];
  float squares = 0.0f;
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const int i = tid + k * THREADS;
    float v = 0.0f;
    if (i < n) {
      v = source_value<MODE>(input, aux, i, n, splits);
      if (MODE == MODE_NORM) weights[k] = aux[i];
    }
    values[k] = v;
    squares += v * v;
  }
  for (int i = n + tid; i < chunks * 64; i += THREADS) q8[q8_slot<LANED>(i)] = 0;
  if (MODE == MODE_NORM) {
    squares = block_sum(squares, slots);
    const float inv_rms = 1.0f / sqrtf(squares / (float)n + eps);
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
      values[k] = fminf(fmaxf(values[k] * inv_rms, -8.0f), 8.0f) * weights[k];
    }
  }
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) amax = fmaxf(amax, fabsf(values[k]));
  amax = block_max(amax, slots + 32);
  const float scale = fmaxf(amax / 127.0f, 1e-5f);
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const int i = tid + k * THREADS;
    if (i < n) q8[q8_slot<LANED>(i)] = (signed char)(int)rintf(values[k] / scale);
  }
  __syncthreads();
  if (!LANED && tid < chunks) {
    const int* words = (const int*)q8 + tid * 16;
    int total = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) total = dp4a(words[w], 0x01010101, total);
    xsum[tid] = total;
  }
  __syncthreads();
  return scale;
}

template <int MODE, bool LANED = false>
__device__ __forceinline__ float quantize_stream(
    const float* __restrict__ input, const float* __restrict__ aux, int n, float eps, int splits,
    signed char* q8, int* xsum, float* slots) {
  const int tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  float inv_rms = 1.0f;
  if (MODE == MODE_NORM) {
    float squares = 0.0f;
    for (int i = tid; i < n; i += THREADS) {
      const float v = input[i];
      squares += v * v;
    }
    squares = block_sum(squares, slots);
    inv_rms = rsqrtf(squares / (float)n + eps);
  }
  float amax = 0.0f;
  for (int i = tid; i < n; i += THREADS) {
    float v = source_value<MODE>(input, aux, i, n, splits);
    if (MODE == MODE_NORM) v = fminf(fmaxf(v * inv_rms, -8.0f), 8.0f) * aux[i];
    amax = fmaxf(amax, fabsf(v));
  }
  amax = block_max(amax, slots + 32);
  const float scale = fmaxf(amax / 127.0f, 1e-5f);
  for (int i = n + tid; i < chunks * 64; i += THREADS) q8[q8_slot<LANED>(i)] = 0;
  for (int i = tid; i < n; i += THREADS) {
    float v = source_value<MODE>(input, aux, i, n, splits);
    if (MODE == MODE_NORM) v = fminf(fmaxf(v * inv_rms, -8.0f), 8.0f) * aux[i];
    q8[q8_slot<LANED>(i)] = (signed char)(int)rintf(v / scale);
  }
  __syncthreads();
  if (!LANED && tid < chunks) {
    const int* words = (const int*)q8 + tid * 16;
    int total = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) total = dp4a(words[w], 0x01010101, total);
    xsum[tid] = total;
  }
  __syncthreads();
  return scale;
}

__device__ __forceinline__ int quad_dot(unsigned int w, const int4 a, int dot) {
  dot = dp4a(w & 0x03030303, a.x, dot);
  dot = dp4a((w >> 2) & 0x03030303, a.y, dot);
  dot = dp4a((w >> 4) & 0x03030303, a.z, dot);
  dot = dp4a((w >> 6) & 0x03030303, a.w, dot);
  return dot;
}

__device__ __forceinline__ float chunk_dot(
    const uint4 w, const signed char* __restrict__ chunk, int rotation, int chunk_sum, half_t scale) {
  const int4* quads = (const int4*)chunk;
  int dot = 0;
  dot = quad_dot(w.x, quads[rotation], dot);
  dot = quad_dot(w.y, quads[(rotation + 1) & 3], dot);
  dot = quad_dot(w.z, quads[(rotation + 2) & 3], dot);
  dot = quad_dot(w.w, quads[(rotation + 3) & 3], dot);
  return (float)(dot - chunk_sum) * h2f(scale);
}

__device__ __forceinline__ void unpack_word(unsigned int w, int* codes) {
  codes[0] = w & 0x03030303;
  codes[1] = (w >> 2) & 0x03030303;
  codes[2] = (w >> 4) & 0x03030303;
  codes[3] = (w >> 6) & 0x03030303;
}

__device__ __forceinline__ void unpack_chunk(const uint4 w, int* codes) {
  unpack_word(w.x, codes);
  unpack_word(w.y, codes + 4);
  unpack_word(w.z, codes + 8);
  unpack_word(w.w, codes + 12);
}

__device__ __forceinline__ int quad_dot_unpacked(const int* codes, const int4 a, int dot) {
  dot = dp4a(codes[0], a.x, dot);
  dot = dp4a(codes[1], a.y, dot);
  dot = dp4a(codes[2], a.z, dot);
  dot = dp4a(codes[3], a.w, dot);
  return dot;
}

__device__ __forceinline__ float chunk_dot_unpacked(
    const int* codes, const signed char* __restrict__ chunk, int rotation, int chunk_sum, float scale) {
  const int4* quads = (const int4*)chunk;
  int dot = 0;
  dot = quad_dot_unpacked(codes, quads[rotation], dot);
  dot = quad_dot_unpacked(codes + 4, quads[(rotation + 1) & 3], dot);
  dot = quad_dot_unpacked(codes + 8, quads[(rotation + 2) & 3], dot);
  dot = quad_dot_unpacked(codes + 12, quads[(rotation + 3) & 3], dot);
  return (float)(dot - chunk_sum) * scale;
}

#define GEMV_ARGS                                                                                        \
  const float* __restrict__ input, const float* __restrict__ aux, const signed char* __restrict__ q8_in, \
      const int* __restrict__ xsum_in, const float* __restrict__ scale_in, const u8* __restrict__ packed, \
      const half_t* __restrict__ scales, const float* __restrict__ bias, float* __restrict__ output,    \
      int rows, int n, int row_bytes, int groups, int lanes, int splits, float eps,                     \
      const u8* __restrict__ next, int next_bytes
#define GEMV_PASS \
  input, aux, q8_in, xsum_in, scale_in, packed, scales, bias, output, rows, n, row_bytes, groups, lanes, splits, eps, next, next_bytes

template <int MODE, int EPI, int PER_THREAD>
__device__ __forceinline__ void gemv_body(GEMV_ARGS) {
  __shared__ __align__(16) signed char q8[MAX_CHUNKS * 64];
  __shared__ int xsum[MAX_CHUNKS];
  __shared__ float slots[64];
  const int tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  const int per_tile = THREADS / lanes;
  const int tiles = (rows + per_tile - 1) / per_tile;
  const int sub = tid & (lanes - 1);
  int tile = blockIdx.x;
  int row = tile * per_tile + tid / lanes;
  bool active = row < rows;
  uint4 ahead[PREFETCH];
#pragma unroll
  for (int k = 0; k < PREFETCH; ++k) {
    const int u = sub + k * lanes;
    ahead[k] = (active && u < chunks) ? __ldg((const uint4*)(packed + (size_t)row * row_bytes) + u)
                                      : make_uint4(0u, 0u, 0u, 0u);
  }
  float scale;
  if (PER_THREAD == 0) {
    for (int i = tid; i < chunks * 16; i += THREADS) ((int*)q8)[i] = ((const int*)q8_in)[i];
    if (tid < chunks) xsum[tid] = xsum_in[tid];
    scale = *scale_in;
    __syncthreads();
  } else if (PER_THREAD < 0) {
    scale = quantize_stream<MODE>(input, aux, n, eps, splits, q8, xsum, slots);
  } else {
    scale = quantize_source<MODE, (PER_THREAD > 0 ? PER_THREAD : 1)>(input, aux, n, eps, splits, q8, xsum, slots);
  }
  for (; tile < tiles; tile += gridDim.x) {
    row = tile * per_tile + tid / lanes;
    active = row < rows;
    const uint4* wrow = (const uint4*)(packed + (size_t)(active ? row : 0) * row_bytes);
    const int next_row = (tile + gridDim.x) * per_tile + tid / lanes;
    const bool next_active = tile + gridDim.x < tiles && next_row < rows;
    const uint4* wnext = (const uint4*)(packed + (size_t)(next_active ? next_row : 0) * row_bytes);
    float acc = 0.0f;
    if (active) {
      const half_t* srow = scales + (size_t)row * groups;
#pragma unroll
      for (int k = 0; k < PREFETCH; ++k) {
        const int u = sub + k * lanes;
        if (u < chunks) acc += chunk_dot(ahead[k], q8 + u * 64, (u >> 1) & 3, xsum[u], srow[u >> 1]);
      }
#pragma unroll
      for (int k = 0; k < PREFETCH; ++k) {
        const int u = sub + k * lanes;
        ahead[k] = (next_active && u < chunks) ? __ldg(wnext + u) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll 2
      for (int u = sub + PREFETCH * lanes; u < chunks; u += lanes) {
        acc += chunk_dot(__ldg(wrow + u), q8 + u * 64, (u >> 1) & 3, xsum[u], srow[u >> 1]);
      }
    }
    for (int offset = 1; offset < lanes; offset <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    float result = acc * scale;
    if (active && bias) result += bias[row];
    if (EPI == EPI_SILU_PAIR) {
      const float partner = __shfl_down_sync(0xffffffffu, result, lanes);
      if (active && sub == 0 && (row & 1) == 0) output[row >> 1] = silu_f(result) * partner;
    } else if (active && sub == 0) {
      if (EPI == EPI_RESIDUAL) output[row] += result;
      else output[row] = result;
    }
  }
  prefetch_l2(next, next_bytes);
}

#define DEFINE_GEMV(name, MODE, EPI)                                                                         extern "C" __global__ void __launch_bounds__(THREADS) name(GEMV_ARGS) {                                      gemv_body<MODE, EPI, NARROW_PER_THREAD>(GEMV_PASS);                                                      }                                                                                                          extern "C" __global__ void __launch_bounds__(THREADS) name##_mid(GEMV_ARGS) {                                gemv_body<MODE, EPI, MID_PER_THREAD>(GEMV_PASS);                                                         }                                                                                                          extern "C" __global__ void __launch_bounds__(THREADS) name##_wide(GEMV_ARGS) {                               gemv_body<MODE, EPI, STREAM_PER_THREAD>(GEMV_PASS);                                                      }

DEFINE_GEMV(gemv_plain_store, MODE_PLAIN, EPI_STORE)
DEFINE_GEMV(gemv_plain_residual, MODE_PLAIN, EPI_RESIDUAL)
DEFINE_GEMV(gemv_norm_store, MODE_NORM, EPI_STORE)
DEFINE_GEMV(gemv_norm_silu_pair, MODE_NORM, EPI_SILU_PAIR)
DEFINE_GEMV(gemv_attn_residual, MODE_ATTN, EPI_RESIDUAL)

extern "C" __global__ void __launch_bounds__(THREADS) gemv_prequant_store(GEMV_ARGS) {
  gemv_body<MODE_PLAIN, EPI_STORE, 0>(GEMV_PASS);
}

#define QUANT_ARGS                                                                                      \
  const float* __restrict__ input, const float* __restrict__ aux, int n, float eps, int splits,        \
      signed char* __restrict__ q8_out, int* __restrict__ xsum_out, float* __restrict__ scale_out
#define QUANT_PASS input, aux, n, eps, splits, q8_out, xsum_out, scale_out

template <int MODE, int PER_THREAD>
__device__ __forceinline__ void quantize_body(QUANT_ARGS) {
  __shared__ float slots[64];
  const float scale = PER_THREAD < 0 ? quantize_stream<MODE>(input, aux, n, eps, splits, q8_out, xsum_out, slots)
                                     : quantize_source<MODE, (PER_THREAD > 0 ? PER_THREAD : 1)>(
                                           input, aux, n, eps, splits, q8_out, xsum_out, slots);
  if (threadIdx.x == 0) *scale_out = scale;
}

extern "C" __global__ void __launch_bounds__(THREADS) quantize_norm(QUANT_ARGS) {
  quantize_body<MODE_NORM, NARROW_PER_THREAD>(QUANT_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_norm_mid(QUANT_ARGS) {
  quantize_body<MODE_NORM, MID_PER_THREAD>(QUANT_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_norm_wide(QUANT_ARGS) {
  quantize_body<MODE_NORM, STREAM_PER_THREAD>(QUANT_PASS);
}

extern "C" __global__ void __launch_bounds__(THREADS) embed_token(
    const long long* __restrict__ token, const u8* __restrict__ packed, const half_t* __restrict__ scales,
    float* __restrict__ output, int n, int row_bytes, int groups) {
  const int i = blockIdx.x * THREADS + threadIdx.x;
  if (i >= n) return;
  const size_t row = (size_t)(*token);
  const int code = (packed[row * row_bytes + (i >> 2)] >> ((i & 3) * 2)) & 3;
  output[i] = (float)(code - 1) * h2f(scales[row * groups + (i >> 7)]);
}

extern "C" __global__ void __launch_bounds__(RECURRENT_MAX_THREADS) recurrent_step(
    const float* __restrict__ proj, const float* __restrict__ conv_weight, const float* __restrict__ conv_bias,
    float* __restrict__ conv_state, const float* __restrict__ decay, const float* __restrict__ theta,
    const float* __restrict__ skip, float* __restrict__ ssm_state, float* __restrict__ prev_force,
    float* __restrict__ output, int hidden, int state_dim, int head_dim, int conv_taps,
    float half_dt_min, float half_dt_range, int dims, const u8* __restrict__ next, int next_bytes) {
  __shared__ float partial[RECURRENT_MAX_THREADS];
  __shared__ float values[TILE_HEAD];
  __shared__ float coefficients[RECURRENT_MAX_STATE][5];
  prefetch_l2(next, next_bytes);
  const int head = blockIdx.x, tid = threadIdx.x;
  const int s = tid / dims, local = tid - s * dims;
  const int dim = blockIdx.y * dims + local;
  const int c = head * head_dim + dim;
  const float* bcdt = proj + 2 * hidden + head * 3 * state_dim;
  const size_t slot = (size_t)(head * state_dim + s) * head_dim + dim;
  const float previous = prev_force[slot];
  float* state = ssm_state + slot * 2;
  const float sr = state[0], si = state[1];
  if (s == 0) {
    const float* taps = conv_weight + c * conv_taps;
    float* window = conv_state + c * (conv_taps - 1);
    const float incoming = proj[c];
    float conv = conv_bias[c];
    for (int k = 0; k < conv_taps - 1; ++k) conv += taps[k] * window[k];
    conv += taps[conv_taps - 1] * incoming;
    for (int k = 0; k < conv_taps - 2; ++k) window[k] = window[k + 1];
    window[conv_taps - 2] = incoming;
    values[local] = silu_f(conv);
  }
  if (tid < state_dim) {
    const float half_dt = half_dt_min + sigmoid_f(bcdt[2 * state_dim + tid]) * half_dt_range;
    const int hs = head * state_dim + tid;
    const float magnitude = expf(2.0f * half_dt * decay[hs]);
    float sn, cs;
    sincosf(2.0f * half_dt * theta[hs], &sn, &cs);
    coefficients[tid][0] = tanhf(bcdt[tid]);
    coefficients[tid][1] = tanhf(bcdt[state_dim + tid]);
    coefficients[tid][2] = half_dt;
    coefficients[tid][3] = magnitude * cs;
    coefficients[tid][4] = magnitude * sn;
  }
  __syncthreads();
  const float value = values[local];
  const float b = coefficients[s][0], cc = coefficients[s][1], half_dt = coefficients[s][2];
  const float ar = coefficients[s][3], ai = coefficients[s][4];
  const float force = b * value;
  const float dr = (force + ar * previous) * half_dt;
  const float di = (ai * previous) * half_dt;
  const float nr = sr * ar - si * ai + dr;
  const float ni = sr * ai + si * ar + di;
  state[0] = nr;
  state[1] = ni;
  prev_force[slot] = force;
  partial[tid] = cc * nr;
  __syncthreads();
  if (s == 0) {
    float total = 0.0f;
    for (int k = 0; k < state_dim; ++k) total += partial[k * dims + local];
    output[c] = (total + skip[c] * value) * sigmoid_f(proj[hidden + c]);
  }
}

#define CACHE_FROM_TABLE(table)                                      half_t* __restrict__ k_cache = (half_t*)(table)[0];                half_t* __restrict__ v_cache = (half_t*)(table)[1];                const int max_len = (int)(table)[2]

__device__ __forceinline__ void load_half_row(const half_t* __restrict__ src, float* dst) {
  if (HEAD_DIM % 8 == 0) {
    const uint4* vec = (const uint4*)src;
#pragma unroll
    for (int c = 0; c < HEAD_DIM / 8; ++c) {
      const uint4 w = __ldg(vec + c);
      dst[c * 8 + 0] = h2f((half_t)(w.x & 0xffffu));
      dst[c * 8 + 1] = h2f((half_t)(w.x >> 16));
      dst[c * 8 + 2] = h2f((half_t)(w.y & 0xffffu));
      dst[c * 8 + 3] = h2f((half_t)(w.y >> 16));
      dst[c * 8 + 4] = h2f((half_t)(w.z & 0xffffu));
      dst[c * 8 + 5] = h2f((half_t)(w.z >> 16));
      dst[c * 8 + 6] = h2f((half_t)(w.w & 0xffffu));
      dst[c * 8 + 7] = h2f((half_t)(w.w >> 16));
    }
  } else {
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) dst[d] = h2f(src[d]);
  }
}

__device__ __forceinline__ void attention_merge(
    float m, float l, const float* acc, float* lane_weight, float (*lane_acc)[HEAD_DIM + 1], float* slots,
    float* __restrict__ out);

extern "C" __global__ void __launch_bounds__(ATTN_THREADS) attention_step(
    const float* __restrict__ qlk, const float* __restrict__ kv, const float* __restrict__ rope,
    const long long* __restrict__ position, const long long* __restrict__ cache,
    float* __restrict__ partial, int k_rope_offset, int nope_dim, int rope_dim, int v_offset,
    int splits, float scale, const u8* __restrict__ next, int next_bytes) {
  CACHE_FROM_TABLE(cache);
  __shared__ float sq[HEAD_DIM];
  __shared__ float sk[HEAD_DIM];
  __shared__ float sv[HEAD_DIM];
  __shared__ float lane_weight[ATTN_THREADS];
  __shared__ float lane_acc[ATTN_THREADS][HEAD_DIM + 1];
  __shared__ float slots[64];
  prefetch_l2(next, next_bytes);
  const int head = blockIdx.x, split = blockIdx.y, tid = threadIdx.x;
  const int pos = (int)(*position);
  for (int pair = tid; pair < HALF_DIM; pair += ATTN_THREADS) {
    const int d = 2 * pair;
    const size_t rope_slot = ((size_t)pos * HALF_DIM + pair) * 2;
    const float cr = rope[rope_slot], ci = rope[rope_slot + 1];
    const float q0 = qlk[head * HEAD_DIM + d], q1 = qlk[head * HEAD_DIM + d + 1];
    float k0, k1;
    if (d < nope_dim) {
      k0 = kv[head * nope_dim + d];
      k1 = kv[head * nope_dim + d + 1];
    } else {
      const int r = d - nope_dim;
      k0 = qlk[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r];
      k1 = qlk[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r + 1];
    }
    const float qr0 = q0 * cr - q1 * ci, qr1 = q0 * ci + q1 * cr;
    const float kr0 = k0 * cr - k1 * ci, kr1 = k0 * ci + k1 * cr;
    const float v0 = kv[v_offset + head * HEAD_DIM + d], v1 = kv[v_offset + head * HEAD_DIM + d + 1];
    sq[d] = qr0 * scale;
    sq[d + 1] = qr1 * scale;
    sk[d] = kr0;
    sk[d + 1] = kr1;
    sv[d] = v0;
    sv[d + 1] = v1;
    if (split == 0) {
      const size_t slot = ((size_t)head * max_len + pos) * HEAD_DIM + d;
      k_cache[slot] = f2h(kr0);
      k_cache[slot + 1] = f2h(kr1);
      v_cache[slot] = f2h(v0);
      v_cache[slot + 1] = f2h(v1);
    }
  }
  __syncthreads();
  const int total = pos + 1;
  const int per_split = (total + splits - 1) / splits;
  const int start = split * per_split;
  const int end = min(start + per_split, total);
  float m = NEG_INF, l = 0.0f;
  float acc[HEAD_DIM];
#pragma unroll
  for (int d = 0; d < HEAD_DIM; ++d) acc[d] = 0.0f;
  float row[HEAD_DIM];
  for (int j = start + tid; j < end; j += ATTN_THREADS) {
    float score = 0.0f;
    if (j == pos) {
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) score += sq[d] * sk[d];
    } else {
      load_half_row(k_cache + ((size_t)head * max_len + j) * HEAD_DIM, row);
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) score += sq[d] * row[d];
    }
    const float peak = fmaxf(m, score);
    const float correction = expf(m - peak);
    const float weight = expf(score - peak);
    l = l * correction + weight;
    if (j == pos) {
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) row[d] = sv[d];
    } else {
      load_half_row(v_cache + ((size_t)head * max_len + j) * HEAD_DIM, row);
    }
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) acc[d] = acc[d] * correction + weight * row[d];
    m = peak;
  }
  attention_merge(m, l, acc, lane_weight, lane_acc, slots, partial + ((size_t)head * splits + split) * PARTIAL_STRIDE);
}

__device__ __forceinline__ void attention_merge(
    float m, float l, const float* acc, float* lane_weight, float (*lane_acc)[HEAD_DIM + 1], float* slots,
    float* __restrict__ out) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int d = 0; d < HEAD_DIM; ++d) lane_acc[tid][d] = acc[d];
  const float peak = block_max(m, slots);
  const float weight = m == NEG_INF ? 0.0f : expf(m - peak);
  lane_weight[tid] = weight;
  const float total_weight = block_sum(weight * l, slots + 32);
  for (int d = tid; d < HEAD_DIM; d += ATTN_THREADS) {
    float value = 0.0f;
#pragma unroll 8
    for (int t = 0; t < ATTN_THREADS; ++t) value += lane_weight[t] * lane_acc[t][d];
    out[2 + d] = value;
  }
  if (tid == 0) {
    out[0] = peak;
    out[1] = total_weight;
  }
}

extern "C" __global__ void __launch_bounds__(THREADS) embed_tile(
    const long long* __restrict__ tokens, const u8* __restrict__ packed, const half_t* __restrict__ scales,
    float* __restrict__ output, int n, int row_bytes, int groups, int m) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * THREADS + threadIdx.x;
  if (i >= n || t >= m) return;
  const size_t row = (size_t)tokens[t];
  const int code = (packed[row * row_bytes + (i >> 2)] >> ((i & 3) * 2)) & 3;
  output[(size_t)t * n + i] = (float)(code - 1) * h2f(scales[row * groups + (i >> 7)]);
}

extern "C" __global__ void __launch_bounds__(THREADS) gather_token(
    const float* __restrict__ tile, float* __restrict__ output, int n, const long long* __restrict__ valid) {
  const int i = blockIdx.x * THREADS + threadIdx.x;
  if (i >= n) return;
  const int t = max((int)(*valid) - 1, 0);
  output[i] = tile[(size_t)t * n + i];
}

#define QUANT_TILE_ARGS                                                                                 \
  const float* __restrict__ input, int in_stride, const float* __restrict__ aux, int n, float eps,     \
      int splits, signed char* __restrict__ q8_out, int* __restrict__ xsum_out, float* __restrict__ scale_out
#define QUANT_TILE_PASS input, in_stride, aux, n, eps, splits, q8_out, xsum_out, scale_out

template <int MODE, int PER_THREAD, bool LANED = false>
__device__ __forceinline__ void quantize_tile_body(QUANT_TILE_ARGS) {
  __shared__ float slots[64];
  const int t = blockIdx.x;
  const int chunks = (n + 63) >> 6;
  const float scale =
      PER_THREAD < 0
          ? quantize_stream<MODE, LANED>(input + (size_t)t * in_stride, aux, n, eps, splits,
                                  q8_out + (size_t)t * chunks * 64, xsum_out + (size_t)t * chunks, slots)
          : quantize_source<MODE, (PER_THREAD > 0 ? PER_THREAD : 1), LANED>(
                input + (size_t)t * in_stride, aux, n, eps, splits, q8_out + (size_t)t * chunks * 64,
                xsum_out + (size_t)t * chunks, slots);
  if (threadIdx.x == 0) scale_out[t] = scale;
}

extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_norm(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_NORM, NARROW_PER_THREAD>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_norm_mid(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_NORM, MID_PER_THREAD>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_norm_wide(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_NORM, STREAM_PER_THREAD>(QUANT_TILE_PASS);
}
#define GEMM_ARGS                                                                                        \
  const signed char* __restrict__ q8_in, const int* __restrict__ xsum_in, const float* __restrict__ scale_in, \
      const u8* __restrict__ packed, const half_t* __restrict__ scales, const float* __restrict__ bias,    \
      float* __restrict__ output, int rows, int n, int row_bytes, int groups, int lanes, int out_stride, int m
#define GEMM_PASS q8_in, xsum_in, scale_in, packed, scales, bias, output, rows, n, row_bytes, groups, lanes, out_stride, m

#ifdef TENSOR_CORES
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_plain(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_PLAIN, NARROW_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_plain_mid(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_PLAIN, MID_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_plain_wide(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_PLAIN, STREAM_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_norm(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_NORM, NARROW_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_norm_mid(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_NORM, MID_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_norm_wide(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_NORM, STREAM_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_attn(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_ATTN, NARROW_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_attn_mid(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_ATTN, MID_PER_THREAD, true>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_lane_attn_wide(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_ATTN, STREAM_PER_THREAD, true>(QUANT_TILE_PASS);
}

#define MMA_TOKENS (TILE / 8)
#define MMA_STACKS 2
#define WIDE_PARTS 4
#define WIDE_STACKS 3

__device__ __forceinline__ void mma_s8(int* d, const int* a, int b0, int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float* d, const unsigned int* a, unsigned int b0, unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int trits(unsigned int word, int shift) {
  return (int)(((((word >> shift) & 0x03030303u) | 0x80808080u) - 0x01010101u) ^ 0x80808080u);
}

template <int EPI, int PARTS>
__device__ __forceinline__ void gemm_mma_body(GEMM_ARGS) {
  __shared__ __align__(16) float shares[PARTS > 1 ? (PARTS - 1) * WIDE_STACKS : 1][32][MMA_TOKENS * 4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int chunks = (n + 63) >> 6;
  const int part = warp % PARTS, stack = warp / PARTS, stacks = (blockDim.x >> 5) / PARTS;
  const int upper = (blockIdx.x * stacks + stack) * 16 + gid, lower = upper + 8;
  const bool has_upper = upper < rows, has_lower = lower < rows;
  const uint4* upper_codes = (const uint4*)(packed + (size_t)(has_upper ? upper : 0) * row_bytes);
  const uint4* lower_codes = (const uint4*)(packed + (size_t)(has_lower ? lower : 0) * row_bytes);
  const half_t* upper_scales = scales + (size_t)(has_upper ? upper : 0) * groups;
  const half_t* lower_scales = scales + (size_t)(has_lower ? lower : 0) * groups;
  const int4* active = (const int4*)q8_in + (size_t)gid * chunks * 4 + tig;
  const size_t step = (size_t)8 * chunks * 4;
  float acc[MMA_TOKENS][4];
#pragma unroll
  for (int k = 0; k < MMA_TOKENS; ++k) {
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[k][c] = 0.0f;
  }
  for (int g = part * groups / PARTS; g < (part + 1) * groups / PARTS; ++g) {
    int sums[MMA_TOKENS][4];
#pragma unroll
    for (int k = 0; k < MMA_TOKENS; ++k) {
#pragma unroll
      for (int c = 0; c < 4; ++c) sums[k][c] = 0;
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int u = 2 * g + half;
      if (u < chunks) {
        const uint4 p = __ldg(upper_codes + u), q = __ldg(lower_codes + u);
        const int shift = 2 * tig;
        const int first[4] = {trits(p.x, shift), trits(q.x, shift), trits(p.y, shift), trits(q.y, shift)};
        const int second[4] = {trits(p.z, shift), trits(q.z, shift), trits(p.w, shift), trits(q.w, shift)};
#pragma unroll
        for (int k = 0; k < MMA_TOKENS; ++k) {
          const int4 x = __ldg(active + k * step + (size_t)u * 4);
          mma_s8(sums[k], first, x.x, x.y);
          mma_s8(sums[k], second, x.z, x.w);
        }
      }
    }
    const float upper_scale = h2f(upper_scales[g]), lower_scale = h2f(lower_scales[g]);
#pragma unroll
    for (int k = 0; k < MMA_TOKENS; ++k) {
      acc[k][0] += (float)sums[k][0] * upper_scale;
      acc[k][1] += (float)sums[k][1] * upper_scale;
      acc[k][2] += (float)sums[k][2] * lower_scale;
      acc[k][3] += (float)sums[k][3] * lower_scale;
    }
  }
  if (PARTS > 1) {
    if (part != 0) {
#pragma unroll
      for (int k = 0; k < MMA_TOKENS; ++k) {
        *(float4*)&shares[stack * (PARTS - 1) + part - 1][lane][k * 4] = make_float4(acc[k][0], acc[k][1], acc[k][2], acc[k][3]);
      }
    }
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int other = 0; other < PARTS - 1; ++other) {
#pragma unroll
      for (int k = 0; k < MMA_TOKENS; ++k) {
        const float4 share = *(const float4*)&shares[stack * (PARTS - 1) + other][lane][k * 4];
        acc[k][0] += share.x;
        acc[k][1] += share.y;
        acc[k][2] += share.z;
        acc[k][3] += share.w;
      }
    }
  }
  const float upper_bias = has_upper && bias ? bias[upper] : 0.0f;
  const float lower_bias = has_lower && bias ? bias[lower] : 0.0f;
#pragma unroll
  for (int k = 0; k < MMA_TOKENS; ++k) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int t = 8 * k + 2 * tig + c;
      const float factor = scale_in[t];
      const float above = acc[k][c] * factor + upper_bias;
      const float below = acc[k][2 + c] * factor + lower_bias;
      float* line = output + (size_t)t * out_stride;
      if (EPI == EPI_SILU_PAIR) {
        const float above_partner = __shfl_xor_sync(0xffffffffu, above, 4);
        const float below_partner = __shfl_xor_sync(0xffffffffu, below, 4);
        if ((gid & 1) == 0) {
          if (has_upper) line[upper >> 1] = silu_f(above) * above_partner;
          if (has_lower) line[lower >> 1] = silu_f(below) * below_partner;
        }
      } else {
        if (has_upper) line[upper] = EPI == EPI_RESIDUAL ? line[upper] + above : above;
        if (has_lower) line[lower] = EPI == EPI_RESIDUAL ? line[lower] + below : below;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(MMA_STACKS * 32) gemm_mma_store(GEMM_ARGS) {
  gemm_mma_body<EPI_STORE, 1>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(MMA_STACKS * 32) gemm_mma_residual(GEMM_ARGS) {
  gemm_mma_body<EPI_RESIDUAL, 1>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(MMA_STACKS * 32) gemm_mma_silu_pair(GEMM_ARGS) {
  gemm_mma_body<EPI_SILU_PAIR, 1>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(WIDE_STACKS * WIDE_PARTS * 32) gemm_mma_store_wide(GEMM_ARGS) {
  gemm_mma_body<EPI_STORE, WIDE_PARTS>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(WIDE_STACKS * WIDE_PARTS * 32) gemm_mma_residual_wide(GEMM_ARGS) {
  gemm_mma_body<EPI_RESIDUAL, WIDE_PARTS>(GEMM_PASS);
}
#else
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_plain(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_PLAIN, NARROW_PER_THREAD>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_plain_mid(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_PLAIN, MID_PER_THREAD>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_plain_wide(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_PLAIN, STREAM_PER_THREAD>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_attn(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_ATTN, NARROW_PER_THREAD>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_attn_mid(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_ATTN, MID_PER_THREAD>(QUANT_TILE_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_tile_attn_wide(QUANT_TILE_ARGS) {
  quantize_tile_body<MODE_ATTN, STREAM_PER_THREAD>(QUANT_TILE_PASS);
}

template <int EPI, int GROUP, int CAP>
__device__ __forceinline__ void gemm_tile_body(GEMM_ARGS) {
  __shared__ __align__(16) signed char q8[GROUP][CAP * 64];
  __shared__ int xsum[GROUP][CAP];
  __shared__ float token_scale[TILE];
  const int tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  const int row = blockIdx.x * (THREADS / lanes) + tid / lanes;
  const int sub = tid & (lanes - 1);
  const bool active = row < rows;
  const uint4* wrow = (const uint4*)(packed + (size_t)(active ? row : 0) * row_bytes);
  const half_t* srow = scales + (size_t)(active ? row : 0) * groups;
  const float row_bias = active && bias ? bias[row] : 0.0f;
  if (tid < m) token_scale[tid] = scale_in[tid];
  for (int base = 0; base < m; base += GROUP) {
    float acc[GROUP];
#pragma unroll
    for (int g = 0; g < GROUP; ++g) acc[g] = 0.0f;
    for (int start = 0; start < chunks; start += CAP) {
      const int span = min(CAP, chunks - start);
      __syncthreads();
      for (int i = tid; i < GROUP * span * 4; i += THREADS) {
        const int g = i / (span * 4), w = i - g * span * 4;
        const int t = base + g;
        if (t < m) ((int4*)q8[g])[w] = ((const int4*)(q8_in + ((size_t)t * chunks + start) * 64))[w];
      }
      for (int i = tid; i < GROUP * span; i += THREADS) {
        const int g = i / span, c = i - g * span;
        const int t = base + g;
        xsum[g][c] = t < m ? xsum_in[t * chunks + start + c] : 0;
      }
      __syncthreads();
      if (active) {
        for (int u = sub; u < span; u += lanes) {
          int codes[16];
          unpack_chunk(__ldg(wrow + start + u), codes);
          const float scale = h2f(srow[(start + u) >> 1]);
          const int rotation = ((start + u) >> 1) & 3;
#pragma unroll
          for (int g = 0; g < GROUP; ++g) {
            acc[g] += chunk_dot_unpacked(codes, q8[g] + u * 64, rotation, xsum[g][u], scale);
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      for (int offset = 1; offset < lanes; offset <<= 1) acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], offset);
    }
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const int t = base + g;
      const float result = acc[g] * token_scale[t < m ? t : 0] + row_bias;
      if (EPI == EPI_SILU_PAIR) {
        const float partner = __shfl_down_sync(0xffffffffu, result, lanes);
        if (t < m && active && sub == 0 && (row & 1) == 0) {
          output[(size_t)t * out_stride + (row >> 1)] = silu_f(result) * partner;
        }
      } else if (t < m && active && sub == 0) {
        float* slot = output + (size_t)t * out_stride + row;
        *slot = EPI == EPI_RESIDUAL ? *slot + result : result;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(THREADS, GEMM_MIN_BLOCKS) gemm_tile_store(GEMM_ARGS) {
  gemm_tile_body<EPI_STORE, TILE_GROUP_NARROW, NARROW_CHUNKS>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS, GEMM_MIN_BLOCKS) gemm_tile_residual(GEMM_ARGS) {
  gemm_tile_body<EPI_RESIDUAL, TILE_GROUP_NARROW, NARROW_CHUNKS>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS, GEMM_MIN_BLOCKS) gemm_tile_silu_pair(GEMM_ARGS) {
  gemm_tile_body<EPI_SILU_PAIR, TILE_GROUP_NARROW, NARROW_CHUNKS>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS, GEMM_MIN_BLOCKS) gemm_tile_store_wide(GEMM_ARGS) {
  gemm_tile_body<EPI_STORE, TILE_GROUP_WIDE, WINDOW_CHUNKS>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS, GEMM_MIN_BLOCKS) gemm_tile_residual_wide(GEMM_ARGS) {
  gemm_tile_body<EPI_RESIDUAL, TILE_GROUP_WIDE, WINDOW_CHUNKS>(GEMM_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS, GEMM_MIN_BLOCKS) gemm_tile_silu_pair_wide(GEMM_ARGS) {
  gemm_tile_body<EPI_SILU_PAIR, TILE_GROUP_WIDE, WINDOW_CHUNKS>(GEMM_PASS);
}
#endif

extern "C" __global__ void __launch_bounds__(RECURRENT_MAX_THREADS) recurrent_tile(
    const float* __restrict__ proj, int proj_stride, const float* __restrict__ conv_weight,
    const float* __restrict__ conv_bias, float* __restrict__ conv_state, const float* __restrict__ decay,
    const float* __restrict__ theta, const float* __restrict__ skip, float* __restrict__ ssm_state,
    float* __restrict__ prev_force, float* __restrict__ output, int hidden, int state_dim, int head_dim,
    int conv_taps, float half_dt_min, float half_dt_range, int m, const long long* __restrict__ valid_ptr) {
  __shared__ float coefficients[RECURRENT_SPAN][TILE_STATE * 5];
  __shared__ float values[RECURRENT_SPAN][TILE_HEAD];
  __shared__ float partial[TILE_PHASE][RECURRENT_MAX_THREADS];
  const int head = blockIdx.x, tid = threadIdx.x;
  const int s = tid / head_dim, dim = tid - s * head_dim;
  const int c = head * head_dim + dim;
  const int filled = min((int)(*valid_ptr), m);
  const size_t slot = (size_t)(head * state_dim + s) * head_dim + dim;
  float force_prev = prev_force[slot];
  float sr = ssm_state[slot * 2], si = ssm_state[slot * 2 + 1];
  for (int from = 0; from < filled; from += RECURRENT_SPAN) {
    const int valid = min(filled - from, RECURRENT_SPAN);
    const float* lines = proj + (size_t)from * proj_stride;
    for (int index = tid; index < head_dim * valid; index += blockDim.x) {
      const int t = index / head_dim, d = index - t * head_dim;
      values[t][d] = lines[(size_t)t * proj_stride + head * head_dim + d];
    }
    for (int index = tid; index < state_dim * valid; index += blockDim.x) {
      const int t = index / state_dim, ss = index - t * state_dim;
      const float* bcdt = lines + (size_t)t * proj_stride + 2 * hidden + head * 3 * state_dim;
      const float half_dt = half_dt_min + sigmoid_f(bcdt[2 * state_dim + ss]) * half_dt_range;
      const int hs = head * state_dim + ss;
      const float magnitude = expf(2.0f * half_dt * decay[hs]);
      float sn, cs;
      sincosf(2.0f * half_dt * theta[hs], &sn, &cs);
      float* co = coefficients[t] + ss * 5;
      co[0] = tanhf(bcdt[ss]);
      co[1] = tanhf(bcdt[state_dim + ss]);
      co[2] = half_dt;
      co[3] = magnitude * cs;
      co[4] = magnitude * sn;
    }
    __syncthreads();
    if (s == 0) {
      const float* taps = conv_weight + c * conv_taps;
      float* window = conv_state + c * (conv_taps - 1);
      const float bias_c = conv_bias[c];
      float ring[TILE_TAPS];
#pragma unroll
      for (int k = 0; k < TILE_TAPS; ++k) ring[k] = k < conv_taps - 1 ? window[k] : 0.0f;
      for (int t = 0; t < valid; ++t) {
        const float incoming = values[t][dim];
        float conv = bias_c;
#pragma unroll
        for (int k = 0; k < TILE_TAPS; ++k) {
          if (k < conv_taps - 1) conv += taps[k] * ring[k];
        }
        conv += taps[conv_taps - 1] * incoming;
#pragma unroll
        for (int k = 0; k < TILE_TAPS - 1; ++k) {
          if (k < conv_taps - 2) ring[k] = ring[k + 1];
        }
#pragma unroll
        for (int k = 0; k < TILE_TAPS; ++k) {
          if (k == conv_taps - 2) ring[k] = incoming;
        }
        values[t][dim] = silu_f(conv);
      }
#pragma unroll
      for (int k = 0; k < TILE_TAPS; ++k) {
        if (k < conv_taps - 1) window[k] = ring[k];
      }
    }
    __syncthreads();
    float gates[TILE_PHASE];
    if (s == 0) {
#pragma unroll
      for (int k = 0; k < TILE_PHASE; ++k) gates[k] = k < valid ? lines[(size_t)k * proj_stride + hidden + c] : 0.0f;
    }
    for (int base = 0; base < valid; base += TILE_PHASE) {
#pragma unroll
      for (int k = 0; k < TILE_PHASE; ++k) {
        const int t = base + k;
        if (t < valid) {
          const float* co = coefficients[t] + s * 5;
          const float force = co[0] * values[t][dim];
          const float dr = (force + co[3] * force_prev) * co[2];
          const float di = (co[4] * force_prev) * co[2];
          const float nr = sr * co[3] - si * co[4] + dr;
          const float ni = sr * co[4] + si * co[3] + di;
          sr = nr;
          si = ni;
          force_prev = force;
          partial[k][tid] = co[1] * nr;
        }
      }
      float next_gates[TILE_PHASE];
      if (s == 0) {
#pragma unroll
        for (int k = 0; k < TILE_PHASE; ++k) {
          const int t = base + TILE_PHASE + k;
          next_gates[k] = t < valid ? lines[(size_t)t * proj_stride + hidden + c] : 0.0f;
        }
      }
      __syncthreads();
      if (s == 0) {
#pragma unroll
        for (int k = 0; k < TILE_PHASE; ++k) {
          const int t = base + k;
          if (t < valid) {
            float total = 0.0f;
            for (int j = 0; j < state_dim; ++j) total += partial[k][j * head_dim + dim];
            output[(size_t)(from + t) * hidden + c] = (total + skip[c] * values[t][dim]) * sigmoid_f(gates[k]);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < TILE_PHASE; ++k) gates[k] = next_gates[k];
    }
  }
  ssm_state[slot * 2] = sr;
  ssm_state[slot * 2 + 1] = si;
  prev_force[slot] = force_prev;
}

extern "C" __global__ void __launch_bounds__(ATTN_THREADS) kv_write_tile(
    const float* __restrict__ qlk, int qlk_stride, const float* __restrict__ kv, int kv_stride,
    const float* __restrict__ rope, const long long* __restrict__ position, const long long* __restrict__ cache,
    int k_rope_offset, int nope_dim, int rope_dim, int v_offset,
    int m, const long long* __restrict__ valid_ptr) {
  const int head = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  if (t >= min((int)(*valid_ptr), m)) return;
  CACHE_FROM_TABLE(cache);
  const int pos = (int)(*position) + t;
  const float* q_row = qlk + (size_t)t * qlk_stride;
  const float* kv_row = kv + (size_t)t * kv_stride;
  for (int pair = tid; pair < HALF_DIM; pair += ATTN_THREADS) {
    const int d = 2 * pair;
    const size_t rope_slot = ((size_t)pos * HALF_DIM + pair) * 2;
    const float cr = rope[rope_slot], ci = rope[rope_slot + 1];
    float k0, k1;
    if (d < nope_dim) {
      k0 = kv_row[head * nope_dim + d];
      k1 = kv_row[head * nope_dim + d + 1];
    } else {
      const int r = d - nope_dim;
      k0 = q_row[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r];
      k1 = q_row[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r + 1];
    }
    const size_t slot = ((size_t)head * max_len + pos) * HEAD_DIM + d;
    k_cache[slot] = f2h(k0 * cr - k1 * ci);
    k_cache[slot + 1] = f2h(k0 * ci + k1 * cr);
    v_cache[slot] = f2h(kv_row[v_offset + head * HEAD_DIM + d]);
    v_cache[slot + 1] = f2h(kv_row[v_offset + head * HEAD_DIM + d + 1]);
  }
}

extern "C" __global__ void __launch_bounds__(ATTN_THREADS) attention_tile(
    const float* __restrict__ qlk, int qlk_stride, const float* __restrict__ rope,
    const long long* __restrict__ position, const long long* __restrict__ cache,
    float* __restrict__ partial, int partial_stride, int splits, float scale, int m,
    const long long* __restrict__ valid_ptr) {
  __shared__ float sq[HEAD_DIM];
  __shared__ float lane_weight[ATTN_THREADS];
  __shared__ float lane_acc[ATTN_THREADS][HEAD_DIM + 1];
  __shared__ float slots[64];
  const int head = blockIdx.x, split = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
  if (t >= min((int)(*valid_ptr), m)) return;
  CACHE_FROM_TABLE(cache);
  const int pos = (int)(*position) + t;
  const float* q_row = qlk + (size_t)t * qlk_stride + head * HEAD_DIM;
  for (int pair = tid; pair < HALF_DIM; pair += ATTN_THREADS) {
    const int d = 2 * pair;
    const size_t rope_slot = ((size_t)pos * HALF_DIM + pair) * 2;
    const float cr = rope[rope_slot], ci = rope[rope_slot + 1];
    const float q0 = q_row[d], q1 = q_row[d + 1];
    sq[d] = (q0 * cr - q1 * ci) * scale;
    sq[d + 1] = (q0 * ci + q1 * cr) * scale;
  }
  __syncthreads();
  const int total = pos + 1;
  const int per_split = (total + splits - 1) / splits;
  const int start = split * per_split;
  const int end = min(start + per_split, total);
  float m_run = NEG_INF, l = 0.0f;
  float acc[HEAD_DIM];
#pragma unroll
  for (int d = 0; d < HEAD_DIM; ++d) acc[d] = 0.0f;
  float row[HEAD_DIM];
  for (int j = start + tid; j < end; j += ATTN_THREADS) {
    load_half_row(k_cache + ((size_t)head * max_len + j) * HEAD_DIM, row);
    float score = 0.0f;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) score += sq[d] * row[d];
    const float peak = fmaxf(m_run, score);
    const float correction = expf(m_run - peak);
    const float weight = expf(score - peak);
    l = l * correction + weight;
    load_half_row(v_cache + ((size_t)head * max_len + j) * HEAD_DIM, row);
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) acc[d] = acc[d] * correction + weight * row[d];
    m_run = peak;
  }
  float* out = partial + (size_t)t * partial_stride + ((size_t)head * splits + split) * PARTIAL_STRIDE;
  attention_merge(m_run, l, acc, lane_weight, lane_acc, slots, out);
}

__device__ __forceinline__ unsigned int sortable_key(float v) {
  const unsigned int u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float sampling_score(
    const float* __restrict__ logits, const u8* __restrict__ seen, int i, float inverse_temperature,
    float penalty, float inverse_penalty, int extra = -1) {
  float score = logits[i] * inverse_temperature;
  if (seen[i] || i == extra) score *= score > 0.0f ? inverse_penalty : penalty;
  return score;
}

__device__ __forceinline__ void sampling_scores(
    const float* __restrict__ logits, const u8* __restrict__ seen, int base, int vocab, float inverse_temperature,
    float penalty, float inverse_penalty, float* scores, int extra = -1) {
  if (base + 3 < vocab) {
    const float4 four = *(const float4*)(logits + base);
    const uchar4 flags = *(const uchar4*)(seen + base);
    scores[0] = four.x * inverse_temperature;
    scores[1] = four.y * inverse_temperature;
    scores[2] = four.z * inverse_temperature;
    scores[3] = four.w * inverse_temperature;
    if (flags.x || base == extra) scores[0] *= scores[0] > 0.0f ? inverse_penalty : penalty;
    if (flags.y || base + 1 == extra) scores[1] *= scores[1] > 0.0f ? inverse_penalty : penalty;
    if (flags.z || base + 2 == extra) scores[2] *= scores[2] > 0.0f ? inverse_penalty : penalty;
    if (flags.w || base + 3 == extra) scores[3] *= scores[3] > 0.0f ? inverse_penalty : penalty;
  } else {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      scores[e] = base + e < vocab
                      ? sampling_score(logits, seen, base + e, inverse_temperature, penalty, inverse_penalty, extra)
                      : NEG_INF;
    }
  }
}

struct SampleSelection {
  unsigned int prefix;
  int remaining;
  int bin_count;
};

__device__ __forceinline__ void count_key(unsigned int* histogram, int warp, unsigned int digit) {
  atomicAdd(&histogram[warp * 128 + (digit >> 1)], 1u << (16 * (digit & 1)));
}

__device__ __forceinline__ unsigned int read_count(const unsigned int* histogram, int warp, int digit) {
  return (histogram[warp * 128 + (digit >> 1)] >> (16 * (digit & 1))) & 0xffffu;
}

__device__ __forceinline__ void select_digit(
    unsigned int* histogram, unsigned int* suffix, unsigned int* totals, SampleSelection* selection,
    unsigned int prefix, int remaining, int shift) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < 256) {
    unsigned int total = 0u;
    for (int w = 0; w < SAMPLE_WARPS; ++w) total += read_count(histogram, w, tid);
    unsigned int running = total;
    for (int offset = 1; offset < 32; offset <<= 1) {
      const unsigned int other = __shfl_down_sync(0xffffffffu, running, offset);
      if (lane + offset < 32) running += other;
    }
    totals[tid] = total;
    suffix[tid] = running;
  }
  __syncthreads();
  if (tid < 256) {
    unsigned int above = suffix[tid] - totals[tid];
    for (int w = warp + 1; w < 8; ++w) above += suffix[w * 32];
    const unsigned int count = totals[tid];
    if ((int)above < remaining && remaining <= (int)(above + count)) {
      selection->prefix = prefix | ((unsigned int)tid << shift);
      selection->remaining = remaining - (int)above;
      selection->bin_count = (int)count;
    }
  }
  __syncthreads();
}

extern "C" __global__ void __launch_bounds__(BOUND_GROUP) logit_bounds(
    const float* __restrict__ logits, const float* __restrict__ temperature, const float* __restrict__ penalty,
    const float* __restrict__ inverse_penalty, const u8* __restrict__ seen, float* __restrict__ bounds, int vocab,
    const long long* __restrict__ extra_token) {
  __shared__ float slots[32];
  const int extra = extra_token ? (int)(*extra_token) : -1;
  const int i = blockIdx.x * BOUND_GROUP + threadIdx.x;
  const float score =
      i < vocab ? sampling_score(logits, seen, i, 1.0f / *temperature, *penalty, *inverse_penalty, extra) : NEG_INF;
  const float best = block_max(score, slots);
  if (threadIdx.x == 0) bounds[blockIdx.x] = best;
}

__device__ __forceinline__ int scan_base(const int* __restrict__ groups, bool restricted, int j) {
  return restricted ? groups[j >> 4] * BOUND_GROUP + ((j & 15) << 2) : j << 2;
}

__device__ __forceinline__ void scan_batch(
    const float* __restrict__ logits, const u8* __restrict__ seen, const int* __restrict__ groups, bool restricted,
    int j, int total_vecs, int vocab, float inverse_temperature, float penalty, float inverse_penalty,
    int* bases, float (*batch)[4], int extra) {
#pragma unroll
  for (int u = 0; u < SAMPLE_BATCH; ++u) {
    const int slot = j + u * SAMPLE_THREADS;
    bases[u] = slot < total_vecs ? scan_base(groups, restricted, slot) : -1;
  }
#pragma unroll
  for (int u = 0; u < SAMPLE_BATCH; ++u) {
    if (bases[u] >= 0) {
      sampling_scores(logits, seen, bases[u], vocab, inverse_temperature, penalty, inverse_penalty, batch[u], extra);
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) batch[u][e] = NEG_INF;
    }
  }
}

extern "C" __global__ void __launch_bounds__(SAMPLE_THREADS) sample_token(
    const float* __restrict__ logits, const float* __restrict__ bounds, const float* __restrict__ temperature,
    const float* __restrict__ penalty, const float* __restrict__ inverse_penalty, u8* __restrict__ seen,
    const long long* __restrict__ top_k, const float* __restrict__ uniform, long long* __restrict__ token,
    long long* __restrict__ history, int vocab, const long long* __restrict__ extra_token, int mark,
    int* __restrict__ top_list) {
  const int extra = extra_token ? (int)(*extra_token) : -1;
  __shared__ unsigned int histogram[SAMPLE_WARPS * 128];
  __shared__ unsigned int suffix[256];
  __shared__ unsigned int totals[256];
  __shared__ SampleSelection selection;
  __shared__ int definite_shared;
  __shared__ int candidate_shared[2];
  __shared__ int chosen_shared;
  __shared__ unsigned int candidate_key[2][SAMPLE_THREADS];
  __shared__ int candidate_index[2][SAMPLE_THREADS];
  __shared__ int pick_index[MAX_TOPK];
  __shared__ int groups_shared[SAMPLE_GROUPS];
  __shared__ int group_count;
  __shared__ int bucket_counts[BOUND_BUCKETS];
  __shared__ float span_shared;
  __shared__ float slots[64];
  __shared__ float warp_totals[SAMPLE_WARPS];
  __shared__ float cdf[SAMPLE_THREADS];
  __shared__ int delta_counts[SAMPLE_DELTAS][SAMPLE_WARPS];
  __shared__ float threshold_shared;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float inverse_temperature = 1.0f / *temperature;
  const float pen = *penalty, inv_pen = *inverse_penalty;
  const int k = max(1, min((int)(*top_k), min(MAX_TOPK, vocab)));
  const int total_groups = (vocab + BOUND_GROUP - 1) / BOUND_GROUP;
  const float deltas[SAMPLE_DELTAS] = {4.0f, 8.0f, 12.0f, 16.0f, 24.0f, 32.0f};
  unsigned int prefix = 0u;
  unsigned int resolved = 0u;
  int remaining = k;
  int shift = 32;
  float batch[SAMPLE_BATCH][4];
  int bases[SAMPLE_BATCH];
  float bound = NEG_INF;
  for (int g = tid; g < total_groups; g += SAMPLE_THREADS) bound = fmaxf(bound, bounds[g]);
  const float peak_score = block_max(bound, slots);
  if (tid == 0) {
    group_count = 0;
    definite_shared = 0;
    candidate_shared[0] = 0;
    candidate_shared[1] = 0;
    chosen_shared = -1;
    threshold_shared = NEG_INF;
  }
  if (tid < BOUND_BUCKETS) bucket_counts[tid] = 0;
  __syncthreads();
  for (int g = tid; g < total_groups; g += SAMPLE_THREADS) {
    const float gap = peak_score - bounds[g];
    const int bucket = gap <= 1.0f ? 0 : min(BOUND_BUCKETS - 1, (int)ceilf(log2f(gap)));
    atomicAdd(&bucket_counts[bucket], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int cumulative = 0;
    int chosen = BOUND_BUCKETS - 1;
    for (int b = 0; b < BOUND_BUCKETS; ++b) {
      cumulative += bucket_counts[b];
      if (cumulative >= k) {
        chosen = b;
        break;
      }
    }
    span_shared = chosen == 0 ? 1.0f : exp2f((float)chosen);
  }
  __syncthreads();
  const float span = span_shared;
  const float floor_score = peak_score - span;
  for (int g = tid; g < total_groups; g += SAMPLE_THREADS) {
    if (bounds[g] >= floor_score) {
      const int slot = atomicAdd(&group_count, 1);
      if (slot < SAMPLE_GROUPS) groups_shared[slot] = g;
    }
  }
  __syncthreads();
  const bool restricted = group_count <= SAMPLE_GROUPS && group_count * BOUND_GROUP * 2 <= vocab;
  const int total_vecs = restricted ? group_count * (BOUND_GROUP / 4) : (vocab + 3) >> 2;
  int counts[SAMPLE_DELTAS];
#pragma unroll
  for (int d = 0; d < SAMPLE_DELTAS; ++d) counts[d] = 0;
  for (int j = tid; j < total_vecs; j += SAMPLE_THREADS * SAMPLE_BATCH) {
    scan_batch(logits, seen, groups_shared, restricted, j, total_vecs, vocab, inverse_temperature, pen, inv_pen,
               bases, batch, extra);
#pragma unroll
    for (int u = 0; u < SAMPLE_BATCH; ++u) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
#pragma unroll
        for (int d = 0; d < SAMPLE_DELTAS; ++d) counts[d] += batch[u][e] >= peak_score - deltas[d] ? 1 : 0;
      }
    }
  }
#pragma unroll
  for (int d = 0; d < SAMPLE_DELTAS; ++d) {
    const int total = warp_sum_int(counts[d]);
    if (lane == 0) delta_counts[d][warp] = total;
  }
  __syncthreads();
  if (tid == 0) {
    for (int d = SAMPLE_DELTAS - 1; d >= 0; --d) {
      if (restricted && deltas[d] > span) continue;
      int total = 0;
      for (int w = 0; w < SAMPLE_WARPS; ++w) total += delta_counts[d][w];
      if (total >= k && total <= SAMPLE_THREADS) {
        threshold_shared = peak_score - deltas[d];
        break;
      }
    }
  }
  __syncthreads();
  const float threshold = threshold_shared;
  const bool filtered = threshold != NEG_INF;
  if (!filtered) {
    while (shift > 0) {
      shift -= 8;
      for (int bin = tid; bin < SAMPLE_WARPS * 128; bin += SAMPLE_THREADS) histogram[bin] = 0u;
      __syncthreads();
      for (int j = tid; j < total_vecs; j += SAMPLE_THREADS * SAMPLE_BATCH) {
        scan_batch(logits, seen, groups_shared, restricted, j, total_vecs, vocab, inverse_temperature, pen, inv_pen,
                   bases, batch, extra);
#pragma unroll
        for (int u = 0; u < SAMPLE_BATCH; ++u) {
          if (bases[u] < 0) continue;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const unsigned int key = sortable_key(batch[u][e]);
            if (bases[u] + e < vocab && (key & resolved) == prefix) count_key(histogram, warp, (key >> shift) & 0xffu);
          }
        }
      }
      __syncthreads();
      select_digit(histogram, suffix, totals, &selection, prefix, remaining, shift);
      prefix = selection.prefix;
      remaining = selection.remaining;
      resolved = 0xffffffffu << shift;
      if (selection.bin_count <= SAMPLE_THREADS) break;
    }
  }
  int phase = 0;
  for (int j = tid; j < total_vecs; j += SAMPLE_THREADS * SAMPLE_BATCH) {
    scan_batch(logits, seen, groups_shared, restricted, j, total_vecs, vocab, inverse_temperature, pen, inv_pen,
               bases, batch, extra);
#pragma unroll
    for (int u = 0; u < SAMPLE_BATCH; ++u) {
      if (bases[u] < 0) continue;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
      const int i = bases[u] + e;
      if (i >= vocab) continue;
      const unsigned int key = sortable_key(batch[u][e]);
      if (filtered) {
        if (batch[u][e] >= threshold) {
          const int slot = atomicAdd(&candidate_shared[0], 1);
          if (slot < SAMPLE_THREADS) {
            candidate_key[0][slot] = key;
            candidate_index[0][slot] = i;
          }
        }
        continue;
      }
      const unsigned int masked = key & resolved;
      if (masked > prefix) {
        const int slot = atomicAdd(&definite_shared, 1);
        if (slot < MAX_TOPK) pick_index[slot] = i;
      } else if (masked == prefix) {
        const int slot = atomicAdd(&candidate_shared[0], 1);
        if (slot < SAMPLE_THREADS) {
          candidate_key[0][slot] = key;
          candidate_index[0][slot] = i;
        }
      }
      }
    }
  }
  __syncthreads();
  int candidates = min(candidate_shared[0], SAMPLE_THREADS);
  while (candidates > remaining && shift > 0) {
    shift -= 8;
    for (int bin = tid; bin < SAMPLE_WARPS * 128; bin += SAMPLE_THREADS) histogram[bin] = 0u;
    if (tid == 0) candidate_shared[phase ^ 1] = 0;
    __syncthreads();
    if (tid < candidates) count_key(histogram, warp, (candidate_key[phase][tid] >> shift) & 0xffu);
    __syncthreads();
    select_digit(histogram, suffix, totals, &selection, 0u, remaining, shift);
    const unsigned int chosen_digit = selection.prefix >> shift;
    if (tid < candidates) {
      const unsigned int key = candidate_key[phase][tid];
      const unsigned int digit = (key >> shift) & 0xffu;
      if (digit > chosen_digit) {
        const int slot = atomicAdd(&definite_shared, 1);
        if (slot < MAX_TOPK) pick_index[slot] = candidate_index[phase][tid];
      } else if (digit == chosen_digit) {
        const int slot = atomicAdd(&candidate_shared[phase ^ 1], 1);
        candidate_key[phase ^ 1][slot] = key;
        candidate_index[phase ^ 1][slot] = candidate_index[phase][tid];
      }
    }
    __syncthreads();
    phase ^= 1;
    candidates = candidate_shared[phase];
    remaining = selection.remaining;
  }
  const int definite = min(definite_shared, MAX_TOPK);
  const int taken = min(remaining, candidates);
  if (tid < taken && definite + tid < MAX_TOPK) pick_index[definite + tid] = candidate_index[phase][tid];
  __syncthreads();
  const int count = min(definite + taken, MAX_TOPK);
  const float mine = tid < count
                         ? sampling_score(logits, seen, pick_index[tid], inverse_temperature, pen, inv_pen, extra)
                         : NEG_INF;
  const float peak = block_max(mine, slots);
  const float probability = tid < count ? expf(mine - peak) : 0.0f;
  float running = probability;
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float other = __shfl_up_sync(0xffffffffu, running, offset);
    if (lane >= offset) running += other;
  }
  if (lane == 31) warp_totals[warp] = running;
  __syncthreads();
  float carry = 0.0f;
  for (int w = 0; w < warp; ++w) carry += warp_totals[w];
  cdf[tid] = carry + running;
  __syncthreads();
  const float total = cdf[count - 1];
  const float target = fminf(*uniform, 0.99999994f) * total;
  const float lower = tid > 0 ? cdf[tid - 1] : 0.0f;
  if (tid < count && lower <= target && target < cdf[tid]) chosen_shared = tid;
  __syncthreads();
  if (top_list) {
    if (tid < count) {
      top_list[1 + tid] = pick_index[tid];
      top_list[1 + MAX_TOPK + tid] = __float_as_int(probability / total);
    }
    if (tid == 0) top_list[0] = count;
  }
  if (tid == 0) {
    int chosen = chosen_shared;
    if (chosen < 0) chosen = count - 1;
    const int index = pick_index[chosen];
    token[0] = (long long)index;
    if (history) history[0] = (long long)index;
    if (mark) seen[index] = 1;
  }
}


__device__ __forceinline__ void block_sum_pair(float& a, float& b, float* slots) {
  a = warp_sum(a);
  b = warp_sum(b);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (lane == 0) {
    slots[warp] = a;
    slots[16 + warp] = b;
  }
  __syncthreads();
  float total_a = 0.0f, total_b = 0.0f;
  for (int w = 0; w < warps; ++w) total_a += slots[w];
  for (int w = 0; w < warps; ++w) total_b += slots[16 + w];
  a = total_a;
  b = total_b;
}

__device__ __forceinline__ void block_max_pair(float& a, float& b, float* slots) {
  a = warp_max(a);
  b = warp_max(b);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (lane == 0) {
    slots[warp] = a;
    slots[16 + warp] = b;
  }
  __syncthreads();
  float peak_a = slots[0], peak_b = slots[16];
  for (int w = 1; w < warps; ++w) peak_a = fmaxf(peak_a, slots[w]);
  for (int w = 1; w < warps; ++w) peak_b = fmaxf(peak_b, slots[16 + w]);
  a = peak_a;
  b = peak_b;
}

__device__ __forceinline__ void pair_chunk_sums(const signed char* q8, int* xsum, int chunks) {
  for (int c = threadIdx.x; c < 2 * chunks; c += THREADS) {
    const int r = c >= chunks ? 1 : 0, u = c - r * chunks;
    const int* words = (const int*)(q8 + r * MAX_CHUNKS * 64) + u * 16;
    int total = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) total = dp4a(words[w], 0x01010101, total);
    xsum[r * MAX_CHUNKS + u] = total;
  }
}

template <int MODE, int PER_THREAD>
__device__ __forceinline__ void quantize_source_pair(
    const float* __restrict__ input, int in_stride, const float* __restrict__ aux, int n, float eps, int splits,
    signed char* q8, int* xsum, float* slots, float* scale) {
  const int tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  float values[2][PER_THREAD];
  float weights[PER_THREAD];
  float squares[2] = {0.0f, 0.0f};
#pragma unroll
  for (int k = 0; k < PER_THREAD; ++k) {
    const int i = tid + k * THREADS;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float v = 0.0f;
      if (i < n) v = source_value<MODE>(input + (size_t)r * in_stride, aux, i, n, splits);
      values[r][k] = v;
      squares[r] += v * v;
    }
    if (MODE == MODE_NORM && i < n) weights[k] = aux[i];
  }
  for (int i = n + tid; i < chunks * 64; i += THREADS) {
    q8[q8_offset(i)] = 0;
    q8[MAX_CHUNKS * 64 + q8_offset(i)] = 0;
  }
  if (MODE == MODE_NORM) {
    block_sum_pair(squares[0], squares[1], slots);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float inv_rms = 1.0f / sqrtf(squares[r] / (float)n + eps);
#pragma unroll
      for (int k = 0; k < PER_THREAD; ++k) {
        values[r][k] = fminf(fmaxf(values[r][k] * inv_rms, -8.0f), 8.0f) * weights[k];
      }
    }
  }
  float amax[2] = {0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) amax[r] = fmaxf(amax[r], fabsf(values[r][k]));
  }
  block_max_pair(amax[0], amax[1], slots + 32);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    scale[r] = fmaxf(amax[r] / 127.0f, 1e-5f);
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
      const int i = tid + k * THREADS;
      if (i < n) q8[r * MAX_CHUNKS * 64 + q8_offset(i)] = (signed char)(int)rintf(values[r][k] / scale[r]);
    }
  }
  __syncthreads();
  pair_chunk_sums(q8, xsum, chunks);
  __syncthreads();
}

template <int MODE>
__device__ __forceinline__ void quantize_stream_pair(
    const float* __restrict__ input, int in_stride, const float* __restrict__ aux, int n, float eps, int splits,
    signed char* q8, int* xsum, float* slots, float* scale) {
  const int tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  float inv_rms[2] = {1.0f, 1.0f};
  if (MODE == MODE_NORM) {
    float squares[2] = {0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float* row = input + (size_t)r * in_stride;
      for (int i = tid; i < n; i += THREADS) {
        const float v = row[i];
        squares[r] += v * v;
      }
    }
    block_sum_pair(squares[0], squares[1], slots);
#pragma unroll
    for (int r = 0; r < 2; ++r) inv_rms[r] = rsqrtf(squares[r] / (float)n + eps);
  }
  float amax[2] = {0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float* row = input + (size_t)r * in_stride;
    for (int i = tid; i < n; i += THREADS) {
      float v = source_value<MODE>(row, aux, i, n, splits);
      if (MODE == MODE_NORM) v = fminf(fmaxf(v * inv_rms[r], -8.0f), 8.0f) * aux[i];
      amax[r] = fmaxf(amax[r], fabsf(v));
    }
  }
  block_max_pair(amax[0], amax[1], slots + 32);
  for (int i = n + tid; i < chunks * 64; i += THREADS) {
    q8[q8_offset(i)] = 0;
    q8[MAX_CHUNKS * 64 + q8_offset(i)] = 0;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    scale[r] = fmaxf(amax[r] / 127.0f, 1e-5f);
    const float* row = input + (size_t)r * in_stride;
    for (int i = tid; i < n; i += THREADS) {
      float v = source_value<MODE>(row, aux, i, n, splits);
      if (MODE == MODE_NORM) v = fminf(fmaxf(v * inv_rms[r], -8.0f), 8.0f) * aux[i];
      q8[r * MAX_CHUNKS * 64 + q8_offset(i)] = (signed char)(int)rintf(v / scale[r]);
    }
  }
  __syncthreads();
  pair_chunk_sums(q8, xsum, chunks);
  __syncthreads();
}

#define GEMV_PAIR_ARGS                                                                                   \
  const float* __restrict__ input, const float* __restrict__ aux, const signed char* __restrict__ q8_in, \
      const int* __restrict__ xsum_in, const float* __restrict__ scale_in, const u8* __restrict__ packed, \
      const half_t* __restrict__ scales, const float* __restrict__ bias, float* __restrict__ output,    \
      int rows, int n, int row_bytes, int groups, int lanes, int splits, float eps, int in_stride,      \
      int out_stride, const u8* __restrict__ next, int next_bytes
#define GEMV_PAIR_PASS                                                                                   \
  input, aux, q8_in, xsum_in, scale_in, packed, scales, bias, output, rows, n, row_bytes, groups, lanes, \
      splits, eps, in_stride, out_stride, next, next_bytes

template <int EPI>
__device__ __forceinline__ void gemv_store(float* __restrict__ output, int row, int lanes, int sub, bool active, float result) {
  if (EPI == EPI_SILU_PAIR) {
    const float partner = __shfl_down_sync(0xffffffffu, result, lanes);
    if (active && sub == 0 && (row & 1) == 0) output[row >> 1] = silu_f(result) * partner;
  } else if (active && sub == 0) {
    if (EPI == EPI_RESIDUAL) output[row] += result;
    else output[row] = result;
  }
}

template <int MODE, int EPI, int PER_THREAD>
__device__ __forceinline__ void gemv_pair_body(GEMV_PAIR_ARGS) {
  __shared__ __align__(16) signed char q8[2 * MAX_CHUNKS * 64];
  __shared__ int xsum[2 * MAX_CHUNKS];
  __shared__ float slots[64];
  const int tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  const int per_tile = THREADS / lanes;
  const int tiles = (rows + per_tile - 1) / per_tile;
  const int sub = tid & (lanes - 1);
  int tile = blockIdx.x;
  int row = tile * per_tile + tid / lanes;
  bool active = row < rows;
  uint4 ahead[PREFETCH];
#pragma unroll
  for (int k = 0; k < PREFETCH; ++k) {
    const int u = sub + k * lanes;
    ahead[k] = (active && u < chunks) ? __ldg((const uint4*)(packed + (size_t)row * row_bytes) + u)
                                      : make_uint4(0u, 0u, 0u, 0u);
  }
  float scale[2];
  if (PER_THREAD == 0) {
    for (int i = tid; i < chunks * 16; i += THREADS) {
      ((int*)q8)[i] = ((const int*)q8_in)[i];
      ((int*)(q8 + MAX_CHUNKS * 64))[i] = ((const int*)(q8_in + (size_t)chunks * 64))[i];
    }
    if (tid < chunks) {
      xsum[tid] = xsum_in[tid];
      xsum[MAX_CHUNKS + tid] = xsum_in[chunks + tid];
    }
    scale[0] = scale_in[0];
    scale[1] = scale_in[1];
    __syncthreads();
  } else if (PER_THREAD < 0) {
    quantize_stream_pair<MODE>(input, in_stride, aux, n, eps, splits, q8, xsum, slots, scale);
  } else {
    quantize_source_pair<MODE, (PER_THREAD > 0 ? PER_THREAD : 1)>(
        input, in_stride, aux, n, eps, splits, q8, xsum, slots, scale);
  }
  const signed char* q8_second = q8 + MAX_CHUNKS * 64;
  const int* xsum_second = xsum + MAX_CHUNKS;
  for (; tile < tiles; tile += gridDim.x) {
    row = tile * per_tile + tid / lanes;
    active = row < rows;
    const uint4* wrow = (const uint4*)(packed + (size_t)(active ? row : 0) * row_bytes);
    const int next_row = (tile + gridDim.x) * per_tile + tid / lanes;
    const bool next_active = tile + gridDim.x < tiles && next_row < rows;
    const uint4* wnext = (const uint4*)(packed + (size_t)(next_active ? next_row : 0) * row_bytes);
    float acc = 0.0f, acc_second = 0.0f;
    if (active) {
      const half_t* srow = scales + (size_t)row * groups;
#pragma unroll
      for (int k = 0; k < PREFETCH; ++k) {
        const int u = sub + k * lanes;
        if (u < chunks) {
          acc += chunk_dot(ahead[k], q8 + u * 64, (u >> 1) & 3, xsum[u], srow[u >> 1]);
          acc_second += chunk_dot(ahead[k], q8_second + u * 64, (u >> 1) & 3, xsum_second[u], srow[u >> 1]);
        }
      }
#pragma unroll
      for (int k = 0; k < PREFETCH; ++k) {
        const int u = sub + k * lanes;
        ahead[k] = (next_active && u < chunks) ? __ldg(wnext + u) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll 2
      for (int u = sub + PREFETCH * lanes; u < chunks; u += lanes) {
        const uint4 w = __ldg(wrow + u);
        acc += chunk_dot(w, q8 + u * 64, (u >> 1) & 3, xsum[u], srow[u >> 1]);
        acc_second += chunk_dot(w, q8_second + u * 64, (u >> 1) & 3, xsum_second[u], srow[u >> 1]);
      }
    }
    for (int offset = 1; offset < lanes; offset <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    for (int offset = 1; offset < lanes; offset <<= 1) acc_second += __shfl_xor_sync(0xffffffffu, acc_second, offset);
    float result = acc * scale[0];
    float result_second = acc_second * scale[1];
    if (active && bias) {
      result += bias[row];
      result_second += bias[row];
    }
    gemv_store<EPI>(output, row, lanes, sub, active, result);
    gemv_store<EPI>(output + out_stride, row, lanes, sub, active, result_second);
  }
  prefetch_l2(next, next_bytes);
}

#ifndef PAIR_MIN_BLOCKS
#define PAIR_MIN_BLOCKS 4
#endif

#define DEFINE_GEMV_PAIR(name, MODE, EPI)                                                               \
  extern "C" __global__ void __launch_bounds__(THREADS, PAIR_MIN_BLOCKS) name(GEMV_PAIR_ARGS) {        \
    gemv_pair_body<MODE, EPI, NARROW_PER_THREAD>(GEMV_PAIR_PASS);                                      \
  }                                                                                                     \
  extern "C" __global__ void __launch_bounds__(THREADS, PAIR_MIN_BLOCKS) name##_mid(GEMV_PAIR_ARGS) {  \
    gemv_pair_body<MODE, EPI, MID_PER_THREAD>(GEMV_PAIR_PASS);                                         \
  }                                                                                                     \
  extern "C" __global__ void __launch_bounds__(THREADS, PAIR_MIN_BLOCKS) name##_wide(GEMV_PAIR_ARGS) { \
    gemv_pair_body<MODE, EPI, STREAM_PER_THREAD>(GEMV_PAIR_PASS);                                      \
  }

DEFINE_GEMV_PAIR(gemv_pair_plain_store, MODE_PLAIN, EPI_STORE)
DEFINE_GEMV_PAIR(gemv_pair_plain_residual, MODE_PLAIN, EPI_RESIDUAL)
DEFINE_GEMV_PAIR(gemv_pair_norm_store, MODE_NORM, EPI_STORE)
DEFINE_GEMV_PAIR(gemv_pair_norm_silu_pair, MODE_NORM, EPI_SILU_PAIR)
DEFINE_GEMV_PAIR(gemv_pair_attn_residual, MODE_ATTN, EPI_RESIDUAL)

extern "C" __global__ void __launch_bounds__(THREADS, PAIR_MIN_BLOCKS) gemv_pair_prequant_store(GEMV_PAIR_ARGS) {
  gemv_pair_body<MODE_PLAIN, EPI_STORE, 0>(GEMV_PAIR_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS, PAIR_MIN_BLOCKS) gemv_pair_prequant_residual(GEMV_PAIR_ARGS) {
  gemv_pair_body<MODE_PLAIN, EPI_RESIDUAL, 0>(GEMV_PAIR_PASS);
}
extern "C" __global__ void __launch_bounds__(THREADS, PAIR_MIN_BLOCKS) gemv_pair_prequant_silu_pair(GEMV_PAIR_ARGS) {
  gemv_pair_body<MODE_PLAIN, EPI_SILU_PAIR, 0>(GEMV_PAIR_PASS);
}

#define QUANT_PAIR_THREADS 1024

template <int MODE>
__device__ __forceinline__ void quantize_pair_body(
    const float* __restrict__ input, int in_stride, int n, int splits, signed char* __restrict__ q8_out,
    int* __restrict__ xsum_out, float* __restrict__ scale_out) {
  __shared__ float slots[64];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int chunks = (n + 63) >> 6;
  const float* row = input + (size_t)r * in_stride;
  signed char* q8 = q8_out + (size_t)r * chunks * 64;
  float amax = 0.0f;
  for (int i = tid; i < n; i += QUANT_PAIR_THREADS) {
    amax = fmaxf(amax, fabsf(source_value<MODE>(row, nullptr, i, n, splits)));
  }
  amax = block_max(amax, slots);
  const float scale = fmaxf(amax / 127.0f, 1e-5f);
  for (int i = n + tid; i < chunks * 64; i += QUANT_PAIR_THREADS) q8[q8_offset(i)] = 0;
  for (int i = tid; i < n; i += QUANT_PAIR_THREADS) {
    q8[q8_offset(i)] = (signed char)(int)rintf(source_value<MODE>(row, nullptr, i, n, splits) / scale);
  }
  __syncthreads();
  for (int c = tid; c < chunks; c += QUANT_PAIR_THREADS) {
    const int* words = (const int*)q8 + c * 16;
    int total = 0;
#pragma unroll
    for (int w = 0; w < 16; ++w) total = dp4a(words[w], 0x01010101, total);
    xsum_out[(size_t)r * chunks + c] = total;
  }
  if (tid == 0) scale_out[r] = scale;
}

#define QUANT_PAIR_ARGS                                                                                  \
  const float* __restrict__ input, int in_stride, int n, int splits, signed char* __restrict__ q8_out, \
      int* __restrict__ xsum_out, float* __restrict__ scale_out
extern "C" __global__ void __launch_bounds__(QUANT_PAIR_THREADS) quantize_pair_plain(QUANT_PAIR_ARGS) {
  quantize_pair_body<MODE_PLAIN>(input, in_stride, n, splits, q8_out, xsum_out, scale_out);
}
extern "C" __global__ void __launch_bounds__(QUANT_PAIR_THREADS) quantize_pair_attn(QUANT_PAIR_ARGS) {
  quantize_pair_body<MODE_ATTN>(input, in_stride, n, splits, q8_out, xsum_out, scale_out);
}

extern "C" __global__ void __launch_bounds__(RECURRENT_MAX_THREADS) recurrent_pair(
    const float* __restrict__ proj, int proj_stride, const float* __restrict__ conv_weight,
    const float* __restrict__ conv_bias, float* __restrict__ conv_state, float* __restrict__ conv_mid,
    const float* __restrict__ decay, const float* __restrict__ theta, const float* __restrict__ skip,
    float* __restrict__ ssm_state, float* __restrict__ ssm_mid, float* __restrict__ prev_force,
    float* __restrict__ force_mid, float* __restrict__ output, int hidden, int state_dim, int head_dim,
    int conv_taps, float half_dt_min, float half_dt_range, int dims, const long long* __restrict__ accepted,
    const u8* __restrict__ next, int next_bytes) {
  __shared__ float partial[2][RECURRENT_MAX_THREADS];
  __shared__ float values[2][TILE_HEAD];
  __shared__ float coefficients[2][RECURRENT_MAX_STATE][5];
  prefetch_l2(next, next_bytes);
  const int head = blockIdx.x, tid = threadIdx.x;
  const int s = tid / dims, local = tid - s * dims;
  const int dim = blockIdx.y * dims + local;
  const int c = head * head_dim + dim;
  const bool whole = *accepted != 0;
  const size_t slot = (size_t)(head * state_dim + s) * head_dim + dim;
  float previous = (whole ? prev_force : force_mid)[slot];
  const float* start = (whole ? ssm_state : ssm_mid) + slot * 2;
  float sr = start[0], si = start[1];
  if (s == 0) {
    const float* taps = conv_weight + c * conv_taps;
    const float* origin = (whole ? conv_state : conv_mid) + c * (conv_taps - 1);
    float window[TILE_TAPS];
#pragma unroll
    for (int k = 0; k < TILE_TAPS; ++k) window[k] = k < conv_taps - 1 ? origin[k] : 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float incoming = proj[(size_t)t * proj_stride + c];
      float conv = conv_bias[c];
#pragma unroll
      for (int k = 0; k < TILE_TAPS; ++k) {
        if (k < conv_taps - 1) conv += taps[k] * window[k];
      }
      conv += taps[conv_taps - 1] * incoming;
#pragma unroll
      for (int k = 0; k < TILE_TAPS - 1; ++k) {
        if (k < conv_taps - 2) window[k] = window[k + 1];
      }
#pragma unroll
      for (int k = 0; k < TILE_TAPS; ++k) {
        if (k == conv_taps - 2) window[k] = incoming;
      }
      values[t][local] = silu_f(conv);
      float* target = (t == 0 ? conv_mid : conv_state) + c * (conv_taps - 1);
#pragma unroll
      for (int k = 0; k < TILE_TAPS; ++k) {
        if (k < conv_taps - 1) target[k] = window[k];
      }
    }
  }
  if (tid < state_dim) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const float* bcdt = proj + (size_t)t * proj_stride + 2 * hidden + head * 3 * state_dim;
      const float half_dt = half_dt_min + sigmoid_f(bcdt[2 * state_dim + tid]) * half_dt_range;
      const int hs = head * state_dim + tid;
      const float magnitude = expf(2.0f * half_dt * decay[hs]);
      float sn, cs;
      sincosf(2.0f * half_dt * theta[hs], &sn, &cs);
      coefficients[t][tid][0] = tanhf(bcdt[tid]);
      coefficients[t][tid][1] = tanhf(bcdt[state_dim + tid]);
      coefficients[t][tid][2] = half_dt;
      coefficients[t][tid][3] = magnitude * cs;
      coefficients[t][tid][4] = magnitude * sn;
    }
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const float value = values[t][local];
    const float b = coefficients[t][s][0], cc = coefficients[t][s][1], half_dt = coefficients[t][s][2];
    const float ar = coefficients[t][s][3], ai = coefficients[t][s][4];
    const float force = b * value;
    const float dr = (force + ar * previous) * half_dt;
    const float di = (ai * previous) * half_dt;
    const float nr = sr * ar - si * ai + dr;
    const float ni = sr * ai + si * ar + di;
    float* state = (t == 0 ? ssm_mid : ssm_state) + slot * 2;
    state[0] = nr;
    state[1] = ni;
    (t == 0 ? force_mid : prev_force)[slot] = force;
    partial[t][tid] = cc * nr;
    sr = nr;
    si = ni;
    previous = force;
  }
  __syncthreads();
  if (s == 0) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      float total = 0.0f;
      for (int k = 0; k < state_dim; ++k) total += partial[t][k * dims + local];
      output[(size_t)t * hidden + c] =
          (total + skip[c] * values[t][local]) * sigmoid_f(proj[(size_t)t * proj_stride + hidden + c]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(ATTN_THREADS) attention_pair(
    const float* __restrict__ qlk, int qlk_stride, const float* __restrict__ kv, int kv_stride,
    const float* __restrict__ rope, const long long* __restrict__ position, const long long* __restrict__ cache,
    float* __restrict__ partial, int partial_stride, int k_rope_offset, int nope_dim, int rope_dim, int v_offset,
    int splits, float scale, const u8* __restrict__ next, int next_bytes) {
  CACHE_FROM_TABLE(cache);
  __shared__ float sq[HEAD_DIM];
  __shared__ float sk[HEAD_DIM];
  __shared__ float sv[HEAD_DIM];
  __shared__ float pk[HEAD_DIM];
  __shared__ float pv[HEAD_DIM];
  __shared__ float lane_weight[ATTN_THREADS];
  __shared__ float lane_acc[ATTN_THREADS][HEAD_DIM + 1];
  __shared__ float slots[64];
  prefetch_l2(next, next_bytes);
  const int head = blockIdx.x, split = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
  const int pos = (int)(*position) + t;
  const float* q_row = qlk + (size_t)t * qlk_stride;
  const float* kv_row = kv + (size_t)t * kv_stride;
  for (int pair = tid; pair < HALF_DIM; pair += ATTN_THREADS) {
    const int d = 2 * pair;
    const size_t rope_slot = ((size_t)pos * HALF_DIM + pair) * 2;
    const float cr = rope[rope_slot], ci = rope[rope_slot + 1];
    const float q0 = q_row[head * HEAD_DIM + d], q1 = q_row[head * HEAD_DIM + d + 1];
    float k0, k1;
    if (d < nope_dim) {
      k0 = kv_row[head * nope_dim + d];
      k1 = kv_row[head * nope_dim + d + 1];
    } else {
      const int r = d - nope_dim;
      k0 = q_row[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r];
      k1 = q_row[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r + 1];
    }
    const float qr0 = q0 * cr - q1 * ci, qr1 = q0 * ci + q1 * cr;
    const float kr0 = k0 * cr - k1 * ci, kr1 = k0 * ci + k1 * cr;
    const float v0 = kv_row[v_offset + head * HEAD_DIM + d], v1 = kv_row[v_offset + head * HEAD_DIM + d + 1];
    sq[d] = qr0 * scale;
    sq[d + 1] = qr1 * scale;
    sk[d] = kr0;
    sk[d + 1] = kr1;
    sv[d] = v0;
    sv[d + 1] = v1;
    if (split == 0) {
      const size_t slot = ((size_t)head * max_len + pos) * HEAD_DIM + d;
      k_cache[slot] = f2h(kr0);
      k_cache[slot + 1] = f2h(kr1);
      v_cache[slot] = f2h(v0);
      v_cache[slot + 1] = f2h(v1);
    }
    if (t == 1) {
      const size_t prior_slot = ((size_t)(pos - 1) * HALF_DIM + pair) * 2;
      const float pr = rope[prior_slot], pi = rope[prior_slot + 1];
      float j0, j1;
      if (d < nope_dim) {
        j0 = kv[head * nope_dim + d];
        j1 = kv[head * nope_dim + d + 1];
      } else {
        const int r = d - nope_dim;
        j0 = qlk[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r];
        j1 = qlk[k_rope_offset + (head / ROPE_GROUP) * rope_dim + r + 1];
      }
      const float jr0 = j0 * pr - j1 * pi, jr1 = j0 * pi + j1 * pr;
      pk[d] = h2f(f2h(jr0));
      pk[d + 1] = h2f(f2h(jr1));
      pv[d] = h2f(f2h(kv[v_offset + head * HEAD_DIM + d]));
      pv[d + 1] = h2f(f2h(kv[v_offset + head * HEAD_DIM + d + 1]));
    }
  }
  __syncthreads();
  const int total = pos + 1;
  const int per_split = (total + splits - 1) / splits;
  const int begin = split * per_split;
  const int end = min(begin + per_split, total);
  float m = NEG_INF, l = 0.0f;
  float acc[HEAD_DIM];
#pragma unroll
  for (int d = 0; d < HEAD_DIM; ++d) acc[d] = 0.0f;
  float row[HEAD_DIM];
  for (int j = begin + tid; j < end; j += ATTN_THREADS) {
    float score = 0.0f;
    if (j == pos) {
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) score += sq[d] * sk[d];
    } else if (t == 1 && j == pos - 1) {
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) score += sq[d] * pk[d];
    } else {
      load_half_row(k_cache + ((size_t)head * max_len + j) * HEAD_DIM, row);
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) score += sq[d] * row[d];
    }
    const float peak = fmaxf(m, score);
    const float correction = expf(m - peak);
    const float weight = expf(score - peak);
    l = l * correction + weight;
    if (j == pos) {
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) row[d] = sv[d];
    } else if (t == 1 && j == pos - 1) {
#pragma unroll
      for (int d = 0; d < HEAD_DIM; ++d) row[d] = pv[d];
    } else {
      load_half_row(v_cache + ((size_t)head * max_len + j) * HEAD_DIM, row);
    }
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) acc[d] = acc[d] * correction + weight * row[d];
    m = peak;
  }
  attention_merge(m, l, acc, lane_weight, lane_acc, slots,
                  partial + (size_t)t * partial_stride + ((size_t)head * splits + split) * PARTIAL_STRIDE);
}

__device__ __forceinline__ bool greedy_better(float score, int index, float best, int best_index) {
  return score > best || (score == best && index < best_index);
}

__device__ int greedy_token(
    const float* __restrict__ logits, const u8* __restrict__ seen, int extra, int vocab, float inverse_temperature,
    float penalty, float inverse_penalty, float* score_slots, int* index_slots) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float best = NEG_INF;
  int best_index = 0x7fffffff;
  for (int base = tid * 4; base < vocab; base += SAMPLE_THREADS * 4) {
    float scores[4];
    sampling_scores(logits, seen, base, vocab, inverse_temperature, penalty, inverse_penalty, scores);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = base + e;
      if (i == extra && !seen[i]) scores[e] *= scores[e] > 0.0f ? inverse_penalty : penalty;
      if (i < vocab && greedy_better(scores[e], i, best, best_index)) {
        best = scores[e];
        best_index = i;
      }
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, best, offset);
    const int other_index = __shfl_xor_sync(0xffffffffu, best_index, offset);
    if (greedy_better(other, other_index, best, best_index)) {
      best = other;
      best_index = other_index;
    }
  }
  if (lane == 0) {
    score_slots[warp] = best;
    index_slots[warp] = best_index;
  }
  __syncthreads();
  best = score_slots[0];
  best_index = index_slots[0];
  for (int w = 1; w < SAMPLE_WARPS; ++w) {
    if (greedy_better(score_slots[w], index_slots[w], best, best_index)) {
      best = score_slots[w];
      best_index = index_slots[w];
    }
  }
  __syncthreads();
  return best_index == 0x7fffffff ? 0 : best_index;
}

extern "C" __global__ void __launch_bounds__(SAMPLE_THREADS) verify_greedy(
    const float* __restrict__ logits, int stride, int vocab, const float* __restrict__ temperature,
    const float* __restrict__ penalty, const float* __restrict__ inverse_penalty, u8* __restrict__ seen,
    long long* __restrict__ tokens, long long* __restrict__ draft_tokens, long long* __restrict__ accepted,
    long long* __restrict__ emitted) {
  __shared__ float score_slots[SAMPLE_WARPS];
  __shared__ int index_slots[SAMPLE_WARPS];
  const float inverse_temperature = 1.0f / *temperature;
  const float pen = *penalty, inv_pen = *inverse_penalty;
  const int first =
      greedy_token(logits, seen, -1, vocab, inverse_temperature, pen, inv_pen, score_slots, index_slots);
  const bool match = (long long)first == tokens[1];
  int second = first;
  if (match) {
    second = greedy_token(logits + stride, seen, first, vocab, inverse_temperature, pen, inv_pen, score_slots,
                          index_slots);
  }
  if (threadIdx.x == 0) {
    const long long count = emitted[0];
    emitted[1 + count] = first;
    seen[first] = 1;
    if (match) {
      emitted[2 + count] = second;
      seen[second] = 1;
    }
    emitted[0] = count + (match ? 2 : 1);
    tokens[0] = match ? second : first;
    draft_tokens[0] = first;
    draft_tokens[1] = second;
    accepted[0] = match ? 1 : 0;
  }
}

extern "C" __global__ void __launch_bounds__(SAMPLE_THREADS) draft_greedy(
    const float* __restrict__ logits, int vocab, const float* __restrict__ temperature,
    const float* __restrict__ penalty, const float* __restrict__ inverse_penalty, const u8* __restrict__ seen,
    long long* __restrict__ tokens, long long* __restrict__ position, const long long* __restrict__ accepted) {
  __shared__ float score_slots[SAMPLE_WARPS];
  __shared__ int index_slots[SAMPLE_WARPS];
  const int token = greedy_token(logits, seen, -1, vocab, 1.0f / *temperature, *penalty, *inverse_penalty,
                                 score_slots, index_slots);
  if (threadIdx.x == 0) {
    tokens[1] = token;
    position[0] += 1 + accepted[0];
  }
}

#define VERIFY_THREADS ((MAX_TOPK + 31) / 32 * 32)

extern "C" __global__ void __launch_bounds__(VERIFY_THREADS) verify_sampled(
    const int* __restrict__ target, const int* __restrict__ draft, const long long* __restrict__ bonus,
    const float* __restrict__ uniform, u8* __restrict__ seen, long long* __restrict__ tokens,
    long long* __restrict__ draft_tokens, long long* __restrict__ accepted, long long* __restrict__ emitted) {
  __shared__ float warp_totals[VERIFY_THREADS / 32];
  __shared__ float cdf[VERIFY_THREADS];
  __shared__ float guess_probability[2];
  __shared__ int chosen_shared;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int p_count = target[0], q_count = draft[0];
  const int guess = (int)tokens[1];
  if (tid == 0) {
    guess_probability[0] = 0.0f;
    guess_probability[1] = 0.0f;
    chosen_shared = -1;
  }
  __syncthreads();
  float p_mine = 0.0f, q_mine = 0.0f;
  if (tid < p_count) {
    const int index = target[1 + tid];
    p_mine = __int_as_float(target[1 + MAX_TOPK + tid]);
    for (int j = 0; j < q_count; ++j) {
      if (draft[1 + j] == index) q_mine = __int_as_float(draft[1 + MAX_TOPK + j]);
    }
    if (index == guess) guess_probability[0] = p_mine;
  }
  if (tid < q_count && draft[1 + tid] == guess) guess_probability[1] = __int_as_float(draft[1 + MAX_TOPK + tid]);
  __syncthreads();
  const float p_guess = guess_probability[0], q_guess = guess_probability[1];
  if (q_guess > 0.0f && uniform[0] * q_guess < p_guess) {
    if (tid == 0) {
      const long long count = emitted[0];
      const long long next = bonus[0];
      emitted[1 + count] = guess;
      emitted[2 + count] = next;
      emitted[0] = count + 2;
      seen[guess] = 1;
      seen[next] = 1;
      tokens[0] = next;
      draft_tokens[0] = guess;
      draft_tokens[1] = next;
      accepted[0] = 1;
    }
    return;
  }
  float residual = tid < p_count ? fmaxf(p_mine - q_mine, 0.0f) : 0.0f;
  float running = residual;
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float other = __shfl_up_sync(0xffffffffu, running, offset);
    if (lane >= offset) running += other;
  }
  if (lane == 31) warp_totals[warp] = running;
  __syncthreads();
  float carry = 0.0f;
  for (int w = 0; w < warp; ++w) carry += warp_totals[w];
  cdf[tid] = carry + running;
  __syncthreads();
  const float total = p_count > 0 ? cdf[p_count - 1] : 0.0f;
  const float point = fminf(uniform[1], 0.99999994f) * total;
  const float lower = tid > 0 ? cdf[tid - 1] : 0.0f;
  if (tid < p_count && residual > 0.0f && lower <= point && point < cdf[tid]) chosen_shared = tid;
  __syncthreads();
  if (tid == 0) {
    int chosen = chosen_shared;
    if (chosen < 0) {
      chosen = 0;
      for (int j = 1; j < p_count; ++j) {
        if (__int_as_float(target[1 + MAX_TOPK + j]) > __int_as_float(target[1 + MAX_TOPK + chosen])) chosen = j;
      }
    }
    const int token = target[1 + chosen];
    const long long count = emitted[0];
    emitted[1 + count] = token;
    emitted[0] = count + 1;
    seen[token] = 1;
    tokens[0] = token;
    draft_tokens[0] = token;
    draft_tokens[1] = token;
    accepted[0] = 0;
  }
}

extern "C" __global__ void advance_position(long long* __restrict__ position, const long long* __restrict__ accepted) {
  if (threadIdx.x == 0) position[0] += 1 + accepted[0];
}

#define QUANT_SELECT_ARGS                                                                               \
  const float* __restrict__ input, int in_stride, const float* __restrict__ aux, int n, float eps,     \
      const long long* __restrict__ row, signed char* __restrict__ q8_out, int* __restrict__ xsum_out, \
      float* __restrict__ scale_out
#define QUANT_SELECT_PASS(P)                                                                            \
  quantize_body<MODE_NORM, P>(input + (*row != 0 ? (size_t)in_stride : (size_t)0), aux, n, eps, 1, q8_out, \
                              xsum_out, scale_out)

extern "C" __global__ void __launch_bounds__(THREADS) quantize_norm_select(QUANT_SELECT_ARGS) {
  QUANT_SELECT_PASS(NARROW_PER_THREAD);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_norm_select_mid(QUANT_SELECT_ARGS) {
  QUANT_SELECT_PASS(MID_PER_THREAD);
}
extern "C" __global__ void __launch_bounds__(THREADS) quantize_norm_select_wide(QUANT_SELECT_ARGS) {
  QUANT_SELECT_PASS(STREAM_PER_THREAD);
}

extern "C" __global__ void __launch_bounds__(THREADS) draft_combine(
    const float* __restrict__ residual, const long long* __restrict__ tokens, const u8* __restrict__ packed,
    const half_t* __restrict__ scales, int row_bytes, int groups, const float* __restrict__ final_weight,
    float final_eps, const float* __restrict__ hidden_weight, float hidden_eps, const float* __restrict__ embed_weight,
    float embed_eps, float* __restrict__ out, int hidden, int m, const long long* __restrict__ valid_ptr) {
  __shared__ float slots[64];
  const int t = blockIdx.x, tid = threadIdx.x;
  const int valid = valid_ptr ? min((int)(*valid_ptr), m) : m;
  if (t >= valid) return;
  const float* x = residual + (size_t)t * hidden;
  float* y = out + (size_t)t * 2 * hidden;
  float squares = 0.0f;
  for (int i = tid; i < hidden; i += THREADS) squares += x[i] * x[i];
  const float inv_final = rsqrtf(block_sum(squares, slots) / (float)hidden + final_eps);
  squares = 0.0f;
  for (int i = tid; i < hidden; i += THREADS) {
    const float v = fminf(fmaxf(x[i] * inv_final, -8.0f), 8.0f) * final_weight[i];
    y[i] = v;
    squares += v * v;
  }
  const float inv_hidden = rsqrtf(block_sum(squares, slots + 32) / (float)hidden + hidden_eps);
  for (int i = tid; i < hidden; i += THREADS) y[i] = fminf(fmaxf(y[i] * inv_hidden, -8.0f), 8.0f) * hidden_weight[i];
  const size_t token = (size_t)tokens[t];
  squares = 0.0f;
  for (int i = tid; i < hidden; i += THREADS) {
    const int code = (packed[token * row_bytes + (i >> 2)] >> ((i & 3) * 2)) & 3;
    const float e = (float)(code - 1) * h2f(scales[token * groups + (i >> 7)]);
    y[hidden + i] = e;
    squares += e * e;
  }
  const float inv_embed = rsqrtf(block_sum(squares, slots) / (float)hidden + embed_eps);
  for (int i = tid; i < hidden; i += THREADS) {
    y[hidden + i] = fminf(fmaxf(y[hidden + i] * inv_embed, -8.0f), 8.0f) * embed_weight[i];
  }
}

#ifdef LATENT_CACHE
#ifndef HEAD_SPLIT
#define HEAD_SPLIT 1
#endif
#ifndef LAT_MAX_SPLITS
#define LAT_MAX_SPLITS 1024
#endif
#ifndef LAT_MIN_TILES
#define LAT_MIN_TILES 4
#endif
#define LAT_TILE 32
#define LAT_THREADS 128
#define LAT_WARPS (LAT_THREADS / 32)
#define LAT_CHUNKS (LAT_DIM / 16)
#define LAT_QUADS (LAT_DIM / 4)
#define LAT_QPT ((LAT_QUADS + LAT_THREADS - 1) / LAT_THREADS)
#define LAT_LEAD 4
#define LAT_RECORD (LAT_LEAD + LAT_DIM)
#define LAT_ROW (LAT_DIM + 16)
#define QA_STRIDE (LAT_DIM + ROPE_DIM)
#define NOPE_DIM (HEAD_DIM - ROPE_DIM)
#define ROPE_KEYS (NUM_HEADS / ROPE_GROUP)
#define LAT_HEADS (NUM_HEADS / HEAD_SPLIT)
#define LAT_KEYS (LAT_HEADS / ROPE_GROUP)
#define HALF_LIMIT 65504.0f
#define SWEEP_WARPS (LAT_DIM / 64)
#define SWEEP_SPAN (SWEEP_WARPS * 64)
#define SWEEP_FIXED 16256.0f
#define SWEEP_RECORD (2 * LAT_DIM + 2 * ROPE_DIM + 16)

#ifdef ROPE_INT8
#ifndef ROPE_QG
#define ROPE_QG 8
#endif
#define ROPE_GROUPS (ROPE_DIM / ROPE_QG)
#define LATENT_FROM_TABLE(table)                                    \
  signed char* __restrict__ lat_cache = (signed char*)(table)[0];   \
  signed char* __restrict__ key_cache = (signed char*)(table)[1];   \
  float* __restrict__ step_cache = (float*)(table)[2];              \
  half_t* __restrict__ key_steps = (half_t*)(table)[3]
#else
#define LATENT_FROM_TABLE(table)                                    \
  signed char* __restrict__ lat_cache = (signed char*)(table)[0];   \
  half_t* __restrict__ key_cache = (half_t*)(table)[1];             \
  float* __restrict__ step_cache = (float*)(table)[2]
#endif

__device__ __forceinline__ void codes_to_float(unsigned int word, float* out) {
  const unsigned int flipped = word ^ 0x80808080u;
  out[0] = __uint_as_float(__byte_perm(flipped, 0x4B000000u, 0x7540)) - 8388736.0f;
  out[1] = __uint_as_float(__byte_perm(flipped, 0x4B000000u, 0x7541)) - 8388736.0f;
  out[2] = __uint_as_float(__byte_perm(flipped, 0x4B000000u, 0x7542)) - 8388736.0f;
  out[3] = __uint_as_float(__byte_perm(flipped, 0x4B000000u, 0x7543)) - 8388736.0f;
}

__device__ __forceinline__ void latent_split(int total, int max_splits, int& per, int& active) {
  const int tiles = (total + LAT_TILE - 1) / LAT_TILE;
  const int splits = max(1, min(max_splits, (tiles + LAT_MIN_TILES - 1) / LAT_MIN_TILES));
  per = (tiles + splits - 1) / splits;
  active = (tiles + per - 1) / per;
}

__device__ __forceinline__ int sweep_reach(int total, int max_splits) {
  const int spans = (total + SWEEP_SPAN - 1) / SWEEP_SPAN;
  return (spans + max_splits - 1) / max_splits * SWEEP_SPAN;
}

extern "C" __global__ void __launch_bounds__(LAT_THREADS) latent_prepare(
    const float* __restrict__ qlk, int qlk_stride, const float* __restrict__ rope,
    const long long* __restrict__ position, const long long* __restrict__ cache, const u8* __restrict__ packed,
    const half_t* __restrict__ scales, int row_bytes, int groups, int latent_offset, int k_rope_offset,
    float scale, float* __restrict__ qa, signed char* __restrict__ sweep, int m,
    const long long* __restrict__ valid_ptr, const u8* __restrict__ next, int next_bytes) {
  __shared__ float qs[HEAD_DIM];
  __shared__ float turned[ROPE_DIM];
  __shared__ float slots[64];
  prefetch_l2(next, next_bytes);
  const int r = blockIdx.y, tid = threadIdx.x;
  const int rows = valid_ptr ? min((int)(*valid_ptr), m) : m;
  if (r >= rows) return;
  const int pos = (int)(*position) + r;
  const float* q_row = qlk + (size_t)r * qlk_stride;
  if (blockIdx.x < NUM_HEADS) {
    const int head = blockIdx.x;
    const size_t query = (size_t)r * NUM_HEADS + head;
    for (int d = tid; d < NOPE_DIM; d += LAT_THREADS) qs[d] = q_row[head * HEAD_DIM + d] * scale;
    for (int pair = tid; pair < ROPE_DIM / 2; pair += LAT_THREADS) {
      const size_t slot = ((size_t)pos * HALF_DIM + NOPE_DIM / 2 + pair) * 2;
      const float cr = rope[slot], ci = rope[slot + 1];
      const float q0 = q_row[head * HEAD_DIM + NOPE_DIM + 2 * pair];
      const float q1 = q_row[head * HEAD_DIM + NOPE_DIM + 2 * pair + 1];
      turned[2 * pair] = (q0 * cr - q1 * ci) * scale;
      turned[2 * pair + 1] = (q0 * ci + q1 * cr) * scale;
    }
    __syncthreads();
    float values[(LAT_DIM + LAT_THREADS - 1) / LAT_THREADS];
    float peak = 0.0f;
#pragma unroll
    for (int k = 0; k < (LAT_DIM + LAT_THREADS - 1) / LAT_THREADS; ++k) {
      const int j = tid + k * LAT_THREADS;
      values[k] = 0.0f;
      if (j < LAT_DIM) {
        const int shift = (j & 3) * 2;
        const u8* column = packed + (size_t)head * NOPE_DIM * row_bytes + (j >> 2);
        const half_t* group = scales + (size_t)head * NOPE_DIM * groups + (j >> 7);
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < NOPE_DIM; ++d) {
          const int code = (column[(size_t)d * row_bytes] >> shift) & 3;
          acc = fmaf(qs[d], (float)(code - 1) * h2f(group[(size_t)d * groups]), acc);
        }
        values[k] = acc;
        peak = fmaxf(peak, fabsf(acc));
      }
    }
    if (sweep == nullptr) {
      float* out = qa + query * QA_STRIDE;
#pragma unroll
      for (int k = 0; k < (LAT_DIM + LAT_THREADS - 1) / LAT_THREADS; ++k) {
        const int j = tid + k * LAT_THREADS;
        if (j < LAT_DIM) out[j] = values[k];
      }
      for (int d = tid; d < ROPE_DIM; d += LAT_THREADS) out[LAT_DIM + d] = turned[d];
      return;
    }
    peak = block_max(peak, slots);
    const int e = peak > 0.0f ? ilogbf(peak) + 1 : 0;
    signed char* record = sweep + query * SWEEP_RECORD;
#pragma unroll
    for (int k = 0; k < (LAT_DIM + LAT_THREADS - 1) / LAT_THREADS; ++k) {
      const int j = tid + k * LAT_THREADS;
      if (j < LAT_DIM) {
        const int fixed = (int)rintf(ldexpf(values[k], -e) * SWEEP_FIXED);
        const int coarse = (fixed + 64) >> 7;
        record[j] = (signed char)coarse;
        record[LAT_DIM + j] = (signed char)(fixed - coarse * 128);
      }
    }
    float rope_peak = 0.0f;
    for (int d = tid; d < ROPE_DIM; d += LAT_THREADS) rope_peak = fmaxf(rope_peak, fabsf(turned[d]));
    rope_peak = block_max(rope_peak, slots + 32);
    const int re = rope_peak > 0.0f ? ilogbf(rope_peak) + 1 : 0;
    half_t* rope_halves = (half_t*)(record + 2 * LAT_DIM);
    for (int d = tid; d < ROPE_DIM; d += LAT_THREADS) rope_halves[d] = f2h(ldexpf(turned[d], -re));
    if (tid == 0) {
      float* factors = (float*)(record + 2 * LAT_DIM + 2 * ROPE_DIM);
      factors[0] = ldexpf(1.0f / SWEEP_FIXED, e);
      factors[1] = ldexpf(1.0f, re);
    }
    return;
  }
  LATENT_FROM_TABLE(cache);
  const float* latent = q_row + latent_offset;
  float amax = 0.0f;
  for (int j = tid; j < LAT_DIM; j += LAT_THREADS) amax = fmaxf(amax, fabsf(latent[j]));
  amax = block_max(amax, slots);
  const float step = fmaxf(amax / 127.0f, 1e-5f);
  signed char* codes = lat_cache + (size_t)pos * LAT_DIM;
  for (int j = tid; j < LAT_DIM; j += LAT_THREADS) codes[j] = (signed char)(int)rintf(latent[j] / step);
  if (tid == 0) step_cache[pos] = step;
#ifdef ROPE_INT8
  signed char* keys = key_cache + (size_t)pos * ROPE_KEYS * ROPE_DIM;
  half_t* groups_out = key_steps + (size_t)pos * ROPE_KEYS * ROPE_GROUPS;
  for (int i = tid; i < ROPE_KEYS * ROPE_GROUPS; i += LAT_THREADS) {
    const int key = i / ROPE_GROUPS, group = i - key * ROPE_GROUPS;
    float rotated[ROPE_QG];
    float top = 0.0f;
#pragma unroll
    for (int p = 0; p < ROPE_QG / 2; ++p) {
      const int pair = group * (ROPE_QG / 2) + p;
      const size_t slot = ((size_t)pos * HALF_DIM + NOPE_DIM / 2 + pair) * 2;
      const float cr = rope[slot], ci = rope[slot + 1];
      const float k0 = q_row[k_rope_offset + key * ROPE_DIM + 2 * pair];
      const float k1 = q_row[k_rope_offset + key * ROPE_DIM + 2 * pair + 1];
      rotated[2 * p] = k0 * cr - k1 * ci;
      rotated[2 * p + 1] = k0 * ci + k1 * cr;
      top = fmaxf(top, fmaxf(fabsf(rotated[2 * p]), fabsf(rotated[2 * p + 1])));
    }
    const half_t rounded = f2h(fminf(fmaxf(top / 127.0f, 1e-5f), HALF_LIMIT));
    const float key_step = h2f(rounded);
#pragma unroll
    for (int d = 0; d < ROPE_QG; ++d) {
      keys[key * ROPE_DIM + group * ROPE_QG + d] = (signed char)(int)fminf(fmaxf(rintf(rotated[d] / key_step), -127.0f), 127.0f);
    }
    groups_out[i] = rounded;
  }
#else
  half_t* keys = key_cache + (size_t)pos * ROPE_KEYS * ROPE_DIM;
  for (int i = tid; i < ROPE_KEYS * (ROPE_DIM / 2); i += LAT_THREADS) {
    const int key = i / (ROPE_DIM / 2), pair = i - key * (ROPE_DIM / 2);
    const size_t slot = ((size_t)pos * HALF_DIM + NOPE_DIM / 2 + pair) * 2;
    const float cr = rope[slot], ci = rope[slot + 1];
    const float k0 = q_row[k_rope_offset + key * ROPE_DIM + 2 * pair];
    const float k1 = q_row[k_rope_offset + key * ROPE_DIM + 2 * pair + 1];
    keys[key * ROPE_DIM + 2 * pair] = f2h(fminf(fmaxf(k0 * cr - k1 * ci, -HALF_LIMIT), HALF_LIMIT));
    keys[key * ROPE_DIM + 2 * pair + 1] = f2h(fminf(fmaxf(k0 * ci + k1 * cr, -HALF_LIMIT), HALF_LIMIT));
  }
#endif
}

#ifdef LATENT_SIMT
extern "C" __global__ void __launch_bounds__(LAT_THREADS) latent_attention(
    const float* __restrict__ qa, const long long* __restrict__ position, const long long* __restrict__ cache,
    float* __restrict__ partial, int max_splits, int m, const long long* __restrict__ valid_ptr,
    const u8* __restrict__ next, int next_bytes) {
  __shared__ __align__(16) float sq[LAT_HEADS][LAT_DIM];
  __shared__ __align__(16) float sr[LAT_HEADS][ROPE_DIM];
  __shared__ __align__(16) signed char tile[LAT_TILE][LAT_ROW];
  __shared__ __align__(16) float probs[LAT_TILE][LAT_HEADS];
  __shared__ float part_scores[LAT_WARPS][LAT_TILE][LAT_HEADS + 1];
  __shared__ float rope_scores[LAT_TILE][LAT_HEADS + 1];
  __shared__ float run_max[LAT_HEADS], run_sum[LAT_HEADS], correction[LAT_HEADS];
  prefetch_l2(next, next_bytes);
  const int r = blockIdx.y, tid = threadIdx.x;
  const int rows = valid_ptr ? min((int)(*valid_ptr), m) : m;
  if (r >= rows) return;
  const int split = blockIdx.x / HEAD_SPLIT;
  const int head0 = (blockIdx.x - split * HEAD_SPLIT) * LAT_HEADS;
  const int total = (int)(*position) + r + 1;
  int per, active;
  latent_split(total, max_splits, per, active);
  if (split >= active) return;
  const int begin = split * per * LAT_TILE;
  const int end = min(begin + per * LAT_TILE, total);
  LATENT_FROM_TABLE(cache);
  const float* query = qa + ((size_t)r * NUM_HEADS + head0) * QA_STRIDE;
  if (QA_STRIDE % 4 == 0) {
#pragma unroll
    for (int k = 0; k < (LAT_HEADS * LAT_DIM / 4 + LAT_THREADS - 1) / LAT_THREADS; ++k) {
      const int i = tid + k * LAT_THREADS;
      if (i < LAT_HEADS * LAT_DIM / 4) {
        const int h = i / (LAT_DIM / 4), v = i - h * (LAT_DIM / 4);
        *(float4*)&sq[h][v * 4] = __ldg((const float4*)(query + (size_t)h * QA_STRIDE) + v);
      }
    }
  } else {
    for (int i = tid; i < LAT_HEADS * LAT_DIM; i += LAT_THREADS) {
      const int h = i / LAT_DIM, j = i - h * LAT_DIM;
      sq[h][j] = query[(size_t)h * QA_STRIDE + j];
    }
  }
  for (int i = tid; i < LAT_HEADS * ROPE_DIM; i += LAT_THREADS) {
    const int h = i / ROPE_DIM, d = i - h * ROPE_DIM;
    sr[h][d] = query[(size_t)h * QA_STRIDE + LAT_DIM + d];
  }
  if (tid < LAT_HEADS) {
    run_max[tid] = NEG_INF;
    run_sum[tid] = 0.0f;
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5;
  float acc[LAT_QPT][LAT_HEADS][4];
#pragma unroll
  for (int qi = 0; qi < LAT_QPT; ++qi) {
#pragma unroll
    for (int h = 0; h < LAT_HEADS; ++h) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[qi][h][c] = 0.0f;
    }
  }
  constexpr int chunks_per_warp = (LAT_CHUNKS + LAT_WARPS - 1) / LAT_WARPS;
  constexpr int keys_per_warp = (LAT_KEYS + LAT_WARPS - 1) / LAT_WARPS;
#ifdef ROPE_INT8
  constexpr int key_vectors = ROPE_DIM / 16;
  half_t key_steps_ahead[keys_per_warp][ROPE_GROUPS];
#else
  constexpr int key_vectors = ROPE_DIM % 8 == 0 ? ROPE_DIM / 8 : 1;
#endif
  uint4 codes_ahead[chunks_per_warp];
  uint4 keys_ahead[keys_per_warp][key_vectors];
  float step_ahead = 0.0f;
  auto fetch = [&](int from) {
    const int j = from + lane;
    const bool valid = j < end;
    const size_t at = (size_t)(valid ? j : 0);
#pragma unroll
    for (int i = 0; i < chunks_per_warp; ++i) {
      const int u = warp + i * LAT_WARPS;
      codes_ahead[i] = valid && u < LAT_CHUNKS ? __ldg((const uint4*)(lat_cache + at * LAT_DIM) + u)
                                               : make_uint4(0u, 0u, 0u, 0u);
    }
#ifdef ROPE_INT8
#pragma unroll
    for (int i = 0; i < keys_per_warp; ++i) {
      const int kk = warp + i * LAT_WARPS;
      const size_t key_index = at * ROPE_KEYS + head0 / ROPE_GROUP + kk;
      const uint4* krow = (const uint4*)(key_cache + key_index * ROPE_DIM);
      const bool live = valid && kk < LAT_KEYS;
#pragma unroll
      for (int v = 0; v < key_vectors; ++v) keys_ahead[i][v] = live ? __ldg(krow + v) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int g = 0; g < ROPE_GROUPS; ++g) key_steps_ahead[i][g] = live ? key_steps[key_index * ROPE_GROUPS + g] : (half_t)0;
    }
#else
    if (ROPE_DIM % 8 == 0) {
#pragma unroll
      for (int i = 0; i < keys_per_warp; ++i) {
        const int kk = warp + i * LAT_WARPS;
        const uint4* krow = (const uint4*)(key_cache + (at * ROPE_KEYS + head0 / ROPE_GROUP + kk) * ROPE_DIM);
#pragma unroll
        for (int v = 0; v < key_vectors; ++v) {
          keys_ahead[i][v] = valid && kk < LAT_KEYS ? __ldg(krow + v) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
#endif
    step_ahead = valid ? step_cache[at] : 0.0f;
  };
  fetch(begin);
  for (int start = begin; start < end; start += LAT_TILE) {
    const int j = start + lane;
    const bool valid = j < end;
    const size_t at = (size_t)(valid ? j : 0);
    const float step = step_ahead;
    float part[LAT_HEADS];
#pragma unroll
    for (int h = 0; h < LAT_HEADS; ++h) part[h] = 0.0f;
#pragma unroll
    for (int i = 0; i < chunks_per_warp; ++i) {
      const int u = warp + i * LAT_WARPS;
      if (u >= LAT_CHUNKS) continue;
      const uint4 w = codes_ahead[i];
      *(uint4*)&tile[lane][u * 16] = w;
      float c[16];
      codes_to_float(w.x, c);
      codes_to_float(w.y, c + 4);
      codes_to_float(w.z, c + 8);
      codes_to_float(w.w, c + 12);
#pragma unroll
      for (int h = 0; h < LAT_HEADS; ++h) {
        const float4* qv = (const float4*)&sq[h][u * 16];
        float s = part[h];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float4 q4 = qv[k];
          s = fmaf(q4.x, c[4 * k], s);
          s = fmaf(q4.y, c[4 * k + 1], s);
          s = fmaf(q4.z, c[4 * k + 2], s);
          s = fmaf(q4.w, c[4 * k + 3], s);
        }
        part[h] = s;
      }
    }
#pragma unroll
    for (int h = 0; h < LAT_HEADS; ++h) part_scores[warp][lane][h] = part[h];
#pragma unroll
    for (int i = 0; i < keys_per_warp; ++i) {
      const int kk = warp + i * LAT_WARPS;
      if (kk >= LAT_KEYS) continue;
      float key[ROPE_DIM];
#ifdef ROPE_INT8
#pragma unroll
      for (int v = 0; v < key_vectors; ++v) {
        const uint4 w = keys_ahead[i][v];
        float c[16];
        codes_to_float(w.x, c);
        codes_to_float(w.y, c + 4);
        codes_to_float(w.z, c + 8);
        codes_to_float(w.w, c + 12);
#pragma unroll
        for (int e = 0; e < 16; ++e) key[16 * v + e] = c[e] * h2f(key_steps_ahead[i][(16 * v + e) / ROPE_QG]);
      }
#else
      const half_t* krow = key_cache + (at * ROPE_KEYS + head0 / ROPE_GROUP + kk) * ROPE_DIM;
      if (ROPE_DIM % 8 == 0) {
#pragma unroll
        for (int v = 0; v < key_vectors; ++v) {
          const uint4 w = keys_ahead[i][v];
          key[8 * v + 0] = h2f((half_t)(w.x & 0xffffu));
          key[8 * v + 1] = h2f((half_t)(w.x >> 16));
          key[8 * v + 2] = h2f((half_t)(w.y & 0xffffu));
          key[8 * v + 3] = h2f((half_t)(w.y >> 16));
          key[8 * v + 4] = h2f((half_t)(w.z & 0xffffu));
          key[8 * v + 5] = h2f((half_t)(w.z >> 16));
          key[8 * v + 6] = h2f((half_t)(w.w & 0xffffu));
          key[8 * v + 7] = h2f((half_t)(w.w >> 16));
        }
      } else {
#pragma unroll
        for (int d = 0; d < ROPE_DIM; ++d) key[d] = valid ? h2f(krow[d]) : 0.0f;
      }
#endif
      for (int g = 0; g < ROPE_GROUP; ++g) {
        const int h = kk * ROPE_GROUP + g;
        float s = 0.0f;
#pragma unroll
        for (int d = 0; d < ROPE_DIM; ++d) s = fmaf(sr[h][d], key[d], s);
        rope_scores[lane][h] = s;
      }
    }
    if (start + LAT_TILE < end) fetch(start + LAT_TILE);
    __syncthreads();
    for (int h = warp; h < LAT_HEADS; h += LAT_WARPS) {
      float s = NEG_INF;
      if (valid) {
        float latent = part_scores[0][lane][h];
#pragma unroll
        for (int w = 1; w < LAT_WARPS; ++w) latent += part_scores[w][lane][h];
        s = fmaf(latent, step, rope_scores[lane][h]);
      }
      const float previous = run_max[h];
      const float peak = fmaxf(previous, warp_max(s));
      const float p = valid ? expf(s - peak) : 0.0f;
      probs[lane][h] = p * step;
      const float tile_sum = warp_sum(p);
      if (lane == 0) {
        const float corr = expf(previous - peak);
        correction[h] = corr;
        run_sum[h] = fmaf(run_sum[h], corr, tile_sum);
        run_max[h] = peak;
      }
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < LAT_QPT; ++qi) {
      const int quad = tid + qi * LAT_THREADS;
      if (quad < LAT_QUADS) {
#pragma unroll
        for (int h = 0; h < LAT_HEADS; ++h) {
          const float corr = correction[h];
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[qi][h][c] *= corr;
        }
        for (int tt = 0; tt < LAT_TILE; ++tt) {
          float c[4];
          codes_to_float(*(const unsigned int*)&tile[tt][quad * 4], c);
#pragma unroll
          for (int h = 0; h < LAT_HEADS; ++h) {
            const float p = probs[tt][h];
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[qi][h][k] = fmaf(p, c[k], acc[qi][h][k]);
          }
        }
      }
    }
    __syncthreads();
  }
  float* out = partial + (((size_t)r * max_splits + split) * NUM_HEADS + head0) * LAT_RECORD;
#pragma unroll
  for (int qi = 0; qi < LAT_QPT; ++qi) {
    const int quad = tid + qi * LAT_THREADS;
    if (quad < LAT_QUADS) {
#pragma unroll
      for (int h = 0; h < LAT_HEADS; ++h) {
#pragma unroll
        for (int c = 0; c < 4; ++c) out[(size_t)h * LAT_RECORD + LAT_LEAD + quad * 4 + c] = acc[qi][h][c];
      }
    }
  }
  if (tid < LAT_HEADS) {
    out[(size_t)tid * LAT_RECORD] = run_max[tid];
    out[(size_t)tid * LAT_RECORD + 1] = run_sum[tid];
  }
}
#endif

extern "C" __global__ void __launch_bounds__(LAT_THREADS) latent_output(
    const float* __restrict__ partial, int max_splits, const long long* __restrict__ position,
    const u8* __restrict__ packed, const half_t* __restrict__ scales, const float* __restrict__ bias,
    int row_bytes, int groups, float* __restrict__ output, int out_stride, int m,
    const long long* __restrict__ valid_ptr, int swept, const u8* __restrict__ next, int next_bytes) {
  __shared__ float merged[LAT_DIM];
  __shared__ float weights[LAT_MAX_SPLITS];
  prefetch_l2(next, next_bytes);
  const int head = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int rows = valid_ptr ? min((int)(*valid_ptr), m) : m;
  if (r >= rows) return;
  const int total = (int)(*position) + r + 1;
  int per, active;
  if (swept) {
    per = sweep_reach((int)(*position) + rows, max_splits);
    active = (total + per - 1) / per;
  } else {
    latent_split(total, max_splits, per, active);
  }
  const size_t stride = (size_t)NUM_HEADS * LAT_RECORD;
  const float* base = partial + ((size_t)r * max_splits * NUM_HEADS + head) * LAT_RECORD;
  __shared__ float slots[64];
  float peak = NEG_INF;
  for (int s = tid; s < active; s += LAT_THREADS) peak = fmaxf(peak, base[s * stride]);
  peak = block_max(peak, slots);
  float local_weight = 0.0f;
  for (int s = tid; s < active; s += LAT_THREADS) {
    const float top = base[s * stride];
    const float weight = top == NEG_INF ? 0.0f : expf(top - peak);
    weights[s] = weight;
    local_weight = fmaf(weight, base[s * stride + 1], local_weight);
  }
  const float total_weight = block_sum(local_weight, slots + 32);
  constexpr int columns = (LAT_DIM + LAT_THREADS - 1) / LAT_THREADS;
  float value[columns];
#pragma unroll
  for (int k = 0; k < columns; ++k) value[k] = 0.0f;
  int s = 0;
  for (; s + 8 <= active; s += 8) {
    float records[8][columns];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
      for (int k = 0; k < columns; ++k) {
        const int j = tid + k * LAT_THREADS;
        records[i][k] = j < LAT_DIM ? base[(s + i) * stride + LAT_LEAD + j] : 0.0f;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float weight = weights[s + i];
#pragma unroll
      for (int k = 0; k < columns; ++k) value[k] = fmaf(weight, records[i][k], value[k]);
    }
  }
  for (; s < active; ++s) {
    const float weight = weights[s];
    const float* record = base + s * stride + LAT_LEAD;
#pragma unroll
    for (int k = 0; k < columns; ++k) {
      const int j = tid + k * LAT_THREADS;
      if (j < LAT_DIM) value[k] = fmaf(weight, record[j], value[k]);
    }
  }
#pragma unroll
  for (int k = 0; k < columns; ++k) {
    const int j = tid + k * LAT_THREADS;
    if (j < LAT_DIM) merged[j] = value[k] / total_weight;
  }
  __syncthreads();
  for (int d = tid; d < HEAD_DIM; d += LAT_THREADS) {
    const int row = head * HEAD_DIM + d;
    const unsigned int* codes = (const unsigned int*)(packed + (size_t)row * row_bytes);
    unsigned int words[LAT_DIM / 16];
#pragma unroll
    for (int w = 0; w < LAT_DIM / 16; ++w) words[w] = __ldg(codes + w);
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g * 128 < LAT_DIM; ++g) {
      float sum = 0.0f;
#pragma unroll
      for (int w = g * 8; w < min(LAT_DIM / 16, g * 8 + 8); ++w) {
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          sum = fmaf((float)((int)((words[w] >> (2 * c)) & 3u) - 1), merged[w * 16 + c], sum);
        }
      }
      acc = fmaf(sum, h2f(scales[(size_t)row * groups + g]), acc);
    }
    output[(size_t)r * out_stride + row] = bias ? acc + bias[row] : acc;
  }
}

#if defined(TENSOR_CORES) && LAT_DIM % 64 == 0 && ROPE_DIM == 32
__device__ __forceinline__ unsigned int flipped_half2(unsigned int flipped, unsigned int selector) {
  const unsigned int bits = __byte_perm(flipped, 0x64646464u, selector);
  unsigned int out;
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(bits), "r"(0x64806480u));
  return out;
}

__device__ __forceinline__ unsigned int half2_scaled(unsigned int pair, half_t factor) {
  const unsigned int both = (unsigned int)factor * 0x10001u;
  unsigned int out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(pair), "r"(both));
  return out;
}

__device__ __forceinline__ unsigned int half_pair(float first, float second) {
  return (unsigned int)f2h(first) | ((unsigned int)f2h(second) << 16);
}

extern "C" __global__ void __launch_bounds__(SWEEP_WARPS * 32) latent_attention_sweep(
    const signed char* __restrict__ queries, const long long* __restrict__ position,
    const long long* __restrict__ cache, float* __restrict__ partial, int max_splits, int m,
    const long long* __restrict__ valid_ptr, const u8* __restrict__ next, int next_bytes) {
  __shared__ __align__(16) unsigned int weights[16][SWEEP_SPAN / 2];
  __shared__ __align__(16) signed char query[2][16][LAT_DIM];
  __shared__ float tops[SWEEP_WARPS][17];
  __shared__ float sums[SWEEP_WARPS][16];
  prefetch_l2(next, next_bytes);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int head = blockIdx.x / (TILE / 16), row0 = (blockIdx.x % (TILE / 16)) * 16, split = blockIdx.y;
  const int rows = min((int)(*valid_ptr), m);
  if (row0 >= rows) return;
  const int before = (int)(*position);
  const int reach = sweep_reach(before + rows, max_splits);
  const int lo = split * reach, hi = min(lo + reach, before + min(row0 + 16, rows));
  if (lo >= hi) return;
  int end[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = row0 + gid + 8 * half;
    end[half] = r < rows ? min(lo + reach, before + r + 1) : 0;
  }
  LATENT_FROM_TABLE(cache);
  for (int i = tid; i < 2 * 16 * (LAT_DIM / 16); i += blockDim.x) {
    const int part = i / (16 * (LAT_DIM / 16)), rest = i - part * 16 * (LAT_DIM / 16);
    const int r = rest / (LAT_DIM / 16), v = rest - r * (LAT_DIM / 16);
    const size_t slot = (size_t)(row0 + r < rows ? row0 + r : row0) * NUM_HEADS + head;
    ((uint4*)query[part][r])[v] = __ldg((const uint4*)(queries + slot * SWEEP_RECORD + part * LAT_DIM) + v);
  }
  unsigned int rope_query[2][4];
  float factor[2], rope_factor[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = row0 + gid + 8 * half;
    const signed char* record = queries + ((size_t)(r < rows ? r : row0) * NUM_HEADS + head) * SWEEP_RECORD + 2 * LAT_DIM;
#pragma unroll
    for (int g = 0; g < 4; ++g) rope_query[half][g] = __ldg((const unsigned int*)record + g * 4 + tig);
    factor[half] = __ldg((const float*)(record + 2 * ROPE_DIM));
    rope_factor[half] = __ldg((const float*)(record + 2 * ROPE_DIM) + 1);
  }
  __syncthreads();
  const int key = head / ROPE_GROUP;
  float run_max[2] = {NEG_INF, NEG_INF}, run_sum[2] = {0.0f, 0.0f};
  int weight_exp = 0;
  float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.0f;
  }
  for (int start = lo; start < hi; start += SWEEP_SPAN) {
    const int mine = start + warp * 64;
    float score[8][4];
    float step_top = 0.0f;
    if (mine < hi) {
      int high[8][4], low[8][4];
#pragma unroll
      for (int g = 0; g < 8; ++g) {
#pragma unroll
        for (int c = 0; c < 4; ++c) high[g][c] = low[g][c] = 0;
      }
#pragma unroll 1
      for (int d = tig * 8; d < LAT_DIM; d += 32) {
        uint2 codes[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const int p = mine + g * 8 + gid;
          codes[g] = p < hi ? __ldg((const uint2*)(lat_cache + (size_t)p * LAT_DIM + d)) : make_uint2(0u, 0u);
        }
        const int2 hu = *(const int2*)&query[0][gid][d], hl = *(const int2*)&query[0][gid + 8][d];
        const int2 lu = *(const int2*)&query[1][gid][d], ll = *(const int2*)&query[1][gid + 8][d];
        const int coarse[4] = {hu.x, hl.x, hu.y, hl.y};
        const int fine[4] = {lu.x, ll.x, lu.y, ll.y};
#pragma unroll
        for (int g = 0; g < 8; ++g) mma_s8(high[g], coarse, (int)codes[g].x, (int)codes[g].y);
#pragma unroll
        for (int g = 0; g < 8; ++g) mma_s8(low[g], fine, (int)codes[g].x, (int)codes[g].y);
      }
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int source = mine + g * 8 + gid;
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const unsigned int a[4] = {rope_query[0][2 * k], rope_query[1][2 * k], rope_query[0][2 * k + 1], rope_query[1][2 * k + 1]};
          const size_t place = ((size_t)source * ROPE_KEYS + key) * ROPE_DIM + k * 16 + 2 * tig;
          unsigned int b0 = 0u, b1 = 0u;
          if (source < hi) {
#ifdef ROPE_INT8
            const half_t* steps = key_steps + ((size_t)source * ROPE_KEYS + key) * ROPE_GROUPS;
            const unsigned int first = *(const unsigned short*)(key_cache + place) ^ 0x8080u;
            const unsigned int second = *(const unsigned short*)(key_cache + place + 8) ^ 0x8080u;
            b0 = half2_scaled(flipped_half2(first, 0x5140), steps[(k * 16) / ROPE_QG]);
            b1 = half2_scaled(flipped_half2(second, 0x5140), steps[(k * 16 + 8) / ROPE_QG]);
#else
            b0 = *(const unsigned int*)(key_cache + place);
            b1 = *(const unsigned int*)(key_cache + place + 8);
#endif
          }
          mma_f16(part, a, b0, b1);
        }
        const int p = mine + g * 8 + 2 * tig;
        const float2 step = p < hi ? __ldg((const float2*)(step_cache + p)) : make_float2(0.0f, 0.0f);
        step_top = fmaxf(step_top, fmaxf(step.x, p + 1 < hi ? step.y : 0.0f));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int half = c >> 1, j = p + (c & 1);
          const float latent = (float)(high[g][c] * 128 + low[g][c]) * (factor[half] * ((c & 1) ? step.y : step.x));
          score[g][c] = j < end[half] ? fmaf(part[c], rope_factor[half], latent) : NEG_INF;
        }
      }
    } else {
#pragma unroll
      for (int g = 0; g < 8; ++g) {
#pragma unroll
        for (int c = 0; c < 4; ++c) score[g][c] = NEG_INF;
      }
    }
    float top[2] = {NEG_INF, NEG_INF};
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      top[0] = fmaxf(top[0], fmaxf(score[g][0], score[g][1]));
      top[1] = fmaxf(top[1], fmaxf(score[g][2], score[g][3]));
    }
#pragma unroll
    for (int hop = 1; hop < 4; hop <<= 1) {
      top[0] = fmaxf(top[0], __shfl_xor_sync(0xffffffffu, top[0], hop));
      top[1] = fmaxf(top[1], __shfl_xor_sync(0xffffffffu, top[1], hop));
      step_top = fmaxf(step_top, __shfl_xor_sync(0xffffffffu, step_top, hop));
    }
    if (tig == 0) {
      tops[warp][gid] = top[0];
      tops[warp][gid + 8] = top[1];
      if (gid == 0) tops[warp][16] = step_top;
    }
    __syncthreads();
    float peak[2] = {run_max[0], run_max[1]};
#pragma unroll
    for (int w = 0; w < SWEEP_WARPS; ++w) {
      peak[0] = fmaxf(peak[0], tops[w][gid]);
      peak[1] = fmaxf(peak[1], tops[w][gid + 8]);
      step_top = fmaxf(step_top, tops[w][16]);
    }
    const int previous = weight_exp;
    if (step_top > 0.0f) weight_exp = ilogbf(step_top) + 1;
    const float shrink = ldexpf(1.0f, -weight_exp);
    float total[2] = {0.0f, 0.0f};
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int p = mine + g * 8 + 2 * tig;
      const float2 step = p < hi ? __ldg((const float2*)(step_cache + p)) : make_float2(0.0f, 0.0f);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float s0 = score[g][half * 2], s1 = score[g][half * 2 + 1];
        const float p0 = s0 == NEG_INF ? 0.0f : expf(s0 - peak[half]), p1 = s1 == NEG_INF ? 0.0f : expf(s1 - peak[half]);
        total[half] += p0 + p1;
        weights[gid + 8 * half][warp * 32 + g * 4 + tig] = half_pair(p0 * step.x * shrink, p1 * step.y * shrink);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      total[half] += __shfl_xor_sync(0xffffffffu, total[half], 1);
      total[half] += __shfl_xor_sync(0xffffffffu, total[half], 2);
      if (tig == 0) sums[warp][gid + 8 * half] = total[half];
    }
    __syncthreads();
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float kept = run_max[half] == NEG_INF ? 0.0f : expf(run_max[half] - peak[half]);
      float added = 0.0f;
#pragma unroll
      for (int w = 0; w < SWEEP_WARPS; ++w) added += sums[w][gid + 8 * half];
      run_sum[half] = fmaf(run_sum[half], kept, added);
      run_max[half] = peak[half];
      const float scale = ldexpf(kept, previous - weight_exp);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        acc[n][2 * half] *= scale;
        acc[n][2 * half + 1] *= scale;
      }
    }
    const int column = warp * 64 + gid * 8;
#pragma unroll 1
    for (int q = 0; q < SWEEP_SPAN / 16; ++q) {
      const int p = start + q * 16 + 2 * tig;
      if (start + q * 16 >= hi) break;
      const unsigned int a[4] = {weights[gid][q * 8 + tig], weights[gid + 8][q * 8 + tig], weights[gid][q * 8 + tig + 4],
                                 weights[gid + 8][q * 8 + tig + 4]};
      uint2 lines[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = p + (i & 1) + (i >> 1) * 8;
        lines[i] = j < hi ? __ldg((const uint2*)(lat_cache + (size_t)j * LAT_DIM + column)) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const unsigned int x0 = w ? lines[0].y : lines[0].x, x1 = w ? lines[1].y : lines[1].x;
        const unsigned int y0 = w ? lines[2].y : lines[2].x, y1 = w ? lines[3].y : lines[3].x;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const unsigned int order = n < 2 ? 0x5140 : 0x7362, selector = (n & 1) ? 0x5342 : 0x5140;
          const unsigned int b0 = flipped_half2(__byte_perm(x0, x1, order) ^ 0x80808080u, selector);
          const unsigned int b1 = flipped_half2(__byte_perm(y0, y1, order) ^ 0x80808080u, selector);
          mma_f16(acc[w * 4 + n], a, b0, b1);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (end[half] > lo) {
      float* record = partial + (((size_t)(row0 + gid + 8 * half) * max_splits + split) * NUM_HEADS + head) * LAT_RECORD;
      const float scale = ldexpf(1.0f, weight_exp);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float4* values = (float4*)(record + LAT_LEAD + warp * 64 + (2 * tig + c) * 8);
#pragma unroll
        for (int n = 0; n < 8; n += 4) {
          const int k = 2 * half + c;
          values[n / 4] = make_float4(acc[n][k] * scale, acc[n + 1][k] * scale, acc[n + 2][k] * scale, acc[n + 3][k] * scale);
        }
      }
      if (warp == 0 && tig == 0) {
        record[0] = run_max[half];
        record[1] = run_sum[half];
      }
    }
  }
}
#endif
#endif
