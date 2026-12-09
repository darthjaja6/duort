#include "fused_ops.h"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace duort {

#define DUORT_FUSED_CUDA_CHECK(expr)                                           \
  do {                                                                         \
    cudaError_t err__ = (expr);                                                \
    if (err__ != cudaSuccess) {                                                \
      throw std::runtime_error(                                                \
          std::string("CUDA error at ") + __FILE__ + ":" +                     \
          std::to_string(__LINE__) + ": " + cudaGetErrorString(err__));        \
    }                                                                          \
  } while (0)

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, mask);
  }
  return val;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 packed, float out[8]) {
  const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&packed);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = __bfloat162float(p[i]);
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
  uint4 packed;
  __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&packed);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] = __float2bfloat16(in[i]);
  }
  return packed;
}

__device__ __forceinline__ void unpack_bf16x4(uint2 packed, float out[4]) {
  const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&packed);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = __bfloat162float(p[i]);
  }
}

__device__ __forceinline__ uint2 pack_bf16x4(const float in[4]) {
  uint2 packed;
  __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&packed);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __float2bfloat16(in[i]);
  }
  return packed;
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t packed, float out[2]) {
  const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&packed);
  out[0] = __bfloat162float(p[0]);
  out[1] = __bfloat162float(p[1]);
}

__device__ __forceinline__ uint32_t pack_bf16x2(const float in[2]) {
  uint32_t packed;
  __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&packed);
  p[0] = __float2bfloat16(in[0]);
  p[1] = __float2bfloat16(in[1]);
  return packed;
}

template <typename T>
__device__ __forceinline__ float load_as_float(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_as_float<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
  return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_as_float<float>(const float* ptr, int64_t idx) {
  return ptr[idx];
}

// ---------------------------------------------------------------------------
// 1. Fused FP32-variance RMSNorm / GemmaRMSNorm
// ---------------------------------------------------------------------------

template <bool UNIT_OFFSET, typename WeightT>
__global__ void rmsnorm_warp_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WeightT* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int64_t N,
    int32_t vec_D,
    float inv_D,
    float eps) {
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  float xv[8];
  float sum_sq = 0.0f;
  const int64_t row_vec_off = row * vec_D;
  if (lane < vec_D) {
    const uint4 raw_x = reinterpret_cast<const uint4*>(x)[row_vec_off + lane];
    unpack_bf16x8(raw_x, xv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      sum_sq += xv[i] * xv[i];
    }
  }
  sum_sq = warp_reduce_sum(sum_sq);
  const float inv_rms = rsqrtf(sum_sq * inv_D + eps);

  if (lane < vec_D) {
    float yv[8];
    const int32_t base_d = lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float wf = load_as_float<WeightT>(weight, base_d + i);
      if constexpr (UNIT_OFFSET) {
        wf += 1.0f;
      }
      yv[i] = xv[i] * inv_rms * wf;
    }
    reinterpret_cast<uint4*>(out)[row_vec_off + lane] = pack_bf16x8(yv);
  }
}

template <bool UNIT_OFFSET, typename WeightT>
__global__ void rmsnorm_warp_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WeightT* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int64_t N,
    int32_t D,
    float inv_D,
    float eps) {
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
  if (row >= N) return;

  const int64_t base = row * D;
  float sum_sq = 0.0f;
  for (int32_t d = lane; d < D; d += 32) {
    const float xf = __bfloat162float(x[base + d]);
    sum_sq += xf * xf;
  }
  sum_sq = warp_reduce_sum(sum_sq);
  const float inv_rms = rsqrtf(sum_sq * inv_D + eps);

  for (int32_t d = lane; d < D; d += 32) {
    const float xf = __bfloat162float(x[base + d]);
    float wf = load_as_float<WeightT>(weight, d);
    if constexpr (UNIT_OFFSET) {
      wf += 1.0f;
    }
    out[base + d] = __float2bfloat16(xf * inv_rms * wf);
  }
}

template <bool UNIT_OFFSET, typename WeightT>
__global__ void rmsnorm_block_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WeightT* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t vec_D,
    float inv_D,
    float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv_rms;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t row_vec_off = static_cast<int64_t>(blockIdx.x) * vec_D;

  float sum_sq = 0.0f;
  for (int32_t vd = tid; vd < vec_D; vd += 256) {
    float xv[8];
    unpack_bf16x8(reinterpret_cast<const uint4*>(x)[row_vec_off + vd], xv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      sum_sq += xv[i] * xv[i];
    }
  }
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) {
    s_warp[warp_id] = sum_sq;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < 8) ? s_warp[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      s_inv_rms = rsqrtf(total * inv_D + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int32_t vd = tid; vd < vec_D; vd += 256) {
    float xv[8];
    float yv[8];
    unpack_bf16x8(reinterpret_cast<const uint4*>(x)[row_vec_off + vd], xv);
    const int32_t base_d = vd * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float wf = load_as_float<WeightT>(weight, base_d + i);
      if constexpr (UNIT_OFFSET) {
        wf += 1.0f;
      }
      yv[i] = xv[i] * inv_rms * wf;
    }
    reinterpret_cast<uint4*>(out)[row_vec_off + vd] = pack_bf16x8(yv);
  }
}

template <bool UNIT_OFFSET, typename WeightT>
__global__ void rmsnorm_block_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WeightT* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t D,
    float inv_D,
    float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv_rms;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * D;

  float sum_sq = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    const float xf = __bfloat162float(x[base + d]);
    sum_sq += xf * xf;
  }
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) {
    s_warp[warp_id] = sum_sq;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < 8) ? s_warp[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      s_inv_rms = rsqrtf(total * inv_D + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int32_t d = tid; d < D; d += 256) {
    const float xf = __bfloat162float(x[base + d]);
    float wf = load_as_float<WeightT>(weight, d);
    if constexpr (UNIT_OFFSET) {
      wf += 1.0f;
    }
    out[base + d] = __float2bfloat16(xf * inv_rms * wf);
  }
}

template <bool UNIT_OFFSET, typename WeightT>
void dispatch_rmsnorm_impl(
    const __nv_bfloat16* d_x,
    const WeightT* d_w,
    __nv_bfloat16* d_out,
    int64_t N,
    int32_t D,
    float eps,
    cudaStream_t stream) {
  const float inv_D = 1.0f / static_cast<float>(D);
  const bool vec8_ok = ((D % 8) == 0) &&
                       ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_out) & 15u) == 0u);
  if (D <= 256) {
    const uint32_t blocks = static_cast<uint32_t>((N + 3) / 4);
    if (vec8_ok) {
      rmsnorm_warp_vec8_kernel<UNIT_OFFSET, WeightT>
          <<<blocks, 128, 0, stream>>>(d_x, d_w, d_out, N, D / 8, inv_D, eps);
    } else {
      rmsnorm_warp_scalar_kernel<UNIT_OFFSET, WeightT>
          <<<blocks, 128, 0, stream>>>(d_x, d_w, d_out, N, D, inv_D, eps);
    }
  } else {
    const uint32_t blocks = static_cast<uint32_t>(N);
    if (vec8_ok) {
      rmsnorm_block_vec8_kernel<UNIT_OFFSET, WeightT>
          <<<blocks, 256, 0, stream>>>(d_x, d_w, d_out, D / 8, inv_D, eps);
    } else {
      rmsnorm_block_scalar_kernel<UNIT_OFFSET, WeightT>
          <<<blocks, 256, 0, stream>>>(d_x, d_w, d_out, D, inv_D, eps);
    }
  }
  DUORT_FUSED_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 2. Fused Adaptive RMSNorm: (weight ? weight * normed : normed) * (1 + scale) + shift
// ---------------------------------------------------------------------------

template <typename ModT, typename WeightT, bool HAS_WEIGHT>
__global__ void ada_rmsnorm_block_kernel(
    const __nv_bfloat16* __restrict__ x,
    const ModT* __restrict__ mod,
    const WeightT* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t S,
    int32_t D,
    int32_t mod_batch_size,
    int32_t mod_row_stride,
    int32_t scale_offset,
    int32_t shift_offset,
    float inv_D,
    float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv_rms;

  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(row / S);
  const int32_t mb = (mod_batch_size == 1) ? 0 : b;

  const int64_t x_base = row * D;
  const int64_t mod_base = static_cast<int64_t>(mb) * mod_row_stride;

  float sum_sq = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    const float xf = __bfloat162float(x[x_base + d]);
    sum_sq += xf * xf;
  }
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) {
    s_warp[warp_id] = sum_sq;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < 8) ? s_warp[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      s_inv_rms = rsqrtf(total * inv_D + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int32_t d = tid; d < D; d += 256) {
    float normed = __bfloat162float(x[x_base + d]) * inv_rms;
    if constexpr (HAS_WEIGHT) {
      normed *= load_as_float<WeightT>(weight, d);
    }
    const float sc = load_as_float<ModT>(mod, mod_base + scale_offset + d);
    const float sh = load_as_float<ModT>(mod, mod_base + shift_offset + d);
    out[x_base + d] = __float2bfloat16(normed * (1.0f + sc) + sh);
  }
}

// ---------------------------------------------------------------------------
// 3. Fused Half-Split Full & Partial RoPE (supports rot_dim <= D)
// ---------------------------------------------------------------------------

template <typename CosSinT>
__global__ void rope_cos_sin_kernel(
    const __nv_bfloat16* __restrict__ x,
    const CosSinT* __restrict__ cos_ptr,
    const CosSinT* __restrict__ sin_ptr,
    __nv_bfloat16* __restrict__ out,
    int64_t total_work,
    int32_t S,
    int32_t H,
    int32_t D,
    int32_t rot_dim,
    int32_t d_half,
    int32_t work_per_head,
    bool cos_batched) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_work) return;

  const int32_t w = static_cast<int32_t>(idx % work_per_head);
  int64_t rem = idx / work_per_head;
  const int32_t h = static_cast<int32_t>(rem % H);
  rem /= H;
  const int32_t s = static_cast<int32_t>(rem % S);
  const int32_t b = static_cast<int32_t>(rem / S);

  const int64_t base = ((static_cast<int64_t>(b) * S + s) * H + h) * D;
  if (w < d_half) {
    const int64_t cs_base = (static_cast<int64_t>(cos_batched ? b : 0) * S + s) * rot_dim;
    const float x0 = __bfloat162float(x[base + w]);
    const float x1 = __bfloat162float(x[base + w + d_half]);
    const float c0 = load_as_float<CosSinT>(cos_ptr, cs_base + w);
    const float s0 = load_as_float<CosSinT>(sin_ptr, cs_base + w);
    const float c1 = load_as_float<CosSinT>(cos_ptr, cs_base + w + d_half);
    const float s1 = load_as_float<CosSinT>(sin_ptr, cs_base + w + d_half);
    out[base + w] = __float2bfloat16(x0 * c0 - x1 * s0);
    out[base + w + d_half] = __float2bfloat16(x1 * c1 + x0 * s1);
  } else {
    const int32_t d = rot_dim + (w - d_half);
    out[base + d] = x[base + d];
  }
}

// ---------------------------------------------------------------------------
// 4. Fused GQA Suffix Self-Attention + Exact FP32 LSE Merge
//    mask_mode:
//      0 -> full bidirectional [0, Q_len)
//      1 -> causal [0, q_idx + 1)
//      2 -> state-token-0 + bidirectional actions (q==0 -> [0, 1), q>=1 -> [0, Q_len))
// ---------------------------------------------------------------------------

template <int D>
__device__ __forceinline__ void load_head_slice_bf16(
    const __nv_bfloat16* base_ptr,
    int lane,
    float dst[D / 32]) {
  constexpr int ITEMS = D / 32;
  if ((reinterpret_cast<uintptr_t>(base_ptr) & 15u) == 0u) {
    if constexpr (ITEMS == 8) {
      unpack_bf16x8(reinterpret_cast<const uint4*>(base_ptr)[lane], dst);
    } else if constexpr (ITEMS == 4) {
      unpack_bf16x4(reinterpret_cast<const uint2*>(base_ptr)[lane], dst);
    } else {
      static_assert(ITEMS == 2, "Unsupported head dim D");
      unpack_bf16x2(reinterpret_cast<const uint32_t*>(base_ptr)[lane], dst);
    }
  } else {
    const int base_d = lane * ITEMS;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      dst[i] = __bfloat162float(base_ptr[base_d + i]);
    }
  }
}

template <int D>
__device__ __forceinline__ void store_head_slice_bf16(
    __nv_bfloat16* base_ptr,
    int lane,
    const float src[D / 32]) {
  constexpr int ITEMS = D / 32;
  if ((reinterpret_cast<uintptr_t>(base_ptr) & 15u) == 0u) {
    if constexpr (ITEMS == 8) {
      reinterpret_cast<uint4*>(base_ptr)[lane] = pack_bf16x8(src);
    } else if constexpr (ITEMS == 4) {
      reinterpret_cast<uint2*>(base_ptr)[lane] = pack_bf16x4(src);
    } else {
      static_assert(ITEMS == 2, "Unsupported head dim D");
      reinterpret_cast<uint32_t*>(base_ptr)[lane] = pack_bf16x2(src);
    }
  } else {
    const int base_d = lane * ITEMS;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      base_ptr[base_d + i] = __float2bfloat16(src[i]);
    }
  }
}

__device__ __forceinline__ int32_t resolve_suffix_k_end(int32_t q_idx, int32_t Q_len, int32_t mask_mode) {
  if (mask_mode == 1) return q_idx + 1;
  if (mask_mode == 2 && q_idx == 0) return 1;
  return Q_len;
}

template <int D>
__global__ void fused_suffix_attn_lse_merge_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_suf,
    const __nv_bfloat16* __restrict__ v_suf,
    const __nv_bfloat16* __restrict__ out_pre,
    const float* __restrict__ lse_pre,
    __nv_bfloat16* __restrict__ out,
    int32_t Q_len,
    int32_t H_q,
    int32_t H_kv,
    int32_t groups,
    int32_t mask_mode,
    float sm_scale) {
  constexpr int WARPS_PER_BLOCK = 2;
  constexpr int TILE_K = 16;
  constexpr int ITEMS = D / 32;
  constexpr int VECS_PER_ROW = D / 8;

  __shared__ __align__(16) __nv_bfloat16 smem_k[TILE_K][D];
  __shared__ __align__(16) __nv_bfloat16 smem_v[TILE_K][D];

  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t qg_base = static_cast<int32_t>(blockIdx.x) * WARPS_PER_BLOCK;
  const int32_t qg = qg_base + warp_id;
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  const int32_t b = static_cast<int32_t>(blockIdx.z);
  const int32_t total_q_per_kv = Q_len * groups;
  const bool active = (qg < total_q_per_kv);

  int32_t block_k_end = 0;
  #pragma unroll
  for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
    const int32_t qg_w = qg_base + w;
    if (qg_w < total_q_per_kv) {
      const int32_t qw = qg_w / groups;
      const int32_t ke = resolve_suffix_k_end(qw, Q_len, mask_mode);
      if (ke > block_k_end) block_k_end = ke;
    }
  }

  int32_t q_idx = 0;
  int32_t h_q = 0;
  int32_t k_end = 0;
  int64_t qh_idx = 0;
  float q_reg[ITEMS];
  float acc[ITEMS];
  #pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    q_reg[i] = 0.0f;
    acc[i] = 0.0f;
  }
  float m_prev = 0.0f;
  float l_sum = 0.0f;

  if (active) {
    q_idx = qg / groups;
    h_q = h_kv * groups + (qg % groups);
    k_end = resolve_suffix_k_end(q_idx, Q_len, mask_mode);
    qh_idx = (static_cast<int64_t>(b) * Q_len + q_idx) * H_q + h_q;
    load_head_slice_bf16<D>(q + qh_idx * D, lane, q_reg);
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      q_reg[i] *= sm_scale;
    }
  }

  const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k_suf) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(v_suf) & 15u) == 0u);
  for (int32_t k_base = 0; k_base < block_k_end; k_base += TILE_K) {
    const int32_t tile_cnt = min(TILE_K, block_k_end - k_base);
    if (kv_aligned16) {
      const int32_t total_vecs = tile_cnt * VECS_PER_ROW;
      for (int32_t v_idx = threadIdx.x; v_idx < total_vecs; v_idx += 32 * WARPS_PER_BLOCK) {
        const int32_t tk = v_idx / VECS_PER_ROW;
        const int32_t vd = v_idx % VECS_PER_ROW;
        const int64_t kv_off =
            ((static_cast<int64_t>(b) * Q_len + (k_base + tk)) * H_kv + h_kv) * D + vd * 8;
        *reinterpret_cast<uint4*>(&smem_k[tk][vd * 8]) = *reinterpret_cast<const uint4*>(k_suf + kv_off);
        *reinterpret_cast<uint4*>(&smem_v[tk][vd * 8]) = *reinterpret_cast<const uint4*>(v_suf + kv_off);
      }
    } else {
      const int32_t total_elems = tile_cnt * D;
      for (int32_t e_idx = threadIdx.x; e_idx < total_elems; e_idx += 32 * WARPS_PER_BLOCK) {
        const int32_t tk = e_idx / D;
        const int32_t ed = e_idx % D;
        const int64_t kv_off =
            ((static_cast<int64_t>(b) * Q_len + (k_base + tk)) * H_kv + h_kv) * D + ed;
        smem_k[tk][ed] = k_suf[kv_off];
        smem_v[tk][ed] = v_suf[kv_off];
      }
    }
    __syncthreads();

    if (active) {
      const int32_t warp_tile_end = min(tile_cnt, max(0, k_end - k_base));
      for (int32_t tk = 0; tk < warp_tile_end; ++tk) {
        float k_reg[ITEMS];
        float v_reg[ITEMS];
        load_head_slice_bf16<D>(smem_k[tk], lane, k_reg);
        load_head_slice_bf16<D>(smem_v[tk], lane, v_reg);

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
          dot += q_reg[i] * k_reg[i];
        }
        dot = warp_reduce_sum(dot);

        if (k_base == 0 && tk == 0) {
          m_prev = dot;
          l_sum = 1.0f;
          #pragma unroll
          for (int i = 0; i < ITEMS; ++i) {
            acc[i] = v_reg[i];
          }
        } else {
          const float m_new = fmaxf(m_prev, dot);
          const float alpha = expf(m_prev - m_new);
          const float beta = expf(dot - m_new);
          l_sum = l_sum * alpha + beta;
          m_prev = m_new;
          #pragma unroll
          for (int i = 0; i < ITEMS; ++i) {
            acc[i] = acc[i] * alpha + beta * v_reg[i];
          }
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const float inv_l = 1.0f / l_sum;
    const float lse_suf = m_prev + logf(l_sum);
    float lp = 0.0f;
    if (lane == 0) {
      lp = lse_pre[qh_idx];
    }
    lp = __shfl_sync(0xffffffffu, lp, 0);

    const float m_merge = fmaxf(lp, lse_suf);
    const float wa = expf(lp - m_merge);
    const float wb = expf(lse_suf - m_merge);
    const float inv_w = 1.0f / (wa + wb);
    const float scale_pre = wa * inv_w;
    const float scale_suf = (wb * inv_l) * inv_w;

    float pre_reg[ITEMS];
    float merged_reg[ITEMS];
    load_head_slice_bf16<D>(out_pre + qh_idx * D, lane, pre_reg);
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      merged_reg[i] = scale_pre * pre_reg[i] + scale_suf * acc[i];
    }
    store_head_slice_bf16<D>(out + qh_idx * D, lane, merged_reg);
  }
}

}  // namespace

void launch_fused_rmsnorm(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    float eps,
    bool unit_offset,
    cudaStream_t stream) {
  if (!x.is_cuda() || !x.is_contiguous() || x.scalar_type() != torch::kBFloat16 || x.dim() < 1) {
    throw std::invalid_argument("fused_rmsnorm requires contiguous CUDA bfloat16 tensor x with rank >= 1");
  }
  if (!out.is_cuda() || !out.is_contiguous() || out.scalar_type() != torch::kBFloat16 ||
      out.device() != x.device() || out.sizes() != x.sizes()) {
    throw std::invalid_argument("fused_rmsnorm out must match x in shape, dtype (bfloat16), and CUDA device");
  }
  const int32_t D = static_cast<int32_t>(x.size(-1));
  if (!weight.is_cuda() || !weight.is_contiguous() || weight.device() != x.device() ||
      weight.dim() != 1 || weight.size(0) != D ||
      (weight.scalar_type() != torch::kBFloat16 && weight.scalar_type() != torch::kFloat32)) {
    throw std::invalid_argument(
        "fused_rmsnorm weight must be contiguous 1D CUDA bfloat16 or float32 [D] on x's device");
  }
  const int64_t total = x.numel();
  if (total == 0 || D == 0) return;
  const int64_t N = total / D;

  c10::cuda::CUDAGuard guard(x.get_device());
  const auto* d_x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* d_out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (weight.scalar_type() == torch::kBFloat16) {
    const auto* d_w = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
    if (unit_offset) {
      dispatch_rmsnorm_impl<true, __nv_bfloat16>(d_x, d_w, d_out, N, D, eps, stream);
    } else {
      dispatch_rmsnorm_impl<false, __nv_bfloat16>(d_x, d_w, d_out, N, D, eps, stream);
    }
  } else {
    const float* d_w = weight.data_ptr<float>();
    if (unit_offset) {
      dispatch_rmsnorm_impl<true, float>(d_x, d_w, d_out, N, D, eps, stream);
    } else {
      dispatch_rmsnorm_impl<false, float>(d_x, d_w, d_out, N, D, eps, stream);
    }
  }
}

void launch_fused_ada_rmsnorm(
    const torch::Tensor& x,
    const torch::Tensor& mod,
    const c10::optional<torch::Tensor>& weight,
    torch::Tensor& out,
    float eps,
    int32_t scale_offset,
    int32_t shift_offset,
    cudaStream_t stream) {
  if (!x.is_cuda() || !x.is_contiguous() || x.scalar_type() != torch::kBFloat16 || x.dim() != 3) {
    throw std::invalid_argument("fused_ada_rmsnorm requires contiguous 3D CUDA bfloat16 x [B, S, D]");
  }
  if (!out.is_cuda() || !out.is_contiguous() || out.scalar_type() != torch::kBFloat16 ||
      out.device() != x.device() || out.sizes() != x.sizes()) {
    throw std::invalid_argument("fused_ada_rmsnorm out must match x in shape, dtype, and CUDA device");
  }
  const int32_t B = static_cast<int32_t>(x.size(0));
  const int32_t S = static_cast<int32_t>(x.size(1));
  const int32_t D = static_cast<int32_t>(x.size(2));
  if (!mod.is_cuda() || !mod.is_contiguous() || mod.device() != x.device() ||
      (mod.scalar_type() != torch::kBFloat16 && mod.scalar_type() != torch::kFloat32) ||
      (mod.dim() != 2 && !(mod.dim() == 3 && mod.size(1) == 1))) {
    throw std::invalid_argument(
        "fused_ada_rmsnorm mod must be contiguous CUDA bfloat16/float32 [1|B, K] or [1|B, 1, K]");
  }
  const int32_t mod_B = static_cast<int32_t>(mod.size(0));
  const int32_t mod_K = static_cast<int32_t>(mod.size(-1));
  if ((mod_B != 1 && mod_B != B) || scale_offset < 0 || shift_offset < 0 ||
      scale_offset + D > mod_K || shift_offset + D > mod_K) {
    throw std::invalid_argument("fused_ada_rmsnorm mod shape or scale/shift offsets out of range");
  }

  const bool has_w = weight.has_value() && weight->defined();
  if (has_w) {
    if (!weight->is_cuda() || !weight->is_contiguous() || weight->device() != x.device() ||
        weight->dim() != 1 || weight->size(0) != D ||
        (weight->scalar_type() != torch::kBFloat16 && weight->scalar_type() != torch::kFloat32)) {
      throw std::invalid_argument("fused_ada_rmsnorm weight must be contiguous 1D CUDA bfloat16/float32 [D]");
    }
  }
  if (B == 0 || S == 0 || D == 0) return;

  c10::cuda::CUDAGuard guard(x.get_device());
  const auto* d_x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* d_out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  const uint32_t blocks = static_cast<uint32_t>(static_cast<int64_t>(B) * S);
  const float inv_D = 1.0f / static_cast<float>(D);

  auto launch_with_mod = [&](const auto* d_mod) {
    using ModT = std::remove_const_t<std::remove_pointer_t<decltype(d_mod)>>;
    if (!has_w) {
      ada_rmsnorm_block_kernel<ModT, float, false><<<blocks, 256, 0, stream>>>(
          d_x, d_mod, nullptr, d_out, S, D, mod_B, mod_K, scale_offset, shift_offset, inv_D, eps);
    } else if (weight->scalar_type() == torch::kBFloat16) {
      const auto* d_w = reinterpret_cast<const __nv_bfloat16*>(weight->data_ptr<at::BFloat16>());
      ada_rmsnorm_block_kernel<ModT, __nv_bfloat16, true><<<blocks, 256, 0, stream>>>(
          d_x, d_mod, d_w, d_out, S, D, mod_B, mod_K, scale_offset, shift_offset, inv_D, eps);
    } else {
      const float* d_w = weight->data_ptr<float>();
      ada_rmsnorm_block_kernel<ModT, float, true><<<blocks, 256, 0, stream>>>(
          d_x, d_mod, d_w, d_out, S, D, mod_B, mod_K, scale_offset, shift_offset, inv_D, eps);
    }
  };

  if (mod.scalar_type() == torch::kBFloat16) {
    launch_with_mod(reinterpret_cast<const __nv_bfloat16*>(mod.data_ptr<at::BFloat16>()));
  } else {
    launch_with_mod(mod.data_ptr<float>());
  }
  DUORT_FUSED_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_rope_cos_sin(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& out,
    cudaStream_t stream) {
  if (!x.is_cuda() || !x.is_contiguous() || x.scalar_type() != torch::kBFloat16 || x.dim() != 4) {
    throw std::invalid_argument("fused_rope_cos_sin requires contiguous 4D CUDA bfloat16 x [B, S, H, D]");
  }
  if (!out.is_cuda() || !out.is_contiguous() || out.scalar_type() != torch::kBFloat16 ||
      out.device() != x.device() || out.sizes() != x.sizes()) {
    throw std::invalid_argument("fused_rope_cos_sin out must match x in shape, dtype, and CUDA device");
  }
  if (!cos.is_cuda() || !cos.is_contiguous() || !sin.is_cuda() || !sin.is_contiguous() ||
      cos.device() != x.device() || sin.device() != x.device() ||
      cos.sizes() != sin.sizes() || cos.scalar_type() != sin.scalar_type() ||
      (cos.scalar_type() != torch::kFloat32 && cos.scalar_type() != torch::kBFloat16) ||
      (cos.dim() != 2 && cos.dim() != 3)) {
    throw std::invalid_argument(
        "fused_rope_cos_sin cos/sin must be matching contiguous 2D or 3D CUDA float32/bfloat16 tensors");
  }

  const int32_t B = static_cast<int32_t>(x.size(0));
  const int32_t S = static_cast<int32_t>(x.size(1));
  const int32_t H = static_cast<int32_t>(x.size(2));
  const int32_t D = static_cast<int32_t>(x.size(3));
  const int32_t cs_S = static_cast<int32_t>(cos.size(cos.dim() - 2));
  const int32_t rot_dim = static_cast<int32_t>(cos.size(cos.dim() - 1));
  const int32_t cs_B = (cos.dim() == 3) ? static_cast<int32_t>(cos.size(0)) : 1;

  if (cs_S != S || (cs_B != 1 && cs_B != B) || rot_dim < 2 || (rot_dim % 2) != 0 || rot_dim > D) {
    throw std::invalid_argument("fused_rope_cos_sin incompatible cos/sin shape for x [B, S, H, D]");
  }
  if (B == 0 || S == 0 || H == 0 || D == 0) return;

  const int32_t d_half = rot_dim / 2;
  const int32_t work_per_head = D - d_half;
  const int64_t total_work = static_cast<int64_t>(B) * S * H * work_per_head;
  const uint32_t blocks = static_cast<uint32_t>((total_work + 255) / 256);
  const bool cos_batched = (cs_B > 1);

  c10::cuda::CUDAGuard guard(x.get_device());
  const auto* d_x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* d_out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (cos.scalar_type() == torch::kFloat32) {
    rope_cos_sin_kernel<float><<<blocks, 256, 0, stream>>>(
        d_x,
        cos.data_ptr<float>(),
        sin.data_ptr<float>(),
        d_out,
        total_work,
        S,
        H,
        D,
        rot_dim,
        d_half,
        work_per_head,
        cos_batched);
  } else {
    rope_cos_sin_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
        d_x,
        reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr<at::BFloat16>()),
        d_out,
        total_work,
        S,
        H,
        D,
        rot_dim,
        d_half,
        work_per_head,
        cos_batched);
  }
  DUORT_FUSED_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_suffix_attn_lse_merge(
    const torch::Tensor& q,
    const torch::Tensor& k_suf,
    const torch::Tensor& v_suf,
    const torch::Tensor& out_pre,
    const torch::Tensor& lse_pre,
    torch::Tensor& out,
    int32_t mask_mode,
    cudaStream_t stream) {
  if (!q.is_cuda() || !q.is_contiguous() || q.scalar_type() != torch::kBFloat16 || q.dim() != 4) {
    throw std::invalid_argument("fused_suffix_attn_lse_merge requires contiguous 4D CUDA bfloat16 q [B, Q, H_q, D]");
  }
  const int32_t B = static_cast<int32_t>(q.size(0));
  const int32_t Q_len = static_cast<int32_t>(q.size(1));
  const int32_t H_q = static_cast<int32_t>(q.size(2));
  const int32_t D = static_cast<int32_t>(q.size(3));

  if (!k_suf.is_cuda() || !k_suf.is_contiguous() || k_suf.scalar_type() != torch::kBFloat16 ||
      !v_suf.is_cuda() || !v_suf.is_contiguous() || v_suf.scalar_type() != torch::kBFloat16 ||
      k_suf.device() != q.device() || v_suf.device() != q.device() ||
      k_suf.dim() != 4 || v_suf.sizes() != k_suf.sizes() ||
      k_suf.size(0) != B || k_suf.size(1) != Q_len || k_suf.size(3) != D) {
    throw std::invalid_argument("fused_suffix_attn_lse_merge k_suf/v_suf must be contiguous [B, Q, H_kv, D] bfloat16");
  }
  const int32_t H_kv = static_cast<int32_t>(k_suf.size(2));
  if (H_kv < 1 || H_q < H_kv || (H_q % H_kv) != 0) {
    throw std::invalid_argument("fused_suffix_attn_lse_merge requires H_q divisible by H_kv >= 1");
  }
  if (!out_pre.is_cuda() || !out_pre.is_contiguous() || out_pre.scalar_type() != torch::kBFloat16 ||
      out_pre.device() != q.device() || out_pre.sizes() != q.sizes() ||
      !out.is_cuda() || !out.is_contiguous() || out.scalar_type() != torch::kBFloat16 ||
      out.device() != q.device() || out.sizes() != q.sizes()) {
    throw std::invalid_argument("fused_suffix_attn_lse_merge out_pre and out must match q");
  }
  if (!lse_pre.is_cuda() || !lse_pre.is_contiguous() || lse_pre.scalar_type() != torch::kFloat32 ||
      lse_pre.device() != q.device() || lse_pre.dim() != 3 ||
      lse_pre.size(0) != B || lse_pre.size(1) != Q_len || lse_pre.size(2) != H_q) {
    throw std::invalid_argument("fused_suffix_attn_lse_merge lse_pre must be contiguous float32 [B, Q, H_q]");
  }
  if (mask_mode < 0 || mask_mode > 2) {
    throw std::invalid_argument("fused_suffix_attn_lse_merge mask_mode must be 0, 1, or 2");
  }
  if (D != 64 && D != 128 && D != 256) {
    throw std::invalid_argument("fused_suffix_attn_lse_merge requires head_dim in {64, 128, 256}");
  }
  if (B == 0 || Q_len == 0) return;

  c10::cuda::CUDAGuard guard(q.get_device());
  const int32_t groups = H_q / H_kv;
  const int32_t total_q_per_kv = Q_len * groups;
  const dim3 grid(static_cast<uint32_t>((total_q_per_kv + 1) / 2), static_cast<uint32_t>(H_kv), static_cast<uint32_t>(B));
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));

  const auto* d_q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
  const auto* d_k = reinterpret_cast<const __nv_bfloat16*>(k_suf.data_ptr<at::BFloat16>());
  const auto* d_v = reinterpret_cast<const __nv_bfloat16*>(v_suf.data_ptr<at::BFloat16>());
  const auto* d_op = reinterpret_cast<const __nv_bfloat16*>(out_pre.data_ptr<at::BFloat16>());
  const float* d_lp = lse_pre.data_ptr<float>();
  auto* d_out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (D == 64) {
    fused_suffix_attn_lse_merge_kernel<64><<<grid, 64, 0, stream>>>(
        d_q, d_k, d_v, d_op, d_lp, d_out, Q_len, H_q, H_kv, groups, mask_mode, sm_scale);
  } else if (D == 128) {
    fused_suffix_attn_lse_merge_kernel<128><<<grid, 64, 0, stream>>>(
        d_q, d_k, d_v, d_op, d_lp, d_out, Q_len, H_q, H_kv, groups, mask_mode, sm_scale);
  } else {
    fused_suffix_attn_lse_merge_kernel<256><<<grid, 64, 0, stream>>>(
        d_q, d_k, d_v, d_op, d_lp, d_out, Q_len, H_q, H_kv, groups, mask_mode, sm_scale);
  }
  DUORT_FUSED_CUDA_CHECK(cudaGetLastError());
}

}  // namespace duort
