// ============================================================================
// Tortoise — Muse Glimmer 1.5 (dense 30B, NVFP4) Blackwell CUDA kernels (sm_121/120)
// ============================================================================
// Separate translation unit linked alongside cuda/kernels.cu into libqwen4_kernels.a.
// Implements:
//   1. NVFP4 embedding row gather + dequant + weightless RMSNorm
//   2. Gemma-style RMSNorm variants (weight pre-folded to f32 "effective" weight) and
//      fused post-norm + residual add + next pre-norm
//   3. Q/K weightless per-head RMSNorm (+ q * qk_scale_factor) + rotate_half RoPE (local layers)
//   4. Tensor-core GQA-16 flash attention (causal + sliding window, ring-buffer KV cache,
//      split-K for decode/verify) with fused sigmoid output gate
//   5. SwiGLU on a fused [gate | up] projection, logit softcap

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

extern "C" cudaStream_t tortoise_get_stream();

#define MUSE_HD 128

__device__ __forceinline__ float muse_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float muse_fp8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return (float)v;
}

__device__ __forceinline__ float2 muse_fp4x2_to_float2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return __half22float2(__half2(h2));
}

__device__ __forceinline__ float muse_bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// Block-wide sum for blockDim.x == 256.
__device__ __forceinline__ float muse_block_sum_256(float v, float* s_red) {
    v = muse_warp_sum(v);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    float r = (lane < 8) ? s_red[lane] : 0.0f;
    if (wid == 0) {
        r = muse_warp_sum(r);
        if (lane == 0) s_red[8] = r;
    }
    __syncthreads();
    float out = s_red[8];
    __syncthreads();
    return out;
}

// ----------------------------------------------------------------------------
// 1. Embedding: gather NVFP4 rows -> bf16 (raw, optional) and weightless RMSNorm (normed)
// ----------------------------------------------------------------------------
__global__ void muse_embed_nvfp4_kernel(
    const int32_t* __restrict__ ids,
    const uint8_t* __restrict__ w_fp4,      // [V, H/2]
    const uint8_t* __restrict__ w_sc,       // [V, H/16] e4m3
    const float* __restrict__ w_row_scale,  // [V]
    __nv_bfloat16* __restrict__ out_raw,    // [T, H] (nullable)
    __nv_bfloat16* __restrict__ out_norm,   // [T, H] (nullable)
    int H, float eps
) {
    __shared__ float s_red[9];
    int t = blockIdx.x;
    int64_t tok = ids[t];
    const uint8_t* wr = w_fp4 + tok * (int64_t)(H / 2);
    const uint8_t* sr = w_sc + tok * (int64_t)(H / 16);
    float rs = w_row_scale[tok];
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>((out_raw ? out_raw : out_norm) + (size_t)t * H);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float sc = muse_fp8_to_f32(sr[i >> 3]) * rs;
        float2 v = muse_fp4x2_to_float2(wr[i]);
        __nv_bfloat162 b = __floats2bfloat162_rn(v.x * sc, v.y * sc);
        dst[i] = b;
        float2 f = __bfloat1622float2(b);
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
    if (!out_norm) return;
    ss = muse_block_sum_256(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps);
    __nv_bfloat162* on = reinterpret_cast<__nv_bfloat162*>(out_norm + (size_t)t * H);
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(dst[i]);
        on[i] = __floats2bfloat162_rn(f.x * inv, f.y * inv);
    }
}

// ----------------------------------------------------------------------------
// 2. RMSNorm with f32 effective weight (Gemma (1+w) folded on host), and fused
//    out = x + norm(y) ; h = norm2(out)
// ----------------------------------------------------------------------------
__global__ void muse_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int H, float eps
) {
    __shared__ float s_red[9];
    int t = blockIdx.x;
    const __nv_bfloat162* xr = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)t * H);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
    ss = muse_block_sum_256(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps);
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * H);
    const float2* w2 = reinterpret_cast<const float2*>(w);
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        float2 ww = w2[i];
        o[i] = __floats2bfloat162_rn(f.x * inv * ww.x, f.y * inv * ww.y);
    }
}

// resid[t] = bf16(resid[t] + bf16(norm(y[t]) * w1)); h[t] = bf16(norm(resid[t]) * w2) (if h)
__global__ void muse_norm_add_norm_kernel(
    __nv_bfloat16* __restrict__ resid,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ w1, float eps1,
    const float* __restrict__ w2, float eps2, __nv_bfloat16* __restrict__ h, int H
) {
    __shared__ float s_red[9];
    int t = blockIdx.x;
    const __nv_bfloat162* yr = reinterpret_cast<const __nv_bfloat162*>(y + (size_t)t * H);
    __nv_bfloat162* xr = reinterpret_cast<__nv_bfloat162*>(resid + (size_t)t * H);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(yr[i]);
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
    ss = muse_block_sum_256(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps1);
    const float2* w12 = reinterpret_cast<const float2*>(w1);
    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(yr[i]);
        float2 ww = w12[i];
        float a = muse_bf16_round(f.x * inv * ww.x);
        float b = muse_bf16_round(f.y * inv * ww.y);
        float2 r = __bfloat1622float2(xr[i]);
        __nv_bfloat162 nr = __floats2bfloat162_rn(r.x + a, r.y + b);
        xr[i] = nr;
        float2 nf = __bfloat1622float2(nr);
        ss2 = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss2));
    }
    if (!h) return;
    ss2 = muse_block_sum_256(ss2, s_red);
    float inv2 = rsqrtf(ss2 / (float)H + eps2);
    const float2* w22 = reinterpret_cast<const float2*>(w2);
    __nv_bfloat162* hr = reinterpret_cast<__nv_bfloat162*>(h + (size_t)t * H);
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        float2 ww = w22[i];
        hr[i] = __floats2bfloat162_rn(f.x * inv2 * ww.x, f.y * inv2 * ww.y);
    }
}


// Fast register-resident RMSNorm variants: 1024 threads per row, H/2 <= 4096 bf16 pairs.
#define MN_T 1024
#define MN_V 4
__device__ __forceinline__ float muse_block_sum_1024(float v, float* s_red) {
    v = muse_warp_sum(v);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    float r = s_red[lane];
    r = muse_warp_sum(r);
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(MN_T) muse_rmsnorm_fast_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int H, float eps
) {
    __shared__ float s_red[32];
    int t = blockIdx.x;
    int H2 = H / 2;
    const __nv_bfloat162* xr = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)t * H);
    float2 v[MN_V];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V; ++k) {
        int i = threadIdx.x + k * MN_T;
        v[k] = i < H2 ? __bfloat1622float2(xr[i]) : make_float2(0.f, 0.f);
        ss = fmaf(v[k].x, v[k].x, fmaf(v[k].y, v[k].y, ss));
    }
    ss = muse_block_sum_1024(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps);
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * H);
    const float2* w2 = reinterpret_cast<const float2*>(w);
    #pragma unroll
    for (int k = 0; k < MN_V; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H2) {
            float2 ww = w2[i];
            o[i] = __floats2bfloat162_rn(v[k].x * inv * ww.x, v[k].y * inv * ww.y);
        }
    }
}

__global__ void __launch_bounds__(MN_T) muse_norm_add_norm_fast_kernel(
    __nv_bfloat16* __restrict__ resid,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ w1, float eps1,
    const float* __restrict__ w2, float eps2, __nv_bfloat16* __restrict__ h, int H
) {
    __shared__ float s_red[32];
    int t = blockIdx.x;
    int H2 = H / 2;
    const __nv_bfloat162* yr = reinterpret_cast<const __nv_bfloat162*>(y + (size_t)t * H);
    __nv_bfloat162* xr = reinterpret_cast<__nv_bfloat162*>(resid + (size_t)t * H);
    float2 v[MN_V], r[MN_V];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V; ++k) {
        int i = threadIdx.x + k * MN_T;
        bool ok = i < H2;
        v[k] = ok ? __bfloat1622float2(yr[i]) : make_float2(0.f, 0.f);
        r[k] = ok ? __bfloat1622float2(xr[i]) : make_float2(0.f, 0.f);
        ss = fmaf(v[k].x, v[k].x, fmaf(v[k].y, v[k].y, ss));
    }
    ss = muse_block_sum_1024(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps1);
    const float2* w12 = reinterpret_cast<const float2*>(w1);
    float ss2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H2) {
            float2 ww = w12[i];
            float a = muse_bf16_round(v[k].x * inv * ww.x);
            float b = muse_bf16_round(v[k].y * inv * ww.y);
            __nv_bfloat162 nr = __floats2bfloat162_rn(r[k].x + a, r[k].y + b);
            xr[i] = nr;
            r[k] = __bfloat1622float2(nr);
            ss2 = fmaf(r[k].x, r[k].x, fmaf(r[k].y, r[k].y, ss2));
        }
    }
    if (!h) return;
    ss2 = muse_block_sum_1024(ss2, s_red);
    float inv2 = rsqrtf(ss2 / (float)H + eps2);
    const float2* w22 = reinterpret_cast<const float2*>(w2);
    __nv_bfloat162* hr = reinterpret_cast<__nv_bfloat162*>(h + (size_t)t * H);
    #pragma unroll
    for (int k = 0; k < MN_V; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H2) {
            float2 ww = w22[i];
            hr[i] = __floats2bfloat162_rn(r[k].x * inv2 * ww.x, r[k].y * inv2 * ww.y);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Q/K prep: qkvg [T, ld] with q at 0, k at nq*128, v at (nq+nkv)*128.
//    q_out [T, nq, 128], k_new/v_new [T, nkv, 128].
//    One warp per (t, unit): units [0,nq) q heads, [nq, nq+nkv) k heads, then v heads.
//    positions: pos[t] = p0 + t (or d_pos[t] if d_pos).
// ----------------------------------------------------------------------------
__global__ void muse_qk_prep_kernel(
    const __nv_bfloat16* __restrict__ qkvg, int ld,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_new, __nv_bfloat16* __restrict__ v_new,
    int T, int nq, int nkv, int p0, const int* __restrict__ d_p0, const float* __restrict__ inv_freq /* [64] or null => NoPE */,
    float q_scale, float eps
) {
    if (d_p0) p0 = *d_p0;
    int units = nq + 2 * nkv;
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= T * units) return;
    int t = gw / units;
    int u = gw % units;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* src = qkvg + (size_t)t * ld + (size_t)u * MUSE_HD;
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = __bfloat162float(src[lane + 32 * k]);
    if (u >= nq + nkv) {
        __nv_bfloat16* dst = v_new + ((size_t)t * nkv + (u - nq - nkv)) * MUSE_HD;
        #pragma unroll
        for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = __float2bfloat16(v[k]);
        return;
    }
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(v[k], v[k], ss);
    ss = muse_warp_sum(ss);
    float inv = rsqrtf(ss / 128.0f + eps);
    bool is_q = u < nq;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x = muse_bf16_round(v[k] * inv);
        if (is_q) x = muse_bf16_round(x * q_scale);
        v[k] = x;
    }
    if (inv_freq) {
        int pos = p0 + t;
        // pairs (d, d+64): (v0, v2) with d=lane, (v1, v3) with d=lane+32
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float ang = __fmul_rn((float)pos, inv_freq[lane + 32 * k]);
            double s, c;
            sincos((double)ang, &s, &c);
            float cf = muse_bf16_round((float)c), sf = muse_bf16_round((float)s);
            float a = v[k], b = v[k + 2];
            float na = muse_bf16_round(a * cf) - muse_bf16_round(b * sf);
            float nb = muse_bf16_round(b * cf) + muse_bf16_round(a * sf);
            v[k] = na;
            v[k + 2] = nb;
        }
    }
    __nv_bfloat16* dst = is_q ? (q_out + ((size_t)t * nq + u) * MUSE_HD)
                              : (k_new + ((size_t)t * nkv + (u - nq)) * MUSE_HD);
    #pragma unroll
    for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = __float2bfloat16(v[k]);
}

// Batched decode Q/K prep: 1 token per batch item b in [0, B), position d_pos[b].
__global__ void muse_qk_prep_batched_kernel(
    const __nv_bfloat16* __restrict__ qkvg, int ld,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_new, __nv_bfloat16* __restrict__ v_new,
    int B, int nq, int nkv, const int* __restrict__ d_pos, const float* __restrict__ inv_freq,
    float q_scale, float eps
) {
    int units = nq + 2 * nkv;
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= B * units) return;
    int b = gw / units;
    int u = gw % units;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* src = qkvg + (size_t)b * ld + (size_t)u * MUSE_HD;
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = __bfloat162float(src[lane + 32 * k]);
    if (u >= nq + nkv) {
        __nv_bfloat16* dst = v_new + ((size_t)b * nkv + (u - nq - nkv)) * MUSE_HD;
        #pragma unroll
        for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = __float2bfloat16(v[k]);
        return;
    }
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(v[k], v[k], ss);
    ss = muse_warp_sum(ss);
    float inv = rsqrtf(ss / 128.0f + eps);
    bool is_q = u < nq;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x = muse_bf16_round(v[k] * inv);
        if (is_q) x = muse_bf16_round(x * q_scale);
        v[k] = x;
    }
    if (inv_freq) {
        int pos = d_pos[b];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float ang = __fmul_rn((float)pos, inv_freq[lane + 32 * k]);
            double s, c;
            sincos((double)ang, &s, &c);
            float cf = muse_bf16_round((float)c), sf = muse_bf16_round((float)s);
            float a = v[k], bv = v[k + 2];
            v[k] = muse_bf16_round(a * cf) - muse_bf16_round(bv * sf);
            v[k + 2] = muse_bf16_round(bv * cf) + muse_bf16_round(a * sf);
        }
    }
    __nv_bfloat16* dst = is_q ? (q_out + ((size_t)b * nq + u) * MUSE_HD)
                              : (k_new + ((size_t)b * nkv + (u - nq)) * MUSE_HD);
    #pragma unroll
    for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = __float2bfloat16(v[k]);
}


// DFlash2 drafter Q/K: Qwen3 RMSNorm with weight (per head) + rotate_half RoPE at positions p0 + t.
// x: [T, row_stride] bf16 with heads at offset head*128. One warp per (t, head).
__global__ void muse_df_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int T, int heads, int row_stride,
    int p0, const int* __restrict__ d_p0, const float* __restrict__ inv_freq, float eps
) {
    if (d_p0) p0 = *d_p0;
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= T * heads) return;
    int t = gw / heads, hd = gw % heads;
    int lane = threadIdx.x & 31;
    __nv_bfloat16* row = x + (size_t)t * row_stride + (size_t)hd * MUSE_HD;
    float v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] = __bfloat162float(row[lane + 32 * k]); ss = fmaf(v[k], v[k], ss); }
    ss = muse_warp_sum(ss);
    float inv = rsqrtf(ss / 128.0f + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = muse_bf16_round(muse_bf16_round(v[k] * inv) * __bfloat162float(w[lane + 32 * k]));
    int pos = p0 + t;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float ang = __fmul_rn((float)pos, inv_freq[lane + 32 * k]);
        double sd, cd;
        sincos((double)ang, &sd, &cd);
        float cf = muse_bf16_round((float)cd), sf = muse_bf16_round((float)sd);
        float a = v[k], b = v[k + 2];
        v[k] = muse_bf16_round(a * cf) - muse_bf16_round(b * sf);
        v[k + 2] = muse_bf16_round(b * cf) + muse_bf16_round(a * sf);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) row[lane + 32 * k] = __float2bfloat16(v[k]);
}

// Ring write of [T, row] K/V into cache [cap, row] at slot (p0 + t) % cap (last `cap` rows only).
// Store new K/V rows [T, nkv*128] into a ring cache [cap, nkv*128] at slot (p0+t) % cap.
// Only the last `cap` tokens are written (earlier ones would be overwritten anyway).
__global__ void muse_kv_store_kernel(
    const __nv_bfloat16* __restrict__ k_new, const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache,
    int T, int row_elems, int p0, const int* __restrict__ d_p0, int cap
) {
    if (d_p0) p0 = *d_p0;
    int t0 = T > cap ? T - cap : 0;
    int n_rows = T - t0;
    int vec_per_row = row_elems / 8;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * vec_per_row) return;
    int t = t0 + idx / vec_per_row;
    int c = idx % vec_per_row;
    int64_t slot = (int64_t)((p0 + t) % cap);
    reinterpret_cast<uint4*>(k_cache + slot * row_elems)[c] = reinterpret_cast<const uint4*>(k_new + (size_t)t * row_elems)[c];
    reinterpret_cast<uint4*>(v_cache + slot * row_elems)[c] = reinterpret_cast<const uint4*>(v_new + (size_t)t * row_elems)[c];
}

// Batched decode KV store: 1 token per batch item b -> k_ptrs[b][d_pos[b] % cap].
__global__ void muse_kv_store_batched_kernel(
    const __nv_bfloat16* __restrict__ k_new, const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* const* __restrict__ k_ptrs, __nv_bfloat16* const* __restrict__ v_ptrs,
    int B, int row_elems, const int* __restrict__ d_pos, int cap
) {
    int vec_per_row = row_elems / 8;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * vec_per_row) return;
    int b = idx / vec_per_row;
    int c = idx % vec_per_row;
    int64_t slot = (int64_t)(d_pos[b] % cap);
    reinterpret_cast<uint4*>(k_ptrs[b] + slot * row_elems)[c] = reinterpret_cast<const uint4*>(k_new + (size_t)b * row_elems)[c];
    reinterpret_cast<uint4*>(v_ptrs[b] + slot * row_elems)[c] = reinterpret_cast<const uint4*>(v_new + (size_t)b * row_elems)[c];
}

// ----------------------------------------------------------------------------
// 4. Tensor-core GQA flash attention (head_dim 128, group = nq / nkv = 16 rows per token)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void muse_mma_bf16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t muse_pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

#define ATT_ROWS 64
#define ATT_KT 64
#define ATT_PAD 136  // smem row stride (elements) -> conflict-free ldmatrix

// Grid: x = kv head, y = row tile (64 rows = 4 tokens x 16 heads), z = split.
// Block: 128 threads (4 warps x 16 rows).
__global__ void __launch_bounds__(128) muse_attn_kernel(
    const __nv_bfloat16* __restrict__ q,        // [T, nq, 128]
    const __nv_bfloat16* __restrict__ k_cache,  // [cap, nkv, 128]
    const __nv_bfloat16* __restrict__ v_cache,
    int cap,
    const __nv_bfloat16* __restrict__ k_new,    // [T, nkv, 128]
    const __nv_bfloat16* __restrict__ v_new,
    int T, int p0, const int* __restrict__ d_p0, int window, int nq, int nkv, float scale_log2,
    int n_split,
    float* __restrict__ part_o,    // [n_split, T, nq, 128]
    float* __restrict__ part_ml,   // [n_split, T, nq, 2]
    __nv_bfloat16* __restrict__ out,           // [T, nq, 128] (n_split == 1)
    const __nv_bfloat16* __restrict__ gate, int gate_ld  // gate[t * gate_ld + h*128 + d]
) {
    __shared__ __align__(16) __nv_bfloat16 Ks[ATT_KT * ATT_PAD];
    __shared__ __align__(16) __nv_bfloat16 Vs[ATT_KT * ATT_PAD];

    if (d_p0) p0 = *d_p0;
    const int g = blockIdx.x;
    const int group = nq / nkv;           // 16
    const int rows_total = T * group;
    const int tile = blockIdx.y;
    const int split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, cid = lane & 3;
    const int kv_stride = nkv * MUSE_HD;

    // token range of this tile
    const int r_first = tile * ATT_ROWS;
    const int t_lo = r_first / group;
    const int t_hi = min(T - 1, (r_first + ATT_ROWS - 1) / group);
    const int qp_lo = p0 + t_lo, qp_hi = p0 + t_hi;
    const int kmin = window > 0 ? max(0, qp_lo - window + 1) : 0;
    const int kmax = qp_hi + 1;
    const int n_tiles = (kmax - kmin + ATT_KT - 1) / ATT_KT;
    const int per = (n_tiles + n_split - 1) / n_split;
    const int kt_begin = split * per;
    const int kt_end = min(n_tiles, kt_begin + per);

    // this thread's two rows
    int rowA = r_first + warp * 16 + gid;
    int rowB = rowA + 8;
    bool validA = rowA < rows_total, validB = rowB < rows_total;
    int tA = validA ? rowA / group : 0, tB = validB ? rowB / group : 0;
    int hA = g * group + (validA ? rowA % group : 0);
    int hB = g * group + (validB ? rowB % group : 0);
    int qpA = p0 + tA, qpB = p0 + tB;

    // Q fragments: 8 k-steps x 4 regs
    uint32_t qa[8][4];
    {
        const uint32_t* qA = reinterpret_cast<const uint32_t*>(q + ((size_t)tA * nq + hA) * MUSE_HD);
        const uint32_t* qB = reinterpret_cast<const uint32_t*>(q + ((size_t)tB * nq + hB) * MUSE_HD);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa[ks][0] = validA ? qA[ks * 8 + cid] : 0u;
            qa[ks][1] = validB ? qB[ks * 8 + cid] : 0u;
            qa[ks][2] = validA ? qA[ks * 8 + 4 + cid] : 0u;
            qa[ks][3] = validB ? qB[ks * 8 + 4 + cid] : 0u;
        }
    }

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int kbase = kmin + kt * ATT_KT;
        __syncthreads();
        // load 64 keys x 128 dims of K and V (16 uint4 per row) -> 1024 uint4 each, 8 per thread
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = threadIdx.x + it * 128;
            int r = idx >> 4, c = idx & 15;
            int kp = kbase + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp < kmax) {
                const __nv_bfloat16 *kr, *vr;
                if (kp < p0) {
                    int64_t slot = (int64_t)(kp % cap);
                    kr = k_cache + slot * kv_stride + g * MUSE_HD;
                    vr = v_cache + slot * kv_stride + g * MUSE_HD;
                } else {
                    kr = k_new + (size_t)(kp - p0) * kv_stride + g * MUSE_HD;
                    vr = v_new + (size_t)(kp - p0) * kv_stride + g * MUSE_HD;
                }
                kv = reinterpret_cast<const uint4*>(kr)[c];
                vv = reinterpret_cast<const uint4*>(vr)[c];
            }
            *reinterpret_cast<uint4*>(&Ks[r * ATT_PAD + c * 8]) = kv;
            *reinterpret_cast<uint4*>(&Vs[r * ATT_PAD + c * 8]) = vv;
        }
        __syncthreads();

        // S = Q K^T : 16 rows x 64 keys per warp
        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            const __nv_bfloat16* krow = &Ks[(nt * 8 + gid) * ATT_PAD];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + ks * 16 + 2 * cid);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + ks * 16 + 8 + 2 * cid);
                muse_mma_bf16(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            }
        }

        // mask + scale + online softmax (log2 domain)
        float tmA = -INFINITY, tmB = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                int kp = kbase + nt * 8 + 2 * cid + e;
                bool okA = validA && kp < kmax && kp <= qpA && (window <= 0 || qpA - kp < window);
                bool okB = validB && kp < kmax && kp <= qpB && (window <= 0 || qpB - kp < window);
                float va = okA ? s[nt][e] * scale_log2 : -INFINITY;
                float vb = okB ? s[nt][2 + e] * scale_log2 : -INFINITY;
                s[nt][e] = va;
                s[nt][2 + e] = vb;
                tmA = fmaxf(tmA, va);
                tmB = fmaxf(tmB, vb);
            }
        }
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 1));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 2));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 1));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 2));
        float nmA = fmaxf(mA, tmA), nmB = fmaxf(mB, tmB);
        float alA = (nmA == -INFINITY) ? 1.0f : exp2f(mA - nmA);
        float alB = (nmB == -INFINITY) ? 1.0f : exp2f(mB - nmB);
        float sumA = 0.0f, sumB = 0.0f;
        uint32_t pa[4][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p0a = (nmA == -INFINITY) ? 0.0f : exp2f(s[nt][0] - nmA);
            float p1a = (nmA == -INFINITY) ? 0.0f : exp2f(s[nt][1] - nmA);
            float p0b = (nmB == -INFINITY) ? 0.0f : exp2f(s[nt][2] - nmB);
            float p1b = (nmB == -INFINITY) ? 0.0f : exp2f(s[nt][3] - nmB);
            sumA += p0a + p1a;
            sumB += p0b + p1b;
            int ks = nt >> 1;
            if ((nt & 1) == 0) {
                pa[ks][0] = muse_pack_bf16(p0a, p1a);
                pa[ks][1] = muse_pack_bf16(p0b, p1b);
            } else {
                pa[ks][2] = muse_pack_bf16(p0a, p1a);
                pa[ks][3] = muse_pack_bf16(p0b, p1b);
            }
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;
        mA = nmA;
        mB = nmB;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= alA; o[dt][1] *= alA;
            o[dt][2] *= alB; o[dt][3] *= alB;
        }

        // O += P V
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const __nv_bfloat16* vbase = &Vs[(ks * 16 + (lane & 15)) * ATT_PAD];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b0, b1;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(vbase + dt * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                muse_mma_bf16(o[dt], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
            }
        }
    }

    // reduce l across the quad
    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);

    if (n_split == 1) {
        float invA = lA > 0.0f ? 1.0f / lA : 0.0f;
        float invB = lB > 0.0f ? 1.0f / lB : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)tA * gate_ld + hA * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                float a0 = muse_bf16_round(o[dt][0] * invA), a1 = muse_bf16_round(o[dt][1] * invA);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tA * nq + hA) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
            if (validB) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)tB * gate_ld + hB * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                float a0 = muse_bf16_round(o[dt][2] * invB), a1 = muse_bf16_round(o[dt][3] * invB);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tB * nq + hB) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
        }
    } else {
        size_t baseA = (((size_t)split * T + tA) * nq + hA);
        size_t baseB = (((size_t)split * T + tB) * nq + hB);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) *reinterpret_cast<float2*>(part_o + baseA * MUSE_HD + d) = make_float2(o[dt][0], o[dt][1]);
            if (validB) *reinterpret_cast<float2*>(part_o + baseB * MUSE_HD + d) = make_float2(o[dt][2], o[dt][3]);
        }
        if (cid == 0) {
            if (validA) *reinterpret_cast<float2*>(part_ml + baseA * 2) = make_float2(mA, lA);
            if (validB) *reinterpret_cast<float2*>(part_ml + baseB * 2) = make_float2(mB, lB);
        }
    }
}

// Batched decode tensor-core GQA flash attention (1 token per active slot b in [0, B)).
// Grid: x = kv head, y = batch item b, z = split. Block: 128 threads (4 warps load K/V; warp 0 computes 16 Q heads).
__global__ void __launch_bounds__(128) muse_attn_batched_kernel(
    const __nv_bfloat16* __restrict__ q,                    // [B, nq, 128]
    const __nv_bfloat16* const* __restrict__ k_ptrs,        // [B] -> [cap, nkv, 128]
    const __nv_bfloat16* const* __restrict__ v_ptrs,
    int cap,
    const __nv_bfloat16* __restrict__ k_new,                // [B, nkv, 128]
    const __nv_bfloat16* __restrict__ v_new,
    int B, const int* __restrict__ d_pos, int window, int nq, int nkv, float scale_log2,
    int n_split,
    float* __restrict__ part_o,                             // [n_split, B, nq, 128]
    float* __restrict__ part_ml,                            // [n_split, B, nq, 2]
    __nv_bfloat16* __restrict__ out,                        // [B, nq, 128] (n_split == 1)
    const __nv_bfloat16* __restrict__ gate, int gate_ld
) {
    __shared__ __align__(16) __nv_bfloat16 Ks[ATT_KT * ATT_PAD];
    __shared__ __align__(16) __nv_bfloat16 Vs[ATT_KT * ATT_PAD];

    const int g = blockIdx.x;
    const int b = blockIdx.y;
    const int split = blockIdx.z;
    const int p0 = d_pos[b];
    const __nv_bfloat16* k_cache = k_ptrs[b];
    const __nv_bfloat16* v_cache = v_ptrs[b];

    const int group = nq / nkv;  // 16
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, cid = lane & 3;
    const int kv_stride = nkv * MUSE_HD;

    const int kmin = window > 0 ? max(0, p0 - window + 1) : 0;
    const int kmax = p0 + 1;
    const int n_tiles = (kmax - kmin + ATT_KT - 1) / ATT_KT;
    const int per = (n_tiles + n_split - 1) / n_split;
    const int kt_begin = split * per;
    const int kt_end = min(n_tiles, kt_begin + per);

    bool validA = (warp == 0) && (gid < group);
    bool validB = (warp == 0) && (gid + 8 < group);
    int hA = g * group + (validA ? gid : 0);
    int hB = g * group + (validB ? gid + 8 : 0);

    uint32_t qa[8][4];
    {
        const uint32_t* qA = reinterpret_cast<const uint32_t*>(q + ((size_t)b * nq + hA) * MUSE_HD);
        const uint32_t* qB = reinterpret_cast<const uint32_t*>(q + ((size_t)b * nq + hB) * MUSE_HD);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa[ks][0] = validA ? qA[ks * 8 + cid] : 0u;
            qa[ks][1] = validB ? qB[ks * 8 + cid] : 0u;
            qa[ks][2] = validA ? qA[ks * 8 + 4 + cid] : 0u;
            qa[ks][3] = validB ? qB[ks * 8 + 4 + cid] : 0u;
        }
    }

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int kbase = kmin + kt * ATT_KT;
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = threadIdx.x + it * 128;
            int r = idx >> 4, c = idx & 15;
            int kp = kbase + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp < kmax) {
                const __nv_bfloat16 *kr, *vr;
                if (kp < p0) {
                    int64_t slot = (int64_t)(kp % cap);
                    kr = k_cache + slot * kv_stride + g * MUSE_HD;
                    vr = v_cache + slot * kv_stride + g * MUSE_HD;
                } else {
                    kr = k_new + (size_t)b * kv_stride + g * MUSE_HD;
                    vr = v_new + (size_t)b * kv_stride + g * MUSE_HD;
                }
                kv = reinterpret_cast<const uint4*>(kr)[c];
                vv = reinterpret_cast<const uint4*>(vr)[c];
            }
            *reinterpret_cast<uint4*>(&Ks[r * ATT_PAD + c * 8]) = kv;
            *reinterpret_cast<uint4*>(&Vs[r * ATT_PAD + c * 8]) = vv;
        }
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            const __nv_bfloat16* krow = &Ks[(nt * 8 + gid) * ATT_PAD];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + ks * 16 + 2 * cid);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + ks * 16 + 8 + 2 * cid);
                muse_mma_bf16(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            }
        }

        float tmA = -INFINITY, tmB = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                int kp = kbase + nt * 8 + 2 * cid + e;
                bool okA = validA && kp < kmax && kp <= p0 && (window <= 0 || p0 - kp < window);
                bool okB = validB && kp < kmax && kp <= p0 && (window <= 0 || p0 - kp < window);
                float va = okA ? s[nt][e] * scale_log2 : -INFINITY;
                float vb = okB ? s[nt][2 + e] * scale_log2 : -INFINITY;
                s[nt][e] = va;
                s[nt][2 + e] = vb;
                tmA = fmaxf(tmA, va);
                tmB = fmaxf(tmB, vb);
            }
        }
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 1));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 2));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 1));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 2));
        float nmA = fmaxf(mA, tmA), nmB = fmaxf(mB, tmB);
        float alA = (nmA == -INFINITY) ? 1.0f : exp2f(mA - nmA);
        float alB = (nmB == -INFINITY) ? 1.0f : exp2f(mB - nmB);
        float sumA = 0.0f, sumB = 0.0f;
        uint32_t pa[4][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p0a = (nmA == -INFINITY) ? 0.0f : exp2f(s[nt][0] - nmA);
            float p1a = (nmA == -INFINITY) ? 0.0f : exp2f(s[nt][1] - nmA);
            float p0b = (nmB == -INFINITY) ? 0.0f : exp2f(s[nt][2] - nmB);
            float p1b = (nmB == -INFINITY) ? 0.0f : exp2f(s[nt][3] - nmB);
            sumA += p0a + p1a;
            sumB += p0b + p1b;
            int ks = nt >> 1;
            if ((nt & 1) == 0) {
                pa[ks][0] = muse_pack_bf16(p0a, p1a);
                pa[ks][1] = muse_pack_bf16(p0b, p1b);
            } else {
                pa[ks][2] = muse_pack_bf16(p0a, p1a);
                pa[ks][3] = muse_pack_bf16(p0b, p1b);
            }
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;
        mA = nmA;
        mB = nmB;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= alA; o[dt][1] *= alA;
            o[dt][2] *= alB; o[dt][3] *= alB;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const __nv_bfloat16* vbase = &Vs[(ks * 16 + (lane & 15)) * ATT_PAD];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b0, b1;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(vbase + dt * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                muse_mma_bf16(o[dt], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
            }
        }
    }

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);

    if (n_split == 1) {
        float invA = lA > 0.0f ? 1.0f / lA : 0.0f;
        float invB = lB > 0.0f ? 1.0f / lB : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)b * gate_ld + hA * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                float a0 = muse_bf16_round(o[dt][0] * invA), a1 = muse_bf16_round(o[dt][1] * invA);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)b * nq + hA) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
            if (validB) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)b * gate_ld + hB * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                float a0 = muse_bf16_round(o[dt][2] * invB), a1 = muse_bf16_round(o[dt][3] * invB);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)b * nq + hB) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
        }
    } else {
        size_t baseA = (((size_t)split * B + b) * nq + hA);
        size_t baseB = (((size_t)split * B + b) * nq + hB);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) *reinterpret_cast<float2*>(part_o + baseA * MUSE_HD + d) = make_float2(o[dt][0], o[dt][1]);
            if (validB) *reinterpret_cast<float2*>(part_o + baseB * MUSE_HD + d) = make_float2(o[dt][2], o[dt][3]);
        }
        if (cid == 0) {
            if (validA) *reinterpret_cast<float2*>(part_ml + baseA * 2) = make_float2(mA, lA);
            if (validB) *reinterpret_cast<float2*>(part_ml + baseB * 2) = make_float2(mB, lB);
        }
    }
}

// Merge split-K partials + sigmoid gate. Grid: T * nq blocks, 128 threads (one per dim).
__global__ void muse_attn_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    int n_split, int T, int nq,
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate, int gate_ld
) {
    int th = blockIdx.x;  // t * nq + h
    int t = th / nq, h = th % nq;
    int d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < n_split; ++s) M = fmaxf(M, part_ml[((size_t)s * T * nq + th) * 2]);
    float L = 0.0f, acc = 0.0f;
    if (M != -INFINITY) {
        for (int s = 0; s < n_split; ++s) {
            float m = part_ml[((size_t)s * T * nq + th) * 2];
            float l = part_ml[((size_t)s * T * nq + th) * 2 + 1];
            if (m == -INFINITY) continue;
            float w = exp2f(m - M);
            L += l * w;
            acc += part_o[((size_t)s * T * nq + th) * MUSE_HD + d] * w;
        }
    }
    float a = L > 0.0f ? muse_bf16_round(acc / L) : 0.0f;
    float gf = __bfloat162float(gate[(size_t)t * gate_ld + h * MUSE_HD + d]);
    float sg = muse_bf16_round(1.0f / (1.0f + __expf(-gf)));
    out[(size_t)th * MUSE_HD + d] = __float2bfloat16(a * sg);
}

// ----------------------------------------------------------------------------
// 5. SwiGLU on fused [gate | up] rows and logit softcap
// ----------------------------------------------------------------------------
__global__ void muse_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int T, int I
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // over T * I/2
    int64_t half = I / 2;
    if (idx >= (int64_t)T * half) return;
    int64_t t = idx / half, c = idx % half;
    const __nv_bfloat162* gr = reinterpret_cast<const __nv_bfloat162*>(gu + t * 2 * I);
    const __nv_bfloat162* ur = reinterpret_cast<const __nv_bfloat162*>(gu + t * 2 * I + I);
    float2 gf = __bfloat1622float2(gr[c]);
    float2 uf = __bfloat1622float2(ur[c]);
    float a = muse_bf16_round(gf.x / (1.0f + __expf(-gf.x)));
    float b = muse_bf16_round(gf.y / (1.0f + __expf(-gf.y)));
    reinterpret_cast<__nv_bfloat162*>(out + t * I)[c] = __floats2bfloat162_rn(a * uf.x, b * uf.y);
}

__global__ void muse_softcap_kernel(float* __restrict__ x, int64_t n, float mult, float cap) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_cap = 1.0f / cap;
    x[i] = tanhf(x[i] * mult * inv_cap) * cap;
}


// ----------------------------------------------------------------------------
// 6. Tensor-core W4A16 NVFP4 GEMM for M <= 16 (decode / speculative verify)
//    Weights repacked into an mma-native layout so every lane loads one uint4 per n-tile per
//    128-weight chunk: Wm[N/32][K/128][4 ntiles][32 lanes][16 B], Sm[N/32][K/128][4][8 rows][8 B].
// ----------------------------------------------------------------------------
__global__ void muse_repack_mma_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    uint8_t* __restrict__ Wm, uint8_t* __restrict__ Sm, int N, int K
) {
    int n_chunks = K / 128;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)N * n_chunks) return;
    int r = (int)(idx / n_chunks), ch = (int)(idx % n_chunks);
    int b = r / 32, j = (r % 32) / 8, g = r % 8;
    const uint8_t* wr = W + (int64_t)r * (K / 2) + ch * 64;
    int64_t tile = ((int64_t)b * n_chunks + ch) * 4 + j;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t* dst = Wm + (tile * 32 + g * 4 + c) * 16;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            dst[ks * 2 + 0] = wr[ks * 8 + c];
            dst[ks * 2 + 1] = wr[ks * 8 + 4 + c];
        }
    }
    const uint8_t* sr = S + (int64_t)r * (K / 16) + ch * 8;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) Sm[tile * 64 + g * 8 + ks] = sr[ks];
}

__device__ __forceinline__ uint32_t muse_deq_fp4x2_bf16(uint32_t byte, float sc) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(byte & 0xFF), __NV_E2M1);
    float2 f = __half22float2(__half2(h2));
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<uint32_t*>(&b);
}

__device__ __forceinline__ uint4 muse_ldcs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Grid: N/32 blocks x 256 threads (8 warps split K). C[M, N] (+ ldc) = A[M, K] W^T * row_scale.
template <bool OUT_F32>
__global__ void __launch_bounds__(256) muse_nvfp4_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ A, int M, int lda,
    const uint4* __restrict__ Wm, const uint2* __restrict__ Sm, const float* __restrict__ row_scale,
    void* __restrict__ C, int ldc, int N, int K
) {
    __shared__ float red[8][32][17];
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int n_chunks = K / 128;
    const bool rA = g < M, rB = g + 8 < M;
    const uint32_t* A0 = reinterpret_cast<const uint32_t*>(A + (size_t)(rA ? g : 0) * lda);
    const uint32_t* A1 = reinterpret_cast<const uint32_t*>(A + (size_t)(rB ? g + 8 : 0) * lda);
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f; }

    for (int ch = warp; ch < n_chunks; ch += 8) {
        const int64_t tile = ((int64_t)b * n_chunks + ch) * 4;
        uint4 w[4];
        uint2 s[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = muse_ldcs_u4(Wm + (tile + j) * 32 + lane);
            s[j] = __ldg(Sm + (tile + j) * 8 + g);
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kw = (ch * 128 + ks * 16) / 2 + c;  // 32-bit word index of k = ...+2c
            uint32_t a0 = rA ? __ldg(A0 + kw) : 0u;
            uint32_t a1 = rB ? __ldg(A1 + kw) : 0u;
            uint32_t a2 = rA ? __ldg(A0 + kw + 4) : 0u;
            uint32_t a3 = rB ? __ldg(A1 + kw + 4) : 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t word = (ks < 2) ? w[j].x : (ks < 4) ? w[j].y : (ks < 6) ? w[j].z : w[j].w;
                uint32_t sh = (ks & 1) * 16;
                uint32_t sword = (ks < 4) ? s[j].x : s[j].y;
                float sc = muse_fp8_to_f32((uint8_t)(sword >> ((ks & 3) * 8)));
                uint32_t b0 = muse_deq_fp4x2_bf16(word >> sh, sc);
                uint32_t b1 = muse_deq_fp4x2_bf16(word >> (sh + 8), sc);
                muse_mma_bf16(acc[j], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc[j][e];
    }
    __syncthreads();
    // 512 outputs (16 rows x 32 cols) per block, 256 threads x 2
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int o = threadIdx.x + rep * 256;
        int ln = o >> 4, je = o & 15;
        float v = 0.0f;
        #pragma unroll
        for (int w8 = 0; w8 < 8; ++w8) v += red[w8][ln][je];
        int j = je >> 2, e = je & 3;
        int gg = ln >> 2, cc = ln & 3;
        int m = gg + ((e >> 1) ? 8 : 0);
        int n = b * 32 + j * 8 + 2 * cc + (e & 1);
        if (m < M) {
            v *= row_scale[n];
            if (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
            else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
        }
    }
}

extern "C" {

void launch_muse_embed_nvfp4(const int32_t* ids, const uint8_t* w_fp4, const uint8_t* w_sc, const float* w_row_scale,
                             void* out_raw, void* out_norm, int T, int H, float eps) {
    muse_embed_nvfp4_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        ids, w_fp4, w_sc, w_row_scale, (__nv_bfloat16*)out_raw, (__nv_bfloat16*)out_norm, H, eps);
}

void launch_muse_rmsnorm(const void* x, const float* w, void* out, int T, int H, float eps) {
    if (H / 2 <= MN_T * MN_V) {
        muse_rmsnorm_fast_kernel<<<T, MN_T, 0, tortoise_get_stream()>>>((const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, H, eps);
        return;
    }
    muse_rmsnorm_kernel<<<T, 256, 0, tortoise_get_stream()>>>((const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, H, eps);
}

void launch_muse_norm_add_norm(void* resid, const void* y, const float* w1, float eps1,
                               const float* w2, float eps2, void* h, int T, int H) {
    if (H / 2 <= MN_T * MN_V) {
        muse_norm_add_norm_fast_kernel<<<T, MN_T, 0, tortoise_get_stream()>>>(
            (__nv_bfloat16*)resid, (const __nv_bfloat16*)y, w1, eps1, w2, eps2, (__nv_bfloat16*)h, H);
        return;
    }
    muse_norm_add_norm_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)resid, (const __nv_bfloat16*)y, w1, eps1, w2, eps2, (__nv_bfloat16*)h, H);
}

void launch_muse_qk_prep(const void* qkvg, int ld, void* q_out, void* k_new, void* v_new,
                         int T, int nq, int nkv, int p0, const int* d_p0, const float* inv_freq, float q_scale, float eps) {
    int units = T * (nq + 2 * nkv);
    muse_qk_prep_kernel<<<(units + 3) / 4, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkvg, ld, (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_new, (__nv_bfloat16*)v_new,
        T, nq, nkv, p0, d_p0, inv_freq, q_scale, eps);
}

void launch_muse_kv_store(const void* k_new, const void* v_new, void* k_cache, void* v_cache,
                          int T, int row_elems, int p0, const int* d_p0, int cap) {
    int t0 = T > cap ? T - cap : 0;
    int total = (T - t0) * (row_elems / 8);
    if (total <= 0) return;
    muse_kv_store_kernel<<<(total + 255) / 256, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache,
        T, row_elems, p0, d_p0, cap);
}

void launch_muse_attn(const void* q, const void* k_cache, const void* v_cache, int cap,
                      const void* k_new, const void* v_new, int T, int p0, const int* d_p0, int window, int nq, int nkv,
                      float scale, int n_split, float* part_o, float* part_ml,
                      void* out, const void* gate, int gate_ld) {
    int group = nq / nkv;
    int row_tiles = (T * group + ATT_ROWS - 1) / ATT_ROWS;
    dim3 grid(nkv, row_tiles, n_split);
    float scale_log2 = scale * 1.4426950408889634f;
    muse_attn_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, cap,
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, T, p0, d_p0, window, nq, nkv, scale_log2,
        n_split, part_o, part_ml, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld);
    if (n_split > 1) {
        muse_attn_merge_kernel<<<T * nq, 128, 0, tortoise_get_stream()>>>(
            part_o, part_ml, n_split, T, nq, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld);
    }
}

void launch_muse_silu_mul(const void* gu, void* out, int T, int I) {
    int64_t total = (int64_t)T * (I / 2);
    muse_silu_mul_kernel<<<(unsigned)((total + 255) / 256), 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)gu, (__nv_bfloat16*)out, T, I);
}

void launch_muse_softcap(float* x, int64_t n, float mult, float cap) {
    muse_softcap_kernel<<<(unsigned)((n + 255) / 256), 256, 0, tortoise_get_stream()>>>(x, n, mult, cap);
}

void launch_muse_repack_mma(const uint8_t* W, const uint8_t* S, uint8_t* Wm, uint8_t* Sm, int N, int K) {
    int64_t total = (int64_t)N * (K / 128);
    muse_repack_mma_kernel<<<(unsigned)((total + 255) / 256), 256, 0, tortoise_get_stream()>>>(W, S, Wm, Sm, N, K);
}

void launch_muse_nvfp4_mma_gemm(const void* A, int M, int lda, const uint8_t* Wm, const uint8_t* Sm, const float* row_scale,
                                void* C, int ldc, int N, int K, int out_f32) {
    if (out_f32) {
        muse_nvfp4_mma_gemm_kernel<true><<<N / 32, 256, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K);
    } else {
        muse_nvfp4_mma_gemm_kernel<false><<<N / 32, 256, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K);
    }
}

void launch_muse_df_qk_norm_rope(void* x, const void* w, int T, int heads, int row_stride, int p0, const int* d_p0,
                                 const float* inv_freq, float eps) {
    int units = T * heads;
    muse_df_qk_norm_rope_kernel<<<(units + 3) / 4, 128, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)w, T, heads, row_stride, p0, d_p0, inv_freq, eps);
}

void launch_muse_qk_prep_batched(const void* qkvg, int ld, void* q_out, void* k_new, void* v_new,
                                 int B, int nq, int nkv, const int* d_pos, const float* inv_freq, float q_scale, float eps) {
    int units = B * (nq + 2 * nkv);
    muse_qk_prep_batched_kernel<<<(units + 3) / 4, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkvg, ld, (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_new, (__nv_bfloat16*)v_new,
        B, nq, nkv, d_pos, inv_freq, q_scale, eps);
}

void launch_muse_kv_store_batched(const void* k_new, const void* v_new, void* const* k_ptrs, void* const* v_ptrs,
                                  int B, int row_elems, const int* d_pos, int cap) {
    int total = B * (row_elems / 8);
    if (total <= 0) return;
    muse_kv_store_batched_kernel<<<(total + 255) / 256, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new,
        (__nv_bfloat16* const*)k_ptrs, (__nv_bfloat16* const*)v_ptrs, B, row_elems, d_pos, cap);
}

void launch_muse_attn_batched(const void* q, const void* const* k_ptrs, const void* const* v_ptrs, int cap,
                              const void* k_new, const void* v_new, int B, const int* d_pos, int window, int nq, int nkv,
                              float scale, int n_split, float* part_o, float* part_ml,
                              void* out, const void* gate, int gate_ld) {
    dim3 grid(nkv, B, n_split);
    float scale_log2 = scale * 1.4426950408889634f;
    muse_attn_batched_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16* const*)k_ptrs, (const __nv_bfloat16* const*)v_ptrs, cap,
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, B, d_pos, window, nq, nkv, scale_log2,
        n_split, part_o, part_ml, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld);
    if (n_split > 1) {
        muse_attn_merge_kernel<<<B * nq, 128, 0, tortoise_get_stream()>>>(
            part_o, part_ml, n_split, B, nq, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld);
    }
}

// Batched multi-token speculative verify attention: B slots, each with `blk` contiguous tokens
// starting at `d_pos_slot[b]`. Packed layout: token (b, t) is at flat index `b * blk + t`.
// Grid: x = kv head, y = B * row_tiles_per_slot, z = split.
__global__ void __launch_bounds__(128) muse_attn_batched_blk_kernel(
    const __nv_bfloat16* __restrict__ q,                    // [B*blk, nq, 128]
    const __nv_bfloat16* const* __restrict__ k_ptrs_slot,   // [B] -> [cap, nkv, 128]
    const __nv_bfloat16* const* __restrict__ v_ptrs_slot,
    int cap,
    const __nv_bfloat16* __restrict__ k_new,                // [B*blk, nkv, 128]
    const __nv_bfloat16* __restrict__ v_new,
    int B, int blk, int row_tiles_per_slot,
    const int* __restrict__ d_pos_slot,                     // [B]
    int window, int nq, int nkv, float scale_log2,
    int n_split,
    float* __restrict__ part_o,                             // [n_split, B*blk, nq, 128]
    float* __restrict__ part_ml,                            // [n_split, B*blk, nq, 2]
    __nv_bfloat16* __restrict__ out,                        // [B*blk, nq, 128] (n_split == 1)
    const __nv_bfloat16* __restrict__ gate, int gate_ld
) {
    __shared__ __align__(16) __nv_bfloat16 Ks[ATT_KT * ATT_PAD];
    __shared__ __align__(16) __nv_bfloat16 Vs[ATT_KT * ATT_PAD];

    const int g = blockIdx.x;
    const int b = blockIdx.y / row_tiles_per_slot;
    const int tile = blockIdx.y % row_tiles_per_slot;
    const int split = blockIdx.z;
    const int p0 = d_pos_slot[b];
    const __nv_bfloat16* k_cache = k_ptrs_slot[b];
    const __nv_bfloat16* v_cache = v_ptrs_slot[b];

    const int group = nq / nkv; // 16
    const int rows_total = blk * group;
    const int total_T = B * blk;
    const int tok_base = b * blk;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, cid = lane & 3;
    const int kv_stride = nkv * MUSE_HD;

    const int r_first = tile * ATT_ROWS;
    const int t_lo = r_first / group;
    const int t_hi = min(blk - 1, (r_first + ATT_ROWS - 1) / group);
    const int qp_lo = p0 + t_lo, qp_hi = p0 + t_hi;
    const int kmin = window > 0 ? max(0, qp_lo - window + 1) : 0;
    const int kmax = qp_hi + 1;
    const int n_tiles = (kmax - kmin + ATT_KT - 1) / ATT_KT;
    const int per = (n_tiles + n_split - 1) / n_split;
    const int kt_begin = split * per;
    const int kt_end = min(n_tiles, kt_begin + per);

    int rowA = r_first + warp * 16 + gid;
    int rowB = rowA + 8;
    bool validA = rowA < rows_total, validB = rowB < rows_total;
    int tA = validA ? rowA / group : 0, tB = validB ? rowB / group : 0;
    int hA = g * group + (validA ? rowA % group : 0);
    int hB = g * group + (validB ? rowB % group : 0);
    int qpA = p0 + tA, qpB = p0 + tB;
    int flatA = tok_base + tA, flatB = tok_base + tB;

    uint32_t qa[8][4];
    {
        const uint32_t* qA = reinterpret_cast<const uint32_t*>(q + ((size_t)flatA * nq + hA) * MUSE_HD);
        const uint32_t* qB = reinterpret_cast<const uint32_t*>(q + ((size_t)flatB * nq + hB) * MUSE_HD);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qa[ks][0] = validA ? qA[ks * 8 + cid] : 0u;
            qa[ks][1] = validB ? qB[ks * 8 + cid] : 0u;
            qa[ks][2] = validA ? qA[ks * 8 + 4 + cid] : 0u;
            qa[ks][3] = validB ? qB[ks * 8 + 4 + cid] : 0u;
        }
    }

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int kbase = kmin + kt * ATT_KT;
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = threadIdx.x + it * 128;
            int r = idx >> 4, c = idx & 15;
            int kp = kbase + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp < kmax) {
                const __nv_bfloat16 *kr, *vr;
                if (kp < p0) {
                    int64_t slot = (int64_t)(kp % cap);
                    kr = k_cache + slot * kv_stride + g * MUSE_HD;
                    vr = v_cache + slot * kv_stride + g * MUSE_HD;
                } else {
                    kr = k_new + (size_t)(tok_base + (kp - p0)) * kv_stride + g * MUSE_HD;
                    vr = v_new + (size_t)(tok_base + (kp - p0)) * kv_stride + g * MUSE_HD;
                }
                kv = reinterpret_cast<const uint4*>(kr)[c];
                vv = reinterpret_cast<const uint4*>(vr)[c];
            }
            *reinterpret_cast<uint4*>(&Ks[r * ATT_PAD + c * 8]) = kv;
            *reinterpret_cast<uint4*>(&Vs[r * ATT_PAD + c * 8]) = vv;
        }
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            const __nv_bfloat16* krow = &Ks[(nt * 8 + gid) * ATT_PAD];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + ks * 16 + 2 * cid);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + ks * 16 + 8 + 2 * cid);
                muse_mma_bf16(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            }
        }

        float tmA = -INFINITY, tmB = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                int kp = kbase + nt * 8 + 2 * cid + e;
                bool okA = validA && kp < kmax && kp <= qpA && (window <= 0 || qpA - kp < window);
                bool okB = validB && kp < kmax && kp <= qpB && (window <= 0 || qpB - kp < window);
                float va = okA ? s[nt][e] * scale_log2 : -INFINITY;
                float vb = okB ? s[nt][2 + e] * scale_log2 : -INFINITY;
                s[nt][e] = va;
                s[nt][2 + e] = vb;
                tmA = fmaxf(tmA, va);
                tmB = fmaxf(tmB, vb);
            }
        }
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 1));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 2));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 1));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 2));
        float nmA = fmaxf(mA, tmA), nmB = fmaxf(mB, tmB);
        float alA = (nmA == -INFINITY) ? 1.0f : exp2f(mA - nmA);
        float alB = (nmB == -INFINITY) ? 1.0f : exp2f(mB - nmB);
        float sumA = 0.0f, sumB = 0.0f;
        uint32_t pa[4][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p0a = (nmA == -INFINITY) ? 0.0f : exp2f(s[nt][0] - nmA);
            float p1a = (nmA == -INFINITY) ? 0.0f : exp2f(s[nt][1] - nmA);
            float p0b = (nmB == -INFINITY) ? 0.0f : exp2f(s[nt][2] - nmB);
            float p1b = (nmB == -INFINITY) ? 0.0f : exp2f(s[nt][3] - nmB);
            sumA += p0a + p1a;
            sumB += p0b + p1b;
            int ks = nt >> 1;
            if ((nt & 1) == 0) {
                pa[ks][0] = muse_pack_bf16(p0a, p1a);
                pa[ks][1] = muse_pack_bf16(p0b, p1b);
            } else {
                pa[ks][2] = muse_pack_bf16(p0a, p1a);
                pa[ks][3] = muse_pack_bf16(p0b, p1b);
            }
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;
        mA = nmA;
        mB = nmB;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= alA; o[dt][1] *= alA;
            o[dt][2] *= alB; o[dt][3] *= alB;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const __nv_bfloat16* vbase = &Vs[(ks * 16 + (lane & 15)) * ATT_PAD];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b0, b1;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(vbase + dt * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                muse_mma_bf16(o[dt], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
            }
        }
    }

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);

    if (n_split == 1) {
        float invA = lA > 0.0f ? 1.0f / lA : 0.0f;
        float invB = lB > 0.0f ? 1.0f / lB : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)flatA * gate_ld + hA * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                float a0 = muse_bf16_round(o[dt][0] * invA), a1 = muse_bf16_round(o[dt][1] * invA);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)flatA * nq + hA) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
            if (validB) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)flatB * gate_ld + hB * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                float a0 = muse_bf16_round(o[dt][2] * invB), a1 = muse_bf16_round(o[dt][3] * invB);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)flatB * nq + hB) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
        }
    } else {
        size_t baseA = (((size_t)split * total_T + flatA) * nq + hA);
        size_t baseB = (((size_t)split * total_T + flatB) * nq + hB);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) *reinterpret_cast<float2*>(part_o + baseA * MUSE_HD + d) = make_float2(o[dt][0], o[dt][1]);
            if (validB) *reinterpret_cast<float2*>(part_o + baseB * MUSE_HD + d) = make_float2(o[dt][2], o[dt][3]);
        }
        if (cid == 0) {
            if (validA) *reinterpret_cast<float2*>(part_ml + baseA * 2) = make_float2(mA, lA);
            if (validB) *reinterpret_cast<float2*>(part_ml + baseB * 2) = make_float2(mB, lB);
        }
    }
}

void launch_muse_attn_batched_blk(const void* q, const void* const* k_ptrs_slot, const void* const* v_ptrs_slot, int cap,
                                  const void* k_new, const void* v_new, int B, int blk, const int* d_pos_slot,
                                  int window, int nq, int nkv, float scale, int n_split,
                                  float* part_o, float* part_ml, void* out, const void* gate, int gate_ld) {
    int group = nq / nkv;
    int row_tiles_per_slot = (blk * group + ATT_ROWS - 1) / ATT_ROWS;
    dim3 grid(nkv, B * row_tiles_per_slot, n_split);
    float scale_log2 = scale * 1.4426950408889634f;
    muse_attn_batched_blk_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16* const*)k_ptrs_slot, (const __nv_bfloat16* const*)v_ptrs_slot, cap,
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, B, blk, row_tiles_per_slot, d_pos_slot,
        window, nq, nkv, scale_log2, n_split, part_o, part_ml, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld);
    if (n_split > 1) {
        muse_attn_merge_kernel<<<B * blk * nq, 128, 0, tortoise_get_stream()>>>(
            part_o, part_ml, n_split, B * blk, nq, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld);
    }
}

} // extern "C"

// ----------------------------------------------------------------------------
// 6. Exact GPU Top-K (K <= 128) over f32 logits [rows, V] -> sorted descending
//    (out_ids[rows, K], out_vals[rows, K], out_cnt[rows]). Ignores non-finite logits.
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t muse_float_to_ord(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float muse_ord_to_float(uint32_t u) {
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    return __uint_as_float(u);
}

__global__ void __launch_bounds__(256) muse_topk_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_cnt,
    int V, int K
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_key[1024];
    __shared__ int32_t  s_id[1024];
    __shared__ uint32_t s_red_k[8];
    __shared__ int32_t  s_red_idx[8];
    __shared__ uint32_t s_cut1, s_cut2, s_use_refine;
    __shared__ int32_t  s_cnt, s_total_fin;

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const float* row = logits + (size_t)r * V;

    // Pass 1: 11-bit MSB histogram (2048 bins)
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 256) {
        float v = row[i];
        if (isfinite(v)) {
            uint32_t b = muse_float_to_ord(v) >> 21;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0;
        uint32_t cut = 0;
        uint32_t strict = 0;
        for (int b = 2047; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t)K) {
                cut = (uint32_t)b;
                strict = acc;
                acc += c;
                break;
            }
            acc += c;
        }
        s_total_fin = (int32_t)acc;
        s_cut1 = cut;
        s_use_refine = (acc > 0 && (strict + s_hist[cut] > 1024u)) ? 1u : 0u;
        s_cnt = 0;
    }
    __syncthreads();

    if (s_total_fin == 0) {
        if (tid == 0) out_cnt[r] = 0;
        return;
    }

    if (s_use_refine) {
        // Refine bin s_cut1 using the next 11 bits
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0;
        __syncthreads();
        uint32_t cut1 = s_cut1;
        for (int i = tid; i < V; i += 256) {
            float v = row[i];
            if (isfinite(v)) {
                uint32_t ord = muse_float_to_ord(v);
                uint32_t b1 = ord >> 21;
                if (b1 > cut1) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 1024) { s_key[pos] = ord; s_id[pos] = i; }
                } else if (b1 == cut1) {
                    atomicAdd(&s_hist[(ord >> 10) & 0x7ffu], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = (uint32_t)max(0, K - s_cnt);
            uint32_t acc = 0, cut2 = 0;
            for (int b = 2047; b >= 0; --b) {
                acc += s_hist[b];
                if (acc >= need) { cut2 = (uint32_t)b; break; }
            }
            s_cut2 = cut2;
        }
        __syncthreads();
        uint32_t cut2 = s_cut2;
        // Collect strictly above cut2 first, then from cut2 up to 1024
        for (int i = tid; i < V; i += 256) {
            float v = row[i];
            if (isfinite(v)) {
                uint32_t ord = muse_float_to_ord(v);
                if ((ord >> 21) == cut1 && ((ord >> 10) & 0x7ffu) > cut2) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 1024) { s_key[pos] = ord; s_id[pos] = i; }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < V; i += 256) {
            float v = row[i];
            if (isfinite(v)) {
                uint32_t ord = muse_float_to_ord(v);
                if ((ord >> 21) == cut1 && ((ord >> 10) & 0x7ffu) == cut2) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 1024) { s_key[pos] = ord; s_id[pos] = i; }
                }
            }
        }
        __syncthreads();
    } else {
        uint32_t cut1 = s_cut1;
        for (int i = tid; i < V; i += 256) {
            float v = row[i];
            if (isfinite(v)) {
                uint32_t ord = muse_float_to_ord(v);
                if ((ord >> 21) >= cut1) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < 1024) { s_key[pos] = ord; s_id[pos] = i; }
                }
            }
        }
        __syncthreads();
    }

    int cnt = min(s_cnt, 1024);
    int m = min(cnt, K);
    if (tid == 0) out_cnt[r] = m;

    // Select exact top-m in descending order via parallel block-max over cnt <= 1024 candidates
    for (int step = 0; step < m; ++step) {
        uint32_t best_k = 0;
        int32_t best_pos = -1;
        for (int i = tid; i < cnt; i += 256) {
            uint32_t k = s_key[i];
            int32_t id = s_id[i];
            if (id >= 0 && (best_pos < 0 || k > best_k || (k == best_k && id < s_id[best_pos]))) {
                best_k = k;
                best_pos = i;
            }
        }
        // Warp reduce
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint32_t ok = __shfl_xor_sync(0xffffffff, best_k, o);
            int32_t op = __shfl_xor_sync(0xffffffff, best_pos, o);
            if (op >= 0 && (best_pos < 0 || ok > best_k || (ok == best_k && s_id[op] < s_id[best_pos]))) {
                best_k = ok;
                best_pos = op;
            }
        }
        if (lane == 0) { s_red_k[wid] = best_k; s_red_idx[wid] = best_pos; }
        __syncthreads();
        if (wid == 0) {
            uint32_t bk = (lane < 8) ? s_red_k[lane] : 0u;
            int32_t bp = (lane < 8) ? s_red_idx[lane] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                uint32_t ok = __shfl_xor_sync(0xffffffff, bk, o);
                int32_t op = __shfl_xor_sync(0xffffffff, bp, o);
                if (op >= 0 && (bp < 0 || ok > bk || (ok == bk && s_id[op] < s_id[bp]))) {
                    bk = ok;
                    bp = op;
                }
            }
            if (lane == 0 && bp >= 0) {
                out_ids[(size_t)r * K + step] = s_id[bp];
                out_vals[(size_t)r * K + step] = muse_ord_to_float(bk);
                s_id[bp] = -1; // mark consumed
            }
        }
        __syncthreads();
    }
}

extern "C" void launch_muse_topk_f32(
    const float* logits, int32_t* out_ids, float* out_vals, int32_t* out_cnt, int rows, int V, int K
) {
    if (rows <= 0 || K <= 0) return;
    muse_topk_f32_kernel<<<rows, 256, 0, tortoise_get_stream()>>>(logits, out_ids, out_vals, out_cnt, V, K);
}
