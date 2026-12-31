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
    const float* __restrict__ w2, float eps2, __nv_bfloat16* __restrict__ h, int H,
    const float* __restrict__ y_row_scale, const float* __restrict__ y_col_scale, float y_scalar_scale
) {
    __shared__ float s_red[9];
    int t = blockIdx.x;
    const __nv_bfloat162* yr = reinterpret_cast<const __nv_bfloat162*>(y + (size_t)t * H);
    __nv_bfloat162* xr = reinterpret_cast<__nv_bfloat162*>(resid + (size_t)t * H);
    const float rs = (y_row_scale ? __ldg(&y_row_scale[t]) : 1.0f) * y_scalar_scale;
    const float2* ycs2 = reinterpret_cast<const float2*>(y_col_scale);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(yr[i]);
        if (ycs2) {
            float2 cs = __ldg(&ycs2[i]);
            f.x *= rs * cs.x;
            f.y *= rs * cs.y;
        }
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
    ss = muse_block_sum_256(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps1);
    const float2* w12 = reinterpret_cast<const float2*>(w1);
    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < H / 2; i += blockDim.x) {
        float2 f = __bfloat1622float2(yr[i]);
        if (ycs2) {
            float2 cs = __ldg(&ycs2[i]);
            f.x *= rs * cs.x;
            f.y *= rs * cs.y;
        }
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


// Fast register-resident vectorized (uint4 / float4) RMSNorm variants:
// 256 threads per row (8 warps), H <= 8192 (4 uint4 = 32 bf16 per thread for H=6656 -> 3.25 iters!).
#define MN_T 256
#define MN_V4 4
__device__ __forceinline__ float muse_block_sum_256_fast(float v, float* s_red) {
    v = muse_warp_sum(v);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    float r = lane < 8 ? s_red[lane] : 0.0f;
    r = muse_warp_sum(r);
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(MN_T, 4) muse_rmsnorm_fast_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int H, float eps
) {
    __shared__ float s_red[8];
    int t = blockIdx.x;
    int H8 = H >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)t * H);
    uint4 v[MN_V4];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            v[k] = __ldg(&xr[i]);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            }
        }
    }
    ss = muse_block_sum_256_fast(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps);
    uint4* o = reinterpret_cast<uint4*>(out + (size_t)t * H);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
            float4 wa = __ldg(&w4[i * 2 + 0]);
            float4 wb = __ldg(&w4[i * 2 + 1]);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
            float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
            ob[0] = __floats2bfloat162_rn(f0.x * inv * wa.x, f0.y * inv * wa.y);
            ob[1] = __floats2bfloat162_rn(f1.x * inv * wa.z, f1.y * inv * wa.w);
            ob[2] = __floats2bfloat162_rn(f2.x * inv * wb.x, f2.y * inv * wb.y);
            ob[3] = __floats2bfloat162_rn(f3.x * inv * wb.z, f3.y * inv * wb.w);
            o[i] = ov;
        }
    }
}

__global__ void __launch_bounds__(MN_T, 4) muse_norm_add_norm_fast_kernel(
    __nv_bfloat16* __restrict__ resid,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ w1, float eps1,
    const float* __restrict__ w2, float eps2, __nv_bfloat16* __restrict__ h, int H,
    const float* __restrict__ y_row_scale, const float* __restrict__ y_col_scale, float y_scalar_scale
) {
    __shared__ float s_red[8];
    int t = blockIdx.x;
    int H8 = H >> 3;
    const uint4* yr = reinterpret_cast<const uint4*>(y + (size_t)t * H);
    uint4* xr = reinterpret_cast<uint4*>(resid + (size_t)t * H);
    const float rs = (y_row_scale ? __ldg(&y_row_scale[t]) : 1.0f) * y_scalar_scale;
    const float4* ycs4 = reinterpret_cast<const float4*>(y_col_scale);
    uint4 vy[MN_V4], vr[MN_V4];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            vy[k] = __ldg(&yr[i]);
            vr[k] = xr[i];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&vy[k]);
            if (ycs4) {
                float4 sa = __ldg(&ycs4[i * 2 + 0]);
                float4 sb = __ldg(&ycs4[i * 2 + 1]);
                float sv[8] = {sa.x * rs, sa.y * rs, sa.z * rs, sa.w * rs, sb.x * rs, sb.y * rs, sb.z * rs, sb.w * rs};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b[j]);
                    float fx = f.x * sv[j * 2 + 0], fy = f.y * sv[j * 2 + 1];
                    ss = fmaf(fx, fx, fmaf(fy, fy, ss));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b[j]);
                    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
                }
            }
        }
    }
    ss = muse_block_sum_256_fast(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps1);
    const float4* w14 = reinterpret_cast<const float4*>(w1);
    float ss2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&vy[k]);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&vr[k]);
            float4 wa = __ldg(&w14[i * 2 + 0]);
            float4 wb = __ldg(&w14[i * 2 + 1]);
            uint4 nv;
            __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nv);
            float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            if (ycs4) {
                float4 sa = __ldg(&ycs4[i * 2 + 0]);
                float4 sb = __ldg(&ycs4[i * 2 + 1]);
                wv[0] *= sa.x * rs; wv[1] *= sa.y * rs; wv[2] *= sa.z * rs; wv[3] *= sa.w * rs;
                wv[4] *= sb.x * rs; wv[5] *= sb.y * rs; wv[6] *= sb.z * rs; wv[7] *= sb.w * rs;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 yf = __bfloat1622float2(yb[j]);
                float2 rf = __bfloat1622float2(rb[j]);
                float a = muse_bf16_round(yf.x * inv * wv[j * 2 + 0]);
                float b = muse_bf16_round(yf.y * inv * wv[j * 2 + 1]);
                nb[j] = __floats2bfloat162_rn(rf.x + a, rf.y + b);
                float2 nf = __bfloat1622float2(nb[j]);
                ss2 = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss2));
            }
            xr[i] = nv;
            vr[k] = nv;
        }
    }
    if (!h) return;
    ss2 = muse_block_sum_256_fast(ss2, s_red);
    float inv2 = rsqrtf(ss2 / (float)H + eps2);
    const float4* w24 = reinterpret_cast<const float4*>(w2);
    uint4* hr = reinterpret_cast<uint4*>(h + (size_t)t * H);
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&vr[k]);
            float4 wa = __ldg(&w24[i * 2 + 0]);
            float4 wb = __ldg(&w24[i * 2 + 1]);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            float2 f0 = __bfloat1622float2(rb[0]), f1 = __bfloat1622float2(rb[1]);
            float2 f2 = __bfloat1622float2(rb[2]), f3 = __bfloat1622float2(rb[3]);
            ob[0] = __floats2bfloat162_rn(f0.x * inv2 * wa.x, f0.y * inv2 * wa.y);
            ob[1] = __floats2bfloat162_rn(f1.x * inv2 * wa.z, f1.y * inv2 * wa.w);
            ob[2] = __floats2bfloat162_rn(f2.x * inv2 * wb.x, f2.y * inv2 * wb.y);
            ob[3] = __floats2bfloat162_rn(f3.x * inv2 * wb.z, f3.y * inv2 * wb.w);
            hr[i] = ov;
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
    __nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache, int cap,
    int T, int nq, int nkv, int p0, const int* __restrict__ d_p0, const float* __restrict__ inv_freq /* [64] or null => NoPE */,
    float q_scale, float eps,
    const float* __restrict__ qkvg_row_scale, const float* __restrict__ qkvg_col_scale,
    const int* __restrict__ tree  // optional token tree: [T] depths, then [T] bit masks of visible rows (T <= 32)
) {
    if (d_p0) p0 = *d_p0;
    int units = nq + 2 * nkv;
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= T * units) return;
    int t = gw / units;
    int u = gw % units;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* src = qkvg + (size_t)t * ld + (size_t)u * MUSE_HD;
    const float rs = qkvg_row_scale ? __ldg(&qkvg_row_scale[t]) : 1.0f;
    const float* cs = qkvg_col_scale ? (qkvg_col_scale + (size_t)u * MUSE_HD) : nullptr;
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float val = __bfloat162float(src[lane + 32 * k]);
        if (cs) val *= rs * __ldg(&cs[lane + 32 * k]);
        v[k] = val;
    }
    if (u >= nq + nkv) {
        int kv_h = u - nq - nkv;
        __nv_bfloat16* dst = v_new + ((size_t)t * nkv + kv_h) * MUSE_HD;
        __nv_bfloat16* cdst = v_cache ? (v_cache + ((size_t)((p0 + t) % cap) * nkv + kv_h) * MUSE_HD) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat16 bv = __float2bfloat16(v[k]);
            dst[lane + 32 * k] = bv;
            if (cdst) cdst[lane + 32 * k] = bv;
        }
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
        int pos = p0 + (tree ? tree[t] : t);
        // pairs (d, d+64): (v0, v2) with d=lane, (v1, v3) with d=lane+32
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float ang = __fmul_rn((float)pos, inv_freq[lane + 32 * k]);
            float s, c;
            __sincosf(ang, &s, &c);
            float cf = muse_bf16_round(c), sf = muse_bf16_round(s);
            float a = v[k], b = v[k + 2];
            float na = muse_bf16_round(a * cf) - muse_bf16_round(b * sf);
            float nb = muse_bf16_round(b * cf) + muse_bf16_round(a * sf);
            v[k] = na;
            v[k + 2] = nb;
        }
    }
    if (is_q) {
        __nv_bfloat16* dst = q_out + ((size_t)t * nq + u) * MUSE_HD;
        #pragma unroll
        for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = __float2bfloat16(v[k]);
    } else {
        int kv_h = u - nq;
        __nv_bfloat16* dst = k_new + ((size_t)t * nkv + kv_h) * MUSE_HD;
        __nv_bfloat16* cdst = k_cache ? (k_cache + ((size_t)((p0 + t) % cap) * nkv + kv_h) * MUSE_HD) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat16 bv = __float2bfloat16(v[k]);
            dst[lane + 32 * k] = bv;
            if (cdst) cdst[lane + 32 * k] = bv;
        }
    }
}

// Batched decode Q/K prep: 1 token per batch item b in [0, B), position d_pos[b].
__global__ void muse_qk_prep_batched_kernel(
    const __nv_bfloat16* __restrict__ qkvg, int ld,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_new, __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* const* __restrict__ k_ptrs, __nv_bfloat16* const* __restrict__ v_ptrs, int cap,
    int B, int nq, int nkv, const int* __restrict__ d_pos, const float* __restrict__ inv_freq,
    float q_scale, float eps,
    const float* __restrict__ qkvg_row_scale, const float* __restrict__ qkvg_col_scale
) {
    int units = nq + 2 * nkv;
    int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= B * units) return;
    int b = gw / units;
    int u = gw % units;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* src = qkvg + (size_t)b * ld + (size_t)u * MUSE_HD;
    const float rs = qkvg_row_scale ? __ldg(&qkvg_row_scale[b]) : 1.0f;
    const float* cs = qkvg_col_scale ? (qkvg_col_scale + (size_t)u * MUSE_HD) : nullptr;
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float val = __bfloat162float(src[lane + 32 * k]);
        if (cs) val *= rs * __ldg(&cs[lane + 32 * k]);
        v[k] = val;
    }
    if (u >= nq + nkv) {
        int kv_h = u - nq - nkv;
        __nv_bfloat16* dst = v_new + ((size_t)b * nkv + kv_h) * MUSE_HD;
        __nv_bfloat16* cdst = v_ptrs ? (v_ptrs[b] + ((size_t)(d_pos[b] % cap) * nkv + kv_h) * MUSE_HD) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat16 bv = __float2bfloat16(v[k]);
            dst[lane + 32 * k] = bv;
            if (cdst) cdst[lane + 32 * k] = bv;
        }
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
            float s, c;
            __sincosf(ang, &s, &c);
            float cf = muse_bf16_round(c), sf = muse_bf16_round(s);
            float a = v[k], bv = v[k + 2];
            v[k] = muse_bf16_round(a * cf) - muse_bf16_round(bv * sf);
            v[k + 2] = muse_bf16_round(bv * cf) + muse_bf16_round(a * sf);
        }
    }
    if (is_q) {
        __nv_bfloat16* dst = q_out + ((size_t)b * nq + u) * MUSE_HD;
        #pragma unroll
        for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = __float2bfloat16(v[k]);
    } else {
        int kv_h = u - nq;
        __nv_bfloat16* dst = k_new + ((size_t)b * nkv + kv_h) * MUSE_HD;
        __nv_bfloat16* cdst = k_ptrs ? (k_ptrs[b] + ((size_t)(d_pos[b] % cap) * nkv + kv_h) * MUSE_HD) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat16 bv = __float2bfloat16(v[k]);
            dst[lane + 32 * k] = bv;
            if (cdst) cdst[lane + 32 * k] = bv;
        }
    }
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
        float sf_r, cf_r;
        __sincosf(ang, &sf_r, &cf_r);
        float cf = muse_bf16_round(cf_r), sf = muse_bf16_round(sf_r);
        float a = v[k], b = v[k + 2];
        v[k] = muse_bf16_round(a * cf) - muse_bf16_round(b * sf);
        v[k + 2] = muse_bf16_round(b * cf) + muse_bf16_round(a * sf);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) row[lane + 32 * k] = __float2bfloat16(v[k]);
}

// Drafter block attention for B slots x blk rows (bidirectional inside each block). Per slot, the
// last `window` context positions are read from ring caches of `cap` slots.
// Tensor-core shared-KV kernel: 1 CTA per (kv_head, slot * row_tile), 4 warps = 64 rows (for blk=16,
// GQA-4 = 64 rows -> 1 CTA shares K/V across all 16 tokens x 4 Q heads = 64x less KV DRAM traffic!).
__global__ void __launch_bounds__(128) muse_df_block_attn_kernel(
    const __nv_bfloat16* __restrict__ q,                 // [B*blk, q_row_stride]
    const __nv_bfloat16* const* __restrict__ k_ptrs,     // [B] -> [cap, nkv, 128]
    const __nv_bfloat16* const* __restrict__ v_ptrs,
    const __nv_bfloat16* __restrict__ block_k,           // [B*blk, blk_kv_stride]
    const __nv_bfloat16* __restrict__ block_v,
    __nv_bfloat16* __restrict__ out,                     // [B*blk, nq, 128]
    int blk, int row_tiles_per_slot, int nq, int nkv, int q_row_stride, int blk_kv_stride,
    const int* __restrict__ d_ctx, int window, int cap
) {
    __shared__ __align__(16) __nv_bfloat16 Ks[64 * 136];
    __shared__ __align__(16) __nv_bfloat16 Vs[64 * 136];

    const int kvh = blockIdx.x;
    const int slot = blockIdx.y / row_tiles_per_slot;
    const int tile = blockIdx.y % row_tiles_per_slot;
    const int group = nq / nkv;  // 4
    const int rows_total = blk * group;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, cid = lane & 3;
    const int kv_stride = nkv * MUSE_HD;

    const int cl = d_ctx[slot];
    const int first = max(0, cl - window);
    const int n_ctx = cl - first;
    const int total_k = n_ctx + blk;
    const __nv_bfloat16 *kc = k_ptrs[slot], *vc = v_ptrs[slot];
    const __nv_bfloat16 *kb = block_k + (size_t)slot * blk * blk_kv_stride + kvh * MUSE_HD;
    const __nv_bfloat16 *vb = block_v + (size_t)slot * blk * blk_kv_stride + kvh * MUSE_HD;

    const int r_first = tile * 64;
    const int rowA = r_first + warp * 16 + gid;
    const int rowB = rowA + 8;
    const bool validA = rowA < rows_total;
    const bool validB = rowB < rows_total;
    const int tA = validA ? (rowA / group) : 0;
    const int tB = validB ? (rowB / group) : 0;
    const int hA = kvh * group + (validA ? (rowA % group) : 0);
    const int hB = kvh * group + (validB ? (rowB % group) : 0);
    const int flatA = slot * blk + tA;
    const int flatB = slot * blk + tB;

    uint32_t qa[8][4];
    {
        const uint32_t* qA = reinterpret_cast<const uint32_t*>(q + (size_t)flatA * q_row_stride + (size_t)hA * MUSE_HD);
        const uint32_t* qB = reinterpret_cast<const uint32_t*>(q + (size_t)flatB * q_row_stride + (size_t)hB * MUSE_HD);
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
    const float scale_log2 = rsqrtf(128.0f) * 1.4426950408889634f;

    for (int kbase = 0; kbase < total_k; kbase += 64) {
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = threadIdx.x + it * 128;
            int r = idx >> 4, c = idx & 15;
            int j = kbase + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (j < total_k) {
                const __nv_bfloat16 *kr, *vr;
                if (j < n_ctx) {
                    int64_t pos_slot = (int64_t)((first + j) % cap);
                    kr = kc + pos_slot * kv_stride + kvh * MUSE_HD;
                    vr = vc + pos_slot * kv_stride + kvh * MUSE_HD;
                } else {
                    kr = kb + (size_t)(j - n_ctx) * blk_kv_stride;
                    vr = vb + (size_t)(j - n_ctx) * blk_kv_stride;
                }
                kv = reinterpret_cast<const uint4*>(kr)[c];
                vv = reinterpret_cast<const uint4*>(vr)[c];
            }
            *reinterpret_cast<uint4*>(&Ks[r * 136 + c * 8]) = kv;
            *reinterpret_cast<uint4*>(&Vs[r * 136 + c * 8]) = vv;
        }
        __syncthreads();

        float s[8][4];
        const int km_row = ((lane & 16) ? 8 : 0) + (lane & 7);
        const int km_col = (lane & 8);
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
            const int nt0 = np * 2, nt1 = nt0 + 1;
            s[nt0][0] = s[nt0][1] = s[nt0][2] = s[nt0][3] = 0.0f;
            s[nt1][0] = s[nt1][1] = s[nt1][2] = s[nt1][3] = 0.0f;
            const __nv_bfloat16* kbase_row = &Ks[(np * 16 + km_row) * 136 + km_col];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1, b2, b3;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(kbase_row + ks * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s[nt0][0]), "+f"(s[nt0][1]), "+f"(s[nt0][2]), "+f"(s[nt0][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s[nt1][0]), "+f"(s[nt1][1]), "+f"(s[nt1][2]), "+f"(s[nt1][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b2), "r"(b3)
                );
            }
        }

        float tmA = -INFINITY, tmB = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                int j = kbase + nt * 8 + 2 * cid + e;
                bool ok = j < total_k;
                float va = (validA && ok) ? s[nt][e] * scale_log2 : -INFINITY;
                float vb = (validB && ok) ? s[nt][2 + e] * scale_log2 : -INFINITY;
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
            __nv_bfloat162 va = __floats2bfloat162_rn(p0a, p1a);
            __nv_bfloat162 vb = __floats2bfloat162_rn(p0b, p1b);
            if ((nt & 1) == 0) {
                pa[ks][0] = *reinterpret_cast<uint32_t*>(&va);
                pa[ks][1] = *reinterpret_cast<uint32_t*>(&vb);
            } else {
                pa[ks][2] = *reinterpret_cast<uint32_t*>(&va);
                pa[ks][3] = *reinterpret_cast<uint32_t*>(&vb);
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

        const int vm_row = lane & 15;
        const int vm_col = (lane & 16) ? 8 : 0;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const __nv_bfloat16* vbase = &Vs[(ks * 16 + vm_row) * 136 + vm_col];
            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int dt0 = dp * 2, dt1 = dt0 + 1;
                uint32_t b0, b1, b2, b3;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(vbase + dp * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o[dt0][0]), "+f"(o[dt0][1]), "+f"(o[dt0][2]), "+f"(o[dt0][3])
                    : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o[dt1][0]), "+f"(o[dt1][1]), "+f"(o[dt1][2]), "+f"(o[dt1][3])
                    : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b2), "r"(b3)
                );
            }
        }
    }

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);

    float invA = lA > 0.0f ? 1.0f / lA : 0.0f;
    float invB = lB > 0.0f ? 1.0f / lB : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + 2 * cid;
        if (validA) {
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)flatA * nq + hA) * MUSE_HD + d) =
                __floats2bfloat162_rn(o[dt][0] * invA, o[dt][1] * invA);
        }
        if (validB) {
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)flatB * nq + hB) * MUSE_HD + d) =
                __floats2bfloat162_rn(o[dt][2] * invB, o[dt][3] * invB);
        }
    }
}

// Ring write of [T, row] K/V into cache [cap, row] at slot (p0 + t) % cap (last `cap` rows only).
// Store new K/V rows [T, nkv*128] into a ring cache [cap, nkv*128] at slot (p0+t) % cap.
// Only the last `cap` tokens are written (earlier ones would be overwritten anyway).
__global__ void muse_kv_store_kernel(
    const __nv_bfloat16* __restrict__ k_new, const __nv_bfloat16* __restrict__ v_new, int src_stride,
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
    reinterpret_cast<uint4*>(k_cache + slot * row_elems)[c] = reinterpret_cast<const uint4*>(k_new + (size_t)t * src_stride)[c];
    reinterpret_cast<uint4*>(v_cache + slot * row_elems)[c] = reinterpret_cast<const uint4*>(v_new + (size_t)t * src_stride)[c];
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
template <int ATT_WARPS>
__global__ void __launch_bounds__(ATT_WARPS * 32) muse_attn_kernel(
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
    const __nv_bfloat16* __restrict__ gate, int gate_ld,  // gate[t * gate_ld + h*128 + d]
    const float* __restrict__ gate_row_scale, const float* __restrict__ gate_col_scale,
    const int* __restrict__ tree  // optional token tree: [T] depths, then [T] bit masks of visible rows (T <= 32)
) {
    constexpr int W_ROWS = ATT_WARPS * 16;
    constexpr int W_THREADS = ATT_WARPS * 32;
    constexpr int LOAD_ITERS = (ATT_KT * 16) / W_THREADS;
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
    const int r_first = tile * W_ROWS;
    const int t_lo = r_first / group;
    const int t_hi = min(T - 1, (r_first + W_ROWS - 1) / group);
    const int qp_lo = p0 + t_lo, qp_hi = p0 + t_hi;
    const int qp_lo_eff = tree ? p0 : qp_lo;
    const int kmin = window > 0 ? max(0, qp_lo_eff - window + 1) : 0;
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
        // load 64 keys x 128 dims of K and V (16 uint4 per row) -> 1024 uint4 each
        #pragma unroll
        for (int it = 0; it < LOAD_ITERS; ++it) {
            int idx = threadIdx.x + it * W_THREADS;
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

        // S = Q K^T : 16 rows x 64 keys per warp (ldmatrix.m8n8.x4 for Ks, 2 nt tiles per load)
        float s[8][4];
        const int km_row = ((lane & 16) ? 8 : 0) + (lane & 7);
        const int km_col = (lane & 8); // 0 for lanes 0..7,16..23; 8 for lanes 8..15,24..31
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
            const int nt0 = np * 2, nt1 = nt0 + 1;
            s[nt0][0] = s[nt0][1] = s[nt0][2] = s[nt0][3] = 0.0f;
            s[nt1][0] = s[nt1][1] = s[nt1][2] = s[nt1][3] = 0.0f;
            const __nv_bfloat16* kbase_row = &Ks[(np * 16 + km_row) * ATT_PAD + km_col];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1, b2, b3;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(kbase_row + ks * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                muse_mma_bf16(s[nt0], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                muse_mma_bf16(s[nt1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
            }
        }

        // mask + scale + online softmax (log2 domain)
        const bool full_tile = (kbase + ATT_KT - 1 <= qp_lo_eff)
            && (window <= 0 || qp_hi - kbase < window)
            && (!tree || kbase + ATT_KT - 1 < p0);
        float tmA = -INFINITY, tmB = -INFINITY;
        if (full_tile) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float va = validA ? s[nt][e] * scale_log2 : -INFINITY;
                    float vb = validB ? s[nt][2 + e] * scale_log2 : -INFINITY;
                    s[nt][e] = va;
                    s[nt][2 + e] = vb;
                    tmA = fmaxf(tmA, va);
                    tmB = fmaxf(tmB, vb);
                }
            }
        } else if (tree) {
            const int posA = p0 + tree[tA], posB = p0 + tree[tB];
            const uint32_t seenA = (uint32_t)tree[T + tA], seenB = (uint32_t)tree[T + tB];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int kp = kbase + nt * 8 + 2 * cid + e;
                    bool okA = validA && kp < kmax && (kp < p0 ? (window <= 0 || posA - kp < window) : ((seenA >> (kp - p0)) & 1));
                    bool okB = validB && kp < kmax && (kp < p0 ? (window <= 0 || posB - kp < window) : ((seenB >> (kp - p0)) & 1));
                    float va = okA ? s[nt][e] * scale_log2 : -INFINITY;
                    float vb = okB ? s[nt][2 + e] * scale_log2 : -INFINITY;
                    s[nt][e] = va;
                    s[nt][2 + e] = vb;
                    tmA = fmaxf(tmA, va);
                    tmB = fmaxf(tmB, vb);
                }
            }
        } else {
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

        // O += P V (ldmatrix.m8n8.x4.trans for Vs, 2 dt tiles per load)
        const int vm_row = lane & 15;
        const int vm_col = (lane & 16) ? 8 : 0;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const __nv_bfloat16* vbase = &Vs[(ks * 16 + vm_row) * ATT_PAD + vm_col];
            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int dt0 = dp * 2, dt1 = dt0 + 1;
                uint32_t b0, b1, b2, b3;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(vbase + dp * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                muse_mma_bf16(o[dt0], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                muse_mma_bf16(o[dt1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b2, b3);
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
        const float rsA = (validA && gate_row_scale) ? __ldg(&gate_row_scale[tA]) : 1.0f;
        const float rsB = (validB && gate_row_scale) ? __ldg(&gate_row_scale[tB]) : 1.0f;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)tA * gate_ld + hA * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                if (gate_col_scale) {
                    float2 cs = __ldg(reinterpret_cast<const float2*>(gate_col_scale + hA * MUSE_HD + d));
                    gf.x *= rsA * cs.x;
                    gf.y *= rsA * cs.y;
                }
                float a0 = muse_bf16_round(o[dt][0] * invA), a1 = muse_bf16_round(o[dt][1] * invA);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tA * nq + hA) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
            if (validB) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)tB * gate_ld + hB * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                if (gate_col_scale) {
                    float2 cs = __ldg(reinterpret_cast<const float2*>(gate_col_scale + hB * MUSE_HD + d));
                    gf.x *= rsB * cs.x;
                    gf.y *= rsB * cs.y;
                }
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
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate, int gate_ld,
    const float* __restrict__ gate_row_scale, const float* __restrict__ gate_col_scale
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
    if (gate_col_scale) {
        float rs = gate_row_scale ? __ldg(&gate_row_scale[t]) : 1.0f;
        gf *= rs * __ldg(&gate_col_scale[h * MUSE_HD + d]);
    }
    float sg = muse_bf16_round(1.0f / (1.0f + __expf(-gf)));
    out[(size_t)th * MUSE_HD + d] = __float2bfloat16(a * sg);
}

// ----------------------------------------------------------------------------
// 5. SwiGLU on fused [gate | up] rows and logit softcap
// ----------------------------------------------------------------------------
// Vectorized uint4 SwiGLU on fused [gate | up] rows
__global__ void muse_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int T, int I
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // over T * I/8
    int64_t nvec = I >> 3;
    if (idx >= (int64_t)T * nvec) return;
    int64_t t = idx / nvec, c = idx - t * nvec;
    const uint4* gr = reinterpret_cast<const uint4*>(gu + t * 2 * I);
    const uint4* ur = reinterpret_cast<const uint4*>(gu + t * 2 * I + I);
    uint4 gv = __ldg(&gr[c]);
    uint4 uv = __ldg(&ur[c]);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gb[j]);
        float2 uf = __bfloat1622float2(ub[j]);
        float a = muse_bf16_round(gf.x / (1.0f + __expf(-gf.x)));
        float b = muse_bf16_round(gf.y / (1.0f + __expf(-gf.y)));
        ob[j] = __floats2bfloat162_rn(a * uf.x, b * uf.y);
    }
    reinterpret_cast<uint4*>(out + t * I)[c] = ov;
}

__device__ __forceinline__ size_t muse_swizzle_ue4m3_idx(int row, int blk, int num_k_tiles) {
    int m_tile = row >> 7;
    int m_in = row & 127;
    int k_tile = blk >> 2;
    int k_in = blk & 3;
    int sub_r = m_in & 31;
    int sub_g = m_in >> 5;
    return ((size_t)m_tile * num_k_tiles + k_tile) * 512 + sub_r * 16 + sub_g * 4 + k_in;
}

__device__ __forceinline__ uint8_t muse_float_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = (ax < 0.25f) ? 0u
                : (ax < 0.75f) ? 1u
                : (ax < 1.25f) ? 2u
                : (ax < 1.75f) ? 3u
                : (ax < 2.50f) ? 4u
                : (ax < 3.50f) ? 5u
                : (ax < 5.00f) ? 6u : 7u;
    return sign | mag;
}

// Fused SwiGLU + NVFP4 activation quantization (swizzled UE4M3, zero-memset!):
// Eliminates ws.act write+read (8.5 GB DRAM traffic per 2K chunk) + 52 launches!
// Optional `col_scale` (NVFP4 gate_up row_scale, length 2*I) folds `row_scale * 0.125f` to eliminate scale_rows_bf16!
__global__ void muse_silu_mul_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gu,   // [T, 2*I]
    uint8_t* __restrict__ dst_fp4,          // [T, I/2]
    uint8_t* __restrict__ dst_scale_swz,    // swizzled 128x4 UE4M3
    int T, int I, int num_k_tiles,
    const float* __restrict__ col_scale
) {
    int row = blockIdx.x;
    int num_blks = I >> 4;
    if (row >= T) {
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            dst_scale_swz[muse_swizzle_ue4m3_idx(row, b, num_k_tiles)] = 0;
        }
        return;
    }
    constexpr float s2 = 0.125f;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    const float g_sc = col_scale ? (__ldg(&col_scale[0]) * s2) : 1.0f;
    const float u_sc = col_scale ? (__ldg(&col_scale[I]) * s2) : 1.0f;
    const uint4* gr = reinterpret_cast<const uint4*>(gu + (size_t)row * 2 * I);
    const uint4* ur = reinterpret_cast<const uint4*>(gu + (size_t)row * 2 * I + I);
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (I >> 1));

    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        uint4 g0 = __ldg(&gr[b * 2 + 0]), g1 = __ldg(&gr[b * 2 + 1]);
        uint4 u0 = __ldg(&ur[b * 2 + 0]), u1 = __ldg(&ur[b * 2 + 1]);
        const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gb0[j]), uf = __bfloat1622float2(ub0[j]);
            float gx = gf.x * g_sc, gy = gf.y * g_sc;
            float ux = uf.x * u_sc, uy = uf.y * u_sc;
            float v0 = muse_bf16_round(muse_bf16_round(gx / (1.0f + __expf(-gx))) * ux);
            float v1 = muse_bf16_round(muse_bf16_round(gy / (1.0f + __expf(-gy))) * uy);
            vals[j * 2 + 0] = v0; vals[j * 2 + 1] = v1;
            bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gb1[j]), uf = __bfloat1622float2(ub1[j]);
            float gx = gf.x * g_sc, gy = gf.y * g_sc;
            float ux = uf.x * u_sc, uy = uf.y * u_sc;
            float v0 = muse_bf16_round(muse_bf16_round(gx / (1.0f + __expf(-gx))) * ux);
            float v1 = muse_bf16_round(muse_bf16_round(gy / (1.0f + __expf(-gy))) * uy);
            vals[8 + j * 2 + 0] = v0; vals[8 + j * 2 + 1] = v1;
            bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
        __nv_fp8_e4m3 qsc(raw_sc);
        dst_scale_swz[muse_swizzle_ue4m3_idx(row, b, num_k_tiles)] = qsc.__x;
        float eff_sc = (float)qsc * s2;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = muse_float_to_e2m1(vals[j * 2 + 0] * inv_sc);
            uint8_t hi = muse_float_to_e2m1(vals[j * 2 + 1] * inv_sc);
            out_b[j] = lo | (hi << 4);
        }
        drow[b] = *reinterpret_cast<const uint2*>(out_b);
    }
}

// Fast NVFP4 group-16 -> rowwise FP8 E4M3FN dequant for Blackwell FP8 Tensor-Core prefill (qkvg / o):
// Writes HALF the DRAM bytes of BF16 dequant and feeds 170+ TFLOPS cublaslt_gemm_fp8_nt!
__global__ void __launch_bounds__(256, 4) muse_dequant_nvfp4_to_fp8_rowwise_kernel(
    const uint8_t* __restrict__ w_fp4,       // [N, K/2]
    const uint8_t* __restrict__ w_scale,     // [N, K/16] FP8 E4M3
    const float* __restrict__ w_row_scale,   // [N] F32
    uint8_t* __restrict__ dst_fp8,           // [N, K] FP8 E4M3
    float* __restrict__ dst_row_scale,       // [N] F32
    int N, int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int num_blks = K >> 4;
    const uint8_t* srow = w_scale + (size_t)row * num_blks;
    float max_sc = 0.0f;
    for (int b = tid; b < num_blks; b += 256) {
        max_sc = fmaxf(max_sc, fabsf(muse_fp8_to_f32(__ldg(&srow[b]))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_sc = fmaxf(max_sc, __shfl_xor_sync(0xffffffffu, max_sc, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = max_sc;
    __syncthreads();
    if (wid == 0) {
        float m = lane < 8 ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();
    float eff_sc = fmaxf(s_max[0] * (6.0f / 448.0f), 1e-12f);
    if (tid == 0) dst_row_scale[row] = eff_sc * w_row_scale[row];
    float inv_sc = 1.0f / eff_sc;

    const uint2* wrow = reinterpret_cast<const uint2*>(w_fp4 + (size_t)row * (K >> 1));
    uint4* drow = reinterpret_cast<uint4*>(dst_fp8 + (size_t)row * K);
    for (int b = tid; b < num_blks; b += 256) {
        float mult = muse_fp8_to_f32(__ldg(&srow[b])) * inv_sc;
        uint2 packed = __ldg(&wrow[b]);
        uint8_t out_b[16];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t word = (g == 0) ? packed.x : packed.y;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((word >> (j * 8)) & 0xFF), __NV_E2M1);
                float2 f = __half22float2(__half2(h2));
                __nv_fp8_e4m3 q0(f.x * mult), q1(f.y * mult);
                out_b[g * 8 + j * 2 + 0] = q0.__x;
                out_b[g * 8 + j * 2 + 1] = q1.__x;
            }
        }
        drow[b] = *reinterpret_cast<const uint4*>(out_b);
    }
}

__global__ void muse_softcap_kernel(float* __restrict__ x, int64_t n, float mult, float cap) {
    float inv_cap = mult / cap;
    int64_t n4 = n >> 2;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = reinterpret_cast<float4*>(x)[i];
        v.x = tanhf(v.x * inv_cap) * cap;
        v.y = tanhf(v.y * inv_cap) * cap;
        v.z = tanhf(v.z * inv_cap) * cap;
        v.w = tanhf(v.w * inv_cap) * cap;
        reinterpret_cast<float4*>(x)[i] = v;
    } else if (i == n4) {
        for (int64_t j = n4 << 2; j < n; ++j) {
            x[j] = tanhf(x[j] * inv_cap) * cap;
        }
    }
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

__device__ __forceinline__ float muse_clamped_relu2(float x, float scale, float inv_scale) {
    if (x <= 0.0f) return 0.0f;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_scale));
    float c = scale * t;
    return c * c;
}

// Dedicated M=1 W4A16 GEMV directly on MMA-repacked Wm/Sm (N/8 blocks x 128 threads, 128 B SMEM,
// 0 extra VRAM, saturates all 48 SMs even for N=768 routed_down_proj and N=3072 projections!).
template <bool OUT_F32, bool DO_RELU2 = false>
__global__ void __launch_bounds__(128, 8) muse_nvfp4_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ Wm, const uint2* __restrict__ Sm, const float* __restrict__ row_scale,
    void* __restrict__ C, int N, int K, float clamp_scale = 0.0f, float inv_clamp = 0.0f
) {
    __shared__ float red[4][8];
    const int b = blockIdx.x >> 2;
    const int j = blockIdx.x & 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int n_chunks = K / 128;
    const __nv_bfloat162* A0 = reinterpret_cast<const __nv_bfloat162*>(A);
    float acc = 0.0f;

    for (int ch = warp; ch < n_chunks; ch += 4) {
        const int64_t tile = ((int64_t)b * n_chunks + ch) * 4 + j;
        uint4 w = muse_ldcs_u4(Wm + tile * 32 + lane);
        uint2 s = __ldg(Sm + tile * 8 + g);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kw = (ch * 128 + ks * 16) / 2 + c;
            float2 x0 = __bfloat1622float2(__ldg(A0 + kw));
            float2 x1 = __bfloat1622float2(__ldg(A0 + kw + 4));
            uint32_t word = (ks < 2) ? w.x : (ks < 4) ? w.y : (ks < 6) ? w.z : w.w;
            uint32_t sh = (ks & 1) * 16;
            uint32_t sword = (ks < 4) ? s.x : s.y;
            float sc = muse_fp8_to_f32((uint8_t)(sword >> ((ks & 3) * 8)));
            float2 f0 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((word >> sh) & 0xFFu), __NV_E2M1)));
            float2 f1 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((word >> (sh + 8)) & 0xFFu), __NV_E2M1)));
            acc = fmaf(sc, fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, f1.y * x1.y))), acc);
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (c == 0) red[warp][g] = acc;
    __syncthreads();
    if (threadIdx.x < 8) {
        int r = threadIdx.x;
        float v = red[0][r] + red[1][r] + red[2][r] + red[3][r];
        int n = b * 32 + j * 8 + r;
        v *= __ldg(&row_scale[n]);
        if constexpr (DO_RELU2) v = muse_clamped_relu2(v, clamp_scale, inv_clamp);
        if constexpr (OUT_F32) ((float*)C)[n] = v;
        else ((__nv_bfloat16*)C)[n] = __float2bfloat16(v);
    }
}

// Small-N specialization of muse_nvfp4_mma_gemm_kernel for N <= 1536 (e.g. N=768 routed_down_proj):
// Uses N/(8*J_TILES) blocks x 128 threads (4 warps split K) so all 48 SMs stay saturated with tiny SMEM!
template <bool OUT_F32, bool M_LE_8, bool DO_SOFTCAP, int J_TILES>
__global__ void __launch_bounds__(128) muse_nvfp4_mma_gemm_smalln_kernel(
    const __nv_bfloat16* __restrict__ A, int M, int lda,
    const uint4* __restrict__ Wm, const uint2* __restrict__ Sm, const float* __restrict__ row_scale,
    void* __restrict__ C, int ldc, int N, int K, float sc_mult, float sc_cap
) {
    constexpr int RED_COLS = M_LE_8 ? (J_TILES * 2 + 1) : (J_TILES * 4 + 1);
    __shared__ float red[4][32][RED_COLS];
    constexpr int SUBS = 4 / J_TILES;
    const int b32 = blockIdx.x / SUBS;
    const int j0 = (blockIdx.x % SUBS) * J_TILES;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int n_chunks = K / 128;
    const bool rA = g < M;
    const bool rB = !M_LE_8 && (g + 8 < M);
    const uint32_t* A0 = reinterpret_cast<const uint32_t*>(A + (size_t)(rA ? g : 0) * lda);
    const uint32_t* A1 = reinterpret_cast<const uint32_t*>(A + (size_t)(rB ? g + 8 : 0) * lda);
    float acc[J_TILES][4];
    #pragma unroll
    for (int j = 0; j < J_TILES; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f; }

    for (int ch = warp; ch < n_chunks; ch += 4) {
        const int64_t tile = ((int64_t)b32 * n_chunks + ch) * 4 + j0;
        uint4 w[J_TILES];
        uint2 s[J_TILES];
        #pragma unroll
        for (int j = 0; j < J_TILES; ++j) {
            w[j] = muse_ldcs_u4(Wm + (tile + j) * 32 + lane);
            s[j] = __ldg(Sm + (tile + j) * 8 + g);
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kw = (ch * 128 + ks * 16) / 2 + c;
            uint32_t a0 = rA ? __ldg(A0 + kw) : 0u;
            uint32_t a1 = rB ? __ldg(A1 + kw) : 0u;
            uint32_t a2 = rA ? __ldg(A0 + kw + 4) : 0u;
            uint32_t a3 = rB ? __ldg(A1 + kw + 4) : 0u;
            #pragma unroll
            for (int j = 0; j < J_TILES; ++j) {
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
    if constexpr (M_LE_8) {
        #pragma unroll
        for (int j = 0; j < J_TILES; ++j) {
            red[warp][lane][j * 2 + 0] = acc[j][0];
            red[warp][lane][j * 2 + 1] = acc[j][1];
        }
    } else {
        #pragma unroll
        for (int j = 0; j < J_TILES; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc[j][e];
        }
    }
    __syncthreads();
    const float inv_cap = DO_SOFTCAP ? (sc_mult / sc_cap) : 0.0f;
    if constexpr (M_LE_8) {
        constexpr int TOTAL = 32 * J_TILES * 2;
        if (threadIdx.x < TOTAL) {
            int o = threadIdx.x;
            int ln = o / (J_TILES * 2), je = o % (J_TILES * 2);
            float v = (red[0][ln][je] + red[1][ln][je]) + (red[2][ln][je] + red[3][ln][je]);
            int j = je >> 1, e = je & 1;
            int gg = ln >> 2, cc = ln & 3;
            int m = gg;
            int n = b32 * 32 + (j0 + j) * 8 + 2 * cc + e;
            if (m < M) {
                v *= __ldg(&row_scale[n]);
                if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
                if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
                else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
            }
        }
    } else {
        constexpr int REPS = J_TILES;
        #pragma unroll
        for (int rep = 0; rep < REPS; ++rep) {
            int o = threadIdx.x + rep * 128;
            int ln = o / (J_TILES * 4), je = o % (J_TILES * 4);
            float v = (red[0][ln][je] + red[1][ln][je]) + (red[2][ln][je] + red[3][ln][je]);
            int j = je >> 2, e = je & 3;
            int gg = ln >> 2, cc = ln & 3;
            int m = gg + ((e >> 1) ? 8 : 0);
            int n = b32 * 32 + (j0 + j) * 8 + 2 * cc + (e & 1);
            if (m < M) {
                v *= __ldg(&row_scale[n]);
                if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
                if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
                else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
            }
        }
    }
}

template <bool OUT_F32, bool DO_SOFTCAP, int J_TILES>
__global__ void __launch_bounds__(128) muse_nvfp4_mma_gemm_m32_smalln_kernel(
    const __nv_bfloat16* __restrict__ A, int M, int lda,
    const uint4* __restrict__ Wm, const uint2* __restrict__ Sm, const float* __restrict__ row_scale,
    void* __restrict__ C, int ldc, int N, int K, float sc_mult, float sc_cap
) {
    __shared__ float red[4][32][J_TILES * 4 + 1];
    constexpr int SUBS = 4 / J_TILES;
    const int b32 = blockIdx.x / SUBS;
    const int j0 = (blockIdx.x % SUBS) * J_TILES;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int n_chunks = K / 128;
    const bool r2 = (g + 16) < M;
    const bool r3 = (g + 24) < M;
    const uint32_t* A0 = reinterpret_cast<const uint32_t*>(A + (size_t)g * lda);
    const uint32_t* A1 = reinterpret_cast<const uint32_t*>(A + (size_t)(g + 8) * lda);
    const uint32_t* A2 = reinterpret_cast<const uint32_t*>(A + (size_t)(r2 ? (g + 16) : 0) * lda);
    const uint32_t* A3 = reinterpret_cast<const uint32_t*>(A + (size_t)(r3 ? (g + 24) : 0) * lda);
    float acc0[J_TILES][4], acc1[J_TILES][4];
    #pragma unroll
    for (int j = 0; j < J_TILES; ++j) {
        acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.0f;
        acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.0f;
    }

    for (int ch = warp; ch < n_chunks; ch += 4) {
        const int64_t tile = ((int64_t)b32 * n_chunks + ch) * 4 + j0;
        uint4 w[J_TILES];
        uint2 s[J_TILES];
        #pragma unroll
        for (int j = 0; j < J_TILES; ++j) {
            w[j] = muse_ldcs_u4(Wm + (tile + j) * 32 + lane);
            s[j] = __ldg(Sm + (tile + j) * 8 + g);
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kw = (ch * 128 + ks * 16) / 2 + c;
            uint32_t a0 = __ldg(A0 + kw), a1 = __ldg(A1 + kw);
            uint32_t a2 = __ldg(A0 + kw + 4), a3 = __ldg(A1 + kw + 4);
            uint32_t c0 = r2 ? __ldg(A2 + kw) : 0u, c1 = r3 ? __ldg(A3 + kw) : 0u;
            uint32_t c2 = r2 ? __ldg(A2 + kw + 4) : 0u, c3 = r3 ? __ldg(A3 + kw + 4) : 0u;
            #pragma unroll
            for (int j = 0; j < J_TILES; ++j) {
                uint32_t word = (ks < 2) ? w[j].x : (ks < 4) ? w[j].y : (ks < 6) ? w[j].z : w[j].w;
                uint32_t sh = (ks & 1) * 16;
                uint32_t sword = (ks < 4) ? s[j].x : s[j].y;
                float sc = muse_fp8_to_f32((uint8_t)(sword >> ((ks & 3) * 8)));
                uint32_t b0 = muse_deq_fp4x2_bf16(word >> sh, sc);
                uint32_t b1 = muse_deq_fp4x2_bf16(word >> (sh + 8), sc);
                muse_mma_bf16(acc0[j], a0, a1, a2, a3, b0, b1);
                muse_mma_bf16(acc1[j], c0, c1, c2, c3, b0, b1);
            }
        }
    }
    const float inv_cap = DO_SOFTCAP ? (sc_mult / sc_cap) : 0.0f;
    #pragma unroll
    for (int j = 0; j < J_TILES; ++j) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc0[j][e];
    }
    __syncthreads();
    #pragma unroll
    for (int rep = 0; rep < J_TILES; ++rep) {
        int o = threadIdx.x + rep * 128;
        int ln = o / (J_TILES * 4), je = o % (J_TILES * 4);
        float v = (red[0][ln][je] + red[1][ln][je]) + (red[2][ln][je] + red[3][ln][je]);
        int j = je >> 2, e = je & 3;
        int gg = ln >> 2, cc = ln & 3;
        int m = gg + ((e >> 1) ? 8 : 0);
        int n = b32 * 32 + (j0 + j) * 8 + 2 * cc + (e & 1);
        v *= __ldg(&row_scale[n]);
        if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
        if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
        else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < J_TILES; ++j) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc1[j][e];
    }
    __syncthreads();
    #pragma unroll
    for (int rep = 0; rep < J_TILES; ++rep) {
        int o = threadIdx.x + rep * 128;
        int ln = o / (J_TILES * 4), je = o % (J_TILES * 4);
        float v = (red[0][ln][je] + red[1][ln][je]) + (red[2][ln][je] + red[3][ln][je]);
        int j = je >> 2, e = je & 3;
        int gg = ln >> 2, cc = ln & 3;
        int m = 16 + gg + ((e >> 1) ? 8 : 0);
        int n = b32 * 32 + (j0 + j) * 8 + 2 * cc + (e & 1);
        if (m < M) {
            v *= __ldg(&row_scale[n]);
            if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
            if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
            else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
        }
    }
}

// Grid: N/32 blocks x 256 threads (8 warps split K). C[M, N] (+ ldc) = A[M, K] W^T * row_scale.
// Specialized for M <= 8 (halves SMEM 17.4 -> 9.2 KiB, skips A1 loads & half epilogue) + optional fused softcap.
template <bool OUT_F32, bool M_LE_8, bool DO_SOFTCAP, bool DO_RELU2 = false>
__global__ void __launch_bounds__(256) muse_nvfp4_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ A, int M, int lda,
    const uint4* __restrict__ Wm, const uint2* __restrict__ Sm, const float* __restrict__ row_scale,
    void* __restrict__ C, int ldc, int N, int K, float sc_mult, float sc_cap
) {
    constexpr int RED_COLS = M_LE_8 ? 9 : 17;
    __shared__ float red[8][32][RED_COLS];
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int n_chunks = K / 128;
    const bool rA = g < M;
    const bool rB = !M_LE_8 && (g + 8 < M);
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
            const int kw = (ch * 128 + ks * 16) / 2 + c;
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
    if constexpr (M_LE_8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            red[warp][lane][j * 2 + 0] = acc[j][0];
            red[warp][lane][j * 2 + 1] = acc[j][1];
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc[j][e];
        }
    }
    __syncthreads();
    const float inv_cap = DO_SOFTCAP ? (sc_mult / sc_cap) : 0.0f;
    if constexpr (M_LE_8) {
        int o = threadIdx.x; // 0..255 -> 32 lanes x 8 (j*2 + e)
        int ln = o >> 3, je = o & 7;
        float v = 0.0f;
        #pragma unroll
        for (int w8 = 0; w8 < 8; ++w8) v += red[w8][ln][je];
        int j = je >> 1, e = je & 1;
        int gg = ln >> 2, cc = ln & 3;
        int m = gg;
        int n = b * 32 + j * 8 + 2 * cc + e;
        if (m < M) {
            v *= __ldg(&row_scale[n]);
            if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
            if constexpr (DO_RELU2) v = muse_clamped_relu2(v, sc_mult, sc_cap);
            if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
            else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
        }
    } else {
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
                v *= __ldg(&row_scale[n]);
                if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
                if constexpr (DO_RELU2) v = muse_clamped_relu2(v, sc_mult, sc_cap);
                if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
                else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
            }
        }
    }
}

// Single-pass W4A16 NVFP4 MMA GEMM for 17 <= M <= 32: reads Wm/Sm ONCE for up to 32 rows,
// reusing the 17.4 KiB SMEM reduction buffer in two phases (rows 0..15, then 16..31).
template <bool OUT_F32, bool DO_SOFTCAP, bool DO_RELU2 = false>
__global__ void __launch_bounds__(256) muse_nvfp4_mma_gemm_m32_kernel(
    const __nv_bfloat16* __restrict__ A, int M, int lda,
    const uint4* __restrict__ Wm, const uint2* __restrict__ Sm, const float* __restrict__ row_scale,
    void* __restrict__ C, int ldc, int N, int K, float sc_mult, float sc_cap
) {
    __shared__ float red[8][32][17];
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int n_chunks = K / 128;
    const bool r2 = (g + 16) < M;
    const bool r3 = (g + 24) < M;
    const uint32_t* A0 = reinterpret_cast<const uint32_t*>(A + (size_t)g * lda);
    const uint32_t* A1 = reinterpret_cast<const uint32_t*>(A + (size_t)(g + 8) * lda);
    const uint32_t* A2 = reinterpret_cast<const uint32_t*>(A + (size_t)(r2 ? (g + 16) : 0) * lda);
    const uint32_t* A3 = reinterpret_cast<const uint32_t*>(A + (size_t)(r3 ? (g + 24) : 0) * lda);
    float acc0[4][4], acc1[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.0f;
        acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.0f;
    }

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
            const int kw = (ch * 128 + ks * 16) / 2 + c;
            uint32_t a0 = __ldg(A0 + kw), a1 = __ldg(A1 + kw);
            uint32_t a2 = __ldg(A0 + kw + 4), a3 = __ldg(A1 + kw + 4);
            uint32_t c0 = r2 ? __ldg(A2 + kw) : 0u, c1 = r3 ? __ldg(A3 + kw) : 0u;
            uint32_t c2 = r2 ? __ldg(A2 + kw + 4) : 0u, c3 = r3 ? __ldg(A3 + kw + 4) : 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t word = (ks < 2) ? w[j].x : (ks < 4) ? w[j].y : (ks < 6) ? w[j].z : w[j].w;
                uint32_t sh = (ks & 1) * 16;
                uint32_t sword = (ks < 4) ? s[j].x : s[j].y;
                float sc = muse_fp8_to_f32((uint8_t)(sword >> ((ks & 3) * 8)));
                uint32_t b0 = muse_deq_fp4x2_bf16(word >> sh, sc);
                uint32_t b1 = muse_deq_fp4x2_bf16(word >> (sh + 8), sc);
                muse_mma_bf16(acc0[j], a0, a1, a2, a3, b0, b1);
                muse_mma_bf16(acc1[j], c0, c1, c2, c3, b0, b1);
            }
        }
    }
    const float inv_cap = DO_SOFTCAP ? (sc_mult / sc_cap) : 0.0f;
    // Phase 0: rows 0..15
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc0[j][e];
    }
    __syncthreads();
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
        v *= __ldg(&row_scale[n]);
        if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
        if constexpr (DO_RELU2) v = muse_clamped_relu2(v, sc_mult, sc_cap);
        if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
        else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
    }
    __syncthreads();
    // Phase 1: rows 16..31
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc1[j][e];
    }
    __syncthreads();
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int o = threadIdx.x + rep * 256;
        int ln = o >> 4, je = o & 15;
        float v = 0.0f;
        #pragma unroll
        for (int w8 = 0; w8 < 8; ++w8) v += red[w8][ln][je];
        int j = je >> 2, e = je & 3;
        int gg = ln >> 2, cc = ln & 3;
        int m = 16 + gg + ((e >> 1) ? 8 : 0);
        int n = b * 32 + j * 8 + 2 * cc + (e & 1);
        if (m < M) {
            v *= __ldg(&row_scale[n]);
            if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
            if constexpr (DO_RELU2) v = muse_clamped_relu2(v, sc_mult, sc_cap);
            if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
            else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
        }
    }
}

// Quantize a BF16 weight matrix [N, K] (K % 16 == 0) to ModelOpt NVFP4 (block-16 E2M1 + FP8 E4M3
// block scales + per-row FP32 scale). Used at model load to compress drafter conv_proj weights (4x smaller).
__global__ void __launch_bounds__(256) muse_quant_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scale_fp8,
    float* __restrict__ dst_row_scale,
    int K
) {
    __shared__ float s_max[8];
    const int row = blockIdx.x;
    const int num_blks = K >> 4;
    const uint4* srow = reinterpret_cast<const uint4*>(src + (size_t)row * K);
    float rmax = 0.0f;
    for (int b = threadIdx.x; b < num_blks; b += 256) {
        uint4 v0 = srow[b * 2 + 0], v1 = srow[b * 2 + 1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
            rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_down_sync(0xffffffff, rmax, off));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_max[w]);
        // Keep FP8 E4M3 block scales comfortably inside [0..256] (well below 448 saturation)
        float s2 = fmaxf(m / (6.0f * 256.0f), 1e-6f);
        s_max[0] = s2;
        dst_row_scale[row] = s2;
    }
    __syncthreads();
    const float s2 = s_max[0];
    const float inv_6_s2 = 1.0f / (6.0f * s2);
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
    uint8_t* sc_row = dst_scale_fp8 + (size_t)row * num_blks;
    for (int b = threadIdx.x; b < num_blks; b += 256) {
        uint4 v0 = srow[b * 2 + 0], v1 = srow[b * 2 + 1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]), f1 = __bfloat1622float2(p1[j]);
            vals[j * 2 + 0] = f0.x; vals[j * 2 + 1] = f0.y;
            vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
        __nv_fp8_e4m3 qsc(raw_sc);
        sc_row[b] = qsc.__x;
        float eff_sc = (float)qsc * s2;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = muse_float_to_e2m1(vals[j * 2 + 0] * inv_sc);
            uint8_t hi = muse_float_to_e2m1(vals[j * 2 + 1] * inv_sc);
            out_b[j] = lo | (hi << 4);
        }
        drow[b] = *reinterpret_cast<const uint2*>(out_b);
    }
}

// Single-pass W4A16 NVFP4 MMA GEMM for 33 <= M <= 64: reads Wm/Sm ONCE for up to 64 rows,
// reusing the 17.4 KiB SMEM reduction buffer in four phases (rows 0..15, 16..31, 32..47, 48..63).
template <bool OUT_F32, bool DO_SOFTCAP>
__global__ void __launch_bounds__(256) muse_nvfp4_mma_gemm_m64_kernel(
    const __nv_bfloat16* __restrict__ A, int M, int lda,
    const uint4* __restrict__ Wm, const uint2* __restrict__ Sm, const float* __restrict__ row_scale,
    void* __restrict__ C, int ldc, int N, int K, float sc_mult, float sc_cap
) {
    __shared__ float red[8][32][17];
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int n_chunks = K / 128;
    const bool r4 = (g + 32) < M, r5 = (g + 40) < M;
    const bool r6 = (g + 48) < M, r7 = (g + 56) < M;
    const uint32_t* A0 = reinterpret_cast<const uint32_t*>(A + (size_t)g * lda);
    const uint32_t* A1 = reinterpret_cast<const uint32_t*>(A + (size_t)(g + 8) * lda);
    const uint32_t* A2 = reinterpret_cast<const uint32_t*>(A + (size_t)(g + 16) * lda);
    const uint32_t* A3 = reinterpret_cast<const uint32_t*>(A + (size_t)(g + 24) * lda);
    const uint32_t* A4 = reinterpret_cast<const uint32_t*>(A + (size_t)(r4 ? (g + 32) : 0) * lda);
    const uint32_t* A5 = reinterpret_cast<const uint32_t*>(A + (size_t)(r5 ? (g + 40) : 0) * lda);
    const uint32_t* A6 = reinterpret_cast<const uint32_t*>(A + (size_t)(r6 ? (g + 48) : 0) * lda);
    const uint32_t* A7 = reinterpret_cast<const uint32_t*>(A + (size_t)(r7 ? (g + 56) : 0) * lda);
    float acc[4][4][4];
    #pragma unroll
    for (int ph = 0; ph < 4; ++ph)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[ph][j][0] = acc[ph][j][1] = acc[ph][j][2] = acc[ph][j][3] = 0.0f;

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
            const int kw = (ch * 128 + ks * 16) / 2 + c;
            uint32_t a0 = __ldg(A0 + kw), a1 = __ldg(A1 + kw), a2 = __ldg(A0 + kw + 4), a3 = __ldg(A1 + kw + 4);
            uint32_t b0a = __ldg(A2 + kw), b1a = __ldg(A3 + kw), b2a = __ldg(A2 + kw + 4), b3a = __ldg(A3 + kw + 4);
            uint32_t c0 = r4 ? __ldg(A4 + kw) : 0u, c1 = r5 ? __ldg(A5 + kw) : 0u;
            uint32_t c2 = r4 ? __ldg(A4 + kw + 4) : 0u, c3 = r5 ? __ldg(A5 + kw + 4) : 0u;
            uint32_t d0 = r6 ? __ldg(A6 + kw) : 0u, d1 = r7 ? __ldg(A7 + kw) : 0u;
            uint32_t d2 = r6 ? __ldg(A6 + kw + 4) : 0u, d3 = r7 ? __ldg(A7 + kw + 4) : 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t word = (ks < 2) ? w[j].x : (ks < 4) ? w[j].y : (ks < 6) ? w[j].z : w[j].w;
                uint32_t sh = (ks & 1) * 16;
                uint32_t sword = (ks < 4) ? s[j].x : s[j].y;
                float sc = muse_fp8_to_f32((uint8_t)(sword >> ((ks & 3) * 8)));
                uint32_t wb0 = muse_deq_fp4x2_bf16(word >> sh, sc);
                uint32_t wb1 = muse_deq_fp4x2_bf16(word >> (sh + 8), sc);
                muse_mma_bf16(acc[0][j], a0, a1, a2, a3, wb0, wb1);
                muse_mma_bf16(acc[1][j], b0a, b1a, b2a, b3a, wb0, wb1);
                muse_mma_bf16(acc[2][j], c0, c1, c2, c3, wb0, wb1);
                muse_mma_bf16(acc[3][j], d0, d1, d2, d3, wb0, wb1);
            }
        }
    }
    const float inv_cap = DO_SOFTCAP ? (sc_mult / sc_cap) : 0.0f;
    #pragma unroll
    for (int ph = 0; ph < 4; ++ph) {
        if (ph > 0) __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) red[warp][lane][j * 4 + e] = acc[ph][j][e];
        }
        __syncthreads();
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int o = threadIdx.x + rep * 256;
            int ln = o >> 4, je = o & 15;
            float v = 0.0f;
            #pragma unroll
            for (int w8 = 0; w8 < 8; ++w8) v += red[w8][ln][je];
            int j = je >> 2, e = je & 3;
            int gg = ln >> 2, cc = ln & 3;
            int m = ph * 16 + gg + ((e >> 1) ? 8 : 0);
            int n = b * 32 + j * 8 + 2 * cc + (e & 1);
            if (m < M) {
                v *= __ldg(&row_scale[n]);
                if constexpr (DO_SOFTCAP) v = tanhf(v * inv_cap) * sc_cap;
                if constexpr (OUT_F32) ((float*)C)[(size_t)m * ldc + n] = v;
                else ((__nv_bfloat16*)C)[(size_t)m * ldc + n] = __float2bfloat16(v);
            }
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
    if ((H & 7) == 0 && (H >> 3) <= MN_T * MN_V4) {
        muse_rmsnorm_fast_kernel<<<T, MN_T, 0, tortoise_get_stream()>>>((const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, H, eps);
        return;
    }
    muse_rmsnorm_kernel<<<T, 256, 0, tortoise_get_stream()>>>((const __nv_bfloat16*)x, w, (__nv_bfloat16*)out, H, eps);
}

void launch_muse_norm_add_norm(void* resid, const void* y, const float* w1, float eps1,
                               const float* w2, float eps2, void* h, int T, int H,
                               const float* y_row_scale, const float* y_col_scale, float y_scalar_scale) {
    if ((H & 7) == 0 && (H >> 3) <= MN_T * MN_V4) {
        muse_norm_add_norm_fast_kernel<<<T, MN_T, 0, tortoise_get_stream()>>>(
            (__nv_bfloat16*)resid, (const __nv_bfloat16*)y, w1, eps1, w2, eps2, (__nv_bfloat16*)h, H,
            y_row_scale, y_col_scale, y_scalar_scale);
        return;
    }
    muse_norm_add_norm_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)resid, (const __nv_bfloat16*)y, w1, eps1, w2, eps2, (__nv_bfloat16*)h, H,
        y_row_scale, y_col_scale, y_scalar_scale);
}

void launch_muse_qk_prep_tree(const void* qkvg, int ld, void* q_out, void* k_new, void* v_new,
                              void* k_cache, void* v_cache, int cap,
                              int T, int nq, int nkv, int p0, const int* d_p0, const float* inv_freq, float q_scale, float eps,
                              const float* qkvg_row_scale, const float* qkvg_col_scale, const int* tree) {
    int units = T * (nq + 2 * nkv);
    muse_qk_prep_kernel<<<(units + 3) / 4, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkvg, ld, (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_new, (__nv_bfloat16*)v_new,
        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, cap,
        T, nq, nkv, p0, d_p0, inv_freq, q_scale, eps, qkvg_row_scale, qkvg_col_scale, tree);
}

void launch_muse_qk_prep(const void* qkvg, int ld, void* q_out, void* k_new, void* v_new,
                         void* k_cache, void* v_cache, int cap,
                         int T, int nq, int nkv, int p0, const int* d_p0, const float* inv_freq, float q_scale, float eps,
                         const float* qkvg_row_scale, const float* qkvg_col_scale) {
    launch_muse_qk_prep_tree(qkvg, ld, q_out, k_new, v_new, k_cache, v_cache, cap,
                             T, nq, nkv, p0, d_p0, inv_freq, q_scale, eps, qkvg_row_scale, qkvg_col_scale, nullptr);
}

void launch_muse_kv_store_strided(const void* k_new, const void* v_new, int src_stride,
                                  void* k_cache, void* v_cache,
                                  int T, int row_elems, int p0, const int* d_p0, int cap) {
    int t0 = T > cap ? T - cap : 0;
    int total = (T - t0) * (row_elems / 8);
    if (total <= 0) return;
    muse_kv_store_kernel<<<(total + 255) / 256, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, src_stride,
        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache,
        T, row_elems, p0, d_p0, cap);
}

void launch_muse_kv_store(const void* k_new, const void* v_new, void* k_cache, void* v_cache,
                          int T, int row_elems, int p0, const int* d_p0, int cap) {
    launch_muse_kv_store_strided(k_new, v_new, row_elems, k_cache, v_cache, T, row_elems, p0, d_p0, cap);
}

void launch_muse_quant_bf16_to_nvfp4(const void* src, uint8_t* dst_fp4, uint8_t* dst_scale_fp8, float* dst_row_scale, int N, int K) {
    muse_quant_bf16_to_nvfp4_kernel<<<N, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, dst_fp4, dst_scale_fp8, dst_row_scale, K);
}

void launch_muse_attn_tree(const void* q, const void* k_cache, const void* v_cache, int cap,
                           const void* k_new, const void* v_new, int T, int p0, const int* d_p0, int window, int nq, int nkv,
                           float scale, int n_split, float* part_o, float* part_ml,
                           void* out, const void* gate, int gate_ld,
                           const float* gate_row_scale, const float* gate_col_scale, const int* tree) {
    int group = nq / nkv;
    float scale_log2 = scale * 1.4426950408889634f;
    if (T > 64 && n_split == 1 && !tree) {
        int row_tiles = (T * group + 127) / 128;
        dim3 grid(nkv, row_tiles, 1);
        muse_attn_kernel<8><<<grid, 256, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, cap,
            (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, T, p0, d_p0, window, nq, nkv, scale_log2,
            1, part_o, part_ml, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld,
            gate_row_scale, gate_col_scale, nullptr);
        return;
    }
    int row_tiles = (T * group + ATT_ROWS - 1) / ATT_ROWS;
    dim3 grid(nkv, row_tiles, n_split);
    muse_attn_kernel<4><<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, cap,
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, T, p0, d_p0, window, nq, nkv, scale_log2,
        n_split, part_o, part_ml, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld,
        gate_row_scale, gate_col_scale, tree);
    if (n_split > 1) {
        muse_attn_merge_kernel<<<T * nq, 128, 0, tortoise_get_stream()>>>(
            part_o, part_ml, n_split, T, nq, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld,
            gate_row_scale, gate_col_scale);
    }
}

void launch_muse_attn(const void* q, const void* k_cache, const void* v_cache, int cap,
                      const void* k_new, const void* v_new, int T, int p0, const int* d_p0, int window, int nq, int nkv,
                      float scale, int n_split, float* part_o, float* part_ml,
                      void* out, const void* gate, int gate_ld,
                      const float* gate_row_scale, const float* gate_col_scale) {
    launch_muse_attn_tree(q, k_cache, v_cache, cap, k_new, v_new, T, p0, d_p0, window, nq, nkv,
                          scale, n_split, part_o, part_ml, out, gate, gate_ld, gate_row_scale, gate_col_scale, nullptr);
}

void launch_muse_silu_mul(const void* gu, void* out, int T, int I) {
    int64_t total = (int64_t)T * (I >> 3);
    muse_silu_mul_kernel<<<(unsigned)((total + 255) / 256), 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)gu, (__nv_bfloat16*)out, T, I);
}

// Fused norm_add_norm + NVFP4 activation quantization (swizzled UE4M3, zero-memset!) for prefill M > 16:
// Eliminates ws.h write+read (2.8 GB per 2K chunk) + 52 quantize launches before gate_up!
// Grid: (T + 127) & ~127, Block: 256. Requires H % 16 == 0 and H <= 8192 (416 blocks for H=6656 -> 2 iters/thread!).
__global__ void __launch_bounds__(256, 4) muse_norm_add_norm_nvfp4_kernel(
    __nv_bfloat16* __restrict__ resid,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ w1, float eps1,
    const float* __restrict__ w2, float eps2,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_scale_swz,
    int T, int H, int num_k_tiles,
    const float* __restrict__ y_row_scale, const float* __restrict__ y_col_scale, float y_scalar_scale
) {
    int t = blockIdx.x;
    int num_blks = H >> 4;
    if (t >= T) {
        for (int b = threadIdx.x; b < num_blks; b += 256) {
            dst_scale_swz[muse_swizzle_ue4m3_idx(t, b, num_k_tiles)] = 0;
        }
        return;
    }
    __shared__ float s_red[8];
    const uint4* yr = reinterpret_cast<const uint4*>(y + (size_t)t * H);
    uint4* xr = reinterpret_cast<uint4*>(resid + (size_t)t * H);
    const float rs = (y_row_scale ? __ldg(&y_row_scale[t]) : 1.0f) * y_scalar_scale;
    const float4* ycs4 = reinterpret_cast<const float4*>(y_col_scale);
    uint4 vy[2][2], vr[2][2];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int b = threadIdx.x + k * 256;
        if (b < num_blks) {
            vy[k][0] = __ldg(&yr[b * 2 + 0]);
            vy[k][1] = __ldg(&yr[b * 2 + 1]);
            vr[k][0] = xr[b * 2 + 0];
            vr[k][1] = xr[b * 2 + 1];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int i = b * 2 + p;
                const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&vy[k][p]);
                if (ycs4) {
                    float4 sa = __ldg(&ycs4[i * 2 + 0]);
                    float4 sb = __ldg(&ycs4[i * 2 + 1]);
                    float sv[8] = {sa.x * rs, sa.y * rs, sa.z * rs, sa.w * rs, sb.x * rs, sb.y * rs, sb.z * rs, sb.w * rs};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(yb[j]);
                        float fx = f.x * sv[j * 2 + 0], fy = f.y * sv[j * 2 + 1];
                        ss = fmaf(fx, fx, fmaf(fy, fy, ss));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(yb[j]);
                        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
                    }
                }
            }
        }
    }
    ss = muse_block_sum_256_fast(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps1);
    const float4* w14 = reinterpret_cast<const float4*>(w1);
    float ss2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int b = threadIdx.x + k * 256;
        if (b < num_blks) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int i = b * 2 + p;
                const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&vy[k][p]);
                const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&vr[k][p]);
                float4 wa = __ldg(&w14[i * 2 + 0]);
                float4 wb = __ldg(&w14[i * 2 + 1]);
                float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                if (ycs4) {
                    float4 sa = __ldg(&ycs4[i * 2 + 0]);
                    float4 sb = __ldg(&ycs4[i * 2 + 1]);
                    wv[0] *= sa.x * rs; wv[1] *= sa.y * rs; wv[2] *= sa.z * rs; wv[3] *= sa.w * rs;
                    wv[4] *= sb.x * rs; wv[5] *= sb.y * rs; wv[6] *= sb.z * rs; wv[7] *= sb.w * rs;
                }
                uint4 nv;
                __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 yf = __bfloat1622float2(yb[j]);
                    float2 rf = __bfloat1622float2(rb[j]);
                    float a = muse_bf16_round(yf.x * inv * wv[j * 2 + 0]);
                    float bv = muse_bf16_round(yf.y * inv * wv[j * 2 + 1]);
                    nb[j] = __floats2bfloat162_rn(rf.x + a, rf.y + bv);
                    float2 nf = __bfloat1622float2(nb[j]);
                    ss2 = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss2));
                }
                xr[i] = nv;
                vr[k][p] = nv;
            }
        }
    }
    ss2 = muse_block_sum_256_fast(ss2, s_red);
    float inv2 = rsqrtf(ss2 / (float)H + eps2);
    const float4* w24 = reinterpret_cast<const float4*>(w2);
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * (H >> 1));
    constexpr float s2 = 0.125f;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int b = threadIdx.x + k * 256;
        if (b < num_blks) {
            float vals[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int i = b * 2 + p;
                const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&vr[k][p]);
                float4 wa = __ldg(&w24[i * 2 + 0]);
                float4 wb = __ldg(&w24[i * 2 + 1]);
                float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 rf = __bfloat1622float2(rb[j]);
                    float v0 = muse_bf16_round(rf.x * inv2 * wv[j * 2 + 0]);
                    float v1 = muse_bf16_round(rf.y * inv2 * wv[j * 2 + 1]);
                    vals[p * 8 + j * 2 + 0] = v0;
                    vals[p * 8 + j * 2 + 1] = v1;
                    bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
                }
            }
            float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
            __nv_fp8_e4m3 qsc(raw_sc);
            dst_scale_swz[muse_swizzle_ue4m3_idx(t, b, num_k_tiles)] = qsc.__x;
            float eff_sc = (float)qsc * s2;
            float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = muse_float_to_e2m1(vals[j * 2 + 0] * inv_sc);
                uint8_t hi = muse_float_to_e2m1(vals[j * 2 + 1] * inv_sc);
                out_b[j] = lo | (hi << 4);
            }
            drow[b] = *reinterpret_cast<const uint2*>(out_b);
        }
    }
}

// Fused norm_add_norm + rowwise FP8 E4M3FN activation quantization for prefill M > 16 before qkvg:
// Eliminates ws.h write+read (2.8 GB per 2K chunk) + 51 quantize_bf16_to_fp8_rowwise launches!
__global__ void __launch_bounds__(256, 4) muse_norm_add_norm_fp8_kernel(
    __nv_bfloat16* __restrict__ resid,
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ w1, float eps1,
    const float* __restrict__ w2, float eps2,
    uint8_t* __restrict__ dst_fp8, float* __restrict__ dst_scale,
    int H,
    const float* __restrict__ y_row_scale, const float* __restrict__ y_col_scale, float y_scalar_scale
) {
    __shared__ float s_red[8];
    int t = blockIdx.x;
    int H8 = H >> 3;
    const uint4* yr = reinterpret_cast<const uint4*>(y + (size_t)t * H);
    uint4* xr = reinterpret_cast<uint4*>(resid + (size_t)t * H);
    const float rs = (y_row_scale ? __ldg(&y_row_scale[t]) : 1.0f) * y_scalar_scale;
    const float4* ycs4 = reinterpret_cast<const float4*>(y_col_scale);
    uint4 vy[MN_V4], vr[MN_V4];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            vy[k] = __ldg(&yr[i]);
            vr[k] = xr[i];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&vy[k]);
            if (ycs4) {
                float4 sa = __ldg(&ycs4[i * 2 + 0]);
                float4 sb = __ldg(&ycs4[i * 2 + 1]);
                float sv[8] = {sa.x * rs, sa.y * rs, sa.z * rs, sa.w * rs, sb.x * rs, sb.y * rs, sb.z * rs, sb.w * rs};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b[j]);
                    float fx = f.x * sv[j * 2 + 0], fy = f.y * sv[j * 2 + 1];
                    ss = fmaf(fx, fx, fmaf(fy, fy, ss));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b[j]);
                    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
                }
            }
        }
    }
    ss = muse_block_sum_256_fast(ss, s_red);
    float inv = rsqrtf(ss / (float)H + eps1);
    const float4* w14 = reinterpret_cast<const float4*>(w1);
    float ss2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&vy[k]);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&vr[k]);
            float4 wa = __ldg(&w14[i * 2 + 0]);
            float4 wb = __ldg(&w14[i * 2 + 1]);
            float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            if (ycs4) {
                float4 sa = __ldg(&ycs4[i * 2 + 0]);
                float4 sb = __ldg(&ycs4[i * 2 + 1]);
                wv[0] *= sa.x * rs; wv[1] *= sa.y * rs; wv[2] *= sa.z * rs; wv[3] *= sa.w * rs;
                wv[4] *= sb.x * rs; wv[5] *= sb.y * rs; wv[6] *= sb.z * rs; wv[7] *= sb.w * rs;
            }
            uint4 nv;
            __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 yf = __bfloat1622float2(yb[j]);
                float2 rf = __bfloat1622float2(rb[j]);
                float a = muse_bf16_round(yf.x * inv * wv[j * 2 + 0]);
                float b = muse_bf16_round(yf.y * inv * wv[j * 2 + 1]);
                nb[j] = __floats2bfloat162_rn(rf.x + a, rf.y + b);
                float2 nf = __bfloat1622float2(nb[j]);
                ss2 = fmaf(nf.x, nf.x, fmaf(nf.y, nf.y, ss2));
            }
            xr[i] = nv;
            vr[k] = nv;
        }
    }
    ss2 = muse_block_sum_256_fast(ss2, s_red);
    float inv2 = rsqrtf(ss2 / (float)H + eps2);
    const float4* w24 = reinterpret_cast<const float4*>(w2);
    float hv[MN_V4][8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&vr[k]);
            float4 wa = __ldg(&w24[i * 2 + 0]);
            float4 wb = __ldg(&w24[i * 2 + 1]);
            float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = __bfloat1622float2(rb[j]);
                float v0 = muse_bf16_round(rf.x * inv2 * wv[j * 2 + 0]);
                float v1 = muse_bf16_round(rf.y * inv2 * wv[j * 2 + 1]);
                hv[k][j * 2 + 0] = v0;
                hv[k][j * 2 + 1] = v1;
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = lane < 8 ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) s_red[0] = m;
    }
    __syncthreads();
    float sc = fmaxf(s_red[0] * (1.0f / 448.0f), 1e-12f);
    if (threadIdx.x == 0) dst_scale[t] = sc;
    float inv_sc = 1.0f / sc;
    uint2* drow = reinterpret_cast<uint2*>(dst_fp8 + (size_t)t * H);
    #pragma unroll
    for (int k = 0; k < MN_V4; ++k) {
        int i = threadIdx.x + k * MN_T;
        if (i < H8) {
            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                __nv_fp8_e4m3 q(hv[k][j] * inv_sc);
                out_b[j] = q.__x;
            }
            drow[i] = *reinterpret_cast<const uint2*>(out_b);
        }
    }
}

void launch_muse_norm_add_norm_fp8(
    void* resid, const void* y, const float* w1, float eps1,
    const float* w2, float eps2, uint8_t* dst_fp8, float* dst_scale,
    int T, int H,
    const float* y_row_scale, const float* y_col_scale, float y_scalar_scale
) {
    muse_norm_add_norm_fp8_kernel<<<T, MN_T, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)resid, (const __nv_bfloat16*)y, w1, eps1, w2, eps2, dst_fp8, dst_scale, H,
        y_row_scale, y_col_scale, y_scalar_scale);
}

void launch_muse_norm_add_norm_nvfp4(
    void* resid, const void* y, const float* w1, float eps1,
    const float* w2, float eps2, uint8_t* dst_fp4, uint8_t* dst_scale_swz,
    int T, int H,
    const float* y_row_scale, const float* y_col_scale, float y_scalar_scale
) {
    int num_blks = H >> 4;
    int num_k_tiles = (num_blks + 3) >> 2;
    int t_pad = (T + 127) & ~127;
    muse_norm_add_norm_nvfp4_kernel<<<t_pad, 256, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)resid, (const __nv_bfloat16*)y, w1, eps1, w2, eps2,
        dst_fp4, dst_scale_swz, T, H, num_k_tiles,
        y_row_scale, y_col_scale, y_scalar_scale);
}

void launch_muse_silu_mul_nvfp4(const void* gu, uint8_t* dst_fp4, uint8_t* dst_scale_swz, int T, int I,
                                const float* col_scale) {
    int num_blks = I >> 4;
    int num_k_tiles = (num_blks + 3) >> 2;
    int t_pad = (T + 127) & ~127;
    muse_silu_mul_nvfp4_kernel<<<t_pad, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)gu, dst_fp4, dst_scale_swz, T, I, num_k_tiles, col_scale);
}

void launch_muse_dequant_nvfp4_to_fp8_rowwise(
    const uint8_t* w_fp4, const uint8_t* w_scale, const float* w_row_scale,
    uint8_t* dst_fp8, float* dst_row_scale, int N, int K
) {
    muse_dequant_nvfp4_to_fp8_rowwise_kernel<<<N, 256, 0, tortoise_get_stream()>>>(
        w_fp4, w_scale, w_row_scale, dst_fp8, dst_row_scale, N, K);
}

void launch_muse_softcap(float* x, int64_t n, float mult, float cap) {
    int64_t n4 = (n >> 2) + 1;
    muse_softcap_kernel<<<(unsigned)((n4 + 255) / 256), 256, 0, tortoise_get_stream()>>>(x, n, mult, cap);
}

void launch_muse_repack_mma(const uint8_t* W, const uint8_t* S, uint8_t* Wm, uint8_t* Sm, int N, int K) {
    int64_t total = (int64_t)N * (K / 128);
    muse_repack_mma_kernel<<<(unsigned)((total + 255) / 256), 256, 0, tortoise_get_stream()>>>(W, S, Wm, Sm, N, K);
}

void launch_muse_nvfp4_mma_gemm(const void* A, int M, int lda, const uint8_t* Wm, const uint8_t* Sm, const float* row_scale,
                                void* C, int ldc, int N, int K, int out_f32) {
    cudaStream_t st = tortoise_get_stream();
    const bool use_j1 = (N <= 768 && (N & 31) == 0 && (K / 128) >= 4);
    const bool use_j2 = (!use_j1 && N <= 1536 && (N & 31) == 0 && (K / 128) >= 4);
    if (out_f32) {
        if (M == 1) {
            muse_nvfp4_gemv_m1_kernel<true><<<N / 8, 128, 0, st>>>(
                (const __nv_bfloat16*)A, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, N, K);
        } else if (M <= 8) {
            if (use_j1) {
                muse_nvfp4_mma_gemm_smalln_kernel<true, true, false, 1><<<N / 8, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else if (use_j2) {
                muse_nvfp4_mma_gemm_smalln_kernel<true, true, false, 2><<<N / 16, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else {
                muse_nvfp4_mma_gemm_kernel<true, true, false><<<N / 32, 256, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            }
        } else if (M <= 16) {
            if (use_j1) {
                muse_nvfp4_mma_gemm_smalln_kernel<true, false, false, 1><<<N / 8, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else if (use_j2) {
                muse_nvfp4_mma_gemm_smalln_kernel<true, false, false, 2><<<N / 16, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else {
                muse_nvfp4_mma_gemm_kernel<true, false, false><<<N / 32, 256, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            }
        } else if (M <= 32) {
            if (use_j1) {
                muse_nvfp4_mma_gemm_m32_smalln_kernel<true, false, 1><<<N / 8, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else if (use_j2) {
                muse_nvfp4_mma_gemm_m32_smalln_kernel<true, false, 2><<<N / 16, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else {
                muse_nvfp4_mma_gemm_m32_kernel<true, false><<<N / 32, 256, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            }
        } else {
            muse_nvfp4_mma_gemm_m64_kernel<true, false><<<N / 32, 256, 0, st>>>(
                (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
        }
    } else {
        if (M == 1) {
            muse_nvfp4_gemv_m1_kernel<false><<<N / 8, 128, 0, st>>>(
                (const __nv_bfloat16*)A, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, N, K);
        } else if (M <= 8) {
            if (use_j1) {
                muse_nvfp4_mma_gemm_smalln_kernel<false, true, false, 1><<<N / 8, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else if (use_j2) {
                muse_nvfp4_mma_gemm_smalln_kernel<false, true, false, 2><<<N / 16, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else {
                muse_nvfp4_mma_gemm_kernel<false, true, false><<<N / 32, 256, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            }
        } else if (M <= 16) {
            if (use_j1) {
                muse_nvfp4_mma_gemm_smalln_kernel<false, false, false, 1><<<N / 8, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else if (use_j2) {
                muse_nvfp4_mma_gemm_smalln_kernel<false, false, false, 2><<<N / 16, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else {
                muse_nvfp4_mma_gemm_kernel<false, false, false><<<N / 32, 256, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            }
        } else if (M <= 32) {
            if (use_j1) {
                muse_nvfp4_mma_gemm_m32_smalln_kernel<false, false, 1><<<N / 8, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else if (use_j2) {
                muse_nvfp4_mma_gemm_m32_smalln_kernel<false, false, 2><<<N / 16, 128, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            } else {
                muse_nvfp4_mma_gemm_m32_kernel<false, false><<<N / 32, 256, 0, st>>>(
                    (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
            }
        } else {
            muse_nvfp4_mma_gemm_m64_kernel<false, false><<<N / 32, 256, 0, st>>>(
                (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, 0.0f, 0.0f);
        }
    }
}

void launch_muse_nvfp4_mma_gemm_clamped_relu2(
    const void* A, int M, int lda, const uint8_t* Wm, const uint8_t* Sm, const float* row_scale,
    void* C, int ldc, int N, int K, float clamp_scale
) {
    cudaStream_t st = tortoise_get_stream();
    float inv_clamp = 1.0f / clamp_scale;
    if (M == 1) {
        muse_nvfp4_gemv_m1_kernel<false, true><<<N / 8, 128, 0, st>>>(
            (const __nv_bfloat16*)A, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, N, K, clamp_scale, inv_clamp);
    } else if (M <= 8) {
        muse_nvfp4_mma_gemm_kernel<false, true, false, true><<<N / 32, 256, 0, st>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, clamp_scale, inv_clamp);
    } else if (M <= 16) {
        muse_nvfp4_mma_gemm_kernel<false, false, false, true><<<N / 32, 256, 0, st>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, clamp_scale, inv_clamp);
    } else {
        muse_nvfp4_mma_gemm_m32_kernel<false, false, true><<<N / 32, 256, 0, st>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, clamp_scale, inv_clamp);
    }
}

void launch_muse_nvfp4_mma_gemm_softcap(const void* A, int M, int lda, const uint8_t* Wm, const uint8_t* Sm, const float* row_scale,
                                        void* C, int ldc, int N, int K, float sc_mult, float sc_cap) {
    cudaStream_t st = tortoise_get_stream();
    if (M <= 8) {
        muse_nvfp4_mma_gemm_kernel<true, true, true><<<N / 32, 256, 0, st>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, sc_mult, sc_cap);
    } else if (M <= 16) {
        muse_nvfp4_mma_gemm_kernel<true, false, true><<<N / 32, 256, 0, st>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, sc_mult, sc_cap);
    } else if (M <= 32) {
        muse_nvfp4_mma_gemm_m32_kernel<true, true><<<N / 32, 256, 0, st>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, sc_mult, sc_cap);
    } else {
        muse_nvfp4_mma_gemm_m64_kernel<true, true><<<N / 32, 256, 0, st>>>(
            (const __nv_bfloat16*)A, M, lda, (const uint4*)Wm, (const uint2*)Sm, row_scale, C, ldc, N, K, sc_mult, sc_cap);
    }
}

void launch_muse_df_qk_norm_rope(void* x, const void* w, int T, int heads, int row_stride, int p0, const int* d_p0,
                                 const float* inv_freq, float eps) {
    int units = T * heads;
    muse_df_qk_norm_rope_kernel<<<(units + 3) / 4, 128, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)w, T, heads, row_stride, p0, d_p0, inv_freq, eps);
}

void launch_muse_df_block_attn(const void* q, const void* const* k_ptrs, const void* const* v_ptrs,
                               const void* block_k, const void* block_v, void* out,
                               int B, int blk, int nq, int nkv, int q_row_stride, int blk_kv_stride,
                               const int* d_ctx, int window, int cap) {
    int group = nq / nkv;
    int row_tiles_per_slot = (blk * group + 63) / 64;
    dim3 grid(nkv, B * row_tiles_per_slot);
    muse_df_block_attn_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16* const*)k_ptrs, (const __nv_bfloat16* const*)v_ptrs,
        (const __nv_bfloat16*)block_k, (const __nv_bfloat16*)block_v, (__nv_bfloat16*)out,
        blk, row_tiles_per_slot, nq, nkv, q_row_stride, blk_kv_stride, d_ctx, window, cap);
}

void launch_muse_qk_prep_batched(const void* qkvg, int ld, void* q_out, void* k_new, void* v_new,
                                 void* const* k_ptrs, void* const* v_ptrs, int cap,
                                 int B, int nq, int nkv, const int* d_pos, const float* inv_freq, float q_scale, float eps,
                                 const float* qkvg_row_scale, const float* qkvg_col_scale) {
    int units = B * (nq + 2 * nkv);
    muse_qk_prep_batched_kernel<<<(units + 3) / 4, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkvg, ld, (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_new, (__nv_bfloat16*)v_new,
        (__nv_bfloat16* const*)k_ptrs, (__nv_bfloat16* const*)v_ptrs, cap,
        B, nq, nkv, d_pos, inv_freq, q_scale, eps, qkvg_row_scale, qkvg_col_scale);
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
            part_o, part_ml, n_split, B, nq, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld,
            nullptr, nullptr);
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
    const __nv_bfloat16* __restrict__ gate, int gate_ld,
    const float* __restrict__ gate_row_scale, const float* __restrict__ gate_col_scale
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
        const float rsA = (validA && gate_row_scale) ? __ldg(&gate_row_scale[flatA]) : 1.0f;
        const float rsB = (validB && gate_row_scale) ? __ldg(&gate_row_scale[flatB]) : 1.0f;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + 2 * cid;
            if (validA) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)flatA * gate_ld + hA * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                if (gate_col_scale) {
                    float2 cs = __ldg(reinterpret_cast<const float2*>(gate_col_scale + hA * MUSE_HD + d));
                    gf.x *= rsA * cs.x;
                    gf.y *= rsA * cs.y;
                }
                float a0 = muse_bf16_round(o[dt][0] * invA), a1 = muse_bf16_round(o[dt][1] * invA);
                float s0 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.x))), s1 = muse_bf16_round(1.0f / (1.0f + __expf(-gf.y)));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)flatA * nq + hA) * MUSE_HD + d) = __floats2bfloat162_rn(a0 * s0, a1 * s1);
            }
            if (validB) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)flatB * gate_ld + hB * MUSE_HD + d);
                float2 gf = __bfloat1622float2(gv);
                if (gate_col_scale) {
                    float2 cs = __ldg(reinterpret_cast<const float2*>(gate_col_scale + hB * MUSE_HD + d));
                    gf.x *= rsB * cs.x;
                    gf.y *= rsB * cs.y;
                }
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
                                  float* part_o, float* part_ml, void* out, const void* gate, int gate_ld,
                                  const float* gate_row_scale, const float* gate_col_scale) {
    int group = nq / nkv;
    int row_tiles_per_slot = (blk * group + ATT_ROWS - 1) / ATT_ROWS;
    dim3 grid(nkv, B * row_tiles_per_slot, n_split);
    float scale_log2 = scale * 1.4426950408889634f;
    muse_attn_batched_blk_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16* const*)k_ptrs_slot, (const __nv_bfloat16* const*)v_ptrs_slot, cap,
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new, B, blk, row_tiles_per_slot, d_pos_slot,
        window, nq, nkv, scale_log2, n_split, part_o, part_ml, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld,
        gate_row_scale, gate_col_scale);
    if (n_split > 1) {
        muse_attn_merge_kernel<<<B * blk * nq, 128, 0, tortoise_get_stream()>>>(
            part_o, part_ml, n_split, B * blk, nq, (__nv_bfloat16*)out, (const __nv_bfloat16*)gate, gate_ld,
            gate_row_scale, gate_col_scale);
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

// ============================================================================
// Tensor-Core W4A16 MMA Hyper-Connections kernels (M <= 64) for Qwen4 decode & C4/C8
// Uses exact muse_repack_mma layout: Wm[N/32, K/128, 4, 32] uint4, Sm[N/32, K/128, 4, 8] uint2
// Streams Wm/Sm ONCE across up to 4 M-tiles of 16 rows (M <= 64)!
// ============================================================================

template<int MAX_MTILES>
__global__ void __launch_bounds__(256) hc_mix_down_silu_inject_mma_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ A,        // [M, K] bf16
    int M, int N, int K,
    const uint4* __restrict__ Wm,               // [N/32, K/128, 4, 32]
    const uint2* __restrict__ Sm,               // [N/32, K/128, 4, 8]
    const float* __restrict__ row_scale,        // [N]
    const __nv_bfloat16* __restrict__ inj_w,    // [4, K] bf16 or nullptr
    __nv_bfloat16* __restrict__ out_mid,        // [M, N] bf16
    __nv_bfloat16* __restrict__ out_inj         // [M, 4] bf16 or nullptr
) {
    const int n_tiles8 = N >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (blockIdx.x < n_tiles8) {
        constexpr bool M_LE_8 = (MAX_MTILES == 0);
        constexpr int NT = M_LE_8 ? 1 : MAX_MTILES;
        constexpr int ELEMS = M_LE_8 ? 2 : (4 * NT);
        __shared__ float red[8][32][ELEMS];
        const int b = blockIdx.x >> 2;
        const int j_tile = blockIdx.x & 3;
        const int row_base = blockIdx.x << 3;
        const int g = lane >> 2;
        const int c = lane & 3;
        const int n_chunks = K >> 7;

        float acc[NT][4];
        #pragma unroll
        for (int mt = 0; mt < NT; ++mt) {
            acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        }
        for (int ch = warp; ch < n_chunks; ch += 8) {
            const int64_t tile = ((int64_t)b * n_chunks + ch) * 4 + j_tile;
            uint4 w = muse_ldcs_u4(Wm + tile * 32 + lane);
            uint2 s = __ldg(Sm + tile * 8 + g);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kw = (ch * 128 + ks * 16) / 2 + c;
                uint32_t word = (ks < 2) ? w.x : (ks < 4) ? w.y : (ks < 6) ? w.z : w.w;
                uint32_t sh = (ks & 1) * 16;
                uint32_t sword = (ks < 4) ? s.x : s.y;
                float sc = muse_fp8_to_f32((uint8_t)(sword >> ((ks & 3) * 8)));
                uint32_t b0 = muse_deq_fp4x2_bf16(word >> sh, sc);
                uint32_t b1 = muse_deq_fp4x2_bf16(word >> (sh + 8), sc);
                #pragma unroll
                for (int mt = 0; mt < NT; ++mt) {
                    const int m0 = mt * 16 + g;
                    const int m1 = m0 + 8;
                    uint32_t a0 = (m0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(A + (size_t)m0 * K) + kw) : 0u;
                    uint32_t a2 = (m0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(A + (size_t)m0 * K) + kw + 4) : 0u;
                    uint32_t a1 = (!M_LE_8 && m1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(A + (size_t)m1 * K) + kw) : 0u;
                    uint32_t a3 = (!M_LE_8 && m1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(A + (size_t)m1 * K) + kw + 4) : 0u;
                    muse_mma_bf16(acc[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if constexpr (M_LE_8) {
            red[warp][lane][0] = acc[0][0];
            red[warp][lane][1] = acc[0][1];
        } else {
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) red[warp][lane][mt * 4 + e] = acc[mt][e];
            }
        }
        __syncthreads();
        const int total_out = 32 * ELEMS;
        for (int o = threadIdx.x; o < total_out; o += 256) {
            int ln = o / ELEMS;
            int idx_e = o - ln * ELEMS;
            float v = 0.0f;
            #pragma unroll
            for (int w8 = 0; w8 < 8; ++w8) v += red[w8][ln][idx_e];
            int mt = M_LE_8 ? 0 : (idx_e >> 2);
            int e = M_LE_8 ? idx_e : (idx_e & 3);
            int m = mt * 16 + (ln >> 2) + ((e >> 1) ? 8 : 0);
            int n = row_base + 2 * (ln & 3) + (e & 1);
            if (m < M) {
                v *= __ldg(&row_scale[n]) * 0.25f;
                out_mid[(size_t)m * N + n] = __float2bfloat16(v / (1.0f + __expf(-v)));
            }
        }
    } else if (inj_w != nullptr && blockIdx.x < n_tiles8 + 4) {
        __shared__ float s_wsum[8][64];
        int irow = blockIdx.x - n_tiles8;
        const uint4* w_vec = reinterpret_cast<const uint4*>(inj_w + (size_t)irow * K);
        float acc[64];
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int q = threadIdx.x; q < (K >> 3); q += 256) {
            uint4 wv = muse_ldcs_u4(w_vec + q);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
            for (int m = 0; m < M; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(A + (size_t)m * K) + q);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[m]));
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            float ws = acc[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ws += __shfl_down_sync(0xffffffff, ws, o);
            if (lane == 0) s_wsum[warp][m] = ws;
        }
        __syncthreads();
        if (threadIdx.x < M) {
            float total = 0.0f;
            #pragma unroll
            for (int w8 = 0; w8 < 8; ++w8) total += s_wsum[w8][threadIdx.x];
            out_inj[(size_t)threadIdx.x * 4 + irow] = __float2bfloat16(total);
        }
    }
}

template<int MAX_MTILES>
__global__ void __launch_bounds__(256) hc_mix_up_streams_mma_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ mid,      // [M, K_MID] bf16
    const __nv_bfloat16* __restrict__ normed,   // [M, 4*H] bf16
    int M, int H, int K_MID,
    const uint4* __restrict__ Wm,               // [(4*H)/32, K_MID/128, 4, 32]
    const uint2* __restrict__ Sm,               // [(4*H)/32, K_MID/128, 4, 8]
    const float* __restrict__ row_scale,        // [4*H]
    __nv_bfloat16* __restrict__ out             // [M, H] bf16
) {
    constexpr bool M_LE_8 = (MAX_MTILES == 0);
    constexpr int NT = M_LE_8 ? 1 : MAX_MTILES;
    constexpr int RED_COLS = M_LE_8 ? 9 : 17;
    __shared__ float red[4][2][32][RED_COLS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = warp >> 1;          // stream 0..3
    const int ch_slot = warp & 1;     // K-chunk parity 0..1
    const int g = lane >> 2;
    const int c = lane & 3;
    const int h_blocks = H >> 5;      // H / 32
    const int b = s * h_blocks + blockIdx.x;
    const int n_chunks = K_MID >> 7;  // K_MID / 128 (>= 2)

    float acc[NT][4][4];
    #pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.0f;
        }
    }

    for (int ch = ch_slot; ch < n_chunks; ch += 2) {
        const int64_t tile = ((int64_t)b * n_chunks + ch) * 4;
        uint4 w[4];
        uint2 sc_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = muse_ldcs_u4(Wm + (tile + j) * 32 + lane);
            sc_v[j] = __ldg(Sm + (tile + j) * 8 + g);
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kw = (ch * 128 + ks * 16) / 2 + c;
            uint32_t b0v[4], b1v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t word = (ks < 2) ? w[j].x : (ks < 4) ? w[j].y : (ks < 6) ? w[j].z : w[j].w;
                uint32_t sh = (ks & 1) * 16;
                uint32_t sword = (ks < 4) ? sc_v[j].x : sc_v[j].y;
                float sc = muse_fp8_to_f32((uint8_t)(sword >> ((ks & 3) * 8)));
                b0v[j] = muse_deq_fp4x2_bf16(word >> sh, sc);
                b1v[j] = muse_deq_fp4x2_bf16(word >> (sh + 8), sc);
            }
            #pragma unroll
            for (int mt = 0; mt < NT; ++mt) {
                const int m0 = mt * 16 + g;
                const int m1 = m0 + 8;
                uint32_t a0 = (m0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(mid + (size_t)m0 * K_MID) + kw) : 0u;
                uint32_t a2 = (m0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(mid + (size_t)m0 * K_MID) + kw + 4) : 0u;
                uint32_t a1 = (!M_LE_8 && m1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(mid + (size_t)m1 * K_MID) + kw) : 0u;
                uint32_t a3 = (!M_LE_8 && m1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(mid + (size_t)m1 * K_MID) + kw + 4) : 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    muse_mma_bf16(acc[mt][j], a0, a1, a2, a3, b0v[j], b1v[j]);
                }
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < NT; ++mt) {
        if (mt > 0) __syncthreads();
        if constexpr (M_LE_8) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                red[s][ch_slot][lane][j * 2 + 0] = acc[0][j][0];
                red[s][ch_slot][lane][j * 2 + 1] = acc[0][j][1];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) red[s][ch_slot][lane][j * 4 + e] = acc[mt][j][e];
            }
        }
        __syncthreads();

        if constexpr (M_LE_8) {
            const int o = threadIdx.x;
            const int ln = o >> 3;
            const int je = o & 7;
            const int m = ln >> 2;
            if (m < M) {
                const int h = blockIdx.x * 32 + (je >> 1) * 8 + 2 * (ln & 3) + (je & 1);
                float contrib = 0.0f;
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    float v = (red[st][0][ln][je] + red[st][1][ln][je]) * __ldg(&row_scale[(size_t)st * H + h]);
                    float w = 1.0f / (1.0f + __expf(-v));
                    contrib = fmaf(w, __bfloat162float(normed[(size_t)m * (4 * H) + (size_t)st * H + h]), contrib);
                }
                out[(size_t)m * H + h] = __float2bfloat16(contrib * 0.25f);
            }
        } else {
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const int o = threadIdx.x + rep * 256;
                const int ln = o >> 4;
                const int je = o & 15;
                const int j = je >> 2;
                const int e = je & 3;
                const int m = mt * 16 + (ln >> 2) + ((e >> 1) ? 8 : 0);
                if (m < M) {
                    const int h = blockIdx.x * 32 + j * 8 + 2 * (ln & 3) + (e & 1);
                    float contrib = 0.0f;
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        float v = (red[st][0][ln][je] + red[st][1][ln][je]) * __ldg(&row_scale[(size_t)st * H + h]);
                        float w = 1.0f / (1.0f + __expf(-v));
                        contrib = fmaf(w, __bfloat162float(normed[(size_t)m * (4 * H) + (size_t)st * H + h]), contrib);
                    }
                    out[(size_t)m * H + h] = __float2bfloat16(contrib * 0.25f);
                }
            }
        }
    }
}

extern "C" void launch_hc_mix_down_silu_inject_mma_nvfp4(
    const void* x, const uint8_t* wm, const uint8_t* sm, const float* row_scale,
    const void* inj_w, void* out_mid, void* out_inj, int M, int N, int K
) {
    if (M <= 0 || M > 64) return;
    int grid = (N >> 3) + (inj_w ? 4 : 0);
    cudaStream_t st = tortoise_get_stream();
    if (M <= 8) {
        hc_mix_down_silu_inject_mma_nvfp4_kernel<0><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)x, M, N, K, (const uint4*)wm, (const uint2*)sm, row_scale,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out_mid, (__nv_bfloat16*)out_inj
        );
    } else if (M <= 16) {
        hc_mix_down_silu_inject_mma_nvfp4_kernel<1><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)x, M, N, K, (const uint4*)wm, (const uint2*)sm, row_scale,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out_mid, (__nv_bfloat16*)out_inj
        );
    } else if (M <= 32) {
        hc_mix_down_silu_inject_mma_nvfp4_kernel<2><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)x, M, N, K, (const uint4*)wm, (const uint2*)sm, row_scale,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out_mid, (__nv_bfloat16*)out_inj
        );
    } else if (M <= 48) {
        hc_mix_down_silu_inject_mma_nvfp4_kernel<3><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)x, M, N, K, (const uint4*)wm, (const uint2*)sm, row_scale,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out_mid, (__nv_bfloat16*)out_inj
        );
    } else {
        hc_mix_down_silu_inject_mma_nvfp4_kernel<4><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)x, M, N, K, (const uint4*)wm, (const uint2*)sm, row_scale,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out_mid, (__nv_bfloat16*)out_inj
        );
    }
}

extern "C" void launch_hc_mix_up_streams_mma_nvfp4(
    const void* mid, const void* normed, const uint8_t* wm, const uint8_t* sm, const float* row_scale,
    void* out, int M, int H, int K_MID
) {
    if (M <= 0 || M > 64) return;
    cudaStream_t st = tortoise_get_stream();
    if (M <= 8) {
        hc_mix_up_streams_mma_nvfp4_kernel<0><<<H >> 5, 256, 0, st>>>(
            (const __nv_bfloat16*)mid, (const __nv_bfloat16*)normed, M, H, K_MID,
            (const uint4*)wm, (const uint2*)sm, row_scale, (__nv_bfloat16*)out
        );
    } else if (M <= 16) {
        hc_mix_up_streams_mma_nvfp4_kernel<1><<<H >> 5, 256, 0, st>>>(
            (const __nv_bfloat16*)mid, (const __nv_bfloat16*)normed, M, H, K_MID,
            (const uint4*)wm, (const uint2*)sm, row_scale, (__nv_bfloat16*)out
        );
    } else if (M <= 32) {
        hc_mix_up_streams_mma_nvfp4_kernel<2><<<H >> 5, 256, 0, st>>>(
            (const __nv_bfloat16*)mid, (const __nv_bfloat16*)normed, M, H, K_MID,
            (const uint4*)wm, (const uint2*)sm, row_scale, (__nv_bfloat16*)out
        );
    } else if (M <= 48) {
        hc_mix_up_streams_mma_nvfp4_kernel<3><<<H >> 5, 256, 0, st>>>(
            (const __nv_bfloat16*)mid, (const __nv_bfloat16*)normed, M, H, K_MID,
            (const uint4*)wm, (const uint2*)sm, row_scale, (__nv_bfloat16*)out
        );
    } else {
        hc_mix_up_streams_mma_nvfp4_kernel<4><<<H >> 5, 256, 0, st>>>(
            (const __nv_bfloat16*)mid, (const __nv_bfloat16*)normed, M, H, K_MID,
            (const uint4*)wm, (const uint2*)sm, row_scale, (__nv_bfloat16*)out
        );
    }
}

// ============================================================================
// Muse vision encoder (ViT-G/14: 16 heads x 96, bidirectional window / full attention)
// ============================================================================

// Quantized vision weights -> bf16. mxfp8: e4m3 with one e8m0 scale per 32 weights (stored as
// "weight_scale_inv", value 2^(byte - 127)); otherwise NVFP4 with e4m3 scales per 16 weights.
__global__ void muse_vit_dequant_kernel(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, float scale2, int mxfp8,
    __nv_bfloat16* __restrict__ out, int64_t total
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        if (mxfp8) {
            out[i] = __float2bfloat16(muse_fp8_to_f32(w[i]) * exp2f((float)sc[i >> 5] - 127.0f));
        } else {
            float2 v = muse_fp4x2_to_float2(w[i >> 1]);
            out[i] = __float2bfloat16(((i & 1) ? v.y : v.x) * muse_fp8_to_f32(sc[i >> 4]) * scale2);
        }
    }
}

// x[n] += sum of 4 position-table rows (bilinear taps computed on the host).
__global__ void muse_vit_pos_embed_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ table,
    const int* __restrict__ idx, const float* __restrict__ wt, int D
) {
    const int n = blockIdx.x;
    __nv_bfloat16* row = x + (size_t)n * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float pe = 0.0f;
        for (int k = 0; k < 4; ++k) pe += wt[4 * n + k] * __bfloat162float(table[(size_t)idx[4 * n + k] * D + d]);
        row[d] = __float2bfloat16(__bfloat162float(row[d]) + pe);
    }
}

// Residual stream in f32: its values reach 1e5, where bf16 rounding visibly changes the features.
__global__ void muse_vit_layernorm_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out, int D, float eps
) {
    __shared__ float s_red[9];
    const float* xr = x + (size_t)blockIdx.x * D;
    float sum = 0.0f, var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += xr[d];
    const float mean = muse_block_sum_256(sum, s_red) / (float)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) var += (xr[d] - mean) * (xr[d] - mean);
    const float inv = rsqrtf(muse_block_sum_256(var, s_red) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        out[(size_t)blockIdx.x * D + d] = __float2bfloat16((xr[d] - mean) * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
}

// x = (keep ? x : 0) + delta + bias
__global__ void muse_vit_residual_kernel(
    float* __restrict__ x, const __nv_bfloat16* __restrict__ delta, const __nv_bfloat16* __restrict__ bias, int D, int keep
) {
    const size_t row = (size_t)blockIdx.x * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        x[row + d] = (keep ? x[row + d] : 0.0f) + __bfloat162float(delta[row + d]) + (bias ? __bfloat162float(bias[d]) : 0.0f);
}

// Merge 4 patches into one token: out[m, d * 4 + j] = x[idx[4 * m + j], d].
__global__ void muse_vit_merge_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx, __nv_bfloat16* __restrict__ out, int D
) {
    const int m = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        for (int j = 0; j < 4; ++j) out[((size_t)m * D + d) * 4 + j] = x[(size_t)idx[4 * m + j] * D + d];
}

// Tensor-core flash attention over packed segments. Each tile holds up to 64 query rows of one
// segment and attends to all keys of that segment: tiles[y] = {first row, rows, key begin, key end}.
// Grid: x = head, y = tile. Block: 128 threads (4 warps x 16 rows).
#define VIT_HD 96
__global__ void __launch_bounds__(128) muse_vit_attn_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out, const int4* __restrict__ tiles, int nh, float scale_log2
) {
    __shared__ __align__(16) __nv_bfloat16 Ks[ATT_KT * ATT_PAD];
    __shared__ __align__(16) __nv_bfloat16 Vs[ATT_KT * ATT_PAD];
    const int h = blockIdx.x;
    const int4 tl = tiles[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, cid = lane & 3;
    const size_t stride = (size_t)nh * VIT_HD;
    const int rA = warp * 16 + gid, rB = rA + 8;
    const bool validA = rA < tl.y, validB = rB < tl.y;
    const size_t offA = (size_t)(tl.x + (validA ? rA : 0)) * stride + h * VIT_HD;
    const size_t offB = (size_t)(tl.x + (validB ? rB : 0)) * stride + h * VIT_HD;

    uint32_t qa[6][4];
    {
        const uint32_t* qA = reinterpret_cast<const uint32_t*>(q + offA);
        const uint32_t* qB = reinterpret_cast<const uint32_t*>(q + offB);
        #pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            qa[ks][0] = validA ? qA[ks * 8 + cid] : 0u;
            qa[ks][1] = validB ? qB[ks * 8 + cid] : 0u;
            qa[ks][2] = validA ? qA[ks * 8 + 4 + cid] : 0u;
            qa[ks][3] = validB ? qB[ks * 8 + 4 + cid] : 0u;
        }
    }
    float o[12][4];
    #pragma unroll
    for (int i = 0; i < 12; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    for (int kbase = tl.z; kbase < tl.w; kbase += ATT_KT) {
        __syncthreads();
        // 64 keys x 12 uint4 = 768 loads over 128 threads
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int idx = threadIdx.x + it * 128;
            const int r = idx / 12, c = idx % 12;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kbase + r < tl.w) {
                const size_t off = (size_t)(kbase + r) * stride + h * VIT_HD;
                kv = reinterpret_cast<const uint4*>(k + off)[c];
                vv = reinterpret_cast<const uint4*>(v + off)[c];
            }
            *reinterpret_cast<uint4*>(&Ks[r * ATT_PAD + c * 8]) = kv;
            *reinterpret_cast<uint4*>(&Vs[r * ATT_PAD + c * 8]) = vv;
        }
        __syncthreads();

        float s[8][4];
        const int km_row = ((lane & 16) ? 8 : 0) + (lane & 7);
        const int km_col = (lane & 8);
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
            const int nt0 = np * 2, nt1 = nt0 + 1;
            s[nt0][0] = s[nt0][1] = s[nt0][2] = s[nt0][3] = 0.0f;
            s[nt1][0] = s[nt1][1] = s[nt1][2] = s[nt1][3] = 0.0f;
            const __nv_bfloat16* row = &Ks[(np * 16 + km_row) * ATT_PAD + km_col];
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                uint32_t b0, b1, b2, b3;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(row + ks * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                muse_mma_bf16(s[nt0], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                muse_mma_bf16(s[nt1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
            }
        }
        float nmA = -INFINITY, nmB = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const bool ok = kbase + nt * 8 + 2 * cid + e < tl.w;
                s[nt][e] = ok ? s[nt][e] * scale_log2 : -INFINITY;
                s[nt][2 + e] = ok ? s[nt][2 + e] * scale_log2 : -INFINITY;
                nmA = fmaxf(nmA, s[nt][e]);
                nmB = fmaxf(nmB, s[nt][2 + e]);
            }
        }
        nmA = fmaxf(nmA, __shfl_xor_sync(0xffffffff, nmA, 1));
        nmA = fmaxf(nmA, __shfl_xor_sync(0xffffffff, nmA, 2));
        nmB = fmaxf(nmB, __shfl_xor_sync(0xffffffff, nmB, 1));
        nmB = fmaxf(nmB, __shfl_xor_sync(0xffffffff, nmB, 2));
        nmA = fmaxf(nmA, mA);
        nmB = fmaxf(nmB, mB);
        const float alA = exp2f(mA - nmA), alB = exp2f(mB - nmB);
        float sumA = 0.0f, sumB = 0.0f;
        uint32_t pa[4][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float a0 = exp2f(s[nt][0] - nmA), a1 = exp2f(s[nt][1] - nmA);
            const float b0 = exp2f(s[nt][2] - nmB), b1 = exp2f(s[nt][3] - nmB);
            sumA += a0 + a1;
            sumB += b0 + b1;
            pa[nt >> 1][(nt & 1) * 2] = muse_pack_bf16(a0, a1);
            pa[nt >> 1][(nt & 1) * 2 + 1] = muse_pack_bf16(b0, b1);
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;
        mA = nmA;
        mB = nmB;
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            o[dt][0] *= alA; o[dt][1] *= alA;
            o[dt][2] *= alB; o[dt][3] *= alB;
        }
        const int vm_row = lane & 15;
        const int vm_col = (lane & 16) ? 8 : 0;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const __nv_bfloat16* vb = &Vs[(ks * 16 + vm_row) * ATT_PAD + vm_col];
            #pragma unroll
            for (int dp = 0; dp < 6; ++dp) {
                uint32_t b0, b1, b2, b3;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(vb + dp * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                muse_mma_bf16(o[dp * 2], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                muse_mma_bf16(o[dp * 2 + 1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b2, b3);
            }
        }
    }
    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);
    const float invA = 1.0f / lA, invB = 1.0f / lB;
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) {
        const int d = dt * 8 + 2 * cid;
        if (validA) *reinterpret_cast<__nv_bfloat162*>(out + offA + d) = __floats2bfloat162_rn(o[dt][0] * invA, o[dt][1] * invA);
        if (validB) *reinterpret_cast<__nv_bfloat162*>(out + offB + d) = __floats2bfloat162_rn(o[dt][2] * invB, o[dt][3] * invB);
    }
}

extern "C" {
void launch_muse_vit_dequant(const uint8_t* w, const uint8_t* sc, float scale2, int mxfp8, void* out, int64_t total) {
    int blocks = (int)min((total + 255) / 256, (int64_t)65536);
    muse_vit_dequant_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(w, sc, scale2, mxfp8, (__nv_bfloat16*)out, total);
}
void launch_muse_vit_pos_embed(void* x, const void* table, const int* idx, const float* wt, int N, int D) {
    muse_vit_pos_embed_kernel<<<N, 256, 0, tortoise_get_stream()>>>((__nv_bfloat16*)x, (const __nv_bfloat16*)table, idx, wt, D);
}
void launch_muse_vit_layernorm(const float* x, const void* w, const void* b, void* out, int N, int D, float eps) {
    muse_vit_layernorm_kernel<<<N, 256, 0, tortoise_get_stream()>>>(x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b, (__nv_bfloat16*)out, D, eps);
}
void launch_muse_vit_residual(float* x, const void* delta, const void* bias, int N, int D, int keep) {
    muse_vit_residual_kernel<<<N, 256, 0, tortoise_get_stream()>>>(x, (const __nv_bfloat16*)delta, (const __nv_bfloat16*)bias, D, keep);
}
void launch_muse_vit_merge(const void* x, const int* idx, void* out, int M, int D) {
    muse_vit_merge_kernel<<<M, 256, 0, tortoise_get_stream()>>>((const __nv_bfloat16*)x, idx, (__nv_bfloat16*)out, D);
}
void launch_muse_vit_attn(const void* q, const void* k, const void* v, void* out, const int* tiles, int n_tiles, int nh) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float)VIT_HD);
    // one launch dimension is limited to 65535 blocks
    for (int y = 0; y < n_tiles; y += 32768) {
        dim3 grid(nh, min(n_tiles - y, 32768));
        muse_vit_attn_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, (__nv_bfloat16*)out,
            reinterpret_cast<const int4*>(tiles) + y, nh, scale_log2);
    }
}
}
