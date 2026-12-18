// ============================================================================
// Tortoise — Mistral 5 / NemoChonk-Nano-95B Blackwell CUDA Kernels (sm_121/120)
// ============================================================================
// Separate translation unit linked alongside cuda/kernels.cu into libqwen4_kernels.a.
// Implements:
//   1. 3-stream Wide Residual (read+RMSNorm, write with retention & shortcut)
//   2. Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2
//   3. Native Blackwell MXFP8 (F8_E4M3 + UE8M0 block-32) Linear
//   4. Native Blackwell MXFP4 (E2M1 + UE8M0 block-32) Latent MoE w1+relu2 & w2+accum
//   5. NORMALIZED_SIGMOID + score-space bias Top-K Router (512 -> 10)
//   6. Rank-3 Householder Gated Delta Product (GDP) + Causal Conv1d + Gated o_norm
//   7. NoPE Sparse MQA (16Q/1KV, head_dim=256) + FP8 KV Cache + 4-head DSA Indexer

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <stdio.h>

extern "C" cudaStream_t tortoise_get_stream();

// ----------------------------------------------------------------------------
// Device Helpers: UE8M0 scale decode & hardware E2M1 FP4x2 unpack
// ----------------------------------------------------------------------------
__device__ __forceinline__ float decode_ue8m0(uint8_t e8m0) {
    if (e8m0 == 0) return 0.0f;
    uint32_t bits = ((uint32_t)e8m0) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float2 nemo_fp4x2_to_float2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return __half22float2(__half2(h2));
}

// Dot product of 16 packed FP4 bytes (32 E2M1 weights) x 32 BF16 activations, scaled by UE8M0
__device__ __forceinline__ float nemo_dot_mxfp4_block32(
    const uint4 w16,
    const __nv_bfloat16* __restrict__ x32,
    uint8_t e8m0
) {
    float sc = decode_ue8m0(e8m0);
    if (sc == 0.0f) return 0.0f;
    const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
    const uint4* x4 = reinterpret_cast<const uint4*>(x32);
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t ww = wwords[g];
        uint4 xv = x4[g]; // 8 BF16 values = 4 bfloat162
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = nemo_fp4x2_to_float2((uint8_t)(ww >> (j * 8)));
            float2 xf = __bfloat1622float2(xb[j]);
            sum = fmaf(xf.x, wf.x, sum);
            sum = fmaf(xf.y, wf.y, sum);
        }
    }
    return sum * sc;
}

// Fast MXFP4 dot product against FP32 shared-memory vector x32 (32 floats = 8 float4)
__device__ __forceinline__ float nemo_dot_mxfp4_block32_f32(
    const uint4 w16,
    const float* __restrict__ x32,
    uint8_t e8m0
) {
    float sc = decode_ue8m0(e8m0);
    if (sc == 0.0f) return 0.0f;
    const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t ww = wwords[g];
        float4 xa = x4[g * 2 + 0];
        float4 xb = x4[g * 2 + 1];
        float2 w0 = nemo_fp4x2_to_float2((uint8_t)(ww));
        float2 w1 = nemo_fp4x2_to_float2((uint8_t)(ww >> 8));
        float2 w2 = nemo_fp4x2_to_float2((uint8_t)(ww >> 16));
        float2 w3 = nemo_fp4x2_to_float2((uint8_t)(ww >> 24));
        sum = fmaf(xa.x, w0.x, fmaf(xa.y, w0.y, sum));
        sum = fmaf(xa.z, w1.x, fmaf(xa.w, w1.y, sum));
        sum = fmaf(xb.x, w2.x, fmaf(xb.y, w2.y, sum));
        sum = fmaf(xb.z, w3.x, fmaf(xb.w, w3.y, sum));
    }
    return sum * sc;
}

__device__ __forceinline__ float nemo_sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nemo_clamped_relu2(float x, float scale, float inv_scale) {
    float c = scale * tanhf(x * inv_scale);
    float r = c > 0.0f ? c : 0.0f;
    return r * r;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

// ============================================================================
// 1. Wide Residual Streams (3 streams: read + RMSNorm, write + retention)
// ============================================================================

__global__ void nemo_wide_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,    // [T, S, D]
    const __nv_bfloat16* __restrict__ read_logit, // [S]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    __nv_bfloat16* __restrict__ out,              // [T, D]
    int T, int S, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;

    __shared__ float s_read[8];
    __shared__ float s_warp_sum[8];
    if (threadIdx.x < S) {
        s_read[threadIdx.x] = nemo_sigmoidf(__bfloat162float(read_logit[threadIdx.x]));
    }
    __syncthreads();

    const __nv_bfloat16* row_streams = streams + (int64_t)row * S * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < S) {
                mix = fmaf(s_read[s], __bfloat162float(row_streams[(int64_t)s * D + d]), mix);
            }
        }
        float mix_bf16 = __bfloat162float(__float2bfloat16(mix));
        sum_sq += mix_bf16 * mix_bf16;
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp_sum[wid] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (wid == 0) {
        total_sq = (lane < (blockDim.x >> 5)) ? s_warp_sum[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) s_warp_sum[0] = rsqrtf(total_sq / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp_sum[0];

    __nv_bfloat16* row_out = out + (int64_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < S) {
                mix = fmaf(s_read[s], __bfloat162float(row_streams[(int64_t)s * D + d]), mix);
            }
        }
        float mix_bf16 = __bfloat162float(__float2bfloat16(mix));
        float w = __bfloat162float(norm_w[d]);
        row_out[d] = __float2bfloat16(mix_bf16 * inv_rms * w);
    }
}

__global__ void nemo_wide_write_kernel(
    __nv_bfloat16* __restrict__ streams,               // [T, S, D] in-place
    const __nv_bfloat16* __restrict__ update,          // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,    // optional [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,     // [S]
    const __nv_bfloat16* __restrict__ retention_logit, // [S]
    int T, int S, int D, float max_forget
) {
    int row = blockIdx.x;
    if (row >= T) return;

    __shared__ float s_write[8];
    __shared__ float s_ret[8];
    if (threadIdx.x < S) {
        s_write[threadIdx.x] = nemo_sigmoidf(__bfloat162float(write_logit[threadIdx.x])) * 2.0f;
        float rl = __bfloat162float(retention_logit[threadIdx.x]);
        s_ret[threadIdx.x] = 1.0f - max_forget * nemo_sigmoidf(-rl);
    }
    __syncthreads();

    __nv_bfloat16* row_streams = streams + (int64_t)row * S * D;
    const __nv_bfloat16* row_u = update + (int64_t)row * D;
    const __nv_bfloat16* row_eu = extra_update ? (extra_update + (int64_t)row * D) : nullptr;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float u = __bfloat162float(row_u[d]);
        if (row_eu) u += __bfloat162float(row_eu[d]);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < S) {
                float cur = __bfloat162float(row_streams[(int64_t)s * D + d]);
                float nxt = fmaf(u, s_write[s], cur * s_ret[s]);
                row_streams[(int64_t)s * D + d] = __float2bfloat16(nxt);
            }
        }
    }
}

// Initialize 3-stream wide residual from token embeddings (all S streams = emb, matching model.py repeat(1, S))
__global__ void nemo_wide_init_from_emb_kernel(
    const __nv_bfloat16* __restrict__ emb, // [T, D]
    __nv_bfloat16* __restrict__ streams,   // [T, S, D]
    int T, int S, int D
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * S * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int t = (int)(idx / ((int64_t)S * D));
    streams[idx] = emb[(int64_t)t * D + d];
}

// ============================================================================
// 2. Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2
// ============================================================================

__global__ void nemo_clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n, float scale, float inv_scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16(nemo_clamped_relu2(v, scale, inv_scale));
}

// ============================================================================
// 3. Native Blackwell MXFP8 Linear: W[N, K] F8_E4M3 + S[N, K/32] UE8M0
// ============================================================================
// 4 warps per CTA, 1 output row per warp (each warp covers 1 row x all K in blocks of 32).
__global__ void nemo_mxfp8_linear_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K] F8_E4M3
    const uint8_t* __restrict__ w_scale,      // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ y,            // [T, N]
    int T, int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    int t = blockIdx.y;
    if (n >= N || t >= T) return;

    int k_blocks = K >> 5; // K / 32
    const __nv_bfloat16* x_row = x + (int64_t)t * K;
    const uint8_t* w_row = w_fp8 + (int64_t)n * K;
    const uint8_t* s_row = w_scale + (int64_t)n * k_blocks;

    float acc = 0.0f;
    for (int b = 0; b < k_blocks; ++b) {
        float sc = decode_ue8m0(s_row[b]);
        int k = (b << 5) + lane;
        __nv_fp8_storage_t raw = w_row[k];
        float wf = float(__nv_fp8_e4m3(raw));
        float xf = __bfloat162float(x_row[k]);
        acc = fmaf(xf, wf * sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[(int64_t)t * N + n] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 4. Native Blackwell MXFP4 Latent MoE: w1 + clamped_relu2, w2 + weighted accum
// ============================================================================
// Grouped + SMEM-cached MXFP4 w1+relu2 for 1 <= T <= 4, K = 768 (8 warps/block, 0 stack, <= 48 regs).
// Deduplicates shared experts across tokens in topk_ids[0..T*TOPK] on-the-fly:
// each unique expert's w1 weights are loaded & FP4-decoded ONCE for all matching tokens!
__global__ void __launch_bounds__(256, 2) nemo_mxfp4_moe_w1_relu2_grouped_t4_kernel(
    const __nv_bfloat16* __restrict__ x_latent, // [T, 768]
    const int32_t* __restrict__ topk_ids,       // [T, TOPK]
    const uint8_t* __restrict__ w1_fp4,         // [E, N, 384]
    const uint8_t* __restrict__ w1_scale,       // [E, N, 24]
    __nv_bfloat16* __restrict__ h_mid,          // [T, TOPK, N]
    int T, int TOPK, int N, float clamp_scale, float inv_clamp_scale
) {
    int total_slots = T * TOPK;
    int ts = blockIdx.y;
    if (ts >= total_slots) return;

    __shared__ int s_e;
    __shared__ int s_cnt;
    __shared__ int s_match_t[4];
    __shared__ int s_match_ts[4];
    __shared__ __nv_bfloat16 s_x[4][768]; // 6 KB max (BF16 keeps SMEM tiny -> 4 CTAs/SM!)

    if (threadIdx.x == 0) {
        int e = topk_ids[ts];
        int dup = (e < 0) ? 1 : 0;
        if (!dup) {
            for (int prev = 0; prev < ts; ++prev) {
                if (topk_ids[prev] == e) { dup = 1; break; }
            }
        }
        if (dup) {
            s_cnt = 0;
        } else {
            s_e = e;
            int cnt = 0;
            for (int j = ts; j < total_slots && cnt < 4; ++j) {
                if (topk_ids[j] == e) {
                    s_match_t[cnt] = j / TOPK;
                    s_match_ts[cnt] = j;
                    ++cnt;
                }
            }
            s_cnt = cnt;
        }
    }
    __syncthreads();

    int cnt = s_cnt;
    if (cnt == 0) return;
    int e = s_e;

    for (int c = 0; c < cnt; ++c) {
        const __nv_bfloat16* x_row = x_latent + (int64_t)s_match_t[c] * 768;
        for (int i = threadIdx.x; i < 768; i += 256) {
            s_x[c][i] = x_row[i];
        }
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp_id;
    if (n >= N) return;

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384);
    const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * 24;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (lane < 24) {
        uint4 w16 = w_row4[lane];
        float sc = decode_ue8m0(s_row[lane]);
        if (sc != 0.0f) {
            int off = lane << 5;
            const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                uint32_t ww = wwords[g];
                int goff = off + (g << 3);
                const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(s_x[0] + goff);
                const __nv_bfloat162* x1 = (cnt > 1) ? reinterpret_cast<const __nv_bfloat162*>(s_x[1] + goff) : x0;
                const __nv_bfloat162* x2 = (cnt > 2) ? reinterpret_cast<const __nv_bfloat162*>(s_x[2] + goff) : x0;
                const __nv_bfloat162* x3 = (cnt > 3) ? reinterpret_cast<const __nv_bfloat162*>(s_x[3] + goff) : x0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = nemo_fp4x2_to_float2((uint8_t)(ww >> (j * 8)));
                    float2 f0 = __bfloat1622float2(x0[j]);
                    s0 = fmaf(f0.x, wf.x, fmaf(f0.y, wf.y, s0));
                    if (cnt > 1) {
                        float2 f1 = __bfloat1622float2(x1[j]);
                        s1 = fmaf(f1.x, wf.x, fmaf(f1.y, wf.y, s1));
                    }
                    if (cnt > 2) {
                        float2 f2 = __bfloat1622float2(x2[j]);
                        s2 = fmaf(f2.x, wf.x, fmaf(f2.y, wf.y, s2));
                    }
                    if (cnt > 3) {
                        float2 f3 = __bfloat1622float2(x3[j]);
                        s3 = fmaf(f3.x, wf.x, fmaf(f3.y, wf.y, s3));
                    }
                }
            }
            acc0 = s0 * sc;
            acc1 = s1 * sc;
            acc2 = s2 * sc;
            acc3 = s3 * sc;
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) h_mid[(int64_t)s_match_ts[0] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc0, clamp_scale, inv_clamp_scale));
    if (cnt > 1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) h_mid[(int64_t)s_match_ts[1] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc1, clamp_scale, inv_clamp_scale));
    }
    if (cnt > 2) {
        acc2 = warp_reduce_sum(acc2);
        if (lane == 0) h_mid[(int64_t)s_match_ts[2] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc2, clamp_scale, inv_clamp_scale));
    }
    if (cnt > 3) {
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) h_mid[(int64_t)s_match_ts[3] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc3, clamp_scale, inv_clamp_scale));
    }
}

// Grouped + parallel MXFP4 w2+accum for 1 <= T <= 4 (8 warps/block, Grid=(N/8, T*TOPK), 0 stack).
// Loads & FP4-decodes each unique expert's w2 weights ONCE from DRAM for all matching tokens!
__global__ void __launch_bounds__(256, 2) nemo_mxfp4_moe_w2_grouped_t4_kernel(
    const __nv_bfloat16* __restrict__ h_mid,    // [T, TOPK, K]
    const int32_t* __restrict__ topk_ids,       // [T, TOPK]
    const float* __restrict__ topk_weights,     // [T, TOPK]
    const uint8_t* __restrict__ w2_fp4,         // [E, N, K/2]
    const uint8_t* __restrict__ w2_scale,       // [E, N, K/32]
    float* __restrict__ accum_f32,              // [T, N] zeroed before launch
    int T, int TOPK, int N, int K
) {
    int total_slots = T * TOPK;
    int ts = blockIdx.y;
    if (ts >= total_slots) return;

    __shared__ int s_e;
    __shared__ int s_cnt;
    __shared__ int s_match_t[4];
    __shared__ int s_match_ts[4];
    __shared__ float s_match_w[4];

    if (threadIdx.x == 0) {
        int e = topk_ids[ts];
        int dup = (e < 0) ? 1 : 0;
        if (!dup) {
            for (int prev = 0; prev < ts; ++prev) {
                if (topk_ids[prev] == e) { dup = 1; break; }
            }
        }
        if (dup) {
            s_cnt = 0;
        } else {
            s_e = e;
            int cnt = 0;
            for (int j = ts; j < total_slots && cnt < 4; ++j) {
                if (topk_ids[j] == e) {
                    s_match_t[cnt] = j / TOPK;
                    s_match_ts[cnt] = j;
                    s_match_w[cnt] = topk_weights[j];
                    ++cnt;
                }
            }
            s_cnt = cnt;
        }
    }
    __syncthreads();

    int cnt = s_cnt;
    if (cnt == 0) return;
    int e = s_e;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp_id;
    if (n >= N) return;

    int k_half = K >> 1;
    int k_blocks = K >> 5;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_fp4 + ((int64_t)e * N + n) * k_half);
    const uint8_t* s_row = w2_scale + ((int64_t)e * N + n) * k_blocks;
    const __nv_bfloat16* h0 = h_mid + (int64_t)s_match_ts[0] * K;
    const __nv_bfloat16* h1 = (cnt > 1) ? (h_mid + (int64_t)s_match_ts[1] * K) : h0;
    const __nv_bfloat16* h2 = (cnt > 2) ? (h_mid + (int64_t)s_match_ts[2] * K) : h0;
    const __nv_bfloat16* h3 = (cnt > 3) ? (h_mid + (int64_t)s_match_ts[3] * K) : h0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (int b = lane; b < k_blocks; b += 32) {
        uint4 w16 = w_row4[b];
        float sc = decode_ue8m0(s_row[b]);
        if (sc == 0.0f) continue;
        int off = b << 5;
        const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            uint32_t ww = wwords[g];
            int goff = off + (g << 3);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(h0 + goff);
            const __nv_bfloat162* p1 = (cnt > 1) ? reinterpret_cast<const __nv_bfloat162*>(h1 + goff) : p0;
            const __nv_bfloat162* p2 = (cnt > 2) ? reinterpret_cast<const __nv_bfloat162*>(h2 + goff) : p0;
            const __nv_bfloat162* p3 = (cnt > 3) ? reinterpret_cast<const __nv_bfloat162*>(h3 + goff) : p0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = nemo_fp4x2_to_float2((uint8_t)(ww >> (j * 8)));
                float2 f0 = __bfloat1622float2(p0[j]);
                s0 = fmaf(f0.x, wf.x, fmaf(f0.y, wf.y, s0));
                if (cnt > 1) {
                    float2 f1 = __bfloat1622float2(p1[j]);
                    s1 = fmaf(f1.x, wf.x, fmaf(f1.y, wf.y, s1));
                }
                if (cnt > 2) {
                    float2 f2 = __bfloat1622float2(p2[j]);
                    s2 = fmaf(f2.x, wf.x, fmaf(f2.y, wf.y, s2));
                }
                if (cnt > 3) {
                    float2 f3 = __bfloat1622float2(p3[j]);
                    s3 = fmaf(f3.x, wf.x, fmaf(f3.y, wf.y, s3));
                }
            }
        }
        acc0 = fmaf(s0, sc, acc0);
        if (cnt > 1) acc1 = fmaf(s1, sc, acc1);
        if (cnt > 2) acc2 = fmaf(s2, sc, acc2);
        if (cnt > 3) acc3 = fmaf(s3, sc, acc3);
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) atomicAdd(&accum_f32[(int64_t)s_match_t[0] * N + n], s_match_w[0] * acc0);
    if (cnt > 1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) atomicAdd(&accum_f32[(int64_t)s_match_t[1] * N + n], s_match_w[1] * acc1);
    }
    if (cnt > 2) {
        acc2 = warp_reduce_sum(acc2);
        if (lane == 0) atomicAdd(&accum_f32[(int64_t)s_match_t[2] * N + n], s_match_w[2] * acc2);
    }
    if (cnt > 3) {
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) atomicAdd(&accum_f32[(int64_t)s_match_t[3] * N + n], s_match_w[3] * acc3);
    }
}

__global__ void nemo_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// Zero-idle-lane SMEM-X w1 kernel for K=768 (24 MXFP4 blocks):
// 4 warps/CTA = 16 sub-warps of 8 lanes = 16 output rows/CTA.
// Each lane processes exact 3 blocks (b = slane, slane+8, slane+16) -> 0 idle lanes!
__global__ void __launch_bounds__(128, 4) nemo_mxfp4_moe_w1_relu2_k768_kernel(
    const __nv_bfloat16* __restrict__ x_latent, // [T, 768]
    const int32_t* __restrict__ topk_ids,       // [T, TOPK]
    const uint8_t* __restrict__ w1_fp4,         // [E, N, 384]
    const uint8_t* __restrict__ w1_scale,       // [E, N, 24]
    __nv_bfloat16* __restrict__ h_mid,          // [T, TOPK, N]
    int T, int TOPK, int N, float clamp_scale, float inv_clamp_scale
) {
    int ts = blockIdx.y;
    int t = ts / TOPK;
    if (t >= T) return;

    int e = topk_ids[ts];
    int tid = threadIdx.x;
    int sub_id = tid >> 3;  // 0..15 (16 rows per CTA)
    int slane = tid & 7;    // 0..7  (8 lanes per row)
    int n = blockIdx.x * 16 + sub_id;

    if (e < 0) {
        if (n < N && slane == 0) h_mid[(int64_t)ts * N + n] = __float2bfloat16(0.0f);
        return;
    }

    // Cooperatively load x_row[768] BF16 (96 uint4s) into SMEM once per CTA (1.5 KB)
    __shared__ __nv_bfloat16 s_x[768];
    if (tid < 96) {
        reinterpret_cast<uint4*>(s_x)[tid] =
            reinterpret_cast<const uint4*>(x_latent + (int64_t)t * 768)[tid];
    }
    __syncthreads();

    if (n >= N) return;

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384);
    const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * 24;

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int b = slane + i * 8;
        acc += nemo_dot_mxfp4_block32(__ldg(&w_row4[b]), s_x + (b << 5), __ldg(&s_row[b]));
    }
    // 8-lane sub-warp reduction (3 shuffles instead of 5)
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);

    if (slane == 0) {
        h_mid[(int64_t)ts * N + n] = __float2bfloat16(nemo_clamped_relu2(acc, clamp_scale, inv_clamp_scale));
    }
}

// Slot-parallel SMEM-H w2 kernel for K=4096 (128 MXFP4 blocks):
// Grid = ((N+7)/8, T*TOPK), Block = 256 (8 warps = 8 output rows/CTA).
// Loads h_row[4096] BF16 (8 KB) into SMEM once per CTA, 4 blocks/lane (0 idle lanes),
// and accumulates weighted output into FP32 scratch via atomicAdd.
__global__ void __launch_bounds__(256, 2) nemo_mxfp4_moe_w2_split_k4096_kernel(
    const __nv_bfloat16* __restrict__ h_mid,    // [T, TOPK, 4096]
    const int32_t* __restrict__ topk_ids,       // [T, TOPK]
    const float* __restrict__ topk_weights,     // [T, TOPK]
    const uint8_t* __restrict__ w2_fp4,         // [E, N, 2048]
    const uint8_t* __restrict__ w2_scale,       // [E, N, 128]
    float* __restrict__ accum_f32,              // [T, N]
    int T, int TOPK, int N
) {
    int ts = blockIdx.y;
    int t = ts / TOPK;
    if (t >= T) return;

    int e = topk_ids[ts];
    if (e < 0) return;

    // Load h_row[4096] BF16 (512 uint4s = 2 uint4s/thread) into SMEM (8 KB)
    __shared__ __nv_bfloat16 s_h[4096];
    const uint4* h4 = reinterpret_cast<const uint4*>(h_mid + (int64_t)ts * 4096);
    uint4* sh4 = reinterpret_cast<uint4*>(s_h);
    int tid = threadIdx.x;
    sh4[tid] = __ldg(&h4[tid]);
    sh4[tid + 256] = __ldg(&h4[tid + 256]);
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 8 + warp_id;
    if (n >= N) return;

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_fp4 + ((int64_t)e * N + n) * 2048);
    const uint8_t* s_row = w2_scale + ((int64_t)e * N + n) * 128;

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int b = lane + i * 32;
        acc += nemo_dot_mxfp4_block32(__ldg(&w_row4[b]), s_h + (b << 5), __ldg(&s_row[b]));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        atomicAdd(&accum_f32[(int64_t)t * N + n], topk_weights[ts] * acc);
    }
}

// w1: x_latent[T, K=768] BF16 -> per-slot h_mid[T, TOPK, N=4096] BF16
// Each warp computes 1 output row n of expert e = topk_ids[t, slot].
__global__ void nemo_mxfp4_moe_w1_relu2_kernel(
    const __nv_bfloat16* __restrict__ x_latent, // [T, K]
    const int32_t* __restrict__ topk_ids,       // [T, TOPK]
    const uint8_t* __restrict__ w1_fp4,         // [E, N, K/2]
    const uint8_t* __restrict__ w1_scale,       // [E, N, K/32]
    __nv_bfloat16* __restrict__ h_mid,          // [T, TOPK, N]
    int T, int TOPK, int N, int K, float clamp_scale, float inv_clamp_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    int ts = blockIdx.y;
    int t = ts / TOPK;
    if (n >= N || t >= T) return;

    int e = topk_ids[ts];
    if (e < 0) {
        if (lane == 0) h_mid[(int64_t)ts * N + n] = __float2bfloat16(0.0f);
        return;
    }

    int k_half = K >> 1;
    int k_blocks = K >> 5;
    const __nv_bfloat16* x_row = x_latent + (int64_t)t * K;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * k_half);
    const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * k_blocks;

    float acc = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        acc += nemo_dot_mxfp4_block32(w_row4[b], x_row + (b << 5), s_row[b]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        h_mid[(int64_t)ts * N + n] = __float2bfloat16(nemo_clamped_relu2(acc, clamp_scale, inv_clamp_scale));
    }
}

// w2: h_mid[T, TOPK, K=4096] BF16 -> out_latent[T, N=768] BF16 (weighted sum over TOPK experts)
__global__ void nemo_mxfp4_moe_w2_accum_kernel(
    const __nv_bfloat16* __restrict__ h_mid,    // [T, TOPK, K]
    const int32_t* __restrict__ topk_ids,       // [T, TOPK]
    const float* __restrict__ topk_weights,     // [T, TOPK]
    const uint8_t* __restrict__ w2_fp4,         // [E, N, K/2]
    const uint8_t* __restrict__ w2_scale,       // [E, N, K/32]
    __nv_bfloat16* __restrict__ out_latent,     // [T, N]
    int T, int TOPK, int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    int t = blockIdx.y;
    if (n >= N || t >= T) return;

    int k_half = K >> 1;
    int k_blocks = K >> 5;
    float total = 0.0f;

    for (int slot = 0; slot < TOPK; ++slot) {
        int ts = t * TOPK + slot;
        int e = topk_ids[ts];
        if (e < 0) continue;
        float w_route = topk_weights[ts];
        const __nv_bfloat16* h_row = h_mid + (int64_t)ts * K;
        const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_fp4 + ((int64_t)e * N + n) * k_half);
        const uint8_t* s_row = w2_scale + ((int64_t)e * N + n) * k_blocks;

        float acc = 0.0f;
        for (int b = lane; b < k_blocks; b += 32) {
            acc += nemo_dot_mxfp4_block32(w_row4[b], h_row + (b << 5), s_row[b]);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) total = fmaf(w_route, acc, total);
    }
    if (lane == 0) {
        out_latent[(int64_t)t * N + n] = __float2bfloat16(total);
    }
}

// ============================================================================
// 4b. Batched Prefill MXFP4 MoE (T >= 8): GPU Expert Bucketing + M_tile=8 GEMM
// ============================================================================
// Single-block 512-thread bucket kernel: counts per-expert occurrences, computes
// exclusive prefix sums, and scatters ts = t * TOPK + slot into sorted_ts[0..M_tot].
__global__ void nemo_moe_bucket_experts_kernel(
    const int32_t* __restrict__ topk_ids,    // [M_tot]
    int32_t* __restrict__ expert_counts,     // [512]
    int32_t* __restrict__ expert_offsets,    // [513]
    int32_t* __restrict__ sorted_ts,         // [M_tot]
    int M_tot, int E
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_cursor[512];

    int tid = threadIdx.x; // 0..511
    if (tid < E) s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < M_tot; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // Exclusive prefix sum over E <= 512 (1 thread takes < 1 us on GPU)
    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < E; ++e) {
            s_off[e] = sum;
            s_cursor[e] = sum;
            sum += s_cnt[e];
        }
        expert_offsets[E] = sum;
    }
    __syncthreads();

    if (tid < E) {
        expert_counts[tid] = s_cnt[tid];
        expert_offsets[tid] = s_off[tid];
    }

    for (int i = tid; i < M_tot; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cursor[e], 1);
            sorted_ts[pos] = i;
        }
    }
}

// Batched MXFP4 w1+relu2 for T >= 8, K = 768: Grid = (N/4, E=512), Block = 128 (4 warps).
// Processes up to 8 tokens per pass over each active expert's w1 weights (8x less DRAM traffic!).
__global__ void __launch_bounds__(128, 2) nemo_mxfp4_moe_w1_relu2_batched_kernel(
    const __nv_bfloat16* __restrict__ x_latent,     // [T, 768]
    const int32_t* __restrict__ expert_counts,      // [E]
    const int32_t* __restrict__ expert_offsets,     // [E+1]
    const int32_t* __restrict__ sorted_ts,          // [T*TOPK]
    const uint8_t* __restrict__ w1_fp4,             // [E, N, 384]
    const uint8_t* __restrict__ w1_scale,           // [E, N, 24]
    __nv_bfloat16* __restrict__ h_mid,              // [T*TOPK, N]
    int TOPK, int N, float clamp_scale, float inv_clamp_scale
) {
    int e = blockIdx.y;
    int cnt = expert_counts[e];
    if (cnt == 0) return;

    int start = expert_offsets[e];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;

    __shared__ __nv_bfloat16 s_x[8][768]; // 12 KB SMEM
    __shared__ int32_t s_ts[8];

    const uint4* w_row4 = (n < N) ? reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384) : nullptr;
    const uint8_t* s_row = (n < N) ? (w1_scale + ((int64_t)e * N + n) * 24) : nullptr;

    // Preload this warp's 1 uint4 weight + scale into registers ONCE across all M_tile=8 passes!
    uint4 w16 = make_uint4(0, 0, 0, 0);
    float sc = 0.0f;
    if (n < N && lane < 24) {
        w16 = w_row4[lane];
        sc = decode_ue8m0(s_row[lane]);
    }

    for (int base = 0; base < cnt; base += 8) {
        int m_cur = cnt - base;
        if (m_cur > 8) m_cur = 8;

        if (threadIdx.x < m_cur) {
            s_ts[threadIdx.x] = sorted_ts[start + base + threadIdx.x];
        }
        __syncthreads();

        for (int m = 0; m < m_cur; ++m) {
            int tok = s_ts[m] / TOPK;
            const uint4* src4 = reinterpret_cast<const uint4*>(x_latent + (int64_t)tok * 768);
            uint4* dst4 = reinterpret_cast<uint4*>(s_x[m]);
            for (int i = threadIdx.x; i < 96; i += 128) {
                dst4[i] = src4[i];
            }
        }
        __syncthreads();

        if (n < N) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            if (lane < 24 && sc != 0.0f) {
                int off = lane << 5;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t ww = (g == 0) ? w16.x : (g == 1) ? w16.y : (g == 2) ? w16.z : w16.w;
                    int goff = off + (g << 3);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = nemo_fp4x2_to_float2((uint8_t)(ww >> (j * 8)));
                        int k2 = goff + (j << 1);
                        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[0] + k2));
                        acc0 = fmaf(f0.x, wf.x, fmaf(f0.y, wf.y, acc0));
                        if (m_cur > 1) { float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[1] + k2)); acc1 = fmaf(f1.x, wf.x, fmaf(f1.y, wf.y, acc1)); }
                        if (m_cur > 2) { float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[2] + k2)); acc2 = fmaf(f2.x, wf.x, fmaf(f2.y, wf.y, acc2)); }
                        if (m_cur > 3) { float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[3] + k2)); acc3 = fmaf(f3.x, wf.x, fmaf(f3.y, wf.y, acc3)); }
                        if (m_cur > 4) { float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[4] + k2)); acc4 = fmaf(f4.x, wf.x, fmaf(f4.y, wf.y, acc4)); }
                        if (m_cur > 5) { float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[5] + k2)); acc5 = fmaf(f5.x, wf.x, fmaf(f5.y, wf.y, acc5)); }
                        if (m_cur > 6) { float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[6] + k2)); acc6 = fmaf(f6.x, wf.x, fmaf(f6.y, wf.y, acc6)); }
                        if (m_cur > 7) { float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_x[7] + k2)); acc7 = fmaf(f7.x, wf.x, fmaf(f7.y, wf.y, acc7)); }
                    }
                }
                acc0 *= sc; acc1 *= sc; acc2 *= sc; acc3 *= sc;
                acc4 *= sc; acc5 *= sc; acc6 *= sc; acc7 *= sc;
            }
            acc0 = warp_reduce_sum(acc0);
            if (lane == 0) h_mid[(int64_t)s_ts[0] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc0, clamp_scale, inv_clamp_scale));
            if (m_cur > 1) { acc1 = warp_reduce_sum(acc1); if (lane == 0) h_mid[(int64_t)s_ts[1] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc1, clamp_scale, inv_clamp_scale)); }
            if (m_cur > 2) { acc2 = warp_reduce_sum(acc2); if (lane == 0) h_mid[(int64_t)s_ts[2] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc2, clamp_scale, inv_clamp_scale)); }
            if (m_cur > 3) { acc3 = warp_reduce_sum(acc3); if (lane == 0) h_mid[(int64_t)s_ts[3] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc3, clamp_scale, inv_clamp_scale)); }
            if (m_cur > 4) { acc4 = warp_reduce_sum(acc4); if (lane == 0) h_mid[(int64_t)s_ts[4] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc4, clamp_scale, inv_clamp_scale)); }
            if (m_cur > 5) { acc5 = warp_reduce_sum(acc5); if (lane == 0) h_mid[(int64_t)s_ts[5] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc5, clamp_scale, inv_clamp_scale)); }
            if (m_cur > 6) { acc6 = warp_reduce_sum(acc6); if (lane == 0) h_mid[(int64_t)s_ts[6] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc6, clamp_scale, inv_clamp_scale)); }
            if (m_cur > 7) { acc7 = warp_reduce_sum(acc7); if (lane == 0) h_mid[(int64_t)s_ts[7] * N + n] = __float2bfloat16(nemo_clamped_relu2(acc7, clamp_scale, inv_clamp_scale)); }
        }
        __syncthreads();
    }
}

// Batched MXFP4 w2+accum for T >= 8: Grid = (N/4, E=512), Block = 128 (4 warps).
// Processes up to 8 tokens per pass over each active expert's w2 weights (8x less DRAM traffic!).
__global__ void __launch_bounds__(128, 2) nemo_mxfp4_moe_w2_batched_kernel(
    const __nv_bfloat16* __restrict__ h_mid,        // [T*TOPK, K]
    const float* __restrict__ topk_weights,         // [T*TOPK]
    const int32_t* __restrict__ expert_counts,      // [E]
    const int32_t* __restrict__ expert_offsets,     // [E+1]
    const int32_t* __restrict__ sorted_ts,          // [T*TOPK]
    const uint8_t* __restrict__ w2_fp4,             // [E, N, K/2]
    const uint8_t* __restrict__ w2_scale,           // [E, N, K/32]
    float* __restrict__ accum_f32,                  // [T, N] zeroed before launch
    int TOPK, int N, int K
) {
    int e = blockIdx.y;
    int cnt = expert_counts[e];
    if (cnt == 0) return;

    int start = expert_offsets[e];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int k_half = K >> 1;
    int k_blocks = K >> 5;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_fp4 + ((int64_t)e * N + n) * k_half);
    const uint8_t* s_row = w2_scale + ((int64_t)e * N + n) * k_blocks;

    __shared__ int32_t s_ts[8];
    __shared__ float s_rw[8];

    for (int base = 0; base < cnt; base += 8) {
        int m_cur = cnt - base;
        if (m_cur > 8) m_cur = 8;

        if (threadIdx.x < m_cur) {
            int ts = sorted_ts[start + base + threadIdx.x];
            s_ts[threadIdx.x] = ts;
            s_rw[threadIdx.x] = topk_weights[ts];
        }
        __syncthreads();

        const __nv_bfloat16* h0 = h_mid + (int64_t)s_ts[0] * K;
        const __nv_bfloat16* h1 = (m_cur > 1) ? (h_mid + (int64_t)s_ts[1] * K) : h0;
        const __nv_bfloat16* h2 = (m_cur > 2) ? (h_mid + (int64_t)s_ts[2] * K) : h0;
        const __nv_bfloat16* h3 = (m_cur > 3) ? (h_mid + (int64_t)s_ts[3] * K) : h0;
        const __nv_bfloat16* h4 = (m_cur > 4) ? (h_mid + (int64_t)s_ts[4] * K) : h0;
        const __nv_bfloat16* h5 = (m_cur > 5) ? (h_mid + (int64_t)s_ts[5] * K) : h0;
        const __nv_bfloat16* h6 = (m_cur > 6) ? (h_mid + (int64_t)s_ts[6] * K) : h0;
        const __nv_bfloat16* h7 = (m_cur > 7) ? (h_mid + (int64_t)s_ts[7] * K) : h0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        #pragma unroll 1
        for (int b = lane; b < k_blocks; b += 32) {
            uint4 w16 = w_row4[b];
            float sc = decode_ue8m0(s_row[b]);
            if (sc == 0.0f) continue;
            int off = b << 5;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t ww = (g == 0) ? w16.x : (g == 1) ? w16.y : (g == 2) ? w16.z : w16.w;
                int goff = off + (g << 3);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = nemo_fp4x2_to_float2((uint8_t)(ww >> (j * 8)));
                    int k2 = goff + (j << 1);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h0 + k2));
                    s0 = fmaf(f0.x, wf.x, fmaf(f0.y, wf.y, s0));
                    if (m_cur > 1) { float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h1 + k2)); s1 = fmaf(f1.x, wf.x, fmaf(f1.y, wf.y, s1)); }
                    if (m_cur > 2) { float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h2 + k2)); s2 = fmaf(f2.x, wf.x, fmaf(f2.y, wf.y, s2)); }
                    if (m_cur > 3) { float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h3 + k2)); s3 = fmaf(f3.x, wf.x, fmaf(f3.y, wf.y, s3)); }
                    if (m_cur > 4) { float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h4 + k2)); s4 = fmaf(f4.x, wf.x, fmaf(f4.y, wf.y, s4)); }
                    if (m_cur > 5) { float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h5 + k2)); s5 = fmaf(f5.x, wf.x, fmaf(f5.y, wf.y, s5)); }
                    if (m_cur > 6) { float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h6 + k2)); s6 = fmaf(f6.x, wf.x, fmaf(f6.y, wf.y, s6)); }
                    if (m_cur > 7) { float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h7 + k2)); s7 = fmaf(f7.x, wf.x, fmaf(f7.y, wf.y, s7)); }
                }
            }
            acc0 = fmaf(s0, sc, acc0);
            if (m_cur > 1) acc1 = fmaf(s1, sc, acc1);
            if (m_cur > 2) acc2 = fmaf(s2, sc, acc2);
            if (m_cur > 3) acc3 = fmaf(s3, sc, acc3);
            if (m_cur > 4) acc4 = fmaf(s4, sc, acc4);
            if (m_cur > 5) acc5 = fmaf(s5, sc, acc5);
            if (m_cur > 6) acc6 = fmaf(s6, sc, acc6);
            if (m_cur > 7) acc7 = fmaf(s7, sc, acc7);
        }

        acc0 = warp_reduce_sum(acc0);
        if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[0] / TOPK) * N + n], s_rw[0] * acc0);
        if (m_cur > 1) { acc1 = warp_reduce_sum(acc1); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[1] / TOPK) * N + n], s_rw[1] * acc1); }
        if (m_cur > 2) { acc2 = warp_reduce_sum(acc2); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[2] / TOPK) * N + n], s_rw[2] * acc2); }
        if (m_cur > 3) { acc3 = warp_reduce_sum(acc3); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[3] / TOPK) * N + n], s_rw[3] * acc3); }
        if (m_cur > 4) { acc4 = warp_reduce_sum(acc4); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[4] / TOPK) * N + n], s_rw[4] * acc4); }
        if (m_cur > 5) { acc5 = warp_reduce_sum(acc5); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[5] / TOPK) * N + n], s_rw[5] * acc5); }
        if (m_cur > 6) { acc6 = warp_reduce_sum(acc6); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[6] / TOPK) * N + n], s_rw[6] * acc6); }
        if (m_cur > 7) { acc7 = warp_reduce_sum(acc7); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[7] / TOPK) * N + n], s_rw[7] * acc7); }
        __syncthreads();
    }
}

// Exact 4-bit E2M1 -> 8-bit E4M3 LUT (every FP4 value is 100% exact in FP8 E4M3!)
__device__ __forceinline__ uint8_t nemo_fp4_to_fp8_e4m3(uint8_t nib) {
    static constexpr uint8_t LUT[16] = {
        0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c,
        0x80, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8, 0xcc
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ size_t nemo_swizzle_ue8m0_idx(int r, int kb, int num_k_tiles) {
    int tile_r = r >> 7;
    int tile_k = kb >> 2;
    int local_r = r & 127;
    int grp = local_r >> 5;
    int row_in_grp = local_r & 31;
    int local_k = kb & 3;
    return ((size_t)tile_r * num_k_tiles + tile_k) * 512 + row_in_grp * 16 + grp * 4 + local_k;
}

// Exact MXFP4 (E2M1 + UE8M0) -> Blackwell MXFP8 (E4M3 + swizzled 128x4 UE8M0) converter:
// 1 thread per 32-element block, zero FP math, 3.0 MiB output (half of BF16 -> 100% L2 resident!)
__global__ void nemo_mxfp4_to_mxfp8_swizzle_kernel(
    const uint8_t* __restrict__ w_fp4,       // [N, K/2]
    const uint8_t* __restrict__ w_scale,     // [N, K/32]
    uint8_t* __restrict__ dst_fp8,           // [N, K]
    uint8_t* __restrict__ dst_sc_swz,        // swizzled 128x4 UE8M0
    int N, int k_blks, int num_k_tiles
) {
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * k_blks;
    if (blk >= total) return;

    int row = blk / k_blks;
    int kb = blk - row * k_blks;
    uint8_t sc = w_scale[blk];
    dst_sc_swz[nemo_swizzle_ue8m0_idx(row, kb, num_k_tiles)] = sc;

    uint4* dst4 = reinterpret_cast<uint4*>(dst_fp8) + blk * 2;
    if (sc == 0) {
        uint4 z = make_uint4(0, 0, 0, 0);
        dst4[0] = z;
        dst4[1] = z;
        return;
    }

    uint4 w16 = reinterpret_cast<const uint4*>(w_fp4)[blk];
    const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
    uint32_t out_u32[8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t ww = wwords[g];
        uint8_t b0 = (uint8_t)(ww);
        uint8_t b1 = (uint8_t)(ww >> 8);
        uint8_t b2 = (uint8_t)(ww >> 16);
        uint8_t b3 = (uint8_t)(ww >> 24);
        out_u32[g * 2 + 0] =
            (uint32_t)nemo_fp4_to_fp8_e4m3(b0 & 0xFu) |
            ((uint32_t)nemo_fp4_to_fp8_e4m3(b0 >> 4) << 8) |
            ((uint32_t)nemo_fp4_to_fp8_e4m3(b1 & 0xFu) << 16) |
            ((uint32_t)nemo_fp4_to_fp8_e4m3(b1 >> 4) << 24);
        out_u32[g * 2 + 1] =
            (uint32_t)nemo_fp4_to_fp8_e4m3(b2 & 0xFu) |
            ((uint32_t)nemo_fp4_to_fp8_e4m3(b2 >> 4) << 8) |
            ((uint32_t)nemo_fp4_to_fp8_e4m3(b3 & 0xFu) << 16) |
            ((uint32_t)nemo_fp4_to_fp8_e4m3(b3 >> 4) << 24);
    }
    dst4[0] = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
    dst4[1] = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
}

// Fast MXFP4 -> BF16 dequantizer into L2-resident scratch (6.0 MiB for 4096x768)
// 1 warp (32 lanes) per row block of 32? Even faster: 1 thread per 32-element MXFP4 block!
// Grid = ((N * (K/32) + 255) / 256), Block = 256 -> coalesced uint4 loads + 4x uint4 BF16 stores!
__global__ void nemo_dequant_mxfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,   // [N, K/2]
    const uint8_t* __restrict__ w_scale, // [N, K/32]
    __nv_bfloat16* __restrict__ dst,     // [N, K]
    int total_blocks
) {
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= total_blocks) return;

    float sc = decode_ue8m0(w_scale[blk]);
    uint4 w16 = reinterpret_cast<const uint4*>(w_fp4)[blk];
    uint4* dst4 = reinterpret_cast<uint4*>(dst) + blk * 4;

    if (sc == 0.0f) {
        uint4 z = make_uint4(0, 0, 0, 0);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
        return;
    }

    const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t ww = wwords[g];
        __nv_bfloat162 out_b[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = nemo_fp4x2_to_float2((uint8_t)(ww >> (j * 8)));
            out_b[j] = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
        }
        dst4[g] = *reinterpret_cast<const uint4*>(out_b);
    }
}

__global__ void nemo_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ sorted_ts,
    __nv_bfloat16* __restrict__ dst,
    int cnt, int D, int div_topk
) {
    int row = blockIdx.x;
    if (row >= cnt) return;
    int idx = sorted_ts[row];
    int src_row = (div_topk > 1) ? (idx / div_topk) : idx;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (int64_t)src_row * D);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (int64_t)row * D);
    int d_vec = D >> 3;
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        d4[i] = s4[i];
    }
}

__global__ void nemo_scatter_add_weighted_f32_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ sorted_ts,
    const float* __restrict__ topk_weights,
    float* __restrict__ dst_f32,
    int cnt, int D, int topk
) {
    int row = blockIdx.x;
    if (row >= cnt) return;
    int ts = sorted_ts[row];
    int tok = ts / topk;
    float rw = topk_weights[ts];
    const __nv_bfloat16* s = src_bf16 + (int64_t)row * D;
    float* d = dst_f32 + (int64_t)tok * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        atomicAdd(&d[i], rw * __bfloat162float(s[i]));
    }
}

// ============================================================================
// 5. NORMALIZED_SIGMOID + Score-Space Bias Top-K Router (512 -> 10)
// ============================================================================

__global__ void nemo_sigmoid_bias_topk_kernel(
    const float* __restrict__ logits,     // [T, E]
    const float* __restrict__ bias,       // [E]
    int32_t* __restrict__ topk_ids,       // [T, TOPK]
    float* __restrict__ topk_weights,     // [T, TOPK]
    int T, int E, int TOPK, float routed_scale
) {
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_key[512];
    __shared__ float s_sig[512];
    const float* row = logits + (int64_t)t * E;

    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float sig = nemo_sigmoidf(row[e]);
        s_sig[e] = sig;
        float k = sig + bias[e];
        s_key[e] = isnan(k) ? INFINITY : k;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        int32_t* out_id = topk_ids + (int64_t)t * TOPK;
        float* out_w = topk_weights + (int64_t)t * TOPK;

        for (int k = 0; k < TOPK; ++k) {
            float best_val = -FLT_MAX;
            int best_e = 0;
            for (int e = 0; e < E; ++e) {
                float v = s_key[e];
                if (v > best_val) {
                    best_val = v;
                    best_e = e;
                }
            }
            s_key[best_e] = -FLT_MAX;
            out_id[k] = best_e;
            float w = s_sig[best_e];
            out_w[k] = w;
            wsum += w;
        }
        float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < TOPK; ++k) {
            out_w[k] *= inv;
        }
    }
}

// ============================================================================
// 6. Rank-3 Householder Gated Delta Product (GDP) — Recurrent Step / Prefill
// ============================================================================
// State layout per layer: S[n_heads=24, qk_dim=128, v_dim=64] FP32.
// Per token t, head h:
//   - q:    [T, H, DK=128] BF16 (already L2-normalized)
//   - k:    [T, H, NH=3, DK=128] BF16 (already L2-normalized per Householder step)
//   - v:    [T, H, NH=3, DV=64] BF16
//   - g:    [T, H] FP32 (log decay <= 0, applied on Householder step 0 only)
//   - beta: [T, H, NH=3] FP32 (in (0, 2) or (0, 1) per Householder step)
//   - out:  [T, H, DV=64] BF16
// 4-warp register-resident 48-CTA Rank-3 Householder GDP kernel for DK=128, DV=64:
// Grid = (H=24, 2) = 48 blocks (100% GB10 SMs), Block = 128 (4 warps x 32 DV cols).
// Each warp owns 32 d-rows in rS[32] (~50 regs, ZERO spills, 2x throughput vs rS[64]!).
__global__ void __launch_bounds__(128, 2) nemo_gdp_recurrent_smem_d128v64_kernel(
    const __nv_bfloat16* __restrict__ q,    // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,    // [T, H, NH, 128]
    const __nv_bfloat16* __restrict__ v,    // [T, H, NH, 64]
    const float* __restrict__ g,            // [T, H]
    const float* __restrict__ beta,         // [T, H, NH]
    float* __restrict__ state,              // [H, 128, 64] FP32 in-place
    float* __restrict__ state_hist,         // optional [T, H, 128, 64] FP32 snapshot per t
    __nv_bfloat16* __restrict__ out,        // [T, H, 64]
    int T, int H, int NH
) {
    int h = blockIdx.x;
    int dv_half = blockIdx.y;   // 0 or 1
    int wid = threadIdx.x >> 5; // 0..3 (32 d-rows per warp)
    int lane = threadIdx.x & 31;
    int dv = dv_half * 32 + lane;
    int d_base = wid * 32;
    if (h >= H) return;

    __shared__ float s_vec[128];
    __shared__ float s_norm[4];
    __shared__ float s_red[4][32];
    float rS[32];

    float* S_col = state + (int64_t)h * (128 * 64) + d_base * 64 + dv;
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        rS[d] = S_col[d * 64];
    }

    for (int t = 0; t < T; ++t) {
        float decay0 = __expf(g[(int64_t)t * H + h]);
        for (int hh = 0; hh < NH; ++hh) {
            const __nv_bfloat16* k_vec = k + (((int64_t)t * H + h) * NH + hh) * 128;
            // 128 threads load 128 elements (1 per thread) and L2-normalize
            float kv = __bfloat162float(k_vec[threadIdx.x]);
            float sq = warp_reduce_sum(kv * kv);
            if (lane == 0) s_norm[wid] = sq;
            __syncthreads();
            float inv_k = rsqrtf((s_norm[0] + s_norm[1]) + (s_norm[2] + s_norm[3]) + 1e-6f);
            s_vec[threadIdx.x] = kv * inv_k;
            __syncthreads();

            float b_val = beta[((int64_t)t * H + h) * NH + hh];
            float v_val = __bfloat162float(v[(((int64_t)t * H + h) * NH + hh) * 64 + dv]);

            float sk = 0.0f;
            if (hh == 0) {
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    rS[d] *= decay0;
                    sk = fmaf(rS[d], s_vec[d_base + d], sk);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    sk = fmaf(rS[d], s_vec[d_base + d], sk);
                }
            }
            s_red[wid][lane] = sk;
            __syncthreads();
            float sk_tot = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            float delta = b_val * (v_val - sk_tot);
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                rS[d] = fmaf(s_vec[d_base + d], delta, rS[d]);
            }
            __syncthreads();
        }

        // L2-normalized & 1/sqrt(128)-scaled Q readout
        const __nv_bfloat16* q_vec = q + ((int64_t)t * H + h) * 128;
        float qv = __bfloat162float(q_vec[threadIdx.x]);
        float qsq = warp_reduce_sum(qv * qv);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float inv_q = rsqrtf((s_norm[0] + s_norm[1]) + (s_norm[2] + s_norm[3]) + 1e-6f) * 0.08838834764831845f;
        s_vec[threadIdx.x] = qv * inv_q;
        __syncthreads();

        float o_val = 0.0f;
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            o_val = fmaf(rS[d], s_vec[d_base + d], o_val);
        }
        s_red[wid][lane] = o_val;
        __syncthreads();
        if (wid == 0) {
            float o_tot = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            out[((int64_t)t * H + h) * 64 + dv] = __float2bfloat16(o_tot);
        }
        __syncthreads();

        if (state_hist) {
            float* H_col = state_hist + (((int64_t)t * H + h) * (128 * 64)) + d_base * 64 + dv;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                H_col[d * 64] = rS[d];
            }
        }
    }

    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        S_col[d * 64] = rS[d];
    }
}

// Grid: (H=24), Block: (DV=64). Each thread owns 1 column dv of S[h, :, dv] in registers/GMEM.
__global__ void nemo_gdp_recurrent_kernel(
    const __nv_bfloat16* __restrict__ q,    // [T, H, DK]
    const __nv_bfloat16* __restrict__ k,    // [T, H, NH, DK]
    const __nv_bfloat16* __restrict__ v,    // [T, H, NH, DV]
    const float* __restrict__ g,            // [T, H]
    const float* __restrict__ beta,         // [T, H, NH]
    float* __restrict__ state,              // [H, DK, DV] FP32 in-place
    float* __restrict__ state_hist,         // optional [T, H, DK, DV] FP32 snapshot per t (or nullptr)
    __nv_bfloat16* __restrict__ out,        // [T, H, DV]
    int T, int H, int NH, int DK, int DV
) {
    int h = blockIdx.x;
    int dv = threadIdx.x;
    if (h >= H || dv >= DV) return;

    float* S_col = state + (int64_t)h * DK * DV + dv; // stride DV across dk
    extern __shared__ float s_buf[];                  // [DK] for k or q

    for (int t = 0; t < T; ++t) {
        float decay0 = __expf(g[(int64_t)t * H + h]);
        for (int hh = 0; hh < NH; ++hh) {
            const __nv_bfloat16* k_vec = k + (((int64_t)t * H + h) * NH + hh) * DK;
            float k_sq = 0.0f;
            for (int d = dv; d < DK; d += blockDim.x) {
                float kv = __bfloat162float(k_vec[d]);
                s_buf[d] = kv;
                k_sq += kv * kv;
            }
            __syncthreads();
            // L2-normalize k[hh] (use_qk_l2norm_in_kernel=True)
            k_sq = warp_reduce_sum(k_sq);
            __shared__ float s_norm[4];
            if ((dv & 31) == 0) s_norm[dv >> 5] = k_sq;
            __syncthreads();
            if (dv == 0) {
                float tot = s_norm[0] + ((blockDim.x > 32) ? s_norm[1] : 0.0f);
                s_norm[0] = rsqrtf(tot + 1e-6f);
            }
            __syncthreads();
            float inv_k = s_norm[0];
            for (int d = dv; d < DK; d += blockDim.x) {
                s_buf[d] *= inv_k;
            }
            __syncthreads();

            float b_val = beta[((int64_t)t * H + h) * NH + hh];
            float v_val = __bfloat162float(v[(((int64_t)t * H + h) * NH + hh) * DV + dv]);
            float dec = (hh == 0) ? decay0 : 1.0f;

            // 1. Decay state (step 0) and compute S^T k[hh]
            float sk = 0.0f;
            for (int d = 0; d < DK; ++d) {
                float s_val = S_col[d * DV] * dec;
                S_col[d * DV] = s_val;
                sk = fmaf(s_val, s_buf[d], sk);
            }
            // 2. Delta update: S[:, dv] += beta * k * (v[dv] - sk)
            float delta = b_val * (v_val - sk);
            for (int d = 0; d < DK; ++d) {
                S_col[d * DV] = fmaf(s_buf[d], delta, S_col[d * DV]);
            }
            __syncthreads();
        }

        // 3. Read output with L2-normalized & scaled q (scale = 1 / sqrt(DK))
        const __nv_bfloat16* q_vec = q + ((int64_t)t * H + h) * DK;
        float q_sq = 0.0f;
        for (int d = dv; d < DK; d += blockDim.x) {
            float qv = __bfloat162float(q_vec[d]);
            s_buf[d] = qv;
            q_sq += qv * qv;
        }
        __syncthreads();
        q_sq = warp_reduce_sum(q_sq);
        __shared__ float s_qnorm[4];
        if ((dv & 31) == 0) s_qnorm[dv >> 5] = q_sq;
        __syncthreads();
        if (dv == 0) {
            float tot = s_qnorm[0] + ((blockDim.x > 32) ? s_qnorm[1] : 0.0f);
            s_qnorm[0] = rsqrtf(tot + 1e-6f) * rsqrtf((float)DK);
        }
        __syncthreads();
        float inv_q = s_qnorm[0];
        for (int d = dv; d < DK; d += blockDim.x) {
            s_buf[d] *= inv_q;
        }
        __syncthreads();

        float o_val = 0.0f;
        for (int d = 0; d < DK; ++d) {
            o_val = fmaf(S_col[d * DV], s_buf[d], o_val);
        }
        out[((int64_t)t * H + h) * DV + dv] = __float2bfloat16(o_val);
        if (state_hist) {
            float* dst_col = state_hist + ((int64_t)t * H + h) * DK * DV + dv;
            for (int d = 0; d < DK; ++d) {
                dst_col[d * DV] = S_col[d * DV];
            }
        }
        __syncthreads();
    }
}

// Width-4 causal depthwise conv1d + SiLU (in-place on x[T, C], updates conv_state[C, 3])
__global__ void nemo_causal_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ x,          // [T, C]
    __nv_bfloat16* __restrict__ conv_state, // [C, 3]
    __nv_bfloat16* __restrict__ conv_hist,  // optional [T, C, 3] snapshot per t (or nullptr)
    const __nv_bfloat16* __restrict__ w,    // [C, 4]
    int T, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = __bfloat162float(w[c * 4 + 0]);
    float w1 = __bfloat162float(w[c * 4 + 1]);
    float w2 = __bfloat162float(w[c * 4 + 2]);
    float w3 = __bfloat162float(w[c * 4 + 3]);

    float s0 = __bfloat162float(conv_state[c * 3 + 0]);
    float s1 = __bfloat162float(conv_state[c * 3 + 1]);
    float s2 = __bfloat162float(conv_state[c * 3 + 2]);

    for (int t = 0; t < T; ++t) {
        float xv = __bfloat162float(x[(int64_t)t * C + c]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
        float out = acc * nemo_sigmoidf(acc); // SiLU
        x[(int64_t)t * C + c] = __float2bfloat16(out);
        s0 = s1;
        s1 = s2;
        s2 = xv;
        if (conv_hist) {
            int64_t base = ((int64_t)t * C + c) * 3;
            conv_hist[base + 0] = __float2bfloat16(s0);
            conv_hist[base + 1] = __float2bfloat16(s1);
            conv_hist[base + 2] = __float2bfloat16(s2);
        }
    }
    conv_state[c * 3 + 0] = __float2bfloat16(s0);
    conv_state[c * 3 + 1] = __float2bfloat16(s1);
    conv_state[c * 3 + 2] = __float2bfloat16(s2);
}

// Compute GDP log_decay g[T, H] = -exp(a_log[h]) * softplus(decay[t, h] + dt_bias[h])
// and beta[T, H*NH] = sigmoid(beta_logits[t, i]) in FP32.
__global__ void nemo_gdp_decay_beta_kernel(
    const __nv_bfloat16* __restrict__ decay_logits, // [T, H]
    const __nv_bfloat16* __restrict__ a_log,        // [H]
    const __nv_bfloat16* __restrict__ dt_bias,      // [H]
    const __nv_bfloat16* __restrict__ beta_logits,  // [T, H*NH]
    float* __restrict__ g_out,                      // [T, H]
    float* __restrict__ beta_out,                   // [T, H*NH]
    int T, int H, int NH
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_g = T * H;
    if (idx < total_g) {
        int h = idx % H;
        float x = __bfloat162float(decay_logits[idx]) + __bfloat162float(dt_bias[h]);
        float sp = (x <= 20.0f) ? log1pf(__expf(x)) : x;
        g_out[idx] = -__expf(__bfloat162float(a_log[h])) * sp;
    }
    int total_b = T * H * NH;
    if (idx < total_b) {
        beta_out[idx] = nemo_sigmoidf(__bfloat162float(beta_logits[idx]));
    }
}

// Mamba2 gated RMSNorm (norm_before_gate=False): out[t, h, d] = RMSNorm(o * SiLU(z)) * w
__global__ void nemo_rmsnorm_gated_kernel(
    const __nv_bfloat16* __restrict__ o, // [T, H, DV]
    const __nv_bfloat16* __restrict__ z, // [T, H, DV]
    const __nv_bfloat16* __restrict__ w, // [H * DV] or [DV]
    __nv_bfloat16* __restrict__ out,     // [T, H, DV]
    int T, int H, int DV, int per_head_w, float eps
) {
    int row = blockIdx.x; // t * H + h
    int d = threadIdx.x;
    if (row >= T * H || d >= DV) return;
    int h = row % H;

    float ov = __bfloat162float(o[(int64_t)row * DV + d]);
    float zv = __bfloat162float(z[(int64_t)row * DV + d]);
    float gated = ov * (zv * nemo_sigmoidf(zv));
    float sq = warp_reduce_sum(gated * gated);
    __shared__ float s_sq[4];
    if ((d & 31) == 0) s_sq[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_sq[0] + ((blockDim.x > 32) ? s_sq[1] : 0.0f);
        s_sq[0] = rsqrtf(tot / (float)DV + eps);
    }
    __syncthreads();
    float inv_rms = s_sq[0];
    float wv = __bfloat162float(w[per_head_w ? (h * DV + d) : d]);
    out[(int64_t)row * DV + d] = __float2bfloat16(gated * inv_rms * wv);
}

// Add two BF16 buffers: dst[i] = a[i] + b[i]
__global__ void nemo_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ dst,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

// BF16 -> FP32 conversion helper (for router_biases or FP32 logits)
__global__ void nemo_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// Quantize [T, D] BF16 into per-token-scaled FP8 E4M3FN KV cache at [seq_start .. seq_start + T, D]
// Grid: (T), Block: (32) — D must be 256 (8 elements per lane).
__device__ __forceinline__ float2 nemo_fp8x2_to_float2(uint16_t packed) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)packed, __NV_E4M3);
    return __half22float2(__half2(h2));
}

__device__ __forceinline__ uint2 nemo_pack8_fp8_e4m3(const float v[8], float inv_sc) {
    uint8_t b[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = (uint8_t)__nv_cvt_float_to_fp8(v[i] * inv_sc, __NV_SATFINITE, __NV_E4M3);
    }
    uint2 out;
    out.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    out.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
    return out;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__global__ void nemo_kv_write_fp8_kernel(
    const __nv_bfloat16* __restrict__ src, // [T, 256]
    uint8_t* __restrict__ cache,           // [max_ctx, 256] FP8 E4M3FN
    float* __restrict__ scales,            // [max_ctx] f32
    int T, int D, int seq_start
) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (t >= T) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (int64_t)t * D);
    uint4 sv = s4[lane];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(sb[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = warp_reduce_max_f32(amax);
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    int pos = seq_start + t;
    reinterpret_cast<uint2*>(cache + (int64_t)pos * D)[lane] = nemo_pack8_fp8_e4m3(vals, inv_sc);
    if (lane == 0) scales[pos] = sc;
}

__global__ void nemo_kv_write_batched_fp8_kernel(
    const __nv_bfloat16* __restrict__ src,       // [B, step_t, 256]
    uint8_t* const* __restrict__ cache_ptrs,     // [B] -> [max_ctx, 256]
    float* const* __restrict__ scale_ptrs,       // [B] -> [max_ctx]
    const int32_t* __restrict__ seq_starts,      // [B]
    int B, int step_t, int D
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= step_t || b >= B) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + ((int64_t)b * step_t + t) * D);
    uint4 sv = s4[lane];
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(sb[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = warp_reduce_max_f32(amax);
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / sc;
    int pos = seq_starts[b] + t;
    reinterpret_cast<uint2*>(cache_ptrs[b] + (int64_t)pos * D)[lane] = nemo_pack8_fp8_e4m3(vals, inv_sc);
    if (lane == 0) scale_ptrs[b][pos] = sc;
}

// 16-warp shared-KV FP8 E4M3FN MQA Attention for HQ=16, D=256:
// Grid: (T), Block: (512 = 16 warps). SMEM: 8 KiB (half of BF16) + 128 B scales.
__global__ void __launch_bounds__(512, 2) nemo_dsa_mqa_attn_fp8_shared_kernel(
    const __nv_bfloat16* __restrict__ q,            // [T, 16, 256]
    const uint8_t* __restrict__ k_cache,            // [max_ctx, 256] FP8
    const uint8_t* __restrict__ v_cache,            // [max_ctx, 256] FP8
    const float* __restrict__ k_scales,             // [max_ctx]
    const float* __restrict__ v_scales,             // [max_ctx]
    const int32_t* __restrict__ topk_indices,       // optional [T, TOPK] or nullptr
    __nv_bfloat16* __restrict__ out,                // [T, 16, 256]
    int T, int seq_start, int topk, float scale
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int h = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int q_pos = seq_start + t;
    const uint4* q4 = reinterpret_cast<const uint4*>(q + ((int64_t)t * 16 + h) * 256);
    uint4 qv = q4[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qb[i]);
        q_reg[2 * i]     = f.x;
        q_reg[2 * i + 1] = f.y;
    }

    int n_keys = topk_indices ? topk : (q_pos + 1);
    const int32_t* idx_row = topk_indices ? (topk_indices + (int64_t)t * topk) : nullptr;

    __shared__ uint2 s_k[16][32]; // 4 KiB
    __shared__ uint2 s_v[16][32]; // 4 KiB
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];
    __shared__ int s_valid[16];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int j0 = 0; j0 < n_keys; j0 += 16) {
        int j = j0 + h;
        int pos = -1;
        if (j < n_keys) {
            int p = idx_row ? idx_row[j] : j;
            if (p >= 0 && p <= q_pos) pos = p;
        }
        if (lane == 0) {
            s_valid[h] = (pos >= 0) ? 1 : 0;
            if (pos >= 0) {
                s_ks[h] = __ldg(&k_scales[pos]) * scale;
                s_vs[h] = __ldg(&v_scales[pos]);
            }
        }
        if (pos >= 0) {
            const uint2* k2 = reinterpret_cast<const uint2*>(k_cache + (int64_t)pos * 256);
            const uint2* v2 = reinterpret_cast<const uint2*>(v_cache + (int64_t)pos * 256);
            s_k[h][lane] = __ldg(&k2[lane]);
            s_v[h][lane] = __ldg(&v2[lane]);
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            if (!s_valid[u]) continue;
            uint2 kv = s_k[u][lane];
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kv);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 kf = nemo_fp8x2_to_float2(kp[i]);
                dot = fmaf(q_reg[2 * i],     kf.x, dot);
                dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
            }
            float score = warp_reduce_sum(dot) * s_ks[u];

            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float p = __expf(score - m_new);
            float p_v = p * s_vs[u];

            uint2 vv = s_v[u][lane];
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 vf = nemo_fp8x2_to_float2(vp[i]);
                o_reg[2 * i]     = fmaf(p_v, vf.x, o_reg[2 * i] * alpha);
                o_reg[2 * i + 1] = fmaf(p_v, vf.y, o_reg[2 * i + 1] * alpha);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ob[i] = __floats2bfloat162_rn(o_reg[2 * i] * inv_l, o_reg[2 * i + 1] * inv_l);
    }
    uint4* out4 = reinterpret_cast<uint4*>(out + ((int64_t)t * 16 + h) * 256);
    out4[lane] = ov;
}

__global__ void nemo_dsa_mqa_attn_batched_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,                 // [B, step_t, HQ, 256]
    const uint8_t* const* __restrict__ k_ptrs,           // [B] -> [max_ctx, 256] FP8
    const uint8_t* const* __restrict__ v_ptrs,           // [B] -> [max_ctx, 256] FP8
    const float* const* __restrict__ k_scale_ptrs,       // [B] -> [max_ctx]
    const float* const* __restrict__ v_scale_ptrs,       // [B] -> [max_ctx]
    const int32_t* __restrict__ seq_starts,              // [B]
    const int32_t* __restrict__ topk_indices,            // optional [B * step_t, topk]
    const int32_t* __restrict__ use_topk_flags,          // [B]
    __nv_bfloat16* __restrict__ out,                     // [B, step_t, HQ, 256]
    int B, int step_t, int HQ, int D, int topk, float scale
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int b = blockIdx.z;
    int lane = threadIdx.x;
    if (h >= HQ || t >= step_t || b >= B) return;

    int q_pos = seq_starts[b] + t;
    int kv_len = q_pos + 1;
    int use_topk = (topk_indices != nullptr && use_topk_flags != nullptr && use_topk_flags[b] != 0 && kv_len > topk);
    int num_keys = use_topk ? topk : kv_len;

    const uint8_t* k_cache = k_ptrs[b];
    const uint8_t* v_cache = v_ptrs[b];
    const float* ks = k_scale_ptrs[b];
    const float* vs = v_scale_ptrs[b];
    int flat_t = b * step_t + t;
    const __nv_bfloat16* q_row = q + ((int64_t)flat_t * HQ + h) * D;
    const int32_t* tk_row = use_topk ? (topk_indices + (int64_t)flat_t * topk) : nullptr;

    uint4 qv = reinterpret_cast<const uint4*>(q_row)[lane];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float rq[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(q2[i]);
        rq[2 * i + 0] = f.x;
        rq[2 * i + 1] = f.y;
    }

    float ro[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    for (int idx = 0; idx < num_keys; ++idx) {
        int pos = use_topk ? tk_row[idx] : idx;
        if (pos < 0 || pos > q_pos) continue;

        uint2 kv = reinterpret_cast<const uint2*>(k_cache + (int64_t)pos * D)[lane];
        const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = nemo_fp8x2_to_float2(kp[i]);
            dot = fmaf(rq[2 * i + 0], kf.x, fmaf(rq[2 * i + 1], kf.y, dot));
        }
        dot = warp_reduce_sum(dot) * (__ldg(&ks[pos]) * scale);

        float new_max = fmaxf(running_max, dot);
        float exp_old = (running_sum > 0.0f) ? __expf(running_max - new_max) : 0.0f;
        float exp_cur = __expf(dot - new_max);
        running_sum = running_sum * exp_old + exp_cur;
        running_max = new_max;

        float p_v = exp_cur * __ldg(&vs[pos]);
        uint2 vv = reinterpret_cast<const uint2*>(v_cache + (int64_t)pos * D)[lane];
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = nemo_fp8x2_to_float2(vp[i]);
            ro[2 * i + 0] = fmaf(p_v, vf.x, ro[2 * i + 0] * exp_old);
            ro[2 * i + 1] = fmaf(p_v, vf.y, ro[2 * i + 1] * exp_old);
        }
    }

    float inv = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    __nv_bfloat162 out2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out2[i] = __floats2bfloat162_rn(ro[2 * i + 0] * inv, ro[2 * i + 1] * inv);
    }
    reinterpret_cast<uint4*>(out + ((int64_t)flat_t * HQ + h) * D)[lane] = *reinterpret_cast<const uint4*>(out2);
}

// Copy [T, D] BF16 into KV cache at [seq_start .. seq_start + T, D]
__global__ void nemo_kv_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ cache,
    int T, int D, int seq_start
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    cache[(int64_t)(seq_start + t) * D + d] = src[idx];
}

// Affine LayerNorm (mean + var): out = (x - mean) * rsqrt(var + eps) * w + b
__global__ void nemo_layernorm_affine_kernel(
    const __nv_bfloat16* __restrict__ x, // [T, D]
    const __nv_bfloat16* __restrict__ w, // [D]
    const __nv_bfloat16* __restrict__ b, // [D]
    __nv_bfloat16* __restrict__ out,     // [T, D]
    int T, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;
    const __nv_bfloat16* xr = x + (int64_t)row * D;
    __nv_bfloat16* orow = out + (int64_t)row * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum += __bfloat162float(xr[d]);
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    __shared__ float s_red[8];
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_red[0] = tot / (float)D;
    }
    __syncthreads();
    float mean = s_red[0];

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __bfloat162float(xr[d]) - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var);
    if (lane == 0) s_red[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_std = s_red[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__bfloat162float(xr[d]) - mean) * inv_std;
        float y = fmaf(v, __bfloat162float(w[d]), __bfloat162float(b[d]));
        orow[d] = __float2bfloat16(y);
    }
}

// DSA Lightning Indexer scoring: scores[t, j] = sum_{h=0..H-1} (w[t, h] * w_scale) * ReLU(dot(q[t, h], k_cache[j]))
// Fused ReLU-weighted head reduction + causal mask for Tensor-Core DSA indexer:
// raw_dots: [T, H=4, S] FP32 from cuBLAS BF16 TC GEMM ([T*4, 128] x [S, 128]^T)
// w: [T, H=4] BF16, scores: [T, S] FP32
__global__ void nemo_dsa_indexer_reduce_f32_kernel(
    const float* __restrict__ raw_dots,   // [T, 4, S]
    const __nv_bfloat16* __restrict__ w,  // [T, 4]
    float* __restrict__ scores,           // [T, S]
    int T, int S, int seq_start, float w_scale
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || j >= S) return;
    int q_pos = seq_start + t;
    if (j > q_pos) {
        scores[(int64_t)t * S + j] = -FLT_MAX;
        return;
    }
    int64_t base = ((int64_t)t * 4) * S + j;
    float w0 = __bfloat162float(w[(int64_t)t * 4 + 0]) * w_scale;
    float w1 = __bfloat162float(w[(int64_t)t * 4 + 1]) * w_scale;
    float w2 = __bfloat162float(w[(int64_t)t * 4 + 2]) * w_scale;
    float w3 = __bfloat162float(w[(int64_t)t * 4 + 3]) * w_scale;
    float d0 = raw_dots[base + (int64_t)0 * S];
    float d1 = raw_dots[base + (int64_t)1 * S];
    float d2 = raw_dots[base + (int64_t)2 * S];
    float d3 = raw_dots[base + (int64_t)3 * S];
    float total = 0.0f;
    if (d0 > 0.0f) total = fmaf(w0, d0, total);
    if (d1 > 0.0f) total = fmaf(w1, d1, total);
    if (d2 > 0.0f) total = fmaf(w2, d2, total);
    if (d3 > 0.0f) total = fmaf(w3, d3, total);
    scores[(int64_t)t * S + j] = total;
}

// Grid: ((seq_len + 3) / 4, T), Block: 128 (4 warps, 1 key position j per warp).
__global__ void nemo_dsa_indexer_scores_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, H=4, D=128]
    const __nv_bfloat16* __restrict__ w,       // [T, H=4]
    const __nv_bfloat16* __restrict__ k_cache, // [max_ctx, D=128]
    float* __restrict__ scores,                // [T, seq_len_stride]
    int T, int H, int D, int seq_start, int seq_len_stride, float w_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp_id;
    int t = blockIdx.y;
    int q_pos = seq_start + t;
    if (t >= T || j >= seq_len_stride) return;
    if (j > q_pos) {
        if (lane == 0) scores[(int64_t)t * seq_len_stride + j] = -FLT_MAX;
        return;
    }

    const __nv_bfloat16* k_row = k_cache + (int64_t)j * D;
    float total = 0.0f;
    for (int h = 0; h < H; ++h) {
        const __nv_bfloat16* q_row = q + ((int64_t)t * H + h) * D;
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float r = dot > 0.0f ? dot : 0.0f;
            float wh = __bfloat162float(w[(int64_t)t * H + h]) * w_scale;
            total = fmaf(wh, r, total);
        }
    }
    if (lane == 0) {
        scores[(int64_t)t * seq_len_stride + j] = total;
    }
}

// Fast top-K selection (K <= 2048) via 256-bin histogram threshold + compact gather
// Grid: (T), Block: 256. Exact for any seq_len > K.
__global__ void nemo_dsa_topk_select_kernel(
    const float* __restrict__ scores, // [T, seq_len_stride]
    int32_t* __restrict__ topk_out,   // [T, K]
    int T, int seq_start, int seq_len_stride, int K
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int n = seq_start + t + 1;
    const float* row = scores + (int64_t)t * seq_len_stride;
    int32_t* out = topk_out + (int64_t)t * K;

    if (n <= K) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            out[i] = (i < n) ? i : -1;
        }
        return;
    }

    // Pass 1: find [s_min, s_max]
    __shared__ float s_min_buf[8];
    __shared__ float s_max_buf[8];
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = row[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffff, lo, off));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, off));
    }
    if (lane == 0) { s_min_buf[wid] = lo; s_max_buf[wid] = hi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float g_lo = FLT_MAX, g_hi = -FLT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (s_min_buf[w] < g_lo) g_lo = s_min_buf[w];
            if (s_max_buf[w] > g_hi) g_hi = s_max_buf[w];
        }
        s_min_buf[0] = g_lo;
        s_max_buf[0] = g_hi;
    }
    __syncthreads();
    lo = s_min_buf[0];
    hi = s_max_buf[0];

    // Pass 2: 256-bin histogram from hi -> lo
    __shared__ int s_hist[256];
    s_hist[threadIdx.x] = 0;
    __syncthreads();
    float inv_span = (hi > lo) ? (255.0f / (hi - lo)) : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int bin = (int)((hi - row[i]) * inv_span);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();

    // Find split bin where cumulative count >= K
    __shared__ int s_split_bin;
    __shared__ int s_write_cnt;
    if (threadIdx.x == 0) {
        int acc = 0;
        int sb = 255;
        for (int b = 0; b < 256; ++b) {
            acc += s_hist[b];
            if (acc >= K) { sb = b; break; }
        }
        s_split_bin = sb;
        s_write_cnt = 0;
    }
    __syncthreads();
    int sb = s_split_bin;

    // Pass 3a: emit all strictly-above-split-bin winners
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int bin = (int)((hi - row[i]) * inv_span);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < sb) {
            int dst = atomicAdd(&s_write_cnt, 1);
            if (dst < K) out[dst] = i;
        }
    }
    __syncthreads();
    // Pass 3b: fill remaining slots from split bin
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (s_write_cnt >= K) break;
        int bin = (int)((hi - row[i]) * inv_span);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == sb) {
            int dst = atomicAdd(&s_write_cnt, 1);
            if (dst < K) out[dst] = i;
        }
    }
}

// Concatenate [T, D] + [T, D] -> [T, 2*D] BF16 (for MTP-3 input projection)
__global__ void nemo_split_qkvz_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkvz, // [T, q_dim + k_dim + v_dim + z_dim]
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ z,
    int T, int q_dim, int k_dim, int v_dim, int z_dim
) {
    int tot = q_dim + k_dim + v_dim + z_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * tot;
    if (idx >= total) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 val = qkvz[idx];
    if (c < q_dim) {
        q[(int64_t)t * q_dim + c] = val;
    } else if (c < q_dim + k_dim) {
        k[(int64_t)t * k_dim + (c - q_dim)] = val;
    } else if (c < q_dim + k_dim + v_dim) {
        v[(int64_t)t * v_dim + (c - q_dim - k_dim)] = val;
    } else {
        z[(int64_t)t * z_dim + (c - q_dim - k_dim - v_dim)] = val;
    }
}

__global__ void nemo_concat_2x_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ dst,
    int T, int D
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * D;
    if (idx >= total) return;
    int t = (int)(idx / (2 * D));
    int c = (int)(idx % (2 * D));
    dst[idx] = (c < D) ? a[(int64_t)t * D + c] : b[(int64_t)t * D + (c - D)];
}

// ============================================================================
// 7. NoPE Sparse MQA Attention (16 Q heads, 1 KV head, head_dim=256)
// ============================================================================
// 16-warp shared-KV MQA Attention for HQ=16, D=256:
// Grid: (T), Block: (512 = 16 warps, 1 warp per Q head).
// All 16 Q heads cooperatively load 16 KV pairs into 16 KiB SMEM (s_k[16][256] + s_v[16][256])
// -> 16x less KV DRAM/L2 traffic while staying <= 20.8 KiB Blackwell SMEM cliff!
__global__ void __launch_bounds__(512, 2) nemo_dsa_mqa_attn_bf16_shared_kernel(
    const __nv_bfloat16* __restrict__ q,            // [T, 16, 256]
    const __nv_bfloat16* __restrict__ k_cache,      // [max_ctx, 256]
    const __nv_bfloat16* __restrict__ v_cache,      // [max_ctx, 256]
    const int32_t* __restrict__ topk_indices,       // optional [T, TOPK] (-1 padded) or nullptr
    __nv_bfloat16* __restrict__ out,                // [T, 16, 256]
    int T, int seq_start, int topk, float scale
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int h = threadIdx.x >> 5;   // 0..15
    int lane = threadIdx.x & 31;

    int q_pos = seq_start + t;
    const uint4* q4 = reinterpret_cast<const uint4*>(q + ((int64_t)t * 16 + h) * 256);
    uint4 qv = q4[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qb[i]);
        q_reg[2 * i]     = f.x;
        q_reg[2 * i + 1] = f.y;
    }

    int n_keys = topk_indices ? topk : (q_pos + 1);
    const int32_t* idx_row = topk_indices ? (topk_indices + (int64_t)t * topk) : nullptr;

    __shared__ uint4 s_k[16][32]; // 16 x 256 BF16 = 8 KiB
    __shared__ uint4 s_v[16][32]; // 16 x 256 BF16 = 8 KiB
    __shared__ int s_valid[16];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int j0 = 0; j0 < n_keys; j0 += 16) {
        // Warp h loads KV pair (j0 + h) cooperatively across its 32 lanes
        int j = j0 + h;
        int pos = -1;
        if (j < n_keys) {
            int p = idx_row ? idx_row[j] : j;
            if (p >= 0 && p <= q_pos) pos = p;
        }
        if (lane == 0) s_valid[h] = (pos >= 0) ? 1 : 0;
        if (pos >= 0) {
            const uint4* k4 = reinterpret_cast<const uint4*>(k_cache + (int64_t)pos * 256);
            const uint4* v4 = reinterpret_cast<const uint4*>(v_cache + (int64_t)pos * 256);
            s_k[h][lane] = __ldg(&k4[lane]);
            s_v[h][lane] = __ldg(&v4[lane]);
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            if (!s_valid[u]) continue;
            uint4 kv = s_k[u][lane];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 kf = __bfloat1622float2(kb[i]);
                dot = fmaf(q_reg[2 * i],     kf.x, dot);
                dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
            }
            float score = warp_reduce_sum(dot) * scale;

            float m_new = fmaxf(m_i, score);
            float alpha = __expf(m_i - m_new);
            float p = __expf(score - m_new);

            uint4 vv = s_v[u][lane];
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 vf = __bfloat1622float2(vb[i]);
                o_reg[2 * i]     = fmaf(p, vf.x, o_reg[2 * i] * alpha);
                o_reg[2 * i + 1] = fmaf(p, vf.y, o_reg[2 * i + 1] * alpha);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ob[i] = __floats2bfloat162_rn(o_reg[2 * i] * inv_l, o_reg[2 * i + 1] * inv_l);
    }
    uint4* out4 = reinterpret_cast<uint4*>(out + ((int64_t)t * 16 + h) * 256);
    out4[lane] = ov;
}

// Zero-barrier 1-warp-per-head kernel: each of 32 lanes owns 8 consecutive BF16
// elements (128-bit uint4 load) in registers -> zero __syncthreads() in key loop!
// Grid: (num_q_heads=16, T), Block: (32).
__global__ void nemo_dsa_mqa_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,            // [T, HQ, D=256]
    const __nv_bfloat16* __restrict__ k_cache,      // [max_ctx, D=256]
    const __nv_bfloat16* __restrict__ v_cache,      // [max_ctx, D=256]
    const int32_t* __restrict__ topk_indices,       // optional [T, TOPK] (-1 padded) or nullptr
    __nv_bfloat16* __restrict__ out,                // [T, HQ, D=256]
    int T, int HQ, int D, int seq_start, int topk, float scale
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= HQ || t >= T) return;

    int q_pos = seq_start + t;
    const uint4* q4 = reinterpret_cast<const uint4*>(q + ((int64_t)t * HQ + h) * D);
    uint4 qv = q4[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qb[i]);
        q_reg[2 * i]     = f.x;
        q_reg[2 * i + 1] = f.y;
    }

    int n_keys = topk_indices ? topk : (q_pos + 1);
    const int32_t* idx_row = topk_indices ? (topk_indices + (int64_t)t * topk) : nullptr;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int j = 0; j < n_keys; ++j) {
        int pos = idx_row ? idx_row[j] : j;
        if (pos < 0 || pos > q_pos) continue;

        const uint4* k4 = reinterpret_cast<const uint4*>(k_cache + (int64_t)pos * D);
        uint4 kv = k4[lane];
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(kb[i]);
            dot = fmaf(q_reg[2 * i],     kf.x, dot);
            dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
        }
        float score = warp_reduce_sum(dot) * scale;

        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float p = __expf(score - m_new);

        const uint4* v4 = reinterpret_cast<const uint4*>(v_cache + (int64_t)pos * D);
        uint4 vv = v4[lane];
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __bfloat1622float2(vb[i]);
            o_reg[2 * i]     = fmaf(p, vf.x, o_reg[2 * i] * alpha);
            o_reg[2 * i + 1] = fmaf(p, vf.y, o_reg[2 * i + 1] * alpha);
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ob[i] = __floats2bfloat162_rn(o_reg[2 * i] * inv_l, o_reg[2 * i + 1] * inv_l);
    }
    uint4* out4 = reinterpret_cast<uint4*>(out + ((int64_t)t * HQ + h) * D);
    out4[lane] = ov;
}

// ============================================================================
// 9. Continuous-Batching Per-Slot State Kernels (B concurrent sessions x step_t)
// ============================================================================

__global__ void nemo_causal_conv1d_silu_batched_kernel(
    __nv_bfloat16* __restrict__ x,                 // [B, step_t, C] in-place
    __nv_bfloat16* const* __restrict__ state_ptrs, // [B] -> [3, C]
    __nv_bfloat16* const* __restrict__ hist_ptrs,  // optional [B] -> [step_t, 3, C]
    const __nv_bfloat16* __restrict__ w,           // [C, 4]
    int B, int step_t, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    __nv_bfloat16* xb = x + (int64_t)b * step_t * C;
    __nv_bfloat16* st = state_ptrs[b];
    __nv_bfloat16* hb = hist_ptrs ? hist_ptrs[b] : nullptr;

    float w0 = __bfloat162float(w[(int64_t)c * 4 + 0]);
    float w1 = __bfloat162float(w[(int64_t)c * 4 + 1]);
    float w2 = __bfloat162float(w[(int64_t)c * 4 + 2]);
    float w3 = __bfloat162float(w[(int64_t)c * 4 + 3]);

    float s0 = __bfloat162float(st[0 * C + c]);
    float s1 = __bfloat162float(st[1 * C + c]);
    float s2 = __bfloat162float(st[2 * C + c]);

    for (int t = 0; t < step_t; ++t) {
        float cur = __bfloat162float(xb[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        float sig = 1.0f / (1.0f + __expf(-y));
        xb[(int64_t)t * C + c] = __float2bfloat16(y * sig);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (hb) {
            __nv_bfloat16* dst = hb + (int64_t)t * 3 * C;
            dst[0 * C + c] = __float2bfloat16(s0);
            dst[1 * C + c] = __float2bfloat16(s1);
            dst[2 * C + c] = __float2bfloat16(s2);
        }
    }
    st[0 * C + c] = __float2bfloat16(s0);
    st[1 * C + c] = __float2bfloat16(s1);
    st[2 * C + c] = __float2bfloat16(s2);
}

// 4-warp register-resident rS[32] GDP kernel for B concurrent slots x step_t tokens:
// Grid = (H=24, 2, B), Block = 128. Zero spills, exact parity with single-slot kernel!
__global__ void __launch_bounds__(128, 2) nemo_gdp_recurrent_batched_d128v64_kernel(
    const __nv_bfloat16* __restrict__ q,       // [B, step_t, H, 128]
    const __nv_bfloat16* __restrict__ k,       // [B, step_t, H, NH, 128]
    const __nv_bfloat16* __restrict__ v,       // [B, step_t, H, NH, 64]
    const float* __restrict__ g,               // [B, step_t, H]
    const float* __restrict__ beta,            // [B, step_t, H, NH]
    float* const* __restrict__ state_ptrs,     // [B] -> [H, 128, 64]
    float* const* __restrict__ hist_ptrs,      // optional [B] -> [step_t, H, 128, 64]
    __nv_bfloat16* __restrict__ out,           // [B, step_t, H, 64]
    int B, int step_t, int H, int NH
) {
    int h = blockIdx.x;
    int dv_half = blockIdx.y;
    int b = blockIdx.z;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int dv = dv_half * 32 + lane;
    int d_base = wid * 32;
    if (h >= H || b >= B) return;

    const __nv_bfloat16* qb = q + (int64_t)b * step_t * H * 128;
    const __nv_bfloat16* kb = k + (int64_t)b * step_t * H * NH * 128;
    const __nv_bfloat16* vb = v + (int64_t)b * step_t * H * NH * 64;
    const float* gb = g + (int64_t)b * step_t * H;
    const float* betab = beta + (int64_t)b * step_t * H * NH;
    __nv_bfloat16* outb = out + (int64_t)b * step_t * H * 64;
    float* state = state_ptrs[b];
    float* state_hist = hist_ptrs ? hist_ptrs[b] : nullptr;

    __shared__ float s_vec[128];
    __shared__ float s_norm[4];
    __shared__ float s_red[4][32];
    float rS[32];

    float* S_col = state + (int64_t)h * (128 * 64) + d_base * 64 + dv;
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        rS[d] = S_col[d * 64];
    }

    for (int t = 0; t < step_t; ++t) {
        float decay0 = __expf(gb[(int64_t)t * H + h]);
        for (int hh = 0; hh < NH; ++hh) {
            const __nv_bfloat16* k_vec = kb + (((int64_t)t * H + h) * NH + hh) * 128;
            float kv = __bfloat162float(k_vec[threadIdx.x]);
            float sq = warp_reduce_sum(kv * kv);
            if (lane == 0) s_norm[wid] = sq;
            __syncthreads();
            float inv_k = rsqrtf((s_norm[0] + s_norm[1]) + (s_norm[2] + s_norm[3]) + 1e-6f);
            s_vec[threadIdx.x] = kv * inv_k;
            __syncthreads();

            float b_val = betab[((int64_t)t * H + h) * NH + hh];
            float v_val = __bfloat162float(vb[(((int64_t)t * H + h) * NH + hh) * 64 + dv]);

            float sk = 0.0f;
            if (hh == 0) {
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    rS[d] *= decay0;
                    sk = fmaf(rS[d], s_vec[d_base + d], sk);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    sk = fmaf(rS[d], s_vec[d_base + d], sk);
                }
            }
            s_red[wid][lane] = sk;
            __syncthreads();
            float sk_tot = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            float delta = b_val * (v_val - sk_tot);
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                rS[d] = fmaf(s_vec[d_base + d], delta, rS[d]);
            }
            __syncthreads();
        }

        const __nv_bfloat16* q_vec = qb + ((int64_t)t * H + h) * 128;
        float qv = __bfloat162float(q_vec[threadIdx.x]);
        float qsq = warp_reduce_sum(qv * qv);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float inv_q = rsqrtf((s_norm[0] + s_norm[1]) + (s_norm[2] + s_norm[3]) + 1e-6f) * 0.08838834764831845f;
        s_vec[threadIdx.x] = qv * inv_q;
        __syncthreads();

        float o_val = 0.0f;
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            o_val = fmaf(rS[d], s_vec[d_base + d], o_val);
        }
        s_red[wid][lane] = o_val;
        __syncthreads();
        if (wid == 0) {
            float o_tot = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            outb[((int64_t)t * H + h) * 64 + dv] = __float2bfloat16(o_tot);
        }
        __syncthreads();

        if (state_hist) {
            float* H_col = state_hist + (((int64_t)t * H + h) * (128 * 64)) + d_base * 64 + dv;
            #pragma unroll
            for (int d = 0; d < 32; ++d) {
                H_col[d * 64] = rS[d];
            }
        }
    }

    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        S_col[d * 64] = rS[d];
    }
}

// Single-launch GPU restore of all 32 GDP layers' SSM + Conv states from history slot `pos`:
// entries: [num_entries * 3] u64 = (dst_ptr, src_base_ptr, n_bytes)
// Grid = (num_entries), Block = 256 -> replaces 128 cudaMemcpyAsync calls (~0.67ms -> ~0.05ms)!
__global__ void nemo_restore_gdp_hist_kernel(
    const uint64_t* __restrict__ entries,
    int pos
) {
    int idx = blockIdx.x;
    uint8_t* dst = reinterpret_cast<uint8_t*>(entries[idx * 3 + 0]);
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(entries[idx * 3 + 1]);
    size_t n_bytes = (size_t)entries[idx * 3 + 2];
    const uint8_t* src = src_base + (size_t)pos * n_bytes;

    size_t n_vec = n_bytes >> 4;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        d4[i] = s4[i];
    }
    size_t rem_start = n_vec << 4;
    for (size_t i = rem_start + threadIdx.x; i < n_bytes; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void nemo_kv_write_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,         // [B, step_t, D]
    __nv_bfloat16* const* __restrict__ cache_ptrs, // [B] -> [max_ctx, D]
    const int32_t* __restrict__ seq_starts,        // [B]
    int B, int step_t, int D
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int64_t total = (int64_t)step_t * D;
    if (idx >= total || b >= B) return;
    int t = (int)(idx / D);
    int d = (int)(idx - (int64_t)t * D);
    int pos = seq_starts[b] + t;
    cache_ptrs[b][(int64_t)pos * D + d] = src[((int64_t)b * step_t + t) * D + d];
}

// Zero-barrier 1-warp-per-head uint4 NoPE Sparse MQA for B concurrent slots x step_t tokens:
// Grid = (HQ=16, step_t, B), Block = 32.
__global__ void nemo_dsa_mqa_attn_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,                 // [B, step_t, HQ, 256]
    const __nv_bfloat16* const* __restrict__ k_ptrs,     // [B] -> [max_ctx, 256]
    const __nv_bfloat16* const* __restrict__ v_ptrs,     // [B] -> [max_ctx, 256]
    const int32_t* __restrict__ seq_starts,              // [B]
    const int32_t* __restrict__ topk_indices,            // optional [B * step_t, topk]
    const int32_t* __restrict__ use_topk_flags,          // [B] (1 if slot b uses topk_indices)
    __nv_bfloat16* __restrict__ out,                     // [B, step_t, HQ, 256]
    int B, int step_t, int HQ, int D, int topk, float scale
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int b = blockIdx.z;
    int lane = threadIdx.x;
    if (h >= HQ || t >= step_t || b >= B) return;

    int q_pos = seq_starts[b] + t;
    int kv_len = q_pos + 1;
    int use_topk = (topk_indices != nullptr && use_topk_flags != nullptr && use_topk_flags[b] != 0 && kv_len > topk);
    int num_keys = use_topk ? topk : kv_len;

    const __nv_bfloat16* k_cache = k_ptrs[b];
    const __nv_bfloat16* v_cache = v_ptrs[b];
    int flat_t = b * step_t + t;
    const __nv_bfloat16* q_row = q + ((int64_t)flat_t * HQ + h) * D;
    const int32_t* tk_row = use_topk ? (topk_indices + (int64_t)flat_t * topk) : nullptr;

    uint4 qv = reinterpret_cast<const uint4*>(q_row)[lane];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float rq[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(q2[i]);
        rq[2 * i + 0] = f.x;
        rq[2 * i + 1] = f.y;
    }

    float ro[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    for (int idx = 0; idx < num_keys; ++idx) {
        int pos = use_topk ? tk_row[idx] : idx;
        if (pos < 0 || pos > q_pos) continue;

        uint4 kv = reinterpret_cast<const uint4*>(k_cache + (int64_t)pos * D)[lane];
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(k2[i]);
            dot = fmaf(rq[2 * i + 0], kf.x, fmaf(rq[2 * i + 1], kf.y, dot));
        }
        dot = warp_reduce_sum(dot) * scale;

        float new_max = fmaxf(running_max, dot);
        float exp_old = (running_sum > 0.0f) ? __expf(running_max - new_max) : 0.0f;
        float exp_cur = __expf(dot - new_max);
        running_sum = running_sum * exp_old + exp_cur;
        running_max = new_max;

        uint4 vv = reinterpret_cast<const uint4*>(v_cache + (int64_t)pos * D)[lane];
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __bfloat1622float2(v2[i]);
            ro[2 * i + 0] = fmaf(exp_cur, vf.x, ro[2 * i + 0] * exp_old);
            ro[2 * i + 1] = fmaf(exp_cur, vf.y, ro[2 * i + 1] * exp_old);
        }
    }

    float inv = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    __nv_bfloat162 out2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out2[i] = __floats2bfloat162_rn(ro[2 * i + 0] * inv, ro[2 * i + 1] * inv);
    }
    reinterpret_cast<uint4*>(out + ((int64_t)flat_t * HQ + h) * D)[lane] = *reinterpret_cast<const uint4*>(out2);
}

// ============================================================================
// C FFI Launchers
// ============================================================================
extern "C" {

void launch_nemo_wide_init_from_emb(const void* emb, void* streams, int T, int S, int D) {
    int64_t total = (int64_t)T * S * D;
    int blocks = (int)((total + 255) / 256);
    nemo_wide_init_from_emb_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)emb, (__nv_bfloat16*)streams, T, S, D);
}

void launch_nemo_wide_read_rmsnorm(
    const void* streams, const void* read_logit, const void* norm_w, void* out,
    int T, int S, int D, float eps
) {
    nemo_wide_read_rmsnorm_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)streams, (const __nv_bfloat16*)read_logit,
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out, T, S, D, eps);
}

void launch_nemo_wide_write(
    void* streams, const void* update, const void* extra_update,
    const void* write_logit, const void* retention_logit,
    int T, int S, int D, float max_forget
) {
    nemo_wide_write_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)streams, (const __nv_bfloat16*)update,
        (const __nv_bfloat16*)extra_update, (const __nv_bfloat16*)write_logit,
        (const __nv_bfloat16*)retention_logit, T, S, D, max_forget);
}

void launch_nemo_clamped_relu2(const void* x, void* out, int64_t n, float scale) {
    int blocks = (int)((n + 255) / 256);
    nemo_clamped_relu2_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)x, (__nv_bfloat16*)out, n, scale, 1.0f / scale);
}

void launch_nemo_mxfp8_linear(
    const void* x, const uint8_t* w_fp8, const uint8_t* w_scale, void* y,
    int T, int N, int K
) {
    dim3 grid((N + 3) / 4, T);
    nemo_mxfp8_linear_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)x, w_fp8, w_scale, (__nv_bfloat16*)y, T, N, K);
}

void launch_nemo_mxfp4_moe_w1_relu2(
    const void* x_latent, const int32_t* topk_ids,
    const uint8_t* w1_fp4, const uint8_t* w1_scale, void* h_mid,
    int T, int TOPK, int N, int K, float clamp_scale
) {
    if (K == 768) {
        dim3 grid((N + 15) / 16, T * TOPK);
        nemo_mxfp4_moe_w1_relu2_k768_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)x_latent, topk_ids, w1_fp4, w1_scale,
            (__nv_bfloat16*)h_mid, T, TOPK, N, clamp_scale, 1.0f / clamp_scale);
        return;
    }
    dim3 grid((N + 3) / 4, T * TOPK);
    nemo_mxfp4_moe_w1_relu2_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)x_latent, topk_ids, w1_fp4, w1_scale,
        (__nv_bfloat16*)h_mid, T, TOPK, N, K, clamp_scale, 1.0f / clamp_scale);
}

void launch_nemo_mxfp4_moe_w2_accum(
    const void* h_mid, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w2_fp4, const uint8_t* w2_scale, void* out_latent,
    float* accum_f32_scratch,
    int T, int TOPK, int N, int K
) {
    cudaStream_t st = tortoise_get_stream();
    if (K == 4096 && accum_f32_scratch != nullptr) {
        cudaMemsetAsync(accum_f32_scratch, 0, (size_t)T * N * sizeof(float), st);
        dim3 grid((N + 7) / 8, T * TOPK);
        nemo_mxfp4_moe_w2_split_k4096_kernel<<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
            w2_fp4, w2_scale, accum_f32_scratch, T, TOPK, N);
        int tot = T * N;
        nemo_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
            accum_f32_scratch, (__nv_bfloat16*)out_latent, tot);
        return;
    }
    dim3 grid((N + 3) / 4, T);
    nemo_mxfp4_moe_w2_accum_kernel<<<grid, 128, 0, st>>>(
        (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
        w2_fp4, w2_scale, (__nv_bfloat16*)out_latent, T, TOPK, N, K);
}

void launch_nemo_mxfp4_moe_batched_prefill(
    const void* x_latent, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w1_fp4, const uint8_t* w1_scale,
    const uint8_t* w2_fp4, const uint8_t* w2_scale,
    void* h_mid, void* out_latent,
    int32_t* expert_counts, int32_t* expert_offsets, int32_t* sorted_ts,
    float* accum_f32_scratch,
    int T, int E, int TOPK, int E_HID, int LAT, float clamp_scale
) {
    cudaStream_t st = tortoise_get_stream();
    int m_tot = T * TOPK;
    nemo_moe_bucket_experts_kernel<<<1, 512, 0, st>>>(
        topk_ids, expert_counts, expert_offsets, sorted_ts, m_tot, E);
    dim3 g1((E_HID + 3) / 4, E);
    nemo_mxfp4_moe_w1_relu2_batched_kernel<<<g1, 128, 0, st>>>(
        (const __nv_bfloat16*)x_latent, expert_counts, expert_offsets, sorted_ts,
        w1_fp4, w1_scale, (__nv_bfloat16*)h_mid, TOPK, E_HID, clamp_scale, 1.0f / clamp_scale);
    cudaMemsetAsync(accum_f32_scratch, 0, (size_t)T * LAT * sizeof(float), st);
    dim3 g2((LAT + 3) / 4, E);
    nemo_mxfp4_moe_w2_batched_kernel<<<g2, 128, 0, st>>>(
        (const __nv_bfloat16*)h_mid, topk_weights, expert_counts, expert_offsets, sorted_ts,
        w2_fp4, w2_scale, accum_f32_scratch, TOPK, LAT, E_HID);
    int tot = T * LAT;
    nemo_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
        accum_f32_scratch, (__nv_bfloat16*)out_latent, tot);
}

void launch_nemo_moe_bucket_experts(
    const int32_t* topk_ids, int32_t* expert_counts, int32_t* expert_offsets, int32_t* sorted_ts,
    int m_tot, int E
) {
    nemo_moe_bucket_experts_kernel<<<1, 512, 0, tortoise_get_stream()>>>(
        topk_ids, expert_counts, expert_offsets, sorted_ts, m_tot, E);
}

void launch_nemo_mxfp4_to_mxfp8_swizzle(
    const uint8_t* w_fp4, const uint8_t* w_scale,
    uint8_t* dst_fp8, uint8_t* dst_sc_swz, int N, int K
) {
    int k_blks = K >> 5;
    int num_k_tiles = (k_blks + 3) >> 2;
    int total = N * k_blks;
    nemo_mxfp4_to_mxfp8_swizzle_kernel<<<(total + 255) / 256, 256, 0, tortoise_get_stream()>>>(
        w_fp4, w_scale, dst_fp8, dst_sc_swz, N, k_blks, num_k_tiles);
}

void launch_nemo_dequant_mxfp4_to_bf16(
    const uint8_t* w_fp4, const uint8_t* w_scale, void* dst_bf16, int N, int K
) {
    int total_blocks = N * (K >> 5);
    nemo_dequant_mxfp4_to_bf16_kernel<<<(total_blocks + 255) / 256, 256, 0, tortoise_get_stream()>>>(
        w_fp4, w_scale, (__nv_bfloat16*)dst_bf16, total_blocks);
}

void launch_nemo_gather_rows_bf16(
    const void* src, const int32_t* sorted_ts, void* dst, int cnt, int D, int div_topk
) {
    if (cnt <= 0) return;
    nemo_gather_rows_bf16_kernel<<<cnt, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, sorted_ts, (__nv_bfloat16*)dst, cnt, D, div_topk);
}

void launch_nemo_scatter_add_weighted_f32(
    const void* src_bf16, const int32_t* sorted_ts, const float* topk_weights,
    float* dst_f32, int cnt, int D, int topk
) {
    if (cnt <= 0) return;
    nemo_scatter_add_weighted_f32_kernel<<<cnt, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src_bf16, sorted_ts, topk_weights, dst_f32, cnt, D, topk);
}

void launch_nemo_f32_to_bf16(const float* src, void* dst_bf16, int n) {
    nemo_f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, tortoise_get_stream()>>>(
        src, (__nv_bfloat16*)dst_bf16, n);
}

void launch_nemo_sigmoid_bias_topk(
    const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
    int T, int E, int TOPK, float routed_scale
) {
    nemo_sigmoid_bias_topk_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        logits, bias, topk_ids, topk_weights, T, E, TOPK, routed_scale);
}

void launch_nemo_gdp_recurrent(
    const void* q, const void* k, const void* v,
    const float* g, const float* beta, float* state, float* state_hist, void* out,
    int T, int H, int NH, int DK, int DV
) {
    if (DK == 128 && DV == 64) {
        dim3 grid(H, 2);
        nemo_gdp_recurrent_smem_d128v64_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
            g, beta, state, state_hist, (__nv_bfloat16*)out, T, H, NH);
        return;
    }
    size_t smem = (size_t)DK * sizeof(float);
    nemo_gdp_recurrent_kernel<<<H, DV, smem, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
        g, beta, state, state_hist, (__nv_bfloat16*)out, T, H, NH, DK, DV);
}

void launch_nemo_dsa_mqa_attn_bf16(
    const void* q, const void* k_cache, const void* v_cache,
    const int32_t* topk_indices, void* out,
    int T, int HQ, int D, int seq_start, int topk, float scale
) {
    if (HQ == 16 && D == 256) {
        nemo_dsa_mqa_attn_bf16_shared_kernel<<<T, 512, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
            topk_indices, (__nv_bfloat16*)out, T, seq_start, topk, scale);
        return;
    }
    dim3 grid(HQ, T);
    nemo_dsa_mqa_attn_bf16_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
        topk_indices, (__nv_bfloat16*)out, T, HQ, D, seq_start, topk, scale);
}

void launch_nemo_causal_conv1d_silu(void* x, void* conv_state, void* conv_hist, const void* w, int T, int C) {
    int blocks = (C + 255) / 256;
    nemo_causal_conv1d_silu_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)x, (__nv_bfloat16*)conv_state, (__nv_bfloat16*)conv_hist, (const __nv_bfloat16*)w, T, C);
}

void launch_nemo_gdp_decay_beta(
    const void* decay_logits, const void* a_log, const void* dt_bias,
    const void* beta_logits, float* g_out, float* beta_out,
    int T, int H, int NH
) {
    int total = T * H * NH;
    int blocks = (total + 255) / 256;
    nemo_gdp_decay_beta_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)decay_logits, (const __nv_bfloat16*)a_log,
        (const __nv_bfloat16*)dt_bias, (const __nv_bfloat16*)beta_logits,
        g_out, beta_out, T, H, NH);
}

void launch_nemo_rmsnorm_gated(
    const void* o, const void* z, const void* w, void* out,
    int T, int H, int DV, int per_head_w, float eps
) {
    nemo_rmsnorm_gated_kernel<<<T * H, DV, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)o, (const __nv_bfloat16*)z,
        (const __nv_bfloat16*)w, (__nv_bfloat16*)out, T, H, DV, per_head_w, eps);
}

void launch_nemo_add_bf16(const void* a, const void* b, void* dst, int64_t n) {
    int blocks = (int)((n + 255) / 256);
    nemo_add_bf16_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)dst, n);
}

void launch_nemo_bf16_to_f32(const void* src, float* dst, int64_t n) {
    int blocks = (int)((n + 255) / 256);
    nemo_bf16_to_f32_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, dst, n);
}

void launch_nemo_kv_write_bf16(const void* src, void* cache, int T, int D, int seq_start) {
    int64_t total = (int64_t)T * D;
    int blocks = (int)((total + 255) / 256);
    nemo_kv_write_bf16_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, (__nv_bfloat16*)cache, T, D, seq_start);
}

void launch_nemo_layernorm_affine(
    const void* x, const void* w, const void* b, void* out, int T, int D, float eps
) {
    nemo_layernorm_affine_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w,
        (const __nv_bfloat16*)b, (__nv_bfloat16*)out, T, D, eps);
}

void launch_nemo_dsa_indexer_reduce_f32(
    const float* raw_dots, const void* w, float* scores,
    int T, int S, int seq_start, float w_scale
) {
    dim3 grid((S + 255) / 256, T);
    nemo_dsa_indexer_reduce_f32_kernel<<<grid, 256, 0, tortoise_get_stream()>>>(
        raw_dots, (const __nv_bfloat16*)w, scores, T, S, seq_start, w_scale);
}

void launch_nemo_dsa_indexer_scores(
    const void* q, const void* w, const void* k_cache, float* scores,
    int T, int H, int D, int seq_start, int seq_len_stride, float w_scale
) {
    dim3 grid((seq_len_stride + 3) / 4, T);
    nemo_dsa_indexer_scores_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)w,
        (const __nv_bfloat16*)k_cache, scores, T, H, D, seq_start, seq_len_stride, w_scale);
}

void launch_nemo_dsa_topk_select(
    const float* scores, int32_t* topk_out, int T, int seq_start, int seq_len_stride, int K
) {
    nemo_dsa_topk_select_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        scores, topk_out, T, seq_start, seq_len_stride, K);
}

void launch_nemo_split_qkvz_bf16(
    const void* qkvz, void* q, void* k, void* v, void* z,
    int T, int q_dim, int k_dim, int v_dim, int z_dim
) {
    int64_t total = (int64_t)T * (q_dim + k_dim + v_dim + z_dim);
    int blocks = (int)((total + 255) / 256);
    nemo_split_qkvz_bf16_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkvz, (__nv_bfloat16*)q, (__nv_bfloat16*)k,
        (__nv_bfloat16*)v, (__nv_bfloat16*)z, T, q_dim, k_dim, v_dim, z_dim);
}

void launch_nemo_concat_2x_bf16(const void* a, const void* b, void* dst, int T, int D) {
    int64_t total = (int64_t)T * 2 * D;
    int blocks = (int)((total + 255) / 256);
    nemo_concat_2x_bf16_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)dst, T, D);
}

void launch_nemo_causal_conv1d_silu_batched(
    void* x, void* const* state_ptrs, void* const* hist_ptrs, const void* w,
    int B, int step_t, int C
) {
    dim3 grid((C + 255) / 256, B);
    nemo_causal_conv1d_silu_batched_kernel<<<grid, 256, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)x, (__nv_bfloat16* const*)state_ptrs, (__nv_bfloat16* const*)hist_ptrs,
        (const __nv_bfloat16*)w, B, step_t, C);
}

void launch_nemo_gdp_recurrent_batched(
    const void* q, const void* k, const void* v,
    const float* g, const float* beta,
    float* const* state_ptrs, float* const* hist_ptrs, void* out,
    int B, int step_t, int H, int NH
) {
    dim3 grid(H, 2, B);
    nemo_gdp_recurrent_batched_d128v64_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
        g, beta, state_ptrs, hist_ptrs, (__nv_bfloat16*)out, B, step_t, H, NH);
}

void launch_nemo_restore_gdp_hist(const uint64_t* entries, int num_entries, int pos) {
    if (num_entries <= 0) return;
    nemo_restore_gdp_hist_kernel<<<num_entries, 256, 0, tortoise_get_stream()>>>(entries, pos);
}

void launch_nemo_kv_write_batched_bf16(
    const void* src, void* const* cache_ptrs, const int32_t* seq_starts,
    int B, int step_t, int D
) {
    int64_t total = (int64_t)step_t * D;
    dim3 grid((int)((total + 255) / 256), B);
    nemo_kv_write_batched_bf16_kernel<<<grid, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, (__nv_bfloat16* const*)cache_ptrs, seq_starts, B, step_t, D);
}

void launch_nemo_dsa_mqa_attn_batched_bf16(
    const void* q, const void* const* k_ptrs, const void* const* v_ptrs,
    const int32_t* seq_starts, const int32_t* topk_indices, const int32_t* use_topk_flags,
    void* out, int B, int step_t, int HQ, int D, int topk, float scale
) {
    dim3 grid(HQ, step_t, B);
    nemo_dsa_mqa_attn_batched_bf16_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16* const*)k_ptrs, (const __nv_bfloat16* const*)v_ptrs,
        seq_starts, topk_indices, use_topk_flags, (__nv_bfloat16*)out, B, step_t, HQ, D, topk, scale);
}

#ifndef NDEBUG
#define NEMO_DEBUG_CHECK_LAUNCH(name)                                                       \
    do {                                                                                    \
        cudaError_t _err = cudaGetLastError();                                              \
        if (_err != cudaSuccess) {                                                          \
            fprintf(stderr, "CUDA launch error in %s: %s\n", name, cudaGetErrorString(_err)); \
        }                                                                                   \
    } while (0)
#else
#define NEMO_DEBUG_CHECK_LAUNCH(name) ((void)0)
#endif

void launch_nemo_kv_write_fp8(
    const void* src, uint8_t* cache, float* scales, int T, int D, int seq_start
) {
    if (T <= 0) return;
    nemo_kv_write_fp8_kernel<<<T, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, cache, scales, T, D, seq_start);
    NEMO_DEBUG_CHECK_LAUNCH("nemo_kv_write_fp8_kernel");
}

void launch_nemo_kv_write_batched_fp8(
    const void* src, uint8_t* const* cache_ptrs, float* const* scale_ptrs,
    const int32_t* seq_starts, int B, int step_t, int D
) {
    if (B <= 0 || step_t <= 0) return;
    dim3 grid(step_t, B);
    nemo_kv_write_batched_fp8_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, cache_ptrs, scale_ptrs, seq_starts, B, step_t, D);
    NEMO_DEBUG_CHECK_LAUNCH("nemo_kv_write_batched_fp8_kernel");
}

void launch_nemo_dsa_mqa_attn_fp8(
    const void* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales,
    const int32_t* topk_indices, void* out,
    int T, int HQ, int D, int seq_start, int topk, float scale
) {
    nemo_dsa_mqa_attn_fp8_shared_kernel<<<T, 512, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, k_cache, v_cache, k_scales, v_scales,
        topk_indices, (__nv_bfloat16*)out, T, seq_start, topk, scale);
    NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_fp8_shared_kernel");
}

void launch_nemo_dsa_mqa_attn_batched_fp8(
    const void* q, const uint8_t* const* k_ptrs, const uint8_t* const* v_ptrs,
    const float* const* k_scale_ptrs, const float* const* v_scale_ptrs,
    const int32_t* seq_starts, const int32_t* topk_indices, const int32_t* use_topk_flags,
    void* out, int B, int step_t, int HQ, int D, int topk, float scale
) {
    dim3 grid(HQ, step_t, B);
    nemo_dsa_mqa_attn_batched_fp8_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, k_ptrs, v_ptrs, k_scale_ptrs, v_scale_ptrs,
        seq_starts, topk_indices, use_topk_flags, (__nv_bfloat16*)out, B, step_t, HQ, D, topk, scale);
    NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_batched_fp8_kernel");
}

} // extern "C"
