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
    int slot = ts % TOPK;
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
// SMEM-resident 48-CTA Rank-3 Householder GDP recurrent kernel for DK=128, DV=64:
// Grid = (H=24, 2) = 48 blocks (100% GB10 SM utilization), Block = 32 (1 warp = 32 DV cols).
// Loads S[128][32] (16 KB SMEM) ONCE from GMEM, runs all T tokens + 3 Householder steps + Q readout
// with ZERO __syncthreads(), and stores S ONCE back to GMEM (15x less GMEM traffic!).
__global__ void nemo_gdp_recurrent_smem_d128v64_kernel(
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
    int dv_half = blockIdx.y; // 0 or 1
    int lane = threadIdx.x;   // 0..31
    int dv = dv_half * 32 + lane;
    if (h >= H) return;

    __shared__ float s_S[128][32];
    __shared__ float s_vec[128];

    float* S_col = state + (int64_t)h * (128 * 64) + dv;
    #pragma unroll 4
    for (int d = 0; d < 128; ++d) {
        s_S[d][lane] = S_col[d * 64];
    }

    for (int t = 0; t < T; ++t) {
        float decay0 = __expf(g[(int64_t)t * H + h]);
        for (int hh = 0; hh < NH; ++hh) {
            const __nv_bfloat16* k_vec = k + (((int64_t)t * H + h) * NH + hh) * 128;
            float k_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int d = r * 32 + lane;
                float kv = __bfloat162float(k_vec[d]);
                s_vec[d] = kv;
                k_sq = fmaf(kv, kv, k_sq);
            }
            k_sq = warp_reduce_sum(k_sq);
            float inv_k = rsqrtf(k_sq + 1e-6f);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_vec[r * 32 + lane] *= inv_k;
            }
            __syncwarp();

            float b_val = beta[((int64_t)t * H + h) * NH + hh];
            float v_val = __bfloat162float(v[(((int64_t)t * H + h) * NH + hh) * 64 + dv]);
            float dec = (hh == 0) ? decay0 : 1.0f;

            float sk = 0.0f;
            if (hh == 0) {
                #pragma unroll 4
                for (int d = 0; d < 128; ++d) {
                    float sv = s_S[d][lane] * dec;
                    s_S[d][lane] = sv;
                    sk = fmaf(sv, s_vec[d], sk);
                }
            } else {
                #pragma unroll 4
                for (int d = 0; d < 128; ++d) {
                    sk = fmaf(s_S[d][lane], s_vec[d], sk);
                }
            }
            float delta = b_val * (v_val - sk);
            #pragma unroll 4
            for (int d = 0; d < 128; ++d) {
                s_S[d][lane] = fmaf(s_vec[d], delta, s_S[d][lane]);
            }
        }

        // L2-normalized & 1/sqrt(128)-scaled Q readout
        const __nv_bfloat16* q_vec = q + ((int64_t)t * H + h) * 128;
        float q_sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = r * 32 + lane;
            float qv = __bfloat162float(q_vec[d]);
            s_vec[d] = qv;
            q_sq = fmaf(qv, qv, q_sq);
        }
        q_sq = warp_reduce_sum(q_sq);
        float inv_q = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f; // 1 / sqrt(128)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_vec[r * 32 + lane] *= inv_q;
        }
        __syncwarp();

        float o_val = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 128; ++d) {
            o_val = fmaf(s_S[d][lane], s_vec[d], o_val);
        }
        out[((int64_t)t * H + h) * 64 + dv] = __float2bfloat16(o_val);

        if (state_hist) {
            float* H_col = state_hist + (((int64_t)t * H + h) * (128 * 64)) + dv;
            #pragma unroll 4
            for (int d = 0; d < 128; ++d) {
                H_col[d * 64] = s_S[d][lane];
            }
        }
    }

    #pragma unroll 4
    for (int d = 0; d < 128; ++d) {
        S_col[d * 64] = s_S[d][lane];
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
    dim3 grid((N + 3) / 4, T * TOPK);
    nemo_mxfp4_moe_w1_relu2_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)x_latent, topk_ids, w1_fp4, w1_scale,
        (__nv_bfloat16*)h_mid, T, TOPK, N, K, clamp_scale, 1.0f / clamp_scale);
}

void launch_nemo_mxfp4_moe_w2_accum(
    const void* h_mid, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w2_fp4, const uint8_t* w2_scale, void* out_latent,
    float* /*accum_f32_scratch*/,
    int T, int TOPK, int N, int K
) {
    dim3 grid((N + 3) / 4, T);
    nemo_mxfp4_moe_w2_accum_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
        w2_fp4, w2_scale, (__nv_bfloat16*)out_latent, T, TOPK, N, K);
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
        nemo_gdp_recurrent_smem_d128v64_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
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

void launch_nemo_concat_2x_bf16(const void* a, const void* b, void* dst, int T, int D) {
    int64_t total = (int64_t)T * 2 * D;
    int blocks = (int)((total + 255) / 256);
    nemo_concat_2x_bf16_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)dst, T, D);
}

} // extern "C"
