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
#include <mma.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <stdio.h>

extern "C" cudaStream_t tortoise_get_stream();
extern "C" cudaStream_t tortoise_get_moe_stream(int idx);
extern "C" void tortoise_moe_streams_fork();
extern "C" void tortoise_moe_streams_join();
extern "C" int cublaslt_gemm_mxfp8_nt_stream(
    int m, int n, int k,
    const uint8_t* a_fp8, const uint8_t* a_scale_swz,
    const uint8_t* w_fp8, const uint8_t* w_scale_swz,
    void* c_out, int out_f32, int stream_idx
);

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
__device__ __forceinline__ float nemo_dot_mxfp4_block32_swz(
    const uint4 w16, const uint4* __restrict__ block4, int b, uint8_t e8m0
) {
    float sc = decode_ue8m0(e8m0);
    if (sc == 0.0f) return 0.0f;
    const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
    int s = (b >> 1) & 3;
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t ww = wwords[g];
        int sg = (g + s) & 3;
        uint4 xv = block4[sg];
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

__device__ __forceinline__ uint4 nemo_ldcs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float nemo_sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nemo_clamped_relu2(float x, float scale, float inv_scale) {
    if (x <= 0.0f) return 0.0f;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_scale));
    float c = scale * t;
    return c * c;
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

__global__ void __launch_bounds__(256, 4) nemo_wide_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,    // [T, S, D]
    const __nv_bfloat16* __restrict__ read_logit, // [S]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    __nv_bfloat16* __restrict__ out,              // [T, D]
    __nv_bfloat16* __restrict__ streams_copy,     // optional [T, S, D] copy for shortcut MoE
    int T, int S, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;

    __shared__ float s_read[8];
    __shared__ float s_warp_sum[8];
    __shared__ __align__(16) __nv_bfloat16 s_mix[4096];
    const int tid = threadIdx.x;
    if (tid < S) {
        s_read[tid] = nemo_sigmoidf(__bfloat162float(read_logit[tid]));
    }
    __syncthreads();

    const __nv_bfloat16* row_streams = streams + (int64_t)row * S * D;
    __nv_bfloat16* row_copy = streams_copy ? (streams_copy + (int64_t)row * S * D) : nullptr;
    __nv_bfloat16* row_out = out + (int64_t)row * D;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float sum_sq = 0.0f;

    const bool fast = ((D & 7) == 0) && (D <= 4096);
    if (fast) {
        const int nvec = D >> 3;
        for (int c = tid; c < nvec; c += blockDim.x) {
            float m[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < S) {
                    const uint4* src = reinterpret_cast<const uint4*>(row_streams + (int64_t)s * D);
                    uint4 v = __ldg(&src[c]);
                    if (row_copy) reinterpret_cast<uint4*>(row_copy + (int64_t)s * D)[c] = v;
                    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float r = s_read[s];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(b[j]);
                        m[j * 2 + 0] = fmaf(r, f.x, m[j * 2 + 0]);
                        m[j * 2 + 1] = fmaf(r, f.y, m[j * 2 + 1]);
                    }
                }
            }
            uint4 mv;
            __nv_bfloat162* mb = reinterpret_cast<__nv_bfloat162*>(&mv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mb[j] = __floats2bfloat162_rn(m[j * 2 + 0], m[j * 2 + 1]);
                float2 f = __bfloat1622float2(mb[j]);
                sum_sq = fmaf(f.x, f.x, sum_sq);
                sum_sq = fmaf(f.y, f.y, sum_sq);
            }
            reinterpret_cast<uint4*>(s_mix)[c] = mv;
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float mix = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < S) {
                    __nv_bfloat16 sv = row_streams[(int64_t)s * D + d];
                    if (row_copy) row_copy[(int64_t)s * D + d] = sv;
                    mix = fmaf(s_read[s], __bfloat162float(sv), mix);
                }
            }
            __nv_bfloat16 mb = __float2bfloat16(mix);
            s_mix[d] = mb;
            float f = __bfloat162float(mb);
            sum_sq += f * f;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp_sum[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float total_sq = (lane < (blockDim.x >> 5)) ? s_warp_sum[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) s_warp_sum[0] = rsqrtf(total_sq / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp_sum[0];

    if (fast) {
        const int nvec = D >> 3;
        for (int c = tid; c < nvec; c += blockDim.x) {
            uint4 mv = reinterpret_cast<const uint4*>(s_mix)[c];
            uint4 wv = __ldg(&reinterpret_cast<const uint4*>(norm_w)[c]);
            uint4 ov;
            const __nv_bfloat162* mb = reinterpret_cast<const __nv_bfloat162*>(&mv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 mf = __bfloat1622float2(mb[j]);
                float2 wf = __bfloat1622float2(wb[j]);
                ob[j] = __floats2bfloat162_rn((mf.x * inv_rms) * wf.x, (mf.y * inv_rms) * wf.y);
            }
            reinterpret_cast<uint4*>(row_out)[c] = ov;
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float f = __bfloat162float(s_mix[d]);
            float w = __bfloat162float(norm_w[d]);
            row_out[d] = __float2bfloat16(f * inv_rms * w);
        }
    }
}

__global__ void __launch_bounds__(256, 4) nemo_wide_write_kernel(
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
    int tid = threadIdx.x;
    if (tid < S) {
        s_write[tid] = nemo_sigmoidf(__bfloat162float(write_logit[tid])) * 2.0f;
        float rl = __bfloat162float(retention_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * nemo_sigmoidf(-rl);
    }
    __syncthreads();

    __nv_bfloat16* row_streams = streams + (int64_t)row * S * D;
    const __nv_bfloat16* row_u = update + (int64_t)row * D;
    const __nv_bfloat16* row_eu = extra_update ? (extra_update + (int64_t)row * D) : nullptr;

    if ((D & 7) == 0 && S == 3) {
        int nvec = D >> 3;
        const uint4* u4 = reinterpret_cast<const uint4*>(row_u);
        const uint4* eu4 = row_eu ? reinterpret_cast<const uint4*>(row_eu) : nullptr;
        uint4* st0 = reinterpret_cast<uint4*>(row_streams);
        uint4* st1 = reinterpret_cast<uint4*>(row_streams + D);
        uint4* st2 = reinterpret_cast<uint4*>(row_streams + (int64_t)2 * D);
        float w0 = s_write[0], r0 = s_ret[0];
        float w1 = s_write[1], r1 = s_ret[1];
        float w2 = s_write[2], r2 = s_ret[2];
        for (int c = tid; c < nvec; c += blockDim.x) {
            uint4 uv = __ldg(&u4[c]);
            const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float uf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(ub[j]);
                uf[2 * j] = f.x;
                uf[2 * j + 1] = f.y;
            }
            if (eu4) {
                uint4 euv = __ldg(&eu4[c]);
                const __nv_bfloat162* eub = reinterpret_cast<const __nv_bfloat162*>(&euv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(eub[j]);
                    uf[2 * j] += f.x;
                    uf[2 * j + 1] += f.y;
                }
            }
            auto upd_stream = [&](uint4* dst, float sw, float sr) {
                uint4 cv = dst[c];
                const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&cv);
                uint4 ov;
                __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 cf = __bfloat1622float2(cb[j]);
                    ob[j] = __floats2bfloat162_rn(
                        fmaf(uf[2 * j], sw, cf.x * sr),
                        fmaf(uf[2 * j + 1], sw, cf.y * sr)
                    );
                }
                dst[c] = ov;
            };
            upd_stream(st0, w0, r0);
            upd_stream(st1, w1, r1);
            upd_stream(st2, w2, r2);
        }
    } else {
        for (int s = 0; s < S; ++s) {
            __nv_bfloat16* stream = row_streams + (int64_t)s * D;
            float sw = s_write[s], sr = s_ret[s];
            for (int d = tid; d < D; d += blockDim.x) {
                float u = __bfloat162float(row_u[d]);
                if (row_eu) u += __bfloat162float(row_eu[d]);
                float cur = __bfloat162float(stream[d]);
                stream[d] = __float2bfloat16(fmaf(u, sw, cur * sr));
            }
        }
    }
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

// Fused wide_write (layer i) + wide_read_rmsnorm (layer i+1) + optional shortcut wide_read_rmsnorm (layer i+2 MoE)
// + optional fused MXFP8 swizzled quantization (OUT_MXFP8: skips dead BF16 write + standalone quant on MoE shared_w1 / DenseFfn w1!):
// Eliminates 71 full reads of ws.streams[T, 3, 3072], all 28 streams_pre_attn copies, and all 28 shortcut wide_read_rmsnorm launches!
// Fused wide_write + wide_read_rmsnorm + optional shortcut + optional MXFP8 OR FP8-rowwise output!
// FP8_MODE: 0 = BF16 out only, 1 = MXFP8 out only, 2 = BF16 out + FP8 rowwise (for GDP/DSA prefill!)
template<bool HAS_SC, int FP8_MODE = 0>
__global__ void __launch_bounds__(256, 4) nemo_wide_write_read_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ streams,               // [T, S, D] in-place
    const __nv_bfloat16* __restrict__ update,          // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,    // optional [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,     // [S]
    const __nv_bfloat16* __restrict__ retention_logit, // [S]
    const __nv_bfloat16* __restrict__ read_logit,      // [S] (next layer)
    const __nv_bfloat16* __restrict__ norm_w,          // [D] (next layer)
    __nv_bfloat16* __restrict__ out,                   // [T, D] (next layer normed, unused when FP8_MODE==1)
    uint8_t* __restrict__ out_fp8,                     // [T, D] E4M3FN (used when FP8_MODE!=0)
    void* __restrict__ out_sc_raw,                     // swizzled UE8M0 (FP8_MODE==1) or float* [T] (FP8_MODE==2)
    const __nv_bfloat16* __restrict__ sc_read_logit,   // optional [S] (shortcut MoE at layer i+2)
    const __nv_bfloat16* __restrict__ sc_norm_w,       // optional [D] (shortcut MoE at layer i+2)
    __nv_bfloat16* __restrict__ sc_out,                // optional [T, D] (ws.normed_shortcut)
    int T, int S, int D, float max_forget, float eps
) {
    constexpr bool OUT_MXFP8 = (FP8_MODE == 1);
    constexpr bool OUT_FP8_ROW = (FP8_MODE == 2);
    uint8_t* out_sc_swz = reinterpret_cast<uint8_t*>(out_sc_raw);
    float* out_sc_f32 = reinterpret_cast<float*>(out_sc_raw);
    int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= T) {
        if constexpr (OUT_MXFP8) {
            int num_kb = D >> 5;
            int num_kt = D >> 7;
            for (int kb = tid; kb < num_kb; kb += blockDim.x) {
                out_sc_swz[nemo_swizzle_ue8m0_idx(row, kb, num_kt)] = 0;
            }
        }
        return;
    }

    __shared__ float s_write[8];
    __shared__ float s_ret[8];
    __shared__ float s_read[8];
    __shared__ float s_sc_read[8];
    __shared__ float s_warp_sum[8];
    __shared__ float s_sc_warp_sum[8];
    __shared__ __align__(16) __nv_bfloat16 s_mix[4096];
    __shared__ __align__(16) __nv_bfloat16 s_sc_mix[HAS_SC ? 4096 : 16];

    if (tid < S) {
        s_write[tid] = nemo_sigmoidf(__bfloat162float(write_logit[tid])) * 2.0f;
        float rl = __bfloat162float(retention_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * nemo_sigmoidf(-rl);
        s_read[tid] = nemo_sigmoidf(__bfloat162float(read_logit[tid]));
        if constexpr (HAS_SC) {
            s_sc_read[tid] = nemo_sigmoidf(__bfloat162float(sc_read_logit[tid]));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams = streams + (int64_t)row * S * D;
    const __nv_bfloat16* row_u = update + (int64_t)row * D;
    const __nv_bfloat16* row_eu = extra_update ? (extra_update + (int64_t)row * D) : nullptr;
    __nv_bfloat16* row_out = out + (int64_t)row * D;
    __nv_bfloat16* row_sc_out = HAS_SC ? (sc_out + (int64_t)row * D) : nullptr;

    const int lane = tid & 31;
    const int wid = tid >> 5;
    float sum_sq = 0.0f;
    float sc_sum_sq = 0.0f;

    if ((D & 7) == 0 && S == 3 && D <= 4096) {
        const int nvec = D >> 3;
        const uint4* u4 = reinterpret_cast<const uint4*>(row_u);
        const uint4* eu4 = row_eu ? reinterpret_cast<const uint4*>(row_eu) : nullptr;
        uint4* st0 = reinterpret_cast<uint4*>(row_streams);
        uint4* st1 = reinterpret_cast<uint4*>(row_streams + D);
        uint4* st2 = reinterpret_cast<uint4*>(row_streams + (int64_t)2 * D);
        const float w0 = s_write[0], r0 = s_ret[0], rd0 = s_read[0];
        const float w1 = s_write[1], r1 = s_ret[1], rd1 = s_read[1];
        const float w2 = s_write[2], r2 = s_ret[2], rd2 = s_read[2];
        const float srd0 = HAS_SC ? s_sc_read[0] : 0.0f;
        const float srd1 = HAS_SC ? s_sc_read[1] : 0.0f;
        const float srd2 = HAS_SC ? s_sc_read[2] : 0.0f;

        for (int c = tid; c < nvec; c += blockDim.x) {
            uint4 uv = __ldg(&u4[c]);
            const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float uf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(ub[j]);
                uf[2 * j] = f.x;
                uf[2 * j + 1] = f.y;
            }
            if (eu4) {
                uint4 euv = __ldg(&eu4[c]);
                const __nv_bfloat162* eub = reinterpret_cast<const __nv_bfloat162*>(&euv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(eub[j]);
                    uf[2 * j] += f.x;
                    uf[2 * j + 1] += f.y;
                }
            }
            float m[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float msc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            auto step_s = [&](uint4* dst, float sw, float sr, float srd, float sc_srd) {
                uint4 cv = dst[c];
                const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&cv);
                uint4 nv;
                __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 cf = __bfloat1622float2(cb[j]);
                    nb[j] = __floats2bfloat162_rn(
                        fmaf(uf[2 * j], sw, cf.x * sr),
                        fmaf(uf[2 * j + 1], sw, cf.y * sr)
                    );
                    float2 nf = __bfloat1622float2(nb[j]);
                    m[2 * j] = fmaf(srd, nf.x, m[2 * j]);
                    m[2 * j + 1] = fmaf(srd, nf.y, m[2 * j + 1]);
                    if constexpr (HAS_SC) {
                        msc[2 * j] = fmaf(sc_srd, nf.x, msc[2 * j]);
                        msc[2 * j + 1] = fmaf(sc_srd, nf.y, msc[2 * j + 1]);
                    }
                }
                dst[c] = nv;
            };
            step_s(st0, w0, r0, rd0, srd0);
            step_s(st1, w1, r1, rd1, srd1);
            step_s(st2, w2, r2, rd2, srd2);

            uint4 mv;
            __nv_bfloat162* mb = reinterpret_cast<__nv_bfloat162*>(&mv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mb[j] = __floats2bfloat162_rn(m[2 * j], m[2 * j + 1]);
                float2 f = __bfloat1622float2(mb[j]);
                sum_sq = fmaf(f.x, f.x, sum_sq);
                sum_sq = fmaf(f.y, f.y, sum_sq);
            }
            reinterpret_cast<uint4*>(s_mix)[c] = mv;

            if constexpr (HAS_SC) {
                uint4 scv;
                __nv_bfloat162* scb = reinterpret_cast<__nv_bfloat162*>(&scv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    scb[j] = __floats2bfloat162_rn(msc[2 * j], msc[2 * j + 1]);
                    float2 f = __bfloat1622float2(scb[j]);
                    sc_sum_sq = fmaf(f.x, f.x, sc_sum_sq);
                    sc_sum_sq = fmaf(f.y, f.y, sc_sum_sq);
                }
                reinterpret_cast<uint4*>(s_sc_mix)[c] = scv;
            }
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float u = __bfloat162float(row_u[d]);
            if (row_eu) u += __bfloat162float(row_eu[d]);
            float mix = 0.0f;
            float sc_mix = 0.0f;
            for (int s = 0; s < S; ++s) {
                __nv_bfloat16* sp = row_streams + (int64_t)s * D;
                __nv_bfloat16 nv = __float2bfloat16(fmaf(u, s_write[s], __bfloat162float(sp[d]) * s_ret[s]));
                sp[d] = nv;
                float nvf = __bfloat162float(nv);
                mix = fmaf(s_read[s], nvf, mix);
                if constexpr (HAS_SC) {
                    sc_mix = fmaf(s_sc_read[s], nvf, sc_mix);
                }
            }
            __nv_bfloat16 mb = __float2bfloat16(mix);
            s_mix[d] = mb;
            float f = __bfloat162float(mb);
            sum_sq += f * f;
            if constexpr (HAS_SC) {
                __nv_bfloat16 scb = __float2bfloat16(sc_mix);
                s_sc_mix[d] = scb;
                float sf = __bfloat162float(scb);
                sc_sum_sq += sf * sf;
            }
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp_sum[wid] = sum_sq;
    if constexpr (HAS_SC) {
        sc_sum_sq = warp_reduce_sum(sc_sum_sq);
        if (lane == 0) s_sc_warp_sum[wid] = sc_sum_sq;
    }
    __syncthreads();
    if (wid == 0) {
        float total_sq = (lane < (blockDim.x >> 5)) ? s_warp_sum[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) s_warp_sum[0] = rsqrtf(total_sq / (float)D + eps);
    }
    if constexpr (HAS_SC) {
        if (wid == 1) {
            float sc_total_sq = (lane < (blockDim.x >> 5)) ? s_sc_warp_sum[lane] : 0.0f;
            sc_total_sq = warp_reduce_sum(sc_total_sq);
            if (lane == 0) s_sc_warp_sum[0] = rsqrtf(sc_total_sq / (float)D + eps);
        }
    }
    __syncthreads();
    float inv_rms = s_warp_sum[0];
    float sc_inv_rms = HAS_SC ? s_sc_warp_sum[0] : 0.0f;

    if ((D & 7) == 0 && D <= 4096) {
        const int nvec = D >> 3;
        float row_amax_reg = 0.0f;
        for (int c = tid; c < nvec; c += blockDim.x) {
            uint4 mv = reinterpret_cast<const uint4*>(s_mix)[c];
            uint4 wv = __ldg(&reinterpret_cast<const uint4*>(norm_w)[c]);
            const __nv_bfloat162* mb = reinterpret_cast<const __nv_bfloat162*>(&mv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            if constexpr (OUT_MXFP8) {
                float vals[8];
                float amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 mf = __bfloat1622float2(mb[j]);
                    float2 wf = __bfloat1622float2(wb[j]);
                    float v0 = (mf.x * inv_rms) * wf.x;
                    float v1 = (mf.y * inv_rms) * wf.y;
                    vals[2 * j] = v0;
                    vals[2 * j + 1] = v1;
                    amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                }
                unsigned mask = __activemask();
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
                uint8_t ue = 0;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int exp_u = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFFu) ? 1 : 0);
                    if (exp_u < 1) exp_u = 1;
                    if (exp_u > 254) exp_u = 254;
                    ue = (uint8_t)exp_u;
                    inv_s = __uint_as_float((uint32_t)(254 - exp_u) << 23);
                }
                if ((tid & 3) == 0) {
                    out_sc_swz[nemo_swizzle_ue8m0_idx(row, c >> 2, D >> 7)] = ue;
                }
                uint32_t lo = (uint32_t)__nv_fp8_e4m3(vals[0] * inv_s).__x
                            | ((uint32_t)__nv_fp8_e4m3(vals[1] * inv_s).__x << 8)
                            | ((uint32_t)__nv_fp8_e4m3(vals[2] * inv_s).__x << 16)
                            | ((uint32_t)__nv_fp8_e4m3(vals[3] * inv_s).__x << 24);
                uint32_t hi = (uint32_t)__nv_fp8_e4m3(vals[4] * inv_s).__x
                            | ((uint32_t)__nv_fp8_e4m3(vals[5] * inv_s).__x << 8)
                            | ((uint32_t)__nv_fp8_e4m3(vals[6] * inv_s).__x << 16)
                            | ((uint32_t)__nv_fp8_e4m3(vals[7] * inv_s).__x << 24);
                reinterpret_cast<uint2*>(out_fp8 + (int64_t)row * D)[c] = make_uint2(lo, hi);
            } else {
                uint4 ov;
                __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 mf = __bfloat1622float2(mb[j]);
                    float2 wf = __bfloat1622float2(wb[j]);
                    float v0 = (mf.x * inv_rms) * wf.x;
                    float v1 = (mf.y * inv_rms) * wf.y;
                    ob[j] = __floats2bfloat162_rn(v0, v1);
                    if constexpr (OUT_FP8_ROW) {
                        row_amax_reg = fmaxf(row_amax_reg, fmaxf(fabsf(v0), fabsf(v1)));
                    }
                }
                reinterpret_cast<uint4*>(row_out)[c] = ov;
                if constexpr (OUT_FP8_ROW) {
                    reinterpret_cast<uint4*>(s_mix)[c] = ov;
                }
            }

            if constexpr (HAS_SC) {
                uint4 smv = reinterpret_cast<const uint4*>(s_sc_mix)[c];
                uint4 swv = __ldg(&reinterpret_cast<const uint4*>(sc_norm_w)[c]);
                uint4 sov;
                const __nv_bfloat162* smb = reinterpret_cast<const __nv_bfloat162*>(&smv);
                const __nv_bfloat162* swb = reinterpret_cast<const __nv_bfloat162*>(&swv);
                __nv_bfloat162* sob = reinterpret_cast<__nv_bfloat162*>(&sov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 mf = __bfloat1622float2(smb[j]);
                    float2 wf = __bfloat1622float2(swb[j]);
                    sob[j] = __floats2bfloat162_rn((mf.x * sc_inv_rms) * wf.x, (mf.y * sc_inv_rms) * wf.y);
                }
                reinterpret_cast<uint4*>(row_sc_out)[c] = sov;
            }
        }
        if constexpr (OUT_FP8_ROW) {
            float row_amax = row_amax_reg;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, off));
            }
            if (lane == 0) s_warp_sum[wid] = row_amax;
            __syncthreads();
            if (wid == 0) {
                float m = (lane < (blockDim.x >> 5)) ? s_warp_sum[lane] : 0.0f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
                }
                if (lane == 0) {
                    float sc = fmaxf(m / 448.0f, 1e-12f);
                    s_warp_sum[0] = 1.0f / sc;
                    out_sc_f32[row] = sc;
                }
            }
            __syncthreads();
            float inv_s = s_warp_sum[0];
            for (int c = tid; c < nvec; c += blockDim.x) {
                uint4 ov = reinterpret_cast<const uint4*>(s_mix)[c];
                const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ov);
                float vals[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(ob[j]);
                    vals[2 * j] = f.x;
                    vals[2 * j + 1] = f.y;
                }
                uint32_t lo = (uint32_t)__nv_fp8_e4m3(vals[0] * inv_s).__x
                            | ((uint32_t)__nv_fp8_e4m3(vals[1] * inv_s).__x << 8)
                            | ((uint32_t)__nv_fp8_e4m3(vals[2] * inv_s).__x << 16)
                            | ((uint32_t)__nv_fp8_e4m3(vals[3] * inv_s).__x << 24);
                uint32_t hi = (uint32_t)__nv_fp8_e4m3(vals[4] * inv_s).__x
                            | ((uint32_t)__nv_fp8_e4m3(vals[5] * inv_s).__x << 8)
                            | ((uint32_t)__nv_fp8_e4m3(vals[6] * inv_s).__x << 16)
                            | ((uint32_t)__nv_fp8_e4m3(vals[7] * inv_s).__x << 24);
                reinterpret_cast<uint2*>(out_fp8 + (int64_t)row * D)[c] = make_uint2(lo, hi);
            }
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            row_out[d] = __float2bfloat16(__bfloat162float(s_mix[d]) * inv_rms * __bfloat162float(norm_w[d]));
            if constexpr (HAS_SC) {
                row_sc_out[d] = __float2bfloat16(__bfloat162float(s_sc_mix[d]) * sc_inv_rms * __bfloat162float(sc_norm_w[d]));
            }
        }
    }
}

// Fused FP32 -> RMSNorm -> BF16 (eliminates f32_to_bf16 + rmsnorm_plain_bf16 round-trip in MoE routed_norm!)
__global__ void __launch_bounds__(256, 4) nemo_f32_rmsnorm_bf16_kernel(
    const float* __restrict__ src,         // [T, D] FP32
    const __nv_bfloat16* __restrict__ w,   // [D] BF16
    __nv_bfloat16* __restrict__ dst,       // [T, D] BF16
    int T, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* s = src + (int64_t)row * D;
    __nv_bfloat16* d_out = dst + (int64_t)row * D;
    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = s[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int i = tid; i < D; i += blockDim.x) {
        d_out[i] = __float2bfloat16(s[i] * inv * __bfloat162float(w[i]));
    }
}

// Fused GDP w_decay_beta [96, 3072] BF16 small-M GEMM + softplus/exp/sigmoid activation:
// 2 warps/CTA -> 48 CTAs for N=96 (100% of GB10's 48 SMs instead of 24 CTAs!).
// Templated on T_VAL (1..8) and supports arbitrary T up to 32 via t_off slicing in launcher!
template<int T_VAL>
__global__ void __launch_bounds__(64, 8) nemo_gdp_decay_beta_proj_fused_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T_VAL, K=3072]
    const __nv_bfloat16* __restrict__ w,          // [H*(1+NH)=96, K=3072]
    const __nv_bfloat16* __restrict__ a_log,      // [H=24]
    const __nv_bfloat16* __restrict__ dt_bias,    // [H=24]
    float* __restrict__ g_out,                    // [T_VAL, H=24]
    float* __restrict__ beta_out,                 // [T_VAL, H*NH=72]
    int H, int NH, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 2 + wid;
    int N = H * (1 + NH);
    if (n >= N) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w + (int64_t)n * K);
    int k_vec = K >> 3;

    float acc[T_VAL];
    #pragma unroll
    for (int t = 0; t < T_VAL; ++t) acc[t] = 0.0f;

    for (int c = lane; c < k_vec; c += 32) {
        uint4 wv = nemo_ldcs_u4(&w4[c]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(wb[j]);
            wf[2 * j] = f.x;
            wf[2 * j + 1] = f.y;
        }
        #pragma unroll
        for (int t = 0; t < T_VAL; ++t) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x + (int64_t)t * K);
            uint4 xv = __ldg(&x4[c]);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                acc[t] = fmaf(wf[2 * j], xf.x, fmaf(wf[2 * j + 1], xf.y, acc[t]));
            }
        }
    }

    bool is_decay = (n < H);
    float neg_exp_a = is_decay ? (-__expf(__bfloat162float(a_log[n]))) : 0.0f;
    float bias = is_decay ? __bfloat162float(dt_bias[n]) : 0.0f;
    int beta_col = n - H;

    #pragma unroll
    for (int t = 0; t < T_VAL; ++t) {
        float val = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            if (is_decay) {
                float z = val + bias;
                float sp = (z > 20.0f) ? z : __logf(1.0f + __expf(z));
                g_out[(int64_t)t * H + n] = neg_exp_a * sp;
            } else {
                beta_out[(int64_t)t * (H * NH) + beta_col] = nemo_sigmoidf(val);
            }
        }
    }
}

// Fused MTP input: rmsnorm(emb, norm_e) + rmsnorm(h, norm_h) -> concat [T, 2*D] BF16
__global__ void __launch_bounds__(256, 4) nemo_mtp_norm_concat_bf16_kernel(
    const __nv_bfloat16* __restrict__ emb,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    int T, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const uint4* e4 = reinterpret_cast<const uint4*>(emb + (int64_t)row * D);
    const uint4* h4 = reinterpret_cast<const uint4*>(h + (int64_t)row * D);
    const uint4* we4 = reinterpret_cast<const uint4*>(norm_e);
    const uint4* wh4 = reinterpret_cast<const uint4*>(norm_h);
    uint4* dst_e = reinterpret_cast<uint4*>(cat_out + (int64_t)row * 2 * D);
    uint4* dst_h = reinterpret_cast<uint4*>(cat_out + (int64_t)row * 2 * D + D);
    int nvec = D >> 3;
    float sq_e = 0.0f, sq_h = 0.0f;
    for (int c = tid; c < nvec; c += blockDim.x) {
        uint4 ev = __ldg(&e4[c]);
        uint4 hv = __ldg(&h4[c]);
        const __nv_bfloat162* eb = reinterpret_cast<const __nv_bfloat162*>(&ev);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 ef = __bfloat1622float2(eb[j]);
            float2 hf = __bfloat1622float2(hb[j]);
            sq_e = fmaf(ef.x, ef.x, fmaf(ef.y, ef.y, sq_e));
            sq_h = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, sq_h));
        }
    }
    sq_e = warp_reduce_sum(sq_e);
    sq_h = warp_reduce_sum(sq_h);
    __shared__ float se[8], sh[8];
    if (lane == 0) { se[wid] = sq_e; sh[wid] = sq_h; }
    __syncthreads();
    if (wid == 0) {
        float te = warp_reduce_sum((lane < 8) ? se[lane] : 0.0f);
        float th = warp_reduce_sum((lane < 8) ? sh[lane] : 0.0f);
        if (lane == 0) {
            se[0] = rsqrtf(te / (float)D + eps);
            sh[0] = rsqrtf(th / (float)D + eps);
        }
    }
    __syncthreads();
    float inv_e = se[0], inv_h = sh[0];
    for (int c = tid; c < nvec; c += blockDim.x) {
        uint4 ev = __ldg(&e4[c]), wev = __ldg(&we4[c]);
        uint4 hv = __ldg(&h4[c]), whv = __ldg(&wh4[c]);
        uint4 oe, oh;
        const __nv_bfloat162* eb = reinterpret_cast<const __nv_bfloat162*>(&ev);
        const __nv_bfloat162* web = reinterpret_cast<const __nv_bfloat162*>(&wev);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* whb = reinterpret_cast<const __nv_bfloat162*>(&whv);
        __nv_bfloat162* oeb = reinterpret_cast<__nv_bfloat162*>(&oe);
        __nv_bfloat162* ohb = reinterpret_cast<__nv_bfloat162*>(&oh);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 ef = __bfloat1622float2(eb[j]), wef = __bfloat1622float2(web[j]);
            float2 hf = __bfloat1622float2(hb[j]), whf = __bfloat1622float2(whb[j]);
            oeb[j] = __floats2bfloat162_rn(ef.x * inv_e * wef.x, ef.y * inv_e * wef.y);
            ohb[j] = __floats2bfloat162_rn(hf.x * inv_h * whf.x, hf.y * inv_h * whf.y);
        }
        dst_e[c] = oe;
        dst_h[c] = oh;
    }
}

// Fused residual add (2 or 3 inputs) + RMSNorm for MTP layers!
__global__ void __launch_bounds__(256, 4) nemo_add_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c_opt, // nullptr for 2-input add
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ sum_out,     // [T, D]
    __nv_bfloat16* __restrict__ norm_out,    // [T, D]
    int T, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const uint4* a4 = reinterpret_cast<const uint4*>(a + (int64_t)row * D);
    const uint4* b4 = reinterpret_cast<const uint4*>(b + (int64_t)row * D);
    const uint4* c4 = c_opt ? reinterpret_cast<const uint4*>(c_opt + (int64_t)row * D) : nullptr;
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* s4 = reinterpret_cast<uint4*>(sum_out + (int64_t)row * D);
    uint4* n4 = reinterpret_cast<uint4*>(norm_out + (int64_t)row * D);
    __shared__ __align__(16) __nv_bfloat16 s_sum[4096];
    __shared__ float s_w[8];
    int nvec = D >> 3;
    float sq = 0.0f;
    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 av = __ldg(&a4[i]);
        uint4 bv = __ldg(&b4[i]);
        uint4 cv = c4 ? __ldg(&c4[i]) : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
        const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&cv);
        uint4 sv;
        __nv_bfloat162* sb = reinterpret_cast<__nv_bfloat162*>(&sv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 af = __bfloat1622float2(ab[j]);
            float2 bf = __bfloat1622float2(bb[j]);
            float x0 = af.x + bf.x, x1 = af.y + bf.y;
            if (c4) {
                float2 cf = __bfloat1622float2(cb[j]);
                x0 += cf.x; x1 += cf.y;
            }
            sb[j] = __floats2bfloat162_rn(x0, x1);
            float2 sf = __bfloat1622float2(sb[j]);
            sq = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sq));
        }
        s4[i] = sv;
        reinterpret_cast<uint4*>(s_sum)[i] = sv;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_w[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int i = tid; i < nvec; i += blockDim.x) {
        uint4 sv = reinterpret_cast<const uint4*>(s_sum)[i];
        uint4 wv = __ldg(&w4[i]);
        uint4 nv;
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(sb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            nb[j] = __floats2bfloat162_rn(sf.x * inv * wf.x, sf.y * inv * wf.y);
        }
        n4[i] = nv;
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

__global__ void nemo_clamped_relu2_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t nvec, float scale, float inv_scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nvec) return;
    uint4 v = reinterpret_cast<const uint4*>(x)[idx];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b[j]);
        ob[j] = __floats2bfloat162_rn(
            nemo_clamped_relu2(f.x, scale, inv_scale),
            nemo_clamped_relu2(f.y, scale, inv_scale)
        );
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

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
__global__ void __launch_bounds__(128, 6) nemo_mxfp4_moe_w1_relu2_k768_kernel(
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
__global__ void __launch_bounds__(256, 4) nemo_mxfp4_moe_w2_split_k4096_kernel(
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
// 4a2. Grouped MXFP4 MoE (prefill 24..128 tokens): expert-bucket grouped decode
// kernels so each active expert's w1/w2 weights stream once for all its tokens.
// ============================================================================
template <bool USE_SMEM>
__global__ void __launch_bounds__(128, 7) nemo_mxfp4_moe_w1_relu2_grouped_k768_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_ts,
    const uint8_t* __restrict__ w1_fp4,
    const uint8_t* __restrict__ w1_scale,
    __nv_bfloat16* __restrict__ h_mid,
    int T, int TOPK, int N, float clamp_scale, float inv_clamp_scale
) {
    int sort_idx = blockIdx.y;
    int total_slots = T * TOPK;
    if (sort_idx >= total_slots) return;
    int ts0 = sorted_ts[sort_idx];
    int e = topk_ids[ts0];
    if (e < 0) return;
    int start = expert_offsets[e];
    if (sort_idx != start) return;
    int cnt = expert_counts[e];
    if (cnt <= 0) return;

    int tid = threadIdx.x;
    int sub_id = tid >> 3;
    int slane = tid & 7;
    int n = blockIdx.x * 16 + sub_id;

    extern __shared__ __align__(16) unsigned char smem_w1[];
    __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(smem_w1);
    __shared__ int32_t s_ts[8];
    __shared__ int64_t s_xoff[8];

    // Fast path for cnt == 1 (most experts at B=1..4): 0 __syncthreads(), ld.global.cs + 3-block prefetch!
    if (cnt == 1) {
        if (n < N) {
            int tok = ts0 / TOPK;
            const __nv_bfloat16* x_row = x_latent + (int64_t)tok * 768;
            const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384);
            const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * 24;
            int b0 = slane;
            int b1 = slane + 8;
            int b2 = slane + 16;
            uint4 w0 = nemo_ldcs_u4(&w_row4[b0]);
            uint4 w1 = nemo_ldcs_u4(&w_row4[b1]);
            uint4 w2 = nemo_ldcs_u4(&w_row4[b2]);
            uint8_t sc0 = __ldg(&s_row[b0]);
            uint8_t sc1 = __ldg(&s_row[b1]);
            uint8_t sc2 = __ldg(&s_row[b2]);
            float a0 = nemo_dot_mxfp4_block32(w0, x_row + (b0 << 5), sc0)
                     + nemo_dot_mxfp4_block32(w1, x_row + (b1 << 5), sc1)
                     + nemo_dot_mxfp4_block32(w2, x_row + (b2 << 5), sc2);
            a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
            a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
            a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
            if (slane == 0) {
                h_mid[(int64_t)ts0 * N + n] = __float2bfloat16(nemo_clamped_relu2(a0, clamp_scale, inv_clamp_scale));
            }
        }
        return;
    }

    // Register-lean fast path for cnt == 2 (common at T=4..8): half the register pressure + ld.global.cs!
    if (cnt == 2) {
        int ts1 = sorted_ts[start + 1];
        if (n < N) {
            const __nv_bfloat16* x0 = x_latent + (int64_t)(ts0 / TOPK) * 768;
            const __nv_bfloat16* x1 = x_latent + (int64_t)(ts1 / TOPK) * 768;
            const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384);
            const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * 24;
            int b0 = slane, b1 = slane + 8, b2 = slane + 16;
            uint4 wv[3] = { nemo_ldcs_u4(&w_row4[b0]), nemo_ldcs_u4(&w_row4[b1]), nemo_ldcs_u4(&w_row4[b2]) };
            float scv[3] = { decode_ue8m0(__ldg(&s_row[b0])), decode_ue8m0(__ldg(&s_row[b1])), decode_ue8m0(__ldg(&s_row[b2])) };
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                float sc = scv[i];
                if (sc == 0.0f) continue;
                int off = (slane + i * 8) << 5;
                const uint32_t ww[4] = { wv[i].x, wv[i].y, wv[i].z, wv[i].w };
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t w = ww[g];
                    float2 wf0 = nemo_fp4x2_to_float2((uint8_t)(w));
                    float2 wf1 = nemo_fp4x2_to_float2((uint8_t)(w >> 8));
                    float2 wf2 = nemo_fp4x2_to_float2((uint8_t)(w >> 16));
                    float2 wf3 = nemo_fp4x2_to_float2((uint8_t)(w >> 24));
                    uint4 xv0 = __ldg(&reinterpret_cast<const uint4*>(x0 + off)[g]);
                    uint4 xv1 = __ldg(&reinterpret_cast<const uint4*>(x1 + off)[g]);
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float2 f00 = __bfloat1622float2(xb0[0]), f01 = __bfloat1622float2(xb0[1]);
                    float2 f02 = __bfloat1622float2(xb0[2]), f03 = __bfloat1622float2(xb0[3]);
                    s0 = fmaf(f00.x, wf0.x, fmaf(f00.y, wf0.y, s0));
                    s0 = fmaf(f01.x, wf1.x, fmaf(f01.y, wf1.y, s0));
                    s0 = fmaf(f02.x, wf2.x, fmaf(f02.y, wf2.y, s0));
                    s0 = fmaf(f03.x, wf3.x, fmaf(f03.y, wf3.y, s0));
                    float2 f10 = __bfloat1622float2(xb1[0]), f11 = __bfloat1622float2(xb1[1]);
                    float2 f12 = __bfloat1622float2(xb1[2]), f13 = __bfloat1622float2(xb1[3]);
                    s1 = fmaf(f10.x, wf0.x, fmaf(f10.y, wf0.y, s1));
                    s1 = fmaf(f11.x, wf1.x, fmaf(f11.y, wf1.y, s1));
                    s1 = fmaf(f12.x, wf2.x, fmaf(f12.y, wf2.y, s1));
                    s1 = fmaf(f13.x, wf3.x, fmaf(f13.y, wf3.y, s1));
                }
                a0 = fmaf(s0, sc, a0);
                a1 = fmaf(s1, sc, a1);
            }
            a0 += __shfl_xor_sync(0xffffffffu, a0, 4); a0 += __shfl_xor_sync(0xffffffffu, a0, 2); a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
            a1 += __shfl_xor_sync(0xffffffffu, a1, 4); a1 += __shfl_xor_sync(0xffffffffu, a1, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
            if (slane == 0) {
                h_mid[(int64_t)ts0 * N + n] = __float2bfloat16(nemo_clamped_relu2(a0, clamp_scale, inv_clamp_scale));
                h_mid[(int64_t)ts1 * N + n] = __float2bfloat16(nemo_clamped_relu2(a1, clamp_scale, inv_clamp_scale));
            }
        }
        return;
    }

    // Widened base += 8 loop (halves w1_fp4 weight DRAM reads for cnt = 5..8 at B=4..8 MTP-2!)
    for (int base = 0; base < cnt; base += 8) {
        int m_cur = cnt - base;
        if (m_cur > 8) m_cur = 8;
        if (tid < m_cur) {
            int ts = sorted_ts[start + base + tid];
            s_ts[tid] = ts;
            s_xoff[tid] = (int64_t)(ts / TOPK) * 768;
        }
        __syncthreads();
        if constexpr (USE_SMEM) {
            for (int m = 0; m < m_cur; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_latent + s_xoff[m]);
                uint4* dst = reinterpret_cast<uint4*>(s_x + m * 768);
                if (tid < 96) dst[tid] = __ldg(&src[tid]);
            }
            __syncthreads();
        }
        if (n < N) {
            const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384);
            const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * 24;
            float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int b = slane + i * 8; int off = b << 5;
                uint4 w16 = nemo_ldcs_u4(&w_row4[b]);
                float sc = decode_ue8m0(__ldg(&s_row[b]));
                if (sc == 0.0f) continue;
                const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
                float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t ww = wwords[g];
                    float2 wf0 = nemo_fp4x2_to_float2((uint8_t)(ww));
                    float2 wf1 = nemo_fp4x2_to_float2((uint8_t)(ww >> 8));
                    float2 wf2 = nemo_fp4x2_to_float2((uint8_t)(ww >> 16));
                    float2 wf3 = nemo_fp4x2_to_float2((uint8_t)(ww >> 24));
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < m_cur) {
                            uint4 xv;
                            if constexpr (USE_SMEM) {
                                xv = reinterpret_cast<const uint4*>(s_x + m * 768 + off)[g];
                            } else {
                                xv = __ldg(&reinterpret_cast<const uint4*>(x_latent + s_xoff[m] + off)[g]);
                            }
                            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            float2 xf0 = __bfloat1622float2(xb[0]);
                            float2 xf1 = __bfloat1622float2(xb[1]);
                            float2 xf2 = __bfloat1622float2(xb[2]);
                            float2 xf3 = __bfloat1622float2(xb[3]);
                            s[m] = fmaf(xf0.x, wf0.x, s[m]); s[m] = fmaf(xf0.y, wf0.y, s[m]);
                            s[m] = fmaf(xf1.x, wf1.x, s[m]); s[m] = fmaf(xf1.y, wf1.y, s[m]);
                            s[m] = fmaf(xf2.x, wf2.x, s[m]); s[m] = fmaf(xf2.y, wf2.y, s[m]);
                            s[m] = fmaf(xf3.x, wf3.x, s[m]); s[m] = fmaf(xf3.y, wf3.y, s[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < m_cur) a[m] = fmaf(s[m], sc, a[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cur) {
                    a[m] += __shfl_xor_sync(0xffffffffu, a[m], 4);
                    a[m] += __shfl_xor_sync(0xffffffffu, a[m], 2);
                    a[m] += __shfl_xor_sync(0xffffffffu, a[m], 1);
                    if (slane == 0) {
                        h_mid[(int64_t)s_ts[m] * N + n] = __float2bfloat16(nemo_clamped_relu2(a[m], clamp_scale, inv_clamp_scale));
                    }
                }
            }
        }
        if (base + 8 < cnt) __syncthreads();
    }
}
__global__ void __launch_bounds__(512, 1) nemo_mxfp4_moe_w2_grouped_k4096_kernel(
    const __nv_bfloat16* __restrict__ h_mid,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_ts,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ accum_f32,
    int T, int TOPK, int N
) {
    int sort_idx = blockIdx.y;
    int total_slots = T * TOPK;
    if (sort_idx >= total_slots) return;
    int ts0 = sorted_ts[sort_idx];
    int e = topk_ids[ts0];
    if (e < 0) return;
    int start = expert_offsets[e];
    if (sort_idx != start) return;
    int cnt = expert_counts[e];
    if (cnt <= 0) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 16 + wid;
    __shared__ __align__(16) __nv_bfloat16 s_h[4][4096];
    __shared__ int32_t s_ts[4];
    __shared__ float s_rw[4];

    for (int base = 0; base < cnt; base += 4) {
        int m_cur = cnt - base;
        if (m_cur > 4) m_cur = 4;
        if (tid < m_cur) {
            int ts = sorted_ts[start + base + tid];
            s_ts[tid] = ts;
            s_rw[tid] = topk_weights[ts];
        }
        __syncthreads();
        for (int m = 0; m < m_cur; ++m) {
            int ts = s_ts[m];
            const uint4* src = reinterpret_cast<const uint4*>(h_mid + (int64_t)ts * 4096);
            uint4* dst = reinterpret_cast<uint4*>(s_h[m]);
            dst[tid] = __ldg(&src[tid]);
        }
        __syncthreads();
        if (n < N) {
            const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_fp4 + ((int64_t)e * N + n) * 2048);
            const uint8_t* s_row = w2_scale + ((int64_t)e * N + n) * 128;
            uint4 w16[4]; uint8_t sc[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { int b = lane + i * 32; w16[i] = __ldg(&w_row4[b]); sc[i] = __ldg(&s_row[b]); }
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int b = lane + i * 32; int off = b << 5;
                a0 += nemo_dot_mxfp4_block32(w16[i], s_h[0] + off, sc[i]);
                if (m_cur > 1) a1 += nemo_dot_mxfp4_block32(w16[i], s_h[1] + off, sc[i]);
                if (m_cur > 2) a2 += nemo_dot_mxfp4_block32(w16[i], s_h[2] + off, sc[i]);
                if (m_cur > 3) a3 += nemo_dot_mxfp4_block32(w16[i], s_h[3] + off, sc[i]);
            }
            a0 = warp_reduce_sum(a0);
            if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[0] / TOPK) * N + n], s_rw[0] * a0);
            if (m_cur > 1) { a1 = warp_reduce_sum(a1); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[1] / TOPK) * N + n], s_rw[1] * a1); }
            if (m_cur > 2) { a2 = warp_reduce_sum(a2); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[2] / TOPK) * N + n], s_rw[2] * a2); }
            if (m_cur > 3) { a3 = warp_reduce_sum(a3); if (lane == 0) atomicAdd(&accum_f32[(int64_t)(s_ts[3] / TOPK) * N + n], s_rw[3] * a3); }
        }
        if (base + 4 < cnt) __syncthreads();
    }
}

// Unique-expert w2 decode kernel (chunk 2 tokens, swizzled 16 KB SMEM for cnt==1):
// 8 output rows/CTA, 4 CTAs/SM (32 warps), reads each active expert's w2 once.
__global__ void __launch_bounds__(256, 4) nemo_mxfp4_moe_w2_unique_k4096_kernel(
    const __nv_bfloat16* __restrict__ h_mid,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_ts,
    const uint8_t* __restrict__ w2_fp4,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ accum_f32,
    int T, int TOPK, int N
) {
    int sort_idx = blockIdx.y;
    int total_slots = T * TOPK;
    if (sort_idx >= total_slots) return;
    int ts0 = sorted_ts[sort_idx];
    int e = topk_ids[ts0];
    if (e < 0) return;
    int start = expert_offsets[e];
    if (sort_idx != start) return;
    int cnt = expert_counts[e];
    if (cnt <= 0) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 8 + wid;
    __shared__ __align__(16) __nv_bfloat16 s_h[2][4096];
    __shared__ float s_rw[2];

    if (cnt == 1) {
        const uint4* h4 = reinterpret_cast<const uint4*>(h_mid + (int64_t)ts0 * 4096);
        uint4* sh4 = reinterpret_cast<uint4*>(s_h[0]);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int idx = tid + g * 256;
            int b = idx >> 2;
            int c = idx & 3;
            int sw = (c + (b >> 1)) & 3;
            sh4[(b << 2) + sw] = __ldg(&h4[idx]);
        }
        __syncthreads();
        if (n >= N) return;
        const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_fp4 + ((int64_t)e * N + n) * 2048);
        const uint8_t* s_row = w2_scale + ((int64_t)e * N + n) * 128;
        uint4 w16[4]; uint8_t sc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { int b = lane + i * 32; w16[i] = __ldg(&w_row4[b]); sc[i] = __ldg(&s_row[b]); }
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int b = lane + i * 32;
            acc += nemo_dot_mxfp4_block32_swz(w16[i], sh4 + (b << 2), b, sc[i]);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) atomicAdd(&accum_f32[(int64_t)(ts0 / TOPK) * N + n], topk_weights[ts0] * acc);
    } else {
        for (int base = 0; base < cnt; base += 2) {
            int m_cur = cnt - base;
            if (m_cur > 2) m_cur = 2;
            if (tid < m_cur) s_rw[tid] = topk_weights[sorted_ts[start + base + tid]];
            __syncthreads();
            for (int m = 0; m < m_cur; ++m) {
                int ts = sorted_ts[start + base + m];
                const uint4* src = reinterpret_cast<const uint4*>(h_mid + (int64_t)ts * 4096);
                uint4* dst = reinterpret_cast<uint4*>(s_h[m]);
                dst[tid] = __ldg(&src[tid]);
                dst[tid + 256] = __ldg(&src[tid + 256]);
            }
            __syncthreads();
            if (n < N) {
                const uint4* w_row4 = reinterpret_cast<const uint4*>(w2_fp4 + ((int64_t)e * N + n) * 2048);
                const uint8_t* s_row = w2_scale + ((int64_t)e * N + n) * 128;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int b = lane + i * 32; int off = b << 5;
                    uint4 w = __ldg(&w_row4[b]); uint8_t sc = __ldg(&s_row[b]);
                    a0 += nemo_dot_mxfp4_block32(w, s_h[0] + off, sc);
                    if (m_cur > 1) a1 += nemo_dot_mxfp4_block32(w, s_h[1] + off, sc);
                }
                a0 = warp_reduce_sum(a0);
                if (lane == 0) atomicAdd(&accum_f32[(int64_t)(sorted_ts[start + base] / TOPK) * N + n], s_rw[0] * a0);
                if (m_cur > 1) {
                    a1 = warp_reduce_sum(a1);
                    if (lane == 0) atomicAdd(&accum_f32[(int64_t)(sorted_ts[start + base + 1] / TOPK) * N + n], s_rw[1] * a1);
                }
            }
            if (base + 2 < cnt) __syncthreads();
        }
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

    // Block-wide exclusive prefix sum over E <= 512.
    __shared__ int32_t s_warp[16];
    int lane = tid & 31, wid = tid >> 5;
    int val = (tid < E) ? s_cnt[tid] : 0;
    int scan = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += n;
    }
    if (lane == 31) s_warp[wid] = scan;
    __syncthreads();
    if (wid == 0) {
        int wv = (lane < 16) ? s_warp[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) s_warp[lane] = wv;
    }
    __syncthreads();
    int exclusive = scan - val + ((wid > 0) ? s_warp[wid - 1] : 0);
    if (tid < E) {
        s_off[tid] = exclusive;
        s_cursor[tid] = exclusive;
        expert_counts[tid] = val;
        expert_offsets[tid] = exclusive;
    }
    __shared__ int32_t s_skip_cursor;
    if (tid == 0) {
        expert_offsets[E] = s_warp[15];
        s_skip_cursor = s_warp[15];
    }
    __syncthreads();

    for (int i = tid; i < M_tot; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cursor[e], 1);
            sorted_ts[pos] = i;
        } else {
            int pos = atomicAdd(&s_skip_cursor, 1);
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

// ============================================================================
// 4c. Neuron-major w2_col layout ([E, K, N/2] FP4 + [E, K/32, N] UE8M0) +
//     ReLU^2-activation-sparse FC2 decode/verify & prefill converters
// ============================================================================

// Transpose MXFP4 experts from row-major [ce, N, K/2] + [ce, N, K/32]
// to neuron-major w2_col [ce, K, N/2] + [ce, K/32, N] (100% bit-exact, 0 extra bytes).
// Grid = ((N/32) * (K/32), ce), Block = 256.
__global__ void nemo_transpose_mxfp4_to_col_kernel(
    const uint8_t* __restrict__ src_data,  // [ce, N, K/2]
    const uint8_t* __restrict__ src_scale, // [ce, N, K/32]
    uint8_t* __restrict__ dst_data,        // [ce, K, N/2]
    uint8_t* __restrict__ dst_scale,       // [ce, K/32, N]
    int N, int K
) {
    int n_tiles = N >> 5;
    int k_tiles = K >> 5;
    int tile_idx = blockIdx.x;
    int e = blockIdx.y;
    int tn = tile_idx / k_tiles;
    int tk = tile_idx - tn * k_tiles;
    if (tn >= n_tiles) return;

    int n0 = tn << 5;
    int k0 = tk << 5;
    int k_half = K >> 1;
    int n_half = N >> 1;
    size_t e_data_off = (size_t)e * (size_t)N * (size_t)k_half;
    size_t e_sc_off   = (size_t)e * (size_t)N * (size_t)k_tiles;

    __shared__ uint8_t s_nib[32][33];
    int tid = threadIdx.x;

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 256;
        int nl = idx >> 4;
        int kb = idx & 15;
        uint8_t b = src_data[e_data_off + (size_t)(n0 + nl) * k_half + (k0 >> 1) + kb];
        s_nib[nl][kb * 2 + 0] = b & 0xFu;
        s_nib[nl][kb * 2 + 1] = b >> 4;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 256;
        int kl = idx >> 4;
        int nb = idx & 15;
        uint8_t out_b = (s_nib[nb * 2 + 0][kl] & 0xFu) | (uint8_t)(s_nib[nb * 2 + 1][kl] << 4);
        dst_data[e_data_off + (size_t)(k0 + kl) * n_half + (n0 >> 1) + nb] = out_b;
    }

    if (tid < 32) {
        dst_scale[e_sc_off + (size_t)tk * N + (n0 + tid)] =
            src_scale[e_sc_off + (size_t)(n0 + tid) * k_tiles + tk];
    }
}

// Exact neuron-major w2_col ([K, N/2] FP4 + [K/32, N] UE8M0) ->
// Blackwell MXFP8 ([N, K] E4M3 + swizzled 128x4 UE8M0) for prefill MoE.
// Vectorized: Block = 128, 1 coalesced uint32_t load/thread (8 nibbles), 1 uint2 store/thread (8 FP8 bytes).
// Grid = ((N/32) * (K/32)), Block = 128.
__global__ void __launch_bounds__(128, 8) nemo_mxfp4_col_to_mxfp8_swizzle_kernel(
    const uint8_t* __restrict__ w_col_fp4,   // [K, N/2]
    const uint8_t* __restrict__ w_col_scale, // [K/32, N]
    uint8_t* __restrict__ dst_fp8,           // [N, K]
    uint8_t* __restrict__ dst_sc_swz,        // swizzled 128x4 UE8M0
    int N, int K, int num_k_tiles
) {
    int k_tiles = K >> 5;
    int tile_idx = blockIdx.x;
    int tn = tile_idx / k_tiles;
    int tk = tile_idx - tn * k_tiles;
    int n0 = tn << 5;
    int k0 = tk << 5;

    __shared__ uint8_t s_fp8[32][33];
    __shared__ uint8_t s_sc[32];
    int tid = threadIdx.x;

    if (tid < 32) {
        uint8_t sc = __ldg(w_col_scale + (size_t)tk * N + (n0 + tid));
        s_sc[tid] = sc;
        dst_sc_swz[nemo_swizzle_ue8m0_idx(n0 + tid, tk, num_k_tiles)] = sc;
    }

    // 32 rows of k x 16 bytes (4 uint32_t) = 128 uint32_t -> 1 coalesced uint32_t load per thread!
    int kl = tid >> 2;
    int nw = tid & 3;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(w_col_fp4 + (size_t)(k0 + kl) * (N >> 1) + (n0 >> 1));
    uint32_t w4 = __ldg(src_u32 + nw);
    int nb = nw << 3;
    s_fp8[nb + 0][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4) & 0xFu);
    s_fp8[nb + 1][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4) >> 4);
    s_fp8[nb + 2][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4 >> 8) & 0xFu);
    s_fp8[nb + 3][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4 >> 8) >> 4);
    s_fp8[nb + 4][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4 >> 16) & 0xFu);
    s_fp8[nb + 5][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4 >> 16) >> 4);
    s_fp8[nb + 6][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4 >> 24) & 0xFu);
    s_fp8[nb + 7][kl] = nemo_fp4_to_fp8_e4m3((uint8_t)(w4 >> 24) >> 4);
    __syncthreads();

    // Write 32x32 FP8 bytes coalesced as 128 uint2 (4 uint2 per row = 32 bytes)
    int nl = tid >> 2;
    int kg8 = tid & 3;
    uint2 out_u2 = make_uint2(0u, 0u);
    if (s_sc[nl] != 0) {
        int c = kg8 << 3;
        out_u2.x = (uint32_t)s_fp8[nl][c + 0] |
                   ((uint32_t)s_fp8[nl][c + 1] << 8) |
                   ((uint32_t)s_fp8[nl][c + 2] << 16) |
                   ((uint32_t)s_fp8[nl][c + 3] << 24);
        out_u2.y = (uint32_t)s_fp8[nl][c + 4] |
                   ((uint32_t)s_fp8[nl][c + 5] << 8) |
                   ((uint32_t)s_fp8[nl][c + 6] << 16) |
                   ((uint32_t)s_fp8[nl][c + 7] << 24);
    }
    reinterpret_cast<uint2*>(dst_fp8 + (size_t)(n0 + nl) * K + k0)[kg8] = out_u2;
}

// Neuron-major w2_col ([K, N/2] FP4 + [K/32, N] UE8M0) -> BF16 [N, K] (rare fallback).
// Grid = ((N/32) * (K/32)), Block = 256.
__global__ void nemo_dequant_mxfp4_col_to_bf16_kernel(
    const uint8_t* __restrict__ w_col_fp4,
    const uint8_t* __restrict__ w_col_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int N, int K
) {
    int k_tiles = K >> 5;
    int tile_idx = blockIdx.x;
    int tn = tile_idx / k_tiles;
    int tk = tile_idx - tn * k_tiles;
    int n0 = tn << 5;
    int k0 = tk << 5;
    int n_half = N >> 1;

    __shared__ uint8_t s_nib[32][33];
    __shared__ float s_sc[32];
    int tid = threadIdx.x;

    if (tid < 32) {
        s_sc[tid] = decode_ue8m0(w_col_scale[(size_t)tk * N + (n0 + tid)]);
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 256;
        int kl = idx >> 4;
        int nb = idx & 15;
        uint8_t b = w_col_fp4[(size_t)(k0 + kl) * n_half + (n0 >> 1) + nb];
        s_nib[nb * 2 + 0][kl] = b & 0xFu;
        s_nib[nb * 2 + 1][kl] = b >> 4;
    }
    __syncthreads();

    int nl = tid >> 3;
    int kg4 = tid & 7;
    float sc = s_sc[nl];
    int c = kg4 << 2;
    __nv_bfloat16* dst_row = dst_bf16 + (size_t)(n0 + nl) * K + k0 + c;
    if (sc == 0.0f) {
        dst_row[0] = __float2bfloat16(0.0f);
        dst_row[1] = __float2bfloat16(0.0f);
        dst_row[2] = __float2bfloat16(0.0f);
        dst_row[3] = __float2bfloat16(0.0f);
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t nib = s_nib[nl][c + j];
            float2 f = nemo_fp4x2_to_float2(nib);
            dst_row[j] = __float2bfloat16(f.x * sc);
        }
    }
}

// ReLU^2-activation-sparse FC2 (w2_col) for decode & verify (N=768, K=4096):
// Skips ~82% of neurons where h_mid[ts, k] == 0.0f!
__device__ __forceinline__ uint16_t nemo_ld_cs_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t nemo_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// 4x-ILP ReLU^2-activation-sparse FC2 (w2_col, D_TILE=256, N=768, K=4096):
// Grid = (3 * split_k, T * TOPK), Block = 128 (4 warps).
// Each warp owns 256 outputs (8 outputs/lane = 1 coalesced 128B ld.global.cs.u32 load per active k).
// Unrolls while(mask) by 4 to issue 4 independent 128B streaming loads before unpack/FMA.
// When DETERMINISTIC_SLOTS=true, writes directly to [T, TOPK * split_k, 768] with zero atomics
// and zero cudaMemsetAsync, followed by fused deterministic reduction + RMSNorm.
template<bool DETERMINISTIC_SLOTS>
__global__ void __launch_bounds__(128, 6) nemo_mxfp4_moe_w2_col_sparse_k4096_kernel(
    const __nv_bfloat16* __restrict__ h_mid,      // [T, TOPK, 4096]
    const int32_t* __restrict__ topk_ids,         // [T, TOPK]
    const float* __restrict__ topk_weights,       // [T, TOPK]
    const int32_t* __restrict__ sorted_ts,        // optional [T*TOPK] expert-grouped CTA order for L2 locality
    const uint8_t* __restrict__ w2_col_fp4,       // [E, 4096, 384]
    const uint8_t* __restrict__ w2_col_scale,     // [E, 128, 768]
    float* __restrict__ accum_f32,                // [T, 768] or [T, TOPK * split_k, 768]
    int T, int TOPK, int split_k, float act_thresh
) {
    int ts = sorted_ts ? sorted_ts[blockIdx.y] : (int)blockIdx.y;
    int t = ts / TOPK;
    if (t >= T) return;

    int bx = blockIdx.x;
    int nt = bx % 3;
    int sk = bx / 3;
    int n_base = nt << 8; // 0, 256, 512

    int tid = threadIdx.x;
    int e = topk_ids[ts];
    if (e < 0) {
        if constexpr (DETERMINISTIC_SLOTS) {
            float* dst = accum_f32 + ((int64_t)ts * split_k + sk) * 768 + n_base;
            dst[tid] = 0.0f;
            dst[tid + 128] = 0.0f;
        }
        return;
    }

    int wid = tid >> 5;
    int lane = tid & 31;

    int grp_per_sk = 128 / split_k;
    int grp_start = sk * grp_per_sk;
    int grp_end = grp_start + grp_per_sk;

    const __nv_bfloat16* h_row = h_mid + (int64_t)ts * 4096;
    const uint32_t* w_e = reinterpret_cast<const uint32_t*>(w2_col_fp4 + (size_t)e * (4096 * 384)) + (nt << 5) + lane;
    const uint2* s_e = reinterpret_cast<const uint2*>(w2_col_scale + (size_t)e * (128 * 768)) + (nt << 5) + lane;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int k_grp = grp_start + wid; k_grp < grp_end; k_grp += 4) {
        float hv = __bfloat162float(__ldg(h_row + (k_grp << 5) + lane));
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, hv > act_thresh);
        if (mask == 0u) continue;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        int k_base = k_grp << 5;
        while (mask) {
            int j0 = __ffs(mask) - 1; mask &= (mask - 1u);
            uint32_t w0 = nemo_ld_cs_u32(w_e + (int64_t)(k_base + j0) * 96);
            float hk0 = __shfl_sync(0xFFFFFFFFu, hv, j0);

            int j1 = -1, j2 = -1, j3 = -1;
            uint32_t w1 = 0u, w2 = 0u, w3 = 0u;
            float hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
            if (mask) {
                j1 = __ffs(mask) - 1; mask &= (mask - 1u);
                w1 = nemo_ld_cs_u32(w_e + (int64_t)(k_base + j1) * 96);
                hk1 = __shfl_sync(0xFFFFFFFFu, hv, j1);
            }
            if (mask) {
                j2 = __ffs(mask) - 1; mask &= (mask - 1u);
                w2 = nemo_ld_cs_u32(w_e + (int64_t)(k_base + j2) * 96);
                hk2 = __shfl_sync(0xFFFFFFFFu, hv, j2);
            }
            if (mask) {
                j3 = __ffs(mask) - 1; mask &= (mask - 1u);
                w3 = nemo_ld_cs_u32(w_e + (int64_t)(k_base + j3) * 96);
                hk3 = __shfl_sync(0xFFFFFFFFu, hv, j3);
            }

            {
                float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w0));
                float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w0 >> 8));
                float2 f2 = nemo_fp4x2_to_float2((uint8_t)(w0 >> 16));
                float2 f3 = nemo_fp4x2_to_float2((uint8_t)(w0 >> 24));
                g0 = fmaf(hk0, f0.x, g0); g1 = fmaf(hk0, f0.y, g1);
                g2 = fmaf(hk0, f1.x, g2); g3 = fmaf(hk0, f1.y, g3);
                g4 = fmaf(hk0, f2.x, g4); g5 = fmaf(hk0, f2.y, g5);
                g6 = fmaf(hk0, f3.x, g6); g7 = fmaf(hk0, f3.y, g7);
            }
            if (j1 >= 0) {
                float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w1));
                float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w1 >> 8));
                float2 f2 = nemo_fp4x2_to_float2((uint8_t)(w1 >> 16));
                float2 f3 = nemo_fp4x2_to_float2((uint8_t)(w1 >> 24));
                g0 = fmaf(hk1, f0.x, g0); g1 = fmaf(hk1, f0.y, g1);
                g2 = fmaf(hk1, f1.x, g2); g3 = fmaf(hk1, f1.y, g3);
                g4 = fmaf(hk1, f2.x, g4); g5 = fmaf(hk1, f2.y, g5);
                g6 = fmaf(hk1, f3.x, g6); g7 = fmaf(hk1, f3.y, g7);
            }
            if (j2 >= 0) {
                float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w2));
                float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w2 >> 8));
                float2 f2 = nemo_fp4x2_to_float2((uint8_t)(w2 >> 16));
                float2 f3 = nemo_fp4x2_to_float2((uint8_t)(w2 >> 24));
                g0 = fmaf(hk2, f0.x, g0); g1 = fmaf(hk2, f0.y, g1);
                g2 = fmaf(hk2, f1.x, g2); g3 = fmaf(hk2, f1.y, g3);
                g4 = fmaf(hk2, f2.x, g4); g5 = fmaf(hk2, f2.y, g5);
                g6 = fmaf(hk2, f3.x, g6); g7 = fmaf(hk2, f3.y, g7);
            }
            if (j3 >= 0) {
                float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w3));
                float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w3 >> 8));
                float2 f2 = nemo_fp4x2_to_float2((uint8_t)(w3 >> 16));
                float2 f3 = nemo_fp4x2_to_float2((uint8_t)(w3 >> 24));
                g0 = fmaf(hk3, f0.x, g0); g1 = fmaf(hk3, f0.y, g1);
                g2 = fmaf(hk3, f1.x, g2); g3 = fmaf(hk3, f1.y, g3);
                g4 = fmaf(hk3, f2.x, g4); g5 = fmaf(hk3, f2.y, g5);
                g6 = fmaf(hk3, f3.x, g6); g7 = fmaf(hk3, f3.y, g7);
            }
        }

        uint2 sc8 = __ldg(s_e + (int64_t)k_grp * 96);
        a0 = fmaf(g0, decode_ue8m0((uint8_t)(sc8.x)),       a0);
        a1 = fmaf(g1, decode_ue8m0((uint8_t)(sc8.x >> 8)),  a1);
        a2 = fmaf(g2, decode_ue8m0((uint8_t)(sc8.x >> 16)), a2);
        a3 = fmaf(g3, decode_ue8m0((uint8_t)(sc8.x >> 24)), a3);
        a4 = fmaf(g4, decode_ue8m0((uint8_t)(sc8.y)),       a4);
        a5 = fmaf(g5, decode_ue8m0((uint8_t)(sc8.y >> 8)),  a5);
        a6 = fmaf(g6, decode_ue8m0((uint8_t)(sc8.y >> 16)), a6);
        a7 = fmaf(g7, decode_ue8m0((uint8_t)(sc8.y >> 24)), a7);
    }

    __shared__ float s_red[4][256];
    int o_lane = lane << 3;
    s_red[wid][o_lane + 0] = a0; s_red[wid][o_lane + 1] = a1;
    s_red[wid][o_lane + 2] = a2; s_red[wid][o_lane + 3] = a3;
    s_red[wid][o_lane + 4] = a4; s_red[wid][o_lane + 5] = a5;
    s_red[wid][o_lane + 6] = a6; s_red[wid][o_lane + 7] = a7;
    __syncthreads();

    float rw = topk_weights[ts];
    if constexpr (DETERMINISTIC_SLOTS) {
        float* dst = accum_f32 + ((int64_t)ts * split_k + sk) * 768 + n_base;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int o = tid + i * 128;
            float sum = s_red[0][o] + s_red[1][o] + s_red[2][o] + s_red[3][o];
            dst[o] = rw * sum;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int o = tid + i * 128;
            float sum = s_red[0][o] + s_red[1][o] + s_red[2][o] + s_red[3][o];
            if (sum != 0.0f) {
                atomicAdd(&accum_f32[(int64_t)t * 768 + n_base + o], rw * sum);
            }
        }
    }
}

// Deterministic per-slot reduction + optional RMSNorm for N=768 (3 elements/thread, 256 threads/CTA).
// Sums partial slots [T, num_slots, 768] in fixed 0..num_slots-1 order with zero atomicAdd contention.
__global__ void __launch_bounds__(256, 4) nemo_f32_slots_reduce_rmsnorm_bf16_kernel(
    const float* __restrict__ src,         // [T, num_slots, 768] FP32
    const __nv_bfloat16* __restrict__ w,   // optional [768] BF16 (nullptr -> plain FP32->BF16)
    __nv_bfloat16* __restrict__ dst,       // [T, 768] BF16
    int T, int num_slots, float eps
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* base = src + (int64_t)row * num_slots * 768;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    for (int s = 0; s < num_slots; ++s) {
        const float* p = base + (int64_t)s * 768;
        v0 += p[tid];
        v1 += p[tid + 256];
        v2 += p[tid + 512];
    }
    __nv_bfloat16* d_out = dst + (int64_t)row * 768;
    if (w == nullptr) {
        d_out[tid]       = __float2bfloat16(v0);
        d_out[tid + 256] = __float2bfloat16(v1);
        d_out[tid + 512] = __float2bfloat16(v2);
        return;
    }
    float sum_sq = fmaf(v0, v0, fmaf(v1, v1, v2 * v2));
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / 768.0f + eps);
    }
    __syncthreads();
    float inv = s_w[0];
    d_out[tid]       = __float2bfloat16(v0 * inv * __bfloat162float(w[tid]));
    d_out[tid + 256] = __float2bfloat16(v1 * inv * __bfloat162float(w[tid + 256]));
    d_out[tid + 512] = __float2bfloat16(v2 * inv * __bfloat162float(w[tid + 512]));
}

// 4x-ILP Persistent Unique-expert ReLU^2-activation-sparse FC2 (w2_col, D_TILE=128, N=768, K=4096):
// Processes tokens sharing expert e in pairs so w2_col_fp4/scale load once for union(mask0, mask1).
// Persistent 1D grid eliminates wave tails and skips duplicate sort_idx slots in 2 cycles.
__global__ void __launch_bounds__(128, 8) nemo_mxfp4_moe_w2_col_unique_sparse_k4096_kernel(
    const __nv_bfloat16* __restrict__ h_mid,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_ts,
    const uint8_t* __restrict__ w2_col_fp4,
    const uint8_t* __restrict__ w2_col_scale,
    float* __restrict__ accum_f32,
    int T, int TOPK
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int o_lane = lane << 2;

    int total_slots = T * TOPK;
    int total_tasks = total_slots * 6;

    __shared__ float s_red[4][128];

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        int sort_idx = task / 6;
        int nt = task - sort_idx * 6;

        int ts_first = sorted_ts[sort_idx];
        int e = topk_ids[ts_first];
        if (e < 0) continue;
        int start = expert_offsets[e];
        if (sort_idx != start) continue;
        int cnt = expert_counts[e];
        if (cnt <= 0) continue;

        int n_base = nt << 7;
        const uint16_t* w_e = reinterpret_cast<const uint16_t*>(w2_col_fp4 + (size_t)e * (4096 * 384)) + (nt << 5) + lane;
        const uint32_t* s_e = reinterpret_cast<const uint32_t*>(w2_col_scale + (size_t)e * (128 * 768)) + (nt << 5) + lane;

        for (int base = 0; base < cnt; base += 2) {
            if (base + 1 == cnt) {
                int ts0 = sorted_ts[start + base];
                const __nv_bfloat16* h_row0 = h_mid + (int64_t)ts0 * 4096;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                for (int k_grp = wid; k_grp < 128; k_grp += 4) {
                    float hv = __bfloat162float(__ldg(h_row0 + (k_grp << 5) + lane));
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, hv != 0.0f);
                    if (mask == 0u) continue;
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    int k_base = k_grp << 5;
                    while (mask) {
                        int j0 = __ffs(mask) - 1; mask &= (mask - 1u);
                        uint16_t w0 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j0) * 192);
                        float hk0 = __shfl_sync(0xFFFFFFFFu, hv, j0);

                        int j1 = -1, j2 = -1, j3 = -1;
                        uint16_t w1 = 0u, w2 = 0u, w3 = 0u;
                        float hk1 = 0.0f, hk2 = 0.0f, hk3 = 0.0f;
                        if (mask) {
                            j1 = __ffs(mask) - 1; mask &= (mask - 1u);
                            w1 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j1) * 192);
                            hk1 = __shfl_sync(0xFFFFFFFFu, hv, j1);
                        }
                        if (mask) {
                            j2 = __ffs(mask) - 1; mask &= (mask - 1u);
                            w2 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j2) * 192);
                            hk2 = __shfl_sync(0xFFFFFFFFu, hv, j2);
                        }
                        if (mask) {
                            j3 = __ffs(mask) - 1; mask &= (mask - 1u);
                            w3 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j3) * 192);
                            hk3 = __shfl_sync(0xFFFFFFFFu, hv, j3);
                        }

                        {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w0));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w0 >> 8));
                            g0 = fmaf(hk0, f0.x, g0); g1 = fmaf(hk0, f0.y, g1);
                            g2 = fmaf(hk0, f1.x, g2); g3 = fmaf(hk0, f1.y, g3);
                        }
                        if (j1 >= 0) {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w1));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w1 >> 8));
                            g0 = fmaf(hk1, f0.x, g0); g1 = fmaf(hk1, f0.y, g1);
                            g2 = fmaf(hk1, f1.x, g2); g3 = fmaf(hk1, f1.y, g3);
                        }
                        if (j2 >= 0) {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w2));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w2 >> 8));
                            g0 = fmaf(hk2, f0.x, g0); g1 = fmaf(hk2, f0.y, g1);
                            g2 = fmaf(hk2, f1.x, g2); g3 = fmaf(hk2, f1.y, g3);
                        }
                        if (j3 >= 0) {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w3));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w3 >> 8));
                            g0 = fmaf(hk3, f0.x, g0); g1 = fmaf(hk3, f0.y, g1);
                            g2 = fmaf(hk3, f1.x, g2); g3 = fmaf(hk3, f1.y, g3);
                        }
                    }
                    uint32_t sc4 = nemo_ld_cs_u32(s_e + (int64_t)k_grp * 192);
                    a0 = fmaf(g0, decode_ue8m0((uint8_t)(sc4)),       a0);
                    a1 = fmaf(g1, decode_ue8m0((uint8_t)(sc4 >> 8)),  a1);
                    a2 = fmaf(g2, decode_ue8m0((uint8_t)(sc4 >> 16)), a2);
                    a3 = fmaf(g3, decode_ue8m0((uint8_t)(sc4 >> 24)), a3);
                }
                s_red[wid][o_lane + 0] = a0;
                s_red[wid][o_lane + 1] = a1;
                s_red[wid][o_lane + 2] = a2;
                s_red[wid][o_lane + 3] = a3;
                __syncthreads();
                float rw0 = topk_weights[ts0];
                int t0 = ts0 / TOPK;
                float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
                if (sum != 0.0f) atomicAdd(&accum_f32[(int64_t)t0 * 768 + n_base + tid], rw0 * sum);
                __syncthreads();
            } else {
                int ts0 = sorted_ts[start + base];
                int ts1 = sorted_ts[start + base + 1];
                const __nv_bfloat16* h_row0 = h_mid + (int64_t)ts0 * 4096;
                const __nv_bfloat16* h_row1 = h_mid + (int64_t)ts1 * 4096;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

                for (int k_grp = wid; k_grp < 128; k_grp += 4) {
                    float hv0 = __bfloat162float(__ldg(h_row0 + (k_grp << 5) + lane));
                    float hv1 = __bfloat162float(__ldg(h_row1 + (k_grp << 5) + lane));
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, (hv0 != 0.0f) | (hv1 != 0.0f));
                    if (mask == 0u) continue;
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    int k_base = k_grp << 5;
                    while (mask) {
                        int j0 = __ffs(mask) - 1; mask &= (mask - 1u);
                        uint16_t w0 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j0) * 192);
                        float hk00 = __shfl_sync(0xFFFFFFFFu, hv0, j0);
                        float hk10 = __shfl_sync(0xFFFFFFFFu, hv1, j0);

                        int j1 = -1, j2 = -1, j3 = -1;
                        uint16_t w1 = 0u, w2 = 0u, w3 = 0u;
                        float hk01 = 0.0f, hk11 = 0.0f;
                        float hk02 = 0.0f, hk12 = 0.0f;
                        float hk03 = 0.0f, hk13 = 0.0f;
                        if (mask) {
                            j1 = __ffs(mask) - 1; mask &= (mask - 1u);
                            w1 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j1) * 192);
                            hk01 = __shfl_sync(0xFFFFFFFFu, hv0, j1);
                            hk11 = __shfl_sync(0xFFFFFFFFu, hv1, j1);
                        }
                        if (mask) {
                            j2 = __ffs(mask) - 1; mask &= (mask - 1u);
                            w2 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j2) * 192);
                            hk02 = __shfl_sync(0xFFFFFFFFu, hv0, j2);
                            hk12 = __shfl_sync(0xFFFFFFFFu, hv1, j2);
                        }
                        if (mask) {
                            j3 = __ffs(mask) - 1; mask &= (mask - 1u);
                            w3 = nemo_ld_cs_u16(w_e + (int64_t)(k_base + j3) * 192);
                            hk03 = __shfl_sync(0xFFFFFFFFu, hv0, j3);
                            hk13 = __shfl_sync(0xFFFFFFFFu, hv1, j3);
                        }

                        {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w0));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w0 >> 8));
                            g0 = fmaf(hk00, f0.x, g0); g1 = fmaf(hk00, f0.y, g1);
                            g2 = fmaf(hk00, f1.x, g2); g3 = fmaf(hk00, f1.y, g3);
                            p0 = fmaf(hk10, f0.x, p0); p1 = fmaf(hk10, f0.y, p1);
                            p2 = fmaf(hk10, f1.x, p2); p3 = fmaf(hk10, f1.y, p3);
                        }
                        if (j1 >= 0) {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w1));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w1 >> 8));
                            g0 = fmaf(hk01, f0.x, g0); g1 = fmaf(hk01, f0.y, g1);
                            g2 = fmaf(hk01, f1.x, g2); g3 = fmaf(hk01, f1.y, g3);
                            p0 = fmaf(hk11, f0.x, p0); p1 = fmaf(hk11, f0.y, p1);
                            p2 = fmaf(hk11, f1.x, p2); p3 = fmaf(hk11, f1.y, p3);
                        }
                        if (j2 >= 0) {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w2));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w2 >> 8));
                            g0 = fmaf(hk02, f0.x, g0); g1 = fmaf(hk02, f0.y, g1);
                            g2 = fmaf(hk02, f1.x, g2); g3 = fmaf(hk02, f1.y, g3);
                            p0 = fmaf(hk12, f0.x, p0); p1 = fmaf(hk12, f0.y, p1);
                            p2 = fmaf(hk12, f1.x, p2); p3 = fmaf(hk12, f1.y, p3);
                        }
                        if (j3 >= 0) {
                            float2 f0 = nemo_fp4x2_to_float2((uint8_t)(w3));
                            float2 f1 = nemo_fp4x2_to_float2((uint8_t)(w3 >> 8));
                            g0 = fmaf(hk03, f0.x, g0); g1 = fmaf(hk03, f0.y, g1);
                            g2 = fmaf(hk03, f1.x, g2); g3 = fmaf(hk03, f1.y, g3);
                            p0 = fmaf(hk13, f0.x, p0); p1 = fmaf(hk13, f0.y, p1);
                            p2 = fmaf(hk13, f1.x, p2); p3 = fmaf(hk13, f1.y, p3);
                        }
                    }
                    uint32_t sc4 = nemo_ld_cs_u32(s_e + (int64_t)k_grp * 192);
                    float sf0 = decode_ue8m0((uint8_t)(sc4));
                    float sf1 = decode_ue8m0((uint8_t)(sc4 >> 8));
                    float sf2 = decode_ue8m0((uint8_t)(sc4 >> 16));
                    float sf3 = decode_ue8m0((uint8_t)(sc4 >> 24));
                    a0 = fmaf(g0, sf0, a0); a1 = fmaf(g1, sf1, a1);
                    a2 = fmaf(g2, sf2, a2); a3 = fmaf(g3, sf3, a3);
                    b0 = fmaf(p0, sf0, b0); b1 = fmaf(p1, sf1, b1);
                    b2 = fmaf(p2, sf2, b2); b3 = fmaf(p3, sf3, b3);
                }
                s_red[wid][o_lane + 0] = a0;
                s_red[wid][o_lane + 1] = a1;
                s_red[wid][o_lane + 2] = a2;
                s_red[wid][o_lane + 3] = a3;
                __syncthreads();
                float rw0 = topk_weights[ts0];
                int t0 = ts0 / TOPK;
                float sum0 = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
                if (sum0 != 0.0f) atomicAdd(&accum_f32[(int64_t)t0 * 768 + n_base + tid], rw0 * sum0);
                __syncthreads();
                s_red[wid][o_lane + 0] = b0;
                s_red[wid][o_lane + 1] = b1;
                s_red[wid][o_lane + 2] = b2;
                s_red[wid][o_lane + 3] = b3;
                __syncthreads();
                float rw1 = topk_weights[ts1];
                int t1 = ts1 / TOPK;
                float sum1 = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
                if (sum1 != 0.0f) atomicAdd(&accum_f32[(int64_t)t1 * 768 + n_base + tid], rw1 * sum1);
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 4d. Native Blackwell sm_120a/sm_121a mxf8f6f4 (MXFP8 act x MXFP4 weight)
//     Fused Grouped MoE Prefill (zero w_fp4->w_fp8 conversion, zero CPU sync!)
// ============================================================================

__device__ __forceinline__ uint32_t nemo_unpack4_e2m1_sh2(uint16_t p) {
    // Expand four packed E2M1 nibbles into four bytes (bits 2..5 each) using PRMT.
    uint32_t q = __byte_perm((uint32_t)p, 0u, 0x4140u);
    return ((q & 0x000F000Fu) | ((q & 0x00F000F0u) << 4)) << 2;
}

template<int BID>
__device__ __forceinline__ void nemo_mma_m16n8k32_fp8_fp4(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%12, 0}, %11, {%12, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BID));
}

// Quantize BF16 [T, 768] -> contiguous MXFP8 [T, 768] E4M3 + [T, 24] UE8M0 (once per layer!)
// Grid = (T), Block = 256 (8 warps, each warp quantizes 3 blocks of 32 = 96 elems)
__global__ void __launch_bounds__(256, 4) nemo_quantize_bf16_to_mxfp8_plain_k768_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int wid = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31;  // 0..31
    const __nv_bfloat16* srow = src + (size_t)t * 768;
    uint8_t* drow = dst_fp8 + (size_t)t * 768;
    uint8_t* sc_row = dst_sc + (size_t)t * 24;

    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        int blk = wid + iter * 8; // 0..23
        float v = __bfloat162float(srow[blk * 32 + lane]);
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        uint8_t ue = 0;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            int exp_u = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFFu) ? 1 : 0);
            if (exp_u < 1) exp_u = 1;
            if (exp_u > 254) exp_u = 254;
            ue = (uint8_t)exp_u;
            inv_s = __uint_as_float((uint32_t)(254 - exp_u) << 23);
        }
        if (lane == 0) sc_row[blk] = ue;
        __nv_fp8_e4m3 q(v * inv_s);
        drow[blk * 32 + lane] = q.__x;
    }
}

// Fused Grouped W1 (MXFP8 act x MXFP4 weight) + clamped ReLU^2 + MXFP8 block-32 quantize!
template<bool IN_F32>
__global__ void __launch_bounds__(128, 4) nemo_moe_reduce_topk_rmsnorm_to_mxfp8_swz_kernel(
    const void* __restrict__ slot_out_raw,      // [T, TOPK, 768] FP32 (IN_F32) or FP16 (!IN_F32)
    const __nv_bfloat16* __restrict__ norm_w,   // [768] BF16
    uint8_t* __restrict__ dst_fp8,              // [T, 768] E4M3FN
    uint8_t* __restrict__ dst_sc_swz,           // swizzled 128x4 UE8M0 (num_k_tiles=6)
    int T, int TOPK, float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    if (t >= T) {
        if (tid < 24) {
            dst_sc_swz[nemo_swizzle_ue8m0_idx(t, tid, 6)] = 0;
        }
        return;
    }
    int wid = tid >> 5;
    int lane = tid & 31;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_sq = 0.0f;
    if (tid < 96) {
        if constexpr (IN_F32) {
            const float* base = reinterpret_cast<const float*>(slot_out_raw) + (size_t)t * (size_t)TOPK * 768;
            for (int k = 0; k < TOPK; ++k) {
                const float4* p = reinterpret_cast<const float4*>(base + (size_t)k * 768 + (size_t)tid * 8);
                float4 v0 = __ldg(&p[0]);
                float4 v1 = __ldg(&p[1]);
                acc[0] += v0.x; acc[1] += v0.y; acc[2] += v0.z; acc[3] += v0.w;
                acc[4] += v1.x; acc[5] += v1.y; acc[6] += v1.z; acc[7] += v1.w;
            }
        } else {
            const __half* base = reinterpret_cast<const __half*>(slot_out_raw) + (size_t)t * (size_t)TOPK * 768;
            for (int k = 0; k < TOPK; ++k) {
                uint4 v = __ldg(&reinterpret_cast<const uint4*>(base + (size_t)k * 768)[tid]);
                const __half2* h = reinterpret_cast<const __half2*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __half22float2(h[j]);
                    acc[2 * j] += f.x;
                    acc[2 * j + 1] += f.y;
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum_sq = fmaf(acc[i], acc[i], sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 768.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_w[0];

    if (tid < 96) {
        uint4 wv = __ldg(&reinterpret_cast<const uint4*>(norm_w)[tid]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float v0 = (acc[2 * j] * inv_rms) * wf.x;
            float v1 = (acc[2 * j + 1] * inv_rms) * wf.y;
            vals[2 * j] = v0;
            vals[2 * j + 1] = v1;
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        // 4 consecutive threads (tid & 3 == 0..3) cover 32 contiguous elements = 1 MXFP8 block!
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint8_t ue = 0;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            int exp_u = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFFu) ? 1 : 0);
            if (exp_u < 1) exp_u = 1;
            if (exp_u > 254) exp_u = 254;
            ue = (uint8_t)exp_u;
            inv_s = __uint_as_float((uint32_t)(254 - exp_u) << 23);
        }
        if ((tid & 3) == 0) {
            dst_sc_swz[nemo_swizzle_ue8m0_idx(t, tid >> 2, 6)] = ue;
        }
        uint32_t lo = (uint32_t)__nv_fp8_e4m3(vals[0] * inv_s).__x
                    | ((uint32_t)__nv_fp8_e4m3(vals[1] * inv_s).__x << 8)
                    | ((uint32_t)__nv_fp8_e4m3(vals[2] * inv_s).__x << 16)
                    | ((uint32_t)__nv_fp8_e4m3(vals[3] * inv_s).__x << 24);
        uint32_t hi = (uint32_t)__nv_fp8_e4m3(vals[4] * inv_s).__x
                    | ((uint32_t)__nv_fp8_e4m3(vals[5] * inv_s).__x << 8)
                    | ((uint32_t)__nv_fp8_e4m3(vals[6] * inv_s).__x << 16)
                    | ((uint32_t)__nv_fp8_e4m3(vals[7] * inv_s).__x << 24);
        reinterpret_cast<uint2*>(dst_fp8 + (size_t)t * 768)[tid] = make_uint2(lo, hi);
    }
}

__device__ __forceinline__ void nemo_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes)
    );
}
__device__ __forceinline__ void nemo_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template<int N>
__device__ __forceinline__ void nemo_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Template BM=32 (128t), BM=128 (256t, BN=128)
// Build compact (expert_id, m0) tile table + 16-expert group offsets on GPU (1 CTA, ~2 us, zero CPU sync!)
// d_group_off[0..32]: d_group_off[g] = starting tile of expert group g*16, d_group_off[32] = total tiles.
__global__ void nemo_moe_build_tiles_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ tile_e,
    int32_t* __restrict__ tile_m0,
    int32_t* __restrict__ d_group_off,
    int E, int BM
) {
    int tid = threadIdx.x; // 0..511
    int wid = tid >> 5;
    int lane = tid & 31;
    int cnt = (tid < E) ? counts[tid] : 0;
    int nt = (cnt + BM - 1) / BM;

    // Warp-level inclusive scan
    int val = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += up;
    }
    __shared__ int s_warp_tot[16];
    if (lane == 31) s_warp_tot[wid] = val;
    __syncthreads();

    if (wid == 0) {
        int wt = (lane < 16) ? s_warp_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += up;
        }
        if (lane < 16) s_warp_tot[lane] = wt;
    }
    __syncthreads();

    int warp_base = (wid > 0) ? s_warp_tot[wid - 1] : 0;
    int base = warp_base + val - nt;
    if ((tid & 15) == 0) d_group_off[tid >> 4] = base;
    if (tid == 511) d_group_off[32] = warp_base + val;
    for (int j = 0; j < nt; ++j) {
        tile_e[base + j] = tid;
        tile_m0[base + j] = j * BM;
    }
}

// Fused TOPK FP32 reduction + RMSNorm -> BF16 [T, 768] (replaces 1.76B atomicAdds + memset + f32_rmsnorm!)
__global__ void __launch_bounds__(128, 4) nemo_moe_reduce_topk_rmsnorm_f32_kernel(
    const float* __restrict__ slot_out,         // [T * TOPK, 768] FP32
    const __nv_bfloat16* __restrict__ norm_w,   // [768] BF16
    __nv_bfloat16* __restrict__ dst,            // [T, 768] BF16
    int T, int TOPK, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127 (0..95 active = 768 / 8)
    int wid = tid >> 5;
    int lane = tid & 31;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_sq = 0.0f;
    if (tid < 96) {
        const float* base = slot_out + (size_t)t * (size_t)TOPK * 768 + tid * 8;
        for (int k = 0; k < TOPK; ++k) {
            float4 v0 = __ldg(reinterpret_cast<const float4*>(base + (size_t)k * 768 + 0));
            float4 v1 = __ldg(reinterpret_cast<const float4*>(base + (size_t)k * 768 + 4));
            acc[0] += v0.x; acc[1] += v0.y; acc[2] += v0.z; acc[3] += v0.w;
            acc[4] += v1.x; acc[5] += v1.y; acc[6] += v1.z; acc[7] += v1.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum_sq = fmaf(acc[i], acc[i], sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 768.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_w[0];

    if (tid < 96) {
        uint4 wv = __ldg(&reinterpret_cast<const uint4*>(norm_w)[tid]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            ob[j] = __floats2bfloat162_rn((acc[2 * j] * inv_rms) * wf.x, (acc[2 * j + 1] * inv_rms) * wf.y);
        }
        reinterpret_cast<uint4*>(dst + (size_t)t * 768)[tid] = ov;
    }
}

// Fused TOPK FP16 reduction + RMSNorm -> BF16 [T, 768] (replaces 1.76B atomicAdds + memset + f32_rmsnorm!)
__global__ void __launch_bounds__(128, 4) nemo_moe_reduce_topk_rmsnorm_f16_kernel(
    const __half* __restrict__ slot_out,        // [T * TOPK, 768] FP16
    const __nv_bfloat16* __restrict__ norm_w,   // [768] BF16
    __nv_bfloat16* __restrict__ dst,            // [T, 768] BF16
    int T, int TOPK, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127 (0..95 active = 768 / 8)
    int wid = tid >> 5;
    int lane = tid & 31;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum_sq = 0.0f;
    if (tid < 96) {
        const __half* base = slot_out + (size_t)t * (size_t)TOPK * 768;
        for (int k = 0; k < TOPK; ++k) {
            uint4 v = __ldg(&reinterpret_cast<const uint4*>(base + (size_t)k * 768)[tid]);
            const __half2* h = reinterpret_cast<const __half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h[j]);
                acc[2 * j] += f.x;
                acc[2 * j + 1] += f.y;
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum_sq = fmaf(acc[i], acc[i], sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 768.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_w[0];

    if (tid < 96) {
        uint4 wv = __ldg(&reinterpret_cast<const uint4*>(norm_w)[tid]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            ob[j] = __floats2bfloat162_rn((acc[2 * j] * inv_rms) * wf.x, (acc[2 * j + 1] * inv_rms) * wf.y);
        }
        reinterpret_cast<uint4*>(dst + (size_t)t * 768)[tid] = ov;
    }
}

// Fused Grouped W1 (MXFP8 act x MXFP4 weight) + clamped ReLU^2 + MXFP8 block-32 quantize!
// True cp.async.cg pipelining + BN=64/128 + L2-resident expert-group range [g_start, g_end).
template<int BM, int BN, int THREADS, int WARP_M_TILES, int A_STRIDE = 64, int W_STRIDE = 48>
__global__ void __launch_bounds__(THREADS, (THREADS >= 512) ? 2 : 3) nemo_mxfp4_moe_w1_mxf8f4_kernel(
    const uint8_t* __restrict__ x_fp8,       // [T, 768]
    const uint8_t* __restrict__ x_sc,        // [T, 24]
    const int32_t* __restrict__ sorted_ts,   // [T*TOPK]
    const int32_t* __restrict__ counts,      // [E]
    const int32_t* __restrict__ offsets,     // [E+1]
    const int32_t* __restrict__ tile_e,      // [num_tiles]
    const int32_t* __restrict__ tile_m0,     // [num_tiles]
    const int32_t* __restrict__ d_group_off, // [33]
    int g_start, int g_end,
    const uint8_t* __restrict__ w1_fp4_all,  // [E, 4096, 384]
    const uint8_t* __restrict__ w1_sc_all,   // [E, 4096, 24]
    uint8_t* __restrict__ h_fp8_out,         // [T*TOPK, 4096]
    uint8_t* __restrict__ h_sc_out,          // [T*TOPK, 128]
    int TOPK, float clamp_scale, float inv_clamp
) {
    int n_tile = blockIdx.x;
    int t_start = d_group_off[g_start];
    int t_end = d_group_off[g_end];
    int n0 = n_tile * BN;

    constexpr int WN_WARPS = BN / 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int wm = wid / WN_WARPS;
    int wn = wid & (WN_WARPS - 1);

    __shared__ __align__(16) uint8_t s_A[2][BM][A_STRIDE];
    __shared__ __align__(16) uint8_t s_Asc[2][BM][4];
    __shared__ __align__(16) uint8_t s_W[2][BN][W_STRIDE];
    __shared__ __align__(16) uint8_t s_Wsc[2][BN][4];
    __shared__ int s_tok[BM];

    for (int tile_idx = t_start + (int)blockIdx.y; tile_idx < t_end; tile_idx += (int)gridDim.y) {
    int e = tile_e[tile_idx];
    int m0 = tile_m0[tile_idx];
    int cnt = counts[e];
    int m_cur = cnt - m0;
    if (m_cur > BM) m_cur = BM;
    int off = offsets[e];

    const uint8_t* w1_e = w1_fp4_all + ((size_t)e * 4096 + n0) * 384;
    const uint8_t* wsc_e = w1_sc_all + ((size_t)e * 4096 + n0) * 24;

    auto load_stage_async = [&](int st, int k0) {
        int kb0 = k0 >> 5;
        constexpr int A_VEC = (BM * 4);
        #pragma unroll
        for (int idx = tid; idx < A_VEC; idx += THREADS) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz_c16 = c16 ^ ((r >> 1) & 3);
            int tok = s_tok[r];
            const void* src = (tok >= 0) ? (const void*)(x_fp8 + (size_t)tok * 768 + k0 + c16 * 16) : (const void*)x_fp8;
            nemo_cp_async_cg_16(&s_A[st][r][swz_c16 * 16], src, tok >= 0);
        }
        constexpr int W_VEC = (BN * 2);
        #pragma unroll
        for (int idx = tid; idx < W_VEC; idx += THREADS) {
            int bn = idx >> 1;
            int half = idx & 1;
            nemo_cp_async_cg_16(&s_W[st][bn][half * 16], w1_e + (size_t)bn * 384 + (k0 >> 1) + half * 16, true);
        }
        nemo_cp_async_commit();
        if (tid < BM) {
            int tok = s_tok[tid];
            *reinterpret_cast<uint16_t*>(&s_Asc[st][tid][0]) = (tok >= 0)
                ? *reinterpret_cast<const uint16_t*>(x_sc + (size_t)tok * 24 + kb0)
                : 0x7f7fu;
        }
        if (tid < BN) {
            *reinterpret_cast<uint16_t*>(&s_Wsc[st][tid][0]) =
                __ldg(reinterpret_cast<const uint16_t*>(wsc_e + (size_t)tid * 24 + kb0));
        }
    };

    if (tid < BM) {
        s_tok[tid] = (tid < m_cur) ? (sorted_ts[off + m0 + tid] / TOPK) : -1;
    }
    __syncthreads();

    float acc[WARP_M_TILES][4][4];
    #pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

    load_stage_async(0, 0);
    nemo_cp_async_wait<0>();
    __syncthreads();

    for (int k_it = 0; k_it < 12; ++k_it) {
        int cur = k_it & 1;
        int nxt = cur ^ 1;
        if (k_it + 1 < 12) {
            load_stage_async(nxt, (k_it + 1) * 64);
        }

        if (wm * (16 * WARP_M_TILES) < m_cur) {
            uint32_t sfa[WARP_M_TILES];
            #pragma unroll
            for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                sfa[mi] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0][0])
                        : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0 + 8][0]) : 0u);
            }
            uint32_t sfb[4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int bn = wn * 32 + nj * 8 + groupID;
                sfb[nj] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Wsc[cur][bn][0]) : 0u;
            }

            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                int kb = b * 32;
                int w_kb = kb >> 1;
                uint32_t b0[4], b1[4];
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int bn = wn * 32 + nj * 8 + groupID;
                    b0[nj] = nemo_unpack4_e2m1_sh2(*reinterpret_cast<const uint16_t*>(&s_W[cur][bn][w_kb + tid_g * 2]));
                    b1[nj] = nemo_unpack4_e2m1_sh2(*reinterpret_cast<const uint16_t*>(&s_W[cur][bn][w_kb + tid_g * 2 + 8]));
                }
                int c16_lo = b * 2;
                int c16_hi = c16_lo + 1;
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                    int ar1 = ar0 + 8;
                    int swz = (ar0 >> 1) & 3;
                    int off_lo = ((c16_lo ^ swz) << 4) + (tid_g << 2);
                    int off_hi = ((c16_hi ^ swz) << 4) + (tid_g << 2);
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar0][off_lo]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar1][off_lo]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar0][off_hi]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar1][off_hi]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        if (b == 0) {
                            nemo_mma_m16n8k32_fp8_fp4<0>(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                                         a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                        } else {
                            nemo_mma_m16n8k32_fp8_fp4<1>(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                                         a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                        }
                    }
                }
            }
        }
        if (k_it + 1 < 12) {
            nemo_cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Epilogue: clamped ReLU^2 + MXFP8 block-32 quantize -> coalesced uint4 stores via s_A[0..1]
    uint8_t* s_out_flat = &s_A[0][0][0];
    int col_base = wn * 32;
    int blk_idx = (n0 + col_base) >> 5;
    #pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = wm * (16 * WARP_M_TILES) + mi * 16 + sub * 8 + groupID;
            int r = m0 + lr;
            float v[8];
            float amax = 0.0f;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                float x0 = acc[mi][nj][sub * 2 + 0];
                float x1 = acc[mi][nj][sub * 2 + 1];
                x0 = nemo_clamped_relu2(x0, clamp_scale, inv_clamp);
                x1 = nemo_clamped_relu2(x1, clamp_scale, inv_clamp);
                v[nj * 2 + 0] = x0;
                v[nj * 2 + 1] = x1;
                amax = fmaxf(amax, fmaxf(x0, x1));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (r < cnt) {
                uint8_t ue = 0;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int exp_u = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFFu) ? 1 : 0);
                    if (exp_u < 1) exp_u = 1;
                    if (exp_u > 254) exp_u = 254;
                    ue = (uint8_t)exp_u;
                    inv_s = __uint_as_float((uint32_t)(254 - exp_u) << 23);
                }
                if (tid_g == 0) h_sc_out[(size_t)(off + r) * 128 + blk_idx] = ue;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    __nv_fp8_e4m3 q0(v[nj * 2 + 0] * inv_s);
                    __nv_fp8_e4m3 q1(v[nj * 2 + 1] * inv_s);
                    *reinterpret_cast<uint16_t*>(s_out_flat + (size_t)lr * BN + col_base + nj * 8 + tid_g * 2) =
                        (uint16_t)q0.__x | ((uint16_t)q1.__x << 8);
                }
            }
        }
    }
    __syncthreads();
    constexpr int C16_PER_ROW = BN >> 4;
    constexpr int OUT_VEC = BM * C16_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < OUT_VEC; idx += THREADS) {
        int lr = idx / C16_PER_ROW;
        int c16 = idx % C16_PER_ROW;
        int r = m0 + lr;
        if (r < cnt) {
            *reinterpret_cast<uint4*>(h_fp8_out + (size_t)(off + r) * 4096 + n0 + c16 * 16) =
                *reinterpret_cast<const uint4*>(s_out_flat + (size_t)lr * BN + c16 * 16);
        }
    }
    __syncthreads();
    }
}

// Fused Grouped W2 (MXFP8 act x MXFP4 weight) -> coalesced non-atomic slot_out [T*TOPK, 768]!
// True cp.async.cg pipelining for s_A + BN=64/128 + L2-resident expert-group range [g_start, g_end).
template<int BM, int BN, int THREADS, int WARP_M_TILES, int W2_COL, int A_STRIDE = 64, int W_STRIDE = (W2_COL ? 34 : 32), bool OUT_F32 = false>
__global__ void __launch_bounds__(THREADS, (THREADS >= 512) ? 2 : 3) nemo_mxfp4_moe_w2_mxf8f4_kernel(
    const uint8_t* __restrict__ h_fp8,        // [T*TOPK, 4096]
    const uint8_t* __restrict__ h_sc,         // [T*TOPK, 128]
    const int32_t* __restrict__ sorted_ts,    // [T*TOPK]
    const float* __restrict__ topk_weights,   // [T*TOPK]
    const int32_t* __restrict__ counts,       // [E]
    const int32_t* __restrict__ offsets,      // [E+1]
    const int32_t* __restrict__ tile_e,       // [num_tiles]
    const int32_t* __restrict__ tile_m0,      // [num_tiles]
    const int32_t* __restrict__ d_group_off,  // [33]
    int g_start, int g_end,
    const uint8_t* __restrict__ w2_fp4_all,   // w2_col: [E, 4096, 384] | w2_row: [E, 768, 2048]
    const uint8_t* __restrict__ w2_sc_all,    // w2_col: [E, 128, 768]  | w2_row: [E, 768, 128]
    void* __restrict__ slot_out_raw           // [T*TOPK, 768] FP32 (OUT_F32) or FP16 (!OUT_F32)
) {
    int n_tile = blockIdx.x;
    int t_start = d_group_off[g_start];
    int t_end = d_group_off[g_end];
    int n0 = n_tile * BN;

    constexpr int WN_WARPS = BN / 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int wm = wid / WN_WARPS;
    int wn = wid & (WN_WARPS - 1);

    __shared__ __align__(16) uint8_t s_A[2][BM][A_STRIDE];
    __shared__ __align__(16) uint8_t s_Asc[2][BM][4];
    __shared__ __align__(16) uint8_t s_W[W2_COL ? 1 : 2][BN][W_STRIDE];
    __shared__ __align__(16) uint8_t s_Wraw[2][64][W2_COL ? (BN >> 1) : 1];
    __shared__ __align__(16) uint8_t s_Wsc[2][BN][4];

    for (int tile_idx = t_start + (int)blockIdx.y; tile_idx < t_end; tile_idx += (int)gridDim.y) {
    int e = tile_e[tile_idx];
    int m0 = tile_m0[tile_idx];
    int cnt = counts[e];
    int m_cur = cnt - m0;
    if (m_cur > BM) m_cur = BM;
    int off = offsets[e];

    const uint8_t* w2_e = W2_COL
        ? (w2_fp4_all + (size_t)e * 4096 * 384 + (n0 >> 1))
        : (w2_fp4_all + ((size_t)e * 768 + n0) * 2048);
    const uint8_t* sc_e = W2_COL
        ? (w2_sc_all + (size_t)e * 128 * 768 + n0)
        : (w2_sc_all + ((size_t)e * 768 + n0) * 128);

    auto load_stage_async = [&](int st, int k0) {
        int kb0 = k0 >> 5;
        constexpr int A_VEC = (BM * 4);
        #pragma unroll
        for (int idx = tid; idx < A_VEC; idx += THREADS) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz_c16 = c16 ^ ((r >> 1) & 3);
            const void* src = (r < m_cur) ? (const void*)(h_fp8 + (size_t)(off + m0 + r) * 4096 + k0 + c16 * 16) : (const void*)h_fp8;
            nemo_cp_async_cg_16(&s_A[st][r][swz_c16 * 16], src, r < m_cur);
        }
        if constexpr (!W2_COL) {
            constexpr int W_VEC = (BN * 2);
            #pragma unroll
            for (int idx = tid; idx < W_VEC; idx += THREADS) {
                int bn = idx >> 1;
                int half = idx & 1;
                nemo_cp_async_cg_16(&s_W[st][bn][half * 16], w2_e + (size_t)bn * 2048 + (k0 >> 1) + half * 16, true);
            }
        } else {
            constexpr int ROW_VECS = BN >> 5;
            constexpr int WRAW_VEC = 64 * ROW_VECS;
            #pragma unroll
            for (int idx = tid; idx < WRAW_VEC; idx += THREADS) {
                int r = idx / ROW_VECS;
                int c16 = idx % ROW_VECS;
                nemo_cp_async_cg_16(&s_Wraw[st][r][c16 * 16], w2_e + (size_t)(k0 + r) * 384 + c16 * 16, true);
            }
        }
        nemo_cp_async_commit();
        if (tid < BM) {
            *reinterpret_cast<uint16_t*>(&s_Asc[st][tid][0]) = (tid < m_cur)
                ? *reinterpret_cast<const uint16_t*>(h_sc + (size_t)(off + m0 + tid) * 128 + kb0)
                : 0x7f7fu;
        }
        if constexpr (W2_COL) {
            constexpr int TOTAL_SC = 2 * BN;
            #pragma unroll
            for (int idx = tid; idx < TOTAL_SC; idx += THREADS) {
                int b = idx / BN;
                int bn = idx % BN;
                s_Wsc[st][bn][b] = __ldg(sc_e + (size_t)(kb0 + b) * 768 + bn);
            }
        } else {
            if (tid < BN) {
                *reinterpret_cast<uint16_t*>(&s_Wsc[st][tid][0]) =
                    __ldg(reinterpret_cast<const uint16_t*>(sc_e + (size_t)tid * 128 + kb0));
            }
        }
    };

    auto unpack_w2_col_smem = [&](int st) {
        if constexpr (W2_COL) {
            constexpr int NC_PER_KP = BN >> 3;
            constexpr int TOTAL_W = 32 * NC_PER_KP;
            #pragma unroll
            for (int idx = tid; idx < TOTAL_W; idx += THREADS) {
                int kp = idx / NC_PER_KP;
                int nc = idx % NC_PER_KP;
                uint32_t v_even = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][kp * 2 + 0][nc * 4]);
                uint32_t v_odd  = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][kp * 2 + 1][nc * 4]);
                int bn_base = nc * 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t be = (uint8_t)(v_even >> (j * 8));
                    uint8_t bo = (uint8_t)(v_odd  >> (j * 8));
                    s_W[0][bn_base + j * 2 + 0][kp] = (be & 0xFu) | ((bo & 0xFu) << 4);
                    s_W[0][bn_base + j * 2 + 1][kp] = (be >> 4)   | (bo & 0xF0u);
                }
            }
            __syncthreads();
        }
    };

    float acc[WARP_M_TILES][4][4];
    #pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

    load_stage_async(0, 0);
    nemo_cp_async_wait<0>();
    __syncthreads();

    for (int k_it = 0; k_it < 64; ++k_it) {
        int cur = k_it & 1;
        int nxt = cur ^ 1;
        if (k_it + 1 < 64) {
            load_stage_async(nxt, (k_it + 1) * 64);
        }
        unpack_w2_col_smem(cur);

        if (wm * (16 * WARP_M_TILES) < m_cur) {
            uint32_t sfa[WARP_M_TILES];
            #pragma unroll
            for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                sfa[mi] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0][0])
                        : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0 + 8][0]) : 0u);
            }
            uint32_t sfb[4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int bn = wn * 32 + nj * 8 + groupID;
                sfb[nj] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Wsc[cur][bn][0]) : 0u;
            }

            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                int kb = b * 32;
                int w_kb = kb >> 1;
                uint32_t b0[4], b1[4];
                int w_st = W2_COL ? 0 : cur;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int bn = wn * 32 + nj * 8 + groupID;
                    b0[nj] = nemo_unpack4_e2m1_sh2(*reinterpret_cast<const uint16_t*>(&s_W[w_st][bn][w_kb + tid_g * 2]));
                    b1[nj] = nemo_unpack4_e2m1_sh2(*reinterpret_cast<const uint16_t*>(&s_W[w_st][bn][w_kb + tid_g * 2 + 8]));
                }
                int c16_lo = b * 2;
                int c16_hi = c16_lo + 1;
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                    int ar1 = ar0 + 8;
                    int swz = (ar0 >> 1) & 3;
                    int off_lo = ((c16_lo ^ swz) << 4) + (tid_g << 2);
                    int off_hi = ((c16_hi ^ swz) << 4) + (tid_g << 2);
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar0][off_lo]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar1][off_lo]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar0][off_hi]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][ar1][off_hi]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        if (b == 0) {
                            nemo_mma_m16n8k32_fp8_fp4<0>(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                                         a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                        } else {
                            nemo_mma_m16n8k32_fp8_fp4<1>(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                                         a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                        }
                    }
                }
            }
        }
        if (k_it + 1 < 64) {
            nemo_cp_async_wait<0>();
        }
        __syncthreads();
    }

    // Epilogue: non-atomic weighted store to slot_out (exact FP32 for T<=4096, coalesced FP16 for T>4096)
    if constexpr (OUT_F32) {
        float* slot_out_f32 = reinterpret_cast<float*>(slot_out_raw);
        #pragma unroll
        for (int mi = 0; mi < WARP_M_TILES; ++mi) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int lr = wm * (16 * WARP_M_TILES) + mi * 16 + sub * 8 + groupID;
                if (lr < m_cur) {
                    int ts = sorted_ts[off + m0 + lr];
                    float w = topk_weights[ts];
                    float* dst = slot_out_f32 + (size_t)ts * 768 + n0 + wn * 32;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        *reinterpret_cast<float2*>(&dst[nj * 8 + tid_g * 2]) =
                            make_float2(acc[mi][nj][sub * 2 + 0] * w, acc[mi][nj][sub * 2 + 1] * w);
                    }
                }
            }
        }
    } else if constexpr (BN >= 128) {
        __half* slot_out_f16 = reinterpret_cast<__half*>(slot_out_raw);
        __half (*s_out)[BN] = reinterpret_cast<__half (*)[BN]>(&s_A[0][0][0]);
        // s_A has 2 * BM * 64 bytes = PASS_ROWS rows x BN FP16s.
        constexpr int PASS_ROWS = (BM * 64) / BN;
        constexpr int WM_PASSES = BM / PASS_ROWS;
        constexpr int ROWS_PER_WM = 16 * WARP_M_TILES;
        constexpr int COLS_U4 = BN / 8;
        if constexpr (PASS_ROWS < ROWS_PER_WM) {
            // BM=32, WARP_M_TILES=2: 1 M-warp (wm==0) owns 32 rows; split by mi in {0, 1} (16 rows/pass)
            for (int p = 0; p < WM_PASSES; ++p) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int local_r = sub * 8 + groupID;
                    int lr = p * PASS_ROWS + local_r;
                    if (lr < m_cur) {
                        int ts = sorted_ts[off + m0 + lr];
                        float w = topk_weights[ts];
                        int col_base = wn * 32;
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            *reinterpret_cast<__half2*>(&s_out[local_r][col_base + nj * 8 + tid_g * 2]) =
                                __floats2half2_rn(acc[p][nj][sub * 2 + 0] * w, acc[p][nj][sub * 2 + 1] * w);
                        }
                    }
                }
                __syncthreads();
                constexpr int OUT_VEC = PASS_ROWS * COLS_U4;
                #pragma unroll
                for (int idx = tid; idx < OUT_VEC; idx += THREADS) {
                    int local_r = idx / COLS_U4;
                    int c8 = idx % COLS_U4;
                    int lr = p * PASS_ROWS + local_r;
                    if (lr < m_cur) {
                        int ts = sorted_ts[off + m0 + lr];
                        *reinterpret_cast<uint4*>(slot_out_f16 + (size_t)ts * 768 + n0 + c8 * 8) =
                            *reinterpret_cast<const uint4*>(&s_out[local_r][c8 * 8]);
                    }
                }
                if (p + 1 < WM_PASSES) __syncthreads();
            }
        } else {
            for (int p = 0; p < WM_PASSES; ++p) {
                int wm_lo = p * (PASS_ROWS / ROWS_PER_WM);
                int wm_hi = wm_lo + (PASS_ROWS / ROWS_PER_WM);
                if (wm >= wm_lo && wm < wm_hi) {
                    #pragma unroll
                    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                        #pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int local_r = (wm - wm_lo) * ROWS_PER_WM + mi * 16 + sub * 8 + groupID;
                            int lr = p * PASS_ROWS + local_r;
                            if (lr < m_cur) {
                                int ts = sorted_ts[off + m0 + lr];
                                float w = topk_weights[ts];
                                int col_base = wn * 32;
                                #pragma unroll
                                for (int nj = 0; nj < 4; ++nj) {
                                    *reinterpret_cast<__half2*>(&s_out[local_r][col_base + nj * 8 + tid_g * 2]) =
                                        __floats2half2_rn(acc[mi][nj][sub * 2 + 0] * w, acc[mi][nj][sub * 2 + 1] * w);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                constexpr int OUT_VEC = PASS_ROWS * COLS_U4;
                #pragma unroll
                for (int idx = tid; idx < OUT_VEC; idx += THREADS) {
                    int local_r = idx / COLS_U4;
                    int c8 = idx % COLS_U4;
                    int lr = p * PASS_ROWS + local_r;
                    if (lr < m_cur) {
                        int ts = sorted_ts[off + m0 + lr];
                        *reinterpret_cast<uint4*>(slot_out_f16 + (size_t)ts * 768 + n0 + c8 * 8) =
                            *reinterpret_cast<const uint4*>(&s_out[local_r][c8 * 8]);
                    }
                }
                if (p + 1 < WM_PASSES) __syncthreads();
            }
        }
    } else {
        __half* slot_out_f16 = reinterpret_cast<__half*>(slot_out_raw);
        __half (*s_out)[64] = reinterpret_cast<__half (*)[64]>(&s_A[0][0][0]);
        #pragma unroll
        for (int mi = 0; mi < WARP_M_TILES; ++mi) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int lr = wm * (16 * WARP_M_TILES) + mi * 16 + sub * 8 + groupID;
                if (lr < m_cur) {
                    int ts = sorted_ts[off + m0 + lr];
                    float w = topk_weights[ts];
                    int col_base = wn * 32;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        *reinterpret_cast<__half2*>(&s_out[lr][col_base + nj * 8 + tid_g * 2]) =
                            __floats2half2_rn(acc[mi][nj][sub * 2 + 0] * w, acc[mi][nj][sub * 2 + 1] * w);
                    }
                }
            }
        }
        __syncthreads();
        constexpr int OUT_VEC = (BM * 8); // 8 uint4s = 64 FP16s = 128B per row
        #pragma unroll
        for (int idx = tid; idx < OUT_VEC; idx += THREADS) {
            int lr = idx >> 3;
            int c8 = idx & 7;
            if (lr < m_cur) {
                int ts = sorted_ts[off + m0 + lr];
                *reinterpret_cast<uint4*>(slot_out_f16 + (size_t)ts * 768 + n0 + c8 * 8) =
                    *reinterpret_cast<const uint4*>(&s_out[lr][c8 * 8]);
            }
        }
    }
    __syncthreads();
    }
}

// ============================================================================
// 4e. Native Blackwell sm_120a/sm_121a kind::mxf4 (m16n8k64, scale_vec::2X)
//     W4A4 Fused Grouped MoE Prefill (488.7 TFLOP/s TC, ldmatrix.x4/x2, 2x smaller h_fp4!)
// ============================================================================
__device__ __forceinline__ void nemo_mma_m16n8k64_mxf4(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__global__ void __launch_bounds__(256, 4) nemo_quantize_bf16_to_mxfp4_plain_k768_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sc,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* row = src + (size_t)t * 768;
    uint8_t* out_r = dst_fp4 + (size_t)t * 384;
    uint8_t* sc_r = dst_sc + (size_t)t * 24;
    #pragma unroll
    for (int bi = 0; bi < 3; ++bi) {
        int blk = wid * 3 + bi;
        float v = __bfloat162float(row[blk * 32 + lane]);
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        uint8_t ue = 0;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
            int exp_u = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFFu) ? 1 : 0);
            if (exp_u < 1) exp_u = 1;
            if (exp_u > 254) exp_u = 254;
            ue = (uint8_t)exp_u;
            inv_s = __uint_as_float((uint32_t)(254 - exp_u) << 23);
        }
        if (lane == 0) sc_r[blk] = ue;
        float vs = v * inv_s;
        float vs_odd = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            uint32_t p;
            asm("{\n.reg .b8 _b;\ncvt.rn.satfinite.e2m1x2.f32 _b, %2, %1;\ncvt.u32.u8 %0, _b;\n}" : "=r"(p) : "f"(vs), "f"(vs_odd));
            out_r[blk * 16 + (lane >> 1)] = (uint8_t)p;
        }
    }
}

template<int BM, int BN, int THREADS, int WARP_M_TILES>
__global__ void __launch_bounds__(THREADS, 2) nemo_mxfp4_moe_w1_mxf4_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const int32_t* __restrict__ sorted_ts,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ d_group_off,
    int g_start, int g_end,
    const uint8_t* __restrict__ w1_fp4_all,
    const uint8_t* __restrict__ w1_sc_all,
    uint8_t* __restrict__ h_fp4_out,
    uint8_t* __restrict__ h_sc_out,
    int TOPK, float clamp_scale, float inv_clamp
) {
    int n_tile = blockIdx.x;
    int t_start = d_group_off[g_start];
    int t_end = d_group_off[g_end];
    int n0 = n_tile * BN;

    constexpr int WN_WARPS = BN / 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int wm = wid / WN_WARPS;
    int wn = wid & (WN_WARPS - 1);

    __shared__ __align__(16) uint8_t s_A[2][BM][64];
    __shared__ __align__(16) uint8_t s_Asc[2][BM][4];
    __shared__ __align__(16) uint8_t s_W[2][BN][64];
    __shared__ __align__(16) uint8_t s_Wsc[2][BN][4];
    __shared__ int s_tok[BM];

    const int ldm_a_r = lane & 15;
    const int ldm_a_c16_off = (lane >> 4) & 1;
    const int ldm_b_r = lane & 7;
    const int ldm_b_c16_off = (lane >> 3) & 1;

    for (int tile_idx = t_start + (int)blockIdx.y; tile_idx < t_end; tile_idx += (int)gridDim.y) {
    int e = tile_e[tile_idx];
    int m0 = tile_m0[tile_idx];
    int cnt = counts[e];
    int m_cur = cnt - m0;
    if (m_cur > BM) m_cur = BM;
    int off = offsets[e];

    const uint8_t* w1_e = w1_fp4_all + ((size_t)e * 4096 + n0) * 384;
    const uint8_t* wsc_e = w1_sc_all + ((size_t)e * 4096 + n0) * 24;

    auto load_stage_async = [&](int st, int k_byte0) {
        int kb0 = k_byte0 >> 4;
        constexpr int A_VEC = (BM * 4);
        #pragma unroll
        for (int idx = tid; idx < A_VEC; idx += THREADS) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz_c16 = c16 ^ ((r >> 1) & 3);
            int tok = s_tok[r];
            const void* src = (tok >= 0) ? (const void*)(x_fp4 + (size_t)tok * 384 + k_byte0 + c16 * 16) : (const void*)x_fp4;
            nemo_cp_async_cg_16(&s_A[st][r][swz_c16 * 16], src, tok >= 0);
        }
        constexpr int W_VEC = (BN * 4);
        #pragma unroll
        for (int idx = tid; idx < W_VEC; idx += THREADS) {
            int bn = idx >> 2;
            int c16 = idx & 3;
            int swz_c16 = c16 ^ ((bn >> 1) & 3);
            nemo_cp_async_cg_16(&s_W[st][bn][swz_c16 * 16], w1_e + (size_t)bn * 384 + k_byte0 + c16 * 16, true);
        }
        nemo_cp_async_commit();
        if (tid < BM) {
            int tok = s_tok[tid];
            *reinterpret_cast<uint32_t*>(&s_Asc[st][tid][0]) = (tok >= 0)
                ? *reinterpret_cast<const uint32_t*>(x_sc + (size_t)tok * 24 + kb0)
                : 0x7f7f7f7fu;
        }
        if (tid < BN) {
            *reinterpret_cast<uint32_t*>(&s_Wsc[st][tid][0]) =
                __ldg(reinterpret_cast<const uint32_t*>(wsc_e + (size_t)tid * 24 + kb0));
        }
    };

    if (tid < BM) {
        s_tok[tid] = (tid < m_cur) ? (sorted_ts[off + m0 + tid] / TOPK) : -1;
    }
    __syncthreads();

    float acc[WARP_M_TILES][4][4];
    #pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

    load_stage_async(0, 0);
    nemo_cp_async_wait<0>();
    __syncthreads();

    for (int k_it = 0; k_it < 6; ++k_it) {
        int cur = k_it & 1;
        int nxt = cur ^ 1;
        if (k_it + 1 < 6) load_stage_async(nxt, (k_it + 1) * 64);

        if (wm * (16 * WARP_M_TILES) < m_cur) {
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint32_t sfa[WARP_M_TILES];
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                    sfa[mi] = (tid_g == 0) ? (uint32_t)*reinterpret_cast<const uint16_t*>(&s_Asc[cur][ar0][b * 2])
                            : ((tid_g == 1) ? (uint32_t)*reinterpret_cast<const uint16_t*>(&s_Asc[cur][ar0 + 8][b * 2]) : 0u);
                }
                uint32_t b0[4], b1[4], sfb[4];
                int c16_b = b * 2 + ldm_b_c16_off;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int bn_ld = wn * 32 + nj * 8 + ldm_b_r;
                    int swz_b = c16_b ^ ((bn_ld >> 1) & 3);
                    uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[cur][bn_ld][swz_b << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0[nj]), "=r"(b1[nj]) : "r"(baddr));
                    int bn_sc = wn * 32 + nj * 8 + groupID;
                    sfb[nj] = (tid_g == 0) ? (uint32_t)*reinterpret_cast<const uint16_t*>(&s_Wsc[cur][bn_sc][b * 2]) : 0u;
                }
                int c16_a = b * 2 + ldm_a_c16_off;
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int ar = wm * (16 * WARP_M_TILES) + mi * 16 + ldm_a_r;
                    int swz_a = c16_a ^ ((ar >> 1) & 3);
                    uint32_t a0, a1, a2, a3;
                    uint32_t aaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_A[cur][ar][swz_a << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        nemo_mma_m16n8k64_mxf4(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                               a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                    }
                }
            }
        }
        if (k_it + 1 < 6) nemo_cp_async_wait<0>();
        __syncthreads();
    }

    uint8_t* s_out_flat = &s_A[0][0][0];
    int col_base = wn * 32;
    int blk_idx = (n0 + col_base) >> 5;
    #pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = wm * (16 * WARP_M_TILES) + mi * 16 + sub * 8 + groupID;
            int r = m0 + lr;
            float v[8];
            float amax = 0.0f;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                float x0 = nemo_clamped_relu2(acc[mi][nj][sub * 2 + 0], clamp_scale, inv_clamp);
                float x1 = nemo_clamped_relu2(acc[mi][nj][sub * 2 + 1], clamp_scale, inv_clamp);
                v[nj * 2 + 0] = x0;
                v[nj * 2 + 1] = x1;
                amax = fmaxf(amax, fmaxf(x0, x1));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (r < cnt) {
                uint8_t ue = 0;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
                    int exp_u = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFFu) ? 1 : 0);
                    if (exp_u < 1) exp_u = 1;
                    if (exp_u > 254) exp_u = 254;
                    ue = (uint8_t)exp_u;
                    inv_s = __uint_as_float((uint32_t)(254 - exp_u) << 23);
                }
                if (tid_g == 0) h_sc_out[(size_t)(off + r) * 128 + blk_idx] = ue;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    uint32_t p;
                    asm("{\n.reg .b8 _b;\ncvt.rn.satfinite.e2m1x2.f32 _b, %2, %1;\ncvt.u32.u8 %0, _b;\n}" : "=r"(p) : "f"(v[nj * 2 + 0] * inv_s), "f"(v[nj * 2 + 1] * inv_s));
                    s_out_flat[(size_t)lr * (BN >> 1) + (col_base >> 1) + nj * 4 + tid_g] = (uint8_t)p;
                }
            }
        }
    }
    __syncthreads();
    constexpr int C16_PER_ROW = (BN >> 1) >> 4;
    constexpr int OUT_VEC = BM * C16_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < OUT_VEC; idx += THREADS) {
        int lr = idx / C16_PER_ROW;
        int c16 = idx % C16_PER_ROW;
        int r = m0 + lr;
        if (r < cnt) {
            *reinterpret_cast<uint4*>(h_fp4_out + (size_t)(off + r) * 2048 + (n0 >> 1) + c16 * 16) =
                *reinterpret_cast<const uint4*>(s_out_flat + (size_t)lr * (BN >> 1) + c16 * 16);
        }
    }
    __syncthreads();
    }
}

template<int BM, int BN, int THREADS, int WARP_M_TILES>
__global__ void __launch_bounds__(THREADS, 2) nemo_mxfp4_moe_w2_mxf4_col_kernel(
    const uint8_t* __restrict__ h_fp4,
    const uint8_t* __restrict__ h_sc,
    const int32_t* __restrict__ sorted_ts,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ d_group_off,
    int g_start, int g_end,
    const uint8_t* __restrict__ w2_fp4_all,
    const uint8_t* __restrict__ w2_sc_all,
    __half* __restrict__ slot_out_f16
) {
    int n_tile = blockIdx.x;
    int t_start = d_group_off[g_start];
    int t_end = d_group_off[g_end];
    int n0 = n_tile * BN;

    constexpr int WN_WARPS = BN / 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int wm = wid / WN_WARPS;
    int wn = wid & (WN_WARPS - 1);

    __shared__ __align__(16) uint8_t s_A[2][BM][64];
    __shared__ __align__(16) uint8_t s_Asc[2][BM][4];
    __shared__ __align__(16) uint8_t s_Wraw[2][128][BN >> 1];
    __shared__ __align__(16) uint8_t s_W[BN][64];
    __shared__ __align__(16) uint8_t s_Wsc[2][BN][4];

    const int ldm_a_r = lane & 15;
    const int ldm_a_c16_off = (lane >> 4) & 1;
    const int ldm_b_r = lane & 7;
    const int ldm_b_c16_off = (lane >> 3) & 1;

    for (int tile_idx = t_start + (int)blockIdx.y; tile_idx < t_end; tile_idx += (int)gridDim.y) {
    int e = tile_e[tile_idx];
    int m0 = tile_m0[tile_idx];
    int cnt = counts[e];
    int m_cur = cnt - m0;
    if (m_cur > BM) m_cur = BM;
    int off = offsets[e];

    const uint8_t* w2_e = w2_fp4_all + (size_t)e * 4096 * 384 + (n0 >> 1);
    const uint8_t* sc_e = w2_sc_all + (size_t)e * 128 * 768 + n0;

    auto load_stage_async = [&](int st, int k_elem0) {
        int kb0 = k_elem0 >> 5;
        int k_byte0 = k_elem0 >> 1;
        constexpr int A_VEC = (BM * 4);
        #pragma unroll
        for (int idx = tid; idx < A_VEC; idx += THREADS) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz_c16 = c16 ^ ((r >> 1) & 3);
            const void* src = (r < m_cur) ? (const void*)(h_fp4 + (size_t)(off + m0 + r) * 2048 + k_byte0 + c16 * 16) : (const void*)h_fp4;
            nemo_cp_async_cg_16(&s_A[st][r][swz_c16 * 16], src, r < m_cur);
        }
        constexpr int ROW_VECS = BN >> 5;
        constexpr int WRAW_VEC = 128 * ROW_VECS;
        #pragma unroll
        for (int idx = tid; idx < WRAW_VEC; idx += THREADS) {
            int r = idx / ROW_VECS;
            int c16 = idx % ROW_VECS;
            nemo_cp_async_cg_16(&s_Wraw[st][r][c16 * 16], w2_e + (size_t)(k_elem0 + r) * 384 + c16 * 16, true);
        }
        nemo_cp_async_commit();
        if (tid < BM) {
            *reinterpret_cast<uint32_t*>(&s_Asc[st][tid][0]) = (tid < m_cur)
                ? *reinterpret_cast<const uint32_t*>(h_sc + (size_t)(off + m0 + tid) * 128 + kb0)
                : 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int idx = tid; idx < 4 * BN; idx += THREADS) {
            int b = idx / BN;
            int bn = idx % BN;
            s_Wsc[st][bn][b] = __ldg(sc_e + (size_t)(kb0 + b) * 768 + bn);
        }
    };

    auto unpack_w2_col_smem = [&](int st) {
        static_assert(BN == 128 && THREADS == 256, "vectorized unpack_w2_col_smem expects BN=128, THREADS=256");
        int kg = tid >> 4;
        int nc4 = tid & 15;
        int k0 = kg * 8;
        int c0 = nc4 * 4;
        uint32_t r0 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 0][c0]);
        uint32_t r1 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 1][c0]);
        uint32_t r2 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 2][c0]);
        uint32_t r3 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 3][c0]);
        uint32_t r4 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 4][c0]);
        uint32_t r5 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 5][c0]);
        uint32_t r6 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 6][c0]);
        uint32_t r7 = *reinterpret_cast<const uint32_t*>(&s_Wraw[st][k0 + 7][c0]);

        uint32_t p01_0 = __byte_perm(r0, r1, 0x5140);
        uint32_t p23_0 = __byte_perm(r2, r3, 0x5140);
        uint32_t p45_0 = __byte_perm(r4, r5, 0x5140);
        uint32_t p67_0 = __byte_perm(r6, r7, 0x5140);
        uint32_t p01_1 = __byte_perm(r0, r1, 0x7362);
        uint32_t p23_1 = __byte_perm(r2, r3, 0x7362);
        uint32_t p45_1 = __byte_perm(r4, r5, 0x7362);
        uint32_t p67_1 = __byte_perm(r6, r7, 0x7362);

        int c16 = kg >> 2;
        int w_in = (kg & 3) << 2;

        auto emit_pair = [&](uint32_t a0, uint32_t a1, int nc) {
            uint32_t lo0 = (a0 & 0x000F000Fu) | ((a0 >> 4) & 0x00F000F0u);
            uint32_t lo1 = (a1 & 0x000F000Fu) | ((a1 >> 4) & 0x00F000F0u);
            uint32_t w_lo = __byte_perm(lo0, lo1, 0x6420);
            uint32_t hi0 = ((a0 >> 4) & 0x000F000Fu) | ((a0 >> 8) & 0x00F000F0u);
            uint32_t hi1 = ((a1 >> 4) & 0x000F000Fu) | ((a1 >> 8) & 0x00F000F0u);
            uint32_t w_hi = __byte_perm(hi0, hi1, 0x6420);
            int swz0 = c16 ^ (nc & 3);
            *reinterpret_cast<uint32_t*>(&s_W[nc * 2 + 0][(swz0 << 4) + w_in]) = w_lo;
            *reinterpret_cast<uint32_t*>(&s_W[nc * 2 + 1][(swz0 << 4) + w_in]) = w_hi;
        };

        emit_pair(__byte_perm(p01_0, p23_0, 0x5410), __byte_perm(p45_0, p67_0, 0x5410), c0 + 0);
        emit_pair(__byte_perm(p01_0, p23_0, 0x7632), __byte_perm(p45_0, p67_0, 0x7632), c0 + 1);
        emit_pair(__byte_perm(p01_1, p23_1, 0x5410), __byte_perm(p45_1, p67_1, 0x5410), c0 + 2);
        emit_pair(__byte_perm(p01_1, p23_1, 0x7632), __byte_perm(p45_1, p67_1, 0x7632), c0 + 3);
        __syncthreads();
    };

    float acc[WARP_M_TILES][4][4];
    #pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

    load_stage_async(0, 0);
    nemo_cp_async_wait<0>();
    __syncthreads();

    for (int k_it = 0; k_it < 32; ++k_it) {
        int cur = k_it & 1;
        int nxt = cur ^ 1;
        if (k_it + 1 < 32) load_stage_async(nxt, (k_it + 1) * 128);
        unpack_w2_col_smem(cur);

        if (wm * (16 * WARP_M_TILES) < m_cur) {
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint32_t sfa[WARP_M_TILES];
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                    sfa[mi] = (tid_g == 0) ? (uint32_t)*reinterpret_cast<const uint16_t*>(&s_Asc[cur][ar0][b * 2])
                            : ((tid_g == 1) ? (uint32_t)*reinterpret_cast<const uint16_t*>(&s_Asc[cur][ar0 + 8][b * 2]) : 0u);
                }
                uint32_t b0[4], b1[4], sfb[4];
                int c16_b = b * 2 + ldm_b_c16_off;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int bn_ld = wn * 32 + nj * 8 + ldm_b_r;
                    int swz_b = c16_b ^ ((bn_ld >> 1) & 3);
                    uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[bn_ld][swz_b << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0[nj]), "=r"(b1[nj]) : "r"(baddr));
                    int bn_sc = wn * 32 + nj * 8 + groupID;
                    sfb[nj] = (tid_g == 0) ? (uint32_t)*reinterpret_cast<const uint16_t*>(&s_Wsc[cur][bn_sc][b * 2]) : 0u;
                }
                int c16_a = b * 2 + ldm_a_c16_off;
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int ar = wm * (16 * WARP_M_TILES) + mi * 16 + ldm_a_r;
                    int swz_a = c16_a ^ ((ar >> 1) & 3);
                    uint32_t a0, a1, a2, a3;
                    uint32_t aaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_A[cur][ar][swz_a << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        nemo_mma_m16n8k64_mxf4(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                               a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                    }
                }
            }
        }
        if (k_it + 1 < 32) nemo_cp_async_wait<0>();
        __syncthreads();
    }

    __half (*s_out)[BN] = reinterpret_cast<__half (*)[BN]>(&s_A[0][0][0]);
    for (int p = 0; p < 2; ++p) {
        if (wm == p) {
            #pragma unroll
            for (int mi = 0; mi < WARP_M_TILES; ++mi)
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int local_r = mi * 16 + sub * 8 + groupID;
                    int lr = p * 64 + local_r;
                    if (lr < m_cur) {
                        int ts = sorted_ts[off + m0 + lr];
                        float w = topk_weights[ts];
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            *reinterpret_cast<__half2*>(&s_out[local_r][wn * 32 + nj * 8 + tid_g * 2]) =
                                __floats2half2_rn(acc[mi][nj][sub * 2 + 0] * w, acc[mi][nj][sub * 2 + 1] * w);
                        }
                    }
                }
        }
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 64 * 16; idx += THREADS) {
            int local_r = idx >> 4;
            int c8 = idx & 15;
            int lr = p * 64 + local_r;
            if (lr < m_cur) {
                int ts = sorted_ts[off + m0 + lr];
                *reinterpret_cast<uint4*>(slot_out_f16 + (size_t)ts * 768 + n0 + c8 * 8) =
                    *reinterpret_cast<const uint4*>(&s_out[local_r][c8 * 8]);
            }
        }
        if (p == 0) __syncthreads();
    }
    __syncthreads();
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

// Fused gather + BF16 -> MXFP8 (E4M3 + swizzled 128x4 UE8M0) for prefill MoE w1 input.
// Grid.y is rounded up to a multiple of 128 so padded scale rows are zeroed in-kernel (zero cudaMemsetAsync!).
__global__ void nemo_gather_to_mxfp8_swizzle_kernel(
    const __nv_bfloat16* __restrict__ src_bf16, // [T, K]
    const int32_t* __restrict__ sorted_ts,      // [cnt]
    uint8_t* __restrict__ dst_fp8,              // [cnt, K]
    uint8_t* __restrict__ dst_sc_swz,           // swizzled 128x4 UE8M0
    int cnt, int K, int topk
) {
    int row = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_blks = K >> 5;
    int blk = blockIdx.x * 4 + wid;
    if (blk >= num_blks) return;
    if (row >= cnt) {
        if (lane == 0) {
            int num_k_tiles = (num_blks + 3) >> 2;
            dst_sc_swz[nemo_swizzle_ue8m0_idx(row, blk, num_k_tiles)] = 0;
        }
        return;
    }

    int src_row = sorted_ts[row] / topk;
    int k_off = (blk << 5) + lane;
    float v = __bfloat162float(src_bf16[(size_t)src_row * K + k_off]);
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFF, mx, off));
    }
    float req = mx * (1.0f / 448.0f);
    uint8_t sc_u8 = 0;
    float inv = 0.0f;
    if (req > 0.0f) {
        uint32_t bits = __float_as_uint(req);
        uint32_t exp_bits = (bits >> 23) & 0xFFu;
        uint32_t mant = bits & 0x7FFFFFu;
        int biased = (int)exp_bits + (mant != 0u ? 1 : 0);
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        sc_u8 = (uint8_t)biased;
        inv = __uint_as_float((uint32_t)(254 - biased) << 23);
    }
    __nv_fp8_e4m3 q(v * inv);
    dst_fp8[(size_t)row * K + k_off] = q.__x;
    if (lane == 0) {
        int num_k_tiles = (num_blks + 3) >> 2;
        dst_sc_swz[nemo_swizzle_ue8m0_idx(row, blk, num_k_tiles)] = sc_u8;
    }
}

// Fused clamped_relu2 + BF16 -> MXFP8 (E4M3 + swizzled 128x4 UE8M0) between w1 and w2.
// Grid.y is rounded up to a multiple of 128 so padded scale rows are zeroed in-kernel (zero cudaMemsetAsync!).
__global__ void nemo_clamped_relu2_to_mxfp8_swizzle_kernel(
    const __nv_bfloat16* __restrict__ src_bf16, // [cnt, K]
    uint8_t* __restrict__ dst_fp8,              // [cnt, K]
    uint8_t* __restrict__ dst_sc_swz,           // swizzled 128x4 UE8M0
    int cnt, int K, float clamp_scale, float inv_clamp_scale
) {
    int row = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_blks = K >> 5;
    int blk = blockIdx.x * 4 + wid;
    if (blk >= num_blks) return;
    if (row >= cnt) {
        if (lane == 0) {
            int num_k_tiles = (num_blks + 3) >> 2;
            dst_sc_swz[nemo_swizzle_ue8m0_idx(row, blk, num_k_tiles)] = 0;
        }
        return;
    }

    size_t idx = (size_t)row * K + (size_t)blk * 32 + lane;
    float v = nemo_clamped_relu2(__bfloat162float(src_bf16[idx]), clamp_scale, inv_clamp_scale);
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFF, mx, off));
    }
    float req = mx * (1.0f / 448.0f);
    uint8_t sc_u8 = 0;
    float inv = 0.0f;
    if (req > 0.0f) {
        uint32_t bits = __float_as_uint(req);
        uint32_t exp_bits = (bits >> 23) & 0xFFu;
        uint32_t mant = bits & 0x7FFFFFu;
        int biased = (int)exp_bits + (mant != 0u ? 1 : 0);
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        sc_u8 = (uint8_t)biased;
        inv = __uint_as_float((uint32_t)(254 - biased) << 23);
    }
    __nv_fp8_e4m3 q(v * inv);
    dst_fp8[idx] = q.__x;
    if (lane == 0) {
        int num_k_tiles = (num_blks + 3) >> 2;
        dst_sc_swz[nemo_swizzle_ue8m0_idx(row, blk, num_k_tiles)] = sc_u8;
    }
}

// Zero-atomic scatter of expert outputs y_buf[cnt, D] -> y_all[sorted_ts[row], D]
__global__ void nemo_scatter_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ sorted_ts,
    __nv_bfloat16* __restrict__ dst_all,
    int cnt, int D
) {
    int row = blockIdx.x;
    if (row >= cnt) return;
    int ts = sorted_ts[row];
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (int64_t)row * D);
    uint4* d4 = reinterpret_cast<uint4*>(dst_all + (int64_t)ts * D);
    int d_vec = D >> 3;
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        d4[i] = s4[i];
    }
}

// Coalesced zero-atomic reduction: y_all[T, TOPK, D] * topk_weights[T, TOPK] -> out[T, D]
__global__ void nemo_moe_reduce_slots_bf16_kernel(
    const __nv_bfloat16* __restrict__ y_all,   // [T, TOPK, D]
    const float* __restrict__ topk_weights,    // [T, TOPK]
    __nv_bfloat16* __restrict__ out_bf16,      // [T, D]
    int T, int TOPK, int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* w_row = topk_weights + (int64_t)t * TOPK;
    __nv_bfloat16* dst = out_bf16 + (int64_t)t * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < TOPK; ++s) {
            float rw = w_row[s];
            float yv = __bfloat162float(y_all[((int64_t)t * TOPK + s) * D + d]);
            acc = fmaf(rw, yv, acc);
        }
        dst[d] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 5. NORMALIZED_SIGMOID + Score-Space Bias Top-K Router (512 -> 10)
// ============================================================================

__global__ void __launch_bounds__(256, 4) nemo_sigmoid_bias_topk_kernel(
    const float* __restrict__ logits,     // [T, E]
    const float* __restrict__ bias,       // [E]
    int32_t* __restrict__ topk_ids,       // [T, TOPK]
    float* __restrict__ topk_weights,     // [T, TOPK]
    int T, int E, int TOPK, float routed_scale,
    int min_k, float prune_ratio, float cum_mass
) {
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_key[512];
    __shared__ float s_sig[512];
    __shared__ float s_wv[8];
    __shared__ int32_t s_we[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* row = logits + (int64_t)t * E;

    for (int e = tid; e < E; e += blockDim.x) {
        float sig = nemo_sigmoidf(row[e]);
        s_sig[e] = sig;
        float k = sig + bias[e];
        s_key[e] = isnan(k) ? INFINITY : k;
    }
    __syncthreads();

    int32_t* out_id = topk_ids + (int64_t)t * TOPK;
    float* out_w = topk_weights + (int64_t)t * TOPK;
    float wsum = 0.0f;

    for (int k = 0; k < TOPK; ++k) {
        float bv = -FLT_MAX;
        int32_t be = 0x7fffffff;
        for (int e = tid; e < E; e += blockDim.x) {
            float v = s_key[e];
            if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oe = __shfl_xor_sync(0xffffffffu, be, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_we[wid] = be; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? s_wv[lane] : -FLT_MAX;
            be = (lane < 8) ? s_we[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oe = __shfl_xor_sync(0xffffffffu, be, off);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            if (lane == 0) {
                out_id[k] = be;
                float w = s_sig[be];
                out_w[k] = w;
                wsum += w;
                s_key[be] = -FLT_MAX;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        // Optional adaptive expert pruning: drop tail experts beyond min_k whose weight is
        // below prune_ratio * max_w or after cumulative normalized mass exceeds cum_mass.
        if (min_k < TOPK && TOPK <= 16 && wsum > 0.0f) {
            int ord[16];
            float ws[16];
            for (int k = 0; k < TOPK; ++k) { ord[k] = k; ws[k] = out_w[k]; }
            // Insertion sort descending by raw sigmoid weight
            for (int i = 1; i < TOPK; ++i) {
                int oi = ord[i]; float wi = ws[i];
                int j = i - 1;
                while (j >= 0 && ws[j] < wi) {
                    ord[j + 1] = ord[j]; ws[j + 1] = ws[j]; --j;
                }
                ord[j + 1] = oi; ws[j + 1] = wi;
            }
            float w_max = ws[0];
            float cum = 0.0f;
            float kept_sum = 0.0f;
            for (int rank = 0; rank < TOPK; ++rank) {
                int idx = ord[rank];
                bool keep = (rank < min_k);
                if (!keep && (prune_ratio > 0.0f || cum_mass < 1.0f)) {
                    bool pass_ratio = (prune_ratio <= 0.0f) || (ws[rank] >= prune_ratio * w_max);
                    bool pass_mass  = (cum_mass >= 1.0f) || (cum < cum_mass * wsum);
                    keep = pass_ratio && pass_mass;
                }
                cum += ws[rank];
                if (keep) {
                    kept_sum += ws[rank];
                } else {
                    out_id[idx] = -1;
                    out_w[idx] = 0.0f;
                }
            }
            wsum = kept_sum;
        }
        float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < TOPK; ++k) out_w[k] *= inv;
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
        int rp_stride = 4 + NH * 192;
        float* rp = (state_hist && t >= 1 && t + 1 < T)
            ? (state_hist + (int64_t)H * (128 * 64) + ((int64_t)(t - 1) * H + h) * rp_stride)
            : nullptr;
        if (rp && dv_half == 0 && threadIdx.x == 0) {
            rp[0] = decay0;
        }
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
            if (rp) {
                if (dv_half == 0) {
                    rp[4 + hh * 128 + threadIdx.x] = s_vec[threadIdx.x];
                    if (threadIdx.x == 0) rp[1 + hh] = b_val;
                }
                if (wid == 0) {
                    rp[4 + NH * 128 + hh * 64 + dv] = v_val;
                }
            }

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

        if (state_hist && t == 0 && T > 1) {
            float* H_col = state_hist + (int64_t)h * (128 * 64) + d_base * 64 + dv;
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

// ============================================================================
// 6b. Chunkwise WY / UT Tensor-Core Parallel Rank-3 Householder GDP Prefill
// ============================================================================
// Flattens C_TOK=16 tokens x NH=3 Householder substeps -> C=48 substeps per chunk.
// Stage 1 (prep):  100% parallel across (H=24, N_CHUNKS) — builds L2-normed Q/K,
//                  K_dec, T_UT = (I + A)^{-1}, W = T_UT*(beta*exp(G)*K), U = T_UT*(beta*V).
// Stage 2 (scan):  48 CTAs (H=24, 2) using wmma BF16->FP32 Tensor Cores across
//                  ONLY N_CHUNKS steps (48x fewer sequential steps than scalar!).
// Stage 3 (intra): 100% parallel across (H=24, N_CHUNKS) — combines O_inter + intra-chunk attn.

__global__ void __launch_bounds__(128, 2) nemo_gdp_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T_sub, H, 128]
    const __nv_bfloat16* __restrict__ k,       // [T_sub, H, 3, 128]
    const __nv_bfloat16* __restrict__ v,       // [T_sub, H, 3, 64]
    const float* __restrict__ g,               // [T_sub, H]
    const float* __restrict__ beta,            // [T_sub, H, 3]
    __nv_bfloat16* __restrict__ W_buf,         // [N_CHUNKS, H, 48, 128]
    __nv_bfloat16* __restrict__ K_norm_buf,    // [N_CHUNKS, H, 48, 128]
    __nv_bfloat16* __restrict__ U_buf,         // [N_CHUNKS, H, 48, 64]
    __nv_bfloat16* __restrict__ Q_norm_buf,    // [N_CHUNKS, H, 16, 128]
    float* __restrict__ G_cum_buf,             // [N_CHUNKS, H, 48]
    int H, int N_CHUNKS
) {
    int h = blockIdx.x;
    int c = blockIdx.y;
    if (h >= H || c >= N_CHUNKS) return;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;
    int lane = tid & 31;
    int t0 = c * 16;
    int64_t ch_idx = (int64_t)c * H + h;

    __shared__ __nv_bfloat16 s_K_bf16[48][128]; // 12 KiB
    __shared__ float s_T[48][48];               // 9 KiB
    __shared__ __nv_bfloat16 s_T_bf16[48][48];  // 4.5 KiB
    __shared__ float s_tile[4][16][16];         // 4 KiB
    __shared__ float s_g[48];
    __shared__ float s_beta[48];

    // 1. Cumulative log-decay G_i and beta_i
    if (tid == 0) {
        float acc = 0.0f;
        for (int tau = 0; tau < 16; ++tau) {
            acc += g[(int64_t)(t0 + tau) * H + h];
            s_g[tau * 3 + 0] = acc;
            s_g[tau * 3 + 1] = acc;
            s_g[tau * 3 + 2] = acc;
        }
    }
    if (tid < 48) {
        int tau = tid / 3;
        int hh = tid - tau * 3;
        s_beta[tid] = beta[((int64_t)(t0 + tau) * H + h) * 3 + hh];
    }
    __syncthreads();

    if (tid < 48) {
        G_cum_buf[ch_idx * 48 + tid] = s_g[tid];
    }

    // 2. L2-normalize Q[0..15] (warps in parallel, 0 __syncthreads() in loop!) -> Q_norm_buf
    for (int tau = wid; tau < 16; tau += 4) {
        const uint2* q2 = reinterpret_cast<const uint2*>(q + ((int64_t)(t0 + tau) * H + h) * 128);
        uint2 qv = q2[lane];
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]);
        float2 f1 = __bfloat1622float2(qb[1]);
        float sq = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        float inv_q = rsqrtf(sq + 1e-6f) * 0.08838834764831845f;
        uint2 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        ob[0] = __floats2bfloat162_rn(f0.x * inv_q, f0.y * inv_q);
        ob[1] = __floats2bfloat162_rn(f1.x * inv_q, f1.y * inv_q);
        reinterpret_cast<uint2*>(Q_norm_buf + (ch_idx * 16 + tau) * 128)[lane] = ov;
    }

    // 3. L2-normalize K[0..47] (warps in parallel, K_dec_buf dropped!) -> s_K_bf16, K_norm_buf
    for (int i = wid; i < 48; i += 4) {
        int tau = i / 3;
        int hh = i - tau * 3;
        const uint2* k2 = reinterpret_cast<const uint2*>(k + (((int64_t)(t0 + tau) * H + h) * 3 + hh) * 128);
        uint2 kv = k2[lane];
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float2 f0 = __bfloat1622float2(kb[0]);
        float2 f1 = __bfloat1622float2(kb[1]);
        float sq = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        float inv_k = rsqrtf(sq + 1e-6f);
        uint2 kn_v;
        __nv_bfloat162* knb = reinterpret_cast<__nv_bfloat162*>(&kn_v);
        knb[0] = __floats2bfloat162_rn(f0.x * inv_k, f0.y * inv_k);
        knb[1] = __floats2bfloat162_rn(f1.x * inv_k, f1.y * inv_k);
        reinterpret_cast<uint2*>(&s_K_bf16[i][0])[lane] = kn_v;
        reinterpret_cast<uint2*>(K_norm_buf + (ch_idx * 48 + i) * 128)[lane] = kn_v;
    }
    __syncthreads();

    // 4. Build strictly lower-triangular A[i][j] = beta_i * exp(G_i - G_j) * (k_i . k_j)
    //    via WMMA 16x16x16 Tensor Cores on s_K_bf16[48][128].
    {
        using namespace nvcuda;
        // 6 lower-triangular 16x16 tiles: (0,0),(1,0),(1,1),(2,0),(2,1),(2,2)
        constexpr int MT[6] = {0, 1, 1, 2, 2, 2};
        constexpr int NT[6] = {0, 0, 1, 0, 1, 2};
        for (int tile = wid; tile < 6; tile += 4) {
            int mt = MT[tile];
            int nt = NT[tile];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_K_bf16[mt * 16][kt * 16], 128);
                wmma::load_matrix_sync(b_frag, &s_K_bf16[nt * 16][kt * 16], 128);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_T[mt * 16][nt * 16], c_frag, 48, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < 48 * 48; idx += 128) {
            int i = idx / 48;
            int j = idx - i * 48;
            if (j < i) {
                s_T[i][j] = s_beta[i] * __expf(s_g[i] - s_g[j]) * s_T[i][j];
            } else {
                s_T[i][j] = (i == j) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();

        // 5. Block-recursive 3x(16x16) inversion of unit lower-triangular (I + A)^{-1} in exact FP32!
        //    Eliminates 89 of 94 __syncthreads() barriers (5 barriers total vs 94)!
        // 5a. Warps 0, 1, 2 invert the three 16x16 diagonal blocks L00, L11, L22 in parallel (0 __syncthreads!).
        if (wid < 3) {
            int off = wid * 16;
            for (int i = 1; i < 16; ++i) {
                float val = 0.0f;
                if (lane < i) {
                    float sum = s_T[off + i][off + lane];
                    for (int m = lane + 1; m < i; ++m) {
                        sum = fmaf(s_T[off + i][off + m], s_T[off + m][off + lane], sum);
                    }
                    val = -sum;
                }
                __syncwarp();
                if (lane < i) s_T[off + i][off + lane] = val;
                __syncwarp();
            }
        }
        __syncthreads();

        // 5b. M10 = -L10 * T00 -> s_tile[0], M21 = -L21 * T11 -> s_tile[1]
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            float s10 = 0.0f, s21 = 0.0f;
            for (int kk = c; kk < 16; ++kk) {
                s10 = fmaf(s_T[16 + r][kk], s_T[kk][c], s10);
                s21 = fmaf(s_T[32 + r][16 + kk], s_T[16 + kk][16 + c], s21);
            }
            s_tile[0][r][c] = -s10;
            s_tile[1][r][c] = -s21;
        }
        __syncthreads();

        // 5c. T10 = T11 * M10 -> s_T[16..31][0..15]; T21 = T22 * M21 -> s_tile[2] (keeps L21 intact for 5d!)
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            float t10 = 0.0f, t21 = 0.0f;
            for (int kk = 0; kk <= r; ++kk) {
                t10 = fmaf(s_T[16 + r][16 + kk], s_tile[0][kk][c], t10);
                t21 = fmaf(s_T[32 + r][32 + kk], s_tile[1][kk][c], t21);
            }
            s_T[16 + r][c] = t10;
            s_tile[2][r][c] = t21;
        }
        __syncthreads();

        // 5d. M20 = -(L20 * T00 + L21 * T10) -> s_tile[0]
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            float s20 = 0.0f;
            for (int kk = c; kk < 16; ++kk) {
                s20 = fmaf(s_T[32 + r][kk], s_T[kk][c], s20);
            }
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                s20 = fmaf(s_T[32 + r][16 + kk], s_T[16 + kk][c], s20);
            }
            s_tile[0][r][c] = -s20;
        }
        __syncthreads();

        // 5e. T20 = T22 * M20 -> s_T[32..47][0..15], and commit T21 -> s_T[32..47][16..31]
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            float t20 = 0.0f;
            for (int kk = 0; kk <= r; ++kk) {
                t20 = fmaf(s_T[32 + r][32 + kk], s_tile[0][kk][c], t20);
            }
            s_T[32 + r][c] = t20;
            s_T[32 + r][16 + c] = s_tile[2][r][c];
        }
        __syncthreads();

        // 6. Compute W[48, 128] = T[48, 48] @ (beta * exp(G) * K_norm)[48, 128] via WMMA Tensor Cores!
        for (int idx = tid; idx < 48 * 48; idx += 128) {
            int r = idx / 48;
            int col = idx - r * 48;
            s_T_bf16[r][col] = __float2bfloat16(s_T[r][col]);
        }
        __shared__ float s_bexp[48];
        if (tid < 48) {
            s_bexp[tid] = s_beta[tid] * __expf(s_g[tid]);
        }
        __syncthreads();
        for (int m = 0; m < 48; ++m) {
            s_K_bf16[m][tid] = __float2bfloat16(__bfloat162float(s_K_bf16[m][tid]) * s_bexp[m]);
        }
        __syncthreads();
        // 24 tiles (mt=0..2, nt=0..7) across 4 warps; T is lower-triangular so kt <= mt!
        for (int tile = wid; tile < 24; tile += 4) {
            int mt = tile >> 3;
            int nt = tile & 7;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int kt = 0; kt <= mt; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_T_bf16[mt * 16][kt * 16], 48);
                wmma::load_matrix_sync(b_frag, &s_K_bf16[kt * 16][nt * 16], 128);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_tile[wid][0][0], c_frag, 16, wmma::mem_row_major);
            __syncwarp();
            // Vectorized uint4 store: 32 lanes x 8 BF16s = 256 elements (16x16 tile)
            int r = lane >> 1;
            int c8 = (lane & 1) << 3;
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ob[j] = __floats2bfloat162_rn(s_tile[wid][r][c8 + 2 * j], s_tile[wid][r][c8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(W_buf + (ch_idx * 48 + mt * 16 + r) * 128 + nt * 16 + c8) = ov;
        }
        __syncthreads();

        // 7. Compute U[48, 64] = T[48, 48] @ (beta * V)[48, 64] via WMMA Tensor Cores!
        //    Parallelized across all 128 threads (2 rows per step instead of 64 idle threads!).
        for (int idx = tid; idx < 48 * 64; idx += 128) {
            int m = idx >> 6;
            int col = idx & 63;
            int tau = m / 3;
            int hh = m - tau * 3;
            float bv = s_beta[m] * __bfloat162float(v[(((int64_t)(t0 + tau) * H + h) * 3 + hh) * 64 + col]);
            s_K_bf16[m][col] = __float2bfloat16(bv);
        }
        __syncthreads();
        for (int tile = wid; tile < 12; tile += 4) {
            int mt = tile >> 2;
            int nt = tile & 3;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int kt = 0; kt <= mt; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_T_bf16[mt * 16][kt * 16], 48);
                wmma::load_matrix_sync(b_frag, &s_K_bf16[kt * 16][nt * 16], 128);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_tile[wid][0][0], c_frag, 16, wmma::mem_row_major);
            __syncwarp();
            int r = lane >> 1;
            int c8 = (lane & 1) << 3;
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ob[j] = __floats2bfloat162_rn(s_tile[wid][r][c8 + 2 * j], s_tile[wid][r][c8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(U_buf + (ch_idx * 48 + mt * 16 + r) * 64 + nt * 16 + c8) = ov;
        }
    }
}

__global__ void __launch_bounds__(128, 4) nemo_gdp_wy_state_scan_wmma_kernel(
    const __nv_bfloat16* __restrict__ W_buf,      // [N_CHUNKS, H, 48, 128]
    const __nv_bfloat16* __restrict__ K_dec_buf,  // [N_CHUNKS, H, 48, 128]
    const __nv_bfloat16* __restrict__ U_buf,      // [N_CHUNKS, H, 48, 64]
    const __nv_bfloat16* __restrict__ Q_norm_buf, // [N_CHUNKS, H, 16, 128]
    const float* __restrict__ G_cum_buf,          // [N_CHUNKS, H, 48]
    float* __restrict__ state,                    // [H, 128, 64] FP32 in-place
    __nv_bfloat16* __restrict__ V_hat_buf,        // [N_CHUNKS, H, 48, 64]
    float* __restrict__ O_inter_buf,              // [N_CHUNKS, H, 16, 64]
    int H, int N_CHUNKS
) {
    using namespace nvcuda;
    int h = blockIdx.x;
    int dv_quarter = blockIdx.y; // 0..3 (16 columns each -> 96 CTAs, 2x SM occupancy!)
    if (h >= H) return;

    int tid = threadIdx.x;
    int wid = tid >> 5; // 0..3
    int dv_off = dv_quarter * 16;

    __shared__ __align__(16) float s_S_f32[128][16];          // 8 KiB
    __shared__ __align__(16) __nv_bfloat16 s_S_bf16[128][16]; // 4 KiB
    __shared__ __align__(16) float s_tmp[64][16];             // 4 KiB (rows 0..47: W*S, rows 48..63: Q*S)
    __shared__ __align__(16) __nv_bfloat16 s_Vhat[48][16];    // 1.5 KiB (total 17.5 KiB -> 4 CTAs/SM!)

    // Vectorized load of initial FP32 state S[h, :, dv_off..dv_off+16] (512 float4s = 4/thread)
    float* S_base = state + (int64_t)h * (128 * 64) + dv_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128; // 0..511
        int r = idx >> 2;        // 0..127
        int c4 = (idx & 3) << 2; // 0, 4, 8, 12
        *reinterpret_cast<float4*>(&s_S_f32[r][c4]) = *reinterpret_cast<const float4*>(S_base + r * 64 + c4);
    }
    __syncthreads();

    for (int c = 0; c < N_CHUNKS; ++c) {
        int64_t ch_idx = (int64_t)c * H + h;
        const __nv_bfloat16* W_c = W_buf + ch_idx * (48 * 128);
        const __nv_bfloat16* Kd_c = K_dec_buf + ch_idx * (48 * 128);
        const __nv_bfloat16* U_c = U_buf + ch_idx * (48 * 64) + dv_off;
        const __nv_bfloat16* Q_c = Q_norm_buf + ch_idx * (16 * 128);
        const float* G_c = G_cum_buf + ch_idx * 48;
        __nv_bfloat16* Vh_c = V_hat_buf + ch_idx * (48 * 64) + dv_off;
        float* Oi_c = O_inter_buf + ch_idx * (16 * 64) + dv_off;

        // 1. Vectorized cast FP32 state -> BF16 (512 float4s = 4/thread)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;
            int c4 = (idx & 3) << 2;
            float4 fv = *reinterpret_cast<const float4*>(&s_S_f32[r][c4]);
            uint2 bv;
            __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&bv);
            bp[0] = __floats2bfloat162_rn(fv.x, fv.y);
            bp[1] = __floats2bfloat162_rn(fv.z, fv.w);
            *reinterpret_cast<uint2*>(&s_S_bf16[r][c4]) = bv;
        }
        __syncthreads();

        // 2+3. Fused balanced 4-tile GEMM: rows 0..47 = W_c * S, rows 48..63 = Q_c * S
        // 4 tiles across 4 warps = EXACTLY 1 tile/warp (ZERO idle warps!)
        {
            int mt = wid; // 0..2 -> W_c, 3 -> Q_c
            const __nv_bfloat16* A_row = (mt < 3) ? (W_c + (mt * 16) * 128) : Q_c;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, A_row + kt * 16, 128);
                wmma::load_matrix_sync(b_frag, &s_S_bf16[kt * 16][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_tmp[mt * 16][0], c_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();

        // Vectorized V_hat = U - W*S (192 float4s) + O_inter = exp(G) * (Q*S) (64 float4s)
        // + Decay FP32 state by exp(G_47) (512 float4s = 4/thread) — ALL before a single __syncthreads()!
        float g_end_c = G_c[47];
        #pragma unroll
        for (int idx = tid; idx < 192; idx += 128) {
            int r = idx >> 2;        // 0..47
            int c4 = (idx & 3) << 2; // 0, 4, 8, 12
            uint2 uv = *reinterpret_cast<const uint2*>(U_c + r * 64 + c4);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float2 u0 = __bfloat1622float2(up[0]);
            float2 u1 = __bfloat1622float2(up[1]);
            float4 ws = *reinterpret_cast<const float4*>(&s_tmp[r][c4]);
            float v0 = u0.x - ws.x, v1 = u0.y - ws.y, v2 = u1.x - ws.z, v3 = u1.y - ws.w;
            uint2 vhv, vhd;
            __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(&vhv);
            vp[0] = __floats2bfloat162_rn(v0, v1);
            vp[1] = __floats2bfloat162_rn(v2, v3);
            *reinterpret_cast<uint2*>(Vh_c + r * 64 + c4) = vhv;
            float dec_r = __expf(g_end_c - G_c[r]);
            __nv_bfloat162* vdp = reinterpret_cast<__nv_bfloat162*>(&vhd);
            vdp[0] = __floats2bfloat162_rn(v0 * dec_r, v1 * dec_r);
            vdp[1] = __floats2bfloat162_rn(v2 * dec_r, v3 * dec_r);
            *reinterpret_cast<uint2*>(&s_Vhat[r][c4]) = vhd;
        }
        if (tid < 64) {
            int tau = tid >> 2;      // 0..15
            int c4 = (tid & 3) << 2; // 0, 4, 8, 12
            float scale_g = __expf(G_c[tau * 3 + 2]);
            float4 qs = *reinterpret_cast<const float4*>(&s_tmp[48 + tau][c4]);
            qs.x *= scale_g; qs.y *= scale_g; qs.z *= scale_g; qs.w *= scale_g;
            *reinterpret_cast<float4*>(Oi_c + tau * 64 + c4) = qs;
        }
        float dec_end = __expf(G_c[47]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;
            int c4 = (idx & 3) << 2;
            float4 sv = *reinterpret_cast<const float4*>(&s_S_f32[r][c4]);
            sv.x *= dec_end; sv.y *= dec_end; sv.z *= dec_end; sv.w *= dec_end;
            *reinterpret_cast<float4*>(&s_S_f32[r][c4]) = sv;
        }
        __syncthreads();

        // 4. Accumulate Kd_c^T[128, 48] * s_Vhat[48, 16] (8 tiles = 2/warp)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int mt = wid + pass * 4; // 0..7
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::load_matrix_sync(c_frag, &s_S_f32[mt * 16][0], 16, wmma::mem_row_major);
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, Kd_c + (kt * 16) * 128 + mt * 16, 128);
                wmma::load_matrix_sync(b_frag, &s_Vhat[kt * 16][0], 16);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_S_f32[mt * 16][0], c_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // Vectorized store of final FP32 state back to global memory
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 2;
        int c4 = (idx & 3) << 2;
        *reinterpret_cast<float4*>(S_base + r * 64 + c4) = *reinterpret_cast<const float4*>(&s_S_f32[r][c4]);
    }
}

__global__ void __launch_bounds__(128, 2) nemo_gdp_wy_intra_out_kernel(
    const __nv_bfloat16* __restrict__ Q_norm_buf, // [N_CHUNKS, H, 16, 128]
    const __nv_bfloat16* __restrict__ K_norm_buf, // [N_CHUNKS, H, 48, 128]
    const __nv_bfloat16* __restrict__ V_hat_buf,  // [N_CHUNKS, H, 48, 64]
    const float* __restrict__ O_inter_buf,        // [N_CHUNKS, H, 16, 64]
    const float* __restrict__ G_cum_buf,          // [N_CHUNKS, H, 48]
    __nv_bfloat16* __restrict__ out,              // [T_sub, H, 64]
    int H, int N_CHUNKS
) {
    using namespace nvcuda;
    int h = blockIdx.x;
    int c = blockIdx.y;
    if (h >= H || c >= N_CHUNKS) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int t0 = c * 16;
    int64_t ch_idx = (int64_t)c * H + h;

    const __nv_bfloat16* Q_c = Q_norm_buf + ch_idx * (16 * 128);
    const __nv_bfloat16* K_c = K_norm_buf + ch_idx * (48 * 128);
    const __nv_bfloat16* Vh_c = V_hat_buf + ch_idx * (48 * 64);
    const float* Oi_c = O_inter_buf + ch_idx * (16 * 64);
    const float* G_c = G_cum_buf + ch_idx * 48;

    __shared__ float s_P[16][48];           // 3 KiB
    __shared__ __nv_bfloat16 s_P_bf16[16][48]; // 1.5 KiB
    __shared__ float s_O[16][64];           // 4 KiB
    __shared__ float s_g[48];
    if (tid < 48) s_g[tid] = G_c[tid];
    __syncthreads();

    // 1. P[16, 48] = Q_c[16, 128] @ K_c[48, 128]^T via WMMA Tensor Cores (3 warps, 8 k-steps)
    if (wid < 3) {
        int nt = wid;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, Q_c + kt * 16, 128);
            wmma::load_matrix_sync(b_frag, K_c + (nt * 16) * 128 + kt * 16, 128);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(&s_P[0][nt * 16], c_frag, 48, wmma::mem_row_major);
    }
    __syncthreads();

    // Apply causal mask + log-decay -> s_P_bf16[16][48]
    for (int idx = tid; idx < 16 * 48; idx += 128) {
        int tau = idx / 48;
        int j = idx - tau * 48;
        float val = (j <= tau * 3 + 2) ? (s_P[tau][j] * __expf(s_g[tau * 3 + 2] - s_g[j])) : 0.0f;
        s_P_bf16[tau][j] = __float2bfloat16(val);
    }
    __syncthreads();

    // 2. O[16, 64] = O_inter[16, 64] + s_P_bf16[16, 48] @ Vh_c[48, 64] via WMMA Tensor Cores (4 warps, 3 k-steps)
    {
        int nt = wid;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::load_matrix_sync(c_frag, Oi_c + nt * 16, 64, wmma::mem_row_major);
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_P_bf16[0][kt * 16], 48);
            wmma::load_matrix_sync(b_frag, Vh_c + (kt * 16) * 64 + nt * 16, 64);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(&s_O[0][nt * 16], c_frag, 64, wmma::mem_row_major);
    }
    __syncthreads();

    // Vectorized uint4 store: 128 threads x 8 BF16s = 16x64 output
    {
        int tau = tid >> 3;
        int dv8 = (tid & 7) << 3;
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob[j] = __floats2bfloat162_rn(s_O[tau][dv8 + 2 * j], s_O[tau][dv8 + 2 * j + 1]);
        }
        *reinterpret_cast<uint4*>(out + ((int64_t)(t0 + tau) * H + h) * 64 + dv8) = ov;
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

// Compute GDP log_decay g[T, H] and beta[T, H*NH] from fused [T, H + H*NH] BF16 logits.
__global__ void nemo_gdp_decay_beta_fused_kernel(
    const __nv_bfloat16* __restrict__ db_logits, // [T, H + H*NH]
    const __nv_bfloat16* __restrict__ a_log,     // [H]
    const __nv_bfloat16* __restrict__ dt_bias,   // [H]
    float* __restrict__ g_out,                   // [T, H]
    float* __restrict__ beta_out,                // [T, H*NH]
    int T, int H, int NH
) {
    int stride = H + H * NH;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_g = T * H;
    if (idx < total_g) {
        int t = idx / H;
        int h = idx - t * H;
        float x = __bfloat162float(db_logits[(int64_t)t * stride + h]) + __bfloat162float(dt_bias[h]);
        float sp = (x <= 20.0f) ? log1pf(__expf(x)) : x;
        g_out[idx] = -__expf(__bfloat162float(a_log[h])) * sp;
    }
    int total_b = T * H * NH;
    if (idx < total_b) {
        int b_dim = H * NH;
        int t = idx / b_dim;
        int bi = idx - t * b_dim;
        beta_out[idx] = nemo_sigmoidf(__bfloat162float(db_logits[(int64_t)t * stride + H + bi]));
    }
}

// Massively parallel 2D fused split_qkvz + width-4 causal conv1d + SiLU for prefill (no hist):
// Reads directly from gdp_qkvz[T, q_dim+k_dim+v_dim+z_dim], writes q, k, v, z, and updates conv_states!
// Sliding-window (16 tokens/thread -> 4x fewer DRAM reads of qkvz!) + optional fused row_scale*col_scale
// row_scale_stride = 1 for per-row FP8 scales, 0 for scalar NVFP4 act_s2!
// Vectorized 8-channel (uint4) T_TILE=64 fused split_qkvz + width-4 causal conv1d + SiLU for prefill:
// 4x fewer halo/weight reads + 128-bit coalesced DRAM loads/stores when q/k/v/z dims are multiples of 8!
__global__ void nemo_split_qkvz_conv1d_prefill_vec8_kernel(
    const __nv_bfloat16* __restrict__ qkvz,  // [T, tot]
    const float* __restrict__ row_scale,     // optional [T] or [1]
    const float* __restrict__ col_scale,     // optional [tot]
    int row_scale_stride,
    __nv_bfloat16* __restrict__ q_out,       // [T, q_dim]
    __nv_bfloat16* __restrict__ k_out,       // [T, k_dim]
    __nv_bfloat16* __restrict__ v_out,       // [T, v_dim]
    __nv_bfloat16* __restrict__ z_out,       // [T, z_dim]
    __nv_bfloat16* __restrict__ conv_q,      // [q_dim, 3]
    __nv_bfloat16* __restrict__ conv_k,      // [k_dim, 3]
    __nv_bfloat16* __restrict__ conv_v,      // [v_dim, 3]
    const __nv_bfloat16* __restrict__ w_q,   // [q_dim, 4]
    const __nv_bfloat16* __restrict__ w_k,   // [k_dim, 4]
    const __nv_bfloat16* __restrict__ w_v,   // [v_dim, 4]
    int T, int q_dim, int k_dim, int v_dim, int z_dim
) {
    constexpr int T_TILE = 64;
    int tot = q_dim + k_dim + v_dim + z_dim;
    int tot8 = tot >> 3;
    int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * T_TILE;
    if (c8 >= tot8 || t0 >= T) return;
    int c = c8 << 3;
    int t_end = t0 + T_TILE;
    if (t_end > T) t_end = T;

    const bool has_scale = (row_scale != nullptr && col_scale != nullptr);
    float cs[8];
    if (has_scale) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) cs[j] = __ldg(&col_scale[c + j]);
    }

    auto load_qkvz8 = [&](int tt, float out[8]) {
        uint4 v4 = __ldg(reinterpret_cast<const uint4*>(qkvz + (int64_t)tt * tot + c));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
        float rs = has_scale ? __ldg(&row_scale[tt * row_scale_stride]) : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            out[2 * j]     = has_scale ? (f.x * rs * cs[2 * j])     : f.x;
            out[2 * j + 1] = has_scale ? (f.y * rs * cs[2 * j + 1]) : f.y;
        }
    };

    if (c >= q_dim + k_dim + v_dim) {
        int zc = c - (q_dim + k_dim + v_dim);
        for (int t = t0; t < t_end; ++t) {
            if (!has_scale) {
                *reinterpret_cast<uint4*>(z_out + (int64_t)t * z_dim + zc) =
                    __ldg(reinterpret_cast<const uint4*>(qkvz + (int64_t)t * tot + c));
            } else {
                float xf[8];
                load_qkvz8(t, xf);
                uint4 ov;
                __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) ob[j] = __floats2bfloat162_rn(xf[2 * j], xf[2 * j + 1]);
                *reinterpret_cast<uint4*>(z_out + (int64_t)t * z_dim + zc) = ov;
            }
        }
        return;
    }

    const __nv_bfloat16* st;
    const __nv_bfloat16* w;
    __nv_bfloat16* dst;
    int lc, dim;
    if (c < q_dim) {
        lc = c; dim = q_dim; st = conv_q; w = w_q; dst = q_out;
    } else if (c < q_dim + k_dim) {
        lc = c - q_dim; dim = k_dim; st = conv_k; w = w_k; dst = k_out;
    } else {
        lc = c - q_dim - k_dim; dim = v_dim; st = conv_v; w = w_v; dst = v_out;
    }

    float w0[8], w1[8], w2[8], w3[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        w0[j] = __bfloat162float(__ldg(&w[(lc + j) * 4 + 0]));
        w1[j] = __bfloat162float(__ldg(&w[(lc + j) * 4 + 1]));
        w2[j] = __bfloat162float(__ldg(&w[(lc + j) * 4 + 2]));
        w3[j] = __bfloat162float(__ldg(&w[(lc + j) * 4 + 3]));
    }

    auto get_x8 = [&](int tt, float out[8]) {
        if (tt >= 0) {
            load_qkvz8(tt, out);
        } else {
            int idx = tt + 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) out[j] = __bfloat162float(st[(lc + j) * 3 + idx]);
        }
    };

    float x0[8], x1[8], x2[8], x3[8];
    get_x8(t0 - 3, x0);
    get_x8(t0 - 2, x1);
    get_x8(t0 - 1, x2);
    for (int t = t0; t < t_end; ++t) {
        load_qkvz8(t, x3);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int j0 = 2 * j, j1 = 2 * j + 1;
            float a0 = fmaf(x0[j0], w0[j0], fmaf(x1[j0], w1[j0], fmaf(x2[j0], w2[j0], x3[j0] * w3[j0])));
            float a1 = fmaf(x0[j1], w0[j1], fmaf(x1[j1], w1[j1], fmaf(x2[j1], w2[j1], x3[j1] * w3[j1])));
            ob[j] = __floats2bfloat162_rn(a0 * nemo_sigmoidf(a0), a1 * nemo_sigmoidf(a1));
            x0[j0] = x1[j0]; x1[j0] = x2[j0]; x2[j0] = x3[j0];
            x0[j1] = x1[j1]; x1[j1] = x2[j1]; x2[j1] = x3[j1];
        }
        *reinterpret_cast<uint4*>(dst + (int64_t)t * dim + lc) = ov;
    }
}

__global__ void nemo_split_qkvz_conv1d_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkvz,  // [T, tot]
    const float* __restrict__ row_scale,     // optional [T] or [1]
    const float* __restrict__ col_scale,     // optional [tot]
    int row_scale_stride,
    __nv_bfloat16* __restrict__ q_out,       // [T, q_dim]
    __nv_bfloat16* __restrict__ k_out,       // [T, k_dim]
    __nv_bfloat16* __restrict__ v_out,       // [T, v_dim]
    __nv_bfloat16* __restrict__ z_out,       // [T, z_dim]
    __nv_bfloat16* __restrict__ conv_q,      // [q_dim, 3]
    __nv_bfloat16* __restrict__ conv_k,      // [k_dim, 3]
    __nv_bfloat16* __restrict__ conv_v,      // [v_dim, 3]
    const __nv_bfloat16* __restrict__ w_q,   // [q_dim, 4]
    const __nv_bfloat16* __restrict__ w_k,   // [k_dim, 4]
    const __nv_bfloat16* __restrict__ w_v,   // [v_dim, 4]
    int T, int q_dim, int k_dim, int v_dim, int z_dim
) {
    constexpr int T_TILE = 16;
    int tot = q_dim + k_dim + v_dim + z_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * T_TILE;
    if (c >= tot || t0 >= T) return;
    int t_end = t0 + T_TILE;
    if (t_end > T) t_end = T;

    const bool has_scale = (row_scale != nullptr && col_scale != nullptr);
    const float cs = has_scale ? __ldg(&col_scale[c]) : 1.0f;

    if (c >= q_dim + k_dim + v_dim) {
        int zc = c - (q_dim + k_dim + v_dim);
        for (int t = t0; t < t_end; ++t) {
            float v = __bfloat162float(qkvz[(int64_t)t * tot + c]);
            if (has_scale) v *= __ldg(&row_scale[t * row_scale_stride]) * cs;
            z_out[(int64_t)t * z_dim + zc] = __float2bfloat16(v);
        }
        return;
    }

    const __nv_bfloat16* st;
    const __nv_bfloat16* w;
    __nv_bfloat16* dst;
    int lc, dim;
    if (c < q_dim) {
        lc = c; dim = q_dim; st = conv_q; w = w_q; dst = q_out;
    } else if (c < q_dim + k_dim) {
        lc = c - q_dim; dim = k_dim; st = conv_k; w = w_k; dst = k_out;
    } else {
        lc = c - q_dim - k_dim; dim = v_dim; st = conv_v; w = w_v; dst = v_out;
    }

    float w0 = __bfloat162float(__ldg(&w[lc * 4 + 0]));
    float w1 = __bfloat162float(__ldg(&w[lc * 4 + 1]));
    float w2 = __bfloat162float(__ldg(&w[lc * 4 + 2]));
    float w3 = __bfloat162float(__ldg(&w[lc * 4 + 3]));

    auto get_x = [&](int tt) -> float {
        if (tt >= 0) {
            float v = __bfloat162float(qkvz[(int64_t)tt * tot + c]);
            if (has_scale) v *= __ldg(&row_scale[tt * row_scale_stride]) * cs;
            return v;
        } else {
            return __bfloat162float(st[lc * 3 + (tt + 3)]);
        }
    };
    float x0 = get_x(t0 - 3);
    float x1 = get_x(t0 - 2);
    float x2 = get_x(t0 - 1);
    for (int t = t0; t < t_end; ++t) {
        float x3 = __bfloat162float(qkvz[(int64_t)t * tot + c]);
        if (has_scale) x3 *= __ldg(&row_scale[t * row_scale_stride]) * cs;
        float acc = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
        dst[(int64_t)t * dim + lc] = __float2bfloat16(acc * nemo_sigmoidf(acc));
        x0 = x1; x1 = x2; x2 = x3;
    }
}

__global__ void nemo_update_conv_states_from_qkvz_kernel(
    const __nv_bfloat16* __restrict__ qkvz, // [T, tot]
    const float* __restrict__ row_scale,    // optional [T] or [1]
    const float* __restrict__ col_scale,    // optional [tot]
    int row_scale_stride,
    __nv_bfloat16* __restrict__ conv_q,     // [q_dim, 3]
    __nv_bfloat16* __restrict__ conv_k,     // [k_dim, 3]
    __nv_bfloat16* __restrict__ conv_v,     // [v_dim, 3]
    int T, int q_dim, int k_dim, int v_dim, int z_dim
) {
    int qkv = q_dim + k_dim + v_dim;
    int tot = qkv + z_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv) return;

    __nv_bfloat16* st;
    int lc;
    if (c < q_dim) { lc = c; st = conv_q; }
    else if (c < q_dim + k_dim) { lc = c - q_dim; st = conv_k; }
    else { lc = c - q_dim - k_dim; st = conv_v; }

    const bool has_scale = (row_scale != nullptr && col_scale != nullptr);
    const float cs = has_scale ? col_scale[c] : 1.0f;
    auto load_scaled = [&](int tt) -> __nv_bfloat16 {
        float v = __bfloat162float(qkvz[(int64_t)tt * tot + c]);
        if (has_scale) v *= row_scale[tt * row_scale_stride] * cs;
        return __float2bfloat16(v);
    };

    __nv_bfloat16 s0 = (T >= 3) ? load_scaled(T - 3) : st[lc * 3 + T];
    __nv_bfloat16 s1 = (T >= 2) ? load_scaled(T - 2) : st[lc * 3 + T + 1];
    __nv_bfloat16 s2 = (T >= 1) ? load_scaled(T - 1) : st[lc * 3 + 2];
    st[lc * 3 + 0] = s0;
    st[lc * 3 + 1] = s1;
    st[lc * 3 + 2] = s2;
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

// Fused Mamba2 gated RMSNorm (DV=64) -> MXFP8 (E4M3 + swizzled 128x4 UE8M0) for gdp.wo prefill!
// Grid: dim3(H, (T+127)&~127), Block: 64 threads (= 2 warps = 2 MXFP8 blocks of 32!).
// Eliminates 27 gdp_o_normed BF16 writes + 27 quantize_bf16_to_mxfp8_swizzle passes!
__global__ void __launch_bounds__(64, 4) nemo_rmsnorm_gated_to_mxfp8_swizzle_kernel(
    const __nv_bfloat16* __restrict__ o, // [T, H, 64]
    const __nv_bfloat16* __restrict__ z, // [T, H, 64]
    const __nv_bfloat16* __restrict__ w, // [H * 64] or [64]
    uint8_t* __restrict__ dst_fp8,       // [T, H * 64]
    uint8_t* __restrict__ dst_sc_swz,    // swizzled 128x4 UE8M0
    int T, int H, int per_head_w, float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 0..63
    int wid = d >> 5;    // 0..1
    int lane = d & 31;
    int num_blks = H * 2;
    int num_k_tiles = (num_blks + 3) >> 2;
    int blk = h * 2 + wid;
    if (t >= T) {
        if (lane == 0) {
            dst_sc_swz[nemo_swizzle_ue8m0_idx(t, blk, num_k_tiles)] = 0;
        }
        return;
    }

    int64_t row = (int64_t)t * H + h;
    float ov = __bfloat162float(o[row * 64 + d]);
    float zv = __bfloat162float(z[row * 64 + d]);
    float gated = ov * (zv * nemo_sigmoidf(zv));
    float sq = warp_reduce_sum(gated * gated);
    __shared__ float s_sq[2];
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_sq[0] + s_sq[1]) * (1.0f / 64.0f) + eps);
    float wv = __bfloat162float(w[per_head_w ? (h * 64 + d) : d]);
    float val = gated * inv_rms * wv;

    // Each warp (32 lanes) is ONE MXFP8 block of 32 -> 5-step warp amax reduction!
    float mx = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    uint8_t sc_u8 = 0;
    float inv_s = 0.0f;
    float req = mx * (1.0f / 448.0f);
    if (req > 0.0f) {
        uint32_t bits = __float_as_uint(req);
        int biased = (int)((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) ? 1 : 0);
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        sc_u8 = (uint8_t)biased;
        inv_s = __uint_as_float((uint32_t)(254 - biased) << 23);
    }
    __nv_fp8_e4m3 q(val * inv_s);
    dst_fp8[row * 64 + d] = q.__x;
    if (lane == 0) {
        dst_sc_swz[nemo_swizzle_ue8m0_idx(t, blk, num_k_tiles)] = sc_u8;
    }
}

// Strided + scaled variant: reads z directly from gdp_qkvz[t, z_col_off + h*64 + d] * rs[t] * cs[z_col_off + h*64 + d]
__global__ void __launch_bounds__(64, 4) nemo_rmsnorm_gated_strided_scaled_to_mxfp8_swizzle_kernel(
    const __nv_bfloat16* __restrict__ o,        // [T, H, 64]
    const __nv_bfloat16* __restrict__ z_base,   // [T, z_row_stride]
    const float* __restrict__ row_scale,        // optional [T] or [1]
    const float* __restrict__ col_scale,        // optional [z_row_stride]
    int row_scale_stride,
    const __nv_bfloat16* __restrict__ w,        // [H * 64] or [64]
    uint8_t* __restrict__ dst_fp8,              // [T, H * 64]
    uint8_t* __restrict__ dst_sc_swz,           // swizzled 128x4 UE8M0
    int T, int H, int z_row_stride, int z_col_off, int per_head_w, float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 0..63
    int wid = d >> 5;
    int lane = d & 31;
    int num_blks = H * 2;
    int num_k_tiles = (num_blks + 3) >> 2;
    int blk = h * 2 + wid;
    if (t >= T) {
        if (lane == 0) {
            dst_sc_swz[nemo_swizzle_ue8m0_idx(t, blk, num_k_tiles)] = 0;
        }
        return;
    }

    int64_t row = (int64_t)t * H + h;
    float ov = __bfloat162float(o[row * 64 + d]);
    int z_col = z_col_off + h * 64 + d;
    float zv = __bfloat162float(z_base[(int64_t)t * z_row_stride + z_col]);
    if (row_scale != nullptr && col_scale != nullptr) {
        zv *= row_scale[t * row_scale_stride] * col_scale[z_col];
    }
    float gated = ov * (zv * nemo_sigmoidf(zv));
    float sq = warp_reduce_sum(gated * gated);
    __shared__ float s_sq[2];
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_sq[0] + s_sq[1]) * (1.0f / 64.0f) + eps);
    float wv = __bfloat162float(w[per_head_w ? (h * 64 + d) : d]);
    float val = gated * inv_rms * wv;

    float mx = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    uint8_t sc_u8 = 0;
    float inv_s = 0.0f;
    float req = mx * (1.0f / 448.0f);
    if (req > 0.0f) {
        uint32_t bits = __float_as_uint(req);
        int biased = (int)((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) ? 1 : 0);
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        sc_u8 = (uint8_t)biased;
        inv_s = __uint_as_float((uint32_t)(254 - biased) << 23);
    }
    __nv_fp8_e4m3 q(val * inv_s);
    dst_fp8[row * 64 + d] = q.__x;
    if (lane == 0) {
        dst_sc_swz[nemo_swizzle_ue8m0_idx(t, blk, num_k_tiles)] = sc_u8;
    }
}

// Fused scale_outer (optional) + clamped_relu2 + rowwise FP8 E4M3FN quantization for DenseFfn.w1 -> w2!
// Eliminates scale_outer + clamped_relu2 + quantize_bf16_to_fp8_rowwise (3 full DRAM passes over [T, 12288]!)
__global__ void __launch_bounds__(256, 2) nemo_scaled_clamped_relu2_to_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ src_bf16, // [T, K]
    const float* __restrict__ row_scale,        // optional [T] or [1]
    const float* __restrict__ col_scale,        // optional [K]
    int row_scale_stride,
    uint8_t* __restrict__ dst_fp8,              // [T, K]
    float* __restrict__ dst_scale,              // [T]
    int T, int K, float clamp_scale, float inv_clamp
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const bool has_scale = (row_scale != nullptr && col_scale != nullptr);
    const float rs = has_scale ? __ldg(&row_scale[row * row_scale_stride]) : 1.0f;

    const __nv_bfloat16* srow = src_bf16 + (int64_t)row * K;
    uint8_t* drow = dst_fp8 + (int64_t)row * K;
    float amax = 0.0f;

    // Fast 1-pass register-cached path for K == 12288 (6 uint4s = 48 floats/thread -> 0 second DRAM read!)
    if (K == 12288) {
        const uint4* s4 = reinterpret_cast<const uint4*>(srow);
        const float4* cs4 = has_scale ? reinterpret_cast<const float4*>(col_scale) : nullptr;
        float vals[6][8];
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int c = tid + it * 256; // 0..1535
            uint4 v = __ldg(&s4[c]);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
            float4 c0 = has_scale ? __ldg(&cs4[c * 2 + 0]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 c1 = has_scale ? __ldg(&cs4[c * 2 + 1]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(bp[j]);
                float x0 = has_scale ? (f.x * rs * cs[2 * j + 0]) : f.x;
                float x1 = has_scale ? (f.y * rs * cs[2 * j + 1]) : f.y;
                x0 = nemo_clamped_relu2(x0, clamp_scale, inv_clamp);
                x1 = nemo_clamped_relu2(x1, clamp_scale, inv_clamp);
                vals[it][2 * j + 0] = x0;
                vals[it][2 * j + 1] = x1;
                amax = fmaxf(amax, fmaxf(x0, x1));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        __shared__ float s_max[8];
        if (lane == 0) s_max[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? s_max[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                float sc = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 1.0f;
                dst_scale[row] = sc;
                s_max[0] = (m > 0.0f) ? (448.0f / m) : 0.0f;
            }
        }
        __syncthreads();
        float inv_s = s_max[0];
        uint2* d2 = reinterpret_cast<uint2*>(drow);
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int c = tid + it * 256;
            uint8_t q[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                __nv_fp8_e4m3 fv(vals[it][j] * inv_s);
                q[j] = fv.__x;
            }
            uint2 out2;
            out2.x = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
            out2.y = (uint32_t)q[4] | ((uint32_t)q[5] << 8) | ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 24);
            d2[c] = out2;
        }
        return;
    }

    // Generic 2-pass fallback for K != 12288
    for (int col = tid; col < K; col += 256) {
        float x = __bfloat162float(srow[col]);
        if (has_scale) x *= rs * __ldg(&col_scale[col]);
        x = nemo_clamped_relu2(x, clamp_scale, inv_clamp);
        amax = fmaxf(amax, x);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) {
            float sc = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 1.0f;
            dst_scale[row] = sc;
            s_max[0] = (m > 0.0f) ? (448.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    float inv_s = s_max[0];
    for (int col = tid; col < K; col += 256) {
        float x = __bfloat162float(srow[col]);
        if (has_scale) x *= rs * __ldg(&col_scale[col]);
        x = nemo_clamped_relu2(x, clamp_scale, inv_clamp);
        __nv_fp8_e4m3 fv(x * inv_s);
        drow[col] = fv.__x;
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

__global__ void nemo_rmsnorm_gated_strided_kernel(
    const __nv_bfloat16* __restrict__ o,      // [T, H, DV]
    const __nv_bfloat16* __restrict__ z_base, // [T, z_row_stride] (e.g. ws.gdp_qkvz)
    const __nv_bfloat16* __restrict__ w,      // [H * DV] or [DV]
    __nv_bfloat16* __restrict__ out,          // [T, H, DV]
    int T, int H, int DV, int z_row_stride, int z_col_off, int per_head_w, float eps
) {
    int row = blockIdx.x; // t * H + h
    int d = threadIdx.x;
    if (row >= T * H || d >= DV) return;
    int t = row / H;
    int h = row - t * H;

    float ov = __bfloat162float(o[(int64_t)row * DV + d]);
    float zv = __bfloat162float(z_base[(int64_t)t * z_row_stride + z_col_off + h * DV + d]);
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

// Fused K+V FP8 cache write directly from strided QKV output [T, q_dim + 2*D] (zero Q copy, 1 launch instead of 2!)
__global__ void nemo_kv_write_from_qkv_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [T, row_stride]
    uint8_t* __restrict__ k_cache,         // [max_ctx, 256]
    uint8_t* __restrict__ v_cache,         // [max_ctx, 256]
    float* __restrict__ k_scales,          // [max_ctx]
    float* __restrict__ v_scales,          // [max_ctx]
    int T, int q_dim, int D, int seq_start
) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5; // 0 = K, 1 = V
    int lane = threadIdx.x & 31;
    if (t >= T) return;
    int64_t row_stride = (int64_t)q_dim + 2 * (int64_t)D;
    const __nv_bfloat16* src = qkv + (int64_t)t * row_stride + q_dim + (int64_t)wid * D;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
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
    uint8_t* dst = (wid == 0) ? k_cache : v_cache;
    float* dst_sc = (wid == 0) ? k_scales : v_scales;
    reinterpret_cast<uint2*>(dst + (int64_t)pos * D)[lane] = nemo_pack8_fp8_e4m3(vals, inv_sc);
    if (lane == 0) dst_sc[pos] = sc;
}

__global__ void nemo_kv_write_from_qkv_batched_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [B, step_t, q_dim + 2*D]
    uint8_t* const* __restrict__ k_ptrs,           // [B]
    uint8_t* const* __restrict__ v_ptrs,           // [B]
    float* const* __restrict__ k_scale_ptrs,       // [B]
    float* const* __restrict__ v_scale_ptrs,       // [B]
    const int32_t* __restrict__ seq_starts,        // [B]
    int B, int step_t, int q_dim, int D
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int wid = threadIdx.x >> 5; // 0 = K, 1 = V
    int lane = threadIdx.x & 31;
    if (t >= step_t || b >= B) return;
    int64_t row_stride = (int64_t)q_dim + 2 * (int64_t)D;
    const __nv_bfloat16* src = qkv + ((int64_t)b * step_t + t) * row_stride + q_dim + (int64_t)wid * D;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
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
    uint8_t* dst = (wid == 0) ? k_ptrs[b] : v_ptrs[b];
    float* dst_sc = (wid == 0) ? k_scale_ptrs[b] : v_scale_ptrs[b];
    reinterpret_cast<uint2*>(dst + (int64_t)pos * D)[lane] = nemo_pack8_fp8_e4m3(vals, inv_sc);
    if (lane == 0) dst_sc[pos] = sc;
}

__global__ void nemo_kv_write_from_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [T, q_dim + 2*D]
    __nv_bfloat16* __restrict__ k_cache,   // [max_ctx, D]
    __nv_bfloat16* __restrict__ v_cache,   // [max_ctx, D]
    int T, int q_dim, int D, int seq_start
) {
    int t = blockIdx.x;
    int wid = threadIdx.x >> 5; // 0 = K, 1 = V
    int lane = threadIdx.x & 31;
    if (t >= T) return;
    int64_t row_stride = (int64_t)q_dim + 2 * (int64_t)D;
    const uint4* s4 = reinterpret_cast<const uint4*>(qkv + (int64_t)t * row_stride + q_dim + (int64_t)wid * D);
    __nv_bfloat16* dst = (wid == 0) ? k_cache : v_cache;
    int pos = seq_start + t;
    reinterpret_cast<uint4*>(dst + (int64_t)pos * D)[lane] = s4[lane];
}

__global__ void nemo_kv_write_from_qkv_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* const* __restrict__ k_ptrs,
    __nv_bfloat16* const* __restrict__ v_ptrs,
    const int32_t* __restrict__ seq_starts,
    int B, int step_t, int q_dim, int D
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (t >= step_t || b >= B) return;
    int64_t row_stride = (int64_t)q_dim + 2 * (int64_t)D;
    const uint4* s4 = reinterpret_cast<const uint4*>(qkv + ((int64_t)b * step_t + t) * row_stride + q_dim + (int64_t)wid * D);
    __nv_bfloat16* dst = (wid == 0) ? k_ptrs[b] : v_ptrs[b];
    int pos = seq_starts[b] + t;
    reinterpret_cast<uint4*>(dst + (int64_t)pos * D)[lane] = s4[lane];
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

// Tensor-Core WMMA (16x16x16 BF16->FP32) FP8 E4M3FN MQA Attention for HQ=16, D=256 (dense & sparse top-2048!):
// Grid: (T), Block: (128 = 4 warps). SMEM: ~46 KiB (2 CTAs/SM = 96 concurrent CTAs on GB10).
// Every QK^T and PV matmul runs on Blackwell Tensor Cores, supporting arbitrary sparse topk_indices!
__device__ __forceinline__ void nemo_mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t nemo_fp8x2_to_f16x2(uint16_t fp8x2) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(fp8x2));
    return out;
}

__device__ __forceinline__ void nemo_mma_m16n8k32_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void nemo_mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fast register-O Native FP8 QK^T (m16n8k32) + Hardware cvt.rn.f16x2.e4m3x2 FP16 PV MQA Attention:
// Eliminates ALL K dequantization (raw FP8 copy) + 2x QK^T TC throughput + 1-inst V dequant (0 LUT)!
__global__ void __launch_bounds__(128, 3) nemo_dsa_mqa_attn_fp8_tc_kernel(
    const __nv_bfloat16* __restrict__ q,            // [T, q_stride] (first 16*256 is Q)
    const uint8_t* __restrict__ k_cache,            // [max_ctx, 256] FP8
    const uint8_t* __restrict__ v_cache,            // [max_ctx, 256] FP8
    const float* __restrict__ k_scales,             // [max_ctx]
    const float* __restrict__ v_scales,             // [max_ctx]
    const int32_t* __restrict__ topk_indices,       // optional [T, TOPK] or nullptr
    __nv_bfloat16* __restrict__ out,                // [T, 16, 256]
    int T, int seq_start, int topk, float scale, int q_stride
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int q_pos = seq_start + t;
    int n_keys = topk_indices ? ((topk < q_pos + 1) ? topk : (q_pos + 1)) : (q_pos + 1);
    const int32_t* idx_row = topk_indices ? (topk_indices + (int64_t)t * topk) : nullptr;

    __shared__ __align__(16) uint8_t s_Q_fp8[16][256]; // 4 KiB (per-head E4M3FN)
    __shared__ __align__(16) union {
        uint8_t k_fp8[32][256];   //  8.0 KiB (raw FP8 K, 0 dequant!)
        __half  v_f16[32][264];   // 16.5 KiB (hardware cvt.rn.f16x2.e4m3x2 V, +8 pad)
    } s_KV;
    __shared__ __align__(16) float s_S0[16][32];       // 2 KiB
    __shared__ __align__(16) float s_S1[16][32];       // 2 KiB
    __shared__ __align__(16) __half s_P[16][32];       // 1 KiB (FP16 softmax probs)
    __shared__ float s_q_scale[16];
    __shared__ int s_pos[32];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    // Quantize Q[16, 256] BF16 -> per-head E4M3FN s_Q_fp8[16][256] + s_q_scale[16] (4 warps x 4 heads)
    {
        const __nv_bfloat16* q_tok = q + (int64_t)t * q_stride;
        for (int h = wid; h < 16; h += 4) {
            uint4 qv = __ldg(&reinterpret_cast<const uint4*>(q_tok + h * 256)[lane]);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float vals[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(qb[i]);
                vals[2 * i] = f.x;
                vals[2 * i + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            amax = warp_reduce_max_f32(amax);
            float qsc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            float inv_qsc = 1.0f / qsc;
            reinterpret_cast<uint2*>(&s_Q_fp8[h][0])[lane] = nemo_pack8_fp8_e4m3(vals, inv_qsc);
            if (lane == 0) s_q_scale[h] = qsc;
        }
    }
    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    // Register-resident O accumulators: each warp owns 64 cols = 8 tiles of (16x8) = 32 floats!
    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;
    __syncthreads();

    const int d_warp_base = wid * 64;

    for (int j0 = 0; j0 < n_keys; j0 += 32) {
        // 1. Resolve 32 key positions & scales
        if (tid < 32) {
            int j = j0 + tid;
            int pos = -1;
            if (j < n_keys) {
                int p = idx_row ? __ldg(&idx_row[j]) : j;
                if (p >= 0 && p <= q_pos) pos = p;
            }
            s_pos[tid] = pos;
            s_ks[tid] = (pos >= 0) ? (__ldg(&k_scales[pos]) * scale) : 0.0f;
            s_vs[tid] = (pos >= 0) ? __ldg(&v_scales[pos]) : 0.0f;
        }
        __syncthreads();

        // 2. Raw FP8 copy K[32, 256] -> s_KV.k_fp8[32][256] (ZERO dequant, 4 uint4s/thread!)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int chunk = tid + c * 128; // 0..511 (32 rows x 16 uint4s)
            int u = chunk >> 4;
            int d_grp = chunk & 15;
            int pos = s_pos[u];
            reinterpret_cast<uint4*>(&s_KV.k_fp8[u][d_grp * 16])[0] = (pos >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(k_cache + (int64_t)pos * 256)[d_grp])
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // 3. Native FP8 QK^T via ldmatrix.m8n8.x4 + mma.sync.m16n8k32.e4m3 (4 k-steps, 2x TC throughput!)
        {
            int nt = wid & 1;
            int k_half = wid >> 1;
            int k_start = k_half * 128;
            float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            int q_r = lane & 15;
            int q_c_off = (lane & 16) ? 16 : 0;
            int k_r = nt * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
            int k_c_off = (lane & 8) ? 16 : 0;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int k_off = k_start + kt * 32;
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                uint32_t qa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_Q_fp8[q_r][k_off + q_c_off]));
                uint32_t ka = static_cast<uint32_t>(__cvta_generic_to_shared(&s_KV.k_fp8[k_r][k_off + k_c_off]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ka));
                nemo_mma_m16n8k32_e4m3(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b0, b1);
                nemo_mma_m16n8k32_e4m3(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b2, b3);
            }
            float (*S_dst)[32] = (k_half == 0) ? s_S0 : s_S1;
            int col0 = nt * 16 + tid_g * 2;
            *reinterpret_cast<float2*>(&S_dst[groupID][col0])         = make_float2(s_acc[0][0], s_acc[0][1]);
            *reinterpret_cast<float2*>(&S_dst[groupID + 8][col0])     = make_float2(s_acc[0][2], s_acc[0][3]);
            *reinterpret_cast<float2*>(&S_dst[groupID][col0 + 8])     = make_float2(s_acc[1][0], s_acc[1][1]);
            *reinterpret_cast<float2*>(&S_dst[groupID + 8][col0 + 8]) = make_float2(s_acc[1][2], s_acc[1][3]);
        }
        __syncthreads();

        // 4. Online softmax over 16 rows x 32 keys (16 sub-warps of 8 lanes = 128 threads)
        {
            int h = tid >> 3;
            int slane = tid & 7;
            float qsc_h = s_q_scale[h];
            float sc[4];
            float m_tile = -FLT_MAX;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int u = slane + i * 8;
                float v = (s_pos[u] >= 0) ? ((s_S0[h][u] + s_S1[h][u]) * (s_ks[u] * qsc_h)) : -FLT_MAX;
                sc[i] = v;
                m_tile = fmaxf(m_tile, v);
            }
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 4));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));

            float m_old = s_m[h];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = (m_old > -1e30f && m_new > -1e30f) ? __expf(m_old - m_new) : 0.0f;
            float p_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int u = slane + i * 8;
                float p = (sc[i] > -1e30f && m_new > -1e30f) ? __expf(sc[i] - m_new) : 0.0f;
                p_sum += p;
                s_P[h][u] = __float2half_rn(p * s_vs[u]);
            }
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 4);
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 2);
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 1);
            if (slane == 0) {
                s_l[h] = s_l[h] * alpha + p_sum;
                s_m[h] = m_new;
                s_alpha[h] = alpha;
            }
        }
        // Load V[32, 256] FP8 -> s_KV.v_f16[32][256] FP16 via 1-instruction hardware cvt.rn.f16x2.e4m3x2!
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int chunk = tid + c * 128;
            int u = chunk >> 4;
            int d_grp = chunk & 15;
            int pos = s_pos[u];
            uint4* dst = reinterpret_cast<uint4*>(&s_KV.v_f16[u][d_grp * 16]);
            if (pos >= 0) {
                uint4 fp8_16 = __ldg(&reinterpret_cast<const uint4*>(v_cache + (int64_t)pos * 256)[d_grp]);
                uint32_t h0 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.x & 0xFFFFu));
                uint32_t h1 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.x >> 16));
                uint32_t h2 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.y & 0xFFFFu));
                uint32_t h3 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.y >> 16));
                uint32_t h4 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.z & 0xFFFFu));
                uint32_t h5 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.z >> 16));
                uint32_t h6 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.w & 0xFFFFu));
                uint32_t h7 = nemo_fp8x2_to_f16x2((uint16_t)(fp8_16.w >> 16));
                dst[0] = make_uint4(h0, h1, h2, h3);
                dst[1] = make_uint4(h4, h5, h6, h7);
            } else {
                uint4 zv = make_uint4(0, 0, 0, 0);
                dst[0] = zv;
                dst[1] = zv;
            }
        }
        __syncthreads();

        // 5. Rescale register-resident o_acc by alpha (ZERO SMEM traffic!)
        if (j0 > 0) {
            float a0 = s_alpha[groupID];
            float a1 = s_alpha[groupID + 8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j][0] *= a0; o_acc[j][1] *= a0;
                o_acc[j][2] *= a1; o_acc[j][3] *= a1;
            }
        }

        // 6. PV via ldmatrix.m8n8.x4 (.trans for V) + mma.sync.m16n8k16.f16 into register o_acc[8][4]
        {
            int p_r = lane & 15;
            int p_c_off = (lane & 16) ? 8 : 0;
            int v_r_off = ((lane & 8) ? 8 : 0) + (lane & 7);
            int v_c_off = (lane & 16) ? 8 : 0;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                int k_off = kt * 16;
                uint32_t a0, a1, a2, a3;
                uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_P[p_r][k_off + p_c_off]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    int col_base = d_warp_base + jj * 16;
                    uint32_t b0, b1, b2, b3;
                    uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&s_KV.v_f16[k_off + v_r_off][col_base + v_c_off]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(va));
                    nemo_mma_m16n8k16_f16(o_acc[jj * 2 + 0][0], o_acc[jj * 2 + 0][1], o_acc[jj * 2 + 0][2], o_acc[jj * 2 + 0][3],
                                          a0, a1, a2, a3, b0, b1);
                    nemo_mma_m16n8k16_f16(o_acc[jj * 2 + 1][0], o_acc[jj * 2 + 1][1], o_acc[jj * 2 + 1][2], o_acc[jj * 2 + 1][3],
                                          a0, a1, a2, a3, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    // Final normalize & write out[t, 16, 256] BF16 directly from registers!
    float inv_l0 = (s_l[groupID] > 0.0f) ? (1.0f / s_l[groupID]) : 0.0f;
    float inv_l1 = (s_l[groupID + 8] > 0.0f) ? (1.0f / s_l[groupID + 8]) : 0.0f;
    __nv_bfloat16* out_r0 = out + ((int64_t)t * 16 + groupID) * 256 + d_warp_base;
    __nv_bfloat16* out_r1 = out + ((int64_t)t * 16 + groupID + 8) * 256 + d_warp_base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<__nv_bfloat162*>(out_r0 + j * 8 + tid_g * 2) =
            __floats2bfloat162_rn(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        *reinterpret_cast<__nv_bfloat162*>(out_r1 + j * 8 + tid_g * 2) =
            __floats2bfloat162_rn(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
    }
}

// 4-Query-per-CTA Dense Causal FP8 MQA Attention (HQ=16, D=256, topk_indices==nullptr):
// First: TK=64 + cp.async + native FP8 m16n8k32 PV sparse MQA attention (v3)!
__global__ void __launch_bounds__(128, 2) nemo_dsa_mqa_attn_fp8_tc_v3_tk64_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int T, int seq_start, int topk, float scale, int q_stride
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int q_pos = seq_start + t;
    int n_keys = topk_indices ? ((topk < q_pos + 1) ? topk : (q_pos + 1)) : (q_pos + 1);
    const int32_t* idx_row = topk_indices ? (topk_indices + (int64_t)t * topk) : nullptr;

    __shared__ __align__(16) uint8_t s_Q_fp8[16][256];
    __shared__ __align__(16) uint8_t s_K_fp8[64][256];
    __shared__ __align__(16) uint8_t s_V_fp8[64][256];
    __shared__ __align__(16) float s_S[16][64];
    __shared__ __align__(16) uint8_t s_P_fp8[16][64];
    __shared__ float s_q_scale[16];
    __shared__ float s_p_scale[16];
    __shared__ int s_pos[2][64];
    __shared__ float s_ks[2][64];
    __shared__ float s_vs[2][64];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    {
        const __nv_bfloat16* q_tok = q + (int64_t)t * q_stride;
        for (int h = wid; h < 16; h += 4) {
            uint4 qv = __ldg(&reinterpret_cast<const uint4*>(q_tok + h * 256)[lane]);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float vals[8], amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(qb[i]);
                vals[2 * i] = f.x; vals[2 * i + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            amax = warp_reduce_max_f32(amax);
            float qsc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            reinterpret_cast<uint2*>(&s_Q_fp8[h][0])[lane] = nemo_pack8_fp8_e4m3(vals, 1.0f / qsc);
            if (lane == 0) s_q_scale[h] = qsc;
        }
    }
    if (tid < 16) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    float o_acc[8][4] = {};

    auto resolve_pos = [&](int st, int j0) {
        if (tid < 64) {
            int j = j0 + tid;
            int pos = -1;
            if (j < n_keys) {
                int p = idx_row ? __ldg(&idx_row[j]) : j;
                if (p >= 0 && p <= q_pos) pos = p;
            }
            s_pos[st][tid] = pos;
            s_ks[st][tid] = (pos >= 0) ? (__ldg(&k_scales[pos]) * scale) : 0.0f;
            s_vs[st][tid] = (pos >= 0) ? __ldg(&v_scales[pos]) : 0.0f;
        }
    };
    auto cp_async_k = [&](int st) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int chunk = tid + c * 128;
            int u = chunk >> 4, d_grp = chunk & 15;
            int pos = s_pos[st][u];
            nemo_cp_async_cg_16(&s_K_fp8[u][d_grp * 16], (pos >= 0) ? (k_cache + (int64_t)pos * 256 + d_grp * 16) : k_cache, pos >= 0);
        }
        nemo_cp_async_commit();
    };
    auto cp_async_v = [&](int st) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int chunk = tid + c * 128;
            int u = chunk >> 4, d_grp = chunk & 15;
            int pos = s_pos[st][u];
            nemo_cp_async_cg_16(&s_V_fp8[u][(d_grp ^ (u & 3)) * 16], (pos >= 0) ? (v_cache + (int64_t)pos * 256 + d_grp * 16) : v_cache, pos >= 0);
        }
        nemo_cp_async_commit();
    };

    resolve_pos(0, 0);
    __syncthreads();
    cp_async_k(0);
    nemo_cp_async_wait<0>();
    __syncthreads();

    const int d_warp_base = wid * 64;
    const int n_iters = (n_keys + 63) >> 6;

    for (int it = 0; it < n_iters; ++it) {
        int cur = it & 1, nxt = cur ^ 1;
        cp_async_v(cur);
        {
            float s_acc[2][4] = {};
            int q_r = lane & 15, q_c_off = (lane & 16) ? 16 : 0;
            int k_r = wid * 16 + ((lane & 16) ? 8 : 0) + (lane & 7), k_c_off = (lane & 8) ? 16 : 0;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int k_off = kt * 32;
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                uint32_t qa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_Q_fp8[q_r][k_off + q_c_off]));
                uint32_t ka = static_cast<uint32_t>(__cvta_generic_to_shared(&s_K_fp8[k_r][k_off + k_c_off]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ka));
                nemo_mma_m16n8k32_e4m3(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b0, b1);
                nemo_mma_m16n8k32_e4m3(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b2, b3);
            }
            int col0 = wid * 16 + tid_g * 2;
            *reinterpret_cast<float2*>(&s_S[groupID][col0])         = make_float2(s_acc[0][0], s_acc[0][1]);
            *reinterpret_cast<float2*>(&s_S[groupID + 8][col0])     = make_float2(s_acc[0][2], s_acc[0][3]);
            *reinterpret_cast<float2*>(&s_S[groupID][col0 + 8])     = make_float2(s_acc[1][0], s_acc[1][1]);
            *reinterpret_cast<float2*>(&s_S[groupID + 8][col0 + 8]) = make_float2(s_acc[1][2], s_acc[1][3]);
        }
        if (it + 1 < n_iters) resolve_pos(nxt, (it + 1) * 64);
        nemo_cp_async_wait<0>();
        __syncthreads();
        if (it + 1 < n_iters) cp_async_k(nxt);

        {
            int h = tid >> 3, slane = tid & 7;
            float qsc_h = s_q_scale[h], sc[8], m_tile = -FLT_MAX;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int u = slane + i * 8;
                float v = (s_pos[cur][u] >= 0) ? (s_S[h][u] * (s_ks[cur][u] * qsc_h)) : -FLT_MAX;
                sc[i] = v; m_tile = fmaxf(m_tile, v);
            }
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 4));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));
            float m_old = s_m[h], m_new = fmaxf(m_old, m_tile);
            float alpha = (m_old > -1e30f && m_new > -1e30f) ? __expf(m_old - m_new) : 0.0f;
            float pv_v[8], p_sum = 0.0f, p_max = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int u = slane + i * 8;
                float p = (sc[i] > -1e30f && m_new > -1e30f) ? __expf(sc[i] - m_new) : 0.0f;
                p_sum += p;
                float pv = p * s_vs[cur][u];
                pv_v[i] = pv;
                p_max = fmaxf(p_max, pv);
            }
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 4);
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 2);
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 1);
            p_max = fmaxf(p_max, __shfl_xor_sync(0xffffffffu, p_max, 4));
            p_max = fmaxf(p_max, __shfl_xor_sync(0xffffffffu, p_max, 2));
            p_max = fmaxf(p_max, __shfl_xor_sync(0xffffffffu, p_max, 1));
            float psc = fmaxf(p_max * (1.0f / 448.0f), 1e-12f);
            float inv_psc = 1.0f / psc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                __nv_fp8_e4m3 q(pv_v[i] * inv_psc);
                s_P_fp8[h][slane + i * 8] = q.__x;
            }
            if (slane == 0) {
                s_l[h] = s_l[h] * alpha + p_sum;
                s_m[h] = m_new;
                s_alpha[h] = alpha;
                s_p_scale[h] = psc;
            }
        }
        __syncthreads();

        if (it > 0) {
            float a0 = s_alpha[groupID], a1 = s_alpha[groupID + 8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j][0] *= a0; o_acc[j][1] *= a0;
                o_acc[j][2] *= a1; o_acc[j][3] *= a1;
            }
        }
        {
            float ps0 = s_p_scale[groupID], ps1 = s_p_scale[groupID + 8];
            float pv_acc[8][4] = {};
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                int k_base = kt * 32;
                uint32_t a0, a1, a2, a3;
                uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_P_fp8[lane & 15][k_base + ((lane & 16) ? 16 : 0)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
                int k0 = k_base + tid_g * 4;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int col = d_warp_base + j * 8 + groupID;
                    int d_grp = col >> 4, d_in = col & 15;
                    auto ld_v = [&](int u) -> uint32_t {
                        return (uint32_t)s_V_fp8[u][((d_grp ^ (u & 3)) << 4) + d_in];
                    };
                    uint32_t b0 = ld_v(k0 + 0) | (ld_v(k0 + 1) << 8) | (ld_v(k0 + 2) << 16) | (ld_v(k0 + 3) << 24);
                    uint32_t b1 = ld_v(k0 + 16) | (ld_v(k0 + 17) << 8) | (ld_v(k0 + 18) << 16) | (ld_v(k0 + 19) << 24);
                    nemo_mma_m16n8k32_e4m3(pv_acc[j][0], pv_acc[j][1], pv_acc[j][2], pv_acc[j][3], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j][0] = fmaf(pv_acc[j][0], ps0, o_acc[j][0]);
                o_acc[j][1] = fmaf(pv_acc[j][1], ps0, o_acc[j][1]);
                o_acc[j][2] = fmaf(pv_acc[j][2], ps1, o_acc[j][2]);
                o_acc[j][3] = fmaf(pv_acc[j][3], ps1, o_acc[j][3]);
            }
        }
        if (it + 1 < n_iters) nemo_cp_async_wait<0>();
        __syncthreads();
    }

    float inv_l0 = (s_l[groupID] > 0.0f) ? (1.0f / s_l[groupID]) : 0.0f;
    float inv_l1 = (s_l[groupID + 8] > 0.0f) ? (1.0f / s_l[groupID + 8]) : 0.0f;
    __nv_bfloat16* out_r0 = out + ((int64_t)t * 16 + groupID) * 256 + d_warp_base;
    __nv_bfloat16* out_r1 = out + ((int64_t)t * 16 + groupID + 8) * 256 + d_warp_base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<__nv_bfloat162*>(out_r0 + j * 8 + tid_g * 2) = __floats2bfloat162_rn(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        *reinterpret_cast<__nv_bfloat162*>(out_r1 + j * 8 + tid_g * 2) = __floats2bfloat162_rn(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
    }
}

// 4-Query-per-CTA Dense Causal FP8 MQA Attention (HQ=16, D=256, topk_indices==nullptr):
// Shares K[32, 256] and V[32, 256] across 4 query tokens -> 4x fewer KV loads & FP8->BF16 dequants!
// Grid = ((T + 3) / 4), Block = 512 (16 warps = 4 Q-groups x 4 D-warps).
__global__ void __launch_bounds__(512, 1) nemo_dsa_mqa_attn_fp8_dense_q4_kernel(
    const __nv_bfloat16* __restrict__ q,            // [T, q_stride]
    const uint8_t* __restrict__ k_cache,            // [max_ctx, 256] FP8
    const uint8_t* __restrict__ v_cache,            // [max_ctx, 256] FP8
    const float* __restrict__ k_scales,             // [max_ctx]
    const float* __restrict__ v_scales,             // [max_ctx]
    __nv_bfloat16* __restrict__ out,                // [T, 16, 256]
    int T, int seq_start, float scale, int q_stride
) {
    using namespace nvcuda;
    int t_base = blockIdx.x * 4;
    int tid = threadIdx.x; // 0..511
    int wid = tid >> 5;    // 0..15
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int qg = wid >> 2;     // 0..3 (which query token in this CTA)
    int dw = wid & 3;      // 0..3 (which 64-col D slice)
    int t_my = t_base + qg;
    int q_pos_max = seq_start + min(t_base + 3, T - 1);
    int n_keys_max = q_pos_max + 1;

    __shared__ __align__(16) uint8_t s_Q_fp8[4][16][256]; // 16 KiB (per-head E4M3FN, 2x smaller!)
    __shared__ __align__(16) union {
        uint8_t k_fp8[32][256]; //  8.0 KiB (raw FP8 K, ZERO dequant!)
        __half  v_f16[32][264]; // 16.5 KiB (1-inst cvt.rn.f16x2.e4m3x2 V, +8 pad)
    } s_KV;
    __shared__ __align__(16) float s_S0[4][16][32];  // 8 KiB
    __shared__ __align__(16) float s_S1[4][16][32];  // 8 KiB
    __shared__ __align__(16) __half s_P[4][16][32];  // 4 KiB
    __shared__ float s_q_scale[4][16];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];
    __shared__ float s_alpha[4][16];

    // Quantize Q for all 4 query tokens -> per-head E4M3FN (16 warps = 4 queries x 4 warps -> 4 heads/warp!)
    {
        if (t_my < T) {
            const __nv_bfloat16* q_tok = q + (int64_t)t_my * q_stride;
            for (int h = dw; h < 16; h += 4) {
                uint4 qv = __ldg(&reinterpret_cast<const uint4*>(q_tok + h * 256)[lane]);
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                float vals[8];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(qb[i]);
                    vals[2 * i] = f.x;
                    vals[2 * i + 1] = f.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                amax = warp_reduce_max_f32(amax);
                float qsc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                float inv_qsc = 1.0f / qsc;
                reinterpret_cast<uint2*>(&s_Q_fp8[qg][h][0])[lane] = nemo_pack8_fp8_e4m3(vals, inv_qsc);
                if (lane == 0) s_q_scale[qg][h] = qsc;
            }
        } else {
            for (int h = dw; h < 16; h += 4) {
                reinterpret_cast<uint2*>(&s_Q_fp8[qg][h][0])[lane] = make_uint2(0, 0);
                if (lane == 0) s_q_scale[qg][h] = 0.0f;
            }
        }
    }
    if (tid < 64) {
        s_m[tid >> 4][tid & 15] = -FLT_MAX;
        s_l[tid >> 4][tid & 15] = 0.0f;
    }
    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;
    __syncthreads();

    const int d_warp_base = dw * 64;
    const int q_pos_my = seq_start + t_my;

    for (int j0 = 0; j0 < n_keys_max; j0 += 32) {
        if (tid < 32) {
            int pos = j0 + tid;
            bool ok = (pos < n_keys_max);
            s_ks[tid] = ok ? (__ldg(&k_scales[pos]) * scale) : 0.0f;
            s_vs[tid] = ok ? __ldg(&v_scales[pos]) : 0.0f;
        }
        // Raw FP8 copy K[32, 256] -> s_KV.k_fp8[32][256] (512 threads = 1 uint4/thread, ZERO dequant!)
        {
            int u = tid >> 4;     // 0..31
            int d_grp = tid & 15; // 0..15
            int pos = j0 + u;
            reinterpret_cast<uint4*>(&s_KV.k_fp8[u][d_grp * 16])[0] = (pos < n_keys_max)
                ? __ldg(&reinterpret_cast<const uint4*>(k_cache + (int64_t)pos * 256)[d_grp])
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // Native FP8 QK^T via ldmatrix.m8n8.x4 + mma.sync.m16n8k32.e4m3 (2x TC throughput!)
        if (t_my < T) {
            int nt = dw & 1;
            int k_half = dw >> 1;
            int k_start = k_half * 128;
            float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            int q_r = lane & 15;
            int q_c_off = (lane & 16) ? 16 : 0;
            int k_r = nt * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
            int k_c_off = (lane & 8) ? 16 : 0;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int k_off = k_start + kt * 32;
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                uint32_t qa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_Q_fp8[qg][q_r][k_off + q_c_off]));
                uint32_t ka = static_cast<uint32_t>(__cvta_generic_to_shared(&s_KV.k_fp8[k_r][k_off + k_c_off]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ka));
                nemo_mma_m16n8k32_e4m3(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b0, b1);
                nemo_mma_m16n8k32_e4m3(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b2, b3);
            }
            float (*S_dst)[32] = (k_half == 0) ? s_S0[qg] : s_S1[qg];
            int col0 = nt * 16 + tid_g * 2;
            *reinterpret_cast<float2*>(&S_dst[groupID][col0])         = make_float2(s_acc[0][0], s_acc[0][1]);
            *reinterpret_cast<float2*>(&S_dst[groupID + 8][col0])     = make_float2(s_acc[0][2], s_acc[0][3]);
            *reinterpret_cast<float2*>(&S_dst[groupID][col0 + 8])     = make_float2(s_acc[1][0], s_acc[1][1]);
            *reinterpret_cast<float2*>(&S_dst[groupID + 8][col0 + 8]) = make_float2(s_acc[1][2], s_acc[1][3]);
        }
        __syncthreads();

        // Online softmax for all 4 queries (512 threads = 4 queries x 16 heads x 8 lanes!)
        {
            int qq = tid >> 7;      // 0..3
            int h = (tid >> 3) & 15;// 0..15
            int slane = tid & 7;    // 0..7
            int qp = seq_start + t_base + qq;
            float qsc_h = s_q_scale[qq][h];
            float sc[4];
            float m_tile = -FLT_MAX;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int u = slane + i * 8;
                int pos = j0 + u;
                float v = (pos <= qp && (t_base + qq) < T) ? ((s_S0[qq][h][u] + s_S1[qq][h][u]) * (s_ks[u] * qsc_h)) : -FLT_MAX;
                sc[i] = v;
                m_tile = fmaxf(m_tile, v);
            }
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 4));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));

            float m_old = s_m[qq][h];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = (m_old > -1e30f && m_new > -1e30f) ? __expf(m_old - m_new) : 0.0f;
            float p_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int u = slane + i * 8;
                float p = (sc[i] > -1e30f && m_new > -1e30f) ? __expf(sc[i] - m_new) : 0.0f;
                p_sum += p;
                s_P[qq][h][u] = __float2half(p * s_vs[u]);
            }
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 4);
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 2);
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 1);
            if (slane == 0) {
                s_l[qq][h] = s_l[qq][h] * alpha + p_sum;
                s_m[qq][h] = m_new;
                s_alpha[qq][h] = alpha;
            }
        }

        // Load V[32, 256] FP8 -> s_KV.v_f16[32][256] FP16 via 1-instruction hardware cvt.rn.f16x2.e4m3x2!
        {
            int u = tid >> 4;
            int d_grp = tid & 15;
            int pos = j0 + u;
            uint4* dst = reinterpret_cast<uint4*>(&s_KV.v_f16[u][d_grp * 16]);
            if (pos < n_keys_max) {
                uint4 fp8_16 = __ldg(&reinterpret_cast<const uint4*>(v_cache + (int64_t)pos * 256)[d_grp]);
                const uint16_t* hp = reinterpret_cast<const uint16_t*>(&fp8_16);
                uint4 h0, h1;
                h0.x = nemo_fp8x2_to_f16x2(hp[0]);
                h0.y = nemo_fp8x2_to_f16x2(hp[1]);
                h0.z = nemo_fp8x2_to_f16x2(hp[2]);
                h0.w = nemo_fp8x2_to_f16x2(hp[3]);
                h1.x = nemo_fp8x2_to_f16x2(hp[4]);
                h1.y = nemo_fp8x2_to_f16x2(hp[5]);
                h1.z = nemo_fp8x2_to_f16x2(hp[6]);
                h1.w = nemo_fp8x2_to_f16x2(hp[7]);
                dst[0] = h0; dst[1] = h1;
            } else {
                uint4 zv = make_uint4(0, 0, 0, 0);
                dst[0] = zv; dst[1] = zv;
            }
        }
        __syncthreads();

        if (t_my < T) {
            if (j0 > 0) {
                float a0 = s_alpha[qg][groupID];
                float a1 = s_alpha[qg][groupID + 8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_acc[j][0] *= a0; o_acc[j][1] *= a0;
                    o_acc[j][2] *= a1; o_acc[j][3] *= a1;
                }
            }
            if (j0 <= q_pos_my) {
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int k_off = kt * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[qg][groupID][k_off + tid_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[qg][groupID + 8][k_off + tid_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[qg][groupID][k_off + tid_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[qg][groupID + 8][k_off + tid_g * 2 + 8]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int col = d_warp_base + j * 8 + groupID;
                        uint16_t v0 = *reinterpret_cast<const uint16_t*>(&s_KV.v_f16[k_off + tid_g * 2 + 0][col]);
                        uint16_t v1 = *reinterpret_cast<const uint16_t*>(&s_KV.v_f16[k_off + tid_g * 2 + 1][col]);
                        uint16_t v2 = *reinterpret_cast<const uint16_t*>(&s_KV.v_f16[k_off + tid_g * 2 + 8][col]);
                        uint16_t v3 = *reinterpret_cast<const uint16_t*>(&s_KV.v_f16[k_off + tid_g * 2 + 9][col]);
                        uint32_t b0 = (uint32_t)v0 | ((uint32_t)v1 << 16);
                        uint32_t b1 = (uint32_t)v2 | ((uint32_t)v3 << 16);
                        nemo_mma_m16n8k16_f16(o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                                              a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (t_my < T) {
        float inv_l0 = (s_l[qg][groupID] > 0.0f) ? (1.0f / s_l[qg][groupID]) : 0.0f;
        float inv_l1 = (s_l[qg][groupID + 8] > 0.0f) ? (1.0f / s_l[qg][groupID + 8]) : 0.0f;
        __nv_bfloat16* out_r0 = out + ((int64_t)t_my * 16 + groupID) * 256 + d_warp_base;
        __nv_bfloat16* out_r1 = out + ((int64_t)t_my * 16 + groupID + 8) * 256 + d_warp_base;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + j * 8 + tid_g * 2) =
                __floats2bfloat162_rn(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + j * 8 + tid_g * 2) =
                __floats2bfloat162_rn(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// 16-warp shared-KV FP8 E4M3FN MQA Attention for HQ=16, D=256:
// Grid: (T), Block: (512 = 16 warps). SMEM: 8 KiB (half of BF16) + 128 B scales.
__global__ void __launch_bounds__(512, 2) nemo_dsa_mqa_attn_fp8_shared_kernel(
    const __nv_bfloat16* __restrict__ q,            // [T, q_stride]
    const uint8_t* __restrict__ k_cache,            // [max_ctx, 256] FP8
    const uint8_t* __restrict__ v_cache,            // [max_ctx, 256] FP8
    const float* __restrict__ k_scales,             // [max_ctx]
    const float* __restrict__ v_scales,             // [max_ctx]
    const int32_t* __restrict__ topk_indices,       // optional [T, TOPK] or nullptr
    __nv_bfloat16* __restrict__ out,                // [T, 16, 256]
    int T, int seq_start, int topk, float scale, int q_stride
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int h = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int q_pos = seq_start + t;
    const uint4* q4 = reinterpret_cast<const uint4*>(q + (int64_t)t * q_stride + (int64_t)h * 256);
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

// 16-warp shared-KV FP8 E4M3FN MQA Attention for B concurrent slots x step_t tokens (HQ=16, D=256):
// Grid: (step_t, B), Block: (512 = 16 warps). 16x less KV DRAM/L2 traffic than 1-warp-per-head!
__global__ void __launch_bounds__(512, 2) nemo_dsa_mqa_attn_batched_fp8_shared_kernel(
    const __nv_bfloat16* __restrict__ q,                 // [B, step_t, q_stride]
    const uint8_t* const* __restrict__ k_ptrs,           // [B] -> [max_ctx, 256] FP8
    const uint8_t* const* __restrict__ v_ptrs,           // [B] -> [max_ctx, 256] FP8
    const float* const* __restrict__ k_scale_ptrs,       // [B] -> [max_ctx]
    const float* const* __restrict__ v_scale_ptrs,       // [B] -> [max_ctx]
    const int32_t* __restrict__ seq_starts,              // [B]
    const int32_t* __restrict__ topk_indices,            // optional [B * step_t, topk]
    const int32_t* __restrict__ use_topk_flags,          // [B]
    __nv_bfloat16* __restrict__ out,                     // [B, step_t, 16, 256]
    int B, int step_t, int topk, float scale, int q_stride
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= step_t || b >= B) return;
    int h = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int q_pos = seq_starts[b] + t;
    int kv_len = q_pos + 1;
    int use_topk = (topk_indices != nullptr && use_topk_flags != nullptr && use_topk_flags[b] != 0 && kv_len > topk);
    int n_keys = use_topk ? topk : kv_len;

    const uint8_t* k_cache = k_ptrs[b];
    const uint8_t* v_cache = v_ptrs[b];
    const float* k_scales = k_scale_ptrs[b];
    const float* v_scales = v_scale_ptrs[b];
    int flat_t = b * step_t + t;
    const int32_t* idx_row = use_topk ? (topk_indices + (int64_t)flat_t * topk) : nullptr;

    const uint4* q4 = reinterpret_cast<const uint4*>(q + (int64_t)flat_t * q_stride + (int64_t)h * 256);
    uint4 qv = q4[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qb[i]);
        q_reg[2 * i]     = f.x;
        q_reg[2 * i + 1] = f.y;
    }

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
    uint4* out4 = reinterpret_cast<uint4*>(out + ((int64_t)flat_t * 16 + h) * 256);
    out4[lane] = ov;
}

// Key-parallel variant: one CTA per 64 keys instead of one CTA (= one SM) for all <= 2048 keys.
// Each CTA leaves its softmax partial (max, sum, weighted V) in `part_*`; the merge kernel combines them.
// Partition bounds depend only on the key index, never on B / step_t.
// Grid: (step_t, B, n_parts), Block: (512 = 16 warps).
constexpr int NEMO_DSA_PART_KEYS = 64;
__global__ void __launch_bounds__(512, 2) nemo_dsa_mqa_attn_batched_fp8_split_kernel(
    const __nv_bfloat16* __restrict__ q,                 // [B, step_t, q_stride]
    const uint8_t* const* __restrict__ k_ptrs,           // [B] -> [max_ctx, 256] FP8
    const uint8_t* const* __restrict__ v_ptrs,           // [B] -> [max_ctx, 256] FP8
    const float* const* __restrict__ k_scale_ptrs,       // [B] -> [max_ctx]
    const float* const* __restrict__ v_scale_ptrs,       // [B] -> [max_ctx]
    const int32_t* __restrict__ seq_starts,              // [B]
    const int32_t* __restrict__ topk_indices,            // optional [B * step_t, topk]
    const int32_t* __restrict__ use_topk_flags,          // [B]
    float* __restrict__ part_o,                          // [B * step_t, n_parts, 16, 256]
    float2* __restrict__ part_ml,                        // [B * step_t, n_parts, 16] (max, sum)
    int B, int step_t, int topk, float scale, int q_stride
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= step_t || b >= B) return;
    int h = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int q_pos = seq_starts[b] + t;
    int kv_len = q_pos + 1;
    int use_topk = (topk_indices != nullptr && use_topk_flags != nullptr && use_topk_flags[b] != 0 && kv_len > topk);
    int n_keys = use_topk ? topk : kv_len;
    int part = blockIdx.z;
    int j_begin = part * NEMO_DSA_PART_KEYS;
    if (j_begin >= n_keys) return;
    if (part + 1 < (int)gridDim.z && n_keys > j_begin + NEMO_DSA_PART_KEYS) n_keys = j_begin + NEMO_DSA_PART_KEYS;

    const uint8_t* k_cache = k_ptrs[b];
    const uint8_t* v_cache = v_ptrs[b];
    const float* k_scales = k_scale_ptrs[b];
    const float* v_scales = v_scale_ptrs[b];
    int flat_t = b * step_t + t;
    const int32_t* idx_row = use_topk ? (topk_indices + (int64_t)flat_t * topk) : nullptr;

    const uint4* q4 = reinterpret_cast<const uint4*>(q + (int64_t)flat_t * q_stride + (int64_t)h * 256);
    uint4 qv = q4[lane];
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qb[i]);
        q_reg[2 * i]     = f.x;
        q_reg[2 * i + 1] = f.y;
    }

    __shared__ uint2 s_k[16][32]; // 4 KiB
    __shared__ uint2 s_v[16][32]; // 4 KiB
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];
    __shared__ int s_valid[16];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int j0 = j_begin; j0 < n_keys; j0 += 16) {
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

    int64_t slot = ((int64_t)flat_t * gridDim.z + part) * 16 + h;
    float4* po = reinterpret_cast<float4*>(part_o + slot * 256 + lane * 8);
    po[0] = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
    po[1] = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
    if (lane == 0) part_ml[slot] = make_float2(m_i, l_i);
}

// Grid: (step_t, B), Block: (512 = 16 heads x 32 lanes)
__global__ void nemo_dsa_mqa_attn_merge_kernel(
    const float* __restrict__ part_o, const float2* __restrict__ part_ml,
    const int32_t* __restrict__ seq_starts, const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ use_topk_flags,
    __nv_bfloat16* __restrict__ out,                     // [B, step_t, 16, 256]
    int B, int step_t, int topk, int n_parts
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= step_t || b >= B) return;
    int h = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_len = seq_starts[b] + t + 1;
    bool use_topk = topk_indices != nullptr && use_topk_flags != nullptr && use_topk_flags[b] != 0 && kv_len > topk;
    int n_used = ((use_topk ? topk : kv_len) + NEMO_DSA_PART_KEYS - 1) / NEMO_DSA_PART_KEYS;
    if (n_used > n_parts) n_used = n_parts;
    int flat_t = b * step_t + t;
    int64_t slot0 = (int64_t)flat_t * n_parts * 16 + h;

    float m = -FLT_MAX;
    for (int p = 0; p < n_used; ++p) m = fmaxf(m, part_ml[slot0 + p * 16].x);
    float l = 0.0f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int p = 0; p < n_used; ++p) {
        float2 ml = part_ml[slot0 + p * 16];
        float a = expf(ml.x - m); // exactly 1 for a single partition
        const float4* po = reinterpret_cast<const float4*>(part_o + (slot0 + p * 16) * 256 + lane * 8);
        float4 o0 = po[0], o1 = po[1];
        l = fmaf(a, ml.y, l);
        o[0] = fmaf(a, o0.x, o[0]); o[1] = fmaf(a, o0.y, o[1]); o[2] = fmaf(a, o0.z, o[2]); o[3] = fmaf(a, o0.w, o[3]);
        o[4] = fmaf(a, o1.x, o[4]); o[5] = fmaf(a, o1.y, o[5]); o[6] = fmaf(a, o1.z, o[6]); o[7] = fmaf(a, o1.w, o[7]);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(o[2 * i] * inv_l, o[2 * i + 1] * inv_l);
    reinterpret_cast<uint4*>(out + ((int64_t)flat_t * 16 + h) * 256)[lane] = ov;
}

// ---------------------------------------------------------------------------
// Multi-CTA batched top-K: each score row is cut into NEMO_TOPK_PARTS ranges (one CTA each).
//   range -> global min/max -> per-part 256-bin histogram -> prefix-sum gather.
// Same selection rule as nemo_dsa_topk_select_batched_kernel (all bins above the split bin, then the
// split bin until K), but the output order is deterministic and the split bin fills by lowest index.
// Grid: (NEMO_TOPK_PARTS, step_t, B), Block: 256.
constexpr int NEMO_TOPK_PARTS = 32;

struct NemoTopkRow { int row, n, lo, hi; bool active; };
__device__ __forceinline__ NemoTopkRow nemo_topk_row(
    const int32_t* seq_starts, const int32_t* use_topk, int B, int step_t, int scores_stride
) {
    NemoTopkRow r;
    int part = blockIdx.x, t = blockIdx.y, b = blockIdx.z;
    r.active = b < B && t < step_t && use_topk[b] != 0;
    r.row = b * step_t + t;
    r.n = r.active ? min(seq_starts[b] + t + 1, scores_stride) : 0;
    int len = (r.n + NEMO_TOPK_PARTS - 1) / NEMO_TOPK_PARTS;
    r.lo = min(part * len, r.n);
    r.hi = min(r.lo + len, r.n);
    return r;
}
__device__ __forceinline__ int nemo_topk_bin(float v, float hi, float inv_span) {
    int bin = (int)((hi - v) * inv_span);
    return min(max(bin, 0), 255);
}
__device__ __forceinline__ void nemo_topk_range(const float2* mm, int row, float& hi, float& inv_span) {
    float lo = FLT_MAX; hi = -FLT_MAX;
    for (int p = 0; p < NEMO_TOPK_PARTS; ++p) {
        float2 v = mm[row * NEMO_TOPK_PARTS + p];
        lo = fminf(lo, v.x); hi = fmaxf(hi, v.y);
    }
    inv_span = (hi > lo) ? (255.0f / (hi - lo)) : 0.0f;
}

__global__ void nemo_dsa_topk_range_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ seq_starts, const int32_t* __restrict__ use_topk,
    float2* __restrict__ part_mm, int B, int step_t, int scores_stride, int K
) {
    NemoTopkRow r = nemo_topk_row(seq_starts, use_topk, B, step_t, scores_stride);
    if (!r.active || r.n <= K) return;
    const float* row = scores + (int64_t)r.row * scores_stride;
    __shared__ float2 s_mm[8];
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int i = r.lo + threadIdx.x; i < r.hi; i += 256) { lo = fminf(lo, row[i]); hi = fmaxf(hi, row[i]); }
    for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffff, lo, off));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, off));
    }
    if ((threadIdx.x & 31) == 0) s_mm[threadIdx.x >> 5] = make_float2(lo, hi);
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 8; ++w) { lo = fminf(lo, s_mm[w].x); hi = fmaxf(hi, s_mm[w].y); }
        part_mm[r.row * NEMO_TOPK_PARTS + blockIdx.x] = make_float2(lo, hi);
    }
}

__global__ void nemo_dsa_topk_hist_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ seq_starts, const int32_t* __restrict__ use_topk,
    const float2* __restrict__ part_mm, int32_t* __restrict__ part_hist, int B, int step_t, int scores_stride, int K
) {
    NemoTopkRow r = nemo_topk_row(seq_starts, use_topk, B, step_t, scores_stride);
    if (!r.active || r.n <= K) return;
    const float* row = scores + (int64_t)r.row * scores_stride;
    float hi, inv_span;
    nemo_topk_range(part_mm, r.row, hi, inv_span);
    __shared__ int s_hist[256];
    s_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i = r.lo + threadIdx.x; i < r.hi; i += 256) atomicAdd(&s_hist[nemo_topk_bin(row[i], hi, inv_span)], 1);
    __syncthreads();
    part_hist[(r.row * NEMO_TOPK_PARTS + blockIdx.x) * 256 + threadIdx.x] = s_hist[threadIdx.x];
}

__global__ void nemo_dsa_topk_gather_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ seq_starts, const int32_t* __restrict__ use_topk,
    const float2* __restrict__ part_mm, const int32_t* __restrict__ part_hist, int32_t* __restrict__ topk_out,
    int B, int step_t, int scores_stride, int K
) {
    NemoTopkRow r = nemo_topk_row(seq_starts, use_topk, B, step_t, scores_stride);
    if (!r.active) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, part = blockIdx.x;
    int32_t* out = topk_out + (int64_t)r.row * K;
    if (r.n <= K) {
        for (int i = part * 256 + tid; i < K; i += NEMO_TOPK_PARTS * 256) out[i] = (i < r.n) ? i : -1;
        return;
    }
    const float* row = scores + (int64_t)r.row * scores_stride;
    float hi, inv_span;
    nemo_topk_range(part_mm, r.row, hi, inv_span);

    // This thread's bin: count over all parts, and over the parts before this one.
    __shared__ int s_tot[256], s_before[256];
    __shared__ int s_base[3]; // split bin, first output slot for bins above it, first slot for the split bin
    int tot = 0, before = 0;
    for (int p = 0; p < NEMO_TOPK_PARTS; ++p) {
        int v = part_hist[(r.row * NEMO_TOPK_PARTS + p) * 256 + tid];
        tot += v;
        if (p < part) before += v;
    }
    s_tot[tid] = tot; s_before[tid] = before;
    __syncthreads();
    if (tid == 0) {
        int acc = 0, bef = 0, sb = 0;
        while (sb < 255 && acc + s_tot[sb] < K) { acc += s_tot[sb]; bef += s_before[sb]; ++sb; }
        s_base[0] = sb; s_base[1] = bef; s_base[2] = acc + s_before[sb];
    }
    __syncthreads();
    int sb = s_base[0], o_hi = s_base[1], o_eq = s_base[2];

    __shared__ int2 s_cnt[8];
    for (int i0 = r.lo; i0 < r.hi; i0 += 256) {
        int i = i0 + tid;
        int bin = (i < r.hi) ? nemo_topk_bin(row[i], hi, inv_span) : 256;
        unsigned m_hi = __ballot_sync(0xffffffff, bin < sb);
        unsigned m_eq = __ballot_sync(0xffffffff, bin == sb);
        if (lane == 0) s_cnt[wid] = make_int2(__popc(m_hi), __popc(m_eq));
        __syncthreads();
        int pre_hi = 0, pre_eq = 0, all_hi = 0, all_eq = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int2 c = s_cnt[w];
            if (w < wid) { pre_hi += c.x; pre_eq += c.y; }
            all_hi += c.x; all_eq += c.y;
        }
        unsigned below = (1u << lane) - 1u;
        if (bin < sb) out[o_hi + pre_hi + __popc(m_hi & below)] = i;
        else if (bin == sb) {
            int dst = o_eq + pre_eq + __popc(m_eq & below);
            if (dst < K) out[dst] = i;
        }
        o_hi += all_hi; o_eq += all_eq;
        __syncthreads();
    }
}

// Tensor-Core indexer scores (D=128, H=4, step_t <= 16): 16 keys x 16 queries per mma instead of one
// warp reduction per (key, query). E4M3 -> BF16 is exact, so only the summation order changes.
// Grid: (256, B), Block: 128 (4 warps, 16 keys each per iteration).
__global__ void nemo_dsa_indexer_scores_batched_fp8_tc_kernel(
    const __nv_bfloat16* __restrict__ q,             // [B * step_t, 4, 128]
    const __nv_bfloat16* __restrict__ w,             // [B * step_t, 4]
    const uint8_t* const* __restrict__ k_ptrs, const float* const* __restrict__ k_scale_ptrs, // [B]
    const int32_t* __restrict__ seq_starts, const int32_t* __restrict__ use_topk,              // [B]
    float* __restrict__ scores,                      // [B * step_t, scores_stride]
    int B, int step_t, int scores_stride, float w_scale
) {
    using namespace nvcuda;
    int b = blockIdx.y;
    if (b >= B || use_topk[b] == 0) return;
    int s0 = seq_starts[b];
    int se = min(s0 + step_t, scores_stride);
    const uint8_t* k_cache = k_ptrs[b];
    const float* k_scale = k_scale_ptrs[b];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if ((int)blockIdx.x * 64 >= se) return;

    __shared__ __align__(16) __nv_bfloat16 s_q[64][128];
    __shared__ float s_w[16][4];
    __shared__ __align__(16) __nv_bfloat16 s_k[4][16][128];
    __shared__ __align__(16) float s_dot[4][16][16];
    int n_tiles = (step_t + 3) >> 2; // 4 tokens x 4 heads per tile
    const uint4* q_src = reinterpret_cast<const uint4*>(q + (int64_t)b * step_t * 512);
    for (int i = tid; i < n_tiles * 4 * 64; i += 128)
        reinterpret_cast<uint4*>(&s_q[0][0])[i] = (i < step_t * 64) ? __ldg(&q_src[i]) : make_uint4(0, 0, 0, 0);
    if (tid < step_t * 4)
        s_w[tid >> 2][tid & 3] = __bfloat162float(__ldg(&w[(int64_t)b * step_t * 4 + tid])) * w_scale;
    __syncthreads();

    for (int j0 = (blockIdx.x * 4 + wid) * 16; j0 < se; j0 += gridDim.x * 64) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int e = lane * 4 + u; // 16-element group inside the 16 x 128 key block
            int r = e >> 3;
            uint4 kv = (j0 + r < se) ? __ldg(&reinterpret_cast<const uint4*>(k_cache + (int64_t)j0 * 128)[e]) : make_uint4(0, 0, 0, 0);
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kv);
            uint4 o[2];
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(o);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { float2 f = nemo_fp8x2_to_float2(kp[i]); ob[i] = __floats2bfloat162_rn(f.x, f.y); }
            uint4* dst = reinterpret_cast<uint4*>(&s_k[wid][r][(e & 7) * 16]);
            dst[0] = o[0]; dst[1] = o[1];
        }
        __syncwarp();
        for (int n = 0; n < n_tiles; ++n) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_k[wid][0][k * 16], 128);
                wmma::load_matrix_sync(fb, &s_q[n * 16][k * 16], 128);
                wmma::mma_sync(c, fa, fb, c);
            }
            wmma::store_matrix_sync(&s_dot[wid][0][0], c, 16, wmma::mem_row_major);
            __syncwarp();
            int j = j0 + (lane & 15);
            if (j < se) {
                float ks = __ldg(&k_scale[j]);
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    int ti = (lane >> 4) * 2 + u, t = n * 4 + ti;
                    if (t >= step_t) continue;
                    float total = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float dot = s_dot[wid][lane & 15][ti * 4 + h];
                        total = fmaf(s_w[t][h], dot > 0.0f ? dot * ks : 0.0f, total);
                    }
                    scores[(int64_t)(b * step_t + t) * scores_stride + j] = (j > s0 + t) ? -FLT_MAX : total;
                }
            }
            __syncwarp();
        }
    }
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
    if (D == 128) {
        uint2 kv = __ldg(&reinterpret_cast<const uint2*>(k_row)[lane]);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float2 kf0 = __bfloat1622float2(kb[0]);
        float2 kf1 = __bfloat1622float2(kb[1]);
        for (int h = 0; h < H; ++h) {
            const uint2* q2 = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128);
            uint2 qv = __ldg(&q2[lane]);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float2 qf0 = __bfloat1622float2(qb[0]);
            float2 qf1 = __bfloat1622float2(qb[1]);
            float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float r = dot > 0.0f ? dot : 0.0f;
                float wh = __bfloat162float(w[(int64_t)t * H + h]) * w_scale;
                total = fmaf(wh, r, total);
            }
        }
    } else {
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

    // Pass 2: 256-bin histogram from hi -> lo (cache bins in 8 KiB SMEM when n <= 8192 -> zero DRAM re-reads!)
    __shared__ int s_hist[256];
    __shared__ uint8_t s_bin[8192];
    const bool use_sbin = (n <= 8192);
    s_hist[threadIdx.x] = 0;
    __syncthreads();
    float inv_span = (hi > lo) ? (255.0f / (hi - lo)) : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int bin = (int)((hi - row[i]) * inv_span);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (use_sbin) s_bin[i] = (uint8_t)bin;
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
    if (use_sbin) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if ((int)s_bin[i] < sb) {
                int dst = atomicAdd(&s_write_cnt, 1);
                if (dst < K) out[dst] = i;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if (s_write_cnt >= K) break;
            if ((int)s_bin[i] == sb) {
                int dst = atomicAdd(&s_write_cnt, 1);
                if (dst < K) out[dst] = i;
            }
        }
    } else {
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
}

// Batched CUDA-graph-compatible DSA indexer scoring:
// Fixed grid dim3(256, B), Block 128 (4 warps). Reads k_cache[j] ONCE across all step_t tokens!
__global__ void nemo_dsa_indexer_scores_batched_kernel(
    const __nv_bfloat16* __restrict__ q,             // [B * step_t, H, D]
    const __nv_bfloat16* __restrict__ w,             // [B * step_t, H]
    const __nv_bfloat16* const* __restrict__ k_ptrs, // [B]
    const int32_t* __restrict__ seq_starts,          // [B]
    const int32_t* __restrict__ use_topk,            // [B]
    float* __restrict__ scores,                      // [B * step_t, scores_stride]
    int B, int step_t, int H, int D, int scores_stride, float w_scale
) {
    int b = blockIdx.y;
    if (b >= B || use_topk[b] == 0) return;

    int s0 = seq_starts[b];
    int se = s0 + step_t;
    if (se > scores_stride) se = scores_stride;
    const __nv_bfloat16* k_cache = k_ptrs[b];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int j_step = gridDim.x * 4;

    if (D == 128 && H == 4 && step_t <= 4) {
        __shared__ __align__(16) __nv_bfloat16 s_q[4][4][128];
        __shared__ float s_w[4][4];
        int q_elems_u2 = step_t * 4 * 32; // uint2 = 4 bf16 -> 32 uint2s per (t, h)
        const uint2* q_src = reinterpret_cast<const uint2*>(q + (int64_t)b * step_t * 4 * 128);
        uint2* q_dst = reinterpret_cast<uint2*>(&s_q[0][0][0]);
        for (int i = tid; i < q_elems_u2; i += 128) {
            q_dst[i] = __ldg(&q_src[i]);
        }
        if (tid < step_t * 4) {
            int t = tid >> 2;
            int h = tid & 3;
            s_w[t][h] = __bfloat162float(__ldg(&w[((int64_t)b * step_t + t) * 4 + h])) * w_scale;
        }
        __syncthreads();

        for (int j = blockIdx.x * 4 + warp_id; j < se; j += j_step) {
            uint2 kv = __ldg(&reinterpret_cast<const uint2*>(k_cache + (int64_t)j * 128)[lane]);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float2 kf0 = __bfloat1622float2(kb[0]);
            float2 kf1 = __bfloat1622float2(kb[1]);

            for (int t = 0; t < step_t; ++t) {
                int64_t out_idx = (int64_t)(b * step_t + t) * scores_stride + j;
                if (j > s0 + t) {
                    if (lane == 0) scores[out_idx] = -FLT_MAX;
                    continue;
                }
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    uint2 qv = reinterpret_cast<const uint2*>(s_q[t][h])[lane];
                    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                    float2 qf0 = __bfloat1622float2(qb[0]);
                    float2 qf1 = __bfloat1622float2(qb[1]);
                    float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
                    dot = warp_reduce_sum(dot);
                    if (lane == 0) {
                        float r = dot > 0.0f ? dot : 0.0f;
                        total = fmaf(s_w[t][h], r, total);
                    }
                }
                if (lane == 0) scores[out_idx] = total;
            }
        }
        return;
    }

    for (int j = blockIdx.x * 4 + warp_id; j < se; j += j_step) {
        const __nv_bfloat16* k_row = k_cache + (int64_t)j * D;
        for (int t = 0; t < step_t; ++t) {
            int64_t out_idx = (int64_t)(b * step_t + t) * scores_stride + j;
            if (j > s0 + t) {
                if (lane == 0) scores[out_idx] = -FLT_MAX;
                continue;
            }
            float total = 0.0f;
            for (int h = 0; h < H; ++h) {
                const __nv_bfloat16* q_row = q + (((int64_t)b * step_t + t) * H + h) * D;
                float dot = 0.0f;
                for (int d = lane; d < D; d += 32) {
                    dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float r = dot > 0.0f ? dot : 0.0f;
                    float wh = __bfloat162float(w[((int64_t)b * step_t + t) * H + h]) * w_scale;
                    total = fmaf(wh, r, total);
                }
            }
            if (lane == 0) scores[out_idx] = total;
        }
    }
}

// Batched CUDA-graph-compatible top-K selection (K <= 2048).
// Grid: dim3(step_t, B), Block: 256. Uses 32 KiB SMEM bin cache for n <= 32768.
__global__ void nemo_dsa_topk_select_batched_kernel(
    const float* __restrict__ scores,       // [B * step_t, scores_stride]
    const int32_t* __restrict__ seq_starts, // [B]
    const int32_t* __restrict__ use_topk,   // [B]
    int32_t* __restrict__ topk_out,         // [B * step_t, K]
    int B, int step_t, int scores_stride, int K
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (b >= B || t >= step_t || use_topk[b] == 0) return;

    int n = seq_starts[b] + t + 1;
    if (n > scores_stride) n = scores_stride;
    int row_idx = b * step_t + t;
    const float* row = scores + (int64_t)row_idx * scores_stride;
    int32_t* out = topk_out + (int64_t)row_idx * K;

    if (n <= K) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            out[i] = (i < n) ? i : -1;
        }
        return;
    }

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

    __shared__ int s_hist[256];
    __shared__ uint8_t s_bin[32768];
    const bool use_sbin = (n <= 32768);
    s_hist[threadIdx.x] = 0;
    __syncthreads();
    float inv_span = (hi > lo) ? (255.0f / (hi - lo)) : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int bin = (int)((hi - row[i]) * inv_span);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (use_sbin) s_bin[i] = (uint8_t)bin;
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();

    __shared__ int s_split_bin;
    __shared__ int s_write_cnt;
    if (threadIdx.x == 0) {
        int acc = 0;
        int sb = 255;
        for (int bi = 0; bi < 256; ++bi) {
            acc += s_hist[bi];
            if (acc >= K) { sb = bi; break; }
        }
        s_split_bin = sb;
        s_write_cnt = 0;
    }
    __syncthreads();
    int sb = s_split_bin;

    if (use_sbin) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if ((int)s_bin[i] < sb) {
                int dst = atomicAdd(&s_write_cnt, 1);
                if (dst < K) out[dst] = i;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            if (s_write_cnt >= K) break;
            if ((int)s_bin[i] == sb) {
                int dst = atomicAdd(&s_write_cnt, 1);
                if (dst < K) out[dst] = i;
            }
        }
    } else {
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

// ============================================================================
// 6b. Fused FP8 Tensor-Core DSA Indexer (Zero [T,S]/[T,4,S] Global Memory!)
// ============================================================================
__device__ __forceinline__ void nemo_mma_m16n8k32_fp8(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Monotonic 256-bin mapping for finite float scores (branchless on positive scores):
//   0..30: negative scores (log2 spaced, 2 steps/exp)
//   31:    score == 0.0f
//   32..255: positive scores [2^-5 .. 2^9) (16 steps/exp -> ~4.4% relative width)
__device__ __forceinline__ int nemo_dsa_score_to_bin256(float s) {
    if (!(s == s)) return 0; // NaN guard
    if (s > 0.0f) {
        uint32_t u = __float_as_uint(s);
        int raw = (int)(u >> 19) - ((127 - 5) << 4);
        if (raw < 0) raw = 0;
        if (raw > 223) raw = 223;
        return 32 + raw;
    }
    if (s == 0.0f) return 31;
    uint32_t u = __float_as_uint(-s);
    int raw = (int)(u >> 22) - ((127 - 7) << 1);
    if (raw < 0) raw = 0;
    if (raw > 30) raw = 30;
    return 30 - raw;
}

// Fused LayerNorm + affine + FP8 E4M3 quantization + K-cache write for DSA indexer K (D=128)
// Grid: (T), Block: (32 = 1 warp per token, 4 elems/lane)
__global__ void nemo_idx_k_layernorm_write_fp8_kernel(
    const __nv_bfloat16* __restrict__ raw,     // [T, 128]
    const __nv_bfloat16* __restrict__ w,       // [128]
    const __nv_bfloat16* __restrict__ b,       // [128]
    uint8_t* __restrict__ dst_fp8,             // [max_ctx, 128]
    float* __restrict__ dst_scale,             // [max_ctx]
    int T, int seq_start, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x; // 0..31
    const __nv_bfloat16* r = raw + (int64_t)t * 128;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(r[lane + i * 32]);
        sum += v[i];
    }
    sum = warp_reduce_sum(sum);
    float mean = sum * (1.0f / 128.0f);

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d = v[i] - mean;
        v[i] = d;
        var_sum = fmaf(d, d, var_sum);
    }
    var_sum = warp_reduce_sum(var_sum);
    float inv_std = rsqrtf(var_sum * (1.0f / 128.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        v[i] = fmaf(v[i] * inv_std, __bfloat162float(w[c]), __bfloat162float(b[c]));
        amax = fmaxf(amax, fabsf(v[i]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float sc = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;

    int pos = seq_start + t;
    if (lane == 0) dst_scale[pos] = sc;
    uint8_t* out_row = dst_fp8 + (int64_t)pos * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 q(v[i] * inv_sc);
        out_row[lane + i * 32] = q.__x;
    }
}

// Batched CUDA-graph-compatible fused LayerNorm + FP8 E4M3 K-cache write for DSA indexer K (D=128)
// Grid: (B * step_t), Block: (32)
__global__ void nemo_idx_k_layernorm_write_batched_fp8_kernel(
    const __nv_bfloat16* __restrict__ raw,          // [B * step_t, 128]
    const __nv_bfloat16* __restrict__ w,            // [128]
    const __nv_bfloat16* __restrict__ b,            // [128]
    uint8_t* const* __restrict__ dst_fp8_ptrs,      // [B]
    float* const* __restrict__ dst_scale_ptrs,      // [B]
    const int32_t* __restrict__ seq_starts,         // [B]
    int B, int step_t, float eps
) {
    int idx = blockIdx.x;
    if (idx >= B * step_t) return;
    int slot = idx / step_t;
    int s_off = idx - slot * step_t;
    int lane = threadIdx.x;
    const __nv_bfloat16* r = raw + (int64_t)idx * 128;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(r[lane + i * 32]);
        sum += v[i];
    }
    sum = warp_reduce_sum(sum);
    float mean = sum * (1.0f / 128.0f);

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d = v[i] - mean;
        v[i] = d;
        var_sum = fmaf(d, d, var_sum);
    }
    var_sum = warp_reduce_sum(var_sum);
    float inv_std = rsqrtf(var_sum * (1.0f / 128.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane + i * 32;
        v[i] = fmaf(v[i] * inv_std, __bfloat162float(w[c]), __bfloat162float(b[c]));
        amax = fmaxf(amax, fabsf(v[i]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float sc = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;

    int pos = seq_starts[slot] + s_off;
    if (lane == 0) dst_scale_ptrs[slot][pos] = sc;
    uint8_t* out_row = dst_fp8_ptrs[slot] + (int64_t)pos * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 q(v[i] * inv_sc);
        out_row[lane + i * 32] = q.__x;
    }
}

// Quantize Q [T, 4, 128] BF16 -> q_fp8 [T, 4, 128] E4M3 + wq_eff [T, 4] FP32
// and zero hist[T, 256], gt_cnt[T], eq_cnt[T] in one launch!
// Grid: (T), Block: (128 = 4 warps, 1 warp per head)
__global__ void nemo_dsa_idx_q_quant_and_zero_kernel(
    const __nv_bfloat16* __restrict__ q,   // [T, 4, 128]
    const __nv_bfloat16* __restrict__ w,   // [T, 4]
    uint8_t* __restrict__ q_fp8,           // [T, 4, 128]
    float* __restrict__ wq_eff,            // [T, 4]
    int32_t* __restrict__ hist,            // [T, 256]
    int32_t* __restrict__ gt_cnt,          // [T]
    int32_t* __restrict__ eq_cnt,          // [T]
    int T, float w_scale
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int h = tid >> 5;      // 0..3
    int lane = tid & 31;   // 0..31

    // Zero hist[t, 0..255] + counters
    hist[(int64_t)t * 256 + tid] = 0;
    hist[(int64_t)t * 256 + tid + 128] = 0;
    if (tid == 0) {
        gt_cnt[t] = 0;
        eq_cnt[t] = 0;
    }

    const __nv_bfloat16* qr = q + ((int64_t)t * 4 + h) * 128;
    float v[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(qr[lane + i * 32]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float sc = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    if (lane == 0) {
        wq_eff[(int64_t)t * 4 + h] = __bfloat162float(w[(int64_t)t * 4 + h]) * w_scale * sc;
    }
    uint8_t* qout = q_fp8 + ((int64_t)t * 4 + h) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 qv(v[i] * inv_sc);
        qout[lane + i * 32] = qv.__x;
    }
}

// Exact lower-bound float score for bin `sb` in nemo_dsa_score_to_bin256 (0 false negatives!)
__device__ __forceinline__ float nemo_dsa_bin256_to_min_score(int sb) {
    if (sb <= 30) return -FLT_MAX;
    if (sb == 31) return 0.0f;
    if (sb == 32) return 1e-38f;
    int raw = sb - 32;
    if (raw > 223) raw = 223;
    return __uint_as_float((uint32_t)(raw + ((127 - 5) << 4)) << 19);
}

// Pass 1: Fused FP8 Tensor-Core Q@K^T + ReLU + head-sum + causal mask -> SMEM uint16 histogram -> global hist[T, 256]
// ZERO [T, S] or [T, 4, S] global memory!
// Q is cached in registers (a_reg[2][4][4]) across the entire j_tile loop, allowing s_Q to union with
// double-buffered s_K[2][64*128] (total SMEM 33.8 KiB -> 2-3 CTAs/SM, 0 Q SMEM reads in inner loop),
// and __match_any_sync coalesces SMEM histogram atomics across the 4 tid_g lanes of each token!
// Grid: (ceil(T / 32), ceil(S / keys_per_cta)) — M fastest so all SMs share the SAME K_fp8 slice in L2!
__global__ void __launch_bounds__(256, 2) nemo_dsa_indexer_fp8_pass1_hist_kernel(
    const uint8_t* __restrict__ q_fp8,   // [T, 4, 128]
    const float* __restrict__ wq_eff,    // [T, 4]
    const uint8_t* __restrict__ k_fp8,   // [S, 128]
    const float* __restrict__ k_scale,   // [S]
    int32_t* __restrict__ hist,          // [T, 256]
    int T, int S, int seq_start, int keys_per_cta, int K
) {
    int t_cta = blockIdx.x * 32;
    int j_cta_start = blockIdx.y * keys_per_cta;
    int t_max_glob = t_cta + 31;
    if (t_max_glob >= T) t_max_glob = T - 1;
    if (seq_start + t_max_glob + 1 <= K) return;
    if (j_cta_start > seq_start + t_max_glob) return;
    int j_cta_end = j_cta_start + keys_per_cta;
    if (j_cta_end > S) j_cta_end = S;
    int max_valid_j = seq_start + t_max_glob + 1;
    if (j_cta_end > max_valid_j) j_cta_end = max_valid_j;

    __shared__ __align__(16) uint8_t s_Q[128 * 128];     // 16384 B: [128][128] XOR-swizzled
    __shared__ __align__(16) uint8_t s_K[64 * 128];      //  8192 B: [64][128] XOR-swizzled (keeps SMEM 41 KiB -> 2 CTAs/SM!)
    __shared__ uint32_t s_hist_u32[32 * 128];            // 16384 B: [32][128] packed uint16 pairs
    __shared__ float s_wq[128];                          //   512 B
    __shared__ float s_ksc[64];                          //   256 B

    int tid = threadIdx.x;
    int wid = tid >> 5;       // 0..7
    int lane = tid & 31;      // 0..31
    int wm = wid >> 1;        // 0..3 (8 tokens = 32 Q-rows = 2 m16 tiles each)
    int wn = wid & 1;         // 0..1 (32 keys each)
    int groupID = lane >> 2;  // 0..7
    int tid_g = lane & 3;     // 0..3
    int mi_base = wm * 2;

    // Zero SMEM histogram (4096 uint32s = 16 iters per thread)
    #pragma unroll
    for (int idx = tid; idx < 32 * 128; idx += 256) {
        s_hist_u32[idx] = 0u;
    }

    // Load Q_fp8 [32 tokens x 4 heads = 128 rows, 128 cols] into s_Q with XOR-swizzle ONCE per CTA!
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256) {
        int r = idx >> 3;        // 0..127
        int c16 = idx & 7;       // 0..7
        int t_glob = t_cta + (r >> 2);
        int swz_c = c16 ^ (r & 7);
        uint4 v = (t_glob < T)
            ? __ldg(reinterpret_cast<const uint4*>(q_fp8 + ((int64_t)t_cta * 4 + r) * 128 + c16 * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_Q + r * 128 + swz_c * 16) = v;
    }
    if (tid < 128) {
        int t_glob = t_cta + (tid >> 2);
        s_wq[tid] = (t_glob < T) ? __ldg(&wq_eff[(int64_t)t_cta * 4 + tid]) : 0.0f;
    }

    __syncthreads();

    int zero_cnt[2][2] = {{0,0},{0,0}};

    for (int j_tile = j_cta_start; j_tile < j_cta_end; j_tile += 64) {
        #pragma unroll
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            int r = idx >> 3;
            int c16 = idx & 7;
            int j_glob = j_tile + r;
            int swz_c = c16 ^ (r & 7);
            uint4 v = (j_glob < j_cta_end)
                ? __ldg(reinterpret_cast<const uint4*>(k_fp8 + (int64_t)j_glob * 128 + c16 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(s_K + r * 128 + swz_c * 16) = v;
        }
        if (tid < 64) {
            int j_glob = j_tile + tid;
            s_ksc[tid] = (j_glob < j_cta_end) ? __ldg(&k_scale[j_glob]) : 0.0f;
        }
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

        #pragma unroll
        for (int k_it = 0; k_it < 4; ++k_it) {
            int c16_a = k_it * 2 + ((lane & 16) ? 1 : 0);
            int c16_b = k_it * 2 + ((lane & 8) ? 1 : 0);
            int b_sub_r = ((lane & 16) ? 8 : 0) + (lane & 7);
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int kr = wn * 32 + np * 16 + b_sub_r;
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(s_K + kr * 128 + ((c16_b ^ (kr & 7)) << 4)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0[np * 2 + 0]), "=r"(b1[np * 2 + 0]), "=r"(b0[np * 2 + 1]), "=r"(b1[np * 2 + 1]) : "r"(ba));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int qr = (mi_base + mi) * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(s_Q + qr * 128 + ((c16_a ^ (qr & 7)) << 4)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    nemo_mma_m16n8k32_fp8(
                        acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                        a0, a1, a2, a3, b0[nj], b1[nj]
                    );
                }
            }
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int qr0 = (mi_base + mi) * 16 + groupID;
            int qr1 = qr0 + 8;
            float wq0 = s_wq[qr0];
            float wq1 = s_wq[qr1];
            int tok0_loc = qr0 >> 2;
            int tok1_loc = qr1 >> 2;
            int t0_glob = t_cta + tok0_loc;
            int t1_glob = t_cta + tok1_loc;
            int qpos0 = seq_start + t0_glob;
            int qpos1 = seq_start + t1_glob;

            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                float v0 = fmaxf(acc[mi][nj][0], 0.0f) * wq0;
                float v1 = fmaxf(acc[mi][nj][1], 0.0f) * wq0;
                float v2 = fmaxf(acc[mi][nj][2], 0.0f) * wq1;
                float v3 = fmaxf(acc[mi][nj][3], 0.0f) * wq1;

                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

                if ((groupID & 3) == 0) {
                    int j0_loc = wn * 32 + nj * 8 + tid_g * 2;
                    int j1_loc = j0_loc + 1;
                    int j0 = j_tile + j0_loc;
                    int j1 = j_tile + j1_loc;
                    float ks0 = s_ksc[j0_loc];
                    float ks1 = s_ksc[j1_loc];

                    if (t0_glob < T) {
                        if (j0 < j_cta_end && j0 <= qpos0) {
                            if (v0 == 0.0f) { zero_cnt[mi][0]++; }
                            else {
                                int bin = nemo_dsa_score_to_bin256(v0 * ks0);
                                atomicAdd(&s_hist_u32[tok0_loc * 128 + (bin >> 1)], (bin & 1) ? 0x00010000u : 1u);
                            }
                        }
                        if (j1 < j_cta_end && j1 <= qpos0) {
                            if (v1 == 0.0f) { zero_cnt[mi][0]++; }
                            else {
                                int bin = nemo_dsa_score_to_bin256(v1 * ks1);
                                atomicAdd(&s_hist_u32[tok0_loc * 128 + (bin >> 1)], (bin & 1) ? 0x00010000u : 1u);
                            }
                        }
                    }
                    if (t1_glob < T) {
                        if (j0 < j_cta_end && j0 <= qpos1) {
                            if (v2 == 0.0f) { zero_cnt[mi][1]++; }
                            else {
                                int bin = nemo_dsa_score_to_bin256(v2 * ks0);
                                atomicAdd(&s_hist_u32[tok1_loc * 128 + (bin >> 1)], (bin & 1) ? 0x00010000u : 1u);
                            }
                        }
                        if (j1 < j_cta_end && j1 <= qpos1) {
                            if (v3 == 0.0f) { zero_cnt[mi][1]++; }
                            else {
                                int bin = nemo_dsa_score_to_bin256(v3 * ks1);
                                atomicAdd(&s_hist_u32[tok1_loc * 128 + (bin >> 1)], (bin & 1) ? 0x00010000u : 1u);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Flush register zero_cnt into bin 31 (upper half of pair 15)
    if ((groupID & 3) == 0) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int qr0 = (mi_base + mi) * 16 + groupID;
            int tok0_loc = qr0 >> 2;
            int tok1_loc = (qr0 + 8) >> 2;
            if (zero_cnt[mi][0]) atomicAdd(&s_hist_u32[tok0_loc * 128 + 15], ((uint32_t)zero_cnt[mi][0]) << 16);
            if (zero_cnt[mi][1]) atomicAdd(&s_hist_u32[tok1_loc * 128 + 15], ((uint32_t)zero_cnt[mi][1]) << 16);
        }
    }
    __syncthreads();

    // Flush SMEM packed uint16 histogram -> global hist[T, 256]
    #pragma unroll
    for (int idx = tid; idx < 32 * 128; idx += 256) {
        int t_loc = idx >> 7;
        int pair = idx & 127;
        int t_glob = t_cta + t_loc;
        if (t_glob < T) {
            uint32_t p = s_hist_u32[idx];
            if (p) {
                uint32_t c0 = p & 0xFFFFu;
                uint32_t c1 = p >> 16;
                if (c0) atomicAdd(&hist[(int64_t)t_glob * 256 + (pair * 2)], (int)c0);
                if (c1) atomicAdd(&hist[(int64_t)t_glob * 256 + (pair * 2 + 1)], (int)c1);
            }
        }
    }
}

// Find split_bin[t] from global hist[T, 256] (scanning high bin 255 -> 0)
// Grid: (T), Block: (32)
__global__ void nemo_dsa_indexer_fp8_find_thresh_kernel(
    const int32_t* __restrict__ hist, // [T, 256]
    int32_t* __restrict__ split_bin,  // [T]
    int T, int K
) {
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    const int32_t* h = hist + (int64_t)t * 256;
    int acc = 0;
    int sb = -1;
    for (int b = 255; b >= 0; --b) {
        acc += h[b];
        if (acc >= K) {
            sb = b;
            break;
        }
    }
    split_bin[t] = sb;
}

// Pass 2: Fused FP8 Tensor-Core Gather (ZERO [T,S] global memory!)
// BM=32, BN=64, 256 threads (8 warps) -> 25 KiB SMEM -> 3 CTAs/SM, 1-compare fast reject!
// Grid: (ceil(T / 32), ceil(S / keys_per_cta)) — M fastest for L2 K_fp8 reuse across all SMs!
__global__ void __launch_bounds__(256, 3) nemo_dsa_indexer_fp8_pass2_gather_kernel(
    const uint8_t* __restrict__ q_fp8,      // [T, 4, 128]
    const float* __restrict__ wq_eff,       // [T, 4]
    const uint8_t* __restrict__ k_fp8,      // [S, 128]
    const float* __restrict__ k_scale,      // [S]
    const int32_t* __restrict__ split_bin,  // [T]
    int32_t* __restrict__ gt_cnt,           // [T]
    int32_t* __restrict__ eq_cnt,           // [T]
    int32_t* __restrict__ topk_out,         // [T, K]
    float* __restrict__ eq_scores,          // [T, eq_cap]
    int32_t* __restrict__ eq_ids,           // [T, eq_cap]
    int T, int S, int seq_start, int K, int eq_cap, int keys_per_cta
) {
    int t_cta = blockIdx.x * 32;
    int j_cta_start = blockIdx.y * keys_per_cta;
    int t_max_glob = t_cta + 31;
    if (t_max_glob >= T) t_max_glob = T - 1;
    if (seq_start + t_max_glob + 1 <= K) return;
    if (j_cta_start > seq_start + t_max_glob) return;
    int j_cta_end = j_cta_start + keys_per_cta;
    if (j_cta_end > S) j_cta_end = S;
    int max_valid_j = seq_start + t_max_glob + 1;
    if (j_cta_end > max_valid_j) j_cta_end = max_valid_j;

    __shared__ __align__(16) uint8_t s_Q[128 * 128];     // 16384 B
    __shared__ __align__(16) uint8_t s_K[2][64 * 128];   // 16384 B (double-buffered -> 3 CTAs/SM!)
    __shared__ float s_wq[128];                          //   512 B
    __shared__ float s_ksc[2][64];                       //   512 B
    __shared__ int32_t s_sb[32];                         //   128 B
    __shared__ float s_th[32];                           //   128 B
    __shared__ uint8_t s_eq_full[32];                    //    32 B

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int mi_base = wm * 2;

    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256) {
        int r = idx >> 3;
        int c16 = idx & 7;
        int t_glob = t_cta + (r >> 2);
        int swz_c = c16 ^ (r & 7);
        uint4 v = (t_glob < T)
            ? __ldg(reinterpret_cast<const uint4*>(q_fp8 + ((int64_t)t_cta * 4 + r) * 128 + c16 * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_Q + r * 128 + swz_c * 16) = v;
    }
    if (tid < 128) {
        int t_glob = t_cta + (tid >> 2);
        s_wq[tid] = (t_glob < T) ? __ldg(&wq_eff[(int64_t)t_cta * 4 + tid]) : 0.0f;
    }
    if (tid < 32) {
        int t_glob = t_cta + tid;
        int sb = (t_glob < T) ? split_bin[t_glob] : 256;
        s_sb[tid] = sb;
        s_th[tid] = (t_glob < T) ? nemo_dsa_bin256_to_min_score(sb) : FLT_MAX;
        s_eq_full[tid] = 0;
    }

    auto emit_key = [&](int t_glob, int tok_loc, int sb, int j, float score) {
        int bin = nemo_dsa_score_to_bin256(score);
        if (bin > sb) {
            int dst = atomicAdd(&gt_cnt[t_glob], 1);
            if (dst < K) topk_out[(int64_t)t_glob * K + dst] = j;
        } else if (bin == sb && !s_eq_full[tok_loc]) {
            if (eq_cnt[t_glob] < eq_cap) {
                int dst = atomicAdd(&eq_cnt[t_glob], 1);
                if (dst < eq_cap) {
                    int64_t off = (int64_t)t_glob * eq_cap + dst;
                    eq_scores[off] = score;
                    eq_ids[off] = j;
                } else {
                    s_eq_full[tok_loc] = 1;
                }
            } else {
                s_eq_full[tok_loc] = 1;
            }
        }
    };

    auto load_k_stage = [&](int st, int j_tile) {
        #pragma unroll
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            int r = idx >> 3;
            int c16 = idx & 7;
            int j_glob = j_tile + r;
            int swz_c = c16 ^ (r & 7);
            uint4 v = (j_glob < j_cta_end)
                ? __ldg(reinterpret_cast<const uint4*>(k_fp8 + (int64_t)j_glob * 128 + c16 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(s_K[st] + r * 128 + swz_c * 16) = v;
        }
        if (tid < 64) {
            int j_glob = j_tile + tid;
            s_ksc[st][tid] = (j_glob < j_cta_end) ? __ldg(&k_scale[j_glob]) : 0.0f;
        }
    };

    int cur = 0;
    load_k_stage(0, j_cta_start);
    __syncthreads();

    for (int j_tile = j_cta_start; j_tile < j_cta_end; j_tile += 64) {
        int nxt = cur ^ 1;
        if (j_tile + 64 < j_cta_end) {
            load_k_stage(nxt, j_tile + 64);
        }

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

        #pragma unroll
        for (int k_it = 0; k_it < 4; ++k_it) {
            int c16_a = k_it * 2 + ((lane & 16) ? 1 : 0);
            int c16_b = k_it * 2 + ((lane & 8) ? 1 : 0);
            int b_sub_r = ((lane & 16) ? 8 : 0) + (lane & 7);
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int kr = wn * 32 + np * 16 + b_sub_r;
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(s_K[cur] + kr * 128 + ((c16_b ^ (kr & 7)) << 4)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0[np * 2 + 0]), "=r"(b1[np * 2 + 0]), "=r"(b0[np * 2 + 1]), "=r"(b1[np * 2 + 1]) : "r"(ba));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int qr = (mi_base + mi) * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(s_Q + qr * 128 + ((c16_a ^ (qr & 7)) << 4)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    nemo_mma_m16n8k32_fp8(
                        acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                        a0, a1, a2, a3, b0[nj], b1[nj]
                    );
                }
            }
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int qr0 = (mi_base + mi) * 16 + groupID;
            int qr1 = qr0 + 8;
            float wq0 = s_wq[qr0];
            float wq1 = s_wq[qr1];
            int tok0_loc = qr0 >> 2;
            int tok1_loc = qr1 >> 2;
            int t0_glob = t_cta + tok0_loc;
            int t1_glob = t_cta + tok1_loc;
            int qpos0 = seq_start + t0_glob;
            int qpos1 = seq_start + t1_glob;
            int sb0 = s_sb[tok0_loc];
            int sb1 = s_sb[tok1_loc];
            float th0 = s_th[tok0_loc];
            float th1 = s_th[tok1_loc];

            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                float v0 = fmaxf(acc[mi][nj][0], 0.0f) * wq0;
                float v1 = fmaxf(acc[mi][nj][1], 0.0f) * wq0;
                float v2 = fmaxf(acc[mi][nj][2], 0.0f) * wq1;
                float v3 = fmaxf(acc[mi][nj][3], 0.0f) * wq1;

                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

                if ((groupID & 3) == 0) {
                    int j0_loc = wn * 32 + nj * 8 + tid_g * 2;
                    int j1_loc = j0_loc + 1;
                    int j0 = j_tile + j0_loc;
                    int j1 = j_tile + j1_loc;
                    float ks0 = s_ksc[cur][j0_loc];
                    float ks1 = s_ksc[cur][j1_loc];

                    if (t0_glob < T) {
                        float sc0 = v0 * ks0;
                        float sc1 = v1 * ks1;
                        if (sb0 >= 0 && sc0 >= th0 && j0 < j_cta_end && j0 <= qpos0) emit_key(t0_glob, tok0_loc, sb0, j0, sc0);
                        if (sb0 >= 0 && sc1 >= th0 && j1 < j_cta_end && j1 <= qpos0) emit_key(t0_glob, tok0_loc, sb0, j1, sc1);
                    }
                    if (t1_glob < T) {
                        float sc2 = v2 * ks0;
                        float sc3 = v3 * ks1;
                        if (sb1 >= 0 && sc2 >= th1 && j0 < j_cta_end && j0 <= qpos1) emit_key(t1_glob, tok1_loc, sb1, j0, sc2);
                        if (sb1 >= 0 && sc3 >= th1 && j1 < j_cta_end && j1 <= qpos1) emit_key(t1_glob, tok1_loc, sb1, j1, sc3);
                    }
                }
            }
        }
        cur = nxt;
        __syncthreads();
    }
}

// Finalize: select exact top-(K - gt_cnt[t]) from eq_scores/eq_ids[t, 0..cnt) into topk_out[t, gt_cnt..K)
// Grid: (T), Block: (256)
__global__ void nemo_dsa_indexer_fp8_finalize_kernel(
    const float* __restrict__ eq_scores,    // [T, eq_cap]
    const int32_t* __restrict__ eq_ids,     // [T, eq_cap]
    const int32_t* __restrict__ gt_cnt,     // [T]
    const int32_t* __restrict__ eq_cnt,     // [T]
    const int32_t* __restrict__ split_bin,  // [T]
    int32_t* __restrict__ topk_out,         // [T, K]
    int T, int K, int eq_cap, int seq_start
) {
    int t = blockIdx.x;
    if (t >= T) return;
    if (split_bin[t] < 0) {
        int valid = seq_start + t + 1;
        if (valid > K) valid = K;
        int32_t* row = topk_out + (int64_t)t * K;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            row[i] = (i < valid) ? i : -1;
        }
        return;
    }
    int filled = gt_cnt[t];
    if (filled >= K) return;
    int need = K - filled;
    int cnt = eq_cnt[t];
    if (cnt > eq_cap) cnt = eq_cap;

    int32_t* out = topk_out + (int64_t)t * K + filled;
    const float* sc = eq_scores + (int64_t)t * eq_cap;
    const int32_t* ids = eq_ids + (int64_t)t * eq_cap;

    if (cnt <= need) {
        for (int i = threadIdx.x; i < need; i += blockDim.x) {
            out[i] = (i < cnt) ? ids[i] : -1;
        }
        return;
    }

    // Exact 256-bin histogram over the <= 8192 split-bin candidates (cached in SMEM!)
    __shared__ float s_min_buf[8];
    __shared__ float s_max_buf[8];
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        float v = sc[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off));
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

    __shared__ int s_hist[256];
    __shared__ uint8_t s_bin[8192];
    s_hist[threadIdx.x] = 0;
    __syncthreads();
    float inv_span = (hi > lo) ? (255.0f / (hi - lo)) : 0.0f;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        int bin = (int)((hi - sc[i]) * inv_span);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        s_bin[i] = (uint8_t)bin;
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();

    __shared__ int s_sb;
    __shared__ int s_wcnt;
    if (threadIdx.x == 0) {
        int acc = 0;
        int sb = 255;
        for (int b = 0; b < 256; ++b) {
            acc += s_hist[b];
            if (acc >= need) { sb = b; break; }
        }
        s_sb = sb;
        s_wcnt = 0;
    }
    __syncthreads();
    int sb = s_sb;

    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        if ((int)s_bin[i] < sb) {
            int dst = atomicAdd(&s_wcnt, 1);
            if (dst < need) out[dst] = ids[i];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        if (s_wcnt >= need) break;
        if ((int)s_bin[i] == sb) {
            int dst = atomicAdd(&s_wcnt, 1);
            if (dst < need) out[dst] = ids[i];
        }
    }
}

// Decode/verify (t < 16) reader of FP8 E4M3 indexer K cache
// Grid: ((seq_len_stride + 3) / 4, T), Block: 128 (4 warps, 1 key position j per warp)
__global__ void nemo_dsa_indexer_scores_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, H=4, D=128]
    const __nv_bfloat16* __restrict__ w,       // [T, H=4]
    const uint8_t* __restrict__ k_cache_fp8,   // [max_ctx, D=128]
    const float* __restrict__ k_scale,         // [max_ctx]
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

    float ks = __ldg(&k_scale[j]);
    const uint8_t* k_row = k_cache_fp8 + (int64_t)j * D;
    float total = 0.0f;
    if (D == 128) {
        uint32_t kv = __ldg(&reinterpret_cast<const uint32_t*>(k_row)[lane]);
        __nv_fp8_e4m3 b0, b1, b2, b3;
        b0.__x = (uint8_t)(kv & 0xFFu);
        b1.__x = (uint8_t)((kv >> 8) & 0xFFu);
        b2.__x = (uint8_t)((kv >> 16) & 0xFFu);
        b3.__x = (uint8_t)((kv >> 24) & 0xFFu);
        float k0 = float(b0), k1 = float(b1), k2 = float(b2), k3 = float(b3);
        for (int h = 0; h < H; ++h) {
            const uint2* q2 = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128);
            uint2 qv = __ldg(&q2[lane]);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float2 qf0 = __bfloat1622float2(qb[0]);
            float2 qf1 = __bfloat1622float2(qb[1]);
            float dot = fmaf(qf0.x, k0, fmaf(qf0.y, k1, fmaf(qf1.x, k2, qf1.y * k3)));
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float r = dot > 0.0f ? (dot * ks) : 0.0f;
                float wh = __bfloat162float(w[(int64_t)t * H + h]) * w_scale;
                total = fmaf(wh, r, total);
            }
        }
    } else {
        for (int h = 0; h < H; ++h) {
            const __nv_bfloat16* q_row = q + ((int64_t)t * H + h) * D;
            float dot = 0.0f;
            for (int d = lane; d < D; d += 32) {
                __nv_fp8_e4m3 kb;
                kb.__x = k_row[d];
                dot = fmaf(__bfloat162float(q_row[d]), float(kb), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float r = dot > 0.0f ? (dot * ks) : 0.0f;
                float wh = __bfloat162float(w[(int64_t)t * H + h]) * w_scale;
                total = fmaf(wh, r, total);
            }
        }
    }
    if (lane == 0) {
        scores[(int64_t)t * seq_len_stride + j] = total;
    }
}

// Batched CUDA-graph-compatible reader of FP8 E4M3 indexer K cache (2x less K BW!)
// Grid: dim3(256, B), Block: 128 (4 warps)
__global__ void nemo_dsa_indexer_scores_batched_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,             // [B * step_t, H, D]
    const __nv_bfloat16* __restrict__ w,             // [B * step_t, H]
    const uint8_t* const* __restrict__ k_ptrs,       // [B]
    const float* const* __restrict__ k_scale_ptrs,   // [B]
    const int32_t* __restrict__ seq_starts,          // [B]
    const int32_t* __restrict__ use_topk,            // [B]
    float* __restrict__ scores,                      // [B * step_t, scores_stride]
    int B, int step_t, int H, int D, int scores_stride, float w_scale
) {
    int b = blockIdx.y;
    if (b >= B || use_topk[b] == 0) return;

    int s0 = seq_starts[b];
    int se = s0 + step_t;
    if (se > scores_stride) se = scores_stride;
    const uint8_t* k_cache = k_ptrs[b];
    const float* k_scale = k_scale_ptrs[b];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int j_step = gridDim.x * 4;

    if (D == 128 && H == 4 && step_t <= 8) {
        __shared__ __align__(16) __nv_bfloat16 s_q[8][4][128];
        __shared__ float s_w[8][4];
        int q_elems_u2 = step_t * 4 * 32;
        const uint2* q_src = reinterpret_cast<const uint2*>(q + (int64_t)b * step_t * 4 * 128);
        uint2* q_dst = reinterpret_cast<uint2*>(&s_q[0][0][0]);
        for (int i = tid; i < q_elems_u2; i += 128) {
            q_dst[i] = __ldg(&q_src[i]);
        }
        if (tid < step_t * 4) {
            int t = tid >> 2;
            int h = tid & 3;
            s_w[t][h] = __bfloat162float(__ldg(&w[((int64_t)b * step_t + t) * 4 + h])) * w_scale;
        }
        __syncthreads();

        for (int j = blockIdx.x * 4 + warp_id; j < se; j += j_step) {
            float ks = __ldg(&k_scale[j]);
            uint32_t kv = __ldg(&reinterpret_cast<const uint32_t*>(k_cache + (int64_t)j * 128)[lane]);
            __nv_fp8_e4m3 b0, b1, b2, b3;
            b0.__x = (uint8_t)(kv & 0xFFu);
            b1.__x = (uint8_t)((kv >> 8) & 0xFFu);
            b2.__x = (uint8_t)((kv >> 16) & 0xFFu);
            b3.__x = (uint8_t)((kv >> 24) & 0xFFu);
            float k0 = float(b0), k1 = float(b1), k2 = float(b2), k3 = float(b3);

            for (int t = 0; t < step_t; ++t) {
                int64_t out_idx = (int64_t)(b * step_t + t) * scores_stride + j;
                if (j > s0 + t) {
                    if (lane == 0) scores[out_idx] = -FLT_MAX;
                    continue;
                }
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    uint2 qv = reinterpret_cast<const uint2*>(s_q[t][h])[lane];
                    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                    float2 qf0 = __bfloat1622float2(qb[0]);
                    float2 qf1 = __bfloat1622float2(qb[1]);
                    float dot = fmaf(qf0.x, k0, fmaf(qf0.y, k1, fmaf(qf1.x, k2, qf1.y * k3)));
                    dot = warp_reduce_sum(dot);
                    if (lane == 0) {
                        float r = dot > 0.0f ? (dot * ks) : 0.0f;
                        total = fmaf(s_w[t][h], r, total);
                    }
                }
                if (lane == 0) scores[out_idx] = total;
            }
        }
        return;
    }

    for (int j = blockIdx.x * 4 + warp_id; j < se; j += j_step) {
        float ks = __ldg(&k_scale[j]);
        const uint8_t* k_row = k_cache + (int64_t)j * D;
        for (int t = 0; t < step_t; ++t) {
            int64_t out_idx = (int64_t)(b * step_t + t) * scores_stride + j;
            if (j > s0 + t) {
                if (lane == 0) scores[out_idx] = -FLT_MAX;
                continue;
            }
            float total = 0.0f;
            for (int h = 0; h < H; ++h) {
                const __nv_bfloat16* q_row = q + (((int64_t)b * step_t + t) * H + h) * D;
                float dot = 0.0f;
                for (int d = lane; d < D; d += 32) {
                    __nv_fp8_e4m3 kb;
                    kb.__x = k_row[d];
                    dot = fmaf(__bfloat162float(q_row[d]), float(kb), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float r = dot > 0.0f ? (dot * ks) : 0.0f;
                    float wh = __bfloat162float(w[((int64_t)b * step_t + t) * H + h]) * w_scale;
                    total = fmaf(wh, r, total);
                }
            }
            if (lane == 0) scores[out_idx] = total;
        }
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
    const __nv_bfloat16* __restrict__ q,            // [T, q_stride]
    const __nv_bfloat16* __restrict__ k_cache,      // [max_ctx, 256]
    const __nv_bfloat16* __restrict__ v_cache,      // [max_ctx, 256]
    const int32_t* __restrict__ topk_indices,       // optional [T, TOPK] (-1 padded) or nullptr
    __nv_bfloat16* __restrict__ out,                // [T, 16, 256]
    int T, int seq_start, int topk, float scale, int q_stride
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int h = threadIdx.x >> 5;   // 0..15
    int lane = threadIdx.x & 31;

    int q_pos = seq_start + t;
    const uint4* q4 = reinterpret_cast<const uint4*>(q + (int64_t)t * q_stride + (int64_t)h * 256);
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

// Fused split_qkvz + causal_conv1d_silu for batched decode (B slots x step_t tokens):
// Replaces 1 split_qkvz + 3 causal_conv1d_silu_batched launches with ONE single kernel!
// Grid: ((q_dim + k_dim + v_dim + z_dim + 255) / 256, B), Block: 256.
__global__ void nemo_split_qkvz_conv1d_silu_batched_kernel(
    const __nv_bfloat16* __restrict__ qkvz,       // [B * step_t, total_dim]
    __nv_bfloat16* __restrict__ q_out,            // [B * step_t, q_dim]
    __nv_bfloat16* __restrict__ k_out,            // [B * step_t, k_dim]
    __nv_bfloat16* __restrict__ v_out,            // [B * step_t, v_dim]
    __nv_bfloat16* __restrict__ z_out,            // [B * step_t, z_dim]
    __nv_bfloat16* const* __restrict__ cq_ptrs,   // [B] -> [q_dim, 3]
    __nv_bfloat16* const* __restrict__ ck_ptrs,   // [B] -> [k_dim, 3]
    __nv_bfloat16* const* __restrict__ cv_ptrs,   // [B] -> [v_dim, 3]
    __nv_bfloat16* const* __restrict__ hq_ptrs,   // optional [B] -> [step_t, q_dim, 3]
    __nv_bfloat16* const* __restrict__ hk_ptrs,   // optional [B] -> [step_t, k_dim, 3]
    __nv_bfloat16* const* __restrict__ hv_ptrs,   // optional [B] -> [step_t, v_dim, 3]
    const __nv_bfloat16* __restrict__ w_q,        // [q_dim, 4]
    const __nv_bfloat16* __restrict__ w_k,        // [k_dim, 4]
    const __nv_bfloat16* __restrict__ w_v,        // [v_dim, 4]
    int B, int step_t, int q_dim, int k_dim, int v_dim, int z_dim
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int total_dim = q_dim + k_dim + v_dim + z_dim;
    if (col >= total_dim || b >= B) return;

    int qk_dim = q_dim + k_dim;
    int qkv_dim = qk_dim + v_dim;

    if (col >= qkv_dim) {
        int zc = col - qkv_dim;
        for (int t = 0; t < step_t; ++t) {
            int row = b * step_t + t;
            z_out[(int64_t)row * z_dim + zc] = qkvz[(int64_t)row * total_dim + col];
        }
        return;
    }

    int c, C;
    __nv_bfloat16* dst;
    __nv_bfloat16* st;
    __nv_bfloat16* hist;
    const __nv_bfloat16* w;
    if (col < q_dim) {
        c = col; C = q_dim; dst = q_out;
        st = cq_ptrs[b] + (int64_t)c * 3;
        hist = hq_ptrs ? hq_ptrs[b] : nullptr;
        w = w_q + (int64_t)c * 4;
    } else if (col < qk_dim) {
        c = col - q_dim; C = k_dim; dst = k_out;
        st = ck_ptrs[b] + (int64_t)c * 3;
        hist = hk_ptrs ? hk_ptrs[b] : nullptr;
        w = w_k + (int64_t)c * 4;
    } else {
        c = col - qk_dim; C = v_dim; dst = v_out;
        st = cv_ptrs[b] + (int64_t)c * 3;
        hist = hv_ptrs ? hv_ptrs[b] : nullptr;
        w = w_v + (int64_t)c * 4;
    }

    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < step_t; ++t) {
        int row = b * step_t + t;
        float cur = __bfloat162float(qkvz[(int64_t)row * total_dim + col]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        dst[(int64_t)row * C + c] = __float2bfloat16(y * nemo_sigmoidf(y));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (hist && t + 1 < step_t) {
            __nv_bfloat16* ht = hist + ((int64_t)t * C + c) * 3;
            ht[0] = __float2bfloat16(s0);
            ht[1] = __float2bfloat16(s1);
            ht[2] = __float2bfloat16(s2);
        }
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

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
        int rp_stride = 4 + NH * 192;
        float* rp = (state_hist && t >= 1 && t + 1 < step_t)
            ? (state_hist + (int64_t)H * (128 * 64) + ((int64_t)(t - 1) * H + h) * rp_stride)
            : nullptr;
        if (rp && dv_half == 0 && threadIdx.x == 0) {
            rp[0] = decay0;
        }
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
            if (rp) {
                if (dv_half == 0) {
                    rp[4 + hh * 128 + threadIdx.x] = s_vec[threadIdx.x];
                    if (threadIdx.x == 0) rp[1 + hh] = b_val;
                }
                if (wid == 0) {
                    rp[4 + NH * 128 + hh * 64 + dv] = v_val;
                }
            }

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

        if (state_hist && t == 0 && step_t > 1) {
            float* H_col = state_hist + (int64_t)h * (128 * 64) + d_base * 64 + dv;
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

// Single-launch GPU replay of all 32 GDP layers' SSM states from S_0 + tiny replay history (pos >= 1):
// Exact bitwise match to full S_1..S_{pos} snapshots while eliminating 24 MiB*(step_t-2) DRAM writes/slot/step!
// Grid = (H, 2, n_gdp), Block = 128.
__global__ void nemo_replay_gdp_ssm_hist_kernel(
    const uint64_t* __restrict__ ssm_entries, // [n_gdp * 3] u64: (dst_ssm, src_hist, ssm_bytes)
    int pos, int H, int NH
) {
    int h = blockIdx.x;
    int dv_half = blockIdx.y;
    int layer = blockIdx.z;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int dv = dv_half * 32 + lane;
    int d_base = wid * 32;

    float* dst_state = reinterpret_cast<float*>(ssm_entries[layer * 3 + 0]);
    const float* state_hist = reinterpret_cast<const float*>(ssm_entries[layer * 3 + 1]);

    __shared__ float s_vec[128];
    __shared__ float s_red[4][32];
    float rS[32];

    const float* H_col = state_hist + (int64_t)h * (128 * 64) + d_base * 64 + dv;
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        rS[d] = H_col[d * 64];
    }

    int rp_stride = 4 + NH * 192;
    for (int s = 0; s < pos; ++s) {
        const float* rp = state_hist + (int64_t)H * (128 * 64) + ((int64_t)s * H + h) * rp_stride;
        float decay0 = rp[0];
        for (int hh = 0; hh < NH; ++hh) {
            s_vec[threadIdx.x] = rp[4 + hh * 128 + threadIdx.x];
            __syncthreads();
            float b_val = rp[1 + hh];
            float v_val = rp[4 + NH * 128 + hh * 64 + dv];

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
    }

    float* S_col = dst_state + (int64_t)h * (128 * 64) + d_base * 64 + dv;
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
    const __nv_bfloat16* __restrict__ q,                 // [B, step_t, q_stride]
    const __nv_bfloat16* const* __restrict__ k_ptrs,     // [B] -> [max_ctx, 256]
    const __nv_bfloat16* const* __restrict__ v_ptrs,     // [B] -> [max_ctx, 256]
    const int32_t* __restrict__ seq_starts,              // [B]
    const int32_t* __restrict__ topk_indices,            // optional [B * step_t, topk]
    const int32_t* __restrict__ use_topk_flags,          // [B] (1 if slot b uses topk_indices)
    __nv_bfloat16* __restrict__ out,                     // [B, step_t, HQ, 256]
    int B, int step_t, int HQ, int D, int topk, float scale, int q_stride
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
    const __nv_bfloat16* q_row = q + (int64_t)flat_t * q_stride + (int64_t)h * D;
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
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out, nullptr, T, S, D, eps);
}

void launch_nemo_wide_read_rmsnorm_copy(
    const void* streams, const void* read_logit, const void* norm_w, void* out, void* streams_copy,
    int T, int S, int D, float eps
) {
    nemo_wide_read_rmsnorm_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)streams, (const __nv_bfloat16*)read_logit,
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out, (__nv_bfloat16*)streams_copy, T, S, D, eps);
}

void launch_nemo_gdp_decay_beta_fused(
    const void* db_logits, const void* a_log, const void* dt_bias,
    float* g_out, float* beta_out, int T, int H, int NH
) {
    int total = T * H * NH;
    nemo_gdp_decay_beta_fused_kernel<<<(total + 255) / 256, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)db_logits, (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
        g_out, beta_out, T, H, NH);
}

void launch_nemo_split_qkvz_conv1d_prefill_scaled(
    const void* qkvz, const float* row_scale, const float* col_scale, int row_scale_stride,
    void* q_out, void* k_out, void* v_out, void* z_out,
    void* conv_q, void* conv_k, void* conv_v,
    const void* w_q, const void* w_k, const void* w_v,
    int T, int q_dim, int k_dim, int v_dim, int z_dim
) {
    cudaStream_t st = tortoise_get_stream();
    int tot = q_dim + k_dim + v_dim + z_dim;
    if ((q_dim & 7) == 0 && (k_dim & 7) == 0 && (v_dim & 7) == 0 && (z_dim & 7) == 0) {
        int tot8 = tot >> 3;
        dim3 grid((tot8 + 255) / 256, (T + 63) / 64);
        nemo_split_qkvz_conv1d_prefill_vec8_kernel<<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)qkvz, row_scale, col_scale, row_scale_stride,
            (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_out, (__nv_bfloat16*)v_out, (__nv_bfloat16*)z_out,
            (__nv_bfloat16*)conv_q, (__nv_bfloat16*)conv_k, (__nv_bfloat16*)conv_v,
            (const __nv_bfloat16*)w_q, (const __nv_bfloat16*)w_k, (const __nv_bfloat16*)w_v,
            T, q_dim, k_dim, v_dim, z_dim
        );
    } else {
        dim3 grid((tot + 255) / 256, (T + 15) / 16);
        nemo_split_qkvz_conv1d_prefill_kernel<<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)qkvz, row_scale, col_scale, row_scale_stride,
            (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_out, (__nv_bfloat16*)v_out, (__nv_bfloat16*)z_out,
            (__nv_bfloat16*)conv_q, (__nv_bfloat16*)conv_k, (__nv_bfloat16*)conv_v,
            (const __nv_bfloat16*)w_q, (const __nv_bfloat16*)w_k, (const __nv_bfloat16*)w_v,
            T, q_dim, k_dim, v_dim, z_dim
        );
    }
    int qkv = q_dim + k_dim + v_dim;
    nemo_update_conv_states_from_qkvz_kernel<<<(qkv + 255) / 256, 256, 0, st>>>(
        (const __nv_bfloat16*)qkvz, row_scale, col_scale, row_scale_stride,
        (__nv_bfloat16*)conv_q, (__nv_bfloat16*)conv_k, (__nv_bfloat16*)conv_v,
        T, q_dim, k_dim, v_dim, z_dim
    );
}

void launch_nemo_split_qkvz_conv1d_prefill(
    const void* qkvz, void* q_out, void* k_out, void* v_out, void* z_out,
    void* conv_q, void* conv_k, void* conv_v,
    const void* w_q, const void* w_k, const void* w_v,
    int T, int q_dim, int k_dim, int v_dim, int z_dim
) {
    launch_nemo_split_qkvz_conv1d_prefill_scaled(
        qkvz, nullptr, nullptr, 1, q_out, k_out, v_out, z_out,
        conv_q, conv_k, conv_v, w_q, w_k, w_v,
        T, q_dim, k_dim, v_dim, z_dim
    );
}

void launch_nemo_wide_write_read_rmsnorm(
    void* streams, const void* update, const void* extra_update,
    const void* write_logit, const void* retention_logit,
    const void* read_logit, const void* norm_w,
    void* out,
    const void* sc_read_logit, const void* sc_norm_w, void* sc_out,
    int T, int S, int D, float max_forget, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    int blk = 256;
    if (sc_out != nullptr) {
        nemo_wide_write_read_rmsnorm_kernel<true, 0><<<T, blk, 0, st>>>(
            (__nv_bfloat16*)streams, (const __nv_bfloat16*)update,
            (const __nv_bfloat16*)extra_update, (const __nv_bfloat16*)write_logit,
            (const __nv_bfloat16*)retention_logit, (const __nv_bfloat16*)read_logit,
            (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out, nullptr, nullptr,
            (const __nv_bfloat16*)sc_read_logit, (const __nv_bfloat16*)sc_norm_w, (__nv_bfloat16*)sc_out,
            T, S, D, max_forget, eps);
    } else {
        nemo_wide_write_read_rmsnorm_kernel<false, 0><<<T, blk, 0, st>>>(
            (__nv_bfloat16*)streams, (const __nv_bfloat16*)update,
            (const __nv_bfloat16*)extra_update, (const __nv_bfloat16*)write_logit,
            (const __nv_bfloat16*)retention_logit, (const __nv_bfloat16*)read_logit,
            (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            T, S, D, max_forget, eps);
    }
}

void launch_nemo_wide_write_read_rmsnorm_mxfp8(
    void* streams, const void* update, const void* extra_update,
    const void* write_logit, const void* retention_logit,
    const void* read_logit, const void* norm_w,
    uint8_t* out_fp8, uint8_t* out_sc_swz,
    const void* sc_read_logit, const void* sc_norm_w, void* sc_out,
    int T, int S, int D, float max_forget, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    int padded_T = ((T + 127) / 128) * 128;
    int blk = 256;
    if (sc_out != nullptr) {
        nemo_wide_write_read_rmsnorm_kernel<true, 1><<<padded_T, blk, 0, st>>>(
            (__nv_bfloat16*)streams, (const __nv_bfloat16*)update,
            (const __nv_bfloat16*)extra_update, (const __nv_bfloat16*)write_logit,
            (const __nv_bfloat16*)retention_logit, (const __nv_bfloat16*)read_logit,
            (const __nv_bfloat16*)norm_w, nullptr, out_fp8, out_sc_swz,
            (const __nv_bfloat16*)sc_read_logit, (const __nv_bfloat16*)sc_norm_w, (__nv_bfloat16*)sc_out,
            T, S, D, max_forget, eps);
    } else {
        nemo_wide_write_read_rmsnorm_kernel<false, 1><<<padded_T, blk, 0, st>>>(
            (__nv_bfloat16*)streams, (const __nv_bfloat16*)update,
            (const __nv_bfloat16*)extra_update, (const __nv_bfloat16*)write_logit,
            (const __nv_bfloat16*)retention_logit, (const __nv_bfloat16*)read_logit,
            (const __nv_bfloat16*)norm_w, nullptr, out_fp8, out_sc_swz,
            nullptr, nullptr, nullptr,
            T, S, D, max_forget, eps);
    }
}

void launch_nemo_wide_write_read_rmsnorm_fp8_rowwise(
    void* streams, const void* update, const void* extra_update,
    const void* write_logit, const void* retention_logit,
    const void* read_logit, const void* norm_w,
    void* out, uint8_t* out_fp8, float* out_sc_f32,
    const void* sc_read_logit, const void* sc_norm_w, void* sc_out,
    int T, int S, int D, float max_forget, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    int blk = 256;
    if (sc_out != nullptr) {
        nemo_wide_write_read_rmsnorm_kernel<true, 2><<<T, blk, 0, st>>>(
            (__nv_bfloat16*)streams, (const __nv_bfloat16*)update,
            (const __nv_bfloat16*)extra_update, (const __nv_bfloat16*)write_logit,
            (const __nv_bfloat16*)retention_logit, (const __nv_bfloat16*)read_logit,
            (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out, out_fp8, out_sc_f32,
            (const __nv_bfloat16*)sc_read_logit, (const __nv_bfloat16*)sc_norm_w, (__nv_bfloat16*)sc_out,
            T, S, D, max_forget, eps);
    } else {
        nemo_wide_write_read_rmsnorm_kernel<false, 2><<<T, blk, 0, st>>>(
            (__nv_bfloat16*)streams, (const __nv_bfloat16*)update,
            (const __nv_bfloat16*)extra_update, (const __nv_bfloat16*)write_logit,
            (const __nv_bfloat16*)retention_logit, (const __nv_bfloat16*)read_logit,
            (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out, out_fp8, out_sc_f32,
            nullptr, nullptr, nullptr,
            T, S, D, max_forget, eps);
    }
}

void launch_nemo_f32_rmsnorm_bf16(
    const float* src, const void* w, void* dst, int T, int D, float eps
) {
    nemo_f32_rmsnorm_bf16_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        src, (const __nv_bfloat16*)w, (__nv_bfloat16*)dst, T, D, eps);
}

void launch_nemo_gdp_decay_beta_proj_fused(
    const void* x, const void* w, const void* a_log, const void* dt_bias,
    float* g_out, float* beta_out, int T, int H, int NH, int K
) {
    int N = H * (1 + NH);
    int blocks = (N + 1) / 2; // 48 CTAs for N=96 -> 100% of GB10's 48 SMs!
    cudaStream_t st = tortoise_get_stream();
    int off = 0;
    while (off < T) {
        int rem = T - off;
        int cur = (rem > 8) ? 8 : rem;
        const __nv_bfloat16* xp = (const __nv_bfloat16*)x + (size_t)off * K;
        float* gp = g_out + (size_t)off * H;
        float* bp = beta_out + (size_t)off * (H * NH);
#define LAUNCH_DB_PROJ(TV) \
        nemo_gdp_decay_beta_proj_fused_kernel<TV><<<blocks, 64, 0, st>>>( \
            xp, (const __nv_bfloat16*)w, (const __nv_bfloat16*)a_log, \
            (const __nv_bfloat16*)dt_bias, gp, bp, H, NH, K)
        switch (cur) {
            case 1: LAUNCH_DB_PROJ(1); break;
            case 2: LAUNCH_DB_PROJ(2); break;
            case 3: LAUNCH_DB_PROJ(3); break;
            case 4: LAUNCH_DB_PROJ(4); break;
            case 5: LAUNCH_DB_PROJ(5); break;
            case 6: LAUNCH_DB_PROJ(6); break;
            case 7: LAUNCH_DB_PROJ(7); break;
            case 8: LAUNCH_DB_PROJ(8); break;
            default: break;
        }
#undef LAUNCH_DB_PROJ
        off += cur;
    }
}

void launch_nemo_mtp_norm_concat_bf16(
    const void* emb, const void* h, const void* norm_e, const void* norm_h,
    void* cat_out, int T, int D, float eps
) {
    nemo_mtp_norm_concat_bf16_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)emb, (const __nv_bfloat16*)h,
        (const __nv_bfloat16*)norm_e, (const __nv_bfloat16*)norm_h,
        (__nv_bfloat16*)cat_out, T, D, eps);
}

void launch_nemo_add_rmsnorm_bf16(
    const void* a, const void* b, const void* c_opt, const void* norm_w,
    void* sum_out, void* norm_out, int T, int D, float eps
) {
    nemo_add_rmsnorm_bf16_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (const __nv_bfloat16*)c_opt,
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)sum_out, (__nv_bfloat16*)norm_out,
        T, D, eps);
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
    if ((n & 7) == 0) {
        int64_t nvec = n >> 3;
        int blocks = (int)((nvec + 255) / 256);
        nemo_clamped_relu2_vec8_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)x, (__nv_bfloat16*)out, nvec, scale, 1.0f / scale);
    } else {
        int blocks = (int)((n + 255) / 256);
        nemo_clamped_relu2_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)x, (__nv_bfloat16*)out, n, scale, 1.0f / scale);
    }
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
    int T, int TOPK, int N, int K,
    const void* norm_w, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    if (K == 4096 && accum_f32_scratch != nullptr) {
        cudaMemsetAsync(accum_f32_scratch, 0, (size_t)T * N * sizeof(float), st);
        dim3 grid((N + 7) / 8, T * TOPK);
        nemo_mxfp4_moe_w2_split_k4096_kernel<<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
            w2_fp4, w2_scale, accum_f32_scratch, T, TOPK, N);
        if (norm_w != nullptr) {
            nemo_f32_rmsnorm_bf16_kernel<<<T, 256, 0, st>>>(
                accum_f32_scratch, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_latent, T, N, eps);
        } else {
            int tot = T * N;
            nemo_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
                accum_f32_scratch, (__nv_bfloat16*)out_latent, tot);
        }
        return;
    }
    dim3 grid((N + 3) / 4, T);
    nemo_mxfp4_moe_w2_accum_kernel<<<grid, 128, 0, st>>>(
        (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
        w2_fp4, w2_scale, (__nv_bfloat16*)out_latent, T, TOPK, N, K);
}

void launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
    const void* x_latent, const int32_t* topk_ids,
    const int32_t* expert_counts, const int32_t* expert_offsets, const int32_t* sorted_ts,
    const uint8_t* w1_fp4, const uint8_t* w1_scale, void* h_mid,
    int T, int TOPK, int N, float clamp_scale
) {
    dim3 grid((N + 15) / 16, T * TOPK);
    if (T <= 8) {
        nemo_mxfp4_moe_w1_relu2_grouped_k768_kernel<false><<<grid, 128, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)x_latent, topk_ids, expert_counts, expert_offsets, sorted_ts,
            w1_fp4, w1_scale, (__nv_bfloat16*)h_mid, T, TOPK, N, clamp_scale, 1.0f / clamp_scale);
    } else {
        nemo_mxfp4_moe_w1_relu2_grouped_k768_kernel<true><<<grid, 128, 8 * 768 * 2, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)x_latent, topk_ids, expert_counts, expert_offsets, sorted_ts,
            w1_fp4, w1_scale, (__nv_bfloat16*)h_mid, T, TOPK, N, clamp_scale, 1.0f / clamp_scale);
    }
}

void launch_nemo_mxfp4_moe_w2_grouped_k4096(
    const void* h_mid, const int32_t* topk_ids, const float* topk_weights,
    const int32_t* expert_counts, const int32_t* expert_offsets, const int32_t* sorted_ts,
    const uint8_t* w2_fp4, const uint8_t* w2_scale, void* out_latent,
    float* accum_f32_scratch, int T, int TOPK, int N,
    const void* norm_w, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    cudaMemsetAsync(accum_f32_scratch, 0, (size_t)T * N * sizeof(float), st);
    dim3 grid((N + 15) / 16, T * TOPK);
    nemo_mxfp4_moe_w2_grouped_k4096_kernel<<<grid, 512, 0, st>>>(
        (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
        expert_counts, expert_offsets, sorted_ts,
        w2_fp4, w2_scale, accum_f32_scratch, T, TOPK, N);
    if (norm_w != nullptr) {
        nemo_f32_rmsnorm_bf16_kernel<<<T, 256, 0, st>>>(
            accum_f32_scratch, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_latent, T, N, eps);
    } else {
        int tot = T * N;
        nemo_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
            accum_f32_scratch, (__nv_bfloat16*)out_latent, tot);
    }
}

void launch_nemo_mxfp4_moe_w2_unique_k4096(
    const void* h_mid, const int32_t* topk_ids, const float* topk_weights,
    const int32_t* expert_counts, const int32_t* expert_offsets, const int32_t* sorted_ts,
    const uint8_t* w2_fp4, const uint8_t* w2_scale, void* out_latent,
    float* accum_f32_scratch, int T, int TOPK, int N,
    const void* norm_w, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    cudaMemsetAsync(accum_f32_scratch, 0, (size_t)T * N * sizeof(float), st);
    dim3 grid((N + 7) / 8, T * TOPK);
    nemo_mxfp4_moe_w2_unique_k4096_kernel<<<grid, 256, 0, st>>>(
        (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
        expert_counts, expert_offsets, sorted_ts,
        w2_fp4, w2_scale, accum_f32_scratch, T, TOPK, N);
    if (norm_w != nullptr) {
        nemo_f32_rmsnorm_bf16_kernel<<<T, 256, 0, st>>>(
            accum_f32_scratch, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_latent, T, N, eps);
    } else {
        int tot = T * N;
        nemo_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
            accum_f32_scratch, (__nv_bfloat16*)out_latent, tot);
    }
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

void launch_nemo_scatter_rows_bf16(
    const void* src_bf16, const int32_t* sorted_ts, void* dst_all_bf16, int cnt, int D
) {
    if (cnt <= 0) return;
    nemo_scatter_rows_bf16_kernel<<<cnt, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src_bf16, sorted_ts, (__nv_bfloat16*)dst_all_bf16, cnt, D);
}

void launch_nemo_moe_reduce_slots_bf16(
    const void* y_all_bf16, const float* topk_weights, void* out_bf16, int T, int TOPK, int D
) {
    if (T <= 0) return;
    nemo_moe_reduce_slots_bf16_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)y_all_bf16, topk_weights, (__nv_bfloat16*)out_bf16, T, TOPK, D);
}

// 4-stream overlapped MXFP4->MXFP8 prefill MoE with fused gather-quant, fused relu2-quant,
// and zero-atomic scatter into y_all_bf16[T*TOPK, LAT].
// Writes any small-cnt (<32) or fallback expert IDs into fallback_exps_host and returns their count.
int launch_nemo_mxfp4_moe_prefill_multi(
    const void* x_latent,         // [T, LAT=768] BF16
    const int32_t* sorted_ts,     // [T*TOPK]
    const int32_t* counts_host,   // [E]
    const int32_t* offsets_host,  // [E+1]
    const uint8_t* w1_fp4_all,    // [E, E_HID, LAT/2]
    const uint8_t* w1_sc_all,     // [E, E_HID, LAT/32]
    const uint8_t* w2_fp4_all,    // [E, LAT, E_HID/2] (or w2_col [E, E_HID, LAT/2] if w2_is_col)
    const uint8_t* w2_sc_all,     // [E, LAT, E_HID/32] (or w2_col [E, E_HID/32, LAT] if w2_is_col)
    void* scratch_base,           // >= 160 MiB: [0..64MB) y_all_bf16, [64..160MB) 4x24MB streams
    int E, int TOPK, int E_HID, int LAT, float clamp_scale,
    int32_t* fallback_exps_host,
    int w2_is_col
) {
    uint8_t* base = (uint8_t*)scratch_base;
    __nv_bfloat16* y_all = (__nv_bfloat16*)base;
    const size_t w1_stride_data = (size_t)E_HID * (size_t)(LAT >> 1);
    const size_t w1_stride_sc   = (size_t)E_HID * (size_t)(LAT >> 5);
    const size_t w2_stride_data = (size_t)LAT   * (size_t)(E_HID >> 1);
    const size_t w2_stride_sc   = (size_t)LAT   * (size_t)(E_HID >> 5);
    const float inv_clamp = 1.0f / clamp_scale;

    int active_exps[512];
    int n_active = 0;
    int n_fallback = 0;
    for (int e = 0; e < E; ++e) {
        int c = counts_host[e];
        if (c <= 0) continue;
        if (c >= 16) {
            active_exps[n_active++] = e;
        } else {
            fallback_exps_host[n_fallback++] = e;
        }
    }

    if (n_active == 0) return n_fallback;

    // Longest-Job-First (simple insertion sort on <= 512 ints, < 2 us) to balance 4 streams
    for (int i = 1; i < n_active; ++i) {
        int key = active_exps[i];
        int kc = counts_host[key];
        int j = i - 1;
        while (j >= 0 && counts_host[active_exps[j]] < kc) {
            active_exps[j + 1] = active_exps[j];
            --j;
        }
        active_exps[j + 1] = key;
    }

    tortoise_moe_streams_fork();

    const int k1_blks = LAT >> 5;
    const int k1_tiles = (k1_blks + 3) >> 2;
    const int w1_tot_blks = E_HID * k1_blks;
    const int k2_blks = E_HID >> 5;
    const int k2_tiles = (k2_blks + 3) >> 2;
    const int w2_tot_blks = LAT * k2_blks;
    constexpr int TILE_M = 1024;

    for (int a = 0; a < n_active; ++a) {
        int exp_id = active_exps[a];
        int cnt = counts_host[exp_id];
        int off = offsets_host[exp_id];
        int s = a & 3;
        cudaStream_t st = tortoise_get_moe_stream(s);

        // 24 MiB slice per stream starting at 64 MiB
        uint8_t* sb      = base + (size_t)(64 + s * 24) * 1024 * 1024;
        uint8_t* w_fp8   = sb;
        uint8_t* w_sc    = sb + (size_t)3 * 1024 * 1024 + (size_t)512 * 1024; // +3.5 MiB? keep aligned:
        // Layout:
        // [0..3.0MB]: w_fp8 (3.0MB)
        // [3.0..3.5MB]: w_sc (0.5MB)
        // [3.5..11.5MB]: h_buf (8.0MB = 1024 * 4096 * 2)
        // [11.5..15.5MB]: act_fp8 (4.0MB = 1024 * 4096)
        // [15.5..16.5MB]: act_sc (1.0MB)
        // [16.5..18.0MB]: y_buf (1.5MB = 1024 * 768 * 2)
        w_sc = sb + (size_t)3 * 1024 * 1024;
        __nv_bfloat16* h_buf = (__nv_bfloat16*)(sb + (size_t)3584 * 1024);
        uint8_t* act_fp8 = sb + (size_t)11776 * 1024;
        uint8_t* act_sc  = sb + (size_t)15872 * 1024;
        __nv_bfloat16* y_buf = (__nv_bfloat16*)(sb + (size_t)16896 * 1024);

        bool exp_failed = false;
        // Convert w1 once per expert
        nemo_mxfp4_to_mxfp8_swizzle_kernel<<<(w1_tot_blks + 255) / 256, 256, 0, st>>>(
            w1_fp4_all + (size_t)exp_id * w1_stride_data,
            w1_sc_all  + (size_t)exp_id * w1_stride_sc,
            w_fp8, w_sc, E_HID, k1_blks, k1_tiles
        );

        for (int t0 = 0; t0 < cnt; t0 += TILE_M) {
            int m = cnt - t0;
            if (m > TILE_M) m = TILE_M;
            const int32_t* ts_ptr = sorted_ts + off + t0;

            int m_pad = (m + 127) & ~127;
            dim3 g_q1((k1_blks + 3) >> 2, m_pad);
            nemo_gather_to_mxfp8_swizzle_kernel<<<g_q1, 128, 0, st>>>(
                (const __nv_bfloat16*)x_latent, ts_ptr, act_fp8, act_sc, m, LAT, TOPK
            );

            if (cublaslt_gemm_mxfp8_nt_stream(m, E_HID, LAT, act_fp8, act_sc, w_fp8, w_sc, h_buf, 0, s) != 0) {
                exp_failed = true;
                break;
            }

            dim3 g_q2((k2_blks + 3) >> 2, m_pad);
            nemo_clamped_relu2_to_mxfp8_swizzle_kernel<<<g_q2, 128, 0, st>>>(
                h_buf, act_fp8, act_sc, m, E_HID, clamp_scale, inv_clamp
            );

            // Convert w2 (reuses w_fp8 / w_sc after w1 GEMM)
            if (w2_is_col) {
                int w2_tiles = (LAT >> 5) * k2_blks;
                nemo_mxfp4_col_to_mxfp8_swizzle_kernel<<<w2_tiles, 128, 0, st>>>(
                    w2_fp4_all + (size_t)exp_id * w2_stride_data,
                    w2_sc_all  + (size_t)exp_id * w2_stride_sc,
                    w_fp8, w_sc, LAT, E_HID, k2_tiles
                );
            } else {
                nemo_mxfp4_to_mxfp8_swizzle_kernel<<<(w2_tot_blks + 255) / 256, 256, 0, st>>>(
                    w2_fp4_all + (size_t)exp_id * w2_stride_data,
                    w2_sc_all  + (size_t)exp_id * w2_stride_sc,
                    w_fp8, w_sc, LAT, k2_blks, k2_tiles
                );
            }

            if (cublaslt_gemm_mxfp8_nt_stream(m, LAT, E_HID, act_fp8, act_sc, w_fp8, w_sc, y_buf, 0, s) != 0) {
                exp_failed = true;
                break;
            }

            nemo_scatter_rows_bf16_kernel<<<m, 128, 0, st>>>(y_buf, ts_ptr, y_all, m, LAT);

            // If there is another tile for this super-hot expert, reload w1
            if (t0 + TILE_M < cnt) {
                nemo_mxfp4_to_mxfp8_swizzle_kernel<<<(w1_tot_blks + 255) / 256, 256, 0, st>>>(
                    w1_fp4_all + (size_t)exp_id * w1_stride_data,
                    w1_sc_all  + (size_t)exp_id * w1_stride_sc,
                    w_fp8, w_sc, E_HID, k1_blks, k1_tiles
                );
            }
        }
        if (exp_failed) {
            fallback_exps_host[n_fallback++] = exp_id;
        }
    }

    tortoise_moe_streams_join();
    return n_fallback;
}

static cudaStream_t g_pipe_stream = nullptr;
static constexpr int PIPE_RING = 2;
static cudaEvent_t g_pipe_ready_evt[PIPE_RING] = {};
static cudaEvent_t g_pipe_done_evt[PIPE_RING] = {};

// Auxiliary stream + events shared by the two-stream GDP and MoE prefill pipelines. Both join back
// into the main stream before returning. Returns false (serial fallback) if creation fails.
static bool nemo_prefill_pipe_init() {
    static int s_state = 0; // 0 = untried, 1 = ready, -1 = unavailable
    if (s_state == 0) {
        // Higher priority: the serial GDP scan is the critical path, so its few CTAs go first.
        bool ok = cudaStreamCreateWithPriority(&g_pipe_stream, cudaStreamNonBlocking, -1) == cudaSuccess;
        for (int i = 0; i < PIPE_RING && ok; ++i) {
            ok = cudaEventCreateWithFlags(&g_pipe_ready_evt[i], cudaEventDisableTiming) == cudaSuccess
              && cudaEventCreateWithFlags(&g_pipe_done_evt[i], cudaEventDisableTiming) == cudaSuccess;
        }
        s_state = ok ? 1 : -1;
    }
    return s_state == 1;
}

void launch_nemo_mxfp4_moe_prefill_mxf8f4_ex(
    const void* x_latent,         // [T, 768] BF16
    const int32_t* sorted_ts,     // [T*TOPK]
    const float* topk_weights,    // [T*TOPK]
    const int32_t* counts,        // [E=512]
    const int32_t* offsets,       // [E+1]
    const uint8_t* w1_fp4_all,    // [512, 4096, 384]
    const uint8_t* w1_sc_all,     // [512, 4096, 24]
    const uint8_t* w2_fp4_all,    // w2_col or w2_row
    const uint8_t* w2_sc_all,     // w2_col or w2_row
    const void* norm_w,           // [768] BF16
    void* out_latent_norm,        // [T, 768] BF16 (used when out_mxfp8 == nullptr)
    uint8_t* out_mxfp8,           // optional [T, 768] E4M3FN (fused routed_up_proj input)
    uint8_t* out_mxfp8_sc,        // optional swizzled UE8M0 scales
    void* slot_out_raw,           // [T*TOPK, 768] FP32 (use_f32_slot!=0) or FP16 (use_f32_slot==0)
    void* scratch_base,           // >= T*TOPK*4224 + T*800 + 2*sz_tiles + 256 bytes
    int T, int E, int TOPK, float clamp_scale, float eps, int w2_is_col, int use_f32_slot
) {
    cudaStream_t st = tortoise_get_stream();
    uint8_t* base = (uint8_t*)scratch_base;
    auto align256 = [](size_t v) -> size_t { return (v + 255) & ~(size_t)255; };
    int bm = (T <= 1024) ? 32 : 128;
    int max_tiles = E + (T * TOPK) / bm;
    if (max_tiles > T * TOPK) max_tiles = T * TOPK;
    if (max_tiles < 1) max_tiles = 1;

    size_t sz_h_fp8 = align256((size_t)T * (size_t)TOPK * 4096);
    size_t sz_h_sc  = align256((size_t)T * (size_t)TOPK * 128);
    size_t sz_x_fp8 = align256((size_t)T * 768);
    size_t sz_x_sc  = align256((size_t)T * 24);
    size_t sz_tiles = align256((size_t)max_tiles * sizeof(int32_t));
    uint8_t* h_fp8      = base;
    uint8_t* h_sc       = h_fp8 + sz_h_fp8;
    uint8_t* x_fp8      = h_sc + sz_h_sc;
    uint8_t* x_sc       = x_fp8 + sz_x_fp8;
    int32_t* tile_e     = (int32_t*)(x_sc + sz_x_sc);
    int32_t* tile_m0    = (int32_t*)((uint8_t*)tile_e + sz_tiles);
    int32_t* d_grp_off  = (int32_t*)((uint8_t*)tile_m0 + sz_tiles); // [33] i32 (132 B <= 256 B)

    // 1. Pre-quantize x_latent [T, 768] -> MXFP8 ONCE per layer + build compact tile & group table!
    nemo_quantize_bf16_to_mxfp8_plain_k768_kernel<<<T, 256, 0, st>>>(
        (const __nv_bfloat16*)x_latent, x_fp8, x_sc, T
    );
    nemo_moe_build_tiles_kernel<<<1, 512, 0, st>>>(counts, tile_e, tile_m0, d_grp_off, E, bm);

    // 2 + 3. Fused Grouped W1 -> W2:
    // For T <= 1024: single-pass BM=32, BN=64 (h_fp8 <= 40 MiB).
    // For T > 1024: BM=128, BN=128 + L2-resident expert-group W1->W2 scheduling so h_fp8 (~10 MiB/group)
    // stays 100% inside GB10's 24 MiB L2 cache instead of spilling 346 MiB to DRAM!
    float inv_clamp = 1.0f / clamp_scale;
    const bool f32_slot = (use_f32_slot != 0) && (T <= 4096);
    if (T <= 1024) {
        dim3 g1(4096 / 64, max_tiles);
        dim3 g2(768 / 64, max_tiles);
        nemo_mxfp4_moe_w1_mxf8f4_kernel<32, 64, 128, 1><<<g1, 128, 0, st>>>(
            x_fp8, x_sc, sorted_ts, counts, offsets, tile_e, tile_m0, d_grp_off, 0, 32,
            w1_fp4_all, w1_sc_all, h_fp8, h_sc, TOPK, clamp_scale, inv_clamp
        );
        if (f32_slot) {
            if (w2_is_col) {
                nemo_mxfp4_moe_w2_mxf8f4_kernel<32, 64, 128, 1, 1, 64, 34, true><<<g2, 128, 0, st>>>(
                    h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, 0, 32,
                    w2_fp4_all, w2_sc_all, slot_out_raw
                );
            } else {
                nemo_mxfp4_moe_w2_mxf8f4_kernel<32, 64, 128, 1, 0, 64, 32, true><<<g2, 128, 0, st>>>(
                    h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, 0, 32,
                    w2_fp4_all, w2_sc_all, slot_out_raw
                );
            }
        } else {
            if (w2_is_col) {
                nemo_mxfp4_moe_w2_mxf8f4_kernel<32, 64, 128, 1, 1, 64, 34, false><<<g2, 128, 0, st>>>(
                    h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, 0, 32,
                    w2_fp4_all, w2_sc_all, slot_out_raw
                );
            } else {
                nemo_mxfp4_moe_w2_mxf8f4_kernel<32, 64, 128, 1, 0, 64, 32, false><<<g2, 128, 0, st>>>(
                    h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, 0, 32,
                    w2_fp4_all, w2_sc_all, slot_out_raw
                );
            }
        }
    } else {
        // Native sm_120a/sm_121a kind::mxf4 W4A4 MoE (default on for T > 1024 && w2_is_col && !f32_slot)
        static int s_use_mxf4 = -1;
        if (s_use_mxf4 < 0) {
            const char* env = getenv("NEMO_MOE_MXF4");
            s_use_mxf4 = (env && env[0] == '0') ? 0 : 1;
        }
        if (s_use_mxf4 && w2_is_col && !f32_slot) {
            size_t sz_h_fp4 = align256((size_t)T * (size_t)TOPK * 2048);
            uint8_t* h_fp4 = base;
            uint8_t* h_sc4 = h_fp4 + sz_h_fp4;
            uint8_t* x_fp4 = h_sc4 + sz_h_sc;
            uint8_t* x_sc4 = x_fp4 + align256((size_t)T * 384);
            nemo_quantize_bf16_to_mxfp4_plain_k768_kernel<<<T, 256, 0, st>>>(
                (const __nv_bfloat16*)x_latent, x_fp4, x_sc4, T
            );
            int g_step = (T <= 4096) ? 4 : ((T <= 8192) ? 2 : 1);
            if (const char* gs_env = getenv("NEMO_MOE_GSTEP")) {
                int v = atoi(gs_env);
                if (v == 1 || v == 2 || v == 4 || v == 8) g_step = v;
            }
            int grid_y = 48;
            dim3 g1(4096 / 128, grid_y);
            dim3 g2(768 / 128, grid_y);
            // Overlap W2 of group g with W1 of group g+1 (at most 2 groups in flight, so h_fp4 stays in
            // L2). Groups touch disjoint h_fp4 / slot_out rows; the output is bitwise unchanged.
            const char* mp_env = getenv("NEMO_MOE_PIPE");
            const bool mp = !(mp_env && mp_env[0] == '0') && nemo_prefill_pipe_init();
            cudaStream_t st2 = mp ? g_pipe_stream : st;
            int gi = 0;
            for (int g = 0; g < 32; g += g_step, ++gi) {
                int g_end = (g + g_step < 32) ? (g + g_step) : 32;
                if (mp && gi >= 2) cudaStreamWaitEvent(st, g_pipe_done_evt[gi & 1], 0);
                nemo_mxfp4_moe_w1_mxf4_kernel<128, 128, 256, 4><<<g1, 256, 0, st>>>(
                    x_fp4, x_sc4, sorted_ts, counts, offsets, tile_e, tile_m0, d_grp_off, g, g_end,
                    w1_fp4_all, w1_sc_all, h_fp4, h_sc4, TOPK, clamp_scale, inv_clamp
                );
                if (mp) { cudaEventRecord(g_pipe_ready_evt[gi & 1], st); cudaStreamWaitEvent(st2, g_pipe_ready_evt[gi & 1], 0); }
                nemo_mxfp4_moe_w2_mxf4_col_kernel<128, 128, 256, 4><<<g2, 256, 0, st2>>>(
                    h_fp4, h_sc4, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, g, g_end,
                    w2_fp4_all, w2_sc_all, (__half*)slot_out_raw
                );
                if (mp) cudaEventRecord(g_pipe_done_evt[gi & 1], st2);
            }
            if (mp) cudaStreamWaitEvent(st, g_pipe_done_evt[(gi - 1) & 1], 0);
        } else {
        // Persistent-CTA grid.y=48 (1:1 with 48 SMs) + BM=128, BN=128, 512t.
        // Larger expert groups amortize launch/tail overhead while keeping h_fp8 in L2.
        int g_step = 2;
        int grid_y = 48;
        dim3 g1(4096 / 128, grid_y);
        dim3 g2(768 / 128, grid_y);
        for (int g = 0; g < 32; g += g_step) {
            int g_end = (g + g_step < 32) ? (g + g_step) : 32;
            nemo_mxfp4_moe_w1_mxf8f4_kernel<128, 128, 512, 2><<<g1, 512, 0, st>>>(
                x_fp8, x_sc, sorted_ts, counts, offsets, tile_e, tile_m0, d_grp_off, g, g_end,
                w1_fp4_all, w1_sc_all, h_fp8, h_sc, TOPK, clamp_scale, inv_clamp
            );
            if (f32_slot) {
                if (w2_is_col) {
                    nemo_mxfp4_moe_w2_mxf8f4_kernel<128, 128, 512, 2, 1, 64, 34, true><<<g2, 512, 0, st>>>(
                        h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, g, g_end,
                        w2_fp4_all, w2_sc_all, slot_out_raw
                    );
                } else {
                    nemo_mxfp4_moe_w2_mxf8f4_kernel<128, 128, 512, 2, 0, 64, 32, true><<<g2, 512, 0, st>>>(
                        h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, g, g_end,
                        w2_fp4_all, w2_sc_all, slot_out_raw
                    );
                }
            } else {
                if (w2_is_col) {
                    nemo_mxfp4_moe_w2_mxf8f4_kernel<128, 128, 512, 2, 1, 64, 34, false><<<g2, 512, 0, st>>>(
                        h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, g, g_end,
                        w2_fp4_all, w2_sc_all, slot_out_raw
                    );
                } else {
                    nemo_mxfp4_moe_w2_mxf8f4_kernel<128, 128, 512, 2, 0, 64, 32, false><<<g2, 512, 0, st>>>(
                        h_fp8, h_sc, sorted_ts, topk_weights, counts, offsets, tile_e, tile_m0, d_grp_off, g, g_end,
                        w2_fp4_all, w2_sc_all, slot_out_raw
                    );
                }
            }
        }
        }
    }
    if (out_mxfp8 != nullptr && out_mxfp8_sc != nullptr) {
        int t_pad = ((T + 127) / 128) * 128;
        if (f32_slot) {
            nemo_moe_reduce_topk_rmsnorm_to_mxfp8_swz_kernel<true><<<t_pad, 128, 0, st>>>(
                slot_out_raw, (const __nv_bfloat16*)norm_w, out_mxfp8, out_mxfp8_sc, T, TOPK, eps
            );
        } else {
            nemo_moe_reduce_topk_rmsnorm_to_mxfp8_swz_kernel<false><<<t_pad, 128, 0, st>>>(
                slot_out_raw, (const __nv_bfloat16*)norm_w, out_mxfp8, out_mxfp8_sc, T, TOPK, eps
            );
        }
    } else if (f32_slot) {
        nemo_moe_reduce_topk_rmsnorm_f32_kernel<<<T, 128, 0, st>>>(
            (const float*)slot_out_raw, (const __nv_bfloat16*)norm_w,
            (__nv_bfloat16*)out_latent_norm, T, TOPK, eps
        );
    } else {
        nemo_moe_reduce_topk_rmsnorm_f16_kernel<<<T, 128, 0, st>>>(
            (const __half*)slot_out_raw, (const __nv_bfloat16*)norm_w,
            (__nv_bfloat16*)out_latent_norm, T, TOPK, eps
        );
    }
}

void launch_nemo_mxfp4_moe_prefill_mxf8f4(
    const void* x_latent, const int32_t* sorted_ts, const float* topk_weights,
    const int32_t* counts, const int32_t* offsets,
    const uint8_t* w1_fp4_all, const uint8_t* w1_sc_all,
    const uint8_t* w2_fp4_all, const uint8_t* w2_sc_all,
    const void* norm_w, void* out_latent_norm,
    void* slot_out_raw, void* scratch_base,
    int T, int E, int TOPK, float clamp_scale, float eps, int w2_is_col, int use_f32_slot
) {
    launch_nemo_mxfp4_moe_prefill_mxf8f4_ex(
        x_latent, sorted_ts, topk_weights, counts, offsets,
        w1_fp4_all, w1_sc_all, w2_fp4_all, w2_sc_all,
        norm_w, out_latent_norm, nullptr, nullptr,
        slot_out_raw, scratch_base, T, E, TOPK, clamp_scale, eps, w2_is_col, use_f32_slot
    );
}

int launch_nemo_transpose_mxfp4_experts_inplace(
    uint8_t* data_all, uint8_t* scale_all, int E, int N, int K
) {
    if ((N & 31) != 0 || (K & 31) != 0) return -1;
    const int CHUNK_E = 16;
    const size_t exp_data_bytes = (size_t)N * (size_t)(K >> 1);
    const size_t exp_sc_bytes   = (size_t)N * (size_t)(K >> 5);
    const int ce_max = (E < CHUNK_E) ? E : CHUNK_E;
    uint8_t* tmp_data = nullptr;
    uint8_t* tmp_sc = nullptr;
    if (cudaMalloc(&tmp_data, (size_t)ce_max * exp_data_bytes) != cudaSuccess) return -2;
    if (cudaMalloc(&tmp_sc, (size_t)ce_max * exp_sc_bytes) != cudaSuccess) {
        cudaFree(tmp_data);
        return -3;
    }
    cudaStream_t st = tortoise_get_stream();
    const int tiles = (N >> 5) * (K >> 5);
    for (int e0 = 0; e0 < E; e0 += CHUNK_E) {
        int ce = E - e0;
        if (ce > CHUNK_E) ce = CHUNK_E;
        uint8_t* d_ptr = data_all + (size_t)e0 * exp_data_bytes;
        uint8_t* s_ptr = scale_all + (size_t)e0 * exp_sc_bytes;
        dim3 grid(tiles, ce);
        nemo_transpose_mxfp4_to_col_kernel<<<grid, 256, 0, st>>>(d_ptr, s_ptr, tmp_data, tmp_sc, N, K);
        cudaMemcpyAsync(d_ptr, tmp_data, (size_t)ce * exp_data_bytes, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(s_ptr, tmp_sc, (size_t)ce * exp_sc_bytes, cudaMemcpyDeviceToDevice, st);
    }
    cudaStreamSynchronize(st);
    cudaFree(tmp_data);
    cudaFree(tmp_sc);
    return 0;
}

void launch_nemo_mxfp4_col_to_mxfp8_swizzle(
    const uint8_t* w_col_fp4, const uint8_t* w_col_scale,
    uint8_t* dst_fp8, uint8_t* dst_sc_swz, int N, int K
) {
    int k_blks = K >> 5;
    int num_k_tiles = (k_blks + 3) >> 2;
    int tiles = (N >> 5) * k_blks;
    nemo_mxfp4_col_to_mxfp8_swizzle_kernel<<<tiles, 128, 0, tortoise_get_stream()>>>(
        w_col_fp4, w_col_scale, dst_fp8, dst_sc_swz, N, K, num_k_tiles);
}

void launch_nemo_dequant_mxfp4_col_to_bf16(
    const uint8_t* w_col_fp4, const uint8_t* w_col_scale, void* dst_bf16, int N, int K
) {
    int tiles = (N >> 5) * (K >> 5);
    nemo_dequant_mxfp4_col_to_bf16_kernel<<<tiles, 256, 0, tortoise_get_stream()>>>(
        w_col_fp4, w_col_scale, (__nv_bfloat16*)dst_bf16, N, K);
}

void launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted(
    const void* h_mid, const int32_t* topk_ids, const float* topk_weights,
    const int32_t* sorted_ts,
    const uint8_t* w2_col_fp4, const uint8_t* w2_col_scale, void* out_latent,
    float* accum_f32_scratch, int T, int TOPK, int N,
    const void* norm_w, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    static float act_thresh = -1.0f;
    if (act_thresh < 0.0f) {
        const char* env = std::getenv("NEMO_MOE_W2_THRESH");
        act_thresh = (env && env[0]) ? strtof(env, nullptr) : 0.05f;
    }
    int split_k = (T <= 2) ? 2 : 1;
    dim3 grid(3 * split_k, T * TOPK);
    if (T <= 64 && N == 768) {
        nemo_mxfp4_moe_w2_col_sparse_k4096_kernel<true><<<grid, 128, 0, st>>>(
            (const __nv_bfloat16*)h_mid, topk_ids, topk_weights, sorted_ts,
            w2_col_fp4, w2_col_scale, accum_f32_scratch, T, TOPK, split_k, act_thresh);
        nemo_f32_slots_reduce_rmsnorm_bf16_kernel<<<T, 256, 0, st>>>(
            accum_f32_scratch, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_latent,
            T, TOPK * split_k, eps);
    } else {
        cudaMemsetAsync(accum_f32_scratch, 0, (size_t)T * N * sizeof(float), st);
        nemo_mxfp4_moe_w2_col_sparse_k4096_kernel<false><<<grid, 128, 0, st>>>(
            (const __nv_bfloat16*)h_mid, topk_ids, topk_weights, sorted_ts,
            w2_col_fp4, w2_col_scale, accum_f32_scratch, T, TOPK, split_k, act_thresh);
        if (norm_w != nullptr) {
            nemo_f32_rmsnorm_bf16_kernel<<<T, 256, 0, st>>>(
                accum_f32_scratch, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_latent, T, N, eps);
        } else {
            int tot = T * N;
            nemo_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
                accum_f32_scratch, (__nv_bfloat16*)out_latent, tot);
        }
    }
}

void launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
    const void* h_mid, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w2_col_fp4, const uint8_t* w2_col_scale, void* out_latent,
    float* accum_f32_scratch, int T, int TOPK, int N,
    const void* norm_w, float eps
) {
    launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted(
        h_mid, topk_ids, topk_weights, nullptr,
        w2_col_fp4, w2_col_scale, out_latent, accum_f32_scratch, T, TOPK, N, norm_w, eps);
}

void launch_nemo_mxfp4_moe_w2_col_unique_sparse_k4096(
    const void* h_mid, const int32_t* topk_ids, const float* topk_weights,
    const int32_t* expert_counts, const int32_t* expert_offsets, const int32_t* sorted_ts,
    const uint8_t* w2_col_fp4, const uint8_t* w2_col_scale, void* out_latent,
    float* accum_f32_scratch, int T, int TOPK, int N,
    const void* norm_w, float eps
) {
    cudaStream_t st = tortoise_get_stream();
    cudaMemsetAsync(accum_f32_scratch, 0, (size_t)T * N * sizeof(float), st);
    int total_tasks = 6 * T * TOPK;
    int max_ctas = (T <= 4) ? 96 : 192;
    int grid = (total_tasks < max_ctas) ? total_tasks : max_ctas;
    nemo_mxfp4_moe_w2_col_unique_sparse_k4096_kernel<<<grid, 128, 0, st>>>(
        (const __nv_bfloat16*)h_mid, topk_ids, topk_weights,
        expert_counts, expert_offsets, sorted_ts,
        w2_col_fp4, w2_col_scale, accum_f32_scratch, T, TOPK);
    if (norm_w != nullptr) {
        nemo_f32_rmsnorm_bf16_kernel<<<T, 256, 0, st>>>(
            accum_f32_scratch, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_latent, T, N, eps);
    } else {
        int tot = T * N;
        nemo_f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
            accum_f32_scratch, (__nv_bfloat16*)out_latent, tot);
    }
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
        logits, bias, topk_ids, topk_weights, T, E, TOPK, routed_scale, TOPK, 0.0f, 1.0f);
}

void launch_nemo_sigmoid_bias_topk_pruned(
    const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
    int T, int E, int TOPK, float routed_scale,
    int min_k, float prune_ratio, float cum_mass
) {
    nemo_sigmoid_bias_topk_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        logits, bias, topk_ids, topk_weights, T, E, TOPK, routed_scale, min_k, prune_ratio, cum_mass);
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
    int T, int HQ, int D, int seq_start, int topk, float scale, int q_stride
) {
    if (HQ == 16 && D == 256) {
        nemo_dsa_mqa_attn_bf16_shared_kernel<<<T, 512, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
            topk_indices, (__nv_bfloat16*)out, T, seq_start, topk, scale, q_stride);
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

void launch_nemo_rmsnorm_gated_strided(
    const void* o, const void* z_base, const void* w, void* out,
    int T, int H, int DV, int z_row_stride, int z_col_off, int per_head_w, float eps
) {
    nemo_rmsnorm_gated_strided_kernel<<<T * H, DV, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)o, (const __nv_bfloat16*)z_base,
        (const __nv_bfloat16*)w, (__nv_bfloat16*)out,
        T, H, DV, z_row_stride, z_col_off, per_head_w, eps);
}

void launch_nemo_rmsnorm_gated_to_mxfp8_swizzle(
    const void* o, const void* z, const void* w,
    uint8_t* dst_fp8, uint8_t* dst_sc_swz,
    int T, int H, int per_head_w, float eps
) {
    int t_pad = (T + 127) & ~127;
    dim3 grid(H, t_pad);
    nemo_rmsnorm_gated_to_mxfp8_swizzle_kernel<<<grid, 64, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)o, (const __nv_bfloat16*)z, (const __nv_bfloat16*)w,
        dst_fp8, dst_sc_swz, T, H, per_head_w, eps);
}

void launch_nemo_rmsnorm_gated_strided_scaled_to_mxfp8_swizzle(
    const void* o, const void* z_base, const float* row_scale, const float* col_scale, int row_scale_stride,
    const void* w, uint8_t* dst_fp8, uint8_t* dst_sc_swz,
    int T, int H, int z_row_stride, int z_col_off, int per_head_w, float eps
) {
    int t_pad = (T + 127) & ~127;
    dim3 grid(H, t_pad);
    nemo_rmsnorm_gated_strided_scaled_to_mxfp8_swizzle_kernel<<<grid, 64, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)o, (const __nv_bfloat16*)z_base, row_scale, col_scale, row_scale_stride,
        (const __nv_bfloat16*)w, dst_fp8, dst_sc_swz, T, H, z_row_stride, z_col_off, per_head_w, eps);
}

void launch_nemo_clamped_relu2_to_mxfp8_swizzle(
    const void* src_bf16, uint8_t* dst_fp8, uint8_t* dst_sc_swz,
    int T, int K, float clamp_scale
) {
    int num_blks = K >> 5;
    int t_pad = (T + 127) & ~127;
    dim3 grid((num_blks + 3) >> 2, t_pad);
    nemo_clamped_relu2_to_mxfp8_swizzle_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src_bf16, dst_fp8, dst_sc_swz, T, K, clamp_scale, 1.0f / clamp_scale);
}

void launch_nemo_scaled_clamped_relu2_to_fp8_rowwise(
    const void* src_bf16, const float* row_scale, const float* col_scale, int row_scale_stride,
    uint8_t* dst_fp8, float* dst_scale,
    int T, int K, float clamp_scale
) {
    nemo_scaled_clamped_relu2_to_fp8_rowwise_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src_bf16, row_scale, col_scale, row_scale_stride,
        dst_fp8, dst_scale, T, K, clamp_scale, 1.0f / clamp_scale);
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

void launch_nemo_dsa_indexer_scores_batched(
    const void* q, const void* w, const void* const* k_ptrs,
    const int32_t* seq_starts, const int32_t* use_topk, float* scores,
    int B, int step_t, int H, int D, int scores_stride, float w_scale
) {
    dim3 grid(256, B);
    nemo_dsa_indexer_scores_batched_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)w,
        (const __nv_bfloat16* const*)k_ptrs, seq_starts, use_topk,
        scores, B, step_t, H, D, scores_stride, w_scale);
}

// NEMO_DSA_SPLIT=0 restores the single-CTA-per-token DSA attention / top-K and the scalar indexer.
static bool nemo_dsa_split_enabled() {
    const char* env = getenv("NEMO_DSA_SPLIT");
    return !(env && env[0] == '0');
}

void launch_nemo_dsa_topk_select_batched(
    const float* scores, const int32_t* seq_starts, const int32_t* use_topk,
    int32_t* topk_out, int B, int step_t, int scores_stride, int K,
    void* part_buf, size_t part_bytes
) {
    cudaStream_t st = tortoise_get_stream();
    const size_t parts = (size_t)B * step_t * NEMO_TOPK_PARTS;
    if (nemo_dsa_split_enabled() && part_buf && parts * (sizeof(float2) + 256 * sizeof(int32_t)) <= part_bytes) {
        float2* part_mm = (float2*)part_buf;
        int32_t* part_hist = (int32_t*)(part_mm + parts);
        dim3 grid(NEMO_TOPK_PARTS, step_t, B);
        nemo_dsa_topk_range_kernel<<<grid, 256, 0, st>>>(scores, seq_starts, use_topk, part_mm, B, step_t, scores_stride, K);
        nemo_dsa_topk_hist_kernel<<<grid, 256, 0, st>>>(scores, seq_starts, use_topk, part_mm, part_hist, B, step_t, scores_stride, K);
        nemo_dsa_topk_gather_kernel<<<grid, 256, 0, st>>>(scores, seq_starts, use_topk, part_mm, part_hist, topk_out, B, step_t, scores_stride, K);
        return;
    }
    dim3 grid(step_t, B);
    nemo_dsa_topk_select_batched_kernel<<<grid, 256, 0, st>>>(
        scores, seq_starts, use_topk, topk_out, B, step_t, scores_stride, K);
}

void launch_nemo_idx_k_layernorm_write_fp8(
    const void* raw, const void* w, const void* b,
    uint8_t* dst_fp8, float* dst_scale,
    int T, int seq_start, float eps
) {
    if (T <= 0) return;
    nemo_idx_k_layernorm_write_fp8_kernel<<<T, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)raw, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
        dst_fp8, dst_scale, T, seq_start, eps);
}

void launch_nemo_idx_k_layernorm_write_batched_fp8(
    const void* raw, const void* w, const void* b,
    uint8_t* const* dst_fp8_ptrs, float* const* dst_scale_ptrs,
    const int32_t* seq_starts, int B, int step_t, float eps
) {
    int total = B * step_t;
    if (total <= 0) return;
    nemo_idx_k_layernorm_write_batched_fp8_kernel<<<total, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)raw, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
        dst_fp8_ptrs, dst_scale_ptrs, seq_starts, B, step_t, eps);
}

void launch_nemo_dsa_indexer_scores_fp8(
    const void* q, const void* w, const uint8_t* k_cache_fp8, const float* k_scale,
    float* scores, int T, int H, int D, int seq_start, int seq_len_stride, float w_scale
) {
    dim3 grid((seq_len_stride + 3) / 4, T);
    nemo_dsa_indexer_scores_fp8_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)w,
        k_cache_fp8, k_scale, scores, T, H, D, seq_start, seq_len_stride, w_scale);
}

void launch_nemo_dsa_indexer_scores_batched_fp8(
    const void* q, const void* w, const uint8_t* const* k_ptrs, const float* const* k_scale_ptrs,
    const int32_t* seq_starts, const int32_t* use_topk, float* scores,
    int B, int step_t, int H, int D, int scores_stride, float w_scale
) {
    dim3 grid(256, B);
    if (nemo_dsa_split_enabled() && H == 4 && D == 128 && step_t <= 16) {
        nemo_dsa_indexer_scores_batched_fp8_tc_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)w, k_ptrs, k_scale_ptrs, seq_starts, use_topk,
            scores, B, step_t, scores_stride, w_scale);
        return;
    }
    nemo_dsa_indexer_scores_batched_fp8_kernel<<<grid, 128, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)w,
        k_ptrs, k_scale_ptrs, seq_starts, use_topk,
        scores, B, step_t, H, D, scores_stride, w_scale);
}

void launch_nemo_dsa_indexer_topk_fp8_tc(
    const void* q,             // [T, 4, 128] BF16
    const void* w,             // [T, 4] BF16
    const uint8_t* k_fp8,      // [S, 128] E4M3
    const float* k_scale,      // [S] FP32
    int32_t* topk_out,         // [T, K] int32
    void* scratch,             // O(T) scratch (no [T, S] or [T, 4, S]!)
    size_t scratch_bytes,
    int T, int S, int seq_start, int K, float w_scale
) {
    if (T <= 0 || S <= 0) return;
    cudaStream_t st = tortoise_get_stream();

    auto align256 = [](size_t v) -> size_t { return (v + 255) & ~(size_t)255; };
    uint8_t* base = (uint8_t*)scratch;
    size_t sz_q_fp8  = align256((size_t)T * 4 * 128);
    size_t sz_wq_eff = align256((size_t)T * 4 * sizeof(float));
    size_t sz_hist   = align256((size_t)T * 256 * sizeof(int32_t));
    size_t sz_sb     = align256((size_t)T * sizeof(int32_t));
    size_t sz_gt     = align256((size_t)T * sizeof(int32_t));
    size_t sz_eq     = align256((size_t)T * sizeof(int32_t));
    size_t used = sz_q_fp8 + sz_wq_eff + sz_hist + sz_sb + sz_gt + sz_eq;

    size_t rem = (scratch_bytes > used) ? (scratch_bytes - used) : 0;
    // Account for 256B alignment padding between eq_scores and eq_ids so we NEVER write past scratch_bytes!
    size_t safe_rem = (rem > 256) ? (rem - 256) : 0;
    int eq_cap = (int)(safe_rem / ((size_t)T * 8));
    if (eq_cap > 8192) eq_cap = 8192;
    if (eq_cap < 1) eq_cap = 1;
    size_t sz_eq_scores = align256((size_t)T * (size_t)eq_cap * sizeof(float));

    uint8_t* q_fp8     = base;
    float*   wq_eff    = (float*)(q_fp8 + sz_q_fp8);
    int32_t* hist      = (int32_t*)((uint8_t*)wq_eff + sz_wq_eff);
    int32_t* split_bin = (int32_t*)((uint8_t*)hist + sz_hist);
    int32_t* gt_cnt    = (int32_t*)((uint8_t*)split_bin + sz_sb);
    int32_t* eq_cnt    = (int32_t*)((uint8_t*)gt_cnt + sz_gt);
    float*   eq_scores = (float*)((uint8_t*)eq_cnt + sz_eq);
    int32_t* eq_ids    = (int32_t*)((uint8_t*)eq_scores + sz_eq_scores);

    // 1. Quantize Q to FP8 E4M3 + pre-multiply wq_eff + zero hist & counters
    nemo_dsa_idx_q_quant_and_zero_kernel<<<T, 128, 0, st>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)w,
        q_fp8, wq_eff, hist, gt_cnt, eq_cnt, T, w_scale
    );

    // Choose keys_per_cta in [64, 16384] (multiple of 64) for full SM saturation + uint16 SMEM hist safety
    int n_m_tiles = (T + 31) / 32;
    int target_n_ctas = (256 + n_m_tiles - 1) / n_m_tiles;
    if (target_n_ctas < 1) target_n_ctas = 1;
    int keys_per_cta = (S + target_n_ctas - 1) / target_n_ctas;
    keys_per_cta = ((keys_per_cta + 63) / 64) * 64;
    if (keys_per_cta < 64) keys_per_cta = 64;
    if (keys_per_cta > 4096) keys_per_cta = 4096;
    // Grid: (n_m_tiles, n_n_tiles) -> M fastest so all 48 SMs share the SAME 512 KiB K_fp8 slice in L2!
    dim3 grid_tc(n_m_tiles, (S + keys_per_cta - 1) / keys_per_cta);

    // 2. Pass 1: Fused FP8 TC Q@K^T + ReLU + head-sum + causal mask -> SMEM histogram -> global hist
    nemo_dsa_indexer_fp8_pass1_hist_kernel<<<grid_tc, 256, 0, st>>>(
        q_fp8, wq_eff, k_fp8, k_scale, hist, T, S, seq_start, keys_per_cta, K
    );

    // 3. Find split_bin[t] from global hist[T, 256]
    nemo_dsa_indexer_fp8_find_thresh_kernel<<<T, 32, 0, st>>>(hist, split_bin, T, K);

    // 4. Pass 2: Fused FP8 TC Gather (bin > sb -> topk_out; bin == sb -> eq_scores/eq_ids)
    nemo_dsa_indexer_fp8_pass2_gather_kernel<<<grid_tc, 256, 0, st>>>(
        q_fp8, wq_eff, k_fp8, k_scale, split_bin,
        gt_cnt, eq_cnt, topk_out, eq_scores, eq_ids,
        T, S, seq_start, K, eq_cap, keys_per_cta
    );

    // 5. Finalize: exact top-(K - gt_cnt[t]) from eq_scores/eq_ids into topk_out[t, gt_cnt..K)
    nemo_dsa_indexer_fp8_finalize_kernel<<<T, 256, 0, st>>>(
        eq_scores, eq_ids, gt_cnt, eq_cnt, split_bin, topk_out, T, K, eq_cap, seq_start
    );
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

void launch_nemo_split_qkvz_conv1d_silu_batched(
    const void* qkvz, void* q, void* k, void* v, void* z,
    void* const* cq_ptrs, void* const* ck_ptrs, void* const* cv_ptrs,
    void* const* hq_ptrs, void* const* hk_ptrs, void* const* hv_ptrs,
    const void* w_q, const void* w_k, const void* w_v,
    int B, int step_t, int q_dim, int k_dim, int v_dim, int z_dim
) {
    int work_dim = z ? (q_dim + k_dim + v_dim + z_dim) : (q_dim + k_dim + v_dim);
    dim3 grid((work_dim + 255) / 256, B);
    nemo_split_qkvz_conv1d_silu_batched_kernel<<<grid, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkvz,
        (__nv_bfloat16*)q, (__nv_bfloat16*)k, (__nv_bfloat16*)v, (__nv_bfloat16*)z,
        (__nv_bfloat16* const*)cq_ptrs, (__nv_bfloat16* const*)ck_ptrs, (__nv_bfloat16* const*)cv_ptrs,
        (__nv_bfloat16* const*)hq_ptrs, (__nv_bfloat16* const*)hk_ptrs, (__nv_bfloat16* const*)hv_ptrs,
        (const __nv_bfloat16*)w_q, (const __nv_bfloat16*)w_k, (const __nv_bfloat16*)w_v,
        B, step_t, q_dim, k_dim, v_dim, z_dim
    );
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

void launch_nemo_restore_gdp_hist(const uint64_t* entries, int n_gdp, int H, int NH, int pos) {
    if (n_gdp <= 0) return;
    cudaStream_t st = tortoise_get_stream();
    if (pos == 0) {
        // Entries [0..n_gdp) are SSM S_0, entries [n_gdp..4*n_gdp) are conv q/k/v
        nemo_restore_gdp_hist_kernel<<<n_gdp * 4, 256, 0, st>>>(entries, 0);
    } else {
        // Restore conv q/k/v at `pos`, and replay SSM from S_0 + tiny replay_hist[0..pos-1]
        nemo_restore_gdp_hist_kernel<<<n_gdp * 3, 256, 0, st>>>(entries + (size_t)n_gdp * 3, pos);
        dim3 g_rep(H, 2, n_gdp);
        nemo_replay_gdp_ssm_hist_kernel<<<g_rep, 128, 0, st>>>(entries, pos, H, NH);
    }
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
    void* out, int B, int step_t, int HQ, int D, int topk, float scale, int q_stride
) {
    dim3 grid(HQ, step_t, B);
    nemo_dsa_mqa_attn_batched_bf16_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16* const*)k_ptrs, (const __nv_bfloat16* const*)v_ptrs,
        seq_starts, topk_indices, use_topk_flags, (__nv_bfloat16*)out, B, step_t, HQ, D, topk, scale, q_stride);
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

void launch_nemo_kv_write_from_qkv_fp8(
    const void* qkv, uint8_t* k_cache, uint8_t* v_cache,
    float* k_scales, float* v_scales, int T, int q_dim, int D, int seq_start
) {
    if (T <= 0) return;
    nemo_kv_write_from_qkv_fp8_kernel<<<T, 64, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkv, k_cache, v_cache, k_scales, v_scales, T, q_dim, D, seq_start);
}

void launch_nemo_kv_write_from_qkv_batched_fp8(
    const void* qkv, uint8_t* const* k_ptrs, uint8_t* const* v_ptrs,
    float* const* k_scale_ptrs, float* const* v_scale_ptrs,
    const int32_t* seq_starts, int B, int step_t, int q_dim, int D
) {
    if (B <= 0 || step_t <= 0) return;
    dim3 grid(step_t, B);
    nemo_kv_write_from_qkv_batched_fp8_kernel<<<grid, 64, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkv, k_ptrs, v_ptrs, k_scale_ptrs, v_scale_ptrs, seq_starts, B, step_t, q_dim, D);
}

void launch_nemo_kv_write_from_qkv_bf16(
    const void* qkv, void* k_cache, void* v_cache, int T, int q_dim, int D, int seq_start
) {
    if (T <= 0) return;
    nemo_kv_write_from_qkv_bf16_kernel<<<T, 64, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkv, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, T, q_dim, D, seq_start);
}

void launch_nemo_kv_write_from_qkv_batched_bf16(
    const void* qkv, void* const* k_ptrs, void* const* v_ptrs,
    const int32_t* seq_starts, int B, int step_t, int q_dim, int D
) {
    if (B <= 0 || step_t <= 0) return;
    dim3 grid(step_t, B);
    nemo_kv_write_from_qkv_batched_bf16_kernel<<<grid, 64, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)qkv, (__nv_bfloat16* const*)k_ptrs, (__nv_bfloat16* const*)v_ptrs,
        seq_starts, B, step_t, q_dim, D);
}

void launch_nemo_dsa_mqa_attn_fp8(
    const void* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const float* k_scales, const float* v_scales,
    const int32_t* topk_indices, void* out,
    int T, int HQ, int D, int seq_start, int topk, float scale, int q_stride
) {
    if (T >= 16 && HQ == 16 && D == 256) {
        if (topk_indices == nullptr && T >= 32) {
            nemo_dsa_mqa_attn_fp8_dense_q4_kernel<<<(T + 3) / 4, 512, 0, tortoise_get_stream()>>>(
                (const __nv_bfloat16*)q, k_cache, v_cache, k_scales, v_scales,
                (__nv_bfloat16*)out, T, seq_start, scale, q_stride);
            NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_fp8_dense_q4_kernel");
            return;
        }
        static int s_dsa_v3 = -1;
        if (s_dsa_v3 < 0) {
            const char* env = getenv("NEMO_DSA_V3");
            s_dsa_v3 = (env && env[0] == '0') ? 0 : 1;
        }
        if (s_dsa_v3 && topk_indices != nullptr) {
            nemo_dsa_mqa_attn_fp8_tc_v3_tk64_kernel<<<T, 128, 0, tortoise_get_stream()>>>(
                (const __nv_bfloat16*)q, k_cache, v_cache, k_scales, v_scales,
                topk_indices, (__nv_bfloat16*)out, T, seq_start, topk, scale, q_stride);
            NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_fp8_tc_v3_tk64_kernel");
            return;
        }
        nemo_dsa_mqa_attn_fp8_tc_kernel<<<T, 128, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, k_cache, v_cache, k_scales, v_scales,
            topk_indices, (__nv_bfloat16*)out, T, seq_start, topk, scale, q_stride);
        NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_fp8_tc_kernel");
        return;
    }
    nemo_dsa_mqa_attn_fp8_shared_kernel<<<T, 512, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, k_cache, v_cache, k_scales, v_scales,
        topk_indices, (__nv_bfloat16*)out, T, seq_start, topk, scale, q_stride);
    NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_fp8_shared_kernel");
}

void launch_nemo_dsa_mqa_attn_batched_fp8(
    const void* q, const uint8_t* const* k_ptrs, const uint8_t* const* v_ptrs,
    const float* const* k_scale_ptrs, const float* const* v_scale_ptrs,
    const int32_t* seq_starts, const int32_t* topk_indices, const int32_t* use_topk_flags,
    void* out, int B, int step_t, int HQ, int D, int topk, float scale, int q_stride,
    void* part_buf, size_t part_bytes
) {
    if (HQ == 16 && D == 256) {
        const int n_parts = (topk + NEMO_DSA_PART_KEYS - 1) / NEMO_DSA_PART_KEYS;
        const size_t slots = (size_t)B * step_t * n_parts * 16;
        if (nemo_dsa_split_enabled() && part_buf && slots * (256 * sizeof(float) + sizeof(float2)) <= part_bytes) {
            float* part_o = (float*)part_buf;
            float2* part_ml = (float2*)(part_o + slots * 256);
            cudaStream_t st = tortoise_get_stream();
            nemo_dsa_mqa_attn_batched_fp8_split_kernel<<<dim3(step_t, B, n_parts), 512, 0, st>>>(
                (const __nv_bfloat16*)q, k_ptrs, v_ptrs, k_scale_ptrs, v_scale_ptrs,
                seq_starts, topk_indices, use_topk_flags, part_o, part_ml, B, step_t, topk, scale, q_stride);
            nemo_dsa_mqa_attn_merge_kernel<<<dim3(step_t, B), 512, 0, st>>>(
                part_o, part_ml, seq_starts, topk_indices, use_topk_flags, (__nv_bfloat16*)out, B, step_t, topk, n_parts);
            NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_batched_fp8_split_kernel");
            return;
        }
        dim3 grid(step_t, B);
        nemo_dsa_mqa_attn_batched_fp8_shared_kernel<<<grid, 512, 0, tortoise_get_stream()>>>(
            (const __nv_bfloat16*)q, k_ptrs, v_ptrs, k_scale_ptrs, v_scale_ptrs,
            seq_starts, topk_indices, use_topk_flags, (__nv_bfloat16*)out, B, step_t, topk, scale, q_stride);
        NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_batched_fp8_shared_kernel");
        return;
    }
    dim3 grid(HQ, step_t, B);
    nemo_dsa_mqa_attn_batched_fp8_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, k_ptrs, v_ptrs, k_scale_ptrs, v_scale_ptrs,
        seq_starts, topk_indices, use_topk_flags, (__nv_bfloat16*)out, B, step_t, HQ, D, topk, scale);
    NEMO_DEBUG_CHECK_LAUNCH("nemo_dsa_mqa_attn_batched_fp8_kernel");
}

void launch_nemo_gdp_prefill_wy(
    const void* q, const void* k, const void* v,
    const float* g, const float* beta,
    float* state, void* out, void* scratch_base,
    int T, int H
) {
    cudaStream_t st = tortoise_get_stream();
    // L2-resident sub-batch: 192 tokens (12 chunks of 16 = ~13.0 MiB without K_dec_buf, stays 100% L2-resident!)
    constexpr int MAX_SUB_T = 192;
    const int full_t = (T / 16) * 16;
    uint8_t* base = (uint8_t*)scratch_base;

    for (int t_off = 0; t_off < full_t; t_off += MAX_SUB_T) {
        int sub_t = full_t - t_off;
        if (sub_t > MAX_SUB_T) sub_t = MAX_SUB_T;
        int n_chunks = sub_t / 16;
        size_t nh_c = (size_t)n_chunks * (size_t)H;

        size_t sz_w     = nh_c * 48 * 128 * 2;
        size_t sz_knorm = nh_c * 48 * 128 * 2;
        size_t sz_u     = nh_c * 48 * 64 * 2;
        size_t sz_vhat  = nh_c * 48 * 64 * 2;
        size_t sz_qnorm = nh_c * 16 * 128 * 2;
        size_t sz_gcum  = nh_c * 48 * 4;

        size_t off = 0;
        auto alloc_off = [&](size_t sz) -> uint8_t* {
            uint8_t* p = base + off;
            off += (sz + 255) & ~(size_t)255;
            return p;
        };
        __nv_bfloat16* W_buf      = (__nv_bfloat16*)alloc_off(sz_w);
        __nv_bfloat16* K_norm_buf = (__nv_bfloat16*)alloc_off(sz_knorm);
        __nv_bfloat16* U_buf      = (__nv_bfloat16*)alloc_off(sz_u);
        __nv_bfloat16* V_hat_buf  = (__nv_bfloat16*)alloc_off(sz_vhat);
        __nv_bfloat16* Q_norm_buf = (__nv_bfloat16*)alloc_off(sz_qnorm);
        float* G_cum_buf          = (float*)alloc_off(sz_gcum);
        float* O_inter_buf        = (float*)alloc_off(nh_c * 16 * 64 * 4);

        const __nv_bfloat16* q_sub = (const __nv_bfloat16*)q + (int64_t)t_off * H * 128;
        const __nv_bfloat16* k_sub = (const __nv_bfloat16*)k + (int64_t)t_off * H * 3 * 128;
        const __nv_bfloat16* v_sub = (const __nv_bfloat16*)v + (int64_t)t_off * H * 3 * 64;
        const float* g_sub         = g + (int64_t)t_off * H;
        const float* beta_sub      = beta + (int64_t)t_off * H * 3;
        __nv_bfloat16* out_sub     = (__nv_bfloat16*)out + (int64_t)t_off * H * 64;

        dim3 g_ch(H, n_chunks);
        nemo_gdp_wy_prep_kernel<<<g_ch, 128, 0, st>>>(
            q_sub, k_sub, v_sub, g_sub, beta_sub,
            W_buf, K_norm_buf, U_buf, Q_norm_buf, G_cum_buf, H, n_chunks
        );
        NEMO_DEBUG_CHECK_LAUNCH("nemo_gdp_wy_prep_kernel");

        dim3 g_scan(H, 4);
        nemo_gdp_wy_state_scan_wmma_kernel<<<g_scan, 128, 0, st>>>(
            W_buf, K_norm_buf, U_buf, Q_norm_buf, G_cum_buf,
            state, V_hat_buf, O_inter_buf, H, n_chunks
        );
        NEMO_DEBUG_CHECK_LAUNCH("nemo_gdp_wy_state_scan_wmma_kernel");

        nemo_gdp_wy_intra_out_kernel<<<g_ch, 128, 0, st>>>(
            Q_norm_buf, K_norm_buf, V_hat_buf, O_inter_buf, G_cum_buf, out_sub, H, n_chunks
        );
        NEMO_DEBUG_CHECK_LAUNCH("nemo_gdp_wy_intra_out_kernel");
    }

    int rem = T - full_t;
    if (rem > 0) {
        const __nv_bfloat16* q_rem = (const __nv_bfloat16*)q + (int64_t)full_t * H * 128;
        const __nv_bfloat16* k_rem = (const __nv_bfloat16*)k + (int64_t)full_t * H * 3 * 128;
        const __nv_bfloat16* v_rem = (const __nv_bfloat16*)v + (int64_t)full_t * H * 3 * 64;
        const float* g_rem         = g + (int64_t)full_t * H;
        const float* beta_rem      = beta + (int64_t)full_t * H * 3;
        __nv_bfloat16* out_rem     = (__nv_bfloat16*)out + (int64_t)full_t * H * 64;
        dim3 g_rem_grid(H, 2);
        nemo_gdp_recurrent_smem_d128v64_kernel<<<g_rem_grid, 128, 0, st>>>(
            q_rem, k_rem, v_rem, g_rem, beta_rem, state, nullptr, out_rem, rem, H, 3
        );
        NEMO_DEBUG_CHECK_LAUNCH("nemo_gdp_recurrent_smem_d128v64_kernel (wy_tail)");
    }
}

__device__ __forceinline__ float nemo_silu_f(float x) { return x / (1.0f + __expf(-x)); }

// Vectorized uint4 fused split_qkvz + scale + 4-tap conv1d + silu + WY prep!
// Eliminates writing & re-reading ws.gdp_q, ws.gdp_k, ws.gdp_v (18.5 GB/8K, 37 GB/16K).
__global__ void __launch_bounds__(128, 3) nemo_gdp_wy_prep_fused_vec_kernel(
    const __nv_bfloat16* __restrict__ qkvz,      // [T, 18432]
    const float* __restrict__ row_scale,         // [T] or [1] or nullptr
    const float* __restrict__ col_scale,         // [18432] or nullptr
    int row_scale_stride,
    const __nv_bfloat16* __restrict__ conv_q_in, // [3072, 3]
    const __nv_bfloat16* __restrict__ conv_k_in, // [9216, 3]
    const __nv_bfloat16* __restrict__ conv_v_in, // [4608, 3]
    const __nv_bfloat16* __restrict__ w_conv_q,  // [3072, 4]
    const __nv_bfloat16* __restrict__ w_conv_k,  // [9216, 4]
    const __nv_bfloat16* __restrict__ w_conv_v,  // [4608, 4]
    const float* __restrict__ g,                 // [T, H]
    const float* __restrict__ beta,              // [T, H, 3]
    __nv_bfloat16* __restrict__ W_buf,           // [N_CHUNKS, H, 48, 128]
    __nv_bfloat16* __restrict__ K_norm_buf,      // [N_CHUNKS, H, 48, 128]
    __nv_bfloat16* __restrict__ U_buf,           // [N_CHUNKS, H, 48, 64]
    __nv_bfloat16* __restrict__ Q_norm_buf,      // [N_CHUNKS, H, 16, 128]
    float* __restrict__ G_cum_buf,               // [N_CHUNKS, H, 48]
    int t_base, int H, int N_CHUNKS
) {
    using namespace nvcuda;
    int h = blockIdx.x;
    int c = blockIdx.y;
    if (h >= H || c >= N_CHUNKS) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t0 = t_base + c * 16;
    int64_t ch_idx = (int64_t)c * H + h;

    constexpr int Q_DIM = 24 * 128;      // 3072
    constexpr int K_DIM = 24 * 3 * 128;  // 9216
    constexpr int QKVZ_STRIDE = 18432;

    __shared__ __align__(16) __nv_bfloat16 s_K_bf16[48][128]; // 12 KiB
    __shared__ __align__(16) float s_T[48][48];               //  9 KiB (reused as s_raw during conv!)
    __shared__ __align__(16) __nv_bfloat16 s_T_bf16[48][48];  //  4.5 KiB
    __shared__ __align__(16) float s_tile[4][16][16];         //  4 KiB
    __shared__ float s_g[48];
    __shared__ float s_beta[48];
    __shared__ float s_rs[19];

    __nv_bfloat16 (*s_raw)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(&s_T[0][0]);

    if (tid == 0) {
        float acc = 0.0f;
        for (int tau = 0; tau < 16; ++tau) {
            acc += g[(int64_t)(t0 + tau) * H + h];
            s_g[tau * 3 + 0] = acc; s_g[tau * 3 + 1] = acc; s_g[tau * 3 + 2] = acc;
        }
    }
    if (tid < 48) {
        int tau = tid / 3; int hh = tid - tau * 3;
        s_beta[tid] = beta[((int64_t)(t0 + tau) * H + h) * 3 + hh];
    }
    if (tid < 19) {
        int tt = t0 - 3 + tid;
        s_rs[tid] = (tt >= 0 && row_scale != nullptr && col_scale != nullptr)
            ? ((row_scale_stride != 0) ? row_scale[tt] : row_scale[0])
            : 1.0f;
    }
    __syncthreads();
    if (tid < 48) G_cum_buf[ch_idx * 48 + tid] = s_g[tid];

    auto load_raw_128 = [&](int col_qkvz_base, const __nv_bfloat16* conv_in, int ch_conv_base) {
        #pragma unroll
        for (int idx = tid; idx < 19 * 16; idx += 128) {
            int row = idx >> 4;
            int c8 = (idx & 15) << 3;
            int tt = t0 + row - 3;
            if (tt >= 0) {
                *reinterpret_cast<uint4*>(&s_raw[row][c8]) =
                    __ldg(reinterpret_cast<const uint4*>(qkvz + (int64_t)tt * QKVZ_STRIDE + col_qkvz_base + c8));
            } else {
                int slot = 3 + tt; // tt in {-3,-2,-1} -> {0,1,2}
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    s_raw[row][c8 + j] = conv_in[(size_t)(ch_conv_base + c8 + j) * 3 + slot];
            }
        }
        __syncthreads();
    };

    // 2. Q: 19x128 uint4 load -> conv1d+silu -> L2-norm -> Q_norm_buf
    {
        int ch = h * 128 + tid;
        load_raw_128(h * 128, conv_q_in, h * 128);
        float cs = (row_scale != nullptr && col_scale != nullptr) ? col_scale[ch] : 1.0f;
        uint2 wv = *reinterpret_cast<const uint2*>(w_conv_q + (size_t)ch * 4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 w01 = __bfloat1622float2(wb[0]), w23 = __bfloat1622float2(wb[1]);
        auto get_r = [&](int row) -> float {
            float v = __bfloat162float(s_raw[row][tid]);
            return (t0 + row - 3 >= 0) ? (v * (s_rs[row] * cs)) : v;
        };
        float d0 = get_r(0), d1 = get_r(1), d2 = get_r(2);
        #pragma unroll
        for (int tau = 0; tau < 16; ++tau) {
            float d3 = get_r(tau + 3);
            s_K_bf16[tau][tid] = __float2bfloat16(nemo_silu_f(d0 * w01.x + d1 * w01.y + d2 * w23.x + d3 * w23.y));
            d0 = d1; d1 = d2; d2 = d3;
        }
        __syncthreads();
        for (int tau = wid; tau < 16; tau += 4) {
            uint2 qv = reinterpret_cast<const uint2*>(&s_K_bf16[tau][0])[lane];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float2 f0 = __bfloat1622float2(qb[0]), f1 = __bfloat1622float2(qb[1]);
            float sq = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
            float inv_q = rsqrtf(sq + 1e-6f) * 0.08838834764831845f;
            uint2 ov; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            ob[0] = __floats2bfloat162_rn(f0.x * inv_q, f0.y * inv_q);
            ob[1] = __floats2bfloat162_rn(f1.x * inv_q, f1.y * inv_q);
            reinterpret_cast<uint2*>(Q_norm_buf + (ch_idx * 16 + tau) * 128)[lane] = ov;
        }
        __syncthreads();
    }

    // 3. K: 3 passes of 19x128 uint4 load -> conv1d+silu -> L2-norm -> s_K_bf16 & K_norm_buf
    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        int ch_base = (h * 3 + hh) * 128;
        int col_base = Q_DIM + ch_base;
        load_raw_128(col_base, conv_k_in, ch_base);
        int ch_k = ch_base + tid;
        float cs = (row_scale != nullptr && col_scale != nullptr) ? col_scale[col_base + tid] : 1.0f;
        uint2 wv = *reinterpret_cast<const uint2*>(w_conv_k + (size_t)ch_k * 4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 w01 = __bfloat1622float2(wb[0]), w23 = __bfloat1622float2(wb[1]);
        auto get_r = [&](int row) -> float {
            float v = __bfloat162float(s_raw[row][tid]);
            return (t0 + row - 3 >= 0) ? (v * (s_rs[row] * cs)) : v;
        };
        float d0 = get_r(0), d1 = get_r(1), d2 = get_r(2);
        #pragma unroll
        for (int tau = 0; tau < 16; ++tau) {
            float d3 = get_r(tau + 3);
            s_K_bf16[tau * 3 + hh][tid] = __float2bfloat16(nemo_silu_f(d0 * w01.x + d1 * w01.y + d2 * w23.x + d3 * w23.y));
            d0 = d1; d1 = d2; d2 = d3;
        }
        __syncthreads();
    }
    for (int i = wid; i < 48; i += 4) {
        uint2 kv = reinterpret_cast<const uint2*>(&s_K_bf16[i][0])[lane];
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float2 f0 = __bfloat1622float2(kb[0]), f1 = __bfloat1622float2(kb[1]);
        float sq = warp_reduce_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        float inv_k = rsqrtf(sq + 1e-6f);
        uint2 kn_v; __nv_bfloat162* knb = reinterpret_cast<__nv_bfloat162*>(&kn_v);
        knb[0] = __floats2bfloat162_rn(f0.x * inv_k, f0.y * inv_k);
        knb[1] = __floats2bfloat162_rn(f1.x * inv_k, f1.y * inv_k);
        reinterpret_cast<uint2*>(&s_K_bf16[i][0])[lane] = kn_v;
        reinterpret_cast<uint2*>(K_norm_buf + (ch_idx * 48 + i) * 128)[lane] = kn_v;
    }
    __syncthreads();

    // 4-6. WMMA A, block-recursive 3x(16x16) inversion, W
    {
        constexpr int MT[6] = {0, 1, 1, 2, 2, 2};
        constexpr int NT[6] = {0, 0, 1, 0, 1, 2};
        for (int tile = wid; tile < 6; tile += 4) {
            int mt = MT[tile], nt = NT[tile];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_K_bf16[mt * 16][kt * 16], 128);
                wmma::load_matrix_sync(b_frag, &s_K_bf16[nt * 16][kt * 16], 128);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_T[mt * 16][nt * 16], c_frag, 48, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < 48 * 48; idx += 128) {
            int i = idx / 48, j = idx - i * 48;
            s_T[i][j] = (j < i) ? (s_beta[i] * __expf(s_g[i] - s_g[j]) * s_T[i][j]) : ((i == j) ? 1.0f : 0.0f);
        }
        __syncthreads();
        if (wid < 3) {
            int off = wid * 16;
            for (int i = 1; i < 16; ++i) {
                float val = 0.0f;
                if (lane < i) {
                    float sum = s_T[off + i][off + lane];
                    for (int m = lane + 1; m < i; ++m) sum = fmaf(s_T[off + i][off + m], s_T[off + m][off + lane], sum);
                    val = -sum;
                }
                __syncwarp();
                if (lane < i) s_T[off + i][off + lane] = val;
                __syncwarp();
            }
        }
        __syncthreads();
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float s10 = 0.0f, s21 = 0.0f;
            for (int kk = col; kk < 16; ++kk) { s10 = fmaf(s_T[16+r][kk], s_T[kk][col], s10); s21 = fmaf(s_T[32+r][16+kk], s_T[16+kk][16+col], s21); }
            s_tile[0][r][col] = -s10; s_tile[1][r][col] = -s21;
        }
        __syncthreads();
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float t10 = 0.0f, t21 = 0.0f;
            for (int kk = 0; kk <= r; ++kk) { t10 = fmaf(s_T[16+r][16+kk], s_tile[0][kk][col], t10); t21 = fmaf(s_T[32+r][32+kk], s_tile[1][kk][col], t21); }
            s_T[16+r][col] = t10; s_tile[2][r][col] = t21;
        }
        __syncthreads();
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float s20 = 0.0f;
            for (int kk = col; kk < 16; ++kk) s20 = fmaf(s_T[32+r][kk], s_T[kk][col], s20);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) s20 = fmaf(s_T[32+r][16+kk], s_T[16+kk][col], s20);
            s_tile[0][r][col] = -s20;
        }
        __syncthreads();
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float t20 = 0.0f;
            for (int kk = 0; kk <= r; ++kk) t20 = fmaf(s_T[32+r][32+kk], s_tile[0][kk][col], t20);
            s_T[32+r][col] = t20; s_T[32+r][16+col] = s_tile[2][r][col];
        }
        __syncthreads();
        for (int idx = tid; idx < 48 * 48; idx += 128) {
            int r = idx / 48, col = idx - r * 48;
            s_T_bf16[r][col] = __float2bfloat16(s_T[r][col]);
        }
        __shared__ float s_bexp[48];
        if (tid < 48) s_bexp[tid] = s_beta[tid] * __expf(s_g[tid]);
        __syncthreads();
        for (int m = 0; m < 48; ++m) s_K_bf16[m][tid] = __float2bfloat16(__bfloat162float(s_K_bf16[m][tid]) * s_bexp[m]);
        __syncthreads();
        for (int tile = wid; tile < 24; tile += 4) {
            int mt = tile >> 3, nt = tile & 7;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int kt = 0; kt <= mt; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_T_bf16[mt * 16][kt * 16], 48);
                wmma::load_matrix_sync(b_frag, &s_K_bf16[kt * 16][nt * 16], 128);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_tile[wid][0][0], c_frag, 16, wmma::mem_row_major);
            __syncwarp();
            int r = lane >> 1, c8 = (lane & 1) << 3;
            uint4 ov; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) ob[j] = __floats2bfloat162_rn(s_tile[wid][r][c8 + 2 * j], s_tile[wid][r][c8 + 2 * j + 1]);
            *reinterpret_cast<uint4*>(W_buf + (ch_idx * 48 + mt * 16 + r) * 128 + nt * 16 + c8) = ov;
        }
        __syncthreads();

        // 7. V: load 19x192 via uint4 into s_T (7.1 KiB <= 9 KiB!) -> conv1d+silu+beta -> WMMA U
        __nv_bfloat16 (*s_raw_v)[192] = reinterpret_cast<__nv_bfloat16 (*)[192]>(&s_T[0][0]);
        int v_ch_base = h * 192;
        int v_col_base = Q_DIM + K_DIM + v_ch_base;
        #pragma unroll
        for (int idx = tid; idx < 19 * 24; idx += 128) {
            int row = idx / 24;
            int c8 = (idx % 24) * 8;
            int tt = t0 + row - 3;
            if (tt >= 0) {
                *reinterpret_cast<uint4*>(&s_raw_v[row][c8]) =
                    __ldg(reinterpret_cast<const uint4*>(qkvz + (int64_t)tt * QKVZ_STRIDE + v_col_base + c8));
            } else {
                int slot = 3 + tt;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_raw_v[row][c8 + j] = conv_v_in[(size_t)(v_ch_base + c8 + j) * 3 + slot];
            }
        }
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            int v_local = pass * 128 + tid;
            if (v_local < 192) {
                int hh = v_local >> 6;
                int col = v_local & 63;
                int ch_v = v_ch_base + v_local;
                float cs = (row_scale != nullptr && col_scale != nullptr) ? col_scale[v_col_base + v_local] : 1.0f;
                uint2 wv = *reinterpret_cast<const uint2*>(w_conv_v + (size_t)ch_v * 4);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 w01 = __bfloat1622float2(wb[0]), w23 = __bfloat1622float2(wb[1]);
                auto get_r = [&](int row) -> float {
                    float v = __bfloat162float(s_raw_v[row][v_local]);
                    return (t0 + row - 3 >= 0) ? (v * (s_rs[row] * cs)) : v;
                };
                float d0 = get_r(0), d1 = get_r(1), d2 = get_r(2);
                #pragma unroll
                for (int tau = 0; tau < 16; ++tau) {
                    float d3 = get_r(tau + 3);
                    float y = nemo_silu_f(d0 * w01.x + d1 * w01.y + d2 * w23.x + d3 * w23.y);
                    s_K_bf16[tau * 3 + hh][col] = __float2bfloat16(s_beta[tau * 3 + hh] * y);
                    d0 = d1; d1 = d2; d2 = d3;
                }
            }
        }
        __syncthreads();
        for (int tile = wid; tile < 12; tile += 4) {
            int mt = tile >> 2, nt = tile & 3;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            for (int kt = 0; kt <= mt; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_T_bf16[mt * 16][kt * 16], 48);
                wmma::load_matrix_sync(b_frag, &s_K_bf16[kt * 16][nt * 16], 128);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_tile[wid][0][0], c_frag, 16, wmma::mem_row_major);
            __syncwarp();
            int r = lane >> 1, c8 = (lane & 1) << 3;
            uint4 ov; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) ob[j] = __floats2bfloat162_rn(s_tile[wid][r][c8 + 2 * j], s_tile[wid][r][c8 + 2 * j + 1]);
            *reinterpret_cast<uint4*>(U_buf + (ch_idx * 48 + mt * 16 + r) * 64 + nt * 16 + c8) = ov;
        }
    }
}

} // extern "C" (generic lambdas below)

// Same math as the 32 KiB variant (identical operations in identical order -> bitwise equal), but
// packed into ~16 KiB of shared memory. GB10 SMs only fit ~96 KiB of SMEM, so 32 KiB CTAs ran 3 per
// SM and the (H=24, 12)-CTA grid needed two waves; at 16 KiB all 6 CTAs per SM are resident.
__global__ void __launch_bounds__(128, 6) nemo_gdp_wy_prep_fused_compact_kernel(
    const __nv_bfloat16* __restrict__ qkvz,      // [T, 18432]
    const float* __restrict__ row_scale,         // [T] or [1] or nullptr
    const float* __restrict__ col_scale,         // [18432] or nullptr
    int row_scale_stride,
    const __nv_bfloat16* __restrict__ conv_q_in, // [3072, 3]
    const __nv_bfloat16* __restrict__ conv_k_in, // [9216, 3]
    const __nv_bfloat16* __restrict__ conv_v_in, // [4608, 3]
    const __nv_bfloat16* __restrict__ w_conv_q,  // [3072, 4]
    const __nv_bfloat16* __restrict__ w_conv_k,  // [9216, 4]
    const __nv_bfloat16* __restrict__ w_conv_v,  // [4608, 4]
    const float* __restrict__ g,                 // [T, H]
    const float* __restrict__ beta,              // [T, H, 3]
    __nv_bfloat16* W_buf,                        // [N_CHUNKS, H, 48, 128]
    __nv_bfloat16* K_norm_buf,                   // [N_CHUNKS, H, 48, 128] (written, then read back)
    __nv_bfloat16* U_buf,                        // [N_CHUNKS, H, 48, 64]
    __nv_bfloat16* Q_norm_buf,                   // [N_CHUNKS, H, 16, 128]
    float* G_cum_buf,                            // [N_CHUNKS, H, 48]
    int t_base, int H, int N_CHUNKS
) {
    using namespace nvcuda;
    int h = blockIdx.x;
    int c = blockIdx.y;
    if (h >= H || c >= N_CHUNKS) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t0 = t_base + c * 16;
    int64_t ch_idx = (int64_t)c * H + h;

    constexpr int Q_DIM = 24 * 128;
    constexpr int K_DIM = 24 * 3 * 128;
    constexpr int QKVZ_STRIDE = 18432;

    // Phase layout of the 15 KiB scratch:
    //   conv:   raw[2][19][128] BF16 (9728 B) | conv output [16][128] BF16 (4096 B)
    //   invert: T[48][48] FP32 (9216 B; blocks above the diagonal hold temporaries) | X[48][64] BF16
    //   GEMM:   packed lower blocks of T, 6x[16][16] BF16 (3072 B) | raw V or FP32 tiles | X[48][64]
    __shared__ __align__(16) uint8_t s_buf[15360];
    __shared__ float s_g[48];
    __shared__ float s_beta[48];
    __shared__ float s_bexp[48];
    __shared__ float s_rs[19];

    const bool scaled = (row_scale != nullptr && col_scale != nullptr);
    const __nv_bfloat16* K_c = K_norm_buf + ch_idx * (48 * 128);

    if (tid == 0) {
        float acc = 0.0f;
        for (int tau = 0; tau < 16; ++tau) {
            acc += g[(int64_t)(t0 + tau) * H + h];
            s_g[tau * 3 + 0] = acc; s_g[tau * 3 + 1] = acc; s_g[tau * 3 + 2] = acc;
        }
    }
    if (tid < 48) {
        int tau = tid / 3; int hh = tid - tau * 3;
        s_beta[tid] = beta[((int64_t)(t0 + tau) * H + h) * 3 + hh];
    }
    if (tid < 19) {
        int tt = t0 - 3 + tid;
        s_rs[tid] = (tt >= 0 && scaled) ? ((row_scale_stride != 0) ? row_scale[tt] : row_scale[0]) : 1.0f;
    }

    // Loads `cols` (64 or 128) raw columns x 19 rows (3 history + 16 tokens) with cp.async.
    auto load_raw = [&](__nv_bfloat16* raw, int cols, int col_base, const __nv_bfloat16* conv_in, int ch_base) {
        int vecs = cols >> 3;
        for (int idx = tid; idx < 19 * vecs; idx += 128) {
            int row = idx / vecs;
            int c8 = (idx - row * vecs) << 3;
            int tt = t0 + row - 3;
            if (tt >= 0) {
                nemo_cp_async_cg_16(raw + row * cols + c8, qkvz + (int64_t)tt * QKVZ_STRIDE + col_base + c8, true);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    raw[row * cols + c8 + j] = conv_in[(size_t)(ch_base + c8 + j) * 3 + (3 + tt)];
            }
        }
        nemo_cp_async_commit();
    };
    // 4-tap causal conv + SiLU for one channel; `emit(tau, y)` receives the 16 outputs. The FMA order
    // is spelled out (Q differs from K/V) to match nemo_gdp_wy_prep_fused_vec_kernel bit for bit.
    auto conv_channel = [&](const __nv_bfloat16* raw, int cols, int col, int qkvz_col, const __nv_bfloat16* w4, bool is_q, auto emit) {
        float cs = scaled ? col_scale[qkvz_col] : 1.0f;
        uint2 wv = *reinterpret_cast<const uint2*>(w4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 w01 = __bfloat1622float2(wb[0]), w23 = __bfloat1622float2(wb[1]);
        auto get_r = [&](int row) -> float {
            float v = __bfloat162float(raw[row * cols + col]);
            return (t0 + row - 3 >= 0) ? (v * (s_rs[row] * cs)) : v;
        };
        float d0 = get_r(0), d1 = get_r(1), d2 = get_r(2);
        #pragma unroll
        for (int tau = 0; tau < 16; ++tau) {
            float d3 = get_r(tau + 3);
            float y01 = is_q ? fmaf(d1, w01.y, d0 * w01.x) : fmaf(d0, w01.x, d1 * w01.y);
            float y = fmaf(d3, w23.y, fmaf(d2, w23.x, y01));
            emit(tau, nemo_silu_f(y));
            d0 = d1; d1 = d2; d2 = d3;
        }
    };

    // 1. Q, K0, K1, K2: conv1d + SiLU + L2-norm -> Q_norm_buf / K_norm_buf (next pass loads during this one)
    {
        __nv_bfloat16* raw = reinterpret_cast<__nv_bfloat16*>(s_buf);
        __nv_bfloat16 (*s_o)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_buf + 9728);
        load_raw(raw, 128, h * 128, conv_q_in, h * 128);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            nemo_cp_async_wait<0>();
            __syncthreads();
            if (p == 0 && tid < 48) {
                G_cum_buf[ch_idx * 48 + tid] = s_g[tid];
                s_bexp[tid] = s_beta[tid] * __expf(s_g[tid]);
            }
            if (p < 3) {
                int ch_next = (h * 3 + p) * 128;
                load_raw(raw + ((p + 1) & 1) * (19 * 128), 128, Q_DIM + ch_next, conv_k_in, ch_next);
            }
            int ch_base = (p == 0) ? h * 128 : (h * 3 + p - 1) * 128;
            conv_channel(raw + (p & 1) * (19 * 128), 128, tid, ((p == 0) ? 0 : Q_DIM) + ch_base + tid,
                         ((p == 0) ? w_conv_q : w_conv_k) + (size_t)(ch_base + tid) * 4, p == 0,
                         [&](int tau, float y) { s_o[tau][tid] = __float2bfloat16(y); });
            __syncthreads();
            #pragma unroll
            for (int tau = wid; tau < 16; tau += 4) {
                uint2 xv = reinterpret_cast<const uint2*>(&s_o[tau][0])[lane];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 f0 = __bfloat1622float2(xb[0]), f1 = __bfloat1622float2(xb[1]);
                float sq = warp_reduce_sum(fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.x, f0.x, f0.y * f0.y))));
                float inv = rsqrtf(sq + 1e-6f);
                if (p == 0) inv *= 0.08838834764831845f;
                uint2 ov; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
                ob[0] = __floats2bfloat162_rn(f0.x * inv, f0.y * inv);
                ob[1] = __floats2bfloat162_rn(f1.x * inv, f1.y * inv);
                __nv_bfloat16* dst = (p == 0) ? (Q_norm_buf + (ch_idx * 16 + tau) * 128)
                                              : (K_norm_buf + (ch_idx * 48 + tau * 3 + p - 1) * 128);
                reinterpret_cast<uint2*>(dst)[lane] = ov;
            }
        }
        __syncthreads();
    }

    // 2. A[i][j] = beta_i * exp(G_i - G_j) * (k_i . k_j), then T = (I + A)^{-1} (3x3 blocks of 16x16)
    float (*s_T)[48] = reinterpret_cast<float (*)[48]>(s_buf);
    __nv_bfloat16 (*s_X)[64] = reinterpret_cast<__nv_bfloat16 (*)[64]>(s_buf + 9216);
    {
        constexpr int MT[6] = {0, 1, 1, 2, 2, 2};
        constexpr int NT[6] = {0, 0, 1, 0, 1, 2};
        for (int tile = wid; tile < 6; tile += 4) {
            int mt = MT[tile], nt = NT[tile];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, K_c + (mt * 16) * 128 + kt * 16, 128);
                wmma::load_matrix_sync(b_frag, K_c + (nt * 16) * 128 + kt * 16, 128);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            wmma::store_matrix_sync(&s_T[mt * 16][nt * 16], c_frag, 48, wmma::mem_row_major);
        }
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 48 * 48; idx += 128) {
            int i = idx / 48, j = idx - i * 48;
            s_T[i][j] = (j < i) ? (s_beta[i] * __expf(s_g[i] - s_g[j]) * s_T[i][j]) : ((i == j) ? 1.0f : 0.0f);
        }
        __syncthreads();

        // 2a. Invert the diagonal blocks: each lane owns one column in registers (no intra-warp syncs).
        if (wid < 3 && lane < 16) {
            const int off = wid * 16;
            float x[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = s_T[off + i][off + lane];
            #pragma unroll
            for (int m = 0; m < 15; ++m) {
                // x[m] is final here: 1 on the diagonal, -sum below it, 0 above it.
                float xm = (m > lane) ? -x[m] : 0.0f;
                x[m] = (m > lane) ? xm : x[m];
                #pragma unroll
                for (int i = m + 1; i < 16; ++i) x[i] = fmaf(s_T[off + i][off + m], xm, x[i]);
            }
            if (lane < 15) x[15] = -x[15];
            // Other lanes still read the strict lower part above; publish only after all are done.
            __syncwarp(0x0000ffffu);
            #pragma unroll
            for (int i = 1; i < 16; ++i) if (i > lane) s_T[off + i][off + lane] = x[i];
        }
        __syncthreads();

        // 2b-2e. Off-diagonal blocks; temporaries live in the unused blocks above the diagonal.
        // Diagonal blocks hold explicit zeros above their diagonal, so full 16-term sums are exact.
        #define TMP0(r, cc) s_T[(r)][16 + (cc)]
        #define TMP1(r, cc) s_T[(r)][32 + (cc)]
        #define TMP2(r, cc) s_T[16 + (r)][32 + (cc)]
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float s10 = 0.0f, s21 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                s10 = fmaf(s_T[16 + r][kk], s_T[kk][col], s10);
                s21 = fmaf(s_T[32 + r][16 + kk], s_T[16 + kk][16 + col], s21);
            }
            TMP0(r, col) = -s10; TMP1(r, col) = -s21;
        }
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float t10 = 0.0f, t21 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                t10 = fmaf(s_T[16 + r][16 + kk], TMP0(kk, col), t10);
                t21 = fmaf(s_T[32 + r][32 + kk], TMP1(kk, col), t21);
            }
            s_T[16 + r][col] = t10; TMP2(r, col) = t21;
        }
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float s20 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) s20 = fmaf(s_T[32 + r][kk], s_T[kk][col], s20);
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) s20 = fmaf(s_T[32 + r][16 + kk], s_T[16 + kk][col], s20);
            TMP0(r, col) = -s20;
        }
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 4, col = idx & 15;
            float t20 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) t20 = fmaf(s_T[32 + r][32 + kk], TMP0(kk, col), t20);
            s_T[32 + r][col] = t20; s_T[32 + r][16 + col] = TMP2(r, col);
        }
        __syncthreads();
        #undef TMP0
        #undef TMP1
        #undef TMP2
    }

    // 3. T -> packed BF16 lower blocks, in place (via registers)
    __nv_bfloat16 (*s_Tb)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(s_buf);
    float (*s_tile)[256] = reinterpret_cast<float (*)[256]>(s_buf + 3072);
    {
        constexpr int MT[6] = {0, 1, 1, 2, 2, 2};
        constexpr int NT[6] = {0, 0, 1, 0, 1, 2};
        __nv_bfloat16 tv[12];
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            int idx = tid + (i & 1) * 128, b = i >> 1;
            tv[i] = __float2bfloat16(s_T[MT[b] * 16 + (idx >> 4)][NT[b] * 16 + (idx & 15)]);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 12; ++i) s_Tb[i >> 1][tid + (i & 1) * 128] = tv[i];
    }

    // out[48, 64] = T[48, 48] @ s_X[48, 64]: one 16-column strip per warp, 3 row tiles each.
    auto gemm_T_X = [&](__nv_bfloat16* out, int out_stride) {
        int nt = wid;
        #pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int kt = 0; kt <= mt; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
                wmma::load_matrix_sync(a_frag, &s_Tb[mt * (mt + 1) / 2 + kt][0], 16);
                wmma::load_matrix_sync(b_frag, &s_X[kt * 16][nt * 16], 64);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            __syncwarp();
            wmma::store_matrix_sync(&s_tile[wid][0], c_frag, 16, wmma::mem_row_major);
            __syncwarp();
            int r = lane >> 1, c8 = (lane & 1) << 3;
            const float* f = &s_tile[wid][r * 16 + c8];
            uint4 ov; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) ob[j] = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
            *reinterpret_cast<uint4*>(out + (size_t)(mt * 16 + r) * out_stride + nt * 16 + c8) = ov;
        }
    };

    // 4. W[48, 128] = T @ (beta * exp(G) * K_norm), one 64-column half at a time
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 128;
            int m = idx >> 3, c8 = (idx & 7) << 3;
            uint4 kv = *reinterpret_cast<const uint4*>(K_c + m * 128 + half * 64 + c8);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float be = s_bexp[m];
            uint4 ov; __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(kb[j]);
                ob[j] = __floats2bfloat162_rn(f.x * be, f.y * be);
            }
            *reinterpret_cast<uint4*>(&s_X[m][c8]) = ov;
        }
        __syncthreads();
        gemm_T_X(W_buf + ch_idx * (48 * 128) + half * 64, 128);
        __syncthreads();
    }

    // 5. U[48, 64] = T @ (beta * V): V conv1d + SiLU for hh = {0, 1}, then hh = 2
    {
        __nv_bfloat16* raw = reinterpret_cast<__nv_bfloat16*>(s_buf + 3072);
        int v_ch = h * 192;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int cols = (p == 0) ? 128 : 64;
            int ch_base = v_ch + p * 128;
            load_raw(raw, cols, Q_DIM + K_DIM + ch_base, conv_v_in, ch_base);
            nemo_cp_async_wait<0>();
            __syncthreads();
            if (tid < cols) {
                int hh = p * 2 + (tid >> 6), col = tid & 63;
                conv_channel(raw, cols, tid, Q_DIM + K_DIM + ch_base + tid, w_conv_v + (size_t)(ch_base + tid) * 4, false,
                             [&](int tau, float y) { s_X[tau * 3 + hh][col] = __float2bfloat16(s_beta[tau * 3 + hh] * y); });
            }
            __syncthreads();
        }
        gemm_T_X(U_buf + ch_idx * (48 * 64), 64);
    }
}

extern "C" {

void launch_nemo_gdp_prefill_wy_fused_conv(
    const void* qkvz, const float* row_scale, const float* col_scale, int row_scale_stride,
    void* conv_q, void* conv_k, void* conv_v,
    const void* w_conv_q, const void* w_conv_k, const void* w_conv_v,
    const float* g, const float* beta,
    float* state, void* out, void* scratch_base, float* rs_copy_buf,
    int T, int H
) {
    cudaStream_t st = tortoise_get_stream();
    // Copy row_scale (<= 64 KB) into rs_copy_buf so WY scratch_base reuse never overwrites it!
    const float* rs_safe = row_scale;
    if (row_scale != nullptr && rs_copy_buf != nullptr) {
        size_t rs_bytes = (row_scale_stride != 0) ? ((size_t)T * sizeof(float)) : sizeof(float);
        cudaMemcpyAsync(rs_copy_buf, row_scale, rs_bytes, cudaMemcpyDeviceToDevice, st);
        rs_safe = rs_copy_buf;
    }

    // Two-stream sub-batch pipeline: prep[i+1] runs on the main stream while the latency-bound
    // state scan[i] + intra[i] run on an auxiliary stream. A 2-slot scratch ring keeps the two
    // sub-batches independent, so results are bitwise identical to the serial order.
    // 80 tokens x 2 slots (~11 MiB) also keeps the intermediates L2-resident; 192 spilled to DRAM.
    // NEMO_GDP_PIPE=0 restores the serial 192-token path.
    const char* pipe_env = getenv("NEMO_GDP_PIPE");
    const bool compact = !(pipe_env && pipe_env[0] == '0');
    const int max_sub_t = compact ? 80 : 192;
    const bool pipe = compact && T > max_sub_t && nemo_prefill_pipe_init();
    cudaStream_t st_scan = pipe ? g_pipe_stream : st;
    constexpr size_t SLOT_BYTES = 8u * 1024u * 1024u; // 80 tokens need ~5.5 MiB
    int sub_i = 0;
    for (int t_off = 0; t_off < T; t_off += max_sub_t, ++sub_i) {
        int sub_t = T - t_off;
        if (sub_t > max_sub_t) sub_t = max_sub_t;
        int n_chunks = sub_t / 16;
        size_t nh_c = (size_t)n_chunks * (size_t)H;
        size_t off = 0;
        const int slot = pipe ? (sub_i % PIPE_RING) : 0;
        uint8_t* base = (uint8_t*)scratch_base + (size_t)slot * SLOT_BYTES;
        if (pipe && sub_i >= PIPE_RING) cudaStreamWaitEvent(st, g_pipe_done_evt[slot], 0);
        auto alloc_off = [&](size_t sz) -> uint8_t* {
            uint8_t* p = base + off;
            off += (sz + 255) & ~(size_t)255;
            return p;
        };
        __nv_bfloat16* W_buf      = (__nv_bfloat16*)alloc_off(nh_c * 48 * 128 * 2);
        __nv_bfloat16* K_norm_buf = (__nv_bfloat16*)alloc_off(nh_c * 48 * 128 * 2);
        __nv_bfloat16* U_buf      = (__nv_bfloat16*)alloc_off(nh_c * 48 * 64 * 2);
        __nv_bfloat16* V_hat_buf  = (__nv_bfloat16*)alloc_off(nh_c * 48 * 64 * 2);
        __nv_bfloat16* Q_norm_buf = (__nv_bfloat16*)alloc_off(nh_c * 16 * 128 * 2);
        float* G_cum_buf          = (float*)alloc_off(nh_c * 48 * 4);
        float* O_inter_buf        = (float*)alloc_off(nh_c * 16 * 64 * 4);

        dim3 g_ch(H, n_chunks);
        if (compact) {
            nemo_gdp_wy_prep_fused_compact_kernel<<<g_ch, 128, 0, st>>>(
                (const __nv_bfloat16*)qkvz, rs_safe, col_scale, row_scale_stride,
                (const __nv_bfloat16*)conv_q, (const __nv_bfloat16*)conv_k, (const __nv_bfloat16*)conv_v,
                (const __nv_bfloat16*)w_conv_q, (const __nv_bfloat16*)w_conv_k, (const __nv_bfloat16*)w_conv_v,
                g, beta, W_buf, K_norm_buf, U_buf, Q_norm_buf, G_cum_buf, t_off, H, n_chunks
            );
        } else {
            nemo_gdp_wy_prep_fused_vec_kernel<<<g_ch, 128, 0, st>>>(
                (const __nv_bfloat16*)qkvz, rs_safe, col_scale, row_scale_stride,
                (const __nv_bfloat16*)conv_q, (const __nv_bfloat16*)conv_k, (const __nv_bfloat16*)conv_v,
                (const __nv_bfloat16*)w_conv_q, (const __nv_bfloat16*)w_conv_k, (const __nv_bfloat16*)w_conv_v,
                g, beta, W_buf, K_norm_buf, U_buf, Q_norm_buf, G_cum_buf, t_off, H, n_chunks
            );
        }
        NEMO_DEBUG_CHECK_LAUNCH("nemo_gdp_wy_prep_fused_kernel");

        if (pipe) {
            cudaEventRecord(g_pipe_ready_evt[slot], st);
            cudaStreamWaitEvent(st_scan, g_pipe_ready_evt[slot], 0);
        }

        dim3 g_scan(H, 4);
        nemo_gdp_wy_state_scan_wmma_kernel<<<g_scan, 128, 0, st_scan>>>(
            W_buf, K_norm_buf, U_buf, Q_norm_buf, G_cum_buf,
            state, V_hat_buf, O_inter_buf, H, n_chunks
        );
        NEMO_DEBUG_CHECK_LAUNCH("nemo_gdp_wy_state_scan_wmma_kernel");

        nemo_gdp_wy_intra_out_kernel<<<g_ch, 128, 0, st_scan>>>(
            Q_norm_buf, K_norm_buf, V_hat_buf, O_inter_buf, G_cum_buf,
            (__nv_bfloat16*)out + (int64_t)t_off * H * 64, H, n_chunks
        );
        NEMO_DEBUG_CHECK_LAUNCH("nemo_gdp_wy_intra_out_kernel");
        if (pipe) cudaEventRecord(g_pipe_done_evt[slot], st_scan);
    }
    // Join: everything after this on the main stream sees the final state and all outputs.
    if (pipe) cudaStreamWaitEvent(st, g_pipe_done_evt[(sub_i - 1) % PIPE_RING], 0);

    // Update conv_q, conv_k, conv_v states with the last 3 tokens of qkvz (scaled)
    constexpr int Q_DIM = 24 * 128;
    constexpr int K_DIM = 24 * 3 * 128;
    constexpr int V_DIM = 24 * 3 * 64;
    constexpr int Z_DIM = 24 * 64;
    int qkv = Q_DIM + K_DIM + V_DIM;
    nemo_update_conv_states_from_qkvz_kernel<<<(qkv + 255) / 256, 256, 0, st>>>(
        (const __nv_bfloat16*)qkvz, rs_safe, col_scale, row_scale_stride,
        (__nv_bfloat16*)conv_q, (__nv_bfloat16*)conv_k, (__nv_bfloat16*)conv_v,
        T, Q_DIM, K_DIM, V_DIM, Z_DIM
    );
    NEMO_DEBUG_CHECK_LAUNCH("nemo_update_conv_states_from_qkvz_kernel");
}

// ============================================================================
// Pixtral Vision Encoder Kernels for NemoChonk (2D RoPE, Bidirectional MHA,
// SwiGLU, nn.Unfold 2x2 Patch Merger, GELU-tanh, Embedding Scatter)
// ============================================================================

__global__ void nemo_vision_rope2d_bf16_kernel(
    __nv_bfloat16* __restrict__ q, // [N, H, D]
    __nv_bfloat16* __restrict__ k, // [N, H, D]
    int N, int H, int D, int w_p, float theta
) {
    int n = blockIdx.x;
    int h = blockIdx.y;
    int pair = threadIdx.x; // 0 .. D/2 - 1 (64)
    if (n >= N || h >= H || pair >= (D >> 1)) return;

    int hp = n / w_p;
    int wp = n - hp * w_p;
    int quarter = D >> 2; // 32
    int freq_idx = (pair < quarter) ? (2 * pair) : (2 * (pair - quarter) + 1);
    float pos = (pair < quarter) ? (float)hp : (float)wp;
    float inv_freq = powf(theta, -2.0f * (float)freq_idx / (float)D);
    float angle = pos * inv_freq;
    float cs = cosf(angle);
    float sn = sinf(angle);

    int64_t off = ((int64_t)n * H + h) * D + 2 * pair;
    float q0 = __bfloat162float(q[off]);
    float q1 = __bfloat162float(q[off + 1]);
    q[off]     = __float2bfloat16(q0 * cs - q1 * sn);
    q[off + 1] = __float2bfloat16(q0 * sn + q1 * cs);

    float k0 = __bfloat162float(k[off]);
    float k1 = __bfloat162float(k[off + 1]);
    k[off]     = __float2bfloat16(k0 * cs - k1 * sn);
    k[off + 1] = __float2bfloat16(k0 * sn + k1 * cs);
}

// Bidirectional Vision MHA: Grid = (N, H), Block = 32 (1 warp per (q_tok, head), D = 128 -> 4 elems/lane!)
__global__ void nemo_vision_mha_bf16_kernel(
    const __nv_bfloat16* __restrict__ q, // [N, H, 128]
    const __nv_bfloat16* __restrict__ k, // [N, H, 128]
    const __nv_bfloat16* __restrict__ v, // [N, H, 128]
    __nv_bfloat16* __restrict__ out,     // [N, H, 128]
    int N, int H, float scale
) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    if (qi >= N || h >= H) return;

    int64_t stride = (int64_t)H * 128;
    const __nv_bfloat16* q_row = q + (int64_t)qi * stride + (int64_t)h * 128;
    uint2 qv = __ldg(&reinterpret_cast<const uint2*>(q_row)[lane]);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float2 q01 = __bfloat1622float2(qb[0]);
    float2 q23 = __bfloat1622float2(qb[1]);
    q01.x *= scale; q01.y *= scale; q23.x *= scale; q23.y *= scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __nv_bfloat16* k_h = k + (int64_t)h * 128;
    const __nv_bfloat16* v_h = v + (int64_t)h * 128;
    for (int j = 0; j < N; ++j) {
        uint2 kv = __ldg(&reinterpret_cast<const uint2*>(k_h + (int64_t)j * stride)[lane]);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float2 k01 = __bfloat1622float2(kb[0]);
        float2 k23 = __bfloat1622float2(kb[1]);
        float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y;
        dot = warp_reduce_sum(dot);

        float m_new = fmaxf(m_max, dot);
        float alpha = (m_max > -1e30f) ? __expf(m_max - m_new) : 0.0f;
        float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        uint2 vv = __ldg(&reinterpret_cast<const uint2*>(v_h + (int64_t)j * stride)[lane]);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float2 v01 = __bfloat1622float2(vb[0]);
        float2 v23 = __bfloat1622float2(vb[1]);
        o0 = fmaf(p, v01.x, o0 * alpha);
        o1 = fmaf(p, v01.y, o1 * alpha);
        o2 = fmaf(p, v23.x, o2 * alpha);
        o3 = fmaf(p, v23.y, o3 * alpha);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob[0] = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    ob[1] = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    reinterpret_cast<uint2*>(out + (int64_t)qi * stride + (int64_t)h * 128)[lane] = ov;
}

__global__ void nemo_vision_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

// Exact PyTorch nn.Unfold(kernel_size=2, stride=2) on [H_p, W_p, C] -> [H_p/2 * W_p/2, C * 4]
// where dst[mh * merged_w + mw, c * 4 + dy * 2 + dx] = src[(2*mh + dy) * W_p + (2*mw + dx), c]
__global__ void nemo_vision_patch_merge_unfold_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, // [H_p * W_p, C]
    __nv_bfloat16* __restrict__ dst,       // [(H_p/2)*(W_p/2), C * 4]
    int h_p, int w_p, int C
) {
    int merged_h = h_p >> 1;
    int merged_w = w_p >> 1;
    int m_idx = blockIdx.x;
    if (m_idx >= merged_h * merged_w) return;
    int mh = m_idx / merged_w;
    int mw = m_idx - mh * merged_w;
    int r00 = (2 * mh + 0) * w_p + (2 * mw + 0);
    int r01 = (2 * mh + 0) * w_p + (2 * mw + 1);
    int r10 = (2 * mh + 1) * w_p + (2 * mw + 0);
    int r11 = (2 * mh + 1) * w_p + (2 * mw + 1);
    __nv_bfloat16* dst_row = dst + (int64_t)m_idx * (C * 4);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        dst_row[c * 4 + 0] = src[(int64_t)r00 * C + c];
        dst_row[c * 4 + 1] = src[(int64_t)r01 * C + c];
        dst_row[c * 4 + 2] = src[(int64_t)r10 * C + c];
        dst_row[c * 4 + 3] = src[(int64_t)r11 * C + c];
    }
}

__global__ void nemo_vision_gelu_tanh_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[idx] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void nemo_vision_scatter_emb_bf16_kernel(
    __nv_bfloat16* __restrict__ emb,           // [T, D]
    const __nv_bfloat16* __restrict__ img_emb, // [n_total_img, D]
    const int32_t* __restrict__ positions,     // [n_img] token positions in chunk
    int img_offset, int n_img, int D
) {
    int k = blockIdx.x;
    if (k >= n_img) return;
    int pos = positions[k];
    const __nv_bfloat16* src = img_emb + (int64_t)(img_offset + k) * D;
    __nv_bfloat16* dst = emb + (int64_t)pos * D;
    int nvec = D >> 3;
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
}

void launch_nemo_vision_rope2d_bf16(void* q, void* k, int N, int H, int D, int w_p, float theta) {
    dim3 grid(N, H);
    nemo_vision_rope2d_bf16_kernel<<<grid, D >> 1, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)q, (__nv_bfloat16*)k, N, H, D, w_p, theta);
}

void launch_nemo_vision_mha_bf16(const void* q, const void* k, const void* v, void* out, int N, int H, float scale) {
    dim3 grid(N, H);
    nemo_vision_mha_bf16_kernel<<<grid, 32, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, (__nv_bfloat16*)out, N, H, scale);
}

void launch_nemo_vision_swiglu_bf16(const void* gate, const void* up, void* out, int64_t n) {
    int blocks = (int)((n + 255) / 256);
    nemo_vision_swiglu_bf16_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out, n);
}

void launch_nemo_vision_patch_merge_unfold_bf16(const void* src, void* dst, int h_p, int w_p, int C) {
    int n_merged = (h_p >> 1) * (w_p >> 1);
    nemo_vision_patch_merge_unfold_bf16_kernel<<<n_merged, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)src, (__nv_bfloat16*)dst, h_p, w_p, C);
}

void launch_nemo_vision_gelu_tanh_bf16(void* x, int64_t n) {
    int blocks = (int)((n + 255) / 256);
    nemo_vision_gelu_tanh_bf16_kernel<<<blocks, 256, 0, tortoise_get_stream()>>>((__nv_bfloat16*)x, n);
}

// ============================================================================
// 11. Original 1-bit Sign __popc() W1 Zero-Neuron Screener + Sparse Exact W1
// ============================================================================
// Builds compact 1-bit sign plane [E, N=4096, 24] uint32 (96 B/row = 23.5% of W1)
// directly from MXFP4 W1 [E, N=4096, 384] U8 on GPU at load time (~0.11s for 29 layers).
__global__ void nemo_build_w1_sign1b_kernel(
    const uint8_t* __restrict__ w1_fp4,
    uint32_t* __restrict__ w1_sign1b,
    int E, int N
) {
    int e = blockIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E || n >= N) return;
    const uint8_t* srow = w1_fp4 + ((size_t)e * N + n) * 384;
    uint32_t* drow = w1_sign1b + ((size_t)e * N + n) * 24;
    for (int b = 0; b < 24; ++b) {
        uint32_t m = 0;
        const uint8_t* pb = srow + b * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = pb[i];
            m |= ((uint32_t)((byte >> 3) & 1u)) << (i * 2);
            m |= ((uint32_t)((byte >> 7) & 1u)) << (i * 2 + 1);
        }
        drow[b] = m;
    }
}

// Phase 1: Grouped 1-bit __popc() screener (reads 96 B/row ONCE per active expert group!)
// Outputs active_entries[slot_id, 0..active_counts[slot_id]) where entry = (tok_mask << 16) | n.
__global__ void __launch_bounds__(256, 4) nemo_mxfp4_moe_w1_screen_1bit_grouped_k768_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_ts,
    const uint32_t* __restrict__ w1_sign1b,
    uint32_t* __restrict__ active_entries, // [T*TOPK, N]
    int32_t* __restrict__ active_counts,   // [T*TOPK]
    int T, int TOPK, int N, float thr_mult
) {
    int sort_idx = blockIdx.y;
    int total_slots = T * TOPK;
    if (sort_idx >= total_slots) return;
    int ts0 = sorted_ts[sort_idx];
    int e = topk_ids[ts0];
    if (e < 0) return;
    int start = expert_offsets[e];
    if (sort_idx != start) return;
    int cnt = expert_counts[e];
    if (cnt <= 0) return;

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int sub_id = tid >> 3, slane = tid & 7;
    int b0 = slane, b1 = slane + 8, b2 = slane + 16;

    const uint32_t* w3_e = w1_sign1b + (size_t)e * N * 24;
    int rows_per_blk = N / gridDim.x;
    int r_start = blockIdx.x * rows_per_blk;
    int r_end = r_start + rows_per_blk;

    if (cnt == 1) {
        __shared__ uint32_t s_xs[24], s_m0[24], s_m1[24], s_m2[24];
        __shared__ float s_step[24], s_blk_base[24], s_xnorm;
        const __nv_bfloat16* x_row = x_latent + (int64_t)(ts0 / TOPK) * 768;
        float w_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int b = wid * 3 + i;
            float v = __bfloat162float(__ldg(&x_row[b * 32 + lane]));
            float av = fabsf(v);
            float bmax = av, bsq = v * v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, off));
                bsq += __shfl_xor_sync(0xffffffffu, bsq, off);
            }
            float step = fmaxf(bmax / 7.0f, 1e-12f);
            int q = min(7, (int)rintf(av / step));
            uint32_t ms = __ballot_sync(0xffffffffu, v < 0.0f);
            uint32_t m0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
            uint32_t m1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
            uint32_t m2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
            if (lane == 0) {
                s_xs[b] = ms; s_m0[b] = m0; s_m1[b] = m1; s_m2[b] = m2;
                s_step[b] = step;
                s_blk_base[b] = (float)(__popc(m0) + 2 * __popc(m1) + 4 * __popc(m2));
                w_sq += bsq;
            }
        }
        __shared__ float s_wsq[8];
        if (lane == 0) s_wsq[wid] = w_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_wsq[w];
            s_xnorm = sqrtf(tot);
        }
        __syncthreads();

        float thr = thr_mult * s_xnorm;
        uint32_t xs0 = s_xs[b0], xs1 = s_xs[b1], xs2 = s_xs[b2];
        uint32_t a0_0 = s_m0[b0], a0_1 = s_m0[b1], a0_2 = s_m0[b2];
        uint32_t a1_0 = s_m1[b0], a1_1 = s_m1[b1], a1_2 = s_m1[b2];
        uint32_t a2_0 = s_m2[b0], a2_1 = s_m2[b1], a2_2 = s_m2[b2];
        float st0 = s_step[b0], st1 = s_step[b1], st2 = s_step[b2];
        float bs0 = s_blk_base[b0], bs1 = s_blk_base[b1], bs2 = s_blk_base[b2];

        __shared__ uint32_t s_ent[512];
        __shared__ int32_t s_cnt;
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int rbase = r_start; rbase < r_end; rbase += 32) {
            int n = rbase + sub_id;
            const uint32_t* wr3 = w3_e + (size_t)n * 24;
            uint32_t d0 = __ldg(&wr3[b0]) ^ xs0;
            uint32_t d1 = __ldg(&wr3[b1]) ^ xs1;
            uint32_t d2 = __ldg(&wr3[b2]) ^ xs2;
            int n0 = __popc(a0_0 & d0) + 2 * __popc(a1_0 & d0) + 4 * __popc(a2_0 & d0);
            int n1 = __popc(a0_1 & d1) + 2 * __popc(a1_1 & d1) + 4 * __popc(a2_1 & d1);
            int n2 = __popc(a0_2 & d2) + 2 * __popc(a1_2 & d2) + 4 * __popc(a2_2 & d2);
            float s1 = (bs0 - 2.0f * n0) * st0 + (bs1 - 2.0f * n1) * st1 + (bs2 - 2.0f * n2) * st2;
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            if (slane == 0 && s1 > thr) {
                int lp = atomicAdd(&s_cnt, 1);
                s_ent[lp] = (1u << 16) | (uint32_t)n;
            }
        }
        __syncthreads();
        int bc = s_cnt;
        if (bc > 0) {
            __shared__ int32_t s_gbase;
            if (tid == 0) s_gbase = atomicAdd(&active_counts[start], bc);
            __syncthreads();
            int gbase = s_gbase;
            for (int i = tid; i < bc; i += 256) {
                active_entries[(size_t)start * N + gbase + i] = s_ent[i];
            }
        }
        return;
    }

    // Grouped cnt > 1: process up to 8 tokens per chunk, streaming w1_sign1b ONCE per chunk!
    __shared__ uint32_t s_xs[8][24], s_m0[8][24], s_m1[8][24], s_m2[8][24];
    __shared__ float s_step[8][24], s_blk_base[8][24], s_thr[8];
    __shared__ float s_wsq[8];

    for (int base = 0; base < cnt; base += 8) {
        int m_cur = cnt - base;
        if (m_cur > 8) m_cur = 8;
        int slot_id = start + (base >> 3);

        for (int m = 0; m < m_cur; ++m) {
            int ts = sorted_ts[start + base + m];
            const __nv_bfloat16* x_row = x_latent + (int64_t)(ts / TOPK) * 768;
            float w_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int b = wid * 3 + i;
                float v = __bfloat162float(__ldg(&x_row[b * 32 + lane]));
                float av = fabsf(v);
                float bmax = av, bsq = v * v;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, off));
                    bsq += __shfl_xor_sync(0xffffffffu, bsq, off);
                }
                float step = fmaxf(bmax / 7.0f, 1e-12f);
                int q = min(7, (int)rintf(av / step));
                uint32_t ms = __ballot_sync(0xffffffffu, v < 0.0f);
                uint32_t m0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
                uint32_t m1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
                uint32_t m2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
                if (lane == 0) {
                    s_xs[m][b] = ms; s_m0[m][b] = m0; s_m1[m][b] = m1; s_m2[m][b] = m2;
                    s_step[m][b] = step;
                    s_blk_base[m][b] = (float)(__popc(m0) + 2 * __popc(m1) + 4 * __popc(m2));
                    w_sq += bsq;
                }
            }
            if (lane == 0) s_wsq[wid] = w_sq;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += s_wsq[w];
                s_thr[m] = thr_mult * sqrtf(tot);
            }
            __syncthreads();
        }

        for (int rbase = r_start; rbase < r_end; rbase += 32) {
            int n = rbase + sub_id;
            const uint32_t* wr3 = w3_e + (size_t)n * 24;
            uint32_t w0 = __ldg(&wr3[b0]);
            uint32_t w1 = __ldg(&wr3[b1]);
            uint32_t w2 = __ldg(&wr3[b2]);
            uint32_t tok_mask = 0u;
            for (int m = 0; m < m_cur; ++m) {
                uint32_t d0 = w0 ^ s_xs[m][b0];
                uint32_t d1 = w1 ^ s_xs[m][b1];
                uint32_t d2 = w2 ^ s_xs[m][b2];
                int n0 = __popc(s_m0[m][b0] & d0) + 2 * __popc(s_m1[m][b0] & d0) + 4 * __popc(s_m2[m][b0] & d0);
                int n1 = __popc(s_m0[m][b1] & d1) + 2 * __popc(s_m1[m][b1] & d1) + 4 * __popc(s_m2[m][b1] & d1);
                int n2 = __popc(s_m0[m][b2] & d2) + 2 * __popc(s_m1[m][b2] & d2) + 4 * __popc(s_m2[m][b2] & d2);
                float s1 = (s_blk_base[m][b0] - 2.0f * n0) * s_step[m][b0]
                         + (s_blk_base[m][b1] - 2.0f * n1) * s_step[m][b1]
                         + (s_blk_base[m][b2] - 2.0f * n2) * s_step[m][b2];
                s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                if (s1 > s_thr[m]) tok_mask |= (1u << m);
            }
            if (slane == 0 && tok_mask != 0u) {
                int pos = atomicAdd(&active_counts[slot_id], 1);
                active_entries[(size_t)slot_id * N + pos] = (tok_mask << 16) | (uint32_t)n;
            }
        }
        if (base + 8 < cnt) __syncthreads();
    }
}

// Phase 2: Exact sparse grouped W1 ONLY on surviving neurons (zero warp divergence!)
__global__ void __launch_bounds__(128, 7) nemo_mxfp4_moe_w1_exact_sparse_grouped_k768_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_ts,
    const uint32_t* __restrict__ active_entries,
    const int32_t* __restrict__ active_counts,
    const uint8_t* __restrict__ w1_fp4,
    const uint8_t* __restrict__ w1_scale,
    __nv_bfloat16* __restrict__ h_mid,
    int T, int TOPK, int N, float clamp_scale, float inv_clamp_scale
) {
    int sort_idx = blockIdx.y;
    int total_slots = T * TOPK;
    if (sort_idx >= total_slots) return;
    int ts0 = sorted_ts[sort_idx];
    int e = topk_ids[ts0];
    if (e < 0) return;
    int start = expert_offsets[e];
    if (sort_idx != start) return;
    int cnt = expert_counts[e];
    if (cnt <= 0) return;

    int tid = threadIdx.x;
    int sub_id = tid >> 3, slane = tid & 7;
    int stride_rows = gridDim.x * 16;

    if (cnt == 1) {
        int n_act = active_counts[start];
        int tok = ts0 / TOPK;
        const __nv_bfloat16* x_row = x_latent + (int64_t)tok * 768;
        const uint32_t* entries = active_entries + (size_t)start * N;
        for (int idx = blockIdx.x * 16 + sub_id; idx < n_act; idx += stride_rows) {
            int n = (int)(entries[idx] & 0xFFFFu);
            const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384);
            const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * 24;
            float a0 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int b = slane + i * 8;
                uint4 w = __ldg(&w_row4[b]);
                uint8_t sc = __ldg(&s_row[b]);
                a0 += nemo_dot_mxfp4_block32(w, x_row + (b << 5), sc);
            }
            a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
            a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
            a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
            if (slane == 0 && a0 > 0.0f) {
                h_mid[(int64_t)ts0 * N + n] = __float2bfloat16(nemo_clamped_relu2(a0, clamp_scale, inv_clamp_scale));
            }
        }
        return;
    }

    __shared__ int32_t s_ts[8];
    __shared__ int64_t s_xoff[8];
    for (int base = 0; base < cnt; base += 8) {
        int m_cur = cnt - base;
        if (m_cur > 8) m_cur = 8;
        int slot_id = start + (base >> 3);
        int n_act = active_counts[slot_id];
        if (n_act <= 0) continue;
        if (tid < m_cur) {
            int ts = sorted_ts[start + base + tid];
            s_ts[tid] = ts;
            s_xoff[tid] = (int64_t)(ts / TOPK) * 768;
        }
        __syncthreads();
        const uint32_t* entries = active_entries + (size_t)slot_id * N;
        for (int idx = blockIdx.x * 16 + sub_id; idx < n_act; idx += stride_rows) {
            uint32_t ent = entries[idx];
            int n = (int)(ent & 0xFFFFu);
            uint32_t tok_mask = ent >> 16;
            const uint4* w_row4 = reinterpret_cast<const uint4*>(w1_fp4 + ((int64_t)e * N + n) * 384);
            const uint8_t* s_row = w1_scale + ((int64_t)e * N + n) * 24;
            float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int b = slane + i * 8;
                int off = b << 5;
                uint4 w16 = __ldg(&w_row4[b]);
                float sc = decode_ue8m0(__ldg(&s_row[b]));
                if (sc == 0.0f) continue;
                const uint32_t wwords[4] = { w16.x, w16.y, w16.z, w16.w };
                float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t ww = wwords[g];
                    float2 wf0 = nemo_fp4x2_to_float2((uint8_t)(ww));
                    float2 wf1 = nemo_fp4x2_to_float2((uint8_t)(ww >> 8));
                    float2 wf2 = nemo_fp4x2_to_float2((uint8_t)(ww >> 16));
                    float2 wf3 = nemo_fp4x2_to_float2((uint8_t)(ww >> 24));
                    uint32_t tm = tok_mask;
                    while (tm) {
                        int m = __ffs(tm) - 1;
                        tm &= (tm - 1u);
                        uint4 xv = __ldg(&reinterpret_cast<const uint4*>(x_latent + s_xoff[m] + off)[g]);
                        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        float2 xf0 = __bfloat1622float2(xb[0]);
                        float2 xf1 = __bfloat1622float2(xb[1]);
                        float2 xf2 = __bfloat1622float2(xb[2]);
                        float2 xf3 = __bfloat1622float2(xb[3]);
                        s[m] = fmaf(xf0.x, wf0.x, s[m]); s[m] = fmaf(xf0.y, wf0.y, s[m]);
                        s[m] = fmaf(xf1.x, wf1.x, s[m]); s[m] = fmaf(xf1.y, wf1.y, s[m]);
                        s[m] = fmaf(xf2.x, wf2.x, s[m]); s[m] = fmaf(xf2.y, wf2.y, s[m]);
                        s[m] = fmaf(xf3.x, wf3.x, s[m]); s[m] = fmaf(xf3.y, wf3.y, s[m]);
                    }
                }
                uint32_t tm = tok_mask;
                while (tm) {
                    int m = __ffs(tm) - 1;
                    tm &= (tm - 1u);
                    a[m] = fmaf(s[m], sc, a[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < m_cur) {
                    a[m] += __shfl_xor_sync(0xffffffffu, a[m], 4);
                    a[m] += __shfl_xor_sync(0xffffffffu, a[m], 2);
                    a[m] += __shfl_xor_sync(0xffffffffu, a[m], 1);
                    if (slane == 0 && ((tok_mask >> m) & 1u) && a[m] > 0.0f) {
                        h_mid[(int64_t)s_ts[m] * N + n] = __float2bfloat16(nemo_clamped_relu2(a[m], clamp_scale, inv_clamp_scale));
                    }
                }
            }
        }
        if (base + 8 < cnt) __syncthreads();
    }
}

void launch_nemo_build_w1_sign1b(const uint8_t* w1_fp4, uint8_t* w1_sign1b, int E, int N) {
    dim3 grid((N + 255) / 256, E);
    nemo_build_w1_sign1b_kernel<<<grid, 256, 0, tortoise_get_stream()>>>(
        w1_fp4, reinterpret_cast<uint32_t*>(w1_sign1b), E, N);
}

void launch_nemo_mxfp4_moe_w1_relu2_sparse_grouped_k768(
    const void* x_latent, const int32_t* topk_ids,
    const int32_t* expert_counts, const int32_t* expert_offsets, const int32_t* sorted_ts,
    const uint8_t* w1_sign1b, const uint8_t* w1_fp4, const uint8_t* w1_scale,
    void* h_mid, void* scratch_base,
    int T, int TOPK, int N, float clamp_scale, float thr_mult
) {
    cudaStream_t st = tortoise_get_stream();
    int total_slots = T * TOPK;
    int32_t* active_counts = reinterpret_cast<int32_t*>(scratch_base);
    size_t cnt_bytes = ((size_t)total_slots * sizeof(int32_t) + 255) & ~255ULL;
    uint32_t* active_entries = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(scratch_base) + cnt_bytes);
    cudaMemsetAsync(active_counts, 0, (size_t)total_slots * sizeof(int32_t), st);
    cudaMemsetAsync(h_mid, 0, (size_t)total_slots * N * sizeof(__nv_bfloat16), st);
    dim3 g_scr(8, total_slots);
    nemo_mxfp4_moe_w1_screen_1bit_grouped_k768_kernel<<<g_scr, 256, 0, st>>>(
        (const __nv_bfloat16*)x_latent, topk_ids, expert_counts, expert_offsets, sorted_ts,
        reinterpret_cast<const uint32_t*>(w1_sign1b), active_entries, active_counts,
        T, TOPK, N, thr_mult
    );
    dim3 g_ex(64, total_slots);
    nemo_mxfp4_moe_w1_exact_sparse_grouped_k768_kernel<<<g_ex, 128, 0, st>>>(
        (const __nv_bfloat16*)x_latent, topk_ids, expert_counts, expert_offsets, sorted_ts,
        active_entries, active_counts, w1_fp4, w1_scale, (__nv_bfloat16*)h_mid,
        T, TOPK, N, clamp_scale, 1.0f / clamp_scale
    );
}

// Compact unnormed wide_read -> DFlash2 tap slot [T, num_taps, D] BF16
__global__ void nemo_wide_read_tap_bf16_kernel(
    const __nv_bfloat16* __restrict__ streams,    // [T, S, D]
    const __nv_bfloat16* __restrict__ read_logit, // [S]
    __nv_bfloat16* __restrict__ dst_taps,         // [T, num_taps, D]
    int T, int S, int D, int tap_idx, int num_taps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_r[8];
    if (threadIdx.x < S) {
        if (read_logit == nullptr) {
            s_r[threadIdx.x] = 1.0f / (float)S;
        } else if ((uintptr_t)read_logit == 1u) {
            s_r[threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
        } else {
            s_r[threadIdx.x] = nemo_sigmoidf(__bfloat162float(read_logit[threadIdx.x]));
        }
    }
    __syncthreads();
    const __nv_bfloat16* row_s = streams + (int64_t)t * S * D;
    __nv_bfloat16* dst = dst_taps + ((int64_t)t * num_taps + tap_idx) * D;
    int nvec = D >> 3;
    for (int c = threadIdx.x; c < nvec; c += blockDim.x) {
        float m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < S) {
                uint4 v = __ldg(&reinterpret_cast<const uint4*>(row_s + (int64_t)s * D)[c]);
                const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
                float r = s_r[s];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b[j]);
                    m[j * 2 + 0] = fmaf(r, f.x, m[j * 2 + 0]);
                    m[j * 2 + 1] = fmaf(r, f.y, m[j * 2 + 1]);
                }
            }
        }
        uint4 mv;
        __nv_bfloat162* mb = reinterpret_cast<__nv_bfloat162*>(&mv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) mb[j] = __floats2bfloat162_rn(m[j * 2 + 0], m[j * 2 + 1]);
        reinterpret_cast<uint4*>(dst)[c] = mv;
    }
}

void launch_nemo_wide_read_tap_bf16(
    const void* streams, const void* read_logit, void* dst_taps,
    int T, int S, int D, int tap_idx, int num_taps
) {
    if (T <= 0) return;
    nemo_wide_read_tap_bf16_kernel<<<T, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)streams, (const __nv_bfloat16*)read_logit,
        (__nv_bfloat16*)dst_taps, T, S, D, tap_idx, num_taps);
}

// ============================================================================
// Exact-Zero ReLU^2 Activation-Sparse Column-Major NVFP4 W2 (100% Lossless!)
// Quantizes BF16 [N, K] -> column-major [K, N] NVFP4 (group-16 FP8 E4M3 + F32 per-k scale).
// During decode (T <= 4), skips all exact-zero ReLU^2 neurons (~85-90% zeros) with zero approximation!
// ============================================================================
__global__ void __launch_bounds__(256, 2) nemo_quantize_bf16_col_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ w_bf16, // [N, K] row-major
    uint8_t* __restrict__ w_col,              // [K, N/2] E2M1 packed along N
    uint8_t* __restrict__ s_col,              // [K, N/16] FP8 E4M3 group scales along N
    float* __restrict__ k_scale,              // [K] F32 per-column global scale
    int N, int K
) {
    int k = blockIdx.x;
    if (k >= K) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;

    // Pass 1: column max abs across N
    float cmax = 0.0f;
    for (int n = tid; n < N; n += 256) {
        cmax = fmaxf(cmax, fabsf(__bfloat162float(w_bf16[(size_t)n * K + k])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) cmax = fmaxf(cmax, __shfl_xor_sync(0xffffffffu, cmax, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[wid] = cmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) s_wmax[0] = fmaxf(m / (6.0f * 448.0f), 1e-12f);
    }
    __syncthreads();
    float ksc = s_wmax[0];
    float inv_ksc = 1.0f / ksc;
    if (tid == 0) k_scale[k] = ksc;

    // Pass 2: 16 threads per group of 16 along N (16 groups per iteration across 256 threads)
    int num_groups = N >> 4;
    int grp_in_cta = tid >> 4; // 0..15
    int l = tid & 15;          // 0..15
    uint8_t* w_dst = w_col + (size_t)k * (N >> 1);
    uint8_t* s_dst = s_col + (size_t)k * num_groups;

    for (int g = grp_in_cta; g < num_groups; g += 16) {
        float v = __bfloat162float(w_bf16[(size_t)(g * 16 + l) * K + k]) * inv_ksc;
        float gmax = fabsf(v);
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
        __nv_fp8_e4m3 gsc_fp8(fmaxf(gmax / 6.0f, 1e-12f));
        float gsc = (float)gsc_fp8;
        float qv = (gsc > 0.0f) ? (v / gsc) : 0.0f;
        float qv_odd = __shfl_xor_sync(0xffffffffu, qv, 1);
        if ((l & 1) == 0) {
            uint8_t packed = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(qv, qv_odd), __NV_E2M1, cudaRoundNearest);
            w_dst[(size_t)g * 8 + (l >> 1)] = packed;
        }
        if (l == 0) {
            s_dst[g] = gsc_fp8.__x;
        }
    }
}

} // extern "C"

template <int T_VAL>
__global__ void __launch_bounds__(256, 2) nemo_nvfp4_col_sparse_w2_kernel(
    const __nv_bfloat16* __restrict__ h_mid, // [T_VAL, K] ReLU^2 activations (~85-90% exact zeros!)
    const uint8_t* __restrict__ w_col,       // [K, N/2]
    const uint8_t* __restrict__ s_col,       // [K, N/16]
    const float* __restrict__ k_scale,       // [K]
    __nv_bfloat16* __restrict__ out,         // [T_VAL, N]
    int N, int K
) {
    int n0 = blockIdx.x * 64; // 48 CTAs for N=3072 -> 100% of GB10's 48 SMs!
    if (n0 >= N) return;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7
    int lane = tid & 31;   // 0..31 -> 2 output channels (2*lane, 2*lane+1) = 64 outputs/CTA = 32 B coalesced!

    float acc0[T_VAL];
    float acc1[T_VAL];
    #pragma unroll
    for (int t = 0; t < T_VAL; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const size_t w_stride = (size_t)(N >> 1);
    const size_t s_stride = (size_t)(N >> 4);
    const size_t w_col_off = (size_t)(n0 >> 1) + lane;
    const size_t s_col_off = (size_t)(n0 >> 4) + (lane >> 3);

    for (int k_base = 0; k_base < K; k_base += 256) {
        int k = k_base + wid * 32 + lane;
        float hv[T_VAL];
        bool active = false;
        if (k < K) {
            #pragma unroll
            for (int t = 0; t < T_VAL; ++t) {
                float v = __bfloat162float(__ldg(&h_mid[(size_t)t * K + k]));
                hv[t] = v;
                if (v != 0.0f) active = true;
            }
        } else {
            #pragma unroll
            for (int t = 0; t < T_VAL; ++t) hv[t] = 0.0f;
        }
        uint32_t mask = __ballot_sync(0xffffffffu, active);
        while (mask) {
            int bit = __ffs(mask) - 1;
            mask &= (mask - 1);
            int ka = k_base + wid * 32 + bit;
            float ksc = __ldg(&k_scale[ka]);
            float hk[T_VAL];
            #pragma unroll
            for (int t = 0; t < T_VAL; ++t) {
                hk[t] = __shfl_sync(0xffffffffu, hv[t], bit) * ksc;
            }
            // Streaming 32-byte coalesced sector load across the 32 lanes of the warp!
            uint16_t wb16;
            asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(wb16) : "l"(w_col + (size_t)ka * w_stride + w_col_off));
            uint8_t wb = (uint8_t)wb16;
            __nv_fp8_e4m3 sb_fp8;
            sb_fp8.__x = __ldg(&s_col[(size_t)ka * s_stride + s_col_off]);
            float gsc = (float)sb_fp8;
            float2 wf = nemo_fp4x2_to_float2(wb);
            float w0 = wf.x * gsc;
            float w1 = wf.y * gsc;
            #pragma unroll
            for (int t = 0; t < T_VAL; ++t) {
                acc0[t] = fmaf(hk[t], w0, acc0[t]);
                acc1[t] = fmaf(hk[t], w1, acc1[t]);
            }
        }
    }

    // Reduce 8 warps in SMEM (8 * 64 * 4 = 2 KB per token -> <= 8 KB total!)
    __shared__ float s_red[T_VAL][8][64];
    #pragma unroll
    for (int t = 0; t < T_VAL; ++t) {
        s_red[t][wid][lane * 2 + 0] = acc0[t];
        s_red[t][wid][lane * 2 + 1] = acc1[t];
    }
    __syncthreads();
    if (tid < 64) {
        int col = n0 + tid;
        if (col < N) {
            #pragma unroll
            for (int t = 0; t < T_VAL; ++t) {
                float sum = s_red[t][0][tid] + s_red[t][1][tid] + s_red[t][2][tid] + s_red[t][3][tid]
                          + s_red[t][4][tid] + s_red[t][5][tid] + s_red[t][6][tid] + s_red[t][7][tid];
                out[(size_t)t * N + col] = __float2bfloat16(sum);
            }
        }
    }
}

extern "C" {

void launch_nemo_quantize_bf16_col_nvfp4(
    const void* w_bf16, uint8_t* w_col, uint8_t* s_col, float* k_scale, int N, int K
) {
    nemo_quantize_bf16_col_nvfp4_kernel<<<K, 256, 0, tortoise_get_stream()>>>(
        (const __nv_bfloat16*)w_bf16, w_col, s_col, k_scale, N, K
    );
}

void launch_nemo_nvfp4_col_sparse_w2(
    const void* h_mid, const uint8_t* w_col, const uint8_t* s_col, const float* k_scale,
    void* out, int T, int N, int K
) {
    int blocks = (N + 63) / 64;
    cudaStream_t st = tortoise_get_stream();
    switch (T) {
        case 1: nemo_nvfp4_col_sparse_w2_kernel<1><<<blocks, 256, 0, st>>>((const __nv_bfloat16*)h_mid, w_col, s_col, k_scale, (__nv_bfloat16*)out, N, K); break;
        case 2: nemo_nvfp4_col_sparse_w2_kernel<2><<<blocks, 256, 0, st>>>((const __nv_bfloat16*)h_mid, w_col, s_col, k_scale, (__nv_bfloat16*)out, N, K); break;
        case 3: nemo_nvfp4_col_sparse_w2_kernel<3><<<blocks, 256, 0, st>>>((const __nv_bfloat16*)h_mid, w_col, s_col, k_scale, (__nv_bfloat16*)out, N, K); break;
        case 4: nemo_nvfp4_col_sparse_w2_kernel<4><<<blocks, 256, 0, st>>>((const __nv_bfloat16*)h_mid, w_col, s_col, k_scale, (__nv_bfloat16*)out, N, K); break;
        default: break;
    }
}

void launch_nemo_vision_scatter_emb_bf16(void* emb, const void* img_emb, const int32_t* positions, int img_offset, int n_img, int D) {
    if (n_img <= 0) return;
    nemo_vision_scatter_emb_bf16_kernel<<<n_img, 256, 0, tortoise_get_stream()>>>(
        (__nv_bfloat16*)emb, (const __nv_bfloat16*)img_emb, positions, img_offset, n_img, D);
}

} // extern "C"
