#include "kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <unordered_map>
#include <math.h>
#include <stdio.h>
#include <float.h>

static cudaStream_t g_stream = nullptr;
extern "C" cudaStream_t tortoise_get_stream() { return g_stream; }

__device__ __forceinline__ float2 fp4x2_to_float2(uint8_t packed) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return __half22float2(__half2(h2));
}

// Streaming cache-bypass 128-bit load: prevents streamed weights from evicting KV/activations from 24 MB L2.
__device__ __forceinline__ uint4 ldcs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void stcs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return (float)v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void unpack_bf16_u2(uint2 v, float& f0, float& f1, float& f2, float& f3) {
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    float2 p0 = __bfloat1622float2(b0);
    float2 p1 = __bfloat1622float2(b1);
    f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
}

__device__ __forceinline__ uint2 pack_bf16_u2(float f0, float f1, float f2, float f3) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(f2, f3);
    uint2 u;
    u.x = *reinterpret_cast<const unsigned int*>(&b0);
    u.y = *reinterpret_cast<const unsigned int*>(&b1);
    return u;
}

__device__ __forceinline__ uint32_t pack_fp8_u32(float f0, float f1, float f2, float f3) {
    __nv_fp8x2_e4m3 p0(make_float2(f0, f1));
    __nv_fp8x2_e4m3 p1(make_float2(f2, f3));
    return ((uint32_t)p0.__x) | (((uint32_t)p1.__x) << 16);
}

__device__ __forceinline__ void unpack_fp8_u32(uint32_t packed, float& f0, float& f1, float& f2, float& f3) {
    __nv_fp8x2_e4m3 p0, p1;
    p0.__x = (uint16_t)(packed & 0xffffu);
    p1.__x = (uint16_t)(packed >> 16);
    float2 v0 = (float2)p0;
    float2 v1 = (float2)p1;
    f0 = v0.x; f1 = v0.y; f2 = v1.x; f3 = v1.y;
}

// ============================================================================
// 1. Device, Stream, Graph & cuBLAS Management
// ============================================================================

extern "C" {

int cuda_init_device(int device_id) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int)err;
    if (!g_stream) {
        err = cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

void* cuda_alloc(size_t bytes) {
    void* ptr = nullptr;
    if (bytes == 0) bytes = 16;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

void* cuda_alloc_pinned(size_t bytes) {
    void* ptr = nullptr;
    if (bytes == 0) bytes = 16;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) return nullptr;
    return ptr;
}

void cuda_free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

void cuda_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

int cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream);
}

int cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream);
}

int cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream);
    if (err != cudaSuccess) return (int)err;
    return (int)cudaStreamSynchronize(g_stream);
}

int cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream);
}

int cuda_memset_zero(void* dst, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemsetAsync(dst, 0, bytes, g_stream);
}

int cuda_sync(void) {
    return (int)cudaStreamSynchronize(g_stream);
}

int cuda_check_last_error(int sync_if_not_capturing) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }
    if (sync_if_not_capturing && g_stream) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(g_stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            err = cudaStreamSynchronize(g_stream);
            if (err != cudaSuccess) {
                return (int)err;
            }
        }
    }
    return 0;
}

int cuda_is_fatal_error(int err_code) {
    switch ((cudaError_t)err_code) {
        case cudaErrorIllegalAddress:
        case cudaErrorIllegalInstruction:
        case cudaErrorMisalignedAddress:
        case cudaErrorLaunchFailure:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorECCUncorrectable:
        case cudaErrorDeviceUninitialized:
        case cudaErrorDevicesUnavailable:
        case cudaErrorUnknown:
            return 1;
        default:
            return 0;
    }
}

const char* cuda_error_string(int err_code) {
    return cudaGetErrorString((cudaError_t)err_code);
}

int cuda_graph_begin_capture(void) {
    return (int)cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal);
}

void* cuda_graph_end_capture(void) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(g_stream, &graph);
    if (err != cudaSuccess || !graph) {
        fprintf(stderr, "[tortoise] cudaStreamEndCapture failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "[tortoise] cudaGraphInstantiate failed: %d (%s)\n", (int)err, cudaGetErrorString(err));
        cudaGraphDestroy(graph);
        return nullptr;
    }
    cudaGraphDestroy(graph);
    return (void*)exec;
}

int cuda_graph_launch(void* graph_exec) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)graph_exec, g_stream);
}

void cuda_graph_destroy(void* graph_exec) {
    if (graph_exec) cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

// Fork/join of one auxiliary branch off the engine stream (eager or inside a graph capture).
// Between fork and end every launcher (they all use tortoise_get_stream()) targets the aux stream.
static cudaStream_t g_main_stream = nullptr; // non-null while a branch is being emitted
static cudaStream_t g_aux_stream = nullptr;
static cudaEvent_t g_aux_ready = nullptr, g_aux_done = nullptr;

int cuda_aux_init(void) {
    static int s_state = -1;
    if (s_state < 0) {
        cudaError_t err = cudaStreamCreateWithFlags(&g_aux_stream, cudaStreamNonBlocking);
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&g_aux_ready, cudaEventDisableTiming);
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&g_aux_done, cudaEventDisableTiming);
        s_state = (int)err;
    }
    return s_state;
}

int cuda_aux_fork(void) {
    if (g_main_stream || !g_aux_stream) return (int)cudaErrorInvalidValue;
    cudaError_t err = cudaEventRecord(g_aux_ready, g_stream);
    if (err == cudaSuccess) err = cudaStreamWaitEvent(g_aux_stream, g_aux_ready, 0);
    if (err != cudaSuccess) return (int)err;
    g_main_stream = g_stream;
    g_stream = g_aux_stream;
    return 0;
}

int cuda_aux_end(void) {
    if (!g_main_stream) return (int)cudaErrorInvalidValue;
    g_stream = g_main_stream;
    g_main_stream = nullptr;
    return (int)cudaEventRecord(g_aux_done, g_aux_stream);
}

int cuda_aux_join(void) {
    return (int)cudaStreamWaitEvent(g_stream, g_aux_done, 0);
}

int cublas_bind_aux_stream(void* handle) {
    return (int)cublasSetStream((cublasHandle_t)handle, g_aux_stream);
}

void* cublas_create_handle(void) {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    if (g_stream) cublasSetStream(h, g_stream);
    return (void*)h;
}

void cublas_destroy_handle(void* handle) {
    if (handle) cublasDestroy((cublasHandle_t)handle);
}

// ============================================================================
// Native Blackwell sm_121 FP4 Tensor Cores (cuBLASLt E2M1 + UE4M3 swizzled)
// ============================================================================
static constexpr float NVFP4_ACT_S2 = 0.125f; // UE4M3FN range [0.00146, 336.0] — zero absmax pass!
static cublasLtHandle_t g_lt = nullptr;
static cublasLtMatmulDesc_t g_fp4_op_desc = nullptr;
static cublasLtMatmulDesc_t g_fp8_op_desc = nullptr;
static cublasLtMatmulDesc_t g_fp8_outer_op_desc = nullptr;
static cublasLtMatmulDesc_t g_mxfp8_op_desc = nullptr;
static void* g_lt_ws = nullptr;
static constexpr size_t G_LT_WS_BYTES = 32 * 1024 * 1024;
struct Fp4Plan {
    cublasLtMatrixLayout_t aDesc;
    cublasLtMatrixLayout_t bDesc;
    cublasLtMatrixLayout_t cDesc;
    cublasLtMatmulAlgo_t algo;
    bool use_outer_scale;
};
static std::unordered_map<uint64_t, Fp4Plan> g_fp4_plan_cache;
static std::unordered_map<uint64_t, Fp4Plan> g_fp8_plan_cache;
static std::unordered_map<uint64_t, Fp4Plan> g_mxfp8_plan_cache;

__global__ void scale_outer_bf16_kernel(
    __nv_bfloat16* __restrict__ C,
    const float* __restrict__ row_scale,
    const float* __restrict__ col_scale,
    int M, int N
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= M || col >= N) return;
    size_t idx = (size_t)row * N + col;
    float v = __bfloat162float(C[idx]) * row_scale[row] * col_scale[col];
    C[idx] = __float2bfloat16(v);
}

__global__ void scale_outer_f32_kernel(
    float* __restrict__ C,
    const float* __restrict__ row_scale,
    const float* __restrict__ col_scale,
    int M, int N
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= M || col >= N) return;
    size_t idx = (size_t)row * N + col;
    C[idx] *= row_scale[row] * col_scale[col];
}

static void ensure_lt_init() {
    if (!g_lt) {
        cublasLtCreate(&g_lt);
        cudaMalloc(&g_lt_ws, G_LT_WS_BYTES);
        cublasLtMatmulDescCreate(&g_fp4_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(g_fp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(g_fp4_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(g_fp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(g_fp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));

        // FP8 E4M3 Tensor Core descriptors (plain + outer-vector row/col scale)
        cublasLtMatmulDescCreate(&g_fp8_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT_fp8 = CUBLAS_OP_T, opN_fp8 = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(g_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT_fp8, sizeof(opT_fp8));
        cublasLtMatmulDescSetAttribute(g_fp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN_fp8, sizeof(opN_fp8));
        int8_t fast_accum = 1;
        cublasLtMatmulDescSetAttribute(g_fp8_op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));

        cublasLtMatmulDescCreate(&g_fp8_outer_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t outer_mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &outer_mode, sizeof(outer_mode));
        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &outer_mode, sizeof(outer_mode));

        // Native Blackwell MXFP8 (VEC32_UE8M0) Tensor Core descriptor (172+ TFLOPS, fused block scaling!)
        cublasLtMatmulDescCreate(&g_mxfp8_op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t mx_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mx_mode, sizeof(mx_mode));
        cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mx_mode, sizeof(mx_mode));
    }
}

__device__ __forceinline__ size_t swizzle_ue4m3_idx(int r, int kb, int num_k_tiles) {
    int tile_r = r >> 7;
    int tile_k = kb >> 2;
    int local_r = r & 127;
    int grp = local_r >> 5;
    int row_in_grp = local_r & 31;
    int local_k = kb & 3;
    return ((size_t)tile_r * num_k_tiles + tile_k) * 512 + row_in_grp * 16 + grp * 4 + local_k;
}

// Fast 1-warp-per-32-block BF16 -> MXFP8 (E4M3 + swizzled UE8M0 128x4) quantizer
__global__ void quantize_bf16_to_mxfp8_swizzle_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc_swz,
    int rows, int K
) {
    int row = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_blks = K >> 5;
    int blk = blockIdx.x * 4 + wid;
    if (row >= rows || blk >= num_blks) return;

    size_t idx = (size_t)row * K + (size_t)blk * 32 + lane;
    float v = __bfloat162float(src[idx]);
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
        dst_sc_swz[swizzle_ue4m3_idx(row, blk, num_k_tiles)] = sc_u8;
    }
}

__global__ void swizzle_fp8_scales_kernel(
    const uint8_t* __restrict__ src_linear,
    uint8_t* __restrict__ dst_swizzled,
    int rows, int k_blks, int num_k_tiles
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * k_blks;
    if (idx >= total) return;
    int r = (int)(idx / k_blks);
    int kb = (int)(idx % k_blks);
    dst_swizzled[swizzle_ue4m3_idx(r, kb, num_k_tiles)] = src_linear[idx];
}

__device__ float g_act_max_blk[64];

__global__ void act_absmax_stage1_kernel(const __nv_bfloat16* __restrict__ src, size_t total_vec) {
    __shared__ float smem[8];
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    float mx = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_vec; i += stride) {
        uint4 v = src4[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    mx = warp_reduce_max(mx);
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) g_act_max_blk[blockIdx.x] = v;
    }
}

__global__ void act_absmax_stage2_kernel(float* __restrict__ dst_s2, int num_blocks) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    float mx = (tid < num_blocks) ? g_act_max_blk[tid] : 0.0f;
    int lane = tid & 31, wid = tid >> 5;
    mx = warp_reduce_max(mx);
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) *dst_s2 = fmaxf(v / (6.0f * 448.0f), 1e-12f);
    }
}

__device__ __forceinline__ uint8_t float_to_e2m1(float x);

__global__ void quantize_bf16_act_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scale_swz,
    int M, int K, int num_k_tiles
) {
    int row = blockIdx.x;
    if (row >= M) return;
    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    int num_blks = K >> 4;
    const uint4* srow = reinterpret_cast<const uint4*>(src + (size_t)row * K);
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));

    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        uint4 v0 = srow[b * 2 + 0];
        uint4 v1 = srow[b * 2 + 1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b0[j]);
            vals[j * 2 + 0] = f.x; vals[j * 2 + 1] = f.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b1[j]);
            vals[8 + j * 2 + 0] = f.x; vals[8 + j * 2 + 1] = f.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
        __nv_fp8_e4m3 qsc(raw_sc);
        dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = qsc.__x;
        float eff_sc = (float)qsc * s2;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
            uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
            out_b[j] = lo | (hi << 4);
        }
        drow[b] = *reinterpret_cast<const uint2*>(out_b);
    }
}

// Fused MoE Gather + NVFP4 Quantize (eliminates moe_gather DRAM write/read + 3 kernel launches per expert!)
__global__ void quantize_bf16_to_nvfp4_linear_kernel(
    const __nv_bfloat16* __restrict__ src,   // [T, K]
    uint8_t* __restrict__ dst_fp4,           // [T, K/2]
    uint8_t* __restrict__ dst_scale_lin,     // [T, K/16]
    int T, int K
) {
    int row = blockIdx.x;
    if (row >= T) return;
    int num_blks = K >> 4;
    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    const uint4* srow = reinterpret_cast<const uint4*>(src + (size_t)row * K);
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
    uint8_t* scrow = dst_scale_lin + (size_t)row * num_blks;

    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        uint4 v0 = srow[b * 2 + 0];
        uint4 v1 = srow[b * 2 + 1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b0[j]);
            vals[j * 2 + 0] = f.x; vals[j * 2 + 1] = f.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b1[j]);
            vals[8 + j * 2 + 0] = f.x; vals[8 + j * 2 + 1] = f.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
        __nv_fp8_e4m3 qsc(raw_sc);
        scrow[b] = qsc.__x;
        float eff_sc = (float)qsc * s2;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
            uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
            out_b[j] = lo | (hi << 4);
        }
        drow[b] = *reinterpret_cast<const uint2*>(out_b);
    }
}

__global__ void moe_gather_nvfp4_swizzle_batched_kernel(
    const uint8_t* __restrict__ src_fp4,      // [T, K/2]
    const uint8_t* __restrict__ src_scale,    // [T, K/16]
    const int32_t* __restrict__ tok_indices,  // [T * top_k]
    const int32_t* __restrict__ expert_meta,  // [num_active, 5]: {tok_off, M, pad_off, sc_row_off, slot}
    uint8_t* __restrict__ dst_fp4_all,        // [total_pad, K/2]
    uint8_t* __restrict__ dst_scale_swz_all,  // [total_sc_rows, num_k_tiles * 4]
    int K, int num_k_tiles
) {
    int a = blockIdx.y;
    int tok_off    = expert_meta[a * 5 + 0];
    int M          = expert_meta[a * 5 + 1];
    int pad_off    = expert_meta[a * 5 + 2];
    int sc_row_off = expert_meta[a * 5 + 3];
    int m_pad = (M + 31) & ~31;
    int row = blockIdx.x;
    if (row >= m_pad) return;

    int m_tiles_128 = ((m_pad + 127) >> 7) << 7;
    int num_blks = K >> 4;
    int sc_stride = num_k_tiles << 2;
    uint8_t* dst_fp4 = dst_fp4_all + (size_t)pad_off * (K >> 1);
    uint8_t* dst_scale_swz = dst_scale_swz_all + (size_t)sc_row_off * sc_stride;
    const int32_t* tok_ptr = tok_indices + tok_off;

    if (row >= M) {
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            drow[b] = make_uint2(0, 0);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = 0;
        }
    } else {
        int tok = tok_ptr[row];
        const uint2* srow = reinterpret_cast<const uint2*>(src_fp4 + (size_t)tok * (K >> 1));
        const uint8_t* scrow = src_scale + (size_t)tok * num_blks;
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            drow[b] = srow[b];
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = scrow[b];
        }
    }
    for (int r = row + m_pad; r < m_tiles_128; r += m_pad) {
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            dst_scale_swz[swizzle_ue4m3_idx(r, b, num_k_tiles)] = 0;
        }
    }
}

__global__ void moe_gather_nvfp4_swizzle_kernel(
    const uint8_t* __restrict__ src_fp4,      // [T, K/2]
    const uint8_t* __restrict__ src_scale,    // [T, K/16]
    const int32_t* __restrict__ tok_indices,  // [M]
    uint8_t* __restrict__ dst_fp4,            // [m_pad, K/2]
    uint8_t* __restrict__ dst_scale_swz,      // swizzled [m_tiles_128, num_k_tiles]
    int M, int K, int num_k_tiles
) {
    int row = blockIdx.x;
    int m_pad = (M + 31) & ~31;
    int m_tiles_128 = ((m_pad + 127) >> 7) << 7;
    int num_blks = K >> 4;
    if (row >= M) {
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            drow[b] = make_uint2(0, 0);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = 0;
        }
    } else {
        int tok = tok_indices[row];
        const uint2* srow = reinterpret_cast<const uint2*>(src_fp4 + (size_t)tok * (K >> 1));
        const uint8_t* scrow = src_scale + (size_t)tok * num_blks;
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            drow[b] = srow[b];
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = scrow[b];
        }
    }
    if (row == m_pad - 1) {
        for (int r = m_pad; r < m_tiles_128; ++r) {
            for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
                dst_scale_swz[swizzle_ue4m3_idx(r, b, num_k_tiles)] = 0;
            }
        }
    }
}

__global__ void moe_gather_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ tok_indices,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scale_swz,
    int M, int K, int num_k_tiles
) {
    int row = blockIdx.x;
    int m_pad = (M + 31) & ~31;
    int m_tiles_128 = ((m_pad + 127) >> 7) << 7;
    int num_blks = K >> 4;
    if (row >= M) {
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            drow[b] = make_uint2(0, 0);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = 0;
        }
    } else {
        int tok = tok_indices[row];
        constexpr float s2 = NVFP4_ACT_S2;
        constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
        const uint4* srow = reinterpret_cast<const uint4*>(src + (size_t)tok * K);
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));

        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            uint4 v0 = srow[b * 2 + 0];
            uint4 v1 = srow[b * 2 + 1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float vals[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b0[j]);
                vals[j * 2 + 0] = f.x; vals[j * 2 + 1] = f.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b1[j]);
                vals[8 + j * 2 + 0] = f.x; vals[8 + j * 2 + 1] = f.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
            __nv_fp8_e4m3 qsc(raw_sc);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = qsc.__x;
            float eff_sc = (float)qsc * s2;
            float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
                uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
                out_b[j] = lo | (hi << 4);
            }
            drow[b] = *reinterpret_cast<const uint2*>(out_b);
        }
    }
    for (int r = row + m_pad; r < m_tiles_128; r += m_pad) {
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            dst_scale_swz[swizzle_ue4m3_idx(r, b, num_k_tiles)] = 0;
        }
    }
}

__global__ void moe_silu_mul_quantize_nvfp4_batched_kernel(
    const __nv_bfloat16* __restrict__ gate_up_all, // [total_pad, 2*K]
    const float* __restrict__ s2_gate_dev,
    const float* __restrict__ s2_up_dev,
    const int32_t* __restrict__ expert_meta,       // [num_active, 5]: {tok_off, M, pad_off, sc_row_off, slot}
    uint8_t* __restrict__ dst_fp4_all,             // [total_pad, K/2]
    uint8_t* __restrict__ dst_scale_swz_all,       // [total_sc_rows, num_k_tiles * 4]
    int K, int num_k_tiles
) {
    int a = blockIdx.y;
    int M          = expert_meta[a * 5 + 1];
    int pad_off    = expert_meta[a * 5 + 2];
    int sc_row_off = expert_meta[a * 5 + 3];
    int expert_idx = expert_meta[a * 5 + 4];
    int m_pad = (M + 31) & ~31;
    int row = blockIdx.x;
    if (row >= m_pad) return;

    int m_tiles_128 = ((m_pad + 127) >> 7) << 7;
    int num_blks = K >> 4;
    int sc_stride = num_k_tiles << 2;
    const __nv_bfloat16* gate_up = gate_up_all + (size_t)pad_off * (2 * K);
    uint8_t* dst_fp4 = dst_fp4_all + (size_t)pad_off * (K >> 1);
    uint8_t* dst_scale_swz = dst_scale_swz_all + (size_t)sc_row_off * sc_stride;

    if (row >= M) {
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            drow[b] = make_uint2(0, 0);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = 0;
        }
    } else {
        constexpr float s2 = NVFP4_ACT_S2;
        constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
        float sg = s2_gate_dev[expert_idx] * s2;
        float su = s2_up_dev[expert_idx] * s2;
        const uint4* grow = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (2 * K));
        const uint4* urow = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (2 * K) + K);
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));

        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            uint4 g0 = grow[b * 2 + 0], g1 = grow[b * 2 + 1];
            uint4 u0 = urow[b * 2 + 0], u1 = urow[b * 2 + 1];
            const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
            const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
            const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            float vals[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fg = __bfloat1622float2(gb0[j]);
                float2 fu = __bfloat1622float2(ub0[j]);
                float gx = fg.x * sg, gy = fg.y * sg;
                float vx = (gx / (1.0f + expf(-gx))) * (fu.x * su);
                float vy = (gy / (1.0f + expf(-gy))) * (fu.y * su);
                vals[j * 2 + 0] = vx; vals[j * 2 + 1] = vy;
                bmax = fmaxf(bmax, fmaxf(fabsf(vx), fabsf(vy)));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fg = __bfloat1622float2(gb1[j]);
                float2 fu = __bfloat1622float2(ub1[j]);
                float gx = fg.x * sg, gy = fg.y * sg;
                float vx = (gx / (1.0f + expf(-gx))) * (fu.x * su);
                float vy = (gy / (1.0f + expf(-gy))) * (fu.y * su);
                vals[8 + j * 2 + 0] = vx; vals[8 + j * 2 + 1] = vy;
                bmax = fmaxf(bmax, fmaxf(fabsf(vx), fabsf(vy)));
            }
            float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
            __nv_fp8_e4m3 qsc(raw_sc);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = qsc.__x;
            float eff_sc = (float)qsc * s2;
            float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
                uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
                out_b[j] = lo | (hi << 4);
            }
            drow[b] = *reinterpret_cast<const uint2*>(out_b);
        }
    }
    for (int r = row + m_pad; r < m_tiles_128; r += m_pad) {
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            dst_scale_swz[swizzle_ue4m3_idx(r, b, num_k_tiles)] = 0;
        }
    }
}

// Fused MoE SiLU(gate * s2_g * act_s2) * (up * s2_u * act_s2) + NVFP4 Quantize!
// Reads fused gate_up [M, 2*K] where each row is [gate[0..K-1], up[0..K-1]].
__global__ void moe_silu_mul_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const float* __restrict__ s2_gate_dev,
    const float* __restrict__ s2_up_dev,
    int expert_idx,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scale_swz,
    int M, int K, int num_k_tiles
) {
    int row = blockIdx.x;
    int m_pad = (M + 31) & ~31;
    int m_tiles_128 = ((m_pad + 127) >> 7) << 7;
    int num_blks = K >> 4;
    if (row >= M) {
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            drow[b] = make_uint2(0, 0);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = 0;
        }
    } else {
        constexpr float s2 = NVFP4_ACT_S2;
        constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
        float sg = s2_gate_dev[expert_idx] * s2;
        float su = s2_up_dev[expert_idx] * s2;
        const uint4* grow = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (2 * K));
        const uint4* urow = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (2 * K) + K);
        uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)row * (K >> 1));

        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            uint4 g0 = grow[b * 2 + 0], g1 = grow[b * 2 + 1];
            uint4 u0 = urow[b * 2 + 0], u1 = urow[b * 2 + 1];
            const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
            const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
            const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            float vals[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fg = __bfloat1622float2(gb0[j]);
                float2 fu = __bfloat1622float2(ub0[j]);
                float gx = fg.x * sg, gy = fg.y * sg;
                float vx = (gx / (1.0f + expf(-gx))) * (fu.x * su);
                float vy = (gy / (1.0f + expf(-gy))) * (fu.y * su);
                vals[j * 2 + 0] = vx; vals[j * 2 + 1] = vy;
                bmax = fmaxf(bmax, fmaxf(fabsf(vx), fabsf(vy)));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fg = __bfloat1622float2(gb1[j]);
                float2 fu = __bfloat1622float2(ub1[j]);
                float gx = fg.x * sg, gy = fg.y * sg;
                float vx = (gx / (1.0f + expf(-gx))) * (fu.x * su);
                float vy = (gy / (1.0f + expf(-gy))) * (fu.y * su);
                vals[8 + j * 2 + 0] = vx; vals[8 + j * 2 + 1] = vy;
                bmax = fmaxf(bmax, fmaxf(fabsf(vx), fabsf(vy)));
            }
            float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
            __nv_fp8_e4m3 qsc(raw_sc);
            dst_scale_swz[swizzle_ue4m3_idx(row, b, num_k_tiles)] = qsc.__x;
            float eff_sc = (float)qsc * s2;
            float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

            uint8_t out_b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
                uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
                out_b[j] = lo | (hi << 4);
            }
            drow[b] = *reinterpret_cast<const uint2*>(out_b);
        }
    }
    for (int r = row + m_pad; r < m_tiles_128; r += m_pad) {
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            dst_scale_swz[swizzle_ue4m3_idx(r, b, num_k_tiles)] = 0;
        }
    }
}

// Vectorized 2D scale_rows_bf16 (uint4 = 8 BF16/thread, zero 64-bit modulo!)
__global__ void scale_rows_bf16_kernel(
    __nv_bfloat16* __restrict__ data,
    const float* __restrict__ col_scale,
    int M, int N
) {
    int row = blockIdx.y;
    int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    int col = c8 << 3;
    if (row >= M || col >= N) return;
    uint4* dp = reinterpret_cast<uint4*>(data + (size_t)row * N + col);
    uint4 v = *dp;
    __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b[j]);
        float s0 = col_scale[col + j * 2 + 0] * NVFP4_ACT_S2;
        float s1 = col_scale[col + j * 2 + 1] * NVFP4_ACT_S2;
        b[j] = __floats2bfloat162_rn(f.x * s0, f.y * s1);
    }
    *dp = v;
}

__global__ void silu_mul_scaled_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ s2_gate_dev,
    const float* __restrict__ s2_up_dev,
    const float* __restrict__ act_s2_dev,
    int expert_idx, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float as2 = act_s2_dev ? *act_s2_dev : NVFP4_ACT_S2;
        float g = __bfloat162float(gate[i]) * (s2_gate_dev[expert_idx] * as2);
        float u = __bfloat162float(up[i]) * (s2_up_dev[expert_idx] * as2);
        out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

// Vectorized 2D scatter-add (4 BF16/thread, zero integer division!)
__global__ void moe_gather_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ moe_ed_all, // [total_pad_rows, H] bf16
    const int32_t* __restrict__ inv_row,          // [T, top_k] -> padded row in moe_ed_all
    const int32_t* __restrict__ topk_idx,         // [T, top_k] -> expert/slot id
    const float* __restrict__ topk_w,             // [T, top_k] -> routing weight
    const float* __restrict__ s2_down_dev,        // [num_experts/slots]
    const __nv_bfloat16* __restrict__ shared_out,   // optional [T, H] bf16
    const __nv_bfloat16* __restrict__ shared_logit, // optional [T] bf16
    __nv_bfloat16* __restrict__ out_bf16,         // [T, H]
    int T, int H, int top_k
) {
    int t = blockIdx.x;
    int h = threadIdx.x << 3;
    if (t >= T || h >= H) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    if (shared_out != nullptr && shared_logit != nullptr) {
        float lg = __bfloat162float(shared_logit[t]);
        float sg = 1.0f / (1.0f + __expf(-lg));
        uint4 sv = *reinterpret_cast<const uint4*>(shared_out + (size_t)t * H + h);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float2 sf0 = __bfloat1622float2(sb[0]);
        float2 sf1 = __bfloat1622float2(sb[1]);
        float2 sf2 = __bfloat1622float2(sb[2]);
        float2 sf3 = __bfloat1622float2(sb[3]);
        acc0 = sf0.x * sg; acc1 = sf0.y * sg;
        acc2 = sf1.x * sg; acc3 = sf1.y * sg;
        acc4 = sf2.x * sg; acc5 = sf2.y * sg;
        acc6 = sf3.x * sg; acc7 = sf3.y * sg;
    }
    int base = t * top_k;

    for (int k = 0; k < top_k; ++k) {
        int row = inv_row[base + k];
        int e = topk_idx[base + k];
        float sc = topk_w[base + k] * s2_down_dev[e] * NVFP4_ACT_S2;
        uint4 v = *reinterpret_cast<const uint4*>(moe_ed_all + (size_t)row * H + h);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(b[0]);
        float2 f1 = __bfloat1622float2(b[1]);
        float2 f2 = __bfloat1622float2(b[2]);
        float2 f3 = __bfloat1622float2(b[3]);
        acc0 = fmaf(f0.x, sc, acc0);
        acc1 = fmaf(f0.y, sc, acc1);
        acc2 = fmaf(f1.x, sc, acc2);
        acc3 = fmaf(f1.y, sc, acc3);
        acc4 = fmaf(f2.x, sc, acc4);
        acc5 = fmaf(f2.y, sc, acc5);
        acc6 = fmaf(f3.x, sc, acc6);
        acc7 = fmaf(f3.y, sc, acc7);
    }

    __nv_bfloat162 o[4];
    o[0] = __floats2bfloat162_rn(acc0, acc1);
    o[1] = __floats2bfloat162_rn(acc2, acc3);
    o[2] = __floats2bfloat162_rn(acc4, acc5);
    o[3] = __floats2bfloat162_rn(acc6, acc7);
    *reinterpret_cast<uint4*>(out_bf16 + (size_t)t * H + h) = *reinterpret_cast<const uint4*>(o);
}

__global__ void moe_scatter_add_f32_scaled_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ token_indices,
    const float* __restrict__ weights,
    const float* __restrict__ s2_down_dev,
    const float* __restrict__ act_s2_dev,
    int expert_idx,
    float* __restrict__ dst_f32, int count, int H
) {
    int m = blockIdx.y;
    int h8 = blockIdx.x * blockDim.x + threadIdx.x;
    int h = h8 << 3;
    if (m >= count || h >= H) return;
    float as2 = act_s2_dev ? *act_s2_dev : NVFP4_ACT_S2;
    float sc = weights[m] * s2_down_dev[expert_idx] * as2;
    uint4 v = *reinterpret_cast<const uint4*>(src_bf16 + (size_t)m * H + h);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(b[0]);
    float2 f1 = __bfloat1622float2(b[1]);
    float2 f2 = __bfloat1622float2(b[2]);
    float2 f3 = __bfloat1622float2(b[3]);
    // All token_indices within a single expert are distinct (top-K without replacement) and
    // experts execute sequentially on g_stream -> vectorized float4 load/FMA/store with ZERO atomics!
    float4* dst4 = reinterpret_cast<float4*>(dst_f32 + (size_t)token_indices[m] * H + h);
    float4 d0 = dst4[0];
    float4 d1 = dst4[1];
    d0.x = fmaf(f0.x, sc, d0.x);
    d0.y = fmaf(f0.y, sc, d0.y);
    d0.z = fmaf(f1.x, sc, d0.z);
    d0.w = fmaf(f1.y, sc, d0.w);
    d1.x = fmaf(f2.x, sc, d1.x);
    d1.y = fmaf(f2.y, sc, d1.y);
    d1.z = fmaf(f3.x, sc, d1.z);
    d1.w = fmaf(f3.y, sc, d1.w);
    dst4[0] = d0;
    dst4[1] = d1;
}




extern "C" {

void launch_swizzle_fp8_scales(const uint8_t* src_linear, uint8_t* dst_swizzled, int rows, int k_blks) {
    int num_k_tiles = (k_blks + 3) >> 2;
    int r_tiles = (rows + 127) >> 7;
    size_t dst_bytes = (size_t)r_tiles * num_k_tiles * 512;
    cudaMemsetAsync(dst_swizzled, 0, dst_bytes, g_stream);
    size_t total = (size_t)rows * k_blks;
    swizzle_fp8_scales_kernel<<<(int)((total + 255) / 256), 256, 0, g_stream>>>(
        src_linear, dst_swizzled, rows, k_blks, num_k_tiles
    );
}

void launch_quantize_bf16_act_to_nvfp4_swizzled(
    const void* src_bf16, uint8_t* dst_fp4, uint8_t* dst_scale_swizzled,
    float* dst_act_s2, int M, int K
) {
    (void)dst_act_s2;
    int k_blks = K >> 4;
    int num_k_tiles = (k_blks + 3) >> 2;
    if ((M & 127) != 0) {
        int m_tiles = (M + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * num_k_tiles * 512;
        cudaMemsetAsync(dst_scale_swizzled, 0, swz_bytes, g_stream);
    }
    int threads = min(256, max(32, k_blks));
    quantize_bf16_act_to_nvfp4_swizzled_kernel<<<M, threads, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, dst_fp4, dst_scale_swizzled, M, K, num_k_tiles
    );
}

void launch_quantize_bf16_to_nvfp4_linear(
    const void* src_bf16, uint8_t* dst_fp4, uint8_t* dst_scale_lin, int T, int K
) {
    int num_blks = K >> 4;
    int threads = num_blks < 256 ? num_blks : 256;
    quantize_bf16_to_nvfp4_linear_kernel<<<T, threads, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, dst_fp4, dst_scale_lin, T, K
    );
}

// ----------------------------------------------------------------------------
// GPU-side prefill MoE routing (replaces the host D2H + counting sort + 2x H2D).
// Produces exactly the host algorithm's output: entries i = tok * top_k + k are placed per expert in
// increasing i order (stable), so tok_idx / inv_row are bit-identical to the CPU version.
// scratch layout (i32): [counts E][offsets E][pad_offsets E][block_base nblk * E]
// ----------------------------------------------------------------------------
#define MOE_ROUTE_CHUNK 1024
#define MOE_ROUTE_MAX_E 1024

// 1 warp per chunk of MOE_ROUTE_CHUNK entries: per-chunk expert histogram -> block_base[b][e]
__global__ void moe_route_hist_kernel(const int32_t* __restrict__ topk_idx, int n, int E, int32_t* __restrict__ block_base) {
    __shared__ int32_t hist[MOE_ROUTE_MAX_E];
    for (int e = threadIdx.x; e < E; e += 32) hist[e] = 0;
    __syncwarp();
    int i0 = blockIdx.x * MOE_ROUTE_CHUNK;
    int i1 = min(i0 + MOE_ROUTE_CHUNK, n);
    for (int i = i0 + threadIdx.x; i < i1; i += 32) atomicAdd(&hist[topk_idx[i]], 1);
    __syncwarp();
    int32_t* out = block_base + (size_t)blockIdx.x * E;
    for (int e = threadIdx.x; e < E; e += 32) out[e] = hist[e];
}

// 1 block, E threads: per-expert totals, exclusive scans (plain and 32-padded), per-chunk bases
__global__ void moe_route_scan_kernel(int nblk, int E, int32_t* __restrict__ scratch) {
    __shared__ int32_t s_cnt[MOE_ROUTE_MAX_E];
    __shared__ int32_t s_pad[MOE_ROUTE_MAX_E];
    int32_t* counts = scratch;
    int32_t* offsets = scratch + E;
    int32_t* pad_offsets = scratch + 2 * E;
    int32_t* block_base = scratch + 3 * E;
    int e = threadIdx.x;
    int total = 0;
    if (e < E) {
        for (int b = 0; b < nblk; ++b) {
            int c = block_base[(size_t)b * E + e];
            block_base[(size_t)b * E + e] = total;  // rank of this chunk's first entry within expert e
            total += c;
        }
        counts[e] = total;
        s_cnt[e] = total;
        s_pad[e] = (total + 31) & ~31;
    }
    __syncthreads();
    if (e == 0) {
        int run = 0, run_pad = 0;
        for (int x = 0; x < E; ++x) {
            int c = s_cnt[x], p = s_pad[x];
            s_cnt[x] = run; s_pad[x] = run_pad;
            run += c; run_pad += p;
        }
    }
    __syncthreads();
    if (e < E) {
        offsets[e] = s_cnt[e];
        pad_offsets[e] = s_pad[e];
    }
}

// 1 warp per chunk, entries processed in order, warp-level ranking with __match_any_sync -> stable order
__global__ void moe_route_scatter_kernel(const int32_t* __restrict__ topk_idx, int n, int E, int top_k,
                                         const int32_t* __restrict__ scratch,
                                         int32_t* __restrict__ tok_idx, int32_t* __restrict__ inv_row,
                                         const float* __restrict__ topk_w = nullptr,
                                         float* __restrict__ sorted_w = nullptr) {
    __shared__ int32_t cursor[MOE_ROUTE_MAX_E];
    const int32_t* offsets = scratch + E;
    const int32_t* pad_offsets = scratch + 2 * E;
    const int32_t* base = scratch + 3 * E + (size_t)blockIdx.x * E;
    for (int e = threadIdx.x; e < E; e += 32) cursor[e] = base[e];
    __syncwarp();
    int lane = threadIdx.x;
    int i0 = blockIdx.x * MOE_ROUTE_CHUNK;
    int i1 = min(i0 + MOE_ROUTE_CHUNK, n);
    for (int s = i0; s < i1; s += 32) {
        int i = s + lane;
        bool valid = i < i1;
        int e = valid ? topk_idx[i] : -1 - lane;  // invalid lanes never match a real expert or each other
        unsigned peers = __match_any_sync(0xffffffffu, e);
        int rank = __popc(peers & ((1u << lane) - 1u));
        int start = valid ? cursor[e] : 0;
        __syncwarp();
        if (valid) {
            int r = start + rank;  // rank within expert e
            tok_idx[offsets[e] + r] = i / top_k;
            if (inv_row) inv_row[i] = pad_offsets[e] + r;
            if (sorted_w) sorted_w[offsets[e] + r] = topk_w[i];
            if (rank == 0) cursor[e] = start + __popc(peers);
        }
        __syncwarp();
    }
}

int moe_route_scratch_ints(int max_entries, int num_experts) {
    int nblk = (max_entries + MOE_ROUTE_CHUNK - 1) / MOE_ROUTE_CHUNK;
    return 3 * num_experts + nblk * num_experts;
}

// Returns 0 on success; counts (first num_experts ints of scratch) are ready once the stream reaches here.
int launch_moe_route_build(const int32_t* topk_idx, int n_entries, int top_k, int num_experts,
                           int32_t* scratch, int32_t* tok_idx, int32_t* inv_row) {
    if (num_experts > MOE_ROUTE_MAX_E || n_entries <= 0) return -1;
    int nblk = (n_entries + MOE_ROUTE_CHUNK - 1) / MOE_ROUTE_CHUNK;
    int32_t* block_base = scratch + 3 * num_experts;
    moe_route_hist_kernel<<<nblk, 32, 0, g_stream>>>(topk_idx, n_entries, num_experts, block_base);
    moe_route_scan_kernel<<<1, num_experts, 0, g_stream>>>(nblk, num_experts, scratch);
    moe_route_scatter_kernel<<<nblk, 32, 0, g_stream>>>(topk_idx, n_entries, num_experts, top_k, scratch, tok_idx, inv_row);
    return (int)cudaGetLastError();
}

int launch_moe_route_build_with_w(const int32_t* topk_idx, const float* topk_w,
                                  int n_entries, int top_k, int num_experts,
                                  int32_t* scratch, int32_t* tok_idx, float* sorted_w) {
    if (num_experts > MOE_ROUTE_MAX_E || n_entries <= 0) return -1;
    int nblk = (n_entries + MOE_ROUTE_CHUNK - 1) / MOE_ROUTE_CHUNK;
    int32_t* block_base = scratch + 3 * num_experts;
    moe_route_hist_kernel<<<nblk, 32, 0, g_stream>>>(topk_idx, n_entries, num_experts, block_base);
    moe_route_scan_kernel<<<1, num_experts, 0, g_stream>>>(nblk, num_experts, scratch);
    moe_route_scatter_kernel<<<nblk, 32, 0, g_stream>>>(
        topk_idx, n_entries, num_experts, top_k, scratch, tok_idx, nullptr, topk_w, sorted_w);
    return (int)cudaGetLastError();
}

void launch_moe_gather_nvfp4_swizzle_batched(
    const uint8_t* src_fp4, const uint8_t* src_scale, const int32_t* tok_indices,
    const int32_t* expert_meta, uint8_t* dst_fp4_all, uint8_t* dst_scale_swz_all,
    int num_active, int max_m_pad, int K
) {
    if (num_active <= 0 || max_m_pad <= 0) return;
    int num_blks = K >> 4;
    int num_k_tiles = (num_blks + 3) >> 2;
    int threads = num_blks < 256 ? num_blks : 256;
    dim3 grid(max_m_pad, num_active);
    moe_gather_nvfp4_swizzle_batched_kernel<<<grid, threads, 0, g_stream>>>(
        src_fp4, src_scale, tok_indices, expert_meta, dst_fp4_all, dst_scale_swz_all, K, num_k_tiles
    );
}

void launch_moe_silu_mul_quantize_nvfp4_batched(
    const void* gate_up_all_bf16,
    const float* s2_gate_dev, const float* s2_up_dev, const int32_t* expert_meta,
    uint8_t* dst_fp4_all, uint8_t* dst_scale_swz_all,
    int num_active, int max_m_pad, int K
) {
    if (num_active <= 0 || max_m_pad <= 0) return;
    int k_blks = K >> 4;
    int num_k_tiles = (k_blks + 3) >> 2;
    int threads = min(256, max(32, k_blks));
    dim3 grid(max_m_pad, num_active);
    moe_silu_mul_quantize_nvfp4_batched_kernel<<<grid, threads, 0, g_stream>>>(
        (const __nv_bfloat16*)gate_up_all_bf16,
        s2_gate_dev, s2_up_dev, expert_meta, dst_fp4_all, dst_scale_swz_all, K, num_k_tiles
    );
}

void launch_moe_gather_nvfp4_swizzle(
    const uint8_t* src_fp4, const uint8_t* src_scale, const int32_t* tok_indices,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int M, int K
) {
    int m_pad = (M + 31) & ~31;
    int num_blks = K >> 4;
    int num_k_tiles = (num_blks + 3) >> 2;
    int threads = num_blks < 256 ? num_blks : 256;
    moe_gather_nvfp4_swizzle_kernel<<<m_pad, threads, 0, g_stream>>>(
        src_fp4, src_scale, tok_indices, dst_fp4, dst_scale_swizzled, M, K, num_k_tiles
    );
}

void launch_moe_gather_quantize_nvfp4(
    const void* src_bf16, const int32_t* tok_indices,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int M, int K
) {
    int k_blks = K >> 4;
    int num_k_tiles = (k_blks + 3) >> 2;
    int m_pad = (M + 31) & ~31;
    int threads = min(256, max(32, k_blks));
    moe_gather_quantize_nvfp4_kernel<<<m_pad, threads, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, tok_indices, dst_fp4, dst_scale_swizzled, M, K, num_k_tiles
    );
}

void launch_moe_silu_mul_quantize_nvfp4(
    const void* gate_up_bf16,
    const float* s2_gate_dev, const float* s2_up_dev, int expert_idx,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int M, int K
) {
    int k_blks = K >> 4;
    int num_k_tiles = (k_blks + 3) >> 2;
    int m_pad = (M + 31) & ~31;
    int threads = min(256, max(32, k_blks));
    moe_silu_mul_quantize_nvfp4_kernel<<<m_pad, threads, 0, g_stream>>>(
        (const __nv_bfloat16*)gate_up_bf16,
        s2_gate_dev, s2_up_dev, expert_idx, dst_fp4, dst_scale_swizzled, M, K, num_k_tiles
    );
}

static constexpr int MOE_NUM_STREAMS = 4;
static constexpr size_t MOE_STREAM_WS_BYTES = 8 * 1024 * 1024; // 4 x 8 MB = 32 MB (reuses g_lt_ws!)
static cudaStream_t g_moe_streams[MOE_NUM_STREAMS] = {};
static cudaEvent_t g_moe_fork_evt = nullptr;
static cudaEvent_t g_moe_join_evts[MOE_NUM_STREAMS] = {};
static cublasLtMatmulDesc_t g_moe_fp4_descs[MOE_NUM_STREAMS] = {};
static cublasLtMatmulDesc_t g_moe_mxfp8_descs[MOE_NUM_STREAMS] = {};
static bool g_moe_streams_inited = false;

static void ensure_moe_streams_init() {
    ensure_lt_init();
    if (!g_moe_streams_inited) {
        cudaEventCreateWithFlags(&g_moe_fork_evt, cudaEventDisableTiming);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulMatrixScale_t mx_smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        for (int s = 0; s < MOE_NUM_STREAMS; ++s) {
            cudaStreamCreateWithFlags(&g_moe_streams[s], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&g_moe_join_evts[s], cudaEventDisableTiming);
            cublasLtMatmulDescCreate(&g_moe_fp4_descs[s], CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(g_moe_fp4_descs[s], CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(g_moe_fp4_descs[s], CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(g_moe_fp4_descs[s], CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescSetAttribute(g_moe_fp4_descs[s], CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescCreate(&g_moe_mxfp8_descs[s], CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(g_moe_mxfp8_descs[s], CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(g_moe_mxfp8_descs[s], CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(g_moe_mxfp8_descs[s], CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mx_smode, sizeof(mx_smode));
            cublasLtMatmulDescSetAttribute(g_moe_mxfp8_descs[s], CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mx_smode, sizeof(mx_smode));
        }
        g_moe_streams_inited = true;
    }
}

extern "C" cudaStream_t tortoise_get_moe_stream(int idx) {
    ensure_moe_streams_init();
    return g_moe_streams[idx & (MOE_NUM_STREAMS - 1)];
}

extern "C" void tortoise_moe_streams_fork() {
    ensure_moe_streams_init();
    cudaEventRecord(g_moe_fork_evt, g_stream);
    for (int s = 0; s < MOE_NUM_STREAMS; ++s) {
        cudaStreamWaitEvent(g_moe_streams[s], g_moe_fork_evt, 0);
    }
}

extern "C" void tortoise_moe_streams_join() {
    for (int s = 0; s < MOE_NUM_STREAMS; ++s) {
        cudaEventRecord(g_moe_join_evts[s], g_moe_streams[s]);
        cudaStreamWaitEvent(g_stream, g_moe_join_evts[s], 0);
    }
}

// Multi-stream overlapped cuBLASLt NVFP4 MoE GEMMs (4 concurrent non-blocking streams, zero extra VRAM!)
int cublaslt_gemm_nvfp4_nt_moe_multi(
    int num_active, int n, int k,
    const int32_t* slots_host, const int32_t* ci_pads_host,
    const int32_t* pad_offs_host, const int32_t* sc_row_offs_host,
    const uint8_t* act_fp4_all, const uint8_t* act_sc_all, size_t act_sc_stride,
    const uint8_t* w_all, size_t w_expert_bytes,
    const uint8_t* w_sc_all, size_t w_sc_expert_bytes,
    void* out_bf16_all
) {
    if (num_active <= 0) return 0;
    ensure_moe_streams_init();

    int active_streams = (num_active < MOE_NUM_STREAMS) ? num_active : MOE_NUM_STREAMS;
    cudaEventRecord(g_moe_fork_evt, g_stream);
    for (int s = 0; s < active_streams; ++s) {
        cudaStreamWaitEvent(g_moe_streams[s], g_moe_fork_evt, 0);
    }

    float alpha = 1.0f, beta = 0.0f;
    size_t act_row_bytes = (size_t)(k >> 1);
    size_t out_row_bytes = (size_t)n * 2;
    int first_err = 0;

    for (int a = 0; a < num_active; ++a) {
        int s = a & (MOE_NUM_STREAMS - 1);
        int m = ci_pads_host[a];
        int slot = slots_host[a];
        size_t pad_off = (size_t)pad_offs_host[a];
        size_t sc_row_off = (size_t)sc_row_offs_host[a];

        const uint8_t* a_fp4 = act_fp4_all + pad_off * act_row_bytes;
        const uint8_t* a_sc  = act_sc_all + sc_row_off * act_sc_stride;
        const uint8_t* b_fp4 = w_all + (size_t)slot * w_expert_bytes;
        const uint8_t* b_sc  = w_sc_all + (size_t)slot * w_sc_expert_bytes;
        void* c_bf16         = (uint8_t*)out_bf16_all + pad_off * out_row_bytes;

        cublasLtMatmulDesc_t desc = g_moe_fp4_descs[s];
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sc, sizeof(b_sc));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sc, sizeof(a_sc));

        uint64_t key = (1ULL << 61) | ((uint64_t)m << 40) | ((uint64_t)n << 20) | (uint64_t)k;
        auto it = g_fp4_plan_cache.find(key);
        Fp4Plan plan;
        if (it != g_fp4_plan_cache.end()) {
            plan = it->second;
        } else {
            cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_4F_E2M1, k, n, k);
            cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_4F_E2M1, k, m, k);
            cublasLtMatrixLayoutCreate(&plan.cDesc, CUDA_R_16BF, n, m, n);
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t ws_size = MOE_STREAM_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));
            cublasLtMatmulHeuristicResult_t heur;
            int returned = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(g_lt, desc, plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 1, &heur, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
                cublasLtMatrixLayoutDestroy(plan.aDesc); cublasLtMatrixLayoutDestroy(plan.bDesc); cublasLtMatrixLayoutDestroy(plan.cDesc);
                first_err = (hs != CUBLAS_STATUS_SUCCESS) ? (int)hs : -1;
                break;
            }
            plan.algo = heur.algo;
            g_fp4_plan_cache[key] = plan;
        }

        void* ws_ptr = (uint8_t*)g_lt_ws + (size_t)s * MOE_STREAM_WS_BYTES;
        cublasStatus_t st = cublasLtMatmul(
            g_lt, desc, &alpha,
            b_fp4, plan.aDesc, a_fp4, plan.bDesc, &beta,
            c_bf16, plan.cDesc, c_bf16, plan.cDesc,
            &plan.algo, ws_ptr, MOE_STREAM_WS_BYTES, g_moe_streams[s]
        );
        if (st != CUBLAS_STATUS_SUCCESS && first_err == 0) {
            first_err = (int)st;
        }
    }

    for (int s = 0; s < active_streams; ++s) {
        cudaEventRecord(g_moe_join_evts[s], g_moe_streams[s]);
        cudaStreamWaitEvent(g_stream, g_moe_join_evts[s], 0);
    }
    return first_err;
}

int cublaslt_gemm_nvfp4_nt(
    int m, int n, int k,
    const uint8_t* a_fp4, const uint8_t* a_scale_swz,
    const uint8_t* b_fp4, const uint8_t* b_scale_swz,
    void* c_bf16
) {
    ensure_lt_init();
    cublasLtMatmulDescSetAttribute(g_fp4_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_scale_swz, sizeof(b_scale_swz));
    cublasLtMatmulDescSetAttribute(g_fp4_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_swz, sizeof(a_scale_swz));

    uint64_t key = ((uint64_t)m << 40) | ((uint64_t)n << 20) | (uint64_t)k;
    auto it = g_fp4_plan_cache.find(key);
    Fp4Plan plan;
    if (it != g_fp4_plan_cache.end()) {
        plan = it->second;
    } else {
        cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_4F_E2M1, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_4F_E2M1, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.cDesc, CUDA_R_16BF, n, m, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_size = G_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(g_lt, g_fp4_op_desc, plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.aDesc); cublasLtMatrixLayoutDestroy(plan.bDesc); cublasLtMatrixLayoutDestroy(plan.cDesc);
            return (hs != CUBLAS_STATUS_SUCCESS) ? (int)hs : -1;
        }
        plan.algo = heur.algo;
        g_fp4_plan_cache[key] = plan;
    }

    float alpha = 1.0f, beta = 0.0f;
    return (int)cublasLtMatmul(
        g_lt, g_fp4_op_desc, &alpha,
        b_fp4, plan.aDesc, a_fp4, plan.bDesc, &beta,
        c_bf16, plan.cDesc, c_bf16, plan.cDesc,
        &plan.algo, g_lt_ws, G_LT_WS_BYTES, g_stream
    );
}

// Native Blackwell cuBLASLt FP8 E4M3 Tensor-Core GEMM:
// C[m, n] = (A_fp8[m, k] @ W_fp8[n, k]^T) * A_scale[m] * W_scale[n]
int cublaslt_gemm_fp8_nt(
    int m, int n, int k,
    const uint8_t* a_fp8, const float* a_scale,
    const uint8_t* w_fp8, const float* w_scale,
    void* c_out, int out_f32
) {
    ensure_lt_init();
    uint64_t key = ((uint64_t)(out_f32 ? 1 : 0) << 60) | ((uint64_t)m << 40) | ((uint64_t)n << 20) | (uint64_t)k;
    auto it = g_fp8_plan_cache.find(key);
    Fp4Plan plan;
    if (it != g_fp8_plan_cache.end()) {
        plan = it->second;
    } else {
        cudaDataType c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.cDesc, c_type, n, m, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_size = G_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;

        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale));
        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale, sizeof(a_scale));
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            g_lt, g_fp8_outer_op_desc, plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 1, &heur, &returned
        );
        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
            plan.use_outer_scale = true;
            plan.algo = heur.algo;
        } else {
            returned = 0;
            hs = cublasLtMatmulAlgoGetHeuristic(
                g_lt, g_fp8_op_desc, plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 1, &heur, &returned
            );
            if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
                cublasLtMatmulPreferenceDestroy(pref);
                cublasLtMatrixLayoutDestroy(plan.aDesc);
                cublasLtMatrixLayoutDestroy(plan.bDesc);
                cublasLtMatrixLayoutDestroy(plan.cDesc);
                return (hs != CUBLAS_STATUS_SUCCESS) ? (int)hs : -1;
            }
            plan.use_outer_scale = false;
            plan.algo = heur.algo;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        g_fp8_plan_cache[key] = plan;
    }

    float alpha = 1.0f, beta = 0.0f;
    if (plan.use_outer_scale) {
        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale));
        cublasLtMatmulDescSetAttribute(g_fp8_outer_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale, sizeof(a_scale));
        return (int)cublasLtMatmul(
            g_lt, g_fp8_outer_op_desc, &alpha,
            w_fp8, plan.aDesc, a_fp8, plan.bDesc, &beta,
            c_out, plan.cDesc, c_out, plan.cDesc,
            &plan.algo, g_lt_ws, G_LT_WS_BYTES, g_stream
        );
    } else {
        cublasStatus_t st = cublasLtMatmul(
            g_lt, g_fp8_op_desc, &alpha,
            w_fp8, plan.aDesc, a_fp8, plan.bDesc, &beta,
            c_out, plan.cDesc, c_out, plan.cDesc,
            &plan.algo, g_lt_ws, G_LT_WS_BYTES, g_stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        dim3 grid((n + 255) / 256, m);
        if (out_f32) {
            scale_outer_f32_kernel<<<grid, 256, 0, g_stream>>>((float*)c_out, a_scale, w_scale, m, n);
        } else {
            scale_outer_bf16_kernel<<<grid, 256, 0, g_stream>>>((__nv_bfloat16*)c_out, a_scale, w_scale, m, n);
        }
        return 0;
    }
}

// Raw FP8 E4M3 Tensor-Core GEMM WITHOUT outer scale epilogue (for fusing row_scale*col_scale into consumer kernel)
extern "C" int cublaslt_gemm_fp8_nt_noscale(
    int m, int n, int k,
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    void* c_out, int out_f32
) {
    ensure_lt_init();
    uint64_t key = (1ULL << 62) | ((uint64_t)(out_f32 ? 1 : 0) << 60) | ((uint64_t)m << 40) | ((uint64_t)n << 20) | (uint64_t)k;
    auto it = g_fp8_plan_cache.find(key);
    Fp4Plan plan;
    if (it != g_fp8_plan_cache.end()) {
        plan = it->second;
    } else {
        cudaDataType c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.cDesc, c_type, n, m, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_size = G_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            g_lt, g_fp8_op_desc, plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 1, &heur, &returned
        );
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.aDesc);
            cublasLtMatrixLayoutDestroy(plan.bDesc);
            cublasLtMatrixLayoutDestroy(plan.cDesc);
            return (hs != CUBLAS_STATUS_SUCCESS) ? (int)hs : -1;
        }
        plan.use_outer_scale = false;
        plan.algo = heur.algo;
        g_fp8_plan_cache[key] = plan;
    }
    float alpha = 1.0f, beta = 0.0f;
    return (int)cublasLtMatmul(
        g_lt, g_fp8_op_desc, &alpha,
        w_fp8, plan.aDesc, a_fp8, plan.bDesc, &beta,
        c_out, plan.cDesc, c_out, plan.cDesc,
        &plan.algo, g_lt_ws, G_LT_WS_BYTES, g_stream
    );
}

void launch_quantize_bf16_to_mxfp8_swizzle(
    const void* src_bf16, uint8_t* dst_fp8, uint8_t* dst_sc_swz, int rows, int K
) {
    int num_blks = K >> 5;
    int num_k_tiles = (num_blks + 3) >> 2;
    size_t sc_bytes = (size_t)((rows + 127) >> 7) * num_k_tiles * 512;
    if ((rows & 127) != 0) {
        cudaMemsetAsync(dst_sc_swz, 0, sc_bytes, g_stream);
    }
    dim3 grid((num_blks + 3) >> 2, rows);
    quantize_bf16_to_mxfp8_swizzle_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, dst_fp8, dst_sc_swz, rows, K
    );
}

int cublaslt_gemm_mxfp8_nt(
    int m, int n, int k,
    const uint8_t* a_fp8, const uint8_t* a_scale_swz,
    const uint8_t* w_fp8, const uint8_t* w_scale_swz,
    void* c_out, int out_f32
) {
    ensure_lt_init();
    uint64_t key = ((uint64_t)(out_f32 ? 1 : 0) << 60) | ((uint64_t)m << 40) | ((uint64_t)n << 20) | (uint64_t)k;
    auto it = g_mxfp8_plan_cache.find(key);
    Fp4Plan plan;
    if (it != g_mxfp8_plan_cache.end()) {
        plan = it->second;
    } else {
        cudaDataType c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.cDesc, c_type, n, m, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_size = G_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));
        cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_swz, sizeof(w_scale_swz));
        cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_swz, sizeof(a_scale_swz));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            g_lt, g_mxfp8_op_desc, plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 1, &heur, &returned
        );
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.aDesc);
            cublasLtMatrixLayoutDestroy(plan.bDesc);
            cublasLtMatrixLayoutDestroy(plan.cDesc);
            return (hs != CUBLAS_STATUS_SUCCESS) ? (int)hs : -1;
        }
        plan.use_outer_scale = false;
        plan.algo = heur.algo;
        g_mxfp8_plan_cache[key] = plan;
    }
    cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_swz, sizeof(w_scale_swz));
    cublasLtMatmulDescSetAttribute(g_mxfp8_op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_swz, sizeof(a_scale_swz));
    float alpha = 1.0f, beta = 0.0f;
    return (int)cublasLtMatmul(
        g_lt, g_mxfp8_op_desc, &alpha,
        w_fp8, plan.aDesc, a_fp8, plan.bDesc, &beta,
        c_out, plan.cDesc, c_out, plan.cDesc,
        &plan.algo, g_lt_ws, G_LT_WS_BYTES, g_stream
    );
}

static std::unordered_map<uint64_t, Fp4Plan> g_mxfp8_moe_plan_cache;

extern "C" int cublaslt_gemm_mxfp8_nt_stream(
    int m, int n, int k,
    const uint8_t* a_fp8, const uint8_t* a_scale_swz,
    const uint8_t* w_fp8, const uint8_t* w_scale_swz,
    void* c_out, int out_f32, int stream_idx
) {
    ensure_moe_streams_init();
    int s = stream_idx & (MOE_NUM_STREAMS - 1);
    uint64_t key = ((uint64_t)(out_f32 ? 1 : 0) << 60) | ((uint64_t)m << 40) | ((uint64_t)n << 20) | (uint64_t)k;
    auto it = g_mxfp8_moe_plan_cache.find(key);
    Fp4Plan plan;
    if (it != g_mxfp8_moe_plan_cache.end()) {
        plan = it->second;
    } else {
        cudaDataType c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        cublasLtMatrixLayoutCreate(&plan.aDesc, CUDA_R_8F_E4M3, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.bDesc, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.cDesc, c_type, n, m, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_size = MOE_STREAM_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));
        cublasLtMatmulDescSetAttribute(g_moe_mxfp8_descs[s], CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_swz, sizeof(w_scale_swz));
        cublasLtMatmulDescSetAttribute(g_moe_mxfp8_descs[s], CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_swz, sizeof(a_scale_swz));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            g_lt, g_moe_mxfp8_descs[s], plan.aDesc, plan.bDesc, plan.cDesc, plan.cDesc, pref, 1, &heur, &returned
        );
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.aDesc);
            cublasLtMatrixLayoutDestroy(plan.bDesc);
            cublasLtMatrixLayoutDestroy(plan.cDesc);
            return (hs != CUBLAS_STATUS_SUCCESS) ? (int)hs : -1;
        }
        plan.use_outer_scale = false;
        plan.algo = heur.algo;
        g_mxfp8_moe_plan_cache[key] = plan;
    }
    cublasLtMatmulDesc_t desc = g_moe_mxfp8_descs[s];
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_swz, sizeof(w_scale_swz));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_swz, sizeof(a_scale_swz));
    void* ws_ptr = (uint8_t*)g_lt_ws + (size_t)s * MOE_STREAM_WS_BYTES;
    float alpha = 1.0f, beta = 0.0f;
    return (int)cublasLtMatmul(
        g_lt, desc, &alpha,
        w_fp8, plan.aDesc, a_fp8, plan.bDesc, &beta,
        c_out, plan.cDesc, c_out, plan.cDesc,
        &plan.algo, ws_ptr, MOE_STREAM_WS_BYTES, g_moe_streams[s]
    );
}

void launch_scale_rows_bf16(void* data_bf16, const float* col_scale, const float* scalar_scale_dev, int M, int N) {
    (void)scalar_scale_dev;
    int n8 = N >> 3;
    dim3 grid((n8 + 255) / 256, M);
    scale_rows_bf16_kernel<<<grid, 256, 0, g_stream>>>(
        (__nv_bfloat16*)data_bf16, col_scale, M, N
    );
}

void launch_silu_mul_scaled_bf16(
    const void* gate, const void* up, void* out,
    const float* s2_gate_dev, const float* s2_up_dev, const float* act_s2_dev,
    int expert_idx, int n
) {
    silu_mul_scaled_bf16_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out,
        s2_gate_dev, s2_up_dev, act_s2_dev, expert_idx, n
    );
}

void launch_moe_gather_reduce_bf16(
    const void* moe_ed_all, const int32_t* inv_row, const int32_t* topk_idx,
    const float* topk_w, const float* s2_down_dev, void* out_bf16, int T, int H, int top_k
) {
    moe_gather_reduce_bf16_kernel<<<T, H >> 3, 0, g_stream>>>(
        (const __nv_bfloat16*)moe_ed_all, inv_row, topk_idx, topk_w,
        s2_down_dev, nullptr, nullptr, (__nv_bfloat16*)out_bf16, T, H, top_k
    );
}

void launch_moe_gather_reduce_add_shared_bf16(
    const void* moe_ed_all, const int32_t* inv_row, const int32_t* topk_idx,
    const float* topk_w, const float* s2_down_dev,
    const void* shared_out, const void* shared_logit,
    void* out_bf16, int T, int H, int top_k
) {
    moe_gather_reduce_bf16_kernel<<<T, H >> 3, 0, g_stream>>>(
        (const __nv_bfloat16*)moe_ed_all, inv_row, topk_idx, topk_w,
        s2_down_dev, (const __nv_bfloat16*)shared_out, (const __nv_bfloat16*)shared_logit,
        (__nv_bfloat16*)out_bf16, T, H, top_k
    );
}

void launch_moe_scatter_add_f32_scaled(
    const void* src_bf16, const int32_t* token_indices, const float* weights,
    const float* s2_down_dev, const float* act_s2_dev, int expert_idx,
    float* dst_f32, int count, int H
) {
    dim3 grid(((H >> 3) + 255) / 256, count);
    moe_scatter_add_f32_scaled_kernel<<<grid, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, token_indices, weights,
        s2_down_dev, act_s2_dev, expert_idx, dst_f32, count, H
    );
}


} // extern "C"

int cublas_gemm_bf16_nt(
    void* handle, int m, int n, int k,
    const void* a, const void* b, void* c, int out_f32
) {
    cublasHandle_t h = (cublasHandle_t)handle;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cudaDataType c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    return (int)cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n, m, k,
        &alpha, b, CUDA_R_16BF, k,
        a, CUDA_R_16BF, k,
        &beta, c, c_type, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}


} // extern "C"

// Fast 128-bit vectorized BF16 GEMV for M=1 (replaces ~200 tiny cuBLAS calls/token!)
template<int WARPS_PER_BLOCK>
__global__ void bf16_gemv_nt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ y,
    int N, int K, int out_f32
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (row >= N) return;

    int k_vec = K >> 3; // 8 BF16 elements per uint4
    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int c = lane; c < k_vec; c += 32) {
        uint4 wv;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(&w_vec[c]));
        uint4 xv = __ldg(&x_vec[c]);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(w2[j]);
            float2 xf = __bfloat1622float2(x2[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (out_f32) {
            ((float*)y)[row] = acc;
        } else {
            ((__nv_bfloat16*)y)[row] = __float2bfloat16(acc);
        }
    }
}

extern "C" void launch_bf16_gemv_nt(const void* x_bf16, const void* w_bf16, void* y, int N, int K, int out_f32) {
    if (N <= 8) {
        bf16_gemv_nt_kernel<1><<<N, 32, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)w_bf16, y, N, K, out_f32);
    } else if (N <= 64) {
        bf16_gemv_nt_kernel<2><<<(N + 1) / 2, 64, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)w_bf16, y, N, K, out_f32);
    } else if (N <= 768) {
        bf16_gemv_nt_kernel<4><<<(N + 3) / 4, 128, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)w_bf16, y, N, K, out_f32);
    } else {
        bf16_gemv_nt_kernel<8><<<(N + 7) / 8, 256, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)w_bf16, y, N, K, out_f32);
    }
}

template<int WARPS_PER_BLOCK, int M_VAL>
__global__ void bf16_gemm_small_m_nt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ y,
    int N, int K, int out_f32
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (row >= N) return;

    int k_vec = K >> 3;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int c = lane; c < k_vec; c += 32) {
        uint4 wv = ldcs_u4(&w_vec[c]);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(&reinterpret_cast<const uint4*>(x + (size_t)m * K)[c]);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                acc[m] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float val = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            size_t out_idx = (size_t)m * N + row;
            if (out_f32) ((float*)y)[out_idx] = val;
            else ((__nv_bfloat16*)y)[out_idx] = __float2bfloat16(val);
        }
    }
}

extern "C" void launch_bf16_gemm_small_m_nt(const void* x_bf16, const void* w_bf16, void* y, int M, int N, int K, int out_f32) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* w = (const __nv_bfloat16*)w_bf16;
#define DISPATCH_BF16_SM(M_VAL) \
    if (N <= 8) { bf16_gemm_small_m_nt_kernel<1, M_VAL><<<N, 32, 0, g_stream>>>(x, w, y, N, K, out_f32); } \
    else if (N <= 64) { bf16_gemm_small_m_nt_kernel<2, M_VAL><<<(N + 1) / 2, 64, 0, g_stream>>>(x, w, y, N, K, out_f32); } \
    else if (N <= 768) { bf16_gemm_small_m_nt_kernel<4, M_VAL><<<(N + 3) / 4, 128, 0, g_stream>>>(x, w, y, N, K, out_f32); } \
    else { bf16_gemm_small_m_nt_kernel<8, M_VAL><<<(N + 7) / 8, 256, 0, g_stream>>>(x, w, y, N, K, out_f32); }
    switch (M) {
        case 2: DISPATCH_BF16_SM(2); break;
        case 3: DISPATCH_BF16_SM(3); break;
        case 4: DISPATCH_BF16_SM(4); break;
        case 5: DISPATCH_BF16_SM(5); break;
        case 6: DISPATCH_BF16_SM(6); break;
        case 7: DISPATCH_BF16_SM(7); break;
        case 8: DISPATCH_BF16_SM(8); break;
        case 9: DISPATCH_BF16_SM(9); break;
        case 10: DISPATCH_BF16_SM(10); break;
        case 11: DISPATCH_BF16_SM(11); break;
        case 12: DISPATCH_BF16_SM(12); break;
        case 13: DISPATCH_BF16_SM(13); break;
        case 14: DISPATCH_BF16_SM(14); break;
        case 15: DISPATCH_BF16_SM(15); break;
        case 16: DISPATCH_BF16_SM(16); break;
        default: launch_bf16_gemv_nt(x_bf16, w_bf16, y, N, K, out_f32); break;
    }
#undef DISPATCH_BF16_SM
}

// ============================================================================
// 2. Row-wise FP8 E4M3FN Quantize, Dequantize & Vectorized GEMV (T=1 Decode)
// ============================================================================

__global__ void quantize_bf16_to_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int N, int K
) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* srow = src + (size_t)row * K;
    uint8_t* drow = dst_fp8 + (size_t)row * K;

    float local_max = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(srow[i])));
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();

    float scale = fmaxf(smem[0] / 448.0f, 1e-12f);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) dst_scale[row] = scale;

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        __nv_fp8_e4m3 q(__bfloat162float(srow[i]) * inv_scale);
        drow[i] = q.__x;
    }
}

__global__ void dequant_fp8_to_bf16_rowwise_kernel(
    const uint8_t* __restrict__ src_fp8,
    const float* __restrict__ src_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int N, int K
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_vec = ((size_t)N * K) >> 2;
    if (idx >= total_vec) return;
    size_t elem = idx << 2;
    int row = (int)(elem / K);
    float sc = src_scale[row];
    uint32_t packed = reinterpret_cast<const uint32_t*>(src_fp8)[idx];
    float f0, f1, f2, f3;
    unpack_fp8_u32(packed, f0, f1, f2, f3);
    reinterpret_cast<uint2*>(dst_bf16)[idx] = pack_bf16_u2(f0 * sc, f1 * sc, f2 * sc, f3 * sc);
}

template<int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32, 4) fp8_gemv_nt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    void* __restrict__ y,
    int N, int K, int out_f32
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    int k_chunks = K >> 4; // 16 elements per uint4 of FP8

    float acc = 0.0f;
    for (int c = lane; c < k_chunks; c += 32) {
        uint4 wv = ldcs_u4(&w_vec[c]);
        uint4 xv0 = __ldg(&x_vec[c * 2 + 0]);
        uint4 xv1 = __ldg(&x_vec[c * 2 + 1]);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint2* x2_0 = reinterpret_cast<const uint2*>(&xv0);
        const uint2* x2_1 = reinterpret_cast<const uint2*>(&xv1);

        float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
        unpack_fp8_u32(w32[0], wf0, wf1, wf2, wf3);
        unpack_bf16_u2(x2_0[0], xf0, xf1, xf2, xf3);
        acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));

        unpack_fp8_u32(w32[1], wf0, wf1, wf2, wf3);
        unpack_bf16_u2(x2_0[1], xf0, xf1, xf2, xf3);
        acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));

        unpack_fp8_u32(w32[2], wf0, wf1, wf2, wf3);
        unpack_bf16_u2(x2_1[0], xf0, xf1, xf2, xf3);
        acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));

        unpack_fp8_u32(w32[3], wf0, wf1, wf2, wf3);
        unpack_bf16_u2(x2_1[1], xf0, xf1, xf2, xf3);
        acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
    }
    acc = warp_reduce_sum(acc) * __ldg(&W_scale[row]);
    if (lane == 0) {
        if (out_f32) {
            ((float*)y)[row] = acc;
        } else {
            ((__nv_bfloat16*)y)[row] = __float2bfloat16(acc);
        }
    }
}

// Fused small-M (2..=8) FP8 E4M3FN row-wise GEMM: reads W_fp8 ONCE for all M tokens (zero BF16 DRAM dequant!)
template<int WARPS_PER_BLOCK, int M_VAL>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32, 2) fp8_gemm_small_m_nt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    void* __restrict__ y,
    int N, int K, int out_f32
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K);
    int k_chunks = K >> 4; // 16 elements per uint4 of FP8

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int c = lane; c < k_chunks; c += 32) {
        uint4 wv = ldcs_u4(&w_vec[c]);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        float wf[16];
        unpack_fp8_u32(w32[0], wf[0], wf[1], wf[2], wf[3]);
        unpack_fp8_u32(w32[1], wf[4], wf[5], wf[6], wf[7]);
        unpack_fp8_u32(w32[2], wf[8], wf[9], wf[10], wf[11]);
        unpack_fp8_u32(w32[3], wf[12], wf[13], wf[14], wf[15]);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * K);
            uint4 xv0 = __ldg(&x_vec[c * 2 + 0]);
            uint4 xv1 = __ldg(&x_vec[c * 2 + 1]);
            const uint2* x2_0 = reinterpret_cast<const uint2*>(&xv0);
            const uint2* x2_1 = reinterpret_cast<const uint2*>(&xv1);
            float xf0, xf1, xf2, xf3;
            unpack_bf16_u2(x2_0[0], xf0, xf1, xf2, xf3);
            acc[m] = fmaf(wf[0], xf0, fmaf(wf[1], xf1, fmaf(wf[2], xf2, fmaf(wf[3], xf3, acc[m]))));
            unpack_bf16_u2(x2_0[1], xf0, xf1, xf2, xf3);
            acc[m] = fmaf(wf[4], xf0, fmaf(wf[5], xf1, fmaf(wf[6], xf2, fmaf(wf[7], xf3, acc[m]))));
            unpack_bf16_u2(x2_1[0], xf0, xf1, xf2, xf3);
            acc[m] = fmaf(wf[8], xf0, fmaf(wf[9], xf1, fmaf(wf[10], xf2, fmaf(wf[11], xf3, acc[m]))));
            unpack_bf16_u2(x2_1[1], xf0, xf1, xf2, xf3);
            acc[m] = fmaf(wf[12], xf0, fmaf(wf[13], xf1, fmaf(wf[14], xf2, fmaf(wf[15], xf3, acc[m]))));
        }
    }
    float sc = W_scale[row];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float val = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            size_t out_idx = (size_t)m * N + row;
            if (out_f32) {
                ((float*)y)[out_idx] = val;
            } else {
                ((__nv_bfloat16*)y)[out_idx] = __float2bfloat16(val);
            }
        }
    }
}

// ============================================================================
// 2-Bit (Group-64 Symmetric) + Exact BF16 Rescore LM-Head
// Pass 1 screens all 248K rows in ~0.52 ms (143 MB), Pass 2 rescores Top-1024 +
// 40 control tokens in exact BF16 in ~0.016 ms -> 2x faster than NVFP4, exact BF16!
// ============================================================================
__global__ void quantize_bf16_to_q2_group64_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_q2,
    __nv_bfloat16* __restrict__ dst_scale,
    int N, int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int num_groups = K >> 6; // K / 64 (32 for K=2048)
    int half_warp_id = threadIdx.x >> 4; // 0..15 (16 half-warps per 256-thread block)
    int lane = threadIdx.x & 15;         // 0..15 -> 4 consecutive elements per lane

    const __nv_bfloat16* row_in = src_bf16 + (size_t)row * K;
    uint8_t* row_q2 = dst_q2 + (size_t)row * (K >> 2);
    __nv_bfloat16* row_sc = dst_scale + (size_t)row * num_groups;

    for (int g = half_warp_id; g < num_groups; g += 16) {
        const uint2* p = reinterpret_cast<const uint2*>(row_in + g * 64 + lane * 4);
        float v0, v1, v2, v3;
        unpack_bf16_u2(p[0], v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 16));
        }
        float sc = amax / 1.5f;
        float inv = (sc > 1e-8f) ? (1.0f / sc) : 0.0f;
        auto q2 = [&](float v) -> uint32_t {
            float u = v * inv + 1.5f;
            int q = __float2int_rn(fminf(fmaxf(u, 0.0f), 3.0f));
            return (uint32_t)q;
        };
        uint32_t packed = q2(v0) | (q2(v1) << 2) | (q2(v2) << 4) | (q2(v3) << 6);
        row_q2[g * 16 + lane] = (uint8_t)packed;
        if (lane == 0) {
            row_sc[g] = __float2bfloat16(sc);
        }
    }
}

// Pass 1: 512 blocks x 8 warps. Each lane 0..31 owns 1 group of 64 elements (K=2048 -> 1 uint4 load!).
// Writes (q2_logit - 1000.0f) to y and records top-2 candidate IDs per block into cand_ids[m * 1024 + blk*2 + {0,1}].
__device__ __forceinline__ float2 unpack_q2_pair_f32(uint32_t nib) {
    float w0 = (float)(nib & 3u) - 1.5f;
    float w1 = (float)((nib >> 2) & 3u) - 1.5f;
    return make_float2(w0, w1);
}

template<int M_VAL>
__global__ void __launch_bounds__(256, 2) q2_lmhead_screen_k2048_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M_VAL, 2048]
    const uint8_t* __restrict__ W_q2,         // [N, 512]
    const __nv_bfloat16* __restrict__ W_sc,   // [N, 32]
    float* __restrict__ y,                    // [M_VAL, N]
    int32_t* __restrict__ cand_ids,           // [M_VAL, 1024]
    int N
) {
    constexpr int NUM_BLOCKS = 512;
    constexpr int WARPS = 8;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31; // group g = 0..31 (64 elements = 32 bf16x2 pairs per lane)

    // Preload x TRANSPOSED as s_x[M_VAL][32][32] (j in 0..31, lane in 0..31) so that
    // lane=0..31 reading s_x[m][j][lane] has ZERO shared-memory bank conflicts!
    __shared__ __nv_bfloat162 s_x[M_VAL][32][32];
    // Per-warp top-2 tracked in smem (only lane==0 touches these; avoids burning 4*M_VAL regs on all 32 lanes!)
    __shared__ float s_bv0[WARPS][M_VAL];
    __shared__ float s_bv1[WARPS][M_VAL];
    __shared__ int32_t s_bi0[WARPS][M_VAL];
    __shared__ int32_t s_bi1[WARPS][M_VAL];
    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        constexpr int TOTAL_PAIRS = M_VAL * 1024;
        for (int idx = threadIdx.x; idx < TOTAL_PAIRS; idx += blockDim.x) {
            int m = idx >> 10;
            int rem = idx & 1023;
            int g = rem >> 5;  // lane 0..31
            int j = rem & 31;  // pair 0..31 within lane's 64 elements
            s_x[m][j][g] = x2[idx];
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                s_bv0[wid][m] = -1e30f; s_bv1[wid][m] = -1e30f;
                s_bi0[wid][m] = 0;      s_bi1[wid][m] = 0;
            }
        }
    }
    __syncthreads();

    for (int row = blockIdx.x * WARPS + wid; row < N; row += NUM_BLOCKS * WARPS) {
        // 1 coalesced 128-bit load per lane = 64 2-bit weights!
        uint4 qv = reinterpret_cast<const uint4*>(W_q2 + (size_t)row * 512)[lane];
        float sc = __bfloat162float(W_sc[(size_t)row * 32 + lane]);

        float acc[M_VAL];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            acc[m] = 0.0f;
        }

        // Keep w and j rolled so ptxas doesn't hoist 32*M_VAL s_x loads into 255+ regs & spill to lmem!
        #pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            uint32_t bits = (w == 0) ? qv.x : (w == 1) ? qv.y : (w == 2) ? qv.z : qv.w;
            int jj_base = w * 8;
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                float2 wf = unpack_q2_pair_f32(bits);
                bits >>= 4;
                int jj = jj_base + j;
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    float2 xf = __bfloat1622float2(s_x[m][jj][lane]);
                    acc[m] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[m]));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float val = warp_reduce_sum(acc[m] * sc);
            if (lane == 0) {
                y[(size_t)m * N + row] = val - 1000.0f;
                float bv0 = s_bv0[wid][m];
                if (val > bv0) {
                    s_bv1[wid][m] = bv0; s_bi1[wid][m] = s_bi0[wid][m];
                    s_bv0[wid][m] = val; s_bi0[wid][m] = row;
                } else if (val > s_bv1[wid][m]) {
                    s_bv1[wid][m] = val; s_bi1[wid][m] = row;
                }
            }
        }
    }

    __syncthreads();
    // Merge top-2 across the 8 warps in parallel (1 thread per m in 0..M_VAL-1)
    if (threadIdx.x < M_VAL) {
        int m = threadIdx.x;
        float bv0 = -1e30f, bv1 = -1e30f;
        int32_t bi0 = 0, bi1 = 0;
        for (int w = 0; w < WARPS; ++w) {
            float v0 = s_bv0[w][m]; int32_t i0 = s_bi0[w][m];
            if (v0 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v0; bi0 = i0; }
            else if (v0 > bv1) { bv1 = v0; bi1 = i0; }
            float v1 = s_bv1[w][m]; int32_t i1 = s_bi1[w][m];
            if (v1 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v1; bi0 = i1; }
            else if (v1 > bv1) { bv1 = v1; bi1 = i1; }
        }
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 0] = bi0;
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 1] = bi1;
    }
}

// Pass 1 (K=2560): 512 blocks x 8 warps. 40 groups of 64 elements (lanes 0..31 load groups 0..31, lanes 0..7 also load groups 32..39).
template<int M_VAL>
__global__ void __launch_bounds__(256, 2) q2_lmhead_screen_k2560_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M_VAL, 2560]
    const uint8_t* __restrict__ W_q2,         // [N, 640]
    const __nv_bfloat16* __restrict__ W_sc,   // [N, 40]
    float* __restrict__ y,                    // [M_VAL, N]
    int32_t* __restrict__ cand_ids,           // [M_VAL, 1024]
    int N
) {
    constexpr int NUM_BLOCKS = 512;
    constexpr int WARPS = 8;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Transposed s_x[M_VAL][32][40]: j in 0..31, g in 0..39 (M=8 -> 40,960 B <= 48 KB SMEM)
    __shared__ __nv_bfloat162 s_x[M_VAL][32][40];
    __shared__ float s_bv0[WARPS][M_VAL];
    __shared__ float s_bv1[WARPS][M_VAL];
    __shared__ int32_t s_bi0[WARPS][M_VAL];
    __shared__ int32_t s_bi1[WARPS][M_VAL];
    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        constexpr int TOTAL_PAIRS = M_VAL * 1280;
        for (int idx = threadIdx.x; idx < TOTAL_PAIRS; idx += blockDim.x) {
            int m = idx / 1280;
            int rem = idx - m * 1280;
            int g = rem >> 5;  // 0..39
            int j = rem & 31;  // 0..31
            s_x[m][j][g] = x2[idx];
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                s_bv0[wid][m] = -1e30f; s_bv1[wid][m] = -1e30f;
                s_bi0[wid][m] = 0;      s_bi1[wid][m] = 0;
            }
        }
    }
    __syncthreads();

    for (int row = blockIdx.x * WARPS + wid; row < N; row += NUM_BLOCKS * WARPS) {
        // 640 bytes/row = 160 uint32_t = 5 coalesced 128B warp loads (32 lanes x 5 iters, ZERO idle lanes!)
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(W_q2 + (size_t)row * 640);
        const __nv_bfloat16* sc_row = W_sc + (size_t)row * 40;

        float acc[M_VAL];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

        #pragma unroll 1
        for (int w = 0; w < 5; ++w) {
            int u_idx = w * 32 + lane; // 0..159
            int g = u_idx >> 2;        // 0..39 (group of 64)
            int jj_base = (u_idx & 3) << 3; // 0, 8, 16, 24
            uint32_t bits = w_u32[u_idx];
            float sc = __bfloat162float(sc_row[g]);

            float dot[M_VAL];
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) dot[m] = 0.0f;

            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                float2 wf = unpack_q2_pair_f32(bits);
                bits >>= 4;
                int jj = jj_base + j;
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    float2 xf = __bfloat1622float2(s_x[m][jj][g]);
                    dot[m] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, dot[m]));
                }
            }
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) acc[m] = fmaf(dot[m], sc, acc[m]);
        }

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float val = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                y[(size_t)m * N + row] = val - 1000.0f;
                float bv0 = s_bv0[wid][m];
                if (val > bv0) {
                    s_bv1[wid][m] = bv0; s_bi1[wid][m] = s_bi0[wid][m];
                    s_bv0[wid][m] = val; s_bi0[wid][m] = row;
                } else if (val > s_bv1[wid][m]) {
                    s_bv1[wid][m] = val; s_bi1[wid][m] = row;
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x < M_VAL) {
        int m = threadIdx.x;
        float bv0 = -1e30f, bv1 = -1e30f;
        int32_t bi0 = 0, bi1 = 0;
        for (int w = 0; w < WARPS; ++w) {
            float v0 = s_bv0[w][m]; int32_t i0 = s_bi0[w][m];
            if (v0 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v0; bi0 = i0; }
            else if (v0 > bv1) { bv1 = v0; bi1 = i0; }
            float v1 = s_bv1[w][m]; int32_t i1 = s_bi1[w][m];
            if (v1 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v1; bi0 = i1; }
            else if (v1 > bv1) { bv1 = v1; bi1 = i1; }
        }
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 0] = bi0;
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 1] = bi1;
    }
}

// Q2 LM-head screening for K=3072 (NemoChonk-Nano-95B / Mistral 5): 768 bytes/row = 192 uint32 = 6 coalesced 128B warp loads
template<int M_VAL>
__global__ void __launch_bounds__(256, 2) q2_lmhead_screen_k3072_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M_VAL, 3072]
    const uint8_t* __restrict__ W_q2,         // [N, 768]
    const __nv_bfloat16* __restrict__ W_sc,   // [N, 48]
    float* __restrict__ y,                    // [M_VAL, N]
    int32_t* __restrict__ cand_ids,           // [M_VAL, 1024]
    int N
) {
    constexpr int NUM_BLOCKS = 512;
    constexpr int WARPS = 8;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Transposed s_x[M_VAL][32][48]: j in 0..31, g in 0..47 (M=4 -> 24,576 B <= 48 KB SMEM)
    __shared__ __nv_bfloat162 s_x[M_VAL][32][48];
    __shared__ float s_bv0[WARPS][M_VAL];
    __shared__ float s_bv1[WARPS][M_VAL];
    __shared__ int32_t s_bi0[WARPS][M_VAL];
    __shared__ int32_t s_bi1[WARPS][M_VAL];
    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        constexpr int TOTAL_PAIRS = M_VAL * 1536;
        for (int idx = threadIdx.x; idx < TOTAL_PAIRS; idx += blockDim.x) {
            int m = idx / 1536;
            int rem = idx - m * 1536;
            int g = rem >> 5;  // 0..47
            int j = rem & 31;  // 0..31
            s_x[m][j][g] = x2[idx];
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                s_bv0[wid][m] = -1e30f; s_bv1[wid][m] = -1e30f;
                s_bi0[wid][m] = 0;      s_bi1[wid][m] = 0;
            }
        }
    }
    __syncthreads();

    for (int row = blockIdx.x * WARPS + wid; row < N; row += NUM_BLOCKS * WARPS) {
        // 768 bytes/row = 192 uint32_t = 6 coalesced 128B warp loads (32 lanes x 6 iters, ZERO idle lanes!)
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(W_q2 + (size_t)row * 768);
        const __nv_bfloat16* sc_row = W_sc + (size_t)row * 48;

        float acc[M_VAL];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

        #pragma unroll 1
        for (int w = 0; w < 6; ++w) {
            int u_idx = w * 32 + lane; // 0..191
            int g = u_idx >> 2;        // 0..47 (group of 64)
            int jj_base = (u_idx & 3) << 3; // 0, 8, 16, 24
            uint32_t bits = w_u32[u_idx];
            float sc = __bfloat162float(sc_row[g]);

            float dot[M_VAL];
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) dot[m] = 0.0f;

            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                float2 wf = unpack_q2_pair_f32(bits);
                bits >>= 4;
                int jj = jj_base + j;
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    float2 xf = __bfloat1622float2(s_x[m][jj][g]);
                    dot[m] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, dot[m]));
                }
            }
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) acc[m] = fmaf(dot[m], sc, acc[m]);
        }

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float val = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                y[(size_t)m * N + row] = val - 1000.0f;
                float bv0 = s_bv0[wid][m];
                if (val > bv0) {
                    s_bv1[wid][m] = bv0; s_bi1[wid][m] = s_bi0[wid][m];
                    s_bv0[wid][m] = val; s_bi0[wid][m] = row;
                } else if (val > s_bv1[wid][m]) {
                    s_bv1[wid][m] = val; s_bi1[wid][m] = row;
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x < M_VAL) {
        int m = threadIdx.x;
        float bv0 = -1e30f, bv1 = -1e30f;
        int32_t bi0 = 0, bi1 = 0;
        for (int w = 0; w < WARPS; ++w) {
            float v0 = s_bv0[w][m]; int32_t i0 = s_bi0[w][m];
            if (v0 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v0; bi0 = i0; }
            else if (v0 > bv1) { bv1 = v0; bi1 = i0; }
            float v1 = s_bv1[w][m]; int32_t i1 = s_bi1[w][m];
            if (v1 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v1; bi0 = i1; }
            else if (v1 > bv1) { bv1 = v1; bi1 = i1; }
        }
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 0] = bi0;
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 1] = bi1;
    }
}

// Pass 2: Rescore 1024 screened candidates + 40 control tokens in exact BF16!
template<int M_VAL, int K_DIM = 2048, int CTRL_START = 248040>
__global__ void bf16_lmhead_rescore_k2048_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M_VAL, K_DIM]
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K_DIM]
    const int32_t* __restrict__ cand_ids,     // [M_VAL, 1024]
    float* __restrict__ y,                    // [M_VAL, N]
    int N
) {
    constexpr int NUM_CANDS = 1024;
    constexpr int NUM_CTRL = 40;
    constexpr int TOTAL = NUM_CANDS + NUM_CTRL; // 1064
    constexpr int K_VEC = K_DIM >> 3;           // 256 for K=2048, 320 for K=2560, 384 for K=3072

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cidx = blockIdx.x * 8 + wid;
    if (cidx >= TOTAL) return;

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        int32_t row = (cidx < NUM_CANDS) ? cand_ids[(size_t)m * NUM_CANDS + cidx] : (CTRL_START + (cidx - NUM_CANDS));
        if (row < 0 || row >= N) continue;
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * K_DIM);
        const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * K_DIM);
        float acc = 0.0f;
        #pragma unroll
        for (int c = lane; c < K_VEC; c += 32) {
            uint4 wv = w_vec[c];
            uint4 xv = x_vec[c];
            const uint2* w2 = reinterpret_cast<const uint2*>(&wv);
            const uint2* x2 = reinterpret_cast<const uint2*>(&xv);
            float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
            unpack_bf16_u2(w2[0], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[0], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
            unpack_bf16_u2(w2[1], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[1], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            y[(size_t)m * N + row] = acc;
        }
    }
}

__device__ __forceinline__ uint8_t float_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t mag;
    if (a < 0.25f) mag = 0u;       // 0.0
    else if (a < 0.75f) mag = 1u;  // 0.5
    else if (a < 1.25f) mag = 2u;  // 1.0
    else if (a < 1.75f) mag = 3u;  // 1.5
    else if (a < 2.5f)  mag = 4u;  // 2.0
    else if (a < 3.5f)  mag = 5u;  // 3.0
    else if (a < 5.0f)  mag = 6u;  // 4.0
    else                mag = 7u;  // 6.0
    return sign | mag;
}

__global__ void quantize_bf16_to_nvfp4_group16_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scale_fp8,
    float* __restrict__ dst_row_scale,
    int N, int K
) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* srow = src + (size_t)row * K;

    float rmax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        rmax = fmaxf(rmax, fabsf(__bfloat162float(srow[i])));
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    rmax = warp_reduce_max(rmax);
    if (lane == 0) smem[wid] = rmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();

    float row_scale = fmaxf(smem[0] / (6.0f * 448.0f), 1e-12f);
    if (threadIdx.x == 0) dst_row_scale[row] = row_scale;

    int num_blks = K >> 4;
    uint8_t* d_fp4 = dst_fp4 + (size_t)row * (K >> 1);
    uint8_t* d_sc = dst_scale_fp8 + (size_t)row * num_blks;

    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        float vals[16];
        float bmax = 0.0f;
        int base = b << 4;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = __bfloat162float(srow[base + j]);
            vals[j] = v;
            bmax = fmaxf(bmax, fabsf(v));
        }
        float raw_sc = fmaxf(bmax / (6.0f * row_scale), 1e-12f);
        __nv_fp8_e4m3 qsc(raw_sc);
        d_sc[b] = qsc.__x;
        float eff_sc = (float)qsc * row_scale;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

        uint8_t* out_b = d_fp4 + (b << 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
            uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
            out_b[j] = lo | (hi << 4);
        }
    }
}

__global__ void dequant_nvfp4_group16_to_bf16_kernel(
    const uint8_t* __restrict__ src_fp4,
    const uint8_t* __restrict__ src_scale_fp8,
    const float* __restrict__ src_row_scale,
    __nv_bfloat162* __restrict__ dst_bf162,
    int N, int K
) {
    size_t half_K = (size_t)(K >> 1);
    size_t total = (size_t)N * half_K;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = (int)(idx / half_K);
    int byte_c = (int)(idx % half_K);
    int blk_c = byte_c >> 3;
    int num_blks = K >> 4;
    float sc = fp8_e4m3_to_f32(src_scale_fp8[(size_t)r * num_blks + blk_c]) * src_row_scale[r];
    float2 v = fp4x2_to_float2(src_fp4[idx]);
    dst_bf162[idx] = __floats2bfloat162_rn(v.x * sc, v.y * sc);
}

template<int WARPS_PER_BLOCK>
__global__ void nvfp4_gemv_nt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale_fp8,
    const float* __restrict__ W_row_scale,
    void* __restrict__ y,
    int N, int K, int out_f32
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (row >= N) return;

    int num_blks = K >> 4;
    int num_pairs = num_blks >> 1; // 32 FP4 weights = 16 bytes (uint4) + 2 FP8 scales (uint16_t)
    const uint4* w_pairs = reinterpret_cast<const uint4*>(W_fp4 + (size_t)row * (K >> 1));
    const uint16_t* s_pairs = reinterpret_cast<const uint16_t*>(W_scale_fp8 + (size_t)row * num_blks);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int p = lane; p < num_pairs; p += 32) {
        uint4 wv = w_pairs[p];
        uint16_t sp = s_pairs[p];
        float sc0 = fp8_e4m3_to_f32((uint8_t)(sp & 0xFF));
        float sc1 = fp8_e4m3_to_f32((uint8_t)(sp >> 8));
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&wv);

        uint4 xv0 = x_vec[p * 4 + 0];
        uint4 xv1 = x_vec[p * 4 + 1];
        const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float dot0 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2_0[j]);
            float2 wf = fp4x2_to_float2(bytes[j]);
            dot0 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, dot0));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2_1[j]);
            float2 wf = fp4x2_to_float2(bytes[j + 4]);
            dot0 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, dot0));
        }
        acc = fmaf(dot0, sc0, acc);

        uint4 xv2 = x_vec[p * 4 + 2];
        uint4 xv3 = x_vec[p * 4 + 3];
        const __nv_bfloat162* x2_2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* x2_3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
        float dot1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2_2[j]);
            float2 wf = fp4x2_to_float2(bytes[j + 8]);
            dot1 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, dot1));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2_3[j]);
            float2 wf = fp4x2_to_float2(bytes[j + 12]);
            dot1 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, dot1));
        }
        acc = fmaf(dot1, sc1, acc);
    }

    acc = warp_reduce_sum(acc) * W_row_scale[row];
    if (lane == 0) {
        if (out_f32) {
            ((float*)y)[row] = acc;
        } else {
            ((__nv_bfloat16*)y)[row] = __float2bfloat16(acc);
        }
    }
}

// Batched Small-M NVFP4 GEMM (2 <= M <= 8): compile-time M_STATIC (zero local-mem spills!),
// shared-memory tiled X (shared across all warps in block), and half-width register blocking!
template<int WARPS_PER_BLOCK, int M_STATIC>
__global__ void nvfp4_gemm_small_m_nt_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_scale_fp8,
    const float* __restrict__ W_row_scale,
    void* __restrict__ y,                // [M, N]
    int N, int K, int out_f32
) {
    // Zero-SMEM, zero-barrier L1-cached x path: x (4-32 KB) stays hot in L1/L2 cache,
    // avoiding 6-12 __syncthreads() per kernel and maximizing SM occupancy!
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (row >= N) return;

    int num_blks = K >> 4;
    int num_pairs = num_blks >> 1; // 32 FP4 weights = 16 bytes (uint4) + 2 FP8 scales (uint16_t)
    const uint4* w_pairs = reinterpret_cast<const uint4*>(W_fp4 + (size_t)row * (K >> 1));
    const uint16_t* s_pairs = reinterpret_cast<const uint16_t*>(W_scale_fp8 + (size_t)row * num_blks);
    int k_u4 = K >> 3;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int p = lane; p < num_pairs; p += 32) {
        uint4 wv = ldcs_u4(w_pairs + p);
        uint16_t sp = s_pairs[p];
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&wv);

        // First 16 weights (sc0)
        float sc0 = fp8_e4m3_to_f32((uint8_t)(sp & 0xFF));
        float2 wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = fp4x2_to_float2(bytes[j]);

        int px = p << 2;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x) + (size_t)m * k_u4;
            uint4 xv0 = __ldg(xm + px + 0);
            uint4 xv1 = __ldg(xm + px + 1);
            const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float dot0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2_0[j]);
                dot0 = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, dot0));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2_1[j]);
                dot0 = fmaf(wf[j + 4].x, xf.x, fmaf(wf[j + 4].y, xf.y, dot0));
            }
            acc[m] = fmaf(dot0, sc0, acc[m]);
        }

        // Second 16 weights (sc1) — reuses wf[8] registers!
        float sc1 = fp8_e4m3_to_f32((uint8_t)(sp >> 8));
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = fp4x2_to_float2(bytes[j + 8]);

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x) + (size_t)m * k_u4;
            uint4 xv2 = __ldg(xm + px + 2);
            uint4 xv3 = __ldg(xm + px + 3);
            const __nv_bfloat162* x2_2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const __nv_bfloat162* x2_3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            float dot1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2_2[j]);
                dot1 = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, dot1));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2_3[j]);
                dot1 = fmaf(wf[j + 4].x, xf.x, fmaf(wf[j + 4].y, xf.y, dot1));
            }
            acc[m] = fmaf(dot1, sc1, acc[m]);
        }
    }

    float rsc = W_row_scale[row];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float val = warp_reduce_sum(acc[m]) * rsc;
        if (lane == 0) {
            if (out_f32) {
                ((float*)y)[(size_t)m * N + row] = val;
            } else {
                ((__nv_bfloat16*)y)[(size_t)m * N + row] = __float2bfloat16(val);
            }
        }
    }
}

// ============================================================================
// 3. Embeddings & 4-Stream Hyper-Connections (1+w Group RMSNorm)
// ============================================================================

__global__ void embed_repeat4_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_weight,
    __nv_bfloat16* __restrict__ out_hyper,
    int H
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int tok = token_ids[t];
    const __nv_bfloat16* src = embed_weight + (size_t)tok * H;
    __nv_bfloat16* dst = out_hyper + (size_t)t * (4 * H);
    for (int i = tid; i < H; i += blockDim.x) {
        __nv_bfloat16 v = src[i];
        dst[0 * H + i] = v;
        dst[1 * H + i] = v;
        dst[2 * H + i] = v;
        dst[3 * H + i] = v;
    }
}

// Fused vectorized Group RMSNorm (1+w, group_size=2048, 4 groups=8192) + NVFP4 Quantize!
// Fused HC inject + Group-RMSNorm (1+w) + NVFP4 quantize for H=2048 (4 streams).
// Reads hyper ONCE, updates hyper in-place with 2*sigmoid(inj_pre*0.25)*block_out,
// writes out_bf16 + dst_fp4 + dst_scale_swz in a single pass!
__global__ void hc_inject_and_group_rmsnorm_1pw_and_quantize_nvfp4_bf16_kernel(
    __nv_bfloat16* __restrict__ hyper,         // [T, 8192] (in/out)
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048]
    const __nv_bfloat16* __restrict__ inj_pre,   // [T, 4]
    const __nv_bfloat16* __restrict__ weight,    // [8192]
    __nv_bfloat16* __restrict__ out_bf16,        // [T, 8192]
    uint8_t* __restrict__ dst_fp4,               // [T, 4096]
    uint8_t* __restrict__ dst_scale_swz,         // swizzled UE4M3 for [T, 512]
    int T, float eps
) {
    __shared__ float smem[4];
    int g = blockIdx.x; // 0..3
    int t = blockIdx.y; // 0..T-1
    int b_local = threadIdx.x; // 0..127 (each = 16 elems)
    int base = g * 2048;
    size_t row_off = (size_t)t * 8192 + base;

    uint4* x4 = reinterpret_cast<uint4*>(hyper + row_off);
    const uint4* b4 = reinterpret_cast<const uint4*>(block_out + (size_t)t * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + base);
    uint4 xv0 = x4[b_local * 2 + 0];
    uint4 xv1 = x4[b_local * 2 + 1];
    uint4 bv0 = b4[b_local * 2 + 0];
    uint4 bv1 = b4[b_local * 2 + 1];
    uint4 wv0 = w4[b_local * 2 + 0];
    uint4 wv1 = w4[b_local * 2 + 1];

    float ip = __bfloat162float(inj_pre[(size_t)t * 4 + g]) * 0.25f;
    float iw = 2.0f / (1.0f + expf(-ip));

    __nv_bfloat162* xb0 = reinterpret_cast<__nv_bfloat162*>(&xv0);
    __nv_bfloat162* xb1 = reinterpret_cast<__nv_bfloat162*>(&xv1);
    const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&bv0);
    const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);

    float vals[16];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(xb0[j]);
        float2 fb = __bfloat1622float2(bb0[j]);
        float v0 = fmaf(fb.x, iw, fx.x);
        float v1 = fmaf(fb.y, iw, fx.y);
        xb0[j] = __floats2bfloat162_rn(v0, v1);
        float2 qv = __bfloat1622float2(xb0[j]);
        vals[j * 2 + 0] = qv.x; vals[j * 2 + 1] = qv.y;
        sum_sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, sum_sq));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(xb1[j]);
        float2 fb = __bfloat1622float2(bb1[j]);
        float v0 = fmaf(fb.x, iw, fx.x);
        float v1 = fmaf(fb.y, iw, fx.y);
        xb1[j] = __floats2bfloat162_rn(v0, v1);
        float2 qv = __bfloat1622float2(xb1[j]);
        vals[8 + j * 2 + 0] = qv.x; vals[8 + j * 2 + 1] = qv.y;
        sum_sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, sum_sq));
    }
    x4[b_local * 2 + 0] = xv0;
    x4[b_local * 2 + 1] = xv1;

    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    float tot_sq = smem[0] + smem[1] + smem[2] + smem[3];
    float inv_rms = rsqrtf(tot_sq / 2048.0f + eps);

    uint4 ov0, ov1;
    __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
    __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(wb0[j]);
        float y0 = vals[j * 2 + 0] * inv_rms * (1.0f + fw.x);
        float y1 = vals[j * 2 + 1] * inv_rms * (1.0f + fw.y);
        vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        ob0[j] = __floats2bfloat162_rn(y0, y1);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(wb1[j]);
        float y0 = vals[8 + j * 2 + 0] * inv_rms * (1.0f + fw.x);
        float y1 = vals[8 + j * 2 + 1] * inv_rms * (1.0f + fw.y);
        vals[8 + j * 2 + 0] = y0; vals[8 + j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        ob1[j] = __floats2bfloat162_rn(y0, y1);
    }
    uint4* o4 = reinterpret_cast<uint4*>(out_bf16 + row_off);
    o4[b_local * 2 + 0] = ov0;
    o4[b_local * 2 + 1] = ov1;

    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
    __nv_fp8_e4m3 qsc(raw_sc);
    int b_global = g * 128 + b_local;
    dst_scale_swz[swizzle_ue4m3_idx(t, b_global, 128)] = qsc.__x;
    float eff_sc = (float)qsc * s2;
    float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    uint8_t out_b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
        uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
        out_b[j] = lo | (hi << 4);
    }
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * 4096);
    drow[b_global] = *reinterpret_cast<const uint2*>(out_b);
}

// Grid: (4, T), Block: 128 threads (1 thread = 16 elements = 1 NVFP4 block!).
// Reads x ONCE into registers, writes out_bf16 + dst_fp4 + dst_scale_swz in a single pass!
__global__ void group_rmsnorm_1pw_and_quantize_nvfp4_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,       // [T, 8192]
    const __nv_bfloat16* __restrict__ weight,  // [8192]
    __nv_bfloat16* __restrict__ out_bf16,      // [T, 8192]
    uint8_t* __restrict__ dst_fp4,             // [T, 4096]
    uint8_t* __restrict__ dst_scale_swz,       // swizzled UE4M3 for [T, 512]
    int T, float eps
) {
    __shared__ float smem[4];
    int g = blockIdx.x; // 0..3
    int t = blockIdx.y; // 0..T-1
    int b_local = threadIdx.x; // 0..127 (each = 16 elems)
    int base = g * 2048;
    size_t row_off = (size_t)t * 8192 + base;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + row_off);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + base);
    uint4 xv0 = x4[b_local * 2 + 0];
    uint4 xv1 = x4[b_local * 2 + 1];
    uint4 wv0 = w4[b_local * 2 + 0];
    uint4 wv1 = w4[b_local * 2 + 1];

    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);

    float vals[16];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(xb0[j]);
        vals[j * 2 + 0] = fx.x; vals[j * 2 + 1] = fx.y;
        sum_sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sum_sq));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(xb1[j]);
        vals[8 + j * 2 + 0] = fx.x; vals[8 + j * 2 + 1] = fx.y;
        sum_sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sum_sq));
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    float tot_sq = smem[0] + smem[1] + smem[2] + smem[3];
    float inv_rms = rsqrtf(tot_sq / 2048.0f + eps);

    uint4 ov0, ov1;
    __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&ov0);
    __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&ov1);
    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(wb0[j]);
        float y0 = vals[j * 2 + 0] * inv_rms * (1.0f + fw.x);
        float y1 = vals[j * 2 + 1] * inv_rms * (1.0f + fw.y);
        vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        ob0[j] = __floats2bfloat162_rn(y0, y1);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(wb1[j]);
        float y0 = vals[8 + j * 2 + 0] * inv_rms * (1.0f + fw.x);
        float y1 = vals[8 + j * 2 + 1] * inv_rms * (1.0f + fw.y);
        vals[8 + j * 2 + 0] = y0; vals[8 + j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        ob1[j] = __floats2bfloat162_rn(y0, y1);
    }
    uint4* o4 = reinterpret_cast<uint4*>(out_bf16 + row_off);
    o4[b_local * 2 + 0] = ov0;
    o4[b_local * 2 + 1] = ov1;

    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
    __nv_fp8_e4m3 qsc(raw_sc);
    int b_global = g * 128 + b_local; // 0..511, num_k_tiles = 128
    dst_scale_swz[swizzle_ue4m3_idx(t, b_global, 128)] = qsc.__x;
    float eff_sc = (float)qsc * s2;
    float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    uint8_t out_b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t lo = float_to_e2m1(vals[j * 2 + 0] * inv_sc);
        uint8_t hi = float_to_e2m1(vals[j * 2 + 1] * inv_sc);
        out_b[j] = lo | (hi << 4);
    }
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * 4096);
    drow[b_global] = *reinterpret_cast<const uint2*>(out_b);
}

// Qwen4MoeTextRMSNorm: output = (x / rms) * (1.0 + weight), grouped by group_size
__global__ void group_rmsnorm_1pw_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int total_dim, int group_size, float eps
) {
    __shared__ float smem[8];
    int num_groups = total_dim / group_size;
    int idx = blockIdx.x;
    int t = idx / num_groups;
    int g = idx % num_groups;
    int base = g * group_size;

    const __nv_bfloat16* x_row = x + (size_t)t * total_dim + base;
    const __nv_bfloat16* w_row = weight + base;
    __nv_bfloat16* o_row = out + (size_t)t * total_dim + base;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)group_size + eps);

    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]) * inv_rms;
        float w = 1.0f + __bfloat162float(w_row[i]);
        o_row[i] = __float2bfloat16(v * w);
    }
}

__global__ void hc_scale_silu_bf16_kernel(__nv_bfloat16* x, int n, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]) * inv_hc;
        x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

__global__ void hc_mix_streams_bf16_kernel(
    const __nv_bfloat16* __restrict__ mix_pre,
    const __nv_bfloat16* __restrict__ normed,
    const float* __restrict__ col_scale, // nullable: if non-null, multiplies mix_pre by col_scale[s*H+h] * NVFP4_ACT_S2
    __nv_bfloat16* __restrict__ out,
    int T, int H
) {
    int t = blockIdx.y;
    int h8 = blockIdx.x * blockDim.x + threadIdx.x;
    int h = h8 << 3;
    if (t >= T || h >= H) return;
    size_t base = (size_t)t * (4 * H) + h;
    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off = base + (size_t)s * H;
        uint4 mp4 = *reinterpret_cast<const uint4*>(mix_pre + off);
        uint4 nm4 = *reinterpret_cast<const uint4*>(normed + off);
        const __nv_bfloat162* mp2 = reinterpret_cast<const __nv_bfloat162*>(&mp4);
        const __nv_bfloat162* nm2 = reinterpret_cast<const __nv_bfloat162*>(&nm4);
        const float* cs = col_scale ? (col_scale + (size_t)s * H + h) : nullptr;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mpf = __bfloat1622float2(mp2[j]);
            float2 nmf = __bfloat1622float2(nm2[j]);
            if (cs) {
                mpf.x *= cs[j * 2 + 0] * NVFP4_ACT_S2;
                mpf.y *= cs[j * 2 + 1] * NVFP4_ACT_S2;
            }
            float w0 = 1.0f / (1.0f + expf(-mpf.x));
            float w1 = 1.0f / (1.0f + expf(-mpf.y));
            sum[j * 2 + 0] = fmaf(w0, nmf.x, sum[j * 2 + 0]);
            sum[j * 2 + 1] = fmaf(w1, nmf.y, sum[j * 2 + 1]);
        }
    }
    uint4 out4;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out2[j] = __floats2bfloat162_rn(sum[j * 2 + 0] * 0.25f, sum[j * 2 + 1] * 0.25f);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * H + h) = out4;
}

// Fused HC stream mixing + block_inject GEMV (inj_out[t, c] = dot(normed[t, :], inj_w[c, :])).
// 1 block = 1 token across all 4 streams (blockDim = H/8: 256 for H=2048, 320 for H=2560).
// Eliminates the separate cuBLAS GEMV pass over ws.hyper_norm (32 GB traffic & ~3K launches/16K chunk).
template <int H_CONST>
__global__ void hc_mix_streams_and_inject_bf16_kernel(
    const __nv_bfloat16* __restrict__ mix_pre,
    const __nv_bfloat16* __restrict__ normed,
    const float* __restrict__ col_scale,       // nullable: if non-null, multiplies mix_pre by col_scale[s*H+h] * NVFP4_ACT_S2
    const __nv_bfloat16* __restrict__ inj_w,   // [4, 4 * H_CONST] or nullptr
    __nv_bfloat16* __restrict__ out,           // [T, H_CONST]
    __nv_bfloat16* __restrict__ inj_out        // [T, 4] or nullptr
) {
    constexpr int HC_DIM = 4 * H_CONST;
    constexpr int N_WARPS = (H_CONST / 8) / 32; // 8 for H=2048, 10 for H=2560
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int h = tid << 3;
    size_t base = (size_t)t * HC_DIM + h;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float inj[4] = {0, 0, 0, 0};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off = base + (size_t)s * H_CONST;
        uint4 mp4 = *reinterpret_cast<const uint4*>(mix_pre + off);
        uint4 nm4 = *reinterpret_cast<const uint4*>(normed + off);
        const __nv_bfloat162* mp2 = reinterpret_cast<const __nv_bfloat162*>(&mp4);
        const __nv_bfloat162* nm2 = reinterpret_cast<const __nv_bfloat162*>(&nm4);
        const float* cs = col_scale ? (col_scale + (size_t)s * H_CONST + h) : nullptr;
        float nmf_arr[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mpf = __bfloat1622float2(mp2[j]);
            float2 nmf = __bfloat1622float2(nm2[j]);
            if (cs) {
                mpf.x *= cs[j * 2 + 0] * NVFP4_ACT_S2;
                mpf.y *= cs[j * 2 + 1] * NVFP4_ACT_S2;
            }
            nmf_arr[j * 2 + 0] = nmf.x;
            nmf_arr[j * 2 + 1] = nmf.y;
            float w0 = 1.0f / (1.0f + expf(-mpf.x));
            float w1 = 1.0f / (1.0f + expf(-mpf.y));
            sum[j * 2 + 0] = fmaf(w0, nmf.x, sum[j * 2 + 0]);
            sum[j * 2 + 1] = fmaf(w1, nmf.y, sum[j * 2 + 1]);
        }
        if (inj_w != nullptr) {
            size_t w_s_off = (size_t)s * H_CONST + h;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 iw4 = *reinterpret_cast<const uint4*>(inj_w + (size_t)c * HC_DIM + w_s_off);
                const __nv_bfloat162* iw2 = reinterpret_cast<const __nv_bfloat162*>(&iw4);
                float acc = inj[c];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 iwf = __bfloat1622float2(iw2[j]);
                    acc = fmaf(nmf_arr[j * 2 + 0], iwf.x, acc);
                    acc = fmaf(nmf_arr[j * 2 + 1], iwf.y, acc);
                }
                inj[c] = acc;
            }
        }
    }

    uint4 out4;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out2[j] = __floats2bfloat162_rn(sum[j * 2 + 0] * 0.25f, sum[j * 2 + 1] * 0.25f);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * H_CONST + h) = out4;

    if (inj_w != nullptr) {
        __shared__ float s_inj[4][N_WARPS];
        int warp = tid >> 5;
        int lane = tid & 31;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = inj[c];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, offset);
            }
            if (lane == 0) {
                s_inj[c][warp] = v;
            }
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                tot += s_inj[tid][w];
            }
            inj_out[(size_t)t * 4 + tid] = __float2bfloat16(tot);
        }
    }
}

__global__ void hc_inject_bf16_kernel(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ inj_pre,
    int T, int H
) {
    int t = blockIdx.y;
    int h8 = blockIdx.x * blockDim.x + threadIdx.x;
    int h = h8 << 3;
    if (t >= T || h >= H) return;
    uint4 b4 = *reinterpret_cast<const uint4*>(block_out + (size_t)t * H + h);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b4);
    float bv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        bv[j * 2 + 0] = f.x;
        bv[j * 2 + 1] = f.y;
    }
    size_t hbase = (size_t)t * (4 * H) + h;
    size_t ibase = (size_t)t * 4;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float ip = __bfloat162float(inj_pre[ibase + s]) * 0.25f;
        float iw = 2.0f / (1.0f + expf(-ip));
        uint4* hp = reinterpret_cast<uint4*>(hyper + hbase + (size_t)s * H);
        uint4 hv = *hp;
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cur = __bfloat1622float2(h2[j]);
            h2[j] = __floats2bfloat162_rn(fmaf(bv[j * 2 + 0], iw, cur.x), fmaf(bv[j * 2 + 1], iw, cur.y));
        }
        *hp = hv;
    }
}

// Fused Hyper-Connection inject + Group-RMSNorm (1+w) for H == 2048 (256 threads) or H == 2560 (320 threads).
template<int H_DIM>
__global__ void hc_inject_and_group_rmsnorm_1pw_bf16_kernel(
    __nv_bfloat16* __restrict__ hyper,            // [T, 4 * H_DIM] in-place updated
    const __nv_bfloat16* __restrict__ block_out,  // [T, H_DIM]
    const __nv_bfloat16* __restrict__ inj_pre,    // [T, 4]
    const __nv_bfloat16* __restrict__ norm_w,     // [4 * H_DIM]
    __nv_bfloat16* __restrict__ out_norm,         // [T, 4 * H_DIM]
    float eps
) {
    constexpr int HC_DIM = 4 * H_DIM;
    __shared__ float smem[16];
    int idx = blockIdx.x;
    int t = idx >> 2;
    int s = idx & 3;
    int h = threadIdx.x << 3; // 8 BF16 per thread

    float ip = __bfloat162float(inj_pre[(size_t)t * 4 + s]) * 0.25f;
    float iw = 2.0f / (1.0f + expf(-ip));

    uint4 bv = *reinterpret_cast<const uint4*>(block_out + (size_t)t * H_DIM + h);
    uint4* hp = reinterpret_cast<uint4*>(hyper + (size_t)t * HC_DIM + (size_t)s * H_DIM + h);
    uint4 hv = *hp;
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&hv);

    float vals[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 bf = __bfloat1622float2(b2[j]);
        float2 cur = __bfloat1622float2(h2[j]);
        __nv_bfloat162 upd = __floats2bfloat162_rn(fmaf(bf.x, iw, cur.x), fmaf(bf.y, iw, cur.y));
        h2[j] = upd;
        float2 uf = __bfloat1622float2(upd);
        vals[j * 2 + 0] = uf.x;
        vals[j * 2 + 1] = uf.y;
        sum_sq = fmaf(uf.x, uf.x, fmaf(uf.y, uf.y, sum_sq));
    }
    *hp = hv;

    sum_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq * (1.0f / (float)H_DIM) + eps);

    uint4 wv = *reinterpret_cast<const uint4*>(norm_w + (size_t)s * H_DIM + h);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        float v0 = vals[j * 2 + 0] * inv_rms * (1.0f + wf.x);
        float v1 = vals[j * 2 + 1] * inv_rms * (1.0f + wf.y);
        o2[j] = __floats2bfloat162_rn(v0, v1);
    }
    *reinterpret_cast<uint4*>(out_norm + (size_t)t * HC_DIM + (size_t)s * H_DIM + h) = ov;
}

// Fused NVFP4 Hyper-Connections mix_down ([N_DOWN, K] NVFP4) + 0.25*SiLU + optional block_inject ([4, K] BF16)
template<int M_STATIC, int K = 8192, int N_DOWN = 256>
__global__ void hc_mix_down_silu_inject_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ W_fp4,            // [N_DOWN, K/2]
    const uint8_t* __restrict__ W_scale_fp8,      // [N_DOWN, K/16]
    const float* __restrict__ W_row_scale,        // [N_DOWN]
    const __nv_bfloat16* __restrict__ inj_w,      // [4, K] or nullptr
    __nv_bfloat16* __restrict__ out_mid,          // [M, N_DOWN]
    __nv_bfloat16* __restrict__ out_inj,          // [M, 4] or nullptr
    int M_dyn
) {
    constexpr int NUM_BLKS = K >> 4;
    constexpr int NUM_PAIRS = NUM_BLKS >> 1;
    constexpr int MAX_M = (M_STATIC > 0) ? M_STATIC : 8;
    const int M = (M_STATIC > 0) ? M_STATIC : M_dyn;

    __shared__ float s_wsum[4][MAX_M];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x;

    if (row < N_DOWN) {
        const uint4* w_pairs = reinterpret_cast<const uint4*>(W_fp4 + (size_t)row * (K >> 1));
        const uint16_t* s_pairs = reinterpret_cast<const uint16_t*>(W_scale_fp8 + (size_t)row * NUM_BLKS);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int p = tid; p < NUM_PAIRS; p += 128) {
            uint4 wv = ldcs_u4(w_pairs + p);
            uint16_t sp = s_pairs[p];
            float sc0 = fp8_e4m3_to_f32((uint8_t)(sp & 0xFF));
            float sc1 = fp8_e4m3_to_f32((uint8_t)(sp >> 8));
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&wv);

            // First 16 weights (sc0)
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = fp4x2_to_float2(bytes[j]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (M_STATIC == 0 && m >= M) break;
                const uint4* xm = reinterpret_cast<const uint4*>(x + (size_t)m * K);
                uint4 xv0 = xm[p * 4 + 0];
                uint4 xv1 = xm[p * 4 + 1];
                const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float dot0 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2_0[j]);
                    dot0 = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, dot0));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2_1[j]);
                    dot0 = fmaf(wf[j + 4].x, xf.x, fmaf(wf[j + 4].y, xf.y, dot0));
                }
                acc[m] = fmaf(dot0, sc0, acc[m]);
            }

            // Second 16 weights (sc1) — reuse wf[8] registers!
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = fp4x2_to_float2(bytes[j + 8]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (M_STATIC == 0 && m >= M) break;
                const uint4* xm = reinterpret_cast<const uint4*>(x + (size_t)m * K);
                uint4 xv2 = xm[p * 4 + 2];
                uint4 xv3 = xm[p * 4 + 3];
                const __nv_bfloat162* x2_2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
                const __nv_bfloat162* x2_3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
                float dot1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2_2[j]);
                    dot1 = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, dot1));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2_3[j]);
                    dot1 = fmaf(wf[j + 4].x, xf.x, fmaf(wf[j + 4].y, xf.y, dot1));
                }
                acc[m] = fmaf(dot1, sc1, acc[m]);
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_STATIC == 0 && m >= M) break;
            float ws = warp_reduce_sum(acc[m]);
            if (lane == 0) s_wsum[wid][m] = ws;
        }
        __syncthreads();
        if (tid < M) {
            float total = s_wsum[0][tid] + s_wsum[1][tid] + s_wsum[2][tid] + s_wsum[3][tid];
            float v = total * W_row_scale[row] * 0.25f;
            out_mid[(size_t)tid * N_DOWN + row] = __float2bfloat16(v / (1.0f + expf(-v)));
        }
    } else if (inj_w != nullptr && row < N_DOWN + 4) {
        int irow = row - N_DOWN;
        const uint4* w_vec = reinterpret_cast<const uint4*>(inj_w + (size_t)irow * K);
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int q = tid; q < (K >> 3); q += 128) {
            uint4 wv = w_vec[q];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (M_STATIC == 0 && m >= M) break;
                uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * K)[q];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[m]));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_STATIC == 0 && m >= M) break;
            float ws = warp_reduce_sum(acc[m]);
            if (lane == 0) s_wsum[wid][m] = ws;
        }
        __syncthreads();
        if (tid < M) {
            float total = s_wsum[0][tid] + s_wsum[1][tid] + s_wsum[2][tid] + s_wsum[3][tid];
            out_inj[(size_t)tid * 4 + irow] = __float2bfloat16(total);
        }
    }
}

// Fused Hyper-Connections mix_up ([4*H, K_MID] NVFP4) + sigmoid stream mixing -> block_in ([M, H] BF16)
template<int M_STATIC, int H = 2048, int K_MID = 256>
__global__ void hc_mix_up_streams_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ mid,        // [M, K_MID]
    const __nv_bfloat16* __restrict__ normed,     // [M, 4*H]
    const uint8_t* __restrict__ W_fp4,            // [4*H, K_MID/2]
    const uint8_t* __restrict__ W_scale_fp8,      // [4*H, K_MID/16]
    const float* __restrict__ W_row_scale,        // [4*H]
    __nv_bfloat16* __restrict__ out,              // [M, H]
    int M_dyn
) {
    constexpr int HALF_K = K_MID >> 1;            // 128 or 160
    constexpr int NUM_BLKS = K_MID >> 4;          // 16 or 20
    constexpr int NUM_PAIRS = NUM_BLKS >> 1;      // 8 or 10
    constexpr int MAX_M = (M_STATIC > 0) ? M_STATIC : 8;
    const int M = (M_STATIC > 0) ? M_STATIC : M_dyn;

    __shared__ float2 s_mid[MAX_M][HALF_K];

    int total_mid2 = M * HALF_K;
    const __nv_bfloat162* mid2 = reinterpret_cast<const __nv_bfloat162*>(mid);
    for (int i = threadIdx.x; i < total_mid2; i += blockDim.x) {
        int m_i = i / HALF_K;
        s_mid[m_i][i - m_i * HALF_K] = __bfloat1622float2(mid2[i]);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 8 + wid;
    if (h >= H) return;

    int s = lane >> 3; // 0..3
    int p = lane & 7;  // 0..7
    int row = s * H + h;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp4 + (size_t)row * HALF_K);
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale_fp8 + (size_t)row * NUM_BLKS);

    float partial[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) partial[m] = 0.0f;

    for (int pp = p; pp < NUM_PAIRS; pp += 8) {
        uint4 wv = w_row[pp];
        uint16_t sp = s_row[pp];
        float sc0 = fp8_e4m3_to_f32((uint8_t)(sp & 0xFF));
        float sc1 = fp8_e4m3_to_f32((uint8_t)(sp >> 8));
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&wv);
        {
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = fp4x2_to_float2(bytes[j]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (M_STATIC == 0 && m >= M) break;
                const float2* x0 = &s_mid[m][pp << 4];
                float dot0 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 a0 = x0[j];
                    dot0 = fmaf(wf[j].x, a0.x, fmaf(wf[j].y, a0.y, dot0));
                }
                partial[m] = fmaf(dot0, sc0, partial[m]);
            }
        }
        {
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = fp4x2_to_float2(bytes[j + 8]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (M_STATIC == 0 && m >= M) break;
                const float2* x1 = &s_mid[m][(pp << 4) + 8];
                float dot1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 a1 = x1[j];
                    dot1 = fmaf(wf[j].x, a1.x, fmaf(wf[j].y, a1.y, dot1));
                }
                partial[m] = fmaf(dot1, sc1, partial[m]);
            }
        }
    }
    float rsc = W_row_scale[row];

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_STATIC == 0 && m >= M) break;
        float acc = partial[m];
        acc += __shfl_down_sync(0xffffffff, acc, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 2);
        acc += __shfl_down_sync(0xffffffff, acc, 1);

        float contrib = 0.0f;
        if (p == 0) {
            float mp = acc * rsc;
            float w = 1.0f / (1.0f + expf(-mp));
            contrib = w * __bfloat162float(normed[(size_t)m * (4 * H) + (size_t)s * H + h]);
        }
        contrib += __shfl_down_sync(0xffffffff, contrib, 16);
        contrib += __shfl_down_sync(0xffffffff, contrib, 8);
        if (lane == 0) {
            out[(size_t)m * H + h] = __float2bfloat16(contrib * 0.25f);
        }
    }
}

// Fused FP8 Hyper-Connections mix_down ([N_DOWN, K] FP8) + 0.25*SiLU + optional block_inject ([4, K] BF16)
template<int M_STATIC, int K = 8192, int N_DOWN = 256>
__global__ void hc_mix_down_silu_inject_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ W_fp8,            // [N_DOWN, K]
    const float* __restrict__ W_scale,            // [N_DOWN]
    const __nv_bfloat16* __restrict__ inj_w,      // [4, K] or nullptr
    __nv_bfloat16* __restrict__ out_mid,          // [M, N_DOWN]
    __nv_bfloat16* __restrict__ out_inj,          // [M, 4] or nullptr
    int M_dyn
) {
    constexpr int K_CHUNKS = K >> 4; // 512 (K=8192) or 640 (K=10240)
    constexpr int MAX_M = (M_STATIC > 0) ? M_STATIC : 8;
    const int M = (M_STATIC > 0) ? M_STATIC : M_dyn;

    __shared__ float s_wsum[4][MAX_M];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x;

    if (row < N_DOWN) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K);
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int c = tid; c < K_CHUNKS; c += 128) {
            uint4 wv = w_vec[c];
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
            float wf[16];
            unpack_fp8_u32(w32[0], wf[0], wf[1], wf[2], wf[3]);
            unpack_fp8_u32(w32[1], wf[4], wf[5], wf[6], wf[7]);
            unpack_fp8_u32(w32[2], wf[8], wf[9], wf[10], wf[11]);
            unpack_fp8_u32(w32[3], wf[12], wf[13], wf[14], wf[15]);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (M_STATIC == 0 && m >= M) break;
                const uint4* xm = reinterpret_cast<const uint4*>(x + (size_t)m * K);
                uint4 xv0 = xm[c * 2 + 0];
                uint4 xv1 = xm[c * 2 + 1];
                const uint2* x2_0 = reinterpret_cast<const uint2*>(&xv0);
                const uint2* x2_1 = reinterpret_cast<const uint2*>(&xv1);
                float xf0, xf1, xf2, xf3;
                unpack_bf16_u2(x2_0[0], xf0, xf1, xf2, xf3);
                acc[m] = fmaf(wf[0], xf0, fmaf(wf[1], xf1, fmaf(wf[2], xf2, fmaf(wf[3], xf3, acc[m]))));
                unpack_bf16_u2(x2_0[1], xf0, xf1, xf2, xf3);
                acc[m] = fmaf(wf[4], xf0, fmaf(wf[5], xf1, fmaf(wf[6], xf2, fmaf(wf[7], xf3, acc[m]))));
                unpack_bf16_u2(x2_1[0], xf0, xf1, xf2, xf3);
                acc[m] = fmaf(wf[8], xf0, fmaf(wf[9], xf1, fmaf(wf[10], xf2, fmaf(wf[11], xf3, acc[m]))));
                unpack_bf16_u2(x2_1[1], xf0, xf1, xf2, xf3);
                acc[m] = fmaf(wf[12], xf0, fmaf(wf[13], xf1, fmaf(wf[14], xf2, fmaf(wf[15], xf3, acc[m]))));
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_STATIC == 0 && m >= M) break;
            float ws = warp_reduce_sum(acc[m]);
            if (lane == 0) s_wsum[wid][m] = ws;
        }
        __syncthreads();
        if (tid < M) {
            float total = s_wsum[0][tid] + s_wsum[1][tid] + s_wsum[2][tid] + s_wsum[3][tid];
            float v = total * W_scale[row] * 0.25f;
            out_mid[(size_t)tid * N_DOWN + row] = __float2bfloat16(v / (1.0f + expf(-v)));
        }
    } else if (inj_w != nullptr && row < N_DOWN + 4) {
        int irow = row - N_DOWN;
        const uint4* w_vec = reinterpret_cast<const uint4*>(inj_w + (size_t)irow * K);
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
        for (int q = tid; q < (K >> 3); q += 128) {
            uint4 wv = w_vec[q];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (M_STATIC == 0 && m >= M) break;
                uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * K)[q];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[m]));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_STATIC == 0 && m >= M) break;
            float ws = warp_reduce_sum(acc[m]);
            if (lane == 0) s_wsum[wid][m] = ws;
        }
        __syncthreads();
        if (tid < M) {
            float total = s_wsum[0][tid] + s_wsum[1][tid] + s_wsum[2][tid] + s_wsum[3][tid];
            out_inj[(size_t)tid * 4 + irow] = __float2bfloat16(total);
        }
    }
}

// Fused FP8 Hyper-Connections mix_up ([4*H, K_MID] FP8) + sigmoid stream mixing -> block_in ([M, H] BF16)
template<int M_STATIC, int H = 2048, int K_MID = 256>
__global__ void hc_mix_up_streams_fp8_kernel(
    const __nv_bfloat16* __restrict__ mid,        // [M, K_MID]
    const __nv_bfloat16* __restrict__ normed,     // [M, 4*H]
    const uint8_t* __restrict__ W_fp8,            // [4*H, K_MID]
    const float* __restrict__ W_scale,            // [4*H]
    __nv_bfloat16* __restrict__ out,              // [M, H]
    int M_dyn
) {
    constexpr int HALF_K = K_MID >> 1; // 128 or 160
    constexpr int K_U4 = K_MID >> 4;   // 16 or 20
    constexpr int MAX_M = (M_STATIC > 0) ? M_STATIC : 8;
    const int M = (M_STATIC > 0) ? M_STATIC : M_dyn;

    __shared__ float2 s_mid[MAX_M][HALF_K];
    int total_mid2 = M * HALF_K;
    const __nv_bfloat162* mid2 = reinterpret_cast<const __nv_bfloat162*>(mid);
    for (int i = threadIdx.x; i < total_mid2; i += blockDim.x) {
        int m_i = i / HALF_K;
        s_mid[m_i][i - m_i * HALF_K] = __bfloat1622float2(mid2[i]);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 8 + wid;
    if (h >= H) return;

    int s = lane >> 3; // 0..3
    int p = lane & 7;  // 0..7
    int row = s * H + h;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K_MID);
    float partial[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) partial[m] = 0.0f;

    for (int pp = p; pp < K_U4; pp += 8) {
        uint4 wv = w_row[pp];
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        float wf[16];
        unpack_fp8_u32(w32[0], wf[0], wf[1], wf[2], wf[3]);
        unpack_fp8_u32(w32[1], wf[4], wf[5], wf[6], wf[7]);
        unpack_fp8_u32(w32[2], wf[8], wf[9], wf[10], wf[11]);
        unpack_fp8_u32(w32[3], wf[12], wf[13], wf[14], wf[15]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_STATIC == 0 && m >= M) break;
            const float2* x0 = &s_mid[m][pp << 3];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 a0 = x0[j];
                partial[m] = fmaf(wf[j * 2 + 0], a0.x, fmaf(wf[j * 2 + 1], a0.y, partial[m]));
            }
        }
    }
    float rsc = W_scale[row];

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_STATIC == 0 && m >= M) break;
        float acc = partial[m];
        acc += __shfl_down_sync(0xffffffff, acc, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 2);
        acc += __shfl_down_sync(0xffffffff, acc, 1);

        float contrib = 0.0f;
        if (p == 0) {
            float mp = acc * rsc;
            float w = 1.0f / (1.0f + expf(-mp));
            contrib = w * __bfloat162float(normed[(size_t)m * (4 * H) + (size_t)s * H + h]);
        }
        contrib += __shfl_down_sync(0xffffffff, contrib, 16);
        contrib += __shfl_down_sync(0xffffffff, contrib, 8);
        if (lane == 0) {
            out[(size_t)m * H + h] = __float2bfloat16(contrib * 0.25f);
        }
    }
}

// ============================================================================
// 4. PLE Layer (Layer 1: Gated N-gram Value + Dilated Causal Conv1d)
// ============================================================================

__global__ void ple_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ key_normed,
    const __nv_bfloat16* __restrict__ query_normed,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ out_gated,
    int H
) {
    __shared__ float smem[8];
    int idx = blockIdx.x; // t * 4 + s
    int t = idx >> 2;
    int s = idx & 3;
    size_t off = ((size_t)t * 4 + s) * H;
    const __nv_bfloat16* k_row = key_normed + off;
    const __nv_bfloat16* q_row = query_normed + off;
    const __nv_bfloat16* v_row = value + (size_t)t * H;
    __nv_bfloat16* o_row = out_gated + off;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dot = fmaf(__bfloat162float(k_row[i]), __bfloat162float(q_row[i]), dot);
    }
    dot = block_reduce_sum(dot, smem) * rsqrtf((float)H);
    float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float signed_g = (dot > 0.0f) ? mag : ((dot < 0.0f) ? -mag : 0.0f);
    float sig = 1.0f / (1.0f + expf(-signed_g));

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        o_row[i] = __float2bfloat16(sig * __bfloat162float(v_row[i]));
    }
}

// Dilated causal depthwise conv1d + SiLU (kernel_size=4, dilation=3 -> state_len=9)
__global__ void dilated_conv1d_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight, // [C, kernel_size]
    __nv_bfloat16* __restrict__ state,        // [C, state_len] where state_len = (K-1)*D
    __nv_bfloat16* __restrict__ out,
    int T, int C, int kernel_size, int dilation,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr
) {
    if (d_len) T = *d_len;
    if (d_row) {
        size_t off = (size_t)(*d_row) * C;
        x += off;
        out += off;
    }
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    int state_len = (kernel_size - 1) * dilation; // 9
    float w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[k] = __bfloat162float(weight[(size_t)c * kernel_size + k]);
    }

    float buf[9];
    __nv_bfloat16* st = state + (size_t)c * state_len;
    for (int i = 0; i < state_len; ++i) {
        buf[i] = __bfloat162float(st[i]);
    }

    for (int t = 0; t < T; ++t) {
        float xt = __bfloat162float(x[(size_t)t * C + c]);
        // Causal dilated taps: w[0]*buf[0] + w[1]*buf[3] + w[2]*buf[6] + w[3]*xt
        float acc = w[0] * buf[0] + w[1] * buf[dilation] + w[2] * buf[2 * dilation] + w[3] * xt;
        float silu = acc / (1.0f + expf(-acc));
        out[(size_t)t * C + c] = __float2bfloat16(silu);
        // Shift state left by 1
        for (int i = 0; i < state_len - 1; ++i) buf[i] = buf[i + 1];
        buf[state_len - 1] = xt;
    }

    for (int i = 0; i < state_len; ++i) {
        st[i] = __float2bfloat16(buf[i]);
    }
}

__global__ void dilated_conv1d_rollback_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ state_in,
    __nv_bfloat16* __restrict__ state_out,
    const int32_t* __restrict__ d_n_accept,
    int blk_sz, int C, int kernel_size, int dilation,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr
) {
    if (d_len) blk_sz = *d_len;
    int T = *d_n_accept;
    if (T >= blk_sz) return;
    if (d_row) x += (size_t)(*d_row) * C;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    int state_len = (kernel_size - 1) * dilation;
    __nv_bfloat16 buf[9];
    const __nv_bfloat16* st_in = state_in + (size_t)c * state_len;
    __nv_bfloat16* st_out = state_out + (size_t)c * state_len;
    for (int i = 0; i < state_len; ++i) buf[i] = st_in[i];
    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 xt = x[(size_t)t * C + c];
        for (int i = 0; i < state_len - 1; ++i) buf[i] = buf[i + 1];
        buf[state_len - 1] = xt;
    }
    for (int i = 0; i < state_len; ++i) st_out[i] = buf[i];
}

__global__ void add_bf16_inplace_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

// ============================================================================
// 5. Gated DeltaNet (Linear Attention, 30 layers)
// ============================================================================

__global__ void causal_conv1d_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight, // [C, 4]
    __nv_bfloat16* __restrict__ state,        // [C, 3]
    __nv_bfloat16* __restrict__ out,
    int T, int C,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr
) {
    if (d_len) T = *d_len;
    if (d_row) {
        size_t off = (size_t)(*d_row) * C;
        x += off;
        out += off;
    }
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = __bfloat162float(weight[(size_t)c * 4 + 0]);
    float w1 = __bfloat162float(weight[(size_t)c * 4 + 1]);
    float w2 = __bfloat162float(weight[(size_t)c * 4 + 2]);
    float w3 = __bfloat162float(weight[(size_t)c * 4 + 3]);

    __nv_bfloat16* st = state + (size_t)c * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < T; ++t) {
        float xt = __bfloat162float(x[(size_t)t * C + c]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
        float silu = acc / (1.0f + expf(-acc));
        out[(size_t)t * C + c] = __float2bfloat16(silu);
        s0 = s1; s1 = s2; s2 = xt;
    }

    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

__global__ void causal_conv1d_rollback_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ state_in,
    __nv_bfloat16* __restrict__ state_out,
    const int32_t* __restrict__ d_n_accept,
    int blk_sz, int C,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr
) {
    if (d_len) blk_sz = *d_len;
    int T = *d_n_accept;
    if (T >= blk_sz) return;
    if (d_row) x += (size_t)(*d_row) * C;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* st_in = state_in + (size_t)c * 3;
    __nv_bfloat16* st_out = state_out + (size_t)c * 3;
    __nv_bfloat16 s0 = st_in[0], s1 = st_in[1], s2 = st_in[2];
    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 xt = x[(size_t)t * C + c];
        s0 = s1; s1 = s2; s2 = xt;
    }
    st_out[0] = s0;
    st_out[1] = s1;
    st_out[2] = s2;
}

// Register-resident Gated DeltaNet recurrent kernel!
// Grid: (4 v_tiles, 32 v_heads) = 128 blocks; Block: 128 threads (4 warps x 32 lanes)
// Each thread holds 32 k-rows of S[hv][k][v] in registers for the ENTIRE chunk T!
__global__ void gdn_recurrent_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,   // [T, qkv_dim]: Q | K | V
    const __nv_bfloat16* __restrict__ a_in,  // [T, v_heads]
    const __nv_bfloat16* __restrict__ b_in,  // [T, v_heads]
    const __nv_bfloat16* __restrict__ a_log, // [v_heads]
    const __nv_bfloat16* __restrict__ dt_bias, // [v_heads]
    const __half* __restrict__ ssm_in,       // [v_heads, 128, 128] fp16 input state
    __half* __restrict__ ssm_out,            // [v_heads, 128, 128] fp16 output state (may alias ssm_in)
    __half* __restrict__ ssm_backup,         // optional [v_heads, 128, 128] fp16 pre-step backup
    __nv_bfloat16* __restrict__ out,         // [T, v_dim] (may be nullptr during rollback)
    int T, int k_heads, int v_heads,
    const int32_t* __restrict__ d_n_accept = nullptr,
    int blk_sz_skip = 0,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr
) {
    if (d_n_accept) {
        T = *d_n_accept;
        int skip = d_len ? *d_len : blk_sz_skip;
        if (T >= skip) return;
    } else if (d_len) {
        T = *d_len;
    }
    if (d_row) {
        size_t r = (size_t)(*d_row);
        size_t qkv_dim_r = (size_t)(2 * k_heads + v_heads) * 128;
        qkv += r * qkv_dim_r;
        a_in += r * (size_t)v_heads;
        b_in += r * (size_t)v_heads;
        if (out) out += r * (size_t)v_heads * 128;
    }
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem_red[4];
    __shared__ float smem_v[4][32];

    int v_tile = blockIdx.x; // 0..3
    int hv = blockIdx.y;     // 0..v_heads-1
    int v_per_k = v_heads / k_heads;
    int hk = hv / v_per_k;   // 0..k_heads-1
    int k_off = k_heads * 128;
    int v_off = 2 * k_heads * 128;
    size_t qkv_dim = (size_t)(2 * k_heads + v_heads) * 128;
    size_t v_dim = (size_t)v_heads * 128;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v_col = v_tile * 32 + lane;
    int k_base = wid * 32;

    float a_exp = expf(__bfloat162float(a_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);

    // Load S[hv][k_base..k_base+31][v_col] ONCE into FP32 registers!
    const __half* s_in_head = ssm_in + (size_t)hv * 128 * 128;
    __half* s_out_head = ssm_out + (size_t)hv * 128 * 128;
    __half* s_bkp_head = ssm_backup ? (ssm_backup + (size_t)hv * 128 * 128) : nullptr;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        __half hval = s_in_head[(k_base + r) * 128 + v_col];
        if (s_bkp_head) s_bkp_head[(k_base + r) * 128 + v_col] = hval;
        s_reg[r] = __half2float(hval);
    }

    const float q_scale = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* qkv_t = qkv + (size_t)t * qkv_dim;
        float qv = __bfloat162float(qkv_t[hk * 128 + threadIdx.x]);
        float kv = __bfloat162float(qkv_t[k_off + hk * 128 + threadIdx.x]);

        // L2 norm Q & K across 128 threads
        float q_sq = warp_reduce_sum(qv * qv);
        if (lane == 0) smem_red[wid] = q_sq;
        __syncthreads();
        float total_q_sq = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        s_q[threadIdx.x] = qv * rsqrtf(total_q_sq + 1e-6f) * q_scale;

        float k_sq = warp_reduce_sum(kv * kv);
        if (lane == 0) smem_red[wid] = k_sq;
        __syncthreads();
        float total_k_sq = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        s_k[threadIdx.x] = kv * rsqrtf(total_k_sq + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)t * v_heads + hv]) + dt_b;
        float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float decay = expf(-a_exp * sp);
        float b_val = __bfloat162float(b_in[(size_t)t * v_heads + hv]);
        float beta = 1.0f / (1.0f + expf(-b_val));
        float v_val = __bfloat162float(qkv_t[v_off + hv * 128 + v_col]);

        // Step 1: decay state & compute partial kv_mem
        float p_kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] *= decay;
            p_kv = fmaf(s_reg[r], s_k[k_base + r], p_kv);
        }
        smem_v[wid][lane] = p_kv;
        __syncthreads();

        float kv_mem = smem_v[0][lane] + smem_v[1][lane] + smem_v[2][lane] + smem_v[3][lane];
        float delta = (v_val - kv_mem) * beta;

        // Step 2: update state & compute partial output
        float p_out = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = fmaf(s_k[k_base + r], delta, s_reg[r]);
            p_out = fmaf(s_reg[r], s_q[k_base + r], p_out);
        }
        smem_v[wid][lane] = p_out;
        __syncthreads();

        if (wid == 0 && out != nullptr) {
            float o_val = smem_v[0][lane] + smem_v[1][lane] + smem_v[2][lane] + smem_v[3][lane];
            out[(size_t)t * v_dim + hv * 128 + v_col] = __float2bfloat16(o_val);
        }
        __syncthreads();
    }

    // Store updated state back to DRAM ONCE as FP16!
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_out_head[(k_base + r) * 128 + v_col] = __float2half(s_reg[r]);
    }
}

// Qwen4MoeTextRMSNormGated: weight * rmsnorm(x) * sigmoid(z) (NO 1+w!)
__global__ void rmsnorm_gated_sigmoid_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int head_dim, float eps
) {
    int idx = blockIdx.x; // t * num_heads + h
    int lane = threadIdx.x;
    const __nv_bfloat16* x_row = x + (size_t)idx * head_dim;
    const __nv_bfloat16* z_row = z + (size_t)idx * head_dim;
    __nv_bfloat16* o_row = out + (size_t)idx * head_dim;

    float vals[4];
    float sum_sq = 0.0f;
    int k = 0;
    for (int d = lane; d < head_dim; d += 32) {
        float v = __bfloat162float(x_row[d]);
        vals[k++] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = __shfl_sync(0xffffffff, warp_reduce_sum(sum_sq), 0);
    float inv_rms = rsqrtf(sum_sq / (float)head_dim + eps);

    k = 0;
    for (int d = lane; d < head_dim; d += 32) {
        float n = __bfloat162float(__float2bfloat16(vals[k++] * inv_rms));
        float w = __bfloat162float(weight[d]);
        float g = __bfloat162float(z_row[d]);
        float sig = 1.0f / (1.0f + expf(-g));
        o_row[d] = __float2bfloat16(n * w * sig);
    }
}

// ============================================================================
// 6. Qwen Sparse Attention (10 Full Layers: 16Q / 2KV, head_dim=256, FP8 KV)
// ============================================================================

__global__ void qsa_split_q_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in, // [T, 16, 512]
    __nv_bfloat16* __restrict__ q_out,           // [T, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [T, 16, 256]
    int T, int num_q_heads, int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * num_q_heads * head_dim;
    if (idx >= total) return;
    int d = idx % head_dim;
    int th = idx / head_dim;
    size_t src_base = (size_t)th * (head_dim * 2);
    q_out[idx] = q_gate_in[src_base + d];
    gate_out[idx] = q_gate_in[src_base + head_dim + d];
}

__global__ void qsa_split_q_gate_scaled_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in, // [T, num_q_heads, 2 * head_dim]
    const float* __restrict__ row_scale,         // [T]
    const float* __restrict__ col_scale,         // [num_q_heads * 2 * head_dim]
    __nv_bfloat16* __restrict__ q_out,           // [T, num_q_heads, head_dim]
    __nv_bfloat16* __restrict__ gate_out,        // [T, num_q_heads, head_dim]
    int T, int num_q_heads, int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * num_q_heads * head_dim;
    if (idx >= total) return;
    int d = idx % head_dim;
    int th = idx / head_dim;
    int t = th / num_q_heads;
    int h = th - t * num_q_heads;
    float rs = row_scale[t];
    int col_q = h * (head_dim * 2) + d;
    int col_g = col_q + head_dim;
    size_t src_base = (size_t)th * (head_dim * 2);
    float qv = __bfloat162float(q_gate_in[src_base + d]) * rs * col_scale[col_q];
    float gv = __bfloat162float(q_gate_in[src_base + head_dim + d]) * rs * col_scale[col_g];
    q_out[idx] = __float2bfloat16(qv);
    gate_out[idx] = __float2bfloat16(gv);
}

// ============================================================================
// TurboQuant / Hadamard-Rotated 4-bit Lloyd-Max Gaussian KV Quantization (D=256)
// ============================================================================
__device__ __constant__ float c_lm4_levels[16] = {
    -2.732596f, -2.069016f, -1.618048f, -1.256235f,
    -0.942343f, -0.656757f, -0.388047f, -0.128397f,
     0.128397f,  0.388047f,  0.656757f,  0.942343f,
     1.256235f,  1.618048f,  2.069016f,  2.732596f
};

__device__ __forceinline__ float qsa_rademacher_sign(int d) {
    uint32_t h = (uint32_t)(d + 1) * 0x9e3779b9u;
    h ^= (h >> 16);
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht256_core_warp(float u[8], int lane) {
    // Stage 1: stride 1
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = u[i], b = u[i + 1];
        u[i] = a + b; u[i + 1] = a - b;
    }
    // Stage 2: stride 2
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = u[i], b0 = u[i + 2];
        float a1 = u[i + 1], b1 = u[i + 3];
        u[i] = a0 + b0; u[i + 2] = a0 - b0;
        u[i + 1] = a1 + b1; u[i + 3] = a1 - b1;
    }
    // Stage 3: stride 4
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = u[i], b = u[i + 4];
        u[i] = a + b; u[i + 4] = a - b;
    }
    // Stages 4..8: warp shuffles across 32 lanes (strides 8, 16, 32, 64, 128)
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        bool neg = (lane & delta) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float other = __shfl_xor_sync(0xffffffff, u[k], delta);
            u[k] = neg ? (other - u[k]) : (u[k] + other);
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) u[k] *= 0.0625f; // 1 / sqrt(256)
}

__device__ __forceinline__ void fwht256_forward_warp(float u[8], int lane) {
    int base = lane * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) u[k] *= qsa_rademacher_sign(base + k);
    fwht256_core_warp(u, lane);
}

__device__ __forceinline__ void fwht256_inverse_warp(float u[8], int lane) {
    fwht256_core_warp(u, lane);
    int base = lane * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) u[k] *= qsa_rademacher_sign(base + k);
}

__device__ __forceinline__ uint32_t quantize_lm4_scalar(float z) {
    float az = fabsf(z);
    uint32_t p;
    if (az < 1.099289f) {
        if (az < 0.522402f) {
            p = (az < 0.258222f) ? 0u : 1u;
        } else {
            p = (az < 0.799550f) ? 2u : 3u;
        }
    } else {
        if (az < 1.843532f) {
            p = (az < 1.437142f) ? 4u : 5u;
        } else {
            p = (az < 2.400806f) ? 6u : 7u;
        }
    }
    return (z >= 0.0f) ? (8u + p) : (7u - p);
}

__device__ __forceinline__ uint32_t pack_lm4_u32(const float u[8], float inv_scale) {
    uint32_t packed = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        packed |= (quantize_lm4_scalar(u[k] * inv_scale) << (k * 4));
    }
    return packed;
}

__device__ __forceinline__ void unpack_lm4_u32(uint32_t packed, float f[8]) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        f[k] = c_lm4_levels[(packed >> (k * 4)) & 0xFu];
    }
}

__global__ void qsa_inv_fwht256_inplace_kernel(__nv_bfloat16* __restrict__ out) {
    int idx = blockIdx.x; // t * num_q_heads + qh
    int lane = threadIdx.x;
    uint4* row = reinterpret_cast<uint4*>(out + (size_t)idx * 256);
    uint4 u = row[lane];
    const uint2* u2 = reinterpret_cast<const uint2*>(&u);
    float f[8];
    unpack_bf16_u2(u2[0], f[0], f[1], f[2], f[3]);
    unpack_bf16_u2(u2[1], f[4], f[5], f[6], f[7]);
    fwht256_inverse_warp(f, lane);
    uint2 p0 = pack_bf16_u2(f[0], f[1], f[2], f[3]);
    uint2 p1 = pack_bf16_u2(f[4], f[5], f[6], f[7]);
    uint4 out_u;
    out_u.x = p0.x; out_u.y = p0.y; out_u.z = p1.x; out_u.w = p1.y;
    row[lane] = out_u;
}

// Q norm (1+w) + partial RoPE (dim 0..63), K norm (1+w) + partial RoPE + FP8/Q4 cache write, V FP8/Q4 cache write
template<bool Q4 = false>
__global__ void qsa_q_norm_rope_kernel(
    __nv_bfloat16* __restrict__ q,        // [T, num_q_heads, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256]
    int num_q_heads,
    int start_pos_arg, const int32_t* __restrict__ d_pos,
    float eps, float rope_theta,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    int rope_delta = 0
) {
    int start_pos = d_pos ? *d_pos : start_pos_arg;
    int idx = blockIdx.x; // t * num_q_heads + h
    int t = idx / num_q_heads;
    if (d_len && t >= *d_len) return;
    int pos = start_pos + t;
    int lane = threadIdx.x; // 0..31 -> 8 elements: d = lane, lane+32, ..., lane+224

    size_t row_off = d_row ? ((size_t)(*d_row) * num_q_heads) : 0;
    __nv_bfloat16* row = q + (row_off + (size_t)idx) * 256;
    float v[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = __bfloat162float(row[lane + k * 32]);
        v[k] = x;
        sum_sq = fmaf(x, x, sum_sq);
    }
    sum_sq = __shfl_sync(0xffffffff, warp_reduce_sum(sum_sq), 0);
    float inv_rms = rsqrtf(sum_sq / 256.0f + eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = lane + k * 32;
        v[k] = __bfloat162float(__float2bfloat16(v[k] * inv_rms * (1.0f + __bfloat162float(q_norm_w[d]))));
    }

    // Partial RoPE on first 64 dims (rotary_dim = 64, half = 32):
    // Interleaved M-RoPE [11, 11, 10] maps lane % 3 == 0 -> T, 1 -> H, 2 -> W!
    int rope_pos = d_mrope_pos ? d_mrope_pos[t * 3 + (lane % 3)] : (pos + rope_delta);
    float inv_freq = powf(rope_theta, -(float)(lane * 2) / 64.0f);
    float angle = (float)rope_pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);
    float r0 = v[0] * c - v[1] * s;
    float r1 = v[1] * c + v[0] * s;
    v[0] = r0;
    v[1] = r1;

    if constexpr (Q4) {
        __shared__ float s_q[256];
        #pragma unroll
        for (int k = 0; k < 8; ++k) s_q[lane + k * 32] = v[k];
        __syncwarp();
        float u[8];
        int base = lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = s_q[base + k];
        fwht256_forward_warp(u, lane);
        uint2 p0 = pack_bf16_u2(u[0], u[1], u[2], u[3]);
        uint2 p1 = pack_bf16_u2(u[4], u[5], u[6], u[7]);
        uint4 out_u;
        out_u.x = p0.x; out_u.y = p0.y; out_u.z = p1.x; out_u.w = p1.y;
        reinterpret_cast<uint4*>(row)[lane] = out_u;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            row[lane + k * 32] = __float2bfloat16(v[k]);
        }
    }
}

template<bool Q4 = false>
__global__ void qsa_kv_norm_rope_cache_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in, // [T, 2, 256]
    const __nv_bfloat16* __restrict__ v_in, // [T, 2, 256]
    const __nv_bfloat16* __restrict__ k_norm_w, // [256]
    uint8_t* __restrict__ k_cache_fp8,      // [max_ctx, 2, 256]
    uint8_t* __restrict__ v_cache_fp8,      // [max_ctx, 2, 256]
    float* __restrict__ k_scale_out,        // [max_ctx, 2]
    float* __restrict__ v_scale_out,        // [max_ctx, 2]
    int start_pos_arg, const int32_t* __restrict__ d_pos,
    float eps, float rope_theta,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    int rope_delta = 0
) {
    __shared__ float s_k[256];
    __shared__ float s_v[256];

    int start_pos = d_pos ? *d_pos : start_pos_arg;
    int idx = blockIdx.x; // t * 2 + h
    int t = idx >> 1;
    if (d_len && t >= *d_len) return;
    int h = idx & 1;
    int pos = start_pos + t;
    int lane = threadIdx.x;

    size_t row_off = d_row ? ((size_t)(*d_row) * 2) : 0;
    const __nv_bfloat16* k_src = k_in + (row_off + (size_t)idx) * 256;
    const __nv_bfloat16* v_src = v_in + (row_off + (size_t)idx) * 256;

    float kv[8], vv[8];
    float k_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = lane + k * 32;
        kv[k] = __bfloat162float(k_src[d]);
        vv[k] = __bfloat162float(v_src[d]);
        k_sq = fmaf(kv[k], kv[k], k_sq);
    }
    k_sq = __shfl_sync(0xffffffff, warp_reduce_sum(k_sq), 0);
    float inv_rms = rsqrtf(k_sq / 256.0f + eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = lane + k * 32;
        kv[k] = __bfloat162float(__float2bfloat16(kv[k] * inv_rms * (1.0f + __bfloat162float(k_norm_w[d]))));
    }

    // Partial RoPE on K dims 0..63 (interleaved M-RoPE when d_mrope_pos != nullptr)
    int rope_pos = d_mrope_pos ? d_mrope_pos[t * 3 + (lane % 3)] : (pos + rope_delta);
    float inv_freq = powf(rope_theta, -(float)(lane * 2) / 64.0f);
    float angle = (float)rope_pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);
    float r0 = kv[0] * c - kv[1] * s;
    float r1 = kv[1] * c + kv[0] * s;
    kv[0] = r0;
    kv[1] = r1;

    size_t s_idx = (size_t)pos * 2 + h;
    if constexpr (Q4) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = lane + k * 32;
            s_k[d] = kv[k];
            s_v[d] = vv[k];
        }
        __syncwarp();
        float uk[8], uv[8];
        int b = lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uk[k] = s_k[b + k];
            uv[k] = s_v[b + k];
        }
        fwht256_forward_warp(uk, lane);
        fwht256_forward_warp(uv, lane);
        float k_ss = 0.0f, v_ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            k_ss = fmaf(uk[k], uk[k], k_ss);
            v_ss = fmaf(uv[k], uv[k], v_ss);
        }
        k_ss = __shfl_sync(0xffffffff, warp_reduce_sum(k_ss), 0);
        v_ss = __shfl_sync(0xffffffff, warp_reduce_sum(v_ss), 0);
        float ks = fmaxf(sqrtf(k_ss / 256.0f), 1e-12f);
        float vs = fmaxf(sqrtf(v_ss / 256.0f), 1e-12f);
        if (lane == 0) {
            k_scale_out[s_idx] = ks;
            v_scale_out[s_idx] = vs;
        }
        uint32_t* k_dst = reinterpret_cast<uint32_t*>(k_cache_fp8 + s_idx * 128);
        uint32_t* v_dst = reinterpret_cast<uint32_t*>(v_cache_fp8 + s_idx * 128);
        k_dst[lane] = pack_lm4_u32(uk, 1.0f / ks);
        v_dst[lane] = pack_lm4_u32(uv, 1.0f / vs);
    } else {
        float k_max = 0.0f, v_max = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = lane + k * 32;
            s_k[d] = kv[k];
            s_v[d] = vv[k];
            k_max = fmaxf(k_max, fabsf(kv[k]));
            v_max = fmaxf(v_max, fabsf(vv[k]));
        }
        k_max = warp_reduce_max(k_max);
        v_max = warp_reduce_max(v_max);
        float ks = fmaxf(k_max / 448.0f, 1e-12f);
        float vs = fmaxf(v_max / 448.0f, 1e-12f);
        float k_inv = 1.0f / ks;
        float v_inv = 1.0f / vs;

        if (lane == 0) {
            k_scale_out[s_idx] = ks;
            v_scale_out[s_idx] = vs;
        }
        __syncwarp();

        // Write 8 contiguous FP8 elements per lane -> 2 uint32
        uint2* k_dst = reinterpret_cast<uint2*>(k_cache_fp8 + s_idx * 256);
        uint2* v_dst = reinterpret_cast<uint2*>(v_cache_fp8 + s_idx * 256);
        int b = lane * 8;
        uint2 kp, vp;
        kp.x = pack_fp8_u32(s_k[b+0]*k_inv, s_k[b+1]*k_inv, s_k[b+2]*k_inv, s_k[b+3]*k_inv);
        kp.y = pack_fp8_u32(s_k[b+4]*k_inv, s_k[b+5]*k_inv, s_k[b+6]*k_inv, s_k[b+7]*k_inv);
        vp.x = pack_fp8_u32(s_v[b+0]*v_inv, s_v[b+1]*v_inv, s_v[b+2]*v_inv, s_v[b+3]*v_inv);
        vp.y = pack_fp8_u32(s_v[b+4]*v_inv, s_v[b+5]*v_inv, s_v[b+6]*v_inv, s_v[b+7]*v_inv);
        k_dst[lane] = kp;
        v_dst[lane] = vp;
    }
}

// Split-K GQA-4 FP8 FlashDecoding for QSA (up to 24 Q heads = 6 groups of 4, 2 KV heads, head_dim=256)
constexpr int QSA_SPLITS = 16;
constexpr int QSA_MAX_Q_HEADS = 24;
constexpr int QSA_MAX_VERIFY_T = 8;
__device__ float g_qsa_m[QSA_MAX_VERIFY_T * QSA_MAX_Q_HEADS * QSA_SPLITS];
__device__ float g_qsa_l[QSA_MAX_VERIFY_T * QSA_MAX_Q_HEADS * QSA_SPLITS];
__device__ float g_qsa_o[QSA_MAX_VERIFY_T * QSA_MAX_Q_HEADS * QSA_SPLITS * 256];

template<bool Q4 = false>
__global__ void qsa_flash_decode_fp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,         // [num_q_heads, 256]
    const uint8_t* __restrict__ k_cache_fp8,     // [max_ctx, 2, 256]
    const uint8_t* __restrict__ v_cache_fp8,     // [max_ctx, 2, 256]
    const float* __restrict__ k_scales,          // [max_ctx, 2]
    const float* __restrict__ v_scales,          // [max_ctx, 2]
    int q_grps_per_kv,
    int start_pos_arg, const int32_t* __restrict__ d_pos, int pos_offset,
    const int32_t* __restrict__ top_blocks,      // [512] or nullptr (dense)
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr,
    size_t q_stride = 0
) {
    int t_idx = blockIdx.z;    // 0..T-1 (0 for single-token launches)
    if (t_idx > 0) pos_offset += t_idx;
    if (d_len && pos_offset >= *d_len) return;
    if (d_row) q += (size_t)(*d_row + pos_offset) * q_stride;
    else if (t_idx > 0) q += (size_t)t_idx * (size_t)(q_grps_per_kv * 8) * 256;
    if (t_idx > 0 && top_blocks) top_blocks += (size_t)t_idx * 512;
    constexpr int NUM_WARPS = 4;
    __shared__ float smem_m[4][NUM_WARPS];
    __shared__ float smem_l[4][NUM_WARPS];
    __shared__ float smem_o[4][NUM_WARPS][256];

    int q_grp = blockIdx.x;    // 0..(num_q_heads/4 - 1)
    int kvh = q_grp / q_grps_per_kv; // 0..1
    int qh0 = q_grp * 4;
    int split_id = blockIdx.y; // 0..15
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qh_base_t = t_idx * QSA_MAX_Q_HEADS;

    int q_pos = (d_pos ? *d_pos : start_pos_arg) + pos_offset;
    int num_blocks = (q_pos + 1) >> 2;
    bool use_sparse = (top_blocks != nullptr && num_blocks > 512);
    int kv_end = use_sparse ? (2048 + ((q_pos + 1) & 3)) : (q_pos + 1);
    int chunk = (kv_end + QSA_SPLITS - 1) / QSA_SPLITS;
    int s_start = split_id * chunk;
    int s_end = s_start + chunk;
    if (s_end > kv_end) s_end = kv_end;

    if (s_start >= s_end) {
        if (threadIdx.x < 4) {
            int qh = qh_base_t + qh0 + threadIdx.x;
            g_qsa_m[qh * QSA_SPLITS + split_id] = -FLT_MAX;
            g_qsa_l[qh * QSA_SPLITS + split_id] = 0.0f;
        }
        return;
    }

    const float scale = rsqrtf(256.0f);
    float qv[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4* qp = reinterpret_cast<const uint4*>(q + (size_t)(qh0 + g) * 256);
        uint4 u = qp[lane];
        const uint2* u2 = reinterpret_cast<const uint2*>(&u);
        unpack_bf16_u2(u2[0], qv[g][0], qv[g][1], qv[g][2], qv[g][3]);
        unpack_bf16_u2(u2[1], qv[g][4], qv[g][5], qv[g][6], qv[g][7]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) qv[g][k] *= scale;
    }

    float m[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l[4] = {0, 0, 0, 0};
    float o[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    for (int idx = s_start + wid; idx < s_end; idx += NUM_WARPS) {
        int kp = use_sparse
            ? ((idx < 2048) ? (top_blocks[idx >> 2] * 4 + (idx & 3)) : (num_blocks * 4 + (idx - 2048)))
            : idx;
        size_t s_idx = (size_t)kp * 2 + kvh;
        float ks = k_scales[s_idx];
        float vs = v_scales[s_idx];

        float kf[8], vf[8];
        if constexpr (Q4) {
            size_t kv_off = s_idx * 128;
            uint32_t ku = reinterpret_cast<const uint32_t*>(k_cache_fp8 + kv_off)[lane];
            uint32_t vu = reinterpret_cast<const uint32_t*>(v_cache_fp8 + kv_off)[lane];
            unpack_lm4_u32(ku, kf);
            unpack_lm4_u32(vu, vf);
        } else {
            size_t kv_off = s_idx * 256;
            uint2 ku = reinterpret_cast<const uint2*>(k_cache_fp8 + kv_off)[lane];
            uint2 vu = reinterpret_cast<const uint2*>(v_cache_fp8 + kv_off)[lane];
            unpack_fp8_u32(ku.x, kf[0], kf[1], kf[2], kf[3]);
            unpack_fp8_u32(ku.y, kf[4], kf[5], kf[6], kf[7]);
            unpack_fp8_u32(vu.x, vf[0], vf[1], vf[2], vf[3]);
            unpack_fp8_u32(vu.y, vf[4], vf[5], vf[6], vf[7]);
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float d = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d = fmaf(qv[g][k], kf[k], d);
            d = __shfl_sync(0xffffffff, warp_reduce_sum(d), 0) * ks;
            float mn = fmaxf(m[g], d);
            float al = (m[g] == -FLT_MAX) ? 0.0f : expf(m[g] - mn);
            float p = expf(d - mn);
            l[g] = fmaf(l[g], al, p);
            float pv = p * vs;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = fmaf(o[g][k], al, pv * vf[k]);
            m[g] = mn;
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) { smem_m[g][wid] = m[g]; smem_l[g][wid] = l[g]; }
    }
    int d_base = lane * 8;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) smem_o[g][wid][d_base + k] = o[g][k];
    }
    __syncthreads();

    // Each of the 4 warps merges 1 of the 4 Q heads!
    int g = wid;
    int qh = qh0 + g;
    float mg = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) mg = fmaxf(mg, smem_m[g][w]);
    float lg = 0.0f;
    float of[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        if (smem_l[g][w] > 0.0f) {
            float fac = expf(smem_m[g][w] - mg);
            lg = fmaf(smem_l[g][w], fac, lg);
            #pragma unroll
            for (int k = 0; k < 8; ++k) of[k] = fmaf(smem_o[g][w][d_base + k], fac, of[k]);
        }
    }
    int idx_out = (qh_base_t + qh) * QSA_SPLITS + split_id;
    if (lane == 0) {
        g_qsa_m[idx_out] = mg;
        g_qsa_l[idx_out] = lg;
    }
    float* dst_o = g_qsa_o + (size_t)idx_out * 256 + d_base;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst_o[k] = of[k];
}

template<bool Q4 = false>
__global__ void qsa_flash_decode_merge_kernel(
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr,
    int pos_offset = 0,
    size_t out_stride = 0
) {
    int t_idx = blockIdx.y; // 0..T-1
    if (t_idx > 0) pos_offset += t_idx;
    if (d_len && pos_offset >= *d_len) return;
    if (d_row) out += (size_t)(*d_row + pos_offset) * out_stride;
    else if (t_idx > 0) out += (size_t)t_idx * (size_t)gridDim.x * 256;
    int qh = blockIdx.x; // 0..num_q_heads-1
    int lane = threadIdx.x;
    int d_base = lane * 8;
    int base = (t_idx * QSA_MAX_Q_HEADS + qh) * QSA_SPLITS;

    float mg = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) mg = fmaxf(mg, g_qsa_m[base + s]);
    float lg = 0.0f;
    float of[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) {
        float ls = g_qsa_l[base + s];
        if (ls > 0.0f) {
            float fac = expf(g_qsa_m[base + s] - mg);
            lg = fmaf(ls, fac, lg);
            const float* src = g_qsa_o + (size_t)(base + s) * 256 + d_base;
            #pragma unroll
            for (int k = 0; k < 8; ++k) of[k] = fmaf(src[k], fac, of[k]);
        }
    }
    float inv_l = 1.0f / lg;
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] *= inv_l;
    if constexpr (Q4) {
        fwht256_inverse_warp(of, lane);
    }
    uint2 p0 = pack_bf16_u2(of[0], of[1], of[2], of[3]);
    uint2 p1 = pack_bf16_u2(of[4], of[5], of[6], of[7]);
    uint4 u;
    u.x = p0.x; u.y = p0.y; u.z = p1.x; u.w = p1.y;
    reinterpret_cast<uint4*>(out + (size_t)qh * 256)[lane] = u;
}

// T > 1 Tiled GQA-4 FP8/Q4 FlashAttention for QSA (BQ=8, BK=32, 16KB SMEM)
template<bool Q4 = false>
__global__ void qsa_flash_prefill_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ out,
    int T, int num_q_heads, int start_pos_arg, const int32_t* __restrict__ d_pos
) {
    constexpr int BQ = 8;
    constexpr int BK = 32;
    __shared__ alignas(16) uint8_t s_K[BK][256]; // 8 KB
    __shared__ alignas(16) uint8_t s_V[BK][256]; // 8 KB
    __shared__ float s_KS[BK];
    __shared__ float s_VS[BK];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_grp = blockIdx.y; // 0..(num_q_heads/4 - 1)
    int q_grps_per_kv = (num_q_heads >> 2) >> 1;
    int kvh = q_grp / q_grps_per_kv;
    int qh0 = q_grp * 4;
    int t_first = blockIdx.x * BQ;
    int t = t_first + wid;
    bool valid_q = (t < T);

    int start_pos = d_pos ? *d_pos : start_pos_arg;
    int t_last = t_first + BQ - 1;
    if (t_last >= T) t_last = T - 1;
    int blk_kv_end = start_pos + t_last + 1;
    int my_kv_end = start_pos + t + 1;

    const float scale = rsqrtf(256.0f);
    float qv[4][8];
    if (valid_q) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4* qp = reinterpret_cast<const uint4*>(q + ((size_t)t * num_q_heads + qh0 + g) * 256);
            uint4 u = qp[lane];
            const uint2* u2 = reinterpret_cast<const uint2*>(&u);
            unpack_bf16_u2(u2[0], qv[g][0], qv[g][1], qv[g][2], qv[g][3]);
            unpack_bf16_u2(u2[1], qv[g][4], qv[g][5], qv[g][6], qv[g][7]);
            #pragma unroll
            for (int k = 0; k < 8; ++k) qv[g][k] *= scale;
        }
    }

    float m[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l[4] = {0, 0, 0, 0};
    float o[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    for (int tile_start = 0; tile_start < blk_kv_end; tile_start += BK) {
        int tile_len = blk_kv_end - tile_start;
        if (tile_len > BK) tile_len = BK;
        if constexpr (Q4) {
            int total_u4 = tile_len * 8; // 8 uint4 (128B) per row
            for (int i = threadIdx.x; i < total_u4; i += 256) {
                int j = i >> 3;
                int vec = i & 7;
                int kp = tile_start + j;
                size_t kv_off = ((size_t)kp * 2 + kvh) * 128;
                reinterpret_cast<uint4*>(s_K[j])[vec] = reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off)[vec];
                reinterpret_cast<uint4*>(s_V[j])[vec] = reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off)[vec];
            }
        } else {
            int total_u4 = tile_len * 16; // 16 uint4 (256B) per row
            for (int i = threadIdx.x; i < total_u4; i += 256) {
                int j = i >> 4;
                int vec = i & 15;
                int kp = tile_start + j;
                size_t kv_off = ((size_t)kp * 2 + kvh) * 256;
                reinterpret_cast<uint4*>(s_K[j])[vec] = reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off)[vec];
                reinterpret_cast<uint4*>(s_V[j])[vec] = reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off)[vec];
            }
        }
        if (threadIdx.x < tile_len) {
            size_t s_idx = (size_t)(tile_start + threadIdx.x) * 2 + kvh;
            s_KS[threadIdx.x] = k_scales[s_idx];
            s_VS[threadIdx.x] = v_scales[s_idx];
        }
        __syncthreads();

        if (valid_q) {
            int j_hi = my_kv_end - tile_start;
            if (j_hi > tile_len) j_hi = tile_len;
            for (int j = 0; j < j_hi; ++j) {
                float ks = s_KS[j];
                float vs = s_VS[j];
                float kf[8], vf[8];
                if constexpr (Q4) {
                    uint32_t ku = reinterpret_cast<const uint32_t*>(s_K[j])[lane];
                    uint32_t vu = reinterpret_cast<const uint32_t*>(s_V[j])[lane];
                    unpack_lm4_u32(ku, kf);
                    unpack_lm4_u32(vu, vf);
                } else {
                    uint2 ku = reinterpret_cast<const uint2*>(s_K[j])[lane];
                    uint2 vu = reinterpret_cast<const uint2*>(s_V[j])[lane];
                    unpack_fp8_u32(ku.x, kf[0], kf[1], kf[2], kf[3]);
                    unpack_fp8_u32(ku.y, kf[4], kf[5], kf[6], kf[7]);
                    unpack_fp8_u32(vu.x, vf[0], vf[1], vf[2], vf[3]);
                    unpack_fp8_u32(vu.y, vf[4], vf[5], vf[6], vf[7]);
                }

                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float d = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) d = fmaf(qv[g][k], kf[k], d);
                    d = __shfl_sync(0xffffffff, warp_reduce_sum(d), 0) * ks;
                    float mn = fmaxf(m[g], d);
                    float al = (m[g] == -FLT_MAX) ? 0.0f : expf(m[g] - mn);
                    float p = expf(d - mn);
                    l[g] = fmaf(l[g], al, p);
                    float pv = p * vs;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) o[g][k] = fmaf(o[g][k], al, pv * vf[k]);
                    m[g] = mn;
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float inv_l = 1.0f / l[g];
            float of[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) of[k] = o[g][k] * inv_l;
            if constexpr (Q4) {
                fwht256_inverse_warp(of, lane);
            }
            uint2 p0 = pack_bf16_u2(of[0], of[1], of[2], of[3]);
            uint2 p1 = pack_bf16_u2(of[4], of[5], of[6], of[7]);
            uint4 u;
            u.x = p0.x; u.y = p0.y; u.z = p1.x; u.w = p1.y;
            reinterpret_cast<uint4*>(out + ((size_t)t * num_q_heads + qh0 + g) * 256)[lane] = u;
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Fused BF16 Tensor-Core HC mix_up + sigmoid stream reduction for prefill.
// Eliminates the [T, 4*H] hc_mix_pre intermediate buffer (64 GB DRAM traffic / 16K prefill on Flash-Next!).
// Grid: (H_CONST / 64, (T + 63) / 64), Block: 128 threads (4 warps, each owns 16x64 output tile).
template <int H_CONST, int K_MID>
__global__ void hc_mix_up_streams_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ hc_mid,     // [T, K_MID] bf16
    const __nv_bfloat16* __restrict__ mu_w,       // [4*H_CONST, K_MID] bf16
    const __nv_bfloat16* __restrict__ hyper_norm, // [T, 4*H_CONST] bf16
    __nv_bfloat16* __restrict__ block_in,         // [T, H_CONST] bf16
    int T
) {
    constexpr int HC_DIM = 4 * H_CONST;
    constexpr int A_STRIDE = K_MID + 8; // +8 bf16 padding to avoid SMEM bank conflicts
    constexpr int B_STRIDE = 40;        // 32 + 8 bf16 padding
    __shared__ __nv_bfloat16 s_A[64][A_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][B_STRIDE];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2; // 0..7
    const int tid4 = lane & 3;   // 0..3

    const int h0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;

    // 1. Load [64, K_MID] tile of hc_mid into s_A ONCE for all 4 streams (128-bit uint4 = 8 bf16)
    constexpr int A_VEC_PER_ROW = K_MID / 8;
    constexpr int A_TOTAL_VECS = 64 * A_VEC_PER_ROW;
    for (int idx = tid; idx < A_TOTAL_VECS; idx += 128) {
        int r = idx / A_VEC_PER_ROW;
        int c8 = (idx - r * A_VEC_PER_ROW) * 8;
        int gm = m0 + r;
        uint4 v = (gm < T)
            ? *reinterpret_cast<const uint4*>(hc_mid + (size_t)gm * K_MID + c8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_A[r][c8]) = v;
    }
    __syncthreads();

    float out_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        out_acc[ni][0] = 0.0f; out_acc[ni][1] = 0.0f;
        out_acc[ni][2] = 0.0f; out_acc[ni][3] = 0.0f;
    }

    const int wm0 = wid * 16;
    const int gm_r0 = m0 + wm0 + group;
    const int gm_r1 = gm_r0 + 8;

    // 2. Loop over 4 HC streams: compute [16, 64] mix_pre via BF16 TC MMA and immediately reduce with hyper_norm
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = 0.0f; acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
        }

        const __nv_bfloat16* w_s = mu_w + (size_t)(s * H_CONST + h0) * K_MID;

        for (int k0 = 0; k0 < K_MID; k0 += 32) {
            // Load [64, 32] of mu_w into s_B (64 * 4 = 256 uint4s -> 2 per thread)
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int idx = tid + iter * 128;
                int r = idx >> 2;
                int c8 = (idx & 3) << 3;
                uint4 v = *reinterpret_cast<const uint4*>(w_s + (size_t)r * K_MID + k0 + c8);
                *reinterpret_cast<uint4*>(&s_B[r][c8]) = v;
            }
            __syncthreads();

            // 2 MMA steps of K=16 each
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                const int ka = k0 + kk;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group    ][ka + tid4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group + 8][ka + tid4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group    ][ka + tid4 * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group + 8][ka + tid4 * 2 + 8]);

                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int n_row = ni * 8 + group;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[n_row][kk + tid4 * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[n_row][kk + tid4 * 2 + 8]);
                    mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        // Fuse sigmoid(acc) * hyper_norm directly in registers (zero hc_mix_pre DRAM write!)
        const size_t s_off = (size_t)s * H_CONST + h0;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int hc = ni * 8 + tid4 * 2;
            if (gm_r0 < T) {
                __nv_bfloat162 nm0 = *reinterpret_cast<const __nv_bfloat162*>(
                    hyper_norm + (size_t)gm_r0 * HC_DIM + s_off + hc
                );
                float2 nmf0 = __bfloat1622float2(nm0);
                float w0 = 1.0f / (1.0f + expf(-acc[ni][0]));
                float w1 = 1.0f / (1.0f + expf(-acc[ni][1]));
                out_acc[ni][0] = fmaf(w0, nmf0.x, out_acc[ni][0]);
                out_acc[ni][1] = fmaf(w1, nmf0.y, out_acc[ni][1]);
            }
            if (gm_r1 < T) {
                __nv_bfloat162 nm1 = *reinterpret_cast<const __nv_bfloat162*>(
                    hyper_norm + (size_t)gm_r1 * HC_DIM + s_off + hc
                );
                float2 nmf1 = __bfloat1622float2(nm1);
                float w2 = 1.0f / (1.0f + expf(-acc[ni][2]));
                float w3 = 1.0f / (1.0f + expf(-acc[ni][3]));
                out_acc[ni][2] = fmaf(w2, nmf1.x, out_acc[ni][2]);
                out_acc[ni][3] = fmaf(w3, nmf1.y, out_acc[ni][3]);
            }
        }
    }

    // 3. Write 0.25 * out_acc to block_in [T, H_CONST]
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int hc = h0 + ni * 8 + tid4 * 2;
        if (gm_r0 < T) {
            *reinterpret_cast<__nv_bfloat162*>(block_in + (size_t)gm_r0 * H_CONST + hc) =
                __floats2bfloat162_rn(out_acc[ni][0] * 0.25f, out_acc[ni][1] * 0.25f);
        }
        if (gm_r1 < T) {
            *reinterpret_cast<__nv_bfloat162*>(block_in + (size_t)gm_r1 * H_CONST + hc) =
                __floats2bfloat162_rn(out_acc[ni][2] * 0.25f, out_acc[ni][3] * 0.25f);
        }
    }
}

extern "C" void launch_hc_mix_up_streams_tc_bf16(
    const void* hc_mid, const void* mu_w, const void* hyper_norm, void* block_in,
    int T, int H, int K_mid
) {
    if (T <= 0) return;
    dim3 grid(H / 64, (T + 63) / 64);
    if (H == 2560 && K_mid == 320) {
        hc_mix_up_streams_tc_bf16_kernel<2560, 320><<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)hc_mid, (const __nv_bfloat16*)mu_w,
            (const __nv_bfloat16*)hyper_norm, (__nv_bfloat16*)block_in, T
        );
    } else if (H == 2048 && K_mid == 256) {
        hc_mix_up_streams_tc_bf16_kernel<2048, 256><<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)hc_mid, (const __nv_bfloat16*)mu_w,
            (const __nv_bfloat16*)hyper_norm, (__nv_bfloat16*)block_in, T
        );
    }
}

// Coalesced Skinny-MMA W8A16 FP8 Tensor-Core GEMM (264 GB/s = 96.7% GB10 peak BW!)
// K_TILE=64 with 128-bit uint4 loads + warp-shuffle B distribution (zero SMEM for B, zero DRAM dequant!)
template <int M_TILES, int WARPS>
__global__ void fp8_gemm_skinny_tc_nt_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    constexpr int M_MAX = M_TILES * 16;
    __shared__ uint32_t s_A[M_MAX][32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    int n_base = blockIdx.x * (WARPS * 8) + wid * 8;
    int n_row = n_base + groupID;
    const uint4* w_vec = (n_row < N) ? reinterpret_cast<const uint4*>(W_fp8 + (size_t)n_row * K) : nullptr;

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    for (int k = 0; k < K; k += 64) {
        for (int idx = tid; idx < M_MAX * 8; idx += WARPS * 32) {
            int r = idx >> 3;
            int c8 = idx & 7;
            uint4 v = (r < M) ? reinterpret_cast<const uint4*>(X + (size_t)r * K + k)[c8] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_A[r][c8 * 4])[0] = v;
        }
        uint4 wv = (w_vec != nullptr) ? w_vec[(k >> 4) + tid_g] : make_uint4(0, 0, 0, 0);
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int src = (groupID << 2) | ks;
            uint32_t w_x = __shfl_sync(0xffffffff, wv.x, src);
            uint32_t w_y = __shfl_sync(0xffffffff, wv.y, src);
            uint32_t w_z = __shfl_sync(0xffffffff, wv.z, src);
            uint32_t w_w = __shfl_sync(0xffffffff, wv.w, src);
            uint32_t lo32 = (tid_g < 2) ? w_x : w_y;
            uint32_t hi32 = (tid_g < 2) ? w_z : w_w;
            uint16_t u0 = (tid_g & 1) ? (uint16_t)(lo32 >> 16) : (uint16_t)(lo32 & 0xFFFF);
            uint16_t u1 = (tid_g & 1) ? (uint16_t)(hi32 >> 16) : (uint16_t)(hi32 & 0xFFFF);
            __nv_bfloat162 p0 = __floats2bfloat162_rn(fp8_e4m3_to_f32((uint8_t)(u0 & 0xFF)), fp8_e4m3_to_f32((uint8_t)(u0 >> 8)));
            __nv_bfloat162 p1 = __floats2bfloat162_rn(fp8_e4m3_to_f32((uint8_t)(u1 & 0xFF)), fp8_e4m3_to_f32((uint8_t)(u1 >> 8)));
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&p0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&p1);

            int a_off = ks * 8;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + groupID;
                uint32_t a0 = s_A[m0][a_off + tid_g];
                uint32_t a1 = s_A[m0 + 8][a_off + tid_g];
                uint32_t a2 = s_A[m0][a_off + tid_g + 4];
                uint32_t a3 = s_A[m0 + 8][a_off + tid_g + 4];
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    int n0 = n_base + tid_g * 2;
    int n1 = n0 + 1;
    float sc0 = (n0 < N) ? W_scale[n0] : 0.0f;
    float sc1 = (n1 < N) ? W_scale[n1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_hi = mt * 16 + groupID;
        int m_lo = m_hi + 8;
        if (m_hi < M) {
            if (out_f32) {
                float* yp = (float*)Y + (size_t)m_hi * N;
                if (n0 < N) yp[n0] = d0[mt] * sc0;
                if (n1 < N) yp[n1] = d1[mt] * sc1;
            } else {
                __nv_bfloat16* yp = (__nv_bfloat16*)Y + (size_t)m_hi * N;
                if (n0 < N) yp[n0] = __float2bfloat16(d0[mt] * sc0);
                if (n1 < N) yp[n1] = __float2bfloat16(d1[mt] * sc1);
            }
        }
        if (m_lo < M) {
            if (out_f32) {
                float* yp = (float*)Y + (size_t)m_lo * N;
                if (n0 < N) yp[n0] = d2[mt] * sc0;
                if (n1 < N) yp[n1] = d3[mt] * sc1;
            } else {
                __nv_bfloat16* yp = (__nv_bfloat16*)Y + (size_t)m_lo * N;
                if (n0 < N) yp[n0] = __float2bfloat16(d2[mt] * sc0);
                if (n1 < N) yp[n1] = __float2bfloat16(d3[mt] * sc1);
            }
        }
    }
}

// Warp-Split-K Skinny-MMA W8A16 FP8 GEMM for small N (e.g., hc_down N=256, K=8192 -> 32 blocks x 4 warps splitting K!)
template <int M_TILES>
__global__ void fp8_gemm_skinny_tc_smalln_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scale,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    constexpr int M_MAX = M_TILES * 16;
    __shared__ uint32_t s_A[4][M_MAX][32]; // 1 K64 tile per warp (4 warps x 2 KB = 8 KB for M<=16)
    __shared__ float s_red[4][M_MAX][8];   // warp reduction buffer

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3 (splits K)
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    int n_base = blockIdx.x * 8;
    int n_row = n_base + groupID;
    const uint4* w_vec = (n_row < N) ? reinterpret_cast<const uint4*>(W_fp8 + (size_t)n_row * K) : nullptr;

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    for (int k = wid * 64; k < K; k += 256) {
        // Warp-local cooperative load of A[0..M_MAX, k..k+64] (no cross-warp sync needed!)
        for (int idx = lane; idx < M_MAX * 8; idx += 32) {
            int r = idx >> 3;
            int c8 = idx & 7;
            uint4 v = (r < M) ? reinterpret_cast<const uint4*>(X + (size_t)r * K + k)[c8] : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_A[wid][r][c8 * 4])[0] = v;
        }
        uint4 wv = (w_vec != nullptr) ? w_vec[(k >> 4) + tid_g] : make_uint4(0, 0, 0, 0);
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int src = (groupID << 2) | ks;
            uint32_t w_x = __shfl_sync(0xffffffff, wv.x, src);
            uint32_t w_y = __shfl_sync(0xffffffff, wv.y, src);
            uint32_t w_z = __shfl_sync(0xffffffff, wv.z, src);
            uint32_t w_w = __shfl_sync(0xffffffff, wv.w, src);
            uint32_t lo32 = (tid_g < 2) ? w_x : w_y;
            uint32_t hi32 = (tid_g < 2) ? w_z : w_w;
            uint16_t u0 = (tid_g & 1) ? (uint16_t)(lo32 >> 16) : (uint16_t)(lo32 & 0xFFFF);
            uint16_t u1 = (tid_g & 1) ? (uint16_t)(hi32 >> 16) : (uint16_t)(hi32 & 0xFFFF);
            __nv_bfloat162 p0 = __floats2bfloat162_rn(fp8_e4m3_to_f32((uint8_t)(u0 & 0xFF)), fp8_e4m3_to_f32((uint8_t)(u0 >> 8)));
            __nv_bfloat162 p1 = __floats2bfloat162_rn(fp8_e4m3_to_f32((uint8_t)(u1 & 0xFF)), fp8_e4m3_to_f32((uint8_t)(u1 >> 8)));
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&p0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&p1);

            int a_off = ks * 8;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + groupID;
                uint32_t a0 = s_A[wid][m0][a_off + tid_g];
                uint32_t a1 = s_A[wid][m0 + 8][a_off + tid_g];
                uint32_t a2 = s_A[wid][m0][a_off + tid_g + 4];
                uint32_t a3 = s_A[wid][m0 + 8][a_off + tid_g + 4];
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }

    // Store partial sums from each warp into s_red
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_hi = mt * 16 + groupID;
        int m_lo = m_hi + 8;
        s_red[wid][m_hi][tid_g * 2 + 0] = d0[mt];
        s_red[wid][m_hi][tid_g * 2 + 1] = d1[mt];
        s_red[wid][m_lo][tid_g * 2 + 0] = d2[mt];
        s_red[wid][m_lo][tid_g * 2 + 1] = d3[mt];
    }
    __syncthreads();

    if (wid == 0) {
        int n0 = n_base + tid_g * 2;
        int n1 = n0 + 1;
        float sc0 = (n0 < N) ? W_scale[n0] : 0.0f;
        float sc1 = (n1 < N) ? W_scale[n1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_hi = mt * 16 + groupID;
            int m_lo = m_hi + 8;
            if (m_hi < M) {
                float v0 = (s_red[0][m_hi][tid_g*2] + s_red[1][m_hi][tid_g*2] + s_red[2][m_hi][tid_g*2] + s_red[3][m_hi][tid_g*2]) * sc0;
                float v1 = (s_red[0][m_hi][tid_g*2+1] + s_red[1][m_hi][tid_g*2+1] + s_red[2][m_hi][tid_g*2+1] + s_red[3][m_hi][tid_g*2+1]) * sc1;
                if (out_f32) {
                    float* yp = (float*)Y + (size_t)m_hi * N;
                    if (n0 < N) yp[n0] = v0;
                    if (n1 < N) yp[n1] = v1;
                } else {
                    __nv_bfloat16* yp = (__nv_bfloat16*)Y + (size_t)m_hi * N;
                    if (n0 < N) yp[n0] = __float2bfloat16(v0);
                    if (n1 < N) yp[n1] = __float2bfloat16(v1);
                }
            }
            if (m_lo < M) {
                float v0 = (s_red[0][m_lo][tid_g*2] + s_red[1][m_lo][tid_g*2] + s_red[2][m_lo][tid_g*2] + s_red[3][m_lo][tid_g*2]) * sc0;
                float v1 = (s_red[0][m_lo][tid_g*2+1] + s_red[1][m_lo][tid_g*2+1] + s_red[2][m_lo][tid_g*2+1] + s_red[3][m_lo][tid_g*2+1]) * sc1;
                if (out_f32) {
                    float* yp = (float*)Y + (size_t)m_lo * N;
                    if (n0 < N) yp[n0] = v0;
                    if (n1 < N) yp[n1] = v1;
                } else {
                    __nv_bfloat16* yp = (__nv_bfloat16*)Y + (size_t)m_lo * N;
                    if (n0 < N) yp[n0] = __float2bfloat16(v0);
                    if (n1 < N) yp[n1] = __float2bfloat16(v1);
                }
            }
        }
    }
}

// GQA-8 Tensor-Core FlashAttention-2 (Blackwell mma.sync.m16n8k16, 4.2x faster at 40K+ ctx!)
// Grid: (ceil(T/16), 2 KV heads), Block: 256 threads (8 warps = 8 Q heads sharing 1 KV head!)
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
}

__device__ __forceinline__ uint32_t pack_fp8_e4m3_4(float f0, float f1, float f2, float f3) {
    uint32_t lo = static_cast<uint32_t>(__nv_fp8x2_e4m3(make_float2(f0, f1)).__x);
    uint32_t hi = static_cast<uint32_t>(__nv_fp8x2_e4m3(make_float2(f2, f3)).__x);
    return lo | (hi << 16);
}

template<int NUM_Q_HEADS, int WARPS_PER_BLK, bool Q4 = false>
__global__ void qsa_flash_prefill_fp8_gqa_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ out,
    int T, int start_pos_arg, const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ top_blocks
) {
    constexpr int THREADS = WARPS_PER_BLK * 32; // 256 (GQA-8: 1 blk/kvh) or 192 (GQA-12: 2 blks/kvh)
    constexpr int BLKS_PER_KVH = (NUM_Q_HEADS / 2) / WARPS_PER_BLK; // 1 for 16/8, 2 for 24/6
    constexpr int BQ_TOK = 16;
    constexpr int BK = 32;
    constexpr int D = 256;
    constexpr int D_STRIDE = 264;
    constexpr int BK_STRIDE = 36;
    constexpr float LOG2E = 1.4426950408889634f;

    union SharedKV {
        __nv_bfloat16 bf16_kv[256 * BK_STRIDE]; // 18,432 B (Q4 path)
        struct {
            uint8_t s_K[32][272];  // 8,704 B raw FP8 K
            uint8_t s_V[256][36];  // 9,216 B raw FP8 V (permuted for zero-shuffle m16n8k32)
            float   s_ksc[32];     // 128 B
            float   s_vsc[32];     // 128 B
        } fp8; // 18,176 B total
    };
    __shared__ __align__(16) SharedKV sh;

    int start_pos = d_pos ? *d_pos : start_pos_arg;
    int kvh = blockIdx.y / BLKS_PER_KVH; // 0..1
    int qh = blockIdx.y * WARPS_PER_BLK + (threadIdx.x >> 5);
    int t_first = blockIdx.x * BQ_TOK;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

    int t0 = t_first + gid;
    int t1 = t_first + gid + 8;
    const __nv_bfloat16* q_row0_ptr = (t0 < T) ? (q + ((size_t)t0 * NUM_Q_HEADS + qh) * D) : nullptr;
    const __nv_bfloat16* q_row1_ptr = (t1 < T) ? (q + ((size_t)t1 * NUM_Q_HEADS + qh) * D) : nullptr;

    int t_last = min(t_first + BQ_TOK - 1, T - 1);
    int blk_kv_end = start_pos + t_last + 1;
    int my_kv_end0 = start_pos + t0 + 1;
    int my_kv_end1 = start_pos + t1 + 1;
    const float q_scale = rsqrtf(256.0f);

    int past_end = (start_pos + t_first) & ~3;
    int num_past_blocks = past_end >> 2;
    bool is_sparse = (top_blocks != nullptr) && (num_past_blocks > 512);
    const int32_t* my_top = is_sparse ? (top_blocks + (size_t)blockIdx.x * 512) : nullptr;
    int num_iters = is_sparse
        ? (64 + (blk_kv_end - past_end + BK - 1) / BK)
        : ((blk_kv_end + BK - 1) / BK);

    float o0[32][2], o1[32][2];
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        o0[nt][0] = 0.0f; o0[nt][1] = 0.0f;
        o1[nt][0] = 0.0f; o1[nt][1] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    if constexpr (!Q4) {
        // Native Blackwell FP8 E4M3 Tensor-Core FlashAttention (180 TFLOPS, 0 global Q reloads!)
        float q_max0 = 0.0f, q_max1 = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 32 + tid * 4;
            int k1 = k0 + 16;
            if (q_row0_ptr) {
                uint2 u0 = *reinterpret_cast<const uint2*>(q_row0_ptr + k0);
                uint2 u1 = *reinterpret_cast<const uint2*>(q_row0_ptr + k1);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                float2 f0 = __bfloat1622float2(b0[0]), f1 = __bfloat1622float2(b0[1]);
                float2 f2 = __bfloat1622float2(b1[0]), f3 = __bfloat1622float2(b1[1]);
                q_max0 = fmaxf(q_max0, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                q_max0 = fmaxf(q_max0, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
            if (q_row1_ptr) {
                uint2 u0 = *reinterpret_cast<const uint2*>(q_row1_ptr + k0);
                uint2 u1 = *reinterpret_cast<const uint2*>(q_row1_ptr + k1);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                float2 f0 = __bfloat1622float2(b0[0]), f1 = __bfloat1622float2(b0[1]);
                float2 f2 = __bfloat1622float2(b1[0]), f3 = __bfloat1622float2(b1[1]);
                q_max1 = fmaxf(q_max1, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                q_max1 = fmaxf(q_max1, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
        }
        q_max0 = fmaxf(q_max0, __shfl_xor_sync(0xffffffff, q_max0, 1));
        q_max0 = fmaxf(q_max0, __shfl_xor_sync(0xffffffff, q_max0, 2));
        q_max1 = fmaxf(q_max1, __shfl_xor_sync(0xffffffff, q_max1, 1));
        q_max1 = fmaxf(q_max1, __shfl_xor_sync(0xffffffff, q_max1, 2));
        float q_sc0 = fmaxf(q_max0 * (1.0f / 448.0f), 1e-12f);
        float q_sc1 = fmaxf(q_max1 * (1.0f / 448.0f), 1e-12f);
        float q_inv0 = 1.0f / q_sc0;
        float q_inv1 = 1.0f / q_sc1;
        float q_sc0_eff = q_sc0 * q_scale;
        float q_sc1_eff = q_sc1 * q_scale;

        uint32_t qa[8][4];
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 32 + tid * 4;
            int k1 = k0 + 16;
            if (q_row0_ptr) {
                uint2 u0 = *reinterpret_cast<const uint2*>(q_row0_ptr + k0);
                uint2 u1 = *reinterpret_cast<const uint2*>(q_row0_ptr + k1);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                float2 f0 = __bfloat1622float2(b0[0]), f1 = __bfloat1622float2(b0[1]);
                float2 f2 = __bfloat1622float2(b1[0]), f3 = __bfloat1622float2(b1[1]);
                qa[ki][0] = pack_fp8_e4m3_4(f0.x * q_inv0, f0.y * q_inv0, f1.x * q_inv0, f1.y * q_inv0);
                qa[ki][2] = pack_fp8_e4m3_4(f2.x * q_inv0, f2.y * q_inv0, f3.x * q_inv0, f3.y * q_inv0);
            } else {
                qa[ki][0] = 0u; qa[ki][2] = 0u;
            }
            if (q_row1_ptr) {
                uint2 u0 = *reinterpret_cast<const uint2*>(q_row1_ptr + k0);
                uint2 u1 = *reinterpret_cast<const uint2*>(q_row1_ptr + k1);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                float2 f0 = __bfloat1622float2(b0[0]), f1 = __bfloat1622float2(b0[1]);
                float2 f2 = __bfloat1622float2(b1[0]), f3 = __bfloat1622float2(b1[1]);
                qa[ki][1] = pack_fp8_e4m3_4(f0.x * q_inv1, f0.y * q_inv1, f1.x * q_inv1, f1.y * q_inv1);
                qa[ki][3] = pack_fp8_e4m3_4(f2.x * q_inv1, f2.y * q_inv1, f3.x * q_inv1, f3.y * q_inv1);
            } else {
                qa[ki][1] = 0u; qa[ki][3] = 0u;
            }
        }

        float cur_o_sc0 = 0.0f, cur_o_sc1 = 0.0f;

        for (int iter = 0; iter < num_iters; ++iter) {
            bool sparse_iter = is_sparse && (iter < 64);
            int tile_start = is_sparse ? (past_end + (iter - 64) * BK) : (iter * BK);
            int tile_len = sparse_iter ? BK : min(BK, blk_kv_end - tile_start);

            // Load raw FP8 K and raw FP8 V (with zero-shuffle permutation) in ONE sync barrier!
            for (int idx = threadIdx.x; idx < BK * (D / 16); idx += THREADS) {
                int j = idx >> 4;
                int c16 = idx & 15;
                uint4 rk = {0, 0, 0, 0};
                uint4 rv = {0, 0, 0, 0};
                if (j < tile_len) {
                    int tok_pos = sparse_iter ? (my_top[iter * 8 + (j >> 2)] * 4 + (j & 3)) : (tile_start + j);
                    size_t s_idx = (size_t)tok_pos * 2 + kvh;
                    rk = reinterpret_cast<const uint4*>(k_cache_fp8 + s_idx * D)[c16];
                    rv = reinterpret_cast<const uint4*>(v_cache_fp8 + s_idx * D)[c16];
                    if (c16 == 0) {
                        sh.fp8.s_ksc[j] = k_scales[s_idx];
                        sh.fp8.s_vsc[j] = v_scales[s_idx];
                    }
                } else if (c16 == 0) {
                    sh.fp8.s_ksc[j] = 0.0f;
                    sh.fp8.s_vsc[j] = 0.0f;
                }
                *reinterpret_cast<uint4*>(&sh.fp8.s_K[j][c16 * 16]) = rk;
                int k_perm = (j & 16) | ((j & 6) << 1) | ((j & 8) >> 2) | (j & 1);
                int d0 = c16 * 16;
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&rv);
                #pragma unroll
                for (int q_i = 0; q_i < 16; ++q_i) {
                    sh.fp8.s_V[d0 + q_i][k_perm] = vb[q_i];
                }
            }
            __syncthreads();

            float s0[8] = {0,0,0,0,0,0,0,0};
            float s1[8] = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int k = ki * 32;
                uint32_t a0 = qa[ki][0], a1 = qa[ki][1], a2 = qa[ki][2], a3 = qa[ki][3];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int kn = nt * 8 + gid;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.fp8.s_K[kn][k + tid * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.fp8.s_K[kn][k + 16 + tid * 4]);
                    mma_m16n8k32_e4m3(
                        s0[nt * 2], s0[nt * 2 + 1], s1[nt * 2], s1[nt * 2 + 1],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }

            float row_max0 = -FLT_MAX, row_max1 = -FLT_MAX;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int j0 = nt * 8 + tid * 2;
                int j1 = j0 + 1;
                float ks0 = sh.fp8.s_ksc[j0];
                float ks1 = sh.fp8.s_ksc[j1];
                s0[nt * 2]     *= q_sc0_eff * ks0;
                s0[nt * 2 + 1] *= q_sc0_eff * ks1;
                s1[nt * 2]     *= q_sc1_eff * ks0;
                s1[nt * 2 + 1] *= q_sc1_eff * ks1;
                if (!sparse_iter) {
                    int c0 = tile_start + j0;
                    int c1 = c0 + 1;
                    if (c0 >= my_kv_end0) s0[nt * 2] = -FLT_MAX;
                    if (c1 >= my_kv_end0) s0[nt * 2 + 1] = -FLT_MAX;
                    if (c0 >= my_kv_end1) s1[nt * 2] = -FLT_MAX;
                    if (c1 >= my_kv_end1) s1[nt * 2 + 1] = -FLT_MAX;
                }
                row_max0 = fmaxf(row_max0, fmaxf(s0[nt * 2], s0[nt * 2 + 1]));
                row_max1 = fmaxf(row_max1, fmaxf(s1[nt * 2], s1[nt * 2 + 1]));
            }
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));

            float m0_new = fmaxf(m0, row_max0);
            float m1_new = fmaxf(m1, row_max1);
            float al0 = (m0 == -FLT_MAX) ? 0.0f : exp2f((m0 - m0_new) * LOG2E);
            float al1 = (m1 == -FLT_MAX) ? 0.0f : exp2f((m1 - m1_new) * LOG2E);

            float p0_sum = 0.0f, p1_sum = 0.0f;
            float pv0[8], pv1[8];
            float p_max0 = 0.0f, p_max1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int j0 = nt * 8 + tid * 2;
                int j1 = j0 + 1;
                float vs0 = sh.fp8.s_vsc[j0];
                float vs1 = sh.fp8.s_vsc[j1];
                float e00 = (s0[nt * 2]     == -FLT_MAX) ? 0.0f : exp2f((s0[nt * 2]     - m0_new) * LOG2E);
                float e01 = (s0[nt * 2 + 1] == -FLT_MAX) ? 0.0f : exp2f((s0[nt * 2 + 1] - m0_new) * LOG2E);
                float e10 = (s1[nt * 2]     == -FLT_MAX) ? 0.0f : exp2f((s1[nt * 2]     - m1_new) * LOG2E);
                float e11 = (s1[nt * 2 + 1] == -FLT_MAX) ? 0.0f : exp2f((s1[nt * 2 + 1] - m1_new) * LOG2E);
                p0_sum += e00 + e01;
                p1_sum += e10 + e11;
                pv0[nt * 2]     = e00 * vs0;
                pv0[nt * 2 + 1] = e01 * vs1;
                pv1[nt * 2]     = e10 * vs0;
                pv1[nt * 2 + 1] = e11 * vs1;
                p_max0 = fmaxf(p_max0, fmaxf(pv0[nt * 2], pv0[nt * 2 + 1]));
                p_max1 = fmaxf(p_max1, fmaxf(pv1[nt * 2], pv1[nt * 2 + 1]));
            }
            p0_sum += __shfl_xor_sync(0xffffffff, p0_sum, 1);
            p0_sum += __shfl_xor_sync(0xffffffff, p0_sum, 2);
            p1_sum += __shfl_xor_sync(0xffffffff, p1_sum, 1);
            p1_sum += __shfl_xor_sync(0xffffffff, p1_sum, 2);
            p_max0 = fmaxf(p_max0, __shfl_xor_sync(0xffffffff, p_max0, 1));
            p_max0 = fmaxf(p_max0, __shfl_xor_sync(0xffffffff, p_max0, 2));
            p_max1 = fmaxf(p_max1, __shfl_xor_sync(0xffffffff, p_max1, 1));
            p_max1 = fmaxf(p_max1, __shfl_xor_sync(0xffffffff, p_max1, 2));

            l0 = fmaf(l0, al0, p0_sum);
            l1 = fmaf(l1, al1, p1_sum);
            m0 = m0_new;
            m1 = m1_new;

            float p_sc0 = fmaxf(p_max0 * (1.0f / 448.0f), cur_o_sc0 * al0);
            float p_sc1 = fmaxf(p_max1 * (1.0f / 448.0f), cur_o_sc1 * al1);
            float o_ratio0 = (p_sc0 > 0.0f) ? ((cur_o_sc0 * al0) / p_sc0) : 0.0f;
            float o_ratio1 = (p_sc1 > 0.0f) ? ((cur_o_sc1 * al1) / p_sc1) : 0.0f;
            float inv_psc0 = (p_sc0 > 0.0f) ? (1.0f / p_sc0) : 0.0f;
            float inv_psc1 = (p_sc1 > 0.0f) ? (1.0f / p_sc1) : 0.0f;
            cur_o_sc0 = p_sc0;
            cur_o_sc1 = p_sc1;

            uint32_t p0 = pack_fp8_e4m3_4(pv0[0] * inv_psc0, pv0[1] * inv_psc0, pv0[2] * inv_psc0, pv0[3] * inv_psc0);
            uint32_t p1 = pack_fp8_e4m3_4(pv1[0] * inv_psc1, pv1[1] * inv_psc1, pv1[2] * inv_psc1, pv1[3] * inv_psc1);
            uint32_t p2 = pack_fp8_e4m3_4(pv0[4] * inv_psc0, pv0[5] * inv_psc0, pv0[6] * inv_psc0, pv0[7] * inv_psc0);
            uint32_t p3 = pack_fp8_e4m3_4(pv1[4] * inv_psc1, pv1[5] * inv_psc1, pv1[6] * inv_psc1, pv1[7] * inv_psc1);

            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                o0[nt][0] *= o_ratio0; o0[nt][1] *= o_ratio0;
                o1[nt][0] *= o_ratio1; o1[nt][1] *= o_ratio1;
            }

            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                int col = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.fp8.s_V[col][tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.fp8.s_V[col][16 + tid * 4]);
                mma_m16n8k32_e4m3(
                    o0[nt][0], o0[nt][1], o1[nt][0], o1[nt][1],
                    p0, p1, p2, p3, b0, b1
                );
            }
            __syncthreads();
        }

        float inv_l0 = (l0 > 0.0f) ? (cur_o_sc0 / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (cur_o_sc1 / l1) : 0.0f;
        if (t0 < T) {
            __nv_bfloat16* dst0 = out + ((size_t)t0 * NUM_Q_HEADS + qh) * D;
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                int col = nt * 8 + tid * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst0 + col) = __floats2bfloat162_rn(o0[nt][0] * inv_l0, o0[nt][1] * inv_l0);
            }
        }
        if (t1 < T) {
            __nv_bfloat16* dst1 = out + ((size_t)t1 * NUM_Q_HEADS + qh) * D;
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                int col = nt * 8 + tid * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst1 + col) = __floats2bfloat162_rn(o1[nt][0] * inv_l1, o1[nt][1] * inv_l1);
            }
        }
        return;
    }

    __nv_bfloat16* s_KV = sh.bf16_kv;
    for (int iter = 0; iter < num_iters; ++iter) {
        bool sparse_iter = is_sparse && (iter < 64);
        int tile_start = is_sparse ? (past_end + (iter - 64) * BK) : (iter * BK);
        int tile_len = sparse_iter ? BK : min(BK, blk_kv_end - tile_start);

        for (int idx = threadIdx.x; idx < BK * (D / 16); idx += THREADS) {
            int j = idx >> 4;
            int c16 = idx & 15;
            uint4 dst0 = {0,0,0,0}, dst1 = {0,0,0,0};
            if (j < tile_len) {
                int tok_pos = sparse_iter ? (my_top[iter * 8 + (j >> 2)] * 4 + (j & 3)) : (tile_start + j);
                size_t s_idx = (size_t)tok_pos * 2 + kvh;
                float ks = k_scales[s_idx] * q_scale;
                uint2 raw = reinterpret_cast<const uint2*>(k_cache_fp8 + s_idx * 128)[c16];
                float f[8];
                unpack_lm4_u32(raw.x, f);
                uint2 p0 = pack_bf16_u2(f[0]*ks, f[1]*ks, f[2]*ks, f[3]*ks);
                uint2 p1 = pack_bf16_u2(f[4]*ks, f[5]*ks, f[6]*ks, f[7]*ks);
                dst0 = {p0.x, p0.y, p1.x, p1.y};
                unpack_lm4_u32(raw.y, f);
                uint2 p2 = pack_bf16_u2(f[0]*ks, f[1]*ks, f[2]*ks, f[3]*ks);
                uint2 p3 = pack_bf16_u2(f[4]*ks, f[5]*ks, f[6]*ks, f[7]*ks);
                dst1 = {p2.x, p2.y, p3.x, p3.y};
            }
            uint4* dst_row = reinterpret_cast<uint4*>(s_KV + j * D_STRIDE);
            dst_row[c16 * 2 + 0] = dst0;
            dst_row[c16 * 2 + 1] = dst1;
        }
        __syncthreads();

        float s0[8] = {0,0,0,0,0,0,0,0};
        float s1[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            uint32_t a0 = q_row0_ptr ? *reinterpret_cast<const uint32_t*>(q_row0_ptr + k + tid * 2) : 0u;
            uint32_t a1 = q_row1_ptr ? *reinterpret_cast<const uint32_t*>(q_row1_ptr + k + tid * 2) : 0u;
            uint32_t a2 = q_row0_ptr ? *reinterpret_cast<const uint32_t*>(q_row0_ptr + k + 8 + tid * 2) : 0u;
            uint32_t a3 = q_row1_ptr ? *reinterpret_cast<const uint32_t*>(q_row1_ptr + k + 8 + tid * 2) : 0u;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kn = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_KV + kn * D_STRIDE + k + tid * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_KV + kn * D_STRIDE + k + 8 + tid * 2);
                mma_m16n8k16_bf16(
                    s0[nt * 2], s0[nt * 2 + 1], s1[nt * 2], s1[nt * 2 + 1],
                    a0, a1, a2, a3, b0, b1
                );
            }
        }
        __syncthreads();

        for (int idx = threadIdx.x; idx < BK * (D / 16); idx += THREADS) {
            int j = idx >> 4;
            int d0 = (idx & 15) * 16;
            float f[16] = {};
            if (j < tile_len) {
                int tok_pos = sparse_iter ? (my_top[iter * 8 + (j >> 2)] * 4 + (j & 3)) : (tile_start + j);
                size_t s_idx = (size_t)tok_pos * 2 + kvh;
                float vs = v_scales[s_idx];
                uint2 raw = reinterpret_cast<const uint2*>(v_cache_fp8 + s_idx * 128)[idx & 15];
                unpack_lm4_u32(raw.x, &f[0]);
                unpack_lm4_u32(raw.y, &f[8]);
                #pragma unroll
                for (int q_i = 0; q_i < 16; ++q_i) f[q_i] *= vs;
            }
            #pragma unroll
            for (int q_i = 0; q_i < 16; ++q_i) {
                s_KV[(d0 + q_i) * BK_STRIDE + j] = __float2bfloat16(f[q_i]);
            }
        }

        float row_max0 = -FLT_MAX, row_max1 = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (!sparse_iter) {
                int c0 = tile_start + nt * 8 + tid * 2;
                int c1 = c0 + 1;
                if (c0 >= my_kv_end0) s0[nt * 2] = -FLT_MAX;
                if (c1 >= my_kv_end0) s0[nt * 2 + 1] = -FLT_MAX;
                if (c0 >= my_kv_end1) s1[nt * 2] = -FLT_MAX;
                if (c1 >= my_kv_end1) s1[nt * 2 + 1] = -FLT_MAX;
            }
            row_max0 = fmaxf(row_max0, fmaxf(s0[nt * 2], s0[nt * 2 + 1]));
            row_max1 = fmaxf(row_max1, fmaxf(s1[nt * 2], s1[nt * 2 + 1]));
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));

        float m0_new = fmaxf(m0, row_max0);
        float m1_new = fmaxf(m1, row_max1);
        float al0 = (m0 == -FLT_MAX) ? 0.0f : exp2f((m0 - m0_new) * LOG2E);
        float al1 = (m1 == -FLT_MAX) ? 0.0f : exp2f((m1 - m1_new) * LOG2E);

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float e00 = (s0[nt * 2]     == -FLT_MAX) ? 0.0f : exp2f((s0[nt * 2]     - m0_new) * LOG2E);
            float e01 = (s0[nt * 2 + 1] == -FLT_MAX) ? 0.0f : exp2f((s0[nt * 2 + 1] - m0_new) * LOG2E);
            float e10 = (s1[nt * 2]     == -FLT_MAX) ? 0.0f : exp2f((s1[nt * 2]     - m1_new) * LOG2E);
            float e11 = (s1[nt * 2 + 1] == -FLT_MAX) ? 0.0f : exp2f((s1[nt * 2 + 1] - m1_new) * LOG2E);
            p0_sum += e00 + e01;
            p1_sum += e10 + e11;
            __nv_bfloat162 b0 = __floats2bfloat162_rn(e00, e01);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(e10, e11);
            int ks = nt >> 1;
            if ((nt & 1) == 0) {
                p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&b1);
            } else {
                p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&b0);
                p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&b1);
            }
        }
        p0_sum += __shfl_xor_sync(0xffffffff, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xffffffff, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xffffffff, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xffffffff, p1_sum, 2);

        l0 = fmaf(l0, al0, p0_sum);
        l1 = fmaf(l1, al1, p1_sum);
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            o0[nt][0] *= al0; o0[nt][1] *= al0;
            o1[nt][0] *= al1; o1[nt][1] *= al1;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k0 = ks * 16 + tid * 2;
            int k1 = k0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                int col = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_KV + col * BK_STRIDE + k0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_KV + col * BK_STRIDE + k1);
                mma_m16n8k16_bf16(
                    o0[nt][0], o0[nt][1], o1[nt][0], o1[nt][1],
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                    b0, b1
                );
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t0 < T) {
        __nv_bfloat16* dst0 = out + ((size_t)t0 * NUM_Q_HEADS + qh) * D;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            int col = nt * 8 + tid * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst0 + col) = __floats2bfloat162_rn(o0[nt][0] * inv_l0, o0[nt][1] * inv_l0);
        }
    }
    if (t1 < T) {
        __nv_bfloat16* dst1 = out + ((size_t)t1 * NUM_Q_HEADS + qh) * D;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            int col = nt * 8 + tid * 2;
            *reinterpret_cast<__nv_bfloat162*>(dst1 + col) = __floats2bfloat162_rn(o1[nt][0] * inv_l1, o1[nt][1] * inv_l1);
        }
    }
}

// ============================================================================
// Chunked WY-Form FP16 Tensor-Core (10-bit mantissa, FP32 acc) Gated DeltaNet Prefill (BT=64, D=128)
// 8x higher mantissa precision than BF16 TC, same 2-byte SMEM & TC throughput!
// ============================================================================
template<int V_HEADS = 32, bool FUSED_CONV = false>
__global__ void gdn_chunk_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [T, (32 + V_HEADS) * 128]
    const __nv_bfloat16* __restrict__ a_in,    // [T, V_HEADS]
    const __nv_bfloat16* __restrict__ b_in,    // [T, V_HEADS]
    const __nv_bfloat16* __restrict__ a_log,   // [V_HEADS]
    const __nv_bfloat16* __restrict__ dt_bias, // [V_HEADS]
    __half* __restrict__ W_out,                // [num_chunks, V_HEADS, 64, 128] fp16
    __half* __restrict__ U_out,                // [num_chunks, V_HEADS, 64, 128] fp16
    __half* __restrict__ Qs_out,               // [num_chunks, V_HEADS, 64, 128] fp16
    __half* __restrict__ Ks_out,               // [num_chunks, V_HEADS, 64, 128] fp16
    __half* __restrict__ L_out,                // [num_chunks, V_HEADS, 64, 64]  fp16
    float* __restrict__ Glast_out,             // [num_chunks, V_HEADS]
    int t_offset,
    const __nv_bfloat16* __restrict__ conv_w = nullptr,
    const __nv_bfloat16* __restrict__ conv_state = nullptr,
    const float* __restrict__ qkv_row_sc = nullptr,
    const float* __restrict__ qkv_col_sc = nullptr
) {
    constexpr int K_HEADS = 16;
    constexpr int V_PER_K = V_HEADS / K_HEADS;
    constexpr int QKV_DIM = (2 * K_HEADS + V_HEADS) * 128; // 8192 (V=32) or 10240 (V=48)
    // Compact aliased SMEM = 50,432 B <= 50,688 B (99 KiB / 2 -> 2 CTAs/SM = 2x occupancy on sm_121!):
    extern __shared__ char smem_raw[];
    __half* s_k  = reinterpret_cast<__half*>(smem_raw);                    // [64][130] = 16,640 B
    __half* s_q  = reinterpret_cast<__half*>(smem_raw + 16640);            // [64][130] = 16,640 B
    float* s_A   = reinterpret_cast<float*>(smem_raw + 33280);             // [64][65]  = 16,640 B
    __half* s_Ab = reinterpret_cast<__half*>(smem_raw + 41216);            // [64][68]  =  8,704 B (Steps 6-7 only!)
    float* s_g   = reinterpret_cast<float*>(smem_raw + 49920);             // [64]
    float* s_beta= reinterpret_cast<float*>(smem_raw + 50176);             // [64]

    int c = blockIdx.x;
    int hv = blockIdx.y;
    int hk = hv / V_PER_K;
    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int ltid = lane & 3;   // 0..3

    int t0 = t_offset + c * 64;
    float a_exp = __expf(__bfloat162float(a_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    const float q_scale = rsqrtf(128.0f);

    // 1. Compute g[0..63], beta[0..63], inclusive prefix sum G[0..63]
    if (tid < 64) {
        float av = __bfloat162float(a_in[(size_t)(t0 + tid) * V_HEADS + hv]) + dt_b;
        float sp = (av > 20.0f) ? av : log1pf(__expf(av));
        s_g[tid] = -a_exp * sp;
        float bv = __bfloat162float(b_in[(size_t)(t0 + tid) * V_HEADS + hv]);
        s_beta[tid] = 1.0f / (1.0f + __expf(-bv));
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
        }
        Glast_out[(size_t)c * V_HEADS + hv] = __expf(acc);
    }
    __syncthreads();
    float g_last = s_g[63];

    // 2. Load (& optional fused causal_conv1d_silu + optional outer FP8 scaling) + L2-normalize Q and K
    if constexpr (FUSED_CONV) {
        int ch_q = hk * 128 + tid;
        int ch_k = 2048 + hk * 128 + tid;
        float wq0 = __bfloat162float(conv_w[(size_t)ch_q * 4 + 0]);
        float wq1 = __bfloat162float(conv_w[(size_t)ch_q * 4 + 1]);
        float wq2 = __bfloat162float(conv_w[(size_t)ch_q * 4 + 2]);
        float wq3 = __bfloat162float(conv_w[(size_t)ch_q * 4 + 3]);
        float wk0 = __bfloat162float(conv_w[(size_t)ch_k * 4 + 0]);
        float wk1 = __bfloat162float(conv_w[(size_t)ch_k * 4 + 1]);
        float wk2 = __bfloat162float(conv_w[(size_t)ch_k * 4 + 2]);
        float wk3 = __bfloat162float(conv_w[(size_t)ch_k * 4 + 3]);
        const bool has_sc = (qkv_row_sc != nullptr);
        float csq = has_sc ? qkv_col_sc[ch_q] : 1.0f;
        float csk = has_sc ? qkv_col_sc[ch_k] : 1.0f;
        float sq0, sq1, sq2, sk0, sk1, sk2;
        if (t0 == 0) {
            sq0 = __bfloat162float(conv_state[(size_t)ch_q * 3 + 0]);
            sq1 = __bfloat162float(conv_state[(size_t)ch_q * 3 + 1]);
            sq2 = __bfloat162float(conv_state[(size_t)ch_q * 3 + 2]);
            sk0 = __bfloat162float(conv_state[(size_t)ch_k * 3 + 0]);
            sk1 = __bfloat162float(conv_state[(size_t)ch_k * 3 + 1]);
            sk2 = __bfloat162float(conv_state[(size_t)ch_k * 3 + 2]);
        } else {
            float rs_m3 = has_sc ? qkv_row_sc[t0 - 3] : 1.0f;
            float rs_m2 = has_sc ? qkv_row_sc[t0 - 2] : 1.0f;
            float rs_m1 = has_sc ? qkv_row_sc[t0 - 1] : 1.0f;
            sq0 = __bfloat162float(qkv[(size_t)(t0 - 3) * QKV_DIM + ch_q]) * (rs_m3 * csq);
            sq1 = __bfloat162float(qkv[(size_t)(t0 - 2) * QKV_DIM + ch_q]) * (rs_m2 * csq);
            sq2 = __bfloat162float(qkv[(size_t)(t0 - 1) * QKV_DIM + ch_q]) * (rs_m1 * csq);
            sk0 = __bfloat162float(qkv[(size_t)(t0 - 3) * QKV_DIM + ch_k]) * (rs_m3 * csk);
            sk1 = __bfloat162float(qkv[(size_t)(t0 - 2) * QKV_DIM + ch_k]) * (rs_m2 * csk);
            sk2 = __bfloat162float(qkv[(size_t)(t0 - 1) * QKV_DIM + ch_k]) * (rs_m1 * csk);
        }
        __nv_bfloat16* sq_bf = reinterpret_cast<__nv_bfloat16*>(s_q);
        __nv_bfloat16* sk_bf = reinterpret_cast<__nv_bfloat16*>(s_k);
        for (int j = 0; j < 64; ++j) {
            const __nv_bfloat16* row_j = qkv + (size_t)(t0 + j) * QKV_DIM;
            float rsj = has_sc ? qkv_row_sc[t0 + j] : 1.0f;
            float xq = __bfloat162float(row_j[ch_q]) * (rsj * csq);
            float xk = __bfloat162float(row_j[ch_k]) * (rsj * csk);
            float aq = fmaf(wq3, xq, fmaf(wq2, sq2, fmaf(wq1, sq1, wq0 * sq0)));
            float ak = fmaf(wk3, xk, fmaf(wk2, sk2, fmaf(wk1, sk1, wk0 * sk0)));
            sq_bf[j * 130 + tid] = __float2bfloat16(aq / (1.0f + __expf(-aq)));
            sk_bf[j * 130 + tid] = __float2bfloat16(ak / (1.0f + __expf(-ak)));
            sq0 = sq1; sq1 = sq2; sq2 = xq;
            sk0 = sk1; sk1 = sk2; sk2 = xk;
        }
        __syncthreads();
    }
    size_t ch_off_128 = ((size_t)c * V_HEADS + hv) * (64 * 128);
    __half* Qs_dst = Qs_out + ch_off_128;
    __half* Ks_dst = Ks_out + ch_off_128;
    for (int t = wid; t < 64; t += 4) {
        __nv_bfloat162 qb[2], kb[2];
        if constexpr (FUSED_CONV) {
            const __nv_bfloat162* sq2 = reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(s_q) + t * 130 + lane * 4);
            const __nv_bfloat162* sk2 = reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(s_k) + t * 130 + lane * 4);
            qb[0] = sq2[0]; qb[1] = sq2[1];
            kb[0] = sk2[0]; kb[1] = sk2[1];
        } else {
            const __nv_bfloat16* qkv_t = qkv + (size_t)(t0 + t) * QKV_DIM;
            uint2 qv2 = *reinterpret_cast<const uint2*>(qkv_t + hk * 128 + lane * 4);
            uint2 kv2 = *reinterpret_cast<const uint2*>(qkv_t + 2048 + hk * 128 + lane * 4);
            const __nv_bfloat162* pq = reinterpret_cast<const __nv_bfloat162*>(&qv2);
            const __nv_bfloat162* pk = reinterpret_cast<const __nv_bfloat162*>(&kv2);
            qb[0] = pq[0]; qb[1] = pq[1];
            kb[0] = pk[0]; kb[1] = pk[1];
        }
        float2 qf0 = __bfloat1622float2(qb[0]), qf1 = __bfloat1622float2(qb[1]);
        float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
        float qsq = warp_reduce_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
        float ksq = warp_reduce_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
        float q_inv = rsqrtf(qsq + 1e-6f) * q_scale;
        float k_inv = rsqrtf(ksq + 1e-6f);
        float qn0 = qf0.x * q_inv, qn1 = qf0.y * q_inv, qn2 = qf1.x * q_inv, qn3 = qf1.y * q_inv;
        float kn0 = kf0.x * k_inv, kn1 = kf0.y * k_inv, kn2 = kf1.x * k_inv, kn3 = kf1.y * k_inv;
        __half2* dq2 = reinterpret_cast<__half2*>(s_q + t * 130 + lane * 4);
        __half2* dk2 = reinterpret_cast<__half2*>(s_k + t * 130 + lane * 4);
        dq2[0] = __floats2half2_rn(qn0, qn1); dq2[1] = __floats2half2_rn(qn2, qn3);
        dk2[0] = __floats2half2_rn(kn0, kn1); dk2[1] = __floats2half2_rn(kn2, kn3);
        float gt = s_g[t];
        float eq = __expf(gt);
        float ek = __expf(g_last - gt);
        __half2 qse[2] = { __floats2half2_rn(qn0 * eq, qn1 * eq), __floats2half2_rn(qn2 * eq, qn3 * eq) };
        __half2 kse[2] = { __floats2half2_rn(kn0 * ek, kn1 * ek), __floats2half2_rn(kn2 * ek, kn3 * ek) };
        *reinterpret_cast<uint2*>(Qs_dst + t * 128 + lane * 4) = *reinterpret_cast<const uint2*>(qse);
        *reinterpret_cast<uint2*>(Ks_dst + t * 128 + lane * 4) = *reinterpret_cast<const uint2*>(kse);
    }
    __syncthreads();

    // 3. Tensor-Core M = K @ K^T [64, 64] (lower-triangular nt <= wid*2+1 only -> -37.5% MMAs!)
    int r0 = wid * 16 + gid;
    int r1 = r0 + 8;
    float gr0 = s_g[r0], gr1 = s_g[r1];
    float br0 = s_beta[r0], br1 = s_beta[r1];
    const int nt_max = wid * 2 + 2;
    {
        float d[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f; }
        for (int k = 0; k < 128; k += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_k + r0 * 130 + k + ltid * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_k + r1 * 130 + k + ltid * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_k + r0 * 130 + k + 8 + ltid * 2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_k + r1 * 130 + k + 8 + ltid * 2);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= nt_max) break;
                int kn = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_k + kn * 130 + k + ltid * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_k + kn * 130 + k + 8 + ltid * 2);
                mma_m16n8k16_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + ltid * 2;
            int c1 = c0 + 1;
            if (nt >= nt_max) {
                s_A[r0 * 65 + c0] = 0.0f; s_A[r0 * 65 + c1] = 0.0f;
                s_A[r1 * 65 + c0] = 0.0f; s_A[r1 * 65 + c1] = 0.0f;
            } else {
                float gc0 = s_g[c0], gc1 = s_g[c1];
                s_A[r0 * 65 + c0] = (c0 < r0) ? (br0 * __expf(gr0 - gc0) * d[nt][0]) : ((c0 == r0) ? 1.0f : 0.0f);
                s_A[r0 * 65 + c1] = (c1 < r0) ? (br0 * __expf(gr0 - gc1) * d[nt][1]) : ((c1 == r0) ? 1.0f : 0.0f);
                s_A[r1 * 65 + c0] = (c0 < r1) ? (br1 * __expf(gr1 - gc0) * d[nt][2]) : ((c0 == r1) ? 1.0f : 0.0f);
                s_A[r1 * 65 + c1] = (c1 < r1) ? (br1 * __expf(gr1 - gc1) * d[nt][3]) : ((c1 == r1) ? 1.0f : 0.0f);
            }
        }
    }

    // 4. Tensor-Core L_intra = tril((Q @ K^T) * exp(G[i]-G[j])) [64, 64] -> L_out
    {
        float d[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f; }
        for (int k = 0; k < 128; k += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q + r0 * 130 + k + ltid * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q + r1 * 130 + k + ltid * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_q + r0 * 130 + k + 8 + ltid * 2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_q + r1 * 130 + k + 8 + ltid * 2);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt >= nt_max) break;
                int kn = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_k + kn * 130 + k + ltid * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_k + kn * 130 + k + 8 + ltid * 2);
                mma_m16n8k16_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __half* L_dst = L_out + ((size_t)c * V_HEADS + hv) * (64 * 64);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + ltid * 2;
            int c1 = c0 + 1;
            if (nt >= nt_max) {
                *reinterpret_cast<__half2*>(L_dst + r0 * 64 + c0) = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<__half2*>(L_dst + r1 * 64 + c0) = __floats2half2_rn(0.0f, 0.0f);
            } else {
                float gc0 = s_g[c0], gc1 = s_g[c1];
                float v00 = (c0 <= r0) ? (__expf(gr0 - gc0) * d[nt][0]) : 0.0f;
                float v01 = (c1 <= r0) ? (__expf(gr0 - gc1) * d[nt][1]) : 0.0f;
                float v10 = (c0 <= r1) ? (__expf(gr1 - gc0) * d[nt][2]) : 0.0f;
                float v11 = (c1 <= r1) ? (__expf(gr1 - gc1) * d[nt][3]) : 0.0f;
                *reinterpret_cast<__half2*>(L_dst + r0 * 64 + c0) = __floats2half2_rn(v00, v01);
                *reinterpret_cast<__half2*>(L_dst + r1 * 64 + c0) = __floats2half2_rn(v10, v11);
            }
        }
    }
    __syncthreads();

    // 5. Fast exact FP32 4x16x16 block-triangular inversion of (I + M) in s_A[64][65]
    {
        float* s_T = reinterpret_cast<float*>(s_q); // s_q is dead after Step 4 (16,640 B >= 4,096 B!)
        // Phase 1: 4 warps invert their own 16x16 diagonal blocks in parallel (zero __syncthreads!)
        int b0 = wid * 16;
        for (int i = 1; i < 16; ++i) {
            float av = 0.0f;
            if (lane < i) {
                float sum = 0.0f;
                for (int k = lane; k < i; ++k) {
                    sum = fmaf(s_A[(b0 + i) * 65 + (b0 + k)], s_A[(b0 + k) * 65 + (b0 + lane)], sum);
                }
                av = -sum;
            }
            __syncwarp();
            if (lane < i) s_A[(b0 + i) * 65 + (b0 + lane)] = av;
            __syncwarp();
        }
        __syncthreads();

        // Phase 2: 2 independent 32x32 diagonal blocks -> A10 (warps 0,1) and A32 (warps 2,3) in parallel!
        // Leaves the entire 32x32 bottom-left block L_BL = [L20, L21; L30, L31] completely untouched!
        {
            int grp2 = wid >> 1; // 0 -> A10 (rb=16, cb=0), 1 -> A32 (rb=48, cb=32)
            int sub = wid & 1;
            int rb = (grp2 * 2 + 1) * 16;
            int cb = (grp2 * 2) * 16;
            float* T = s_T + grp2 * 256;
            for (int idx = sub * 32 + lane; idx < 256; idx += 64) {
                int r = idx >> 4, c = idx & 15;
                float sum = 0.0f;
                #pragma unroll
                for (int k = c; k < 16; ++k) sum = fmaf(s_A[(rb + r) * 65 + (cb + k)], s_A[(cb + k) * 65 + (cb + c)], sum);
                T[idx] = sum;
            }
        }
        __syncthreads();
        {
            int grp2 = wid >> 1;
            int sub = wid & 1;
            int rb = (grp2 * 2 + 1) * 16;
            int cb = (grp2 * 2) * 16;
            float* T = s_T + grp2 * 256;
            for (int idx = sub * 32 + lane; idx < 256; idx += 64) {
                int r = idx >> 4, c = idx & 15;
                float sum = 0.0f;
                #pragma unroll
                for (int k = 0; k <= r; ++k) sum = fmaf(s_A[(rb + r) * 65 + (rb + k)], T[k * 16 + c], sum);
                s_A[(rb + r) * 65 + (cb + c)] = -sum;
            }
        }
        __syncthreads();

        // Phase 3: bottom-left 32x32 block A_BL = -A_BR @ (L_BL @ A_TL) using all 128 threads!
        // T[32][32] = L_BL[32][32] @ A_TL[32][32] (4096 B inside s_Ab's 8704 B)
        for (int idx = tid; idx < 1024; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            float sum = 0.0f;
            for (int k = c; k < 32; ++k) {
                sum = fmaf(s_A[(32 + r) * 65 + k], s_A[k * 65 + c], sum);
            }
            s_T[idx] = sum;
        }
        __syncthreads();
        for (int idx = tid; idx < 1024; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            float sum = 0.0f;
            for (int k = 0; k <= r; ++k) {
                sum = fmaf(s_A[(32 + r) * 65 + (32 + k)], s_T[k * 32 + c], sum);
            }
            s_A[(32 + r) * 65 + c] = -sum;
        }
        __syncthreads();
    }
    // Stage A -> s_q as FP16 [64][68], then copy into s_Ab (aliases tail of s_A, zero overlap with s_q in Steps 6-7!)
    for (int idx = tid; idx < 64 * 64; idx += 128) {
        int i = idx >> 6, j = idx & 63;
        s_q[i * 68 + j] = __float2half(s_A[i * 65 + j]);
    }
    __syncthreads();
    for (int idx = tid; idx < 64 * 34; idx += 128) {
        reinterpret_cast<uint32_t*>(s_Ab)[idx] = reinterpret_cast<const uint32_t*>(s_q)[idx];
    }
    __syncthreads();

    // 6. Build K_b^T [128][68] in s_q (reused!) where K_b^T[d, j] = beta[j]*exp(G[j])*k[j, d], then W = A @ K_b
    for (int j = 0; j < 64; ++j) {
        float sc = s_beta[j] * __expf(s_g[j]);
        s_q[tid * 68 + j] = __float2half(__half2float(s_k[j * 130 + tid]) * sc);
    }
    __syncthreads();
    {
        __half* W_dst = W_out + ch_off_128;
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) { // 2 x 64 = 128 cols
            float d[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f; }
            for (int k = 0; k < 64; k += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_Ab + r0 * 68 + k + ltid * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_Ab + r1 * 68 + k + ltid * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_Ab + r0 * 68 + k + 8 + ltid * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_Ab + r1 * 68 + k + 8 + ltid * 2);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int dn = blk * 64 + nt * 8 + gid;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_q + dn * 68 + k + ltid * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_q + dn * 68 + k + 8 + ltid * 2);
                    mma_m16n8k16_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = blk * 64 + nt * 8 + ltid * 2;
                *reinterpret_cast<__half2*>(W_dst + r0 * 128 + c0) = __floats2half2_rn(d[nt][0], d[nt][1]);
                *reinterpret_cast<__half2*>(W_dst + r1 * 128 + c0) = __floats2half2_rn(d[nt][2], d[nt][3]);
            }
        }
    }
    __syncthreads();

    // 7. Build V_b^T [128][68] in s_q where V_b^T[d, j] = beta[j]*v[t0+j, hv, d], then U = A @ V_b
    if constexpr (FUSED_CONV) {
        int ch_v = 4096 + hv * 128 + tid;
        float wv0 = __bfloat162float(conv_w[(size_t)ch_v * 4 + 0]);
        float wv1 = __bfloat162float(conv_w[(size_t)ch_v * 4 + 1]);
        float wv2 = __bfloat162float(conv_w[(size_t)ch_v * 4 + 2]);
        float wv3 = __bfloat162float(conv_w[(size_t)ch_v * 4 + 3]);
        const bool has_sc = (qkv_row_sc != nullptr);
        float csv = has_sc ? qkv_col_sc[ch_v] : 1.0f;
        float sv0, sv1, sv2;
        if (t0 == 0) {
            sv0 = __bfloat162float(conv_state[(size_t)ch_v * 3 + 0]);
            sv1 = __bfloat162float(conv_state[(size_t)ch_v * 3 + 1]);
            sv2 = __bfloat162float(conv_state[(size_t)ch_v * 3 + 2]);
        } else {
            float rs_m3 = has_sc ? qkv_row_sc[t0 - 3] : 1.0f;
            float rs_m2 = has_sc ? qkv_row_sc[t0 - 2] : 1.0f;
            float rs_m1 = has_sc ? qkv_row_sc[t0 - 1] : 1.0f;
            sv0 = __bfloat162float(qkv[(size_t)(t0 - 3) * QKV_DIM + ch_v]) * (rs_m3 * csv);
            sv1 = __bfloat162float(qkv[(size_t)(t0 - 2) * QKV_DIM + ch_v]) * (rs_m2 * csv);
            sv2 = __bfloat162float(qkv[(size_t)(t0 - 1) * QKV_DIM + ch_v]) * (rs_m1 * csv);
        }
        for (int j = 0; j < 64; ++j) {
            float bv = s_beta[j];
            float rsj = has_sc ? qkv_row_sc[t0 + j] : 1.0f;
            float xv = __bfloat162float(qkv[(size_t)(t0 + j) * QKV_DIM + ch_v]) * (rsj * csv);
            float av = fmaf(wv3, xv, fmaf(wv2, sv2, fmaf(wv1, sv1, wv0 * sv0)));
            float vv = __bfloat162float(__float2bfloat16(av / (1.0f + __expf(-av))));
            s_q[tid * 68 + j] = __float2half(vv * bv);
            sv0 = sv1; sv1 = sv2; sv2 = xv;
        }
    } else {
        for (int j = 0; j < 64; ++j) {
            float bv = s_beta[j];
            float vv = __bfloat162float(qkv[(size_t)(t0 + j) * QKV_DIM + 4096 + hv * 128 + tid]);
            s_q[tid * 68 + j] = __float2half(vv * bv);
        }
    }
    __syncthreads();
    {
        __half* U_dst = U_out + ch_off_128;
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            float d[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f; }
            for (int k = 0; k < 64; k += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_Ab + r0 * 68 + k + ltid * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_Ab + r1 * 68 + k + ltid * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_Ab + r0 * 68 + k + 8 + ltid * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_Ab + r1 * 68 + k + 8 + ltid * 2);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int dn = blk * 64 + nt * 8 + gid;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_q + dn * 68 + k + ltid * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_q + dn * 68 + k + 8 + ltid * 2);
                    mma_m16n8k16_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = blk * 64 + nt * 8 + ltid * 2;
                *reinterpret_cast<__half2*>(U_dst + r0 * 128 + c0) = __floats2half2_rn(d[nt][0], d[nt][1]);
                *reinterpret_cast<__half2*>(U_dst + r1 * 128 + c0) = __floats2half2_rn(d[nt][2], d[nt][3]);
            }
        }
    }
}

// Kernel 2: Inter-chunk FP16 Tensor-Core state recurrence + output!
// Register-resident FP32 state reg_S[8][4] drops SMEM 48.6 KB -> 31.7 KB => 3 CTAs/SM (144 concurrent CTAs)!
// For V_HEADS=32 (128 CTAs), ALL 128 CTAs run in ONE single wave (1.0x vs 2.0x waves)!
template<int V_HEADS = 32, int V_TILE = 32>
__global__ void __launch_bounds__(128, 3) gdn_chunk_inter_tc_kernel(
    const __half* __restrict__ W_in,     // [num_chunks, V_HEADS, 64, 128] fp16
    const __half* __restrict__ U_in,     // [num_chunks, V_HEADS, 64, 128] fp16
    const __half* __restrict__ Qs_in,    // [num_chunks, V_HEADS, 64, 128] fp16
    const __half* __restrict__ Ks_in,    // [num_chunks, V_HEADS, 64, 128] fp16
    const __half* __restrict__ L_in,     // [num_chunks, V_HEADS, 64, 64]  fp16
    const float* __restrict__ Glast_in,  // [num_chunks, V_HEADS]
    __half* __restrict__ ssm_state,      // [V_HEADS, 128, 128] fp16
    __nv_bfloat16* __restrict__ out,     // [T, V_HEADS * 128]
    int num_chunks, int t_offset
) {
    static_assert(V_TILE == 32, "register-resident gdn_chunk_inter_tc_kernel uses V_TILE=32");
    constexpr int V_DIM = V_HEADS * 128; // 4096 (V=32) or 6144 (V=48)
    constexpr int NV_TILES = 4;
    constexpr int SB_BYTES = 32 * 136 * 2; // 8,704 B
    constexpr int UN_BYTES = 32 * 72 * 2;  // 4,608 B
    extern __shared__ char smem_raw[];
    __half* s_Sb     = reinterpret_cast<__half*>(smem_raw);
    __half* s_Unew_T = reinterpret_cast<__half*>(smem_raw + SB_BYTES);
    __half* s_tmp    = reinterpret_cast<__half*>(smem_raw + SB_BYTES + UN_BYTES); // 18,432 B -> 31,744 B total!

    int v_tile = blockIdx.x;
    int hv = blockIdx.y;
    int v_base = v_tile * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int ltid = lane & 3;
    int r0 = wid * 16 + gid;
    int r1 = r0 + 8;

    // 1-to-1 bijection between thread (wid, lane) and 32 FP32 elements of S^T[32, 128]:
    int sr0 = (wid & 1) * 16 + gid;
    int sr1 = sr0 + 8;
    int k_blk = wid >> 1; // 0 (k=0..63) or 1 (k=64..127)

    // Coalesced load of ssm_state[hv][k=0..127][v_base..v_base+31] into s_Sb[v][k] and reg_S[8][4]
    __half* s_head = ssm_state + (size_t)hv * 128 * 128;
    for (int idx = tid; idx < 32 * 128; idx += 128) {
        int k = idx >> 5;
        int v = idx & 31;
        s_Sb[v * 136 + k] = s_head[k * 128 + v_base + v];
    }
    __syncthreads();

    float reg_S[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int k0 = k_blk * 64 + nt * 8 + ltid * 2;
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(s_Sb + sr0 * 136 + k0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(s_Sb + sr1 * 136 + k0));
        reg_S[nt][0] = f0.x; reg_S[nt][1] = f0.y;
        reg_S[nt][2] = f1.x; reg_S[nt][3] = f1.y;
    }

    for (int c = 0; c < num_chunks; ++c) {
        size_t ch_off_128 = ((size_t)c * V_HEADS + hv) * (64 * 128);
        size_t ch_off_64  = ((size_t)c * V_HEADS + hv) * (64 * 64);

        // Convert reg_S -> s_Sb ([32][136] FP16) for c > 0 (c == 0 already populated!) and load W[c, hv]
        if (c > 0) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int k0 = k_blk * 64 + nt * 8 + ltid * 2;
                *reinterpret_cast<__half2*>(s_Sb + sr0 * 136 + k0) = __floats2half2_rn(reg_S[nt][0], reg_S[nt][1]);
                *reinterpret_cast<__half2*>(s_Sb + sr1 * 136 + k0) = __floats2half2_rn(reg_S[nt][2], reg_S[nt][3]);
            }
        }
        const uint4* W_u4 = reinterpret_cast<const uint4*>(W_in + ch_off_128);
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int i = idx >> 4, j8 = idx & 15;
            *reinterpret_cast<uint4*>(s_tmp + i * 136 + (j8 << 3)) = W_u4[idx];
        }
        __syncthreads();

        // 1. U_new[64, 32] = U - W @ S -> store transposed in s_Unew_T[v=0..31, t=0..63]
        {
            float d[NV_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < NV_TILES; ++nt) { d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f; }
            for (int k = 0; k < 128; k += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_tmp + r0 * 136 + k + ltid * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_tmp + r1 * 136 + k + ltid * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_tmp + r0 * 136 + k + 8 + ltid * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_tmp + r1 * 136 + k + 8 + ltid * 2);
                #pragma unroll
                for (int nt = 0; nt < NV_TILES; ++nt) {
                    int vn = nt * 8 + gid;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_Sb + vn * 136 + k + ltid * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_Sb + vn * 136 + k + 8 + ltid * 2);
                    mma_m16n8k16_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            const __half* U_ptr = U_in + ch_off_128;
            #pragma unroll
            for (int nt = 0; nt < NV_TILES; ++nt) {
                int v0 = nt * 8 + ltid * 2;
                int v1 = v0 + 1;
                float u00 = __half2float(U_ptr[r0 * 128 + v_base + v0]) - d[nt][0];
                float u01 = __half2float(U_ptr[r0 * 128 + v_base + v1]) - d[nt][1];
                float u10 = __half2float(U_ptr[r1 * 128 + v_base + v0]) - d[nt][2];
                float u11 = __half2float(U_ptr[r1 * 128 + v_base + v1]) - d[nt][3];
                s_Unew_T[v0 * 72 + r0] = __float2half(u00);
                s_Unew_T[v1 * 72 + r0] = __float2half(u01);
                s_Unew_T[v0 * 72 + r1] = __float2half(u10);
                s_Unew_T[v1 * 72 + r1] = __float2half(u11);
            }
        }
        __syncthreads();

        // 2. O[64, 32] = Qs @ S + L_intra @ U_new
        float o_acc[NV_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < NV_TILES; ++nt) { o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f; }

        const uint4* Qs_u4 = reinterpret_cast<const uint4*>(Qs_in + ch_off_128);
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int i = idx >> 4, j8 = idx & 15;
            *reinterpret_cast<uint4*>(s_tmp + i * 136 + (j8 << 3)) = Qs_u4[idx];
        }
        __syncthreads();
        for (int k = 0; k < 128; k += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_tmp + r0 * 136 + k + ltid * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_tmp + r1 * 136 + k + ltid * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_tmp + r0 * 136 + k + 8 + ltid * 2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_tmp + r1 * 136 + k + 8 + ltid * 2);
            #pragma unroll
            for (int nt = 0; nt < NV_TILES; ++nt) {
                int vn = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_Sb + vn * 136 + k + ltid * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_Sb + vn * 136 + k + 8 + ltid * 2);
                mma_m16n8k16_f16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        const uint4* L_u4 = reinterpret_cast<const uint4*>(L_in + ch_off_64);
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int i = idx >> 3, j8 = idx & 7;
            *reinterpret_cast<uint4*>(s_tmp + i * 72 + (j8 << 3)) = L_u4[idx];
        }
        __syncthreads();
        for (int k = 0; k < 64; k += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_tmp + r0 * 72 + k + ltid * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_tmp + r1 * 72 + k + ltid * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_tmp + r0 * 72 + k + 8 + ltid * 2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_tmp + r1 * 72 + k + 8 + ltid * 2);
            #pragma unroll
            for (int nt = 0; nt < NV_TILES; ++nt) {
                int vn = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_Unew_T + vn * 72 + k + ltid * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_Unew_T + vn * 72 + k + 8 + ltid * 2);
                mma_m16n8k16_f16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        int t_chunk = t_offset + c * 64;
        __nv_bfloat16* out0 = out + (size_t)(t_chunk + r0) * V_DIM + hv * 128 + v_base;
        __nv_bfloat16* out1 = out + (size_t)(t_chunk + r1) * V_DIM + hv * 128 + v_base;
        #pragma unroll
        for (int nt = 0; nt < NV_TILES; ++nt) {
            int v0 = nt * 8 + ltid * 2;
            *reinterpret_cast<__nv_bfloat162*>(out0 + v0) = __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(out1 + v0) = __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
        }
        __syncthreads();

        // 3. State update directly in registers: reg_S = Glast * reg_S + U_new^T[32, 64] @ Ks[64, 128]
        const uint4* Ks_u4 = reinterpret_cast<const uint4*>(Ks_in + ch_off_128);
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int t = idx >> 4, k8 = (idx & 15) << 3;
            uint4 v = Ks_u4[idx];
            const __half* vh = reinterpret_cast<const __half*>(&v);
            #pragma unroll
            for (int e = 0; e < 8; ++e) s_tmp[(k8 + e) * 72 + t] = vh[e];
        }
        __syncthreads();
        float g_last_exp = Glast_in[(size_t)c * V_HEADS + hv];
        {
            float d[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f; }
            for (int k = 0; k < 64; k += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_Unew_T + sr0 * 72 + k + ltid * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_Unew_T + sr1 * 72 + k + ltid * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_Unew_T + sr0 * 72 + k + 8 + ltid * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_Unew_T + sr1 * 72 + k + 8 + ltid * 2);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int kn = k_blk * 64 + nt * 8 + gid;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_tmp + kn * 72 + k + ltid * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_tmp + kn * 72 + k + 8 + ltid * 2);
                    mma_m16n8k16_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                reg_S[nt][0] = fmaf(reg_S[nt][0], g_last_exp, d[nt][0]);
                reg_S[nt][1] = fmaf(reg_S[nt][1], g_last_exp, d[nt][1]);
                reg_S[nt][2] = fmaf(reg_S[nt][2], g_last_exp, d[nt][2]);
                reg_S[nt][3] = fmaf(reg_S[nt][3], g_last_exp, d[nt][3]);
            }
        }
        __syncthreads();
    }

    // Coalesced store of updated reg_S back to ssm_state[hv][k][v_base + v] via s_Sb
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int k0 = k_blk * 64 + nt * 8 + ltid * 2;
        *reinterpret_cast<__half2*>(s_Sb + sr0 * 136 + k0) = __floats2half2_rn(reg_S[nt][0], reg_S[nt][1]);
        *reinterpret_cast<__half2*>(s_Sb + sr1 * 136 + k0) = __floats2half2_rn(reg_S[nt][2], reg_S[nt][3]);
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 128; idx += 128) {
        int k = idx >> 5;
        int v = idx & 31;
        s_head[k * 128 + v_base + v] = s_Sb[v * 136 + k];
    }
}

__global__ void sigmoid_gate_mul_bf16_kernel(__nv_bfloat16* x, const __nv_bfloat16* gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        x[i] = __float2bfloat16(__bfloat162float(x[i]) * sig);
    }
}

// ============================================================================
// 7. MoE Router (Softmax + Top-8 + Renorm), Shared Expert, NVFP4 Experts
// ============================================================================

template<int MAX_E>
__global__ void moe_softmax_topk_warp_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int T, int num_experts, int top_k
) {
    constexpr int ITEMS = MAX_E / 32;
    int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    int lane = threadIdx.x & 31;

    const float* row = logits + (size_t)t * num_experts;
    float vals[ITEMS];
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int e = lane + i * 32;
        vals[i] = (e < num_experts) ? row[e] : -FLT_MAX;
    }

    int32_t my_idx = 0;
    float my_val = -FLT_MAX;
    float max_v = -FLT_MAX;

    for (int k = 0; k < top_k; ++k) {
        float lv = -FLT_MAX;
        int li = num_experts;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            float v = vals[i];
            int e = lane + i * 32;
            if (v > lv) {
                lv = v;
                li = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, lv, off);
            int oi = __shfl_xor_sync(0xffffffff, li, off);
            if (ov > lv || (ov == lv && oi < li)) {
                lv = ov;
                li = oi;
            }
        }
        if (k == 0) max_v = lv;
        if (lane == k) {
            my_idx = li;
            my_val = lv;
        }
        if ((li & 31) == lane) {
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                if (lane + i * 32 == li) vals[i] = -FLT_MAX;
            }
        }
    }

    float w = (lane < top_k) ? expf(my_val - max_v) : 0.0f;
    float sum_w = w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_w += __shfl_xor_sync(0xffffffff, sum_w, off);
    }
    if (lane < top_k) {
        topk_indices[(size_t)t * top_k + lane] = my_idx;
        topk_weights[(size_t)t * top_k + lane] = w / (sum_w + 1e-20f);
    }
}

__global__ void moe_softmax_topk_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int num_experts, int top_k
) {
    __shared__ float s_probs[512];
    int t = blockIdx.x;
    int tid = threadIdx.x;

    float v_max = -FLT_MAX;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        v_max = fmaxf(v_max, logits[(size_t)t * num_experts + e]);
    }
    // Block max
    __shared__ float smem[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    float mx = warp_reduce_max(v_max);
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float b = (lane < (blockDim.x >> 5)) ? smem[lane] : -FLT_MAX;
        b = warp_reduce_max(b);
        if (lane == 0) smem[0] = b;
    }
    __syncthreads();
    float max_v = smem[0];

    float ex_sum = 0.0f;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float ex = expf(logits[(size_t)t * num_experts + e] - max_v);
        s_probs[e] = ex;
        ex_sum += ex;
    }
    float sum_ex = block_reduce_sum(ex_sum, smem);
    float inv_sum = 1.0f / sum_ex;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        s_probs[e] *= inv_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float sum_w = 0.0f;
        int32_t idx_out[16];
        float w_out[16];
        for (int k = 0; k < top_k; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                float p = s_probs[e];
                if (p > best_v) { best_v = p; best_i = e; }
            }
            s_probs[best_i] = -1.0f;
            idx_out[k] = best_i;
            w_out[k] = best_v;
            sum_w += best_v;
        }
        float inv_sum = 1.0f / (sum_w + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            topk_indices[(size_t)t * top_k + k] = idx_out[k];
            topk_weights[(size_t)t * top_k + k] = w_out[k] * inv_sum;
        }
    }
}

__global__ void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void shared_expert_gate_add_bf16_kernel(
    __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ gate_logit,
    int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H;
    if (idx >= total) return;
    int t = idx / H;
    float g = __bfloat162float(gate_logit[t]);
    float sig = 1.0f / (1.0f + expf(-g));
    float m = __bfloat162float(moe_out[idx]);
    float s = __bfloat162float(shared_out[idx]);
    moe_out[idx] = __float2bfloat16(fmaf(sig, s, m));
}

// Fused Blackwell Hardware FP4x2 Gate + Up + SiLU for Qwen4 NVFP4 MoE (128-bit uint4 loads!)
__global__ void moe_nvfp4_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_indices,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ s_gate, const float* __restrict__ s2_gate,
    const uint8_t* __restrict__ w_up, const uint8_t* __restrict__ s_up, const float* __restrict__ s2_up,
    __nv_bfloat16* __restrict__ out_inter,
    int top_k, int H, int inter_dim
) {
    __shared__ float2 s_x[1280]; // up to H=2560 floats as 1280 float2

    int tk = blockIdx.y;
    int t = tk / top_k;
    int expert = topk_indices[tk];

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)t * H);
    int half_H = H >> 1;
    for (int i = threadIdx.x; i < half_H; i += blockDim.x) {
        s_x[i] = __bfloat1622float2(x2[i]);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= inter_dim) return;

    int num_blks = H >> 4; // 128 blocks of 16 elements
    int num_pairs = num_blks >> 1; // 64 pairs of 32 FP4 weights = 16B (uint4)
    size_t row_bytes = (size_t)(H >> 1);
    size_t exp_w_off = (size_t)expert * (2 * inter_dim) * row_bytes + (size_t)row * row_bytes;
    size_t exp_s_off = (size_t)expert * (2 * inter_dim) * num_blks + (size_t)row * num_blks;

    const uint4* wg_pairs = reinterpret_cast<const uint4*>(w_gate + exp_w_off);
    const uint4* wu_pairs = reinterpret_cast<const uint4*>(w_up + exp_w_off);
    const uint16_t* sg_pairs = reinterpret_cast<const uint16_t*>(s_gate + exp_s_off);
    const uint16_t* su_pairs = reinterpret_cast<const uint16_t*>(s_up + exp_s_off);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int p = lane; p < num_pairs; p += 32) {
        uint4 wg = wg_pairs[p];
        uint4 wu = wu_pairs[p];
        uint16_t sgp = sg_pairs[p];
        uint16_t sup = su_pairs[p];
        float sg0 = fp8_e4m3_to_f32((uint8_t)(sgp & 0xFF));
        float sg1 = fp8_e4m3_to_f32((uint8_t)(sgp >> 8));
        float su0 = fp8_e4m3_to_f32((uint8_t)(sup & 0xFF));
        float su1 = fp8_e4m3_to_f32((uint8_t)(sup >> 8));
        const uint8_t* bg = reinterpret_cast<const uint8_t*>(&wg);
        const uint8_t* bu = reinterpret_cast<const uint8_t*>(&wu);
        const float2* xb0 = s_x + (p << 4);
        const float2* xb1 = xb0 + 8;

        float dg0 = 0.0f, du0 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 xv = xb0[j];
            float2 vg = fp4x2_to_float2(bg[j]);
            float2 vu = fp4x2_to_float2(bu[j]);
            dg0 = fmaf(vg.x, xv.x, fmaf(vg.y, xv.y, dg0));
            du0 = fmaf(vu.x, xv.x, fmaf(vu.y, xv.y, du0));
        }
        acc_g = fmaf(dg0, sg0, acc_g);
        acc_u = fmaf(du0, su0, acc_u);

        float dg1 = 0.0f, du1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 xv = xb1[j];
            float2 vg = fp4x2_to_float2(bg[j + 8]);
            float2 vu = fp4x2_to_float2(bu[j + 8]);
            dg1 = fmaf(vg.x, xv.x, fmaf(vg.y, xv.y, dg1));
            du1 = fmaf(vu.x, xv.x, fmaf(vu.y, xv.y, du1));
        }
        acc_g = fmaf(dg1, sg1, acc_g);
        acc_u = fmaf(du1, su1, acc_u);
    }

    acc_g = warp_reduce_sum(acc_g) * s2_gate[expert];
    acc_u = warp_reduce_sum(acc_u) * s2_up[expert];
    if (lane == 0) {
        float silu_g = acc_g / (1.0f + expf(-acc_g));
        out_inter[(size_t)tk * inter_dim + row] = __float2bfloat16(silu_g * acc_u);
    }
}

// Fast 16-row/block, 128-bit uint4, zero-bank-conflict, software-pipelined NVFP4 Down-Proj + Top-K Reduction (inter_dim == 512)
__global__ void __launch_bounds__(256, 2) moe_nvfp4_down_reduce_i512_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ s_down, const float* __restrict__ s2_down,
    __nv_bfloat16* __restrict__ out,
    int top_k, int H
) {
    // Transposed [k][j][p] (j=0..15, p=0..15): lane_h=0..15 reads [k][j][lane_h] with ZERO bank conflicts!
    __shared__ __nv_bfloat162 s_inter[10][16][16];
    __shared__ int32_t s_exp[10];
    __shared__ float s_rw[10];

    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (tid < top_k) {
        int e = topk_indices[(size_t)t * top_k + tid];
        s_exp[tid] = e;
        s_rw[tid] = topk_weights[(size_t)t * top_k + tid] * s2_down[e];
    }

    int total_f2 = top_k * 256;
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(inter + (size_t)t * top_k * 512);
    for (int i = tid; i < total_f2; i += 256) {
        int k = i >> 8;
        int c = i & 255;
        s_inter[k][c & 15][c >> 4] = src[i];
    }
    __syncthreads();

    int hw = tid >> 4;     // 0..15 (16 output rows per block = 4 KB contiguous per expert!)
    int lane_h = tid & 15; // 0..15 (16 x uint4 = 256 bytes = 512 FP4 weights!)
    int row = blockIdx.x * 16 + hw;
    if (row >= H) return;

    const uint4* w_base = reinterpret_cast<const uint4*>(w_down);
    const uint16_t* s_base = reinterpret_cast<const uint16_t*>(s_down);
    size_t exp_stride = (size_t)H * 16;
    size_t row_off = (size_t)row * 16 + lane_h;

    // Software-pipelined across experts k=0..top_k-1 to hide DRAM latency between random experts
    uint4 wd_cur = {};
    uint16_t sd_cur = 0;
    if (top_k > 0) {
        size_t off0 = (size_t)s_exp[0] * exp_stride + row_off;
        wd_cur = __ldg(w_base + off0);
        sd_cur = __ldg(s_base + off0);
    }

    float lane_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        uint4 wd_next = {};
        uint16_t sd_next = 0;
        if (k + 1 < top_k) {
            size_t off_n = (size_t)s_exp[k + 1] * exp_stride + row_off;
            wd_next = __ldg(w_base + off_n);
            sd_next = __ldg(s_base + off_n);
        }

        const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd_cur);
        float sd0 = fp8_e4m3_to_f32((uint8_t)(sd_cur & 0xFF));
        float sd1 = fp8_e4m3_to_f32((uint8_t)(sd_cur >> 8));

        float dot0 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 xv = __bfloat1622float2(s_inter[k][j][lane_h]);
            float2 vd = fp4x2_to_float2(bd[j]);
            dot0 = fmaf(vd.x, xv.x, fmaf(vd.y, xv.y, dot0));
        }
        float dot1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 xv = __bfloat1622float2(s_inter[k][j + 8][lane_h]);
            float2 vd = fp4x2_to_float2(bd[j + 8]);
            dot1 = fmaf(vd.x, xv.x, fmaf(vd.y, xv.y, dot1));
        }

        float exp_dot = fmaf(dot1, sd1, dot0 * sd0);
        lane_acc = fmaf(exp_dot, s_rw[k], lane_acc);
        wd_cur = wd_next;
        sd_cur = sd_next;
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        lane_acc += __shfl_down_sync(0xffffffff, lane_acc, off, 16);
    }
    if (lane_h == 0) {
        out[(size_t)t * H + row] = __float2bfloat16(lane_acc);
    }
}

// Fast 32-row/block, 4-lane/row, 128-bit uint4, software-pipelined NVFP4 Down-Proj + Top-K Reduction (inter_dim == 640)
__global__ void __launch_bounds__(128, 4) moe_nvfp4_down_reduce_i640_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ s_down, const float* __restrict__ s2_down,
    __nv_bfloat16* __restrict__ out,
    int top_k, int H
) {
    // 10 experts x 320 bf162 = 12,800 B SMEM
    __shared__ __nv_bfloat162 s_inter[10][320];
    __shared__ int32_t s_exp[10];
    __shared__ float s_rw[10];

    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (tid < top_k) {
        int e = topk_indices[(size_t)t * top_k + tid];
        s_exp[tid] = e;
        s_rw[tid] = topk_weights[(size_t)t * top_k + tid] * s2_down[e];
    }

    int total_f2 = top_k * 320;
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(inter + (size_t)t * top_k * 640);
    for (int i = tid; i < total_f2; i += 128) {
        int k = i / 320;
        s_inter[k][i - k * 320] = src[i];
    }
    __syncthreads();

    int row_in_blk = tid >> 2; // 0..31 (32 rows per block)
    int qlane = tid & 3;       // 0..3 (4 lanes/row -> 5 exact uint4 pairs = 640 elements, zero idle lanes!)
    int row = blockIdx.x * 32 + row_in_blk;
    if (row >= H) return;

    const uint4* w_base = reinterpret_cast<const uint4*>(w_down);
    const uint16_t* s_base = reinterpret_cast<const uint16_t*>(s_down);
    size_t exp_stride = (size_t)H * 20;
    size_t row_off = (size_t)row * 20;

    float lane_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        size_t e_off = (size_t)s_exp[k] * exp_stride + row_off;
        float k_dot = 0.0f;
        #pragma unroll
        for (int p = qlane; p < 20; p += 4) {
            uint4 wd = __ldg(w_base + e_off + p);
            uint16_t sd = __ldg(s_base + e_off + p);
            const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd);
            float sd0 = fp8_e4m3_to_f32((uint8_t)(sd & 0xFF));
            float sd1 = fp8_e4m3_to_f32((uint8_t)(sd >> 8));
            const __nv_bfloat162* x0 = &s_inter[k][p << 4];
            float dot0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(x0[j]);
                float2 vd = fp4x2_to_float2(bd[j]);
                dot0 = fmaf(vd.x, xv.x, fmaf(vd.y, xv.y, dot0));
            }
            float dot1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(x0[j + 8]);
                float2 vd = fp4x2_to_float2(bd[j + 8]);
                dot1 = fmaf(vd.x, xv.x, fmaf(vd.y, xv.y, dot1));
            }
            k_dot = fmaf(dot0, sd0, fmaf(dot1, sd1, k_dot));
        }
        lane_acc = fmaf(k_dot, s_rw[k], lane_acc);
    }

    lane_acc += __shfl_down_sync(0xffffffff, lane_acc, 2, 4);
    lane_acc += __shfl_down_sync(0xffffffff, lane_acc, 1, 4);
    if (qlane == 0) {
        out[(size_t)t * H + row] = __float2bfloat16(lane_acc);
    }
}

// Fused Blackwell Hardware FP4x2 Down-Proj + Top-8 Weighted Reduction (8 KB BF16 SMEM for 2x occupancy!)
__global__ void moe_nvfp4_down_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ s_down, const float* __restrict__ s2_down,
    __nv_bfloat16* __restrict__ out,
    int top_k, int H, int inter_dim
) {
    __shared__ __nv_bfloat162 s_inter[10][320]; // up to top_k=10 x 320 bf162 (inter_dim<=640) = 12.8 KB
    int t = blockIdx.y;
    int half_I = inter_dim >> 1;
    int total_f2 = top_k * half_I;
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(inter + (size_t)t * top_k * inter_dim);
    for (int i = threadIdx.x; i < total_f2; i += blockDim.x) {
        int k = i / half_I;
        int c = i % half_I;
        s_inter[k][c] = src[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= H) return;

    int num_blks = inter_dim >> 4; // 32 blocks of 16 elements
    size_t row_bytes = (size_t)(inter_dim >> 1); // 256 bytes

    float lane_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int expert = topk_indices[(size_t)t * top_k + k];
        float rw = topk_weights[(size_t)t * top_k + k] * s2_down[expert];
        size_t w_off = (size_t)expert * H * row_bytes + (size_t)row * row_bytes;
        size_t s_off = (size_t)expert * H * num_blks + (size_t)row * num_blks;

        const uint2* wd_row = reinterpret_cast<const uint2*>(w_down + w_off);
        const uint8_t* sd_row = s_down + s_off;

        float exp_dot = 0.0f;
        for (int b = lane; b < num_blks; b += 32) {
            uint2 wd = wd_row[b];
            float sd = fp8_e4m3_to_f32(sd_row[b]);
            const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd);
            const __nv_bfloat162* xb = s_inter[k] + (b << 3);

            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(xb[j]);
                float2 vd = fp4x2_to_float2(bd[j]);
                dot = fmaf(vd.x, xv.x, fmaf(vd.y, xv.y, dot));
            }
            exp_dot = fmaf(dot, sd, exp_dot);
        }
        lane_acc = fmaf(exp_dot, rw, lane_acc);
    }
    float total_acc = warp_reduce_sum(lane_acc);

    if (lane == 0) {
        out[(size_t)t * H + row] = __float2bfloat16(total_acc);
    }
}

// ============================================================================
// Small-Batch (2 <= T <= 8) GPU-Only Expert-Grouped NVFP4 MoE (CUDA-Graph Safe!)
// Reads each unique expert's gate/up/down weights ONCE across all tokens routed to it.
// ============================================================================
__global__ void moe_group_small_t_kernel(
    const int32_t* __restrict__ topk_indices,
    int32_t* __restrict__ group_buf, // [1 + 1024 + 1024 + 1024*8] = 10241 int32s (supports T <= 64, top_k <= 16)
    int total_slots,
    const int32_t* __restrict__ d_active_t = nullptr,
    int top_k = 0
) {
    if (d_active_t) total_slots = (*d_active_t) * top_k;
    __shared__ int16_t exp_to_grp[512];
    int tid = threadIdx.x;
    for (int i = tid; i < 512; i += blockDim.x) {
        exp_to_grp[i] = -1;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* unique_expert = group_buf + 1;
        int32_t* group_count = group_buf + 1025;
        int32_t* group_tk = group_buf + 2049;
        int n_u = 0;
        for (int tk = 0; tk < total_slots; ++tk) {
            int e = topk_indices[tk];
            int g = (int)exp_to_grp[e];
            if (g < 0 || group_count[g] >= 8) {
                g = n_u++;
                exp_to_grp[e] = (int16_t)g;
                unique_expert[g] = e;
                group_count[g] = 0;
            }
            int c = group_count[g]++;
            group_tk[g * 8 + c] = tk;
        }
        group_buf[0] = n_u;
        group_buf[4096] = 0; // dynamic work-stealing counter for W1
        group_buf[4097] = 0; // dynamic work-stealing counter for W2
    }
}

// Zero-SMEM, 8-warp, L1-cached grouped small-T MoE gate+up+SiLU (count==1 fast path!)
template<int LANES_PER_ROW = 32>
__global__ void moe_nvfp4_gate_up_silu_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ group_buf,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ s_gate, const float* __restrict__ s2_gate,
    const uint8_t* __restrict__ w_up, const uint8_t* __restrict__ s_up, const float* __restrict__ s2_up,
    __nv_bfloat16* __restrict__ out_inter,
    int top_k, int H, int inter_dim
) {
    int g = blockIdx.y;
    if (g >= group_buf[0]) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row, rlane;
    if constexpr (LANES_PER_ROW == 16) {
        row = blockIdx.x * 16 + wid * 2 + (lane >> 4);
        rlane = lane & 15;
    } else {
        row = blockIdx.x * 8 + wid;
        rlane = lane;
    }
    if (row >= inter_dim) return;

    int expert = group_buf[1 + g];
    int count = group_buf[1025 + g];
    const int32_t* gtk = group_buf + 2049 + g * 8;

    int num_blks = H >> 4;
    int num_pairs = num_blks >> 1;
    size_t row_bytes = (size_t)(H >> 1);
    size_t exp_w_off = (size_t)expert * (2 * inter_dim) * row_bytes + (size_t)row * row_bytes;
    size_t exp_s_off = (size_t)expert * (2 * inter_dim) * num_blks + (size_t)row * num_blks;

    const uint4* wg_pairs = reinterpret_cast<const uint4*>(w_gate + exp_w_off);
    const uint4* wu_pairs = reinterpret_cast<const uint4*>(w_up + exp_w_off);
    const uint16_t* sg_pairs = reinterpret_cast<const uint16_t*>(s_gate + exp_s_off);
    const uint16_t* su_pairs = reinterpret_cast<const uint16_t*>(s_up + exp_s_off);
    float s2g = s2_gate[expert];
    float s2u = s2_up[expert];

    if (count == 1) {
        int tk0 = gtk[0];
        const uint4* x0 = reinterpret_cast<const uint4*>(x + (size_t)(tk0 / top_k) * H);
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int p = rlane; p < num_pairs; p += LANES_PER_ROW) {
            uint4 wg = ldcs_u4(wg_pairs + p), wu = ldcs_u4(wu_pairs + p);
            uint16_t sgp = sg_pairs[p], sup = su_pairs[p];
            const uint8_t* bg = reinterpret_cast<const uint8_t*>(&wg);
            const uint8_t* bu = reinterpret_cast<const uint8_t*>(&wu);
            uint4 xv[4];
            xv[0] = __ldg(x0 + p * 4 + 0); xv[1] = __ldg(x0 + p * 4 + 1);
            xv[2] = __ldg(x0 + p * 4 + 2); xv[3] = __ldg(x0 + p * 4 + 3);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(xv);
            float dg0 = 0.0f, du0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 x2 = __bfloat1622float2(xb[j]);
                float2 vg = fp4x2_to_float2(bg[j]), vu = fp4x2_to_float2(bu[j]);
                dg0 = fmaf(vg.x, x2.x, fmaf(vg.y, x2.y, dg0));
                du0 = fmaf(vu.x, x2.x, fmaf(vu.y, x2.y, du0));
            }
            acc_g = fmaf(dg0, fp8_e4m3_to_f32((uint8_t)(sgp & 0xFF)), acc_g);
            acc_u = fmaf(du0, fp8_e4m3_to_f32((uint8_t)(sup & 0xFF)), acc_u);
            float dg1 = 0.0f, du1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 x2 = __bfloat1622float2(xb[j + 8]);
                float2 vg = fp4x2_to_float2(bg[j + 8]), vu = fp4x2_to_float2(bu[j + 8]);
                dg1 = fmaf(vg.x, x2.x, fmaf(vg.y, x2.y, dg1));
                du1 = fmaf(vu.x, x2.x, fmaf(vu.y, x2.y, du1));
            }
            acc_g = fmaf(dg1, fp8_e4m3_to_f32((uint8_t)(sgp >> 8)), acc_g);
            acc_u = fmaf(du1, fp8_e4m3_to_f32((uint8_t)(sup >> 8)), acc_u);
        }
        if constexpr (LANES_PER_ROW == 16) {
            acc_g += __shfl_down_sync(0xffffffff, acc_g, 8, 16);
            acc_g += __shfl_down_sync(0xffffffff, acc_g, 4, 16);
            acc_g += __shfl_down_sync(0xffffffff, acc_g, 2, 16);
            acc_g += __shfl_down_sync(0xffffffff, acc_g, 1, 16);
            acc_u += __shfl_down_sync(0xffffffff, acc_u, 8, 16);
            acc_u += __shfl_down_sync(0xffffffff, acc_u, 4, 16);
            acc_u += __shfl_down_sync(0xffffffff, acc_u, 2, 16);
            acc_u += __shfl_down_sync(0xffffffff, acc_u, 1, 16);
        } else {
            acc_g = warp_reduce_sum(acc_g);
            acc_u = warp_reduce_sum(acc_u);
        }
        float gv = acc_g * s2g;
        float uv = acc_u * s2u;
        if (rlane == 0) {
            float silu = gv / (1.0f + expf(-gv));
            out_inter[(size_t)tk0 * inter_dim + row] = __float2bfloat16(silu * uv);
        }
        return;
    }

    int tks[8], toks[8];
    for (int c = 0; c < count; ++c) {
        tks[c] = gtk[c];
        toks[c] = tks[c] / top_k;
    }
    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = rlane; p < num_pairs; p += LANES_PER_ROW) {
        uint4 wg = wg_pairs[p], wu = wu_pairs[p];
        uint16_t sgp = sg_pairs[p], sup = su_pairs[p];
        const uint8_t* bg = reinterpret_cast<const uint8_t*>(&wg);
        const uint8_t* bu = reinterpret_cast<const uint8_t*>(&wu);
        float sg0 = fp8_e4m3_to_f32((uint8_t)(sgp & 0xFF)), su0 = fp8_e4m3_to_f32((uint8_t)(sup & 0xFF));
        float sg1 = fp8_e4m3_to_f32((uint8_t)(sgp >> 8)),   su1 = fp8_e4m3_to_f32((uint8_t)(sup >> 8));
        float2 vg[8], vu[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vg[j] = fp4x2_to_float2(bg[j]);
            vu[j] = fp4x2_to_float2(bu[j]);
        }
        for (int c = 0; c < count; ++c) {
            const uint4* xc = reinterpret_cast<const uint4*>(x + (size_t)toks[c] * H);
            uint4 xv0 = __ldg(xc + p * 4 + 0), xv1 = __ldg(xc + p * 4 + 1);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(xb[j]);
                dg = fmaf(vg[j].x, x2.x, fmaf(vg[j].y, x2.y, dg));
                du = fmaf(vu[j].x, x2.x, fmaf(vu[j].y, x2.y, du));
            }
            xb = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(xb[j]);
                dg = fmaf(vg[j + 4].x, x2.x, fmaf(vg[j + 4].y, x2.y, dg));
                du = fmaf(vu[j + 4].x, x2.x, fmaf(vu[j + 4].y, x2.y, du));
            }
            acc_g[c] = fmaf(dg, sg0, acc_g[c]);
            acc_u[c] = fmaf(du, su0, acc_u[c]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vg[j] = fp4x2_to_float2(bg[j + 8]);
            vu[j] = fp4x2_to_float2(bu[j + 8]);
        }
        for (int c = 0; c < count; ++c) {
            const uint4* xc = reinterpret_cast<const uint4*>(x + (size_t)toks[c] * H);
            uint4 xv2 = __ldg(xc + p * 4 + 2), xv3 = __ldg(xc + p * 4 + 3);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(xb[j]);
                dg = fmaf(vg[j].x, x2.x, fmaf(vg[j].y, x2.y, dg));
                du = fmaf(vu[j].x, x2.x, fmaf(vu[j].y, x2.y, du));
            }
            xb = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(xb[j]);
                dg = fmaf(vg[j + 4].x, x2.x, fmaf(vg[j + 4].y, x2.y, dg));
                du = fmaf(vu[j + 4].x, x2.x, fmaf(vu[j + 4].y, x2.y, du));
            }
            acc_g[c] = fmaf(dg, sg1, acc_g[c]);
            acc_u[c] = fmaf(du, su1, acc_u[c]);
        }
    }
    for (int c = 0; c < count; ++c) {
        float ag = acc_g[c], au = acc_u[c];
        if constexpr (LANES_PER_ROW == 16) {
            ag += __shfl_down_sync(0xffffffff, ag, 8, 16);
            ag += __shfl_down_sync(0xffffffff, ag, 4, 16);
            ag += __shfl_down_sync(0xffffffff, ag, 2, 16);
            ag += __shfl_down_sync(0xffffffff, ag, 1, 16);
            au += __shfl_down_sync(0xffffffff, au, 8, 16);
            au += __shfl_down_sync(0xffffffff, au, 4, 16);
            au += __shfl_down_sync(0xffffffff, au, 2, 16);
            au += __shfl_down_sync(0xffffffff, au, 1, 16);
        } else {
            ag = warp_reduce_sum(ag);
            au = warp_reduce_sum(au);
        }
        float gv = ag * s2g;
        float uv = au * s2u;
        if (rlane == 0) {
            float silu = gv / (1.0f + expf(-gv));
            out_inter[(size_t)tks[c] * inter_dim + row] = __float2bfloat16(silu * uv);
        }
    }
}

// Zero-atomic, 16-row/block, 128-bit uint4 L2-buffered grouped MoE down-projection (inter_dim == 512 fast path)
__global__ void moe_nvfp4_down_grouped_noatomic_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ group_buf,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ s_down, const float* __restrict__ s2_down,
    float* __restrict__ slot_acc_f32, // [T * top_k, H] f32 (L2-resident, zero atomicAdd!)
    int top_k, int H, int inter_dim
) {
    int g = blockIdx.y;
    if (g >= group_buf[0]) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub = lane >> 4;    // 0 or 1 (2 rows per warp)
    int hlane = lane & 15;  // 0..15 (16 lanes per row)
    int row = blockIdx.x * 16 + wid * 2 + sub;
    if (row >= H) return;

    int expert = group_buf[1 + g];
    int count = group_buf[1025 + g];
    const int32_t* gtk = group_buf + 2049 + g * 8;
    float s2d = s2_down[expert];

    int num_blks = inter_dim >> 4;
    int num_pairs = num_blks >> 1; // 16 for inter_dim == 512
    size_t row_bytes = (size_t)(inter_dim >> 1);
    size_t w_off = (size_t)expert * H * row_bytes + (size_t)row * row_bytes;
    size_t s_off = (size_t)expert * H * num_blks + (size_t)row * num_blks;

    const uint4* wd_pairs = reinterpret_cast<const uint4*>(w_down + w_off);
    const uint16_t* sd_pairs = reinterpret_cast<const uint16_t*>(s_down + s_off);

    if (count == 1) {
        int tk0 = gtk[0];
        const uint4* x0 = reinterpret_cast<const uint4*>(inter + (size_t)tk0 * inter_dim);
        float acc = 0.0f;
        for (int p = hlane; p < num_pairs; p += 16) {
            uint4 wd = ldcs_u4(wd_pairs + p);
            uint16_t sdp = sd_pairs[p];
            const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd);
            uint4 xv0 = __ldg(x0 + p * 4 + 0);
            uint4 xv1 = __ldg(x0 + p * 4 + 1);
            uint4 xv2 = __ldg(x0 + p * 4 + 2);
            uint4 xv3 = __ldg(x0 + p * 4 + 3);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float d0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p0[j]);
                float2 vd = fp4x2_to_float2(bd[j]);
                d0 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d0));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p1[j]);
                float2 vd = fp4x2_to_float2(bd[j + 4]);
                d0 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d0));
            }
            acc = fmaf(d0, fp8_e4m3_to_f32((uint8_t)(sdp & 0xFF)), acc);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            float d1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p2[j]);
                float2 vd = fp4x2_to_float2(bd[j + 8]);
                d1 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d1));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p3[j]);
                float2 vd = fp4x2_to_float2(bd[j + 12]);
                d1 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d1));
            }
            acc = fmaf(d1, fp8_e4m3_to_f32((uint8_t)(sdp >> 8)), acc);
        }
        acc += __shfl_down_sync(0xffffffff, acc, 8);
        acc += __shfl_down_sync(0xffffffff, acc, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 2);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (hlane == 0) {
            slot_acc_f32[(size_t)tk0 * H + row] = acc * (topk_weights[tk0] * s2d);
        }
        return;
    }

    float acc_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = hlane; p < num_pairs; p += 16) {
        uint4 wd = wd_pairs[p];
        uint16_t sdp = sd_pairs[p];
        const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd);
        float sd0 = fp8_e4m3_to_f32((uint8_t)(sdp & 0xFF));
        float sd1 = fp8_e4m3_to_f32((uint8_t)(sdp >> 8));
        float2 vd0[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) vd0[j] = fp4x2_to_float2(bd[j]);
        for (int c = 0; c < count; ++c) {
            int tk = gtk[c];
            const uint4* xb = reinterpret_cast<const uint4*>(inter + (size_t)tk * inter_dim) + p * 4;
            uint4 x0 = __ldg(xb + 0), x1 = __ldg(xb + 1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p0[j]);
                dot = fmaf(vd0[j].x, xv.x, fmaf(vd0[j].y, xv.y, dot));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p1[j]);
                dot = fmaf(vd0[j + 4].x, xv.x, fmaf(vd0[j + 4].y, xv.y, dot));
            }
            acc_c[c] = fmaf(dot, sd0, acc_c[c]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) vd0[j] = fp4x2_to_float2(bd[j + 8]);
        for (int c = 0; c < count; ++c) {
            int tk = gtk[c];
            const uint4* xb = reinterpret_cast<const uint4*>(inter + (size_t)tk * inter_dim) + p * 4;
            uint4 x2 = __ldg(xb + 2), x3 = __ldg(xb + 3);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p2[j]);
                dot = fmaf(vd0[j].x, xv.x, fmaf(vd0[j].y, xv.y, dot));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p3[j]);
                dot = fmaf(vd0[j + 4].x, xv.x, fmaf(vd0[j + 4].y, xv.y, dot));
            }
            acc_c[c] = fmaf(dot, sd1, acc_c[c]);
        }
    }
    for (int c = 0; c < count; ++c) {
        int tk = gtk[c];
        float a = acc_c[c];
        a += __shfl_down_sync(0xffffffff, a, 8);
        a += __shfl_down_sync(0xffffffff, a, 4);
        a += __shfl_down_sync(0xffffffff, a, 2);
        a += __shfl_down_sync(0xffffffff, a, 1);
        if (hlane == 0) {
            slot_acc_f32[(size_t)tk * H + row] = a * (topk_weights[tk] * s2d);
        }
    }
}

// Zero-atomic, 32-row/block, 4-lane/row, 128-bit uint4 L2-buffered grouped MoE down-projection (inter_dim == 640 fast path: 5 exact iters, zero idle lanes!)
__global__ void moe_nvfp4_down_grouped_noatomic_4lane_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ group_buf,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ s_down, const float* __restrict__ s2_down,
    float* __restrict__ slot_acc_f32, // [T * top_k, H] f32
    int top_k, int H, int inter_dim
) {
    int g = blockIdx.y;
    if (g >= group_buf[0]) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub = lane >> 2;    // 0..7 (8 rows per warp)
    int qlane = lane & 3;   // 0..3 (4 lanes per row)
    int row = blockIdx.x * 32 + wid * 8 + sub;
    if (row >= H) return;

    int expert = group_buf[1 + g];
    int count = group_buf[1025 + g];
    const int32_t* gtk = group_buf + 2049 + g * 8;
    float s2d = s2_down[expert];

    int num_blks = inter_dim >> 4;
    int num_pairs = num_blks >> 1; // 20 for inter_dim == 640 -> 5 exact iters!
    size_t row_bytes = (size_t)(inter_dim >> 1);
    size_t w_off = (size_t)expert * H * row_bytes + (size_t)row * row_bytes;
    size_t s_off = (size_t)expert * H * num_blks + (size_t)row * num_blks;

    const uint4* wd_pairs = reinterpret_cast<const uint4*>(w_down + w_off);
    const uint16_t* sd_pairs = reinterpret_cast<const uint16_t*>(s_down + s_off);

    if (count == 1) {
        int tk0 = gtk[0];
        const uint4* x0 = reinterpret_cast<const uint4*>(inter + (size_t)tk0 * inter_dim);
        float acc = 0.0f;
        for (int p = qlane; p < num_pairs; p += 4) {
            uint4 wd = wd_pairs[p];
            uint16_t sdp = sd_pairs[p];
            const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd);
            uint4 xv0 = __ldg(x0 + p * 4 + 0);
            uint4 xv1 = __ldg(x0 + p * 4 + 1);
            uint4 xv2 = __ldg(x0 + p * 4 + 2);
            uint4 xv3 = __ldg(x0 + p * 4 + 3);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float d0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p0[j]);
                float2 vd = fp4x2_to_float2(bd[j]);
                d0 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d0));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p1[j]);
                float2 vd = fp4x2_to_float2(bd[j + 4]);
                d0 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d0));
            }
            acc = fmaf(d0, fp8_e4m3_to_f32((uint8_t)(sdp & 0xFF)), acc);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            float d1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p2[j]);
                float2 vd = fp4x2_to_float2(bd[j + 8]);
                d1 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d1));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 x2 = __bfloat1622float2(p3[j]);
                float2 vd = fp4x2_to_float2(bd[j + 12]);
                d1 = fmaf(vd.x, x2.x, fmaf(vd.y, x2.y, d1));
            }
            acc = fmaf(d1, fp8_e4m3_to_f32((uint8_t)(sdp >> 8)), acc);
        }
        acc += __shfl_down_sync(0xffffffff, acc, 2, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 1, 4);
        if (qlane == 0) {
            slot_acc_f32[(size_t)tk0 * H + row] = acc * (topk_weights[tk0] * s2d);
        }
        return;
    }

    float acc_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = qlane; p < num_pairs; p += 4) {
        uint4 wd = wd_pairs[p];
        uint16_t sdp = sd_pairs[p];
        const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd);
        float sd0 = fp8_e4m3_to_f32((uint8_t)(sdp & 0xFF));
        float sd1 = fp8_e4m3_to_f32((uint8_t)(sdp >> 8));
        float2 vd0[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) vd0[j] = fp4x2_to_float2(bd[j]);
        for (int c = 0; c < count; ++c) {
            int tk = gtk[c];
            const uint4* xb = reinterpret_cast<const uint4*>(inter + (size_t)tk * inter_dim) + p * 4;
            uint4 x0 = __ldg(xb + 0), x1 = __ldg(xb + 1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p0[j]);
                dot = fmaf(vd0[j].x, xv.x, fmaf(vd0[j].y, xv.y, dot));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p1[j]);
                dot = fmaf(vd0[j + 4].x, xv.x, fmaf(vd0[j + 4].y, xv.y, dot));
            }
            acc_c[c] = fmaf(dot, sd0, acc_c[c]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) vd0[j] = fp4x2_to_float2(bd[j + 8]);
        for (int c = 0; c < count; ++c) {
            int tk = gtk[c];
            const uint4* xb = reinterpret_cast<const uint4*>(inter + (size_t)tk * inter_dim) + p * 4;
            uint4 x2 = __ldg(xb + 2), x3 = __ldg(xb + 3);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p2[j]);
                dot = fmaf(vd0[j].x, xv.x, fmaf(vd0[j].y, xv.y, dot));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(p3[j]);
                dot = fmaf(vd0[j + 4].x, xv.x, fmaf(vd0[j + 4].y, xv.y, dot));
            }
            acc_c[c] = fmaf(dot, sd1, acc_c[c]);
        }
    }
    for (int c = 0; c < count; ++c) {
        int tk = gtk[c];
        float a = acc_c[c];
        a += __shfl_down_sync(0xffffffff, a, 2, 4);
        a += __shfl_down_sync(0xffffffff, a, 1, 4);
        if (qlane == 0) {
            slot_acc_f32[(size_t)tk * H + row] = a * (topk_weights[tk] * s2d);
        }
    }
}

__global__ void moe_reduce_slots_f32_to_bf16_kernel(
    const float* __restrict__ slot_acc_f32, // [T * top_k, H] f32
    __nv_bfloat16* __restrict__ out,        // [T, H] bf16
    int T, int top_k, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H;
    if (idx >= total) return;
    int tok = idx / H;
    int h = idx - tok * H;
    const float* base = slot_acc_f32 + (size_t)tok * top_k * H + h;
    float sum = 0.0f;
    if (top_k == 8) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += base[(size_t)k * H];
    } else if (top_k == 10) {
        #pragma unroll
        for (int k = 0; k < 10; ++k) sum += base[(size_t)k * H];
    } else {
        for (int k = 0; k < top_k; ++k) sum += base[(size_t)k * H];
    }
    out[idx] = __float2bfloat16(sum);
}

// Expert-Grouped Tensor-Core Prefill MoE helpers
__global__ void dequant_nvfp4_expert_to_bf16_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_fp8,
    const float* __restrict__ s2_f32,
    __nv_bfloat162* __restrict__ dst_bf162,
    int expert_idx, int rows, int cols
) {
    size_t half_cols = (size_t)(cols >> 1);
    size_t total_bytes = (size_t)rows * half_cols;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;

    int r = (int)(idx / half_cols);
    int byte_c = (int)(idx % half_cols);
    int blk_c = byte_c >> 3;
    int num_blks = cols >> 4;

    const uint8_t* w_exp = w_u8 + (size_t)expert_idx * total_bytes;
    const uint8_t* s_exp = scale_fp8 + (size_t)expert_idx * (size_t)rows * num_blks;

    float sc = fp8_e4m3_to_f32(s_exp[(size_t)r * num_blks + blk_c]) * s2_f32[expert_idx];
    float2 v = fp4x2_to_float2(w_exp[idx]);
    dst_bf162[idx] = __floats2bfloat162_rn(v.x * sc, v.y * sc);
}

__global__ void moe_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ token_indices,
    __nv_bfloat16* __restrict__ dst, int count, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * H) return;
    int m = idx / H;
    int h = idx % H;
    dst[idx] = src[(size_t)token_indices[m] * H + h];
}

__global__ void moe_scatter_add_f32_kernel(
    const __nv_bfloat16* __restrict__ src_bf16, const int32_t* __restrict__ token_indices,
    const float* __restrict__ weights, float* __restrict__ dst_f32, int count, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * H) return;
    int m = idx / H;
    int h = idx % H;
    atomicAdd(&dst_f32[(size_t)token_indices[m] * H + h], __bfloat162float(src_bf16[idx]) * weights[m]);
}

__global__ void f32_to_bf16_kernel(const float* src, __nv_bfloat16* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// ============================================================================
// 8. Two-Stage Multi-Block Argmax (248,320 vocab in ~5 us!)
// ============================================================================

__device__ float g_argmax_vals[256];
__device__ int32_t g_argmax_idxs[256];

__global__ void argmax_stage1_kernel(const float* __restrict__ logits, int n) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { g_argmax_vals[blockIdx.x] = sv[0]; g_argmax_idxs[blockIdx.x] = si[0]; }
}

__global__ void argmax_stage2_kernel(int32_t* out_idx, int num_blocks) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int tid = threadIdx.x;
    sv[tid] = (tid < num_blocks) ? g_argmax_vals[tid] : -FLT_MAX;
    si[tid] = (tid < num_blocks) ? g_argmax_idxs[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) *out_idx = si[0];
}

// Fast 2-Stage Parallel Exact GPU Top-20 for 248,320-vocab sampling (copies 160 bytes instead of 1 MB!)
constexpr int TOPK20_BLOCKS = 64;
__device__ float g_topk20_vals[TOPK20_BLOCKS * 20];
__device__ int32_t g_topk20_idxs[TOPK20_BLOCKS * 20];

__global__ void topk20_stage1_kernel(const float* __restrict__ logits, int n) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t picked[20];
    int tid = threadIdx.x;
    int chunk = (n + TOPK20_BLOCKS - 1) / TOPK20_BLOCKS;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, n);

    float best_v = -FLT_MAX;
    int32_t best_i = -1;
    for (int i = start + tid; i < end; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    for (int k = 0; k < 20; ++k) {
        sv[tid] = best_v;
        si[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
            __syncthreads();
        }
        int32_t win_i = si[0];
        if (tid == 0) {
            picked[k] = win_i;
            g_topk20_vals[blockIdx.x * 20 + k] = sv[0];
            g_topk20_idxs[blockIdx.x * 20 + k] = win_i;
        }
        __syncthreads();
        // Only the winning thread re-scans its ~15 elements in L1/L2 cache!
        if (best_i == win_i && win_i >= 0) {
            best_v = -FLT_MAX;
            best_i = -1;
            for (int i = start + tid; i < end; i += 256) {
                bool used = false;
                for (int p = 0; p <= k; ++p) {
                    if (picked[p] == i) { used = true; break; }
                }
                if (!used) {
                    float v = logits[i];
                    if (v > best_v) { best_v = v; best_i = i; }
                }
            }
        }
    }
}

__global__ void topk20_stage2_kernel(int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t picked[20];
    int tid = threadIdx.x;
    constexpr int TOTAL = TOPK20_BLOCKS * 20; // 1280 candidates

    float best_v = -FLT_MAX;
    int32_t best_i = -1;
    for (int i = tid; i < TOTAL; i += 256) {
        float v = g_topk20_vals[i];
        int32_t id = g_topk20_idxs[i];
        if (id >= 0 && v > best_v) { best_v = v; best_i = id; }
    }

    for (int k = 0; k < 20; ++k) {
        sv[tid] = best_v;
        si[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
            __syncthreads();
        }
        int32_t win_i = si[0];
        if (tid == 0) {
            picked[k] = win_i;
            out_ids[k] = win_i;
            out_vals[k] = sv[0];
        }
        __syncthreads();
        if (best_i == win_i && win_i >= 0) {
            best_v = -FLT_MAX;
            best_i = -1;
            for (int i = tid; i < TOTAL; i += 256) {
                int32_t id = g_topk20_idxs[i];
                if (id < 0) continue;
                bool used = false;
                for (int p = 0; p <= k; ++p) {
                    if (picked[p] == id) { used = true; break; }
                }
                if (!used) {
                    float v = g_topk20_vals[i];
                    if (v > best_v) { best_v = v; best_i = id; }
                }
            }
        }
    }
}

// ============================================================================
// C Launchers
// ============================================================================

__device__ __forceinline__ uint4 q2_ldcs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Register-tiled Q2 screen for K=3072, M=1..16: each warp processes ROWS weight
// rows per iteration, reusing x conversions across rows. Each 64-weight block is
// loaded as one 128-bit ld.global.cs.v4.u32 (evict-first, no L2 pollution) and
// scaled once per block. Dynamic SMEM M*6144 B.
template<int M_VAL, int ROWS, bool WRITE_Y = true>
__global__ void __launch_bounds__(256, 2) q2_lmhead_screen_k3072_rt_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M_VAL, 3072]
    const uint8_t* __restrict__ W_q2,         // [N, 768]
    const __nv_bfloat16* __restrict__ W_sc,   // [N, 48]
    float* __restrict__ y,                    // [M_VAL, N]
    int32_t* __restrict__ cand_ids,           // [M_VAL, 1024]
    int N,
    float* __restrict__ cand_vals = nullptr   // optional [M_VAL, 1024] Q2 scores
) {
    constexpr int NUM_BLOCKS = 512;
    constexpr int WARPS = 8;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    extern __shared__ __align__(16) unsigned char smem_q2rt[];
    __nv_bfloat162* s_x = reinterpret_cast<__nv_bfloat162*>(smem_q2rt);
    __shared__ float s_bv0[WARPS][M_VAL];
    __shared__ float s_bv1[WARPS][M_VAL];
    __shared__ int32_t s_bi0[WARPS][M_VAL];
    __shared__ int32_t s_bi1[WARPS][M_VAL];

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
    constexpr int TOTAL_PAIRS = M_VAL * 1536;
    for (int idx = threadIdx.x; idx < TOTAL_PAIRS; idx += blockDim.x) {
        int m = idx / 1536;
        int rem = idx - m * 1536;
        int g = rem >> 5;
        int j = rem & 31;
        s_x[((m * 32 + j) * 48) + g] = x2[idx];
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            s_bv0[wid][m] = -1e30f; s_bv1[wid][m] = -1e30f;
            s_bi0[wid][m] = 0;      s_bi1[wid][m] = 0;
        }
    }
    __syncthreads();

    const int base = blockIdx.x * WARPS + wid;
    const int stride = NUM_BLOCKS * WARPS; // 4096
    for (int k0 = 0; ; k0 += ROWS) {
        if (base + (int64_t)stride * k0 >= N) break;
        // Two rows per pass: lanes 0..15 own row rp (48 blocks / 16 lanes = 3 full blocks),
        // lanes 16..31 own row rp+1 => 100% lane utilization with 128-bit streaming loads.
        #pragma unroll
        for (int rp = 0; rp < ROWS; rp += 2) {
            int half = lane >> 4;
            int sub = lane & 15;
            int r = rp + half;
            int row = base + (int64_t)stride * (k0 + r);
            float acc[M_VAL];
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;
            if (row < N) {
                const uint4* w_row4 = reinterpret_cast<const uint4*>(W_q2 + (size_t)row * 768);
                const __nv_bfloat16* sc_row = W_sc + (size_t)row * 48;
                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    int b = it * 16 + sub;
                    uint4 wv = q2_ldcs_u4(w_row4 + b);
                    float sc = __bfloat162float(__ldg(&sc_row[b]));
                    uint32_t words[4] = { wv.x, wv.y, wv.z, wv.w };
                    float dot[M_VAL];
                    #pragma unroll
                    for (int m = 0; m < M_VAL; ++m) dot[m] = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t bits = words[w];
                        int jj_base = w * 8;
                        #pragma unroll 1
                        for (int j = 0; j < 8; ++j) {
                            float2 wf = unpack_q2_pair_f32(bits);
                            bits >>= 4;
                            int jj = jj_base + j;
                            #pragma unroll
                            for (int m = 0; m < M_VAL; ++m) {
                                float2 xf = __bfloat1622float2(s_x[((m * 32 + jj) * 48) + b]);
                                dot[m] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, dot[m]));
                            }
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < M_VAL; ++m) acc[m] = fmaf(dot[m], sc, acc[m]);
                }
            }
            int row1 = base + (int64_t)stride * (k0 + rp + 1);
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], off);
                }
                float val0 = acc[m];
                float val1 = __shfl_sync(0xffffffffu, val0, 16);
                if (lane == 0) {
                    if (row < N) {
                        if constexpr (WRITE_Y) y[(size_t)m * N + row] = val0 - 1000.0f;
                        float bv0 = s_bv0[wid][m];
                        if (val0 > bv0) {
                            s_bv1[wid][m] = bv0; s_bi1[wid][m] = s_bi0[wid][m];
                            s_bv0[wid][m] = val0; s_bi0[wid][m] = row;
                        } else if (val0 > s_bv1[wid][m]) {
                            s_bv1[wid][m] = val0; s_bi1[wid][m] = row;
                        }
                    }
                    if (row1 < N) {
                        if constexpr (WRITE_Y) y[(size_t)m * N + row1] = val1 - 1000.0f;
                        float bv0 = s_bv0[wid][m];
                        if (val1 > bv0) {
                            s_bv1[wid][m] = bv0; s_bi1[wid][m] = s_bi0[wid][m];
                            s_bv0[wid][m] = val1; s_bi0[wid][m] = row1;
                        } else if (val1 > s_bv1[wid][m]) {
                            s_bv1[wid][m] = val1; s_bi1[wid][m] = row1;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x < M_VAL) {
        int m = threadIdx.x;
        float bv0 = -1e30f, bv1 = -1e30f;
        int32_t bi0 = 0, bi1 = 0;
        for (int w = 0; w < WARPS; ++w) {
            float v0 = s_bv0[w][m]; int32_t i0 = s_bi0[w][m];
            if (v0 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v0; bi0 = i0; }
            else if (v0 > bv1) { bv1 = v0; bi1 = i0; }
            float v1 = s_bv1[w][m]; int32_t i1 = s_bi1[w][m];
            if (v1 > bv0) { bv1 = bv0; bi1 = bi0; bv0 = v1; bi0 = i1; }
            else if (v1 > bv1) { bv1 = v1; bi1 = i1; }
        }
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 0] = bi0;
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 1] = bi1;
        if (cand_vals) {
            cand_vals[(size_t)m * 1024 + blockIdx.x * 2 + 0] = bv0;
            cand_vals[(size_t)m * 1024 + blockIdx.x * 2 + 1] = bv1;
        }
    }
}


extern "C" {

void launch_quantize_bf16_to_fp8_rowwise(const void* src_bf16, uint8_t* dst_fp8, float* dst_scale, int N, int K) {
    quantize_bf16_to_fp8_rowwise_kernel<<<N, 256, 0, g_stream>>>((const __nv_bfloat16*)src_bf16, dst_fp8, dst_scale, N, K);
}

void launch_dequant_fp8_to_bf16_rowwise(const uint8_t* src_fp8, const float* src_scale, void* dst_bf16, int N, int K) {
    size_t total_vec = ((size_t)N * K) >> 2;
    dequant_fp8_to_bf16_rowwise_kernel<<<(int)((total_vec + 255) / 256), 256, 0, g_stream>>>(
        src_fp8, src_scale, (__nv_bfloat16*)dst_bf16, N, K
    );
}

void launch_fp8_gemv_nt(const void* x_bf16, const uint8_t* W_fp8, const float* W_scale, void* y, int N, int K, int out_f32) {
    if (N <= 256) {
        fp8_gemv_nt_kernel<2><<<(N + 1) / 2, 64, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, W_fp8, W_scale, y, N, K, out_f32);
    } else {
        fp8_gemv_nt_kernel<8><<<(N + 7) / 8, 256, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, W_fp8, W_scale, y, N, K, out_f32);
    }
}

void launch_fp8_gemm_skinny_tc_nt(const void* x_bf16, const uint8_t* W_fp8, const float* W_scale, void* y, int M, int N, int K, int out_f32) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    if (M <= 16) {
        if (N <= 512 && K >= 1024) {
            fp8_gemm_skinny_tc_smalln_kernel<1><<<(N + 7) / 8, 128, 0, g_stream>>>(x, W_fp8, W_scale, y, M, N, K, out_f32);
        } else {
            fp8_gemm_skinny_tc_nt_kernel<1, 4><<<(N + 31) / 32, 128, 0, g_stream>>>(x, W_fp8, W_scale, y, M, N, K, out_f32);
        }
    } else if (M <= 32) {
        if (N <= 512 && K >= 1024) {
            fp8_gemm_skinny_tc_smalln_kernel<2><<<(N + 7) / 8, 128, 0, g_stream>>>(x, W_fp8, W_scale, y, M, N, K, out_f32);
        } else {
            fp8_gemm_skinny_tc_nt_kernel<2, 4><<<(N + 31) / 32, 128, 0, g_stream>>>(x, W_fp8, W_scale, y, M, N, K, out_f32);
        }
    } else {
        fp8_gemm_skinny_tc_nt_kernel<4, 4><<<(N + 31) / 32, 128, 0, g_stream>>>(x, W_fp8, W_scale, y, M, N, K, out_f32);
    }
}

void launch_fp8_gemm_small_m_nt(const void* x_bf16, const uint8_t* W_fp8, const float* W_scale, void* y, int M, int N, int K, int out_f32) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
#define DISPATCH_FP8_SMALL_M(M_VAL) \
    if (N <= 256) { \
        fp8_gemm_small_m_nt_kernel<4, M_VAL><<<(N + 3) / 4, 128, 0, g_stream>>>(x, W_fp8, W_scale, y, N, K, out_f32); \
    } else { \
        fp8_gemm_small_m_nt_kernel<8, M_VAL><<<(N + 7) / 8, 256, 0, g_stream>>>(x, W_fp8, W_scale, y, N, K, out_f32); \
    }
    switch (M) {
        case 2: DISPATCH_FP8_SMALL_M(2); break;
        case 3: DISPATCH_FP8_SMALL_M(3); break;
        case 4: DISPATCH_FP8_SMALL_M(4); break;
        case 5: DISPATCH_FP8_SMALL_M(5); break;
        case 6: DISPATCH_FP8_SMALL_M(6); break;
        case 7: DISPATCH_FP8_SMALL_M(7); break;
        case 8: DISPATCH_FP8_SMALL_M(8); break;
        default: launch_fp8_gemv_nt(x_bf16, W_fp8, W_scale, y, N, K, out_f32); break;
    }
#undef DISPATCH_FP8_SMALL_M
}

void launch_quantize_bf16_to_q2_group64(const void* src_bf16, uint8_t* dst_q2, void* dst_scale_bf16, int N, int K) {
    quantize_bf16_to_q2_group64_kernel<<<N, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, dst_q2, (__nv_bfloat16*)dst_scale_bf16, N, K
    );
}

void launch_q2_bf16_lmhead_rescore(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, float* y_f32, int M, int N
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
#define DISPATCH_Q2_LM(M_VAL) do { \
    q2_lmhead_screen_k2048_kernel<M_VAL><<<512, 256, 0, g_stream>>>(x, W_q2, sc, y_f32, cand_ids_scratch, N); \
    bf16_lmhead_rescore_k2048_kernel<M_VAL, 2048><<<(1064 + 7) / 8, 256, 0, g_stream>>>(x, wb, cand_ids_scratch, y_f32, N); \
} while (0)
    switch (M) {
        case 1: DISPATCH_Q2_LM(1); break;
        case 2: DISPATCH_Q2_LM(2); break;
        case 3: DISPATCH_Q2_LM(3); break;
        case 4: DISPATCH_Q2_LM(4); break;
        case 5: DISPATCH_Q2_LM(5); break;
        case 6: DISPATCH_Q2_LM(6); break;
        case 7: DISPATCH_Q2_LM(7); break;
        case 8: DISPATCH_Q2_LM(8); break;
        default: break;
    }
#undef DISPATCH_Q2_LM
}

void launch_q2_bf16_lmhead_rescore_k2560(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, float* y_f32, int M, int N
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
#define DISPATCH_Q2_LM2560(M_VAL) do { \
    q2_lmhead_screen_k2560_kernel<M_VAL><<<512, 256, 0, g_stream>>>(x, W_q2, sc, y_f32, cand_ids_scratch, N); \
    bf16_lmhead_rescore_k2048_kernel<M_VAL, 2560><<<(1064 + 7) / 8, 256, 0, g_stream>>>(x, wb, cand_ids_scratch, y_f32, N); \
} while (0)
    switch (M) {
        case 1: DISPATCH_Q2_LM2560(1); break;
        case 2: DISPATCH_Q2_LM2560(2); break;
        case 3: DISPATCH_Q2_LM2560(3); break;
        case 4: DISPATCH_Q2_LM2560(4); break;
        case 5: DISPATCH_Q2_LM2560(5); break;
        case 6: DISPATCH_Q2_LM2560(6); break;
        case 7: DISPATCH_Q2_LM2560(7); break;
        case 8: DISPATCH_Q2_LM2560(8); break;
        default: break;
    }
#undef DISPATCH_Q2_LM2560
}

void launch_q2_bf16_lmhead_rescore_k3072(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, float* y_f32, int M, int N
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
#define DISPATCH_Q2_LM3072(M_VAL) do { \
    q2_lmhead_screen_k3072_kernel<M_VAL><<<512, 256, 0, g_stream>>>(x, W_q2, sc, y_f32, cand_ids_scratch, N); \
    bf16_lmhead_rescore_k2048_kernel<M_VAL, 3072, 0><<<(1064 + 7) / 8, 256, 0, g_stream>>>(x, wb, cand_ids_scratch, y_f32, N); \
} while (0)
    switch (M) {
        case 1: DISPATCH_Q2_LM3072(1); break;
        case 2: DISPATCH_Q2_LM3072(2); break;
        case 3: DISPATCH_Q2_LM3072(3); break;
        case 4: DISPATCH_Q2_LM3072(4); break;
        default: break;
    }
#undef DISPATCH_Q2_LM3072
}


// Wide-M Q2/BF16 LM-head screen (K=3072) for batched decode M=5..16:
// streams the 2-bit head ONCE for up to 16 tokens with 16 warps/CTA + preloaded
// row words, then rescores the top-1024 candidates + control tokens in exact BF16.

#define LAUNCH_Q2_RT(M_VAL, ROWS) do { \
    constexpr int _smem = (M_VAL) * 32 * 48 * (int)sizeof(__nv_bfloat162); \
    static bool _configured = false; \
    if (!_configured) { \
        cudaFuncSetAttribute(q2_lmhead_screen_k3072_rt_kernel<M_VAL, ROWS>, \
                             cudaFuncAttributeMaxDynamicSharedMemorySize, _smem); \
        _configured = true; \
    } \
    q2_lmhead_screen_k3072_rt_kernel<M_VAL, ROWS><<<512, 256, _smem, g_stream>>>( \
        x, W_q2, sc, y_f32, cand_ids_scratch, N); \
} while (0)

extern "C" void launch_q2_bf16_lmhead_rescore_k3072_rt(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, float* y_f32, int M, int N
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
    switch (M) {
        case 1: LAUNCH_Q2_RT(1, 2); break;
        case 2: LAUNCH_Q2_RT(2, 4); break;
        case 3: LAUNCH_Q2_RT(3, 4); break;
        case 4: LAUNCH_Q2_RT(4, 4); break;
        case 5: LAUNCH_Q2_RT(5, 4); break;
        case 6: LAUNCH_Q2_RT(6, 4); break;
        case 7: LAUNCH_Q2_RT(7, 4); break;
        case 8: LAUNCH_Q2_RT(8, 4); break;
        case 9: LAUNCH_Q2_RT(9, 4); break;
        case 10: LAUNCH_Q2_RT(10, 4); break;
        case 11: LAUNCH_Q2_RT(11, 4); break;
        case 12: LAUNCH_Q2_RT(12, 2); break;
        case 13: LAUNCH_Q2_RT(13, 2); break;
        case 14: LAUNCH_Q2_RT(14, 2); break;
        case 15: LAUNCH_Q2_RT(15, 2); break;
        case 16: LAUNCH_Q2_RT(16, 2); break;
        default: break;
    }
    for (int off = 0; off < M; off += 4) {
        int chunk = (M - off < 4) ? (M - off) : 4;
        const __nv_bfloat16* xp = x + (size_t)off * 3072;
        float* yp = y_f32 + (size_t)off * N;
        int32_t* cp = cand_ids_scratch + (size_t)off * 1024;
#define DISPATCH_Q2_RT_RESCORE(MV) \
        bf16_lmhead_rescore_k2048_kernel<MV, 3072, 0><<<(1064 + 7) / 8, 256, 0, g_stream>>>(xp, wb, cp, yp, N)
        switch (chunk) {
            case 1: DISPATCH_Q2_RT_RESCORE(1); break;
            case 2: DISPATCH_Q2_RT_RESCORE(2); break;
            case 3: DISPATCH_Q2_RT_RESCORE(3); break;
            case 4: DISPATCH_Q2_RT_RESCORE(4); break;
            default: break;
        }
#undef DISPATCH_Q2_RT_RESCORE
    }
}
#undef LAUNCH_Q2_RT
} // extern "C"

// Single-pass Tensor-Core (mma.sync.m16n8k16) Q2 LM-head screen (K=3072, M <= 32):
// Streams the 200 MB Q2 head ONCE for up to 32 rows (instead of 2-3x passes at M=12..24),
// uses only ~2.5 KiB SMEM, and skips writing y[M, N] when WRITE_Y == false (greedy_only)!
__device__ __forceinline__ void q2_top2_insert(
    float& bv0, int32_t& bi0, float& bv1, int32_t& bi1, float v, int32_t id
) {
    if (id == bi0) {
        if (v > bv0) bv0 = v;
        return;
    }
    if (v > bv0) {
        bv1 = bv0; bi1 = bi0;
        bv0 = v;   bi0 = id;
    } else if (v > bv1) {
        bv1 = v;   bi1 = id;
    }
}

template<int M_TILES, int K, bool WRITE_Y>
__global__ void __launch_bounds__(256, 2) q2_lmhead_screen_mma_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ W_q2,         // [N, K/4]
    const __nv_bfloat16* __restrict__ W_sc,   // [N, K/64]
    float* __restrict__ y,                    // [M, N] (used only if WRITE_Y)
    int32_t* __restrict__ cand_ids,           // [M, 1024]
    int M, int N,
    float* __restrict__ cand_vals = nullptr   // optional [M, 1024] Q2 scores
) {
    constexpr int M_MAX = M_TILES * 16;
    constexpr int Q2_ROW_BYTES = K >> 2;
    constexpr int Q2_GROUPS = K >> 6;
    constexpr int WARPS = 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2; // 0..7
    const int tid_g = lane & 3;    // 0..3

    __shared__ float s_bv0[WARPS][M_MAX];
    __shared__ float s_bv1[WARPS][M_MAX];
    __shared__ int32_t s_bi0[WARPS][M_MAX];
    __shared__ int32_t s_bi1[WARPS][M_MAX];

    float bv0[M_TILES][2], bv1[M_TILES][2];
    int32_t bi0[M_TILES][2], bi1[M_TILES][2];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        bv0[mt][0] = bv1[mt][0] = bv0[mt][1] = bv1[mt][1] = -1e30f;
        bi0[mt][0] = bi1[mt][0] = bi0[mt][1] = bi1[mt][1] = 0;
    }

    const uint32_t* x_u32[M_TILES][2];
    bool r_valid[M_TILES][2];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + groupID;
        int m1 = m0 + 8;
        r_valid[mt][0] = (m0 < M);
        r_valid[mt][1] = (m1 < M);
        x_u32[mt][0] = reinterpret_cast<const uint32_t*>(x + (size_t)(r_valid[mt][0] ? m0 : 0) * K);
        x_u32[mt][1] = reinterpret_cast<const uint32_t*>(x + (size_t)(r_valid[mt][1] ? m1 : 0) * K);
    }

    const int stride = 512 * WARPS * 8; // 32768
    for (int r0 = (blockIdx.x * WARPS + wid) * 8; r0 < N; r0 += stride) {
        int row = r0 + groupID;
        bool row_ok = (row < N);
        const uint4* w_row = row_ok ? reinterpret_cast<const uint4*>(W_q2 + (size_t)row * Q2_ROW_BYTES) : nullptr;
        const __nv_bfloat16* sc_row = row_ok ? (W_sc + (size_t)row * Q2_GROUPS) : nullptr;

        float acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

        #pragma unroll 1
        for (int g4 = 0; g4 < Q2_GROUPS; g4 += 4) {
            // Coalesced 64B streaming load of 4 consecutive Q2 groups per row (tid_g 0..3 -> g4..g4+3),
            // using ld.global.cs so 200 MB W_q2 doesn't evict x from L1!
            uint4 w16_mine = make_uint4(0, 0, 0, 0);
            if (row_ok) {
                const uint4* wp = &w_row[g4 + tid_g];
                asm volatile(
                    "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(w16_mine.x), "=r"(w16_mine.y), "=r"(w16_mine.z), "=r"(w16_mine.w)
                    : "l"(wp));
            }
            uint2 sc4 = (row_ok && tid_g == 0)
                ? __ldg(reinterpret_cast<const uint2*>(&sc_row[g4]))
                : make_uint2(0, 0);
            sc4.x = __shfl_sync(0xFFFFFFFFu, sc4.x, groupID * 4);
            sc4.y = __shfl_sync(0xFFFFFFFFu, sc4.y, groupID * 4);
            #pragma unroll
            for (int dg = 0; dg < 4; ++dg) {
                int src_lane = groupID * 4 + dg;
                const uint32_t ww[4] = {
                    __shfl_sync(0xFFFFFFFFu, w16_mine.x, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w16_mine.y, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w16_mine.z, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w16_mine.w, src_lane),
                };
                uint16_t sc_bits = (dg < 2)
                    ? (uint16_t)(sc4.x >> (dg * 16))
                    : (uint16_t)(sc4.y >> ((dg - 2) * 16));
                float sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sc_bits));
                int g = g4 + dg;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t w32 = ww[ks];
                    float2 f0 = unpack_q2_pair_f32(w32 >> (tid_g * 4));
                    float2 f1 = unpack_q2_pair_f32(w32 >> (16 + tid_g * 4));
                    __nv_bfloat162 bf0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                    __nv_bfloat162 bf1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bf0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bf1);
                    int kw = (g * 64 + ks * 16) / 2 + tid_g;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint32_t a0 = r_valid[mt][0] ? __ldg(x_u32[mt][0] + kw) : 0u;
                        uint32_t a1 = r_valid[mt][1] ? __ldg(x_u32[mt][1] + kw) : 0u;
                        uint32_t a2 = r_valid[mt][0] ? __ldg(x_u32[mt][0] + kw + 4) : 0u;
                        uint32_t a3 = r_valid[mt][1] ? __ldg(x_u32[mt][1] + kw + 4) : 0u;
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
            }
        }

        int col0 = r0 + tid_g * 2;
        int col1 = col0 + 1;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + groupID;
            int m1 = m0 + 8;
            if (r_valid[mt][0]) {
                if (col0 < N) {
                    if constexpr (WRITE_Y) y[(size_t)m0 * N + col0] = acc[mt][0] - 1000.0f;
                    q2_top2_insert(bv0[mt][0], bi0[mt][0], bv1[mt][0], bi1[mt][0], acc[mt][0], col0);
                }
                if (col1 < N) {
                    if constexpr (WRITE_Y) y[(size_t)m0 * N + col1] = acc[mt][1] - 1000.0f;
                    q2_top2_insert(bv0[mt][0], bi0[mt][0], bv1[mt][0], bi1[mt][0], acc[mt][1], col1);
                }
            }
            if (r_valid[mt][1]) {
                if (col0 < N) {
                    if constexpr (WRITE_Y) y[(size_t)m1 * N + col0] = acc[mt][2] - 1000.0f;
                    q2_top2_insert(bv0[mt][1], bi0[mt][1], bv1[mt][1], bi1[mt][1], acc[mt][2], col0);
                }
                if (col1 < N) {
                    if constexpr (WRITE_Y) y[(size_t)m1 * N + col1] = acc[mt][3] - 1000.0f;
                    q2_top2_insert(bv0[mt][1], bi0[mt][1], bv1[mt][1], bi1[mt][1], acc[mt][3], col1);
                }
            }
        }
    }

    // Reduce top-2 across the 4 lanes (tid_g = 0..3) sharing the same groupID (same m!)
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            float v0 = bv0[mt][sub], v1 = bv1[mt][sub];
            int32_t i0 = bi0[mt][sub], i1 = bi1[mt][sub];
            #pragma unroll
            for (int off = 2; off >= 1; off >>= 1) {
                float ov0 = __shfl_xor_sync(0xffffffffu, v0, off);
                int32_t oi0 = __shfl_xor_sync(0xffffffffu, i0, off);
                float ov1 = __shfl_xor_sync(0xffffffffu, v1, off);
                int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off);
                q2_top2_insert(v0, i0, v1, i1, ov0, oi0);
                q2_top2_insert(v0, i0, v1, i1, ov1, oi1);
            }
            if (tid_g == 0) {
                int m = mt * 16 + sub * 8 + groupID;
                s_bv0[wid][m] = v0; s_bi0[wid][m] = i0;
                s_bv1[wid][m] = v1; s_bi1[wid][m] = i1;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < M) {
        int m = threadIdx.x;
        float v0 = -1e30f, v1 = -1e30f;
        int32_t i0 = 0, i1 = 0;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            q2_top2_insert(v0, i0, v1, i1, s_bv0[w][m], s_bi0[w][m]);
            q2_top2_insert(v0, i0, v1, i1, s_bv1[w][m], s_bi1[w][m]);
        }
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 0] = i0;
        cand_ids[(size_t)m * 1024 + blockIdx.x * 2 + 1] = i1;
        if (cand_vals) {
            cand_vals[(size_t)m * 1024 + blockIdx.x * 2 + 0] = v0;
            cand_vals[(size_t)m * 1024 + blockIdx.x * 2 + 1] = v1;
        }
    }
}

// O(1) Top-64 selection from 1024 Q2 candidates per row m via 512-thread SMEM bitonic sort (<0.005 ms).
// Writes sorted top-64 (top64_ids, top64_vals), 65th Q2 score (q2_65th[m]), and writes back
// remaining 960 candidate IDs to cand_ids[m, 64..1023] for zero-sync fallback if margin check fails.
__global__ void q2_lmhead_select_top64_kernel(
    int32_t* __restrict__ cand_ids,   // [M, 1024]
    const float* __restrict__ cand_vals, // [M, 1024]
    int32_t* __restrict__ top64_ids,  // [M, 64]
    float* __restrict__ top64_vals,   // [M, 64]
    float* __restrict__ q2_65th,      // [M]
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..511

    __shared__ float s_v[1024];
    __shared__ int32_t s_id[1024];

    size_t base = (size_t)m * 1024;
    s_v[tid] = cand_vals[base + tid];
    s_id[tid] = cand_ids[base + tid];
    s_v[tid + 512] = cand_vals[base + tid + 512];
    s_id[tid + 512] = cand_ids[base + tid + 512];
    __syncthreads();

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            bool descending = ((i & k) == 0);
            float vi = s_v[i], vj = s_v[ixj];
            int32_t ii = s_id[i], ij = s_id[ixj];
            bool swap = descending ? (vi < vj || (vi == vj && ii > ij))
                                   : (vi > vj || (vi == vj && ii < ij));
            if (swap) {
                s_v[i] = vj; s_v[ixj] = vi;
                s_id[i] = ij; s_id[ixj] = ii;
            }
            __syncthreads();
        }
    }

    if (tid < 64) {
        top64_ids[(size_t)m * 64 + tid] = s_id[tid];
        top64_vals[(size_t)m * 64 + tid] = s_v[tid];
    }
    if (tid == 64) {
        q2_65th[m] = s_v[64];
    }
    if (tid >= 64) {
        cand_ids[base + tid] = s_id[tid];
    }
    cand_ids[base + tid + 512] = s_id[tid + 512];
}

// Exact BF16 rescore of Top-64 Q2 candidates + 40 control tokens (104 rows = 10.2x less DRAM!).
// Grid = (parts, M) with 64 threads (2 warps/CTA); parts=48 at M=1 saturates all 48 GB10 SMs.
// Also tracks max |bf16_score - q2_score| across top-64 for exact margin safety check.
template<int K, int CTRL_START>
__global__ void bf16_lmhead_rescore_top64_part_argmax_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const __nv_bfloat16* __restrict__ W_bf16,     // [N, K]
    const int32_t* __restrict__ top64_ids,        // [M, 64]
    const float* __restrict__ top64_vals,         // [M, 64]
    float* __restrict__ part_vals,                // [M, parts]
    int32_t* __restrict__ part_ids,               // [M, parts]
    float* __restrict__ part_max_err,             // [M, parts]
    float* __restrict__ part_sums,                // [M, parts] online softmax mass rel. to part best
    int M, int N, int parts,
    const int32_t* __restrict__ rare_ids,
    const int32_t* __restrict__ rare_counts,
    int max_rare
) {
    constexpr int NUM_TOP = 64;
    constexpr int BASE_TOTAL = 104; // 64 top screened + 40 control tokens
    constexpr int K_VEC = K >> 3;
    int part = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;
    int wid = threadIdx.x >> 5; // 0..1
    int lane = threadIdx.x & 31;

    int rare_n = (rare_ids != nullptr && rare_counts != nullptr && max_rare > 0) ? rare_counts[m] : 0;
    if (rare_n < 0) rare_n = 0;
    if (rare_n > max_rare) rare_n = max_rare;
    const int total = BASE_TOTAL + rare_n;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * K);
    float best_v = -1e30f;
    int32_t best_id = 0;
    float max_err = 0.0f;
    float sum_exp = 0.0f;

    for (int cidx = part * 2 + wid; cidx < total; cidx += parts * 2) {
        int32_t row;
        if (cidx < NUM_TOP) row = top64_ids[(size_t)m * NUM_TOP + cidx];
        else if (cidx < BASE_TOTAL) row = CTRL_START + (cidx - NUM_TOP);
        else row = rare_ids[(size_t)m * max_rare + (cidx - BASE_TOTAL)];
        if (row < 0 || row >= N) continue;
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * K);
        float acc = 0.0f;
        #pragma unroll
        for (int c = lane; c < K_VEC; c += 32) {
            uint4 wv = __ldg(&w_vec[c]);
            uint4 xv = __ldg(&x_vec[c]);
            const uint2* w2 = reinterpret_cast<const uint2*>(&wv);
            const uint2* x2 = reinterpret_cast<const uint2*>(&xv);
            float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
            unpack_bf16_u2(w2[0], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[0], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
            unpack_bf16_u2(w2[1], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[1], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (cidx < NUM_TOP) {
                float q2v = top64_vals[(size_t)m * NUM_TOP + cidx];
                float abs_err = fabsf(acc - q2v);
                if (abs_err > max_err) max_err = abs_err;
            }
            if (acc > best_v || (acc == best_v && row < best_id)) {
                if (best_v > -1e29f) sum_exp *= expf(best_v - acc);
                sum_exp += 1.0f;
                best_v = acc;
                best_id = row;
            } else {
                sum_exp += expf(acc - best_v);
            }
        }
    }

    __shared__ float s_v[2];
    __shared__ int32_t s_id[2];
    __shared__ float s_err[2];
    __shared__ float s_sum[2];
    if (lane == 0) {
        s_v[wid] = best_v;
        s_id[wid] = best_id;
        s_err[wid] = max_err;
        s_sum[wid] = sum_exp;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bid = s_id[0];
        float me = s_err[0];
        float sum = s_sum[0];
        float bv1 = s_v[1];
        float sum1 = s_sum[1];
        if (bv1 > bv || (bv1 == bv && s_id[1] < bid)) {
            sum = sum * expf(bv - bv1) + sum1;
            bv = bv1;
            bid = s_id[1];
        } else {
            sum += sum1 * expf(bv1 - bv);
        }
        if (s_err[1] > me) me = s_err[1];
        part_vals[m * parts + part] = bv;
        part_ids[m * parts + part] = bid;
        part_max_err[m * parts + part] = me;
        part_sums[m * parts + part] = sum;
    }
}

__global__ void bf16_lmhead_rescore_top64_final_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_max_err,
    const float* __restrict__ part_sums,
    const float* __restrict__ q2_65th,
    int32_t* __restrict__ argmax_out,
    float* __restrict__ best_vals_out,
    int32_t* __restrict__ need_full,
    float* __restrict__ conf_out,
    int M, int parts
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float bv = part_vals[m * parts];
    int32_t bid = part_ids[m * parts];
    float me = part_max_err[m * parts];
    float sum = part_sums[m * parts];
    for (int p = 1; p < parts; ++p) {
        float v = part_vals[m * parts + p];
        int32_t id = part_ids[m * parts + p];
        float e = part_max_err[m * parts + p];
        float ps = part_sums[m * parts + p];
        if (v > bv || (v == bv && id < bid)) {
            sum = sum * expf(bv - v) + ps;
            bv = v;
            bid = id;
        } else {
            sum += ps * expf(v - bv);
        }
        if (e > me) me = e;
    }
    argmax_out[m] = bid;
    best_vals_out[m] = bv;
    if (conf_out != nullptr) conf_out[m] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    // Exact margin safety check: track max |bf16 - q2| across top-64 (avoiding selection bias
    // from Q2 overestimation on top-64). If bv > q2_65th + 1.25*max_abs_err + 0.25,
    // skip the 960-row fallback; otherwise trigger zero-sync GPU fallback on rows 64..1023.
    need_full[m] = (bv > q2_65th[m] + 1.25f * me + 0.25f) ? 0 : 1;
}

// Zero-sync CUDA-Graph-safe fallback: exits in ~2 us when need_full[m] == 0.
// When triggered, rescores remaining 960 candidates (cand_ids[m, 64..1023]) in exact BF16.
template<int K>
__global__ void bf16_lmhead_rescore_fallback_part_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const int32_t* __restrict__ cand_ids,     // [M, 1024]
    const int32_t* __restrict__ need_full,    // [M]
    float* __restrict__ fb_part_vals,         // [M, 16]
    int32_t* __restrict__ fb_part_ids,        // [M, 16]
    int M, int N
) {
    int m = blockIdx.y;
    if (m >= M || !need_full[m]) return;
    constexpr int K_VEC = K >> 3;
    int part = blockIdx.x; // 0..15
    int wid = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * K);
    float best_v = -1e30f;
    int32_t best_id = 0;

    for (int cidx = 64 + part * 8 + wid; cidx < 1024; cidx += 16 * 8) {
        int32_t row = cand_ids[(size_t)m * 1024 + cidx];
        if (row < 0 || row >= N) continue;
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * K);
        float acc = 0.0f;
        #pragma unroll
        for (int c = lane; c < K_VEC; c += 32) {
            uint4 wv = __ldg(&w_vec[c]);
            uint4 xv = __ldg(&x_vec[c]);
            const uint2* w2 = reinterpret_cast<const uint2*>(&wv);
            const uint2* x2 = reinterpret_cast<const uint2*>(&xv);
            float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
            unpack_bf16_u2(w2[0], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[0], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
            unpack_bf16_u2(w2[1], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[1], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0 && (acc > best_v || (acc == best_v && row < best_id))) {
            best_v = acc;
            best_id = row;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) {
        s_v[wid] = best_v;
        s_id[wid] = best_id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bid = s_id[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_id[w] < bid)) {
                bv = s_v[w];
                bid = s_id[w];
            }
        }
        fb_part_vals[m * 16 + part] = bv;
        fb_part_ids[m * 16 + part] = bid;
    }
}

__global__ void bf16_lmhead_rescore_fallback_final_kernel(
    const float* __restrict__ fb_part_vals,
    const int32_t* __restrict__ fb_part_ids,
    const float* __restrict__ best_vals_in,
    const int32_t* __restrict__ need_full,
    int32_t* __restrict__ argmax_out,
    int M
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || !need_full[m]) return;
    float bv = best_vals_in[m];
    int32_t bid = argmax_out[m];
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        float v = fb_part_vals[m * 16 + p];
        int32_t id = fb_part_ids[m * 16 + p];
        if (v > bv || (v == bv && id < bid)) {
            bv = v;
            bid = id;
        }
    }
    argmax_out[m] = bid;
}

// Direct BF16 rescore -> partial argmax (16 blocks per row m) for greedy_only (0 y[M, N] traffic!)
__global__ void bf16_lmhead_rescore_part_argmax_k3072_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, 3072]
    const __nv_bfloat16* __restrict__ W_bf16, // [N, 3072]
    const int32_t* __restrict__ cand_ids,     // [M, 1024]
    float* __restrict__ part_vals,            // [M, 16]
    int32_t* __restrict__ part_ids,           // [M, 16]
    int M, int N
) {
    constexpr int NUM_CANDS = 1024;
    constexpr int TOTAL = 1064; // 1024 screened + 40 control tokens (0..39)
    constexpr int K_VEC = 3072 >> 3; // 384 uint4s
    int part = blockIdx.x; // 0..15
    int m = blockIdx.y;    // 0..M-1
    if (m >= M) return;
    int wid = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * 3072);
    float best_v = -1e30f;
    int32_t best_id = 0;

    for (int cidx = part * 8 + wid; cidx < TOTAL; cidx += 16 * 8) {
        int32_t row = (cidx < NUM_CANDS) ? cand_ids[(size_t)m * NUM_CANDS + cidx] : (cidx - NUM_CANDS);
        if (row < 0 || row >= N) continue;
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * 3072);
        float acc = 0.0f;
        #pragma unroll
        for (int c = lane; c < K_VEC; c += 32) {
            uint4 wv = __ldg(&w_vec[c]);
            uint4 xv = __ldg(&x_vec[c]);
            const uint2* w2 = reinterpret_cast<const uint2*>(&wv);
            const uint2* x2 = reinterpret_cast<const uint2*>(&xv);
            float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
            unpack_bf16_u2(w2[0], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[0], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
            unpack_bf16_u2(w2[1], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[1], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0 && (acc > best_v || (acc == best_v && row < best_id))) {
            best_v = acc;
            best_id = row;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) {
        s_v[wid] = best_v;
        s_id[wid] = best_id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bid = s_id[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_id[w] < bid)) {
                bv = s_v[w];
                bid = s_id[w];
            }
        }
        part_vals[m * 16 + part] = bv;
        part_ids[m * 16 + part] = bid;
    }
}

__global__ void bf16_lmhead_rescore_final_argmax_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t* __restrict__ argmax_out,
    int M
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float bv = part_vals[m * 16];
    int32_t bid = part_ids[m * 16];
    #pragma unroll
    for (int p = 1; p < 16; ++p) {
        float v = part_vals[m * 16 + p];
        int32_t id = part_ids[m * 16 + p];
        if (v > bv || (v == bv && id < bid)) {
            bv = v;
            bid = id;
        }
    }
    argmax_out[m] = bid;
}

extern "C" {

void launch_q2_bf16_lmhead_rescore_k3072_mma(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, float* y_f32, int M, int N
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
    if (M <= 4) {
#define LAUNCH_Q2_RT_Y(MV, ROWS) \
        q2_lmhead_screen_k3072_rt_kernel<MV, ROWS, true><<<512, 256, (MV) * 32 * 48 * (int)sizeof(__nv_bfloat162), g_stream>>>( \
            x, W_q2, sc, y_f32, cand_ids_scratch, N)
        switch (M) {
            case 1: LAUNCH_Q2_RT_Y(1, 2); break;
            case 2: LAUNCH_Q2_RT_Y(2, 4); break;
            case 3: LAUNCH_Q2_RT_Y(3, 4); break;
            case 4: LAUNCH_Q2_RT_Y(4, 4); break;
            default: break;
        }
#undef LAUNCH_Q2_RT_Y
    } else if (M <= 16) {
        q2_lmhead_screen_mma_kernel<1, 3072, true><<<512, 256, 0, g_stream>>>(x, W_q2, sc, y_f32, cand_ids_scratch, M, N);
    } else {
        q2_lmhead_screen_mma_kernel<2, 3072, true><<<512, 256, 0, g_stream>>>(x, W_q2, sc, y_f32, cand_ids_scratch, M, N);
    }
    for (int off = 0; off < M; off += 4) {
        int chunk = (M - off < 4) ? (M - off) : 4;
        const __nv_bfloat16* xp = x + (size_t)off * 3072;
        float* yp = y_f32 + (size_t)off * N;
        int32_t* cp = cand_ids_scratch + (size_t)off * 1024;
#define DISPATCH_Q2_MMA_RESCORE(MV) \
        bf16_lmhead_rescore_k2048_kernel<MV, 3072, 0><<<(1064 + 7) / 8, 256, 0, g_stream>>>(xp, wb, cp, yp, N)
        switch (chunk) {
            case 1: DISPATCH_Q2_MMA_RESCORE(1); break;
            case 2: DISPATCH_Q2_MMA_RESCORE(2); break;
            case 3: DISPATCH_Q2_MMA_RESCORE(3); break;
            case 4: DISPATCH_Q2_MMA_RESCORE(4); break;
            default: break;
        }
#undef DISPATCH_Q2_MMA_RESCORE
    }
}

} // extern "C"

template<int K, int CTRL_START>
static void launch_q2_bf16_lmhead_argmax_mma_impl(
    const __nv_bfloat16* x, const uint8_t* W_q2, const __nv_bfloat16* sc, const __nv_bfloat16* wb,
    int32_t* cand_ids_scratch, int32_t* argmax_out, int M, int N_vocab, int N_screen,
    const int32_t* rare_ids, const int32_t* rare_counts, int max_rare, float* conf_out
) {
    float* cand_vals     = reinterpret_cast<float*>(cand_ids_scratch + 32768);
    int32_t* top64_ids   = cand_ids_scratch + 65536;
    float* top64_vals    = reinterpret_cast<float*>(cand_ids_scratch + 67584);
    float* q2_65th       = reinterpret_cast<float*>(cand_ids_scratch + 69632);
    float* best_vals     = reinterpret_cast<float*>(cand_ids_scratch + 69664);
    int32_t* need_full   = cand_ids_scratch + 69696;
    float* part_vals     = reinterpret_cast<float*>(cand_ids_scratch + 70000);
    int32_t* part_ids    = cand_ids_scratch + 71536;
    float* part_max_err  = reinterpret_cast<float*>(cand_ids_scratch + 73072);
    float* part_sums     = reinterpret_cast<float*>(cand_ids_scratch + 73600);

    for (int off = 0; off < M; off += 32) {
        int chunk = (M - off < 32) ? (M - off) : 32;
        const __nv_bfloat16* xp = x + (size_t)off * K;
        int32_t* ap = argmax_out + off;

        if constexpr (K == 3072) {
            if (chunk <= 4) {
#define LAUNCH_Q2_RT_NOY(MV, ROWS) \
                q2_lmhead_screen_k3072_rt_kernel<MV, ROWS, false><<<512, 256, (MV) * 32 * 48 * (int)sizeof(__nv_bfloat162), g_stream>>>( \
                    xp, W_q2, sc, nullptr, cand_ids_scratch, N_screen, cand_vals)
                switch (chunk) {
                    case 1: LAUNCH_Q2_RT_NOY(1, 2); break;
                    case 2: LAUNCH_Q2_RT_NOY(2, 4); break;
                    case 3: LAUNCH_Q2_RT_NOY(3, 4); break;
                    case 4: LAUNCH_Q2_RT_NOY(4, 4); break;
                    default: break;
                }
#undef LAUNCH_Q2_RT_NOY
            } else if (chunk <= 16) {
                q2_lmhead_screen_mma_kernel<1, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N_screen, cand_vals);
            } else {
                q2_lmhead_screen_mma_kernel<2, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N_screen, cand_vals);
            }
        } else {
            if (chunk <= 16) {
                q2_lmhead_screen_mma_kernel<1, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N_screen, cand_vals);
            } else {
                q2_lmhead_screen_mma_kernel<2, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N_screen, cand_vals);
            }
        }
        q2_lmhead_select_top64_kernel<<<chunk, 512, 0, g_stream>>>(
            cand_ids_scratch, cand_vals, top64_ids, top64_vals, q2_65th, chunk
        );
        int parts = (chunk == 1) ? 48 : ((chunk <= 3) ? 24 : 16);
        dim3 g_top64(parts, chunk);
        const int32_t* rare_ids_c = rare_ids ? (rare_ids + (size_t)off * max_rare) : nullptr;
        const int32_t* rare_counts_c = rare_counts ? (rare_counts + off) : nullptr;
        bf16_lmhead_rescore_top64_part_argmax_kernel<K, CTRL_START><<<g_top64, 64, 0, g_stream>>>(
            xp, wb, top64_ids, top64_vals, part_vals, part_ids, part_max_err, part_sums, chunk, N_vocab, parts,
            rare_ids_c, rare_counts_c, max_rare
        );
        float* conf_c = conf_out ? (conf_out + off) : nullptr;
        bf16_lmhead_rescore_top64_final_kernel<<<1, 32, 0, g_stream>>>(
            part_vals, part_ids, part_max_err, part_sums, q2_65th, ap, best_vals, need_full, conf_c, chunk, parts
        );
        dim3 g_fb(16, chunk);
        bf16_lmhead_rescore_fallback_part_kernel<K><<<g_fb, 256, 0, g_stream>>>(
            xp, wb, cand_ids_scratch, need_full, part_vals, part_ids, chunk, N_vocab
        );
        bf16_lmhead_rescore_fallback_final_kernel<<<1, 32, 0, g_stream>>>(
            part_vals, part_ids, best_vals, need_full, ap, chunk
        );
    }
}

extern "C" void launch_q2_bf16_lmhead_argmax_mma(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, int32_t* argmax_out, int M, int N, int K
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
    if (K == 2048) {
        launch_q2_bf16_lmhead_argmax_mma_impl<2048, 248044>(x, W_q2, sc, wb, cand_ids_scratch, argmax_out, M, N, N, nullptr, nullptr, 0, nullptr);
    } else if (K == 2560) {
        launch_q2_bf16_lmhead_argmax_mma_impl<2560, 248044>(x, W_q2, sc, wb, cand_ids_scratch, argmax_out, M, N, N, nullptr, nullptr, 0, nullptr);
    } else if (K == 3072) {
        launch_q2_bf16_lmhead_argmax_mma_impl<3072, 0>(x, W_q2, sc, wb, cand_ids_scratch, argmax_out, M, N, N, nullptr, nullptr, 0, nullptr);
    }
}

extern "C" void launch_q2_bf16_lmhead_argmax_mma_shortlist(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, int32_t* argmax_out, int M, int N_vocab, int N_screen, int K,
    const int32_t* rare_ids, const int32_t* rare_counts, int max_rare, float* conf_out
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
    if (K == 2048) {
        launch_q2_bf16_lmhead_argmax_mma_impl<2048, 248044>(x, W_q2, sc, wb, cand_ids_scratch, argmax_out, M, N_vocab, N_screen, rare_ids, rare_counts, max_rare, conf_out);
    } else if (K == 2560) {
        launch_q2_bf16_lmhead_argmax_mma_impl<2560, 248044>(x, W_q2, sc, wb, cand_ids_scratch, argmax_out, M, N_vocab, N_screen, rare_ids, rare_counts, max_rare, conf_out);
    } else if (K == 3072) {
        launch_q2_bf16_lmhead_argmax_mma_impl<3072, 0>(x, W_q2, sc, wb, cand_ids_scratch, argmax_out, M, N_vocab, N_screen, rare_ids, rare_counts, max_rare, conf_out);
    }
}

extern "C" void launch_q2_bf16_lmhead_argmax_k3072_mma(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, int32_t* argmax_out, int M, int N
) {
    launch_q2_bf16_lmhead_argmax_mma(x_bf16, W_q2, W_scale_bf16, W_bf16, cand_ids_scratch, argmax_out, M, N, 3072);
}

// Fast sampled decode LM-head: rescores top-64 Q2-screened candidates + 40 control tokens (104 rows total,
// 10x fewer BF16 reads than full 1064-row rescore, ZERO [M, vocab] FP32 logits traffic!).
// Grid: (13, M), Block: 256 (8 warps/block -> 104 warps/row = 1 warp per candidate).
template<int K, int CTRL_START>
__global__ void bf16_lmhead_rescore_top104_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const int32_t* __restrict__ top64_ids,    // [M, 64]
    int32_t* __restrict__ out_ids,            // [M, 104]
    float* __restrict__ out_vals,             // [M, 104]
    int M, int N
) {
    constexpr int K_VEC = K >> 3;
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cidx = blockIdx.x * 8 + wid; // 0..103
    if (m >= M || cidx >= 104) return;

    int32_t row = (cidx < 64) ? top64_ids[m * 64 + cidx] : (CTRL_START + (cidx - 64));
    float acc = -1e30f;
    if (row >= 0 && row < N) {
        const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * K);
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * K);
        acc = 0.0f;
        #pragma unroll
        for (int c = lane; c < K_VEC; c += 32) {
            uint4 wv = __ldg(&w_vec[c]);
            uint4 xv = __ldg(&x_vec[c]);
            const uint2* w2 = reinterpret_cast<const uint2*>(&wv);
            const uint2* x2 = reinterpret_cast<const uint2*>(&xv);
            float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
            unpack_bf16_u2(w2[0], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[0], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
            unpack_bf16_u2(w2[1], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[1], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
        }
        acc = warp_reduce_sum(acc);
    }
    if (lane == 0) {
        out_ids[m * 104 + cidx] = row;
        out_vals[m * 104 + cidx] = acc;
    }
}

// Deduplicate the 104 rescored candidates and select exact top-20 (descending) + argmax_out[m].
// Grid: M, Block: 128.
__global__ void bf16_lmhead_select_topk20_from_104_kernel(
    const int32_t* __restrict__ in_ids,   // [M, 104]
    const float* __restrict__ in_vals,    // [M, 104]
    int32_t* __restrict__ sample_ids,     // [M, 20]
    float* __restrict__ sample_vals,      // [M, 20]
    int32_t* __restrict__ argmax_out,     // [M]
    int M
) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    if (m >= M) return;

    __shared__ int32_t s_id[104];
    __shared__ float s_val[104];
    if (tid < 104) {
        s_id[tid] = in_ids[m * 104 + tid];
        s_val[tid] = in_vals[m * 104 + tid];
    }
    __syncthreads();

    // Deduplicate control tokens (64..103) that already appeared in top-64 (0..63)
    if (tid >= 64 && tid < 104) {
        int32_t my_id = s_id[tid];
        for (int j = 0; j < 64; ++j) {
            if (s_id[j] == my_id) {
                s_val[tid] = -1e30f;
                break;
            }
        }
    }
    __syncthreads();

    // Select top-20 in descending order (single warp / thread 0 over 104 shared elems = ~1 us)
    if (tid == 0) {
        for (int k = 0; k < 20; ++k) {
            int best_j = k;
            float best_v = s_val[k];
            int32_t best_id = s_id[k];
            for (int j = k + 1; j < 104; ++j) {
                float v = s_val[j];
                int32_t id = s_id[j];
                if (v > best_v || (v == best_v && id < best_id)) {
                    best_v = v;
                    best_id = id;
                    best_j = j;
                }
            }
            if (best_j != k) {
                s_val[best_j] = s_val[k];
                s_id[best_j] = s_id[k];
                s_val[k] = best_v;
                s_id[k] = best_id;
            }
            sample_ids[m * 20 + k] = best_id;
            sample_vals[m * 20 + k] = best_v;
        }
        argmax_out[m] = s_id[0];
    }
}

template<int K, int CTRL_START>
static void launch_q2_bf16_lmhead_topk20_mma_impl(
    const __nv_bfloat16* x, const uint8_t* W_q2, const __nv_bfloat16* sc, const __nv_bfloat16* wb,
    int32_t* cand_ids_scratch, int32_t* sample_ids_out, float* sample_vals_out, int32_t* argmax_out,
    int M, int N
) {
    float* cand_vals     = reinterpret_cast<float*>(cand_ids_scratch + 32768);
    int32_t* top64_ids   = cand_ids_scratch + 65536;
    float* top64_vals    = reinterpret_cast<float*>(cand_ids_scratch + 67584);
    float* q2_65th       = reinterpret_cast<float*>(cand_ids_scratch + 69632);
    int32_t* out104_ids  = cand_ids_scratch + 70000;
    float* out104_vals   = reinterpret_cast<float*>(cand_ids_scratch + 73328);

    for (int off = 0; off < M; off += 32) {
        int chunk = (M - off < 32) ? (M - off) : 32;
        const __nv_bfloat16* xp = x + (size_t)off * K;
        int32_t* sids = sample_ids_out + (size_t)off * 20;
        float* svals = sample_vals_out + (size_t)off * 20;
        int32_t* ap = argmax_out + off;

        if constexpr (K == 3072) {
            if (chunk <= 4) {
#define LAUNCH_Q2_RT_NOY_SAMP(MV, ROWS) \
                q2_lmhead_screen_k3072_rt_kernel<MV, ROWS, false><<<512, 256, (MV) * 32 * 48 * (int)sizeof(__nv_bfloat162), g_stream>>>( \
                    xp, W_q2, sc, nullptr, cand_ids_scratch, N, cand_vals)
                switch (chunk) {
                    case 1: LAUNCH_Q2_RT_NOY_SAMP(1, 2); break;
                    case 2: LAUNCH_Q2_RT_NOY_SAMP(2, 4); break;
                    case 3: LAUNCH_Q2_RT_NOY_SAMP(3, 4); break;
                    case 4: LAUNCH_Q2_RT_NOY_SAMP(4, 4); break;
                    default: break;
                }
#undef LAUNCH_Q2_RT_NOY_SAMP
            } else if (chunk <= 16) {
                q2_lmhead_screen_mma_kernel<1, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N, cand_vals);
            } else {
                q2_lmhead_screen_mma_kernel<2, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N, cand_vals);
            }
        } else {
            if (chunk <= 16) {
                q2_lmhead_screen_mma_kernel<1, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N, cand_vals);
            } else {
                q2_lmhead_screen_mma_kernel<2, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N, cand_vals);
            }
        }
        q2_lmhead_select_top64_kernel<<<chunk, 512, 0, g_stream>>>(
            cand_ids_scratch, cand_vals, top64_ids, top64_vals, q2_65th, chunk
        );
        dim3 g104(13, chunk);
        bf16_lmhead_rescore_top104_kernel<K, CTRL_START><<<g104, 256, 0, g_stream>>>(
            xp, wb, top64_ids, out104_ids, out104_vals, chunk, N
        );
        bf16_lmhead_select_topk20_from_104_kernel<<<chunk, 128, 0, g_stream>>>(
            out104_ids, out104_vals, sids, svals, ap, chunk
        );
    }
}

extern "C" void launch_q2_bf16_lmhead_topk20_mma(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, int32_t* sample_ids_out, float* sample_vals_out, int32_t* argmax_out,
    int M, int N, int K
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
    if (K == 2048) {
        launch_q2_bf16_lmhead_topk20_mma_impl<2048, 248044>(x, W_q2, sc, wb, cand_ids_scratch, sample_ids_out, sample_vals_out, argmax_out, M, N);
    } else if (K == 2560) {
        launch_q2_bf16_lmhead_topk20_mma_impl<2560, 248044>(x, W_q2, sc, wb, cand_ids_scratch, sample_ids_out, sample_vals_out, argmax_out, M, N);
    } else if (K == 3072) {
        launch_q2_bf16_lmhead_topk20_mma_impl<3072, 0>(x, W_q2, sc, wb, cand_ids_scratch, sample_ids_out, sample_vals_out, argmax_out, M, N);
    }
}

extern "C" void launch_q2_bf16_lmhead_topk20_k3072_mma(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, int32_t* sample_ids_out, float* sample_vals_out, int32_t* argmax_out,
    int M, int N
) {
    launch_q2_bf16_lmhead_topk20_mma(x_bf16, W_q2, W_scale_bf16, W_bf16, cand_ids_scratch, sample_ids_out, sample_vals_out, argmax_out, M, N, 3072);
}

// Fast DFlash2 draft LM-head: Q2 screen over hot_vocab -> BF16 rescore top-64 -> exact top-16 (0 unary_logits traffic!).
template<int K>
__global__ void bf16_lmhead_rescore_top64_only_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K]
    const int32_t* __restrict__ top64_ids,    // [M, 64]
    float* __restrict__ out_vals,             // [M, 64]
    int M, int N
) {
    constexpr int K_VEC = K >> 3;
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cidx = blockIdx.x * 8 + wid; // 0..63
    if (m >= M || cidx >= 64) return;

    int32_t row = top64_ids[m * 64 + cidx];
    float acc = -1e30f;
    if (row >= 0 && row < N) {
        const uint4* x_vec = reinterpret_cast<const uint4*>(x + (size_t)m * K);
        const uint4* w_vec = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * K);
        acc = 0.0f;
        #pragma unroll
        for (int c = lane; c < K_VEC; c += 32) {
            uint4 wv = __ldg(&w_vec[c]);
            uint4 xv = __ldg(&x_vec[c]);
            const uint2* w2 = reinterpret_cast<const uint2*>(&wv);
            const uint2* x2 = reinterpret_cast<const uint2*>(&xv);
            float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
            unpack_bf16_u2(w2[0], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[0], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
            unpack_bf16_u2(w2[1], wf0, wf1, wf2, wf3);
            unpack_bf16_u2(x2[1], xf0, xf1, xf2, xf3);
            acc = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc))));
        }
        acc = warp_reduce_sum(acc);
    }
    if (lane == 0) {
        out_vals[m * 64 + cidx] = acc;
    }
}

template<int TOPK = 16>
__global__ void bf16_lmhead_select_topk_from_64_kernel(
    const int32_t* __restrict__ in_ids,   // [M, 64]
    const float* __restrict__ in_vals,    // [M, 64]
    int32_t* __restrict__ topk_ids,       // [M, TOPK]
    float* __restrict__ topk_vals,        // [M, TOPK]
    int M
) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    if (m >= M) return;

    __shared__ int32_t s_id[64];
    __shared__ float s_val[64];
    if (tid < 64) {
        s_id[tid] = in_ids[m * 64 + tid];
        s_val[tid] = in_vals[m * 64 + tid];
    }
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < TOPK; ++k) {
            int best_j = k;
            float best_v = s_val[k];
            int32_t best_id = s_id[k];
            for (int j = k + 1; j < 64; ++j) {
                float v = s_val[j];
                int32_t id = s_id[j];
                if (v > best_v || (v == best_v && id < best_id)) {
                    best_v = v;
                    best_id = id;
                    best_j = j;
                }
            }
            if (best_j != k) {
                s_val[best_j] = s_val[k];
                s_id[best_j] = s_id[k];
                s_val[k] = best_v;
                s_id[k] = best_id;
            }
            topk_ids[m * TOPK + k] = best_id;
            topk_vals[m * TOPK + k] = best_v;
        }
    }
}

template<int K, int TOPK = 16>
static void launch_q2_bf16_lmhead_topk_mma_impl(
    const __nv_bfloat16* x, const uint8_t* W_q2, const __nv_bfloat16* sc, const __nv_bfloat16* wb,
    int32_t* cand_ids_scratch, int32_t* topk_ids_out, float* topk_vals_out, int M, int N
) {
    float* cand_vals     = reinterpret_cast<float*>(cand_ids_scratch + 32768);
    int32_t* top64_ids   = cand_ids_scratch + 65536;
    float* top64_vals    = reinterpret_cast<float*>(cand_ids_scratch + 67584);
    float* q2_65th       = reinterpret_cast<float*>(cand_ids_scratch + 69632);
    float* out64_vals    = reinterpret_cast<float*>(cand_ids_scratch + 70000);

    for (int off = 0; off < M; off += 32) {
        int chunk = (M - off < 32) ? (M - off) : 32;
        const __nv_bfloat16* xp = x + (size_t)off * K;
        int32_t* oids = topk_ids_out + (size_t)off * TOPK;
        float* ovals = topk_vals_out + (size_t)off * TOPK;

        if (chunk <= 16) {
            q2_lmhead_screen_mma_kernel<1, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N, cand_vals);
        } else {
            q2_lmhead_screen_mma_kernel<2, K, false><<<512, 256, 0, g_stream>>>(xp, W_q2, sc, nullptr, cand_ids_scratch, chunk, N, cand_vals);
        }
        q2_lmhead_select_top64_kernel<<<chunk, 512, 0, g_stream>>>(
            cand_ids_scratch, cand_vals, top64_ids, top64_vals, q2_65th, chunk
        );
        dim3 g64(8, chunk);
        bf16_lmhead_rescore_top64_only_kernel<K><<<g64, 256, 0, g_stream>>>(
            xp, wb, top64_ids, out64_vals, chunk, N
        );
        bf16_lmhead_select_topk_from_64_kernel<TOPK><<<chunk, 64, 0, g_stream>>>(
            top64_ids, out64_vals, oids, ovals, chunk
        );
    }
}

extern "C" {

void launch_q2_bf16_lmhead_topk_mma(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, int32_t* topk_ids_out, float* topk_vals_out, int M, int N, int K, int topk
) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
    const __nv_bfloat16* sc = (const __nv_bfloat16*)W_scale_bf16;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)W_bf16;
    if (topk == 32) {
        if (K == 2048) launch_q2_bf16_lmhead_topk_mma_impl<2048, 32>(x, W_q2, sc, wb, cand_ids_scratch, topk_ids_out, topk_vals_out, M, N);
        else if (K == 2560) launch_q2_bf16_lmhead_topk_mma_impl<2560, 32>(x, W_q2, sc, wb, cand_ids_scratch, topk_ids_out, topk_vals_out, M, N);
        else if (K == 3072) launch_q2_bf16_lmhead_topk_mma_impl<3072, 32>(x, W_q2, sc, wb, cand_ids_scratch, topk_ids_out, topk_vals_out, M, N);
    } else {
        if (K == 2048) launch_q2_bf16_lmhead_topk_mma_impl<2048, 16>(x, W_q2, sc, wb, cand_ids_scratch, topk_ids_out, topk_vals_out, M, N);
        else if (K == 2560) launch_q2_bf16_lmhead_topk_mma_impl<2560, 16>(x, W_q2, sc, wb, cand_ids_scratch, topk_ids_out, topk_vals_out, M, N);
        else if (K == 3072) launch_q2_bf16_lmhead_topk_mma_impl<3072, 16>(x, W_q2, sc, wb, cand_ids_scratch, topk_ids_out, topk_vals_out, M, N);
    }
}

void launch_q2_bf16_lmhead_topk16_mma(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, int32_t* topk16_ids_out, float* topk16_vals_out, int M, int N, int K
) {
    launch_q2_bf16_lmhead_topk_mma(x_bf16, W_q2, W_scale_bf16, W_bf16, cand_ids_scratch, topk16_ids_out, topk16_vals_out, M, N, K, 16);
}

void launch_quantize_bf16_to_nvfp4_group16(const void* src_bf16, uint8_t* dst_fp4, uint8_t* dst_scale_fp8, float* dst_row_scale, int N, int K) {
    quantize_bf16_to_nvfp4_group16_kernel<<<N, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, dst_fp4, dst_scale_fp8, dst_row_scale, N, K
    );
}

void launch_dequant_nvfp4_group16_to_bf16(const uint8_t* src_fp4, const uint8_t* src_scale_fp8, const float* src_row_scale, void* dst_bf16, int N, int K) {
    size_t total = (size_t)N * (size_t)(K >> 1);
    dequant_nvfp4_group16_to_bf16_kernel<<<(int)((total + 255) / 256), 256, 0, g_stream>>>(
        src_fp4, src_scale_fp8, src_row_scale, (__nv_bfloat162*)dst_bf16, N, K
    );
}

void launch_nvfp4_gemv_nt(const void* x_bf16, const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale, void* y, int N, int K, int out_f32) {
    if (N <= 256) {
        nvfp4_gemv_nt_kernel<2><<<(N + 1) / 2, 64, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, W_fp4, W_scale_fp8, W_row_scale, y, N, K, out_f32);
    } else {
        nvfp4_gemv_nt_kernel<8><<<(N + 7) / 8, 256, 0, g_stream>>>((const __nv_bfloat16*)x_bf16, W_fp4, W_scale_fp8, W_row_scale, y, N, K, out_f32);
    }
}

void launch_nvfp4_gemm_small_m_nt(const void* x_bf16, const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale, void* y, int M, int N, int K, int out_f32) {
    const __nv_bfloat16* x = (const __nv_bfloat16*)x_bf16;
#define DISPATCH_SMALL_M(M_VAL) \
    if (N <= 256) { \
        nvfp4_gemm_small_m_nt_kernel<4, M_VAL><<<(N + 3) / 4, 128, 0, g_stream>>>(x, W_fp4, W_scale_fp8, W_row_scale, y, N, K, out_f32); \
    } else { \
        nvfp4_gemm_small_m_nt_kernel<8, M_VAL><<<(N + 7) / 8, 256, 0, g_stream>>>(x, W_fp4, W_scale_fp8, W_row_scale, y, N, K, out_f32); \
    }
    switch (M) {
        case 2: DISPATCH_SMALL_M(2); break;
        case 3: DISPATCH_SMALL_M(3); break;
        case 4: DISPATCH_SMALL_M(4); break;
        case 5: DISPATCH_SMALL_M(5); break;
        case 6: DISPATCH_SMALL_M(6); break;
        case 7: DISPATCH_SMALL_M(7); break;
        case 8: DISPATCH_SMALL_M(8); break;
        default: launch_nvfp4_gemv_nt(x_bf16, W_fp4, W_scale_fp8, W_row_scale, y, N, K, out_f32); break;
    }
#undef DISPATCH_SMALL_M
}

void launch_embed_repeat4_bf16(const int32_t* token_ids, const void* embed_weight, void* out_hyper, int T, int H) {
    embed_repeat4_bf16_kernel<<<T, 256, 0, g_stream>>>(token_ids, (const __nv_bfloat16*)embed_weight, (__nv_bfloat16*)out_hyper, H);
}

void launch_group_rmsnorm_1pw_bf16(const void* x, const void* weight, void* out, int T, int total_dim, int group_size, float eps) {
    int num_groups = total_dim / group_size;
    group_rmsnorm_1pw_bf16_kernel<<<T * num_groups, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, (__nv_bfloat16*)out, total_dim, group_size, eps
    );
}

void launch_hc_inject_and_group_rmsnorm_1pw_and_quantize_nvfp4_bf16(
    void* hyper, const void* block_out, const void* inj_pre, const void* weight, void* out_bf16,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int T, float eps
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * 128 * 512;
        cudaMemsetAsync(dst_scale_swizzled, 0, swz_bytes, g_stream);
    }
    dim3 grid(4, T);
    hc_inject_and_group_rmsnorm_1pw_and_quantize_nvfp4_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)inj_pre,
        (const __nv_bfloat16*)weight, (__nv_bfloat16*)out_bf16,
        dst_fp4, dst_scale_swizzled, T, eps
    );
}

void launch_group_rmsnorm_1pw_and_quantize_nvfp4_bf16(
    const void* x, const void* weight, void* out_bf16,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int T, float eps
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * 128 * 512;
        cudaMemsetAsync(dst_scale_swizzled, 0, swz_bytes, g_stream);
    }
    dim3 grid(4, T);
    group_rmsnorm_1pw_and_quantize_nvfp4_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, (__nv_bfloat16*)out_bf16,
        dst_fp4, dst_scale_swizzled, T, eps
    );
}

void launch_hc_scale_silu_bf16(void* x, int n, float inv_hc) {
    hc_scale_silu_bf16_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((__nv_bfloat16*)x, n, inv_hc);
}

void launch_hc_mix_streams_bf16(const void* mix_pre, const void* normed, void* out, int T, int H) {
    dim3 grid(((H >> 3) + 255) / 256, T);
    hc_mix_streams_bf16_kernel<<<grid, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed, nullptr, (__nv_bfloat16*)out, T, H
    );
}

void launch_hc_mix_streams_and_inject_bf16(
    const void* mix_pre, const void* normed, const void* inj_w, void* out, void* inj_out, int T, int H
) {
    if (H == 2048) {
        hc_mix_streams_and_inject_bf16_kernel<2048><<<T, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed, nullptr,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out, (__nv_bfloat16*)inj_out
        );
    } else if (H == 2560) {
        hc_mix_streams_and_inject_bf16_kernel<2560><<<T, 320, 0, g_stream>>>(
            (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed, nullptr,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out, (__nv_bfloat16*)inj_out
        );
    } else {
        launch_hc_mix_streams_bf16(mix_pre, normed, out, T, H);
    }
}

void launch_hc_mix_streams_scaled_and_inject_bf16(
    const void* mix_pre, const void* normed, const float* col_scale, const void* inj_w,
    void* out, void* inj_out, int T, int H
) {
    if (H == 2048) {
        hc_mix_streams_and_inject_bf16_kernel<2048><<<T, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed, col_scale,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out, (__nv_bfloat16*)inj_out
        );
    } else if (H == 2560) {
        hc_mix_streams_and_inject_bf16_kernel<2560><<<T, 320, 0, g_stream>>>(
            (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed, col_scale,
            (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)out, (__nv_bfloat16*)inj_out
        );
    } else {
        launch_hc_mix_streams_scaled_bf16(mix_pre, normed, col_scale, out, T, H);
    }
}

void launch_hc_mix_streams_scaled_bf16(const void* mix_pre, const void* normed, const float* col_scale, void* out, int T, int H) {
    dim3 grid(((H >> 3) + 255) / 256, T);
    hc_mix_streams_bf16_kernel<<<grid, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed, col_scale, (__nv_bfloat16*)out, T, H
    );
}

void launch_hc_inject_bf16(void* hyper, const void* block_out, const void* inj_pre, int T, int H) {
    dim3 grid(((H >> 3) + 255) / 256, T);
    hc_inject_bf16_kernel<<<grid, 256, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)inj_pre, T, H
    );
}

void launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
    void* hyper, const void* block_out, const void* inj_pre, const void* norm_w, void* out_norm, int T, float eps
) {
    hc_inject_and_group_rmsnorm_1pw_bf16_kernel<2048><<<T * 4, 256, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)inj_pre,
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_norm, eps
    );
}

void launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
    void* hyper, const void* block_out, const void* inj_pre, const void* norm_w, void* out_norm, int T, float eps
) {
    hc_inject_and_group_rmsnorm_1pw_bf16_kernel<2560><<<T * 4, 320, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)inj_pre,
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)out_norm, eps
    );
}

void launch_hc_mix_down_silu_inject_nvfp4(
    const void* hyper_norm_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    const void* inj_w_bf16,
    void* out_mid_bf16, void* out_inj_bf16,
    int M
) {
    int grid = inj_w_bf16 ? 260 : 256;
#define DISPATCH_HC_DOWN_NVFP4(M_VAL) \
    hc_mix_down_silu_inject_nvfp4_kernel<M_VAL><<<grid, 128, 0, g_stream>>>( \
        (const __nv_bfloat16*)hyper_norm_bf16, W_fp4, W_scale_fp8, W_row_scale, \
        (const __nv_bfloat16*)inj_w_bf16, (__nv_bfloat16*)out_mid_bf16, (__nv_bfloat16*)out_inj_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_DOWN_NVFP4(1); break;
        case 2: DISPATCH_HC_DOWN_NVFP4(2); break;
        case 3: DISPATCH_HC_DOWN_NVFP4(3); break;
        case 4: DISPATCH_HC_DOWN_NVFP4(4); break;
        case 5: DISPATCH_HC_DOWN_NVFP4(5); break;
        case 6: DISPATCH_HC_DOWN_NVFP4(6); break;
        case 7: DISPATCH_HC_DOWN_NVFP4(7); break;
        case 8: DISPATCH_HC_DOWN_NVFP4(8); break;
        default: DISPATCH_HC_DOWN_NVFP4(0); break;
    }
#undef DISPATCH_HC_DOWN_NVFP4
}

void launch_hc_mix_up_streams_nvfp4(
    const void* mid_bf16, const void* normed_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    void* out_bf16,
    int M
) {
#define DISPATCH_HC_UP_NVFP4(M_VAL) \
    hc_mix_up_streams_nvfp4_kernel<M_VAL><<<2048 / 8, 256, 0, g_stream>>>( \
        (const __nv_bfloat16*)mid_bf16, (const __nv_bfloat16*)normed_bf16, \
        W_fp4, W_scale_fp8, W_row_scale, (__nv_bfloat16*)out_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_UP_NVFP4(1); break;
        case 2: DISPATCH_HC_UP_NVFP4(2); break;
        case 3: DISPATCH_HC_UP_NVFP4(3); break;
        case 4: DISPATCH_HC_UP_NVFP4(4); break;
        case 5: DISPATCH_HC_UP_NVFP4(5); break;
        case 6: DISPATCH_HC_UP_NVFP4(6); break;
        case 7: DISPATCH_HC_UP_NVFP4(7); break;
        case 8: DISPATCH_HC_UP_NVFP4(8); break;
        default: DISPATCH_HC_UP_NVFP4(0); break;
    }
#undef DISPATCH_HC_UP_NVFP4
}

void launch_hc_mix_down_silu_inject_fp8(
    const void* x_bf16,
    const uint8_t* W_fp8, const float* W_scale,
    const void* inj_w_bf16,
    void* out_mid_bf16, void* out_inj_bf16,
    int M
) {
    int grid = inj_w_bf16 ? 260 : 256;
#define DISPATCH_HC_DOWN(M_VAL) \
    hc_mix_down_silu_inject_fp8_kernel<M_VAL><<<grid, 128, 0, g_stream>>>( \
        (const __nv_bfloat16*)x_bf16, W_fp8, W_scale, \
        (const __nv_bfloat16*)inj_w_bf16, (__nv_bfloat16*)out_mid_bf16, (__nv_bfloat16*)out_inj_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_DOWN(1); break;
        case 2: DISPATCH_HC_DOWN(2); break;
        case 3: DISPATCH_HC_DOWN(3); break;
        case 4: DISPATCH_HC_DOWN(4); break;
        case 5: DISPATCH_HC_DOWN(5); break;
        case 6: DISPATCH_HC_DOWN(6); break;
        case 7: DISPATCH_HC_DOWN(7); break;
        case 8: DISPATCH_HC_DOWN(8); break;
        default: DISPATCH_HC_DOWN(0); break;
    }
#undef DISPATCH_HC_DOWN
}

void launch_hc_mix_up_streams_fp8(
    const void* mid_bf16, const void* normed_bf16,
    const uint8_t* W_fp8, const float* W_scale,
    void* out_bf16, int M
) {
#define DISPATCH_HC_UP(M_VAL) \
    hc_mix_up_streams_fp8_kernel<M_VAL><<<2048 / 8, 256, 0, g_stream>>>( \
        (const __nv_bfloat16*)mid_bf16, (const __nv_bfloat16*)normed_bf16, \
        W_fp8, W_scale, (__nv_bfloat16*)out_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_UP(1); break;
        case 2: DISPATCH_HC_UP(2); break;
        case 3: DISPATCH_HC_UP(3); break;
        case 4: DISPATCH_HC_UP(4); break;
        case 5: DISPATCH_HC_UP(5); break;
        case 6: DISPATCH_HC_UP(6); break;
        case 7: DISPATCH_HC_UP(7); break;
        case 8: DISPATCH_HC_UP(8); break;
        default: DISPATCH_HC_UP(0); break;
    }
#undef DISPATCH_HC_UP
}

void launch_hc_mix_down_silu_inject_nvfp4_h2560(
    const void* hyper_norm_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    const void* inj_w_bf16,
    void* out_mid_bf16, void* out_inj_bf16,
    int M
) {
    int grid = inj_w_bf16 ? 324 : 320;
#define DISPATCH_HC_DOWN_NVFP4_2560(M_VAL) \
    hc_mix_down_silu_inject_nvfp4_kernel<M_VAL, 10240, 320><<<grid, 128, 0, g_stream>>>( \
        (const __nv_bfloat16*)hyper_norm_bf16, W_fp4, W_scale_fp8, W_row_scale, \
        (const __nv_bfloat16*)inj_w_bf16, (__nv_bfloat16*)out_mid_bf16, (__nv_bfloat16*)out_inj_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_DOWN_NVFP4_2560(1); break;
        case 2: DISPATCH_HC_DOWN_NVFP4_2560(2); break;
        case 3: DISPATCH_HC_DOWN_NVFP4_2560(3); break;
        case 4: DISPATCH_HC_DOWN_NVFP4_2560(4); break;
        case 5: DISPATCH_HC_DOWN_NVFP4_2560(5); break;
        case 6: DISPATCH_HC_DOWN_NVFP4_2560(6); break;
        case 7: DISPATCH_HC_DOWN_NVFP4_2560(7); break;
        case 8: DISPATCH_HC_DOWN_NVFP4_2560(8); break;
        default: DISPATCH_HC_DOWN_NVFP4_2560(0); break;
    }
#undef DISPATCH_HC_DOWN_NVFP4_2560
}

void launch_hc_mix_up_streams_nvfp4_h2560(
    const void* mid_bf16, const void* normed_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    void* out_bf16,
    int M
) {
#define DISPATCH_HC_UP_NVFP4_2560(M_VAL) \
    hc_mix_up_streams_nvfp4_kernel<M_VAL, 2560, 320><<<2560 / 8, 256, 0, g_stream>>>( \
        (const __nv_bfloat16*)mid_bf16, (const __nv_bfloat16*)normed_bf16, \
        W_fp4, W_scale_fp8, W_row_scale, (__nv_bfloat16*)out_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_UP_NVFP4_2560(1); break;
        case 2: DISPATCH_HC_UP_NVFP4_2560(2); break;
        case 3: DISPATCH_HC_UP_NVFP4_2560(3); break;
        case 4: DISPATCH_HC_UP_NVFP4_2560(4); break;
        case 5: DISPATCH_HC_UP_NVFP4_2560(5); break;
        case 6: DISPATCH_HC_UP_NVFP4_2560(6); break;
        case 7: DISPATCH_HC_UP_NVFP4_2560(7); break;
        case 8: DISPATCH_HC_UP_NVFP4_2560(8); break;
        default: DISPATCH_HC_UP_NVFP4_2560(0); break;
    }
#undef DISPATCH_HC_UP_NVFP4_2560
}

void launch_hc_mix_down_silu_inject_fp8_h2560(
    const void* x_bf16,
    const uint8_t* W_fp8, const float* W_scale,
    const void* inj_w_bf16,
    void* out_mid_bf16, void* out_inj_bf16,
    int M
) {
    int grid = inj_w_bf16 ? 324 : 320;
#define DISPATCH_HC_DOWN_2560(M_VAL) \
    hc_mix_down_silu_inject_fp8_kernel<M_VAL, 10240, 320><<<grid, 128, 0, g_stream>>>( \
        (const __nv_bfloat16*)x_bf16, W_fp8, W_scale, \
        (const __nv_bfloat16*)inj_w_bf16, (__nv_bfloat16*)out_mid_bf16, (__nv_bfloat16*)out_inj_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_DOWN_2560(1); break;
        case 2: DISPATCH_HC_DOWN_2560(2); break;
        case 3: DISPATCH_HC_DOWN_2560(3); break;
        case 4: DISPATCH_HC_DOWN_2560(4); break;
        case 5: DISPATCH_HC_DOWN_2560(5); break;
        case 6: DISPATCH_HC_DOWN_2560(6); break;
        case 7: DISPATCH_HC_DOWN_2560(7); break;
        case 8: DISPATCH_HC_DOWN_2560(8); break;
        default: DISPATCH_HC_DOWN_2560(0); break;
    }
#undef DISPATCH_HC_DOWN_2560
}

void launch_hc_mix_up_streams_fp8_h2560(
    const void* mid_bf16, const void* normed_bf16,
    const uint8_t* W_fp8, const float* W_scale,
    void* out_bf16, int M
) {
#define DISPATCH_HC_UP_2560(M_VAL) \
    hc_mix_up_streams_fp8_kernel<M_VAL, 2560, 320><<<2560 / 8, 256, 0, g_stream>>>( \
        (const __nv_bfloat16*)mid_bf16, (const __nv_bfloat16*)normed_bf16, \
        W_fp8, W_scale, (__nv_bfloat16*)out_bf16, M)
    switch (M) {
        case 1: DISPATCH_HC_UP_2560(1); break;
        case 2: DISPATCH_HC_UP_2560(2); break;
        case 3: DISPATCH_HC_UP_2560(3); break;
        case 4: DISPATCH_HC_UP_2560(4); break;
        case 5: DISPATCH_HC_UP_2560(5); break;
        case 6: DISPATCH_HC_UP_2560(6); break;
        case 7: DISPATCH_HC_UP_2560(7); break;
        case 8: DISPATCH_HC_UP_2560(8); break;
        default: DISPATCH_HC_UP_2560(0); break;
    }
#undef DISPATCH_HC_UP_2560
}

void launch_ple_gate_bf16(const void* key_normed, const void* query_normed, const void* value, void* out_gated, int T, int H) {
    ple_gate_bf16_kernel<<<T * 4, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)key_normed, (const __nv_bfloat16*)query_normed,
        (const __nv_bfloat16*)value, (__nv_bfloat16*)out_gated, H
    );
}

void launch_dilated_conv1d_silu_bf16(const void* x, const void* weight, void* state, void* out, int T, int C, int kernel_size, int dilation) {
    dilated_conv1d_silu_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, (__nv_bfloat16*)state, (__nv_bfloat16*)out,
        T, C, kernel_size, dilation
    );
}

void launch_add_bf16_inplace(void* dst, const void* src, int n) {
    add_bf16_inplace_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((__nv_bfloat16*)dst, (const __nv_bfloat16*)src, n);
}

void launch_causal_conv1d_silu_bf16(const void* x, const void* weight, void* state, void* out, int T, int C) {
    causal_conv1d_silu_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, (__nv_bfloat16*)state, (__nv_bfloat16*)out, T, C
    );
}

void launch_gdn_recurrent_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias, void* ssm_state_fp16, void* out,
    int T, int k_heads, int v_heads
) {
    dim3 grid(4, v_heads);
    gdn_recurrent_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
        (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
        (const __half*)ssm_state_fp16, (__half*)ssm_state_fp16, nullptr,
        (__nv_bfloat16*)out, T, k_heads, v_heads
    );
}

void launch_gdn_recurrent_bf16_io(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias,
    const void* ssm_in_fp16, void* ssm_out_fp16, void* ssm_backup_fp16, void* out,
    int T, int k_heads, int v_heads
) {
    dim3 grid(4, v_heads);
    gdn_recurrent_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
        (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
        (const __half*)ssm_in_fp16, (__half*)ssm_out_fp16, (__half*)ssm_backup_fp16,
        (__nv_bfloat16*)out, T, k_heads, v_heads
    );
}

void launch_dilated_conv1d_rollback_bf16(
    const void* x, const void* state_in, void* state_out,
    const int32_t* d_n_accept, int blk_sz, int C, int kernel_size, int dilation
) {
    dilated_conv1d_rollback_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)state_in, (__nv_bfloat16*)state_out,
        d_n_accept, blk_sz, C, kernel_size, dilation
    );
}

void launch_causal_conv1d_rollback_bf16(
    const void* x, const void* state_in, void* state_out,
    const int32_t* d_n_accept, int blk_sz, int C
) {
    causal_conv1d_rollback_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)state_in, (__nv_bfloat16*)state_out,
        d_n_accept, blk_sz, C
    );
}

void launch_gdn_recurrent_bf16_rollback(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias,
    const void* ssm_in_fp16, void* ssm_out_fp16,
    const int32_t* d_n_accept, int blk_sz, int k_heads, int v_heads
) {
    dim3 grid(4, v_heads);
    gdn_recurrent_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
        (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
        (const __half*)ssm_in_fp16, (__half*)ssm_out_fp16, nullptr,
        nullptr, 0, k_heads, v_heads, d_n_accept, blk_sz
    );
}

static bool g_gdn_chunk_smem_inited = false;
void launch_gdn_chunked_wy_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias, void* ssm_state_fp16, void* out,
    void* scratch, int T
) {
    if (T < 64) {
        launch_gdn_recurrent_bf16(qkv, a_in, b_in, a_log, dt_bias, ssm_state_fp16, out, T, 16, 32);
        return;
    }
    constexpr int PREP_SMEM = 50432;
    constexpr int INTER_SMEM_16 = 33536;
    constexpr int INTER_SMEM_32 = 31744;
    if (!g_gdn_chunk_smem_inited) {
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<32, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<32, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_inter_tc_kernel<32, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, INTER_SMEM_32);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<48, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<48, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_inter_tc_kernel<48, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, INTER_SMEM_32);
        g_gdn_chunk_smem_inited = true;
    }
    static int max_tile_chunks = -1;
    if (max_tile_chunks < 0) {
        const char* env = getenv("TORTOISE_GDN_TILE_CHUNKS");
        max_tile_chunks = env ? atoi(env) : 6; // 6 chunks = 384 tok = 14.1 MB (< 24 MB GB10 L2!)
        if (max_tile_chunks < 1) max_tile_chunks = 1;
        if (max_tile_chunks > 24) max_tile_chunks = 24;
    }
    uint8_t* base = (uint8_t*)scratch;
    size_t sz_128 = (size_t)max_tile_chunks * 32 * 64 * 128 * 2;
    size_t sz_64  = (size_t)max_tile_chunks * 32 * 64 * 64 * 2;
    __half* W_buf  = (__half*)(base + 0 * sz_128);
    __half* U_buf  = (__half*)(base + 1 * sz_128);
    __half* Qs_buf = (__half*)(base + 2 * sz_128);
    __half* Ks_buf = (__half*)(base + 3 * sz_128);
    __half* L_buf  = (__half*)(base + 4 * sz_128);
    float* Glast_buf      = (float*)(base + 4 * sz_128 + sz_64);

    int total_chunks = T >> 6;
    for (int c0 = 0; c0 < total_chunks; c0 += max_tile_chunks) {
        int nc = min(max_tile_chunks, total_chunks - c0);
        int t_off = c0 * 64;
        gdn_chunk_wy_prep_kernel<32><<<dim3(nc, 32), 128, PREP_SMEM, g_stream>>>(
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
            (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
            W_buf, U_buf, Qs_buf, Ks_buf, L_buf, Glast_buf, t_off
        );
        gdn_chunk_inter_tc_kernel<32, 32><<<dim3(4, 32), 128, INTER_SMEM_32, g_stream>>>(
            W_buf, U_buf, Qs_buf, Ks_buf, L_buf, Glast_buf,
            (__half*)ssm_state_fp16, (__nv_bfloat16*)out, nc, t_off
        );
    }
    int rem = T & 63;
    if (rem > 0) {
        int t_tail = total_chunks * 64;
        launch_gdn_recurrent_bf16(
            (const __nv_bfloat16*)qkv + (size_t)t_tail * 8192,
            (const __nv_bfloat16*)a_in + (size_t)t_tail * 32,
            (const __nv_bfloat16*)b_in + (size_t)t_tail * 32,
            a_log, dt_bias, ssm_state_fp16,
            (__nv_bfloat16*)out + (size_t)t_tail * 4096,
            rem, 16, 32
        );
    }
}

void launch_gdn_chunked_wy_v48_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias, void* ssm_state_fp16, void* out,
    void* scratch, int T
) {
    if (T < 64) {
        launch_gdn_recurrent_bf16(qkv, a_in, b_in, a_log, dt_bias, ssm_state_fp16, out, T, 16, 48);
        return;
    }
    constexpr int PREP_SMEM = 50432;
    constexpr int INTER_SMEM_16 = 33536;
    constexpr int INTER_SMEM_32 = 31744;
    if (!g_gdn_chunk_smem_inited) {
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<32, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<32, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_inter_tc_kernel<32, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, INTER_SMEM_32);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<48, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<48, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_inter_tc_kernel<48, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, INTER_SMEM_32);
        g_gdn_chunk_smem_inited = true;
    }
    static int max_tile_chunks_48 = -1;
    if (max_tile_chunks_48 < 0) {
        const char* env = getenv("TORTOISE_GDN_TILE_CHUNKS");
        max_tile_chunks_48 = env ? atoi(env) : 4; // 4 chunks x 48 heads = 192 blocks = 14.1 MB (< 24 MB GB10 L2!)
        if (max_tile_chunks_48 < 1) max_tile_chunks_48 = 1;
        if (max_tile_chunks_48 > 16) max_tile_chunks_48 = 16;
    }
    uint8_t* base = (uint8_t*)scratch;
    size_t sz_128 = (size_t)max_tile_chunks_48 * 48 * 64 * 128 * 2;
    size_t sz_64  = (size_t)max_tile_chunks_48 * 48 * 64 * 64 * 2;
    __half* W_buf  = (__half*)(base + 0 * sz_128);
    __half* U_buf  = (__half*)(base + 1 * sz_128);
    __half* Qs_buf = (__half*)(base + 2 * sz_128);
    __half* Ks_buf = (__half*)(base + 3 * sz_128);
    __half* L_buf  = (__half*)(base + 4 * sz_128);
    float* Glast_buf      = (float*)(base + 4 * sz_128 + sz_64);

    int total_chunks = T >> 6;
    for (int c0 = 0; c0 < total_chunks; c0 += max_tile_chunks_48) {
        int nc = min(max_tile_chunks_48, total_chunks - c0);
        int t_off = c0 * 64;
        gdn_chunk_wy_prep_kernel<48><<<dim3(nc, 48), 128, PREP_SMEM, g_stream>>>(
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
            (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
            W_buf, U_buf, Qs_buf, Ks_buf, L_buf, Glast_buf, t_off
        );
        gdn_chunk_inter_tc_kernel<48, 32><<<dim3(4, 48), 128, INTER_SMEM_32, g_stream>>>(
            W_buf, U_buf, Qs_buf, Ks_buf, L_buf, Glast_buf,
            (__half*)ssm_state_fp16, (__nv_bfloat16*)out, nc, t_off
        );
    }
    int rem = T & 63;
    if (rem > 0) {
        int t_tail = total_chunks * 64;
        launch_gdn_recurrent_bf16(
            (const __nv_bfloat16*)qkv + (size_t)t_tail * 10240,
            (const __nv_bfloat16*)a_in + (size_t)t_tail * 48,
            (const __nv_bfloat16*)b_in + (size_t)t_tail * 48,
            a_log, dt_bias, ssm_state_fp16,
            (__nv_bfloat16*)out + (size_t)t_tail * 6144,
            rem, 16, 48
        );
    }
}

void launch_rmsnorm_gated_sigmoid_bf16(const void* x, const void* z, const void* weight, void* out, int T, int num_heads, int head_dim, float eps) {
    rmsnorm_gated_sigmoid_bf16_kernel<<<T * num_heads, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)weight, (__nv_bfloat16*)out, head_dim, eps
    );
}

void launch_qsa_split_q_gate_bf16(const void* q_gate_in, void* q_out, void* gate_out, int T, int num_q_heads, int head_dim) {
    int total = T * num_q_heads * head_dim;
    qsa_split_q_gate_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)q_gate_in, (__nv_bfloat16*)q_out, (__nv_bfloat16*)gate_out, T, num_q_heads, head_dim
    );
}

void launch_qsa_split_q_gate_scaled_bf16(
    const void* q_gate_in, const float* row_scale, const float* col_scale,
    void* q_out, void* gate_out, int T, int num_q_heads, int head_dim
) {
    int total = T * num_q_heads * head_dim;
    qsa_split_q_gate_scaled_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)q_gate_in, row_scale, col_scale,
        (__nv_bfloat16*)q_out, (__nv_bfloat16*)gate_out, T, num_q_heads, head_dim
    );
}

void launch_qsa_qk_norm_rope_cache_fp8(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8, float* k_scale, float* v_scale,
    int T, int num_q_heads, int start_pos, const int32_t* d_pos, float eps, float rope_theta
) {
    qsa_q_norm_rope_kernel<<<T * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_norm_w, num_q_heads, start_pos, d_pos, eps, rope_theta
    );
    qsa_kv_norm_rope_cache_fp8_kernel<<<T * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (const __nv_bfloat16*)k_norm_w,
        k_cache_fp8, v_cache_fp8, k_scale, v_scale, start_pos, d_pos, eps, rope_theta
    );
}

void launch_qsa_attention_fp8(
    const void* q, const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale, void* out,
    int T, int num_q_heads, int start_pos, const int32_t* d_pos
) {
    int q_grps = num_q_heads >> 2;
    int q_grps_per_kv = q_grps >> 1;
    size_t q_dim = (size_t)num_q_heads * 256;
    if (T <= 8) {
        dim3 grid(q_grps, QSA_SPLITS);
        for (int i = 0; i < T; ++i) {
            qsa_flash_decode_fp8_splitk_kernel<<<grid, 128, 0, g_stream>>>(
                (const __nv_bfloat16*)q + (size_t)i * q_dim,
                k_cache_fp8, v_cache_fp8, k_scale, v_scale, q_grps_per_kv, start_pos, d_pos, i, nullptr
            );
            qsa_flash_decode_merge_kernel<<<num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out + (size_t)i * q_dim);
        }
    } else if (T >= 16 && num_q_heads == 16) {
        dim3 grid((T + 15) / 16, 2);
        qsa_flash_prefill_fp8_gqa_tc_kernel<16, 8><<<grid, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
            (__nv_bfloat16*)out, T, start_pos, d_pos, nullptr
        );
    } else if (T >= 16 && num_q_heads == 24) {
        dim3 grid((T + 15) / 16, 4);
        qsa_flash_prefill_fp8_gqa_tc_kernel<24, 6><<<grid, 192, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
            (__nv_bfloat16*)out, T, start_pos, d_pos, nullptr
        );
    } else {
        dim3 grid((T + 7) / 8, q_grps);
        qsa_flash_prefill_fp8_kernel<<<grid, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
            (__nv_bfloat16*)out, T, num_q_heads, start_pos, d_pos
        );
    }
}

void launch_sigmoid_gate_mul_bf16(void* x, const void* gate, int n) {
    sigmoid_gate_mul_bf16_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((__nv_bfloat16*)x, (const __nv_bfloat16*)gate, n);
}

void launch_moe_softmax_topk(const float* logits, int32_t* topk_indices, float* topk_weights, int T, int num_experts, int top_k) {
    if (T <= 0) return;
    if (num_experts <= 256 && top_k <= 32) {
        if (T == 1) {
            moe_softmax_topk_warp_kernel<256><<<1, 32, 0, g_stream>>>(logits, topk_indices, topk_weights, T, num_experts, top_k);
        } else {
            int blocks = (T + 3) >> 2;
            moe_softmax_topk_warp_kernel<256><<<blocks, 128, 0, g_stream>>>(logits, topk_indices, topk_weights, T, num_experts, top_k);
        }
    } else if (num_experts <= 512 && top_k <= 32) {
        if (T == 1) {
            moe_softmax_topk_warp_kernel<512><<<1, 32, 0, g_stream>>>(logits, topk_indices, topk_weights, T, num_experts, top_k);
        } else {
            int blocks = (T + 3) >> 2;
            moe_softmax_topk_warp_kernel<512><<<blocks, 128, 0, g_stream>>>(logits, topk_indices, topk_weights, T, num_experts, top_k);
        }
    } else {
        moe_softmax_topk_kernel<<<T, 256, 0, g_stream>>>(logits, topk_indices, topk_weights, num_experts, top_k);
    }
}

void launch_silu_mul_bf16(const void* gate, const void* up, void* out, int n) {
    silu_mul_bf16_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>((const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out, n);
}

void launch_shared_expert_gate_add_bf16(void* moe_out, const void* shared_out, const void* gate_logit, int T, int H) {
    int total = T * H;
    shared_expert_gate_add_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (__nv_bfloat16*)moe_out, (const __nv_bfloat16*)shared_out, (const __nv_bfloat16*)gate_logit, T, H
    );
}

void launch_moe_nvfp4_gate_up_silu(
    const void* x, const int32_t* topk_indices,
    const uint8_t* w_gate, const uint8_t* s_gate, const float* s2_gate,
    const uint8_t* w_up, const uint8_t* s_up, const float* s2_up,
    void* out_inter, int T, int top_k, int H, int inter_dim
) {
    dim3 grid((inter_dim + 3) / 4, T * top_k);
    moe_nvfp4_gate_up_silu_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, topk_indices, w_gate, s_gate, s2_gate, w_up, s_up, s2_up,
        (__nv_bfloat16*)out_inter, top_k, H, inter_dim
    );
}

void launch_moe_nvfp4_down_reduce(
    const void* inter, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_down, const uint8_t* s_down, const float* s2_down,
    void* out, int T, int top_k, int H, int inter_dim
) {
    if (inter_dim == 512 && top_k <= 10) {
        dim3 grid((H + 15) / 16, T);
        moe_nvfp4_down_reduce_i512_kernel<<<grid, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)inter, topk_indices, topk_weights, w_down, s_down, s2_down,
            (__nv_bfloat16*)out, top_k, H
        );
        return;
    }
    if (inter_dim == 640 && top_k <= 10) {
        dim3 grid((H + 31) / 32, T);
        moe_nvfp4_down_reduce_i640_kernel<<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)inter, topk_indices, topk_weights, w_down, s_down, s2_down,
            (__nv_bfloat16*)out, top_k, H
        );
        return;
    }
    dim3 grid((H + 3) / 4, T);
    moe_nvfp4_down_reduce_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)inter, topk_indices, topk_weights, w_down, s_down, s2_down,
        (__nv_bfloat16*)out, top_k, H, inter_dim
    );
}

void launch_moe_nvfp4_grouped_small_t(
    const void* x, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* s_gate, const float* s2_gate,
    const uint8_t* w_up, const uint8_t* s_up, const float* s2_up,
    const uint8_t* w_down, const uint8_t* s_down, const float* s2_down,
    int32_t* group_buf, void* out_inter, float* acc_f32, void* out,
    int T, int top_k, int H, int inter_dim
) {
    int total_slots = T * top_k;
    moe_group_small_t_kernel<<<1, 64, 0, g_stream>>>(topk_indices, group_buf, total_slots);

    if ((H & 31) == 0 && ((H >> 5) & 31) != 0 && ((H >> 5) & 15) == 0) {
        dim3 grid_gu((inter_dim + 15) / 16, total_slots);
        moe_nvfp4_gate_up_silu_grouped_kernel<16><<<grid_gu, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)x, group_buf,
            w_gate, s_gate, s2_gate, w_up, s_up, s2_up,
            (__nv_bfloat16*)out_inter, top_k, H, inter_dim
        );
    } else {
        dim3 grid_gu((inter_dim + 7) / 8, total_slots);
        moe_nvfp4_gate_up_silu_grouped_kernel<32><<<grid_gu, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)x, group_buf,
            w_gate, s_gate, s2_gate, w_up, s_up, s2_up,
            (__nv_bfloat16*)out_inter, top_k, H, inter_dim
        );
    }

    if ((inter_dim & 31) == 0 && ((inter_dim >> 5) & 15) != 0 && ((inter_dim >> 5) & 3) == 0) {
        dim3 grid_dn((H + 31) / 32, total_slots);
        moe_nvfp4_down_grouped_noatomic_4lane_kernel<<<grid_dn, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)out_inter, group_buf, topk_weights,
            w_down, s_down, s2_down, acc_f32, top_k, H, inter_dim
        );
    } else {
        dim3 grid_dn((H + 15) / 16, total_slots);
        moe_nvfp4_down_grouped_noatomic_kernel<<<grid_dn, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)out_inter, group_buf, topk_weights,
            w_down, s_down, s2_down, acc_f32, top_k, H, inter_dim
        );
    }

    int total_out = T * H;
    moe_reduce_slots_f32_to_bf16_kernel<<<(total_out + 255) / 256, 256, 0, g_stream>>>(
        acc_f32, (__nv_bfloat16*)out, T, top_k, H
    );
}

// ============================================================================
// Native Qwen4 BF16 MTP Layer Helpers (fuse_hyper + BF16 256-expert MoE)
// ============================================================================
__global__ void mtp_fuse_hyper_bf16_kernel(
    const __nv_bfloat16* __restrict__ h_proj, // [T, 4, H]
    const __nv_bfloat16* __restrict__ e_proj, // [T, H]
    __nv_bfloat16* __restrict__ out_hyper,    // [T, 4, H]
    int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * 4 * H;
    if (idx >= total) return;
    int t = idx / (4 * H);
    int h = idx % H;
    float v = __bfloat162float(h_proj[idx]) + __bfloat162float(e_proj[(size_t)t * H + h]);
    out_hyper[idx] = __float2bfloat16(v);
}

__global__ void moe_bf16_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, H]
    const int32_t* __restrict__ topk_indices,     // [T, top_k]
    const __nv_bfloat16* __restrict__ w_gate_up,  // [256, 2 * inter_dim, H] (gate = 0..inter, up = inter..2*inter)
    __nv_bfloat16* __restrict__ out_inter,        // [T * top_k, inter_dim]
    int top_k, int H, int inter_dim
) {
    __shared__ __nv_bfloat162 s_x[1024]; // H=2048 -> 4 KB
    int tk = blockIdx.y;
    int t = tk / top_k;
    int expert = topk_indices[tk];

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)t * H);
    int half_H = H >> 1;
    for (int i = threadIdx.x; i < half_H; i += blockDim.x) {
        s_x[i] = x2[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= inter_dim) return;

    size_t exp_base = (size_t)expert * (size_t)(2 * inter_dim) * (size_t)H;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_gate_up + exp_base + (size_t)row * H);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_gate_up + exp_base + (size_t)(inter_dim + row) * H);

    float acc_g = 0.0f, acc_u = 0.0f;
    int num_u4 = H >> 3; // 256
    for (int q = lane; q < num_u4; q += 32) {
        uint4 wg = wg_u4[q];
        uint4 wu = wu_u4[q];
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&wg);
        const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const __nv_bfloat162* xb = s_x + (q << 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xv = __bfloat1622float2(xb[j]);
            float2 gv = __bfloat1622float2(bg[j]);
            float2 uv = __bfloat1622float2(bu[j]);
            acc_g = fmaf(gv.x, xv.x, fmaf(gv.y, xv.y, acc_g));
            acc_u = fmaf(uv.x, xv.x, fmaf(uv.y, xv.y, acc_u));
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float silu = acc_g / (1.0f + expf(-acc_g));
        out_inter[(size_t)tk * inter_dim + row] = __float2bfloat16(silu * acc_u);
    }
}

__global__ void moe_bf16_down_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter,      // [T * top_k, inter_dim]
    const int32_t* __restrict__ topk_indices,     // [T, top_k]
    const float* __restrict__ topk_weights,       // [T, top_k]
    const __nv_bfloat16* __restrict__ w_down,     // [256, H, inter_dim]
    __nv_bfloat16* __restrict__ out,              // [T, H]
    int top_k, int H, int inter_dim
) {
    __shared__ __nv_bfloat162 s_inter[8][256]; // 8 KB
    int t = blockIdx.y;
    int half_I = inter_dim >> 1;
    int total_f2 = top_k * half_I;
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(inter + (size_t)t * top_k * inter_dim);
    for (int i = threadIdx.x; i < total_f2; i += blockDim.x) {
        int k = i / half_I;
        int c = i % half_I;
        s_inter[k][c] = src[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= H) return;

    int num_u4 = inter_dim >> 3; // 64
    float lane_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int expert = topk_indices[(size_t)t * top_k + k];
        float rw = topk_weights[(size_t)t * top_k + k];
        const uint4* wd_u4 = reinterpret_cast<const uint4*>(w_down + ((size_t)expert * H + row) * inter_dim);
        float dot = 0.0f;
        for (int q = lane; q < num_u4; q += 32) {
            uint4 wd = wd_u4[q];
            const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&wd);
            const __nv_bfloat162* xb = s_inter[k] + (q << 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xv = __bfloat1622float2(xb[j]);
                float2 dv = __bfloat1622float2(bd[j]);
                dot = fmaf(dv.x, xv.x, fmaf(dv.y, xv.y, dot));
            }
        }
        lane_acc = fmaf(dot, rw, lane_acc);
    }
    float total_acc = warp_reduce_sum(lane_acc);
    if (lane == 0) {
        out[(size_t)t * H + row] = __float2bfloat16(total_acc);
    }
}

void launch_mtp_fuse_hyper_bf16(const void* h_proj, const void* e_proj, void* out_hyper, int T, int H) {
    int total = T * 4 * H;
    mtp_fuse_hyper_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)h_proj, (const __nv_bfloat16*)e_proj, (__nv_bfloat16*)out_hyper, T, H
    );
}

void launch_moe_bf16_gate_up_silu(
    const void* x, const int32_t* topk_indices, const void* w_gate_up,
    void* out_inter, int T, int top_k, int H, int inter_dim
) {
    dim3 grid((inter_dim + 3) / 4, T * top_k);
    moe_bf16_gate_up_silu_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, topk_indices, (const __nv_bfloat16*)w_gate_up,
        (__nv_bfloat16*)out_inter, top_k, H, inter_dim
    );
}

void launch_moe_bf16_down_reduce(
    const void* inter, const int32_t* topk_indices, const float* topk_weights,
    const void* w_down, void* out, int T, int top_k, int H, int inter_dim
) {
    dim3 grid((H + 3) / 4, T);
    moe_bf16_down_reduce_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)inter, topk_indices, topk_weights, (const __nv_bfloat16*)w_down,
        (__nv_bfloat16*)out, top_k, H, inter_dim
    );
}

// ============================================================================
// FP8 E4M3 Block-128x128 MTP MoE Kernels (Qwen3.8-Flash-Next native MTP)
// ============================================================================
__global__ void moe_fp8_blk128_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, H]
    const int32_t* __restrict__ topk_indices,     // [T, top_k]
    const uint8_t* __restrict__ w_gate_up,        // [E, 2 * inter_dim, H] fp8 e4m3
    const __nv_bfloat16* __restrict__ s_gate_up,  // [E, 2 * (inter_dim/128), H/128] bf16
    __nv_bfloat16* __restrict__ out_inter,        // [T * top_k, inter_dim]
    int top_k, int H, int inter_dim
) {
    __shared__ __nv_bfloat162 s_x[2048]; // up to H=4096 -> 8 KB
    int tk = blockIdx.y;
    int t = tk / top_k;
    int expert = topk_indices[tk];

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)t * H);
    int half_H = H >> 1;
    for (int i = threadIdx.x; i < half_H; i += blockDim.x) {
        s_x[i] = x2[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= inter_dim) return;

    int row_blks = inter_dim >> 7;
    int k_blks = H >> 7;
    int rb = row >> 7;

    size_t exp_w_base = (size_t)expert * (size_t)(2 * inter_dim) * (size_t)H;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_gate_up + exp_w_base + (size_t)row * H);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_gate_up + exp_w_base + (size_t)(inter_dim + row) * H);

    size_t exp_s_base = (size_t)expert * (size_t)(2 * row_blks) * (size_t)k_blks;
    const __nv_bfloat16* sg_row = s_gate_up + exp_s_base + (size_t)rb * k_blks;
    const __nv_bfloat16* su_row = s_gate_up + exp_s_base + (size_t)(row_blks + rb) * k_blks;

    float acc_g = 0.0f, acc_u = 0.0f;
    int num_u4 = H >> 4; // 16 fp8 weights per uint4
    for (int q = lane; q < num_u4; q += 32) {
        uint4 wg = wg_u4[q];
        uint4 wu = wu_u4[q];
        const uint8_t* bg = reinterpret_cast<const uint8_t*>(&wg);
        const uint8_t* bu = reinterpret_cast<const uint8_t*>(&wu);
        const __nv_bfloat162* xb = s_x + (q << 3); // 8 bf162 = 16 elements
        int kb = q >> 3; // 128-element K-block
        float sc_g = __bfloat162float(sg_row[kb]);
        float sc_u = __bfloat162float(su_row[kb]);
        float dg = 0.0f, du = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 xv = __bfloat1622float2(xb[j]);
            dg = fmaf(fp8_e4m3_to_f32(bg[2 * j]), xv.x, fmaf(fp8_e4m3_to_f32(bg[2 * j + 1]), xv.y, dg));
            du = fmaf(fp8_e4m3_to_f32(bu[2 * j]), xv.x, fmaf(fp8_e4m3_to_f32(bu[2 * j + 1]), xv.y, du));
        }
        acc_g = fmaf(dg, sc_g, acc_g);
        acc_u = fmaf(du, sc_u, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float silu = acc_g / (1.0f + expf(-acc_g));
        out_inter[(size_t)tk * inter_dim + row] = __float2bfloat16(silu * acc_u);
    }
}

__global__ void moe_fp8_blk128_down_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter,      // [T * top_k, inter_dim]
    const int32_t* __restrict__ topk_indices,     // [T, top_k]
    const float* __restrict__ topk_weights,       // [T, top_k]
    const uint8_t* __restrict__ w_down,           // [E, H, inter_dim] fp8 e4m3
    const __nv_bfloat16* __restrict__ s_down,     // [E, H/128, inter_dim/128] bf16
    __nv_bfloat16* __restrict__ out,              // [T, H]
    int top_k, int H, int inter_dim
) {
    __shared__ __nv_bfloat162 s_inter[16][512]; // up to top_k=16, inter_dim=1024 -> 32 KB
    int t = blockIdx.y;
    int half_I = inter_dim >> 1;
    int total_f2 = top_k * half_I;
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(inter + (size_t)t * top_k * inter_dim);
    for (int i = threadIdx.x; i < total_f2; i += blockDim.x) {
        int k = i / half_I;
        int c = i % half_I;
        s_inter[k][c] = src[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= H) return;

    int row_blks = H >> 7;
    int k_blks = inter_dim >> 7;
    int rb = row >> 7;
    int num_u4 = inter_dim >> 4; // 16 fp8 weights per uint4

    float lane_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int expert = topk_indices[(size_t)t * top_k + k];
        float rw = topk_weights[(size_t)t * top_k + k];
        const uint4* wd_u4 = reinterpret_cast<const uint4*>(w_down + ((size_t)expert * H + row) * inter_dim);
        const __nv_bfloat16* sd_row = s_down + ((size_t)expert * row_blks + rb) * k_blks;
        float dot = 0.0f;
        for (int q = lane; q < num_u4; q += 32) {
            uint4 wd = wd_u4[q];
            const uint8_t* bd = reinterpret_cast<const uint8_t*>(&wd);
            const __nv_bfloat162* xb = s_inter[k] + (q << 3);
            float sc_d = __bfloat162float(sd_row[q >> 3]);
            float dd = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(xb[j]);
                dd = fmaf(fp8_e4m3_to_f32(bd[2 * j]), xv.x, fmaf(fp8_e4m3_to_f32(bd[2 * j + 1]), xv.y, dd));
            }
            dot = fmaf(dd, sc_d, dot);
        }
        lane_acc = fmaf(dot, rw, lane_acc);
    }
    float total_acc = warp_reduce_sum(lane_acc);
    if (lane == 0) {
        out[(size_t)t * H + row] = __float2bfloat16(total_acc);
    }
}

void launch_moe_fp8_blk128_gate_up_silu(
    const void* x, const int32_t* topk_indices, const uint8_t* w_gate_up, const void* s_gate_up,
    void* out_inter, int T, int top_k, int H, int inter_dim
) {
    dim3 grid((inter_dim + 3) / 4, T * top_k);
    moe_fp8_blk128_gate_up_silu_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, topk_indices, w_gate_up, (const __nv_bfloat16*)s_gate_up,
        (__nv_bfloat16*)out_inter, top_k, H, inter_dim
    );
}

void launch_moe_fp8_blk128_down_reduce(
    const void* inter, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_down, const void* s_down, void* out, int T, int top_k, int H, int inter_dim
) {
    dim3 grid((H + 3) / 4, T);
    moe_fp8_blk128_down_reduce_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)inter, topk_indices, topk_weights, w_down, (const __nv_bfloat16*)s_down,
        (__nv_bfloat16*)out, top_k, H, inter_dim
    );
}

void launch_dequant_nvfp4_expert_to_bf16(
    const uint8_t* w_u8, const uint8_t* scale_fp8, const float* s2_f32,
    void* dst_bf16, int expert_idx, int rows, int cols
) {
    size_t total_bytes = (size_t)rows * (size_t)(cols >> 1);
    dequant_nvfp4_expert_to_bf16_kernel<<<(int)((total_bytes + 255) / 256), 256, 0, g_stream>>>(
        w_u8, scale_fp8, s2_f32, (__nv_bfloat162*)dst_bf16, expert_idx, rows, cols
    );
}

void launch_moe_gather_bf16(const void* src_bf16, const int32_t* token_indices, void* dst_bf16, int count, int H) {
    int total = count * H;
    moe_gather_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, token_indices, (__nv_bfloat16*)dst_bf16, count, H
    );
}

void launch_moe_scatter_add_f32(const void* src_bf16, const int32_t* token_indices, const float* weights, float* dst_f32, int count, int H) {
    int total = count * H;
    moe_scatter_add_f32_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, token_indices, weights, dst_f32, count, H
    );
}

void launch_f32_to_bf16(const float* src, void* dst, int n) {
    f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(src, (__nv_bfloat16*)dst, n);
}

void launch_argmax_f32(const float* logits, int32_t* out_idx, int n) {
    int num_blocks = 128;
    argmax_stage1_kernel<<<num_blocks, 256, 0, g_stream>>>(logits, n);
    argmax_stage2_kernel<<<1, 256, 0, g_stream>>>(out_idx, num_blocks);
}

void launch_topk20_f32(const float* logits, int32_t* out_ids, float* out_vals, int n) {
    topk20_stage1_kernel<<<TOPK20_BLOCKS, 256, 0, g_stream>>>(logits, n);
    topk20_stage2_kernel<<<1, 256, 0, g_stream>>>(out_ids, out_vals);
}

void launch_topk20_batched_f32(const float* logits, int32_t* out_ids, float* out_vals, int B, int n) {
    for (int b = 0; b < B; ++b) {
        topk20_stage1_kernel<<<TOPK20_BLOCKS, 256, 0, g_stream>>>(logits + (size_t)b * n, n);
        topk20_stage2_kernel<<<1, 256, 0, g_stream>>>(out_ids + b * 20, out_vals + b * 20);
    }
}


} // extern "C"

// ============================================================================
// 9. DFlash2 Speculative Drafter Kernels & Batched Argmax
// ============================================================================

__global__ void argmax_batched_f32_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_idx, int vocab_size) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)b * vocab_size;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_size; i += 256) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) out_idx[b] = si[0];
}

__global__ void embed_lookup_bf16_kernel(const int32_t* token_ids, const __nv_bfloat16* embed, __nv_bfloat16* out, int H) {
    int t = blockIdx.x;
    int tok = token_ids[t];
    const __nv_bfloat16* src = embed + (size_t)tok * H;
    __nv_bfloat16* dst = out + (size_t)t * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void rmsnorm_plain_bf16_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int H, float eps) {
    __shared__ float smem[8];
    int t = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * H;
    __nv_bfloat16* orow = out + (size_t)t * H;
    float s = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        s = fmaf(v, v, s);
    }
    s = block_reduce_sum(s, smem);
    float inv = rsqrtf(s / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        orow[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(w[i]));
    }
}

// DFlash2 grouped dynamic conv: arbitrary H (multiple of 16), num_groups=H/16, group_size=16, taps=2
// proj_coeffs: [block_size, 2, 2, num_groups] bf16; base_kernel: [2, 2, H] bf16
__global__ void dflash_grouped_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ proj_coeffs,
    const __nv_bfloat16* __restrict__ base_kernel,
    __nv_bfloat16* __restrict__ out,
    int block_size, int H, int side, int k_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = block_size * H;
    if (idx >= total) return;
    int b = idx / H;
    int c = idx % H;
    int num_groups = H >> 4;
    int g = c >> 4;

    const __nv_bfloat16* bk = base_kernel + (size_t)(side * k_size) * H;
    const __nv_bfloat16* dc = proj_coeffs + (size_t)b * (2 * k_size * num_groups) + (size_t)(side * k_size) * num_groups;

    float val = 0.0f;
    for (int tap = 0; tap < k_size; ++tap) {
        if (b >= tap) {
            float ct = __bfloat162float(bk[(size_t)tap * H + c]) + __bfloat162float(dc[(size_t)tap * num_groups + g]);
            val = fmaf(ct, __bfloat162float(x[(size_t)(b - tap) * H + c]), val);
        }
    }
    out[idx] = __float2bfloat16(val);
}

// DFlash2 Q/K plain RMSNorm + full NeoX RoPE (head_dim=128, half=64, 16 Q / 2 KV)
__global__ void dflash_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ states,
    const __nv_bfloat16* __restrict__ norm_w,
    int num_heads, int start_pos, const int32_t* __restrict__ d_pos, float eps, float rope_theta
) {
    int idx = blockIdx.x; // t * num_heads + h
    int t = idx / num_heads;
    int sp = d_pos ? d_pos[0] : start_pos;
    int pos = sp + t;
    int lane = threadIdx.x; // 0..31 -> 4 elements: lane, lane+32, lane+64, lane+96
    __nv_bfloat16* row = states + (size_t)idx * 128;

    float v[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = __bfloat162float(row[lane + k * 32]);
        sq = fmaf(v[k], v[k], sq);
    }
    sq = __shfl_sync(0xffffffff, warp_reduce_sum(sq), 0);
    float inv = rsqrtf(sq / 128.0f + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = __bfloat162float(__float2bfloat16(v[k] * inv * __bfloat162float(norm_w[lane + k * 32])));
    }

    // Skip RoPE when rope_theta <= 0.0f (e.g. NemoChonk DFlash2 no_rope_layers=[4])
    if (rope_theta <= 0.0f) {
        row[lane + 0] = __float2bfloat16(v[0]);
        row[lane + 32] = __float2bfloat16(v[1]);
        row[lane + 64] = __float2bfloat16(v[2]);
        row[lane + 96] = __float2bfloat16(v[3]);
        return;
    }

    // Full NeoX RoPE (dim 0..63 paired with 64..127): (v[0], v[2]) and (v[1], v[3])
    float f0 = powf(rope_theta, -(float)(lane * 2) / 128.0f);
    float f1 = powf(rope_theta, -(float)((lane + 32) * 2) / 128.0f);
    float c0, s0, c1, s1;
    sincosf((float)pos * f0, &s0, &c0);
    sincosf((float)pos * f1, &s1, &c1);
    float n0 = v[0] * c0 - v[2] * s0;
    float n2 = v[2] * c0 + v[0] * s0;
    float n1 = v[1] * c1 - v[3] * s1;
    float n3 = v[3] * c1 + v[1] * s1;
    row[lane + 0] = __float2bfloat16(n0);
    row[lane + 32] = __float2bfloat16(n1);
    row[lane + 64] = __float2bfloat16(n2);
    row[lane + 96] = __float2bfloat16(n3);
}

__global__ void dflash_kv_write_bf16_kernel(
    const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    int T, int kv_dim, int start_pos, const int32_t* d_pos, int cache_cap
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * kv_dim;
    if (idx >= total) return;
    int sp = d_pos ? d_pos[0] : start_pos;
    int t = idx / kv_dim;
    int c = idx % kv_dim;
    int slot = (sp + t) % cache_cap;
    k_cache[(size_t)slot * kv_dim + c] = k_in[idx];
    v_cache[(size_t)slot * kv_dim + c] = v_in[idx];
}

// DFlash2 8-token block attention: attends to past sliding-window context [kv_start..ctx_len) + all block KV tokens!
__global__ void dflash_block_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,       // [block_size, num_q_heads, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [cache_cap, num_kv_heads, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [cache_cap, num_kv_heads, 128]
    const __nv_bfloat16* __restrict__ block_k, // [block_size, num_kv_heads, 128]
    const __nv_bfloat16* __restrict__ block_v, // [block_size, num_kv_heads, 128]
    __nv_bfloat16* __restrict__ out,           // [block_size, num_q_heads, 128]
    int block_size, int num_q_heads, int num_kv_heads,
    int ctx_len, const int32_t* __restrict__ d_ctx_len, int cache_cap
) {
    int idx = blockIdx.x; // b * num_q_heads + qh
    int qh = idx % num_q_heads;
    int gqa_ratio = num_q_heads / num_kv_heads;
    int kvh = qh / gqa_ratio;
    int lane = threadIdx.x; // 0..31 -> 4 elements
    int cl = d_ctx_len ? d_ctx_len[0] : ctx_len;

    const float scale = rsqrtf(128.0f);
    const uint2* qp = reinterpret_cast<const uint2*>(q + (size_t)idx * 128);
    float qf[4];
    unpack_bf16_u2(qp[lane], qf[0], qf[1], qf[2], qf[3]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) qf[i] *= scale;

    float m = -FLT_MAX, l = 0.0f;
    float o[4] = {0, 0, 0, 0};

    int kv_start = cl - cache_cap;
    if (kv_start < 0) kv_start = 0;

    // 1. Past context KV cache
    for (int kp = kv_start; kp < cl; ++kp) {
        int slot = kp % cache_cap;
        size_t off = ((size_t)slot * num_kv_heads + kvh) * 128;
        float kf[4], vf[4];
        unpack_bf16_u2(reinterpret_cast<const uint2*>(k_cache + off)[lane], kf[0], kf[1], kf[2], kf[3]);
        float dot = fmaf(qf[0], kf[0], fmaf(qf[1], kf[1], fmaf(qf[2], kf[2], qf[3] * kf[3])));
        dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0);
        unpack_bf16_u2(reinterpret_cast<const uint2*>(v_cache + off)[lane], vf[0], vf[1], vf[2], vf[3]);
        float mn = fmaxf(m, dot);
        float al = (m == -FLT_MAX) ? 0.0f : expf(m - mn);
        float p = expf(dot - mn);
        l = fmaf(l, al, p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = fmaf(o[i], al, p * vf[i]);
        m = mn;
    }

    // 2. Bidirectional within the draft block
    for (int j = 0; j < block_size; ++j) {
        size_t off = ((size_t)j * num_kv_heads + kvh) * 128;
        float kf[4], vf[4];
        unpack_bf16_u2(reinterpret_cast<const uint2*>(block_k + off)[lane], kf[0], kf[1], kf[2], kf[3]);
        float dot = fmaf(qf[0], kf[0], fmaf(qf[1], kf[1], fmaf(qf[2], kf[2], qf[3] * kf[3])));
        dot = __shfl_sync(0xffffffff, warp_reduce_sum(dot), 0);
        unpack_bf16_u2(reinterpret_cast<const uint2*>(block_v + off)[lane], vf[0], vf[1], vf[2], vf[3]);
        float mn = fmaxf(m, dot);
        float al = (m == -FLT_MAX) ? 0.0f : expf(m - mn);
        float p = expf(dot - mn);
        l = fmaf(l, al, p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = fmaf(o[i], al, p * vf[i]);
        m = mn;
    }

    float inv_l = 1.0f / l;
    reinterpret_cast<uint2*>(out + (size_t)idx * 128)[lane] =
        pack_bf16_u2(o[0]*inv_l, o[1]*inv_l, o[2]*inv_l, o[3]*inv_l);
}

// Fast Top-16 per row of [B, vocab_size] FP32 logits (for DFlash2 CandidateSelector)
__global__ void topk16_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int vocab_size
) {
    __shared__ float s_vals[256];
    __shared__ int32_t s_ids[256];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)b * vocab_size;

    // Maintain top-16 iteratively (16 passes over thread-local top-16 is ultra fast in registers!)
    // Actually: each thread finds its own top-16 in 1 pass, or simpler: 16 block-max passes with exclusion?
    // Wait: 1 pass per thread collecting top-2? No: 16 passes over 256 threads in SMEM takes 100 us if each thread tracks its top-4!
    // Even cleaner: 1 pass over vocab_size -> each thread keeps top-2 (256 * 2 = 512 candidates -> guaranteed top-16 if spread, or top-16 per thread in 1 pass? 16 regs is tiny!).
    float tv[16];
    int32_t ti[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { tv[k] = -FLT_MAX; ti[k] = 0; }

    for (int i = tid; i < vocab_size; i += 256) {
        float v = row[i];
        if (v > tv[15]) {
            int pos = 15;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                pos--;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    // Now extract global top-16 across the 256 threads (16 rounds of block-max over each thread's current head!)
    int head = 0;
    for (int k = 0; k < 16; ++k) {
        s_vals[tid] = tv[head];
        s_ids[tid] = (tid << 20) | 0; // store winning tid
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_vals[tid + s] > s_vals[tid]) {
                s_vals[tid] = s_vals[tid + s];
                s_ids[tid] = s_ids[tid + s];
            }
            __syncthreads();
        }
        int winner_tid = s_ids[0] >> 20;
        if (tid == winner_tid) {
            out_ids[b * 16 + k] = ti[head];
            out_vals[b * 16 + k] = tv[head];
            if (head < 15) head++; else tv[15] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// Extract mean of 4 hyper-connection streams [T, 4, H] -> dst_taps[T, num_taps, H] at tap_idx
__global__ void copy_tap_bf16_kernel(
    const __nv_bfloat16* __restrict__ hyper,
    __nv_bfloat16* __restrict__ dst_taps,
    int T, int H, int tap_idx, int num_taps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H;
    if (idx >= total) return;
    int t = idx / H;
    int h = idx % H;
    size_t base = (size_t)t * (4 * H) + h;
    float s = __bfloat162float(hyper[base])
            + __bfloat162float(hyper[base + H])
            + __bfloat162float(hyper[base + 2 * H])
            + __bfloat162float(hyper[base + 3 * H]);
    dst_taps[((size_t)t * num_taps + tap_idx) * H + h] = __float2bfloat16(s * 0.25f);
}

// Copy next-layer attn_hc pre-mixed readout block_in [T, H] -> dst_taps[T, num_taps, H] at tap_idx
__global__ void copy_block_in_tap_bf16_kernel(
    const __nv_bfloat16* __restrict__ block_in,
    __nv_bfloat16* __restrict__ dst_taps,
    int T, int H, int tap_idx, int num_taps
) {
    int t = blockIdx.x;
    int h8 = threadIdx.x; // H = 2048 -> 256 uint4s (8 bf16 each)
    if (t >= T || h8 * 8 >= H) return;
    const uint4* src = reinterpret_cast<const uint4*>(block_in + (size_t)t * H);
    uint4* dst = reinterpret_cast<uint4*>(dst_taps + ((size_t)t * num_taps + tap_idx) * H);
    dst[h8] = src[h8];
}

// GPU-side DFlash2 CandidateSelector greedy walk (rank=256, topk=16, CUDA-Graph safe, zero CPU sync!)
__global__ void dflash_candidate_selector_bf16_kernel(
    int32_t* __restrict__ blk_ids,             // [n_slots + 2]: in blk_ids[0]=anchor, out blk_ids[1..=n_slots], optional blk_ids[n_slots+1]=keep_len
    const int32_t* __restrict__ topk_ids,      // [n_slots, k_cand]
    const float* __restrict__ topk_vals,       // [n_slots, k_cand]
    const __nv_bfloat16* __restrict__ sel_h,   // [n_slots, 256]
    const __nv_bfloat16* __restrict__ pred_cb, // [vocab_size, 256]
    const __nv_bfloat16* __restrict__ succ_cb, // [hot_vocab, 256]
    int n_slots, int k_cand, float trim_thresh = 0.0f
) {
    __shared__ float s_warp[8];
    __shared__ int32_t s_pred_tok;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7
    int lane = tid & 31;   // 0..31

    if (tid == 0) s_pred_tok = blk_ids[0];
    __syncthreads();

    for (int s = 0; s < n_slots; ++s) {
        int ptok = s_pred_tok;
        float ph = __bfloat162float(pred_cb[(size_t)ptok * 256 + tid])
                 * __bfloat162float(sel_h[(size_t)s * 256 + tid]);
        float best_score = -FLT_MAX;
        int32_t best_tok = topk_ids[s * k_cand];

        for (int c = 0; c < k_cand; ++c) {
            int32_t cid = topk_ids[s * k_cand + c];
            float prod = ph * __bfloat162float(succ_cb[(size_t)cid * 256 + tid]);
            float wsum = warp_reduce_sum(prod);
            if (lane == 0) s_warp[wid] = wsum;
            __syncthreads();
            if (tid == 0) {
                float dot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                          + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
                float score = topk_vals[s * k_cand + c] + dot;
                if (score > best_score) {
                    best_score = score;
                    best_tok = cid;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            blk_ids[s + 1] = best_tok;
            s_pred_tok = best_tok;
        }
        __syncthreads();
    }
    if (tid == 0 && trim_thresh > 0.0f) {
        float cum_p = 1.0f;
        int keep_slots = 1;
        for (int s = 0; s < n_slots; ++s) {
            const float* row = topk_vals + s * k_cand;
            float vmax = -FLT_MAX;
            for (int c = 0; c < k_cand; ++c) vmax = fmaxf(vmax, row[c]);
            float sum_exp = 0.0f;
            for (int c = 0; c < k_cand; ++c) sum_exp += __expf(row[c] - vmax);
            float p_top1 = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            cum_p *= p_top1;
            if (s >= 1) {
                if (cum_p >= trim_thresh) {
                    keep_slots = s + 1;
                } else {
                    break;
                }
            }
        }
        blk_ids[n_slots + 1] = 1 + keep_slots;
    }
}

extern "C" {

void launch_argmax_batched_f32(const float* logits, int32_t* out_idx, int B, int n) {
    argmax_batched_f32_kernel<<<B, 256, 0, g_stream>>>(logits, out_idx, n);
}

void launch_embed_lookup_bf16(const int32_t* token_ids, const void* embed_weight, void* out, int T, int H) {
    embed_lookup_bf16_kernel<<<T, 256, 0, g_stream>>>(token_ids, (const __nv_bfloat16*)embed_weight, (__nv_bfloat16*)out, H);
}

void launch_rmsnorm_plain_bf16(const void* x, const void* weight, void* out, int T, int H, float eps) {
    rmsnorm_plain_bf16_kernel<<<T, 256, 0, g_stream>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, (__nv_bfloat16*)out, H, eps);
}

void launch_dflash_grouped_conv_k_bf16(const void* x, const void* proj_coeffs, const void* base_kernel, void* out, int block_size, int H, int side, int k_size) {
    int total = block_size * H;
    dflash_grouped_conv_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)proj_coeffs, (const __nv_bfloat16*)base_kernel, (__nv_bfloat16*)out, block_size, H, side, k_size
    );
}

void launch_dflash_grouped_conv_bf16(const void* x, const void* proj_coeffs, const void* base_kernel, void* out, int block_size, int H, int side) {
    launch_dflash_grouped_conv_k_bf16(x, proj_coeffs, base_kernel, out, block_size, H, side, 2);
}

void launch_dflash_qk_norm_rope_bf16(void* q, void* k, const void* q_norm_w, const void* k_norm_w, int T, int num_q_heads, int num_kv_heads, int start_pos, const int32_t* d_pos, float eps, float rope_theta) {
    if (q) dflash_qk_norm_rope_kernel<<<T * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)q, (const __nv_bfloat16*)q_norm_w, num_q_heads, start_pos, d_pos, eps, rope_theta);
    if (k) dflash_qk_norm_rope_kernel<<<T * num_kv_heads, 32, 0, g_stream>>>((__nv_bfloat16*)k, (const __nv_bfloat16*)k_norm_w, num_kv_heads, start_pos, d_pos, eps, rope_theta);
}

void launch_dflash_kv_write_bf16(const void* k_in, const void* v_in, void* k_cache, void* v_cache, int T, int kv_dim, int start_pos, int cache_cap) {
    int total = T * kv_dim;
    dflash_kv_write_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, T, kv_dim, start_pos, nullptr, cache_cap
    );
}

void launch_dflash_kv_write_bf16_dpos(const void* k_in, const void* v_in, void* k_cache, void* v_cache, int T, int kv_dim, const int32_t* d_pos, int cache_cap) {
    int total = T * kv_dim;
    dflash_kv_write_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, T, kv_dim, 0, d_pos, cache_cap
    );
}

void launch_dflash_block_attn_bf16(const void* q, const void* k_cache, const void* v_cache, const void* block_k, const void* block_v, void* out, int block_size, int num_q_heads, int num_kv_heads, int ctx_len, const int32_t* d_ctx_len, int cache_cap) {
    dflash_block_attn_bf16_kernel<<<block_size * num_q_heads, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
        (const __nv_bfloat16*)block_k, (const __nv_bfloat16*)block_v, (__nv_bfloat16*)out,
        block_size, num_q_heads, num_kv_heads, ctx_len, d_ctx_len, cache_cap
    );
}

void launch_topk16_f32(const float* logits, int32_t* out_ids, float* out_vals, int B, int vocab_size) {
    topk16_f32_kernel<<<B, 256, 0, g_stream>>>(logits, out_ids, out_vals, vocab_size);
}

void launch_copy_tap_bf16(const void* hyper, void* dst_taps, int T, int H, int tap_idx, int num_taps) {
    int total = T * H;
    copy_tap_bf16_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)hyper, (__nv_bfloat16*)dst_taps, T, H, tap_idx, num_taps
    );
}

void launch_copy_block_in_tap_bf16(const void* block_in, void* dst_taps, int T, int H, int tap_idx, int num_taps) {
    copy_block_in_tap_bf16_kernel<<<T, H / 8, 0, g_stream>>>(
        (const __nv_bfloat16*)block_in, (__nv_bfloat16*)dst_taps, T, H, tap_idx, num_taps
    );
}

void launch_dflash_candidate_selector_k_bf16(
    int32_t* blk_ids, const int32_t* topk_ids, const float* topk_vals,
    const void* sel_h, const void* pred_cb, const void* succ_cb, int n_slots, int k_cand
) {
    dflash_candidate_selector_bf16_kernel<<<1, 256, 0, g_stream>>>(
        blk_ids, topk_ids, topk_vals,
        (const __nv_bfloat16*)sel_h, (const __nv_bfloat16*)pred_cb, (const __nv_bfloat16*)succ_cb,
        n_slots, k_cand, 0.0f
    );
}

void launch_dflash_candidate_selector_k_trim_bf16(
    int32_t* blk_ids, const int32_t* topk_ids, const float* topk_vals,
    const void* sel_h, const void* pred_cb, const void* succ_cb, int n_slots, int k_cand, float trim_thresh
) {
    dflash_candidate_selector_bf16_kernel<<<1, 256, 0, g_stream>>>(
        blk_ids, topk_ids, topk_vals,
        (const __nv_bfloat16*)sel_h, (const __nv_bfloat16*)pred_cb, (const __nv_bfloat16*)succ_cb,
        n_slots, k_cand, trim_thresh
    );
}

void launch_dflash_candidate_selector_bf16(
    int32_t* blk_ids, const int32_t* topk_ids, const float* topk_vals,
    const void* sel_h, const void* pred_cb, const void* succ_cb, int n_slots
) {
    launch_dflash_candidate_selector_k_bf16(blk_ids, topk_ids, topk_vals, sel_h, pred_cb, succ_cb, n_slots, 16);
}


} // extern "C"

// ============================================================================
// 10. Continuous Batching Kernels (B <= 8 Parallel Coding Agents!)
// ============================================================================

constexpr int QSA_MAX_B = 8;
__device__ float g_qsa_b_m[QSA_MAX_B * QSA_MAX_Q_HEADS * QSA_SPLITS];
__device__ float g_qsa_b_l[QSA_MAX_B * QSA_MAX_Q_HEADS * QSA_SPLITS];
__device__ float g_qsa_b_o[QSA_MAX_B * QSA_MAX_Q_HEADS * QSA_SPLITS * 256];

__global__ void dilated_conv1d_silu_batched_slots_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    void* const* __restrict__ states,
    __nv_bfloat16* __restrict__ out,
    int B, int C, int kernel_size, int dilation
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    int state_len = (kernel_size - 1) * dilation; // 9
    float w0 = __bfloat162float(weight[(size_t)c * kernel_size + 0]);
    float w1 = __bfloat162float(weight[(size_t)c * kernel_size + 1]);
    float w2 = __bfloat162float(weight[(size_t)c * kernel_size + 2]);
    float w3 = __bfloat162float(weight[(size_t)c * kernel_size + 3]);

    __nv_bfloat16* st = ((__nv_bfloat16*)states[b]) + (size_t)c * state_len;
    float buf[9];
    for (int i = 0; i < state_len; ++i) buf[i] = __bfloat162float(st[i]);
    float xt = __bfloat162float(x[(size_t)b * C + c]);
    float acc = w0 * buf[0] + w1 * buf[dilation] + w2 * buf[2 * dilation] + w3 * xt;
    out[(size_t)b * C + c] = __float2bfloat16(acc / (1.0f + expf(-acc)));
    for (int i = 0; i < state_len - 1; ++i) st[i] = __float2bfloat16(buf[i + 1]);
    st[state_len - 1] = __float2bfloat16(xt);
}

__global__ void causal_conv1d_silu_batched_slots_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    void* const* __restrict__ states,
    __nv_bfloat16* __restrict__ out,
    int B, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    float w0 = __bfloat162float(weight[(size_t)c * 4 + 0]);
    float w1 = __bfloat162float(weight[(size_t)c * 4 + 1]);
    float w2 = __bfloat162float(weight[(size_t)c * 4 + 2]);
    float w3 = __bfloat162float(weight[(size_t)c * 4 + 3]);

    __nv_bfloat16* st = ((__nv_bfloat16*)states[b]) + (size_t)c * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);
    float xt = __bfloat162float(x[(size_t)b * C + c]);
    float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
    out[(size_t)b * C + c] = __float2bfloat16(acc / (1.0f + expf(-acc)));
    st[0] = __float2bfloat16(s1);
    st[1] = __float2bfloat16(s2);
    st[2] = __float2bfloat16(xt);
}

__global__ void gdn_recurrent_batched_slots_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    void* const* __restrict__ ssm_states_fp16,
    __nv_bfloat16* __restrict__ out,
    int k_heads, int v_heads
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem_red[4];
    __shared__ float smem_v[4][32];

    int v_tile = blockIdx.x; // 0..3
    int hv = blockIdx.y;     // 0..v_heads-1
    int b = blockIdx.z;      // 0..B-1
    int v_per_k = v_heads / k_heads;
    int hk = hv / v_per_k;
    int k_off = k_heads * 128;
    int v_off = 2 * k_heads * 128;
    size_t qkv_dim = (size_t)(2 * k_heads + v_heads) * 128;
    size_t v_dim = (size_t)v_heads * 128;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v_col = v_tile * 32 + lane;
    int k_base = wid * 32;

    const __nv_bfloat16* qkv_b = qkv + (size_t)b * qkv_dim;
    float qv = __bfloat162float(qkv_b[hk * 128 + threadIdx.x]);
    float kv = __bfloat162float(qkv_b[k_off + hk * 128 + threadIdx.x]);

    float q_sq = warp_reduce_sum(qv * qv);
    if (lane == 0) smem_red[wid] = q_sq;
    __syncthreads();
    s_q[threadIdx.x] = qv * rsqrtf(smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3] + 1e-6f) * rsqrtf(128.0f);

    float k_sq = warp_reduce_sum(kv * kv);
    if (lane == 0) smem_red[wid] = k_sq;
    __syncthreads();
    s_k[threadIdx.x] = kv * rsqrtf(smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3] + 1e-6f);
    __syncthreads();

    float a_exp = expf(__bfloat162float(a_log[hv]));
    float a_val = __bfloat162float(a_in[(size_t)b * v_heads + hv]) + __bfloat162float(dt_bias[hv]);
    float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
    float decay = expf(-a_exp * sp);
    float b_val = __bfloat162float(b_in[(size_t)b * v_heads + hv]);
    float beta = 1.0f / (1.0f + expf(-b_val));
    float v_val = __bfloat162float(qkv_b[v_off + hv * 128 + v_col]);

    __half* s_head = ((__half*)ssm_states_fp16[b]) + (size_t)hv * 128 * 128;
    float s_reg[32];
    float p_kv = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = __half2float(s_head[(k_base + r) * 128 + v_col]) * decay;
        p_kv = fmaf(s_reg[r], s_k[k_base + r], p_kv);
    }
    smem_v[wid][lane] = p_kv;
    __syncthreads();

    float kv_mem = smem_v[0][lane] + smem_v[1][lane] + smem_v[2][lane] + smem_v[3][lane];
    float delta = (v_val - kv_mem) * beta;

    float p_out = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = fmaf(s_k[k_base + r], delta, s_reg[r]);
        s_head[(k_base + r) * 128 + v_col] = __float2half(s_reg[r]);
        p_out = fmaf(s_reg[r], s_q[k_base + r], p_out);
    }
    smem_v[wid][lane] = p_out;
    __syncthreads();

    if (wid == 0) {
        out[(size_t)b * v_dim + hv * 128 + v_col] = __float2bfloat16(
            smem_v[0][lane] + smem_v[1][lane] + smem_v[2][lane] + smem_v[3][lane]
        );
    }
}

template<bool Q4 = false>
__global__ void qsa_q_norm_rope_batched_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_norm_w,
    int num_q_heads,
    const int32_t* __restrict__ d_positions,
    float eps, float rope_theta
) {
    int idx = blockIdx.x; // b * num_q_heads + h
    int b = idx / num_q_heads;
    int pos = d_positions[b];
    int lane = threadIdx.x;

    __nv_bfloat16* row = q + (size_t)idx * 256;
    float v[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = __bfloat162float(row[lane + k * 32]);
        sum_sq = fmaf(v[k], v[k], sum_sq);
    }
    sum_sq = __shfl_sync(0xffffffff, warp_reduce_sum(sum_sq), 0);
    float inv_rms = rsqrtf(sum_sq / 256.0f + eps);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = lane + k * 32;
        v[k] = __bfloat162float(__float2bfloat16(v[k] * inv_rms * (1.0f + __bfloat162float(q_norm_w[d]))));
    }
    float inv_freq = powf(rope_theta, -(float)(lane * 2) / 64.0f);
    float c, s;
    sincosf((float)pos * inv_freq, &s, &c);
    float r0 = v[0] * c - v[1] * s;
    float r1 = v[1] * c + v[0] * s;
    v[0] = r0; v[1] = r1;
    if constexpr (Q4) {
        __shared__ float s_q[256];
        #pragma unroll
        for (int k = 0; k < 8; ++k) s_q[lane + k * 32] = v[k];
        __syncwarp();
        float u[8];
        int base = lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = s_q[base + k];
        fwht256_forward_warp(u, lane);
        uint2 p0 = pack_bf16_u2(u[0], u[1], u[2], u[3]);
        uint2 p1 = pack_bf16_u2(u[4], u[5], u[6], u[7]);
        uint4 out_u;
        out_u.x = p0.x; out_u.y = p0.y; out_u.z = p1.x; out_u.w = p1.y;
        reinterpret_cast<uint4*>(row)[lane] = out_u;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) row[lane + k * 32] = __float2bfloat16(v[k]);
    }
}

template<bool Q4 = false>
__global__ void qsa_kv_norm_rope_cache_batched_slots_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    void* const* __restrict__ k_caches_fp8,
    void* const* __restrict__ v_caches_fp8,
    float* const* __restrict__ k_scales,
    float* const* __restrict__ v_scales,
    const int32_t* __restrict__ d_positions,
    float eps, float rope_theta
) {
    __shared__ float s_k[256];
    __shared__ float s_v[256];
    int idx = blockIdx.x; // b * 2 + h
    int b = idx >> 1;
    int h = idx & 1;
    int pos = d_positions[b];
    int lane = threadIdx.x;

    const __nv_bfloat16* k_src = k_in + (size_t)idx * 256;
    const __nv_bfloat16* v_src = v_in + (size_t)idx * 256;

    float kv[8], vv[8];
    float k_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = lane + k * 32;
        kv[k] = __bfloat162float(k_src[d]);
        vv[k] = __bfloat162float(v_src[d]);
        k_sq = fmaf(kv[k], kv[k], k_sq);
    }
    k_sq = __shfl_sync(0xffffffff, warp_reduce_sum(k_sq), 0);
    float inv_rms = rsqrtf(k_sq / 256.0f + eps);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = lane + k * 32;
        kv[k] = __bfloat162float(__float2bfloat16(kv[k] * inv_rms * (1.0f + __bfloat162float(k_norm_w[d]))));
    }
    float inv_freq = powf(rope_theta, -(float)(lane * 2) / 64.0f);
    float c, s;
    sincosf((float)pos * inv_freq, &s, &c);
    float r0 = kv[0] * c - kv[1] * s;
    float r1 = kv[1] * c + kv[0] * s;
    kv[0] = r0; kv[1] = r1;

    size_t s_idx = (size_t)pos * 2 + h;
    if constexpr (Q4) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = lane + k * 32;
            s_k[d] = kv[k]; s_v[d] = vv[k];
        }
        __syncwarp();
        float uk[8], uv[8];
        int off = lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { uk[k] = s_k[off + k]; uv[k] = s_v[off + k]; }
        fwht256_forward_warp(uk, lane);
        fwht256_forward_warp(uv, lane);
        float k_ss = 0.0f, v_ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            k_ss = fmaf(uk[k], uk[k], k_ss);
            v_ss = fmaf(uv[k], uv[k], v_ss);
        }
        k_ss = __shfl_sync(0xffffffff, warp_reduce_sum(k_ss), 0);
        v_ss = __shfl_sync(0xffffffff, warp_reduce_sum(v_ss), 0);
        float ks = fmaxf(sqrtf(k_ss / 256.0f), 1e-12f);
        float vs = fmaxf(sqrtf(v_ss / 256.0f), 1e-12f);
        if (lane == 0) {
            k_scales[b][s_idx] = ks;
            v_scales[b][s_idx] = vs;
        }
        uint32_t* k_dst = reinterpret_cast<uint32_t*>(((uint8_t*)k_caches_fp8[b]) + s_idx * 128);
        uint32_t* v_dst = reinterpret_cast<uint32_t*>(((uint8_t*)v_caches_fp8[b]) + s_idx * 128);
        k_dst[lane] = pack_lm4_u32(uk, 1.0f / ks);
        v_dst[lane] = pack_lm4_u32(uv, 1.0f / vs);
    } else {
        float k_max = 0.0f, v_max = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = lane + k * 32;
            s_k[d] = kv[k]; s_v[d] = vv[k];
            k_max = fmaxf(k_max, fabsf(kv[k]));
            v_max = fmaxf(v_max, fabsf(vv[k]));
        }
        k_max = warp_reduce_max(k_max);
        v_max = warp_reduce_max(v_max);
        float ks = fmaxf(k_max / 448.0f, 1e-12f);
        float vs = fmaxf(v_max / 448.0f, 1e-12f);
        float k_inv = 1.0f / ks;
        float v_inv = 1.0f / vs;

        if (lane == 0) {
            k_scales[b][s_idx] = ks;
            v_scales[b][s_idx] = vs;
        }
        __syncwarp();

        uint2* k_dst = reinterpret_cast<uint2*>(((uint8_t*)k_caches_fp8[b]) + s_idx * 256);
        uint2* v_dst = reinterpret_cast<uint2*>(((uint8_t*)v_caches_fp8[b]) + s_idx * 256);
        int off = lane * 8;
        uint2 kp, vp;
        kp.x = pack_fp8_u32(s_k[off+0]*k_inv, s_k[off+1]*k_inv, s_k[off+2]*k_inv, s_k[off+3]*k_inv);
        kp.y = pack_fp8_u32(s_k[off+4]*k_inv, s_k[off+5]*k_inv, s_k[off+6]*k_inv, s_k[off+7]*k_inv);
        vp.x = pack_fp8_u32(s_v[off+0]*v_inv, s_v[off+1]*v_inv, s_v[off+2]*v_inv, s_v[off+3]*v_inv);
        vp.y = pack_fp8_u32(s_v[off+4]*v_inv, s_v[off+5]*v_inv, s_v[off+6]*v_inv, s_v[off+7]*v_inv);
        k_dst[lane] = kp;
        v_dst[lane] = vp;
    }
}

template<bool Q4 = false>
__global__ void qsa_flash_decode_batched_fp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    void* const* __restrict__ k_caches_fp8,
    void* const* __restrict__ v_caches_fp8,
    float* const* __restrict__ k_scales_ptrs,
    float* const* __restrict__ v_scales_ptrs,
    int num_q_heads,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ top_blocks_batched // [B, 512] or nullptr (dense)
) {
    constexpr int NUM_WARPS = 4;
    __shared__ float smem_m[4][NUM_WARPS];
    __shared__ float smem_l[4][NUM_WARPS];
    __shared__ float smem_o[4][NUM_WARPS][256];

    int q_grps = num_q_heads >> 2;
    int q_grps_per_kv = q_grps >> 1;
    int bgrp = blockIdx.x;     // 0 .. B*q_grps - 1
    int b = bgrp / q_grps;
    int q_grp = bgrp % q_grps;
    int kvh = q_grp / q_grps_per_kv;
    int qh0 = q_grp * 4;
    int split_id = blockIdx.y; // 0..15
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int q_pos = d_positions[b];
    int num_blocks = (q_pos + 1) >> 2;
    const int32_t* tb = top_blocks_batched ? (top_blocks_batched + (size_t)b * 512) : nullptr;
    bool use_sparse = (tb != nullptr && num_blocks > 512);
    int kv_end = use_sparse ? (2048 + ((q_pos + 1) & 3)) : (q_pos + 1);
    int chunk = (kv_end + QSA_SPLITS - 1) / QSA_SPLITS;
    int s_start = split_id * chunk;
    int s_end = s_start + chunk;
    if (s_end > kv_end) s_end = kv_end;

    if (s_start >= s_end) {
        if (threadIdx.x < 4) {
            int q_global = b * num_q_heads + qh0 + threadIdx.x;
            g_qsa_b_m[q_global * QSA_SPLITS + split_id] = -FLT_MAX;
            g_qsa_b_l[q_global * QSA_SPLITS + split_id] = 0.0f;
        }
        return;
    }

    const uint8_t* k_cache_fp8 = (const uint8_t*)k_caches_fp8[b];
    const uint8_t* v_cache_fp8 = (const uint8_t*)v_caches_fp8[b];
    const float* k_scales = k_scales_ptrs[b];
    const float* v_scales = v_scales_ptrs[b];

    const float scale = rsqrtf(256.0f);
    float qv[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4* qp = reinterpret_cast<const uint4*>(q + ((size_t)b * num_q_heads + qh0 + g) * 256);
        uint4 u = qp[lane];
        const uint2* u2 = reinterpret_cast<const uint2*>(&u);
        unpack_bf16_u2(u2[0], qv[g][0], qv[g][1], qv[g][2], qv[g][3]);
        unpack_bf16_u2(u2[1], qv[g][4], qv[g][5], qv[g][6], qv[g][7]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) qv[g][k] *= scale;
    }

    float m[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l[4] = {0, 0, 0, 0};
    float o[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[g][k] = 0.0f;
    }

    for (int idx = s_start + wid; idx < s_end; idx += NUM_WARPS) {
        int kp = use_sparse
            ? ((idx < 2048) ? (tb[idx >> 2] * 4 + (idx & 3)) : (num_blocks * 4 + (idx - 2048)))
            : idx;
        size_t s_idx = (size_t)kp * 2 + kvh;
        float ks = k_scales[s_idx];
        float vs = v_scales[s_idx];

        float kf[8], vf[8];
        if constexpr (Q4) {
            size_t kv_off = s_idx * 128;
            uint32_t ku = reinterpret_cast<const uint32_t*>(k_cache_fp8 + kv_off)[lane];
            uint32_t vu = reinterpret_cast<const uint32_t*>(v_cache_fp8 + kv_off)[lane];
            unpack_lm4_u32(ku, kf);
            unpack_lm4_u32(vu, vf);
        } else {
            size_t kv_off = s_idx * 256;
            uint2 ku = reinterpret_cast<const uint2*>(k_cache_fp8 + kv_off)[lane];
            uint2 vu = reinterpret_cast<const uint2*>(v_cache_fp8 + kv_off)[lane];
            unpack_fp8_u32(ku.x, kf[0], kf[1], kf[2], kf[3]);
            unpack_fp8_u32(ku.y, kf[4], kf[5], kf[6], kf[7]);
            unpack_fp8_u32(vu.x, vf[0], vf[1], vf[2], vf[3]);
            unpack_fp8_u32(vu.y, vf[4], vf[5], vf[6], vf[7]);
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float d = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d = fmaf(qv[g][k], kf[k], d);
            d = __shfl_sync(0xffffffff, warp_reduce_sum(d), 0) * ks;
            float mn = fmaxf(m[g], d);
            float al = (m[g] == -FLT_MAX) ? 0.0f : expf(m[g] - mn);
            float p = expf(d - mn);
            l[g] = fmaf(l[g], al, p);
            float pv = p * vs;
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[g][k] = fmaf(o[g][k], al, pv * vf[k]);
            m[g] = mn;
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) { smem_m[g][wid] = m[g]; smem_l[g][wid] = l[g]; }
    }
    int d_base = lane * 8;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) smem_o[g][wid][d_base + k] = o[g][k];
    }
    __syncthreads();

    int g = wid;
    int q_global = b * num_q_heads + qh0 + g;
    float mg = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) mg = fmaxf(mg, smem_m[g][w]);
    float lg = 0.0f;
    float of[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        if (smem_l[g][w] > 0.0f) {
            float fac = expf(smem_m[g][w] - mg);
            lg = fmaf(smem_l[g][w], fac, lg);
            #pragma unroll
            for (int k = 0; k < 8; ++k) of[k] = fmaf(smem_o[g][w][d_base + k], fac, of[k]);
        }
    }
    int idx_out = q_global * QSA_SPLITS + split_id;
    if (lane == 0) {
        g_qsa_b_m[idx_out] = mg;
        g_qsa_b_l[idx_out] = lg;
    }
    float* dst_o = g_qsa_b_o + (size_t)idx_out * 256 + d_base;
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst_o[k] = of[k];
}

template<bool Q4 = false>
__global__ void qsa_flash_decode_batched_merge_kernel(__nv_bfloat16* __restrict__ out) {
    int idx = blockIdx.x; // 0 .. B*16 - 1
    int lane = threadIdx.x;
    int d_base = lane * 8;
    int base = idx * QSA_SPLITS;

    float mg = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) mg = fmaxf(mg, g_qsa_b_m[base + s]);
    float lg = 0.0f;
    float of[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) {
        float ls = g_qsa_b_l[base + s];
        if (ls > 0.0f) {
            float fac = expf(g_qsa_b_m[base + s] - mg);
            lg = fmaf(ls, fac, lg);
            const float* src = g_qsa_b_o + (size_t)(base + s) * 256 + d_base;
            #pragma unroll
            for (int k = 0; k < 8; ++k) of[k] = fmaf(src[k], fac, of[k]);
        }
    }
    float inv_l = 1.0f / lg;
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] *= inv_l;
    if constexpr (Q4) {
        fwht256_inverse_warp(of, lane);
    }
    uint2 p0 = pack_bf16_u2(of[0], of[1], of[2], of[3]);
    uint2 p1 = pack_bf16_u2(of[4], of[5], of[6], of[7]);
    uint4 u;
    u.x = p0.x; u.y = p0.y; u.z = p1.x; u.w = p1.y;
    reinterpret_cast<uint4*>(out + (size_t)idx * 256)[lane] = u;
}

extern "C" {

void launch_dilated_conv1d_silu_batched_slots_bf16(
    const void* x, const void* weight, void* const* states, void* out,
    int B, int C, int kernel_size, int dilation
) {
    dim3 grid((C + 255) / 256, B);
    dilated_conv1d_silu_batched_slots_bf16_kernel<<<grid, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, states, (__nv_bfloat16*)out, B, C, kernel_size, dilation
    );
}

void launch_causal_conv1d_silu_batched_slots_bf16(
    const void* x, const void* weight, void* const* states, void* out, int B, int C
) {
    dim3 grid((C + 255) / 256, B);
    causal_conv1d_silu_batched_slots_bf16_kernel<<<grid, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, states, (__nv_bfloat16*)out, B, C
    );
}

void launch_gdn_recurrent_batched_slots_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias, void* const* ssm_states_fp16, void* out,
    int B, int k_heads, int v_heads
) {
    dim3 grid(4, v_heads, B);
    gdn_recurrent_batched_slots_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
        (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias, ssm_states_fp16, (__nv_bfloat16*)out,
        k_heads, v_heads
    );
}

void launch_qsa_qk_norm_rope_cache_batched_slots_fp8(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    void* const* k_caches_fp8, void* const* v_caches_fp8,
    float* const* k_scales, float* const* v_scales,
    int B, int num_q_heads, const int32_t* d_positions, float eps, float rope_theta
) {
    qsa_q_norm_rope_batched_kernel<<<B * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_norm_w, num_q_heads, d_positions, eps, rope_theta
    );
    qsa_kv_norm_rope_cache_batched_slots_fp8_kernel<<<B * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (const __nv_bfloat16*)k_norm_w,
        k_caches_fp8, v_caches_fp8, k_scales, v_scales, d_positions, eps, rope_theta
    );
}

void launch_qsa_attention_batched_slots_fp8(
    const void* q, void* const* k_caches_fp8, void* const* v_caches_fp8,
    float* const* k_scales, float* const* v_scales, void* out, int B, int num_q_heads, const int32_t* d_positions
) {
    int q_grps = num_q_heads >> 2;
    dim3 grid(B * q_grps, QSA_SPLITS);
    qsa_flash_decode_batched_fp8_splitk_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)q, k_caches_fp8, v_caches_fp8, k_scales, v_scales, num_q_heads, d_positions, nullptr
    );
    qsa_flash_decode_batched_merge_kernel<<<B * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
}

// ============================================================================
// Native Qwen4 QSA Sparse Attention Indexer (budget=2048, compress_ratio=4)
// ============================================================================

__global__ void qsa_idx_q_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qk,       // [T, 640] (512 Q + 128 K)
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    __nv_bfloat16* __restrict__ out_q,          // [T, 4, 128]
    int start_pos_arg, const int32_t* __restrict__ d_pos,
    float eps, float rope_theta,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    int rope_delta = 0
) {
    int start_pos = d_pos ? *d_pos : start_pos_arg;
    int idx = blockIdx.x; // t * 4 + h
    int t = idx >> 2;
    if (d_len && t >= *d_len) return;
    int h = idx & 3;
    int pos = start_pos + t;
    int lane = threadIdx.x; // 0..31 -> 4 dims: lane, lane+32, lane+64, lane+96

    size_t row_off = d_row ? (size_t)(*d_row) : 0;
    const __nv_bfloat16* src = qk + (row_off + (size_t)t) * 640 + (size_t)h * 128;
    out_q += row_off * 512;
    float v[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x = __bfloat162float(src[lane + k * 32]);
        v[k] = x;
        sum_sq = fmaf(x, x, sum_sq);
    }
    sum_sq = __shfl_sync(0xffffffff, warp_reduce_sum(sum_sq), 0);
    float inv_rms = rsqrtf(sum_sq / 128.0f + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        v[k] = __bfloat162float(__float2bfloat16(v[k] * inv_rms * (1.0f + __bfloat162float(q_norm_w[d]))));
    }

    int rope_pos = d_mrope_pos ? d_mrope_pos[t * 3 + (lane % 3)] : (pos + rope_delta);
    float inv_freq = powf(rope_theta, -(float)(lane * 2) / 64.0f);
    float angle = (float)rope_pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);
    float r0 = v[0] * c - v[1] * s;
    float r1 = v[1] * c + v[0] * s;
    v[0] = r0;
    v[1] = r1;

    __nv_bfloat16* dst = out_q + (size_t)idx * 128;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[lane + k * 32] = __float2bfloat16(v[k]);
    }
}

__global__ void qsa_idx_q_norm_rope_batched_kernel(
    const __nv_bfloat16* __restrict__ qk,       // [B, 640]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    __nv_bfloat16* __restrict__ out_q,          // [B, 4, 128]
    const int32_t* __restrict__ d_positions,    // [B]
    float eps, float rope_theta
) {
    int idx = blockIdx.x; // b * 4 + h
    int b = idx >> 2;
    int h = idx & 3;
    int pos = d_positions[b];
    int lane = threadIdx.x;

    const __nv_bfloat16* src = qk + (size_t)b * 640 + (size_t)h * 128;
    float v[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x = __bfloat162float(src[lane + k * 32]);
        v[k] = x;
        sum_sq = fmaf(x, x, sum_sq);
    }
    sum_sq = __shfl_sync(0xffffffff, warp_reduce_sum(sum_sq), 0);
    float inv_rms = rsqrtf(sum_sq / 128.0f + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        v[k] = __bfloat162float(__float2bfloat16(v[k] * inv_rms * (1.0f + __bfloat162float(q_norm_w[d]))));
    }

    float inv_freq = powf(rope_theta, -(float)(lane * 2) / 64.0f);
    float angle = (float)pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);
    float r0 = v[0] * c - v[1] * s;
    float r1 = v[1] * c + v[0] * s;
    v[0] = r0;
    v[1] = r1;

    __nv_bfloat16* dst = out_q + (size_t)idx * 128;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[lane + k * 32] = __float2bfloat16(v[k]);
    }
}

__device__ __forceinline__ void qsa_idx_compress_block_warp(
    float v0, float v1, float v2, float v3,
    const __nv_bfloat16* __restrict__ k_norm_w,
    uint8_t* __restrict__ idx_k_cache,
    float* __restrict__ idx_k_scale,
    int blk_id, float eps, float rope_theta, int lane,
    int rope_pos_override = -1000000000
) {
    float v[4] = {v0, v1, v2, v3};
    float sum_sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    sum_sq = __shfl_sync(0xffffffff, warp_reduce_sum(sum_sq), 0);
    float inv_rms = rsqrtf(sum_sq / 128.0f + eps);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        v[k] = __bfloat162float(__float2bfloat16(v[k] * inv_rms * (1.0f + __bfloat162float(k_norm_w[d]))));
    }

    int blk_pos = (rope_pos_override != -1000000000) ? rope_pos_override : (blk_id * 4);
    float inv_freq = powf(rope_theta, -(float)(lane * 2) / 64.0f);
    float angle = (float)blk_pos * inv_freq;
    float c, s;
    sincosf(angle, &s, &c);
    float r0 = v[0] * c - v[1] * s;
    float r1 = v[1] * c + v[0] * s;
    v[0] = r0;
    v[1] = r1;

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    float sc = fmaxf(amax / 448.0f, 1e-12f);
    float inv_sc = 1.0f / sc;

    uint8_t* dst = idx_k_cache + (size_t)blk_id * 128;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x = v[k] * inv_sc;
        __nv_fp8_e4m3 q8(x);
        dst[lane + k * 32] = *reinterpret_cast<const uint8_t*>(&q8);
    }
    if (lane == 0) {
        idx_k_scale[blk_id] = sc;
    }
}

// Single-warp sequential compress for small T (1..8) or partial leading/trailing tokens
__global__ void qsa_idx_k_compress_small_kernel(
    const __nv_bfloat16* __restrict__ qk,       // [T, 640]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    __nv_bfloat16* __restrict__ pending_k,      // [4, 128]
    uint8_t* __restrict__ idx_k_cache,          // [max_blocks, 128]
    float* __restrict__ idx_k_scale,            // [max_blocks]
    int T, int start_pos_arg, const int32_t* __restrict__ d_pos,
    float eps, float rope_theta,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    int rope_delta = 0
) {
    if (d_len) T = *d_len;
    if (d_row) qk += (size_t)(*d_row) * 640;
    int base_pos = d_pos ? *d_pos : start_pos_arg;
    int lane = threadIdx.x; // 0..31
    for (int t = 0; t < T; ++t) {
        int pos = base_pos + t;
        int slot = pos & 3;
        const __nv_bfloat16* ksrc = qk + (size_t)t * 640 + 512;
        __nv_bfloat16* pdst = pending_k + (size_t)slot * 128;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            pdst[lane + k * 32] = ksrc[lane + k * 32];
        }
        if (slot == 3) {
            float m[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const __nv_bfloat16* ps = pending_k + (size_t)r * 128;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    m[k] += __bfloat162float(ps[lane + k * 32]);
                }
            }
            int blk_id = pos >> 2;
            int rope_pos = d_mrope_pos
                ? d_mrope_pos[(t >= 3 ? (t - 3) : 0) * 3 + (lane % 3)]
                : (blk_id * 4 + rope_delta);
            qsa_idx_compress_block_warp(
                m[0] * 0.25f, m[1] * 0.25f, m[2] * 0.25f, m[3] * 0.25f,
                k_norm_w, idx_k_cache, idx_k_scale, blk_id, eps, rope_theta, lane, rope_pos
            );
        }
    }
}

// Parallel compress for full 4-token blocks during prefill (T > 8)
__global__ void qsa_idx_k_compress_prefill_blocks_kernel(
    const __nv_bfloat16* __restrict__ qk,       // [T, 640]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    uint8_t* __restrict__ idx_k_cache,
    float* __restrict__ idx_k_scale,
    int first_t, int first_blk_id, int num_blks,
    float eps, float rope_theta,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    int rope_delta = 0
) {
    int bi = blockIdx.x;
    if (bi >= num_blks) return;
    int t0 = first_t + bi * 4;
    int lane = threadIdx.x;
    float m[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const __nv_bfloat16* ksrc = qk + (size_t)(t0 + r) * 640 + 512;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            m[k] += __bfloat162float(ksrc[lane + k * 32]);
        }
    }
    int blk_id = first_blk_id + bi;
    int rope_pos = d_mrope_pos ? d_mrope_pos[t0 * 3 + (lane % 3)] : (blk_id * 4 + rope_delta);
    qsa_idx_compress_block_warp(
        m[0] * 0.25f, m[1] * 0.25f, m[2] * 0.25f, m[3] * 0.25f,
        k_norm_w, idx_k_cache, idx_k_scale, blk_id, eps, rope_theta, lane, rope_pos
    );
}

// Batched-slots decode K compress (1 warp per slot b = 0..B-1)
__global__ void qsa_idx_k_compress_batched_slots_kernel(
    const __nv_bfloat16* __restrict__ qk,       // [B, 640]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    void* const* __restrict__ pending_k_ptrs,
    void* const* __restrict__ idx_kc_ptrs,
    float* const* __restrict__ idx_ks_ptrs,
    const int32_t* __restrict__ d_positions,
    float eps, float rope_theta
) {
    int b = blockIdx.x;
    int lane = threadIdx.x;
    int pos = d_positions[b];
    int slot = pos & 3;
    const __nv_bfloat16* ksrc = qk + (size_t)b * 640 + 512;
    __nv_bfloat16* pending_k = (__nv_bfloat16*)pending_k_ptrs[b];
    __nv_bfloat16* pdst = pending_k + (size_t)slot * 128;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        pdst[lane + k * 32] = ksrc[lane + k * 32];
    }
    if (slot == 3) {
        float m[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __nv_bfloat16* ps = pending_k + (size_t)r * 128;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                m[k] += __bfloat162float(ps[lane + k * 32]);
            }
        }
        qsa_idx_compress_block_warp(
            m[0] * 0.25f, m[1] * 0.25f, m[2] * 0.25f, m[3] * 0.25f,
            k_norm_w, (uint8_t*)idx_kc_ptrs[b], idx_ks_ptrs[b],
            pos >> 2, eps, rope_theta, lane
        );
    }
}

// Score all compressed blocks b in 0..num_blocks-1: sum_{h=0..3} relu(dot(q[h], k[b]))
__global__ void qsa_idx_score_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_idx,   // [4, 128]
    const uint8_t* __restrict__ idx_k_cache,   // [max_blocks, 128]
    const float* __restrict__ idx_k_scale,     // [max_blocks]
    float* __restrict__ scores,                // [max_blocks]
    int start_pos_arg, const int32_t* __restrict__ d_pos, int pos_offset,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr
) {
    if (d_len && pos_offset >= *d_len) return;
    if (d_row) q_idx += (size_t)(*d_row + pos_offset) * 512;
    int q_pos = (d_pos ? *d_pos : start_pos_arg) + pos_offset;
    int num_blocks = (q_pos + 1) >> 2;
    if (num_blocks <= 512) return;

    __shared__ float s_q[4][128];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_q[i >> 7][i & 127] = __bfloat162float(q_idx[i]);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * 8 + wid;
    int total_warps = gridDim.x * 8;

    for (int blk = global_warp; blk < num_blocks; blk += total_warps) {
        uint32_t ku = reinterpret_cast<const uint32_t*>(idx_k_cache + (size_t)blk * 128)[lane];
        float ks = idx_k_scale[blk];
        float k0, k1, k2, k3;
        unpack_fp8_u32(ku, k0, k1, k2, k3);
        int d0 = lane << 2;
        float sc_sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = fmaf(s_q[h][d0 + 0], k0,
                        fmaf(s_q[h][d0 + 1], k1,
                        fmaf(s_q[h][d0 + 2], k2, s_q[h][d0 + 3] * k3)));
            dot = warp_reduce_sum(dot) * ks;
            if (lane == 0) sc_sum += fmaxf(dot, 0.0f);
        }
        if (lane == 0) scores[blk] = sc_sum;
    }
}

__global__ void qsa_idx_score_fp8_verify_batch_kernel(
    const __nv_bfloat16* __restrict__ q_idx_base, // [T, 4, 128]
    const uint8_t* __restrict__ idx_k_cache,      // [max_blocks, 128]
    const float* __restrict__ idx_k_scale,        // [max_blocks]
    float* __restrict__ scores_base,              // [T, max_blocks]
    int max_blocks,
    int start_pos_arg, const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_row = nullptr,
    const int32_t* __restrict__ d_len = nullptr
) {
    int t_idx = blockIdx.y;
    if (d_len && t_idx >= *d_len) return;
    if (d_row) q_idx_base += (size_t)(*d_row) * 512;
    int q_pos = (d_pos ? *d_pos : start_pos_arg) + t_idx;
    int num_blocks = (q_pos + 1) >> 2;
    if (num_blocks <= 512) return;

    const __nv_bfloat16* q_idx = q_idx_base + (size_t)t_idx * 512;
    float* scores = scores_base + (size_t)t_idx * max_blocks;

    __shared__ float s_q[4][128];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_q[i >> 7][i & 127] = __bfloat162float(q_idx[i]);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * 8 + wid;
    int total_warps = gridDim.x * 8;

    for (int blk = global_warp; blk < num_blocks; blk += total_warps) {
        uint32_t ku = reinterpret_cast<const uint32_t*>(idx_k_cache + (size_t)blk * 128)[lane];
        float ks = idx_k_scale[blk];
        float k0, k1, k2, k3;
        unpack_fp8_u32(ku, k0, k1, k2, k3);
        int d0 = lane << 2;
        float sc_sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = fmaf(s_q[h][d0 + 0], k0,
                        fmaf(s_q[h][d0 + 1], k1,
                        fmaf(s_q[h][d0 + 2], k2, s_q[h][d0 + 3] * k3)));
            dot = warp_reduce_sum(dot) * ks;
            if (lane == 0) sc_sum += fmaxf(dot, 0.0f);
        }
        if (lane == 0) scores[blk] = sc_sum;
    }
}

__global__ void qsa_idx_score_batched_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_idx,   // [B, 4, 128]
    void* const* __restrict__ idx_kc_ptrs,
    float* const* __restrict__ idx_ks_ptrs,
    float* __restrict__ scores_batched,        // [B, max_blocks]
    int max_blocks,
    const int32_t* __restrict__ d_positions
) {
    int b = blockIdx.y;
    int q_pos = d_positions[b];
    int num_blocks = (q_pos + 1) >> 2;
    if (num_blocks <= 512) return;

    __shared__ float s_q[4][128];
    const __nv_bfloat16* qb = q_idx + (size_t)b * 512;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_q[i >> 7][i & 127] = __bfloat162float(qb[i]);
    }
    __syncthreads();

    const uint8_t* idx_k_cache = (const uint8_t*)idx_kc_ptrs[b];
    const float* idx_k_scale = idx_ks_ptrs[b];
    float* scores = scores_batched + (size_t)b * max_blocks;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * 8 + wid;
    int total_warps = gridDim.x * 8;

    for (int blk = global_warp; blk < num_blocks; blk += total_warps) {
        uint32_t ku = reinterpret_cast<const uint32_t*>(idx_k_cache + (size_t)blk * 128)[lane];
        float ks = idx_k_scale[blk];
        float k0, k1, k2, k3;
        unpack_fp8_u32(ku, k0, k1, k2, k3);
        int d0 = lane << 2;
        float sc_sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = fmaf(s_q[h][d0 + 0], k0,
                        fmaf(s_q[h][d0 + 1], k1,
                        fmaf(s_q[h][d0 + 2], k2, s_q[h][d0 + 3] * k3)));
            dot = warp_reduce_sum(dot) * ks;
            if (lane == 0) sc_sum += fmaxf(dot, 0.0f);
        }
        if (lane == 0) scores[blk] = sc_sum;
    }
}

// Score all strictly-past compressed blocks for a batch of 16-token prefill query tiles.
// Grid: (score_blocks, batch_tiles), Block: 256 (8 warps).
// Mean-pools each 4-token sub-group (matching compress_ratio=4) -> 4 groups per 16-token tile (4x faster!).
__global__ void qsa_idx_score_prefill_tiles_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_idx,   // [T, 4, 128]
    const uint8_t* __restrict__ idx_k_cache,   // [max_blocks, 128]
    const float* __restrict__ idx_k_scale,     // [max_blocks]
    float* __restrict__ scores_batched,        // [8, max_blocks]
    int max_blocks, int T, int start_pos, int tile_base
) {
    int local_tb = blockIdx.y;
    int tb = tile_base + local_tb;
    int t_first = tb * 16;
    if (t_first >= T) return;
    int num_blocks = (start_pos + t_first) >> 2;
    if (num_blocks <= 512) return;
    int t_cnt = min(16, T - t_first);
    int n_grp = (t_cnt + 3) >> 2; // 1..4 groups of 4 tokens

    __shared__ float s_q[4][4][128]; // 8 KB FP32 (4x fewer FMAs, zero bf16 unpack in inner loop!)
    const __nv_bfloat16* q_src = q_idx + (size_t)t_first * 512;
    for (int i = threadIdx.x; i < n_grp * 512; i += blockDim.x) {
        int g = i >> 9;
        int rem = i & 511;
        int h = rem >> 7;
        int d = rem & 127;
        int dt0 = g * 4;
        int dt1 = min(dt0 + 4, t_cnt);
        float acc = 0.0f;
        for (int dt = dt0; dt < dt1; ++dt) {
            acc += __bfloat162float(q_src[(size_t)dt * 512 + rem]);
        }
        s_q[g][h][d] = acc * (1.0f / (float)(dt1 - dt0));
    }
    __syncthreads();

    float* scores = scores_batched + (size_t)local_tb * max_blocks;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * 8 + wid;
    int total_warps = gridDim.x * 8;
    int d0 = lane << 2;

    for (int blk = global_warp; blk < num_blocks; blk += total_warps) {
        uint32_t ku = reinterpret_cast<const uint32_t*>(idx_k_cache + (size_t)blk * 128)[lane];
        float ks = idx_k_scale[blk];
        float k0, k1, k2, k3;
        unpack_fp8_u32(ku, k0, k1, k2, k3);
        float best_sc = 0.0f;
        for (int g = 0; g < n_grp; ++g) {
            float sc_sum = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = fmaf(s_q[g][h][d0 + 0], k0,
                            fmaf(s_q[g][h][d0 + 1], k1,
                            fmaf(s_q[g][h][d0 + 2], k2, s_q[g][h][d0 + 3] * k3)));
                dot = warp_reduce_sum(dot) * ks;
                if (lane == 0) sc_sum += fmaxf(dot, 0.0f);
            }
            if (lane == 0) best_sc = fmaxf(best_sc, sc_sum);
        }
        if (lane == 0) scores[blk] = best_sc;
    }
}

// Tensor-Core prefill indexer scoring (replaces the SIMT warp-shuffle kernel above).
// Same math as qsa_idx_score_prefill_tiles_fp8_kernel: for each 16-token tile, the 4-token-averaged index
// queries form a [16 = 4 groups x 4 heads, 128] matrix A; score[blk] = max_g sum_h relu(A[g,h] . K[blk] * ks[blk]).
//  - A is split into BF16 hi + lo parts (two MMAs into one FP32 accumulator, ~16-bit mantissa), K is FP8 E4M3
//    (exact in BF16), so results match the FP32 SIMT kernel to FP32 rounding.
//  - The K dimension is permuted so each lane loads 32 contiguous key bytes (2x uint4) and 8 contiguous
//    bytes of A per k-step (one conflict-free 64-bit LDS); a dot product does not depend on the order of k.
//  - Each CTA scores IDX_TC_TILES_PER_CTA tiles, so each key fragment is loaded/converted once per 4 tiles.
#define IDX_TC_TILES_PER_CTA 4
#define IDX_TC_FP8_ROW_BYTES 144  // 128 fp8 + 16 pad (conflict-free 64-bit loads across 8 rows)
#define IDX_PREFILL_TILE_BATCH 48  // tiles scored per launch; ws.idx_scores must hold this many rows

// Native Blackwell FP8 E4M3 m16n8k32 Tensor-Core QSA prefill indexer:
// 4x fewer MMA ops, 4x less SMEM, and zero FP8->BF16 key unpacking vs the legacy BF16 hi+lo kernel.
__global__ void __launch_bounds__(256) qsa_idx_score_prefill_tiles_tc_kernel(
    const __nv_bfloat16* __restrict__ q_idx,   // [T, 4, 128]
    const uint8_t* __restrict__ idx_k_cache,   // [max_blocks, 128] (FP8 E4M3)
    const float* __restrict__ idx_k_scale,     // [max_blocks]
    float* __restrict__ scores_batched,        // [batch_tiles, max_blocks]
    int max_blocks, int T, int start_pos, int tile_base, int batch_tiles
) {
    __shared__ __align__(16) uint8_t s_q[IDX_TC_TILES_PER_CTA][16 * IDX_TC_FP8_ROW_BYTES];
    __shared__ float s_qsc[IDX_TC_TILES_PER_CTA][16];

    const int lt0 = blockIdx.y * IDX_TC_TILES_PER_CTA;
    const int n_t = min(IDX_TC_TILES_PER_CTA, batch_tiles - lt0);
    if (n_t <= 0) return;

    int nb[IDX_TC_TILES_PER_CTA];
    int nb_max = 0;
    #pragma unroll
    for (int i = 0; i < IDX_TC_TILES_PER_CTA; ++i) {
        int t_first = (tile_base + lt0 + i) * 16;
        int n = (i < n_t && t_first < T) ? ((start_pos + t_first) >> 2) : 0;
        if (n <= 512) n = 0;           // the top-k kernel ignores such tiles (dense attention window)
        if (n > max_blocks) n = max_blocks;
        nb[i] = n;
        nb_max = max(nb_max, n);
    }
    if (nb_max == 0) return;

    // 256 threads = 64 rows (IDX_TC_TILES_PER_CTA * 16) x 4 threads/row, each thread handles 32 contiguous dims.
    {
        int row_id = threadIdx.x >> 2; // 0..63
        int sub = threadIdx.x & 3;     // 0..3 -> dims [sub*32 .. sub*32+31]
        int lt = row_id >> 4;          // 0..3
        int row = row_id & 15;         // 0..15 (g*4 + h)
        int grp = row >> 2, h = row & 3;
        float vals[32];
        float amax = 0.0f;
        int t_first = (tile_base + lt0 + lt) * 16;
        int d0 = sub * 32;
        if (nb[lt] > 0) {
            int t_cnt = min(16, T - t_first);
            int dt0 = grp * 4;
            int dt1 = min(dt0 + 4, t_cnt);
            if (dt0 < dt1) {
                float inv_cnt = 1.0f / (float)(dt1 - dt0);
                const __nv_bfloat16* q_src = q_idx + (size_t)t_first * 512 + h * 128 + d0;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float acc = 0.0f;
                    for (int dt = dt0; dt < dt1; ++dt) acc += __bfloat162float(q_src[(size_t)dt * 512 + j]);
                    float v = acc * inv_cnt;
                    vals[j] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) vals[j] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) vals[j] = 0.0f;
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float qsc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        float inv_qsc = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
        if (sub == 0) s_qsc[lt][row] = qsc;
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_q[lt] + row * IDX_TC_FP8_ROW_BYTES + d0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j] = pack_fp8_e4m3_4(
                vals[j * 4 + 0] * inv_qsc, vals[j * 4 + 1] * inv_qsc,
                vals[j * 4 + 2] * inv_qsc, vals[j * 4 + 3] * inv_qsc
            );
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;   // MMA groupID: key column n for B, row for A/C
    const int c = lane & 3;    // thread-in-group
    const int warps_total = gridDim.x * (blockDim.x >> 5);

    for (int kb = (blockIdx.x * (blockDim.x >> 5) + warp) * 8; kb < nb_max; kb += warps_total * 8) {
        // Load 32 contiguous FP8 key bytes directly (zero unpack!) -> 4 k-steps x 2 regs
        uint32_t kw[8];
        int key = kb + g;
        if (key < nb_max) {
            const uint4* p = reinterpret_cast<const uint4*>(idx_k_cache + (size_t)key * 128 + c * 32);
            uint4 u0 = __ldg(p), u1 = __ldg(p + 1);
            kw[0] = u0.x; kw[1] = u0.y; kw[2] = u0.z; kw[3] = u0.w;
            kw[4] = u1.x; kw[5] = u1.y; kw[6] = u1.z; kw[7] = u1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) kw[i] = 0u;
        }
        int k0i = kb + 2 * c;
        float ks0 = (k0i < nb_max) ? __ldg(idx_k_scale + k0i) : 0.0f;
        float ks1 = (k0i + 1 < nb_max) ? __ldg(idx_k_scale + k0i + 1) : 0.0f;

        #pragma unroll
        for (int lt = 0; lt < IDX_TC_TILES_PER_CTA; ++lt) {
            if (kb >= nb[lt]) continue;  // warp-uniform
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const uint8_t* aq0 = s_q[lt] + g * IDX_TC_FP8_ROW_BYTES + c * 32;
            const uint8_t* aq1 = aq0 + 8 * IDX_TC_FP8_ROW_BYTES;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint2 r0 = *reinterpret_cast<const uint2*>(aq0 + ks * 8);
                uint2 r1 = *reinterpret_cast<const uint2*>(aq1 + ks * 8);
                mma_m16n8k32_e4m3(d0, d1, d2, d3, r0.x, r1.x, r0.y, r1.y, kw[ks * 2], kw[ks * 2 + 1]);
            }
            float qsc0 = s_qsc[lt][g];
            float qsc1 = s_qsc[lt][g + 8];
            // rows: g = grp*4 + head (d0/d1) and g+8 (d2/d3); cols: keys k0i, k0i+1
            float v0 = fmaxf(d0 * qsc0 * ks0, 0.0f), v1 = fmaxf(d1 * qsc0 * ks1, 0.0f);
            float v2 = fmaxf(d2 * qsc1 * ks0, 0.0f), v3 = fmaxf(d3 * qsc1 * ks1, 0.0f);
            // sum over the 4 heads (lane bits 2..3)
            v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
            // max over the 4 groups (groups lane>>4 and lane>>4 + 2)
            float m0 = fmaxf(v0, v2), m1 = fmaxf(v1, v3);
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
            if (lane < 4) {
                float* scores = scores_batched + (size_t)(lt0 + lt) * max_blocks;
                if (k0i + 1 < nb[lt]) {
                    *reinterpret_cast<float2*>(scores + k0i) = make_float2(m0, m1);
                } else if (k0i < nb[lt]) {
                    scores[k0i] = m0;
                }
            }
        }
    }
}

// Exact Top-512 block selector via 4-pass 8-bit radix select on non-negative FP32 scores (1 block = ~20 us!)
// Modes:
//   tile_step > 0: prefill tile batch (blockIdx.x = local_tb, pos_offset = tile_base,
//                  num_blocks = (start_pos_arg + (tile_base + local_tb) * tile_step) >> 2,
//                  top_blocks written at (tile_base + local_tb) * 512)
//   batched_mode:  decode batched slots (blockIdx.x = slot b, q_pos = d_pos[b])
//   else:          decode single token (q_pos = (d_pos ? *d_pos : start_pos_arg) + pos_offset)
__global__ void qsa_idx_topk512_kernel(
    const float* __restrict__ scores_base,
    int32_t* __restrict__ top_blocks_base,
    int max_blocks,
    int start_pos_arg, const int32_t* __restrict__ d_pos, int pos_offset,
    bool batched_mode, int tile_step,
    const int32_t* __restrict__ d_len = nullptr
) {
    if (d_len && pos_offset >= *d_len) return;
    int b = (batched_mode || tile_step != 0) ? blockIdx.x : 0;
    int num_blocks;
    int top_row;
    if (tile_step > 0) {
        int tb = pos_offset + b;
        num_blocks = (start_pos_arg + tb * tile_step) >> 2;
        top_row = tb;
    } else if (tile_step < 0) {
        if (d_len && b >= *d_len) return;
        int q_pos = (d_pos ? *d_pos : start_pos_arg) + b;
        num_blocks = (q_pos + 1) >> 2;
        top_row = b;
    } else {
        int q_pos = batched_mode ? d_pos[b] : ((d_pos ? *d_pos : start_pos_arg) + pos_offset);
        num_blocks = (q_pos + 1) >> 2;
        top_row = b;
    }
    if (num_blocks <= 512) return;

    const float* scores = scores_base + (size_t)b * max_blocks;
    int32_t* top_blocks = top_blocks_base + (size_t)top_row * 512;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t rem_k;
    __shared__ uint32_t write_pos;

    int tid = threadIdx.x;
    if (tid == 0) {
        prefix_val = 0u;
        rem_k = 512u;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
        hist[tid] = 0u;
        __syncthreads();

        uint32_t pv = prefix_val;
        for (int i = tid; i < num_blocks; i += 256) {
            uint32_t k = __float_as_uint(fmaxf(scores[i], 0.0f));
            if ((k & mask) == pv) {
                atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rk = rem_k;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t c = hist[bin];
                if (c >= rk) {
                    prefix_val = pv | ((uint32_t)bin << shift);
                    rem_k = rk;
                    break;
                }
                rk -= c;
            }
        }
        __syncthreads();
    }

    uint32_t thresh = prefix_val;
    if (tid == 0) write_pos = 0u;
    __syncthreads();

    for (int i = tid; i < num_blocks; i += 256) {
        uint32_t k = __float_as_uint(fmaxf(scores[i], 0.0f));
        if (k > thresh) {
            uint32_t dst = atomicAdd(&write_pos, 1u);
            if (dst < 512u) top_blocks[dst] = i;
        }
    }
    __syncthreads();

    for (int i = tid; i < num_blocks; i += 256) {
        uint32_t k = __float_as_uint(fmaxf(scores[i], 0.0f));
        if (k == thresh) {
            uint32_t dst = atomicAdd(&write_pos, 1u);
            if (dst < 512u) top_blocks[dst] = i;
        }
    }
}

void launch_qsa_idx_q_norm_rope_and_k_compress_fp8(
    const void* qk_bf16, const void* q_norm_w, const void* k_norm_w,
    void* out_q_bf16, void* pending_k_bf16, uint8_t* idx_k_cache, float* idx_k_scale,
    int T, int start_pos, const int32_t* d_pos, float eps, float rope_theta
) {
    if (out_q_bf16) {
        qsa_idx_q_norm_rope_kernel<<<T * 4, 32, 0, g_stream>>>(
            (const __nv_bfloat16*)qk_bf16, (const __nv_bfloat16*)q_norm_w, (__nv_bfloat16*)out_q_bf16,
            start_pos, d_pos, eps, rope_theta
        );
    }
    if (T <= 8 || d_pos != nullptr) {
        qsa_idx_k_compress_small_kernel<<<1, 32, 0, g_stream>>>(
            (const __nv_bfloat16*)qk_bf16, (const __nv_bfloat16*)k_norm_w,
            (__nv_bfloat16*)pending_k_bf16, idx_k_cache, idx_k_scale,
            T, start_pos, d_pos, eps, rope_theta
        );
    } else {
        int rem = start_pos & 3;
        int lead = (rem == 0) ? 0 : (4 - rem);
        if (lead > T) lead = T;
        if (lead > 0) {
            qsa_idx_k_compress_small_kernel<<<1, 32, 0, g_stream>>>(
                (const __nv_bfloat16*)qk_bf16, (const __nv_bfloat16*)k_norm_w,
                (__nv_bfloat16*)pending_k_bf16, idx_k_cache, idx_k_scale,
                lead, start_pos, nullptr, eps, rope_theta
            );
        }
        int mid_t = T - lead;
        int num_blks = mid_t >> 2;
        if (num_blks > 0) {
            qsa_idx_k_compress_prefill_blocks_kernel<<<num_blks, 32, 0, g_stream>>>(
                (const __nv_bfloat16*)qk_bf16, (const __nv_bfloat16*)k_norm_w,
                idx_k_cache, idx_k_scale, lead, (start_pos + lead) >> 2, num_blks, eps, rope_theta
            );
        }
        int trail_t = lead + num_blks * 4;
        int trail = T - trail_t;
        if (trail > 0) {
            qsa_idx_k_compress_small_kernel<<<1, 32, 0, g_stream>>>(
                (const __nv_bfloat16*)qk_bf16 + (size_t)trail_t * 640, (const __nv_bfloat16*)k_norm_w,
                (__nv_bfloat16*)pending_k_bf16, idx_k_cache, idx_k_scale,
                trail, start_pos + trail_t, nullptr, eps, rope_theta
            );
        }
    }
}

void launch_qsa_idx_q_norm_rope_and_k_compress_batched_slots_fp8(
    const void* qk_bf16, const void* q_norm_w, const void* k_norm_w,
    void* out_q_bf16, void* const* pending_k_ptrs, void* const* idx_kc_ptrs, float* const* idx_ks_ptrs,
    int B, const int32_t* d_positions, float eps, float rope_theta
) {
    qsa_idx_q_norm_rope_batched_kernel<<<B * 4, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)qk_bf16, (const __nv_bfloat16*)q_norm_w, (__nv_bfloat16*)out_q_bf16,
        d_positions, eps, rope_theta
    );
    qsa_idx_k_compress_batched_slots_kernel<<<B, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)qk_bf16, (const __nv_bfloat16*)k_norm_w,
        pending_k_ptrs, idx_kc_ptrs, idx_ks_ptrs, d_positions, eps, rope_theta
    );
}

void launch_qsa_attention_sparse_fp8(
    const void* q, const void* q_idx,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    const uint8_t* idx_k_cache, const float* idx_k_scale,
    float* idx_scores, int32_t* idx_top_blocks, int max_blocks,
    void* out, int T, int num_q_heads, int start_pos, const int32_t* d_pos
) {
    int q_grps = num_q_heads >> 2;
    int q_grps_per_kv = q_grps >> 1;
    size_t q_dim = (size_t)num_q_heads * 256;
    if (T == 1) {
        dim3 grid(q_grps, QSA_SPLITS);
        qsa_idx_score_fp8_kernel<<<256, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale, idx_scores, start_pos, d_pos, 0
        );
        qsa_idx_topk512_kernel<<<1, 256, 0, g_stream>>>(
            idx_scores, idx_top_blocks, 0, start_pos, d_pos, 0, false, 0
        );
        qsa_flash_decode_fp8_splitk_kernel<<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_fp8, v_cache_fp8, k_scale, v_scale, q_grps_per_kv, start_pos, d_pos, 0, idx_top_blocks
        );
        qsa_flash_decode_merge_kernel<<<num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
    } else if (T <= 8) {
        // Batched T=2..8 launch: 4 launches instead of 4*T (320 -> 40 across 10 QSA layers),
        // concurrent K/V L2 sharing across all T tokens, and instant <=2048 indexer skip!
        qsa_idx_score_fp8_verify_batch_kernel<<<dim3(64, T), 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale, idx_scores, max_blocks, start_pos, d_pos
        );
        qsa_idx_topk512_kernel<<<T, 256, 0, g_stream>>>(
            idx_scores, idx_top_blocks, max_blocks, start_pos, d_pos, 0, false, -1
        );
        dim3 grid(q_grps, QSA_SPLITS, T);
        qsa_flash_decode_fp8_splitk_kernel<<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_fp8, v_cache_fp8, k_scale, v_scale, q_grps_per_kv, start_pos, d_pos, 0, idx_top_blocks
        );
        dim3 mgrid(num_q_heads, T);
        qsa_flash_decode_merge_kernel<<<mgrid, 32, 0, g_stream>>>((__nv_bfloat16*)out);
    } else if (d_pos == nullptr && (start_pos + T) > 2048 && q_idx != nullptr && (num_q_heads == 16 || num_q_heads == 24)) {
        int num_tiles = (T + 15) / 16;
        static const bool use_simt = getenv("TORTOISE_IDX_SIMT") != nullptr;
        const int tile_batch = use_simt ? 8 : IDX_PREFILL_TILE_BATCH;
        for (int tile_base = 0; tile_base < num_tiles; tile_base += tile_batch) {
            int batch_tiles = min(tile_batch, num_tiles - tile_base);
            int last_t_first = (tile_base + batch_tiles - 1) * 16;
            if (((start_pos + last_t_first) >> 2) <= 512) continue;
            if (use_simt) {
                dim3 score_grid(128, batch_tiles);
                qsa_idx_score_prefill_tiles_fp8_kernel<<<score_grid, 256, 0, g_stream>>>(
                    (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale,
                    idx_scores, max_blocks, T, start_pos, tile_base
                );
            } else {
                int nb_last = min((start_pos + last_t_first) >> 2, max_blocks);
                int gx = min(8, max(1, (nb_last + 2047) / 2048));  // ~2 CTAs/SM with 12 tile groups (tuned on GB10)
                dim3 score_grid(gx, (batch_tiles + IDX_TC_TILES_PER_CTA - 1) / IDX_TC_TILES_PER_CTA);
                qsa_idx_score_prefill_tiles_tc_kernel<<<score_grid, 256, 0, g_stream>>>(
                    (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale,
                    idx_scores, max_blocks, T, start_pos, tile_base, batch_tiles
                );
            }
            qsa_idx_topk512_kernel<<<batch_tiles, 256, 0, g_stream>>>(
                idx_scores, idx_top_blocks, max_blocks, start_pos, nullptr, tile_base, false, 16
            );
        }
        if (num_q_heads == 16) {
            dim3 grid(num_tiles, 2);
            qsa_flash_prefill_fp8_gqa_tc_kernel<16, 8><<<grid, 256, 0, g_stream>>>(
                (const __nv_bfloat16*)q, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
                (__nv_bfloat16*)out, T, start_pos, nullptr, idx_top_blocks
            );
        } else {
            dim3 grid(num_tiles, 4);
            qsa_flash_prefill_fp8_gqa_tc_kernel<24, 6><<<grid, 192, 0, g_stream>>>(
                (const __nv_bfloat16*)q, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
                (__nv_bfloat16*)out, T, start_pos, nullptr, idx_top_blocks
            );
        }
    } else {
        launch_qsa_attention_fp8(q, k_cache_fp8, v_cache_fp8, k_scale, v_scale, out, T, num_q_heads, start_pos, d_pos);
    }
}

void launch_qsa_attention_sparse_batched_slots_fp8(
    const void* q, const void* q_idx,
    void* const* k_caches_fp8, void* const* v_caches_fp8,
    float* const* k_scales, float* const* v_scales,
    void* const* idx_kc_ptrs, float* const* idx_ks_ptrs,
    float* idx_scores_batched, int32_t* idx_top_blocks_batched, int max_blocks,
    void* out, int B, int num_q_heads, const int32_t* d_positions
) {
    dim3 score_grid(128, B);
    qsa_idx_score_batched_fp8_kernel<<<score_grid, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)q_idx, idx_kc_ptrs, idx_ks_ptrs, idx_scores_batched, max_blocks, d_positions
    );
    qsa_idx_topk512_kernel<<<B, 256, 0, g_stream>>>(
        idx_scores_batched, idx_top_blocks_batched, max_blocks, 0, d_positions, 0, true, 0
    );
    int q_grps = num_q_heads >> 2;
    dim3 grid(B * q_grps, QSA_SPLITS);
    qsa_flash_decode_batched_fp8_splitk_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)q, k_caches_fp8, v_caches_fp8, k_scales, v_scales, num_q_heads, d_positions, idx_top_blocks_batched
    );
    qsa_flash_decode_batched_merge_kernel<<<B * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
}

// Compute exact FP32 log_softmax(logits[row])[targets[row]] for M rows in parallel.
// Grid: M, Block: 256.
__global__ void logprob_targets_f32_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    float* __restrict__ out_lps,
    int vocab_size
) {
    int row = blockIdx.x;
    const float* x = logits + (size_t)row * vocab_size;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float local_max = -FLT_MAX;
    for (int i = tid; i < vocab_size; i += 256) {
        local_max = fmaxf(local_max, x[i]);
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_buf[lane] : -FLT_MAX;
        v = warp_reduce_max(v);
        if (lane == 0) s_buf[0] = v;
    }
    __syncthreads();
    float max_val = s_buf[0];

    float local_sum = 0.0f;
    for (int i = tid; i < vocab_size; i += 256) {
        local_sum += expf(x[i] - max_val);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_buf[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            int tgt = targets[row];
            float lp = (tgt >= 0 && tgt < vocab_size) ? (x[tgt] - max_val - logf(v)) : -1e9f;
            out_lps[row] = lp;
        }
    }
}

void launch_logprob_targets_f32(
    const float* logits, const int32_t* targets, float* out_lps, int M, int vocab_size
) {
    if (M <= 0) return;
    logprob_targets_f32_kernel<<<M, 256, 0, g_stream>>>(logits, targets, out_lps, vocab_size);
}

void launch_dilated_conv1d_silu_bf16_varlen(
    const void* x_base, const void* weight, void* state, void* out_base,
    const int32_t* d_row, const int32_t* d_len, int C, int kernel_size, int dilation
) {
    dilated_conv1d_silu_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x_base, (const __nv_bfloat16*)weight, (__nv_bfloat16*)state,
        (__nv_bfloat16*)out_base, 0, C, kernel_size, dilation, d_row, d_len
    );
}

void launch_dilated_conv1d_rollback_bf16_varlen(
    const void* x_base, const void* state_in, void* state_out,
    const int32_t* d_row, const int32_t* d_len, const int32_t* d_n_accept,
    int C, int kernel_size, int dilation
) {
    dilated_conv1d_rollback_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x_base, (const __nv_bfloat16*)state_in, (__nv_bfloat16*)state_out,
        d_n_accept, 0, C, kernel_size, dilation, d_row, d_len
    );
}

void launch_causal_conv1d_silu_bf16_varlen(
    const void* x_base, const void* weight, void* state, void* out_base,
    const int32_t* d_row, const int32_t* d_len, int C
) {
    causal_conv1d_silu_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x_base, (const __nv_bfloat16*)weight, (__nv_bfloat16*)state,
        (__nv_bfloat16*)out_base, 0, C, d_row, d_len
    );
}

void launch_causal_conv1d_rollback_bf16_varlen(
    const void* x_base, const void* state_in, void* state_out,
    const int32_t* d_row, const int32_t* d_len, const int32_t* d_n_accept, int C
) {
    causal_conv1d_rollback_bf16_kernel<<<(C + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)x_base, (const __nv_bfloat16*)state_in, (__nv_bfloat16*)state_out,
        d_n_accept, 0, C, d_row, d_len
    );
}

void launch_gdn_recurrent_bf16_io_varlen(
    const void* qkv_base, const void* a_base, const void* b_base,
    const void* a_log, const void* dt_bias,
    const void* ssm_in_fp16, void* ssm_out_fp16, void* ssm_backup_fp16, void* out_base,
    const int32_t* d_row, const int32_t* d_len, int k_heads, int v_heads
) {
    dim3 grid(4, v_heads);
    gdn_recurrent_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv_base, (const __nv_bfloat16*)a_base, (const __nv_bfloat16*)b_base,
        (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
        (const __half*)ssm_in_fp16, (__half*)ssm_out_fp16, (__half*)ssm_backup_fp16,
        (__nv_bfloat16*)out_base, 0, k_heads, v_heads, nullptr, 0, d_row, d_len
    );
}

void launch_gdn_recurrent_bf16_rollback_varlen(
    const void* qkv_base, const void* a_base, const void* b_base,
    const void* a_log, const void* dt_bias,
    const void* ssm_in_fp16, void* ssm_out_fp16,
    const int32_t* d_row, const int32_t* d_len, const int32_t* d_n_accept,
    int k_heads, int v_heads
) {
    dim3 grid(4, v_heads);
    gdn_recurrent_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv_base, (const __nv_bfloat16*)a_base, (const __nv_bfloat16*)b_base,
        (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
        (const __half*)ssm_in_fp16, (__half*)ssm_out_fp16, nullptr,
        nullptr, 0, k_heads, v_heads, d_n_accept, 0, d_row, d_len
    );
}

void launch_qsa_qk_norm_rope_cache_fp8_varlen(
    void* q_base, const void* k_base, const void* v_base,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8, float* k_scale, float* v_scale,
    int max_blk, int num_q_heads, const int32_t* d_pos, const int32_t* d_row, const int32_t* d_len,
    float eps, float rope_theta
) {
    qsa_q_norm_rope_kernel<<<max_blk * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q_base, (const __nv_bfloat16*)q_norm_w, num_q_heads, 0, d_pos, eps, rope_theta, d_row, d_len
    );
    qsa_kv_norm_rope_cache_fp8_kernel<<<max_blk * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_base, (const __nv_bfloat16*)v_base, (const __nv_bfloat16*)k_norm_w,
        k_cache_fp8, v_cache_fp8, k_scale, v_scale, 0, d_pos, eps, rope_theta, d_row, d_len
    );
}

void launch_qsa_idx_q_norm_rope_and_k_compress_fp8_varlen(
    const void* qk_base, const void* q_norm_w, const void* k_norm_w,
    void* out_q_base, void* pending_k_bf16, uint8_t* idx_k_cache, float* idx_k_scale,
    int max_blk, const int32_t* d_pos, const int32_t* d_row, const int32_t* d_len,
    float eps, float rope_theta
) {
    if (out_q_base) {
        qsa_idx_q_norm_rope_kernel<<<max_blk * 4, 32, 0, g_stream>>>(
            (const __nv_bfloat16*)qk_base, (const __nv_bfloat16*)q_norm_w, (__nv_bfloat16*)out_q_base,
            0, d_pos, eps, rope_theta, d_row, d_len
        );
    }
    qsa_idx_k_compress_small_kernel<<<1, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)qk_base, (const __nv_bfloat16*)k_norm_w,
        (__nv_bfloat16*)pending_k_bf16, idx_k_cache, idx_k_scale,
        0, 0, d_pos, eps, rope_theta, d_row, d_len
    );
}

void launch_qsa_attention_sparse_fp8_varlen(
    const void* q_base, const void* q_idx_base,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    const uint8_t* idx_k_cache, const float* idx_k_scale,
    float* idx_scores, int32_t* idx_top_blocks, int max_blocks,
    void* out_base, int max_blk, int num_q_heads,
    const int32_t* d_pos, const int32_t* d_row, const int32_t* d_len
) {
    int q_grps = num_q_heads >> 2;
    int q_grps_per_kv = q_grps >> 1;
    size_t q_dim = (size_t)num_q_heads * 256;
    if (max_blk <= 0) return;
    if (max_blk <= QSA_MAX_VERIFY_T) {
        // Batched varlen QSA: 4 launches instead of 4*max_blk, concurrent L2 KV/indexer sharing!
        qsa_idx_score_fp8_verify_batch_kernel<<<dim3(64, max_blk), 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q_idx_base, idx_k_cache, idx_k_scale, idx_scores,
            max_blocks, 0, d_pos, d_row, d_len
        );
        qsa_idx_topk512_kernel<<<max_blk, 256, 0, g_stream>>>(
            idx_scores, idx_top_blocks, max_blocks, 0, d_pos, 0, false, -1, d_len
        );
        dim3 grid(q_grps, QSA_SPLITS, max_blk);
        qsa_flash_decode_fp8_splitk_kernel<<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)q_base, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
            q_grps_per_kv, 0, d_pos, 0, idx_top_blocks, d_row, d_len, q_dim
        );
        dim3 mgrid(num_q_heads, max_blk);
        qsa_flash_decode_merge_kernel<<<mgrid, 32, 0, g_stream>>>(
            (__nv_bfloat16*)out_base, d_row, d_len, 0, q_dim
        );
    } else {
        dim3 grid(q_grps, QSA_SPLITS);
        for (int i = 0; i < max_blk; ++i) {
            qsa_idx_score_fp8_kernel<<<256, 256, 0, g_stream>>>(
                (const __nv_bfloat16*)q_idx_base,
                idx_k_cache, idx_k_scale, idx_scores, 0, d_pos, i, d_row, d_len
            );
            qsa_idx_topk512_kernel<<<1, 256, 0, g_stream>>>(
                idx_scores, idx_top_blocks, 0, 0, d_pos, i, false, 0, d_len
            );
            qsa_flash_decode_fp8_splitk_kernel<<<grid, 128, 0, g_stream>>>(
                (const __nv_bfloat16*)q_base,
                k_cache_fp8, v_cache_fp8, k_scale, v_scale, q_grps_per_kv, 0, d_pos, i, idx_top_blocks,
                d_row, d_len, q_dim
            );
            qsa_flash_decode_merge_kernel<<<num_q_heads, 32, 0, g_stream>>>(
                (__nv_bfloat16*)out_base, d_row, d_len, i, q_dim
            );
        }
    }
}

void launch_moe_nvfp4_grouped_small_t_varlen(
    const void* x, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* s_gate, const float* s2_gate,
    const uint8_t* w_up, const uint8_t* s_up, const float* s2_up,
    const uint8_t* w_down, const uint8_t* s_down, const float* s2_down,
    int32_t* group_buf, void* out_inter, float* acc_f32, void* out,
    int T_bucket, const int32_t* d_active_t, int top_k, int H, int inter_dim
) {
    int total_slots = T_bucket * top_k;
    moe_group_small_t_kernel<<<1, 64, 0, g_stream>>>(topk_indices, group_buf, total_slots, d_active_t, top_k);

    if ((H & 31) == 0 && ((H >> 5) & 31) != 0 && ((H >> 5) & 15) == 0) {
        dim3 grid_gu((inter_dim + 15) / 16, total_slots);
        moe_nvfp4_gate_up_silu_grouped_kernel<16><<<grid_gu, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)x, group_buf,
            w_gate, s_gate, s2_gate, w_up, s_up, s2_up,
            (__nv_bfloat16*)out_inter, top_k, H, inter_dim
        );
    } else {
        dim3 grid_gu((inter_dim + 7) / 8, total_slots);
        moe_nvfp4_gate_up_silu_grouped_kernel<32><<<grid_gu, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)x, group_buf,
            w_gate, s_gate, s2_gate, w_up, s_up, s2_up,
            (__nv_bfloat16*)out_inter, top_k, H, inter_dim
        );
    }

    if ((inter_dim & 31) == 0 && ((inter_dim >> 5) & 15) != 0 && ((inter_dim >> 5) & 3) == 0) {
        dim3 grid_dn((H + 31) / 32, total_slots);
        moe_nvfp4_down_grouped_noatomic_4lane_kernel<<<grid_dn, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)out_inter, group_buf, topk_weights,
            w_down, s_down, s2_down, acc_f32, top_k, H, inter_dim
        );
    } else {
        dim3 grid_dn((H + 15) / 16, total_slots);
        moe_nvfp4_down_grouped_noatomic_kernel<<<grid_dn, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)out_inter, group_buf, topk_weights,
            w_down, s_down, s2_down, acc_f32, top_k, H, inter_dim
        );
    }

    int total_out = T_bucket * H;
    moe_reduce_slots_f32_to_bf16_kernel<<<(total_out + 255) / 256, 256, 0, g_stream>>>(
        acc_f32, (__nv_bfloat16*)out, T_bucket, top_k, H
    );
}

// ============================================================================
// TurboQuant / Hadamard-Rotated 4-bit Lloyd-Max QSA KV Cache Launchers
// ============================================================================
void launch_qsa_qk_norm_rope_cache_q4(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4, float* k_scale, float* v_scale,
    int T, int num_q_heads, int start_pos, const int32_t* d_pos, float eps, float rope_theta
) {
    qsa_q_norm_rope_kernel<true><<<T * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_norm_w, num_q_heads, start_pos, d_pos, eps, rope_theta
    );
    qsa_kv_norm_rope_cache_fp8_kernel<true><<<T * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (const __nv_bfloat16*)k_norm_w,
        k_cache_q4, v_cache_q4, k_scale, v_scale, start_pos, d_pos, eps, rope_theta
    );
}

void launch_qsa_qk_norm_rope_cache_q4_varlen(
    void* q_base, const void* k_base, const void* v_base,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4, float* k_scale, float* v_scale,
    int max_blk, int num_q_heads, const int32_t* d_pos, const int32_t* d_row, const int32_t* d_len,
    float eps, float rope_theta
) {
    qsa_q_norm_rope_kernel<true><<<max_blk * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q_base, (const __nv_bfloat16*)q_norm_w, num_q_heads, 0, d_pos, eps, rope_theta, d_row, d_len
    );
    qsa_kv_norm_rope_cache_fp8_kernel<true><<<max_blk * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_base, (const __nv_bfloat16*)v_base, (const __nv_bfloat16*)k_norm_w,
        k_cache_q4, v_cache_q4, k_scale, v_scale, 0, d_pos, eps, rope_theta, d_row, d_len
    );
}

void launch_qsa_attention_q4(
    const void* q, const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale, void* out,
    int T, int num_q_heads, int start_pos, const int32_t* d_pos
) {
    int q_grps = num_q_heads >> 2;
    int q_grps_per_kv = q_grps >> 1;
    size_t q_dim = (size_t)num_q_heads * 256;
    if (T <= 8) {
        dim3 grid(q_grps, QSA_SPLITS);
        for (int i = 0; i < T; ++i) {
            qsa_flash_decode_fp8_splitk_kernel<true><<<grid, 128, 0, g_stream>>>(
                (const __nv_bfloat16*)q + (size_t)i * q_dim,
                k_cache_q4, v_cache_q4, k_scale, v_scale, q_grps_per_kv, start_pos, d_pos, i, nullptr
            );
            qsa_flash_decode_merge_kernel<true><<<num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out + (size_t)i * q_dim);
        }
    } else if (T >= 16 && num_q_heads == 16) {
        dim3 grid((T + 15) / 16, 2);
        qsa_flash_prefill_fp8_gqa_tc_kernel<16, 8, true><<<grid, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_q4, v_cache_q4, k_scale, v_scale,
            (__nv_bfloat16*)out, T, start_pos, d_pos, nullptr
        );
        qsa_inv_fwht256_inplace_kernel<<<T * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
    } else if (T >= 16 && num_q_heads == 24) {
        dim3 grid((T + 15) / 16, 4);
        qsa_flash_prefill_fp8_gqa_tc_kernel<24, 6, true><<<grid, 192, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_q4, v_cache_q4, k_scale, v_scale,
            (__nv_bfloat16*)out, T, start_pos, d_pos, nullptr
        );
        qsa_inv_fwht256_inplace_kernel<<<T * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
    } else {
        dim3 grid((T + 7) / 8, q_grps);
        qsa_flash_prefill_fp8_kernel<true><<<grid, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_q4, v_cache_q4, k_scale, v_scale,
            (__nv_bfloat16*)out, T, num_q_heads, start_pos, d_pos
        );
    }
}

void launch_qsa_attention_sparse_q4(
    const void* q, const void* q_idx,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const uint8_t* idx_k_cache, const float* idx_k_scale,
    float* idx_scores, int32_t* idx_top_blocks, int max_blocks,
    void* out, int T, int num_q_heads, int start_pos, const int32_t* d_pos
) {
    int q_grps = num_q_heads >> 2;
    int q_grps_per_kv = q_grps >> 1;
    size_t q_dim = (size_t)num_q_heads * 256;
    if (T == 1) {
        dim3 grid(q_grps, QSA_SPLITS);
        qsa_idx_score_fp8_kernel<<<256, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale, idx_scores, start_pos, d_pos, 0
        );
        qsa_idx_topk512_kernel<<<1, 256, 0, g_stream>>>(
            idx_scores, idx_top_blocks, 0, start_pos, d_pos, 0, false, 0
        );
        qsa_flash_decode_fp8_splitk_kernel<true><<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_q4, v_cache_q4, k_scale, v_scale, q_grps_per_kv, start_pos, d_pos, 0, idx_top_blocks
        );
        qsa_flash_decode_merge_kernel<true><<<num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
    } else if (T <= 8) {
        qsa_idx_score_fp8_verify_batch_kernel<<<dim3(64, T), 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale, idx_scores, max_blocks, start_pos, d_pos
        );
        qsa_idx_topk512_kernel<<<T, 256, 0, g_stream>>>(
            idx_scores, idx_top_blocks, max_blocks, start_pos, d_pos, 0, false, -1
        );
        dim3 grid(q_grps, QSA_SPLITS, T);
        qsa_flash_decode_fp8_splitk_kernel<true><<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)q, k_cache_q4, v_cache_q4, k_scale, v_scale, q_grps_per_kv, start_pos, d_pos, 0, idx_top_blocks
        );
        dim3 mgrid(num_q_heads, T);
        qsa_flash_decode_merge_kernel<true><<<mgrid, 32, 0, g_stream>>>((__nv_bfloat16*)out);
    } else if (d_pos == nullptr && (start_pos + T) > 2048 && q_idx != nullptr && (num_q_heads == 16 || num_q_heads == 24)) {
        int num_tiles = (T + 15) / 16;
        static const bool use_simt = getenv("TORTOISE_IDX_SIMT") != nullptr;
        const int tile_batch = use_simt ? 8 : IDX_PREFILL_TILE_BATCH;
        for (int tile_base = 0; tile_base < num_tiles; tile_base += tile_batch) {
            int batch_tiles = min(tile_batch, num_tiles - tile_base);
            int last_t_first = (tile_base + batch_tiles - 1) * 16;
            if (((start_pos + last_t_first) >> 2) <= 512) continue;
            if (use_simt) {
                dim3 score_grid(128, batch_tiles);
                qsa_idx_score_prefill_tiles_fp8_kernel<<<score_grid, 256, 0, g_stream>>>(
                    (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale,
                    idx_scores, max_blocks, T, start_pos, tile_base
                );
            } else {
                int nb_last = min((start_pos + last_t_first) >> 2, max_blocks);
                int gx = min(8, max(1, (nb_last + 2047) / 2048));
                dim3 score_grid(gx, (batch_tiles + IDX_TC_TILES_PER_CTA - 1) / IDX_TC_TILES_PER_CTA);
                qsa_idx_score_prefill_tiles_tc_kernel<<<score_grid, 256, 0, g_stream>>>(
                    (const __nv_bfloat16*)q_idx, idx_k_cache, idx_k_scale,
                    idx_scores, max_blocks, T, start_pos, tile_base, batch_tiles
                );
            }
            qsa_idx_topk512_kernel<<<batch_tiles, 256, 0, g_stream>>>(
                idx_scores, idx_top_blocks, max_blocks, start_pos, nullptr, tile_base, false, 16
            );
        }
        if (num_q_heads == 16) {
            dim3 grid(num_tiles, 2);
            qsa_flash_prefill_fp8_gqa_tc_kernel<16, 8, true><<<grid, 256, 0, g_stream>>>(
                (const __nv_bfloat16*)q, k_cache_q4, v_cache_q4, k_scale, v_scale,
                (__nv_bfloat16*)out, T, start_pos, nullptr, idx_top_blocks
            );
        } else {
            dim3 grid(num_tiles, 4);
            qsa_flash_prefill_fp8_gqa_tc_kernel<24, 6, true><<<grid, 192, 0, g_stream>>>(
                (const __nv_bfloat16*)q, k_cache_q4, v_cache_q4, k_scale, v_scale,
                (__nv_bfloat16*)out, T, start_pos, nullptr, idx_top_blocks
            );
        }
        qsa_inv_fwht256_inplace_kernel<<<T * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
    } else {
        launch_qsa_attention_q4(q, k_cache_q4, v_cache_q4, k_scale, v_scale, out, T, num_q_heads, start_pos, d_pos);
    }
}

void launch_qsa_attention_sparse_q4_varlen(
    const void* q_base, const void* q_idx_base,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const uint8_t* idx_k_cache, const float* idx_k_scale,
    float* idx_scores, int32_t* idx_top_blocks,
    void* out_base, int max_blk, int num_q_heads,
    const int32_t* d_pos, const int32_t* d_row, const int32_t* d_len
) {
    int q_grps = num_q_heads >> 2;
    int q_grps_per_kv = q_grps >> 1;
    size_t q_dim = (size_t)num_q_heads * 256;
    dim3 grid(q_grps, QSA_SPLITS);
    for (int i = 0; i < max_blk; ++i) {
        qsa_idx_score_fp8_kernel<<<256, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)q_idx_base,
            idx_k_cache, idx_k_scale, idx_scores, 0, d_pos, i, d_row, d_len
        );
        qsa_idx_topk512_kernel<<<1, 256, 0, g_stream>>>(
            idx_scores, idx_top_blocks, 0, 0, d_pos, i, false, 0, d_len
        );
        qsa_flash_decode_fp8_splitk_kernel<true><<<grid, 128, 0, g_stream>>>(
            (const __nv_bfloat16*)q_base,
            k_cache_q4, v_cache_q4, k_scale, v_scale, q_grps_per_kv, 0, d_pos, i, idx_top_blocks,
            d_row, d_len, q_dim
        );
        qsa_flash_decode_merge_kernel<true><<<num_q_heads, 32, 0, g_stream>>>(
            (__nv_bfloat16*)out_base, d_row, d_len, i, q_dim
        );
    }
}

void launch_qsa_qk_norm_rope_cache_batched_slots_q4(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    void* const* k_caches_q4, void* const* v_caches_q4,
    float* const* k_scales, float* const* v_scales,
    int B, int num_q_heads, const int32_t* d_positions, float eps, float rope_theta
) {
    qsa_q_norm_rope_batched_kernel<true><<<B * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_norm_w, num_q_heads, d_positions, eps, rope_theta
    );
    qsa_kv_norm_rope_cache_batched_slots_fp8_kernel<true><<<B * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (const __nv_bfloat16*)k_norm_w,
        k_caches_q4, v_caches_q4, k_scales, v_scales, d_positions, eps, rope_theta
    );
}

void launch_qsa_attention_batched_slots_q4(
    const void* q, void* const* k_caches_q4, void* const* v_caches_q4,
    float* const* k_scales, float* const* v_scales, void* out, int B, int num_q_heads, const int32_t* d_positions
) {
    int q_grps = num_q_heads >> 2;
    dim3 grid(B * q_grps, QSA_SPLITS);
    qsa_flash_decode_batched_fp8_splitk_kernel<true><<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)q, k_caches_q4, v_caches_q4, k_scales, v_scales, num_q_heads, d_positions, nullptr
    );
    qsa_flash_decode_batched_merge_kernel<true><<<B * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
}

void launch_qsa_attention_sparse_batched_slots_q4(
    const void* q, const void* q_idx,
    void* const* k_caches_q4, void* const* v_caches_q4,
    float* const* k_scales, float* const* v_scales,
    void* const* idx_kc_ptrs, float* const* idx_ks_ptrs,
    float* idx_scores_batched, int32_t* idx_top_blocks_batched, int max_blocks,
    void* out, int B, int num_q_heads, const int32_t* d_positions
) {
    dim3 score_grid(128, B);
    qsa_idx_score_batched_fp8_kernel<<<score_grid, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)q_idx, idx_kc_ptrs, idx_ks_ptrs, idx_scores_batched, max_blocks, d_positions
    );
    qsa_idx_topk512_kernel<<<B, 256, 0, g_stream>>>(
        idx_scores_batched, idx_top_blocks_batched, max_blocks, 0, d_positions, 0, true, 0
    );
    int q_grps = num_q_heads >> 2;
    dim3 grid(B * q_grps, QSA_SPLITS);
    qsa_flash_decode_batched_fp8_splitk_kernel<true><<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)q, k_caches_q4, v_caches_q4, k_scales, v_scales, num_q_heads, d_positions, idx_top_blocks_batched
    );
    qsa_flash_decode_batched_merge_kernel<true><<<B * num_q_heads, 32, 0, g_stream>>>((__nv_bfloat16*)out);
}

// ============================================================================
// 9. Nemotron-3.5-Decision-8B-NVFP4 (Ministral-3 Bidirectional Transformer)
// ============================================================================

__global__ void decision_embed_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_weight,
    __nv_bfloat16* __restrict__ out,
    int H
) {
    int t = blockIdx.x;
    int tok = token_ids[t];
    const uint4* src = reinterpret_cast<const uint4*>(embed_weight + (size_t)tok * H);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * H);
    int n_vec = H >> 3;
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void decision_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int H, float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * H;
    __nv_bfloat16* orow = out + (size_t)t * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    __shared__ float s_sum[8];
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tot += s_sum[w];
        s_sum[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rrms = s_sum[0];
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * rrms * __bfloat162float(weight[i]);
        orow[i] = __float2bfloat16(v);
    }
}

__global__ void decision_rope_llama4_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_table, // [max_pos, head_dim / 2]
    const float* __restrict__ sin_table, // [max_pos, head_dim / 2]
    const int32_t* __restrict__ pos_ids, // nullptr => pos = tok_idx; else per-token RoPE position
    int T, int n_q_heads, int n_kv_heads, int head_dim,
    float llama4_beta, float orig_max_pos
) {
    int tok = blockIdx.x;
    int head = blockIdx.y;
    int half_d = head_dim >> 1;
    int i = threadIdx.x;
    if (tok >= T || i >= half_d) return;

    int rope_pos = pos_ids ? pos_ids[tok] : tok;
    float c = cos_table[(size_t)rope_pos * half_d + i];
    float s = sin_table[(size_t)rope_pos * half_d + i];

    if (head < n_q_heads) {
        float q_scale = 1.0f;
        if (llama4_beta != 0.0f && orig_max_pos > 0.0f) {
            float floor_ratio = floorf((float)rope_pos / orig_max_pos);
            q_scale = 1.0f + llama4_beta * logf(1.0f + floor_ratio);
        }
        __nv_bfloat16* qh = q + ((size_t)tok * n_q_heads + head) * head_dim;
        float x0 = __bfloat162float(qh[i]);
        float x1 = __bfloat162float(qh[i + half_d]);
        qh[i]          = __float2bfloat16((x0 * c - x1 * s) * q_scale);
        qh[i + half_d] = __float2bfloat16((x1 * c + x0 * s) * q_scale);
    } else {
        int hkv = head - n_q_heads;
        if (hkv < n_kv_heads) {
            __nv_bfloat16* kh = k + ((size_t)tok * n_kv_heads + hkv) * head_dim;
            float x0 = __bfloat162float(kh[i]);
            float x1 = __bfloat162float(kh[i + half_d]);
            kh[i]          = __float2bfloat16(x0 * c - x1 * s);
            kh[i + half_d] = __float2bfloat16(x1 * c + x0 * s);
        }
    }
}

// Tiled bidirectional / block-masked GQA BF16 attention for head_dim=128.
// Supports packed micro-batches:
// - block_ids encodes `(seq_id << 16) | sub_block` (seq_id=0 for single sequence).
//   Token q attends to token k iff `(kb >> 16) == (qb >> 16)` AND (`(kb & 0xFFFF) == 0 || (kb & 0xFFFF) == (qb & 0xFFFF)`).
// - seq_starts / seq_ends (optional): per-token [start, end) range of its sequence in the packed batch,
//   allowing each CTA to skip all K/V tiles belonging to other sequences (O(sum L_i^2) instead of O((sum L_i)^2)).
// Grid: (ceil(T / 4), n_q_heads), Block: 128 threads (4 warps = 4 query tokens, 32 lanes x 4 dims = 128).
// SMEM: 2 * 32 * 128 * 2B = 16,384 B (<= 20.8 KiB Blackwell 3-CTA/SM sweet spot).
__global__ void decision_bidir_attn_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ block_ids,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_ends,
    __nv_bfloat16* __restrict__ out,
    int T, int n_q_heads, int n_kv_heads
) {
    constexpr int BK = 32;
    constexpr int D = 128;
    __shared__ __nv_bfloat16 sK[BK][D];
    __shared__ __nv_bfloat16 sV[BK][D];
    __shared__ int32_t sBlk[BK];
    __shared__ int32_t sKStart;
    __shared__ int32_t sKEnd;

    if (threadIdx.x == 0) {
        if (seq_starts && seq_ends) {
            int b0 = blockIdx.x * 4;
            int b1 = min(b0 + 4, T);
            int ks = T;
            int ke = 0;
            for (int p = b0; p < b1; ++p) {
                ks = min(ks, seq_starts[p]);
                ke = max(ke, seq_ends[p]);
            }
            sKStart = (ks < ke) ? ks : 0;
            sKEnd = (ks < ke) ? ke : 0;
        } else {
            sKStart = 0;
            sKEnd = T;
        }
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_pos = blockIdx.x * 4 + wid;
    int hq = blockIdx.y;
    int hkv = hq / (n_q_heads / n_kv_heads);

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t q_blk = 0;
    const float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)
    if (q_pos < T) {
        const __nv_bfloat16* qp = q + ((size_t)q_pos * n_q_heads + hq) * D + lane * 4;
        qv[0] = __bfloat162float(qp[0]) * inv_sqrt_d;
        qv[1] = __bfloat162float(qp[1]) * inv_sqrt_d;
        qv[2] = __bfloat162float(qp[2]) * inv_sqrt_d;
        qv[3] = __bfloat162float(qp[3]) * inv_sqrt_d;
        if (block_ids) q_blk = block_ids[q_pos];
    }

    int32_t q_seq = q_blk >> 16;
    int32_t q_sub = q_blk & 0xFFFF;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_base = sKStart; k_base < sKEnd; k_base += BK) {
        int k_count = min(BK, sKEnd - k_base);
        // Cooperative load of K and V tiles (128 threads, 32*128/8 = 512 uint4 loads -> 4 per thread)
        for (int idx = threadIdx.x; idx < k_count * (D / 8); idx += 128) {
            int r = idx / (D / 8);
            int c8 = idx % (D / 8);
            size_t kv_off = ((size_t)(k_base + r) * n_kv_heads + hkv) * D + c8 * 8;
            *reinterpret_cast<uint4*>(&sK[r][c8 * 8]) = *reinterpret_cast<const uint4*>(k + kv_off);
            *reinterpret_cast<uint4*>(&sV[r][c8 * 8]) = *reinterpret_cast<const uint4*>(v + kv_off);
        }
        if (block_ids && threadIdx.x < k_count) {
            sBlk[threadIdx.x] = block_ids[k_base + threadIdx.x];
        }
        __syncthreads();

        if (q_pos < T) {
            for (int r = 0; r < k_count; ++r) {
                if (block_ids) {
                    int32_t kb = sBlk[r];
                    if ((kb >> 16) != q_seq) continue;
                    int32_t k_sub = kb & 0xFFFF;
                    if (k_sub != 0 && k_sub != q_sub) continue;
                }
                const __nv_bfloat16* kp = &sK[r][lane * 4];
                float dot = qv[0] * __bfloat162float(kp[0])
                          + qv[1] * __bfloat162float(kp[1])
                          + qv[2] * __bfloat162float(kp[2])
                          + qv[3] * __bfloat162float(kp[3]);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

                float new_m = fmaxf(m_max, dot);
                float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_m);
                float p = expf(dot - new_m);
                l_sum = l_sum * alpha + p;
                const __nv_bfloat16* vp = &sV[r][lane * 4];
                acc[0] = acc[0] * alpha + p * __bfloat162float(vp[0]);
                acc[1] = acc[1] * alpha + p * __bfloat162float(vp[1]);
                acc[2] = acc[2] * alpha + p * __bfloat162float(vp[2]);
                acc[3] = acc[3] * alpha + p * __bfloat162float(vp[3]);
                m_max = new_m;
            }
        }
        __syncthreads();
    }

    if (q_pos < T) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* op = out + ((size_t)q_pos * n_q_heads + hq) * D + lane * 4;
        op[0] = __float2bfloat16(acc[0] * inv_l);
        op[1] = __float2bfloat16(acc[1] * inv_l);
        op[2] = __float2bfloat16(acc[2] * inv_l);
        op[3] = __float2bfloat16(acc[3] * inv_l);
    }
}

__global__ void decision_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    __nv_bfloat16* __restrict__ dst,
    int H
) {
    int out_r = blockIdx.x;
    int src_r = row_indices[out_r];
    const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)src_r * H);
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t)out_r * H);
    int n_vec = H >> 3;
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        d[i] = s[i];
    }
}

void launch_decision_embed_bf16(const int32_t* token_ids, const void* embed_weight, void* out, int T, int H) {
    decision_embed_bf16_kernel<<<T, 256, 0, g_stream>>>(token_ids, (const __nv_bfloat16*)embed_weight, (__nv_bfloat16*)out, H);
}

void launch_decision_rmsnorm_bf16(const void* x, const void* weight, void* out, int T, int H, float eps) {
    decision_rmsnorm_bf16_kernel<<<T, 256, 0, g_stream>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, (__nv_bfloat16*)out, H, eps);
}

void launch_decision_rope_llama4_bf16(
    void* q, void* k, const float* cos_table, const float* sin_table, const int32_t* pos_ids,
    int T, int n_q_heads, int n_kv_heads, int head_dim, float llama4_beta, float orig_max_pos
) {
    dim3 grid(T, n_q_heads + n_kv_heads);
    decision_rope_llama4_bf16_kernel<<<grid, head_dim >> 1, 0, g_stream>>>(
        (__nv_bfloat16*)q, (__nv_bfloat16*)k, cos_table, sin_table, pos_ids,
        T, n_q_heads, n_kv_heads, head_dim, llama4_beta, orig_max_pos
    );
}

void launch_decision_bidir_attn_d128_bf16(
    const void* q, const void* k, const void* v,
    const int32_t* block_ids, const int32_t* seq_starts, const int32_t* seq_ends,
    void* out, int T, int n_q_heads, int n_kv_heads
) {
    dim3 grid((T + 3) / 4, n_q_heads);
    decision_bidir_attn_d128_bf16_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
        block_ids, seq_starts, seq_ends, (__nv_bfloat16*)out, T, n_q_heads, n_kv_heads
    );
}

void launch_decision_gather_rows_bf16(const void* src, const int32_t* row_indices, void* dst, int num_rows, int H) {
    decision_gather_rows_bf16_kernel<<<num_rows, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)src, row_indices, (__nv_bfloat16*)dst, H
    );
}

} // extern "C"

// ============================================================================
// Native stochastic speculative sampling + on-device accept reduction.
// Self-contained implementation: 1-warp bitonic sort of top-20 logits, exact
// top-p nucleus + temperature filtering, splitmix64 counter-hash RNG, and the
// exact deterministic-draft sampling rule (draw t ~ p_target; accept draft iff
// t == draft, otherwise emit t as the bonus token). Output is graph-resident:
//   out[0] = accepted draft count k in [0, k_blk - 1]
//   out[1] = bonus token id
//   out[2] = keep = k + 1 (tokens committed to cache including anchor draft[0])
// ============================================================================

__device__ __forceinline__ unsigned long long tortoise_mix_seed(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float tortoise_rand01(unsigned long long s) {
    return (float)((s >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void tortoise_warp_sort32_desc(float& v, int& idx, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, j);
            int oi = __shfl_xor_sync(0xffffffffu, idx, j);
            bool asc = ((lane & k) != 0);
            bool low_half = ((lane & j) == 0);
            bool keep_smaller = (asc == low_half);
            bool i_am_smaller = (v < ov) || (v == ov && idx < oi);
            bool do_swap = keep_smaller ? !i_am_smaller : i_am_smaller;
            if (do_swap) { v = ov; idx = oi; }
        }
    }
}

__device__ void tortoise_sample_sorted20(
    const float* sv, const int* si, float temp, float top_p, float u, int* out_tok
) {
    if (temp <= 1e-5f || !isfinite(sv[0])) {
        *out_tok = si[0];
        return;
    }
    float p[20];
    float sum = 0.0f;
    float max_v = sv[0];
    float inv_t = 1.0f / temp;
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        float pi = isfinite(sv[i]) ? expf((sv[i] - max_v) * inv_t) : 0.0f;
        p[i] = pi;
        sum += pi;
    }
    if (!(sum > 0.0f) || !isfinite(sum)) { *out_tok = si[0]; return; }
    float inv_sum = 1.0f / sum;
    float cum = 0.0f;
    int cut = 20;
    for (int i = 0; i < 20; ++i) {
        float pn = p[i] * inv_sum;
        p[i] = pn;
        cum += pn;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float cs = 0.0f;
    for (int i = 0; i < 20; ++i) {
        if (i < cut) cs += p[i]; else p[i] = 0.0f;
    }
    if (!(cs > 0.0f)) { *out_tok = si[0]; return; }
    float target = u * cs;
    int picked = si[0];
    for (int i = 0; i < cut; ++i) {
        target -= p[i];
        if (target <= 0.0f) { picked = si[i]; break; }
    }
    *out_tok = picked;
}

__global__ void tortoise_stoch_verify_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_vals,
    const int32_t* __restrict__ draft_ids,
    const float* __restrict__ cfg,
    const unsigned long long* __restrict__ seed_ptr,
    const uint32_t* __restrict__ seen_mask,
    int k_blk,
    int32_t* __restrict__ out
) {
    int lane = threadIdx.x;
    __shared__ int s_id[32];
    __shared__ float s_v[32];
    __shared__ int s_sampled[64];
    float temp = cfg[0];
    float top_p = cfg[1];
    float pp = cfg[2];
    unsigned long long base_seed = *seed_ptr;

    for (int r = 0; r < k_blk; ++r) {
        int idx = -1;
        float v = -INFINITY;
        if (lane < 20) {
            idx = topk_ids[r * 20 + lane];
            v = topk_vals[r * 20 + lane];
            if (!isfinite(v)) v = (v > 0.0f) ? (FLT_MAX * 0.25f) : -INFINITY;
            if (pp != 0.0f && idx >= 0) {
                bool pen = (seen_mask != nullptr) && ((seen_mask[idx >> 5] & (1u << (idx & 31))) != 0u);
                if (!pen) {
                    for (int j = 0; j <= r; ++j) {
                        if (draft_ids[j] == idx) { pen = true; break; }
                    }
                }
                if (pen) v -= pp;
            }
        }
        tortoise_warp_sort32_desc(v, idx, lane);
        s_v[lane] = v;
        s_id[lane] = idx;
        __syncthreads();
        if (lane == 0) {
            float u = tortoise_rand01(tortoise_mix_seed(base_seed ^ ((unsigned long long)(r + 1) * 0xd6e8feb86659fd93ULL)));
            int tok = s_id[0];
            tortoise_sample_sorted20(s_v, s_id, temp, top_p, u, &tok);
            s_sampled[r] = tok;
        }
        __syncthreads();
    }

    if (lane == 0) {
        int k = 0;
        int bonus = s_sampled[k_blk - 1];
        for (int i = 0; i < k_blk - 1; ++i) {
            if (s_sampled[i] == draft_ids[i + 1]) {
                k = i + 1;
            } else {
                bonus = s_sampled[i];
                break;
            }
        }
        out[0] = k;
        out[1] = bonus;
        out[2] = k + 1;
        out[3] = 0;
    }
}

__global__ void tortoise_sample_one_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_vals,
    const float* __restrict__ cfg,
    const unsigned long long* __restrict__ seed_ptr,
    const uint32_t* __restrict__ seen_mask,
    int32_t* __restrict__ out
) {
    int lane = threadIdx.x;
    __shared__ int s_id[32];
    __shared__ float s_v[32];
    float pp = cfg[2];
    int idx = -1;
    float v = -INFINITY;
    if (lane < 20) {
        idx = topk_ids[lane];
        v = topk_vals[lane];
        if (!isfinite(v)) v = (v > 0.0f) ? (FLT_MAX * 0.25f) : -INFINITY;
        if (pp != 0.0f && idx >= 0 && seen_mask != nullptr) {
            if ((seen_mask[idx >> 5] & (1u << (idx & 31))) != 0u) v -= pp;
        }
    }
    tortoise_warp_sort32_desc(v, idx, lane);
    s_v[lane] = v;
    s_id[lane] = idx;
    __syncthreads();
    if (lane == 0) {
        float u = tortoise_rand01(tortoise_mix_seed(*seed_ptr));
        int tok = s_id[0];
        tortoise_sample_sorted20(s_v, s_id, cfg[0], cfg[1], u, &tok);
        out[0] = tok;
    }
}

// ============================================================================
// Persistent Blackwell sm_120a/sm_121a kind::mxf4nvf4 Grouped Prefill MoE
// (H=2048, moe_inter=512, E=256) + Fused GDN rmsnorm_gated_sigmoid -> NVFP4
// ============================================================================

__device__ __forceinline__ void qwen4_cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void qwen4_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template<int N> __device__ __forceinline__ void qwen4_cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void qwen4_mma_m16n8k64_nvf4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
}

__device__ __forceinline__ uint8_t qwen4_cvt_f32x2_to_e2m1x2(float a, float b) {
    uint16_t r;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; mov.b16 %0, {t, t}; }\n"
        : "=h"(r) : "f"(a), "f"(b));
    return (uint8_t)(r & 0xFFu);
}

__global__ void qwen4_moe_build_tiles_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ tile_e,
    int32_t* __restrict__ tile_m0,
    int32_t* __restrict__ d_group_off,
    int32_t* __restrict__ d_work_ctr,
    int E, int bm
) {
    if (threadIdx.x != 0) return;
    int cur = 0;
    int g_sz = E / 16;
    for (int e = 0; e < E; ++e) {
        if ((e % g_sz) == 0) d_group_off[e / g_sz] = cur;
        int c = counts[e];
        for (int m0 = 0; m0 < c; m0 += bm) {
            tile_e[cur] = e;
            tile_m0[cur] = m0;
            cur++;
        }
    }
    d_group_off[16] = cur;
    for (int i = 0; i < 32; ++i) d_work_ctr[i] = 0;
}

template<int BM, int BN, int THREADS, int WARP_M_TILES>
__global__ void __launch_bounds__(THREADS, 2) qwen4_moe_w1_silu_nvf4_kernel(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ d_group_off,
    int32_t* __restrict__ d_work_ctr,
    int g_start, int g_end,
    const uint8_t* __restrict__ w_gu_all,
    const uint8_t* __restrict__ s_gu_all,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    uint8_t* __restrict__ inter_fp4,
    uint8_t* __restrict__ inter_sc
) {
    constexpr int N_TILES = 8; // 512 / 64 = 8 gate+up N-tiles
    int t_start = d_group_off[g_start];
    int t_end = d_group_off[g_end];
    int total_work = (t_end - t_start) * N_TILES;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int wm = wid >> 2;
    int wn = wid & 3;

    __shared__ __align__(16) uint8_t s_A[2][BM][64];
    __shared__ __align__(16) uint8_t s_B[2][BN][64];
    __shared__ __align__(16) uint8_t s_Asc[2][BM][8];
    __shared__ __align__(16) uint8_t s_Bsc[2][BN][8];
    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_work;

    const int ldm_a_r = lane & 15;
    const int ldm_a_c16_off = (lane >> 4) & 1;
    const int ldm_b_r = lane & 7;
    const int ldm_b_c16_off = (lane >> 3) & 1;

    while (true) {
        if (tid == 0) s_work = atomicAdd(d_work_ctr, 1);
        __syncthreads();
        int work = s_work;
        if (work >= total_work) break;
        int tile_idx = t_start + (work >> 3);
        int c_tile = work & 7;
        int c0 = c_tile * 64;
        int e = tile_e[tile_idx];
        int m0 = tile_m0[tile_idx];
        int cnt = counts[e];
        int m_cur = cnt - m0;
        if (m_cur > BM) m_cur = BM;
        int off = offsets[e];

        if (tid < BM) {
            s_tok[tid] = (tid < m_cur) ? sorted_tok[off + m0 + tid] : 0;
        }
        __syncthreads();

        const uint8_t* w_g = w_gu_all + (size_t)e * 1024 * 1024 + (size_t)c0 * 1024;
        const uint8_t* w_u = w_gu_all + (size_t)e * 1024 * 1024 + (size_t)(512 + c0) * 1024;
        const uint8_t* sc_g = s_gu_all + (size_t)e * 1024 * 128 + (size_t)c0 * 128;
        const uint8_t* sc_u = s_gu_all + (size_t)e * 1024 * 128 + (size_t)(512 + c0) * 128;

        auto load_stage_async = [&](int st, int k_it) {
            int k_byte0 = k_it * 64;
            int kb0 = k_it * 8;
            #pragma unroll
            for (int idx = tid; idx < BM * 4; idx += THREADS) {
                int r = idx >> 2;
                int c16 = idx & 3;
                int swz_c16 = c16 ^ ((r >> 1) & 3);
                const void* src = (r < m_cur) ? (const void*)(x_fp4 + (size_t)s_tok[r] * 1024 + k_byte0 + c16 * 16) : (const void*)x_fp4;
                qwen4_cp_async_cg_16(&s_A[st][r][swz_c16 * 16], src, r < m_cur);
            }
            #pragma unroll
            for (int idx = tid; idx < BN * 4; idx += THREADS) {
                int r = idx >> 2;
                int c16 = idx & 3;
                int swz_c16 = c16 ^ ((r >> 1) & 3);
                const uint8_t* base_w = (r < 64) ? (w_g + (size_t)r * 1024) : (w_u + (size_t)(r - 64) * 1024);
                qwen4_cp_async_cg_16(&s_B[st][r][swz_c16 * 16], base_w + k_byte0 + c16 * 16, true);
            }
            qwen4_cp_async_commit();
            if (tid < BM) {
                *reinterpret_cast<uint2*>(&s_Asc[st][tid][0]) = (tid < m_cur)
                    ? *reinterpret_cast<const uint2*>(x_sc + (size_t)s_tok[tid] * 128 + kb0)
                    : make_uint2(0, 0);
            }
            if (tid < BN) {
                const uint8_t* base_s = (tid < 64) ? (sc_g + (size_t)tid * 128) : (sc_u + (size_t)(tid - 64) * 128);
                *reinterpret_cast<uint2*>(&s_Bsc[st][tid][0]) = *reinterpret_cast<const uint2*>(base_s + kb0);
            }
        };

        float acc[WARP_M_TILES][4][4];
        #pragma unroll
        for (int mi = 0; mi < WARP_M_TILES; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

        load_stage_async(0, 0);
        qwen4_cp_async_wait<0>();
        __syncthreads();

        for (int k_it = 0; k_it < 16; ++k_it) {
            int cur = k_it & 1;
            int nxt = cur ^ 1;
            if (k_it + 1 < 16) load_stage_async(nxt, k_it + 1);

            if (wm * (16 * WARP_M_TILES) < m_cur) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    uint32_t sfa[WARP_M_TILES];
                    #pragma unroll
                    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                        int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                        sfa[mi] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0][b * 4])
                                : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0 + 8][b * 4]) : 0u);
                    }
                    uint32_t b0[4], b1[4], sfb[4];
                    int c16_b = b * 2 + ldm_b_c16_off;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        int bn_ld = wn * 32 + nj * 8 + ldm_b_r;
                        int swz_b = c16_b ^ ((bn_ld >> 1) & 3);
                        uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_B[cur][bn_ld][swz_b << 4]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0[nj]), "=r"(b1[nj]) : "r"(baddr));
                        int bn_sc = wn * 32 + nj * 8 + groupID;
                        sfb[nj] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Bsc[cur][bn_sc][b * 4]) : 0u;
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
                            qwen4_mma_m16n8k64_nvf4(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                                    a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                        }
                    }
                }
            }
            if (k_it + 1 < 16) qwen4_cp_async_wait<0>();
            __syncthreads();
        }

        float (*s_out)[128] = reinterpret_cast<float (*)[128]>(&s_A[0][0][0]);
        float sc_g_val = s2_gate[e] * NVFP4_ACT_S2;
        float sc_u_val = s2_up[e] * NVFP4_ACT_S2;
        constexpr float inv_6_s2 = 1.0f / (6.0f * NVFP4_ACT_S2);
        for (int p = 0; p < 2; ++p) {
            if (wm == p) {
                float sc_w = (wn < 2) ? sc_g_val : sc_u_val;
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int r0 = mi * 16 + groupID;
                    int r1 = r0 + 8;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        int col = wn * 32 + nj * 8 + tid_g * 2;
                        s_out[r0][col + 0] = acc[mi][nj][0] * sc_w;
                        s_out[r0][col + 1] = acc[mi][nj][1] * sc_w;
                        s_out[r1][col + 0] = acc[mi][nj][2] * sc_w;
                        s_out[r1][col + 1] = acc[mi][nj][3] * sc_w;
                    }
                }
            }
            __syncthreads();
            int lr = tid >> 2;
            int blk = tid & 3;
            int m_row = p * 64 + lr;
            if (m_row < m_cur) {
                float vals[16];
                float bmax = 0.0f;
                int col0 = blk * 16;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float g = s_out[lr][col0 + j];
                    float u = s_out[lr][64 + col0 + j];
                    float y = (g / (1.0f + __expf(-g))) * u;
                    vals[j] = y;
                    bmax = fmaxf(bmax, fabsf(y));
                }
                float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
                __nv_fp8_e4m3 qsc(raw_sc);
                float eff_sc = (float)qsc * NVFP4_ACT_S2;
                float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
                uint8_t out_b[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    out_b[j] = qwen4_cvt_f32x2_to_e2m1x2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc);
                }
                size_t dst_row = (size_t)(off + m0 + m_row);
                inter_sc[dst_row * 32 + c_tile * 4 + blk] = qsc.__x;
                *reinterpret_cast<uint2*>(inter_fp4 + dst_row * 256 + (c_tile * 4 + blk) * 8) = *reinterpret_cast<const uint2*>(out_b);
            }
            __syncthreads();
        }
    }
}

template<int BM, int BN, int THREADS, int WARP_M_TILES, bool DIRECT_REDUCE = false>
__global__ void __launch_bounds__(THREADS, 2) qwen4_moe_w2_nvf4_kernel(
    const uint8_t* __restrict__ inter_fp4,
    const uint8_t* __restrict__ inter_sc,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pad_offsets,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ d_group_off,
    int32_t* __restrict__ d_work_ctr,
    int g_start, int g_end,
    const uint8_t* __restrict__ w_down_all,
    const uint8_t* __restrict__ s_down_all,
    __nv_bfloat16* __restrict__ out_buf,
    const int32_t* __restrict__ sorted_tok = nullptr,
    const float*   __restrict__ sorted_w = nullptr,
    const float*   __restrict__ s2_down = nullptr
) {
    constexpr int N_TILES = 16; // 2048 / 128 = 16 output N-tiles
    int t_start = d_group_off[g_start];
    int t_end = d_group_off[g_end];
    int total_work = (t_end - t_start) * N_TILES;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int wm = wid >> 2;
    int wn = wid & 3;

    __shared__ __align__(16) uint8_t s_A[2][BM][64];
    __shared__ __align__(16) uint8_t s_B[2][BN][64];
    __shared__ __align__(16) uint8_t s_Asc[2][BM][8];
    __shared__ __align__(16) uint8_t s_Bsc[2][BN][8];
    __shared__ int32_t s_tok[BM];
    __shared__ float s_wt[BM];
    __shared__ int32_t s_work;

    const int ldm_a_r = lane & 15;
    const int ldm_a_c16_off = (lane >> 4) & 1;
    const int ldm_b_r = lane & 7;
    const int ldm_b_c16_off = (lane >> 3) & 1;

    while (true) {
        if (tid == 0) s_work = atomicAdd(d_work_ctr, 1);
        __syncthreads();
        int work = s_work;
        if (work >= total_work) break;
        int tile_idx = t_start + (work >> 4);
        int n_tile = work & 15;
        int n0 = n_tile * BN;
        int e = tile_e[tile_idx];
        int m0 = tile_m0[tile_idx];
        int cnt = counts[e];
        int m_cur = cnt - m0;
        if (m_cur > BM) m_cur = BM;
        int off = offsets[e];
        int pad_off = DIRECT_REDUCE ? 0 : pad_offsets[e];
        if constexpr (DIRECT_REDUCE) {
            float sc_e = s2_down[e] * NVFP4_ACT_S2;
            if (tid < BM) {
                s_tok[tid] = (tid < m_cur) ? sorted_tok[off + m0 + tid] : 0;
                s_wt[tid] = (tid < m_cur) ? (sorted_w[off + m0 + tid] * sc_e) : 0.0f;
            }
            __syncthreads();
        }

        const uint8_t* wd_e = w_down_all + (size_t)e * 2048 * 256 + (size_t)n0 * 256;
        const uint8_t* sd_e = s_down_all + (size_t)e * 2048 * 32 + (size_t)n0 * 32;

        auto load_stage_async = [&](int st, int k_it) {
            int k_byte0 = k_it * 64;
            int kb0 = k_it * 8;
            #pragma unroll
            for (int idx = tid; idx < BM * 4; idx += THREADS) {
                int r = idx >> 2;
                int c16 = idx & 3;
                int swz_c16 = c16 ^ ((r >> 1) & 3);
                const void* src = (r < m_cur) ? (const void*)(inter_fp4 + (size_t)(off + m0 + r) * 256 + k_byte0 + c16 * 16) : (const void*)inter_fp4;
                qwen4_cp_async_cg_16(&s_A[st][r][swz_c16 * 16], src, r < m_cur);
            }
            #pragma unroll
            for (int idx = tid; idx < BN * 4; idx += THREADS) {
                int r = idx >> 2;
                int c16 = idx & 3;
                int swz_c16 = c16 ^ ((r >> 1) & 3);
                qwen4_cp_async_cg_16(&s_B[st][r][swz_c16 * 16], wd_e + (size_t)r * 256 + k_byte0 + c16 * 16, true);
            }
            qwen4_cp_async_commit();
            if (tid < BM) {
                *reinterpret_cast<uint2*>(&s_Asc[st][tid][0]) = (tid < m_cur)
                    ? *reinterpret_cast<const uint2*>(inter_sc + (size_t)(off + m0 + tid) * 32 + kb0)
                    : make_uint2(0, 0);
            }
            if (tid < BN) {
                *reinterpret_cast<uint2*>(&s_Bsc[st][tid][0]) = *reinterpret_cast<const uint2*>(sd_e + (size_t)tid * 32 + kb0);
            }
        };

        float acc[WARP_M_TILES][4][4];
        #pragma unroll
        for (int mi = 0; mi < WARP_M_TILES; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.0f;

        load_stage_async(0, 0);
        qwen4_cp_async_wait<0>();
        __syncthreads();

        for (int k_it = 0; k_it < 4; ++k_it) {
            int cur = k_it & 1;
            int nxt = cur ^ 1;
            if (k_it + 1 < 4) load_stage_async(nxt, k_it + 1);

            if (wm * (16 * WARP_M_TILES) < m_cur) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    uint32_t sfa[WARP_M_TILES];
                    #pragma unroll
                    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                        int ar0 = wm * (16 * WARP_M_TILES) + mi * 16 + groupID;
                        sfa[mi] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0][b * 4])
                                : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_Asc[cur][ar0 + 8][b * 4]) : 0u);
                    }
                    uint32_t b0[4], b1[4], sfb[4];
                    int c16_b = b * 2 + ldm_b_c16_off;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        int bn_ld = wn * 32 + nj * 8 + ldm_b_r;
                        int swz_b = c16_b ^ ((bn_ld >> 1) & 3);
                        uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_B[cur][bn_ld][swz_b << 4]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0[nj]), "=r"(b1[nj]) : "r"(baddr));
                        int bn_sc = wn * 32 + nj * 8 + groupID;
                        sfb[nj] = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Bsc[cur][bn_sc][b * 4]) : 0u;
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
                            qwen4_mma_m16n8k64_nvf4(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                                    a0, a1, a2, a3, b0[nj], b1[nj], sfa[mi], sfb[nj]);
                        }
                    }
                }
            }
            if (k_it + 1 < 4) qwen4_cp_async_wait<0>();
            __syncthreads();
        }

        __nv_bfloat16 (*s_out)[BN] = reinterpret_cast<__nv_bfloat16 (*)[BN]>(&s_A[0][0][0]);
        for (int p = 0; p < 2; ++p) {
            int m_base = p * 64;
            if (wm == p) {
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    int r0 = mi * 16 + groupID;
                    int r1 = r0 + 8;
                    float w0 = DIRECT_REDUCE ? s_wt[m_base + r0] : 1.0f;
                    float w1 = DIRECT_REDUCE ? s_wt[m_base + r1] : 1.0f;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        int col = wn * 32 + nj * 8 + tid_g * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r0][col]) = __floats2bfloat162_rn(acc[mi][nj][0] * w0, acc[mi][nj][1] * w0);
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r1][col]) = __floats2bfloat162_rn(acc[mi][nj][2] * w1, acc[mi][nj][3] * w1);
                    }
                }
            }
            __syncthreads();
            int m_rows = m_cur - m_base;
            if (m_rows > 64) m_rows = 64;
            if (m_rows > 0) {
                if constexpr (DIRECT_REDUCE) {
                    int total_v = m_rows * (BN / 2); // 64 bf16x2 pairs per row = coalesced 256B!
                    for (int idx = tid; idx < total_v; idx += THREADS) {
                        int lr = idx >> 6;
                        int vc = idx & 63;
                        int tok = s_tok[m_base + lr];
                        __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&s_out[lr][vc * 2]);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(out_buf + (size_t)tok * 2048 + n0 + vc * 2), v2);
                    }
                } else {
                    int total_v = m_rows * (BN / 8);
                    for (int idx = tid; idx < total_v; idx += THREADS) {
                        int lr = idx >> 4;
                        int vc = idx & 15;
                        *reinterpret_cast<uint4*>(out_buf + (size_t)(pad_off + m0 + m_base + lr) * 2048 + n0 + vc * 8) =
                            *reinterpret_cast<const uint4*>(&s_out[lr][vc * 8]);
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Fused rmsnorm_gated_sigmoid -> NVFP4 swizzled for GDN out_proj (head_dim=128, num_heads=32 or 48)
// Grid: (num_heads / 16, T), Block: 128 threads (16 heads per block, 8 threads/head = 16 elems each, 4 full warps!)
__global__ void rmsnorm_gated_sigmoid_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, num_heads * 128]
    const __nv_bfloat16* __restrict__ z,      // [T, num_heads * 128]
    const __nv_bfloat16* __restrict__ weight, // [128]
    uint8_t* __restrict__ dst_fp4,            // [T, num_heads * 64]
    uint8_t* __restrict__ dst_scale_swz,      // swizzled UE4M3 for [T, num_heads * 8]
    int num_heads, float eps
) {
    int h = blockIdx.x * 16 + (threadIdx.x >> 3);
    int t = blockIdx.y;
    int b = threadIdx.x & 7; // 0..7 (each handles 16 contiguous elements!)
    if (h >= num_heads) return;
    int col_base = h * 128 + b * 16;
    size_t row_off = (size_t)t * (num_heads * 128) + col_base;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + row_off);
    const uint4* z4 = reinterpret_cast<const uint4*>(z + row_off);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + b * 16);
    uint4 xv0 = x4[0], xv1 = x4[1];
    uint4 zv0 = z4[0], zv1 = z4[1];
    uint4 wv0 = w4[0], wv1 = w4[1];

    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    const __nv_bfloat162* zb0 = reinterpret_cast<const __nv_bfloat162*>(&zv0);
    const __nv_bfloat162* zb1 = reinterpret_cast<const __nv_bfloat162*>(&zv1);
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);

    float vals[16];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(xb0[j]);
        vals[j * 2 + 0] = fx.x; vals[j * 2 + 1] = fx.y;
        sum_sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sum_sq));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(xb1[j]);
        vals[8 + j * 2 + 0] = fx.x; vals[8 + j * 2 + 1] = fx.y;
        sum_sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sum_sq));
    }
    // 8-thread sub-warp shuffle reduction (all 32 lanes participate cleanly!)
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 4);
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 2);
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1);
    float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(wb0[j]);
        float2 fz = __bfloat1622float2(zb0[j]);
        float n0 = __bfloat162float(__float2bfloat16(vals[j * 2 + 0] * inv_rms));
        float n1 = __bfloat162float(__float2bfloat16(vals[j * 2 + 1] * inv_rms));
        float y0 = n0 * fw.x * (1.0f / (1.0f + __expf(-fz.x)));
        float y1 = n1 * fw.y * (1.0f / (1.0f + __expf(-fz.y)));
        vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(wb1[j]);
        float2 fz = __bfloat1622float2(zb1[j]);
        float n0 = __bfloat162float(__float2bfloat16(vals[8 + j * 2 + 0] * inv_rms));
        float n1 = __bfloat162float(__float2bfloat16(vals[8 + j * 2 + 1] * inv_rms));
        float y0 = n0 * fw.x * (1.0f / (1.0f + __expf(-fz.x)));
        float y1 = n1 * fw.y * (1.0f / (1.0f + __expf(-fz.y)));
        vals[8 + j * 2 + 0] = y0; vals[8 + j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }

    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
    __nv_fp8_e4m3 qsc(raw_sc);
    int b_global = h * 8 + b;
    int num_k_tiles = (num_heads * 8) >> 2;
    dst_scale_swz[swizzle_ue4m3_idx(t, b_global, num_k_tiles)] = qsc.__x;
    float eff_sc = (float)qsc * s2;
    float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    uint8_t out_b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_b[j] = qwen4_cvt_f32x2_to_e2m1x2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc);
    }
    uint2* drow = reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * (num_heads * 64));
    drow[b_global] = *reinterpret_cast<const uint2*>(out_b);
}

// Fused scale_rows + hc_scale_silu + quantize_nvfp4_swizzled for hc_mid [T, 256]
// Grid: (T + 7) / 8, Block: 128 threads (8 tokens x 16 blocks of 16 = 128 threads!)
__global__ void scale_rows_hc_silu_to_nvfp4_swizzled_k256_kernel(
    const __nv_bfloat16* __restrict__ src,     // [T, 256]
    const float* __restrict__ col_scale,       // [256]
    uint8_t* __restrict__ dst_fp4,             // [T, 128]
    uint8_t* __restrict__ dst_scale_swz,       // swizzled UE4M3 for [T, 16] (num_k_tiles=4)
    int T, float inv_hc
) {
    int t = blockIdx.x * 8 + (threadIdx.x >> 4);
    int blk = threadIdx.x & 15; // 0..15 (16 elems each)
    if (t >= T) return;
    int c0 = blk * 16;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)t * 256 + c0);
    uint4 sv0 = s4[0], sv1 = s4[1];
    const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
    const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
    const float* cs = col_scale + c0;
    float mult = NVFP4_ACT_S2 * inv_hc;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(sb0[j]);
        float v0 = fx.x * cs[j * 2 + 0] * mult;
        float v1 = fx.y * cs[j * 2 + 1] * mult;
        float y0 = v0 / (1.0f + __expf(-v0));
        float y1 = v1 / (1.0f + __expf(-v1));
        vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(sb1[j]);
        float v0 = fx.x * cs[8 + j * 2 + 0] * mult;
        float v1 = fx.y * cs[8 + j * 2 + 1] * mult;
        float y0 = v0 / (1.0f + __expf(-v0));
        float y1 = v1 / (1.0f + __expf(-v1));
        vals[8 + j * 2 + 0] = y0; vals[8 + j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
    __nv_fp8_e4m3 qsc(raw_sc);
    dst_scale_swz[swizzle_ue4m3_idx(t, blk, 4)] = qsc.__x;
    float eff_sc = (float)qsc * s2;
    float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    uint8_t out_b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_b[j] = qwen4_cvt_f32x2_to_e2m1x2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc);
    }
    *reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * 128 + blk * 8) = *reinterpret_cast<const uint2*>(out_b);
}

// Fused scale_rows(gate) + scale_rows(up) + silu(g)*u + quantize_nvfp4_swizzled for shared expert [T, K]
// Grid: (T + 3) / 4, Block: 128 threads (4 tokens x 32 blocks of 16 for K=512; loops for larger K)
__global__ void silu_mul_scaled_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ gate,    // [T, K]
    const __nv_bfloat16* __restrict__ up,      // [T, K]
    const float* __restrict__ g_col_scale,     // [K]
    const float* __restrict__ u_col_scale,     // [K]
    uint8_t* __restrict__ dst_fp4,             // [T, K/2]
    uint8_t* __restrict__ dst_scale_swz,       // swizzled UE4M3 for [T, K/16]
    int T, int K
) {
    int num_blks = K >> 4;
    int num_k_tiles = num_blks >> 2;
    int t = blockIdx.x;
    if (t >= T) return;
    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    for (int blk = threadIdx.x; blk < num_blks; blk += blockDim.x) {
        int c0 = blk * 16;
        const uint4* g4 = reinterpret_cast<const uint4*>(gate + (size_t)t * K + c0);
        const uint4* u4 = reinterpret_cast<const uint4*>(up + (size_t)t * K + c0);
        uint4 gv0 = g4[0], gv1 = g4[1];
        uint4 uv0 = u4[0], uv1 = u4[1];
        const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&gv0);
        const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&gv1);
        const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&uv0);
        const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&uv1);
        const float* gcs = g_col_scale + c0;
        const float* ucs = u_col_scale + c0;
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(gb0[j]);
            float2 fu = __bfloat1622float2(ub0[j]);
            float g0 = fg.x * gcs[j * 2 + 0] * s2;
            float g1 = fg.y * gcs[j * 2 + 1] * s2;
            float u0 = fu.x * ucs[j * 2 + 0] * s2;
            float u1 = fu.y * ucs[j * 2 + 1] * s2;
            float y0 = (g0 / (1.0f + __expf(-g0))) * u0;
            float y1 = (g1 / (1.0f + __expf(-g1))) * u1;
            vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
            bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(gb1[j]);
            float2 fu = __bfloat1622float2(ub1[j]);
            float g0 = fg.x * gcs[8 + j * 2 + 0] * s2;
            float g1 = fg.y * gcs[8 + j * 2 + 1] * s2;
            float u0 = fu.x * ucs[8 + j * 2 + 0] * s2;
            float u1 = fu.y * ucs[8 + j * 2 + 1] * s2;
            float y0 = (g0 / (1.0f + __expf(-g0))) * u0;
            float y1 = (g1 / (1.0f + __expf(-g1))) * u1;
            vals[8 + j * 2 + 0] = y0; vals[8 + j * 2 + 1] = y1;
            bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
        __nv_fp8_e4m3 qsc(raw_sc);
        dst_scale_swz[swizzle_ue4m3_idx(t, blk, num_k_tiles)] = qsc.__x;
        float eff_sc = (float)qsc * s2;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_b[j] = qwen4_cvt_f32x2_to_e2m1x2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc);
        }
        *reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * (K >> 1) + blk * 8) = *reinterpret_cast<const uint2*>(out_b);
    }
}

extern "C" {

void launch_qwen4_moe_prefill_nvf4(
    const uint8_t* x_fp4, const uint8_t* x_sc,
    const int32_t* sorted_tok, const int32_t* route_scratch,
    const uint8_t* w_gu_all, const uint8_t* s_gu_all,
    const float* s2_gate, const float* s2_up,
    const uint8_t* w_down_all, const uint8_t* s_down_all,
    uint8_t* inter_fp4, uint8_t* inter_sc,
    int32_t* tile_scratch, void* moe_ed_all,
    int T, int E, int top_k
) {
    const int32_t* counts = route_scratch;
    const int32_t* offsets = route_scratch + E;
    const int32_t* pad_offsets = route_scratch + 2 * E;
    int max_tiles = E + (T * top_k) / 128 + 16;
    int32_t* tile_e = tile_scratch;
    int32_t* tile_m0 = tile_e + max_tiles;
    int32_t* d_grp_off = tile_m0 + max_tiles;
    int32_t* d_work_ctr = d_grp_off + 20;

    qwen4_moe_build_tiles_kernel<<<1, 1, 0, g_stream>>>(counts, tile_e, tile_m0, d_grp_off, d_work_ctr, E, 128);
    // 96 persistent work-stealing CTAs (2 CTAs/SM x 48 SMs): zero tail-wave stalls + contiguous L2 A-tile sharing!
    int g_step = 4;
    int gi = 0;
    for (int g = 0; g < 16; g += g_step, ++gi) {
        int ge = (g + g_step < 16) ? (g + g_step) : 16;
        qwen4_moe_w1_silu_nvf4_kernel<128, 128, 256, 4><<<96, 256, 0, g_stream>>>(
            x_fp4, x_sc, sorted_tok, counts, offsets, tile_e, tile_m0, d_grp_off, d_work_ctr + gi * 2, g, ge,
            w_gu_all, s_gu_all, s2_gate, s2_up, inter_fp4, inter_sc
        );
        qwen4_moe_w2_nvf4_kernel<128, 128, 256, 4, false><<<96, 256, 0, g_stream>>>(
            inter_fp4, inter_sc, counts, offsets, pad_offsets, tile_e, tile_m0, d_grp_off, d_work_ctr + gi * 2 + 1, g, ge,
            w_down_all, s_down_all, (__nv_bfloat16*)moe_ed_all
        );
    }
}

void launch_qwen4_moe_prefill_nvf4_direct(
    const uint8_t* x_fp4, const uint8_t* x_sc,
    const int32_t* sorted_tok, const float* sorted_w, const int32_t* route_scratch,
    const uint8_t* w_gu_all, const uint8_t* s_gu_all,
    const float* s2_gate, const float* s2_up,
    const uint8_t* w_down_all, const uint8_t* s_down_all, const float* s2_down,
    uint8_t* inter_fp4, uint8_t* inter_sc,
    int32_t* tile_scratch, void* block_out,
    int T, int E, int top_k
) {
    const int32_t* counts = route_scratch;
    const int32_t* offsets = route_scratch + E;
    const int32_t* pad_offsets = route_scratch + 2 * E;
    int max_tiles = E + (T * top_k) / 128 + 16;
    int32_t* tile_e = tile_scratch;
    int32_t* tile_m0 = tile_e + max_tiles;
    int32_t* d_grp_off = tile_m0 + max_tiles;
    int32_t* d_work_ctr = d_grp_off + 20;

    cudaMemsetAsync(block_out, 0, (size_t)T * 2048 * sizeof(__nv_bfloat16), g_stream);
    qwen4_moe_build_tiles_kernel<<<1, 1, 0, g_stream>>>(counts, tile_e, tile_m0, d_grp_off, d_work_ctr, E, 128);
    int g_step = 4;
    int gi = 0;
    for (int g = 0; g < 16; g += g_step, ++gi) {
        int ge = (g + g_step < 16) ? (g + g_step) : 16;
        qwen4_moe_w1_silu_nvf4_kernel<128, 128, 256, 4><<<96, 256, 0, g_stream>>>(
            x_fp4, x_sc, sorted_tok, counts, offsets, tile_e, tile_m0, d_grp_off, d_work_ctr + gi * 2, g, ge,
            w_gu_all, s_gu_all, s2_gate, s2_up, inter_fp4, inter_sc
        );
        qwen4_moe_w2_nvf4_kernel<128, 128, 256, 4, true><<<96, 256, 0, g_stream>>>(
            inter_fp4, inter_sc, counts, offsets, pad_offsets, tile_e, tile_m0, d_grp_off, d_work_ctr + gi * 2 + 1, g, ge,
            w_down_all, s_down_all, (__nv_bfloat16*)block_out, sorted_tok, sorted_w, s2_down
        );
    }
}

void launch_rmsnorm_gated_sigmoid_to_nvfp4_swizzled(
    const void* x, const void* z, const void* weight,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled,
    int T, int num_heads, float eps
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * 128 * (size_t)(num_heads * 8);
        cudaMemsetAsync(dst_scale_swizzled, 0, swz_bytes, g_stream);
    }
    dim3 grid((num_heads + 15) / 16, T);
    rmsnorm_gated_sigmoid_to_nvfp4_swizzled_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)weight,
        dst_fp4, dst_scale_swizzled, num_heads, eps
    );
}

void launch_scale_rows_hc_silu_to_nvfp4_swizzled_k256(
    const void* src, const float* col_scale,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled,
    int T, float inv_hc
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * 128 * 16;
        cudaMemsetAsync(dst_scale_swizzled, 0, swz_bytes, g_stream);
    }
    scale_rows_hc_silu_to_nvfp4_swizzled_k256_kernel<<<(T + 7) / 8, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)src, col_scale, dst_fp4, dst_scale_swizzled, T, inv_hc
    );
}

void launch_silu_mul_scaled_to_nvfp4_swizzled(
    const void* gate, const void* up,
    const float* g_col_scale, const float* u_col_scale,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled,
    int T, int K
) {
    int num_blks = K >> 4;
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * 128 * (size_t)num_blks;
        cudaMemsetAsync(dst_scale_swizzled, 0, swz_bytes, g_stream);
    }
    int threads = (num_blks < 256) ? num_blks : 256;
    if (threads < 32) threads = 32;
    silu_mul_scaled_to_nvfp4_swizzled_kernel<<<T, threads, 0, g_stream>>>(
        (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up,
        g_col_scale, u_col_scale, dst_fp4, dst_scale_swizzled, T, K
    );
}

void launch_tortoise_stoch_verify(
    const int32_t* topk_ids, const float* topk_vals, const int32_t* draft_ids,
    const float* cfg, const unsigned long long* seed, const uint32_t* seen_mask,
    int k_blk, int32_t* out
) {
    tortoise_stoch_verify_kernel<<<1, 32, 0, g_stream>>>(
        topk_ids, topk_vals, draft_ids, cfg, seed, seen_mask, k_blk, out
    );
}

void launch_tortoise_sample_one(
    const int32_t* topk_ids, const float* topk_vals,
    const float* cfg, const unsigned long long* seed, const uint32_t* seen_mask,
    int32_t* out
) {
    tortoise_sample_one_kernel<<<1, 32, 0, g_stream>>>(
        topk_ids, topk_vals, cfg, seed, seen_mask, out
    );
}

} // extern "C"

// ============================================================================
// Qwen4 Dual-Prefill Kernels (L2-Chunked Fused FP8 TC HC, MXFP8 GDN/Shared, Fused Conv1D+WY)
// ============================================================================

template<bool DO_INJECT, int H_CONST>
__global__ void __launch_bounds__(4 * (H_CONST / 16), 1) hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_kernel(
    __nv_bfloat16* __restrict__ hyper,       // [T, 4*H_CONST]
    const __nv_bfloat16* __restrict__ block_out, // [T, H_CONST] (if DO_INJECT)
    const __nv_bfloat16* __restrict__ inj_pre,   // [T, 4]    (if DO_INJECT)
    const __nv_bfloat16* __restrict__ norm_w,    // [4*H_CONST]
    const __nv_bfloat16* __restrict__ inj_w,     // [4, 4*H_CONST] optional next block_inject_weight
    __nv_bfloat16* __restrict__ inj_out,         // [T, 4]    optional next hc_inj_pre (may alias inj_pre!)
    __nv_bfloat16* __restrict__ out_bf16,    // [T, 4*H_CONST]
    uint8_t* __restrict__ dst_fp8,           // [T, 4*H_CONST]
    float* __restrict__ dst_scale,           // [T]
    int T, float eps
) {
    constexpr int HC_DIM = 4 * H_CONST;
    constexpr int TPB_G = H_CONST / 16;   // 128 for H=2048, 160 for H=2560
    constexpr int WARPS_G = TPB_G / 32;   // 4 for H=2048, 5 for H=2560
    constexpr int TOT_WARPS = 4 * WARPS_G; // 16 for H=2048, 20 for H=2560

    const int tid = threadIdx.x;
    const int g = tid / TPB_G;      // 0..3
    const int b_loc = tid - g * TPB_G;
    const int wid_g = b_loc >> 5;   // 0..WARPS_G-1
    const int wid = tid >> 5;       // 0..TOT_WARPS-1
    const int lane = tid & 31;
    const int c0 = b_loc << 4;
    const size_t g_off = (size_t)g * H_CONST + c0;

    const int t0 = blockIdx.x * 4;
    const int t_end = min(t0 + 4, T);

    // Preload norm_w and inj_w[0..3] ONCE per 4 tokens -> 4x less L2 weight traffic!
    const uint4 w0 = *reinterpret_cast<const uint4*>(norm_w + g_off);
    const uint4 w1 = *reinterpret_cast<const uint4*>(norm_w + g_off + 8);
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    uint4 iw0_arr[4], iw1_arr[4];
    if (inj_w != nullptr) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            iw0_arr[c] = *reinterpret_cast<const uint4*>(inj_w + (size_t)c * HC_DIM + g_off);
            iw1_arr[c] = *reinterpret_cast<const uint4*>(inj_w + (size_t)c * HC_DIM + g_off + 8);
        }
    }

    __shared__ float s_sq[4][WARPS_G];
    __shared__ float s_max[TOT_WARPS];
    __shared__ float s_inj[4][TOT_WARPS];

    for (int t = t0; t < t_end; ++t) {
        const size_t row_off = (size_t)t * HC_DIM + g_off;
        uint4 h0 = ldcs_u4(hyper + row_off);
        uint4 h1 = ldcs_u4(hyper + row_off + 8);
        const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&h1);

        float xf[16];
        if constexpr (DO_INJECT) {
            float ip = __bfloat162float(inj_pre[(size_t)t * 4 + g]) * 0.25f;
            float inj_s = 2.0f / (1.0f + __expf(-ip));
            uint4 bo0 = ldcs_u4(block_out + (size_t)t * H_CONST + c0);
            uint4 bo1 = ldcs_u4(block_out + (size_t)t * H_CONST + c0 + 8);
            const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&bo0);
            const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&bo1);
            uint4 nh0, nh1;
            __nv_bfloat162* nhb0 = reinterpret_cast<__nv_bfloat162*>(&nh0);
            __nv_bfloat162* nhb1 = reinterpret_cast<__nv_bfloat162*>(&nh1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb0[j]);
                float2 bf = __bfloat1622float2(bb0[j]);
                float v0 = fmaf(inj_s, bf.x, hf.x);
                float v1 = fmaf(inj_s, bf.y, hf.y);
                nhb0[j] = __floats2bfloat162_rn(v0, v1);
                float2 r0 = __bfloat1622float2(nhb0[j]);
                xf[j * 2 + 0] = r0.x; xf[j * 2 + 1] = r0.y;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb1[j]);
                float2 bf = __bfloat1622float2(bb1[j]);
                float v0 = fmaf(inj_s, bf.x, hf.x);
                float v1 = fmaf(inj_s, bf.y, hf.y);
                nhb1[j] = __floats2bfloat162_rn(v0, v1);
                float2 r1 = __bfloat1622float2(nhb1[j]);
                xf[8 + j * 2 + 0] = r1.x; xf[8 + j * 2 + 1] = r1.y;
            }
            stcs_u4(hyper + row_off, nh0);
            stcs_u4(hyper + row_off + 8, nh1);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(hb0[j]);
                float2 f1 = __bfloat1622float2(hb1[j]);
                xf[j * 2 + 0] = f0.x; xf[j * 2 + 1] = f0.y;
                xf[8 + j * 2 + 0] = f1.x; xf[8 + j * 2 + 1] = f1.y;
            }
        }

        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sq = fmaf(xf[k], xf[k], sq);
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_sq[g][wid_g] = sq;
        __syncthreads();
        float g_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_G; ++w) g_sq += s_sq[g][w];
        float inv_rms = rsqrtf(g_sq * (1.0f / (float)H_CONST) + eps);

        uint4 o0, o1;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        float yf[16];
        float lmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb0[j]);
            float y0 = xf[j * 2 + 0] * inv_rms * (1.0f + wf.x);
            float y1 = xf[j * 2 + 1] * inv_rms * (1.0f + wf.y);
            ob0[j] = __floats2bfloat162_rn(y0, y1);
            yf[j * 2 + 0] = y0; yf[j * 2 + 1] = y1;
            lmax = fmaxf(lmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb1[j]);
            float y0 = xf[8 + j * 2 + 0] * inv_rms * (1.0f + wf.x);
            float y1 = xf[8 + j * 2 + 1] * inv_rms * (1.0f + wf.y);
            ob1[j] = __floats2bfloat162_rn(y0, y1);
            yf[8 + j * 2 + 0] = y0; yf[8 + j * 2 + 1] = y1;
            lmax = fmaxf(lmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        *reinterpret_cast<uint4*>(out_bf16 + row_off) = o0;
        *reinterpret_cast<uint4*>(out_bf16 + row_off + 8) = o1;

        float inj_acc[4] = {0, 0, 0, 0};
        if (inj_w != nullptr) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const __nv_bfloat162* ib0 = reinterpret_cast<const __nv_bfloat162*>(&iw0_arr[c]);
                const __nv_bfloat162* ib1 = reinterpret_cast<const __nv_bfloat162*>(&iw1_arr[c]);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(ib0[j]);
                    float2 f1 = __bfloat1622float2(ib1[j]);
                    acc = fmaf(yf[j * 2 + 0], f0.x, fmaf(yf[j * 2 + 1], f0.y, acc));
                    acc = fmaf(yf[8 + j * 2 + 0], f1.x, fmaf(yf[8 + j * 2 + 1], f1.y, acc));
                }
                inj_acc[c] = warp_reduce_sum(acc);
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        if (lane == 0) {
            s_max[wid] = lmax;
            if (inj_w != nullptr) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) s_inj[c][wid] = inj_acc[c];
            }
        }
        __syncthreads();
        if (inj_w != nullptr && tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < TOT_WARPS; ++w) tot += s_inj[tid][w];
            inj_out[(size_t)t * 4 + tid] = __float2bfloat16(tot);
        }
        float rmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < TOT_WARPS; ++w) rmax = fmaxf(rmax, s_max[w]);
        float scale = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
        float inv_sc = 1.0f / scale;
        if (tid == 0) dst_scale[t] = scale;

        uint4 q4;
        uint32_t* q32 = reinterpret_cast<uint32_t*>(&q4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            q32[k] = pack_fp8_e4m3_4(
                yf[k * 4 + 0] * inv_sc, yf[k * 4 + 1] * inv_sc,
                yf[k * 4 + 2] * inv_sc, yf[k * 4 + 3] * inv_sc
            );
        }
        *reinterpret_cast<uint4*>(dst_fp8 + row_off) = q4;
        if (t + 1 < t_end) __syncthreads();
    }
}

__global__ void scale_outer_hc_silu_to_fp8_rowwise_k320_kernel(
    const __nv_bfloat16* __restrict__ src_raw,
    const float* __restrict__ row_scale,
    const float* __restrict__ col_scale,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int T, float inv_hc
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 4 + wid;
    if (t >= T) return;
    int c0 = lane << 3;
    uint4 r4 = *reinterpret_cast<const uint4*>(src_raw + (size_t)t * 320 + c0);
    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&r4);
    float4 cs0 = *reinterpret_cast<const float4*>(col_scale + c0);
    float4 cs1 = *reinterpret_cast<const float4*>(col_scale + c0 + 4);
    const float cs[8] = { cs0.x, cs0.y, cs0.z, cs0.w, cs1.x, cs1.y, cs1.z, cs1.w };
    float rs = row_scale[t] * inv_hc;

    float yf[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(rb[j]);
        float v0 = f.x * rs * cs[j * 2 + 0];
        float v1 = f.y * rs * cs[j * 2 + 1];
        float y0 = v0 / (1.0f + __expf(-v0));
        float y1 = v1 / (1.0f + __expf(-v1));
        yf[j * 2 + 0] = y0; yf[j * 2 + 1] = y1;
        lmax = fmaxf(lmax, fmaxf(fabsf(y0), fabsf(y1)));
    }

    float yf2[8];
    int c1 = 256 + (lane << 3);
    if (lane < 8) {
        uint4 r4_b = *reinterpret_cast<const uint4*>(src_raw + (size_t)t * 320 + c1);
        const __nv_bfloat162* rb_b = reinterpret_cast<const __nv_bfloat162*>(&r4_b);
        float4 cs2 = *reinterpret_cast<const float4*>(col_scale + c1);
        float4 cs3 = *reinterpret_cast<const float4*>(col_scale + c1 + 4);
        const float csb[8] = { cs2.x, cs2.y, cs2.z, cs2.w, cs3.x, cs3.y, cs3.z, cs3.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(rb_b[j]);
            float v0 = f.x * rs * csb[j * 2 + 0];
            float v1 = f.y * rs * csb[j * 2 + 1];
            float y0 = v0 / (1.0f + __expf(-v0));
            float y1 = v1 / (1.0f + __expf(-v1));
            yf2[j * 2 + 0] = y0; yf2[j * 2 + 1] = y1;
            lmax = fmaxf(lmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    float scale = fmaxf(lmax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / scale;
    if (lane == 0) dst_scale[t] = scale;

    uint2 q2;
    uint8_t* qb = reinterpret_cast<uint8_t*>(&q2);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        __nv_fp8_e4m3 qv(yf[k] * inv_sc);
        qb[k] = qv.__x;
    }
    *reinterpret_cast<uint2*>(dst_fp8 + (size_t)t * 320 + c0) = q2;
    if (lane < 8) {
        uint2 q2_b;
        uint8_t* qb_b = reinterpret_cast<uint8_t*>(&q2_b);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            __nv_fp8_e4m3 qv(yf2[k] * inv_sc);
            qb_b[k] = qv.__x;
        }
        *reinterpret_cast<uint2*>(dst_fp8 + (size_t)t * 320 + c1) = q2_b;
    }
}

__global__ void scale_outer_hc_silu_to_fp8_rowwise_k256_kernel(
    const __nv_bfloat16* __restrict__ src_raw,
    const float* __restrict__ row_scale,
    const float* __restrict__ col_scale,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int T, float inv_hc
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 4 + wid;
    if (t >= T) return;
    int c0 = lane << 3;
    uint4 r4 = *reinterpret_cast<const uint4*>(src_raw + (size_t)t * 256 + c0);
    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&r4);
    float4 cs0 = *reinterpret_cast<const float4*>(col_scale + c0);
    float4 cs1 = *reinterpret_cast<const float4*>(col_scale + c0 + 4);
    const float cs[8] = { cs0.x, cs0.y, cs0.z, cs0.w, cs1.x, cs1.y, cs1.z, cs1.w };
    float rs = row_scale[t] * inv_hc;

    float yf[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(rb[j]);
        float v0 = f.x * rs * cs[j * 2 + 0];
        float v1 = f.y * rs * cs[j * 2 + 1];
        float y0 = v0 / (1.0f + __expf(-v0));
        float y1 = v1 / (1.0f + __expf(-v1));
        yf[j * 2 + 0] = y0; yf[j * 2 + 1] = y1;
        lmax = fmaxf(lmax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    float scale = fmaxf(lmax * (1.0f / 448.0f), 1e-12f);
    float inv_sc = 1.0f / scale;
    if (lane == 0) dst_scale[t] = scale;

    uint2 q2;
    uint8_t* qb = reinterpret_cast<uint8_t*>(&q2);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        __nv_fp8_e4m3 qv(yf[k] * inv_sc);
        qb[k] = qv.__x;
    }
    *reinterpret_cast<uint2*>(dst_fp8 + (size_t)t * 256 + c0) = q2;
}

template <int H_CONST>
__global__ void hc_mix_streams_outer_scaled_and_inject_bf16_kernel(
    const __nv_bfloat16* __restrict__ mix_pre,
    const __nv_bfloat16* __restrict__ normed,
    const float* __restrict__ row_scale,
    const float* __restrict__ col_scale,
    const __nv_bfloat16* __restrict__ inj_w,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ inj_out
) {
    constexpr int HC_DIM = 4 * H_CONST;
    constexpr int N_WARPS = (H_CONST / 8) / 32;
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int h = tid << 3;
    size_t base = (size_t)t * HC_DIM + h;
    float rs = row_scale[t];

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float inj[4] = {0, 0, 0, 0};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off = base + (size_t)s * H_CONST;
        uint4 mp4 = *reinterpret_cast<const uint4*>(mix_pre + off);
        uint4 nm4 = *reinterpret_cast<const uint4*>(normed + off);
        const __nv_bfloat162* mp2 = reinterpret_cast<const __nv_bfloat162*>(&mp4);
        const __nv_bfloat162* nm2 = reinterpret_cast<const __nv_bfloat162*>(&nm4);
        const float* cs = col_scale + (size_t)s * H_CONST + h;
        float nmf_arr[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mpf = __bfloat1622float2(mp2[j]);
            float2 nmf = __bfloat1622float2(nm2[j]);
            mpf.x *= rs * cs[j * 2 + 0];
            mpf.y *= rs * cs[j * 2 + 1];
            nmf_arr[j * 2 + 0] = nmf.x;
            nmf_arr[j * 2 + 1] = nmf.y;
            float w0 = 1.0f / (1.0f + expf(-mpf.x));
            float w1 = 1.0f / (1.0f + expf(-mpf.y));
            sum[j * 2 + 0] = fmaf(w0, nmf.x, sum[j * 2 + 0]);
            sum[j * 2 + 1] = fmaf(w1, nmf.y, sum[j * 2 + 1]);
        }
        if (inj_w != nullptr) {
            size_t w_s_off = (size_t)s * H_CONST + h;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 iw4 = *reinterpret_cast<const uint4*>(inj_w + (size_t)c * HC_DIM + w_s_off);
                const __nv_bfloat162* iw2 = reinterpret_cast<const __nv_bfloat162*>(&iw4);
                float acc = inj[c];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 iwf = __bfloat1622float2(iw2[j]);
                    acc = fmaf(nmf_arr[j * 2 + 0], iwf.x, acc);
                    acc = fmaf(nmf_arr[j * 2 + 1], iwf.y, acc);
                }
                inj[c] = acc;
            }
        }
    }

    uint4 out4;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out2[j] = __floats2bfloat162_rn(sum[j * 2 + 0] * 0.25f, sum[j * 2 + 1] * 0.25f);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * H_CONST + h) = out4;

    if (inj_w != nullptr) {
        __shared__ float s_inj[4][N_WARPS];
        int warp = tid >> 5;
        int lane = tid & 31;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = inj[c];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, offset);
            }
            if (lane == 0) s_inj[c][warp] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) tot += s_inj[tid][w];
            inj_out[(size_t)t * 4 + tid] = __float2bfloat16(tot);
        }
    }
}

__global__ void rmsnorm_gated_sigmoid_to_mxfp8_swizzled_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ z_row_sc,
    const float* __restrict__ z_col_sc,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc_swz,
    int num_heads, float eps
) {
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * 4 + wid;
    if (h >= num_heads) return;

    int d0 = lane << 2;
    size_t base = ((size_t)t * num_heads + h) * 128 + d0;
    uint2 xv = *reinterpret_cast<const uint2*>(x + base);
    uint2 zv = *reinterpret_cast<const uint2*>(z + base);
    uint2 wv = *reinterpret_cast<const uint2*>(weight + d0);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 xf0 = __bfloat1622float2(xb[0]), xf1 = __bfloat1622float2(xb[1]);
    float2 zf0 = __bfloat1622float2(zb[0]), zf1 = __bfloat1622float2(zb[1]);
    float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
    if (z_row_sc != nullptr) {
        float rs = z_row_sc[t];
        float4 cs = *reinterpret_cast<const float4*>(z_col_sc + h * 128 + d0);
        zf0.x *= rs * cs.x; zf0.y *= rs * cs.y;
        zf1.x *= rs * cs.z; zf1.y *= rs * cs.w;
    }

    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float y0 = __bfloat162float(__float2bfloat16(xf0.x * inv)) * wf0.x * (1.0f / (1.0f + __expf(-zf0.x)));
    float y1 = __bfloat162float(__float2bfloat16(xf0.y * inv)) * wf0.y * (1.0f / (1.0f + __expf(-zf0.y)));
    float y2 = __bfloat162float(__float2bfloat16(xf1.x * inv)) * wf1.x * (1.0f / (1.0f + __expf(-zf1.x)));
    float y3 = __bfloat162float(__float2bfloat16(xf1.y * inv)) * wf1.y * (1.0f / (1.0f + __expf(-zf1.y)));

    float mx = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));

    float req = mx * (1.0f / 448.0f);
    uint8_t sc_u8 = 0;
    float inv_sc = 0.0f;
    if (req > 0.0f) {
        uint32_t bits = __float_as_uint(req);
        uint32_t exp_bits = (bits >> 23) & 0xFFu;
        uint32_t mant = bits & 0x7FFFFFu;
        int biased = (int)exp_bits + (mant != 0u ? 1 : 0);
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        sc_u8 = (uint8_t)biased;
        inv_sc = __uint_as_float((uint32_t)(254 - biased) << 23);
    }
    uint32_t packed;
    uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
    pb[0] = __nv_fp8_e4m3(y0 * inv_sc).__x;
    pb[1] = __nv_fp8_e4m3(y1 * inv_sc).__x;
    pb[2] = __nv_fp8_e4m3(y2 * inv_sc).__x;
    pb[3] = __nv_fp8_e4m3(y3 * inv_sc).__x;
    *reinterpret_cast<uint32_t*>(dst_fp8 + base) = packed;
    if ((lane & 7) == 0) {
        int blk = h * 4 + (lane >> 3);
        dst_sc_swz[swizzle_ue4m3_idx(t, blk, num_heads)] = sc_u8;
    }
}

__global__ void sigmoid_gate_mul_to_mxfp8_swizzled_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc_swz,
    int T, int K
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127 -> 512 elems per pass
    int lane = tid & 31;
    int num_blks = K >> 5;
    int num_k_tiles = (num_blks + 3) >> 2;
    for (int c_base = 0; c_base < K; c_base += 512) {
        int c = c_base + (tid << 2);
        if (c >= K) break;
        size_t off = (size_t)t * K + c;
        uint2 xv = *reinterpret_cast<const uint2*>(x + off);
        uint2 gv = *reinterpret_cast<const uint2*>(gate + off);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        float2 x0 = __bfloat1622float2(xb[0]), x1 = __bfloat1622float2(xb[1]);
        float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
        float y0 = x0.x / (1.0f + __expf(-g0.x));
        float y1 = x0.y / (1.0f + __expf(-g0.y));
        float y2 = x1.x / (1.0f + __expf(-g1.x));
        float y3 = x1.y / (1.0f + __expf(-g1.y));

        float mx = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float req = mx * (1.0f / 448.0f);
        uint8_t sc_u8 = 0;
        float inv_sc = 0.0f;
        if (req > 0.0f) {
            uint32_t bits = __float_as_uint(req);
            uint32_t exp_bits = (bits >> 23) & 0xFFu;
            uint32_t mant = bits & 0x7FFFFFu;
            int biased = (int)exp_bits + (mant != 0u ? 1 : 0);
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            sc_u8 = (uint8_t)biased;
            inv_sc = __uint_as_float((uint32_t)(254 - biased) << 23);
        }
        uint32_t packed;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
        pb[0] = __nv_fp8_e4m3(y0 * inv_sc).__x;
        pb[1] = __nv_fp8_e4m3(y1 * inv_sc).__x;
        pb[2] = __nv_fp8_e4m3(y2 * inv_sc).__x;
        pb[3] = __nv_fp8_e4m3(y3 * inv_sc).__x;
        *reinterpret_cast<uint32_t*>(dst_fp8 + off) = packed;
        if ((lane & 7) == 0) {
            int blk = c >> 5;
            dst_sc_swz[swizzle_ue4m3_idx(t, blk, num_k_tiles)] = sc_u8;
        }
    }
}

__global__ void silu_mul_to_mxfp8_swizzled_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc_swz,
    int T, int K
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127 -> 512 elems per pass
    int lane = tid & 31;
    int num_blks = K >> 5;
    int num_k_tiles = (num_blks + 3) >> 2;
    for (int c_base = 0; c_base < K; c_base += 512) {
        int c = c_base + (tid << 2);
        if (c >= K) break;
        size_t off = (size_t)t * K + c;
        uint2 gv = *reinterpret_cast<const uint2*>(gate + off);
        uint2 uv = *reinterpret_cast<const uint2*>(up + off);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
        float2 u0 = __bfloat1622float2(ub[0]), u1 = __bfloat1622float2(ub[1]);
        float y0 = (g0.x / (1.0f + __expf(-g0.x))) * u0.x;
        float y1 = (g0.y / (1.0f + __expf(-g0.y))) * u0.y;
        float y2 = (g1.x / (1.0f + __expf(-g1.x))) * u1.x;
        float y3 = (g1.y / (1.0f + __expf(-g1.y))) * u1.y;

        float mx = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float req = mx * (1.0f / 448.0f);
        uint8_t sc_u8 = 0;
        float inv_sc = 0.0f;
        if (req > 0.0f) {
            uint32_t bits = __float_as_uint(req);
            uint32_t exp_bits = (bits >> 23) & 0xFFu;
            uint32_t mant = bits & 0x7FFFFFu;
            int biased = (int)exp_bits + (mant != 0u ? 1 : 0);
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            sc_u8 = (uint8_t)biased;
            inv_sc = __uint_as_float((uint32_t)(254 - biased) << 23);
        }
        uint32_t packed;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
        pb[0] = __nv_fp8_e4m3(y0 * inv_sc).__x;
        pb[1] = __nv_fp8_e4m3(y1 * inv_sc).__x;
        pb[2] = __nv_fp8_e4m3(y2 * inv_sc).__x;
        pb[3] = __nv_fp8_e4m3(y3 * inv_sc).__x;
        *reinterpret_cast<uint32_t*>(dst_fp8 + off) = packed;
        if ((lane & 7) == 0) {
            int blk = c >> 5;
            dst_sc_swz[swizzle_ue4m3_idx(t, blk, num_k_tiles)] = sc_u8;
        }
    }
}

__global__ void causal_conv1d_save_state_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    __nv_bfloat16* __restrict__ state,
    int t_tail, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16* st = state + (size_t)c * 3;
    if (row_sc != nullptr) {
        float cs = col_sc[c];
        st[0] = __float2bfloat16(__bfloat162float(qkv_raw[(size_t)(t_tail - 3) * C + c]) * (row_sc[t_tail - 3] * cs));
        st[1] = __float2bfloat16(__bfloat162float(qkv_raw[(size_t)(t_tail - 2) * C + c]) * (row_sc[t_tail - 2] * cs));
        st[2] = __float2bfloat16(__bfloat162float(qkv_raw[(size_t)(t_tail - 1) * C + c]) * (row_sc[t_tail - 1] * cs));
    } else {
        st[0] = qkv_raw[(size_t)(t_tail - 3) * C + c];
        st[1] = qkv_raw[(size_t)(t_tail - 2) * C + c];
        st[2] = qkv_raw[(size_t)(t_tail - 1) * C + c];
    }
}

template<int V_HEADS>
static void launch_gdn_chunked_wy_fused_conv_impl(
    const void* qkv_raw, const float* qkv_row_sc, const float* qkv_col_sc,
    const void* conv_w, void* conv_state, void* qkv_conv_tail_buf,
    const void* a_in, const void* b_in, const void* a_log, const void* dt_bias,
    void* ssm_state_fp16, void* out, void* scratch, int T
) {
    constexpr int QKV_DIM = (32 + V_HEADS) * 128;
    constexpr int V_DIM = V_HEADS * 128;
    if (T < 64) {
        if (qkv_row_sc != nullptr && qkv_col_sc != nullptr) {
            dim3 g_sc((QKV_DIM + 255) / 256, T);
            scale_outer_bf16_kernel<<<g_sc, 256, 0, g_stream>>>(
                (__nv_bfloat16*)qkv_raw, qkv_row_sc, qkv_col_sc, T, QKV_DIM
            );
        }
        launch_causal_conv1d_silu_bf16(qkv_raw, conv_w, conv_state, qkv_conv_tail_buf, T, QKV_DIM);
        launch_gdn_recurrent_bf16(qkv_conv_tail_buf, a_in, b_in, a_log, dt_bias, ssm_state_fp16, out, T, 16, V_HEADS);
        return;
    }
    constexpr int PREP_SMEM = 50432;
    constexpr int INTER_SMEM_16 = 33536;
    constexpr int INTER_SMEM_32 = 31744;
    if (!g_gdn_chunk_smem_inited) {
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<32, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<32, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_inter_tc_kernel<32, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, INTER_SMEM_32);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<48, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_wy_prep_kernel<48, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREP_SMEM);
        cudaFuncSetAttribute(gdn_chunk_inter_tc_kernel<48, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, INTER_SMEM_32);
        g_gdn_chunk_smem_inited = true;
    }
    int max_tile_chunks = (V_HEADS == 32) ? 8 : 6;
    const char* env = getenv("TORTOISE_GDN_TILE_CHUNKS");
    if (env) {
        int v = atoi(env);
        if (v >= 1 && v <= 24) max_tile_chunks = v;
    }
    uint8_t* base = (uint8_t*)scratch;
    size_t sz_128 = (size_t)max_tile_chunks * V_HEADS * 64 * 128 * 2;
    size_t sz_64  = (size_t)max_tile_chunks * V_HEADS * 64 * 64 * 2;
    __half* W_buf  = (__half*)(base + 0 * sz_128);
    __half* U_buf  = (__half*)(base + 1 * sz_128);
    __half* Qs_buf = (__half*)(base + 2 * sz_128);
    __half* Ks_buf = (__half*)(base + 3 * sz_128);
    __half* L_buf  = (__half*)(base + 4 * sz_128);
    float* Glast_buf = (float*)(base + 4 * sz_128 + sz_64);

    int total_chunks = T >> 6;
    for (int c0 = 0; c0 < total_chunks; c0 += max_tile_chunks) {
        int nc = min(max_tile_chunks, total_chunks - c0);
        int t_off = c0 * 64;
        gdn_chunk_wy_prep_kernel<V_HEADS, true><<<dim3(nc, V_HEADS), 128, PREP_SMEM, g_stream>>>(
            (const __nv_bfloat16*)qkv_raw, (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
            (const __nv_bfloat16*)a_log, (const __nv_bfloat16*)dt_bias,
            W_buf, U_buf, Qs_buf, Ks_buf, L_buf, Glast_buf, t_off,
            (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_state,
            qkv_row_sc, qkv_col_sc
        );
        gdn_chunk_inter_tc_kernel<V_HEADS, 32><<<dim3(4, V_HEADS), 128, INTER_SMEM_32, g_stream>>>(
            W_buf, U_buf, Qs_buf, Ks_buf, L_buf, Glast_buf,
            (__half*)ssm_state_fp16, (__nv_bfloat16*)out, nc, t_off
        );
    }
    int t_tail = total_chunks * 64;
    causal_conv1d_save_state_bf16_kernel<<<(QKV_DIM + 255) / 256, 256, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv_raw, qkv_row_sc, qkv_col_sc, (__nv_bfloat16*)conv_state, t_tail, QKV_DIM
    );
    int rem = T & 63;
    if (rem > 0) {
        __nv_bfloat16* raw_tail = (__nv_bfloat16*)qkv_raw + (size_t)t_tail * QKV_DIM;
        if (qkv_row_sc != nullptr && qkv_col_sc != nullptr) {
            dim3 g_sc((QKV_DIM + 255) / 256, rem);
            scale_outer_bf16_kernel<<<g_sc, 256, 0, g_stream>>>(
                raw_tail, qkv_row_sc + t_tail, qkv_col_sc, rem, QKV_DIM
            );
        }
        launch_causal_conv1d_silu_bf16(raw_tail, conv_w, conv_state, qkv_conv_tail_buf, rem, QKV_DIM);
        launch_gdn_recurrent_bf16(
            qkv_conv_tail_buf,
            (const __nv_bfloat16*)a_in + (size_t)t_tail * V_HEADS,
            (const __nv_bfloat16*)b_in + (size_t)t_tail * V_HEADS,
            a_log, dt_bias, ssm_state_fp16,
            (__nv_bfloat16*)out + (size_t)t_tail * V_DIM,
            rem, 16, V_HEADS
        );
    }
}

extern "C" {

void launch_hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_h2048(
    void* hyper, const void* block_out, const void* inj_pre, const void* weight,
    const void* inj_w, void* inj_out,
    void* out_bf16, uint8_t* dst_fp8, float* dst_scale, int T, float eps
) {
    hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_kernel<true, 2048><<<(T + 3) / 4, 512, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)inj_pre,
        (const __nv_bfloat16*)weight, (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)inj_out,
        (__nv_bfloat16*)out_bf16, dst_fp8, dst_scale, T, eps
    );
}

void launch_group_rmsnorm_1pw_to_fp8_rowwise_h2048(
    const void* hyper, const void* weight,
    const void* inj_w, void* inj_out,
    void* out_bf16, uint8_t* dst_fp8, float* dst_scale, int T, float eps
) {
    hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_kernel<false, 2048><<<(T + 3) / 4, 512, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, nullptr, nullptr,
        (const __nv_bfloat16*)weight, (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)inj_out,
        (__nv_bfloat16*)out_bf16, dst_fp8, dst_scale, T, eps
    );
}

void launch_hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_h2560(
    void* hyper, const void* block_out, const void* inj_pre, const void* weight,
    const void* inj_w, void* inj_out,
    void* out_bf16, uint8_t* dst_fp8, float* dst_scale, int T, float eps
) {
    hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_kernel<true, 2560><<<(T + 3) / 4, 640, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)inj_pre,
        (const __nv_bfloat16*)weight, (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)inj_out,
        (__nv_bfloat16*)out_bf16, dst_fp8, dst_scale, T, eps
    );
}

void launch_group_rmsnorm_1pw_to_fp8_rowwise_h2560(
    const void* hyper, const void* weight,
    const void* inj_w, void* inj_out,
    void* out_bf16, uint8_t* dst_fp8, float* dst_scale, int T, float eps
) {
    hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_kernel<false, 2560><<<(T + 3) / 4, 640, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, nullptr, nullptr,
        (const __nv_bfloat16*)weight, (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)inj_out,
        (__nv_bfloat16*)out_bf16, dst_fp8, dst_scale, T, eps
    );
}

void launch_scale_outer_hc_silu_to_fp8_rowwise_k256(
    const void* src_raw, const float* row_scale, const float* col_scale,
    uint8_t* dst_fp8, float* dst_scale, int T, float inv_hc
) {
    scale_outer_hc_silu_to_fp8_rowwise_k256_kernel<<<(T + 3) / 4, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)src_raw, row_scale, col_scale, dst_fp8, dst_scale, T, inv_hc
    );
}

void launch_scale_outer_hc_silu_to_fp8_rowwise_k320(
    const void* src_raw, const float* row_scale, const float* col_scale,
    uint8_t* dst_fp8, float* dst_scale, int T, float inv_hc
) {
    scale_outer_hc_silu_to_fp8_rowwise_k320_kernel<<<(T + 3) / 4, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)src_raw, row_scale, col_scale, dst_fp8, dst_scale, T, inv_hc
    );
}

void launch_hc_mix_streams_outer_scaled_and_inject_bf16(
    const void* mix_pre, const void* normed,
    const float* row_scale, const float* col_scale,
    const void* inj_w, void* out, void* inj_out, int T, int H
) {
    if (H == 2048) {
        hc_mix_streams_outer_scaled_and_inject_bf16_kernel<2048><<<T, 256, 0, g_stream>>>(
            (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed,
            row_scale, col_scale, (const __nv_bfloat16*)inj_w,
            (__nv_bfloat16*)out, (__nv_bfloat16*)inj_out
        );
    } else if (H == 2560) {
        hc_mix_streams_outer_scaled_and_inject_bf16_kernel<2560><<<T, 320, 0, g_stream>>>(
            (const __nv_bfloat16*)mix_pre, (const __nv_bfloat16*)normed,
            row_scale, col_scale, (const __nv_bfloat16*)inj_w,
            (__nv_bfloat16*)out, (__nv_bfloat16*)inj_out
        );
    }
}

void launch_rmsnorm_gated_sigmoid_to_mxfp8_swizzled(
    const void* x, const void* z, const void* weight,
    uint8_t* dst_fp8, uint8_t* dst_sc_swz, int T, int num_heads, float eps
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * (size_t)num_heads * 512;
        cudaMemsetAsync(dst_sc_swz, 0, swz_bytes, g_stream);
    }
    dim3 grid((num_heads + 3) / 4, T);
    rmsnorm_gated_sigmoid_to_mxfp8_swizzled_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)weight,
        nullptr, nullptr, dst_fp8, dst_sc_swz, num_heads, eps
    );
}

void launch_rmsnorm_gated_sigmoid_scaled_to_mxfp8_swizzled(
    const void* x, const void* z, const void* weight,
    const float* z_row_sc, const float* z_col_sc,
    uint8_t* dst_fp8, uint8_t* dst_sc_swz, int T, int num_heads, float eps
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        size_t swz_bytes = (size_t)m_tiles * (size_t)num_heads * 512;
        cudaMemsetAsync(dst_sc_swz, 0, swz_bytes, g_stream);
    }
    dim3 grid((num_heads + 3) / 4, T);
    rmsnorm_gated_sigmoid_to_mxfp8_swizzled_kernel<<<grid, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const __nv_bfloat16*)weight,
        z_row_sc, z_col_sc, dst_fp8, dst_sc_swz, num_heads, eps
    );
}

void launch_sigmoid_gate_mul_to_mxfp8_swizzled(
    const void* x, const void* gate,
    uint8_t* dst_fp8, uint8_t* dst_sc_swz, int T, int K
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        int num_k_tiles = ((K >> 5) + 3) >> 2;
        size_t swz_bytes = (size_t)m_tiles * (size_t)num_k_tiles * 512;
        cudaMemsetAsync(dst_sc_swz, 0, swz_bytes, g_stream);
    }
    sigmoid_gate_mul_to_mxfp8_swizzled_kernel<<<T, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)gate, dst_fp8, dst_sc_swz, T, K
    );
}

void launch_silu_mul_to_mxfp8_swizzled(
    const void* gate, const void* up,
    uint8_t* dst_fp8, uint8_t* dst_sc_swz, int T, int K
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        int num_k_tiles = ((K >> 5) + 3) >> 2;
        size_t swz_bytes = (size_t)m_tiles * (size_t)num_k_tiles * 512;
        cudaMemsetAsync(dst_sc_swz, 0, swz_bytes, g_stream);
    }
    silu_mul_to_mxfp8_swizzled_kernel<<<T, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, dst_fp8, dst_sc_swz, T, K
    );
}

void launch_gdn_chunked_wy_fused_conv_bf16(
    const void* qkv_raw, const void* conv_w, void* conv_state, void* qkv_conv_tail_buf,
    const void* a_in, const void* b_in, const void* a_log, const void* dt_bias,
    void* ssm_state_fp16, void* out, void* scratch, int T
) {
    launch_gdn_chunked_wy_fused_conv_impl<32>(
        qkv_raw, nullptr, nullptr, conv_w, conv_state, qkv_conv_tail_buf,
        a_in, b_in, a_log, dt_bias, ssm_state_fp16, out, scratch, T
    );
}

void launch_gdn_chunked_wy_v48_fused_conv_bf16(
    const void* qkv_raw, const void* conv_w, void* conv_state, void* qkv_conv_tail_buf,
    const void* a_in, const void* b_in, const void* a_log, const void* dt_bias,
    void* ssm_state_fp16, void* out, void* scratch, int T
) {
    launch_gdn_chunked_wy_fused_conv_impl<48>(
        qkv_raw, nullptr, nullptr, conv_w, conv_state, qkv_conv_tail_buf,
        a_in, b_in, a_log, dt_bias, ssm_state_fp16, out, scratch, T
    );
}

void launch_gdn_chunked_wy_fused_conv_scaled_bf16(
    const void* qkv_raw, const float* qkv_row_sc, const float* qkv_col_sc,
    const void* conv_w, void* conv_state, void* qkv_conv_tail_buf,
    const void* a_in, const void* b_in, const void* a_log, const void* dt_bias,
    void* ssm_state_fp16, void* out, void* scratch, int T
) {
    launch_gdn_chunked_wy_fused_conv_impl<32>(
        qkv_raw, qkv_row_sc, qkv_col_sc, conv_w, conv_state, qkv_conv_tail_buf,
        a_in, b_in, a_log, dt_bias, ssm_state_fp16, out, scratch, T
    );
}

void launch_gdn_chunked_wy_v48_fused_conv_scaled_bf16(
    const void* qkv_raw, const float* qkv_row_sc, const float* qkv_col_sc,
    const void* conv_w, void* conv_state, void* qkv_conv_tail_buf,
    const void* a_in, const void* b_in, const void* a_log, const void* dt_bias,
    void* ssm_state_fp16, void* out, void* scratch, int T
) {
    launch_gdn_chunked_wy_fused_conv_impl<48>(
        qkv_raw, qkv_row_sc, qkv_col_sc, conv_w, conv_state, qkv_conv_tail_buf,
        a_in, b_in, a_log, dt_bias, ssm_state_fp16, out, scratch, T
    );
}

} // extern "C"

// ============================================================================
// Fused FP8 E4M3 Tensor-Core HC mix_up + stream-mixing (172 TFLOPS, zero hc_mix_pre!)
// + Transposed m16n8k64 NVFP4 Small-T (T=2..64) Grouped MoE Decode
// ============================================================================

template <int H_CONST, int K_MID>
__global__ void __launch_bounds__(128, 3) hc_mix_up_streams_tc_fp8_kernel(
    const uint8_t*       __restrict__ mid_fp8,     // [T, K_MID] E4M3
    const float*         __restrict__ mid_scale,   // [T]
    const uint8_t*       __restrict__ mu_fp8,      // [4*H_CONST, K_MID] E4M3
    const float*         __restrict__ mu_scale,    // [4*H_CONST]
    const __nv_bfloat16* __restrict__ hyper_norm,  // [T, 4*H_CONST] BF16
    __nv_bfloat16*       __restrict__ block_in,    // [T, H_CONST] BF16
    int T
) {
    constexpr int HC_DIM = 4 * H_CONST;
    constexpr int A_STRIDE = K_MID + 16; // bank-conflict-free
    constexpr int B_STRIDE = 64 + 16;    // K_STEP=64
    __shared__ __align__(16) uint8_t s_A[64][A_STRIDE];
    __shared__ __align__(16) uint8_t s_B[2][64][B_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_hn[4][8][64]; // 4 KiB per-warp coalesced staging (total 31.7 KiB -> 3 CTAs/SM!)

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int h0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;

    // Load [64, K_MID] FP8 mid_fp8 into s_A once for all 4 streams (uint4 = 16 bytes)
    constexpr int A_VECS_ROW = K_MID / 16;
    constexpr int A_TOT_VECS = 64 * A_VECS_ROW;
    for (int idx = tid; idx < A_TOT_VECS; idx += 128) {
        int r = idx / A_VECS_ROW;
        int c16 = (idx - r * A_VECS_ROW) * 16;
        int gm = m0 + r;
        uint4 v = (gm < T)
            ? *reinterpret_cast<const uint4*>(mid_fp8 + (size_t)gm * K_MID + c16)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_A[r][c16]) = v;
    }

    float out_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        out_acc[ni][0] = out_acc[ni][1] = out_acc[ni][2] = out_acc[ni][3] = 0.0f;
    }

    const int wm0 = wid * 16;
    const int gm_r0 = m0 + wm0 + group;
    const int gm_r1 = gm_r0 + 8;
    const float rs0 = (gm_r0 < T) ? mid_scale[gm_r0] : 0.0f;
    const float rs1 = (gm_r1 < T) ? mid_scale[gm_r1] : 0.0f;

    // Prefetch stream 0, k0=0 into s_B[0] via cp.async so first __syncthreads covers both s_A & s_B[0]
    {
        const uint8_t* w_s0 = mu_fp8 + (size_t)h0 * K_MID;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 128;
            int r = idx >> 2;
            int c16 = (idx & 3) << 4;
            uint32_t smem_addr = __cvta_generic_to_shared(&s_B[0][r][c16]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(w_s0 + (size_t)r * K_MID + c16));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    }
    __syncthreads();

    int cur_buf = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
        }
        const uint8_t* w_s = mu_fp8 + (size_t)(s * H_CONST + h0) * K_MID;

        #pragma unroll
        for (int k0 = 0; k0 < K_MID; k0 += 64) {
            int nxt_buf = cur_buf ^ 1;
            const int nxt_k0 = (k0 + 64 < K_MID) ? (k0 + 64) : 0;
            const int nxt_s  = (k0 + 64 < K_MID) ? s : (s + 1);
            if (nxt_s < 4) {
                const uint8_t* w_nxt = (nxt_s == s) ? w_s : (mu_fp8 + (size_t)(nxt_s * H_CONST + h0) * K_MID);
                #pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    int idx = tid + iter * 128;
                    int r = idx >> 2;
                    int c16 = (idx & 3) << 4;
                    uint32_t smem_addr = __cvta_generic_to_shared(&s_B[nxt_buf][r][c16]);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(w_nxt + (size_t)r * K_MID + nxt_k0 + c16));
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 32) {
                const int ka = k0 + kk;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group    ][ka + tid4 * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group + 8][ka + tid4 * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group    ][ka + 16 + tid4 * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[wm0 + group + 8][ka + 16 + tid4 * 4]);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int n_row = ni * 8 + group;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[cur_buf][n_row][kk + tid4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[cur_buf][n_row][kk + 16 + tid4 * 4]);
                    mma_m16n8k32_e4m3(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
                }
            }
            if (nxt_s < 4) {
                asm volatile("cp.async.wait_all;\n" ::: "memory");
                __syncthreads();
                cur_buf = nxt_buf;
            }
        }

        const size_t s_off = (size_t)s * H_CONST + h0;
        const float* cs_s = mu_scale + s_off;
        // Phase 1: coalesced 128B uint4 warp-staging of hyper_norm[wm0..wm0+7][h0..h0+63] (zero __syncthreads!)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = lane + it * 32;
            int r = idx >> 3;
            int c8 = (idx & 7) << 3;
            int gm = m0 + wm0 + r;
            uint4 v = (gm < T)
                ? *reinterpret_cast<const uint4*>(hyper_norm + (size_t)gm * HC_DIM + s_off + c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_hn[wid][r][c8]) = v;
        }
        __syncwarp();
        if (gm_r0 < T) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int hc = ni * 8 + tid4 * 2;
                float cs0 = cs_s[hc + 0];
                float cs1 = cs_s[hc + 1];
                __nv_bfloat162 nm = *reinterpret_cast<const __nv_bfloat162*>(&s_hn[wid][group][hc]);
                float2 nmf = __bfloat1622float2(nm);
                float w0 = 1.0f / (1.0f + __expf(-(acc[ni][0] * rs0 * cs0)));
                float w1 = 1.0f / (1.0f + __expf(-(acc[ni][1] * rs0 * cs1)));
                out_acc[ni][0] = fmaf(w0, nmf.x, out_acc[ni][0]);
                out_acc[ni][1] = fmaf(w1, nmf.y, out_acc[ni][1]);
            }
        }
        __syncwarp();
        // Phase 2: coalesced 128B uint4 warp-staging of hyper_norm[wm0+8..wm0+15][h0..h0+63]
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = lane + it * 32;
            int r = idx >> 3;
            int c8 = (idx & 7) << 3;
            int gm = m0 + wm0 + 8 + r;
            uint4 v = (gm < T)
                ? *reinterpret_cast<const uint4*>(hyper_norm + (size_t)gm * HC_DIM + s_off + c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_hn[wid][r][c8]) = v;
        }
        __syncwarp();
        if (gm_r1 < T) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int hc = ni * 8 + tid4 * 2;
                float cs0 = cs_s[hc + 0];
                float cs1 = cs_s[hc + 1];
                __nv_bfloat162 nm = *reinterpret_cast<const __nv_bfloat162*>(&s_hn[wid][group][hc]);
                float2 nmf = __bfloat1622float2(nm);
                float w0 = 1.0f / (1.0f + __expf(-(acc[ni][2] * rs1 * cs0)));
                float w1 = 1.0f / (1.0f + __expf(-(acc[ni][3] * rs1 * cs1)));
                out_acc[ni][2] = fmaf(w0, nmf.x, out_acc[ni][2]);
                out_acc[ni][3] = fmaf(w1, nmf.y, out_acc[ni][3]);
            }
        }
    }

    // Reuse dead s_A as [64][64] BF16 staging (8,192 B <= 17,408 B) for coalesced 128-bit st.global.cs stores!
    __syncthreads();
    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(&s_A[0][0]);
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int col = ni * 8 + tid4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_out + (wm0 + group) * 64 + col) =
            __floats2bfloat162_rn(out_acc[ni][0] * 0.25f, out_acc[ni][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(s_out + (wm0 + group + 8) * 64 + col) =
            __floats2bfloat162_rn(out_acc[ni][2] * 0.25f, out_acc[ni][3] * 0.25f);
    }
    __syncthreads();
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int idx = tid + iter * 128;
        int r = idx >> 3;
        int c8 = (idx & 7) << 3;
        int gm = m0 + r;
        if (gm < T) {
            uint4 ov = *reinterpret_cast<const uint4*>(s_out + r * 64 + c8);
            stcs_u4(block_in + (size_t)gm * H_CONST + h0 + c8, ov);
        }
    }
}

// Parallel 256-thread CSR Expert Grouper for Small-T (T <= 64, E <= 512, NO 8-token splitting!)
// group_buf layout (<= 2049 i32 for T=64, top_k=8):
//   [0] = n_u, [1..513] = unique_e, [513..1025] = grp_cnt, [1025..1537] = grp_off, [1537..] = sorted_tk
__global__ void moe_group_small_t_csr_kernel(
    const int32_t* __restrict__ topk_indices,
    int32_t* __restrict__ group_buf,
    int total_slots, int num_experts,
    const int32_t* __restrict__ d_active_t, int top_k
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_cur[512];
    int tid = threadIdx.x;
    int eff_slots = d_active_t ? ((*d_active_t) * top_k) : total_slots;
    if (eff_slots > total_slots) eff_slots = total_slots;
    for (int e = tid; e < num_experts; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < eff_slots; i += blockDim.x) {
        int e = topk_indices[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int n_u = 0;
        int acc = 0;
        for (int e = 0; e < num_experts; ++e) {
            int c = s_cnt[e];
            if (c > 0) {
                group_buf[1 + n_u] = e;
                group_buf[513 + n_u] = c;
                group_buf[1025 + n_u] = acc;
                s_off[e] = acc;
                s_cur[e] = acc;
                acc += c;
                n_u++;
            } else {
                s_off[e] = 0;
                s_cur[e] = 0;
            }
        }
        group_buf[0] = n_u;
        group_buf[4096] = 0; // dynamic work-stealing counter for W1
        group_buf[4097] = 0; // dynamic work-stealing counter for W2
    }
    __syncthreads();
    int32_t* sorted_tk = group_buf + 1537;
    for (int i = tid; i < eff_slots; i += blockDim.x) {
        int e = topk_indices[i];
        if (e >= 0 && e < num_experts) {
            int pos = atomicAdd(&s_cur[e], 1);
            sorted_tk[pos] = i;
        }
    }
}

// Transposed Blackwell m16n8k64 NVFP4 Small-T Grouped MoE W1 + SiLU + NVFP4 Quantize
// A = W[64, K] (16 rows/warp x 4 warps = 100% full M!), B = X[cnt, K] (up to 16 tokens in 2 N-tiles per weight pass!)
// Works for H=2048, inter_dim=512 (general H%128==0, inter_dim%64==0). Zero epilogue SMEM!
__global__ void __launch_bounds__(128, 3) moe_nvfp4_w1_silu_mma_small_t_kernel(
    const uint8_t* __restrict__ x_fp4,      // [T, H/2]
    const uint8_t* __restrict__ x_sc,       // [T, H/16]
    int32_t*       __restrict__ group_buf,  // CSR + dynamic work counter at [4096]
    const uint8_t* __restrict__ w_gate_up,  // [E, 2*inter, H/2]
    const uint8_t* __restrict__ s_gate_up,  // [E, 2*inter, H/16]
    const float*   __restrict__ s2_gate,    // [E]
    const float*   __restrict__ s2_up,      // [E]
    uint8_t*       __restrict__ inter_fp4,  // [T*top_k, inter/2]
    uint8_t*       __restrict__ inter_sc,   // [T*top_k, inter/16]
    int top_k, int H, int inter_dim
) {
    const int n_u = group_buf[0];
    const int n_c_tiles = inter_dim >> 6;
    const int total_work = n_u * n_c_tiles;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g = lane & 3;
    const int ldm_a_r = lane & 15;
    const int ldm_a_c16 = (lane >> 4) & 1;
    const int ldm_b_r = lane & 7;
    const int ldm_b_c16 = (lane >> 3) & 1;

    const int row_bytes = H >> 1;
    const int row_sc = H >> 4;
    const int k_iters = H >> 7; // K=128 (64 bytes) per iter -> 16 iters for H=2048
    const int inter_bytes = inter_dim >> 1;
    const int inter_sc_stride = inter_dim >> 4;

    __shared__ __align__(16) uint8_t s_Wg[2][64][64];
    __shared__ __align__(16) uint8_t s_Wu[2][64][64];
    __shared__ __align__(16) uint8_t s_Wgs[2][64][8];
    __shared__ __align__(16) uint8_t s_Wus[2][64][8];
    __shared__ __align__(16) uint8_t s_X[2][16][64];
    __shared__ __align__(16) uint8_t s_Xs[2][16][8];
    __shared__ int32_t s_tk[16];
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_work;

    while (true) {
        if (tid == 0) s_work = atomicAdd(&group_buf[4096], 1);
        __syncthreads();
        int work = s_work;
        if (work >= total_work) break;
        const int g = work / n_c_tiles;
        const int c0 = (work - g * n_c_tiles) * 64;
        const int e = group_buf[1 + g];
        const int cnt_tot = group_buf[513 + g];
        const int grp_off = group_buf[1025 + g];
        const int32_t* gtk = group_buf + 1537 + grp_off;

        const uint8_t* w_g = w_gate_up + ((size_t)e * (2 * inter_dim) + c0) * row_bytes;
        const uint8_t* w_u = w_gate_up + ((size_t)e * (2 * inter_dim) + inter_dim + c0) * row_bytes;
        const uint8_t* sc_g = s_gate_up + ((size_t)e * (2 * inter_dim) + c0) * row_sc;
        const uint8_t* sc_u = s_gate_up + ((size_t)e * (2 * inter_dim) + inter_dim + c0) * row_sc;
        const float sc_g_tot = s2_gate[e] * NVFP4_ACT_S2;
        const float sc_u_tot = s2_up[e] * NVFP4_ACT_S2;

        for (int t_base = 0; t_base < cnt_tot; t_base += 16) {
            const int m_cur = min(16, cnt_tot - t_base);
            const int n_tiles = (m_cur > 8) ? 2 : 1;
            if (tid < 16) {
                int tk = (tid < m_cur) ? gtk[t_base + tid] : 0;
                s_tk[tid] = tk;
                s_tok[tid] = tk / top_k;
            }
            __syncthreads();

            auto load_stage = [&](int st, int k_it) {
                int kb = k_it * 64;
                int ks = k_it * 8;
                #pragma unroll
                for (int idx = tid; idx < 256; idx += 128) {
                    int r = idx >> 2;
                    int c16 = idx & 3;
                    int swz = c16 ^ ((r >> 1) & 3);
                    qwen4_cp_async_cg_16(&s_Wg[st][r][swz * 16], w_g + (size_t)r * row_bytes + kb + c16 * 16, true);
                    qwen4_cp_async_cg_16(&s_Wu[st][r][swz * 16], w_u + (size_t)r * row_bytes + kb + c16 * 16, true);
                }
                if (tid < 64) {
                    int r = tid >> 2;
                    int c16 = tid & 3;
                    int swz = c16 ^ ((r >> 1) & 3);
                    const void* xp = (r < m_cur) ? (const void*)(x_fp4 + (size_t)s_tok[r] * row_bytes + kb + c16 * 16) : (const void*)x_fp4;
                    qwen4_cp_async_cg_16(&s_X[st][r][swz * 16], xp, r < m_cur);
                }
                qwen4_cp_async_commit();
                if (tid < 64) {
                    *reinterpret_cast<uint2*>(&s_Wgs[st][tid][0]) = *reinterpret_cast<const uint2*>(sc_g + (size_t)tid * row_sc + ks);
                    *reinterpret_cast<uint2*>(&s_Wus[st][tid][0]) = *reinterpret_cast<const uint2*>(sc_u + (size_t)tid * row_sc + ks);
                }
                if (tid >= 64 && tid < 80) {
                    int r = tid - 64;
                    *reinterpret_cast<uint2*>(&s_Xs[st][r][0]) = (r < m_cur)
                        ? *reinterpret_cast<const uint2*>(x_sc + (size_t)s_tok[r] * row_sc + ks)
                        : make_uint2(0, 0);
                }
            };

            float acc_g[2][4] = {{0,0,0,0},{0,0,0,0}};
            float acc_u[2][4] = {{0,0,0,0},{0,0,0,0}};

            load_stage(0, 0);
            qwen4_cp_async_wait<0>();
            __syncthreads();

            for (int k_it = 0; k_it < k_iters; ++k_it) {
                int cur = k_it & 1;
                int nxt = cur ^ 1;
                if (k_it + 1 < k_iters) load_stage(nxt, k_it + 1);

                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    int wr0 = wid * 16 + groupID;
                    uint32_t sfag = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Wgs[cur][wr0][b * 4])
                                  : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_Wgs[cur][wr0 + 8][b * 4]) : 0u);
                    uint32_t sfau = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Wus[cur][wr0][b * 4])
                                  : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_Wus[cur][wr0 + 8][b * 4]) : 0u);

                    int ar = wid * 16 + ldm_a_r;
                    int swz_a = (b * 2 + ldm_a_c16) ^ ((ar >> 1) & 3);
                    uint32_t ag0, ag1, ag2, ag3, au0, au1, au2, au3;
                    uint32_t ag_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_Wg[cur][ar][swz_a << 4]));
                    uint32_t au_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_Wu[cur][ar][swz_a << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(ag0), "=r"(ag1), "=r"(ag2), "=r"(ag3) : "r"(ag_addr));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(au0), "=r"(au1), "=r"(au2), "=r"(au3) : "r"(au_addr));

                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        if (nt >= n_tiles) break;
                        int br = nt * 8 + ldm_b_r;
                        int swz_b = (b * 2 + ldm_b_c16) ^ ((br >> 1) & 3);
                        uint32_t b0, b1;
                        uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_X[cur][br][swz_b << 4]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(b_addr));
                        uint32_t sfb = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Xs[cur][nt * 8 + groupID][b * 4]) : 0u;
                        qwen4_mma_m16n8k64_nvf4(acc_g[nt][0], acc_g[nt][1], acc_g[nt][2], acc_g[nt][3], ag0, ag1, ag2, ag3, b0, b1, sfag, sfb);
                        qwen4_mma_m16n8k64_nvf4(acc_u[nt][0], acc_u[nt][1], acc_u[nt][2], acc_u[nt][3], au0, au1, au2, au3, b0, b1, sfau, sfb);
                    }
                }
                if (k_it + 1 < k_iters) {
                    qwen4_cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Zero-SMEM epilogue: SiLU(gate)*up -> 16-elem NVFP4 block quantize across groupID=0..7!
            const int blk_idx = (c0 >> 4) + wid; // 16 rows per warp = 1 exact NVFP4 block!
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if (nt >= n_tiles) break;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int col = nt * 8 + tid_g * 2 + sub;
                    float g0 = acc_g[nt][sub]     * sc_g_tot;
                    float u0 = acc_u[nt][sub]     * sc_u_tot;
                    float g1 = acc_g[nt][sub + 2] * sc_g_tot;
                    float u1 = acc_u[nt][sub + 2] * sc_u_tot;
                    float v0 = (g0 / (1.0f + __expf(-g0))) * u0; // row groupID
                    float v1 = (g1 / (1.0f + __expf(-g1))) * u1; // row groupID + 8

                    float bm = fmaxf(fabsf(v0), fabsf(v1));
                    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 16));
                    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
                    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
                    float raw_sc = bm / (6.0f * NVFP4_ACT_S2);
                    if (raw_sc > 448.0f) raw_sc = 448.0f;
                    __nv_fp8_e4m3 qsc(raw_sc);
                    float eff_sc = float(qsc) * NVFP4_ACT_S2;
                    float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
                    float q0 = v0 * inv_sc;
                    float q1 = v1 * inv_sc;
                    float q0_p = __shfl_xor_sync(0xffffffffu, q0, 4); // partner row groupID ^ 1
                    float q1_p = __shfl_xor_sync(0xffffffffu, q1, 4);
                    uint8_t b_lo = qwen4_cvt_f32x2_to_e2m1x2(q0, q0_p);
                    uint8_t b_hi = qwen4_cvt_f32x2_to_e2m1x2(q1, q1_p);
                    if (col < m_cur) {
                        int tk = s_tk[col];
                        if ((groupID & 1) == 0) {
                            size_t out_off = (size_t)tk * inter_bytes + (size_t)blk_idx * 8;
                            int pair_i = groupID >> 1; // 0..3
                            inter_fp4[out_off + pair_i] = b_lo;
                            inter_fp4[out_off + 4 + pair_i] = b_hi;
                        }
                        if (groupID == 0) {
                            inter_sc[(size_t)tk * inter_sc_stride + blk_idx] = qsc.__x;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Transposed Blackwell m16n8k64 NVFP4 Small-T Grouped MoE W2 Down-Proj -> coalesced float4 into slot_acc_f32 [T*top_k, H] (ZERO atomics, 100% deterministic!)
__global__ void __launch_bounds__(128, 4) moe_nvfp4_w2_mma_small_t_kernel(
    const uint8_t* __restrict__ inter_fp4,     // [T*top_k, inter/2]
    const uint8_t* __restrict__ inter_sc,      // [T*top_k, inter/16]
    int32_t*       __restrict__ group_buf,     // CSR + dynamic work counter at [4097]
    const float*   __restrict__ topk_weights,  // [T*top_k]
    const uint8_t* __restrict__ w_down,        // [E, H, inter/2]
    const uint8_t* __restrict__ s_down,        // [E, H, inter/16]
    const float*   __restrict__ s2_down,       // [E]
    float*         __restrict__ slot_acc_f32,  // [T*top_k, H] L2-hot FP32 per-slot output
    int top_k, int H, int inter_dim
) {
    const int n_u = group_buf[0];
    const int n_h_tiles = H >> 6;
    const int total_work = n_u * n_h_tiles;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g = lane & 3;
    const int ldm_a_r = lane & 15;
    const int ldm_a_c16 = (lane >> 4) & 1;
    const int ldm_b_r = lane & 7;
    const int ldm_b_c16 = (lane >> 3) & 1;

    const int row_bytes = inter_dim >> 1;
    const int row_sc = inter_dim >> 4;
    const int k_iters = inter_dim >> 7; // 4 iters for inter_dim=512

    __shared__ __align__(16) uint8_t s_W[2][64][64];
    __shared__ __align__(16) uint8_t s_Ws[2][64][8];
    __shared__ __align__(16) uint8_t s_X[2][16][64];
    __shared__ __align__(16) uint8_t s_Xs[2][16][8];
    __shared__ int32_t s_tk[16];
    __shared__ float s_wt[16];
    __shared__ int32_t s_work;

    while (true) {
        if (tid == 0) s_work = atomicAdd(&group_buf[4097], 1);
        __syncthreads();
        int work = s_work;
        if (work >= total_work) break;
        const int g = work / n_h_tiles;
        const int h0 = (work - g * n_h_tiles) * 64;
        const int e = group_buf[1 + g];
        const int cnt_tot = group_buf[513 + g];
        const int grp_off = group_buf[1025 + g];
        const int32_t* gtk = group_buf + 1537 + grp_off;

        const uint8_t* w_d = w_down + ((size_t)e * H + h0) * row_bytes;
        const uint8_t* sc_d = s_down + ((size_t)e * H + h0) * row_sc;
        const float sc_e = s2_down[e] * NVFP4_ACT_S2;

        for (int t_base = 0; t_base < cnt_tot; t_base += 16) {
            const int m_cur = min(16, cnt_tot - t_base);
            const int n_tiles = (m_cur > 8) ? 2 : 1;
            if (tid < 16) {
                int tk = (tid < m_cur) ? gtk[t_base + tid] : 0;
                s_tk[tid] = tk;
                s_wt[tid] = (tid < m_cur) ? (topk_weights[tk] * sc_e) : 0.0f;
            }
            __syncthreads();

            auto load_stage = [&](int st, int k_it) {
                int kb = k_it * 64;
                int ks = k_it * 8;
                #pragma unroll
                for (int idx = tid; idx < 256; idx += 128) {
                    int r = idx >> 2;
                    int c16 = idx & 3;
                    int swz = c16 ^ ((r >> 1) & 3);
                    qwen4_cp_async_cg_16(&s_W[st][r][swz * 16], w_d + (size_t)r * row_bytes + kb + c16 * 16, true);
                }
                if (tid < 64) {
                    int r = tid >> 2;
                    int c16 = tid & 3;
                    int swz = c16 ^ ((r >> 1) & 3);
                    const void* xp = (r < m_cur) ? (const void*)(inter_fp4 + (size_t)s_tk[r] * row_bytes + kb + c16 * 16) : (const void*)inter_fp4;
                    qwen4_cp_async_cg_16(&s_X[st][r][swz * 16], xp, r < m_cur);
                }
                qwen4_cp_async_commit();
                if (tid < 64) {
                    *reinterpret_cast<uint2*>(&s_Ws[st][tid][0]) = *reinterpret_cast<const uint2*>(sc_d + (size_t)tid * row_sc + ks);
                }
                if (tid >= 64 && tid < 80) {
                    int r = tid - 64;
                    *reinterpret_cast<uint2*>(&s_Xs[st][r][0]) = (r < m_cur)
                        ? *reinterpret_cast<const uint2*>(inter_sc + (size_t)s_tk[r] * row_sc + ks)
                        : make_uint2(0, 0);
                }
            };

            float acc[2][4] = {{0,0,0,0},{0,0,0,0}};

            load_stage(0, 0);
            qwen4_cp_async_wait<0>();
            __syncthreads();

            for (int k_it = 0; k_it < k_iters; ++k_it) {
                int cur = k_it & 1;
                int nxt = cur ^ 1;
                if (k_it + 1 < k_iters) load_stage(nxt, k_it + 1);

                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    int wr0 = wid * 16 + groupID;
                    uint32_t sfa = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Ws[cur][wr0][b * 4])
                                 : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_Ws[cur][wr0 + 8][b * 4]) : 0u);
                    int ar = wid * 16 + ldm_a_r;
                    int swz_a = (b * 2 + ldm_a_c16) ^ ((ar >> 1) & 3);
                    uint32_t a0, a1, a2, a3;
                    uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_W[cur][ar][swz_a << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        if (nt >= n_tiles) break;
                        int br = nt * 8 + ldm_b_r;
                        int swz_b = (b * 2 + ldm_b_c16) ^ ((br >> 1) & 3);
                        uint32_t b0, b1;
                        uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_X[cur][br][swz_b << 4]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(b_addr));
                        uint32_t sfb = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Xs[cur][nt * 8 + groupID][b * 4]) : 0u;
                        qwen4_mma_m16n8k64_nvf4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
                if (k_it + 1 < k_iters) {
                    qwen4_cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Coalesced SMEM-staged 16-byte float4 stores into slot_acc_f32 [T*top_k, H] (ZERO atomics, 100% deterministic!)
            __syncthreads();
            float (*s_out)[64] = reinterpret_cast<float (*)[64]>(&s_W[0][0][0]);
            const int r0_loc = wid * 16 + groupID;
            const int r1_loc = r0_loc + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if (nt >= n_tiles) break;
                int c_even = nt * 8 + tid_g * 2;
                int c_odd  = c_even + 1;
                if (c_even < m_cur) {
                    float w = s_wt[c_even];
                    s_out[c_even][r0_loc] = acc[nt][0] * w;
                    s_out[c_even][r1_loc] = acc[nt][2] * w;
                }
                if (c_odd < m_cur) {
                    float w = s_wt[c_odd];
                    s_out[c_odd][r0_loc] = acc[nt][1] * w;
                    s_out[c_odd][r1_loc] = acc[nt][3] * w;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < m_cur * 16; idx += 128) {
                int r = idx >> 4;
                int c4 = (idx & 15) << 2;
                int tk = s_tk[r];
                *reinterpret_cast<float4*>(slot_acc_f32 + (size_t)tk * H + h0 + c4) =
                    *reinterpret_cast<const float4*>(&s_out[r][c4]);
            }
            __syncthreads();
        }
    }
}

__global__ void moe_reduce_slots_f32_to_bf16_vec4_kernel(
    const float*   __restrict__ slot_acc_f32, // [T * top_k, H] f32
    const __nv_bfloat16* __restrict__ shared_out,   // [T, H] bf16 (optional)
    const __nv_bfloat16* __restrict__ shared_logit, // [T] bf16 (optional)
    __nv_bfloat16* __restrict__ dst_bf16,     // [T, H] bf16
    int T, const int32_t* __restrict__ d_active_t, int top_k, int H
) {
    const int n_vec4_row = H >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * n_vec4_row) return;
    const int tok = idx / n_vec4_row;
    const int c4 = (idx - tok * n_vec4_row) << 2;
    const int active_t = d_active_t ? *d_active_t : T;
    if (tok >= active_t) {
        reinterpret_cast<uint2*>(dst_bf16)[idx] = make_uint2(0u, 0u);
        return;
    }
    const float* base = slot_acc_f32 + (size_t)tok * top_k * H + c4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (top_k == 8) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 v = *reinterpret_cast<const float4*>(base + (size_t)k * H);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
    } else if (top_k == 10) {
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            float4 v = *reinterpret_cast<const float4*>(base + (size_t)k * H);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            float4 v = *reinterpret_cast<const float4*>(base + (size_t)k * H);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
    }
    if (shared_out != nullptr && shared_logit != nullptr) {
        float g = 1.0f / (1.0f + __expf(-__bfloat162float(shared_logit[tok])));
        uint2 sh2 = reinterpret_cast<const uint2*>(shared_out)[idx];
        const __nv_bfloat162* shb = reinterpret_cast<const __nv_bfloat162*>(&sh2);
        float2 sf0 = __bfloat1622float2(shb[0]);
        float2 sf1 = __bfloat1622float2(shb[1]);
        s0 = fmaf(g, sf0.x, s0);
        s1 = fmaf(g, sf0.y, s1);
        s2 = fmaf(g, sf1.x, s2);
        s3 = fmaf(g, sf1.y, s3);
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(s2, s3);
    uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    reinterpret_cast<uint2*>(dst_bf16)[idx] = packed;
}

// Fused HC inject + Group-RMSNorm (1+w) + next block_inject + NVFP4 swizzled quantize for H=2048 (4 tokens/CTA -> 4x norm_w & inj_w reuse, streaming hyper R/W!)
template<bool DO_INJECT>
__global__ void hc_inject_group_rmsnorm_1pw_to_nvfp4_swz_h2048_kernel(
    __nv_bfloat16* __restrict__ hyper,           // [T, 8192] (in/out)
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048] (if DO_INJECT)
    const __nv_bfloat16* __restrict__ inj_pre,   // [T, 4]    (if DO_INJECT)
    const __nv_bfloat16* __restrict__ norm_w,    // [8192]
    const __nv_bfloat16* __restrict__ inj_w,     // [4, 8192] optional next block_inject_weight
    __nv_bfloat16* __restrict__ inj_out,         // [T, 4]    optional next hc_inj_pre (may alias inj_pre!)
    __nv_bfloat16* __restrict__ out_bf16,        // [T, 8192]
    uint8_t* __restrict__ dst_fp4,               // [T, 4096]
    uint8_t* __restrict__ dst_scale_swz,         // swizzled UE4M3 for [T, 512]
    int T, float eps
) {
    const int tid = threadIdx.x; // 0..511 (4 groups x 128 threads, 16 elems = 1 NVFP4 block per thread)
    const int g = tid >> 7;      // 0..3
    const int b_loc = tid & 127; // 0..127
    const int wid_g = b_loc >> 5;// 0..3
    const int wid = tid >> 5;    // 0..15
    const int lane = tid & 31;
    const int c0 = b_loc << 4;   // 0..2032
    const size_t g_off = (size_t)g * 2048 + c0;
    const int b_global = g * 128 + b_loc;

    const int t0 = blockIdx.x * 4;
    const int t_end = min(t0 + 4, T);

    // Preload norm_w and inj_w[0..3] ONCE per 4 tokens -> 4x less L2 weight traffic!
    const uint4 w0 = *reinterpret_cast<const uint4*>(norm_w + g_off);
    const uint4 w1 = *reinterpret_cast<const uint4*>(norm_w + g_off + 8);
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    uint4 iw0_arr[4], iw1_arr[4];
    if (inj_w != nullptr) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            iw0_arr[c] = *reinterpret_cast<const uint4*>(inj_w + (size_t)c * 8192 + g_off);
            iw1_arr[c] = *reinterpret_cast<const uint4*>(inj_w + (size_t)c * 8192 + g_off + 8);
        }
    }

    __shared__ float s_sq[4][4];
    __shared__ float s_inj[4][16];

    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);

    for (int t = t0; t < t_end; ++t) {
        const size_t row_off = (size_t)t * 8192 + g_off;
        uint4 h0 = ldcs_u4(hyper + row_off);
        uint4 h1 = ldcs_u4(hyper + row_off + 8);
        const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&h1);

        float xf[16];
        if constexpr (DO_INJECT) {
            float ip = __bfloat162float(inj_pre[(size_t)t * 4 + g]) * 0.25f;
            float inj_s = 2.0f / (1.0f + __expf(-ip));
            uint4 bo0 = ldcs_u4(block_out + (size_t)t * 2048 + c0);
            uint4 bo1 = ldcs_u4(block_out + (size_t)t * 2048 + c0 + 8);
            const __nv_bfloat162* bb0 = reinterpret_cast<const __nv_bfloat162*>(&bo0);
            const __nv_bfloat162* bb1 = reinterpret_cast<const __nv_bfloat162*>(&bo1);
            uint4 nh0, nh1;
            __nv_bfloat162* nhb0 = reinterpret_cast<__nv_bfloat162*>(&nh0);
            __nv_bfloat162* nhb1 = reinterpret_cast<__nv_bfloat162*>(&nh1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb0[j]);
                float2 bf = __bfloat1622float2(bb0[j]);
                nhb0[j] = __floats2bfloat162_rn(fmaf(inj_s, bf.x, hf.x), fmaf(inj_s, bf.y, hf.y));
                float2 r0 = __bfloat1622float2(nhb0[j]);
                xf[j * 2 + 0] = r0.x; xf[j * 2 + 1] = r0.y;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb1[j]);
                float2 bf = __bfloat1622float2(bb1[j]);
                nhb1[j] = __floats2bfloat162_rn(fmaf(inj_s, bf.x, hf.x), fmaf(inj_s, bf.y, hf.y));
                float2 r1 = __bfloat1622float2(nhb1[j]);
                xf[8 + j * 2 + 0] = r1.x; xf[8 + j * 2 + 1] = r1.y;
            }
            stcs_u4(hyper + row_off, nh0);
            stcs_u4(hyper + row_off + 8, nh1);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(hb0[j]);
                float2 f1 = __bfloat1622float2(hb1[j]);
                xf[j * 2 + 0] = f0.x; xf[j * 2 + 1] = f0.y;
                xf[8 + j * 2 + 0] = f1.x; xf[8 + j * 2 + 1] = f1.y;
            }
        }

        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sq = fmaf(xf[k], xf[k], sq);
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_sq[g][wid_g] = sq;
        __syncthreads();
        float g_sq = s_sq[g][0] + s_sq[g][1] + s_sq[g][2] + s_sq[g][3];
        float inv_rms = rsqrtf(g_sq * (1.0f / 2048.0f) + eps);

        uint4 o0, o1;
        __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        float yf[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb0[j]);
            float y0 = xf[j * 2 + 0] * inv_rms * (1.0f + wf.x);
            float y1 = xf[j * 2 + 1] * inv_rms * (1.0f + wf.y);
            ob0[j] = __floats2bfloat162_rn(y0, y1);
            yf[j * 2 + 0] = y0; yf[j * 2 + 1] = y1;
            bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb1[j]);
            float y0 = xf[8 + j * 2 + 0] * inv_rms * (1.0f + wf.x);
            float y1 = xf[8 + j * 2 + 1] * inv_rms * (1.0f + wf.y);
            ob1[j] = __floats2bfloat162_rn(y0, y1);
            yf[8 + j * 2 + 0] = y0; yf[8 + j * 2 + 1] = y1;
            bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        *reinterpret_cast<uint4*>(out_bf16 + row_off) = o0;
        *reinterpret_cast<uint4*>(out_bf16 + row_off + 8) = o1;

        // Hardware PTX NVFP4 quantize + swizzled UE4M3 scale
        float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
        __nv_fp8_e4m3 qsc(raw_sc);
        dst_scale_swz[swizzle_ue4m3_idx(t, b_global, 128)] = qsc.__x;
        float eff_sc = (float)qsc * s2;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        uint8_t out_b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_b[j] = qwen4_cvt_f32x2_to_e2m1x2(yf[j * 2 + 0] * inv_sc, yf[j * 2 + 1] * inv_sc);
        }
        reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * 4096)[b_global] = *reinterpret_cast<const uint2*>(out_b);

        if (inj_w != nullptr) {
            float inj_acc[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const __nv_bfloat162* ib0 = reinterpret_cast<const __nv_bfloat162*>(&iw0_arr[c]);
                const __nv_bfloat162* ib1 = reinterpret_cast<const __nv_bfloat162*>(&iw1_arr[c]);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(ib0[j]);
                    float2 f1 = __bfloat1622float2(ib1[j]);
                    acc = fmaf(yf[j * 2 + 0], f0.x, fmaf(yf[j * 2 + 1], f0.y, acc));
                    acc = fmaf(yf[8 + j * 2 + 0], f1.x, fmaf(yf[8 + j * 2 + 1], f1.y, acc));
                }
                inj_acc[c] = warp_reduce_sum(acc);
            }
            if (lane == 0) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) s_inj[c][wid] = inj_acc[c];
            }
            __syncthreads();
            if (tid < 4) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 16; ++w) tot += s_inj[tid][w];
                inj_out[(size_t)t * 4 + tid] = __float2bfloat16(tot);
            }
        }
        if (t + 1 < t_end) __syncthreads();
    }
}

// Fused scale_rows + hc_scale_silu + linear NVFP4 quantize for hc_mid [T, 256] (feeds hc_mix_up_streams_tc_nvfp4!)
__global__ void scale_rows_hc_silu_to_nvfp4_linear_k256_kernel(
    const __nv_bfloat16* __restrict__ src,     // [T, 256]
    const float* __restrict__ col_scale,       // [256]
    uint8_t* __restrict__ dst_fp4,             // [T, 128]
    uint8_t* __restrict__ dst_scale_lin,       // [T, 16] linear UE4M3
    int T, float inv_hc
) {
    int t = blockIdx.x * 8 + (threadIdx.x >> 4);
    int blk = threadIdx.x & 15;
    if (t >= T) return;
    int c0 = blk * 16;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)t * 256 + c0);
    uint4 sv0 = s4[0], sv1 = s4[1];
    const __nv_bfloat162* sb0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
    const __nv_bfloat162* sb1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
    const float* cs = col_scale + c0;
    float mult = NVFP4_ACT_S2 * inv_hc;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(sb0[j]);
        float v0 = fx.x * cs[j * 2 + 0] * mult;
        float v1 = fx.y * cs[j * 2 + 1] * mult;
        float y0 = v0 / (1.0f + __expf(-v0));
        float y1 = v1 / (1.0f + __expf(-v1));
        vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(sb1[j]);
        float v0 = fx.x * cs[8 + j * 2 + 0] * mult;
        float v1 = fx.y * cs[8 + j * 2 + 1] * mult;
        float y0 = v0 / (1.0f + __expf(-v0));
        float y1 = v1 / (1.0f + __expf(-v1));
        vals[8 + j * 2 + 0] = y0; vals[8 + j * 2 + 1] = y1;
        bmax = fmaxf(bmax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    constexpr float s2 = NVFP4_ACT_S2;
    constexpr float inv_6_s2 = 1.0f / (6.0f * s2);
    float raw_sc = fmaxf(bmax * inv_6_s2, 1e-12f);
    __nv_fp8_e4m3 qsc(raw_sc);
    dst_scale_lin[(size_t)t * 16 + blk] = qsc.__x;
    float eff_sc = (float)qsc * s2;
    float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    uint8_t out_b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_b[j] = qwen4_cvt_f32x2_to_e2m1x2(vals[j * 2 + 0] * inv_sc, vals[j * 2 + 1] * inv_sc);
    }
    *reinterpret_cast<uint2*>(dst_fp4 + (size_t)t * 128 + blk * 8) = *reinterpret_cast<const uint2*>(out_b);
}

// Fused Native Blackwell m16n8k64 NVFP4 Tensor-Core HC mix_up + stream-mixing (350 TFLOPS, ZERO hc_mix_pre DRAM!)
template <int H_CONST, int K_MID>
__global__ void __launch_bounds__(128, 3) hc_mix_up_streams_tc_nvfp4_kernel(
    const uint8_t*       __restrict__ mid_fp4,     // [T, K_MID/2] E2M1
    const uint8_t*       __restrict__ mid_sc,      // [T, K_MID/16] linear UE4M3
    const uint8_t*       __restrict__ mu_fp4,      // [4*H_CONST, K_MID/2] E2M1
    const uint8_t*       __restrict__ mu_sc,       // [4*H_CONST, K_MID/16] linear UE4M3
    const float*         __restrict__ mu_row_sc,   // [4*H_CONST] f32
    const __nv_bfloat16* __restrict__ hyper_norm,  // [T, 4*H_CONST] BF16
    __nv_bfloat16*       __restrict__ block_in,    // [T, H_CONST] BF16
    int T
) {
    static_assert(K_MID == 256, "K_MID must be 256");
    constexpr int HC_DIM = 4 * H_CONST;
    constexpr int ROW_BYTES = K_MID >> 1; // 128
    constexpr int ROW_SC = K_MID >> 4;    // 16

    __shared__ __align__(16) uint8_t s_A[2][64][64];   // 8,192 B (k_it=0,1 of mid_fp4)
    __shared__ __align__(16) uint8_t s_As[2][64][8];   // 1,024 B (k_it=0,1 of mid_sc)
    __shared__ __align__(16) uint8_t s_B[2][64][64];   // 8,192 B double-buffered mu_fp4
    __shared__ __align__(16) uint8_t s_Bs[2][64][8];   // 1,024 B double-buffered mu_sc
    __shared__ __align__(16) __nv_bfloat16 s_hn[4][8][64]; // 4,096 B per-warp coalesced hyper_norm staging

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g = lane & 3;
    const int ldm_a_r = lane & 15;
    const int ldm_a_c16 = (lane >> 4) & 1;
    const int ldm_b_r = lane & 7;
    const int ldm_b_c16 = (lane >> 3) & 1;

    const int h0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    const int wm0 = wid * 16;
    const int gm_r0 = m0 + wm0 + groupID;
    const int gm_r1 = gm_r0 + 8;

    // Load all 64x256 of mid_fp4 + mid_sc ONCE for all 4 streams!
    #pragma unroll
    for (int k_it = 0; k_it < 2; ++k_it) {
        int kb = k_it * 64;
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz = c16 ^ ((r >> 1) & 3);
            int gm = m0 + r;
            const void* srcp = (gm < T) ? (const void*)(mid_fp4 + (size_t)gm * ROW_BYTES + kb + c16 * 16) : (const void*)mid_fp4;
            qwen4_cp_async_cg_16(&s_A[k_it][r][swz * 16], srcp, gm < T);
        }
        if (tid < 64) {
            int gm = m0 + tid;
            *reinterpret_cast<uint2*>(&s_As[k_it][tid][0]) = (gm < T)
                ? *reinterpret_cast<const uint2*>(mid_sc + (size_t)gm * ROW_SC + k_it * 8)
                : make_uint2(0u, 0u);
        }
    }

    auto load_B_stage = [&](int buf, int s_idx, int k_it) {
        const uint8_t* wb = mu_fp4 + (size_t)(s_idx * H_CONST + h0) * ROW_BYTES + k_it * 64;
        const uint8_t* sb = mu_sc  + (size_t)(s_idx * H_CONST + h0) * ROW_SC + k_it * 8;
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz = c16 ^ ((r >> 1) & 3);
            qwen4_cp_async_cg_16(&s_B[buf][r][swz * 16], wb + (size_t)r * ROW_BYTES + c16 * 16, true);
        }
        if (tid < 64) {
            *reinterpret_cast<uint2*>(&s_Bs[buf][tid][0]) = *reinterpret_cast<const uint2*>(sb + (size_t)tid * ROW_SC);
        }
        qwen4_cp_async_commit();
    };

    float out_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        out_acc[ni][0] = out_acc[ni][1] = out_acc[ni][2] = out_acc[ni][3] = 0.0f;
    }

    // Prefetch (s=0, k_it=0) into s_B[0] together with s_A
    load_B_stage(0, 0, 0);
    qwen4_cp_async_wait<0>();
    __syncthreads();

    int cur_buf = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
        }

        #pragma unroll
        for (int k_it = 0; k_it < 2; ++k_it) {
            int nxt_buf = cur_buf ^ 1;
            int nxt_k = (k_it == 0) ? 1 : 0;
            int nxt_s = (k_it == 0) ? s : (s + 1);
            if (nxt_s < 4) {
                load_B_stage(nxt_buf, nxt_s, nxt_k);
            }

            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                int mr0 = wm0 + groupID;
                uint32_t sfa = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_As[k_it][mr0][b * 4])
                             : ((tid_g == 1) ? *reinterpret_cast<const uint32_t*>(&s_As[k_it][mr0 + 8][b * 4]) : 0u);
                int ar = wm0 + ldm_a_r;
                int swz_a = (b * 2 + ldm_a_c16) ^ ((ar >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_A[k_it][ar][swz_a << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int br = ni * 8 + ldm_b_r;
                    int swz_b = (b * 2 + ldm_b_c16) ^ ((br >> 1) & 3);
                    uint32_t b0, b1;
                    uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_B[cur_buf][br][swz_b << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(b_addr));
                    uint32_t sfb = (tid_g == 0) ? *reinterpret_cast<const uint32_t*>(&s_Bs[cur_buf][ni * 8 + groupID][b * 4]) : 0u;
                    qwen4_mma_m16n8k64_nvf4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }

            if (nxt_s < 4) {
                qwen4_cp_async_wait<0>();
                __syncthreads();
                cur_buf = nxt_buf;
            }
        }

        const size_t s_off = (size_t)s * H_CONST + h0;
        const float* cs_s = mu_row_sc + s_off;
        // Phase 1: coalesced 128B uint4 warp-staging of hyper_norm[wm0..wm0+7][h0..h0+63]
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = lane + it * 32;
            int r = idx >> 3;
            int c8 = (idx & 7) << 3;
            int gm = m0 + wm0 + r;
            uint4 v = (gm < T)
                ? *reinterpret_cast<const uint4*>(hyper_norm + (size_t)gm * HC_DIM + s_off + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_hn[wid][r][c8]) = v;
        }
        __syncwarp();
        if (gm_r0 < T) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int hc = ni * 8 + tid_g * 2;
                float cs0 = cs_s[hc + 0] * NVFP4_ACT_S2;
                float cs1 = cs_s[hc + 1] * NVFP4_ACT_S2;
                __nv_bfloat162 nm = *reinterpret_cast<const __nv_bfloat162*>(&s_hn[wid][groupID][hc]);
                float2 nmf = __bfloat1622float2(nm);
                float w0 = 1.0f / (1.0f + __expf(-(acc[ni][0] * cs0)));
                float w1 = 1.0f / (1.0f + __expf(-(acc[ni][1] * cs1)));
                out_acc[ni][0] = fmaf(w0, nmf.x, out_acc[ni][0]);
                out_acc[ni][1] = fmaf(w1, nmf.y, out_acc[ni][1]);
            }
        }
        __syncwarp();
        // Phase 2: coalesced 128B uint4 warp-staging of hyper_norm[wm0+8..wm0+15][h0..h0+63]
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = lane + it * 32;
            int r = idx >> 3;
            int c8 = (idx & 7) << 3;
            int gm = m0 + wm0 + 8 + r;
            uint4 v = (gm < T)
                ? *reinterpret_cast<const uint4*>(hyper_norm + (size_t)gm * HC_DIM + s_off + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_hn[wid][r][c8]) = v;
        }
        __syncwarp();
        if (gm_r1 < T) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int hc = ni * 8 + tid_g * 2;
                float cs0 = cs_s[hc + 0] * NVFP4_ACT_S2;
                float cs1 = cs_s[hc + 1] * NVFP4_ACT_S2;
                __nv_bfloat162 nm = *reinterpret_cast<const __nv_bfloat162*>(&s_hn[wid][groupID][hc]);
                float2 nmf = __bfloat1622float2(nm);
                float w0 = 1.0f / (1.0f + __expf(-(acc[ni][2] * cs0)));
                float w1 = 1.0f / (1.0f + __expf(-(acc[ni][3] * cs1)));
                out_acc[ni][2] = fmaf(w0, nmf.x, out_acc[ni][2]);
                out_acc[ni][3] = fmaf(w1, nmf.y, out_acc[ni][3]);
            }
        }
    }

    // Reuse dead s_A (8,192 B) as [64][64] BF16 staging for coalesced 128-bit st.global.cs stores!
    __syncthreads();
    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(&s_A[0][0][0]);
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int col = ni * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_out + (wm0 + groupID) * 64 + col) =
            __floats2bfloat162_rn(out_acc[ni][0] * 0.25f, out_acc[ni][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(s_out + (wm0 + groupID + 8) * 64 + col) =
            __floats2bfloat162_rn(out_acc[ni][2] * 0.25f, out_acc[ni][3] * 0.25f);
    }
    __syncthreads();
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int idx = tid + iter * 128;
        int r = idx >> 3;
        int c8 = (idx & 7) << 3;
        int gm = m0 + r;
        if (gm < T) {
            uint4 ov = *reinterpret_cast<const uint4*>(s_out + r * 64 + c8);
            stcs_u4(block_in + (size_t)gm * H_CONST + h0 + c8, ov);
        }
    }
}

extern "C" {

void launch_hc_inject_group_rmsnorm_1pw_to_nvfp4_swz_h2048(
    void* hyper, const void* block_out, const void* inj_pre, const void* norm_w,
    const void* inj_w, void* inj_out, void* out_bf16,
    uint8_t* dst_fp4, uint8_t* dst_scale_swz, int T, float eps
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        cudaMemsetAsync(dst_scale_swz, 0, (size_t)m_tiles * 128 * 512, g_stream);
    }
    hc_inject_group_rmsnorm_1pw_to_nvfp4_swz_h2048_kernel<true><<<(T + 3) / 4, 512, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)block_out, (const __nv_bfloat16*)inj_pre,
        (const __nv_bfloat16*)norm_w, (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)inj_out,
        (__nv_bfloat16*)out_bf16, dst_fp4, dst_scale_swz, T, eps
    );
}

void launch_group_rmsnorm_1pw_to_nvfp4_swz_h2048(
    const void* hyper, const void* norm_w,
    const void* inj_w, void* inj_out, void* out_bf16,
    uint8_t* dst_fp4, uint8_t* dst_scale_swz, int T, float eps
) {
    if ((T & 127) != 0) {
        int m_tiles = (T + 127) >> 7;
        cudaMemsetAsync(dst_scale_swz, 0, (size_t)m_tiles * 128 * 512, g_stream);
    }
    hc_inject_group_rmsnorm_1pw_to_nvfp4_swz_h2048_kernel<false><<<(T + 3) / 4, 512, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, nullptr, nullptr,
        (const __nv_bfloat16*)norm_w, (const __nv_bfloat16*)inj_w, (__nv_bfloat16*)inj_out,
        (__nv_bfloat16*)out_bf16, dst_fp4, dst_scale_swz, T, eps
    );
}

void launch_scale_rows_hc_silu_to_nvfp4_linear_k256(
    const void* src, const float* col_scale,
    uint8_t* dst_fp4, uint8_t* dst_scale_lin, int T, float inv_hc
) {
    scale_rows_hc_silu_to_nvfp4_linear_k256_kernel<<<(T + 7) / 8, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)src, col_scale, dst_fp4, dst_scale_lin, T, inv_hc
    );
}

void launch_hc_mix_up_streams_tc_nvfp4(
    const uint8_t* mid_fp4, const uint8_t* mid_sc,
    const uint8_t* mu_fp4, const uint8_t* mu_sc, const float* mu_row_sc,
    const void* hyper_norm, void* block_in, int T, int H, int K_mid
) {
    dim3 grid(H / 64, (T + 63) / 64);
    if (H == 2048 && K_mid == 256) {
        hc_mix_up_streams_tc_nvfp4_kernel<2048, 256><<<grid, 128, 0, g_stream>>>(
            mid_fp4, mid_sc, mu_fp4, mu_sc, mu_row_sc,
            (const __nv_bfloat16*)hyper_norm, (__nv_bfloat16*)block_in, T
        );
    }
}

void launch_hc_mix_up_streams_tc_fp8(
    const uint8_t* mid_fp8, const float* mid_scale,
    const uint8_t* mu_fp8, const float* mu_scale,
    const void* hyper_norm, void* block_in, int T, int H, int K_mid
) {
    dim3 grid(H / 64, (T + 63) / 64);
    if (H == 2048 && K_mid == 256) {
        hc_mix_up_streams_tc_fp8_kernel<2048, 256><<<grid, 128, 0, g_stream>>>(
            mid_fp8, mid_scale, mu_fp8, mu_scale,
            (const __nv_bfloat16*)hyper_norm, (__nv_bfloat16*)block_in, T
        );
    } else if (H == 2560 && K_mid == 320) {
        hc_mix_up_streams_tc_fp8_kernel<2560, 320><<<grid, 128, 0, g_stream>>>(
            mid_fp8, mid_scale, mu_fp8, mu_scale,
            (const __nv_bfloat16*)hyper_norm, (__nv_bfloat16*)block_in, T
        );
    }
}

__global__ void ple_gather_fp8_to_bf16_kernel(
    const uint8_t* __restrict__ table_fp8, // [total_rows, head_dim] E4M3
    const uint32_t* __restrict__ row_ids,  // [T * 16]
    __nv_bfloat16* __restrict__ dst_bf16,  // [T, 16 * head_dim]
    int head_dim, float ngram_scale
) {
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const size_t row = (size_t)row_ids[b];
    __nv_fp8_e4m3 q;
    q.__x = table_fp8[row * (size_t)head_dim + d];
    dst_bf16[(size_t)b * (size_t)head_dim + d] = __float2bfloat16((float)q * ngram_scale);
}

void launch_ple_gather_fp8_to_bf16(
    const uint8_t* table_fp8, const uint32_t* row_ids, void* dst_bf16,
    int T, int head_dim, float ngram_scale
) {
    if (T <= 0) return;
    ple_gather_fp8_to_bf16_kernel<<<T * 16, head_dim, 0, g_stream>>>(
        table_fp8, row_ids, (__nv_bfloat16*)dst_bf16, head_dim, ngram_scale
    );
}

void launch_moe_nvfp4_grouped_small_t_mma(
    const void* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_gate_up, const uint8_t* s_gate_up, const float* s2_gate, const float* s2_up,
    const uint8_t* w_down, const uint8_t* s_down, const float* s2_down,
    int32_t* group_buf, uint8_t* x_fp4_buf, uint8_t* x_sc_buf,
    uint8_t* inter_fp4_buf, uint8_t* inter_sc_buf,
    float* slot_acc_f32, void* out_bf16,
    int T, const int32_t* d_active_t, int num_experts, int top_k, int H, int inter_dim
) {
    int total_slots = T * top_k;
    launch_quantize_bf16_to_nvfp4_linear(x_bf16, x_fp4_buf, x_sc_buf, T, H);
    moe_group_small_t_csr_kernel<<<1, 256, 0, g_stream>>>(
        topk_indices, group_buf, total_slots, num_experts, d_active_t, top_k
    );
    moe_nvfp4_w1_silu_mma_small_t_kernel<<<144, 128, 0, g_stream>>>(
        x_fp4_buf, x_sc_buf, group_buf, w_gate_up, s_gate_up, s2_gate, s2_up,
        inter_fp4_buf, inter_sc_buf, top_k, H, inter_dim
    );
    moe_nvfp4_w2_mma_small_t_kernel<<<192, 128, 0, g_stream>>>(
        inter_fp4_buf, inter_sc_buf, group_buf, topk_weights, w_down, s_down, s2_down,
        slot_acc_f32, top_k, H, inter_dim
    );
    int n_vec4 = (T * H) >> 2;
    moe_reduce_slots_f32_to_bf16_vec4_kernel<<<(n_vec4 + 255) / 256, 256, 0, g_stream>>>(
        slot_acc_f32, nullptr, nullptr, (__nv_bfloat16*)out_bf16, T, d_active_t, top_k, H
    );
}

void launch_moe_nvfp4_grouped_small_t_mma_add_shared(
    const void* x_bf16, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_gate_up, const uint8_t* s_gate_up, const float* s2_gate, const float* s2_up,
    const uint8_t* w_down, const uint8_t* s_down, const float* s2_down,
    int32_t* group_buf, uint8_t* x_fp4_buf, uint8_t* x_sc_buf,
    uint8_t* inter_fp4_buf, uint8_t* inter_sc_buf,
    float* slot_acc_f32, const void* shared_out, const void* shared_logit, void* out_bf16,
    int T, const int32_t* d_active_t, int num_experts, int top_k, int H, int inter_dim
) {
    int total_slots = T * top_k;
    launch_quantize_bf16_to_nvfp4_linear(x_bf16, x_fp4_buf, x_sc_buf, T, H);
    moe_group_small_t_csr_kernel<<<1, 256, 0, g_stream>>>(
        topk_indices, group_buf, total_slots, num_experts, d_active_t, top_k
    );
    moe_nvfp4_w1_silu_mma_small_t_kernel<<<144, 128, 0, g_stream>>>(
        x_fp4_buf, x_sc_buf, group_buf, w_gate_up, s_gate_up, s2_gate, s2_up,
        inter_fp4_buf, inter_sc_buf, top_k, H, inter_dim
    );
    moe_nvfp4_w2_mma_small_t_kernel<<<192, 128, 0, g_stream>>>(
        inter_fp4_buf, inter_sc_buf, group_buf, topk_weights, w_down, s_down, s2_down,
        slot_acc_f32, top_k, H, inter_dim
    );
    int n_vec4 = (T * H) >> 2;
    moe_reduce_slots_f32_to_bf16_vec4_kernel<<<(n_vec4 + 255) / 256, 256, 0, g_stream>>>(
        slot_acc_f32, (const __nv_bfloat16*)shared_out, (const __nv_bfloat16*)shared_logit,
        (__nv_bfloat16*)out_bf16, T, d_active_t, top_k, H
    );
}

} // extern "C"

// ============================================================================
// Native Qwen4 Vision Encoder (qwen4_moe_vision: 27L, D=1152, 16x72 heads)
// + 4-Stream Vision Scatter + Interleaved M-RoPE [11, 11, 10]
// ============================================================================

__global__ void qwen4_vision_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % (size_t)D);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[d]));
}

__global__ void qwen4_vision_add_bias_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ bias, int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % (size_t)D);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(delta[idx]) + __bfloat162float(bias[d]));
}

__global__ void qwen4_vision_add_bias_gelu_tanh_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % (size_t)D);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[d]);
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    x[idx] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void qwen4_vision_add_bias_gelu_exact_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * D;
    if (idx >= tot) return;
    int d = (int)(idx % (size_t)D);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[d]);
    x[idx] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

__global__ void qwen4_vision_add_pos_embed_interp_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pos_embed,
    const int32_t* __restrict__ coords_hw,
    int N, int h_p, int w_p, int grid, int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int hy = coords_hw[n * 2 + 0];
    int wx = coords_hw[n * 2 + 1];
    float fy = (h_p > 1) ? ((float)hy * (float)(grid - 1) / (float)(h_p - 1)) : 0.0f;
    float fx = (w_p > 1) ? ((float)wx * (float)(grid - 1) / (float)(w_p - 1)) : 0.0f;
    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    int y1 = (y0 + 1 < grid) ? (y0 + 1) : (grid - 1);
    int x1 = (x0 + 1 < grid) ? (x0 + 1) : (grid - 1);
    float wy = fy - (float)y0;
    float wx_f = fx - (float)x0;
    float w00 = (1.0f - wy) * (1.0f - wx_f);
    float w01 = (1.0f - wy) * wx_f;
    float w10 = wy * (1.0f - wx_f);
    float w11 = wy * wx_f;

    const __nv_bfloat16* p00 = pos_embed + (size_t)(y0 * grid + x0) * D;
    const __nv_bfloat16* p01 = pos_embed + (size_t)(y0 * grid + x1) * D;
    const __nv_bfloat16* p10 = pos_embed + (size_t)(y1 * grid + x0) * D;
    const __nv_bfloat16* p11 = pos_embed + (size_t)(y1 * grid + x1) * D;
    __nv_bfloat16* row = x + (size_t)n * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float pe = w00 * __bfloat162float(p00[d]) + w01 * __bfloat162float(p01[d])
                 + w10 * __bfloat162float(p10[d]) + w11 * __bfloat162float(p11[d]);
        row[d] = __float2bfloat16(__bfloat162float(row[d]) + pe);
    }
}

// Split [N, 3, H, D] QKV + bias + 2D Vision RoPE on Q, K (D=72, half=36, 18 H-freqs + 18 W-freqs)
__global__ void qwen4_vision_qkv_bias_rope2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ coords_hw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int N, int num_heads, int head_dim, float rope_theta
) {
    int idx = blockIdx.x; // n * num_heads + h
    if (idx >= N * num_heads) return;
    int n = idx / num_heads;
    int h = idx % num_heads;
    int half = head_dim >> 1;    // 36
    int quarter = head_dim >> 2; // 18
    int tid = threadIdx.x;       // 0..35
    if (tid >= half) return;

    int D_tot = num_heads * head_dim; // 1152
    int hy = coords_hw[n * 2 + 0];
    int wx = coords_hw[n * 2 + 1];
    int fi = (tid < quarter) ? tid : (tid - quarter);
    float pos = (tid < quarter) ? (float)hy : (float)wx;
    float inv_freq = powf(rope_theta, -(float)(fi * 2) / (float)half);
    float s, c;
    sincosf(pos * inv_freq, &s, &c);

    size_t base_q = (size_t)n * (3 * D_tot) + (size_t)h * head_dim;
    size_t base_k = base_q + (size_t)D_tot;
    size_t base_v = base_k + (size_t)D_tot;
    size_t b_q = (size_t)h * head_dim;
    size_t b_k = b_q + (size_t)D_tot;
    size_t b_v = b_k + (size_t)D_tot;

    float q0 = __bfloat162float(qkv[base_q + tid]) + __bfloat162float(bias[b_q + tid]);
    float q1 = __bfloat162float(qkv[base_q + tid + half]) + __bfloat162float(bias[b_q + tid + half]);
    float k0 = __bfloat162float(qkv[base_k + tid]) + __bfloat162float(bias[b_k + tid]);
    float k1 = __bfloat162float(qkv[base_k + tid + half]) + __bfloat162float(bias[b_k + tid + half]);
    float v0 = __bfloat162float(qkv[base_v + tid]) + __bfloat162float(bias[b_v + tid]);
    float v1 = __bfloat162float(qkv[base_v + tid + half]) + __bfloat162float(bias[b_v + tid + half]);

    size_t out_off = (size_t)idx * head_dim;
    q_out[out_off + tid]        = __float2bfloat16(q0 * c - q1 * s);
    q_out[out_off + tid + half] = __float2bfloat16(q1 * c + q0 * s);
    k_out[out_off + tid]        = __float2bfloat16(k0 * c - k1 * s);
    k_out[out_off + tid + half] = __float2bfloat16(k1 * c + k0 * s);
    v_out[out_off + tid]        = __float2bfloat16(v0);
    v_out[out_off + tid + half] = __float2bfloat16(v1);
}

// Bidirectional Vision MHA for head_dim = 72 (1 warp per (n, head); lanes 0..31 hold d=lane, lane+32, lane+64)
__global__ void qwen4_vision_mha_d72_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int N, int num_heads
) {
    int idx = blockIdx.x; // qn * num_heads + h
    if (idx >= N * num_heads) return;
    int h = idx % num_heads;
    int lane = threadIdx.x; // 0..31
    const int D_tot = num_heads * 72;
    const float scale = rsqrtf(72.0f);
    const bool has_d2 = (lane < 8);

    const __nv_bfloat16* qr = q + (size_t)idx * 72;
    float q0 = __bfloat162float(qr[lane]) * scale;
    float q1 = __bfloat162float(qr[lane + 32]) * scale;
    float q2 = has_d2 ? (__bfloat162float(qr[lane + 64]) * scale) : 0.0f;

    float m = -FLT_MAX, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    for (int kn = 0; kn < N; ++kn) {
        size_t koff = (size_t)kn * D_tot + (size_t)h * 72;
        const __nv_bfloat16* kr = k + koff;
        const __nv_bfloat16* vr = v + koff;
        float k0 = __bfloat162float(kr[lane]);
        float k1 = __bfloat162float(kr[lane + 32]);
        float k2 = has_d2 ? __bfloat162float(kr[lane + 64]) : 0.0f;
        float dot = fmaf(q0, k0, fmaf(q1, k1, q2 * k2));
        dot = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);
        float mn = fmaxf(m, dot);
        float al = (m == -FLT_MAX) ? 0.0f : expf(m - mn);
        float p = expf(dot - mn);
        l = fmaf(l, al, p);
        float v0 = __bfloat162float(vr[lane]);
        float v1 = __bfloat162float(vr[lane + 32]);
        float v2 = has_d2 ? __bfloat162float(vr[lane + 64]) : 0.0f;
        o0 = fmaf(o0, al, p * v0);
        o1 = fmaf(o1, al, p * v1);
        o2 = fmaf(o2, al, p * v2);
        m = mn;
    }
    float inv_l = 1.0f / l;
    __nv_bfloat16* dst = out + (size_t)idx * 72;
    dst[lane] = __float2bfloat16(o0 * inv_l);
    dst[lane + 32] = __float2bfloat16(o1 * inv_l);
    if (has_d2) dst[lane + 64] = __float2bfloat16(o2 * inv_l);
}

// Scatter vision embeddings [n_img, H] into all 4 HC streams of ws.hyper [T, 4*H]
__global__ void vision_scatter_repeat4_bf16_kernel(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ img_emb,
    const int32_t* __restrict__ positions,
    int img_offset, int n_img, int H
) {
    int k = blockIdx.x;
    if (k >= n_img) return;
    int t_pos = positions[k];
    const __nv_bfloat16* src = img_emb + (size_t)(img_offset + k) * H;
    __nv_bfloat16* dst = hyper + (size_t)t_pos * (4 * H);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        dst[0 * H + d] = v;
        dst[1 * H + d] = v;
        dst[2 * H + d] = v;
        dst[3 * H + d] = v;
    }
}

extern "C" {

void launch_qwen4_vision_add_bias_bf16(void* x, const void* bias, int N, int D) {
    size_t tot = (size_t)N * D;
    qwen4_vision_add_bias_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, g_stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)bias, N, D
    );
}

void launch_qwen4_vision_add_bias_residual_bf16(void* x, const void* delta, const void* bias, int N, int D) {
    size_t tot = (size_t)N * D;
    qwen4_vision_add_bias_residual_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, g_stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)delta, (const __nv_bfloat16*)bias, N, D
    );
}

void launch_qwen4_vision_add_bias_gelu_tanh_bf16(void* x, const void* bias, int N, int D) {
    size_t tot = (size_t)N * D;
    qwen4_vision_add_bias_gelu_tanh_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, g_stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)bias, N, D
    );
}

void launch_qwen4_vision_add_bias_gelu_exact_bf16(void* x, const void* bias, int N, int D) {
    size_t tot = (size_t)N * D;
    qwen4_vision_add_bias_gelu_exact_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, g_stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)bias, N, D
    );
}

void launch_qwen4_vision_add_pos_embed_interp_bf16(
    void* x, const void* pos_embed, const int32_t* coords_hw, int N, int h_p, int w_p, int grid, int D
) {
    qwen4_vision_add_pos_embed_interp_bf16_kernel<<<N, 256, 0, g_stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)pos_embed, coords_hw, N, h_p, w_p, grid, D
    );
}

void launch_qwen4_vision_qkv_bias_rope2d_bf16(
    const void* qkv, const void* bias, const int32_t* coords_hw,
    void* q_out, void* k_out, void* v_out, int N, int num_heads, int head_dim, float rope_theta
) {
    qwen4_vision_qkv_bias_rope2d_bf16_kernel<<<N * num_heads, 64, 0, g_stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)bias, coords_hw,
        (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_out, (__nv_bfloat16*)v_out,
        N, num_heads, head_dim, rope_theta
    );
}

void launch_qwen4_vision_mha_d72_bf16(
    const void* q, const void* k, const void* v, void* out, int N, int num_heads
) {
    qwen4_vision_mha_d72_bf16_kernel<<<N * num_heads, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
        (__nv_bfloat16*)out, N, num_heads
    );
}

void launch_vision_scatter_repeat4_bf16(
    void* hyper, const void* img_emb, const int32_t* positions, int img_offset, int n_img, int H
) {
    if (n_img <= 0) return;
    vision_scatter_repeat4_bf16_kernel<<<n_img, 256, 0, g_stream>>>(
        (__nv_bfloat16*)hyper, (const __nv_bfloat16*)img_emb, positions, img_offset, n_img, H
    );
}

void launch_qsa_qk_norm_rope_cache_fp8_mrope(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8, float* k_scale, float* v_scale,
    int T, int num_q_heads, int start_pos, const int32_t* d_mrope_pos, int rope_delta,
    float eps, float rope_theta
) {
    qsa_q_norm_rope_kernel<false><<<T * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_norm_w, num_q_heads, start_pos, nullptr, eps, rope_theta,
        nullptr, nullptr, d_mrope_pos, rope_delta
    );
    qsa_kv_norm_rope_cache_fp8_kernel<false><<<T * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (const __nv_bfloat16*)k_norm_w,
        k_cache_fp8, v_cache_fp8, k_scale, v_scale, start_pos, nullptr, eps, rope_theta,
        nullptr, nullptr, d_mrope_pos, rope_delta
    );
}

void launch_qsa_qk_norm_rope_cache_q4_mrope(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4, float* k_scale, float* v_scale,
    int T, int num_q_heads, int start_pos, const int32_t* d_mrope_pos, int rope_delta,
    float eps, float rope_theta
) {
    qsa_q_norm_rope_kernel<true><<<T * num_q_heads, 32, 0, g_stream>>>(
        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_norm_w, num_q_heads, start_pos, nullptr, eps, rope_theta,
        nullptr, nullptr, d_mrope_pos, rope_delta
    );
    qsa_kv_norm_rope_cache_fp8_kernel<true><<<T * 2, 32, 0, g_stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (const __nv_bfloat16*)k_norm_w,
        k_cache_q4, v_cache_q4, k_scale, v_scale, start_pos, nullptr, eps, rope_theta,
        nullptr, nullptr, d_mrope_pos, rope_delta
    );
}

void launch_qsa_idx_q_norm_rope_and_k_compress_fp8_mrope(
    const void* qk, const void* q_norm_w, const void* k_norm_w,
    void* out_q, void* pending_k, uint8_t* idx_k_cache, float* idx_k_scale,
    int T, int start_pos, const int32_t* d_mrope_pos, int rope_delta, float eps, float rope_theta
) {
    if (out_q) {
        qsa_idx_q_norm_rope_kernel<<<T * 4, 32, 0, g_stream>>>(
            (const __nv_bfloat16*)qk, (const __nv_bfloat16*)q_norm_w, (__nv_bfloat16*)out_q,
            start_pos, nullptr, eps, rope_theta, nullptr, nullptr, d_mrope_pos, rope_delta
        );
    }
    if (T <= 8) {
        qsa_idx_k_compress_small_kernel<<<1, 32, 0, g_stream>>>(
            (const __nv_bfloat16*)qk, (const __nv_bfloat16*)k_norm_w, (__nv_bfloat16*)pending_k,
            idx_k_cache, idx_k_scale, T, start_pos, nullptr, eps, rope_theta, nullptr, nullptr, d_mrope_pos, rope_delta
        );
    } else {
        int rem_head = (4 - (start_pos & 3)) & 3;
        int lead = (rem_head < T) ? rem_head : T;
        if (lead > 0) {
            qsa_idx_k_compress_small_kernel<<<1, 32, 0, g_stream>>>(
                (const __nv_bfloat16*)qk, (const __nv_bfloat16*)k_norm_w, (__nv_bfloat16*)pending_k,
                idx_k_cache, idx_k_scale, lead, start_pos, nullptr, eps, rope_theta, nullptr, nullptr, d_mrope_pos, rope_delta
            );
        }
        int rem = T - lead;
        int num_blks = rem >> 2;
        if (num_blks > 0) {
            qsa_idx_k_compress_prefill_blocks_kernel<<<num_blks, 32, 0, g_stream>>>(
                (const __nv_bfloat16*)qk, (const __nv_bfloat16*)k_norm_w,
                idx_k_cache, idx_k_scale, lead, (start_pos + lead) >> 2, num_blks, eps, rope_theta, d_mrope_pos, rope_delta
            );
        }
        int tail = rem & 3;
        if (tail > 0) {
            int t_off = lead + num_blks * 4;
            const int32_t* tail_mrope = d_mrope_pos ? (d_mrope_pos + t_off * 3) : nullptr;
            qsa_idx_k_compress_small_kernel<<<1, 32, 0, g_stream>>>(
                (const __nv_bfloat16*)qk + (size_t)t_off * 640, (const __nv_bfloat16*)k_norm_w, (__nv_bfloat16*)pending_k,
                idx_k_cache, idx_k_scale, tail, start_pos + t_off, nullptr, eps, rope_theta, nullptr, nullptr, tail_mrope, rope_delta
            );
        }
    }
}

} // extern "C"
