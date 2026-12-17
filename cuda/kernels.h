#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Device, Stream, Graph & cuBLAS
int cuda_init_device(int device_id);
void* cuda_alloc(size_t bytes);
void cuda_free(void* ptr);
int cuda_memcpy_h2d(void* dst, const void* src, size_t bytes);
int cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes);
int cuda_memcpy_d2h(void* dst, const void* src, size_t bytes);
int cuda_memcpy_d2d(void* dst, const void* src, size_t bytes);
int cuda_memset_zero(void* dst, size_t bytes);
int cuda_sync(void);

int cuda_graph_begin_capture(void);
void* cuda_graph_end_capture(void);
int cuda_graph_launch(void* graph_exec);
void cuda_graph_destroy(void* graph_exec);

void* cublas_create_handle(void);
void cublas_destroy_handle(void* handle);
int cublas_gemm_bf16_nt(
    void* handle, int m, int n, int k,
    const void* a, const void* b, void* c, int out_f32
);
void launch_bf16_gemv_nt(
    const void* x_bf16, const void* w_bf16, void* y, int N, int K, int out_f32
);

// Row-wise FP8 E4M3FN dense weights
void launch_quantize_bf16_to_fp8_rowwise(
    const void* src_bf16, uint8_t* dst_fp8, float* dst_scale, int N, int K
);
void launch_dequant_fp8_to_bf16_rowwise(
    const uint8_t* src_fp8, const float* src_scale, void* dst_bf16, int N, int K
);
void launch_fp8_gemv_nt(
    const void* x_bf16, const uint8_t* W_fp8, const float* W_scale,
    void* y, int N, int K, int out_f32
);

// On-the-fly Group-16 NVFP4 dense weights (2x faster than FP8 for lm_head + attention + HC!)
void launch_quantize_bf16_to_nvfp4_group16(
    const void* src_bf16, uint8_t* dst_fp4, uint8_t* dst_scale_fp8, float* dst_row_scale, int N, int K
);
void launch_dequant_nvfp4_group16_to_bf16(
    const uint8_t* src_fp4, const uint8_t* src_scale_fp8, const float* src_row_scale,
    void* dst_bf16, int N, int K
);
void launch_nvfp4_gemv_nt(
    const void* x_bf16, const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    void* y, int N, int K, int out_f32
);
void launch_nvfp4_gemm_small_m_nt(
    const void* x_bf16, const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    void* y, int M, int N, int K, int out_f32
);

// Native Blackwell sm_121 FP4 Tensor Core (cuBLASLt E2M1 + UE4M3 swizzled scales)
void launch_swizzle_fp8_scales(
    const uint8_t* src_linear, uint8_t* dst_swizzled, int rows, int k_blks
);
void launch_quantize_bf16_act_to_nvfp4_swizzled(
    const void* src_bf16, uint8_t* dst_fp4, uint8_t* dst_scale_swizzled,
    float* dst_act_s2, int M, int K
);
int cublaslt_gemm_nvfp4_nt_moe_multi(
    int num_active, int n, int k,
    const int32_t* slots_host, const int32_t* ci_pads_host,
    const int32_t* pad_offs_host, const int32_t* sc_row_offs_host,
    const uint8_t* act_fp4_all, const uint8_t* act_sc_all, size_t act_sc_stride,
    const uint8_t* w_all, size_t w_expert_bytes,
    const uint8_t* w_sc_all, size_t w_sc_expert_bytes,
    void* out_bf16_all
);
int cublaslt_gemm_nvfp4_nt(
    int m, int n, int k,
    const uint8_t* a_fp4, const uint8_t* a_scale_swz,
    const uint8_t* b_fp4, const uint8_t* b_scale_swz,
    void* c_bf16
);
void launch_quantize_bf16_to_mxfp8_swizzle(
    const void* src_bf16, uint8_t* dst_fp8, uint8_t* dst_sc_swz, int rows, int K
);
int cublaslt_gemm_mxfp8_nt(
    int m, int n, int k,
    const uint8_t* a_fp8, const uint8_t* a_scale_swz,
    const uint8_t* w_fp8, const uint8_t* w_scale_swz,
    void* c_out, int out_f32
);
void launch_scale_rows_bf16(
    void* data_bf16, const float* col_scale, const float* scalar_scale_dev, int M, int N
);
void launch_silu_mul_scaled_bf16(
    const void* gate, const void* up, void* out,
    const float* s2_gate_dev, const float* s2_up_dev, const float* act_s2_dev,
    int expert_idx, int n
);
void launch_moe_scatter_add_f32_scaled(
    const void* src_bf16, const int32_t* token_indices, const float* weights,
    const float* s2_down_dev, const float* act_s2_dev, int expert_idx,
    float* dst_f32, int count, int H
);

// Embeddings & Hyper-Connections
void launch_embed_repeat4_bf16(
    const int32_t* token_ids, const void* embed_weight, void* out_hyper, int T, int H
);
void launch_group_rmsnorm_1pw_bf16(
    const void* x, const void* weight, void* out, int T, int total_dim, int group_size, float eps
);
void launch_hc_scale_silu_bf16(void* x, int n, float inv_hc);
void launch_hc_mix_streams_bf16(
    const void* mix_pre, const void* normed, void* out, int T, int H
);
void launch_hc_mix_streams_and_inject_bf16(
    const void* mix_pre, const void* normed, const void* inj_w, void* out, void* inj_out, int T, int H
);
void launch_hc_inject_bf16(
    void* hyper, const void* block_out, const void* inj_pre, int T, int H
);
void launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
    void* hyper, const void* block_out, const void* inj_pre, const void* norm_w, void* out_norm, int T, float eps
);
void launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
    void* hyper, const void* block_out, const void* inj_pre, const void* norm_w, void* out_norm, int T, float eps
);
void launch_hc_mix_down_silu_inject_nvfp4(
    const void* hyper_norm_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    const void* inj_w_bf16,
    void* out_mid_bf16, void* out_inj_bf16,
    int M
);
void launch_hc_mix_up_streams_nvfp4(
    const void* mid_bf16, const void* normed_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    void* out_bf16,
    int M
);
void launch_hc_mix_down_silu_inject_nvfp4_h2560(
    const void* hyper_norm_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    const void* inj_w_bf16,
    void* out_mid_bf16, void* out_inj_bf16,
    int M
);
void launch_hc_mix_up_streams_nvfp4_h2560(
    const void* mid_bf16, const void* normed_bf16,
    const uint8_t* W_fp4, const uint8_t* W_scale_fp8, const float* W_row_scale,
    void* out_bf16,
    int M
);
void launch_hc_mix_down_silu_inject_fp8_h2560(
    const void* x_bf16,
    const uint8_t* W_fp8, const float* W_scale,
    const void* inj_w_bf16,
    void* out_mid_bf16, void* out_inj_bf16,
    int M
);
void launch_hc_mix_up_streams_fp8_h2560(
    const void* mid_bf16, const void* normed_bf16,
    const uint8_t* W_fp8, const float* W_scale,
    void* out_bf16, int M
);
void launch_q2_bf16_lmhead_rescore_k2560(
    const void* x_bf16, const uint8_t* W_q2, const void* W_scale_bf16, const void* W_bf16,
    int32_t* cand_ids_scratch, float* y_f32, int M, int N
);

// PLE Layer (Layer 1)
void launch_ple_gate_bf16(
    const void* key_normed, const void* query_normed, const void* value,
    void* out_gated, int T, int H
);
void launch_dilated_conv1d_silu_bf16(
    const void* x, const void* weight, void* state, void* out,
    int T, int C, int kernel_size, int dilation
);
void launch_add_bf16_inplace(void* dst, const void* src, int n);

// Gated DeltaNet (Linear Attention, 30 layers)
void launch_causal_conv1d_silu_bf16(
    const void* x, const void* weight, void* state, void* out, int T, int C
);
void launch_gdn_recurrent_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias,
    void* ssm_state_fp16, void* out, int T, int k_heads, int v_heads
);
void launch_rmsnorm_gated_sigmoid_bf16(
    const void* x, const void* z, const void* weight, void* out,
    int T, int num_heads, int head_dim, float eps
);

// Qwen Sparse Attention (Full Attention, 10 layers, GQA 16:2, head_dim=256, FP8 KV Cache)
void launch_qsa_split_q_gate_bf16(
    const void* q_gate_in, void* q_out, void* gate_out, int T, int num_q_heads, int head_dim
);
void launch_qsa_qk_norm_rope_cache_fp8(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale, float* v_scale,
    int T, int num_q_heads, int start_pos, const int32_t* d_pos, float eps, float rope_theta
);
void launch_qsa_attention_fp8(
    const void* q,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    void* out, int T, int num_q_heads, int start_pos, const int32_t* d_pos
);
void launch_sigmoid_gate_mul_bf16(void* x, const void* gate, int n);

// MoE (256 NVFP4 experts top-8 + shared expert)
void launch_moe_softmax_topk(
    const float* logits, int32_t* topk_indices, float* topk_weights,
    int T, int num_experts, int top_k
);
void launch_silu_mul_bf16(const void* gate, const void* up, void* out, int n);
void launch_shared_expert_gate_add_bf16(
    void* moe_out, const void* shared_out, const void* gate_logit, int T, int H
);
void launch_moe_nvfp4_gate_up_silu(
    const void* x, const int32_t* topk_indices,
    const uint8_t* w_gate, const uint8_t* s_gate, const float* s2_gate,
    const uint8_t* w_up, const uint8_t* s_up, const float* s2_up,
    void* out_inter, int T, int top_k, int H, int inter_dim
);
void launch_moe_nvfp4_down_reduce(
    const void* inter, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_down, const uint8_t* s_down, const float* s2_down,
    void* out, int T, int top_k, int H, int inter_dim
);
void launch_moe_nvfp4_grouped_small_t(
    const void* x, const int32_t* topk_indices, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* s_gate, const float* s2_gate,
    const uint8_t* w_up, const uint8_t* s_up, const float* s2_up,
    const uint8_t* w_down, const uint8_t* s_down, const float* s2_down,
    int32_t* group_buf, void* out_inter, float* acc_f32, void* out,
    int T, int top_k, int H, int inter_dim
);
void launch_mtp_fuse_hyper_bf16(
    const void* h_proj, const void* e_proj, void* out_hyper, int T, int H
);
void launch_moe_bf16_gate_up_silu(
    const void* x, const int32_t* topk_indices, const void* w_gate_up,
    void* out_inter, int T, int top_k, int H, int inter_dim
);
void launch_moe_bf16_down_reduce(
    const void* inter, const int32_t* topk_indices, const float* topk_weights,
    const void* w_down, void* out, int T, int top_k, int H, int inter_dim
);

// Expert-grouped Tensor-Core prefill MoE
void launch_dequant_nvfp4_expert_to_bf16(
    const uint8_t* w_u8, const uint8_t* scale_fp8, const float* s2_f32,
    void* dst_bf16, int expert_idx, int rows, int cols
);
void launch_moe_gather_bf16(
    const void* src_bf16, const int32_t* token_indices, void* dst_bf16, int count, int H
);
void launch_moe_scatter_add_f32(
    const void* src_bf16, const int32_t* token_indices, const float* weights,
    float* dst_f32, int count, int H
);
void launch_f32_to_bf16(const float* src, void* dst, int n);

// Argmax & Fast 2-Stage GPU Top-20
void launch_argmax_f32(const float* logits, int32_t* out_idx, int n);
void launch_argmax_batched_f32(const float* logits, int32_t* out_idx, int B, int n);
void launch_topk20_f32(const float* logits, int32_t* out_ids, float* out_vals, int n);
void launch_topk20_batched_f32(const float* logits, int32_t* out_ids, float* out_vals, int B, int n);

// DFlash2 Speculative Drafter Kernels
void launch_embed_lookup_bf16(const int32_t* token_ids, const void* embed_weight, void* out, int T, int H);
void launch_rmsnorm_plain_bf16(const void* x, const void* weight, void* out, int T, int H, float eps);
void launch_dflash_grouped_conv_bf16(
    const void* x, const void* proj_coeffs, const void* base_kernel, void* out,
    int block_size, int H, int side
);
void launch_dflash_qk_norm_rope_bf16(
    void* q, void* k, const void* q_norm_w, const void* k_norm_w,
    int T, int num_q_heads, int num_kv_heads, int start_pos, const int32_t* d_pos, float eps, float rope_theta
);
void launch_dflash_kv_write_bf16(
    const void* k_in, const void* v_in, void* k_cache, void* v_cache,
    int T, int kv_dim, int start_pos, int cache_cap
);
void launch_dflash_block_attn_bf16(
    const void* q, const void* k_cache, const void* v_cache,
    const void* block_k, const void* block_v, void* out,
    int block_size, int num_q_heads, int num_kv_heads, int ctx_len, const int32_t* d_ctx_len, int cache_cap
);
void launch_topk16_f32(
    const float* logits, int32_t* out_ids, float* out_vals, int B, int vocab_size
);
void launch_copy_tap_bf16(
    const void* hyper, void* dst_taps, int T, int H, int tap_idx, int num_taps
);
void launch_copy_block_in_tap_bf16(
    const void* block_in, void* dst_taps, int T, int H, int tap_idx, int num_taps
);
void launch_dflash_candidate_selector_bf16(
    int32_t* blk_ids, const int32_t* topk_ids, const float* topk_vals,
    const void* sel_h, const void* pred_cb, const void* succ_cb, int n_slots
);

// Continuous Batching (B <= 8 parallel coding agents streaming simultaneously!)
void launch_dilated_conv1d_silu_batched_slots_bf16(
    const void* x, const void* weight, void* const* states, void* out,
    int B, int C, int kernel_size, int dilation
);
void launch_causal_conv1d_silu_batched_slots_bf16(
    const void* x, const void* weight, void* const* states, void* out, int B, int C
);
void launch_gdn_recurrent_batched_slots_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias,
    void* const* ssm_states_fp16, void* out, int B, int k_heads, int v_heads
);
void launch_qsa_qk_norm_rope_cache_batched_slots_fp8(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    void* const* k_caches_fp8, void* const* v_caches_fp8,
    float* const* k_scales, float* const* v_scales,
    int B, int num_q_heads, const int32_t* d_positions, float eps, float rope_theta
);
void launch_qsa_attention_batched_slots_fp8(
    const void* q,
    void* const* k_caches_fp8, void* const* v_caches_fp8,
    float* const* k_scales, float* const* v_scales,
    void* out, int B, int num_q_heads, const int32_t* d_positions
);
void launch_qsa_idx_q_norm_rope_and_k_compress_fp8(
    const void* qk_bf16, const void* q_norm_w, const void* k_norm_w,
    void* out_q_bf16, void* pending_k_bf16, uint8_t* idx_k_cache, float* idx_k_scale,
    int T, int start_pos, const int32_t* d_pos, float eps, float rope_theta
);
void launch_qsa_idx_q_norm_rope_and_k_compress_batched_slots_fp8(
    const void* qk_bf16, const void* q_norm_w, const void* k_norm_w,
    void* out_q_bf16, void* const* pending_k_ptrs, void* const* idx_kc_ptrs, float* const* idx_ks_ptrs,
    int B, const int32_t* d_positions, float eps, float rope_theta
);
void launch_qsa_attention_sparse_fp8(
    const void* q, const void* q_idx,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    const uint8_t* idx_k_cache, const float* idx_k_scale,
    float* idx_scores, int32_t* idx_top_blocks, int max_blocks,
    void* out, int T, int num_q_heads, int start_pos, const int32_t* d_pos
);
void launch_qsa_attention_sparse_batched_slots_fp8(
    const void* q, const void* q_idx,
    void* const* k_caches_fp8, void* const* v_caches_fp8,
    float* const* k_scales, float* const* v_scales,
    void* const* idx_kc_ptrs, float* const* idx_ks_ptrs,
    float* idx_scores_batched, int32_t* idx_top_blocks_batched, int max_blocks,
    void* out, int B, int num_q_heads, const int32_t* d_positions
);
void launch_logprob_targets_f32(
    const float* logits, const int32_t* targets, float* out_lps, int M, int vocab_size
);
void launch_moe_gather_quantize_nvfp4(
    const void* src_bf16, const int32_t* tok_indices,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int M, int K
);
int moe_route_scratch_ints(int max_entries, int num_experts);
int launch_moe_route_build(const int32_t* topk_idx, int n_entries, int top_k, int num_experts,
                           int32_t* scratch, int32_t* tok_idx, int32_t* inv_row);
void launch_moe_gather_nvfp4_swizzle_batched(
    const uint8_t* src_fp4, const uint8_t* src_scale, const int32_t* tok_indices,
    const int32_t* expert_meta, uint8_t* dst_fp4_all, uint8_t* dst_scale_swz_all,
    int num_active, int max_m_pad, int K
);
void launch_moe_silu_mul_quantize_nvfp4_batched(
    const void* gate_up_all_bf16,
    const float* s2_gate_dev, const float* s2_up_dev, const int32_t* expert_meta,
    uint8_t* dst_fp4_all, uint8_t* dst_scale_swz_all,
    int num_active, int max_m_pad, int K
);
void launch_moe_silu_mul_quantize_nvfp4(
    const void* gate_up_bf16,
    const float* s2_gate_dev, const float* s2_up_dev, int expert_idx,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int M, int K
);
void launch_hc_mix_streams_scaled_bf16(
    const void* mix_pre, const void* normed, const float* col_scale, void* out, int T, int H
);
void launch_group_rmsnorm_1pw_and_quantize_nvfp4_bf16(
    const void* x, const void* weight, void* out_bf16,
    uint8_t* dst_fp4, uint8_t* dst_scale_swizzled, int T, float eps
);
void launch_gdn_chunked_wy_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias, void* ssm_state_fp16, void* out,
    void* scratch, int T
);
void launch_gdn_chunked_wy_v48_bf16(
    const void* qkv, const void* a_in, const void* b_in,
    const void* a_log, const void* dt_bias, void* ssm_state_fp16, void* out,
    void* scratch, int T
);
void launch_qsa_qk_norm_rope_cache_q4(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4, float* k_scale, float* v_scale,
    int T, int num_q_heads, int start_pos, const int32_t* d_pos, float eps, float rope_theta
);
void launch_qsa_qk_norm_rope_cache_q4_varlen(
    void* q_base, const void* k_base, const void* v_base,
    const void* q_norm_w, const void* k_norm_w,
    uint8_t* k_cache_q4, uint8_t* v_cache_q4, float* k_scale, float* v_scale,
    int max_blk, int num_q_heads, const int32_t* d_pos, const int32_t* d_row, const int32_t* d_len,
    float eps, float rope_theta
);
void launch_qsa_attention_q4(
    const void* q, const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale, void* out,
    int T, int num_q_heads, int start_pos, const int32_t* d_pos
);
void launch_qsa_attention_sparse_q4(
    const void* q, const void* q_idx,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const uint8_t* idx_k_cache, const float* idx_k_scale,
    float* idx_scores, int32_t* idx_top_blocks, int max_blocks,
    void* out, int T, int num_q_heads, int start_pos, const int32_t* d_pos
);
void launch_qsa_attention_sparse_q4_varlen(
    const void* q_base, const void* q_idx_base,
    const uint8_t* k_cache_q4, const uint8_t* v_cache_q4,
    const float* k_scale, const float* v_scale,
    const uint8_t* idx_k_cache, const float* idx_k_scale,
    float* idx_scores, int32_t* idx_top_blocks,
    void* out_base, int max_blk, int num_q_heads,
    const int32_t* d_pos, const int32_t* d_row, const int32_t* d_len
);
void launch_qsa_qk_norm_rope_cache_batched_slots_q4(
    void* q, const void* k_in, const void* v_in,
    const void* q_norm_w, const void* k_norm_w,
    void* const* k_caches_q4, void* const* v_caches_q4,
    float* const* k_scales, float* const* v_scales,
    int B, int num_q_heads, const int32_t* d_positions, float eps, float rope_theta
);
void launch_qsa_attention_batched_slots_q4(
    const void* q, void* const* k_caches_q4, void* const* v_caches_q4,
    float* const* k_scales, float* const* v_scales, void* out, int B, int num_q_heads, const int32_t* d_positions
);
void launch_qsa_attention_sparse_batched_slots_q4(
    const void* q, const void* q_idx,
    void* const* k_caches_q4, void* const* v_caches_q4,
    float* const* k_scales, float* const* v_scales,
    void* const* idx_kc_ptrs, float* const* idx_ks_ptrs,
    float* idx_scores_batched, int32_t* idx_top_blocks_batched, int max_blocks,
    void* out, int B, int num_q_heads, const int32_t* d_positions
);

#ifdef __cplusplus
}
#endif
