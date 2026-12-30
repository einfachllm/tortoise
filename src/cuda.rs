use anyhow::{bail, Result};
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::OnceLock;

use crate::safetensors::{Fp8Weight, LinearWeight, Nvfp4Weight};

static FATAL_GPU_ERROR: AtomicBool = AtomicBool::new(false);
static FATAL_GPU_CODE: AtomicI32 = AtomicI32::new(0);
static CUDA_CHECK_SYNC: OnceLock<bool> = OnceLock::new();

extern "C" {
    fn cuda_init_device(device_id: i32) -> i32;
    fn cuda_alloc(bytes: usize) -> *mut c_void;
    fn cuda_free(ptr: *mut c_void);
    fn cuda_alloc_pinned(bytes: usize) -> *mut c_void;
    fn cuda_free_pinned(ptr: *mut c_void);
    fn cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn cuda_memset_zero(dst: *mut c_void, bytes: usize) -> i32;
    fn cuda_sync() -> i32;
    fn cuda_check_last_error(sync_if_not_capturing: i32) -> i32;
    fn cuda_is_fatal_error(err_code: i32) -> i32;
    fn cuda_error_string(err_code: i32) -> *const c_char;

    fn cuda_graph_begin_capture() -> i32;
    fn cuda_graph_end_capture() -> *mut c_void;
    fn cuda_graph_launch(graph_exec: *mut c_void) -> i32;
    fn cuda_graph_destroy(graph_exec: *mut c_void);

    fn cuda_aux_init() -> i32;
    fn cuda_aux_fork() -> i32;
    fn cuda_aux_end() -> i32;
    fn cuda_aux_join() -> i32;
    fn cublas_bind_aux_stream(handle: *mut c_void) -> i32;

    fn cublas_create_handle() -> *mut c_void;
    fn cublas_destroy_handle(handle: *mut c_void);
    fn cublas_gemm_bf16_nt(
        handle: *mut c_void, m: i32, n: i32, k: i32,
        a: *const c_void, b: *const c_void, c: *mut c_void, out_f32: i32,
    ) -> i32;
    pub fn launch_bf16_gemv_nt(
        x_bf16: *const c_void, w_bf16: *const c_void, y: *mut c_void, n: i32, k: i32, out_f32: i32,
    );
    pub fn launch_bf16_gemm_small_m_nt(
        x_bf16: *const c_void, w_bf16: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, out_f32: i32,
    );

    pub fn launch_quantize_bf16_to_fp8_rowwise(
        src_bf16: *const c_void, dst_fp8: *mut u8, dst_scale: *mut f32, n: i32, k: i32,
    );
    pub fn launch_dequant_fp8_to_bf16_rowwise(
        src_fp8: *const u8, src_scale: *const f32, dst_bf16: *mut c_void, n: i32, k: i32,
    );
    pub fn launch_fp8_gemv_nt(
        x_bf16: *const c_void, w_fp8: *const u8, w_scale: *const f32,
        y: *mut c_void, n: i32, k: i32, out_f32: i32,
    );
    pub fn launch_fp8_gemm_small_m_nt(
        x_bf16: *const c_void, w_fp8: *const u8, w_scale: *const f32,
        y: *mut c_void, m: i32, n: i32, k: i32, out_f32: i32,
    );
    pub fn launch_fp8_gemm_skinny_tc_nt(
        x_bf16: *const c_void, w_fp8: *const u8, w_scale: *const f32,
        y: *mut c_void, m: i32, n: i32, k: i32, out_f32: i32,
    );
    pub fn launch_quantize_bf16_to_q2_group64(
        src_bf16: *const c_void, dst_q2: *mut u8, dst_scale_bf16: *mut c_void, n: i32, k: i32,
    );
    pub fn launch_q2_bf16_lmhead_rescore(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, y_f32: *mut f32, m: i32, n: i32,
    );
    pub fn launch_q2_bf16_lmhead_rescore_k2560(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, y_f32: *mut f32, m: i32, n: i32,
    );
    pub fn launch_q2_bf16_lmhead_rescore_k3072(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, y_f32: *mut f32, m: i32, n: i32,
    );
    pub fn launch_q2_bf16_lmhead_rescore_k3072_rt(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, y_f32: *mut f32, m: i32, n: i32,
    );
    pub fn launch_quantize_bf16_to_nvfp4_group16(
        src_bf16: *const c_void, dst_fp4: *mut u8, dst_scale_fp8: *mut u8, dst_row_scale: *mut f32, n: i32, k: i32,
    );
    pub fn launch_dequant_nvfp4_group16_to_bf16(
        src_fp4: *const u8, src_scale_fp8: *const u8, src_row_scale: *const f32, dst_bf16: *mut c_void, n: i32, k: i32,
    );
    pub fn launch_nvfp4_gemv_nt(
        x_bf16: *const c_void, w_fp4: *const u8, w_scale_fp8: *const u8, w_row_scale: *const f32,
        y: *mut c_void, n: i32, k: i32, out_f32: i32,
    );
    pub fn launch_nvfp4_gemm_small_m_nt(
        x_bf16: *const c_void, w_fp4: *const u8, w_scale_fp8: *const u8, w_row_scale: *const f32,
        y: *mut c_void, m: i32, n: i32, k: i32, out_f32: i32,
    );
    pub fn launch_swizzle_fp8_scales(
        src_linear: *const u8, dst_swizzled: *mut u8, rows: i32, k_blks: i32,
    );
    pub fn launch_quantize_bf16_act_to_nvfp4_swizzled(
        src_bf16: *const c_void, dst_fp4: *mut u8, dst_scale_swizzled: *mut u8,
        dst_act_s2: *mut f32, m: i32, k: i32,
    );
    pub fn cublaslt_gemm_nvfp4_nt_moe_multi(
        num_active: i32, n: i32, k: i32,
        slots_host: *const i32, ci_pads_host: *const i32,
        pad_offs_host: *const i32, sc_row_offs_host: *const i32,
        act_fp4_all: *const u8, act_sc_all: *const u8, act_sc_stride: usize,
        w_all: *const u8, w_expert_bytes: usize,
        w_sc_all: *const u8, w_sc_expert_bytes: usize,
        out_bf16_all: *mut c_void,
    ) -> i32;
    pub fn cublaslt_gemm_nvfp4_nt(
        m: i32, n: i32, k: i32,
        a_fp4: *const u8, a_scale_swz: *const u8,
        b_fp4: *const u8, b_scale_swz: *const u8,
        c_bf16: *mut c_void,
    ) -> i32;
    pub fn cublaslt_gemm_fp8_nt(
        m: i32, n: i32, k: i32,
        a_fp8: *const u8, a_scale: *const f32,
        w_fp8: *const u8, w_scale: *const f32,
        c_out: *mut c_void, out_f32: i32,
    ) -> i32;
    pub fn cublaslt_gemm_fp8_nt_noscale(
        m: i32, n: i32, k: i32,
        a_fp8: *const u8, w_fp8: *const u8,
        c_out: *mut c_void, out_f32: i32,
    ) -> i32;
    pub fn launch_quantize_bf16_to_mxfp8_swizzle(
        src_bf16: *const c_void, dst_fp8: *mut u8, dst_sc_swz: *mut u8, rows: i32, k: i32,
    );
    pub fn cublaslt_gemm_mxfp8_nt(
        m: i32, n: i32, k: i32,
        a_fp8: *const u8, a_scale_swz: *const u8,
        w_fp8: *const u8, w_scale_swz: *const u8,
        c_out: *mut c_void, out_f32: i32,
    ) -> i32;
    pub fn launch_scale_rows_bf16(
        data_bf16: *mut c_void, col_scale: *const f32, scalar_scale_dev: *const f32, m: i32, n: i32,
    );
    pub fn launch_silu_mul_scaled_bf16(
        gate: *const c_void, up: *const c_void, out: *mut c_void,
        s2_gate_dev: *const f32, s2_up_dev: *const f32, act_s2_dev: *const f32,
        expert_idx: i32, n: i32,
    );
    pub fn launch_moe_gather_reduce_bf16(
        moe_ed_all: *const c_void, inv_row: *const i32, topk_idx: *const i32,
        topk_w: *const f32, s2_down_dev: *const f32, out_bf16: *mut c_void, t: i32, h: i32, top_k: i32,
    );
    pub fn launch_moe_gather_reduce_add_shared_bf16(
        moe_ed_all: *const c_void, inv_row: *const i32, topk_idx: *const i32,
        topk_w: *const f32, s2_down_dev: *const f32,
        shared_out: *const c_void, shared_logit: *const c_void,
        out_bf16: *mut c_void, t: i32, h: i32, top_k: i32,
    );
    pub fn launch_moe_scatter_add_f32_scaled(
        src_bf16: *const c_void, token_indices: *const i32, weights: *const f32,
        s2_down_dev: *const f32, act_s2_dev: *const f32, expert_idx: i32,
        dst_f32: *mut f32, count: i32, h: i32,
    );

    pub fn launch_embed_repeat4_bf16(
        token_ids: *const i32, embed_weight: *const c_void, out_hyper: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_group_rmsnorm_1pw_bf16(
        x: *const c_void, weight: *const c_void, out: *mut c_void,
        t: i32, total_dim: i32, group_size: i32, eps: f32,
    );
    pub fn launch_hc_scale_silu_bf16(x: *mut c_void, n: i32, inv_hc: f32);
    pub fn launch_hc_mix_streams_bf16(
        mix_pre: *const c_void, normed: *const c_void, out: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_hc_mix_streams_and_inject_bf16(
        mix_pre: *const c_void, normed: *const c_void, inj_w: *const c_void,
        out: *mut c_void, inj_out: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_hc_mix_up_streams_tc_bf16(
        hc_mid: *const c_void, mu_w: *const c_void, hyper_norm: *const c_void,
        block_in: *mut c_void, t: i32, h: i32, k_mid: i32,
    );
    pub fn launch_hc_inject_bf16(
        hyper: *mut c_void, block_out: *const c_void, inj_pre: *const c_void, t: i32, h: i32,
    );
    pub fn launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
        hyper: *mut c_void, block_out: *const c_void, inj_pre: *const c_void, norm_w: *const c_void, out_norm: *mut c_void, t: i32, eps: f32,
    );
    pub fn launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
        hyper: *mut c_void, block_out: *const c_void, inj_pre: *const c_void, norm_w: *const c_void, out_norm: *mut c_void, t: i32, eps: f32,
    );
    pub fn launch_hc_mix_down_silu_inject_mma_nvfp4(
        x: *const c_void, wm: *const u8, sm: *const u8, row_scale: *const f32,
        inj_w: *const c_void, out_mid: *mut c_void, out_inj: *mut c_void,
        m: i32, n: i32, k: i32,
    );
    pub fn launch_hc_mix_up_streams_mma_nvfp4(
        mid: *const c_void, normed: *const c_void, wm: *const u8, sm: *const u8, row_scale: *const f32,
        out: *mut c_void, m: i32, h: i32, k_mid: i32,
    );
    pub fn launch_hc_mix_down_silu_inject_nvfp4(
        hyper_norm_bf16: *const c_void,
        w_fp4: *const u8, w_scale_fp8: *const u8, w_row_scale: *const f32,
        inj_w_bf16: *const c_void,
        out_mid_bf16: *mut c_void, out_inj_bf16: *mut c_void,
        m: i32,
    );
    pub fn launch_hc_mix_up_streams_nvfp4(
        mid_bf16: *const c_void, normed_bf16: *const c_void,
        w_fp4: *const u8, w_scale_fp8: *const u8, w_row_scale: *const f32,
        out_bf16: *mut c_void,
        m: i32,
    );
    pub fn launch_hc_mix_down_silu_inject_fp8(
        x_bf16: *const c_void, w_fp8: *const u8, w_scale: *const f32,
        inj_w_bf16: *const c_void, out_mid_bf16: *mut c_void, out_inj_bf16: *mut c_void,
        m: i32,
    );
    pub fn launch_hc_mix_up_streams_fp8(
        mid_bf16: *const c_void, normed_bf16: *const c_void,
        w_fp8: *const u8, w_scale: *const f32, out_bf16: *mut c_void,
        m: i32,
    );
    pub fn launch_hc_mix_down_silu_inject_nvfp4_h2560(
        hyper_norm_bf16: *const c_void,
        w_fp4: *const u8, w_scale_fp8: *const u8, w_row_scale: *const f32,
        inj_w_bf16: *const c_void,
        out_mid_bf16: *mut c_void, out_inj_bf16: *mut c_void,
        m: i32,
    );
    pub fn launch_hc_mix_up_streams_nvfp4_h2560(
        mid_bf16: *const c_void, normed_bf16: *const c_void,
        w_fp4: *const u8, w_scale_fp8: *const u8, w_row_scale: *const f32,
        out_bf16: *mut c_void,
        m: i32,
    );
    pub fn launch_hc_mix_down_silu_inject_fp8_h2560(
        x_bf16: *const c_void, w_fp8: *const u8, w_scale: *const f32,
        inj_w_bf16: *const c_void, out_mid_bf16: *mut c_void, out_inj_bf16: *mut c_void,
        m: i32,
    );
    pub fn launch_hc_mix_up_streams_fp8_h2560(
        mid_bf16: *const c_void, normed_bf16: *const c_void,
        w_fp8: *const u8, w_scale: *const f32, out_bf16: *mut c_void,
        m: i32,
    );

    pub fn launch_ple_gate_bf16(
        key_normed: *const c_void, query_normed: *const c_void, value: *const c_void,
        out_gated: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_dilated_conv1d_silu_bf16(
        x: *const c_void, weight: *const c_void, state: *mut c_void, out: *mut c_void,
        t: i32, c: i32, kernel_size: i32, dilation: i32,
    );
    pub fn launch_add_bf16_inplace(dst: *mut c_void, src: *const c_void, n: i32);

    pub fn launch_causal_conv1d_silu_bf16(
        x: *const c_void, weight: *const c_void, state: *mut c_void, out: *mut c_void, t: i32, c: i32,
    );
    pub fn launch_gdn_recurrent_bf16(
        qkv: *const c_void, a_in: *const c_void, b_in: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void,
        ssm_state_fp16: *mut c_void, out: *mut c_void, t: i32, k_heads: i32, v_heads: i32,
    );
    pub fn launch_gdn_recurrent_bf16_io(
        qkv: *const c_void, a_in: *const c_void, b_in: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void,
        ssm_in_fp16: *const c_void, ssm_out_fp16: *mut c_void, ssm_backup_fp16: *mut c_void,
        out: *mut c_void, t: i32, k_heads: i32, v_heads: i32,
    );
    pub fn launch_dilated_conv1d_rollback_bf16(
        x: *const c_void, state_in: *const c_void, state_out: *mut c_void,
        d_n_accept: *const i32, blk_sz: i32, c: i32, kernel_size: i32, dilation: i32,
    );
    pub fn launch_tortoise_stoch_verify(
        topk_ids: *const i32, topk_vals: *const f32, draft_ids: *const i32,
        cfg: *const f32, seed: *const u64, seen_mask: *const u32,
        k_blk: i32, out: *mut i32,
    );
    pub fn launch_tortoise_sample_one(
        topk_ids: *const i32, topk_vals: *const f32,
        cfg: *const f32, seed: *const u64, seen_mask: *const u32,
        out: *mut i32,
    );
    pub fn launch_causal_conv1d_rollback_bf16(
        x: *const c_void, state_in: *const c_void, state_out: *mut c_void,
        d_n_accept: *const i32, blk_sz: i32, c: i32,
    );
    pub fn launch_gdn_recurrent_bf16_rollback(
        qkv: *const c_void, a_in: *const c_void, b_in: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void,
        ssm_in_fp16: *const c_void, ssm_out_fp16: *mut c_void,
        d_n_accept: *const i32, blk_sz: i32, k_heads: i32, v_heads: i32,
    );
    pub fn launch_dilated_conv1d_silu_bf16_varlen(
        x_base: *const c_void, weight: *const c_void, state: *mut c_void, out_base: *mut c_void,
        d_row: *const i32, d_len: *const i32, c: i32, kernel_size: i32, dilation: i32,
    );
    pub fn launch_dilated_conv1d_rollback_bf16_varlen(
        x_base: *const c_void, state_in: *const c_void, state_out: *mut c_void,
        d_row: *const i32, d_len: *const i32, d_n_accept: *const i32,
        c: i32, kernel_size: i32, dilation: i32,
    );
    pub fn launch_causal_conv1d_silu_bf16_varlen(
        x_base: *const c_void, weight: *const c_void, state: *mut c_void, out_base: *mut c_void,
        d_row: *const i32, d_len: *const i32, c: i32,
    );
    pub fn launch_causal_conv1d_rollback_bf16_varlen(
        x_base: *const c_void, state_in: *const c_void, state_out: *mut c_void,
        d_row: *const i32, d_len: *const i32, d_n_accept: *const i32, c: i32,
    );
    pub fn launch_gdn_recurrent_bf16_io_varlen(
        qkv_base: *const c_void, a_base: *const c_void, b_base: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void,
        ssm_in_fp16: *const c_void, ssm_out_fp16: *mut c_void, ssm_backup_fp16: *mut c_void, out_base: *mut c_void,
        d_row: *const i32, d_len: *const i32, k_heads: i32, v_heads: i32,
    );
    pub fn launch_gdn_recurrent_bf16_rollback_varlen(
        qkv_base: *const c_void, a_base: *const c_void, b_base: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void,
        ssm_in_fp16: *const c_void, ssm_out_fp16: *mut c_void,
        d_row: *const i32, d_len: *const i32, d_n_accept: *const i32,
        k_heads: i32, v_heads: i32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_fp8_varlen(
        q_base: *mut c_void, k_base: *const c_void, v_base: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_cache_fp8: *mut u8, v_cache_fp8: *mut u8, k_scale: *mut f32, v_scale: *mut f32,
        max_blk: i32, num_q_heads: i32, d_pos: *const i32, d_row: *const i32, d_len: *const i32,
        eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_idx_q_norm_rope_and_k_compress_fp8_varlen(
        qk_base: *const c_void, q_norm_w: *const c_void, k_norm_w: *const c_void,
        out_q_base: *mut c_void, pending_k_bf16: *mut c_void, idx_k_cache: *mut u8, idx_k_scale: *mut f32,
        max_blk: i32, d_pos: *const i32, d_row: *const i32, d_len: *const i32,
        eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_attention_sparse_fp8_varlen(
        q_base: *const c_void, q_idx_base: *const c_void,
        k_cache_fp8: *const u8, v_cache_fp8: *const u8,
        k_scale: *const f32, v_scale: *const f32,
        idx_k_cache: *const u8, idx_k_scale: *const f32,
        idx_scores: *mut f32, idx_top_blocks: *mut i32, max_blocks: i32,
        out_base: *mut c_void, max_blk: i32, num_q_heads: i32,
        d_pos: *const i32, d_row: *const i32, d_len: *const i32,
    );
    pub fn launch_moe_nvfp4_grouped_small_t_varlen(
        x: *const c_void, topk_indices: *const i32, topk_weights: *const f32,
        w_gate: *const u8, s_gate: *const u8, s2_gate: *const f32,
        w_up: *const u8, s_up: *const u8, s2_up: *const f32,
        w_down: *const u8, s_down: *const u8, s2_down: *const f32,
        group_buf: *mut i32, out_inter: *mut c_void, acc_f32: *mut f32, out: *mut c_void,
        t_bucket: i32, d_active_t: *const i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_rmsnorm_gated_sigmoid_bf16(
        x: *const c_void, z: *const c_void, weight: *const c_void, out: *mut c_void,
        t: i32, num_heads: i32, head_dim: i32, eps: f32,
    );

    pub fn launch_qsa_split_q_gate_bf16(
        q_gate_in: *const c_void, q_out: *mut c_void, gate_out: *mut c_void,
        t: i32, num_q_heads: i32, head_dim: i32,
    );
    pub fn launch_qsa_split_q_gate_scaled_bf16(
        q_gate_in: *const c_void, row_scale: *const f32, col_scale: *const f32,
        q_out: *mut c_void, gate_out: *mut c_void,
        t: i32, num_q_heads: i32, head_dim: i32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_fp8(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_cache_fp8: *mut u8, v_cache_fp8: *mut u8,
        k_scale: *mut f32, v_scale: *mut f32,
        t: i32, num_q_heads: i32, start_pos: i32, d_pos: *const i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_attention_fp8(
        q: *const c_void, k_cache_fp8: *const u8, v_cache_fp8: *const u8,
        k_scale: *const f32, v_scale: *const f32,
        out: *mut c_void, t: i32, num_q_heads: i32, start_pos: i32, d_pos: *const i32,
    );
    pub fn launch_sigmoid_gate_mul_bf16(x: *mut c_void, gate: *const c_void, n: i32);

    pub fn launch_moe_softmax_topk(
        logits: *const f32, topk_indices: *mut i32, topk_weights: *mut f32,
        t: i32, num_experts: i32, top_k: i32,
    );
    pub fn launch_silu_mul_bf16(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i32);
    pub fn launch_decision_embed_bf16(
        token_ids: *const i32, embed_weight: *const c_void, out: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_decision_rmsnorm_bf16(
        x: *const c_void, weight: *const c_void, out: *mut c_void, t: i32, h: i32, eps: f32,
    );
    pub fn launch_decision_rope_llama4_bf16(
        q: *mut c_void, k: *mut c_void, cos_table: *const f32, sin_table: *const f32,
        pos_ids: *const i32,
        t: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, llama4_beta: f32, orig_max_pos: f32,
    );
    pub fn launch_decision_bidir_attn_d128_bf16(
        q: *const c_void, k: *const c_void, v: *const c_void,
        block_ids: *const i32, seq_starts: *const i32, seq_ends: *const i32,
        out: *mut c_void, t: i32, n_q_heads: i32, n_kv_heads: i32,
    );
    pub fn launch_decision_gather_rows_bf16(
        src: *const c_void, row_indices: *const i32, dst: *mut c_void, num_rows: i32, h: i32,
    );
    pub fn launch_shared_expert_gate_add_bf16(
        moe_out: *mut c_void, shared_out: *const c_void, gate_logit: *const c_void, t: i32, h: i32,
    );
    pub fn launch_moe_nvfp4_gate_up_silu(
        x: *const c_void, topk_indices: *const i32,
        w_gate: *const u8, s_gate: *const u8, s2_gate: *const f32,
        w_up: *const u8, s_up: *const u8, s2_up: *const f32,
        out_inter: *mut c_void, t: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_moe_nvfp4_down_reduce(
        inter: *const c_void, topk_indices: *const i32, topk_weights: *const f32,
        w_down: *const u8, s_down: *const u8, s2_down: *const f32,
        out: *mut c_void, t: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_moe_nvfp4_grouped_small_t(
        x: *const c_void, topk_indices: *const i32, topk_weights: *const f32,
        w_gate: *const u8, s_gate: *const u8, s2_gate: *const f32,
        w_up: *const u8, s_up: *const u8, s2_up: *const f32,
        w_down: *const u8, s_down: *const u8, s2_down: *const f32,
        group_buf: *mut i32, out_inter: *mut c_void, acc_f32: *mut f32, out: *mut c_void,
        t: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_mtp_fuse_hyper_bf16(
        h_proj: *const c_void, e_proj: *const c_void, out_hyper: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_moe_bf16_gate_up_silu(
        x: *const c_void, topk_indices: *const i32, w_gate_up: *const c_void,
        out_inter: *mut c_void, t: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_moe_bf16_down_reduce(
        inter: *const c_void, topk_indices: *const i32, topk_weights: *const f32,
        w_down: *const c_void, out: *mut c_void, t: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_moe_fp8_blk128_gate_up_silu(
        x: *const c_void, topk_indices: *const i32, w_gate_up: *const u8, s_gate_up: *const c_void,
        out_inter: *mut c_void, t: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_moe_fp8_blk128_down_reduce(
        inter: *const c_void, topk_indices: *const i32, topk_weights: *const f32,
        w_down: *const u8, s_down: *const c_void, out: *mut c_void, t: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_dequant_nvfp4_expert_to_bf16(
        w_u8: *const u8, scale_fp8: *const u8, s2_f32: *const f32,
        dst_bf16: *mut c_void, expert_idx: i32, rows: i32, cols: i32,
    );
    pub fn launch_moe_gather_bf16(
        src_bf16: *const c_void, token_indices: *const i32, dst_bf16: *mut c_void, count: i32, h: i32,
    );
    pub fn launch_moe_scatter_add_f32(
        src_bf16: *const c_void, token_indices: *const i32, weights: *const f32,
        dst_f32: *mut f32, count: i32, h: i32,
    );
    pub fn launch_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i32);
    pub fn launch_argmax_f32(logits: *const f32, out_idx: *mut i32, n: i32);
    pub fn launch_argmax_batched_f32(logits: *const f32, out_idx: *mut i32, b: i32, n: i32);
    pub fn launch_topk20_f32(logits: *const f32, out_ids: *mut i32, out_vals: *mut f32, n: i32);
    pub fn launch_topk20_batched_f32(logits: *const f32, out_ids: *mut i32, out_vals: *mut f32, b: i32, n: i32);

    // DFlash2 Speculative Drafter Kernels
    pub fn launch_embed_lookup_bf16(token_ids: *const i32, embed_weight: *const c_void, out: *mut c_void, t: i32, h: i32);
    pub fn launch_rmsnorm_plain_bf16(x: *const c_void, weight: *const c_void, out: *mut c_void, t: i32, h: i32, eps: f32);
    pub fn launch_dflash_grouped_conv_bf16(
        x: *const c_void, proj_coeffs: *const c_void, base_kernel: *const c_void, out: *mut c_void,
        block_size: i32, h: i32, side: i32,
    );
    pub fn launch_dflash_grouped_conv_k_bf16(
        x: *const c_void, proj_coeffs: *const c_void, base_kernel: *const c_void, out: *mut c_void,
        block_size: i32, h: i32, side: i32, k_size: i32,
    );
    pub fn launch_dflash_qk_norm_rope_bf16(
        q: *mut c_void, k: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void,
        t: i32, num_q_heads: i32, num_kv_heads: i32, start_pos: i32, d_pos: *const i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_dflash_kv_write_bf16(
        k_in: *const c_void, v_in: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void,
        t: i32, kv_dim: i32, start_pos: i32, cache_cap: i32,
    );
    pub fn launch_dflash_kv_write_bf16_dpos(
        k_in: *const c_void, v_in: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void,
        t: i32, kv_dim: i32, d_pos: *const i32, cache_cap: i32,
    );
    pub fn launch_dflash_block_attn_bf16(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        block_k: *const c_void, block_v: *const c_void, out: *mut c_void,
        block_size: i32, num_q_heads: i32, num_kv_heads: i32, ctx_len: i32, d_ctx_len: *const i32, cache_cap: i32,
    );
    pub fn launch_topk16_f32(logits: *const f32, out_ids: *mut i32, out_vals: *mut f32, b: i32, vocab_size: i32);
    pub fn launch_copy_tap_bf16(hyper: *const c_void, dst_taps: *mut c_void, t: i32, h: i32, tap_idx: i32, num_taps: i32);
    pub fn launch_copy_block_in_tap_bf16(block_in: *const c_void, dst_taps: *mut c_void, t: i32, h: i32, tap_idx: i32, num_taps: i32);
    pub fn launch_dflash_candidate_selector_bf16(
        blk_ids: *mut i32, topk_ids: *const i32, topk_vals: *const f32,
        sel_h: *const c_void, pred_cb: *const c_void, succ_cb: *const c_void, n_slots: i32,
    );
    pub fn launch_dflash_candidate_selector_k_bf16(
        blk_ids: *mut i32, topk_ids: *const i32, topk_vals: *const f32,
        sel_h: *const c_void, pred_cb: *const c_void, succ_cb: *const c_void, n_slots: i32, k_cand: i32,
    );
    pub fn launch_dflash_candidate_selector_k_trim_bf16(
        blk_ids: *mut i32, topk_ids: *const i32, topk_vals: *const f32,
        sel_h: *const c_void, pred_cb: *const c_void, succ_cb: *const c_void, n_slots: i32, k_cand: i32, trim_thresh: f32,
    );

    // Continuous Batching (B <= 8 parallel coding agents!)
    pub fn launch_dilated_conv1d_silu_batched_slots_bf16(
        x: *const c_void, weight: *const c_void, states: *const *mut c_void, out: *mut c_void,
        b: i32, c: i32, kernel_size: i32, dilation: i32,
    );
    pub fn launch_causal_conv1d_silu_batched_slots_bf16(
        x: *const c_void, weight: *const c_void, states: *const *mut c_void, out: *mut c_void, b: i32, c: i32,
    );
    pub fn launch_gdn_recurrent_batched_slots_bf16(
        qkv: *const c_void, a_in: *const c_void, b_in: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void,
        ssm_states_fp16: *const *mut c_void, out: *mut c_void, b: i32, k_heads: i32, v_heads: i32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_batched_slots_fp8(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_caches_fp8: *const *mut c_void, v_caches_fp8: *const *mut c_void,
        k_scales: *const *mut f32, v_scales: *const *mut f32,
        b: i32, num_q_heads: i32, d_positions: *const i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_attention_batched_slots_fp8(
        q: *const c_void,
        k_caches_fp8: *const *mut c_void, v_caches_fp8: *const *mut c_void,
        k_scales: *const *mut f32, v_scales: *const *mut f32,
        out: *mut c_void, b: i32, num_q_heads: i32, d_positions: *const i32,
    );
    pub fn launch_qsa_idx_q_norm_rope_and_k_compress_fp8(
        qk_bf16: *const c_void, q_norm_w: *const c_void, k_norm_w: *const c_void,
        out_q_bf16: *mut c_void, pending_k_bf16: *mut c_void, idx_k_cache: *mut u8, idx_k_scale: *mut f32,
        t: i32, start_pos: i32, d_pos: *const i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_idx_q_norm_rope_and_k_compress_batched_slots_fp8(
        qk_bf16: *const c_void, q_norm_w: *const c_void, k_norm_w: *const c_void,
        out_q_bf16: *mut c_void, pending_k_ptrs: *const *mut c_void, idx_kc_ptrs: *const *mut c_void, idx_ks_ptrs: *const *mut f32,
        b: i32, d_positions: *const i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_attention_sparse_fp8(
        q: *const c_void, q_idx: *const c_void,
        k_cache_fp8: *const u8, v_cache_fp8: *const u8,
        k_scale: *const f32, v_scale: *const f32,
        idx_k_cache: *const u8, idx_k_scale: *const f32,
        idx_scores: *mut f32, idx_top_blocks: *mut i32, max_blocks: i32,
        out: *mut c_void, t: i32, num_q_heads: i32, start_pos: i32, d_pos: *const i32,
    );
    pub fn launch_qsa_attention_sparse_batched_slots_fp8(
        q: *const c_void, q_idx: *const c_void,
        k_caches_fp8: *const *mut c_void, v_caches_fp8: *const *mut c_void,
        k_scales: *const *mut f32, v_scales: *const *mut f32,
        idx_kc_ptrs: *const *mut c_void, idx_ks_ptrs: *const *mut f32,
        idx_scores_batched: *mut f32, idx_top_blocks_batched: *mut i32, max_blocks: i32,
        out: *mut c_void, b: i32, num_q_heads: i32, d_positions: *const i32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_q4(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_cache_q4: *mut u8, v_cache_q4: *mut u8, k_scale: *mut f32, v_scale: *mut f32,
        t: i32, num_q_heads: i32, start_pos: i32, d_pos: *const i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_q4_varlen(
        q_base: *mut c_void, k_base: *const c_void, v_base: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_cache_q4: *mut u8, v_cache_q4: *mut u8, k_scale: *mut f32, v_scale: *mut f32,
        max_blk: i32, num_q_heads: i32, d_pos: *const i32, d_row: *const i32, d_len: *const i32,
        eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_attention_q4(
        q: *const c_void, k_cache_q4: *const u8, v_cache_q4: *const u8,
        k_scale: *const f32, v_scale: *const f32, out: *mut c_void,
        t: i32, num_q_heads: i32, start_pos: i32, d_pos: *const i32,
    );
    pub fn launch_qsa_attention_sparse_q4(
        q: *const c_void, q_idx: *const c_void,
        k_cache_q4: *const u8, v_cache_q4: *const u8,
        k_scale: *const f32, v_scale: *const f32,
        idx_k_cache: *const u8, idx_k_scale: *const f32,
        idx_scores: *mut f32, idx_top_blocks: *mut i32, max_blocks: i32,
        out: *mut c_void, t: i32, num_q_heads: i32, start_pos: i32, d_pos: *const i32,
    );
    pub fn launch_qsa_attention_sparse_q4_varlen(
        q_base: *const c_void, q_idx_base: *const c_void,
        k_cache_q4: *const u8, v_cache_q4: *const u8,
        k_scale: *const f32, v_scale: *const f32,
        idx_k_cache: *const u8, idx_k_scale: *const f32,
        idx_scores: *mut f32, idx_top_blocks: *mut i32,
        out_base: *mut c_void, max_blk: i32, num_q_heads: i32,
        d_pos: *const i32, d_row: *const i32, d_len: *const i32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_batched_slots_q4(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_caches_q4: *const *mut c_void, v_caches_q4: *const *mut c_void,
        k_scales: *const *mut f32, v_scales: *const *mut f32,
        b: i32, num_q_heads: i32, d_positions: *const i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_attention_batched_slots_q4(
        q: *const c_void,
        k_caches_q4: *const *mut c_void, v_caches_q4: *const *mut c_void,
        k_scales: *const *mut f32, v_scales: *const *mut f32,
        out: *mut c_void, b: i32, num_q_heads: i32, d_positions: *const i32,
    );
    pub fn launch_qsa_attention_sparse_batched_slots_q4(
        q: *const c_void, q_idx: *const c_void,
        k_caches_q4: *const *mut c_void, v_caches_q4: *const *mut c_void,
        k_scales: *const *mut f32, v_scales: *const *mut f32,
        idx_kc_ptrs: *const *mut c_void, idx_ks_ptrs: *const *mut f32,
        idx_scores_batched: *mut f32, idx_top_blocks_batched: *mut i32, max_blocks: i32,
        out: *mut c_void, b: i32, num_q_heads: i32, d_positions: *const i32,
    );
    pub fn launch_logprob_targets_f32(
        logits: *const f32, targets: *const i32, out_lps: *mut f32, m: i32, vocab_size: i32,
    );
    pub fn launch_quantize_bf16_to_nvfp4_linear(
        src_bf16: *const c_void, dst_fp4: *mut u8, dst_scale_lin: *mut u8, t: i32, k: i32,
    );
    pub fn launch_moe_gather_nvfp4_swizzle(
        src_fp4: *const u8, src_scale: *const u8, tok_indices: *const i32,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8, m: i32, k: i32,
    );
    pub fn launch_moe_gather_quantize_nvfp4(
        src_bf16: *const c_void, tok_indices: *const i32,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8, m: i32, k: i32,
    );
    pub fn moe_route_scratch_ints(max_entries: i32, num_experts: i32) -> i32;
    pub fn launch_moe_route_build(
        topk_idx: *const i32, n_entries: i32, top_k: i32, num_experts: i32,
        scratch: *mut i32, tok_idx: *mut i32, inv_row: *mut i32,
    ) -> i32;
    pub fn launch_moe_route_build_with_w(
        topk_idx: *const i32, topk_w: *const f32,
        n_entries: i32, top_k: i32, num_experts: i32,
        scratch: *mut i32, tok_idx: *mut i32, sorted_w: *mut f32,
    ) -> i32;
    pub fn launch_moe_gather_nvfp4_swizzle_batched(
        src_fp4: *const u8, src_scale: *const u8, tok_indices: *const i32,
        expert_meta: *const i32, dst_fp4_all: *mut u8, dst_scale_swz_all: *mut u8,
        num_active: i32, max_m_pad: i32, k: i32,
    );
    pub fn launch_moe_silu_mul_quantize_nvfp4_batched(
        gate_up_all_bf16: *const c_void,
        s2_gate_dev: *const f32, s2_up_dev: *const f32, expert_meta: *const i32,
        dst_fp4_all: *mut u8, dst_scale_swz_all: *mut u8,
        num_active: i32, max_m_pad: i32, k: i32,
    );
    pub fn launch_moe_silu_mul_quantize_nvfp4(
        gate_up_bf16: *const c_void,
        s2_gate_dev: *const f32, s2_up_dev: *const f32, expert_idx: i32,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8, m: i32, k: i32,
    );
    pub fn launch_hc_mix_streams_scaled_bf16(
        mix_pre: *const c_void, normed: *const c_void, col_scale: *const f32, out: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_hc_mix_streams_scaled_and_inject_bf16(
        mix_pre: *const c_void, normed: *const c_void, col_scale: *const f32, inj_w: *const c_void,
        out: *mut c_void, inj_out: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_hc_inject_and_group_rmsnorm_1pw_and_quantize_nvfp4_bf16(
        hyper: *mut c_void, block_out: *const c_void, inj_pre: *const c_void,
        weight: *const c_void, out_bf16: *mut c_void,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8, t: i32, eps: f32,
    );
    pub fn launch_group_rmsnorm_1pw_and_quantize_nvfp4_bf16(
        x: *const c_void, weight: *const c_void, out_bf16: *mut c_void,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8, t: i32, eps: f32,
    );
    pub fn launch_qwen4_moe_prefill_nvf4(
        x_fp4: *const u8, x_sc: *const u8,
        sorted_tok: *const i32, route_scratch: *const i32,
        w_gu_all: *const u8, s_gu_all: *const u8,
        s2_gate: *const f32, s2_up: *const f32,
        w_down_all: *const u8, s_down_all: *const u8,
        inter_fp4: *mut u8, inter_sc: *mut u8,
        tile_scratch: *mut i32, moe_ed_all: *mut c_void,
        t: i32, e: i32, top_k: i32,
    );
    pub fn launch_qwen4_moe_prefill_nvf4_direct(
        x_fp4: *const u8, x_sc: *const u8,
        sorted_tok: *const i32, sorted_w: *const f32, route_scratch: *const i32,
        w_gu_all: *const u8, s_gu_all: *const u8,
        s2_gate: *const f32, s2_up: *const f32,
        w_down_all: *const u8, s_down_all: *const u8, s2_down: *const f32,
        inter_fp4: *mut u8, inter_sc: *mut u8,
        tile_scratch: *mut i32, block_out: *mut c_void,
        t: i32, e: i32, top_k: i32,
    );
    pub fn launch_rmsnorm_gated_sigmoid_to_nvfp4_swizzled(
        x: *const c_void, z: *const c_void, weight: *const c_void,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8,
        t: i32, num_heads: i32, eps: f32,
    );
    pub fn launch_scale_rows_hc_silu_to_nvfp4_swizzled_k256(
        src: *const c_void, col_scale: *const f32,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8,
        t: i32, inv_hc: f32,
    );
    pub fn launch_silu_mul_scaled_to_nvfp4_swizzled(
        gate: *const c_void, up: *const c_void,
        g_col_scale: *const f32, u_col_scale: *const f32,
        dst_fp4: *mut u8, dst_scale_swizzled: *mut u8,
        t: i32, k: i32,
    );
    pub fn launch_gdn_chunked_wy_bf16(
        qkv: *const c_void, a_in: *const c_void, b_in: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void, ssm_state_fp16: *mut c_void, out: *mut c_void,
        scratch: *mut c_void, t: i32,
    );
    pub fn launch_gdn_chunked_wy_v48_bf16(
        qkv: *const c_void, a_in: *const c_void, b_in: *const c_void,
        a_log: *const c_void, dt_bias: *const c_void, ssm_state_fp16: *mut c_void, out: *mut c_void,
        scratch: *mut c_void, t: i32,
    );
    pub fn launch_gdn_chunked_wy_fused_conv_bf16(
        qkv_raw: *const c_void, conv_w: *const c_void, conv_state: *mut c_void, qkv_conv_tail_buf: *mut c_void,
        a_in: *const c_void, b_in: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        ssm_state_fp16: *mut c_void, out: *mut c_void, scratch: *mut c_void, t: i32,
    );
    pub fn launch_gdn_chunked_wy_v48_fused_conv_bf16(
        qkv_raw: *const c_void, conv_w: *const c_void, conv_state: *mut c_void, qkv_conv_tail_buf: *mut c_void,
        a_in: *const c_void, b_in: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        ssm_state_fp16: *mut c_void, out: *mut c_void, scratch: *mut c_void, t: i32,
    );
    pub fn launch_gdn_chunked_wy_fused_conv_scaled_bf16(
        qkv_raw: *const c_void, qkv_row_sc: *const f32, qkv_col_sc: *const f32,
        conv_w: *const c_void, conv_state: *mut c_void, qkv_conv_tail_buf: *mut c_void,
        a_in: *const c_void, b_in: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        ssm_state_fp16: *mut c_void, out: *mut c_void, scratch: *mut c_void, t: i32,
    );
    pub fn launch_gdn_chunked_wy_v48_fused_conv_scaled_bf16(
        qkv_raw: *const c_void, qkv_row_sc: *const f32, qkv_col_sc: *const f32,
        conv_w: *const c_void, conv_state: *mut c_void, qkv_conv_tail_buf: *mut c_void,
        a_in: *const c_void, b_in: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        ssm_state_fp16: *mut c_void, out: *mut c_void, scratch: *mut c_void, t: i32,
    );
    pub fn launch_hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_h2048(
        hyper: *mut c_void, block_out: *const c_void, inj_pre: *const c_void, weight: *const c_void,
        inj_w: *const c_void, inj_out: *mut c_void,
        out_bf16: *mut c_void, dst_fp8: *mut u8, dst_scale: *mut f32, t: i32, eps: f32,
    );
    pub fn launch_group_rmsnorm_1pw_to_fp8_rowwise_h2048(
        hyper: *const c_void, weight: *const c_void,
        inj_w: *const c_void, inj_out: *mut c_void,
        out_bf16: *mut c_void, dst_fp8: *mut u8, dst_scale: *mut f32, t: i32, eps: f32,
    );
    pub fn launch_hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_h2560(
        hyper: *mut c_void, block_out: *const c_void, inj_pre: *const c_void, weight: *const c_void,
        inj_w: *const c_void, inj_out: *mut c_void,
        out_bf16: *mut c_void, dst_fp8: *mut u8, dst_scale: *mut f32, t: i32, eps: f32,
    );
    pub fn launch_group_rmsnorm_1pw_to_fp8_rowwise_h2560(
        hyper: *const c_void, weight: *const c_void,
        inj_w: *const c_void, inj_out: *mut c_void,
        out_bf16: *mut c_void, dst_fp8: *mut u8, dst_scale: *mut f32, t: i32, eps: f32,
    );
    pub fn launch_hc_mix_up_streams_tc_fp8(
        mid_fp8: *const u8, mid_scale: *const f32,
        mu_fp8: *const u8, mu_scale: *const f32,
        hyper_norm: *const c_void, block_in: *mut c_void, t: i32, h: i32, k_mid: i32,
    );
    pub fn launch_hc_inject_group_rmsnorm_1pw_to_nvfp4_swz_h2048(
        hyper: *mut c_void, block_out: *const c_void, inj_pre: *const c_void, norm_w: *const c_void,
        inj_w: *const c_void, inj_out: *mut c_void, out_bf16: *mut c_void,
        dst_fp4: *mut u8, dst_scale_swz: *mut u8, t: i32, eps: f32,
    );
    pub fn launch_group_rmsnorm_1pw_to_nvfp4_swz_h2048(
        hyper: *const c_void, norm_w: *const c_void,
        inj_w: *const c_void, inj_out: *mut c_void, out_bf16: *mut c_void,
        dst_fp4: *mut u8, dst_scale_swz: *mut u8, t: i32, eps: f32,
    );
    pub fn launch_scale_rows_hc_silu_to_nvfp4_linear_k256(
        src: *const c_void, col_scale: *const f32,
        dst_fp4: *mut u8, dst_scale_lin: *mut u8, t: i32, inv_hc: f32,
    );
    pub fn launch_hc_mix_up_streams_tc_nvfp4(
        mid_fp4: *const u8, mid_sc: *const u8,
        mu_fp4: *const u8, mu_sc: *const u8, mu_row_sc: *const f32,
        hyper_norm: *const c_void, block_in: *mut c_void, t: i32, h: i32, k_mid: i32,
    );
    pub fn launch_ple_gather_fp8_to_bf16(
        table_fp8: *const u8, row_ids: *const u32, dst_bf16: *mut c_void,
        t: i32, head_dim: i32, ngram_scale: f32,
    );
    pub fn launch_moe_nvfp4_grouped_small_t_mma(
        x_bf16: *const c_void, topk_indices: *const i32, topk_weights: *const f32,
        w_gate_up: *const u8, s_gate_up: *const u8, s2_gate: *const f32, s2_up: *const f32,
        w_down: *const u8, s_down: *const u8, s2_down: *const f32,
        group_buf: *mut i32, x_fp4_buf: *mut u8, x_sc_buf: *mut u8,
        inter_fp4_buf: *mut u8, inter_sc_buf: *mut u8,
        slot_acc_f32: *mut f32, out_bf16: *mut c_void,
        t: i32, d_active_t: *const i32, num_experts: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_moe_nvfp4_grouped_small_t_mma_add_shared(
        x_bf16: *const c_void, topk_indices: *const i32, topk_weights: *const f32,
        w_gate_up: *const u8, s_gate_up: *const u8, s2_gate: *const f32, s2_up: *const f32,
        w_down: *const u8, s_down: *const u8, s2_down: *const f32,
        group_buf: *mut i32, x_fp4_buf: *mut u8, x_sc_buf: *mut u8,
        inter_fp4_buf: *mut u8, inter_sc_buf: *mut u8,
        slot_acc_f32: *mut f32, shared_out: *const c_void, shared_logit: *const c_void, out_bf16: *mut c_void,
        t: i32, d_active_t: *const i32, num_experts: i32, top_k: i32, h: i32, inter_dim: i32,
    );
    pub fn launch_qwen4_vision_add_bias_bf16(x: *mut c_void, bias: *const c_void, n: i32, d: i32);
    pub fn launch_qwen4_vision_add_bias_residual_bf16(x: *mut c_void, delta: *const c_void, bias: *const c_void, n: i32, d: i32);
    pub fn launch_qwen4_vision_add_bias_gelu_tanh_bf16(x: *mut c_void, bias: *const c_void, n: i32, d: i32);
    pub fn launch_qwen4_vision_add_bias_gelu_exact_bf16(x: *mut c_void, bias: *const c_void, n: i32, d: i32);
    pub fn launch_qwen4_vision_add_pos_embed_interp_bf16(
        x: *mut c_void, pos_embed: *const c_void, coords_hw: *const i32, n: i32, h_p: i32, w_p: i32, grid: i32, d: i32,
    );
    pub fn launch_qwen4_vision_qkv_bias_rope2d_bf16(
        qkv: *const c_void, bias: *const c_void, coords_hw: *const i32,
        q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void,
        n: i32, num_heads: i32, head_dim: i32, rope_theta: f32,
    );
    pub fn launch_qwen4_vision_mha_d72_bf16(
        q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, n: i32, num_heads: i32,
    );
    pub fn launch_vision_scatter_repeat4_bf16(
        hyper: *mut c_void, img_emb: *const c_void, positions: *const i32, img_offset: i32, n_img: i32, h: i32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_fp8_mrope(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_cache_fp8: *mut u8, v_cache_fp8: *mut u8, k_scale: *mut f32, v_scale: *mut f32,
        t: i32, num_q_heads: i32, start_pos: i32, d_mrope_pos: *const i32, rope_delta: i32,
        eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_qk_norm_rope_cache_q4_mrope(
        q: *mut c_void, k_in: *const c_void, v_in: *const c_void,
        q_norm_w: *const c_void, k_norm_w: *const c_void,
        k_cache_q4: *mut u8, v_cache_q4: *mut u8, k_scale: *mut f32, v_scale: *mut f32,
        t: i32, num_q_heads: i32, start_pos: i32, d_mrope_pos: *const i32, rope_delta: i32,
        eps: f32, rope_theta: f32,
    );
    pub fn launch_qsa_idx_q_norm_rope_and_k_compress_fp8_mrope(
        qk: *const c_void, q_norm_w: *const c_void, k_norm_w: *const c_void,
        out_q: *mut c_void, pending_k: *mut c_void, idx_k_cache: *mut u8, idx_k_scale: *mut f32,
        t: i32, start_pos: i32, d_mrope_pos: *const i32, rope_delta: i32, eps: f32, rope_theta: f32,
    );
    pub fn launch_scale_outer_hc_silu_to_fp8_rowwise_k256(
        src_raw: *const c_void, row_scale: *const f32, col_scale: *const f32,
        dst_fp8: *mut u8, dst_scale: *mut f32, t: i32, inv_hc: f32,
    );
    pub fn launch_scale_outer_hc_silu_to_fp8_rowwise_k320(
        src_raw: *const c_void, row_scale: *const f32, col_scale: *const f32,
        dst_fp8: *mut u8, dst_scale: *mut f32, t: i32, inv_hc: f32,
    );
    pub fn launch_hc_mix_streams_outer_scaled_and_inject_bf16(
        mix_pre: *const c_void, normed: *const c_void,
        row_scale: *const f32, col_scale: *const f32,
        inj_w: *const c_void, out: *mut c_void, inj_out: *mut c_void, t: i32, h: i32,
    );
    pub fn launch_rmsnorm_gated_sigmoid_to_mxfp8_swizzled(
        x: *const c_void, z: *const c_void, weight: *const c_void,
        dst_fp8: *mut u8, dst_sc_swz: *mut u8, t: i32, num_heads: i32, eps: f32,
    );
    pub fn launch_rmsnorm_gated_sigmoid_scaled_to_mxfp8_swizzled(
        x: *const c_void, z: *const c_void, weight: *const c_void,
        z_row_sc: *const f32, z_col_sc: *const f32,
        dst_fp8: *mut u8, dst_sc_swz: *mut u8, t: i32, num_heads: i32, eps: f32,
    );
    pub fn launch_sigmoid_gate_mul_to_mxfp8_swizzled(
        x: *const c_void, gate: *const c_void,
        dst_fp8: *mut u8, dst_sc_swz: *mut u8, t: i32, k: i32,
    );
    pub fn launch_silu_mul_to_mxfp8_swizzled(
        gate: *const c_void, up: *const c_void,
        dst_fp8: *mut u8, dst_sc_swz: *mut u8, t: i32, k: i32,
    );
    // Mistral 5 / NemoChonk kernels (cuda/nemochonk.cu)
    pub fn launch_nemo_wide_init_from_emb(emb: *const c_void, streams: *mut c_void, t: i32, s: i32, d: i32);
    pub fn launch_nemo_wide_read_rmsnorm(
        streams: *const c_void, read_logit: *const c_void, norm_w: *const c_void, out: *mut c_void,
        t: i32, s: i32, d: i32, eps: f32,
    );
    pub fn launch_nemo_wide_read_rmsnorm_copy(
        streams: *const c_void, read_logit: *const c_void, norm_w: *const c_void, out: *mut c_void,
        streams_copy: *mut c_void, t: i32, s: i32, d: i32, eps: f32,
    );
    pub fn launch_nemo_gdp_decay_beta_fused(
        db_logits: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        g_out: *mut f32, beta_out: *mut f32, t: i32, h: i32, nh: i32,
    );
    pub fn launch_nemo_split_qkvz_conv1d_prefill(
        qkvz: *const c_void, q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void, z_out: *mut c_void,
        conv_q: *mut c_void, conv_k: *mut c_void, conv_v: *mut c_void,
        w_q: *const c_void, w_k: *const c_void, w_v: *const c_void,
        t: i32, q_dim: i32, k_dim: i32, v_dim: i32, z_dim: i32,
    );
    pub fn launch_nemo_split_qkvz_conv1d_prefill_scaled(
        qkvz: *const c_void, row_scale: *const f32, col_scale: *const f32, row_scale_stride: i32,
        q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void, z_out: *mut c_void,
        conv_q: *mut c_void, conv_k: *mut c_void, conv_v: *mut c_void,
        w_q: *const c_void, w_k: *const c_void, w_v: *const c_void,
        t: i32, q_dim: i32, k_dim: i32, v_dim: i32, z_dim: i32,
    );
    pub fn launch_nemo_wide_write_read_rmsnorm(
        streams: *mut c_void, update: *const c_void, extra_update: *const c_void,
        write_logit: *const c_void, retention_logit: *const c_void,
        read_logit: *const c_void, norm_w: *const c_void,
        out: *mut c_void,
        sc_read_logit: *const c_void, sc_norm_w: *const c_void, sc_out: *mut c_void,
        t: i32, s: i32, d: i32, max_forget: f32, eps: f32,
    );
    pub fn launch_nemo_wide_write_read_rmsnorm_mxfp8(
        streams: *mut c_void, update: *const c_void, extra_update: *const c_void,
        write_logit: *const c_void, retention_logit: *const c_void,
        read_logit: *const c_void, norm_w: *const c_void,
        out_fp8: *mut u8, out_sc_swz: *mut u8,
        sc_read_logit: *const c_void, sc_norm_w: *const c_void, sc_out: *mut c_void,
        t: i32, s: i32, d: i32, max_forget: f32, eps: f32,
    );
    pub fn launch_nemo_wide_write_read_rmsnorm_fp8_rowwise(
        streams: *mut c_void, update: *const c_void, extra_update: *const c_void,
        write_logit: *const c_void, retention_logit: *const c_void,
        read_logit: *const c_void, norm_w: *const c_void,
        out: *mut c_void, out_fp8: *mut u8, out_sc_f32: *mut f32,
        sc_read_logit: *const c_void, sc_norm_w: *const c_void, sc_out: *mut c_void,
        t: i32, s: i32, d: i32, max_forget: f32, eps: f32,
    );
    pub fn launch_nemo_gdp_decay_beta_proj_fused(
        x: *const c_void, w: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        g_out: *mut f32, beta_out: *mut f32, t: i32, h: i32, nh: i32, k: i32,
    );
    pub fn launch_nemo_mtp_norm_concat_bf16(
        emb: *const c_void, h: *const c_void, norm_e: *const c_void, norm_h: *const c_void,
        cat_out: *mut c_void, t: i32, d: i32, eps: f32,
    );
    pub fn launch_nemo_add_rmsnorm_bf16(
        a: *const c_void, b: *const c_void, c_opt: *const c_void, norm_w: *const c_void,
        sum_out: *mut c_void, norm_out: *mut c_void, t: i32, d: i32, eps: f32,
    );
    pub fn launch_nemo_wide_write(
        streams: *mut c_void, update: *const c_void, extra_update: *const c_void,
        write_logit: *const c_void, retention_logit: *const c_void,
        t: i32, s: i32, d: i32, max_forget: f32,
    );
    pub fn launch_nemo_clamped_relu2(x: *const c_void, out: *mut c_void, n: i64, scale: f32);
    pub fn launch_nemo_mxfp8_linear(
        x: *const c_void, w_fp8: *const u8, w_scale: *const u8, y: *mut c_void,
        t: i32, n: i32, k: i32,
    );
    pub fn launch_nemo_mxfp4_moe_w1_relu2(
        x_latent: *const c_void, topk_ids: *const i32,
        w1_fp4: *const u8, w1_scale: *const u8, h_mid: *mut c_void,
        t: i32, topk: i32, n: i32, k: i32, clamp_scale: f32,
    );
    pub fn launch_nemo_mxfp4_moe_w2_accum(
        h_mid: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        w2_fp4: *const u8, w2_scale: *const u8, out_latent: *mut c_void,
        accum_f32_scratch: *mut f32,
        t: i32, topk: i32, n: i32, k: i32,
        norm_w: *const c_void, eps: f32,
    );
    pub fn launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
        x_latent: *const c_void, topk_ids: *const i32,
        expert_counts: *const i32, expert_offsets: *const i32, sorted_ts: *const i32,
        w1_fp4: *const u8, w1_scale: *const u8, h_mid: *mut c_void,
        t: i32, topk: i32, n: i32, clamp_scale: f32,
    );
    pub fn launch_nemo_mxfp4_moe_w2_grouped_k4096(
        h_mid: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        expert_counts: *const i32, expert_offsets: *const i32, sorted_ts: *const i32,
        w2_fp4: *const u8, w2_scale: *const u8, out_latent: *mut c_void,
        accum_f32_scratch: *mut f32,
        t: i32, topk: i32, n: i32,
        norm_w: *const c_void, eps: f32,
    );
    pub fn launch_nemo_mxfp4_moe_w2_unique_k4096(
        h_mid: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        expert_counts: *const i32, expert_offsets: *const i32, sorted_ts: *const i32,
        w2_fp4: *const u8, w2_scale: *const u8, out_latent: *mut c_void,
        accum_f32_scratch: *mut f32,
        t: i32, topk: i32, n: i32,
        norm_w: *const c_void, eps: f32,
    );
    pub fn launch_nemo_mxfp4_moe_batched_prefill(
        x_latent: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        w1_fp4: *const u8, w1_scale: *const u8,
        w2_fp4: *const u8, w2_scale: *const u8,
        h_mid: *mut c_void, out_latent: *mut c_void,
        expert_counts: *mut i32, expert_offsets: *mut i32, sorted_ts: *mut i32,
        accum_f32_scratch: *mut f32,
        t: i32, e: i32, topk: i32, e_hid: i32, lat: i32, clamp_scale: f32,
    );
    pub fn launch_nemo_moe_bucket_experts(
        topk_ids: *const i32, expert_counts: *mut i32, expert_offsets: *mut i32, sorted_ts: *mut i32,
        m_tot: i32, e: i32,
    );
    pub fn launch_nemo_mxfp4_to_mxfp8_swizzle(
        w_fp4: *const u8, w_scale: *const u8, dst_fp8: *mut u8, dst_sc_swz: *mut u8, n: i32, k: i32,
    );
    pub fn launch_nemo_dequant_mxfp4_to_bf16(
        w_fp4: *const u8, w_scale: *const u8, dst_bf16: *mut c_void, n: i32, k: i32,
    );
    pub fn launch_nemo_gather_rows_bf16(
        src: *const c_void, sorted_ts: *const i32, dst: *mut c_void, cnt: i32, d: i32, div_topk: i32,
    );
    pub fn launch_nemo_scatter_add_weighted_f32(
        src_bf16: *const c_void, sorted_ts: *const i32, topk_weights: *const f32,
        dst_f32: *mut f32, cnt: i32, d: i32, topk: i32,
    );
    pub fn launch_nemo_scatter_rows_bf16(
        src_bf16: *const c_void, sorted_ts: *const i32, dst_all_bf16: *mut c_void, cnt: i32, d: i32,
    );
    pub fn launch_nemo_moe_reduce_slots_bf16(
        y_all_bf16: *const c_void, topk_weights: *const f32, out_bf16: *mut c_void, t: i32, topk: i32, d: i32,
    );
    pub fn launch_nemo_mxfp4_moe_prefill_multi(
        x_latent: *const c_void,
        sorted_ts: *const i32,
        counts_host: *const i32,
        offsets_host: *const i32,
        w1_fp4_all: *const u8,
        w1_sc_all: *const u8,
        w2_fp4_all: *const u8,
        w2_sc_all: *const u8,
        scratch_base: *mut c_void,
        e: i32,
        topk: i32,
        e_hid: i32,
        lat: i32,
        clamp_scale: f32,
        fallback_exps_host: *mut i32,
        w2_is_col: i32,
    ) -> i32;
    pub fn launch_nemo_mxfp4_moe_prefill_mxf8f4(
        x_latent: *const c_void,
        sorted_ts: *const i32,
        topk_weights: *const f32,
        counts: *const i32,
        offsets: *const i32,
        w1_fp4_all: *const u8,
        w1_sc_all: *const u8,
        w2_fp4_all: *const u8,
        w2_sc_all: *const u8,
        norm_w: *const c_void,
        out_latent_norm: *mut c_void,
        slot_out_bf16: *mut c_void,
        scratch_base: *mut c_void,
        t: i32,
        e: i32,
        topk: i32,
        clamp_scale: f32,
        eps: f32,
        w2_is_col: i32,
        use_f32_slot: i32,
    );
    pub fn launch_nemo_mxfp4_moe_prefill_mxf8f4_ex(
        x_latent: *const c_void,
        sorted_ts: *const i32,
        topk_weights: *const f32,
        counts: *const i32,
        offsets: *const i32,
        w1_fp4_all: *const u8,
        w1_sc_all: *const u8,
        w2_fp4_all: *const u8,
        w2_sc_all: *const u8,
        norm_w: *const c_void,
        out_latent_norm: *mut c_void,
        out_mxfp8: *mut u8,
        out_mxfp8_sc: *mut u8,
        slot_out_bf16: *mut c_void,
        scratch_base: *mut c_void,
        t: i32,
        e: i32,
        topk: i32,
        clamp_scale: f32,
        eps: f32,
        w2_is_col: i32,
        use_f32_slot: i32,
    );
    pub fn launch_nemo_transpose_mxfp4_experts_inplace(
        data_all: *mut u8, scale_all: *mut u8, e: i32, n: i32, k: i32,
    ) -> i32;
    pub fn launch_nemo_mxfp4_col_to_mxfp8_swizzle(
        w_col_fp4: *const u8, w_col_scale: *const u8, dst_fp8: *mut u8, dst_sc_swz: *mut u8, n: i32, k: i32,
    );
    pub fn launch_nemo_dequant_mxfp4_col_to_bf16(
        w_col_fp4: *const u8, w_col_scale: *const u8, dst_bf16: *mut c_void, n: i32, k: i32,
    );
    pub fn launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
        h_mid: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        w2_col_fp4: *const u8, w2_col_scale: *const u8, out_latent: *mut c_void,
        accum_f32_scratch: *mut f32, t: i32, topk: i32, n: i32,
        norm_w: *const c_void, eps: f32,
    );
    pub fn launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted(
        h_mid: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        sorted_ts: *const i32,
        w2_col_fp4: *const u8, w2_col_scale: *const u8, out_latent: *mut c_void,
        accum_f32_scratch: *mut f32, t: i32, topk: i32, n: i32,
        norm_w: *const c_void, eps: f32,
    );
    pub fn launch_nemo_mxfp4_moe_w2_col_unique_sparse_k4096(
        h_mid: *const c_void, topk_ids: *const i32, topk_weights: *const f32,
        expert_counts: *const i32, expert_offsets: *const i32, sorted_ts: *const i32,
        w2_col_fp4: *const u8, w2_col_scale: *const u8, out_latent: *mut c_void,
        accum_f32_scratch: *mut f32, t: i32, topk: i32, n: i32,
        norm_w: *const c_void, eps: f32,
    );
    pub fn launch_nemo_f32_to_bf16(src: *const f32, dst_bf16: *mut c_void, n: i32);
    pub fn launch_nemo_sigmoid_bias_topk(
        logits: *const f32, bias: *const f32, topk_ids: *mut i32, topk_weights: *mut f32,
        t: i32, e: i32, topk: i32, routed_scale: f32,
    );
    pub fn launch_nemo_sigmoid_bias_topk_pruned(
        logits: *const f32, bias: *const f32, topk_ids: *mut i32, topk_weights: *mut f32,
        t: i32, e: i32, topk: i32, routed_scale: f32,
        min_k: i32, prune_ratio: f32, cum_mass: f32,
    );
    pub fn launch_nemo_build_w1_sign1b(
        w1_fp4: *const u8, w1_sign1b: *mut u8, e: i32, n: i32,
    );
    pub fn launch_nemo_mxfp4_moe_w1_relu2_sparse_grouped_k768(
        x_latent: *const c_void, topk_ids: *const i32,
        expert_counts: *const i32, expert_offsets: *const i32, sorted_ts: *const i32,
        w1_sign1b: *const u8, w1_fp4: *const u8, w1_scale: *const u8,
        h_mid: *mut c_void, scratch_base: *mut c_void,
        t: i32, topk: i32, n: i32, clamp_scale: f32, thr_mult: f32,
    );
    pub fn launch_nemo_gdp_recurrent(
        q: *const c_void, k: *const c_void, v: *const c_void,
        g: *const f32, beta: *const f32, state: *mut f32, state_hist: *mut f32, out: *mut c_void,
        t: i32, h: i32, nh: i32, dk: i32, dv: i32,
    );
    pub fn launch_nemo_gdp_prefill_wy(
        q: *const c_void, k: *const c_void, v: *const c_void,
        g: *const f32, beta: *const f32,
        state: *mut f32, out: *mut c_void, scratch_base: *mut c_void,
        t: i32, h: i32,
    );
    pub fn launch_nemo_dsa_mqa_attn_bf16(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        topk_indices: *const i32, out: *mut c_void,
        t: i32, hq: i32, d: i32, seq_start: i32, topk: i32, scale: f32, q_stride: i32,
    );
    pub fn launch_nemo_causal_conv1d_silu(x: *mut c_void, conv_state: *mut c_void, conv_hist: *mut c_void, w: *const c_void, t: i32, c: i32);
    pub fn launch_nemo_gdp_decay_beta(
        decay_logits: *const c_void, a_log: *const c_void, dt_bias: *const c_void,
        beta_logits: *const c_void, g_out: *mut f32, beta_out: *mut f32,
        t: i32, h: i32, nh: i32,
    );
    pub fn launch_nemo_rmsnorm_gated(
        o: *const c_void, z: *const c_void, w: *const c_void, out: *mut c_void,
        t: i32, h: i32, dv: i32, per_head_w: i32, eps: f32,
    );
    pub fn launch_nemo_rmsnorm_gated_strided(
        o: *const c_void, z_base: *const c_void, w: *const c_void, out: *mut c_void,
        t: i32, h: i32, dv: i32, z_row_stride: i32, z_col_off: i32, per_head_w: i32, eps: f32,
    );
    pub fn launch_nemo_rmsnorm_gated_to_mxfp8_swizzle(
        o: *const c_void, z: *const c_void, w: *const c_void,
        dst_fp8: *mut u8, dst_sc_swz: *mut u8,
        t: i32, h: i32, per_head_w: i32, eps: f32,
    );
    pub fn launch_nemo_rmsnorm_gated_strided_scaled_to_mxfp8_swizzle(
        o: *const c_void, z_base: *const c_void,
        row_scale: *const f32, col_scale: *const f32, row_scale_stride: i32,
        w: *const c_void, dst_fp8: *mut u8, dst_sc_swz: *mut u8,
        t: i32, h: i32, z_row_stride: i32, z_col_off: i32, per_head_w: i32, eps: f32,
    );
    pub fn launch_nemo_gdp_prefill_wy_fused_conv(
        qkvz: *const c_void, row_scale: *const f32, col_scale: *const f32, row_scale_stride: i32,
        conv_q: *mut c_void, conv_k: *mut c_void, conv_v: *mut c_void,
        w_conv_q: *const c_void, w_conv_k: *const c_void, w_conv_v: *const c_void,
        g: *const f32, beta: *const f32,
        state: *mut f32, out: *mut c_void, scratch_base: *mut c_void, rs_copy_buf: *mut f32,
        t: i32, h: i32,
    );
    pub fn launch_nemo_vision_rope2d_bf16(q: *mut c_void, k: *mut c_void, n: i32, h: i32, d: i32, w_p: i32, theta: f32);
    pub fn launch_nemo_vision_mha_bf16(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, n: i32, h: i32, scale: f32);
    pub fn launch_nemo_vision_swiglu_bf16(gate: *const c_void, up: *const c_void, out: *mut c_void, n: i64);
    pub fn launch_nemo_vision_patch_merge_unfold_bf16(src: *const c_void, dst: *mut c_void, h_p: i32, w_p: i32, c: i32);
    pub fn launch_nemo_vision_gelu_tanh_bf16(x: *mut c_void, n: i64);
    pub fn launch_nemo_wide_read_tap_bf16(
        streams: *const c_void, read_logit: *const c_void, dst_taps: *mut c_void,
        t: i32, s: i32, d: i32, tap_idx: i32, num_taps: i32,
    );
    pub fn launch_nemo_vision_scatter_emb_bf16(emb: *mut c_void, img_emb: *const c_void, positions: *const i32, img_offset: i32, n_img: i32, d: i32);
    pub fn launch_nemo_quantize_bf16_col_nvfp4(
        w_bf16: *const c_void, w_col: *mut u8, s_col: *mut u8, k_scale: *mut f32, n: i32, k: i32,
    );
    pub fn launch_nemo_nvfp4_col_sparse_w2(
        h_mid: *const c_void, w_col: *const u8, s_col: *const u8, k_scale: *const f32,
        out: *mut c_void, t: i32, n: i32, k: i32,
    );
    pub fn launch_nemo_clamped_relu2_to_mxfp8_swizzle(
        src_bf16: *const c_void, dst_fp8: *mut u8, dst_sc_swz: *mut u8,
        t: i32, k: i32, clamp_scale: f32,
    );
    pub fn launch_nemo_scaled_clamped_relu2_to_fp8_rowwise(
        src_bf16: *const c_void, row_scale: *const f32, col_scale: *const f32, row_scale_stride: i32,
        dst_fp8: *mut u8, dst_scale: *mut f32,
        t: i32, k: i32, clamp_scale: f32,
    );
    pub fn launch_muse_repack_mma(
        w: *const u8, s: *const u8, wm: *mut u8, sm: *mut u8, n: i32, k: i32,
    );
    pub fn launch_muse_nvfp4_mma_gemm(
        a: *const c_void, m: i32, lda: i32,
        wm: *const u8, sm: *const u8, row_scale: *const f32,
        c: *mut c_void, ldc: i32, n: i32, k: i32, out_f32: i32,
    );
    pub fn launch_muse_nvfp4_mma_gemm_clamped_relu2(
        a: *const c_void, m: i32, lda: i32,
        wm: *const u8, sm: *const u8, row_scale: *const f32,
        c: *mut c_void, ldc: i32, n: i32, k: i32, clamp_scale: f32,
    );
    pub fn launch_q2_bf16_lmhead_rescore_k3072_mma(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, y_f32: *mut f32, m: i32, n: i32,
    );
    pub fn launch_q2_bf16_lmhead_argmax_mma(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, argmax_out: *mut i32, m: i32, n: i32, k: i32,
    );
    pub fn launch_q2_bf16_lmhead_argmax_mma_shortlist(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, argmax_out: *mut i32, m: i32, n_vocab: i32, n_screen: i32, k: i32,
        rare_ids: *const i32, rare_counts: *const i32, max_rare: i32, conf_out: *mut f32,
    );
    pub fn launch_q2_bf16_lmhead_argmax_k3072_mma(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, argmax_out: *mut i32, m: i32, n: i32,
    );
    pub fn launch_q2_bf16_lmhead_topk20_mma(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, sample_ids_out: *mut i32, sample_vals_out: *mut f32, argmax_out: *mut i32,
        m: i32, n: i32, k: i32,
    );
    pub fn launch_q2_bf16_lmhead_topk20_k3072_mma(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, sample_ids_out: *mut i32, sample_vals_out: *mut f32, argmax_out: *mut i32,
        m: i32, n: i32,
    );
    pub fn launch_q2_bf16_lmhead_topk16_mma(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, topk16_ids_out: *mut i32, topk16_vals_out: *mut f32,
        m: i32, n: i32, k: i32,
    );
    pub fn launch_q2_bf16_lmhead_topk_mma(
        x_bf16: *const c_void, w_q2: *const u8, w_scale_bf16: *const c_void, w_bf16: *const c_void,
        cand_ids_scratch: *mut i32, topk_ids_out: *mut i32, topk_vals_out: *mut f32,
        m: i32, n: i32, k: i32, topk: i32,
    );
    pub fn launch_nemo_add_bf16(a: *const c_void, b: *const c_void, dst: *mut c_void, n: i64);
    pub fn launch_nemo_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64);
    pub fn launch_nemo_kv_write_bf16(src: *const c_void, cache: *mut c_void, t: i32, d: i32, seq_start: i32);
    pub fn launch_nemo_layernorm_affine(
        x: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void,
        t: i32, d: i32, eps: f32,
    );
    pub fn launch_nemo_dsa_indexer_reduce_f32(
        raw_dots: *const f32, w: *const c_void, scores: *mut f32,
        t: i32, s: i32, seq_start: i32, w_scale: f32,
    );
    pub fn launch_nemo_dsa_indexer_scores(
        q: *const c_void, w: *const c_void, k_cache: *const c_void, scores: *mut f32,
        t: i32, h: i32, d: i32, seq_start: i32, seq_len_stride: i32, w_scale: f32,
    );
    pub fn launch_nemo_dsa_topk_select(
        scores: *const f32, topk_out: *mut i32, t: i32, seq_start: i32, seq_len_stride: i32, k: i32,
    );
    pub fn launch_nemo_dsa_indexer_scores_batched(
        q: *const c_void, w: *const c_void, k_ptrs: *const *const c_void,
        seq_starts: *const i32, use_topk: *const i32, scores: *mut f32,
        b: i32, step_t: i32, h: i32, d: i32, scores_stride: i32, w_scale: f32,
    );
    pub fn launch_nemo_dsa_topk_select_batched(
        scores: *const f32, seq_starts: *const i32, use_topk: *const i32,
        topk_out: *mut i32, b: i32, step_t: i32, scores_stride: i32, k: i32,
        part_buf: *mut c_void, part_bytes: usize,
    );
    pub fn launch_nemo_idx_k_layernorm_write_fp8(
        raw: *const c_void, w: *const c_void, b: *const c_void,
        dst_fp8: *mut u8, dst_scale: *mut f32,
        t: i32, seq_start: i32, eps: f32,
    );
    pub fn launch_nemo_idx_k_layernorm_write_batched_fp8(
        raw: *const c_void, w: *const c_void, b: *const c_void,
        dst_fp8_ptrs: *const *mut u8, dst_scale_ptrs: *const *mut f32,
        seq_starts: *const i32, b: i32, step_t: i32, eps: f32,
    );
    pub fn launch_nemo_dsa_indexer_scores_fp8(
        q: *const c_void, w: *const c_void, k_cache_fp8: *const u8, k_scale: *const f32,
        scores: *mut f32, t: i32, h: i32, d: i32, seq_start: i32, seq_len_stride: i32, w_scale: f32,
    );
    pub fn launch_nemo_dsa_indexer_scores_batched_fp8(
        q: *const c_void, w: *const c_void, k_ptrs: *const *const u8, k_scale_ptrs: *const *const f32,
        seq_starts: *const i32, use_topk: *const i32, scores: *mut f32,
        b: i32, step_t: i32, h: i32, d: i32, scores_stride: i32, w_scale: f32,
    );
    pub fn launch_nemo_dsa_indexer_topk_fp8_tc(
        q: *const c_void, w: *const c_void, k_fp8: *const u8, k_scale: *const f32,
        topk_out: *mut i32, scratch: *mut c_void, scratch_bytes: usize,
        t: i32, s: i32, seq_start: i32, k: i32, w_scale: f32,
    );
    pub fn launch_nemo_split_qkvz_bf16(
        qkvz: *const c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, z: *mut c_void,
        t: i32, q_dim: i32, k_dim: i32, v_dim: i32, z_dim: i32,
    );
    pub fn launch_nemo_concat_2x_bf16(a: *const c_void, b: *const c_void, dst: *mut c_void, t: i32, d: i32);
    pub fn launch_nemo_split_qkvz_conv1d_silu_batched(
        qkvz: *const c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, z: *mut c_void,
        cq_ptrs: *const *mut c_void, ck_ptrs: *const *mut c_void, cv_ptrs: *const *mut c_void,
        hq_ptrs: *const *mut c_void, hk_ptrs: *const *mut c_void, hv_ptrs: *const *mut c_void,
        w_q: *const c_void, w_k: *const c_void, w_v: *const c_void,
        b: i32, step_t: i32, q_dim: i32, k_dim: i32, v_dim: i32, z_dim: i32,
    );
    pub fn launch_nemo_causal_conv1d_silu_batched(
        x: *mut c_void, state_ptrs: *const *mut c_void, hist_ptrs: *const *mut c_void, w: *const c_void,
        b: i32, step_t: i32, c: i32,
    );
    pub fn launch_nemo_restore_gdp_hist(entries: *const u64, n_gdp: i32, h: i32, nh: i32, pos: i32);
    pub fn launch_nemo_gdp_recurrent_batched(
        q: *const c_void, k: *const c_void, v: *const c_void,
        g: *const f32, beta: *const f32,
        state_ptrs: *const *mut f32, hist_ptrs: *const *mut f32, out: *mut c_void,
        b: i32, step_t: i32, h: i32, nh: i32,
    );
    pub fn launch_nemo_kv_write_batched_bf16(
        src: *const c_void, cache_ptrs: *const *mut c_void, seq_starts: *const i32,
        b: i32, step_t: i32, d: i32,
    );
    pub fn launch_nemo_dsa_mqa_attn_batched_bf16(
        q: *const c_void, k_ptrs: *const *const c_void, v_ptrs: *const *const c_void,
        seq_starts: *const i32, topk_indices: *const i32, use_topk_flags: *const i32,
        out: *mut c_void, b: i32, step_t: i32, hq: i32, d: i32, topk: i32, scale: f32, q_stride: i32,
    );
    pub fn launch_nemo_kv_write_fp8(
        src: *const c_void, cache: *mut u8, scales: *mut f32,
        t: i32, d: i32, seq_start: i32,
    );
    pub fn launch_nemo_kv_write_batched_fp8(
        src: *const c_void, cache_ptrs: *const *mut u8, scale_ptrs: *const *mut f32,
        seq_starts: *const i32, b: i32, step_t: i32, d: i32,
    );
    pub fn launch_nemo_kv_write_from_qkv_fp8(
        qkv: *const c_void, k_cache: *mut u8, v_cache: *mut u8,
        k_scales: *mut f32, v_scales: *mut f32,
        t: i32, q_dim: i32, d: i32, seq_start: i32,
    );
    pub fn launch_nemo_kv_write_from_qkv_batched_fp8(
        qkv: *const c_void, k_ptrs: *const *mut u8, v_ptrs: *const *mut u8,
        k_scale_ptrs: *const *mut f32, v_scale_ptrs: *const *mut f32,
        seq_starts: *const i32, b: i32, step_t: i32, q_dim: i32, d: i32,
    );
    pub fn launch_nemo_kv_write_from_qkv_bf16(
        qkv: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void,
        t: i32, q_dim: i32, d: i32, seq_start: i32,
    );
    pub fn launch_nemo_kv_write_from_qkv_batched_bf16(
        qkv: *const c_void, k_ptrs: *const *mut c_void, v_ptrs: *const *mut c_void,
        seq_starts: *const i32, b: i32, step_t: i32, q_dim: i32, d: i32,
    );
    pub fn launch_nemo_dsa_mqa_attn_fp8(
        q: *const c_void, k_cache: *const u8, v_cache: *const u8,
        k_scales: *const f32, v_scales: *const f32,
        topk_indices: *const i32, out: *mut c_void,
        t: i32, hq: i32, d: i32, seq_start: i32, topk: i32, scale: f32, q_stride: i32,
    );
    pub fn launch_nemo_dsa_mqa_attn_batched_fp8(
        q: *const c_void, k_ptrs: *const *const u8, v_ptrs: *const *const u8,
        k_scale_ptrs: *const *const f32, v_scale_ptrs: *const *const f32,
        seq_starts: *const i32, topk_indices: *const i32, use_topk_flags: *const i32,
        out: *mut c_void, b: i32, step_t: i32, hq: i32, d: i32, topk: i32, scale: f32, q_stride: i32,
        part_buf: *mut c_void, part_bytes: usize,
    );
}

fn cuda_err_name(code: i32) -> String {
    let ptr = unsafe { cuda_error_string(code) };
    if ptr.is_null() {
        return format!("code {}", code);
    }
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    format!("{} ({})", code, s)
}

/// Record a CUDA error code; if it is an unrecoverable/sticky device fault,
/// permanently mark the GPU engine unhealthy so `/health` returns 503 and the
/// scheduler exits for supervisor restart.
pub fn record_cuda_error(code: i32) -> bool {
    if code == 0 {
        return false;
    }
    if unsafe { cuda_is_fatal_error(code) } != 0 {
        FATAL_GPU_CODE.store(code, Ordering::SeqCst);
        FATAL_GPU_ERROR.store(true, Ordering::SeqCst);
        return true;
    }
    false
}

/// Explicitly mark the GPU engine dead (e.g., if the scheduler thread fails CUDA init).
pub fn mark_gpu_dead(code: i32) {
    FATAL_GPU_CODE.store(code, Ordering::SeqCst);
    FATAL_GPU_ERROR.store(true, Ordering::SeqCst);
}

/// True if an unrecoverable CUDA fault has occurred on this process.
pub fn is_gpu_dead() -> bool {
    FATAL_GPU_ERROR.load(Ordering::Acquire)
}

/// Returns the fatal CUDA error code if the GPU is marked dead.
pub fn fatal_gpu_error_code() -> Option<i32> {
    if is_gpu_dead() {
        Some(FATAL_GPU_CODE.load(Ordering::Acquire))
    } else {
        None
    }
}

/// Check `cudaGetLastError()` on the engine stream. In debug builds or when
/// `TORTOISE_CUDA_CHECK=1` is set, also synchronizes the stream (unless a CUDA
/// Graph capture is currently in progress).
pub fn check_last_error() -> Result<()> {
    let sync = *CUDA_CHECK_SYNC.get_or_init(|| {
        cfg!(debug_assertions)
            || std::env::var("TORTOISE_CUDA_CHECK")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
    });
    let err = unsafe { cuda_check_last_error(if sync { 1 } else { 0 }) };
    if err != 0 {
        record_cuda_error(err);
        bail!("CUDA kernel/stream error: {}", cuda_err_name(err));
    }
    Ok(())
}

pub fn init_device(device_id: i32) -> Result<()> {
    let err = unsafe { cuda_init_device(device_id) };
    if err != 0 {
        record_cuda_error(err);
        bail!("cuda_init_device({}) failed: {}", device_id, cuda_err_name(err));
    }
    Ok(())
}

pub fn sync() -> Result<()> {
    let err = unsafe { cuda_sync() };
    if err != 0 {
        record_cuda_error(err);
        bail!("cudaStreamSynchronize failed: {}", cuda_err_name(err));
    }
    Ok(())
}

extern "C" {
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
}

/// Returns `(free_bytes, total_bytes)` of GPU VRAM on the active CUDA device.
pub fn mem_get_info() -> Result<(usize, usize)> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    let err = unsafe { cudaMemGetInfo(&mut free, &mut total) };
    if err != 0 {
        bail!("cudaMemGetInfo failed: {}", err);
    }
    Ok((free, total))
}

pub fn memset_zero(dst: *mut c_void, bytes: usize) -> Result<()> {
    let err = unsafe { cuda_memset_zero(dst, bytes) };
    if err != 0 {
        bail!("cuda_memset_zero failed: {}", err);
    }
    Ok(())
}

pub struct CudaGraphExec {
    ptr: *mut c_void,
}
unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn begin_capture() -> Result<()> {
        let err = unsafe { cuda_graph_begin_capture() };
        if err != 0 { bail!("cudaStreamBeginCapture failed: {}", err); }
        Ok(())
    }
    pub fn end_capture() -> Result<Self> {
        let ptr = unsafe { cuda_graph_end_capture() };
        if ptr.is_null() { bail!("cudaStreamEndCapture failed"); }
        Ok(Self { ptr })
    }
    pub fn launch(&self) -> Result<()> {
        let err = unsafe { cuda_graph_launch(self.ptr) };
        if err != 0 {
            record_cuda_error(err);
            bail!("cudaGraphLaunch failed: {}", cuda_err_name(err));
        }
        Ok(())
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cuda_graph_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Runs `emit` on the auxiliary stream, ordered after all work emitted so far. Later engine-stream work
/// runs concurrently with it until `aux_join()`. Works eagerly and inside a CUDA Graph capture.
pub fn aux_fork(emit: impl FnOnce() -> Result<()>) -> Result<()> {
    let err = unsafe { cuda_aux_fork() };
    if err != 0 { bail!("cuda_aux_fork failed: {}", cuda_err_name(err)); }
    let res = emit(); // always switch back to the engine stream, even if `emit` failed
    let err = unsafe { cuda_aux_end() };
    res?;
    if err != 0 { bail!("cuda_aux_end failed: {}", cuda_err_name(err)); }
    Ok(())
}

/// Orders all later engine-stream work after the last `aux_fork` branch.
pub fn aux_join() -> Result<()> {
    let err = unsafe { cuda_aux_join() };
    if err != 0 { bail!("cuda_aux_join failed: {}", cuda_err_name(err)); }
    Ok(())
}

pub struct PinnedBuf {
    ptr: *mut u8,
    bytes: usize,
}
unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let ptr = unsafe { cuda_alloc_pinned(bytes) } as *mut u8;
        if ptr.is_null() {
            bail!("cudaHostAlloc({}) failed", bytes);
        }
        Ok(Self { ptr, bytes })
    }
    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.bytes
    }
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cuda_free_pinned(self.ptr as *mut c_void) };
        }
    }
}

pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}
unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

/// Async device-to-device copy on the engine stream between raw pointers (e.g. row offsets).
pub fn memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> Result<()> {
    let err = unsafe { cuda_memcpy_d2d(dst, src, bytes) };
    if err != 0 { bail!("cudaMemcpy D2D (raw) failed: {}", err); }
    Ok(())
}

/// Host-to-device copy into a raw device pointer (e.g. an expert cache slot offset).
pub fn memcpy_h2d_raw(dst: *mut c_void, src: *const c_void, bytes: usize) -> Result<()> {
    let err = unsafe { cuda_memcpy_h2d(dst, src, bytes) };
    if err != 0 { bail!("cudaMemcpy H2D (raw) failed: {}", err); }
    Ok(())
}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let ptr = unsafe { cuda_alloc(bytes) };
        if ptr.is_null() {
            bail!("cuda_alloc({}) failed (OOM)", bytes);
        }
        Ok(Self { ptr, bytes })
    }
    pub fn alloc_zeroed(bytes: usize) -> Result<Self> {
        let b = Self::alloc(bytes)?;
        b.zero()?;
        Ok(b)
    }
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let b = Self::alloc(data.len())?;
        b.copy_from_host(data)?;
        Ok(b)
    }
    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes)
    }
    pub fn zero(&self) -> Result<()> {
        let err = unsafe { cuda_memset_zero(self.ptr, self.bytes) };
        if err != 0 { bail!("cudaMemset failed: {}", err); }
        Ok(())
    }
    pub fn copy_from_host(&self, data: &[u8]) -> Result<()> {
        assert!(data.len() <= self.bytes);
        let err = unsafe { cuda_memcpy_h2d(self.ptr, data.as_ptr() as *const c_void, data.len()) };
        if err != 0 {
            record_cuda_error(err);
            bail!("cudaMemcpy H2D failed: {}", cuda_err_name(err));
        }
        Ok(())
    }
    pub fn copy_from_host_async(&self, data: &[u8]) -> Result<()> {
        assert!(data.len() <= self.bytes);
        let err = unsafe { cuda_memcpy_h2d_async(self.ptr, data.as_ptr() as *const c_void, data.len()) };
        if err != 0 {
            record_cuda_error(err);
            bail!("cudaMemcpyAsync H2D failed: {}", cuda_err_name(err));
        }
        Ok(())
    }
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        assert!(dst.len() <= self.bytes);
        let err = unsafe { cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()) };
        if err != 0 {
            record_cuda_error(err);
            bail!("cudaMemcpy D2H failed: {}", cuda_err_name(err));
        }
        Ok(())
    }
    /// Copy `dst.len()` bytes starting at byte `offset` of this buffer to the host.
    pub fn copy_to_host_offset(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        assert!(offset + dst.len() <= self.bytes);
        let src = unsafe { (self.ptr as *const u8).add(offset) as *const c_void };
        let err = unsafe { cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, src, dst.len()) };
        if err != 0 {
            record_cuda_error(err);
            bail!("cudaMemcpy D2H offset failed: {}", cuda_err_name(err));
        }
        Ok(())
    }
    pub fn copy_to_host_slice<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, std::mem::size_of_val(dst))
        };
        self.copy_to_host(bytes)
    }
    pub fn copy_to_raw_device(&self, dst: *mut c_void, bytes: usize) -> Result<()> {
        assert!(bytes <= self.bytes);
        let err = unsafe { cuda_memcpy_d2d(dst, self.ptr, bytes) };
        if err != 0 { bail!("cudaMemcpy D2D (to raw) failed: {}", err); }
        Ok(())
    }
    pub fn copy_from_raw_device(&self, src: *const c_void, bytes: usize) -> Result<()> {
        assert!(bytes <= self.bytes);
        let err = unsafe { cuda_memcpy_d2d(self.ptr, src, bytes) };
        if err != 0 { bail!("cudaMemcpy D2D (from raw) failed: {}", err); }
        Ok(())
    }
    pub fn copy_from_raw_device_offset(&self, offset: usize, src: *const c_void, bytes: usize) -> Result<()> {
        assert!(offset + bytes <= self.bytes);
        let dst = unsafe { (self.ptr as *mut u8).add(offset) as *mut c_void };
        let err = unsafe { cuda_memcpy_d2d(dst, src, bytes) };
        if err != 0 { bail!("cudaMemcpy D2D (from raw offset) failed: {}", err); }
        Ok(())
    }
    pub fn copy_from_host_offset(&self, offset: usize, data: &[u8]) -> Result<()> {
        assert!(offset + data.len() <= self.bytes);
        let dst = unsafe { (self.ptr as *mut u8).add(offset) as *mut c_void };
        let err = unsafe { cuda_memcpy_h2d(dst, data.as_ptr() as *const c_void, data.len()) };
        if err != 0 { bail!("cudaMemcpy H2D offset failed: {}", err); }
        Ok(())
    }
    #[inline] pub fn as_ptr(&self) -> *const c_void { self.ptr }
    #[inline] pub fn as_mut_ptr(&self) -> *mut c_void { self.ptr }
    #[inline] pub fn as_u8_ptr(&self) -> *const u8 { self.ptr as *const u8 }
    #[inline] pub fn as_mut_u8_ptr(&self) -> *mut u8 { self.ptr as *mut u8 }
    #[inline] pub fn as_f32_ptr(&self) -> *const f32 { self.ptr as *const f32 }
    #[inline] pub fn as_mut_f32_ptr(&self) -> *mut f32 { self.ptr as *mut f32 }
    #[inline] pub fn as_i32_ptr(&self) -> *const i32 { self.ptr as *const i32 }
    #[inline] pub fn as_mut_i32_ptr(&self) -> *mut i32 { self.ptr as *mut i32 }
    #[inline] pub fn len_bytes(&self) -> usize { self.bytes }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cuda_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct CublasHandle {
    ptr: *mut c_void,
    dual_nvfp4_max_m: std::sync::atomic::AtomicI32,
}
unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

impl CublasHandle {
    pub fn new() -> Result<Self> {
        let ptr = unsafe { cublas_create_handle() };
        if ptr.is_null() { bail!("cublasCreate failed"); }
        Ok(Self { ptr, dual_nvfp4_max_m: std::sync::atomic::AtomicI32::new(8) })
    }

    /// Handle bound to the auxiliary stream (own cuBLAS workspace, safe next to the engine handle).
    pub fn new_aux() -> Result<Self> {
        let err = unsafe { cuda_aux_init() };
        if err != 0 { bail!("cuda_aux_init failed: {}", cuda_err_name(err)); }
        let h = Self::new()?;
        let err = unsafe { cublas_bind_aux_stream(h.ptr) };
        if err != 0 { bail!("cublasSetStream(aux) failed: {}", err); }
        Ok(h)
    }

    fn effective_dual_max_m(&self) -> i32 {
        let cur_max_m = self.dual_nvfp4_max_m.load(std::sync::atomic::Ordering::Relaxed);
        if cur_max_m <= 0 { return 0; }
        static DUAL_NVFP4_MAX_M_ENV: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
        (*DUAL_NVFP4_MAX_M_ENV.get_or_init(|| {
            std::env::var("TORTOISE_DUAL_NVFP4_MAX_M")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
        }))
        .unwrap_or(cur_max_m)
    }

    /// True if `linear_weight_nt` runs `w` at this `m` without touching the shared scratch buffer.
    pub fn is_scratch_free(&self, m: i32, w: &LinearWeight) -> bool {
        let native = |nv: &Nvfp4Weight| m <= 64 && nv.wm.is_some() && nv.sm.is_some();
        match w {
            LinearWeight::Bf16 { .. } => true,
            LinearWeight::Nvfp4(nv) => native(nv),
            LinearWeight::Dual { nvfp4, .. } => m <= self.effective_dual_max_m() && native(nvfp4),
            _ => false,
        }
    }

    pub fn set_dual_nvfp4_max_m(&self, max_m: i32) {
        self.dual_nvfp4_max_m.store(max_m, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn get_dual_nvfp4_max_m(&self) -> i32 {
        self.dual_nvfp4_max_m.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn linear_bf16_nt(
        &self, m: i32, n: i32, k: i32,
        a: *const c_void, b: *const c_void, c: *mut c_void, out_f32: bool,
    ) -> Result<()> {
        if m == 1 && (k & 7) == 0 {
            unsafe {
                launch_bf16_gemv_nt(a, b, c, n, k, if out_f32 { 1 } else { 0 });
            }
            return Ok(());
        }
        if (2..=8).contains(&m) && (k & 7) == 0 && n <= 512 {
            unsafe {
                launch_bf16_gemm_small_m_nt(a, b, c, m, n, k, if out_f32 { 1 } else { 0 });
            }
            return Ok(());
        }
        let err = unsafe { cublas_gemm_bf16_nt(self.ptr, m, n, k, a, b, c, if out_f32 { 1 } else { 0 }) };
        if err != 0 { bail!("cublasGemmEx({}, {}, {}) failed: {}", m, n, k, err); }
        Ok(())
    }

    pub fn linear_weight_nt(
        &self, m: i32, w: &LinearWeight,
        a: *const c_void, c: *mut c_void, out_f32: bool, scratch_bf16: &DeviceBuf,
    ) -> Result<()> {
        match w {
            LinearWeight::Nvfp4(nw) => self.linear_nvfp4_nt(m, nw, a, c, out_f32, scratch_bf16),
            LinearWeight::Fp8(fw) => self.linear_fp8_nt(m, fw, a, c, out_f32, scratch_bf16),
            LinearWeight::Dual { fp8, nvfp4 } => {
                let max_m = self.effective_dual_max_m();
                if m <= max_m || (m >= 256 && !out_f32 && nvfp4.data.len_bytes() > 16) {
                    self.linear_nvfp4_nt(m, nvfp4, a, c, out_f32, scratch_bf16)
                } else {
                    self.linear_fp8_nt(m, fp8, a, c, out_f32, scratch_bf16)
                }
            }
            LinearWeight::Bf16 { data, n, k } => self.linear_bf16_nt(m, *n, *k, a, data.as_ptr(), c, out_f32),
            LinearWeight::Q2Bf16 { q2_data, q2_scale, bf16_data, n, k } => {
                // Single-pass Tensor-Core (mma.sync.m16n8k16) Q2 screen + BF16 rescore for M <= 32:
                // streams the 200 MB 2-bit head ONCE for up to 32 rows (instead of 2-3x passes at M=12..24)!
                if out_f32 && *k == 3072 && (1..=32).contains(&m) {
                    unsafe {
                        launch_q2_bf16_lmhead_rescore_k3072_mma(
                            a,
                            q2_data.as_u8_ptr(),
                            q2_scale.as_ptr(),
                            bf16_data.as_ptr(),
                            scratch_bf16.as_mut_i32_ptr(),
                            c as *mut f32,
                            m,
                            *n,
                        );
                    }
                    return Ok(());
                }
                if out_f32 && (*k == 2048 || *k == 2560 || *k == 3072) && (1..=16).contains(&m) {
                    let max_chunk = if *k == 3072 { 4 } else { 8 };
                    let mut off = 0i32;
                    while off < m {
                        let chunk = (m - off).min(max_chunk);
                        let a_ptr = unsafe { (a as *const u8).add((off as usize) * (*k as usize) * 2) as *const c_void };
                        let c_ptr = unsafe { (c as *mut f32).add((off as usize) * (*n as usize)) };
                        unsafe {
                            if *k == 2048 {
                                launch_q2_bf16_lmhead_rescore(
                                    a_ptr,
                                    q2_data.as_u8_ptr(),
                                    q2_scale.as_ptr(),
                                    bf16_data.as_ptr(),
                                    scratch_bf16.as_mut_i32_ptr(),
                                    c_ptr,
                                    chunk,
                                    *n,
                                );
                            } else if *k == 2560 {
                                launch_q2_bf16_lmhead_rescore_k2560(
                                    a_ptr,
                                    q2_data.as_u8_ptr(),
                                    q2_scale.as_ptr(),
                                    bf16_data.as_ptr(),
                                    scratch_bf16.as_mut_i32_ptr(),
                                    c_ptr,
                                    chunk,
                                    *n,
                                );
                            } else {
                                launch_q2_bf16_lmhead_rescore_k3072(
                                    a_ptr,
                                    q2_data.as_u8_ptr(),
                                    q2_scale.as_ptr(),
                                    bf16_data.as_ptr(),
                                    scratch_bf16.as_mut_i32_ptr(),
                                    c_ptr,
                                    chunk,
                                    *n,
                                );
                            }
                        }
                        off += chunk;
                    }
                    Ok(())
                } else {
                    self.linear_bf16_nt(m, *n, *k, a, bf16_data.as_ptr(), c, out_f32)
                }
            }
        }
    }

    /// Full exact matrix multiply (bypasses Q2 screening — used for full-vocab prompt logprobs).
    pub fn linear_weight_full_nt(
        &self, m: i32, w: &LinearWeight,
        a: *const c_void, c: *mut c_void, out_f32: bool, scratch_bf16: &DeviceBuf,
    ) -> Result<()> {
        match w {
            LinearWeight::Q2Bf16 { bf16_data, n, k, .. } => {
                self.linear_bf16_nt(m, *n, *k, a, bf16_data.as_ptr(), c, out_f32)
            }
            LinearWeight::Dual { fp8, .. } => {
                self.linear_fp8_nt(m, fp8, a, c, out_f32, scratch_bf16)
            }
            _ => self.linear_weight_nt(m, w, a, c, out_f32, scratch_bf16),
        }
    }

    pub fn linear_fp8_nt(
        &self, m: i32, w: &Fp8Weight,
        a: *const c_void, c: *mut c_void, out_f32: bool, scratch_bf16: &DeviceBuf,
    ) -> Result<()> {
        if m == 1 {
            unsafe {
                launch_fp8_gemv_nt(a, w.data.as_u8_ptr(), w.scale.as_f32_ptr(), c, w.n, w.k, if out_f32 { 1 } else { 0 });
            }
            return Ok(());
        }
        // Native Blackwell sm_121 MXFP8 (VEC32_UE8M0) Tensor Cores for wide prefill M >= 32
        // Skip when N >= 8192 or K >= 8192 where rowwise FP8 TC is 1.25x-2.0x faster on GB10!
        static USE_MXFP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_mxfp8 = *USE_MXFP8.get_or_init(|| std::env::var("TORTOISE_MXFP8_PREFILL").as_deref() != Ok("0"));
        if use_mxfp8 && m >= 32 && !out_f32 && w.n < 8192 && w.k < 8192 && (w.k & 31) == 0 && (w.n & 15) == 0 {
            if let (Some(ref mx_w), Some(ref mx_s)) = (&w.mx_data, &w.mx_scale) {
                let act_fp8_bytes = ((m as usize) * (w.k as usize) + 255) & !255;
                let num_k_tiles = ((w.k as usize / 32) + 3) / 4;
                let act_sc_bytes = ((m as usize + 127) / 128) * num_k_tiles * 512;
                let act_sc_aligned = (act_sc_bytes + 255) & !255;
                if act_fp8_bytes + act_sc_aligned <= scratch_bf16.len_bytes() {
                    let base = scratch_bf16.as_mut_u8_ptr();
                    let act_fp8 = base;
                    let act_sc = unsafe { base.add(act_fp8_bytes) };
                    unsafe {
                        launch_quantize_bf16_to_mxfp8_swizzle(a, act_fp8, act_sc, m, w.k);
                    }
                    let err = unsafe {
                        cublaslt_gemm_mxfp8_nt(
                            m, w.n, w.k,
                            act_fp8, act_sc,
                            mx_w.as_u8_ptr(), mx_s.as_u8_ptr(),
                            c, 0,
                        )
                    };
                    if err == 0 {
                        return Ok(());
                    }
                }
            }
        }
        // Native Blackwell sm_121 cuBLASLt FP8 Tensor Cores when 4*M < 3*K, or when MXFP8 is absent (e.g. w_qkvz),
        // or when BF16 dequant won't fit in scratch.
        static USE_ROWWISE_FP8_NOMX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fp8_nomx = *USE_ROWWISE_FP8_NOMX.get_or_init(|| std::env::var("NEMO_FP8_PREFILL").as_deref() != Ok("0"));
        if m > 8
            && ((m as usize) * 4 < (w.k as usize) * 3
                || (fp8_nomx && (w.mx_data.is_none() || w.n >= 8192 || w.k >= 8192))
                || (w.n as usize) * (w.k as usize) * 2 > scratch_bf16.len_bytes())
            && (w.k & 15) == 0
            && (w.n & 15) == 0
        {
            let act_fp8_bytes = ((m as usize) * (w.k as usize) + 255) & !255;
            let act_sc_bytes = ((m as usize) * 4 + 255) & !255;
            if act_fp8_bytes + act_sc_bytes <= scratch_bf16.len_bytes() {
                let base = scratch_bf16.as_mut_u8_ptr();
                let act_fp8 = base;
                let act_sc = unsafe { base.add(act_fp8_bytes) as *mut f32 };
                unsafe {
                    launch_quantize_bf16_to_fp8_rowwise(a, act_fp8, act_sc, m, w.k);
                }
                let err = unsafe {
                    cublaslt_gemm_fp8_nt(
                        m, w.n, w.k,
                        act_fp8, act_sc,
                        w.data.as_u8_ptr(), w.scale.as_f32_ptr(),
                        c, if out_f32 { 1 } else { 0 },
                    )
                };
                if err == 0 {
                    return Ok(());
                }
            }
        }
        if m <= 8 {
            unsafe {
                launch_fp8_gemm_small_m_nt(a, w.data.as_u8_ptr(), w.scale.as_f32_ptr(), c, m, w.n, w.k, if out_f32 { 1 } else { 0 });
            }
            return Ok(());
        }
        let needed = (w.n as usize) * (w.k as usize) * 2;
        if needed > scratch_bf16.len_bytes() {
            // Large FP8 matrix (e.g., draft_lm_head or full lm_head): tile in chunks of 8!
            let out_elem = if out_f32 { 4usize } else { 2usize };
            let mut off = 0i32;
            while off < m {
                let chunk = (m - off).min(8);
                let a_row = unsafe { (a as *const u8).add((off as usize) * (w.k as usize) * 2) as *const c_void };
                let c_row = unsafe { (c as *mut u8).add((off as usize) * (w.n as usize) * out_elem) as *mut c_void };
                unsafe {
                    if chunk == 1 {
                        launch_fp8_gemv_nt(a_row, w.data.as_u8_ptr(), w.scale.as_f32_ptr(), c_row, w.n, w.k, if out_f32 { 1 } else { 0 });
                    } else {
                        launch_fp8_gemm_small_m_nt(a_row, w.data.as_u8_ptr(), w.scale.as_f32_ptr(), c_row, chunk, w.n, w.k, if out_f32 { 1 } else { 0 });
                    }
                }
                off += chunk;
            }
            return Ok(());
        }
        unsafe {
            launch_dequant_fp8_to_bf16_rowwise(w.data.as_u8_ptr(), w.scale.as_f32_ptr(), scratch_bf16.as_mut_ptr(), w.n, w.k);
        }
        self.linear_bf16_nt(m, w.n, w.k, a, scratch_bf16.as_ptr(), c, out_f32)
    }

    /// FP8/NVFP4 GEMM without outer-scale epilogue when possible: returns
    /// `Some((row_scale, col_scale, row_scale_stride))` (stride=1 for per-row FP8, 0 for scalar NVFP4 `act_s2`)
    /// so the consumer kernel can fuse the scaling, eliminating a full-tensor DRAM read+write pass.
    pub fn linear_weight_nt_maybe_noscale(
        &self, m: i32, w: &LinearWeight,
        a: *const c_void, c: *mut c_void, scratch_bf16: &DeviceBuf,
    ) -> Result<Option<(*const f32, *const f32, i32)>> {
        match w {
            LinearWeight::Fp8(fp8) | LinearWeight::Dual { fp8, .. } => {
                if m >= 16 && (fp8.k & 15) == 0 && (fp8.n & 15) == 0 {
                    let act_fp8_bytes = ((m as usize) * (fp8.k as usize) + 255) & !255;
                    let act_sc_bytes = ((m as usize) * 4 + 255) & !255;
                    if act_fp8_bytes + act_sc_bytes <= scratch_bf16.len_bytes() {
                        let base = scratch_bf16.as_mut_u8_ptr();
                        let act_fp8 = base;
                        let act_sc = unsafe { base.add(act_fp8_bytes) as *mut f32 };
                        unsafe {
                            launch_quantize_bf16_to_fp8_rowwise(a, act_fp8, act_sc, m, fp8.k);
                        }
                        let err = unsafe {
                            cublaslt_gemm_fp8_nt_noscale(
                                m, fp8.n, fp8.k,
                                act_fp8, fp8.data.as_u8_ptr(),
                                c, 0,
                            )
                        };
                        if err == 0 {
                            return Ok(Some((act_sc as *const f32, fp8.scale.as_f32_ptr(), 1)));
                        }
                    }
                }
            }
            LinearWeight::Nvfp4(nv) => {
                if m >= 16 && (nv.k & 63) == 0 && (nv.n & 15) == 0 {
                    let act_fp4_bytes = ((m as usize) * (nv.k as usize / 2) + 255) & !255;
                    let act_sc_bytes = ((m as usize + 127) / 128) * ((nv.k as usize / 16 + 3) / 4) * 512;
                    let act_sc_aligned = (act_sc_bytes + 255) & !255;
                    if act_fp4_bytes + act_sc_aligned + 16 <= scratch_bf16.len_bytes() {
                        let base = scratch_bf16.as_mut_u8_ptr();
                        let act_fp4 = base;
                        let act_sc = unsafe { base.add(act_fp4_bytes) };
                        let act_s2 = unsafe { base.add(act_fp4_bytes + act_sc_aligned) as *mut f32 };
                        unsafe {
                            launch_quantize_bf16_act_to_nvfp4_swizzled(a, act_fp4, act_sc, act_s2, m, nv.k);
                        }
                        let err = unsafe {
                            cublaslt_gemm_nvfp4_nt(
                                m, nv.n, nv.k,
                                act_fp4, act_sc,
                                nv.data.as_u8_ptr(), nv.scale_fp8_swz.as_u8_ptr(),
                                c,
                            )
                        };
                        if err == 0 {
                            return Ok(Some((act_s2 as *const f32, nv.row_scale.as_f32_ptr(), 0)));
                        }
                    }
                }
            }
            _ => {}
        }
        self.linear_weight_nt(m, w, a, c, false, scratch_bf16)?;
        Ok(None)
    }

    /// Fused `linear_weight_nt` + `nemo_clamped_relu2` for W4A16 NVFP4 MMA (`M <= 32, N > 1536`).
    /// Returns `Ok(true)` if fused (caller skips standalone `launch_nemo_clamped_relu2`),
    /// or `Ok(false)` after running unfused `linear_weight_nt`.
    pub fn linear_weight_clamped_relu2_nt(
        &self, m: i32, w: &LinearWeight,
        a: *const c_void, c: *mut c_void, clamp_scale: f32, scratch_bf16: &DeviceBuf,
    ) -> Result<bool> {
        let nv_opt = match w {
            LinearWeight::Nvfp4(nv) => Some(nv),
            LinearWeight::Dual { nvfp4, .. } if m <= self.get_dual_nvfp4_max_m() => Some(nvfp4),
            _ => None,
        };
        if let Some(nv) = nv_opt {
            if (1..=32).contains(&m) && nv.n > 1536 && (nv.n & 31) == 0 && (nv.k & 127) == 0 {
                if let (Some(ref wm), Some(ref sm)) = (&nv.wm, &nv.sm) {
                    unsafe {
                        launch_muse_nvfp4_mma_gemm_clamped_relu2(
                            a, m, nv.k, wm.as_u8_ptr(), sm.as_u8_ptr(), nv.row_scale.as_f32_ptr(),
                            c, nv.n, nv.n, nv.k, clamp_scale,
                        );
                    }
                    return Ok(true);
                }
            }
        }
        self.linear_weight_nt(m, w, a, c, false, scratch_bf16)?;
        Ok(false)
    }

    /// Fast sampled LM-head: Q2 screen -> top-64 + 40 control tokens BF16 rescore -> exact top-20 + argmax.
    /// Zero [M, vocab] FP32 logits traffic! Returns Ok(true) if top-20 was populated directly,
    /// or Ok(false) if it fell back to full logits + argmax.
    pub fn linear_lmhead_topk20_nt(
        &self, m: i32, w: &LinearWeight,
        a: *const c_void, sample_ids_out: *mut i32, sample_vals_out: *mut f32,
        argmax_out: *mut i32, logits_fallback: *mut c_void, scratch_bf16: &DeviceBuf,
    ) -> Result<bool> {
        if let LinearWeight::Q2Bf16 { q2_data, q2_scale, bf16_data, n, k } = w {
            if matches!(*k, 2048 | 2560 | 3072) && m >= 1 && scratch_bf16.len_bytes() >= 320 * 1024 {
                unsafe {
                    launch_q2_bf16_lmhead_topk20_mma(
                        a,
                        q2_data.as_u8_ptr(),
                        q2_scale.as_ptr(),
                        bf16_data.as_ptr(),
                        scratch_bf16.as_mut_i32_ptr(),
                        sample_ids_out,
                        sample_vals_out,
                        argmax_out,
                        m,
                        *n,
                        *k,
                    );
                }
                return Ok(true);
            }
        }
        let n = match w {
            LinearWeight::Nvfp4(nw) => nw.n,
            LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => fw.n,
            LinearWeight::Bf16 { n, .. } | LinearWeight::Q2Bf16 { n, .. } => *n,
        };
        self.linear_weight_nt(m, w, a, logits_fallback, true, scratch_bf16)?;
        unsafe {
            launch_argmax_batched_f32(logits_fallback as *const f32, argmax_out, m, n);
        }
        Ok(false)
    }

    /// Greedy-only LM-head + argmax: skips writing & reading `[M, vocab]` FP32 logits (saves ~50 MB DRAM at M=24!).
    pub fn linear_lmhead_argmax_nt(
        &self, m: i32, w: &LinearWeight,
        a: *const c_void, argmax_out: *mut i32, logits_fallback: *mut c_void, scratch_bf16: &DeviceBuf,
    ) -> Result<()> {
        self.linear_lmhead_argmax_shortlist_nt(m, w, None, a, argmax_out, logits_fallback, scratch_bf16)
    }

    /// Greedy-only LM-head + argmax with optional top-`n_limit` vocab shortlist (for lossless MTP drafting).
    pub fn linear_lmhead_argmax_shortlist_nt(
        &self, m: i32, w: &LinearWeight, n_limit: Option<i32>,
        a: *const c_void, argmax_out: *mut i32, logits_fallback: *mut c_void, scratch_bf16: &DeviceBuf,
    ) -> Result<()> {
        self.linear_lmhead_argmax_shortlist_rare_nt(
            m, w, n_limit, a, argmax_out, logits_fallback, scratch_bf16,
            std::ptr::null(), std::ptr::null(), 0, std::ptr::null_mut(),
        )
    }

    /// Greedy LM-head + argmax with shortlist screen plus exact BF16 rescore of per-row
    /// context rare token IDs (`rare_ids` [M, max_rare], `rare_counts` [M]).
    pub fn linear_lmhead_argmax_shortlist_rare_nt(
        &self, m: i32, w: &LinearWeight, n_limit: Option<i32>,
        a: *const c_void, argmax_out: *mut i32, logits_fallback: *mut c_void, scratch_bf16: &DeviceBuf,
        rare_ids: *const i32, rare_counts: *const i32, max_rare: i32, conf_out: *mut f32,
    ) -> Result<()> {
        if let LinearWeight::Q2Bf16 { q2_data, q2_scale, bf16_data, n, k } = w {
            if matches!(*k, 2048 | 2560 | 3072) && m >= 1 && scratch_bf16.len_bytes() >= 300 * 1024 {
                let n_eff = match n_limit {
                    Some(nl) if nl >= 1024 && nl < *n => nl,
                    _ => *n,
                };
                unsafe {
                    launch_q2_bf16_lmhead_argmax_mma_shortlist(
                        a,
                        q2_data.as_u8_ptr(),
                        q2_scale.as_ptr(),
                        bf16_data.as_ptr(),
                        scratch_bf16.as_mut_i32_ptr(),
                        argmax_out,
                        m,
                        *n,
                        n_eff,
                        *k,
                        rare_ids,
                        rare_counts,
                        max_rare,
                        conf_out,
                    );
                }
                return Ok(());
            }
        }
        let n = match w {
            LinearWeight::Nvfp4(nw) => nw.n,
            LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => fw.n,
            LinearWeight::Bf16 { n, .. } | LinearWeight::Q2Bf16 { n, .. } => *n,
        };
        self.linear_weight_nt(m, w, a, logits_fallback, true, scratch_bf16)?;
        unsafe {
            launch_argmax_batched_f32(logits_fallback as *const f32, argmax_out, m, n);
        }
        Ok(())
    }

    pub fn linear_nvfp4_nt(
        &self, m: i32, w: &Nvfp4Weight,
        a: *const c_void, c: *mut c_void, out_f32: bool, scratch_bf16: &DeviceBuf,
    ) -> Result<()> {
        // W4A16 Tensor-Core MMA (`launch_muse_nvfp4_mma_gemm`):
        // single kernel, BF16 activations (zero FP4 act quant + zero scale_rows_bf16)!
        // Tile in chunks of 64 so MMA-repacked weights (which drop legacy data/scale_fp8)
        // never fall through to dummy buffers even if M > 64 (e.g. TORTOISE_DUAL_NVFP4_MAX_M > 64).
        if m <= 64 || w.data.len_bytes() <= 16 {
        if let (Some(ref wm), Some(ref sm)) = (&w.wm, &w.sm) {
            let mut off = 0i32;
            let out_elem_bytes = if out_f32 { 4usize } else { 2usize };
            while off < m {
                let chunk = (m - off).min(64);
                let a_ptr = unsafe { (a as *const u8).add((off as usize) * (w.k as usize) * 2) as *const c_void };
                let c_ptr = unsafe { (c as *mut u8).add((off as usize) * (w.n as usize) * out_elem_bytes) as *mut c_void };
                unsafe {
                    launch_muse_nvfp4_mma_gemm(
                        a_ptr, chunk, w.k, wm.as_u8_ptr(), sm.as_u8_ptr(), w.row_scale.as_f32_ptr(),
                        c_ptr, w.n, w.n, w.k, if out_f32 { 1 } else { 0 },
                    );
                }
                off += chunk;
            }
            return Ok(());
        }
        }
        if m == 1 {
            unsafe {
                launch_nvfp4_gemv_nt(
                    a, w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(),
                    c, w.n, w.k, if out_f32 { 1 } else { 0 },
                );
            }
            return Ok(());
        }
        if m <= 5 {
            unsafe {
                launch_nvfp4_gemm_small_m_nt(
                    a, w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(),
                    c, m, w.n, w.k, if out_f32 { 1 } else { 0 },
                );
            }
            return Ok(());
        }
        // Native Blackwell sm_121 FP4 Tensor Cores (289.5 TFLOPS, zero BF16 weight dequant!)
        if !out_f32 && (w.k & 63) == 0 && (w.n & 15) == 0 {
            let act_fp4_bytes = ((m as usize) * (w.k as usize / 2) + 255) & !255;
            let act_sc_bytes = ((m as usize + 127) / 128) * ((w.k as usize / 16 + 3) / 4) * 512;
            let act_sc_aligned = (act_sc_bytes + 255) & !255;
            if act_fp4_bytes + act_sc_aligned + 16 <= scratch_bf16.len_bytes() {
                let base = scratch_bf16.as_mut_u8_ptr();
                let act_fp4 = base;
                let act_sc = unsafe { base.add(act_fp4_bytes) };
                let act_s2 = unsafe { base.add(act_fp4_bytes + act_sc_aligned) as *mut f32 };
                unsafe {
                    launch_quantize_bf16_act_to_nvfp4_swizzled(a, act_fp4, act_sc, act_s2, m, w.k);
                }
                let err = unsafe {
                    cublaslt_gemm_nvfp4_nt(
                        m, w.n, w.k,
                        act_fp4, act_sc,
                        w.data.as_u8_ptr(), w.scale_fp8_swz.as_u8_ptr(),
                        c,
                    )
                };
                if err == 0 {
                    unsafe {
                        launch_scale_rows_bf16(c, w.row_scale.as_f32_ptr(), act_s2, m, w.n);
                    }
                    return Ok(());
                }
            }
        }
        if m <= 8 || (out_f32 && (w.n as usize) * (w.k as usize) * 2 > scratch_bf16.len_bytes()) {
            let mut off = 0i32;
            let out_elem_bytes = if out_f32 { 4usize } else { 2usize };
            while off < m {
                let chunk = (m - off).min(8);
                let a_ptr = unsafe { (a as *const u8).add((off as usize) * (w.k as usize) * 2) as *const c_void };
                let c_ptr = unsafe { (c as *mut u8).add((off as usize) * (w.n as usize) * out_elem_bytes) as *mut c_void };
                unsafe {
                    launch_nvfp4_gemm_small_m_nt(
                        a_ptr, w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(),
                        c_ptr, chunk, w.n, w.k, if out_f32 { 1 } else { 0 },
                    );
                }
                off += chunk;
            }
            return Ok(());
        }
        let needed = (w.n as usize) * (w.k as usize) * 2;
        assert!(needed <= scratch_bf16.len_bytes(), "dequant_scratch too small: {} > {}", needed, scratch_bf16.len_bytes());
        unsafe {
            launch_dequant_nvfp4_group16_to_bf16(
                w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(),
                scratch_bf16.as_mut_ptr(), w.n, w.k,
            );
        }
        self.linear_bf16_nt(m, w.n, w.k, a, scratch_bf16.as_ptr(), c, out_f32)
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cublas_destroy_handle(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
