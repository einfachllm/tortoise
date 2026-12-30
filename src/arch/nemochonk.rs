//! Mistral 5 / NemoChonk (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) architecture module.
//!
//! Phase 1: `params.json` config parser, 72-sublayer hybrid schedule decoder
//! (`M` = Rank-3 Householder GDP, `*` = DSA Sparse MQA, `-` = Dense Squared-ReLU FFN,
//! `E` = Latent MXFP4 MoE + Shortcut MoE), and native Blackwell MXFP4/MXFP8/BF16 weight loader.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use crate::cuda::{
    cublaslt_gemm_fp8_nt, cublaslt_gemm_fp8_nt_noscale, cublaslt_gemm_mxfp8_nt, launch_add_bf16_inplace,
    launch_argmax_batched_f32, launch_argmax_f32,
    launch_embed_lookup_bf16,
    launch_nemo_add_rmsnorm_bf16, launch_nemo_bf16_to_f32,
    launch_nemo_causal_conv1d_silu, launch_nemo_clamped_relu2,
    launch_nemo_clamped_relu2_to_mxfp8_swizzle, launch_nemo_concat_2x_bf16,
    launch_nemo_dequant_mxfp4_to_bf16, launch_nemo_dsa_indexer_reduce_f32,
    launch_nemo_dsa_indexer_scores, launch_nemo_dsa_indexer_scores_batched,
    launch_nemo_dsa_indexer_scores_batched_fp8, launch_nemo_dsa_indexer_scores_fp8,
    launch_nemo_dsa_indexer_topk_fp8_tc, launch_nemo_dsa_mqa_attn_batched_bf16,
    launch_nemo_dsa_mqa_attn_batched_fp8, launch_nemo_dsa_mqa_attn_bf16,
    launch_nemo_dsa_mqa_attn_fp8, launch_nemo_dsa_topk_select, launch_nemo_dsa_topk_select_batched,
    launch_nemo_idx_k_layernorm_write_batched_fp8, launch_nemo_idx_k_layernorm_write_fp8,
    launch_nemo_f32_to_bf16,
    launch_nemo_gather_rows_bf16, launch_nemo_gdp_decay_beta_fused,
    launch_nemo_gdp_decay_beta_proj_fused, launch_nemo_gdp_prefill_wy,
    launch_nemo_gdp_prefill_wy_fused_conv,
    launch_nemo_gdp_recurrent, launch_nemo_gdp_recurrent_batched,
    launch_nemo_kv_write_batched_bf16, launch_nemo_kv_write_batched_fp8, launch_nemo_kv_write_bf16,
    launch_nemo_kv_write_fp8, launch_nemo_kv_write_from_qkv_batched_bf16,
    launch_nemo_kv_write_from_qkv_batched_fp8, launch_nemo_kv_write_from_qkv_bf16,
    launch_nemo_kv_write_from_qkv_fp8, launch_nemo_layernorm_affine, launch_nemo_moe_bucket_experts,
    launch_nemo_moe_reduce_slots_bf16, launch_nemo_mtp_norm_concat_bf16,
    launch_nemo_dequant_mxfp4_col_to_bf16,
    launch_nemo_mxfp4_col_to_mxfp8_swizzle,
    launch_nemo_mxfp4_moe_prefill_multi, launch_nemo_mxfp4_moe_prefill_mxf8f4,
    launch_nemo_mxfp4_moe_prefill_mxf8f4_ex,
    launch_nemo_mxfp4_moe_w1_relu2, launch_nemo_mxfp4_moe_w1_relu2_grouped_k768,
    launch_nemo_mxfp4_moe_w2_accum, launch_nemo_mxfp4_moe_w2_col_sparse_k4096,
    launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted,
    launch_nemo_mxfp4_moe_w2_unique_k4096,
    launch_nemo_mxfp4_to_mxfp8_swizzle, launch_nemo_restore_gdp_hist, launch_nemo_rmsnorm_gated,
    launch_nemo_rmsnorm_gated_strided, launch_nemo_rmsnorm_gated_to_mxfp8_swizzle,
    launch_nemo_rmsnorm_gated_strided_scaled_to_mxfp8_swizzle,
    launch_nemo_scaled_clamped_relu2_to_fp8_rowwise,
    launch_nemo_scatter_add_weighted_f32, launch_nemo_scatter_rows_bf16,
    launch_copy_block_in_tap_bf16, launch_nemo_wide_read_tap_bf16,
    launch_nemo_build_w1_sign1b, launch_nemo_mxfp4_moe_w1_relu2_sparse_grouped_k768,
    launch_nemo_sigmoid_bias_topk, launch_nemo_sigmoid_bias_topk_pruned, launch_nemo_split_qkvz_bf16,
    launch_nemo_split_qkvz_conv1d_prefill_scaled,
    launch_nemo_split_qkvz_conv1d_silu_batched,
    launch_nemo_transpose_mxfp4_experts_inplace,
    launch_nemo_vision_gelu_tanh_bf16, launch_nemo_vision_mha_bf16,
    launch_nemo_vision_patch_merge_unfold_bf16, launch_nemo_vision_rope2d_bf16,
    launch_nemo_vision_scatter_emb_bf16, launch_nemo_vision_swiglu_bf16,
    launch_nemo_quantize_bf16_col_nvfp4, launch_nemo_nvfp4_col_sparse_w2,
    launch_nemo_wide_init_from_emb,
    launch_nemo_wide_read_rmsnorm, launch_nemo_wide_write,
    launch_nemo_wide_write_read_rmsnorm, launch_nemo_wide_write_read_rmsnorm_fp8_rowwise,
    launch_nemo_wide_write_read_rmsnorm_mxfp8,
    launch_quantize_bf16_to_mxfp8_swizzle, launch_rmsnorm_plain_bf16, CublasHandle, CudaGraphExec,
    DeviceBuf,
};
use crate::safetensors::{LinearDtype, LinearWeight, Mxfp4Weight, ShardedSafeTensors};

/// Sublayer kind decoded from `params.json`'s `hybrid_layer_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoLayerKind {
    /// `M` — Gated Delta Product (Rank-3 Householder linear attention, BF16)
    Gdp,
    /// `*` — DeepSeek/Mistral Sparse Attention (MQA 16Q/1KV, NoPE, FP8 KV + top-2048 indexer, MXFP8)
    Dsa,
    /// `-` — Dense Squared-ReLU FFN (MXFP8)
    DenseFfn,
    /// `E` — Latent MXFP4 MoE (512 experts, top-10, latent 768 + 1 MXFP8 shared expert + shortcut MoE)
    Moe,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoDsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub rope_head_dim: usize,
    #[serde(default)]
    pub match_nope: bool,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    #[serde(default)]
    pub fp8_indexer: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoMoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default)]
    pub expert_latent_rms_norm: bool,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub renorm_strategy: String,
    #[serde(default)]
    pub use_load_balancing_bias: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoGdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    #[serde(default)]
    pub output_gate: String,
    pub num_householder: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoWideResidualConfig {
    pub num_residuals: usize,
    #[serde(default)]
    pub wide_embedding: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoResidualConfig {
    pub wide_residual: NemoWideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoMtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub shortcut_moe: bool,
    pub dsa: Option<NemoDsaConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoVisionConfig {
    pub image_token_id: i32,
    pub image_break_token_id: i32,
    pub image_end_token_id: i32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_channels: usize,
    pub image_size: usize,
    #[serde(default)]
    pub max_image_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f32,
}

fn default_vision_rope_theta() -> f32 {
    10000.0
}

fn default_norm_eps() -> f32 {
    1e-5
}

fn default_clamp_scale() -> f32 {
    16.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub dsa: NemoDsaConfig,
    pub moe: NemoMoeConfig,
    pub gdp: NemoGdpConfig,
    pub residual: NemoResidualConfig,
    pub mtp: Option<NemoMtpConfig>,
    #[serde(default)]
    pub vision_encoder: Option<NemoVisionConfig>,
    pub hybrid_layer_pattern: String,
    #[serde(default = "default_clamp_scale")]
    pub squared_relu_tanh_clamp_scale: f32,
    #[serde(default)]
    pub unemb_logits_in_fp32: bool,
}

impl NemoChonkConfig {
    /// Detect whether `model_dir` is a Mistral 5 / NemoChonk checkpoint (`params.json` with `gdp` & `hybrid_layer_pattern`).
    pub fn is_nemochonk_dir(model_dir: &Path) -> bool {
        let p = model_dir.join("params.json");
        if !p.is_file() {
            return false;
        }
        if let Ok(s) = std::fs::read_to_string(&p) {
            s.contains("\"hybrid_layer_pattern\"") && s.contains("\"gdp\"") && s.contains("\"wide_residual\"")
        } else {
            false
        }
    }

    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("params.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {:?}", path))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {:?}", path))?;
        let kinds = cfg.layer_kinds()?;
        if kinds.len() != cfg.n_layers {
            bail!(
                "NemoChonk hybrid_layer_pattern length {} != n_layers {}",
                kinds.len(),
                cfg.n_layers
            );
        }
        Ok(cfg)
    }

    pub fn layer_kinds(&self) -> Result<Vec<NemoLayerKind>> {
        let mut out = Vec::with_capacity(self.hybrid_layer_pattern.len());
        for ch in self.hybrid_layer_pattern.chars() {
            match ch {
                'M' => out.push(NemoLayerKind::Gdp),
                '*' => out.push(NemoLayerKind::Dsa),
                '-' => out.push(NemoLayerKind::DenseFfn),
                'E' => out.push(NemoLayerKind::Moe),
                other => bail!("Unknown hybrid_layer_pattern char '{}'", other),
            }
        }
        Ok(out)
    }

    pub fn num_residuals(&self) -> usize {
        self.residual.wide_residual.num_residuals
    }
}

/// 3-stream wide residual reader/writer connection weights for a single sublayer.
pub struct NemoWideResidualWeights {
    pub read_logit: DeviceBuf,      // BF16 [3]
    pub write_logit: DeviceBuf,     // BF16 [3]
    pub retention_logit: DeviceBuf, // BF16 [3]
}

impl NemoWideResidualWeights {
    fn load(st: &ShardedSafeTensors, prefix: &str) -> Result<Self> {
        Ok(Self {
            read_logit: st.upload_device(&format!("{}.reader.read_logit", prefix))?,
            write_logit: st.upload_device(&format!("{}.writer.write_logit", prefix))?,
            retention_logit: st.upload_device(&format!("{}.writer.discount.retention_logit", prefix))?,
        })
    }
}

/// `M` sublayer: Rank-3 Householder Gated Delta Product (FP8 projections, BF16 decay/beta/norms).
pub struct NemoGdpLayerWeights {
    pub norm: DeviceBuf,
    pub conn: NemoWideResidualWeights,
    pub w_qkvz: LinearWeight, // fused [wq; wk; wv; wo_gate] = [18432, 3072] FP8
    pub wo: LinearWeight,
    pub w_decay_beta: DeviceBuf, // fused [w_decay; w_beta] = [96, 3072] BF16
    pub a_log: DeviceBuf,
    pub dt_bias: DeviceBuf,
    pub q_conv1d: DeviceBuf,
    pub k_conv1d: DeviceBuf,
    pub v_conv1d: DeviceBuf,
    pub o_norm: DeviceBuf,
}

/// `*` sublayer: Sparse MQA Attention (FP8 projections + 4-head top-2048 indexer).
pub struct NemoDsaLayerWeights {
    pub norm: DeviceBuf,
    pub conn: NemoWideResidualWeights,
    pub w_qkv: LinearWeight, // fused [wq; wk; wv] = [4608, 3072]
    pub wo: LinearWeight, // [3072, 4096]
    pub idx_q_input_norm_w: DeviceBuf,
    pub idx_q_input_norm_b: DeviceBuf,
    pub idx_k_norm_w: DeviceBuf,
    pub idx_k_norm_b: DeviceBuf,
    pub idx_wq_b: LinearWeight, // [512, 3072]
    pub idx_wk: DeviceBuf,   // BF16 [128, 3072]
    pub idx_weights_proj: DeviceBuf, // BF16 [4, 3072]
}

/// Column-major NVFP4 `[K, N]` copy for 100% lossless exact-zero ReLU^2 sparse decode (`T <= 4`).
pub struct NemoColNvfp4 {
    pub w_col: DeviceBuf,   // [K, N/2] u8
    pub s_col: DeviceBuf,   // [K, N/16] fp8
    pub k_scale: DeviceBuf, // [K] f32
    pub n: i32,
    pub k: i32,
}

impl NemoColNvfp4 {
    fn from_bf16_tensor(st: &ShardedSafeTensors, name: &str) -> Result<Option<Self>> {
        // Opt-in only: W4A16 MMA (muse_nvfp4_mma_gemm) beats scalar col-sparse at T=3..4 on GB10.
        if std::env::var("NEMO_SPARSE_SHARED_W2").as_deref() != Ok("1") {
            return Ok(None);
        }
        let (bytes, meta) = st.get_bytes(name)?;
        if meta.dtype != "BF16" || meta.shape.len() != 2 {
            return Ok(None);
        }
        let n = meta.shape[0] as usize;
        let k = meta.shape[1] as usize;
        if (n & 63) != 0 {
            return Ok(None);
        }
        let tmp = DeviceBuf::from_bytes(bytes)?;
        let w_col = DeviceBuf::alloc(k * (n / 2))?;
        let s_col = DeviceBuf::alloc(k * (n / 16))?;
        let k_scale = DeviceBuf::alloc(k * 4)?;
        unsafe {
            launch_nemo_quantize_bf16_col_nvfp4(
                tmp.as_ptr(),
                w_col.as_mut_u8_ptr(),
                s_col.as_mut_u8_ptr(),
                k_scale.as_mut_f32_ptr(),
                n as i32,
                k as i32,
            );
        }
        crate::cuda::sync()?;
        Ok(Some(Self { w_col, s_col, k_scale, n: n as i32, k: k as i32 }))
    }
}

/// `-` sublayer: Dense Squared-ReLU FFN (FP8).
pub struct NemoDenseFfnWeights {
    pub norm: DeviceBuf,
    pub conn: NemoWideResidualWeights,
    pub w1: LinearWeight, // [12288, 3072]
    pub w2: LinearWeight, // [3072, 12288]
    pub w2_col: Option<NemoColNvfp4>,
}

/// `E` sublayer: Latent MXFP4 MoE + FP8 Shared Expert + Shortcut MoE.
pub struct NemoMoeLayerWeights {
    pub norm: DeviceBuf,
    pub conn: NemoWideResidualWeights,
    pub gate: DeviceBuf,                   // BF16 [512, 3072]
    pub router_biases: DeviceBuf,          // F32 [512]
    pub routed_down_proj: LinearWeight,    // [768, 3072]
    pub routed_norm: DeviceBuf,            // BF16 [768]
    pub routed_up_proj: LinearWeight,      // [3072, 768]
    pub experts_w1: Mxfp4Weight,           // stacked [512, 4096, 384] U8 + [512, 4096, 24] UE8M0
    pub w1_sign1b: Option<DeviceBuf>,      // optional [512, 4096, 96] 1-bit sign screener
    pub experts_w2: Mxfp4Weight,           // stacked [512, 768, 2048] U8 + [512, 768, 128] UE8M0
    pub shared_w1: LinearWeight,           // [4096, 3072]
    pub shared_w2: LinearWeight,           // [3072, 4096]
    pub shared_w2_col: Option<NemoColNvfp4>,
    pub shortcut_pre_norm: DeviceBuf,
    pub shortcut_read_logit: DeviceBuf,
}

pub enum NemoLayerWeights {
    Gdp(NemoGdpLayerWeights),
    Dsa(NemoDsaLayerWeights),
    DenseFfn(NemoDenseFfnWeights),
    Moe(NemoMoeLayerWeights),
}

/// Native MTP-3 speculative decoding head (`mtp_layers.0` + `mtp_linear` + `mtp_norm*`).
pub struct NemoMtpWeights {
    pub mtp_linear: LinearWeight,      // [3072, 6144] FP8
    pub mtp_norm: DeviceBuf,           // [3072]
    pub mtp_norm_e: DeviceBuf,         // [3072]
    pub mtp_norm_h: DeviceBuf,         // [3072]
    pub attn_norm: DeviceBuf,
    pub w_qkv: LinearWeight, // fused [wq; wk; wv] = [4608, 3072]
    pub wk: LinearWeight,
    pub wv: LinearWeight,
    pub wo: LinearWeight,
    pub ffn_norm: DeviceBuf,
    pub gate: DeviceBuf,
    pub router_biases: DeviceBuf,
    pub routed_down_proj: LinearWeight,
    pub routed_norm: DeviceBuf,
    pub routed_up_proj: LinearWeight,
    pub experts_w1: Mxfp4Weight,
    pub w1_sign1b: Option<DeviceBuf>,
    pub experts_w2: Mxfp4Weight,
    pub shared_w1: LinearWeight,
    pub shared_w2: LinearWeight,
    pub shortcut_pre_norm: DeviceBuf,
    // Top-2048 sparse-attention indexer (same shapes as the trunk DSA layers)
    pub idx_q_input_norm_w: DeviceBuf,
    pub idx_q_input_norm_b: DeviceBuf,
    pub idx_k_norm_w: DeviceBuf,
    pub idx_k_norm_b: DeviceBuf,
    pub idx_wq_b: LinearWeight,      // [512, 3072]
    pub idx_wk: DeviceBuf,           // BF16 [128, 3072]
    pub idx_weights_proj: DeviceBuf, // BF16 [4, 3072]
}

impl NemoMtpWeights {
    fn load(st: &ShardedSafeTensors, cfg: &NemoChonkConfig, dense_dtype: LinearDtype) -> Result<Self> {
        let p = "mtp_layers.0";
        let dt = dense_dtype;
        let wq = st.upload_device_linear(&format!("{}.attention.wq.weight", p), dt)?;
        let wk = st.upload_device_linear(&format!("{}.attention.wk.weight", p), dt)?;
        let wv = st.upload_device_linear(&format!("{}.attention.wv.weight", p), dt)?;
        let w_qkv = LinearWeight::concat_rows(&[&wq, &wk, &wv])?;
        Ok(Self {
            mtp_linear: st.upload_device_linear("mtp_linear.weight", dt)?,
            mtp_norm: st.upload_device("mtp_norm.weight")?,
            mtp_norm_e: st.upload_device("mtp_norm_e.weight")?,
            mtp_norm_h: st.upload_device("mtp_norm_h.weight")?,
            attn_norm: st.upload_device(&format!("{}.attention_norm.weight", p))?,
            w_qkv,
            wk,
            wv,
            wo: st.upload_device_linear(&format!("{}.attention.wo.weight", p), dt)?,
            ffn_norm: st.upload_device(&format!("{}.ffn_norm.weight", p))?,
            gate: st.upload_device(&format!("{}.gate.weight", p))?,
            router_biases: st.upload_device(&format!("{}.router_biases", p))?,
            routed_down_proj: st.upload_device_linear(&format!("{}.routed_expert_down_proj.weight", p), dt)?,
            routed_norm: st.upload_device(&format!("{}.routed_expert_norm.weight", p))?,
            routed_up_proj: st.upload_device_linear(&format!("{}.routed_expert_up_proj.weight", p), dt)?,
            experts_w1: st.upload_device_mxfp4_experts_stacked(p, "w1", cfg.moe.num_experts)?,
            w1_sign1b: None,
            experts_w2: st.upload_device_mxfp4_experts_stacked(p, "w2", cfg.moe.num_experts)?,
            shared_w1: st.upload_device_linear(&format!("{}.shared_experts.w1.weight", p), dt)?,
            shared_w2: st.upload_device_linear(&format!("{}.shared_experts.w2.weight", p), dt)?,
            shortcut_pre_norm: st.upload_device(&format!("{}.shortcut_moe_pre_norm.weight", p))?,
            idx_q_input_norm_w: st.upload_device(&format!("{}.attention.indexer.q_input_norm.weight", p))?,
            idx_q_input_norm_b: st.upload_device(&format!("{}.attention.indexer.q_input_norm.bias", p))?,
            idx_k_norm_w: st.upload_device(&format!("{}.attention.indexer.k_norm.weight", p))?,
            idx_k_norm_b: st.upload_device(&format!("{}.attention.indexer.k_norm.bias", p))?,
            idx_wq_b: st.upload_device_linear(&format!("{}.attention.indexer.wq_b.weight", p), dt)?,
            idx_wk: st.upload_device(&format!("{}.attention.indexer.wk.weight", p))?,
            idx_weights_proj: st.upload_device(&format!("{}.attention.indexer.weights_proj.weight", p))?,
        })
    }
}

pub struct NemoVisionLayerWeights {
    pub attention_norm: DeviceBuf,
    pub wq: LinearWeight,
    pub wk: LinearWeight,
    pub wv: LinearWeight,
    pub wo: LinearWeight,
    pub ffn_norm: DeviceBuf,
    pub w1: LinearWeight,
    pub w2: LinearWeight,
    pub w3: LinearWeight,
}

pub struct NemoVisionWeights {
    pub config: NemoVisionConfig,
    pub patch_conv: LinearWeight, // BF16 [2048, 588]
    pub ln_pre: DeviceBuf,        // BF16 [2048]
    pub layers: Vec<NemoVisionLayerWeights>,
    pub pre_mm_projector_norm: DeviceBuf, // BF16 [2048]
    pub patch_merger: LinearWeight,       // BF16 [2048, 8192]
    pub adapter_w_in: LinearWeight,       // BF16 [3072, 2048]
    pub adapter_w_out: LinearWeight,      // BF16 [3072, 3072]
}

impl NemoVisionWeights {
    fn load(st: &ShardedSafeTensors, vcfg: &NemoVisionConfig) -> Result<Self> {
        let patch_dim = vcfg.num_channels * vcfg.patch_size * vcfg.patch_size;
        let patch_conv_buf = st.upload_device("vision_encoder.patch_conv.weight")?;
        let patch_conv = LinearWeight::Bf16 {
            data: patch_conv_buf,
            n: vcfg.hidden_size as i32,
            k: patch_dim as i32,
        };
        let ln_pre = st.upload_device("vision_encoder.ln_pre.weight")?;
        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for i in 0..vcfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{}", i);
            layers.push(NemoVisionLayerWeights {
                attention_norm: st.upload_device(&format!("{}.attention_norm.weight", p))?,
                wq: st.upload_device_linear(&format!("{}.attention.wq.weight", p), LinearDtype::Fp8)?,
                wk: st.upload_device_linear(&format!("{}.attention.wk.weight", p), LinearDtype::Fp8)?,
                wv: st.upload_device_linear(&format!("{}.attention.wv.weight", p), LinearDtype::Fp8)?,
                wo: st.upload_device_linear(&format!("{}.attention.wo.weight", p), LinearDtype::Fp8)?,
                ffn_norm: st.upload_device(&format!("{}.ffn_norm.weight", p))?,
                w1: st.upload_device_linear(&format!("{}.feed_forward.w1.weight", p), LinearDtype::Fp8)?,
                w2: st.upload_device_linear(&format!("{}.feed_forward.w2.weight", p), LinearDtype::Fp8)?,
                w3: st.upload_device_linear(&format!("{}.feed_forward.w3.weight", p), LinearDtype::Fp8)?,
            });
        }
        let pre_mm_projector_norm = st.upload_device("pre_mm_projector_norm.weight")?;
        let patch_merger = st.upload_device_linear("patch_merger.merging_layer.weight", LinearDtype::Bf16)?;
        let adapter_w_in = st.upload_device_linear("vision_language_adapter.w_in.weight", LinearDtype::Bf16)?;
        let adapter_w_out = st.upload_device_linear("vision_language_adapter.w_out.weight", LinearDtype::Bf16)?;
        Ok(Self {
            config: vcfg.clone(),
            patch_conv,
            ln_pre,
            layers,
            pre_mm_projector_norm,
            patch_merger,
            adapter_w_in,
            adapter_w_out,
        })
    }
}

pub struct NemoChonkWeights {
    pub config: NemoChonkConfig,
    pub tok_embeddings: DeviceBuf,
    pub wide_residual_readout: DeviceBuf,
    pub norm: DeviceBuf,
    pub output: LinearWeight,
    pub layers: Vec<NemoLayerWeights>,
    pub mtp: Option<NemoMtpWeights>,
    pub vision: Option<NemoVisionWeights>,
    /// True when MoE `experts_w2` (trunk + MTP) were transposed in-place at load time
    /// into neuron-major `w2_col` layout (`[E, K, N/2]` FP4 + `[E, K/32, N]` UE8M0) for
    /// ReLU²-activation-sparse FC2 decode/verify. Disable with `NEMO_SPARSE_FC2=0`.
    pub w2_is_col: bool,
}

impl NemoChonkWeights {
    /// Load all 72 NemoChonk text sublayers onto GPU (FP8 dense/GDP/DSA/shared + Q2/BF16 LM-head + MXFP4 experts).
    pub fn load(model_dir: &Path) -> Result<Self> {
        let config = NemoChonkConfig::from_model_dir(model_dir)?;
        let kinds = config.layer_kinds()?;
        let st = ShardedSafeTensors::open(model_dir)?;
        let (gdp_dtype, dsa_dtype, ffn_dtype) = match std::env::var("NEMO_DENSE_DTYPE").as_deref() {
            Ok("fp8") | Ok("FP8") => (LinearDtype::Fp8, LinearDtype::Fp8, LinearDtype::Fp8),
            Ok("nvfp4") | Ok("NVFP4") => (LinearDtype::Nvfp4, LinearDtype::Nvfp4, LinearDtype::Nvfp4),
            Ok("dual") | Ok("DUAL") => (LinearDtype::Dual, LinearDtype::Dual, LinearDtype::Dual),
            Ok("dual_ffn") | Ok("DUAL_FFN") => (LinearDtype::Fp8, LinearDtype::Fp8, LinearDtype::Dual),
            Ok("dual_no_dsa") => (LinearDtype::Dual, LinearDtype::Fp8, LinearDtype::Dual),
            _ => (LinearDtype::Dual, LinearDtype::Dual, LinearDtype::Dual), // full Dual W4A16 on GDP + DSA + FFN + MoE shared/latent (+3.6% B=1/C4 decode)
        };

        let tok_embeddings = st.upload_device("tok_embeddings.weight")?;
        let wide_residual_readout = st.upload_device("wide_residual_readout.read_logit")?;
        let norm = st.upload_device("norm.weight")?;
        let output = st.upload_device_linear("output.weight", LinearDtype::Q2Bf16)?;

        let mut layers = Vec::with_capacity(kinds.len());
        for (i, kind) in kinds.into_iter().enumerate() {
            let p = format!("layers.{}", i);
            let lw = match kind {
                NemoLayerKind::Gdp => {
                    let wq = st.upload_device_linear(&format!("{}.attention.wq.weight", p), gdp_dtype)?;
                    let wk = st.upload_device_linear(&format!("{}.attention.wk.weight", p), gdp_dtype)?;
                    let wv = st.upload_device_linear(&format!("{}.attention.wv.weight", p), gdp_dtype)?;
                    let wo_gate = st.upload_device_linear(&format!("{}.attention.wo_gate.weight", p), gdp_dtype)?;
                    let w_qkvz = LinearWeight::concat_rows(&[&wq, &wk, &wv, &wo_gate])?;
                    let w_decay_raw = st.upload_device(&format!("{}.attention.w_decay.weight", p))?;
                    let w_beta_raw = st.upload_device(&format!("{}.attention.w_beta.weight", p))?;
                    let w_decay_beta = DeviceBuf::alloc(w_decay_raw.len_bytes() + w_beta_raw.len_bytes())?;
                    w_decay_raw.copy_to_raw_device(w_decay_beta.as_mut_ptr(), w_decay_raw.len_bytes())?;
                    unsafe {
                        let dst_b = w_decay_beta.as_mut_u8_ptr().add(w_decay_raw.len_bytes()) as *mut std::ffi::c_void;
                        w_beta_raw.copy_to_raw_device(dst_b, w_beta_raw.len_bytes())?;
                    }
                    NemoLayerWeights::Gdp(NemoGdpLayerWeights {
                        norm: st.upload_device(&format!("{}.attention_norm.weight", p))?,
                        conn: NemoWideResidualWeights::load(&st, &format!("{}.attention_connection", p))?,
                        w_qkvz,
                        wo: st.upload_device_linear(&format!("{}.attention.wo.weight", p), gdp_dtype)?,
                        w_decay_beta,
                        a_log: st.upload_device(&format!("{}.attention.decay.A_log", p))?,
                        dt_bias: st.upload_device(&format!("{}.attention.decay.dt_bias", p))?,
                        q_conv1d: st.upload_device(&format!("{}.attention.q_conv1d.weight", p))?,
                        k_conv1d: st.upload_device(&format!("{}.attention.k_conv1d.weight", p))?,
                        v_conv1d: st.upload_device(&format!("{}.attention.v_conv1d.weight", p))?,
                        o_norm: st.upload_device(&format!("{}.attention.o_norm.weight", p))?,
                    })
                }
                NemoLayerKind::Dsa => {
                    let wq = st.upload_device_linear(&format!("{}.attention.wq.weight", p), dsa_dtype)?;
                    let wk = st.upload_device_linear(&format!("{}.attention.wk.weight", p), dsa_dtype)?;
                    let wv = st.upload_device_linear(&format!("{}.attention.wv.weight", p), dsa_dtype)?;
                    let w_qkv = LinearWeight::concat_rows(&[&wq, &wk, &wv])?;
                    NemoLayerWeights::Dsa(NemoDsaLayerWeights {
                    norm: st.upload_device(&format!("{}.attention_norm.weight", p))?,
                    conn: NemoWideResidualWeights::load(&st, &format!("{}.attention_connection", p))?,
                    w_qkv,
                    wo: st.upload_device_linear(&format!("{}.attention.wo.weight", p), dsa_dtype)?,
                    idx_q_input_norm_w: st.upload_device(&format!("{}.attention.indexer.q_input_norm.weight", p))?,
                    idx_q_input_norm_b: st.upload_device(&format!("{}.attention.indexer.q_input_norm.bias", p))?,
                    idx_k_norm_w: st.upload_device(&format!("{}.attention.indexer.k_norm.weight", p))?,
                    idx_k_norm_b: st.upload_device(&format!("{}.attention.indexer.k_norm.bias", p))?,
                    idx_wq_b: st.upload_device_linear(&format!("{}.attention.indexer.wq_b.weight", p), LinearDtype::Fp8)?,
                    idx_wk: st.upload_device(&format!("{}.attention.indexer.wk.weight", p))?,
                    idx_weights_proj: st.upload_device(&format!("{}.attention.indexer.weights_proj.weight", p))?,
                    })
                }
                NemoLayerKind::DenseFfn => NemoLayerWeights::DenseFfn(NemoDenseFfnWeights {
                    norm: st.upload_device(&format!("{}.ffn_norm.weight", p))?,
                    conn: NemoWideResidualWeights::load(&st, &format!("{}.ffn_connection", p))?,
                    w1: st.upload_device_linear(&format!("{}.ffn.ffn.w1.weight", p), ffn_dtype)?,
                    w2: st.upload_device_linear(&format!("{}.ffn.ffn.w2.weight", p), ffn_dtype)?,
                    w2_col: if ffn_dtype == LinearDtype::Dual {
                        NemoColNvfp4::from_bf16_tensor(&st, &format!("{}.ffn.ffn.w2.weight", p))?
                    } else {
                        None
                    },
                }),
                NemoLayerKind::Moe => {
                    // Shortcut MoE pairs share the preceding attention sublayer's tensor index (i - 1).
                    let mp = if i > 0 && st.get_bytes(&format!("layers.{}.ffn_norm.weight", i - 1)).is_ok() {
                        format!("layers.{}", i - 1)
                    } else {
                        p.clone()
                    };
                    NemoLayerWeights::Moe(NemoMoeLayerWeights {
                    norm: st.upload_device(&format!("{}.ffn_norm.weight", mp))?,
                    conn: NemoWideResidualWeights::load(&st, &format!("{}.ffn_connection", mp))?,
                    gate: st.upload_device(&format!("{}.gate.weight", mp))?,
                    router_biases: st.upload_device(&format!("{}.router_biases", mp))?,
                    routed_down_proj: st.upload_device_linear(&format!("{}.routed_expert_down_proj.weight", mp), ffn_dtype)?,
                    routed_norm: st.upload_device(&format!("{}.routed_expert_norm.weight", mp))?,
                    routed_up_proj: st.upload_device_linear(&format!("{}.routed_expert_up_proj.weight", mp), ffn_dtype)?,
                    experts_w1: st.upload_device_mxfp4_experts_stacked(&mp, "w1", config.moe.num_experts)?,
                    w1_sign1b: None,
                    experts_w2: st.upload_device_mxfp4_experts_stacked(&mp, "w2", config.moe.num_experts)?,
                    shared_w1: st.upload_device_linear(&format!("{}.shared_experts.w1.weight", mp), ffn_dtype)?,
                    shared_w2: st.upload_device_linear(&format!("{}.shared_experts.w2.weight", mp), ffn_dtype)?,
                    shared_w2_col: if ffn_dtype == LinearDtype::Dual {
                        NemoColNvfp4::from_bf16_tensor(&st, &format!("{}.shared_experts.w2.weight", mp))?
                    } else {
                        None
                    },
                    shortcut_pre_norm: st.upload_device(&format!("{}.shortcut_moe_pre_norm.weight", mp))?,
                    shortcut_read_logit: st.upload_device(&format!("{}.shortcut_moe_reader.read_logit", mp))?,
                    })
                }
            };
            layers.push(lw);
        }

        let mtp_dtype = ffn_dtype;
        let mut mtp = if config.mtp.is_some() {
            match NemoMtpWeights::load(&st, &config, mtp_dtype) {
                Ok(m) => {
                    tracing::info!("Loaded NemoChonk native MTP-3 drafter weights");
                    Some(m)
                }
                Err(e) => {
                    tracing::warn!("Skipping NemoChonk MTP-3 weights: {}", e);
                    None
                }
            }
        } else {
            None
        };

        let sparse_w1 = std::env::var("NEMO_SPARSE_W1").as_deref() == Ok("1")
            && config.moe.expert_latent_dim == 768
            && config.moe.expert_hidden_dim == 4096;
        if sparse_w1 {
            let t_s1 = std::time::Instant::now();
            let e = config.moe.num_experts as i32;
            let e_hid = config.moe.expert_hidden_dim as i32;
            let sign_bytes = (config.moe.num_experts) * (config.moe.expert_hidden_dim) * 96;
            let mut n_built = 0usize;
            for lw in &mut layers {
                if let NemoLayerWeights::Moe(m) = lw {
                    if let Ok(buf) = DeviceBuf::alloc(sign_bytes) {
                        unsafe {
                            launch_nemo_build_w1_sign1b(
                                m.experts_w1.data.as_u8_ptr(),
                                buf.as_mut_u8_ptr(),
                                e,
                                e_hid,
                            );
                        }
                        m.w1_sign1b = Some(buf);
                        n_built += 1;
                    }
                }
            }
            if let Some(ref mut m) = mtp {
                if let Ok(buf) = DeviceBuf::alloc(sign_bytes) {
                    unsafe {
                        launch_nemo_build_w1_sign1b(
                            m.experts_w1.data.as_u8_ptr(),
                            buf.as_mut_u8_ptr(),
                            e,
                            e_hid,
                        );
                    }
                    m.w1_sign1b = Some(buf);
                    n_built += 1;
                }
            }
            let _ = crate::cuda::sync();
            tracing::info!(
                "Built 1-bit sign W1 screener for {} MoE layers ({:.2} GiB) in {:.3}s (NEMO_SPARSE_W1 enabled, thr={:.2})",
                n_built,
                (n_built * sign_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                t_s1.elapsed().as_secs_f64(),
                nemo_w1_screen_thr(),
            );
        }

        let w2_is_col = std::env::var("NEMO_SPARSE_FC2").as_deref() != Ok("0")
            && config.moe.expert_latent_dim == 768
            && config.moe.expert_hidden_dim == 4096;
        if w2_is_col {
            let t_tr = std::time::Instant::now();
            let e = config.moe.num_experts as i32;
            let lat = config.moe.expert_latent_dim as i32;
            let e_hid = config.moe.expert_hidden_dim as i32;
            let mut n_transposed = 0usize;
            for lw in &layers {
                if let NemoLayerWeights::Moe(m) = lw {
                    let rc = unsafe {
                        launch_nemo_transpose_mxfp4_experts_inplace(
                            m.experts_w2.data.as_mut_u8_ptr(),
                            m.experts_w2.scale_ue8m0.as_mut_u8_ptr(),
                            e, lat, e_hid,
                        )
                    };
                    if rc != 0 {
                        bail!("NemoChonk in-place w2->w2_col transpose failed (rc={})", rc);
                    }
                    n_transposed += 1;
                }
            }
            if let Some(ref m) = mtp {
                let rc = unsafe {
                    launch_nemo_transpose_mxfp4_experts_inplace(
                        m.experts_w2.data.as_mut_u8_ptr(),
                        m.experts_w2.scale_ue8m0.as_mut_u8_ptr(),
                        e, lat, e_hid,
                    )
                };
                if rc != 0 {
                    bail!("NemoChonk MTP in-place w2->w2_col transpose failed (rc={})", rc);
                }
                n_transposed += 1;
            }
            tracing::info!(
                "Transposed {} MoE w2 layers in-place to neuron-major w2_col (+0 GiB VRAM) in {:.3}s (ReLU²-sparse FC2 enabled)",
                n_transposed,
                t_tr.elapsed().as_secs_f64()
            );
        }

        let vision = if std::env::var("NEMO_NO_VISION").as_deref() == Ok("1") {
            None
        } else if let Some(ref vcfg) = config.vision_encoder {
            if st.get_bytes("vision_encoder.patch_conv.weight").is_ok() {
                let t_vis = std::time::Instant::now();
                match NemoVisionWeights::load(&st, vcfg) {
                    Ok(v) => {
                        tracing::info!(
                            "Loaded NemoChonk Pixtral vision encoder ({} layers, dim={}, patch={}, merge={}) in {:.2}s",
                            v.layers.len(),
                            v.config.hidden_size,
                            v.config.patch_size,
                            v.config.spatial_merge_size,
                            t_vis.elapsed().as_secs_f64()
                        );
                        Some(v)
                    }
                    Err(e) => {
                        tracing::warn!("Skipping NemoChonk vision encoder: {}", e);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        tracing::info!(
            "Loaded NemoChonk weights: {} sublayers (dim={}, experts={}, top_k={}, latent={}, mtp={}, vision={}, sparse_fc2={})",
            layers.len(),
            config.dim,
            config.moe.num_experts,
            config.moe.num_experts_per_tok,
            config.moe.expert_latent_dim,
            mtp.is_some(),
            vision.is_some(),
            w2_is_col,
        );

        Ok(Self {
            config,
            tok_embeddings,
            wide_residual_readout,
            norm,
            output,
            layers,
            mtp,
            vision,
            w2_is_col,
        })
    }
}

/// Maximum tokens per speculative verify step (`1` anchor + up to `15` drafts; fast T<=16 fused GEMM regime).
pub const NEMO_MAX_VERIFY_T: usize = 16;

/// Maximum concurrent resident session slots for NemoChonk-Nano-95B (tiered KV slots;
/// `4 x 1M` primary + up to `8 x 256K` secondary fits the 128 GB Spark budget).
pub const NEMO_MAX_SLOTS: usize = 12;
/// Maximum context-derived rare vocab IDs rescored exactly per draft row.
pub const NEMO_MTP_RARE_MAX: usize = 512;

/// Chunk limit for direct grouped MXFP4 prefill MoE (no host sync, master weights read once).
pub const NEMO_MOE_DIRECT_PREFILL_MAX_T: usize = 128;

fn nemo_moe_group_min_t() -> usize {
    static GROUP_MIN_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GROUP_MIN_T.get_or_init(|| {
        std::env::var("NEMO_MOE_GROUP_MIN_T")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(3)
    })
}

fn nemo_w1_screen_thr() -> f32 {
    static THR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *THR.get_or_init(|| {
        std::env::var("NEMO_W1_THR")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(-1.85)
    })
}

/// Optional adaptive expert pruning (defaults to exact top_k=10 unless NEMO_MIN_TOPK < 10).
fn nemo_adaptive_topk_params(topk: i32) -> (i32, f32, f32) {
    static PARAMS: std::sync::OnceLock<(i32, f32, f32)> = std::sync::OnceLock::new();
    let (min_k, ratio, mass) = *PARAMS.get_or_init(|| {
        let mk = std::env::var("NEMO_MIN_TOPK")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .unwrap_or(10);
        let r = std::env::var("NEMO_TOPK_RATIO")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.0);
        let m = std::env::var("NEMO_TOPK_MASS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0);
        (mk, r, m)
    });
    (min_k.clamp(1, topk), ratio, mass)
}


/// Per-session recurrent (GDP) + KV (DSA) + Indexer K + MTP-3 KV state for NemoChonk-Nano-95B.
pub struct NemoSessionCache {
    pub gdp_ssm: Vec<DeviceBuf>,    // 32 x [24, 128, 64] F32
    pub gdp_conv_q: Vec<DeviceBuf>, // 32 x [24*128, 3] BF16
    pub gdp_conv_k: Vec<DeviceBuf>, // 32 x [24*3*128, 3] BF16
    pub gdp_conv_v: Vec<DeviceBuf>, // 32 x [24*3*64, 3] BF16
    pub dsa_k: Vec<DeviceBuf>,      // 8 x [max_ctx, 256] FP8 (1B) or BF16 (2B)
    pub dsa_v: Vec<DeviceBuf>,      // 8 x [max_ctx, 256] FP8 (1B) or BF16 (2B)
    pub dsa_k_scale: Vec<DeviceBuf>,// 8 x [max_ctx] F32 (when kv_fp8)
    pub dsa_v_scale: Vec<DeviceBuf>,// 8 x [max_ctx] F32 (when kv_fp8)
    pub dsa_idx_k: Vec<DeviceBuf>,      // 8 x [max_ctx, 128] FP8 (1B) when idx_fp8 else BF16 (2B)
    pub dsa_idx_k_scale: Vec<DeviceBuf>,// 8 x [max_ctx] F32 (when idx_fp8; 16B dummy otherwise)
    pub mtp_k: DeviceBuf,           // [max_ctx, 256] FP8 (1B) or BF16 (2B)
    pub mtp_v: DeviceBuf,           // [max_ctx, 256] FP8 (1B) or BF16 (2B)
    pub mtp_k_scale: DeviceBuf,     // [max_ctx] F32 (when kv_fp8; 16B dummy otherwise)
    pub mtp_v_scale: DeviceBuf,     // [max_ctx] F32 (when kv_fp8; 16B dummy otherwise)
    pub mtp_idx_k: DeviceBuf,       // [max_ctx, 128] FP8 (1B) when idx_fp8 else BF16 (2B)
    pub mtp_idx_k_scale: DeviceBuf, // [max_ctx] F32 (when idx_fp8; 16B dummy otherwise)
    pub gdp_ssm_hist: Vec<DeviceBuf>,    // 32 x [4, 24, 128, 64] F32 (zero-rollback MTP verify!)
    pub gdp_conv_q_hist: Vec<DeviceBuf>, // 32 x [4, 24*128, 3] BF16
    pub gdp_conv_k_hist: Vec<DeviceBuf>, // 32 x [4, 24*3*128, 3] BF16
    pub gdp_conv_v_hist: Vec<DeviceBuf>, // 32 x [4, 24*3*64, 3] BF16
    pub restore_entries: DeviceBuf,      // [32*4*3] u64: first n_gdp SSM, then 3*n_gdp conv
    pub n_gdp: usize,
    pub gdp_h: usize,
    pub gdp_nh: usize,
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub max_ctx: usize,
    pub dsa_head_dim: usize,
    pub dsa_idx_dim: usize,
    pub kv_fp8: bool,
    pub idx_fp8: bool,
}

pub struct NemoCacheSnapshot {
    pub seq_len: usize,
    pub mtp_seq_len: usize,
    pub data: DeviceBuf,
}

impl NemoCacheSnapshot {
    pub fn len_bytes(&self) -> usize {
        self.data.len_bytes()
    }
}

impl NemoSessionCache {
    pub fn alloc(cfg: &NemoChonkConfig, max_ctx: usize, kv_fp8: bool) -> Result<Self> {
        if kv_fp8 {
            anyhow::ensure!(
                cfg.head_dim == 256 && cfg.n_heads == 16,
                "NemoChonk FP8 KV kernels require head_dim == 256 and n_heads == 16 (got head_dim={}, n_heads={})",
                cfg.head_dim,
                cfg.n_heads
            );
        }
        let kinds = cfg.layer_kinds()?;
        let n_gdp = kinds.iter().filter(|&&k| k == NemoLayerKind::Gdp).count();
        let n_dsa = kinds.iter().filter(|&&k| k == NemoLayerKind::Dsa).count();

        let h = cfg.gdp.n_qk_heads;
        let dk = cfg.gdp.qk_head_dim;
        let dv = cfg.gdp.v_head_dim;
        let nh = cfg.gdp.num_householder;
        let ssm_bytes = h * dk * dv * 4;
        let conv_q_bytes = h * dk * 3 * 2;
        let conv_k_bytes = h * nh * dk * 3 * 2;
        let conv_v_bytes = h * nh * dv * 3 * 2;
        let kv_elem_bytes = if kv_fp8 { 1 } else { 2 };
        let dsa_kv_bytes = max_ctx * cfg.head_dim * kv_elem_bytes;
        let dsa_scale_bytes = if kv_fp8 { max_ctx * 4 } else { 16 };
        let idx_fp8 = cfg.dsa.head_dim == 128
            && cfg.dsa.n_heads == 4
            && std::env::var("NEMO_IDX_FP8").as_deref() != Ok("0");
        let dsa_idx_bytes = max_ctx * cfg.dsa.head_dim * (if idx_fp8 { 1 } else { 2 });
        let dsa_idx_scale_bytes = if idx_fp8 { max_ctx * 4 } else { 16 };

        let mut gdp_ssm = Vec::with_capacity(n_gdp);
        let mut gdp_conv_q = Vec::with_capacity(n_gdp);
        let mut gdp_conv_k = Vec::with_capacity(n_gdp);
        let mut gdp_conv_v = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            gdp_ssm.push(DeviceBuf::alloc_zeroed(ssm_bytes)?);
            gdp_conv_q.push(DeviceBuf::alloc_zeroed(conv_q_bytes)?);
            gdp_conv_k.push(DeviceBuf::alloc_zeroed(conv_k_bytes)?);
            gdp_conv_v.push(DeviceBuf::alloc_zeroed(conv_v_bytes)?);
        }

        let mut dsa_k = Vec::with_capacity(n_dsa);
        let mut dsa_v = Vec::with_capacity(n_dsa);
        let mut dsa_k_scale = Vec::with_capacity(n_dsa);
        let mut dsa_v_scale = Vec::with_capacity(n_dsa);
        let mut dsa_idx_k = Vec::with_capacity(n_dsa);
        let mut dsa_idx_k_scale = Vec::with_capacity(n_dsa);
        for _ in 0..n_dsa {
            dsa_k.push(DeviceBuf::alloc_zeroed(dsa_kv_bytes)?);
            dsa_v.push(DeviceBuf::alloc_zeroed(dsa_kv_bytes)?);
            dsa_k_scale.push(DeviceBuf::alloc_zeroed(dsa_scale_bytes)?);
            dsa_v_scale.push(DeviceBuf::alloc_zeroed(dsa_scale_bytes)?);
            dsa_idx_k.push(DeviceBuf::alloc_zeroed(dsa_idx_bytes)?);
            dsa_idx_k_scale.push(DeviceBuf::alloc_zeroed(dsa_idx_scale_bytes)?);
        }

        let mut gdp_ssm_hist = Vec::with_capacity(n_gdp);
        let mut gdp_conv_q_hist = Vec::with_capacity(n_gdp);
        let mut gdp_conv_k_hist = Vec::with_capacity(n_gdp);
        let mut gdp_conv_v_hist = Vec::with_capacity(n_gdp);
        // S_0 + tiny replay history ((4 + NH*192) f32/head/step for t=1..NEMO_MAX_VERIFY_T-2):
        // saves ~156 MiB VRAM/slot (~1.25 GiB for 8 slots) + 24 MiB*(step_t-2) DRAM writes/slot/step!
        let rp_stride = 4 + cfg.gdp.num_householder * 192;
        let ssm_hist_bytes = ssm_bytes + (NEMO_MAX_VERIFY_T.saturating_sub(2)) * cfg.gdp.n_v_heads * rp_stride * 4;
        for _ in 0..n_gdp {
            gdp_ssm_hist.push(DeviceBuf::alloc(ssm_hist_bytes)?);
            gdp_conv_q_hist.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * conv_q_bytes)?);
            gdp_conv_k_hist.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * conv_k_bytes)?);
            gdp_conv_v_hist.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * conv_v_bytes)?);
        }

        let mut entries: Vec<u64> = Vec::with_capacity(n_gdp * 4 * 3);
        for i in 0..n_gdp {
            entries.push(gdp_ssm[i].as_ptr() as u64);
            entries.push(gdp_ssm_hist[i].as_ptr() as u64);
            entries.push(gdp_ssm[i].len_bytes() as u64);
        }
        for i in 0..n_gdp {
            entries.push(gdp_conv_q[i].as_ptr() as u64);
            entries.push(gdp_conv_q_hist[i].as_ptr() as u64);
            entries.push(gdp_conv_q[i].len_bytes() as u64);
            entries.push(gdp_conv_k[i].as_ptr() as u64);
            entries.push(gdp_conv_k_hist[i].as_ptr() as u64);
            entries.push(gdp_conv_k[i].len_bytes() as u64);
            entries.push(gdp_conv_v[i].as_ptr() as u64);
            entries.push(gdp_conv_v_hist[i].as_ptr() as u64);
            entries.push(gdp_conv_v[i].len_bytes() as u64);
        }
        let restore_entries = DeviceBuf::alloc((entries.len() * 8).max(16))?;
        let entry_bytes = unsafe {
            std::slice::from_raw_parts(entries.as_ptr() as *const u8, entries.len() * 8)
        };
        restore_entries.copy_from_host(entry_bytes)?;

        Ok(Self {
            gdp_ssm,
            gdp_conv_q,
            gdp_conv_k,
            gdp_conv_v,
            dsa_k,
            dsa_v,
            dsa_k_scale,
            dsa_v_scale,
            dsa_idx_k,
            dsa_idx_k_scale,
            mtp_k: DeviceBuf::alloc_zeroed(dsa_kv_bytes)?,
            mtp_v: DeviceBuf::alloc_zeroed(dsa_kv_bytes)?,
            mtp_k_scale: DeviceBuf::alloc_zeroed(dsa_scale_bytes)?,
            mtp_v_scale: DeviceBuf::alloc_zeroed(dsa_scale_bytes)?,
            mtp_idx_k: DeviceBuf::alloc_zeroed(dsa_idx_bytes)?,
            mtp_idx_k_scale: DeviceBuf::alloc_zeroed(dsa_idx_scale_bytes)?,
            gdp_ssm_hist,
            gdp_conv_q_hist,
            gdp_conv_k_hist,
            gdp_conv_v_hist,
            restore_entries,
            n_gdp,
            gdp_h: cfg.gdp.n_v_heads,
            gdp_nh: cfg.gdp.num_householder,
            seq_len: 0,
            mtp_seq_len: 0,
            max_ctx,
            dsa_head_dim: cfg.head_dim,
            dsa_idx_dim: cfg.dsa.head_dim,
            kv_fp8,
            idx_fp8,
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        for b in &self.gdp_ssm { b.zero()?; }
        for b in &self.gdp_conv_q { b.zero()?; }
        for b in &self.gdp_conv_k { b.zero()?; }
        for b in &self.gdp_conv_v { b.zero()?; }
        self.seq_len = 0;
        self.mtp_seq_len = 0;
        Ok(())
    }

    /// Zero-rollback MTP restore: single GPU kernel copies S_0 + conv (pos=0) or replays S_pos from S_0 (pos>=1).
    pub fn restore_gdp_from_hist(&mut self, pos: usize, new_seq_len: usize) -> Result<()> {
        unsafe {
            launch_nemo_restore_gdp_hist(
                self.restore_entries.as_ptr() as *const u64,
                self.n_gdp as i32,
                self.gdp_h as i32,
                self.gdp_nh as i32,
                pos as i32,
            );
        }
        self.seq_len = new_seq_len;
        Ok(())
    }

    pub fn snapshot(&self) -> Result<NemoCacheSnapshot> {
        let kv_elem = if self.kv_fp8 { 1 } else { 2 };
        let kv_used = self.seq_len * self.dsa_head_dim * kv_elem;
        let sc_used = if self.kv_fp8 { self.seq_len * 4 } else { 0 };
        let idx_used = self.seq_len * self.dsa_idx_dim * (if self.idx_fp8 { 1 } else { 2 });
        let idx_sc_used = if self.idx_fp8 { self.seq_len * 4 } else { 0 };
        let mtp_used = self.mtp_seq_len * self.dsa_head_dim * kv_elem;
        let mtp_sc_used = if self.kv_fp8 { self.mtp_seq_len * 4 } else { 0 };
        let mtp_idx_used = self.mtp_seq_len * self.dsa_idx_dim * (if self.idx_fp8 { 1 } else { 2 });
        let mtp_idx_sc_used = if self.idx_fp8 { self.mtp_seq_len * 4 } else { 0 };
        let mut total = 0usize;
        for b in &self.gdp_ssm { total += b.len_bytes(); }
        for b in &self.gdp_conv_q { total += b.len_bytes(); }
        for b in &self.gdp_conv_k { total += b.len_bytes(); }
        for b in &self.gdp_conv_v { total += b.len_bytes(); }
        total += self.dsa_k.len() * (kv_used + sc_used) * 2;
        total += self.dsa_idx_k.len() * (idx_used + idx_sc_used);
        total += (mtp_used + mtp_sc_used) * 2 + mtp_idx_used + mtp_idx_sc_used;

        let buf = DeviceBuf::alloc(total.max(16))?;
        let mut off = 0usize;
        let base = buf.as_mut_u8_ptr();
        unsafe {
            for b in self.gdp_ssm.iter()
                .chain(self.gdp_conv_q.iter())
                .chain(self.gdp_conv_k.iter())
                .chain(self.gdp_conv_v.iter())
            {
                let n = b.len_bytes();
                b.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, n)?;
                off += n;
            }
            if kv_used > 0 {
                for b in self.dsa_k.iter().chain(self.dsa_v.iter()) {
                    b.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, kv_used)?;
                    off += kv_used;
                }
            }
            if sc_used > 0 {
                for b in self.dsa_k_scale.iter().chain(self.dsa_v_scale.iter()) {
                    b.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, sc_used)?;
                    off += sc_used;
                }
            }
            if idx_used > 0 {
                for b in &self.dsa_idx_k {
                    b.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, idx_used)?;
                    off += idx_used;
                }
            }
            if idx_sc_used > 0 {
                for b in &self.dsa_idx_k_scale {
                    b.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, idx_sc_used)?;
                    off += idx_sc_used;
                }
            }
            if mtp_used > 0 {
                self.mtp_k.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, mtp_used)?;
                off += mtp_used;
                self.mtp_v.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, mtp_used)?;
                off += mtp_used;
            }
            if mtp_sc_used > 0 {
                self.mtp_k_scale.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, mtp_sc_used)?;
                off += mtp_sc_used;
                self.mtp_v_scale.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, mtp_sc_used)?;
                off += mtp_sc_used;
            }
            if mtp_idx_used > 0 {
                self.mtp_idx_k.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, mtp_idx_used)?;
                off += mtp_idx_used;
            }
            if mtp_idx_sc_used > 0 {
                self.mtp_idx_k_scale.copy_to_raw_device(base.add(off) as *mut std::ffi::c_void, mtp_idx_sc_used)?;
            }
        }
        Ok(NemoCacheSnapshot { seq_len: self.seq_len, mtp_seq_len: self.mtp_seq_len, data: buf })
    }

    pub fn restore(&mut self, snap: &NemoCacheSnapshot) -> Result<()> {
        let kv_elem = if self.kv_fp8 { 1 } else { 2 };
        let kv_used = snap.seq_len * self.dsa_head_dim * kv_elem;
        let sc_used = if self.kv_fp8 { snap.seq_len * 4 } else { 0 };
        let idx_used = snap.seq_len * self.dsa_idx_dim * (if self.idx_fp8 { 1 } else { 2 });
        let idx_sc_used = if self.idx_fp8 { snap.seq_len * 4 } else { 0 };
        let mtp_used = snap.mtp_seq_len * self.dsa_head_dim * kv_elem;
        let mtp_sc_used = if self.kv_fp8 { snap.mtp_seq_len * 4 } else { 0 };
        let mtp_idx_used = snap.mtp_seq_len * self.dsa_idx_dim * (if self.idx_fp8 { 1 } else { 2 });
        let mtp_idx_sc_used = if self.idx_fp8 { snap.mtp_seq_len * 4 } else { 0 };
        let mut off = 0usize;
        let base = snap.data.as_u8_ptr();
        unsafe {
            for b in self.gdp_ssm.iter()
                .chain(self.gdp_conv_q.iter())
                .chain(self.gdp_conv_k.iter())
                .chain(self.gdp_conv_v.iter())
            {
                let n = b.len_bytes();
                b.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, n)?;
                off += n;
            }
            if kv_used > 0 {
                for b in self.dsa_k.iter().chain(self.dsa_v.iter()) {
                    b.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, kv_used)?;
                    off += kv_used;
                }
            }
            if sc_used > 0 {
                for b in self.dsa_k_scale.iter().chain(self.dsa_v_scale.iter()) {
                    b.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, sc_used)?;
                    off += sc_used;
                }
            }
            if idx_used > 0 {
                for b in &self.dsa_idx_k {
                    b.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, idx_used)?;
                    off += idx_used;
                }
            }
            if idx_sc_used > 0 {
                for b in &self.dsa_idx_k_scale {
                    b.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, idx_sc_used)?;
                    off += idx_sc_used;
                }
            }
            if mtp_used > 0 {
                self.mtp_k.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, mtp_used)?;
                off += mtp_used;
                self.mtp_v.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, mtp_used)?;
                off += mtp_used;
            }
            if mtp_sc_used > 0 {
                self.mtp_k_scale.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, mtp_sc_used)?;
                off += mtp_sc_used;
                self.mtp_v_scale.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, mtp_sc_used)?;
                off += mtp_sc_used;
            }
            if mtp_idx_used > 0 {
                self.mtp_idx_k.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, mtp_idx_used)?;
                off += mtp_idx_used;
            }
            if mtp_idx_sc_used > 0 {
                self.mtp_idx_k_scale.copy_from_raw_device(base.add(off) as *const std::ffi::c_void, mtp_idx_sc_used)?;
            }
        }
        self.seq_len = snap.seq_len;
        self.mtp_seq_len = snap.mtp_seq_len;
        Ok(())
    }
}

/// Reusable GPU scratchpads for NemoChonk prefill & decode up to `max_t` tokens per chunk.
pub struct NemoWorkspace {
    pub max_t: usize,
    pub d_token_ids: DeviceBuf,      // [max_t] i32
    pub emb: DeviceBuf,              // [max_t, dim] BF16
    pub streams: DeviceBuf,          // [max_t, 3, dim] BF16
    pub normed: DeviceBuf,           // [max_t, dim] BF16
    pub normed_shortcut: DeviceBuf,  // [max_t, dim] BF16
    pub sub_out: DeviceBuf,          // [max_t, dim] BF16
    pub extra_out: DeviceBuf,        // [max_t, dim] BF16
    // GDP scratch
    pub gdp_qkvz: DeviceBuf,         // [max_t, 18432] BF16 (fused w_qkvz output)
    pub gdp_q: DeviceBuf,            // [max_t, 24*128] BF16
    pub gdp_k: DeviceBuf,            // [max_t, 24*3*128] BF16
    pub gdp_v: DeviceBuf,            // [max_t, 24*3*64] BF16
    pub gdp_z: DeviceBuf,            // [max_t, 24*64] BF16
    pub gdp_decay_beta_bf16: DeviceBuf, // [max_t, 24 + 24*3] BF16 (fused w_decay + w_beta)
    pub gdp_g_f32: DeviceBuf,        // [max_t, 24] F32
    pub gdp_beta_f32: DeviceBuf,     // [max_t, 24*3] F32
    pub gdp_o: DeviceBuf,            // [max_t, 24*64] BF16
    pub gdp_o_normed: DeviceBuf,     // [max_t, 24*64] BF16
    // DSA scratch
    pub dsa_q: DeviceBuf,            // [max_t, 16*256] BF16 (decode: per-partition DSA top-k / softmax partials)
    pub dsa_k: DeviceBuf,            // [max_t, 256] BF16
    pub dsa_v: DeviceBuf,            // [max_t, 256] BF16
    pub dsa_o: DeviceBuf,            // [max_t, 16*256] BF16
    pub dsa_idx_q_in: DeviceBuf,     // [max_t, dim] BF16
    pub dsa_idx_q: DeviceBuf,        // [max_t, 4*128] BF16
    pub dsa_idx_k_raw: DeviceBuf,    // [max_t, 128] BF16
    pub dsa_idx_k_norm: DeviceBuf,   // [max_t, 128] BF16
    pub dsa_idx_w: DeviceBuf,        // [max_t, 4] BF16
    pub dsa_idx_scores: DeviceBuf,   // [max_t, 135168] F32 (total idx_scores_elems floats)
    pub dsa_topk_ids: DeviceBuf,     // [max_t, 2048] i32
    pub idx_scores_elems: usize,
    // FFN / MoE scratch
    pub ffn_mid: DeviceBuf,          // [max_t, hidden_dim] BF16
    pub router_logits: DeviceBuf,    // [max_t, 512] F32
    pub router_bias_f32: DeviceBuf,  // [512] F32
    pub topk_ids: DeviceBuf,         // [max_t, 10] i32
    pub topk_weights: DeviceBuf,     // [max_t, 10] F32
    pub moe_latent_in: DeviceBuf,    // [max_t, 768] BF16
    pub moe_latent_norm: DeviceBuf,  // [max_t, 768] BF16
    pub moe_mid: DeviceBuf,          // [max_t, 10, 4096] BF16
    pub moe_latent_out: DeviceBuf,   // [max_t, 768] BF16
    pub moe_expert_counts: DeviceBuf,  // [512] i32
    pub moe_expert_offsets: DeviceBuf, // [513] i32
    pub moe_sorted_ts: DeviceBuf,      // [max_t * 10] i32
    // Readout, MTP-3 & logits
    pub dequant_scratch: DeviceBuf,  // scratch for LinearWeight::Fp8 / Q2Bf16
    pub last_hidden: DeviceBuf,      // [dim] BF16 (last post-readout hidden state for MTP-3)
    pub verify_hidden: DeviceBuf,    // [8, dim] BF16 (per-position hidden states during MTP verify)
    pub mtp_e_norm: DeviceBuf,       // [dim] BF16
    pub mtp_h_norm: DeviceBuf,       // [dim] BF16
    pub mtp_cat: DeviceBuf,          // [2*dim] BF16
    pub mtp_h: DeviceBuf,            // [max_t, dim] BF16
    pub mtp_h_post: DeviceBuf,       // [32, dim] BF16
    pub logits: DeviceBuf,           // [32, vocab_size] F32
    pub argmax_out: DeviceBuf,       // [32] i32
    pub mtp_draft_out: DeviceBuf,    // [4 * NEMO_MAX_SLOTS] i32 (batched MTP draft buffer, 1 D2H sync)
    pub sample_ids: DeviceBuf,       // [32, 20] i32 (sampling)
    pub sample_vals: DeviceBuf,      // [32, 20] f32 (sampling)
    // Continuous-batching pointer tables (non-overlapping per-layer slices for up to NEMO_MAX_SLOTS)
    pub batch_ptrs: DeviceBuf,       // 32KB device pointer table
    pub batch_seq_starts: DeviceBuf, // [8] i32
    pub batch_use_topk: DeviceBuf,   // [8] i32
    pub mtp_rare_ids: DeviceBuf,     // [NEMO_MAX_SLOTS, NEMO_MTP_RARE_MAX] i32
    pub mtp_rare_counts: DeviceBuf,  // [NEMO_MAX_SLOTS] i32
    pub mtp_conf: DeviceBuf,         // [32] f32 draft top-1 probability
    pub dflash_taps: Option<DeviceBuf>, // optional [max_t, 5 * dim] BF16 for DFlash2 drafter
    // CUDA Graph caches (keyed by shape; 1 warm-up pass then captured replay)
    pub decode_graphs: RefCell<HashMap<(usize, usize, bool, bool, bool, bool), Option<CudaGraphExec>>>,
    pub aux_cublas: std::cell::OnceCell<Option<(CublasHandle, DeviceBuf)>>, // decode MoE fork (aux stream)
    pub mtp_graphs: RefCell<HashMap<(usize, bool, bool, bool), Option<CudaGraphExec>>>,
}

impl NemoWorkspace {
    pub fn alloc(cfg: &NemoChonkConfig, max_t: usize) -> Result<Self> {
        let d = cfg.dim;
        let s = cfg.num_residuals();
        let h = cfg.gdp.n_qk_heads;
        let dk = cfg.gdp.qk_head_dim;
        let dv = cfg.gdp.v_head_dim;
        let nh = cfg.gdp.num_householder;
        let hq = cfg.n_heads;
        let hd = cfg.head_dim;
        let e = cfg.moe.num_experts;
        let topk = cfg.moe.num_experts_per_tok;
        let lat = cfg.moe.expert_latent_dim;
        let e_hid = cfg.moe.expert_hidden_dim;

        Ok(Self {
            max_t,
            d_token_ids: DeviceBuf::alloc(max_t * 4)?,
            emb: DeviceBuf::alloc(max_t * d * 2)?,
            streams: DeviceBuf::alloc(max_t * s * d * 2)?,
            normed: DeviceBuf::alloc(max_t * d * 2)?,
            normed_shortcut: DeviceBuf::alloc(max_t * d * 2)?,
            sub_out: DeviceBuf::alloc(max_t * d * 2)?,
            extra_out: DeviceBuf::alloc(max_t * d * 2)?,
            gdp_qkvz: DeviceBuf::alloc(max_t * (h * dk + h * nh * dk + h * nh * dv + h * dv) * 2)?,
            gdp_q: DeviceBuf::alloc(max_t * h * dk * 2)?,
            gdp_k: DeviceBuf::alloc(max_t * h * nh * dk * 2)?,
            gdp_v: DeviceBuf::alloc(max_t * h * nh * dv * 2)?,
            gdp_z: DeviceBuf::alloc(max_t * h * dv * 2)?,
            gdp_decay_beta_bf16: DeviceBuf::alloc(max_t * h * (1 + nh) * 2)?,
            gdp_g_f32: DeviceBuf::alloc(max_t * h * 4)?,
            gdp_beta_f32: DeviceBuf::alloc(max_t * h * nh * 4)?,
            gdp_o: DeviceBuf::alloc(max_t * h * dv * 2)?,
            gdp_o_normed: DeviceBuf::alloc(max_t * h * dv * 2)?,
            dsa_q: DeviceBuf::alloc(max_t * hq * hd * 2)?,
            dsa_k: DeviceBuf::alloc(max_t * hd * 2)?,
            dsa_v: DeviceBuf::alloc(max_t * hd * 2)?,
            dsa_o: DeviceBuf::alloc(max_t * hq * hd * 2)?,
            dsa_idx_q_in: DeviceBuf::alloc(max_t * d * 2)?,
            dsa_idx_q: DeviceBuf::alloc(max_t * cfg.dsa.n_heads * cfg.dsa.head_dim * 2)?,
            dsa_idx_k_raw: DeviceBuf::alloc(max_t * cfg.dsa.head_dim * 2)?,
            dsa_idx_k_norm: DeviceBuf::alloc(max_t * cfg.dsa.head_dim * 2)?,
            dsa_idx_w: DeviceBuf::alloc(max_t * cfg.dsa.n_heads * 2)?,
            dsa_idx_scores: DeviceBuf::alloc(32 * 1024 * 1024 * 4)?,
            dsa_topk_ids: DeviceBuf::alloc(max_t * cfg.dsa.topk * 4)?,
            idx_scores_elems: 32 * 1024 * 1024,
            ffn_mid: DeviceBuf::alloc(max_t * cfg.hidden_dim * 2)?,
            router_logits: DeviceBuf::alloc(max_t * e * 4)?,
            router_bias_f32: DeviceBuf::alloc(e * 4)?,
            topk_ids: DeviceBuf::alloc(max_t * topk * 4)?,
            topk_weights: DeviceBuf::alloc(max_t * topk * 4)?,
            moe_latent_in: DeviceBuf::alloc(max_t * lat * 2)?,
            moe_latent_norm: DeviceBuf::alloc(max_t * lat * 2)?,
            moe_mid: DeviceBuf::alloc(NEMO_MOE_DIRECT_PREFILL_MAX_T.min(max_t) * topk * e_hid * 2)?,
            moe_latent_out: DeviceBuf::alloc(max_t * lat * 2)?,
            moe_expert_counts: DeviceBuf::alloc(e * 4)?,
            moe_expert_offsets: DeviceBuf::alloc((e + 1) * 4)?,
            moe_sorted_ts: DeviceBuf::alloc(max_t * topk * 4)?,
            dequant_scratch: DeviceBuf::alloc(
                (cfg.hidden_dim * d * 2)
                    .max(192 * 1024 * 1024)
                    .max(max_t * topk * (e_hid + e_hid / 32) + max_t * (lat * 4 + lat + lat / 32) + 4 * 1024 * 1024),
            )?,
            last_hidden: DeviceBuf::alloc(d * 2)?,
            verify_hidden: DeviceBuf::alloc(32 * d * 2)?,
            mtp_e_norm: DeviceBuf::alloc(max_t * d * 2)?,
            mtp_h_norm: DeviceBuf::alloc(max_t * d * 2)?,
            mtp_cat: DeviceBuf::alloc(max_t * 2 * d * 2)?,
            mtp_h: DeviceBuf::alloc(max_t * d * 2)?,
            mtp_h_post: DeviceBuf::alloc(32 * d * 2)?,
            logits: DeviceBuf::alloc(32 * cfg.vocab_size * 4)?,
            argmax_out: DeviceBuf::alloc(32 * 4)?,
            mtp_draft_out: DeviceBuf::alloc(NEMO_MAX_VERIFY_T * NEMO_MAX_SLOTS * 4)?,
            sample_ids: DeviceBuf::alloc(32 * 20 * 4)?,
            sample_vals: DeviceBuf::alloc(32 * 20 * 4)?,
            batch_ptrs: DeviceBuf::alloc(64 * 1024)?,
            batch_seq_starts: DeviceBuf::alloc(16 * 4)?,
            batch_use_topk: DeviceBuf::alloc(16 * 4)?,
            mtp_rare_ids: DeviceBuf::alloc(NEMO_MAX_SLOTS * NEMO_MTP_RARE_MAX * 4)?,
            mtp_rare_counts: DeviceBuf::alloc(NEMO_MAX_SLOTS * 4)?,
            mtp_conf: DeviceBuf::alloc(32 * 4)?,
            dflash_taps: None,
            decode_graphs: RefCell::new(HashMap::new()),
            aux_cublas: std::cell::OnceCell::new(),
            mtp_graphs: RefCell::new(HashMap::new()),
        })
    }

    pub fn enable_dflash_taps(&mut self, dim: usize) -> Result<()> {
        if self.dflash_taps.is_none() {
            self.dflash_taps = Some(DeviceBuf::alloc(self.max_t * 5 * dim * 2)?);
        }
        Ok(())
    }
}

pub struct NemoChonkModel {
    pub weights: NemoChonkWeights,
    pub layer_kinds: Vec<NemoLayerKind>,
}

impl NemoChonkModel {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let weights = NemoChonkWeights::load(model_dir)?;
        let layer_kinds = weights.config.layer_kinds()?;
        Ok(Self { weights, layer_kinds })
    }

    pub fn config(&self) -> &NemoChonkConfig {
        &self.weights.config
    }

    #[inline]
    fn layer_read_norm(&self, idx: usize) -> (*const std::ffi::c_void, *const std::ffi::c_void) {
        match &self.weights.layers[idx] {
            NemoLayerWeights::Gdp(g) => (g.conn.read_logit.as_ptr(), g.norm.as_ptr()),
            NemoLayerWeights::Dsa(a) => (a.conn.read_logit.as_ptr(), a.norm.as_ptr()),
            NemoLayerWeights::DenseFfn(f) => (f.conn.read_logit.as_ptr(), f.norm.as_ptr()),
            NemoLayerWeights::Moe(m) => (m.conn.read_logit.as_ptr(), m.norm.as_ptr()),
        }
    }

    #[inline]
    fn layer_shortcut_read_norm(&self, idx: usize) -> Option<(*const std::ffi::c_void, *const std::ffi::c_void)> {
        match self.weights.layers.get(idx) {
            Some(NemoLayerWeights::Moe(m)) => Some((m.shortcut_read_logit.as_ptr(), m.shortcut_pre_norm.as_ptr())),
            _ => None,
        }
    }

    fn fused_gdp_wo_strided(
        &self, cublas: &CublasHandle, g: &NemoGdpLayerWeights, ws: &NemoWorkspace,
        ti: i32, h_gdp: i32, dv: i32, per_head_onorm: i32, eps: f32,
        z_strided: Option<(*const f32, *const f32, i32, i32, i32)>,
    ) -> Result<()> {
        static USE_MXFP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_mxfp8 = *USE_MXFP8.get_or_init(|| std::env::var("TORTOISE_MXFP8_PREFILL").as_deref() != Ok("0"));
        if use_mxfp8 && ti >= 32 && dv == 64 {
            let fp8_w = match &g.wo {
                LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => Some(fw),
                _ => None,
            };
            if let Some(fw) = fp8_w {
                if let (Some(ref mx_w), Some(ref mx_s)) = (&fw.mx_data, &fw.mx_scale) {
                    let k = (h_gdp * dv) as usize;
                    let act_fp8_bytes = ((ti as usize) * k + 255) & !255;
                    let num_k_tiles = ((k / 32) + 3) / 4;
                    let act_sc_bytes = (((ti as usize) + 127) / 128) * num_k_tiles * 512;
                    if act_fp8_bytes + ((act_sc_bytes + 255) & !255) <= ws.dequant_scratch.len_bytes() {
                        let base = ws.dequant_scratch.as_mut_u8_ptr();
                        let act_fp8 = base;
                        let act_sc = unsafe { base.add(act_fp8_bytes) };
                        unsafe {
                            if let Some((rs_p, cs_p, rs_st, z_stride, z_off)) = z_strided {
                                launch_nemo_rmsnorm_gated_strided_scaled_to_mxfp8_swizzle(
                                    ws.gdp_o.as_ptr(), ws.gdp_qkvz.as_ptr(), rs_p, cs_p, rs_st,
                                    g.o_norm.as_ptr(), act_fp8, act_sc,
                                    ti, h_gdp, z_stride, z_off, per_head_onorm, eps,
                                );
                            } else {
                                launch_nemo_rmsnorm_gated_to_mxfp8_swizzle(
                                    ws.gdp_o.as_ptr(), ws.gdp_z.as_ptr(), g.o_norm.as_ptr(),
                                    act_fp8, act_sc, ti, h_gdp, per_head_onorm, eps,
                                );
                            }
                        }
                        let err = unsafe {
                            cublaslt_gemm_mxfp8_nt(
                                ti, fw.n, fw.k, act_fp8, act_sc,
                                mx_w.as_u8_ptr(), mx_s.as_u8_ptr(),
                                ws.sub_out.as_mut_ptr(), 0,
                            )
                        };
                        if err == 0 {
                            return Ok(());
                        }
                    }
                }
            }
        }
        unsafe {
            launch_nemo_rmsnorm_gated(
                ws.gdp_o.as_ptr(), ws.gdp_z.as_ptr(), g.o_norm.as_ptr(),
                ws.gdp_o_normed.as_mut_ptr(), ti, h_gdp, dv, per_head_onorm, eps,
            );
        }
        cublas.linear_weight_nt(ti, &g.wo, ws.gdp_o_normed.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)
    }

    fn fused_gdp_wo(
        &self, cublas: &CublasHandle, g: &NemoGdpLayerWeights, ws: &NemoWorkspace,
        ti: i32, h_gdp: i32, dv: i32, per_head_onorm: i32, eps: f32,
    ) -> Result<()> {
        self.fused_gdp_wo_strided(cublas, g, ws, ti, h_gdp, dv, per_head_onorm, eps, None)
    }

    #[inline]
    fn use_mxfp8_prefill() -> bool {
        static USE_MXFP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *USE_MXFP8.get_or_init(|| std::env::var("TORTOISE_MXFP8_PREFILL").as_deref() != Ok("0"))
    }

    #[inline]
    fn next_layer_mxfp8_w1(&self, idx: usize) -> Option<(i32, i32, *const u8, *const u8)> {
        let w = match self.weights.layers.get(idx)? {
            NemoLayerWeights::Moe(m) => &m.shared_w1,
            NemoLayerWeights::DenseFfn(f) => &f.w1,
            _ => return None,
        };
        match w {
            LinearWeight::Fp8(fw) => {
                match (&fw.mx_data, &fw.mx_scale) {
                    (Some(mx_w), Some(mx_s)) => Some((fw.n, fw.k, mx_w.as_u8_ptr(), mx_s.as_u8_ptr())),
                    _ => None,
                }
            }
            LinearWeight::Dual { fp8: fw, nvfp4 } => {
                if nvfp4.data.len_bytes() > 16 {
                    return None;
                }
                match (&fw.mx_data, &fw.mx_scale) {
                    (Some(mx_w), Some(mx_s)) => Some((fw.n, fw.k, mx_w.as_u8_ptr(), mx_s.as_u8_ptr())),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn fused_dense_ffn(
        &self, cublas: &CublasHandle, f: &NemoDenseFfnWeights, ws: &NemoWorkspace,
        ti: i32, d: i32, hid: i32, clamp_scale: f32,
        pre_mxfp8: Option<(*const u8, *const u8)>,
    ) -> Result<()> {
        let t = ti as usize;
        let w1_done = if let Some((act_fp8, act_sc)) = pre_mxfp8 {
            let w1_mx = match &f.w1 {
                LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => {
                    match (&fw.mx_data, &fw.mx_scale) {
                        (Some(mx_w), Some(mx_s)) => Some((fw.n, fw.k, mx_w.as_u8_ptr(), mx_s.as_u8_ptr())),
                        _ => None,
                    }
                }
                _ => None,
            };
            let (wn, wk, mx_w, mx_s) = w1_mx.ok_or_else(|| anyhow::anyhow!("pre_mxfp8 set for DenseFfn without MXFP8 w1"))?;
            let err = unsafe {
                cublaslt_gemm_mxfp8_nt(ti, wn, wk, act_fp8, act_sc, mx_w, mx_s, ws.ffn_mid.as_mut_ptr(), 0)
            };
            if err != 0 {
                anyhow::bail!("cublaslt_gemm_mxfp8_nt failed on DenseFfn w1 (err={})", err);
            }
            true
        } else {
            false
        };
        let w2_is_nvfp4_prefill = ti >= 256 && matches!(&f.w2, LinearWeight::Dual { nvfp4, .. } if nvfp4.data.len_bytes() > 16);
        if ti >= 16 && !w2_is_nvfp4_prefill {
            let w2_fp8 = match &f.w2 {
                LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => Some(fw),
                _ => None,
            };
            if let Some(fw2) = w2_fp8 {
                let off1_end = if w1_done { 0 } else { ((t * (d as usize) + 255) & !255) + ((t * 4 + 255) & !255) };
                let act2_fp8_bytes = (t * (hid as usize) + 255) & !255;
                let act2_sc_bytes = (t * 4 + 255) & !255;
                if off1_end + act2_fp8_bytes + act2_sc_bytes <= ws.dequant_scratch.len_bytes()
                    && (fw2.k & 15) == 0 && (fw2.n & 15) == 0
                {
                    let scales = if w1_done {
                        None
                    } else {
                        cublas.linear_weight_nt_maybe_noscale(
                            ti, &f.w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), &ws.dequant_scratch,
                        )?
                    };
                    let (rs_ptr, cs_ptr, rs_stride) = scales.unwrap_or((std::ptr::null(), std::ptr::null(), 1));
                    let base = ws.dequant_scratch.as_mut_u8_ptr();
                    let act2_fp8 = unsafe { base.add(off1_end) };
                    let act2_sc = unsafe { base.add(off1_end + act2_fp8_bytes) as *mut f32 };
                    unsafe {
                        launch_nemo_scaled_clamped_relu2_to_fp8_rowwise(
                            ws.ffn_mid.as_ptr(), rs_ptr, cs_ptr, rs_stride,
                            act2_fp8, act2_sc, ti, hid, clamp_scale,
                        );
                    }
                    let err = unsafe {
                        cublaslt_gemm_fp8_nt(
                            ti, fw2.n, fw2.k, act2_fp8, act2_sc,
                            fw2.data.as_u8_ptr(), fw2.scale.as_f32_ptr(),
                            ws.sub_out.as_mut_ptr(), 0,
                        )
                    };
                    if err == 0 {
                        return Ok(());
                    }
                }
            }
        }
        if !w1_done {
            cublas.linear_weight_nt(ti, &f.w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
        }
        unsafe {
            launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t as i64) * (hid as i64), clamp_scale);
        }
        cublas.linear_weight_nt(ti, &f.w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)
    }

    fn fused_shared_w2(
        &self, cublas: &CublasHandle, w2: &LinearWeight, ws: &NemoWorkspace,
        ti: i32, e_hid: i32, clamp_scale: f32,
    ) -> Result<()> {
        static USE_MXFP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_mxfp8 = *USE_MXFP8.get_or_init(|| std::env::var("TORTOISE_MXFP8_PREFILL").as_deref() != Ok("0"));
        let w2_is_nvfp4_prefill = ti >= 256 && matches!(w2, LinearWeight::Dual { nvfp4, .. } if nvfp4.data.len_bytes() > 16);
        if use_mxfp8 && ti >= 32 && !w2_is_nvfp4_prefill {
            let fp8_w = match w2 {
                LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => Some(fw),
                _ => None,
            };
            if let Some(fw) = fp8_w {
                if let (Some(ref mx_w), Some(ref mx_s)) = (&fw.mx_data, &fw.mx_scale) {
                    let k = e_hid as usize;
                    let act_fp8_bytes = ((ti as usize) * k + 255) & !255;
                    let num_k_tiles = ((k / 32) + 3) / 4;
                    let act_sc_bytes = (((ti as usize) + 127) / 128) * num_k_tiles * 512;
                    if act_fp8_bytes + ((act_sc_bytes + 255) & !255) <= ws.dequant_scratch.len_bytes() {
                        let base = ws.dequant_scratch.as_mut_u8_ptr();
                        let act_fp8 = base;
                        let act_sc = unsafe { base.add(act_fp8_bytes) };
                        unsafe {
                            launch_nemo_clamped_relu2_to_mxfp8_swizzle(
                                ws.ffn_mid.as_ptr(), act_fp8, act_sc, ti, e_hid, clamp_scale,
                            );
                        }
                        let err = unsafe {
                            cublaslt_gemm_mxfp8_nt(
                                ti, fw.n, fw.k, act_fp8, act_sc,
                                mx_w.as_u8_ptr(), mx_s.as_u8_ptr(),
                                ws.sub_out.as_mut_ptr(), 0,
                            )
                        };
                        if err == 0 {
                            return Ok(());
                        }
                    }
                }
            }
        }
        unsafe {
            launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (ti as i64) * (e_hid as i64), clamp_scale);
        }
        cublas.linear_weight_nt(ti, w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)
    }

    #[inline]
    fn layer_write_conn(&self, idx: usize) -> (*const std::ffi::c_void, *const std::ffi::c_void) {
        match &self.weights.layers[idx] {
            NemoLayerWeights::Gdp(g) => (g.conn.write_logit.as_ptr(), g.conn.retention_logit.as_ptr()),
            NemoLayerWeights::Dsa(a) => (a.conn.write_logit.as_ptr(), a.conn.retention_logit.as_ptr()),
            NemoLayerWeights::DenseFfn(f) => (f.conn.write_logit.as_ptr(), f.conn.retention_logit.as_ptr()),
            NemoLayerWeights::Moe(m) => (m.conn.write_logit.as_ptr(), m.conn.retention_logit.as_ptr()),
        }
    }

    #[inline]
    fn dflash_tap_mode() -> usize {
        static MODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            std::env::var("NEMO_DFLASH_TAP_MODE")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(2)
        })
    }

    /// Map DFlash2 `target_layer_ids = [0, 10, 19, 29, 39]` (sequence-mixer blocks) to sublayer indices.
    #[inline]
    fn dflash_tap_sublayers(mode: usize) -> [usize; 5] {
        // M sublayers for seq blocks [0, 10, 19, 29, 39] are [0, 18, 34, 52, 70];
        // their paired FFN sublayers are [1, 19, 35, 53, 71].
        match mode {
            1 | 3 | 4 | 5 => [0, 18, 34, 52, 70],
            _ => [1, 19, 35, 53, 71],
        }
    }

    #[inline]
    fn dflash_needs_unfused_norm_for_next(&self, ws: &NemoWorkspace, layer_i: usize) -> bool {
        if ws.dflash_taps.is_none() { return false; }
        let mode = Self::dflash_tap_mode();
        match mode {
            2 => [1, 19, 35, 53].contains(&layer_i),
            3 => [0, 18, 34, 52, 70].contains(&layer_i),
            4 => [17, 33, 51, 69].contains(&layer_i),
            _ => false,
        }
    }

    #[inline]
    fn record_dflash_tap_pre(&self, ws: &NemoWorkspace, layer_i: usize, ti: i32, s: i32, d: i32) {
        let Some(ref taps) = ws.dflash_taps else { return };
        let mode = Self::dflash_tap_mode();
        if mode != 4 && mode != 5 { return; }
        let targets = Self::dflash_tap_sublayers(mode);
        if let Some(tap_idx) = targets.iter().position(|&id| id == layer_i) {
            unsafe {
                if mode == 4 {
                    launch_copy_block_in_tap_bf16(ws.normed.as_ptr(), taps.as_mut_ptr(), ti, d, tap_idx as i32, 5);
                } else {
                    let (rl, _) = self.layer_read_norm(layer_i);
                    launch_nemo_wide_read_tap_bf16(ws.streams.as_ptr(), rl, taps.as_mut_ptr(), ti, s, d, tap_idx as i32, 5);
                }
            }
        }
    }

    #[inline]
    fn record_dflash_tap_post(&self, ws: &NemoWorkspace, layer_i: usize, ti: i32, s: i32, d: i32, eps: f32, has_verify_hidden: bool) {
        let Some(ref taps) = ws.dflash_taps else { return };
        let mode = Self::dflash_tap_mode();
        if mode == 4 || mode == 5 { return; }
        let targets = Self::dflash_tap_sublayers(mode);
        if let Some(tap_idx) = targets.iter().position(|&id| id == layer_i) {
            unsafe {
                match mode {
                    0 | 1 => {
                        launch_nemo_wide_read_tap_bf16(
                            ws.streams.as_ptr(),
                            self.weights.wide_residual_readout.as_ptr(),
                            taps.as_mut_ptr(),
                            ti, s, d, tap_idx as i32, 5,
                        );
                    }
                    6 => {
                        let rl = if layer_i + 1 < self.weights.layers.len() {
                            self.layer_read_norm(layer_i + 1).0
                        } else {
                            self.weights.wide_residual_readout.as_ptr()
                        };
                        launch_nemo_wide_read_tap_bf16(
                            ws.streams.as_ptr(), rl, taps.as_mut_ptr(),
                            ti, s, d, tap_idx as i32, 5,
                        );
                    }
                    2 => {
                        if layer_i + 1 < self.weights.layers.len() {
                            launch_copy_block_in_tap_bf16(ws.normed.as_ptr(), taps.as_mut_ptr(), ti, d, tap_idx as i32, 5);
                        } else if has_verify_hidden {
                            launch_copy_block_in_tap_bf16(ws.verify_hidden.as_ptr(), taps.as_mut_ptr(), ti, d, tap_idx as i32, 5);
                        } else {
                            launch_nemo_wide_read_rmsnorm(
                                ws.streams.as_ptr(),
                                self.weights.wide_residual_readout.as_ptr(),
                                self.weights.norm.as_ptr(),
                                ws.normed.as_mut_ptr(),
                                ti, s, d, eps,
                            );
                            launch_copy_block_in_tap_bf16(ws.normed.as_ptr(), taps.as_mut_ptr(), ti, d, tap_idx as i32, 5);
                        }
                    }
                    7 => {
                        launch_nemo_wide_read_rmsnorm(
                            ws.streams.as_ptr(),
                            self.weights.wide_residual_readout.as_ptr(),
                            self.weights.norm.as_ptr(),
                            ws.sub_out.as_mut_ptr(),
                            ti, s, d, eps,
                        );
                        launch_copy_block_in_tap_bf16(ws.sub_out.as_ptr(), taps.as_mut_ptr(), ti, d, tap_idx as i32, 5);
                    }
                    8 => {
                        launch_nemo_wide_read_tap_bf16(
                            ws.streams.as_ptr(), std::ptr::null(), taps.as_mut_ptr(),
                            ti, s, d, tap_idx as i32, 5,
                        );
                    }
                    9 => {
                        launch_nemo_wide_read_tap_bf16(
                            ws.streams.as_ptr(), 1usize as *const std::ffi::c_void, taps.as_mut_ptr(),
                            ti, s, d, tap_idx as i32, 5,
                        );
                    }
                    3 => {
                        launch_copy_block_in_tap_bf16(ws.normed.as_ptr(), taps.as_mut_ptr(), ti, d, tap_idx as i32, 5);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Encode a single preprocessed image (`[h_p * w_p, 3 * patch_size * patch_size]` BF16 patches)
    /// through the Pixtral vision encoder + patch merger + vision-language adapter.
    /// Returns a GPU BF16 buffer of shape `[(h_p / merge) * (w_p / merge), dim]`.
    pub fn encode_image_patches(
        &self,
        cublas: &CublasHandle,
        patches_bf16: &[u16],
        h_p: usize,
        w_p: usize,
    ) -> Result<DeviceBuf> {
        let vis = self
            .weights
            .vision
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("NemoChonk vision encoder is not loaded"))?;
        let vcfg = &vis.config;
        let merge = vcfg.spatial_merge_size;
        if h_p == 0 || w_p == 0 || h_p % merge != 0 || w_p % merge != 0 {
            bail!(
                "Invalid vision patch grid {}x{} (must be non-zero multiples of merge={})",
                h_p, w_p, merge
            );
        }
        let n_p = h_p * w_p;
        let patch_dim = vcfg.num_channels * vcfg.patch_size * vcfg.patch_size;
        if patches_bf16.len() != n_p * patch_dim {
            bail!(
                "Vision patches length {} != {}*{}*{}={}",
                patches_bf16.len(), h_p, w_p, patch_dim, n_p * patch_dim
            );
        }
        let v_dim = vcfg.hidden_size;
        let v_hid = vcfg.intermediate_size;
        let v_heads = vcfg.num_attention_heads;
        let v_hd = v_dim / v_heads;
        let d_model = self.weights.config.dim;
        let n_pi = n_p as i32;
        let v_dim_i = v_dim as i32;
        let eps = 1e-5f32;
        let attn_scale = (v_hd as f32).powf(-0.5);

        let patch_bytes = unsafe {
            std::slice::from_raw_parts(patches_bf16.as_ptr() as *const u8, patches_bf16.len() * 2)
        };
        let d_patches = DeviceBuf::from_bytes(patch_bytes)?;
        let x = DeviceBuf::alloc(n_p * v_dim * 2)?;
        let normed = DeviceBuf::alloc(n_p * v_dim * 2)?;
        let q = DeviceBuf::alloc(n_p * v_dim * 2)?;
        let k = DeviceBuf::alloc(n_p * v_dim * 2)?;
        let v = DeviceBuf::alloc(n_p * v_dim * 2)?;
        let attn_out = DeviceBuf::alloc(n_p * v_dim * 2)?;
        let gate = DeviceBuf::alloc(n_p * v_hid * 2)?;
        let up = DeviceBuf::alloc(n_p * v_hid * 2)?;
        // Scratch for FP8 rowwise activation quantization (max K = v_hid)
        let scratch_bytes = ((n_p * v_hid) + 255) & !255;
        let scale_bytes = ((n_p * 4) + 255) & !255;
        let scratch = DeviceBuf::alloc((scratch_bytes + scale_bytes + 65536).max(1024 * 1024))?;

        // 1. Patch Conv (equivalent to linear [n_p, 588] @ [2048, 588]^T) + ln_pre
        cublas.linear_weight_nt(n_pi, &vis.patch_conv, d_patches.as_ptr(), x.as_mut_ptr(), false, &scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(x.as_ptr(), vis.ln_pre.as_ptr(), x.as_mut_ptr(), n_pi, v_dim_i, eps);
        }

        // 2. 30 Pixtral ViT transformer layers (interleaved 2D RoPE + full bidirectional MHA + SwiGLU)
        for layer in &vis.layers {
            unsafe {
                launch_rmsnorm_plain_bf16(
                    x.as_ptr(), layer.attention_norm.as_ptr(), normed.as_mut_ptr(), n_pi, v_dim_i, eps,
                );
            }
            cublas.linear_weight_nt(n_pi, &layer.wq, normed.as_ptr(), q.as_mut_ptr(), false, &scratch)?;
            cublas.linear_weight_nt(n_pi, &layer.wk, normed.as_ptr(), k.as_mut_ptr(), false, &scratch)?;
            cublas.linear_weight_nt(n_pi, &layer.wv, normed.as_ptr(), v.as_mut_ptr(), false, &scratch)?;
            unsafe {
                launch_nemo_vision_rope2d_bf16(
                    q.as_mut_ptr(), k.as_mut_ptr(), n_pi, v_heads as i32, v_hd as i32, w_p as i32, vcfg.rope_theta,
                );
                launch_nemo_vision_mha_bf16(
                    q.as_ptr(), k.as_ptr(), v.as_ptr(), attn_out.as_mut_ptr(), n_pi, v_heads as i32, attn_scale,
                );
            }
            cublas.linear_weight_nt(n_pi, &layer.wo, attn_out.as_ptr(), normed.as_mut_ptr(), false, &scratch)?;
            unsafe {
                launch_add_bf16_inplace(x.as_mut_ptr(), normed.as_ptr(), (n_p * v_dim) as i32);
                launch_rmsnorm_plain_bf16(
                    x.as_ptr(), layer.ffn_norm.as_ptr(), normed.as_mut_ptr(), n_pi, v_dim_i, eps,
                );
            }
            cublas.linear_weight_nt(n_pi, &layer.w1, normed.as_ptr(), gate.as_mut_ptr(), false, &scratch)?;
            cublas.linear_weight_nt(n_pi, &layer.w3, normed.as_ptr(), up.as_mut_ptr(), false, &scratch)?;
            unsafe {
                launch_nemo_vision_swiglu_bf16(
                    gate.as_ptr(), up.as_ptr(), gate.as_mut_ptr(), (n_p as i64) * (v_hid as i64),
                );
            }
            cublas.linear_weight_nt(n_pi, &layer.w2, gate.as_ptr(), normed.as_mut_ptr(), false, &scratch)?;
            unsafe {
                launch_add_bf16_inplace(x.as_mut_ptr(), normed.as_ptr(), (n_p * v_dim) as i32);
            }
        }

        // 3. pre_mm_projector_norm -> 2x2 spatial patch merge -> vision_language_adapter (GELU-tanh)
        unsafe {
            launch_rmsnorm_plain_bf16(
                x.as_ptr(), vis.pre_mm_projector_norm.as_ptr(), x.as_mut_ptr(), n_pi, v_dim_i, eps,
            );
        }
        let n_merged = (h_p / merge) * (w_p / merge);
        let n_merged_i = n_merged as i32;
        let unfolded = DeviceBuf::alloc(n_merged * v_dim * merge * merge * 2)?;
        unsafe {
            launch_nemo_vision_patch_merge_unfold_bf16(
                x.as_ptr(), unfolded.as_mut_ptr(), h_p as i32, w_p as i32, v_dim_i,
            );
        }
        let merged = DeviceBuf::alloc(n_merged * v_dim * 2)?;
        cublas.linear_weight_nt(n_merged_i, &vis.patch_merger, unfolded.as_ptr(), merged.as_mut_ptr(), false, &scratch)?;
        let proj = DeviceBuf::alloc(n_merged * d_model * 2)?;
        cublas.linear_weight_nt(n_merged_i, &vis.adapter_w_in, merged.as_ptr(), proj.as_mut_ptr(), false, &scratch)?;
        unsafe {
            launch_nemo_vision_gelu_tanh_bf16(proj.as_mut_ptr(), (n_merged as i64) * (d_model as i64));
        }
        let out = DeviceBuf::alloc(n_merged * d_model * 2)?;
        cublas.linear_weight_nt(n_merged_i, &vis.adapter_w_out, proj.as_ptr(), out.as_mut_ptr(), false, &scratch)?;
        crate::cuda::sync()?;
        Ok(out)
    }

    /// Run a chunk of `tokens` (`1 <= T <= ws.max_t`) through all 72 sublayers,
    /// updating `cache` in-place. If `compute_logits` is true, writes FP32 logits
    /// for the last token into `ws.logits`.
    pub fn forward_chunk(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        tokens: &[i32],
        compute_logits: bool,
    ) -> Result<()> {
        self.forward_chunk_internal(cublas, cache, ws, tokens, compute_logits, false, None)
    }

    /// Run a multimodal chunk, scattering pre-encoded vision embeddings (`img_emb`) at
    /// chunk-relative token positions `positions` (starting from row `img_offset` of `img_emb`).
    pub fn forward_chunk_with_vision(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        tokens: &[i32],
        compute_logits: bool,
        vision: Option<(&DeviceBuf, &[i32], usize)>,
    ) -> Result<()> {
        self.forward_chunk_internal(cublas, cache, ws, tokens, compute_logits, false, vision)
    }

    /// Ungraphed single-sequence chunk forward (used by verify & prompt-logprob paths).
    fn forward_chunk_internal(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        tokens: &[i32],
        compute_logits: bool,
        save_gdp_hist: bool,
        vision: Option<(&DeviceBuf, &[i32], usize)>,
    ) -> Result<()> {
        let t = tokens.len();
        let start_pos = cache.seq_len;
        if t == 0 || t > ws.max_t || start_pos + t > cache.max_ctx {
            bail!("NemoChonk forward_chunk_internal: invalid T={} seq={} max_ctx={}", t, start_pos, cache.max_ctx);
        }
        let id_bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr() as *const u8, t * 4)
        };
        ws.d_token_ids.copy_from_host_async(id_bytes)?;
        self.forward_chunk_body(cublas, cache, ws, t, start_pos, compute_logits, save_gdp_hist, vision)?;
        cache.seq_len = start_pos + t;
        Ok(())
    }

    fn forward_chunk_body(
        &self,
        cublas: &CublasHandle,
        cache: &NemoSessionCache,
        ws: &NemoWorkspace,
        t: usize,
        start_pos: usize,
        compute_logits: bool,
        save_gdp_hist: bool,
        vision: Option<(&DeviceBuf, &[i32], usize)>,
    ) -> Result<()> {

        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let ti = t as i32;
        let eps = cfg.norm_eps;
        let max_forget = 0.1f32; // params.json residual.wide_residual.retention.max_forget
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

        // 1. Token embeddings -> optional vision scatter -> replicate into 3-stream wide residual
        unsafe {
            launch_embed_lookup_bf16(
                ws.d_token_ids.as_i32_ptr(),
                self.weights.tok_embeddings.as_ptr(),
                ws.emb.as_mut_ptr(),
                ti,
                d,
            );
        }
        if let Some((img_emb, positions, img_offset)) = vision {
            if !positions.is_empty() {
                let d_pos = DeviceBuf::from_bytes(unsafe {
                    std::slice::from_raw_parts(positions.as_ptr() as *const u8, positions.len() * 4)
                })?;
                unsafe {
                    launch_nemo_vision_scatter_emb_bf16(
                        ws.emb.as_mut_ptr(),
                        img_emb.as_ptr(),
                        d_pos.as_i32_ptr(),
                        img_offset as i32,
                        positions.len() as i32,
                        d,
                    );
                }
                crate::cuda::sync()?;
            }
        }
        unsafe {
            launch_nemo_wide_init_from_emb(
                ws.emb.as_ptr(),
                ws.streams.as_mut_ptr(),
                ti,
                s,
                d,
            );
        }

        // 2. Run 72 hybrid sublayers
        let mut gdp_idx = 0usize;
        let mut dsa_idx = 0usize;
        let h_gdp = cfg.gdp.n_qk_heads as i32;
        let dk = cfg.gdp.qk_head_dim as i32;
        let dv = cfg.gdp.v_head_dim as i32;
        let nh = cfg.gdp.num_householder as i32;
        let hq = cfg.n_heads as i32;
        let hd = cfg.head_dim as i32;
        let attn_scale = (cfg.head_dim as f32).powf(-0.5);

        let profile = std::env::var("NEMO_PROFILE").map(|v| v == "1").unwrap_or(false);
        let mut t_gdp_lin = 0.0f64;
        let mut t_gdp_rec = 0.0f64;
        let mut t_dsa = 0.0f64;
        let mut t_idx_tc = 0.0f64;
        let mut t_dense = 0.0f64;
        let mut t_moe_shared = 0.0f64;
        let mut t_moe_routed = 0.0f64;

        // Pre-compute layer 0 wide_read_rmsnorm so all 71 subsequent layer transitions
        // use fused wide_write_read_rmsnorm (eliminating 71 full ws.streams reads + 71 launches!).
        {
            let (r0, n0) = self.layer_read_norm(0);
            unsafe {
                launch_nemo_wide_read_rmsnorm(
                    ws.streams.as_ptr(), r0, n0, ws.normed.as_mut_ptr(), ti, s, d, eps,
                );
            }
            if cfg.moe.shortcut_moe_pos1 {
                if let Some((sr, sn)) = self.layer_shortcut_read_norm(1) {
                    unsafe {
                        launch_nemo_wide_read_rmsnorm(
                            ws.streams.as_ptr(), sr, sn, ws.normed_shortcut.as_mut_ptr(), ti, s, d, eps,
                        );
                    }
                }
            }
        }

        let mut normed_mxfp8: Option<(*const u8, *const u8)> = None;
        let mut normed_fp8_row: Option<(*const u8, *const f32)> = None;
        for (layer_i, layer) in self.weights.layers.iter().enumerate() {
            self.record_dflash_tap_pre(ws, layer_i, ti, s, d);
            let lt0 = if profile { let _ = crate::cuda::sync(); Some(std::time::Instant::now()) } else { None };
            let mut has_extra_out = false;
            let pre_mxfp8 = normed_mxfp8.take();
            let pre_fp8_row = normed_fp8_row.take();

            match layer {
                NemoLayerWeights::Gdp(g) => {
                    let q_dim = h_gdp * dk;
                    let k_dim = h_gdp * nh * dk;
                    let v_dim = h_gdp * nh * dv;
                    let o_dim = h_gdp * dv;
                    let use_fused_conv_prefill = !save_gdp_hist && t >= 16;
                    let qkvz_scales = if use_fused_conv_prefill {
                        if let (Some((act_fp8, act_sc)), LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. }) = (pre_fp8_row, &g.w_qkvz) {
                            let err = unsafe {
                                cublaslt_gemm_fp8_nt_noscale(ti, fw.n, fw.k, act_fp8, fw.data.as_u8_ptr(), ws.gdp_qkvz.as_mut_ptr(), 0)
                            };
                            if err == 0 {
                                Some((act_sc, fw.scale.as_f32_ptr(), 1))
                            } else {
                                cublas.linear_weight_nt_maybe_noscale(ti, &g.w_qkvz, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), &ws.dequant_scratch)?
                            }
                        } else {
                            cublas.linear_weight_nt_maybe_noscale(ti, &g.w_qkvz, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), &ws.dequant_scratch)?
                        }
                    } else {
                        cublas.linear_weight_nt(ti, &g.w_qkvz, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        None
                    };
                    if !use_fused_conv_prefill {
                        unsafe {
                            launch_nemo_split_qkvz_bf16(
                                ws.gdp_qkvz.as_ptr(),
                                ws.gdp_q.as_mut_ptr(),
                                ws.gdp_k.as_mut_ptr(),
                                ws.gdp_v.as_mut_ptr(),
                                ws.gdp_z.as_mut_ptr(),
                                ti, q_dim, k_dim, v_dim, o_dim,
                            );
                        }
                    }
                    let use_fused_db_proj = t <= 32 && (d & 7) == 0;
                    if !use_fused_db_proj {
                        cublas.linear_bf16_nt(ti, h_gdp * (1 + nh), d, ws.normed.as_ptr(), g.w_decay_beta.as_ptr(), ws.gdp_decay_beta_bf16.as_mut_ptr(), false)?;
                    }
                    let lt_rec = if let Some(t0) = lt0 {
                        let _ = crate::cuda::sync();
                        t_gdp_lin += t0.elapsed().as_secs_f64() * 1000.0;
                        Some(std::time::Instant::now())
                    } else { None };

                    let per_head_onorm = if g.o_norm.len_bytes() == (o_dim as usize) * 2 { 1 } else { 0 };
                    let (hq_ptr, hk_ptr, hv_ptr, hs_ptr) = if save_gdp_hist && t <= NEMO_MAX_VERIFY_T {
                        (
                            cache.gdp_conv_q_hist[gdp_idx].as_mut_ptr(),
                            cache.gdp_conv_k_hist[gdp_idx].as_mut_ptr(),
                            cache.gdp_conv_v_hist[gdp_idx].as_mut_ptr(),
                            cache.gdp_ssm_hist[gdp_idx].as_mut_f32_ptr(),
                        )
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    let use_wy = !save_gdp_hist
                        && t >= 32
                        && dk == 128
                        && dv == 64
                        && nh == 3
                        && ws.dequant_scratch.len_bytes() >= 96 * 1024 * 1024
                        && std::env::var("NEMO_GDP_WY").as_deref() != Ok("0");
                    let can_fuse_wo_mxfp8 = Self::use_mxfp8_prefill()
                        && match &g.wo {
                            LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => fw.mx_data.is_some() && fw.mx_scale.is_some(),
                            _ => false,
                        };
                    let use_fused_conv_wy = use_fused_conv_prefill
                        && use_wy
                        && h_gdp == 24
                        && t >= 32
                        && can_fuse_wo_mxfp8
                        && std::env::var("NEMO_GDP_FUSED_WY").as_deref() != Ok("0");
                    let mut z_strided_for_wo: Option<(*const f32, *const f32, i32, i32, i32)> = None;
                    unsafe {
                        if use_fused_db_proj {
                            launch_nemo_gdp_decay_beta_proj_fused(
                                ws.normed.as_ptr(), g.w_decay_beta.as_ptr(), g.a_log.as_ptr(), g.dt_bias.as_ptr(),
                                ws.gdp_g_f32.as_mut_f32_ptr(), ws.gdp_beta_f32.as_mut_f32_ptr(),
                                ti, h_gdp, nh, d,
                            );
                        } else {
                            launch_nemo_gdp_decay_beta_fused(
                                ws.gdp_decay_beta_bf16.as_ptr(), g.a_log.as_ptr(), g.dt_bias.as_ptr(),
                                ws.gdp_g_f32.as_mut_f32_ptr(), ws.gdp_beta_f32.as_mut_f32_ptr(),
                                ti, h_gdp, nh,
                            );
                        }
                        if use_fused_conv_wy {
                            let (rs_ptr, cs_ptr, rs_stride) = qkvz_scales.unwrap_or((std::ptr::null(), std::ptr::null(), 1));
                            let rs_copy = ws.gdp_z.as_mut_f32_ptr();
                            let t_main = t & !15;
                            let rem = t - t_main;
                            let rs_safe = if !rs_ptr.is_null() {
                                let rs_bytes = if rs_stride != 0 { t * 4 } else { 4 };
                                ws.gdp_z.copy_from_raw_device(rs_ptr as *const std::ffi::c_void, rs_bytes)?;
                                rs_copy as *const f32
                            } else {
                                std::ptr::null()
                            };
                            launch_nemo_gdp_prefill_wy_fused_conv(
                                ws.gdp_qkvz.as_ptr(), rs_safe, cs_ptr, rs_stride,
                                cache.gdp_conv_q[gdp_idx].as_mut_ptr(),
                                cache.gdp_conv_k[gdp_idx].as_mut_ptr(),
                                cache.gdp_conv_v[gdp_idx].as_mut_ptr(),
                                g.q_conv1d.as_ptr(), g.k_conv1d.as_ptr(), g.v_conv1d.as_ptr(),
                                ws.gdp_g_f32.as_f32_ptr(), ws.gdp_beta_f32.as_f32_ptr(),
                                cache.gdp_ssm[gdp_idx].as_mut_f32_ptr(), ws.gdp_o.as_mut_ptr(),
                                ws.dequant_scratch.as_mut_ptr(), std::ptr::null_mut(),
                                t_main as i32, h_gdp,
                            );
                            if rem > 0 {
                                let qkvz_dim = (q_dim + k_dim + v_dim + o_dim) as usize;
                                let qkvz_tail = (ws.gdp_qkvz.as_u8_ptr().add(t_main * qkvz_dim * 2)) as *const std::ffi::c_void;
                                let rs_tail = if !rs_safe.is_null() && rs_stride != 0 { rs_safe.add(t_main) } else { rs_safe };
                                launch_nemo_split_qkvz_conv1d_prefill_scaled(
                                    qkvz_tail, rs_tail, cs_ptr, rs_stride,
                                    ws.gdp_q.as_mut_ptr(), ws.gdp_k.as_mut_ptr(),
                                    ws.gdp_v.as_mut_ptr(), ws.dequant_scratch.as_mut_ptr(),
                                    cache.gdp_conv_q[gdp_idx].as_mut_ptr(),
                                    cache.gdp_conv_k[gdp_idx].as_mut_ptr(),
                                    cache.gdp_conv_v[gdp_idx].as_mut_ptr(),
                                    g.q_conv1d.as_ptr(), g.k_conv1d.as_ptr(), g.v_conv1d.as_ptr(),
                                    rem as i32, q_dim, k_dim, v_dim, o_dim,
                                );
                                let g_tail = ws.gdp_g_f32.as_f32_ptr().add(t_main * (h_gdp as usize));
                                let beta_tail = ws.gdp_beta_f32.as_f32_ptr().add(t_main * ((h_gdp * nh) as usize));
                                let o_tail = (ws.gdp_o.as_mut_u8_ptr().add(t_main * (o_dim as usize) * 2)) as *mut std::ffi::c_void;
                                launch_nemo_gdp_recurrent(
                                    ws.gdp_q.as_ptr(), ws.gdp_k.as_ptr(), ws.gdp_v.as_ptr(),
                                    g_tail, beta_tail,
                                    cache.gdp_ssm[gdp_idx].as_mut_f32_ptr(), hs_ptr, o_tail,
                                    rem as i32, h_gdp, nh, dk, dv,
                                );
                            }
                            z_strided_for_wo = Some((rs_safe, cs_ptr, rs_stride, q_dim + k_dim + v_dim + o_dim, q_dim + k_dim + v_dim));
                        } else {
                            if use_fused_conv_prefill {
                                let (rs_ptr, cs_ptr, rs_stride) = qkvz_scales.unwrap_or((std::ptr::null(), std::ptr::null(), 1));
                                launch_nemo_split_qkvz_conv1d_prefill_scaled(
                                    ws.gdp_qkvz.as_ptr(), rs_ptr, cs_ptr, rs_stride,
                                    ws.gdp_q.as_mut_ptr(), ws.gdp_k.as_mut_ptr(),
                                    ws.gdp_v.as_mut_ptr(), ws.gdp_z.as_mut_ptr(),
                                    cache.gdp_conv_q[gdp_idx].as_mut_ptr(),
                                    cache.gdp_conv_k[gdp_idx].as_mut_ptr(),
                                    cache.gdp_conv_v[gdp_idx].as_mut_ptr(),
                                    g.q_conv1d.as_ptr(), g.k_conv1d.as_ptr(), g.v_conv1d.as_ptr(),
                                    ti, q_dim, k_dim, v_dim, o_dim,
                                );
                            } else {
                                launch_nemo_causal_conv1d_silu(ws.gdp_q.as_mut_ptr(), cache.gdp_conv_q[gdp_idx].as_mut_ptr(), hq_ptr, g.q_conv1d.as_ptr(), ti, q_dim);
                                launch_nemo_causal_conv1d_silu(ws.gdp_k.as_mut_ptr(), cache.gdp_conv_k[gdp_idx].as_mut_ptr(), hk_ptr, g.k_conv1d.as_ptr(), ti, k_dim);
                                launch_nemo_causal_conv1d_silu(ws.gdp_v.as_mut_ptr(), cache.gdp_conv_v[gdp_idx].as_mut_ptr(), hv_ptr, g.v_conv1d.as_ptr(), ti, v_dim);
                            }
                            if use_wy {
                                launch_nemo_gdp_prefill_wy(
                                    ws.gdp_q.as_ptr(), ws.gdp_k.as_ptr(), ws.gdp_v.as_ptr(),
                                    ws.gdp_g_f32.as_f32_ptr(), ws.gdp_beta_f32.as_f32_ptr(),
                                    cache.gdp_ssm[gdp_idx].as_mut_f32_ptr(), ws.gdp_o.as_mut_ptr(),
                                    ws.dequant_scratch.as_mut_ptr(), ti, h_gdp,
                                );
                            } else {
                                launch_nemo_gdp_recurrent(
                                    ws.gdp_q.as_ptr(), ws.gdp_k.as_ptr(), ws.gdp_v.as_ptr(),
                                    ws.gdp_g_f32.as_f32_ptr(), ws.gdp_beta_f32.as_f32_ptr(),
                                    cache.gdp_ssm[gdp_idx].as_mut_f32_ptr(), hs_ptr, ws.gdp_o.as_mut_ptr(),
                                    ti, h_gdp, nh, dk, dv,
                                );
                            }
                        }
                    }
                    let lt_wo = if let Some(tr) = lt_rec {
                        let _ = crate::cuda::sync();
                        t_gdp_rec += tr.elapsed().as_secs_f64() * 1000.0;
                        Some(std::time::Instant::now())
                    } else { None };
                    self.fused_gdp_wo_strided(cublas, g, ws, ti, h_gdp, dv, per_head_onorm, eps, z_strided_for_wo)?;
                    if let Some(tw) = lt_wo {
                        let _ = crate::cuda::sync();
                        t_gdp_lin += tw.elapsed().as_secs_f64() * 1000.0;
                    }
                    gdp_idx += 1;
                }

                NemoLayerWeights::Dsa(a) => {
                    let dsa_q_dim = hq * hd;
                    let dsa_q_stride = dsa_q_dim + 2 * hd;
                    let mut dsa_qkv_done = false;
                    if let (Some((act_fp8, act_sc)), LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. }) = (pre_fp8_row, &a.w_qkv) {
                        let err = unsafe {
                            cublaslt_gemm_fp8_nt(ti, fw.n, fw.k, act_fp8, act_sc, fw.data.as_u8_ptr(), fw.scale.as_f32_ptr(), ws.gdp_qkvz.as_mut_ptr(), 0)
                        };
                        if err == 0 {
                            dsa_qkv_done = true;
                        }
                    }
                    if !dsa_qkv_done {
                        cublas.linear_weight_nt(ti, &a.w_qkv, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    unsafe {
                        if cache.kv_fp8 {
                            launch_nemo_kv_write_from_qkv_fp8(
                                ws.gdp_qkvz.as_ptr(),
                                cache.dsa_k[dsa_idx].as_mut_u8_ptr(),
                                cache.dsa_v[dsa_idx].as_mut_u8_ptr(),
                                cache.dsa_k_scale[dsa_idx].as_mut_f32_ptr(),
                                cache.dsa_v_scale[dsa_idx].as_mut_f32_ptr(),
                                ti, dsa_q_dim, hd, start_pos as i32,
                            );
                        } else {
                            launch_nemo_kv_write_from_qkv_bf16(
                                ws.gdp_qkvz.as_ptr(),
                                cache.dsa_k[dsa_idx].as_mut_ptr(),
                                cache.dsa_v[dsa_idx].as_mut_ptr(),
                                ti, dsa_q_dim, hd, start_pos as i32,
                            );
                        }
                    }
                    // Always maintain DSA indexer K cache for long-context top-2048 retrieval
                    let idx_h = cfg.dsa.n_heads as i32;
                    let idx_d = cfg.dsa.head_dim as i32;
                    cublas.linear_bf16_nt(ti, idx_d, d, ws.normed.as_ptr(), a.idx_wk.as_ptr(), ws.dsa_idx_k_raw.as_mut_ptr(), false)?;
                    unsafe {
                        if cache.idx_fp8 {
                            launch_nemo_idx_k_layernorm_write_fp8(
                                ws.dsa_idx_k_raw.as_ptr(),
                                a.idx_k_norm_w.as_ptr(),
                                a.idx_k_norm_b.as_ptr(),
                                cache.dsa_idx_k[dsa_idx].as_mut_u8_ptr(),
                                cache.dsa_idx_k_scale[dsa_idx].as_mut_f32_ptr(),
                                ti,
                                start_pos as i32,
                                cfg.dsa.norm_eps,
                            );
                        } else {
                            launch_nemo_layernorm_affine(
                                ws.dsa_idx_k_raw.as_ptr(), a.idx_k_norm_w.as_ptr(), a.idx_k_norm_b.as_ptr(),
                                ws.dsa_idx_k_norm.as_mut_ptr(), ti, idx_d, cfg.dsa.norm_eps,
                            );
                            launch_nemo_kv_write_bf16(
                                ws.dsa_idx_k_norm.as_ptr(), cache.dsa_idx_k[dsa_idx].as_mut_ptr(),
                                ti, idx_d, start_pos as i32,
                            );
                        }
                    }
                    let seq_end = start_pos + t;
                    let first_sparse_t = cfg.dsa.topk.saturating_sub(start_pos).min(t);
                    let t_sparse = t - first_sparse_t;
                    let use_fused_fp8_tc = cache.idx_fp8
                        && t_sparse >= 16
                        && cfg.dsa.n_heads == 4
                        && cfg.dsa.head_dim == 128
                        && cfg.dsa.topk == 2048;
                    let has_sparse = seq_end > cfg.dsa.topk
                        && t_sparse > 0
                        && (use_fused_fp8_tc || seq_end <= ws.idx_scores_elems);
                    if has_sparse {
                        let w_scale = ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).powf(-0.5);
                        let normed_sp = unsafe {
                            ws.normed.as_u8_ptr().add(first_sparse_t * (d as usize) * 2) as *const std::ffi::c_void
                        };
                        let ts_i = t_sparse as i32;
                        unsafe {
                            launch_nemo_layernorm_affine(
                                normed_sp, a.idx_q_input_norm_w.as_ptr(), a.idx_q_input_norm_b.as_ptr(),
                                ws.dsa_idx_q_in.as_mut_ptr(), ts_i, d, cfg.dsa.norm_eps,
                            );
                        }
                        cublas.linear_weight_nt(ts_i, &a.idx_wq_b, ws.dsa_idx_q_in.as_ptr(), ws.dsa_idx_q.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        cublas.linear_bf16_nt(ts_i, idx_h, d, normed_sp, a.idx_weights_proj.as_ptr(), ws.dsa_idx_w.as_mut_ptr(), false)?;
                        if use_fused_fp8_tc {
                            // Zero-score-table Fused FP8 Tensor-Core DSA Indexer:
                            // NEVER writes [T, 4, S] or [T, S] to global memory! Full chunk in one launch up to 1M!
                            let t_idx0 = if profile { let _ = crate::cuda::sync(); Some(std::time::Instant::now()) } else { None };
                            unsafe {
                                launch_nemo_dsa_indexer_topk_fp8_tc(
                                    ws.dsa_idx_q.as_ptr(),
                                    ws.dsa_idx_w.as_ptr(),
                                    cache.dsa_idx_k[dsa_idx].as_u8_ptr(),
                                    cache.dsa_idx_k_scale[dsa_idx].as_f32_ptr(),
                                    ws.dsa_topk_ids.as_mut_i32_ptr(),
                                    ws.dequant_scratch.as_mut_ptr(),
                                    ws.dequant_scratch.len_bytes(),
                                    ts_i,
                                    seq_end as i32,
                                    (start_pos + first_sparse_t) as i32,
                                    cfg.dsa.topk as i32,
                                    w_scale,
                                );
                            }
                            if let Some(ti0) = t_idx0 { let _ = crate::cuda::sync(); t_idx_tc += ti0.elapsed().as_secs_f64() * 1000.0; }
                        } else if !cache.idx_fp8 && t_sparse >= 16 && cfg.dsa.n_heads == 4 {
                            // Legacy BF16 fallback (NEMO_IDX_FP8=0)
                            let scratch_f32_cap = ws.dequant_scratch.len_bytes() / 4;
                            let l2_cap_sub_t = (16 * 1024 * 1024) / (5 * 4 * seq_end);
                            let max_sub_t = (scratch_f32_cap / (4 * seq_end))
                                .min(ws.idx_scores_elems / seq_end)
                                .min(l2_cap_sub_t.max(16))
                                .max(1)
                                .min(t_sparse);
                            let mut sub_off = 0usize;
                            while sub_off < t_sparse {
                                let sub_t = (t_sparse - sub_off).min(max_sub_t);
                                let q_sub = unsafe {
                                    ws.dsa_idx_q.as_u8_ptr().add(sub_off * 4 * (cfg.dsa.head_dim) * 2) as *const std::ffi::c_void
                                };
                                let w_sub = unsafe {
                                    ws.dsa_idx_w.as_u8_ptr().add(sub_off * 4 * 2) as *const std::ffi::c_void
                                };
                                let tk_sub = unsafe {
                                    ws.dsa_topk_ids.as_mut_i32_ptr().add(sub_off * cfg.dsa.topk)
                                };
                                cublas.linear_bf16_nt(
                                    (sub_t * 4) as i32,
                                    seq_end as i32,
                                    idx_d,
                                    q_sub,
                                    cache.dsa_idx_k[dsa_idx].as_ptr(),
                                    ws.dequant_scratch.as_mut_ptr(),
                                    true,
                                )?;
                                unsafe {
                                    launch_nemo_dsa_indexer_reduce_f32(
                                        ws.dequant_scratch.as_f32_ptr(),
                                        w_sub,
                                        ws.dsa_idx_scores.as_mut_f32_ptr(),
                                        sub_t as i32,
                                        seq_end as i32,
                                        (start_pos + first_sparse_t + sub_off) as i32,
                                        w_scale,
                                    );
                                    launch_nemo_dsa_topk_select(
                                        ws.dsa_idx_scores.as_f32_ptr(),
                                        tk_sub,
                                        sub_t as i32,
                                        (start_pos + first_sparse_t + sub_off) as i32,
                                        seq_end as i32,
                                        cfg.dsa.topk as i32,
                                    );
                                }
                                sub_off += sub_t;
                            }
                        } else {
                            let max_sub_t = (ws.idx_scores_elems / seq_end).max(1).min(t_sparse);
                            let mut sub_off = 0usize;
                            while sub_off < t_sparse {
                                let sub_t = (t_sparse - sub_off).min(max_sub_t);
                                unsafe {
                                    let q_sub = ws.dsa_idx_q.as_u8_ptr().add(sub_off * cfg.dsa.n_heads * cfg.dsa.head_dim * 2) as *const std::ffi::c_void;
                                    let w_sub = ws.dsa_idx_w.as_u8_ptr().add(sub_off * cfg.dsa.n_heads * 2) as *const std::ffi::c_void;
                                    let tk_sub = ws.dsa_topk_ids.as_mut_i32_ptr().add(sub_off * cfg.dsa.topk);
                                    if cache.idx_fp8 {
                                        launch_nemo_dsa_indexer_scores_fp8(
                                            q_sub, w_sub, cache.dsa_idx_k[dsa_idx].as_u8_ptr(),
                                            cache.dsa_idx_k_scale[dsa_idx].as_f32_ptr(),
                                            ws.dsa_idx_scores.as_mut_f32_ptr(), sub_t as i32, idx_h, idx_d,
                                            (start_pos + first_sparse_t + sub_off) as i32, seq_end as i32, w_scale,
                                        );
                                    } else {
                                        launch_nemo_dsa_indexer_scores(
                                            q_sub, w_sub, cache.dsa_idx_k[dsa_idx].as_ptr(),
                                            ws.dsa_idx_scores.as_mut_f32_ptr(), sub_t as i32, idx_h, idx_d,
                                            (start_pos + first_sparse_t + sub_off) as i32, seq_end as i32, w_scale,
                                        );
                                    }
                                    launch_nemo_dsa_topk_select(
                                        ws.dsa_idx_scores.as_f32_ptr(), tk_sub,
                                        sub_t as i32, (start_pos + first_sparse_t + sub_off) as i32, seq_end as i32, cfg.dsa.topk as i32,
                                    );
                                }
                                sub_off += sub_t;
                            }
                        }
                    }
                    unsafe {
                        // 1. Dense causal tokens [0 .. dense_cnt) -> hits 4-query dense_q4 kernel!
                        let dense_cnt = if has_sparse { first_sparse_t } else { t };
                        if dense_cnt > 0 {
                            if cache.kv_fp8 {
                                launch_nemo_dsa_mqa_attn_fp8(
                                    ws.gdp_qkvz.as_ptr(),
                                    cache.dsa_k[dsa_idx].as_u8_ptr(),
                                    cache.dsa_v[dsa_idx].as_u8_ptr(),
                                    cache.dsa_k_scale[dsa_idx].as_f32_ptr(),
                                    cache.dsa_v_scale[dsa_idx].as_f32_ptr(),
                                    std::ptr::null(), ws.dsa_o.as_mut_ptr(),
                                    dense_cnt as i32, hq, hd, start_pos as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                );
                            } else {
                                launch_nemo_dsa_mqa_attn_bf16(
                                    ws.gdp_qkvz.as_ptr(), cache.dsa_k[dsa_idx].as_ptr(), cache.dsa_v[dsa_idx].as_ptr(),
                                    std::ptr::null(), ws.dsa_o.as_mut_ptr(),
                                    dense_cnt as i32, hq, hd, start_pos as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                );
                            }
                        }
                        // 2. Sparse top-2048 tokens [first_sparse_t .. t)
                        if has_sparse {
                            let q_sp = ws.gdp_qkvz.as_u8_ptr().add(first_sparse_t * (dsa_q_stride as usize) * 2) as *const std::ffi::c_void;
                            let o_sp = ws.dsa_o.as_mut_u8_ptr().add(first_sparse_t * (dsa_q_dim as usize) * 2) as *mut std::ffi::c_void;
                            if cache.kv_fp8 {
                                launch_nemo_dsa_mqa_attn_fp8(
                                    q_sp,
                                    cache.dsa_k[dsa_idx].as_u8_ptr(),
                                    cache.dsa_v[dsa_idx].as_u8_ptr(),
                                    cache.dsa_k_scale[dsa_idx].as_f32_ptr(),
                                    cache.dsa_v_scale[dsa_idx].as_f32_ptr(),
                                    ws.dsa_topk_ids.as_i32_ptr(), o_sp,
                                    t_sparse as i32, hq, hd, (start_pos + first_sparse_t) as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                );
                            } else {
                                launch_nemo_dsa_mqa_attn_bf16(
                                    q_sp, cache.dsa_k[dsa_idx].as_ptr(), cache.dsa_v[dsa_idx].as_ptr(),
                                    ws.dsa_topk_ids.as_i32_ptr(), o_sp,
                                    t_sparse as i32, hq, hd, (start_pos + first_sparse_t) as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                );
                            }
                        }
                    }
                    cublas.linear_weight_nt(ti, &a.wo, ws.dsa_o.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    if let Some(t0) = lt0 {
                        let _ = crate::cuda::sync();
                        t_dsa += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    dsa_idx += 1;
                }

                NemoLayerWeights::DenseFfn(f) => {
                    let hid = cfg.hidden_dim as i32;
                    self.fused_dense_ffn(cublas, f, ws, ti, d, hid, clamp_scale, pre_mxfp8)?;
                    if let Some(t0) = lt0 {
                        let _ = crate::cuda::sync();
                        t_dense += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                }

                NemoLayerWeights::Moe(m) => {
                    let e = cfg.moe.num_experts as i32;
                    let topk = cfg.moe.num_experts_per_tok as i32;
                    let lat = cfg.moe.expert_latent_dim as i32;
                    let e_hid = cfg.moe.expert_hidden_dim as i32;

                    // Shared expert reads post-attention streams (ws.normed already computed by fused wide_write_read_rmsnorm,
                    // or pre-quantized to MXFP8 in ws.dequant_scratch when P2-4 fusion is active!)
                    if let Some((act_fp8, act_sc)) = pre_mxfp8 {
                        let (wn, wk, mx_w, mx_s) = self.next_layer_mxfp8_w1(layer_i)
                            .ok_or_else(|| anyhow::anyhow!("pre_mxfp8 set for MoE without MXFP8 shared_w1"))?;
                        let err = unsafe {
                            cublaslt_gemm_mxfp8_nt(ti, wn, wk, act_fp8, act_sc, mx_w, mx_s, ws.ffn_mid.as_mut_ptr(), 0)
                        };
                        if err != 0 {
                            anyhow::bail!("cublaslt_gemm_mxfp8_nt failed on MoE shared_w1 (err={})", err);
                        }
                    } else {
                        cublas.linear_weight_nt(ti, &m.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    self.fused_shared_w2(cublas, &m.shared_w2, ws, ti, e_hid, clamp_scale)?;
                    let lt_routed = if let Some(t0) = lt0 {
                        let _ = crate::cuda::sync();
                        t_moe_shared += t0.elapsed().as_secs_f64() * 1000.0;
                        Some(std::time::Instant::now())
                    } else { None };

                    // Routed latent MoE: when shortcut_moe_pos1, ws.normed_shortcut was already computed
                    // directly from registers in the preceding fused wide_write_read_rmsnorm!
                    if !cfg.moe.shortcut_moe_pos1 {
                        unsafe {
                            launch_nemo_wide_read_rmsnorm(
                                ws.streams.as_ptr(),
                                m.shortcut_read_logit.as_ptr(),
                                m.shortcut_pre_norm.as_ptr(),
                                ws.normed_shortcut.as_mut_ptr(),
                                ti, s, d, eps,
                            );
                        }
                    }
                    // Router logits [T, 512] F32
                    cublas.linear_bf16_nt(ti, e, d, ws.normed_shortcut.as_ptr(), m.gate.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
                    let bias_f32_ptr = if m.router_biases.len_bytes() == (e as usize) * 4 {
                        m.router_biases.as_f32_ptr()
                    } else {
                        unsafe {
                            launch_nemo_bf16_to_f32(m.router_biases.as_ptr(), ws.router_bias_f32.as_mut_f32_ptr(), e as i64);
                        }
                        ws.router_bias_f32.as_f32_ptr()
                    };
                    unsafe {
                        launch_nemo_sigmoid_bias_topk(
                            ws.router_logits.as_f32_ptr(),
                            bias_f32_ptr,
                            ws.topk_ids.as_mut_i32_ptr(),
                            ws.topk_weights.as_mut_f32_ptr(),
                            ti, e, topk, cfg.moe.routed_scale,
                        );
                    }
                    // Latent down-projection [T, 3072] -> [T, 768] -> MXFP4 routed experts -> RMSNorm -> up-projection
                    cublas.linear_weight_nt(ti, &m.routed_down_proj, ws.normed_shortcut.as_ptr(), ws.moe_latent_in.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    let mut normed_done = false;
                    let mut routed_up_done = false;
                    if t >= 24 && lat == 768 {
                        let bm_est = if t <= 1024 { 32 } else { 128 };
                        let max_tiles_est = ((e as usize) + (t * (topk as usize)) / bm_est).min(t * (topk as usize)).max(1);
                        let sz_tiles_est = (max_tiles_est * 4 + 255) & !255;
                        let mxf8f4_needed = ((t * (topk as usize) * (e_hid as usize) + 255) & !255)
                            + ((t * (topk as usize) * ((e_hid as usize) / 32) + 255) & !255)
                            + ((t * (lat as usize) + 255) & !255)
                            + ((t * ((lat as usize) / 32) + 255) & !255)
                            + 2 * sz_tiles_est
                            + 256;
                        let use_f32_slot = t <= 1024
                            && t * (topk as usize) * (lat as usize) * 4 <= ws.ffn_mid.len_bytes();
                        let use_mxf8f4 = e == 512
                            && e_hid == 4096
                            && t >= 80
                            && mxf8f4_needed <= ws.dequant_scratch.len_bytes()
                            && t * (topk as usize) * (lat as usize) * 2 <= ws.ffn_mid.len_bytes()
                            && std::env::var("NEMO_MOE_MXF8F4").as_deref() != Ok("0");
                        let direct_grouped = !use_mxf8f4 && t <= NEMO_MOE_DIRECT_PREFILL_MAX_T && e == 512 && e_hid == 4096;
                        if use_mxf8f4 {
                            // Native Blackwell sm_120a/sm_121a mxf8f6f4 (MXFP8 act x MXFP4 weight)
                            // fused grouped MoE prefill + P2-4 fused MXFP8 quant into routed_up_proj!
                            let up_mx = match &m.routed_up_proj {
                                LinearWeight::Fp8(fw) => {
                                    match (&fw.mx_data, &fw.mx_scale) {
                                        (Some(mx_w), Some(mx_s)) => Some((fw.n, fw.k, mx_w.as_u8_ptr(), mx_s.as_u8_ptr())),
                                        _ => None,
                                    }
                                }
                                LinearWeight::Dual { fp8: fw, nvfp4 } if t < 256 || nvfp4.data.len_bytes() <= 16 => {
                                    match (&fw.mx_data, &fw.mx_scale) {
                                        (Some(mx_w), Some(mx_s)) => Some((fw.n, fw.k, mx_w.as_u8_ptr(), mx_s.as_u8_ptr())),
                                        _ => None,
                                    }
                                }
                                _ => None,
                            };
                            let act_fp8_bytes = (t * (lat as usize) + 255) & !255;
                            let act_sc_bytes = (((t + 127) / 128) * 6 * 512 + 255) & !255;
                            let can_fuse_up = up_mx.is_some()
                                && act_fp8_bytes + act_sc_bytes <= ws.dequant_scratch.len_bytes()
                                && Self::use_mxfp8_prefill();
                            let (out_fp8_p, out_sc_p) = if can_fuse_up {
                                let base = ws.dequant_scratch.as_mut_u8_ptr();
                                (base, unsafe { base.add(act_fp8_bytes) })
                            } else {
                                (std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            unsafe {
                                launch_nemo_moe_bucket_experts(
                                    ws.topk_ids.as_i32_ptr(),
                                    ws.moe_expert_counts.as_mut_i32_ptr(),
                                    ws.moe_expert_offsets.as_mut_i32_ptr(),
                                    ws.moe_sorted_ts.as_mut_i32_ptr(),
                                    ti * topk,
                                    e,
                                );
                                launch_nemo_mxfp4_moe_prefill_mxf8f4_ex(
                                    ws.moe_latent_in.as_ptr(),
                                    ws.moe_sorted_ts.as_i32_ptr(),
                                    ws.topk_weights.as_f32_ptr(),
                                    ws.moe_expert_counts.as_i32_ptr(),
                                    ws.moe_expert_offsets.as_i32_ptr(),
                                    m.experts_w1.data.as_u8_ptr(),
                                    m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                    m.experts_w2.data.as_u8_ptr(),
                                    m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                    m.routed_norm.as_ptr(),
                                    ws.moe_latent_norm.as_mut_ptr(),
                                    out_fp8_p,
                                    out_sc_p,
                                    ws.ffn_mid.as_mut_ptr(),
                                    ws.dequant_scratch.as_mut_ptr(),
                                    ti,
                                    e,
                                    topk,
                                    clamp_scale,
                                    eps,
                                    if self.weights.w2_is_col { 1 } else { 0 },
                                    if use_f32_slot { 1 } else { 0 },
                                );
                                if let (true, Some((un, uk, mx_w, mx_s))) = (can_fuse_up, up_mx) {
                                    let err = cublaslt_gemm_mxfp8_nt(ti, un, uk, out_fp8_p, out_sc_p, mx_w, mx_s, ws.extra_out.as_mut_ptr(), 0);
                                    if err != 0 {
                                        anyhow::bail!("cublaslt_gemm_mxfp8_nt failed on routed_up_proj (err={})", err);
                                    }
                                    routed_up_done = true;
                                }
                            }
                            normed_done = true;
                        } else if direct_grouped {
                            // Direct GPU-only grouped MXFP4 prefill MoE: reads each active
                            // expert's master w1/w2 once for all routed tokens (no BF16
                            // dequant scratch, no per-layer host sync on counts/offsets).
                            unsafe {
                                launch_nemo_moe_bucket_experts(
                                    ws.topk_ids.as_i32_ptr(),
                                    ws.moe_expert_counts.as_mut_i32_ptr(),
                                    ws.moe_expert_offsets.as_mut_i32_ptr(),
                                    ws.moe_sorted_ts.as_mut_i32_ptr(),
                                    ti * topk,
                                    e,
                                );
                                launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                                    ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                                    ws.moe_expert_counts.as_i32_ptr(),
                                    ws.moe_expert_offsets.as_i32_ptr(),
                                    ws.moe_sorted_ts.as_i32_ptr(),
                                    m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_mid.as_mut_ptr(), ti, topk, e_hid, clamp_scale,
                                );
                                if self.weights.w2_is_col {
                                    // 4x-ILP single-token sparse FC2 (D_TILE=256, 128B streaming loads) with expert-sorted CTA order for L2 locality.
                                    launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted(
                                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                        ws.moe_sorted_ts.as_i32_ptr(),
                                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                        ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                                        ti, topk, lat, m.routed_norm.as_ptr(), eps,
                                    );
                                } else {
                                    launch_nemo_mxfp4_moe_w2_unique_k4096(
                                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                        ws.moe_expert_counts.as_i32_ptr(),
                                        ws.moe_expert_offsets.as_i32_ptr(),
                                        ws.moe_sorted_ts.as_i32_ptr(),
                                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                        ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                                        ti, topk, lat, m.routed_norm.as_ptr(), eps,
                                    );
                                }
                            }
                            normed_done = true;
                        } else {
                        // L2-resident cuBLAS BF16 Tensor Core prefill MoE:
                        // Each active expert's 6.0 MiB w1/w2 dequants into GB10's 24 MiB L2 cache
                        // and runs cuBLAS Tensor Cores (100+ TFLOPS) instead of scalar FP32 FMAs!
                        unsafe {
                            launch_nemo_moe_bucket_experts(
                                ws.topk_ids.as_i32_ptr(),
                                ws.moe_expert_counts.as_mut_i32_ptr(),
                                ws.moe_expert_offsets.as_mut_i32_ptr(),
                                ws.moe_sorted_ts.as_mut_i32_ptr(),
                                ti * topk,
                                e,
                            );
                        }
                        let mut counts = vec![0i32; e as usize];
                        let mut offsets = vec![0i32; (e as usize) + 1];
                        ws.moe_expert_counts.copy_to_host_slice(&mut counts)?;
                        // Compute exclusive prefix sum on CPU (<0.5 us) instead of a 2nd GPU->CPU sync!
                        let mut acc = 0i32;
                        for idx in 0..(e as usize) {
                            offsets[idx] = acc;
                            acc += counts[idx];
                        }
                        offsets[e as usize] = acc;

                        // Partition ws.dequant_scratch (>= 96 MiB, supports up to max_t = 4096 + MXFP8 TC):
                        // [0..6MB]: w_bf16 (6.0 MiB) OR w_fp8 (3.0 MiB) + w_sc_swz (0.25 MiB)
                        // [8MB..20MB]: accum_f32 (T*768*4 <= 12.0 MiB)
                        // [20MB..26MB]: x_buf (cnt*768*2 <= 6.0 MiB)
                        // [28MB..60MB]: h_buf (cnt*4096*2 <= 32.0 MiB)
                        // [64MB..70MB]: y_buf (cnt*768*2 <= 6.0 MiB)
                        // [72MB..88MB]: act_fp8 (cnt*4096 <= 16.0 MiB)
                        // [88MB..92MB]: act_sc_swz (<= 1.0 MiB)
                        let base = ws.dequant_scratch.as_mut_u8_ptr();
                        let w1_stride_data = (e_hid as usize) * ((lat as usize) / 2);
                        let w1_stride_sc = (e_hid as usize) * ((lat as usize) / 32);
                        let w2_stride_data = (lat as usize) * ((e_hid as usize) / 2);
                        let w2_stride_sc = (lat as usize) * ((e_hid as usize) / 32);
                        let use_mxfp8_moe = std::env::var("NEMO_MOE_MXFP8").as_deref() != Ok("0");
                        let use_multi_moe = use_mxfp8_moe
                            && std::env::var("NEMO_MOE_MULTI").as_deref() != Ok("0")
                            && ws.dequant_scratch.len_bytes() >= 160 * 1024 * 1024
                            && (t * (topk as usize) * (lat as usize) * 2) <= 64 * 1024 * 1024;

                        if use_multi_moe {
                            // 4-stream overlapped MXFP4->MXFP8 TC prefill MoE + fused gather/relu2-quant
                            // + zero-atomic coalesced slot reduction!
                            let mut fallback_exps = vec![0i32; e as usize];
                            let n_fb = unsafe {
                                launch_nemo_mxfp4_moe_prefill_multi(
                                    ws.moe_latent_in.as_ptr(),
                                    ws.moe_sorted_ts.as_i32_ptr(),
                                    counts.as_ptr(),
                                    offsets.as_ptr(),
                                    m.experts_w1.data.as_u8_ptr(),
                                    m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                    m.experts_w2.data.as_u8_ptr(),
                                    m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                    base as *mut std::ffi::c_void,
                                    e,
                                    topk,
                                    e_hid,
                                    lat,
                                    clamp_scale,
                                    fallback_exps.as_mut_ptr(),
                                    if self.weights.w2_is_col { 1 } else { 0 },
                                )
                            } as usize;
                            // Run any small-cnt (<32) or fallback experts on default stream via BF16 TC
                            if n_fb > 0 {
                                let y_all = base as *mut std::ffi::c_void;
                                let fb_base = unsafe { base.add(64 * 1024 * 1024) };
                                let w_bf16 = fb_base as *mut std::ffi::c_void;
                                let x_buf = unsafe { fb_base.add(8 * 1024 * 1024) as *mut std::ffi::c_void };
                                let h_buf = unsafe { fb_base.add(16 * 1024 * 1024) as *mut std::ffi::c_void };
                                let y_buf = unsafe { fb_base.add(48 * 1024 * 1024) as *mut std::ffi::c_void };
                                for &exp_i32 in &fallback_exps[..n_fb] {
                                    let exp_id = exp_i32 as usize;
                                    let cnt = counts[exp_id];
                                    if cnt <= 0 {
                                        continue;
                                    }
                                    let off = offsets[exp_id] as usize;
                                    let ts_ptr = unsafe { ws.moe_sorted_ts.as_i32_ptr().add(off) };
                                    unsafe {
                                        launch_nemo_gather_rows_bf16(ws.moe_latent_in.as_ptr(), ts_ptr, x_buf, cnt, lat, topk);
                                        launch_nemo_dequant_mxfp4_to_bf16(
                                            m.experts_w1.data.as_u8_ptr().add(exp_id * w1_stride_data),
                                            m.experts_w1.scale_ue8m0.as_u8_ptr().add(exp_id * w1_stride_sc),
                                            w_bf16, e_hid, lat,
                                        );
                                    }
                                    cublas.linear_bf16_nt(cnt, e_hid, lat, x_buf, w_bf16, h_buf, false)?;
                                    unsafe {
                                        launch_nemo_clamped_relu2(h_buf, h_buf, (cnt as i64) * (e_hid as i64), clamp_scale);
                                        if self.weights.w2_is_col {
                                            launch_nemo_dequant_mxfp4_col_to_bf16(
                                                m.experts_w2.data.as_u8_ptr().add(exp_id * w2_stride_data),
                                                m.experts_w2.scale_ue8m0.as_u8_ptr().add(exp_id * w2_stride_sc),
                                                w_bf16, lat, e_hid,
                                            );
                                        } else {
                                            launch_nemo_dequant_mxfp4_to_bf16(
                                                m.experts_w2.data.as_u8_ptr().add(exp_id * w2_stride_data),
                                                m.experts_w2.scale_ue8m0.as_u8_ptr().add(exp_id * w2_stride_sc),
                                                w_bf16, lat, e_hid,
                                            );
                                        }
                                    }
                                    cublas.linear_bf16_nt(cnt, lat, e_hid, h_buf, w_bf16, y_buf, false)?;
                                    unsafe {
                                        launch_nemo_scatter_rows_bf16(y_buf, ts_ptr, y_all, cnt, lat);
                                    }
                                }
                            }
                            unsafe {
                                launch_nemo_moe_reduce_slots_bf16(
                                    base as *const std::ffi::c_void,
                                    ws.topk_weights.as_f32_ptr(),
                                    ws.moe_latent_out.as_mut_ptr(),
                                    ti,
                                    topk,
                                    lat,
                                );
                            }
                        } else {
                            // Legacy single-stream fallback (NEMO_MOE_MULTI=0 or NEMO_MOE_MXFP8=0)
                            let w_bf16 = base as *mut std::ffi::c_void;
                            let w_fp8 = base;
                            let w_sc_swz = unsafe { base.add(4 * 1024 * 1024) };
                            let accum_f32 = unsafe { base.add(8 * 1024 * 1024) as *mut f32 };
                            let x_buf = unsafe { base.add(20 * 1024 * 1024) as *mut std::ffi::c_void };
                            let h_buf = unsafe { base.add(28 * 1024 * 1024) as *mut std::ffi::c_void };
                            let y_buf = unsafe { base.add(64 * 1024 * 1024) as *mut std::ffi::c_void };
                            let act_fp8 = unsafe { base.add(72 * 1024 * 1024) };
                            let act_sc_swz = unsafe { base.add(88 * 1024 * 1024) };
                            crate::cuda::memset_zero(accum_f32 as *mut std::ffi::c_void, t * (lat as usize) * 4)?;

                            for exp_id in 0..(e as usize) {
                                let cnt = counts[exp_id];
                                if cnt <= 0 {
                                    continue;
                                }
                                let off = offsets[exp_id] as usize;
                                let ts_ptr = unsafe { ws.moe_sorted_ts.as_i32_ptr().add(off) };
                                unsafe {
                                    launch_nemo_gather_rows_bf16(ws.moe_latent_in.as_ptr(), ts_ptr, x_buf, cnt, lat, topk);
                                }
                                let mut w1_done = false;
                                if use_mxfp8_moe && cnt >= 32 {
                                    unsafe {
                                        launch_quantize_bf16_to_mxfp8_swizzle(x_buf, act_fp8, act_sc_swz, cnt, lat);
                                        launch_nemo_mxfp4_to_mxfp8_swizzle(
                                            m.experts_w1.data.as_u8_ptr().add(exp_id * w1_stride_data),
                                            m.experts_w1.scale_ue8m0.as_u8_ptr().add(exp_id * w1_stride_sc),
                                            w_fp8, w_sc_swz, e_hid, lat,
                                        );
                                        if cublaslt_gemm_mxfp8_nt(cnt, e_hid, lat, act_fp8, act_sc_swz, w_fp8, w_sc_swz, h_buf, 0) == 0 {
                                            w1_done = true;
                                        }
                                    }
                                }
                                if !w1_done {
                                    unsafe {
                                        launch_nemo_dequant_mxfp4_to_bf16(
                                            m.experts_w1.data.as_u8_ptr().add(exp_id * w1_stride_data),
                                            m.experts_w1.scale_ue8m0.as_u8_ptr().add(exp_id * w1_stride_sc),
                                            w_bf16, e_hid, lat,
                                        );
                                    }
                                    cublas.linear_bf16_nt(cnt, e_hid, lat, x_buf, w_bf16, h_buf, false)?;
                                }
                                unsafe {
                                    launch_nemo_clamped_relu2(h_buf, h_buf, (cnt as i64) * (e_hid as i64), clamp_scale);
                                }
                                let mut w2_done = false;
                                if use_mxfp8_moe && cnt >= 32 {
                                    unsafe {
                                        launch_quantize_bf16_to_mxfp8_swizzle(h_buf, act_fp8, act_sc_swz, cnt, e_hid);
                                        if self.weights.w2_is_col {
                                            launch_nemo_mxfp4_col_to_mxfp8_swizzle(
                                                m.experts_w2.data.as_u8_ptr().add(exp_id * w2_stride_data),
                                                m.experts_w2.scale_ue8m0.as_u8_ptr().add(exp_id * w2_stride_sc),
                                                w_fp8, w_sc_swz, lat, e_hid,
                                            );
                                        } else {
                                            launch_nemo_mxfp4_to_mxfp8_swizzle(
                                                m.experts_w2.data.as_u8_ptr().add(exp_id * w2_stride_data),
                                                m.experts_w2.scale_ue8m0.as_u8_ptr().add(exp_id * w2_stride_sc),
                                                w_fp8, w_sc_swz, lat, e_hid,
                                            );
                                        }
                                        if cublaslt_gemm_mxfp8_nt(cnt, lat, e_hid, act_fp8, act_sc_swz, w_fp8, w_sc_swz, y_buf, 0) == 0 {
                                            w2_done = true;
                                        }
                                    }
                                }
                                if !w2_done {
                                    unsafe {
                                        if self.weights.w2_is_col {
                                            launch_nemo_dequant_mxfp4_col_to_bf16(
                                                m.experts_w2.data.as_u8_ptr().add(exp_id * w2_stride_data),
                                                m.experts_w2.scale_ue8m0.as_u8_ptr().add(exp_id * w2_stride_sc),
                                                w_bf16, lat, e_hid,
                                            );
                                        } else {
                                            launch_nemo_dequant_mxfp4_to_bf16(
                                                m.experts_w2.data.as_u8_ptr().add(exp_id * w2_stride_data),
                                                m.experts_w2.scale_ue8m0.as_u8_ptr().add(exp_id * w2_stride_sc),
                                                w_bf16, lat, e_hid,
                                            );
                                        }
                                    }
                                    cublas.linear_bf16_nt(cnt, lat, e_hid, h_buf, w_bf16, y_buf, false)?;
                                }
                                unsafe {
                                    launch_nemo_scatter_add_weighted_f32(
                                        y_buf, ts_ptr, ws.topk_weights.as_f32_ptr(),
                                        accum_f32, cnt, lat, topk,
                                    );
                                }
                            }
                            unsafe {
                                launch_nemo_f32_to_bf16(accum_f32, ws.moe_latent_out.as_mut_ptr(), ti * lat);
                            }
                        }
                        }
                    } else {
                        unsafe {
                            launch_nemo_mxfp4_moe_w1_relu2(
                                ws.moe_latent_in.as_ptr(),
                                ws.topk_ids.as_i32_ptr(),
                                m.experts_w1.data.as_u8_ptr(),
                                m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                ws.moe_mid.as_mut_ptr(),
                                ti, topk, e_hid, lat, clamp_scale,
                            );
                            if self.weights.w2_is_col {
                                launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                                    ws.moe_mid.as_ptr(),
                                    ws.topk_ids.as_i32_ptr(),
                                    ws.topk_weights.as_f32_ptr(),
                                    m.experts_w2.data.as_u8_ptr(),
                                    m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_latent_norm.as_mut_ptr(),
                                    ws.dequant_scratch.as_mut_f32_ptr(),
                                    ti, topk, lat,
                                    m.routed_norm.as_ptr(), eps,
                                );
                            } else {
                                launch_nemo_mxfp4_moe_w2_accum(
                                    ws.moe_mid.as_ptr(),
                                    ws.topk_ids.as_i32_ptr(),
                                    ws.topk_weights.as_f32_ptr(),
                                    m.experts_w2.data.as_u8_ptr(),
                                    m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_latent_norm.as_mut_ptr(),
                                    ws.dequant_scratch.as_mut_f32_ptr(),
                                    ti, topk, lat, e_hid,
                                    m.routed_norm.as_ptr(), eps,
                                );
                            }
                        }
                        normed_done = e_hid == 4096;
                    }
                    if !normed_done {
                        unsafe {
                            launch_rmsnorm_plain_bf16(
                                ws.moe_latent_out.as_ptr(),
                                m.routed_norm.as_ptr(),
                                ws.moe_latent_norm.as_mut_ptr(),
                                ti, lat, eps,
                            );
                        }
                    }
                    // Latent up-projection [T, 768] -> [T, 3072], then write shared + routed into wide residual
                    if !routed_up_done {
                        cublas.linear_weight_nt(ti, &m.routed_up_proj, ws.moe_latent_norm.as_ptr(), ws.extra_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    has_extra_out = true;
                    if let Some(tr) = lt_routed {
                        let _ = crate::cuda::sync();
                        t_moe_routed += tr.elapsed().as_secs_f64() * 1000.0;
                    }
                }
            }

            // Fused wide_write (layer_i) + wide_read_rmsnorm (layer_i + 1)
            let (wl, rl) = self.layer_write_conn(layer_i);
            let extra_ptr = if has_extra_out { ws.extra_out.as_ptr() } else { std::ptr::null() };
            if layer_i + 1 < self.weights.layers.len() {
                let (next_r, next_n) = self.layer_read_norm(layer_i + 1);
                let (sc_r, sc_n, sc_out) = if cfg.moe.shortcut_moe_pos1 {
                    if let Some((sr, sn)) = self.layer_shortcut_read_norm(layer_i + 2) {
                        (sr, sn, ws.normed_shortcut.as_mut_ptr())
                    } else {
                        (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
                    }
                } else {
                    (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
                };
                let act_fp8_bytes = (t * (d as usize) + 255) & !255;
                let act_sc_bytes = (((t + 127) / 128) * ((d as usize) / 128) * 512 + 255) & !255;
                let act_row_sc_bytes = (t * 4 + 255) & !255;
                let fuse_next_mxfp8 = Self::use_mxfp8_prefill()
                    && !self.dflash_needs_unfused_norm_for_next(ws, layer_i)
                    && t >= 32
                    && (d & 127) == 0
                    && d <= 4096
                    && s == 3
                    && act_fp8_bytes + act_sc_bytes <= ws.dequant_scratch.len_bytes()
                    && self.next_layer_mxfp8_w1(layer_i + 1).is_some();
                let next_is_gdp_or_dsa_fp8 = match self.weights.layers.get(layer_i + 1) {
                    Some(NemoLayerWeights::Gdp(g)) => !save_gdp_hist && matches!(&g.w_qkvz, LinearWeight::Fp8(_) | LinearWeight::Dual { .. }),
                    Some(NemoLayerWeights::Dsa(a)) => matches!(&a.w_qkv, LinearWeight::Fp8(_) | LinearWeight::Dual { .. }),
                    _ => false,
                };
                let fuse_next_fp8_row = !fuse_next_mxfp8
                    && !self.dflash_needs_unfused_norm_for_next(ws, layer_i)
                    && next_is_gdp_or_dsa_fp8
                    && t >= 32
                    && (d & 7) == 0
                    && d <= 4096
                    && s == 3
                    && act_fp8_bytes + act_row_sc_bytes <= ws.dequant_scratch.len_bytes();
                if fuse_next_mxfp8 {
                    let base = ws.dequant_scratch.as_mut_u8_ptr();
                    let act_fp8 = base;
                    let act_sc = unsafe { base.add(act_fp8_bytes) };
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm_mxfp8(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl, next_r, next_n, act_fp8, act_sc, sc_r, sc_n, sc_out,
                            ti, s, d, max_forget, eps,
                        );
                    }
                    normed_mxfp8 = Some((act_fp8 as *const u8, act_sc as *const u8));
                } else if fuse_next_fp8_row {
                    let base = ws.dequant_scratch.as_mut_u8_ptr();
                    let act_fp8 = base;
                    let act_sc = unsafe { base.add(act_fp8_bytes) as *mut f32 };
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm_fp8_rowwise(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl, next_r, next_n, ws.normed.as_mut_ptr(), act_fp8, act_sc, sc_r, sc_n, sc_out,
                            ti, s, d, max_forget, eps,
                        );
                    }
                    normed_fp8_row = Some((act_fp8 as *const u8, act_sc as *const f32));
                } else {
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl, next_r, next_n, ws.normed.as_mut_ptr(), sc_r, sc_n, sc_out,
                            ti, s, d, max_forget, eps,
                        );
                    }
                }
            } else {
                unsafe {
                    launch_nemo_wide_write(
                        ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                        wl, rl, ti, s, d, max_forget,
                    );
                }
            }
            self.record_dflash_tap_post(ws, layer_i, ti, s, d, eps, false);
        }

        // 3. Final wide residual readout + RMSNorm + FP32 LM-head for the last token
        let mut t_lm = 0.0f64;
        if compute_logits {
            let lt_lm = if profile { let _ = crate::cuda::sync(); Some(std::time::Instant::now()) } else { None };
            let last_stream_off = (t - 1) * (s as usize) * (d as usize) * 2;
            let last_stream_ptr = unsafe { ws.streams.as_u8_ptr().add(last_stream_off) as *const std::ffi::c_void };
            unsafe {
                launch_nemo_wide_read_rmsnorm(
                    last_stream_ptr,
                    self.weights.wide_residual_readout.as_ptr(),
                    self.weights.norm.as_ptr(),
                    ws.last_hidden.as_mut_ptr(),
                    1, s, d, eps,
                );
            }
            cublas.linear_weight_nt(
                1,
                &self.weights.output,
                ws.last_hidden.as_ptr(),
                ws.logits.as_mut_ptr(),
                true,
                &ws.dequant_scratch,
            )?;
            if let Some(tl) = lt_lm {
                let _ = crate::cuda::sync();
                t_lm = tl.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if profile {
            let tot = t_gdp_lin + t_gdp_rec + t_dsa + t_dense + t_moe_shared + t_moe_routed + t_lm;
            eprintln!(
                "[NEMO_PROFILE T={}] total={:.2}ms | gdp_lin={:.2} gdp_rec={:.2} dsa={:.2} (idx_tc={:.2}) dense={:.2} moe_sh={:.2} moe_rt={:.2} lm={:.2}",
                t, tot, t_gdp_lin, t_gdp_rec, t_dsa, t_idx_tc, t_dense, t_moe_shared, t_moe_routed, t_lm
            );
        }
        Ok(())
    }

    /// Multi-slot batched prefill: packs `token_slices[0..B]` (`sum <= ws.max_t`) into ONE
    /// forward pass so all dense GEMMs, norms, wide-residual ops, and 512-expert MXFP4 MoE
    /// layers read weights ONCE across all `B` prefilling sessions (2-3x faster C4/C8 TTFT!).
    ///
    /// For each slot `b` with `compute_logits[b] == true`, writes its last-token post-readout
    /// hidden state to `ws.verify_hidden[out_idx]`, its logits to `ws.logits[out_idx]`, and
    /// returns `Some((greedy_tok, out_idx))` in the output `Vec`.
    pub fn forward_chunks_batched(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut NemoSessionCache],
        ws: &NemoWorkspace,
        token_slices: &[&[i32]],
        compute_logits: &[bool],
    ) -> Result<Vec<Option<(i32, usize)>>> {
        let n_slots = caches.len();
        if n_slots == 0 || n_slots != token_slices.len() || n_slots != compute_logits.len() || n_slots > 32 {
            bail!("forward_chunks_batched: invalid n_slots={}", n_slots);
        }
        let mut offsets = Vec::with_capacity(n_slots);
        let mut t_tot = 0usize;
        for (i, sl) in token_slices.iter().enumerate() {
            if sl.is_empty() {
                bail!("forward_chunks_batched: empty slice at slot {}", i);
            }
            if caches[i].seq_len + sl.len() > caches[i].max_ctx {
                bail!(
                    "NemoChonk context overflow: seq_len {} + {} > max_ctx {}",
                    caches[i].seq_len,
                    sl.len(),
                    caches[i].max_ctx
                );
            }
            offsets.push(t_tot);
            t_tot += sl.len();
        }
        if t_tot == 0 || t_tot > ws.max_t {
            bail!("forward_chunks_batched: invalid t_tot={} (max_t={})", t_tot, ws.max_t);
        }

        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let ti = t_tot as i32;
        let eps = cfg.norm_eps;
        let max_forget = 0.1f32;
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

        let mut flat_tokens = Vec::with_capacity(t_tot);
        for sl in token_slices {
            flat_tokens.extend_from_slice(sl);
        }
        let id_bytes = unsafe {
            std::slice::from_raw_parts(flat_tokens.as_ptr() as *const u8, t_tot * 4)
        };
        ws.d_token_ids.copy_from_host_async(id_bytes)?;
        unsafe {
            launch_embed_lookup_bf16(ws.d_token_ids.as_i32_ptr(), self.weights.tok_embeddings.as_ptr(), ws.emb.as_mut_ptr(), ti, d);
            launch_nemo_wide_init_from_emb(ws.emb.as_ptr(), ws.streams.as_mut_ptr(), ti, s, d);
        }

        let mut gdp_idx = 0usize;
        let mut dsa_idx = 0usize;
        let h_gdp = cfg.gdp.n_qk_heads as i32;
        let dk = cfg.gdp.qk_head_dim as i32;
        let dv = cfg.gdp.v_head_dim as i32;
        let nh = cfg.gdp.num_householder as i32;
        let hq = cfg.n_heads as i32;
        let hd = cfg.head_dim as i32;
        let attn_scale = (cfg.head_dim as f32).powf(-0.5);

        {
            let (r0, n0) = self.layer_read_norm(0);
            unsafe {
                launch_nemo_wide_read_rmsnorm(
                    ws.streams.as_ptr(), r0, n0, ws.normed.as_mut_ptr(), ti, s, d, eps,
                );
            }
            if cfg.moe.shortcut_moe_pos1 {
                if let Some((sr, sn)) = self.layer_shortcut_read_norm(1) {
                    unsafe {
                        launch_nemo_wide_read_rmsnorm(
                            ws.streams.as_ptr(), sr, sn, ws.normed_shortcut.as_mut_ptr(), ti, s, d, eps,
                        );
                    }
                }
            }
        }

        let mut normed_mxfp8: Option<(*const u8, *const u8)> = None;
        for (layer_i, layer) in self.weights.layers.iter().enumerate() {
            self.record_dflash_tap_pre(ws, layer_i, ti, s, d);
            let mut has_extra_out = false;
            let pre_mxfp8 = normed_mxfp8.take();
            match layer {
                NemoLayerWeights::Gdp(g) => {
                    let q_dim = h_gdp * dk;
                    let k_dim = h_gdp * nh * dk;
                    let v_dim = h_gdp * nh * dv;
                    let o_dim = h_gdp * dv;
                    let qkvz_dim = (q_dim + k_dim + v_dim + o_dim) as usize;
                    let qkvz_scales = cublas.linear_weight_nt_maybe_noscale(
                        ti, &g.w_qkvz, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), &ws.dequant_scratch,
                    )?;
                    cublas.linear_bf16_nt(ti, h_gdp * (1 + nh), d, ws.normed.as_ptr(), g.w_decay_beta.as_ptr(), ws.gdp_decay_beta_bf16.as_mut_ptr(), false)?;
                    unsafe {
                        launch_nemo_gdp_decay_beta_fused(
                            ws.gdp_decay_beta_bf16.as_ptr(), g.a_log.as_ptr(), g.dt_bias.as_ptr(),
                            ws.gdp_g_f32.as_mut_f32_ptr(), ws.gdp_beta_f32.as_mut_f32_ptr(),
                            ti, h_gdp, nh,
                        );
                    }
                    let (rs_base, cs_ptr, rs_stride) = qkvz_scales.unwrap_or((std::ptr::null(), std::ptr::null(), 1));
                    let per_head_onorm = if g.o_norm.len_bytes() == (o_dim as usize) * 2 { 1 } else { 0 };
                    let allow_wy = dk == 128
                        && dv == 64
                        && nh == 3
                        && ws.dequant_scratch.len_bytes() >= 96 * 1024 * 1024
                        && std::env::var("NEMO_GDP_WY").as_deref() != Ok("0");

                    // Fused path (same kernels as `forward_chunk`): reads each slot's raw QKVZ rows directly,
                    // so Q/K/V never round-trip through DRAM. The tail (tb % 16) stays on the unfused path.
                    let can_fuse_wo_mxfp8 = Self::use_mxfp8_prefill()
                        && match &g.wo {
                            LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => fw.mx_data.is_some() && fw.mx_scale.is_some(),
                            _ => false,
                        };
                    let use_fused_conv_wy = allow_wy
                        && h_gdp == 24
                        && can_fuse_wo_mxfp8
                        && token_slices.iter().all(|s| s.len() >= 32)
                        && std::env::var("NEMO_GDP_FUSED_WY").as_deref() != Ok("0");
                    if use_fused_conv_wy {
                        // Row scales live in `ws.dequant_scratch`, which the WY scratch overwrites.
                        let rs_safe = if rs_base.is_null() {
                            std::ptr::null()
                        } else {
                            let rs_bytes = if rs_stride != 0 { (ti as usize) * 4 } else { 4 };
                            ws.gdp_z.copy_from_raw_device(rs_base as *const std::ffi::c_void, rs_bytes)?;
                            ws.gdp_z.as_f32_ptr()
                        };
                        for b in 0..n_slots {
                            let off = offsets[b];
                            let tb = token_slices[b].len();
                            let t_main = tb & !15;
                            let rem = tb - t_main;
                            let c = &caches[b];
                            let rs_at = |i: usize| if rs_safe.is_null() { rs_safe } else { unsafe { rs_safe.add(i * (rs_stride as usize)) } };
                            unsafe {
                                let qkvz_b = ws.gdp_qkvz.as_u8_ptr().add(off * qkvz_dim * 2);
                                let g_b = ws.gdp_g_f32.as_f32_ptr().add(off * (h_gdp as usize));
                                let beta_b = ws.gdp_beta_f32.as_f32_ptr().add(off * ((h_gdp * nh) as usize));
                                let o_b = ws.gdp_o.as_mut_u8_ptr().add(off * (o_dim as usize) * 2);
                                launch_nemo_gdp_prefill_wy_fused_conv(
                                    qkvz_b as *const std::ffi::c_void, rs_at(off), cs_ptr, rs_stride,
                                    c.gdp_conv_q[gdp_idx].as_mut_ptr(), c.gdp_conv_k[gdp_idx].as_mut_ptr(), c.gdp_conv_v[gdp_idx].as_mut_ptr(),
                                    g.q_conv1d.as_ptr(), g.k_conv1d.as_ptr(), g.v_conv1d.as_ptr(),
                                    g_b, beta_b, c.gdp_ssm[gdp_idx].as_mut_f32_ptr(), o_b as *mut std::ffi::c_void,
                                    ws.dequant_scratch.as_mut_ptr(), std::ptr::null_mut(), t_main as i32, h_gdp,
                                );
                                if rem > 0 {
                                    launch_nemo_split_qkvz_conv1d_prefill_scaled(
                                        qkvz_b.add(t_main * qkvz_dim * 2) as *const std::ffi::c_void, rs_at(off + t_main), cs_ptr, rs_stride,
                                        ws.gdp_q.as_mut_ptr(), ws.gdp_k.as_mut_ptr(), ws.gdp_v.as_mut_ptr(), ws.dequant_scratch.as_mut_ptr(),
                                        c.gdp_conv_q[gdp_idx].as_mut_ptr(), c.gdp_conv_k[gdp_idx].as_mut_ptr(), c.gdp_conv_v[gdp_idx].as_mut_ptr(),
                                        g.q_conv1d.as_ptr(), g.k_conv1d.as_ptr(), g.v_conv1d.as_ptr(),
                                        rem as i32, q_dim, k_dim, v_dim, o_dim,
                                    );
                                    launch_nemo_gdp_recurrent(
                                        ws.gdp_q.as_ptr(), ws.gdp_k.as_ptr(), ws.gdp_v.as_ptr(),
                                        g_b.add(t_main * (h_gdp as usize)), beta_b.add(t_main * ((h_gdp * nh) as usize)),
                                        c.gdp_ssm[gdp_idx].as_mut_f32_ptr(), std::ptr::null_mut(),
                                        o_b.add(t_main * (o_dim as usize) * 2) as *mut std::ffi::c_void,
                                        rem as i32, h_gdp, nh, dk, dv,
                                    );
                                }
                            }
                        }
                        let z_strided = Some((rs_safe, cs_ptr, rs_stride, q_dim + k_dim + v_dim + o_dim, q_dim + k_dim + v_dim));
                        self.fused_gdp_wo_strided(cublas, g, ws, ti, h_gdp, dv, per_head_onorm, eps, z_strided)?;
                    } else {
                        // Split into two passes across slots: `rs_base` (`act_sc` from `linear_weight_nt_maybe_noscale`)
                        // lives inside `ws.dequant_scratch`, so ALL slots must finish reading `rs_b` in
                        // `launch_nemo_split_qkvz_conv1d_prefill_scaled` BEFORE `launch_nemo_gdp_prefill_wy`
                        // overwrites `ws.dequant_scratch`!
                        for b in 0..n_slots {
                            let off = offsets[b];
                            let tb = token_slices[b].len();
                            let tbi = tb as i32;
                            unsafe {
                                let qkvz_b = ws.gdp_qkvz.as_u8_ptr().add(off * qkvz_dim * 2) as *const std::ffi::c_void;
                                let rs_b = if rs_base.is_null() { std::ptr::null() } else { rs_base.add(off * (rs_stride as usize)) };
                                let q_b = ws.gdp_q.as_mut_u8_ptr().add(off * (q_dim as usize) * 2) as *mut std::ffi::c_void;
                                let k_b = ws.gdp_k.as_mut_u8_ptr().add(off * (k_dim as usize) * 2) as *mut std::ffi::c_void;
                                let v_b = ws.gdp_v.as_mut_u8_ptr().add(off * (v_dim as usize) * 2) as *mut std::ffi::c_void;
                                let z_b = ws.gdp_z.as_mut_u8_ptr().add(off * (o_dim as usize) * 2) as *mut std::ffi::c_void;
                                launch_nemo_split_qkvz_conv1d_prefill_scaled(
                                    qkvz_b, rs_b, cs_ptr, rs_stride,
                                    q_b, k_b, v_b, z_b,
                                    caches[b].gdp_conv_q[gdp_idx].as_mut_ptr(),
                                    caches[b].gdp_conv_k[gdp_idx].as_mut_ptr(),
                                    caches[b].gdp_conv_v[gdp_idx].as_mut_ptr(),
                                    g.q_conv1d.as_ptr(), g.k_conv1d.as_ptr(), g.v_conv1d.as_ptr(),
                                    tbi, q_dim, k_dim, v_dim, o_dim,
                                );
                            }
                        }
                        for b in 0..n_slots {
                            let off = offsets[b];
                            let tb = token_slices[b].len();
                            let tbi = tb as i32;
                            unsafe {
                                let q_b = ws.gdp_q.as_u8_ptr().add(off * (q_dim as usize) * 2) as *const std::ffi::c_void;
                                let k_b = ws.gdp_k.as_u8_ptr().add(off * (k_dim as usize) * 2) as *const std::ffi::c_void;
                                let v_b = ws.gdp_v.as_u8_ptr().add(off * (v_dim as usize) * 2) as *const std::ffi::c_void;
                                let g_b = ws.gdp_g_f32.as_f32_ptr().add(off * (h_gdp as usize));
                                let beta_b = ws.gdp_beta_f32.as_f32_ptr().add(off * (h_gdp as usize) * (nh as usize));
                                let o_b = ws.gdp_o.as_mut_u8_ptr().add(off * (o_dim as usize) * 2) as *mut std::ffi::c_void;
                                if allow_wy && tb >= 32 {
                                    launch_nemo_gdp_prefill_wy(
                                        q_b, k_b, v_b, g_b, beta_b,
                                        caches[b].gdp_ssm[gdp_idx].as_mut_f32_ptr(), o_b,
                                        ws.dequant_scratch.as_mut_ptr(), tbi, h_gdp,
                                    );
                                } else {
                                    launch_nemo_gdp_recurrent(
                                        q_b, k_b, v_b, g_b, beta_b,
                                        caches[b].gdp_ssm[gdp_idx].as_mut_f32_ptr(), std::ptr::null_mut(), o_b,
                                        tbi, h_gdp, nh, dk, dv,
                                    );
                                }
                            }
                        }
                        self.fused_gdp_wo(cublas, g, ws, ti, h_gdp, dv, per_head_onorm, eps)?;
                    }
                    gdp_idx += 1;
                }

                NemoLayerWeights::Dsa(a) => {
                    let dsa_q_dim = hq * hd;
                    let dsa_q_stride = dsa_q_dim + 2 * hd;
                    let idx_h = cfg.dsa.n_heads as i32;
                    let idx_d = cfg.dsa.head_dim as i32;
                    cublas.linear_weight_nt(ti, &a.w_qkv, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    cublas.linear_bf16_nt(ti, idx_d, d, ws.normed.as_ptr(), a.idx_wk.as_ptr(), ws.dsa_idx_k_raw.as_mut_ptr(), false)?;
                    let any_bf16_idx = caches.iter().any(|c| !c.idx_fp8);
                    if any_bf16_idx {
                        unsafe {
                            launch_nemo_layernorm_affine(
                                ws.dsa_idx_k_raw.as_ptr(), a.idx_k_norm_w.as_ptr(), a.idx_k_norm_b.as_ptr(),
                                ws.dsa_idx_k_norm.as_mut_ptr(), ti, idx_d, cfg.dsa.norm_eps,
                            );
                        }
                    }
                    for b in 0..n_slots {
                        let off = offsets[b];
                        let tb = token_slices[b].len();
                        let tbi = tb as i32;
                        let s0 = caches[b].seq_len;
                        let qkv_b = unsafe { ws.gdp_qkvz.as_u8_ptr().add(off * (dsa_q_stride as usize) * 2) as *const std::ffi::c_void };
                        let o_b = unsafe { ws.dsa_o.as_mut_u8_ptr().add(off * (dsa_q_dim as usize) * 2) as *mut std::ffi::c_void };
                        unsafe {
                            if caches[b].kv_fp8 {
                                launch_nemo_kv_write_from_qkv_fp8(
                                    qkv_b,
                                    caches[b].dsa_k[dsa_idx].as_mut_u8_ptr(),
                                    caches[b].dsa_v[dsa_idx].as_mut_u8_ptr(),
                                    caches[b].dsa_k_scale[dsa_idx].as_mut_f32_ptr(),
                                    caches[b].dsa_v_scale[dsa_idx].as_mut_f32_ptr(),
                                    tbi, dsa_q_dim, hd, s0 as i32,
                                );
                            } else {
                                launch_nemo_kv_write_from_qkv_bf16(
                                    qkv_b,
                                    caches[b].dsa_k[dsa_idx].as_mut_ptr(),
                                    caches[b].dsa_v[dsa_idx].as_mut_ptr(),
                                    tbi, dsa_q_dim, hd, s0 as i32,
                                );
                            }
                            if caches[b].idx_fp8 {
                                let raw_b = ws.dsa_idx_k_raw.as_u8_ptr().add(off * (idx_d as usize) * 2) as *const std::ffi::c_void;
                                launch_nemo_idx_k_layernorm_write_fp8(
                                    raw_b, a.idx_k_norm_w.as_ptr(), a.idx_k_norm_b.as_ptr(),
                                    caches[b].dsa_idx_k[dsa_idx].as_mut_u8_ptr(),
                                    caches[b].dsa_idx_k_scale[dsa_idx].as_mut_f32_ptr(),
                                    tbi, s0 as i32, cfg.dsa.norm_eps,
                                );
                            } else {
                                let idx_k_b = ws.dsa_idx_k_norm.as_u8_ptr().add(off * (idx_d as usize) * 2) as *const std::ffi::c_void;
                                launch_nemo_kv_write_bf16(idx_k_b, caches[b].dsa_idx_k[dsa_idx].as_mut_ptr(), tbi, idx_d, s0 as i32);
                            }
                        }
                        let seq_end = s0 + tb;
                        let first_sparse_t = cfg.dsa.topk.saturating_sub(s0).min(tb);
                        let t_sparse = tb - first_sparse_t;
                        let use_fused_fp8_tc = caches[b].idx_fp8 && t_sparse >= 16 && cfg.dsa.n_heads == 4 && cfg.dsa.head_dim == 128;
                        let has_sparse = seq_end > cfg.dsa.topk
                            && t_sparse > 0
                            && (use_fused_fp8_tc || seq_end <= ws.idx_scores_elems);
                        if has_sparse {
                            let w_scale = ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).powf(-0.5);
                            let normed_sp = unsafe {
                                ws.normed.as_u8_ptr().add((off + first_sparse_t) * (d as usize) * 2) as *const std::ffi::c_void
                            };
                            let ts_i = t_sparse as i32;
                            unsafe {
                                launch_nemo_layernorm_affine(
                                    normed_sp, a.idx_q_input_norm_w.as_ptr(), a.idx_q_input_norm_b.as_ptr(),
                                    ws.dsa_idx_q_in.as_mut_ptr(), ts_i, d, cfg.dsa.norm_eps,
                                );
                            }
                            cublas.linear_weight_nt(ts_i, &a.idx_wq_b, ws.dsa_idx_q_in.as_ptr(), ws.dsa_idx_q.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            cublas.linear_bf16_nt(ts_i, idx_h, d, normed_sp, a.idx_weights_proj.as_ptr(), ws.dsa_idx_w.as_mut_ptr(), false)?;
                            if use_fused_fp8_tc {
                                unsafe {
                                    launch_nemo_dsa_indexer_topk_fp8_tc(
                                        ws.dsa_idx_q.as_ptr(),
                                        ws.dsa_idx_w.as_ptr(),
                                        caches[b].dsa_idx_k[dsa_idx].as_u8_ptr(),
                                        caches[b].dsa_idx_k_scale[dsa_idx].as_f32_ptr(),
                                        ws.dsa_topk_ids.as_mut_i32_ptr(),
                                        ws.dequant_scratch.as_mut_ptr(),
                                        ws.dequant_scratch.len_bytes(),
                                        ts_i,
                                        seq_end as i32,
                                        (s0 + first_sparse_t) as i32,
                                        cfg.dsa.topk as i32,
                                        w_scale,
                                    );
                                }
                            } else if !caches[b].idx_fp8 && t_sparse >= 16 && cfg.dsa.n_heads == 4 {
                                let scratch_f32_cap = ws.dequant_scratch.len_bytes() / 4;
                                let l2_cap_sub_t = (16 * 1024 * 1024) / (5 * 4 * seq_end);
                                let max_sub_t = (scratch_f32_cap / (4 * seq_end))
                                    .min(ws.idx_scores_elems / seq_end)
                                    .min(l2_cap_sub_t.max(16))
                                    .max(1)
                                    .min(t_sparse);
                                let mut sub_off = 0usize;
                                while sub_off < t_sparse {
                                    let sub_t = (t_sparse - sub_off).min(max_sub_t);
                                    let q_sub = unsafe { ws.dsa_idx_q.as_u8_ptr().add(sub_off * 4 * (cfg.dsa.head_dim) * 2) as *const std::ffi::c_void };
                                    let w_sub = unsafe { ws.dsa_idx_w.as_u8_ptr().add(sub_off * 4 * 2) as *const std::ffi::c_void };
                                    let tk_sub = unsafe { ws.dsa_topk_ids.as_mut_i32_ptr().add(sub_off * cfg.dsa.topk) };
                                    cublas.linear_bf16_nt(
                                        (sub_t * 4) as i32, seq_end as i32, idx_d,
                                        q_sub, caches[b].dsa_idx_k[dsa_idx].as_ptr(), ws.dequant_scratch.as_mut_ptr(), true,
                                    )?;
                                    unsafe {
                                        launch_nemo_dsa_indexer_reduce_f32(
                                            ws.dequant_scratch.as_f32_ptr(), w_sub, ws.dsa_idx_scores.as_mut_f32_ptr(),
                                            sub_t as i32, seq_end as i32, (s0 + first_sparse_t + sub_off) as i32, w_scale,
                                        );
                                        launch_nemo_dsa_topk_select(
                                            ws.dsa_idx_scores.as_f32_ptr(), tk_sub,
                                            sub_t as i32, (s0 + first_sparse_t + sub_off) as i32, seq_end as i32, cfg.dsa.topk as i32,
                                        );
                                    }
                                    sub_off += sub_t;
                                }
                            } else {
                                let max_sub_t = (ws.idx_scores_elems / seq_end).max(1).min(t_sparse);
                                let mut sub_off = 0usize;
                                while sub_off < t_sparse {
                                    let sub_t = (t_sparse - sub_off).min(max_sub_t);
                                    unsafe {
                                        let q_sub = ws.dsa_idx_q.as_u8_ptr().add(sub_off * cfg.dsa.n_heads * cfg.dsa.head_dim * 2) as *const std::ffi::c_void;
                                        let w_sub = ws.dsa_idx_w.as_u8_ptr().add(sub_off * cfg.dsa.n_heads * 2) as *const std::ffi::c_void;
                                        let tk_sub = ws.dsa_topk_ids.as_mut_i32_ptr().add(sub_off * cfg.dsa.topk);
                                        if caches[b].idx_fp8 {
                                            launch_nemo_dsa_indexer_scores_fp8(
                                                q_sub, w_sub, caches[b].dsa_idx_k[dsa_idx].as_u8_ptr(),
                                                caches[b].dsa_idx_k_scale[dsa_idx].as_f32_ptr(),
                                                ws.dsa_idx_scores.as_mut_f32_ptr(), sub_t as i32, idx_h, idx_d,
                                                (s0 + first_sparse_t + sub_off) as i32, seq_end as i32, w_scale,
                                            );
                                        } else {
                                            launch_nemo_dsa_indexer_scores(
                                                q_sub, w_sub, caches[b].dsa_idx_k[dsa_idx].as_ptr(),
                                                ws.dsa_idx_scores.as_mut_f32_ptr(), sub_t as i32, idx_h, idx_d,
                                                (s0 + first_sparse_t + sub_off) as i32, seq_end as i32, w_scale,
                                            );
                                        }
                                        launch_nemo_dsa_topk_select(
                                            ws.dsa_idx_scores.as_f32_ptr(), tk_sub,
                                            sub_t as i32, (s0 + first_sparse_t + sub_off) as i32, seq_end as i32, cfg.dsa.topk as i32,
                                        );
                                    }
                                    sub_off += sub_t;
                                }
                            }
                        }
                        unsafe {
                            let dense_cnt = if has_sparse { first_sparse_t } else { tb };
                            if dense_cnt > 0 {
                                if caches[b].kv_fp8 {
                                    launch_nemo_dsa_mqa_attn_fp8(
                                        qkv_b,
                                        caches[b].dsa_k[dsa_idx].as_u8_ptr(), caches[b].dsa_v[dsa_idx].as_u8_ptr(),
                                        caches[b].dsa_k_scale[dsa_idx].as_f32_ptr(), caches[b].dsa_v_scale[dsa_idx].as_f32_ptr(),
                                        std::ptr::null(), o_b,
                                        dense_cnt as i32, hq, hd, s0 as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                    );
                                } else {
                                    launch_nemo_dsa_mqa_attn_bf16(
                                        qkv_b, caches[b].dsa_k[dsa_idx].as_ptr(), caches[b].dsa_v[dsa_idx].as_ptr(),
                                        std::ptr::null(), o_b,
                                        dense_cnt as i32, hq, hd, s0 as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                    );
                                }
                            }
                            if has_sparse {
                                let q_sp = (qkv_b as *const u8).add(first_sparse_t * (dsa_q_stride as usize) * 2) as *const std::ffi::c_void;
                                let o_sp = (o_b as *mut u8).add(first_sparse_t * (dsa_q_dim as usize) * 2) as *mut std::ffi::c_void;
                                if caches[b].kv_fp8 {
                                    launch_nemo_dsa_mqa_attn_fp8(
                                        q_sp,
                                        caches[b].dsa_k[dsa_idx].as_u8_ptr(), caches[b].dsa_v[dsa_idx].as_u8_ptr(),
                                        caches[b].dsa_k_scale[dsa_idx].as_f32_ptr(), caches[b].dsa_v_scale[dsa_idx].as_f32_ptr(),
                                        ws.dsa_topk_ids.as_i32_ptr(), o_sp,
                                        t_sparse as i32, hq, hd, (s0 + first_sparse_t) as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                    );
                                } else {
                                    launch_nemo_dsa_mqa_attn_bf16(
                                        q_sp, caches[b].dsa_k[dsa_idx].as_ptr(), caches[b].dsa_v[dsa_idx].as_ptr(),
                                        ws.dsa_topk_ids.as_i32_ptr(), o_sp,
                                        t_sparse as i32, hq, hd, (s0 + first_sparse_t) as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                    );
                                }
                            }
                        }
                    }
                    cublas.linear_weight_nt(ti, &a.wo, ws.dsa_o.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    dsa_idx += 1;
                }

                NemoLayerWeights::DenseFfn(f) => {
                    let hid = cfg.hidden_dim as i32;
                    self.fused_dense_ffn(cublas, f, ws, ti, d, hid, clamp_scale, pre_mxfp8)?;
                }

                NemoLayerWeights::Moe(m) => {
                    let e = cfg.moe.num_experts as i32;
                    let topk = cfg.moe.num_experts_per_tok as i32;
                    let lat = cfg.moe.expert_latent_dim as i32;
                    let e_hid = cfg.moe.expert_hidden_dim as i32;

                    if let Some((act_fp8, act_sc)) = pre_mxfp8 {
                        let (wn, wk, mx_w, mx_s) = self.next_layer_mxfp8_w1(layer_i)
                            .ok_or_else(|| anyhow::anyhow!("pre_mxfp8 set for MoE without MXFP8 shared_w1"))?;
                        let err = unsafe {
                            cublaslt_gemm_mxfp8_nt(ti, wn, wk, act_fp8, act_sc, mx_w, mx_s, ws.ffn_mid.as_mut_ptr(), 0)
                        };
                        if err != 0 {
                            anyhow::bail!("cublaslt_gemm_mxfp8_nt failed on MoE shared_w1 (err={})", err);
                        }
                    } else {
                        cublas.linear_weight_nt(ti, &m.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    self.fused_shared_w2(cublas, &m.shared_w2, ws, ti, e_hid, clamp_scale)?;

                    if !cfg.moe.shortcut_moe_pos1 {
                        unsafe {
                            launch_nemo_wide_read_rmsnorm(
                                ws.streams.as_ptr(), m.shortcut_read_logit.as_ptr(), m.shortcut_pre_norm.as_ptr(),
                                ws.normed_shortcut.as_mut_ptr(), ti, s, d, eps,
                            );
                        }
                    }
                    cublas.linear_bf16_nt(ti, e, d, ws.normed_shortcut.as_ptr(), m.gate.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
                    let bias_f32_ptr = if m.router_biases.len_bytes() == (e as usize) * 4 {
                        m.router_biases.as_f32_ptr()
                    } else {
                        unsafe { launch_nemo_bf16_to_f32(m.router_biases.as_ptr(), ws.router_bias_f32.as_mut_f32_ptr(), e as i64); }
                        ws.router_bias_f32.as_f32_ptr()
                    };
                    unsafe {
                        launch_nemo_sigmoid_bias_topk(
                            ws.router_logits.as_f32_ptr(), bias_f32_ptr,
                            ws.topk_ids.as_mut_i32_ptr(), ws.topk_weights.as_mut_f32_ptr(),
                            ti, e, topk, cfg.moe.routed_scale,
                        );
                    }
                    cublas.linear_weight_nt(ti, &m.routed_down_proj, ws.normed_shortcut.as_ptr(), ws.moe_latent_in.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    let bm_est = if t_tot <= 1024 { 32 } else { 128 };
                    let max_tiles_est = ((e as usize) + (t_tot * (topk as usize)) / bm_est).min(t_tot * (topk as usize)).max(1);
                    let sz_tiles_est = (max_tiles_est * 4 + 255) & !255;
                    let mxf8f4_needed = ((t_tot * (topk as usize) * (e_hid as usize) + 255) & !255)
                        + ((t_tot * (topk as usize) * ((e_hid as usize) / 32) + 255) & !255)
                        + ((t_tot * (lat as usize) + 255) & !255)
                        + ((t_tot * ((lat as usize) / 32) + 255) & !255)
                        + 2 * sz_tiles_est
                        + 256;
                    let use_f32_slot = t_tot <= 1024
                        && t_tot * (topk as usize) * (lat as usize) * 4 <= ws.ffn_mid.len_bytes();
                    let use_mxf8f4 = e == 512
                        && lat == 768
                        && e_hid == 4096
                        && t_tot >= 80
                        && mxf8f4_needed <= ws.dequant_scratch.len_bytes()
                        && t_tot * (topk as usize) * (lat as usize) * 2 <= ws.ffn_mid.len_bytes()
                        && std::env::var("NEMO_MOE_MXF8F4").as_deref() != Ok("0");
                    let mut routed_up_done = false;
                    if use_mxf8f4 {
                        let up_mx = match &m.routed_up_proj {
                            LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => {
                                match (&fw.mx_data, &fw.mx_scale) {
                                    (Some(mx_w), Some(mx_s)) => Some((fw.n, fw.k, mx_w.as_u8_ptr(), mx_s.as_u8_ptr())),
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        let act_fp8_bytes = (t_tot * (lat as usize) + 255) & !255;
                        let act_sc_bytes = (((t_tot + 127) / 128) * 6 * 512 + 255) & !255;
                        let can_fuse_up = up_mx.is_some()
                            && act_fp8_bytes + act_sc_bytes <= ws.dequant_scratch.len_bytes()
                            && Self::use_mxfp8_prefill();
                        let (out_fp8_p, out_sc_p) = if can_fuse_up {
                            let base = ws.dequant_scratch.as_mut_u8_ptr();
                            (base, unsafe { base.add(act_fp8_bytes) })
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        unsafe {
                            launch_nemo_moe_bucket_experts(
                                ws.topk_ids.as_i32_ptr(),
                                ws.moe_expert_counts.as_mut_i32_ptr(),
                                ws.moe_expert_offsets.as_mut_i32_ptr(),
                                ws.moe_sorted_ts.as_mut_i32_ptr(),
                                ti * topk, e,
                            );
                            launch_nemo_mxfp4_moe_prefill_mxf8f4_ex(
                                ws.moe_latent_in.as_ptr(), ws.moe_sorted_ts.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                ws.moe_expert_counts.as_i32_ptr(), ws.moe_expert_offsets.as_i32_ptr(),
                                m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                m.routed_norm.as_ptr(), ws.moe_latent_norm.as_mut_ptr(),
                                out_fp8_p, out_sc_p,
                                ws.ffn_mid.as_mut_ptr(), ws.dequant_scratch.as_mut_ptr(),
                                ti, e, topk, clamp_scale, eps, if self.weights.w2_is_col { 1 } else { 0 },
                                if use_f32_slot { 1 } else { 0 },
                            );
                            if let (true, Some((un, uk, mx_w, mx_s))) = (can_fuse_up, up_mx) {
                                let err = cublaslt_gemm_mxfp8_nt(ti, un, uk, out_fp8_p, out_sc_p, mx_w, mx_s, ws.extra_out.as_mut_ptr(), 0);
                                if err != 0 {
                                    anyhow::bail!("cublaslt_gemm_mxfp8_nt failed on routed_up_proj (err={})", err);
                                }
                                routed_up_done = true;
                            }
                        }
                    } else {
                        // ws.moe_mid is sized for NEMO_MOE_DIRECT_PREFILL_MAX_T (128) tokens;
                        // process in chunks so t_tot > 128 never overflows ws.moe_mid when
                        // use_mxf8f4 == false (e.g. NEMO_MOE_MXF8F4=0 or large scratch pressure).
                        let topk_u = topk as usize;
                        let lat_u = lat as usize;
                        let mut t0 = 0usize;
                        while t0 < t_tot {
                            let chunk_t = (t_tot - t0).min(NEMO_MOE_DIRECT_PREFILL_MAX_T);
                            let cti = chunk_t as i32;
                            unsafe {
                                let topk_ids_p = ws.topk_ids.as_i32_ptr().add(t0 * topk_u);
                                let topk_w_p = ws.topk_weights.as_f32_ptr().add(t0 * topk_u);
                                let lat_in_p = ws.moe_latent_in.as_u8_ptr().add(t0 * lat_u * 2) as *const std::ffi::c_void;
                                let lat_out_p = ws.moe_latent_norm.as_mut_u8_ptr().add(t0 * lat_u * 2) as *mut std::ffi::c_void;
                                launch_nemo_moe_bucket_experts(
                                    topk_ids_p,
                                    ws.moe_expert_counts.as_mut_i32_ptr(),
                                    ws.moe_expert_offsets.as_mut_i32_ptr(),
                                    ws.moe_sorted_ts.as_mut_i32_ptr(),
                                    cti * topk, e,
                                );
                                launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                                    lat_in_p, topk_ids_p,
                                    ws.moe_expert_counts.as_i32_ptr(), ws.moe_expert_offsets.as_i32_ptr(), ws.moe_sorted_ts.as_i32_ptr(),
                                    m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_mid.as_mut_ptr(), cti, topk, e_hid, clamp_scale,
                                );
                                if self.weights.w2_is_col {
                                    launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted(
                                        ws.moe_mid.as_ptr(), topk_ids_p, topk_w_p,
                                        ws.moe_sorted_ts.as_i32_ptr(),
                                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                        lat_out_p, ws.dequant_scratch.as_mut_f32_ptr(),
                                        cti, topk, lat, m.routed_norm.as_ptr(), eps,
                                    );
                                } else {
                                    launch_nemo_mxfp4_moe_w2_unique_k4096(
                                        ws.moe_mid.as_ptr(), topk_ids_p, topk_w_p,
                                        ws.moe_expert_counts.as_i32_ptr(), ws.moe_expert_offsets.as_i32_ptr(), ws.moe_sorted_ts.as_i32_ptr(),
                                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                        lat_out_p, ws.dequant_scratch.as_mut_f32_ptr(),
                                        cti, topk, lat, m.routed_norm.as_ptr(), eps,
                                    );
                                }
                            }
                            t0 += chunk_t;
                        }
                    }
                    if !routed_up_done {
                        cublas.linear_weight_nt(ti, &m.routed_up_proj, ws.moe_latent_norm.as_ptr(), ws.extra_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    has_extra_out = true;
                }
            }

            let (wl, rl) = self.layer_write_conn(layer_i);
            let extra_ptr = if has_extra_out { ws.extra_out.as_ptr() } else { std::ptr::null() };
            if layer_i + 1 < self.weights.layers.len() {
                let (next_r, next_n) = self.layer_read_norm(layer_i + 1);
                let (sc_r, sc_n, sc_out) = if cfg.moe.shortcut_moe_pos1 {
                    if let Some((sr, sn)) = self.layer_shortcut_read_norm(layer_i + 2) {
                        (sr, sn, ws.normed_shortcut.as_mut_ptr())
                    } else {
                        (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
                    }
                } else {
                    (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
                };
                let act_fp8_bytes = (t_tot * (d as usize) + 255) & !255;
                let act_sc_bytes = (((t_tot + 127) / 128) * ((d as usize) / 128) * 512 + 255) & !255;
                let fuse_next_mxfp8 = Self::use_mxfp8_prefill()
                    && !self.dflash_needs_unfused_norm_for_next(ws, layer_i)
                    && t_tot >= 32
                    && (d & 127) == 0
                    && d <= 4096
                    && s == 3
                    && act_fp8_bytes + act_sc_bytes <= ws.dequant_scratch.len_bytes()
                    && self.next_layer_mxfp8_w1(layer_i + 1).is_some();
                if fuse_next_mxfp8 {
                    let base = ws.dequant_scratch.as_mut_u8_ptr();
                    let act_fp8 = base;
                    let act_sc = unsafe { base.add(act_fp8_bytes) };
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm_mxfp8(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl, next_r, next_n, act_fp8, act_sc, sc_r, sc_n, sc_out,
                            ti, s, d, max_forget, eps,
                        );
                    }
                    normed_mxfp8 = Some((act_fp8 as *const u8, act_sc as *const u8));
                } else {
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl, next_r, next_n, ws.normed.as_mut_ptr(), sc_r, sc_n, sc_out,
                            ti, s, d, max_forget, eps,
                        );
                    }
                }
            } else {
                unsafe {
                    launch_nemo_wide_write(
                        ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                        wl, rl, ti, s, d, max_forget,
                    );
                }
            }
            self.record_dflash_tap_post(ws, layer_i, ti, s, d, eps, false);
        }

        for (b, c) in caches.iter_mut().enumerate() {
            c.seq_len += token_slices[b].len();
        }

        let mut logit_slots = Vec::new();
        let d_bytes = (d as usize) * 2;
        for b in 0..n_slots {
            if compute_logits[b] {
                let out_idx = logit_slots.len();
                let last_tok = offsets[b] + token_slices[b].len() - 1;
                let last_stream_off = last_tok * (s as usize) * d_bytes;
                unsafe {
                    let src = ws.streams.as_u8_ptr().add(last_stream_off) as *const std::ffi::c_void;
                    let dst = ws.verify_hidden.as_mut_u8_ptr().add(out_idx * d_bytes) as *mut std::ffi::c_void;
                    launch_nemo_wide_read_rmsnorm(
                        src,
                        self.weights.wide_residual_readout.as_ptr(),
                        self.weights.norm.as_ptr(),
                        dst,
                        1, s, d, eps,
                    );
                }
                logit_slots.push(b);
            }
        }

        let mut results = vec![None; n_slots];
        if !logit_slots.is_empty() {
            let nl = logit_slots.len() as i32;
            cublas.linear_weight_nt(
                nl,
                &self.weights.output,
                ws.verify_hidden.as_ptr(),
                ws.logits.as_mut_ptr(),
                true,
                &ws.dequant_scratch,
            )?;
            unsafe {
                launch_argmax_batched_f32(
                    ws.logits.as_f32_ptr(),
                    ws.argmax_out.as_mut_i32_ptr(),
                    nl,
                    cfg.vocab_size as i32,
                );
            }
            let mut argmax_ids = vec![0i32; logit_slots.len()];
            ws.argmax_out.copy_to_host_slice(&mut argmax_ids)?;
            for (out_idx, &b) in logit_slots.iter().enumerate() {
                results[b] = Some((argmax_ids[out_idx], out_idx));
            }
        }
        Ok(results)
    }

    /// True continuous-batching forward pass across `B` active slots
    /// (`1 <= B <= NEMO_MAX_SLOTS`), each contributing `step_t` tokens
    /// (`1 <= step_t <= NEMO_MAX_VERIFY_T`, `B * step_t <= 32`).
    /// Reads all 72 sublayers' weights ONCE for all `B` sessions together, writes
    /// per-position hidden states into `ws.verify_hidden[0..B*step_t]`, and returns
    /// greedy argmax token IDs `[B * step_t]`.
    pub fn forward_batched_slots(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut NemoSessionCache],
        ws: &NemoWorkspace,
        step_t: usize,
        flat_tokens: &[i32],
        save_gdp_hist: bool,
    ) -> Result<Vec<i32>> {
        self.forward_batched_slots_ex(cublas, caches, ws, step_t, flat_tokens, save_gdp_hist, true)
    }

    /// Aux-stream cuBLAS handle + scratch if the routed MoE branch may run concurrently in decode, else `None`.
    /// The branch must stay off cuBLASLt (one global workspace), hence the check on its projections.
    fn decode_moe_fork_handle<'a>(
        &self, cublas: &CublasHandle, ws: &'a NemoWorkspace, m: i32,
    ) -> Option<&'a (CublasHandle, DeviceBuf)> {
        if !self.weights.config.moe.shortcut_moe_pos1
            || std::env::var("NEMO_DECODE_FORK").as_deref() == Ok("0")
        {
            return None;
        }
        let ok = self.weights.layers.iter().all(|l| match l {
            NemoLayerWeights::Moe(x) => {
                cublas.is_scratch_free(m, &x.routed_down_proj) && cublas.is_scratch_free(m, &x.routed_up_proj)
            }
            _ => true,
        });
        if !ok { return None; }
        let aux = ws.aux_cublas.get_or_init(|| match CublasHandle::new_aux()
            .and_then(|h| Ok((h, DeviceBuf::alloc(8 * 1024 * 1024)?)))
        {
            Ok(a) => Some(a),
            Err(e) => { tracing::warn!("Decode MoE fork disabled: {}", e); None }
        }).as_ref()?;
        aux.0.set_dual_nvfp4_max_m(cublas.get_dual_nvfp4_max_m());
        Some(aux)
    }

    /// Routed (top-k expert) half of a decode MoE layer: `normed_shortcut` -> `extra_out`.
    /// Returns `[gate + down, W1, W2, up]` in ms when `profile` is set.
    fn emit_decode_routed_moe(
        &self, cublas: &CublasHandle, ws: &NemoWorkspace, scratch: &DeviceBuf, m: &NemoMoeLayerWeights, t_tot: usize, profile: bool,
    ) -> Result<[f64; 4]> {
        let cfg = &self.weights.config;
        let ti = t_tot as i32;
        let d = cfg.dim as i32;
        let eps = cfg.norm_eps;
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;
        let mut tm = [0.0f64; 4];
        let p_sync = |p: bool| -> Option<std::time::Instant> {
            if p { let _ = crate::cuda::sync(); Some(std::time::Instant::now()) } else { None }
        };
        let lt0 = p_sync(profile);
        let e = cfg.moe.num_experts as i32;
        let topk = cfg.moe.num_experts_per_tok as i32;
        let lat = cfg.moe.expert_latent_dim as i32;
        let e_hid = cfg.moe.expert_hidden_dim as i32;
        cublas.linear_bf16_nt(ti, e, d, ws.normed_shortcut.as_ptr(), m.gate.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
        let bias_f32_ptr = if m.router_biases.len_bytes() == (e as usize) * 4 {
            m.router_biases.as_f32_ptr()
        } else {
            unsafe { launch_nemo_bf16_to_f32(m.router_biases.as_ptr(), ws.router_bias_f32.as_mut_f32_ptr(), e as i64); }
            ws.router_bias_f32.as_f32_ptr()
        };
        let (min_k, prune_ratio, cum_mass) = nemo_adaptive_topk_params(topk);
        unsafe {
            launch_nemo_sigmoid_bias_topk_pruned(
                ws.router_logits.as_f32_ptr(), bias_f32_ptr,
                ws.topk_ids.as_mut_i32_ptr(), ws.topk_weights.as_mut_f32_ptr(),
                ti, e, topk, cfg.moe.routed_scale,
                min_k, prune_ratio, cum_mass,
            );
        }
        let sparse_w1_bytes = (((t_tot * (topk as usize) * 4 + 255) & !255)
            + t_tot * (topk as usize) * (e_hid as usize) * 4);
        let use_sparse_w1 = m.w1_sign1b.is_some()
            && e == 512
            && lat == 768
            && e_hid == 4096
            && t_tot <= 8
            && sparse_w1_bytes <= scratch.len_bytes();
        let grouped_moe = (use_sparse_w1 || t_tot >= nemo_moe_group_min_t())
            && e == 512
            && lat == 768
            && e_hid == 4096;
        if grouped_moe {
            unsafe {
                launch_nemo_moe_bucket_experts(
                    ws.topk_ids.as_i32_ptr(),
                    ws.moe_expert_counts.as_mut_i32_ptr(),
                    ws.moe_expert_offsets.as_mut_i32_ptr(),
                    ws.moe_sorted_ts.as_mut_i32_ptr(),
                    t_tot as i32 * topk,
                    e,
                );
            }
        }
        cublas.linear_weight_nt(ti, &m.routed_down_proj, ws.normed_shortcut.as_ptr(), ws.moe_latent_in.as_mut_ptr(), false, scratch)?;
        let lt_w1 = if let Some(t0) = lt0 { let _ = crate::cuda::sync(); tm[0] += t0.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };
        unsafe {
            if grouped_moe {
                if let (true, Some(ref w1_s1b)) = (use_sparse_w1, &m.w1_sign1b) {
                    launch_nemo_mxfp4_moe_w1_relu2_sparse_grouped_k768(
                        ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                        ws.moe_expert_counts.as_i32_ptr(),
                        ws.moe_expert_offsets.as_i32_ptr(),
                        ws.moe_sorted_ts.as_i32_ptr(),
                        w1_s1b.as_u8_ptr(),
                        m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                        ws.moe_mid.as_mut_ptr(), scratch.as_mut_ptr(),
                        ti, topk, e_hid, clamp_scale, nemo_w1_screen_thr(),
                    );
                } else {
                    launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                        ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                        ws.moe_expert_counts.as_i32_ptr(),
                        ws.moe_expert_offsets.as_i32_ptr(),
                        ws.moe_sorted_ts.as_i32_ptr(),
                        m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                        ws.moe_mid.as_mut_ptr(), ti, topk, e_hid, clamp_scale,
                    );
                }
                let lt_w2 = if let Some(tw1) = lt_w1 { let _ = crate::cuda::sync(); tm[1] += tw1.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };
                if self.weights.w2_is_col {
                    // 4x-ILP single-token sparse FC2 (D_TILE=256, 128B streaming loads) with expert-sorted CTA order for L2 locality.
                    launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted(
                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                        ws.moe_sorted_ts.as_i32_ptr(),
                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                        ws.moe_latent_norm.as_mut_ptr(), scratch.as_mut_f32_ptr(),
                        ti, topk, lat, m.routed_norm.as_ptr(), eps,
                    );
                } else {
                    launch_nemo_mxfp4_moe_w2_unique_k4096(
                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                        ws.moe_expert_counts.as_i32_ptr(),
                        ws.moe_expert_offsets.as_i32_ptr(),
                        ws.moe_sorted_ts.as_i32_ptr(),
                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                        ws.moe_latent_norm.as_mut_ptr(), scratch.as_mut_f32_ptr(),
                        ti, topk, lat, m.routed_norm.as_ptr(), eps,
                    );
                }
                if let Some(tw2) = lt_w2 { let _ = crate::cuda::sync(); tm[2] += tw2.elapsed().as_secs_f64() * 1000.0; }
            } else {
                launch_nemo_mxfp4_moe_w1_relu2(
                    ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                    m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                    ws.moe_mid.as_mut_ptr(), ti, topk, e_hid, lat, clamp_scale,
                );
                let lt_w2 = if let Some(tw1) = lt_w1 { let _ = crate::cuda::sync(); tm[1] += tw1.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };
                if self.weights.w2_is_col {
                    launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                        ws.moe_latent_norm.as_mut_ptr(), scratch.as_mut_f32_ptr(),
                        ti, topk, lat, m.routed_norm.as_ptr(), eps,
                    );
                } else {
                    launch_nemo_mxfp4_moe_w2_accum(
                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                        ws.moe_latent_norm.as_mut_ptr(), scratch.as_mut_f32_ptr(),
                        ti, topk, lat, e_hid, m.routed_norm.as_ptr(), eps,
                    );
                }
                if e_hid != 4096 {
                    launch_rmsnorm_plain_bf16(
                        ws.moe_latent_norm.as_ptr(), m.routed_norm.as_ptr(),
                        ws.moe_latent_norm.as_mut_ptr(), ti, lat, eps,
                    );
                }
                if let Some(tw2) = lt_w2 { let _ = crate::cuda::sync(); tm[2] += tw2.elapsed().as_secs_f64() * 1000.0; }
            }
        }
        let lt_up = p_sync(profile);
        cublas.linear_weight_nt(ti, &m.routed_up_proj, ws.moe_latent_norm.as_ptr(), ws.extra_out.as_mut_ptr(), false, scratch)?;
        if let Some(tu) = lt_up { let _ = crate::cuda::sync(); tm[3] += tu.elapsed().as_secs_f64() * 1000.0; }
        Ok(tm)
    }

    pub fn forward_batched_slots_ex(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut NemoSessionCache],
        ws: &NemoWorkspace,
        step_t: usize,
        flat_tokens: &[i32],
        save_gdp_hist: bool,
        greedy_only: bool,
    ) -> Result<Vec<i32>> {
        let b_cnt = caches.len();
        let t_tot = b_cnt * step_t;
        if b_cnt == 0
            || b_cnt > NEMO_MAX_SLOTS
            || step_t == 0
            || step_t > NEMO_MAX_VERIFY_T
            || t_tot > 32
            || flat_tokens.len() != t_tot
        {
            bail!(
                "forward_batched_slots: invalid B={} step_t={} tokens={}",
                b_cnt,
                step_t,
                flat_tokens.len()
            );
        }
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let ti = t_tot as i32;
        let bi = b_cnt as i32;
        let sti = step_t as i32;
        let eps = cfg.norm_eps;
        let max_forget = 0.1f32;
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

        // Pre-pack all per-layer device pointer tables into one contiguous host Vec<u64> -> 1 H2D copy!
        // Layout in ws.batch_ptrs (all arrays length b_cnt):
        //   For each gdp_idx in 0..n_gdp (8 arrays per layer):
        //     conv_q, conv_k, conv_v, ssm, conv_q_hist, conv_k_hist, conv_v_hist, ssm_hist
        //   For each dsa_idx in 0..n_dsa (3 arrays per layer):
        //     dsa_k, dsa_v, dsa_idx_k
        let n_gdp = caches[0].gdp_ssm.len();
        let n_dsa = caches[0].dsa_k.len();
        let kv_fp8 = caches[0].kv_fp8;
        let idx_fp8 = caches[0].idx_fp8;
        let mut ptrs_u64: Vec<u64> = Vec::with_capacity((n_gdp * 8 + n_dsa * 6) * b_cnt);
        let mut gdp_base_offs = Vec::with_capacity(n_gdp);
        for gi in 0..n_gdp {
            gdp_base_offs.push(ptrs_u64.len());
            for c in caches.iter() { ptrs_u64.push(c.gdp_conv_q[gi].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.gdp_conv_k[gi].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.gdp_conv_v[gi].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.gdp_ssm[gi].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.gdp_conv_q_hist[gi].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.gdp_conv_k_hist[gi].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.gdp_conv_v_hist[gi].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.gdp_ssm_hist[gi].as_ptr() as u64); }
        }
        let mut dsa_base_offs = Vec::with_capacity(n_dsa);
        for di in 0..n_dsa {
            dsa_base_offs.push(ptrs_u64.len());
            for c in caches.iter() { ptrs_u64.push(c.dsa_k[di].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.dsa_v[di].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.dsa_idx_k[di].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.dsa_k_scale[di].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.dsa_v_scale[di].as_ptr() as u64); }
            for c in caches.iter() { ptrs_u64.push(c.dsa_idx_k_scale[di].as_ptr() as u64); }
        }
        let ptr_bytes = unsafe {
            std::slice::from_raw_parts(ptrs_u64.as_ptr() as *const u8, ptrs_u64.len() * 8)
        };
        ws.batch_ptrs.copy_from_host_async(ptr_bytes)?;

        let seq_starts: Vec<i32> = caches.iter().map(|c| c.seq_len as i32).collect();
        let scores_stride = ws.idx_scores_elems / t_tot;
        let use_topk_flags: Vec<i32> = caches
            .iter()
            .map(|c| {
                let se = c.seq_len + step_t;
                if se > cfg.dsa.topk && se <= scores_stride { 1 } else { 0 }
            })
            .collect();
        let any_topk = use_topk_flags.iter().any(|&f| f != 0);
        ws.batch_seq_starts.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(seq_starts.as_ptr() as *const u8, b_cnt * 4)
        })?;
        ws.batch_use_topk.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(use_topk_flags.as_ptr() as *const u8, b_cnt * 4)
        })?;

        // 1. Upload token IDs -> run all 72 sublayers + LM-head + argmax (with CUDA Graph capture/replay when !any_topk)
        ws.d_token_ids.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(flat_tokens.as_ptr() as *const u8, t_tot * 4)
        })?;

        let emit_batched_body = |profile: bool| -> Result<()> {
            let mut t_gdp_lin = 0.0f64;
            let mut t_gdp_rec = 0.0f64;
            let mut t_dsa = 0.0f64;
            let mut t_dense = 0.0f64;
            let mut t_moe_sh = 0.0f64;
            let mut t_moe_w1 = 0.0f64;
            let mut t_moe_w2 = 0.0f64;
            let mut t_moe_up = 0.0f64;
            let mut t_wide = 0.0f64;
            let p_sync = |p: bool| -> Option<std::time::Instant> {
                if p { let _ = crate::cuda::sync(); Some(std::time::Instant::now()) } else { None }
            };
            unsafe {
                launch_embed_lookup_bf16(
                    ws.d_token_ids.as_i32_ptr(),
                    self.weights.tok_embeddings.as_ptr(),
                    ws.emb.as_mut_ptr(),
                    ti, d,
                );
                launch_nemo_wide_init_from_emb(ws.emb.as_ptr(), ws.streams.as_mut_ptr(), ti, s, d);
            }

            let mut gdp_idx = 0usize;
            let mut dsa_idx = 0usize;
            let h_gdp = cfg.gdp.n_qk_heads as i32;
            let dk = cfg.gdp.qk_head_dim as i32;
            let dv = cfg.gdp.v_head_dim as i32;
            let nh = cfg.gdp.num_householder as i32;
            let hq = cfg.n_heads as i32;
            let hd = cfg.head_dim as i32;
            let attn_scale = (cfg.head_dim as f32).powf(-0.5);
            let pbase = ws.batch_ptrs.as_ptr() as *const *mut std::ffi::c_void;

            // Pre-compute layer 0 wide_read_rmsnorm so all 72 subsequent transitions (including final readout!)
            // use fused wide_write_read_rmsnorm (eliminating 72 ws.streams reads + 72 launches per step!).
            {
                let (r0, n0) = self.layer_read_norm(0);
                unsafe {
                    launch_nemo_wide_read_rmsnorm(
                        ws.streams.as_ptr(), r0, n0, ws.normed.as_mut_ptr(), ti, s, d, eps,
                    );
                }
                if cfg.moe.shortcut_moe_pos1 {
                    if let Some((sr, sn)) = self.layer_shortcut_read_norm(1) {
                        unsafe {
                            launch_nemo_wide_read_rmsnorm(
                                ws.streams.as_ptr(), sr, sn, ws.normed_shortcut.as_mut_ptr(), ti, s, d, eps,
                            );
                        }
                    }
                }
            }

            // The routed MoE of layer j reads only `normed_shortcut`, which is final once layer j-2 is
            // written, so it runs on the aux stream next to layer j-1 and the shared FFN of layer j.
            let aux_cublas = if profile { None } else { self.decode_moe_fork_handle(cublas, ws, ti) };
            let try_fork = |j: usize| -> Result<Option<usize>> {
                let is_moe = |i: usize| matches!(self.weights.layers.get(i), Some(NemoLayerWeights::Moe(_)));
                match (aux_cublas, self.weights.layers.get(j)) {
                    (Some(aux), Some(NemoLayerWeights::Moe(m))) if !is_moe(j - 1) && !is_moe(j + 1) => {
                        crate::cuda::aux_fork(|| self.emit_decode_routed_moe(&aux.0, ws, &aux.1, m, t_tot, false).map(|_| ()))?;
                        Ok(Some(j))
                    }
                    _ => Ok(None),
                }
            };
            let mut forked = try_fork(1)?;

            for (layer_i, layer) in self.weights.layers.iter().enumerate() {
                self.record_dflash_tap_pre(ws, layer_i, ti, s, d);
                let mut has_extra_out = false;
                let lt0 = p_sync(profile);
                match layer {
                    NemoLayerWeights::Gdp(g) => {
                        let q_dim = h_gdp * dk;
                        let k_dim = h_gdp * nh * dk;
                        let v_dim = h_gdp * nh * dv;
                        let o_dim = h_gdp * dv;
                        cublas.linear_weight_nt(ti, &g.w_qkvz, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        let use_fused_db_proj = t_tot <= 32 && (d & 7) == 0;
                        if !use_fused_db_proj {
                            cublas.linear_bf16_nt(ti, h_gdp * (1 + nh), d, ws.normed.as_ptr(), g.w_decay_beta.as_ptr(), ws.gdp_decay_beta_bf16.as_mut_ptr(), false)?;
                        }
                        let lt_rec = if let Some(t0) = lt0 { let _ = crate::cuda::sync(); t_gdp_lin += t0.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };

                        let per_head_onorm = if g.o_norm.len_bytes() == (o_dim as usize) * 2 { 1 } else { 0 };
                        let boff = gdp_base_offs[gdp_idx];
                        unsafe {
                            let cq_p = pbase.add(boff + 0 * b_cnt);
                            let ck_p = pbase.add(boff + 1 * b_cnt);
                            let cv_p = pbase.add(boff + 2 * b_cnt);
                            let ssm_p = pbase.add(boff + 3 * b_cnt) as *const *mut f32;
                            let (hq_p, hk_p, hv_p, hs_p) = if save_gdp_hist {
                                (
                                    pbase.add(boff + 4 * b_cnt),
                                    pbase.add(boff + 5 * b_cnt),
                                    pbase.add(boff + 6 * b_cnt),
                                    pbase.add(boff + 7 * b_cnt) as *const *mut f32,
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null())
                            };
                            launch_nemo_split_qkvz_conv1d_silu_batched(
                                ws.gdp_qkvz.as_ptr(),
                                ws.gdp_q.as_mut_ptr(), ws.gdp_k.as_mut_ptr(),
                                ws.gdp_v.as_mut_ptr(), std::ptr::null_mut(),
                                cq_p, ck_p, cv_p, hq_p, hk_p, hv_p,
                                g.q_conv1d.as_ptr(), g.k_conv1d.as_ptr(), g.v_conv1d.as_ptr(),
                                bi, sti, q_dim, k_dim, v_dim, o_dim,
                            );
                            if use_fused_db_proj {
                                launch_nemo_gdp_decay_beta_proj_fused(
                                    ws.normed.as_ptr(), g.w_decay_beta.as_ptr(), g.a_log.as_ptr(), g.dt_bias.as_ptr(),
                                    ws.gdp_g_f32.as_mut_f32_ptr(), ws.gdp_beta_f32.as_mut_f32_ptr(),
                                    ti, h_gdp, nh, d,
                                );
                            } else {
                                launch_nemo_gdp_decay_beta_fused(
                                    ws.gdp_decay_beta_bf16.as_ptr(), g.a_log.as_ptr(), g.dt_bias.as_ptr(),
                                    ws.gdp_g_f32.as_mut_f32_ptr(), ws.gdp_beta_f32.as_mut_f32_ptr(),
                                    ti, h_gdp, nh,
                                );
                            }
                            launch_nemo_gdp_recurrent_batched(
                                ws.gdp_q.as_ptr(), ws.gdp_k.as_ptr(), ws.gdp_v.as_ptr(),
                                ws.gdp_g_f32.as_f32_ptr(), ws.gdp_beta_f32.as_f32_ptr(),
                                ssm_p, hs_p, ws.gdp_o.as_mut_ptr(), bi, sti, h_gdp, nh,
                            );
                            launch_nemo_rmsnorm_gated_strided(
                                ws.gdp_o.as_ptr(), ws.gdp_qkvz.as_ptr(), g.o_norm.as_ptr(),
                                ws.gdp_o_normed.as_mut_ptr(), ti, h_gdp, dv,
                                q_dim + k_dim + v_dim + o_dim, q_dim + k_dim + v_dim, per_head_onorm, eps,
                            );
                        }
                        let lt_wo = if let Some(tr) = lt_rec { let _ = crate::cuda::sync(); t_gdp_rec += tr.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };
                        cublas.linear_weight_nt(ti, &g.wo, ws.gdp_o_normed.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        if let Some(tw) = lt_wo { let _ = crate::cuda::sync(); t_gdp_lin += tw.elapsed().as_secs_f64() * 1000.0; }
                        gdp_idx += 1;
                    }

                    NemoLayerWeights::Dsa(a) => {
                        let dsa_q_dim = hq * hd;
                        let dsa_q_stride = dsa_q_dim + 2 * hd;
                        cublas.linear_weight_nt(ti, &a.w_qkv, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;

                        let doff = dsa_base_offs[dsa_idx];
                        let idx_h = cfg.dsa.n_heads as i32;
                        let idx_d = cfg.dsa.head_dim as i32;
                        cublas.linear_bf16_nt(ti, idx_d, d, ws.normed.as_ptr(), a.idx_wk.as_ptr(), ws.dsa_idx_k_raw.as_mut_ptr(), false)?;
                        unsafe {
                            let dk_p = pbase.add(doff + 0 * b_cnt);
                            let dv_p = pbase.add(doff + 1 * b_cnt);
                            let di_p = pbase.add(doff + 2 * b_cnt);
                            if kv_fp8 {
                                let dks_p = pbase.add(doff + 3 * b_cnt) as *const *mut f32;
                                let dvs_p = pbase.add(doff + 4 * b_cnt) as *const *mut f32;
                                launch_nemo_kv_write_from_qkv_batched_fp8(
                                    ws.gdp_qkvz.as_ptr(), dk_p as *const *mut u8, dv_p as *const *mut u8,
                                    dks_p, dvs_p, ws.batch_seq_starts.as_i32_ptr(), bi, sti, dsa_q_dim, hd,
                                );
                            } else {
                                launch_nemo_kv_write_from_qkv_batched_bf16(
                                    ws.gdp_qkvz.as_ptr(), dk_p, dv_p,
                                    ws.batch_seq_starts.as_i32_ptr(), bi, sti, dsa_q_dim, hd,
                                );
                            }
                            if idx_fp8 {
                                let dis_p = pbase.add(doff + 5 * b_cnt) as *const *mut f32;
                                launch_nemo_idx_k_layernorm_write_batched_fp8(
                                    ws.dsa_idx_k_raw.as_ptr(), a.idx_k_norm_w.as_ptr(), a.idx_k_norm_b.as_ptr(),
                                    di_p as *const *mut u8, dis_p, ws.batch_seq_starts.as_i32_ptr(),
                                    bi, sti, cfg.dsa.norm_eps,
                                );
                            } else {
                                launch_nemo_layernorm_affine(
                                    ws.dsa_idx_k_raw.as_ptr(), a.idx_k_norm_w.as_ptr(), a.idx_k_norm_b.as_ptr(),
                                    ws.dsa_idx_k_norm.as_mut_ptr(), ti, idx_d, cfg.dsa.norm_eps,
                                );
                                launch_nemo_kv_write_batched_bf16(ws.dsa_idx_k_norm.as_ptr(), di_p, ws.batch_seq_starts.as_i32_ptr(), bi, sti, idx_d);
                            }
                        }
                        let topk_ptr = if any_topk {
                            let w_scale = ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).powf(-0.5);
                            unsafe {
                                launch_nemo_layernorm_affine(
                                    ws.normed.as_ptr(), a.idx_q_input_norm_w.as_ptr(), a.idx_q_input_norm_b.as_ptr(),
                                    ws.dsa_idx_q_in.as_mut_ptr(), ti, d, cfg.dsa.norm_eps,
                                );
                            }
                            cublas.linear_weight_nt(ti, &a.idx_wq_b, ws.dsa_idx_q_in.as_ptr(), ws.dsa_idx_q.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            cublas.linear_bf16_nt(ti, idx_h, d, ws.normed.as_ptr(), a.idx_weights_proj.as_ptr(), ws.dsa_idx_w.as_mut_ptr(), false)?;
                            unsafe {
                                if idx_fp8 {
                                    let di_p = pbase.add(doff + 2 * b_cnt) as *const *const u8;
                                    let dis_p = pbase.add(doff + 5 * b_cnt) as *const *const f32;
                                    launch_nemo_dsa_indexer_scores_batched_fp8(
                                        ws.dsa_idx_q.as_ptr(),
                                        ws.dsa_idx_w.as_ptr(),
                                        di_p,
                                        dis_p,
                                        ws.batch_seq_starts.as_i32_ptr(),
                                        ws.batch_use_topk.as_i32_ptr(),
                                        ws.dsa_idx_scores.as_mut_f32_ptr(),
                                        bi,
                                        sti,
                                        idx_h,
                                        idx_d,
                                        scores_stride as i32,
                                        w_scale,
                                    );
                                } else {
                                    let di_p = pbase.add(doff + 2 * b_cnt) as *const *const std::ffi::c_void;
                                    launch_nemo_dsa_indexer_scores_batched(
                                        ws.dsa_idx_q.as_ptr(),
                                        ws.dsa_idx_w.as_ptr(),
                                        di_p,
                                        ws.batch_seq_starts.as_i32_ptr(),
                                        ws.batch_use_topk.as_i32_ptr(),
                                        ws.dsa_idx_scores.as_mut_f32_ptr(),
                                        bi,
                                        sti,
                                        idx_h,
                                        idx_d,
                                        scores_stride as i32,
                                        w_scale,
                                    );
                                }
                                launch_nemo_dsa_topk_select_batched(
                                    ws.dsa_idx_scores.as_f32_ptr(),
                                    ws.batch_seq_starts.as_i32_ptr(),
                                    ws.batch_use_topk.as_i32_ptr(),
                                    ws.dsa_topk_ids.as_mut_i32_ptr(),
                                    bi,
                                    sti,
                                    scores_stride as i32,
                                    cfg.dsa.topk as i32,
                                    ws.dsa_q.as_mut_ptr(),
                                    ws.dsa_q.len_bytes(),
                                );
                            }
                            ws.dsa_topk_ids.as_i32_ptr()
                        } else {
                            std::ptr::null()
                        };
                        unsafe {
                            if kv_fp8 {
                                let dk_p = pbase.add(doff + 0 * b_cnt) as *const *const u8;
                                let dv_p = pbase.add(doff + 1 * b_cnt) as *const *const u8;
                                let dks_p = pbase.add(doff + 3 * b_cnt) as *const *const f32;
                                let dvs_p = pbase.add(doff + 4 * b_cnt) as *const *const f32;
                                launch_nemo_dsa_mqa_attn_batched_fp8(
                                    ws.gdp_qkvz.as_ptr(), dk_p, dv_p, dks_p, dvs_p,
                                    ws.batch_seq_starts.as_i32_ptr(), topk_ptr, ws.batch_use_topk.as_i32_ptr(),
                                    ws.dsa_o.as_mut_ptr(), bi, sti, hq, hd, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                    ws.dsa_q.as_mut_ptr(), ws.dsa_q.len_bytes(),
                                );
                            } else {
                                let dk_p = pbase.add(doff + 0 * b_cnt) as *const *const std::ffi::c_void;
                                let dv_p = pbase.add(doff + 1 * b_cnt) as *const *const std::ffi::c_void;
                                launch_nemo_dsa_mqa_attn_batched_bf16(
                                    ws.gdp_qkvz.as_ptr(), dk_p, dv_p,
                                    ws.batch_seq_starts.as_i32_ptr(), topk_ptr, ws.batch_use_topk.as_i32_ptr(),
                                    ws.dsa_o.as_mut_ptr(), bi, sti, hq, hd, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                );
                            }
                        }
                        cublas.linear_weight_nt(ti, &a.wo, ws.dsa_o.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        if let Some(t0) = lt0 { let _ = crate::cuda::sync(); t_dsa += t0.elapsed().as_secs_f64() * 1000.0; }
                        dsa_idx += 1;
                    }

                    NemoLayerWeights::DenseFfn(f) => {
                        let hid = cfg.hidden_dim as i32;
                        if !cublas.linear_weight_clamped_relu2_nt(ti, &f.w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), clamp_scale, &ws.dequant_scratch)? {
                            unsafe {
                                launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t_tot as i64) * (hid as i64), clamp_scale);
                            }
                        }
                        if t_tot <= 4 {
                            if let Some(ref wc) = f.w2_col {
                                unsafe {
                                    launch_nemo_nvfp4_col_sparse_w2(
                                        ws.ffn_mid.as_ptr(), wc.w_col.as_u8_ptr(), wc.s_col.as_u8_ptr(), wc.k_scale.as_f32_ptr(),
                                        ws.sub_out.as_mut_ptr(), ti, wc.n, wc.k,
                                    );
                                }
                            } else {
                                cublas.linear_weight_nt(ti, &f.w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            }
                        } else {
                            cublas.linear_weight_nt(ti, &f.w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        }
                        if let Some(t0) = lt0 { let _ = crate::cuda::sync(); t_dense += t0.elapsed().as_secs_f64() * 1000.0; }
                    }

                    NemoLayerWeights::Moe(m) => {
                        let e_hid = cfg.moe.expert_hidden_dim as i32;
                        if !cublas.linear_weight_clamped_relu2_nt(ti, &m.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), clamp_scale, &ws.dequant_scratch)? {
                            unsafe {
                                launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t_tot as i64) * (e_hid as i64), clamp_scale);
                            }
                        }
                        if t_tot <= 4 {
                            if let Some(ref wc) = m.shared_w2_col {
                                unsafe {
                                    launch_nemo_nvfp4_col_sparse_w2(
                                        ws.ffn_mid.as_ptr(), wc.w_col.as_u8_ptr(), wc.s_col.as_u8_ptr(), wc.k_scale.as_f32_ptr(),
                                        ws.sub_out.as_mut_ptr(), ti, wc.n, wc.k,
                                    );
                                }
                            } else {
                                cublas.linear_weight_nt(ti, &m.shared_w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            }
                        } else {
                            cublas.linear_weight_nt(ti, &m.shared_w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        }

                        if !cfg.moe.shortcut_moe_pos1 {
                            unsafe {
                                launch_nemo_wide_read_rmsnorm(
                                    ws.streams.as_ptr(), m.shortcut_read_logit.as_ptr(), m.shortcut_pre_norm.as_ptr(),
                                    ws.normed_shortcut.as_mut_ptr(), ti, s, d, eps,
                                );
                            }
                        }
                        if let Some(t0) = lt0 { let _ = crate::cuda::sync(); t_moe_sh += t0.elapsed().as_secs_f64() * 1000.0; }
                        if forked == Some(layer_i) {
                            crate::cuda::aux_join()?;
                            forked = None;
                        } else {
                            let tm = self.emit_decode_routed_moe(cublas, ws, &ws.dequant_scratch, m, t_tot, profile)?;
                            t_moe_sh += tm[0]; t_moe_w1 += tm[1]; t_moe_w2 += tm[2]; t_moe_up += tm[3];
                        }
                        has_extra_out = true;
                    }
                }

                // Fused wide_write (layer_i) + wide_read_rmsnorm (layer_i + 1 or final readout!)
                let lt_wide = p_sync(profile);
                let (wl, rl) = self.layer_write_conn(layer_i);
                let extra_ptr = if has_extra_out { ws.extra_out.as_ptr() } else { std::ptr::null() };
                if layer_i + 1 < self.weights.layers.len() {
                    let (next_r, next_n) = self.layer_read_norm(layer_i + 1);
                    let (sc_r, sc_n, sc_out) = if cfg.moe.shortcut_moe_pos1 {
                        if let Some((sr, sn)) = self.layer_shortcut_read_norm(layer_i + 2) {
                            (sr, sn, ws.normed_shortcut.as_mut_ptr())
                        } else {
                            (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
                        }
                    } else {
                        (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
                    };
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl, next_r, next_n, ws.normed.as_mut_ptr(), sc_r, sc_n, sc_out,
                            ti, s, d, max_forget, eps,
                        );
                    }
                } else {
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl,
                            self.weights.wide_residual_readout.as_ptr(), self.weights.norm.as_ptr(),
                            ws.verify_hidden.as_mut_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                            ti, s, d, max_forget, eps,
                        );
                    }
                }
                if forked.is_none() { forked = try_fork(layer_i + 2)?; }
                self.record_dflash_tap_post(ws, layer_i, ti, s, d, eps, true);
                if let Some(tw) = lt_wide { let _ = crate::cuda::sync(); t_wide += tw.elapsed().as_secs_f64() * 1000.0; }
            }

            // 3. Batched Q2/BF16 LM-head + batched argmax (verify_hidden already computed by final fused wide_write_read_rmsnorm!)
            let lt_lm = p_sync(profile);
            if greedy_only {
                cublas.linear_lmhead_argmax_nt(
                    ti,
                    &self.weights.output,
                    ws.verify_hidden.as_ptr(),
                    ws.argmax_out.as_mut_i32_ptr(),
                    ws.logits.as_mut_ptr(),
                    &ws.dequant_scratch,
                )?;
            } else {
                cublas.linear_lmhead_topk20_nt(
                    ti,
                    &self.weights.output,
                    ws.verify_hidden.as_ptr(),
                    ws.sample_ids.as_mut_i32_ptr(),
                    ws.sample_vals.as_mut_f32_ptr(),
                    ws.argmax_out.as_mut_i32_ptr(),
                    ws.logits.as_mut_ptr(),
                    &ws.dequant_scratch,
                )?;
            }
            if let Some(tl) = lt_lm {
                let _ = crate::cuda::sync();
                let t_lm = tl.elapsed().as_secs_f64() * 1000.0;
                let tot = t_gdp_lin + t_gdp_rec + t_dsa + t_dense + t_moe_sh + t_moe_w1 + t_moe_w2 + t_moe_up + t_wide + t_lm;
                eprintln!(
                    "[NEMO_DEC_PROF B={} step={} T={}] tot={:.2}ms | gdp_lin={:.2} gdp_rec={:.2} dsa={:.2} dense={:.2} moe_sh={:.2} moe_w1={:.2} moe_w2={:.2} moe_up={:.2} wide={:.2} lm={:.2}",
                    b_cnt, step_t, t_tot, tot, t_gdp_lin, t_gdp_rec, t_dsa, t_dense, t_moe_sh, t_moe_w1, t_moe_w2, t_moe_up, t_wide, t_lm
                );
            }
            Ok(())
        };

        let profile_dec = std::env::var("NEMO_PROFILE").as_deref() == Ok("1");
        let use_graph = !profile_dec
            && step_t <= NEMO_MAX_VERIFY_T
            && std::env::var("NEMO_NO_GRAPH").as_deref() != Ok("1");
        if use_graph {
            let key = (b_cnt, step_t, save_gdp_hist, kv_fp8, any_topk, greedy_only);
            let mut graphs = ws.decode_graphs.borrow_mut();
            match graphs.get(&key) {
                Some(Some(g)) => {
                    g.launch()?;
                }
                Some(None) => {
                    // Warmed up once -> capture & launch CUDA Graph!
                    if CudaGraphExec::begin_capture().is_ok() {
                        let body_res = emit_batched_body(false);
                        if body_res.is_ok() {
                            if let Ok(g) = CudaGraphExec::end_capture() {
                                g.launch()?;
                                graphs.insert(key, Some(g));
                            } else {
                                graphs.remove(&key);
                                emit_batched_body(false)?;
                            }
                        } else {
                            let _ = CudaGraphExec::end_capture();
                            body_res?;
                        }
                    } else {
                        emit_batched_body(false)?;
                    }
                }
                None => {
                    emit_batched_body(false)?;
                    graphs.insert(key, None);
                }
            }
        } else {
            emit_batched_body(profile_dec)?;
        }

        for c in caches.iter_mut() {
            c.seq_len += step_t;
        }

        let mut out_ids = vec![0i32; t_tot];
        ws.argmax_out.copy_to_host_slice(&mut out_ids)?;
        Ok(out_ids)
    }

    /// Batched MTP-k drafting across `B` active slots (`1 <= B <= NEMO_MAX_SLOTS`):
    /// runs `mtp_layers.0` once per draft step across all `B` slots simultaneously (`k` calls instead of `B*k`)!
    /// Expects `ws.mtp_h[0..B]` to be pre-loaded with each slot's `last_hidden`.
    pub fn draft_mtp_batched(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut NemoSessionCache],
        ws: &NemoWorkspace,
        start_tokens: &[i32],
        k: usize,
    ) -> Result<Vec<Vec<i32>>> {
        self.draft_mtp_batched_impl(cublas, caches, ws, start_tokens, k, &[])
    }

    /// Draft with per-row context rare-token lists (`rare_lists[b]` exact-rescored even
    /// when the frequency-ordered Q2 screen shortlist is smaller than the full vocab).
    pub fn draft_mtp_batched_rare(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut NemoSessionCache],
        ws: &NemoWorkspace,
        start_tokens: &[i32],
        k: usize,
        rare_lists: &[Vec<i32>],
    ) -> Result<Vec<Vec<i32>>> {
        self.draft_mtp_batched_impl(cublas, caches, ws, start_tokens, k, rare_lists)
    }

    fn draft_mtp_batched_impl(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut NemoSessionCache],
        ws: &NemoWorkspace,
        start_tokens: &[i32],
        k: usize,
        rare_lists: &[Vec<i32>],
    ) -> Result<Vec<Vec<i32>>> {
        let b_cnt = caches.len();
        let Some(mtp) = &self.weights.mtp else {
            return Ok(vec![Vec::new(); b_cnt]);
        };
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let hq = cfg.n_heads as i32;
        let hd = cfg.head_dim as i32;
        let e = cfg.moe.num_experts as i32;
        let topk = cfg.moe.num_experts_per_tok as i32;
        let lat = cfg.moe.expert_latent_dim as i32;
        let e_hid = cfg.moe.expert_hidden_dim as i32;
        let eps = cfg.norm_eps;
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;
        let attn_scale = (cfg.head_dim as f32).powf(-0.5);
        let bi = b_cnt as i32;

        // Upload MTP K/V (+ scale) pointer tables once
        let kv_fp8 = caches[0].kv_fp8;
        let mut ptrs_u64: Vec<u64> = Vec::with_capacity(6 * b_cnt);
        for c in caches.iter() { ptrs_u64.push(c.mtp_k.as_ptr() as u64); }
        for c in caches.iter() { ptrs_u64.push(c.mtp_v.as_ptr() as u64); }
        for c in caches.iter() { ptrs_u64.push(c.mtp_k_scale.as_ptr() as u64); }
        for c in caches.iter() { ptrs_u64.push(c.mtp_v_scale.as_ptr() as u64); }
        let idx_fp8 = caches[0].idx_fp8;
        for c in caches.iter() { ptrs_u64.push(c.mtp_idx_k.as_ptr() as u64); }
        for c in caches.iter() { ptrs_u64.push(c.mtp_idx_k_scale.as_ptr() as u64); }
        ws.batch_ptrs.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(ptrs_u64.as_ptr() as *const u8, ptrs_u64.len() * 8)
        })?;
        let pbase = ws.batch_ptrs.as_ptr() as *const *mut std::ffi::c_void;

        let cur_toks = start_tokens.to_vec();
        let mut drafts: Vec<Vec<i32>> = vec![Vec::with_capacity(k); b_cnt];
        let mut seq_starts = vec![0i32; b_cnt];
        let scores_stride = ws.idx_scores_elems / b_cnt.max(1);

        // Upload context rare-token IDs once per draft call (stable workspace pointers keep
        // CUDA-graph captures valid across steps).
        let mut rare_ids_ptr: *const i32 = std::ptr::null();
        let mut rare_counts_ptr: *const i32 = std::ptr::null();
        let mut rare_max_i32 = 0i32;
        if rare_lists.len() >= b_cnt {
            let max = NEMO_MTP_RARE_MAX;
            let mut ids_host = vec![-1i32; b_cnt * max];
            let mut counts_host = vec![0i32; b_cnt];
            for b in 0..b_cnt {
                let n = rare_lists[b].len().min(max);
                ids_host[b * max..b * max + n].copy_from_slice(&rare_lists[b][..n]);
                counts_host[b] = n as i32;
            }
            // Synchronous: host vectors are local to this block and must outlive the copy.
            ws.mtp_rare_ids.copy_from_host(unsafe {
                std::slice::from_raw_parts(ids_host.as_ptr() as *const u8, ids_host.len() * 4)
            })?;
            ws.mtp_rare_counts.copy_from_host(unsafe {
                std::slice::from_raw_parts(counts_host.as_ptr() as *const u8, counts_host.len() * 4)
            })?;
            rare_ids_ptr = ws.mtp_rare_ids.as_i32_ptr();
            rare_counts_ptr = ws.mtp_rare_counts.as_i32_ptr();
            rare_max_i32 = max as i32;
        }

        let emit_mtp_step = |any_topk: bool, is_first_step: bool| -> Result<()> {
            unsafe {
                launch_embed_lookup_bf16(ws.d_token_ids.as_i32_ptr(), self.weights.tok_embeddings.as_ptr(), ws.emb.as_mut_ptr(), bi, d);
                launch_nemo_mtp_norm_concat_bf16(
                    ws.emb.as_ptr(), ws.mtp_h.as_ptr(), mtp.mtp_norm_e.as_ptr(), mtp.mtp_norm_h.as_ptr(),
                    ws.mtp_cat.as_mut_ptr(), bi, d, eps,
                );
            }
            cublas.linear_weight_nt(bi, &mtp.mtp_linear, ws.mtp_cat.as_ptr(), ws.mtp_h.as_mut_ptr(), false, &ws.dequant_scratch)?;

            unsafe {
                launch_rmsnorm_plain_bf16(ws.mtp_h.as_ptr(), mtp.attn_norm.as_ptr(), ws.normed.as_mut_ptr(), bi, d, eps);
            }
            let mtp_q_dim = hq * hd;
            let mtp_q_stride = mtp_q_dim + 2 * hd;
            cublas.linear_weight_nt(bi, &mtp.w_qkv, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;
            cublas.linear_bf16_nt(bi, cfg.dsa.head_dim as i32, d, ws.normed.as_ptr(), mtp.idx_wk.as_ptr(), ws.dsa_idx_k_raw.as_mut_ptr(), false)?;
            self.write_mtp_idx_k_batched(mtp, ws, b_cnt, idx_fp8);
            // Past `dsa.topk` tokens the layer is trained sparse: attend to the indexer's top-2048 keys only.
            let (topk_ptr, flags_ptr) = if any_topk {
                let (idx_h, idx_d) = (cfg.dsa.n_heads as i32, cfg.dsa.head_dim as i32);
                let w_scale = ((cfg.dsa.n_heads * cfg.dsa.head_dim) as f32).powf(-0.5);
                unsafe {
                    launch_nemo_layernorm_affine(
                        ws.normed.as_ptr(), mtp.idx_q_input_norm_w.as_ptr(), mtp.idx_q_input_norm_b.as_ptr(),
                        ws.dsa_idx_q_in.as_mut_ptr(), bi, d, cfg.dsa.norm_eps,
                    );
                }
                cublas.linear_weight_nt(bi, &mtp.idx_wq_b, ws.dsa_idx_q_in.as_ptr(), ws.dsa_idx_q.as_mut_ptr(), false, &ws.dequant_scratch)?;
                cublas.linear_bf16_nt(bi, idx_h, d, ws.normed.as_ptr(), mtp.idx_weights_proj.as_ptr(), ws.dsa_idx_w.as_mut_ptr(), false)?;
                unsafe {
                    let mi_p = pbase.add(4 * b_cnt);
                    if idx_fp8 {
                        launch_nemo_dsa_indexer_scores_batched_fp8(
                            ws.dsa_idx_q.as_ptr(), ws.dsa_idx_w.as_ptr(),
                            mi_p as *const *const u8, pbase.add(5 * b_cnt) as *const *const f32,
                            ws.batch_seq_starts.as_i32_ptr(), ws.batch_use_topk.as_i32_ptr(), ws.dsa_idx_scores.as_mut_f32_ptr(),
                            bi, 1, idx_h, idx_d, scores_stride as i32, w_scale,
                        );
                    } else {
                        launch_nemo_dsa_indexer_scores_batched(
                            ws.dsa_idx_q.as_ptr(), ws.dsa_idx_w.as_ptr(), mi_p as *const *const std::ffi::c_void,
                            ws.batch_seq_starts.as_i32_ptr(), ws.batch_use_topk.as_i32_ptr(), ws.dsa_idx_scores.as_mut_f32_ptr(),
                            bi, 1, idx_h, idx_d, scores_stride as i32, w_scale,
                        );
                    }
                    launch_nemo_dsa_topk_select_batched(
                        ws.dsa_idx_scores.as_f32_ptr(), ws.batch_seq_starts.as_i32_ptr(), ws.batch_use_topk.as_i32_ptr(),
                        ws.dsa_topk_ids.as_mut_i32_ptr(), bi, 1, scores_stride as i32, cfg.dsa.topk as i32,
                        ws.dsa_q.as_mut_ptr(), ws.dsa_q.len_bytes(),
                    );
                }
                (ws.dsa_topk_ids.as_i32_ptr(), ws.batch_use_topk.as_i32_ptr())
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            unsafe {
                let mk_p = pbase;
                let mv_p = pbase.add(b_cnt);
                if kv_fp8 {
                    let mks_p = pbase.add(2 * b_cnt);
                    let mvs_p = pbase.add(3 * b_cnt);
                    launch_nemo_kv_write_from_qkv_batched_fp8(
                        ws.gdp_qkvz.as_ptr(), mk_p as *const *mut u8, mv_p as *const *mut u8,
                        mks_p as *const *mut f32, mvs_p as *const *mut f32,
                        ws.batch_seq_starts.as_i32_ptr(), bi, 1, mtp_q_dim, hd,
                    );
                    launch_nemo_dsa_mqa_attn_batched_fp8(
                        ws.gdp_qkvz.as_ptr(), mk_p as *const *const u8, mv_p as *const *const u8,
                        mks_p as *const *const f32, mvs_p as *const *const f32,
                        ws.batch_seq_starts.as_i32_ptr(), topk_ptr, flags_ptr,
                        ws.dsa_o.as_mut_ptr(), bi, 1, hq, hd, cfg.dsa.topk as i32, attn_scale, mtp_q_stride,
                                    ws.dsa_q.as_mut_ptr(), ws.dsa_q.len_bytes(),
                    );
                } else {
                    launch_nemo_kv_write_from_qkv_batched_bf16(
                        ws.gdp_qkvz.as_ptr(), mk_p, mv_p, ws.batch_seq_starts.as_i32_ptr(), bi, 1, mtp_q_dim, hd,
                    );
                    launch_nemo_dsa_mqa_attn_batched_bf16(
                        ws.gdp_qkvz.as_ptr(), mk_p as *const *const std::ffi::c_void, mv_p as *const *const std::ffi::c_void,
                        ws.batch_seq_starts.as_i32_ptr(), topk_ptr, flags_ptr,
                        ws.dsa_o.as_mut_ptr(), bi, 1, hq, hd, cfg.dsa.topk as i32, attn_scale, mtp_q_stride,
                    );
                }
            }
            cublas.linear_weight_nt(bi, &mtp.wo, ws.dsa_o.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
            unsafe {
                launch_nemo_add_rmsnorm_bf16(
                    ws.mtp_h.as_ptr(), ws.sub_out.as_ptr(), std::ptr::null(),
                    mtp.ffn_norm.as_ptr(), ws.mtp_h_post.as_mut_ptr(), ws.normed.as_mut_ptr(),
                    bi, d, eps,
                );
            }
            if !cublas.linear_weight_clamped_relu2_nt(bi, &mtp.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), clamp_scale, &ws.dequant_scratch)? {
                unsafe {
                    launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (b_cnt as i64) * (e_hid as i64), clamp_scale);
                }
            }
            cublas.linear_weight_nt(bi, &mtp.shared_w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;

            unsafe {
                launch_rmsnorm_plain_bf16(ws.mtp_h.as_ptr(), mtp.shortcut_pre_norm.as_ptr(), ws.normed_shortcut.as_mut_ptr(), bi, d, eps);
            }
            cublas.linear_bf16_nt(bi, e, d, ws.normed_shortcut.as_ptr(), mtp.gate.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
            let (min_k, prune_ratio, cum_mass) = nemo_adaptive_topk_params(topk);
            unsafe {
                launch_nemo_sigmoid_bias_topk_pruned(
                    ws.router_logits.as_f32_ptr(), mtp.router_biases.as_f32_ptr(),
                    ws.topk_ids.as_mut_i32_ptr(), ws.topk_weights.as_mut_f32_ptr(),
                    bi, e, topk, cfg.moe.routed_scale,
                    min_k, prune_ratio, cum_mass,
                );
            }
            let mtp_sparse_bytes = (((b_cnt * (topk as usize) * 4 + 255) & !255)
                + b_cnt * (topk as usize) * (e_hid as usize) * 4);
            let mtp_use_sparse_w1 = mtp.w1_sign1b.is_some()
                && e == 512
                && lat == 768
                && e_hid == 4096
                && b_cnt <= 32
                && mtp_sparse_bytes <= ws.dequant_scratch.len_bytes();
            let mtp_grouped_moe = (mtp_use_sparse_w1 || b_cnt >= nemo_moe_group_min_t())
                && e == 512
                && lat == 768
                && e_hid == 4096;
            if mtp_grouped_moe {
                unsafe {
                    launch_nemo_moe_bucket_experts(
                        ws.topk_ids.as_i32_ptr(),
                        ws.moe_expert_counts.as_mut_i32_ptr(),
                        ws.moe_expert_offsets.as_mut_i32_ptr(),
                        ws.moe_sorted_ts.as_mut_i32_ptr(),
                        bi * topk,
                        e,
                    );
                }
            }
            cublas.linear_weight_nt(bi, &mtp.routed_down_proj, ws.normed_shortcut.as_ptr(), ws.moe_latent_in.as_mut_ptr(), false, &ws.dequant_scratch)?;
            unsafe {
                if mtp_grouped_moe {
                    if let (true, Some(ref w1_s1b)) = (mtp_use_sparse_w1, &mtp.w1_sign1b) {
                        launch_nemo_mxfp4_moe_w1_relu2_sparse_grouped_k768(
                            ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                            ws.moe_expert_counts.as_i32_ptr(),
                            ws.moe_expert_offsets.as_i32_ptr(),
                            ws.moe_sorted_ts.as_i32_ptr(),
                            w1_s1b.as_u8_ptr(),
                            mtp.experts_w1.data.as_u8_ptr(), mtp.experts_w1.scale_ue8m0.as_u8_ptr(),
                            ws.moe_mid.as_mut_ptr(), ws.dequant_scratch.as_mut_ptr(),
                            bi, topk, e_hid, clamp_scale, nemo_w1_screen_thr(),
                        );
                    } else {
                        launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                            ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                            ws.moe_expert_counts.as_i32_ptr(),
                            ws.moe_expert_offsets.as_i32_ptr(),
                            ws.moe_sorted_ts.as_i32_ptr(),
                            mtp.experts_w1.data.as_u8_ptr(), mtp.experts_w1.scale_ue8m0.as_u8_ptr(),
                            ws.moe_mid.as_mut_ptr(), bi, topk, e_hid, clamp_scale,
                        );
                    }
                    if self.weights.w2_is_col {
                        launch_nemo_mxfp4_moe_w2_col_sparse_k4096_sorted(
                            ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                            ws.moe_sorted_ts.as_i32_ptr(),
                            mtp.experts_w2.data.as_u8_ptr(), mtp.experts_w2.scale_ue8m0.as_u8_ptr(),
                            ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                            bi, topk, lat, mtp.routed_norm.as_ptr(), eps,
                        );
                    } else {
                        launch_nemo_mxfp4_moe_w2_unique_k4096(
                            ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                            ws.moe_expert_counts.as_i32_ptr(),
                            ws.moe_expert_offsets.as_i32_ptr(),
                            ws.moe_sorted_ts.as_i32_ptr(),
                            mtp.experts_w2.data.as_u8_ptr(), mtp.experts_w2.scale_ue8m0.as_u8_ptr(),
                            ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                            bi, topk, lat, mtp.routed_norm.as_ptr(), eps,
                        );
                    }
                } else {
                    launch_nemo_mxfp4_moe_w1_relu2(
                        ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                        mtp.experts_w1.data.as_u8_ptr(), mtp.experts_w1.scale_ue8m0.as_u8_ptr(),
                        ws.moe_mid.as_mut_ptr(), bi, topk, e_hid, lat, clamp_scale,
                    );
                    if self.weights.w2_is_col {
                        launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                            ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                            mtp.experts_w2.data.as_u8_ptr(), mtp.experts_w2.scale_ue8m0.as_u8_ptr(),
                            ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                            bi, topk, lat, mtp.routed_norm.as_ptr(), eps,
                        );
                    } else {
                        launch_nemo_mxfp4_moe_w2_accum(
                            ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                            mtp.experts_w2.data.as_u8_ptr(), mtp.experts_w2.scale_ue8m0.as_u8_ptr(),
                            ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                            bi, topk, lat, e_hid, mtp.routed_norm.as_ptr(), eps,
                        );
                    }
                    if e_hid != 4096 {
                        launch_rmsnorm_plain_bf16(ws.moe_latent_norm.as_ptr(), mtp.routed_norm.as_ptr(), ws.moe_latent_norm.as_mut_ptr(), bi, lat, eps);
                    }
                }
            }
            cublas.linear_weight_nt(bi, &mtp.routed_up_proj, ws.moe_latent_norm.as_ptr(), ws.extra_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
            unsafe {
                launch_nemo_add_rmsnorm_bf16(
                    ws.mtp_h_post.as_ptr(), ws.sub_out.as_ptr(), ws.extra_out.as_ptr(),
                    mtp.mtp_norm.as_ptr(), ws.mtp_h.as_mut_ptr(), ws.normed.as_mut_ptr(),
                    bi, d, eps,
                );
            }
            // Lossless per-step draft-only vocab shortlists (Tekken v15 is frequency-ordered BPE;
            // control/special tokens 0..999 are always included and 0..39 are always rescored in BF16).
            // Reuses the existing 2-bit Q2 table; verification always uses the full 262,144-token head.
            static DRAFT_VOCABS: std::sync::OnceLock<(Option<i32>, Option<i32>)> = std::sync::OnceLock::new();
            let (vocab_first, vocab_later) = *DRAFT_VOCABS.get_or_init(|| {
                let parse_opt = |key: &str| -> Option<Option<i32>> {
                    std::env::var(key)
                        .ok()
                        .and_then(|s| s.parse::<i32>().ok())
                        .map(|v| if v >= 1024 { Some(v) } else { None })
                };
                let legacy = parse_opt("NEMO_MTP_DRAFT_VOCAB");
                let first = parse_opt("NEMO_MTP_DRAFT_VOCAB_FIRST")
                    .or(legacy)
                    .unwrap_or(Some(32768));
                let later = parse_opt("NEMO_MTP_DRAFT_VOCAB_LATER")
                    .or(legacy)
                    .unwrap_or(Some(32768));
                (first, later)
            });
            let draft_vocab = if is_first_step { vocab_first } else { vocab_later };
            cublas.linear_lmhead_argmax_shortlist_rare_nt(
                bi,
                &self.weights.output,
                draft_vocab,
                ws.normed.as_ptr(),
                ws.argmax_out.as_mut_i32_ptr(),
                ws.logits.as_mut_ptr(),
                &ws.dequant_scratch,
                rare_ids_ptr,
                rare_counts_ptr,
                rare_max_i32,
                ws.mtp_conf.as_mut_f32_ptr(),
            )?;
            Ok(())
        };

        // Optional per-token draft-confidence early stop (B=1 only): stop drafting once the
        // cumulative draft top-1 probability over drafted tokens falls below tau, avoiding
        // a verify pass over unlikely tail drafts. Disabled when tau <= 0.
        static CONF_TAU: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
            std::env::var("NEMO_MTP_CONF_TAU")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(0.5)
                .max(0.0)
        });
        static TRACE_MTP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("NEMO_TRACE_MTP").as_deref() == Ok("1")
        });
        static USE_GRAPH: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("NEMO_NO_GRAPH").as_deref() != Ok("1")
        });
        let conf_tau = *CONF_TAU;
        let trace_mtp = *TRACE_MTP;
        // Serve path always supplies per-row rare lists (possibly empty per slot); raw
        // microbench/generate callers pass &[] so they stay at fixed requested depth.
        let can_conf = b_cnt == 1 && rare_lists.len() >= b_cnt && (conf_tau > 0.0 || trace_mtp);
        let mut cum_conf = 1.0f32;
        let mut done_steps = k;

        let use_graph = *USE_GRAPH;
        ws.d_token_ids.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(cur_toks.as_ptr() as *const u8, b_cnt * 4)
        })?;
        for step in 0..k {
            let is_first_step = step == 0;
            for b in 0..b_cnt {
                seq_starts[b] = (caches[b].mtp_seq_len + step).min(caches[b].max_ctx - 1) as i32;
            }
            ws.batch_seq_starts.copy_from_host_async(unsafe {
                std::slice::from_raw_parts(seq_starts.as_ptr() as *const u8, b_cnt * 4)
            })?;
            let topk_flags: Vec<i32> = seq_starts
                .iter()
                .map(|&p| (p as usize + 1 > cfg.dsa.topk && p as usize + 1 <= scores_stride) as i32)
                .collect();
            let any_topk = topk_flags.iter().any(|&f| f != 0);
            if any_topk {
                ws.batch_use_topk.copy_from_host_async(unsafe {
                    std::slice::from_raw_parts(topk_flags.as_ptr() as *const u8, b_cnt * 4)
                })?;
            }
            if use_graph {
                let key = (b_cnt, kv_fp8, any_topk, is_first_step);
                let mut graphs = ws.mtp_graphs.borrow_mut();
                match graphs.get(&key) {
                    Some(Some(g)) => {
                        g.launch()?;
                    }
                    Some(None) => {
                        if CudaGraphExec::begin_capture().is_ok() {
                            let step_res = emit_mtp_step(any_topk, is_first_step);
                            if step_res.is_ok() {
                                if let Ok(g) = CudaGraphExec::end_capture() {
                                    g.launch()?;
                                    graphs.insert(key, Some(g));
                                } else {
                                    graphs.remove(&key);
                                    emit_mtp_step(any_topk, is_first_step)?;
                                }
                            } else {
                                let _ = CudaGraphExec::end_capture();
                                step_res?;
                            }
                        } else {
                            emit_mtp_step(any_topk, is_first_step)?;
                        }
                    }
                    None => {
                        emit_mtp_step(any_topk, is_first_step)?;
                        graphs.insert(key, None);
                    }
                }
            } else {
                emit_mtp_step(any_topk, is_first_step)?;
            }
            // Keep drafted tokens on GPU between steps (zero mid-step CPU syncs!)
            ws.mtp_draft_out.copy_from_raw_device_offset(step * b_cnt * 4, ws.argmax_out.as_ptr(), b_cnt * 4)?;
            // The final step has no next-draft decision; skip its D2H confidence sync unless tracing.
            let need_conf = can_conf && (step + 1 < k || trace_mtp);
            if need_conf {
                let mut conf_host = [0.0f32; 1];
                ws.mtp_conf.copy_to_host_slice(&mut conf_host)?;
                let p = conf_host[0];
                cum_conf *= p;
                if trace_mtp {
                    let mut tok_host = [0i32; 1];
                    ws.argmax_out.copy_to_host_slice(&mut tok_host)?;
                    eprintln!(
                        "[NEMO_DRAFT step={} p_top1={:.3} cum={:.3} tok={}]",
                        step, p, cum_conf, tok_host[0]
                    );
                }
                if conf_tau > 0.0 && cum_conf < conf_tau {
                    done_steps = step + 1;
                    if trace_mtp {
                        eprintln!("[NEMO_DRAFT early-stop step={} cum={:.3} < {:.3}]", step, cum_conf, conf_tau);
                    }
                    break;
                }
            }
            if step + 1 < k {
                ws.d_token_ids.copy_from_raw_device(ws.argmax_out.as_ptr(), b_cnt * 4)?;
            }
        }
        let mut all_drafts = vec![0i32; done_steps * b_cnt];
        ws.mtp_draft_out.copy_to_host_slice(&mut all_drafts)?;
        for step in 0..done_steps {
            for b in 0..b_cnt {
                drafts[b].push(all_drafts[step * b_cnt + b]);
            }
        }
        Ok(drafts)
    }

    /// Run `tokens` (`1 <= T <= NEMO_MAX_VERIFY_T`) through all 72 sublayers, computing greedy argmax
    /// AND saving each position's post-norm hidden state into `ws.verify_hidden[0..T]`.
    pub fn forward_verify_batch(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        tokens: &[i32],
    ) -> Result<Vec<i32>> {
        let t = tokens.len();
        if t == 0 || t > NEMO_MAX_VERIFY_T {
            bail!("forward_verify_batch: expected 1..={} tokens, got {}", NEMO_MAX_VERIFY_T, t);
        }
        self.forward_chunk_internal(cublas, cache, ws, tokens, false, true, None)?;
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let eps = cfg.norm_eps;
        unsafe {
            launch_nemo_wide_read_rmsnorm(
                ws.streams.as_ptr(),
                self.weights.wide_residual_readout.as_ptr(),
                self.weights.norm.as_ptr(),
                ws.verify_hidden.as_mut_ptr(),
                t as i32, s, d, eps,
            );
        }
        cublas.linear_weight_nt(
            t as i32,
            &self.weights.output,
            ws.verify_hidden.as_ptr(),
            ws.logits.as_mut_ptr(),
            true,
            &ws.dequant_scratch,
        )?;
        unsafe {
            crate::cuda::launch_argmax_batched_f32(
                ws.logits.as_f32_ptr(),
                ws.argmax_out.as_mut_i32_ptr(),
                t as i32,
                cfg.vocab_size as i32,
            );
        }
        let mut out_ids = vec![0i32; t];
        ws.argmax_out.copy_to_host_slice(&mut out_ids)?;
        Ok(out_ids)
    }

    /// Project the `m` MTP attention inputs in `ws.normed` to K, V and indexer K, and append them
    /// at `cache.mtp_seq_len` (which advances by `m`).
    fn append_mtp_kv(
        &self,
        cublas: &CublasHandle,
        mtp: &NemoMtpWeights,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let (mi, d, hd) = (m as i32, cfg.dim as i32, cfg.head_dim as i32);
        let idx_d = cfg.dsa.head_dim as i32;
        let pos = cache.mtp_seq_len as i32;
        cublas.linear_weight_nt(mi, &mtp.wk, ws.normed.as_ptr(), ws.dsa_k.as_mut_ptr(), false, &ws.dequant_scratch)?;
        cublas.linear_weight_nt(mi, &mtp.wv, ws.normed.as_ptr(), ws.dsa_v.as_mut_ptr(), false, &ws.dequant_scratch)?;
        cublas.linear_bf16_nt(mi, idx_d, d, ws.normed.as_ptr(), mtp.idx_wk.as_ptr(), ws.dsa_idx_k_raw.as_mut_ptr(), false)?;
        unsafe {
            if cache.kv_fp8 {
                launch_nemo_kv_write_fp8(ws.dsa_k.as_ptr(), cache.mtp_k.as_mut_u8_ptr(), cache.mtp_k_scale.as_mut_f32_ptr(), mi, hd, pos);
                launch_nemo_kv_write_fp8(ws.dsa_v.as_ptr(), cache.mtp_v.as_mut_u8_ptr(), cache.mtp_v_scale.as_mut_f32_ptr(), mi, hd, pos);
            } else {
                launch_nemo_kv_write_bf16(ws.dsa_k.as_ptr(), cache.mtp_k.as_mut_ptr(), mi, hd, pos);
                launch_nemo_kv_write_bf16(ws.dsa_v.as_ptr(), cache.mtp_v.as_mut_ptr(), mi, hd, pos);
            }
            if cache.idx_fp8 {
                launch_nemo_idx_k_layernorm_write_fp8(
                    ws.dsa_idx_k_raw.as_ptr(), mtp.idx_k_norm_w.as_ptr(), mtp.idx_k_norm_b.as_ptr(),
                    cache.mtp_idx_k.as_mut_u8_ptr(), cache.mtp_idx_k_scale.as_mut_f32_ptr(), mi, pos, cfg.dsa.norm_eps,
                );
            } else {
                launch_nemo_layernorm_affine(
                    ws.dsa_idx_k_raw.as_ptr(), mtp.idx_k_norm_w.as_ptr(), mtp.idx_k_norm_b.as_ptr(),
                    ws.dsa_idx_k_norm.as_mut_ptr(), mi, idx_d, cfg.dsa.norm_eps,
                );
                launch_nemo_kv_write_bf16(ws.dsa_idx_k_norm.as_ptr(), cache.mtp_idx_k.as_mut_ptr(), mi, idx_d, pos);
            }
        }
        cache.mtp_seq_len += m;
        Ok(())
    }

    /// LayerNorm + batched append of the indexer keys in `ws.dsa_idx_k_raw` (one row per slot).
    /// `ws.batch_ptrs` holds the MTP table: K, V, K scale, V scale, index K, index K scale.
    fn write_mtp_idx_k_batched(&self, mtp: &NemoMtpWeights, ws: &NemoWorkspace, b_cnt: usize, idx_fp8: bool) {
        let cfg = &self.weights.config;
        let bi = b_cnt as i32;
        let idx_d = cfg.dsa.head_dim as i32;
        unsafe {
            let pbase = ws.batch_ptrs.as_ptr() as *const *mut std::ffi::c_void;
            let mi_p = pbase.add(4 * b_cnt);
            if idx_fp8 {
                launch_nemo_idx_k_layernorm_write_batched_fp8(
                    ws.dsa_idx_k_raw.as_ptr(), mtp.idx_k_norm_w.as_ptr(), mtp.idx_k_norm_b.as_ptr(),
                    mi_p as *const *mut u8, pbase.add(5 * b_cnt) as *const *mut f32, ws.batch_seq_starts.as_i32_ptr(),
                    bi, 1, cfg.dsa.norm_eps,
                );
            } else {
                launch_nemo_layernorm_affine(
                    ws.dsa_idx_k_raw.as_ptr(), mtp.idx_k_norm_w.as_ptr(), mtp.idx_k_norm_b.as_ptr(),
                    ws.dsa_idx_k_norm.as_mut_ptr(), bi, idx_d, cfg.dsa.norm_eps,
                );
                launch_nemo_kv_write_batched_bf16(ws.dsa_idx_k_norm.as_ptr(), mi_p, ws.batch_seq_starts.as_i32_ptr(), bi, 1, idx_d);
            }
        }
    }

    /// Populate `cache.mtp_k` and `cache.mtp_v` from the just-completed `forward_chunk`
    /// (`ws.streams[0..m]` paired with `next_tokens[0..m]`) so `mtp_layers.0` attends to
    /// the full prompt history. Costs only 3 tiny projections (<0.2 ms per chunk).
    pub fn prefill_mtp_kv_from_streams(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        next_tokens: &[i32],
    ) -> Result<()> {
        self.prefill_mtp_kv_from_streams_at(cublas, cache, ws, 0, next_tokens)
    }

    pub fn prefill_mtp_kv_from_streams_at(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        stream_offset: usize,
        next_tokens: &[i32],
    ) -> Result<()> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        let m = next_tokens.len();
        if m == 0 || stream_offset + m > ws.max_t || cache.mtp_seq_len + m > cache.max_ctx {
            return Ok(());
        }
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let mi = m as i32;
        let eps = cfg.norm_eps;

        let id_bytes = unsafe {
            std::slice::from_raw_parts(next_tokens.as_ptr() as *const u8, m * 4)
        };
        ws.d_token_ids.copy_from_host_async(id_bytes)?;
        unsafe {
            let streams_src = ws
                .streams
                .as_u8_ptr()
                .add(stream_offset * (s as usize) * (d as usize) * 2)
                as *const std::ffi::c_void;
            // Post-readout hidden states h[stream_offset..stream_offset+m] into ws.sub_out
            launch_nemo_wide_read_rmsnorm(
                streams_src,
                self.weights.wide_residual_readout.as_ptr(),
                self.weights.norm.as_ptr(),
                ws.sub_out.as_mut_ptr(),
                mi, s, d, eps,
            );
            launch_embed_lookup_bf16(ws.d_token_ids.as_i32_ptr(), self.weights.tok_embeddings.as_ptr(), ws.emb.as_mut_ptr(), mi, d);
            launch_nemo_mtp_norm_concat_bf16(
                ws.emb.as_ptr(), ws.sub_out.as_ptr(),
                mtp.mtp_norm_e.as_ptr(), mtp.mtp_norm_h.as_ptr(),
                ws.mtp_cat.as_mut_ptr(), mi, d, eps,
            );
        }
        cublas.linear_weight_nt(mi, &mtp.mtp_linear, ws.mtp_cat.as_ptr(), ws.mtp_h.as_mut_ptr(), false, &ws.dequant_scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.mtp_h.as_ptr(), mtp.attn_norm.as_ptr(), ws.normed.as_mut_ptr(), mi, d, eps);
        }
        self.append_mtp_kv(cublas, mtp, cache, ws, m)
    }

    /// Extract the post-readout RMSNormed hidden state of the last token in the most recent
    /// `forward_chunk` (`chunk_len >= 1`) from `ws.streams` into `dst` (`[dim]` BF16).
    pub fn extract_chunk_last_hidden(
        &self,
        ws: &NemoWorkspace,
        chunk_len: usize,
        dst: &DeviceBuf,
    ) -> Result<()> {
        if chunk_len == 0 || chunk_len > ws.max_t {
            return Ok(());
        }
        self.extract_chunk_last_hidden_at(ws, chunk_len - 1, dst)
    }

    pub fn extract_chunk_last_hidden_at(
        &self,
        ws: &NemoWorkspace,
        token_idx: usize,
        dst: &DeviceBuf,
    ) -> Result<()> {
        if token_idx >= ws.max_t {
            return Ok(());
        }
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let eps = cfg.norm_eps;
        let last_off = token_idx * (s as usize) * (d as usize) * 2;
        unsafe {
            let src = ws.streams.as_u8_ptr().add(last_off) as *const std::ffi::c_void;
            launch_nemo_wide_read_rmsnorm(
                src,
                self.weights.wide_residual_readout.as_ptr(),
                self.weights.norm.as_ptr(),
                dst.as_mut_ptr(),
                1,
                s,
                d,
                eps,
            );
        }
        Ok(())
    }

    /// Append `tokens.len()` MTP KV entries for a single slot after a suffix-speculative verify
    /// step that bypassed `draft_mtp_batched`: `tokens[0]` pairs with `first_hidden` (pre-step
    /// `last_hidden`), and `tokens[1..]` pair with `ws.verify_hidden[verify_hidden_base..]`.
    pub fn prefill_mtp_kv_from_verify_hiddens(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        first_hidden: &DeviceBuf,
        verify_hidden_base: usize,
        tokens: &[i32],
    ) -> Result<()> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        let m = tokens.len();
        if m == 0 || m > ws.max_t || cache.mtp_seq_len + m > cache.max_ctx {
            return Ok(());
        }
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let d_bytes = cfg.dim * 2;
        let mi = m as i32;
        let eps = cfg.norm_eps;

        let id_bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr() as *const u8, m * 4)
        };
        ws.d_token_ids.copy_from_host_async(id_bytes)?;
        unsafe {
            first_hidden.copy_to_raw_device(ws.sub_out.as_mut_ptr(), d_bytes)?;
            if m > 1 {
                let src = ws.verify_hidden.as_u8_ptr().add(verify_hidden_base * d_bytes) as *const std::ffi::c_void;
                ws.sub_out.copy_from_raw_device_offset(d_bytes, src, (m - 1) * d_bytes)?;
            }
            launch_embed_lookup_bf16(ws.d_token_ids.as_i32_ptr(), self.weights.tok_embeddings.as_ptr(), ws.emb.as_mut_ptr(), mi, d);
            launch_nemo_mtp_norm_concat_bf16(
                ws.emb.as_ptr(), ws.sub_out.as_ptr(),
                mtp.mtp_norm_e.as_ptr(), mtp.mtp_norm_h.as_ptr(),
                ws.mtp_cat.as_mut_ptr(), mi, d, eps,
            );
        }
        cublas.linear_weight_nt(mi, &mtp.mtp_linear, ws.mtp_cat.as_ptr(), ws.mtp_h.as_mut_ptr(), false, &ws.dequant_scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.mtp_h.as_ptr(), mtp.attn_norm.as_ptr(), ws.normed.as_mut_ptr(), mi, d, eps);
        }
        self.append_mtp_kv(cublas, mtp, cache, ws, m)
    }

    /// Append a single MTP KV entry `(hidden_bf16, embed(next_token))` at `cache.mtp_seq_len`
    /// and advance `cache.mtp_seq_len += 1`. Used to bridge prefix-cache restores and keep MTP
    /// synchronized during `B >= 3` plain decode.
    pub fn prefill_mtp_kv_one(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        hidden_bf16: &DeviceBuf,
        next_token: i32,
    ) -> Result<()> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        if cache.mtp_seq_len >= cache.max_ctx {
            return Ok(());
        }
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let eps = cfg.norm_eps;
        let id_bytes = next_token.to_ne_bytes();
        ws.d_token_ids.copy_from_host_async(&id_bytes)?;
        unsafe {
            launch_embed_lookup_bf16(
                ws.d_token_ids.as_i32_ptr(),
                self.weights.tok_embeddings.as_ptr(),
                ws.emb.as_mut_ptr(),
                1,
                d,
            );
            launch_rmsnorm_plain_bf16(ws.emb.as_ptr(), mtp.mtp_norm_e.as_ptr(), ws.mtp_e_norm.as_mut_ptr(), 1, d, eps);
            launch_rmsnorm_plain_bf16(hidden_bf16.as_ptr(), mtp.mtp_norm_h.as_ptr(), ws.mtp_h_norm.as_mut_ptr(), 1, d, eps);
            launch_nemo_concat_2x_bf16(ws.mtp_e_norm.as_ptr(), ws.mtp_h_norm.as_ptr(), ws.mtp_cat.as_mut_ptr(), 1, d);
        }
        cublas.linear_weight_nt(1, &mtp.mtp_linear, ws.mtp_cat.as_ptr(), ws.mtp_h.as_mut_ptr(), false, &ws.dequant_scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.mtp_h.as_ptr(), mtp.attn_norm.as_ptr(), ws.normed.as_mut_ptr(), 1, d, eps);
        }
        self.append_mtp_kv(cublas, mtp, cache, ws, 1)
    }

    /// Batched projection-only MTP KV append for `B` active slots in a single pass over
    /// `mtp_linear`, `wk`, `wv`. Keeps MTP KV synchronized during `B >= 3` plain decode
    /// without paying `B` separate weight reads per step.
    pub fn prefill_mtp_kv_batched(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut NemoSessionCache],
        hiddens: &[&DeviceBuf],
        ws: &NemoWorkspace,
        next_tokens: &[i32],
    ) -> Result<()> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(());
        };
        let b_cnt = caches.len();
        if b_cnt == 0 || b_cnt > ws.max_t {
            return Ok(());
        }
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let d_bytes = cfg.dim * 2;
        let hd = cfg.head_dim as i32;
        let bi = b_cnt as i32;
        let eps = cfg.norm_eps;

        let kv_fp8 = caches[0].kv_fp8;
        let mut ptrs_u64: Vec<u64> = Vec::with_capacity(6 * b_cnt);
        let mut seq_starts: Vec<i32> = Vec::with_capacity(b_cnt);
        for c in caches.iter() {
            ptrs_u64.push(c.mtp_k.as_ptr() as u64);
            seq_starts.push(c.mtp_seq_len.min(c.max_ctx - 1) as i32);
        }
        for c in caches.iter() {
            ptrs_u64.push(c.mtp_v.as_ptr() as u64);
        }
        for c in caches.iter() {
            ptrs_u64.push(c.mtp_k_scale.as_ptr() as u64);
        }
        for c in caches.iter() {
            ptrs_u64.push(c.mtp_v_scale.as_ptr() as u64);
        }
        let idx_fp8 = caches[0].idx_fp8;
        for c in caches.iter() {
            ptrs_u64.push(c.mtp_idx_k.as_ptr() as u64);
        }
        for c in caches.iter() {
            ptrs_u64.push(c.mtp_idx_k_scale.as_ptr() as u64);
        }
        ws.batch_ptrs.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(ptrs_u64.as_ptr() as *const u8, ptrs_u64.len() * 8)
        })?;
        ws.batch_seq_starts.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(seq_starts.as_ptr() as *const u8, b_cnt * 4)
        })?;
        ws.d_token_ids.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(next_tokens.as_ptr() as *const u8, b_cnt * 4)
        })?;
        for (b, h) in hiddens.iter().enumerate() {
            unsafe {
                let dst = ws.sub_out.as_mut_u8_ptr().add(b * d_bytes) as *mut std::ffi::c_void;
                h.copy_to_raw_device(dst, d_bytes)?;
            }
        }
        unsafe {
            launch_embed_lookup_bf16(ws.d_token_ids.as_i32_ptr(), self.weights.tok_embeddings.as_ptr(), ws.emb.as_mut_ptr(), bi, d);
            launch_rmsnorm_plain_bf16(ws.emb.as_ptr(), mtp.mtp_norm_e.as_ptr(), ws.mtp_e_norm.as_mut_ptr(), bi, d, eps);
            launch_rmsnorm_plain_bf16(ws.sub_out.as_ptr(), mtp.mtp_norm_h.as_ptr(), ws.mtp_h_norm.as_mut_ptr(), bi, d, eps);
            launch_nemo_concat_2x_bf16(ws.mtp_e_norm.as_ptr(), ws.mtp_h_norm.as_ptr(), ws.mtp_cat.as_mut_ptr(), bi, d);
        }
        cublas.linear_weight_nt(bi, &mtp.mtp_linear, ws.mtp_cat.as_ptr(), ws.mtp_h.as_mut_ptr(), false, &ws.dequant_scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.mtp_h.as_ptr(), mtp.attn_norm.as_ptr(), ws.normed.as_mut_ptr(), bi, d, eps);
        }
        cublas.linear_weight_nt(bi, &mtp.wk, ws.normed.as_ptr(), ws.dsa_k.as_mut_ptr(), false, &ws.dequant_scratch)?;
        cublas.linear_weight_nt(bi, &mtp.wv, ws.normed.as_ptr(), ws.dsa_v.as_mut_ptr(), false, &ws.dequant_scratch)?;
        unsafe {
            let pbase = ws.batch_ptrs.as_ptr() as *const *mut std::ffi::c_void;
            let mk_p = pbase;
            let mv_p = pbase.add(b_cnt);
            if kv_fp8 {
                let mks_p = pbase.add(2 * b_cnt) as *const *mut f32;
                let mvs_p = pbase.add(3 * b_cnt) as *const *mut f32;
                launch_nemo_kv_write_batched_fp8(ws.dsa_k.as_ptr(), mk_p as *const *mut u8, mks_p, ws.batch_seq_starts.as_i32_ptr(), bi, 1, hd);
                launch_nemo_kv_write_batched_fp8(ws.dsa_v.as_ptr(), mv_p as *const *mut u8, mvs_p, ws.batch_seq_starts.as_i32_ptr(), bi, 1, hd);
            } else {
                launch_nemo_kv_write_batched_bf16(ws.dsa_k.as_ptr(), mk_p, ws.batch_seq_starts.as_i32_ptr(), bi, 1, hd);
                launch_nemo_kv_write_batched_bf16(ws.dsa_v.as_ptr(), mv_p, ws.batch_seq_starts.as_i32_ptr(), bi, 1, hd);
            }
        }
        cublas.linear_bf16_nt(bi, cfg.dsa.head_dim as i32, d, ws.normed.as_ptr(), mtp.idx_wk.as_ptr(), ws.dsa_idx_k_raw.as_mut_ptr(), false)?;
        self.write_mtp_idx_k_batched(mtp, ws, b_cnt, idx_fp8);
        for c in caches.iter_mut() {
            if c.mtp_seq_len < c.max_ctx {
                c.mtp_seq_len += 1;
            }
        }
        Ok(())
    }

    /// Draft `k` speculative tokens using native `mtp_layers.0` starting from `(start_token, ws.last_hidden)`.
    pub fn draft_mtp_k(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        start_token: i32,
        k: usize,
    ) -> Result<Vec<i32>> {
        ws.mtp_h.copy_from_raw_device(ws.last_hidden.as_ptr(), self.weights.config.dim * 2)?;
        let k = k.min(cache.max_ctx.saturating_sub(cache.mtp_seq_len));
        let drafts = self.draft_mtp_batched(cublas, &mut [cache], ws, &[start_token], k)?;
        Ok(drafts.into_iter().next().unwrap_or_default())
    }

    /// Copy `ws.verify_hidden[pos]` into `ws.last_hidden` after MTP verify.
    pub fn set_last_hidden_from_verify(&self, ws: &NemoWorkspace, pos: usize) -> Result<()> {
        let d_bytes = self.weights.config.dim * 2;
        let src = unsafe { ws.verify_hidden.as_u8_ptr().add(pos * d_bytes) as *const std::ffi::c_void };
        ws.last_hidden.copy_from_raw_device(src, d_bytes)
    }

    /// Evaluate exact full-vocab prompt logprobs for a single chunk `prompt_ids[off..end]`,
    /// writing `Some(log P(tok[i] | tok[..i]))` into `out[i]` for each scored target in the chunk.
    pub fn eval_prompt_logprobs_chunk(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        prompt_ids: &[i32],
        off: usize,
        end: usize,
        out: &mut [Option<f32>],
    ) -> Result<()> {
        let total = prompt_ids.len();
        let t = end - off;
        if t == 0 {
            return Ok(());
        }
        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let eps = cfg.norm_eps;
        let vocab = cfg.vocab_size as i32;

        let prev_dual_max_m = cublas.get_dual_nvfp4_max_m();
        cublas.set_dual_nvfp4_max_m(0);
        let fwd_res = self.forward_chunk_internal(cublas, cache, ws, &prompt_ids[off..end], false, false, None);
        cublas.set_dual_nvfp4_max_m(prev_dual_max_m);
        fwd_res?;

        // Compute post-readout hidden states for all `t` tokens in this chunk into `ws.sub_out`
        unsafe {
            launch_nemo_wide_read_rmsnorm(
                ws.streams.as_ptr(),
                self.weights.wide_residual_readout.as_ptr(),
                self.weights.norm.as_ptr(),
                ws.sub_out.as_mut_ptr(),
                t as i32, s, d, eps,
            );
        }

        // Score positions in this chunk that have a next token in `prompt_ids`
        let score_cnt = if end == total { t.saturating_sub(1) } else { t };
        let mut local = 0usize;
        while local < score_cnt {
            let m = (score_cnt - local).min(32);
            let h_ptr = unsafe {
                ws.sub_out.as_u8_ptr().add(local * (d as usize) * 2) as *const std::ffi::c_void
            };
            cublas.linear_weight_full_nt(
                m as i32,
                &self.weights.output,
                h_ptr,
                ws.logits.as_mut_ptr(),
                true,
                &ws.dequant_scratch,
            )?;
            let targets = &prompt_ids[off + local + 1..off + local + 1 + m];
            ws.d_token_ids.copy_from_host_async(unsafe {
                std::slice::from_raw_parts(targets.as_ptr() as *const u8, m * 4)
            })?;
            unsafe {
                crate::cuda::launch_logprob_targets_f32(
                    ws.logits.as_f32_ptr(),
                    ws.d_token_ids.as_i32_ptr(),
                    ws.argmax_out.as_mut_f32_ptr(),
                    m as i32,
                    vocab,
                );
            }
            let mut lps = vec![0.0f32; m];
            ws.argmax_out.copy_to_host_slice(&mut lps)?;
            for j in 0..m {
                out[off + local + 1 + j] = Some(lps[j]);
            }
            local += m;
        }
        Ok(())
    }

    /// Exact full-vocab prompt logprobs for NLL / SparkModelBench `fidelity` lane.
    /// Returns `Vec<Option<f32>>` of length `prompt_ids.len()` (`[0] = None`, `[i] = Some(log P(tok[i] | tok[..i]))`).
    #[allow(dead_code)]
    pub fn eval_prompt_logprobs(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        prompt_ids: &[i32],
    ) -> Result<Vec<Option<f32>>> {
        let total = prompt_ids.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        cache.reset()?;
        let mut out: Vec<Option<f32>> = vec![None; total];
        let mut off = 0usize;
        while off < total {
            let end = (off + ws.max_t).min(total);
            self.eval_prompt_logprobs_chunk(cublas, cache, ws, prompt_ids, off, end, &mut out)?;
            off = end;
        }
        Ok(out)
    }

    /// Sample one token per logits row `0..n_rows` of `ws.logits` with per-row temperature / top-p
    /// (GPU top-20 + CPU nucleus sampling, same scheme as the Qwen path).
    /// Rows with `temperature <= 1e-5` return the top-1 token (greedy).
    pub fn sample_logits_rows(
        &self,
        ws: &NemoWorkspace,
        n_rows: usize,
        temps: &[f32],
        top_ps: &[f32],
    ) -> Result<Vec<i32>> {
        self.sample_logits_rows_inner(ws, n_rows, temps, top_ps, false)
    }

    /// Sample from precomputed `ws.sample_ids`/`ws.sample_vals` produced by `linear_lmhead_topk20_nt`
    /// inside `forward_batched_slots_ex` (zero extra GPU kernel when Q2Bf16 fast path is active).
    pub fn sample_precomputed_topk20_rows(
        &self,
        ws: &NemoWorkspace,
        n_rows: usize,
        temps: &[f32],
        top_ps: &[f32],
    ) -> Result<Vec<i32>> {
        let precomputed = matches!(
            &self.weights.output,
            LinearWeight::Q2Bf16 { k, .. } if *k == 3072 && ws.dequant_scratch.len_bytes() >= 320 * 1024
        );
        self.sample_logits_rows_inner(ws, n_rows, temps, top_ps, precomputed)
    }

    fn sample_logits_rows_inner(
        &self,
        ws: &NemoWorkspace,
        n_rows: usize,
        temps: &[f32],
        top_ps: &[f32],
        precomputed_topk20: bool,
    ) -> Result<Vec<i32>> {
        if n_rows == 0 || n_rows > 32 || temps.len() != n_rows || top_ps.len() != n_rows {
            bail!("sample_logits_rows: invalid n_rows={} temps={} top_ps={}", n_rows, temps.len(), top_ps.len());
        }
        if !precomputed_topk20 {
            unsafe {
                crate::cuda::launch_topk20_batched_f32(
                    ws.logits.as_f32_ptr(),
                    ws.sample_ids.as_mut_i32_ptr(),
                    ws.sample_vals.as_mut_f32_ptr(),
                    n_rows as i32,
                    self.weights.config.vocab_size as i32,
                );
            }
        }
        let mut ids = vec![0i32; n_rows * 20];
        let mut vals = vec![0.0f32; n_rows * 20];
        ws.sample_ids.copy_to_host_slice(&mut ids)?;
        ws.sample_vals.copy_to_host_slice(&mut vals)?;
        let mut rng = rand::thread_rng();
        let mut out = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let u: f32 = rand::Rng::gen::<f32>(&mut rng);
            out.push(sample_from_topk20_with_u(
                &ids[row * 20..(row + 1) * 20],
                &vals[row * 20..(row + 1) * 20],
                temps[row],
                top_ps[row],
                u,
            ));
        }
        Ok(out)
    }

    /// Greedy decode helper: returns argmax token ID from `ws.logits`.
    pub fn argmax_last(&self, ws: &NemoWorkspace) -> Result<i32> {
        unsafe {
            launch_argmax_f32(
                ws.logits.as_f32_ptr(),
                ws.argmax_out.as_mut_i32_ptr(),
                self.weights.config.vocab_size as i32,
            );
        }
        let mut out = [0i32; 1];
        ws.argmax_out.copy_to_host_slice(&mut out)?;
        Ok(out[0])
    }
}

/// Pure CPU nucleus sampling over a top-20 `(ids, vals)` slice given a uniform `u` in `[0, 1)`.
/// Returns the greedy top-1 token when `temperature <= 1e-5`.
pub(crate) fn sample_from_topk20_with_u(
    raw_ids: &[i32],
    raw_vals: &[f32],
    temperature: f32,
    top_p: f32,
    u: f32,
) -> i32 {
    let (r_ids, probs, cut) = crate::arch::qwen4::Qwen4Model::build_topk20_dist(
        raw_ids,
        raw_vals,
        temperature,
        top_p,
        0.0,
        None,
        &[],
    );
    if temperature <= 1e-5 || cut <= 1 {
        return r_ids[0];
    }
    let mut r = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
    for i in 0..cut {
        r -= probs[i];
        if r <= 0.0 {
            return r_ids[i];
        }
    }
    r_ids[cut - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nemochonk_config_if_present() {
        let dir = Path::new("/home/einfachllm/models/models");
        if !NemoChonkConfig::is_nemochonk_dir(dir) {
            return;
        }
        let cfg = NemoChonkConfig::from_model_dir(dir).expect("parse params.json");
        assert_eq!(cfg.dim, 3072);
        assert_eq!(cfg.n_layers, 72);
        assert_eq!(cfg.vocab_size, 262_144);
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        assert_eq!(cfg.num_residuals(), 3);
        assert_eq!(cfg.gdp.num_householder, 3);
        assert_eq!(cfg.dsa.topk, 2048);
        assert_eq!(cfg.moe.num_experts, 512);
        assert_eq!(cfg.moe.num_experts_per_tok, 10);
        assert_eq!(cfg.moe.expert_latent_dim, 768);
        assert_eq!(cfg.moe.expert_hidden_dim, 4096);

        let kinds = cfg.layer_kinds().unwrap();
        assert_eq!(kinds.iter().filter(|&&k| k == NemoLayerKind::Gdp).count(), 32);
        assert_eq!(kinds.iter().filter(|&&k| k == NemoLayerKind::Dsa).count(), 8);
        assert_eq!(kinds.iter().filter(|&&k| k == NemoLayerKind::DenseFfn).count(), 4);
        assert_eq!(kinds.iter().filter(|&&k| k == NemoLayerKind::Moe).count(), 28);
    }

    #[test]
    fn test_sample_from_topk20_greedy_ignores_u() {
        let mut ids = [0i32; 20];
        let mut vals = [-10.0f32; 20];
        for i in 0..20 {
            ids[i] = i as i32;
        }
        vals[5] = 4.0;
        vals[6] = 3.9;
        for &u in &[0.0f32, 0.25, 0.5, 0.9999, 1.0, f32::NAN] {
            assert_eq!(sample_from_topk20_with_u(&ids, &vals, 0.0, 0.95, u), 5);
            assert_eq!(sample_from_topk20_with_u(&ids, &vals, 1e-6, 0.95, u), 5);
        }
    }

    #[test]
    fn test_sample_from_topk20_cdf_buckets_and_top_p() {
        let mut ids = [0i32; 20];
        let mut vals = [-100.0f32; 20];
        for i in 0..20 {
            ids[i] = 10 + i as i32;
        }
        // Two equal top logits + one smaller -> with top_p = 0.6 only top 2 survive (0.5 / 0.5)
        vals[0] = 3.0; // id 10
        vals[1] = 3.0; // id 11
        vals[2] = 2.5; // id 12 (excluded by top_p=0.6)

        assert_eq!(sample_from_topk20_with_u(&ids, &vals, 1.0, 0.6, 0.0), 10);
        assert_eq!(sample_from_topk20_with_u(&ids, &vals, 1.0, 0.6, 0.49), 10);
        assert_eq!(sample_from_topk20_with_u(&ids, &vals, 1.0, 0.6, 0.51), 11);
        // Boundary u=1.0 hits rounding fallback and returns cut-1 (id 11), never an excluded token
        assert_eq!(sample_from_topk20_with_u(&ids, &vals, 1.0, 0.6, 1.0), 11);
        assert_eq!(sample_from_topk20_with_u(&ids, &vals, 1.0, 0.6, f32::NAN), 10);
    }

    #[test]
    fn test_sample_from_topk20_empirical_distribution() {
        let mut ids = [0i32; 20];
        let mut vals = [-100.0f32; 20];
        for i in 0..20 {
            ids[i] = i as i32;
        }
        vals[0] = 1.0;
        vals[1] = 0.0; // exp(1) / (exp(1) + 1) ~= 0.73106 at T=1.0

        let n = 1000;
        let mut count0 = 0usize;
        let mut count1 = 0usize;
        for i in 0..n {
            let u = (i as f32 + 0.5) / (n as f32);
            match sample_from_topk20_with_u(&ids, &vals, 1.0, 1.0, u) {
                0 => count0 += 1,
                1 => count1 += 1,
                other => panic!("unexpected token {other}"),
            }
        }
        let expected_p0 = 1.0f32.exp() / (1.0f32.exp() + 1.0);
        let emp_p0 = count0 as f32 / n as f32;
        assert_eq!(count0 + count1, n);
        assert!((emp_p0 - expected_p0).abs() < 0.01, "emp={emp_p0} expected={expected_p0}");
    }

    #[test]
    fn test_dsa_indexer_fp8_tc_overlap() {
        use half::bf16;
        use std::collections::HashSet;

        let cublas = CublasHandle::new().expect("cublas init");
        let full = std::env::var("NEMO_TEST_IDX_FULL").as_deref() == Ok("1");
        let depths: &[usize] = if full {
            &[8192, 65536, 262144, 1_048_576]
        } else {
            &[8192]
        };
        let t_q = 64usize;
        let k_top = 2048usize;
        let d = 128usize;
        let h = 4usize;
        let w_scale = ((h * d) as f32).powf(-0.5);

        // Deterministic pseudo-random normal-ish BF16 generator
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next_f32 = || -> f32 {
            let mut s = 0.0f32;
            for _ in 0..4 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((rng >> 40) as f32) * (1.0 / 16777216.0) - 0.5;
                s += u;
            }
            s * 1.5
        };

        let mut q_host = vec![bf16::ZERO; t_q * h * d];
        for v in &mut q_host {
            *v = bf16::from_f32(next_f32());
        }
        let mut w_host = vec![bf16::ZERO; t_q * h];
        for v in &mut w_host {
            *v = bf16::from_f32(next_f32().abs() + 0.1);
        }
        let mut ln_w = vec![bf16::from_f32(1.0); d];
        let mut ln_b = vec![bf16::from_f32(0.0); d];
        for i in 0..d {
            ln_w[i] = bf16::from_f32(0.8 + 0.4 * ((i % 7) as f32 / 6.0));
            ln_b[i] = bf16::from_f32(0.05 * (((i % 5) as f32) - 2.0));
        }

        let d_q = DeviceBuf::alloc(t_q * h * d * 2).unwrap();
        let d_w = DeviceBuf::alloc(t_q * h * 2).unwrap();
        let d_ln_w = DeviceBuf::alloc(d * 2).unwrap();
        let d_ln_b = DeviceBuf::alloc(d * 2).unwrap();
        d_q.copy_from_host(unsafe { std::slice::from_raw_parts(q_host.as_ptr() as *const u8, q_host.len() * 2) }).unwrap();
        d_w.copy_from_host(unsafe { std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 2) }).unwrap();
        d_ln_w.copy_from_host(unsafe { std::slice::from_raw_parts(ln_w.as_ptr() as *const u8, d * 2) }).unwrap();
        d_ln_b.copy_from_host(unsafe { std::slice::from_raw_parts(ln_b.as_ptr() as *const u8, d * 2) }).unwrap();

        let d_topk_bf16 = DeviceBuf::alloc(t_q * k_top * 4).unwrap();
        let d_topk_fp8 = DeviceBuf::alloc(t_q * k_top * 4).unwrap();
        let d_scratch = DeviceBuf::alloc(192 * 1024 * 1024).unwrap();

        for &s_len in depths {
            let seq_start = s_len - t_q;
            let mut k_raw_host = vec![bf16::ZERO; s_len * d];
            for v in &mut k_raw_host {
                *v = bf16::from_f32(next_f32());
            }
            let d_k_raw = DeviceBuf::alloc(s_len * d * 2).unwrap();
            let d_k_bf16 = DeviceBuf::alloc(s_len * d * 2).unwrap();
            let d_k_fp8 = DeviceBuf::alloc(s_len * d).unwrap();
            let d_k_sc = DeviceBuf::alloc(s_len * 4).unwrap();
            d_k_raw.copy_from_host(unsafe { std::slice::from_raw_parts(k_raw_host.as_ptr() as *const u8, k_raw_host.len() * 2) }).unwrap();

            unsafe {
                launch_nemo_layernorm_affine(d_k_raw.as_ptr(), d_ln_w.as_ptr(), d_ln_b.as_ptr(), d_k_bf16.as_mut_ptr(), s_len as i32, d as i32, 1e-6);
                launch_nemo_idx_k_layernorm_write_fp8(d_k_raw.as_ptr(), d_ln_w.as_ptr(), d_ln_b.as_ptr(), d_k_fp8.as_mut_u8_ptr(), d_k_sc.as_mut_f32_ptr(), s_len as i32, 0, 1e-6);
            }

            // Reference BF16 path (sub-batched to stay within scratch)
            let d_scores_ref = DeviceBuf::alloc(16 * s_len * 4).unwrap();
            let mut sub_off = 0usize;
            while sub_off < t_q {
                let sub_t = (t_q - sub_off).min(8);
                let q_sub = unsafe { d_q.as_u8_ptr().add(sub_off * h * d * 2) as *const std::ffi::c_void };
                let w_sub = unsafe { d_w.as_u8_ptr().add(sub_off * h * 2) as *const std::ffi::c_void };
                let tk_sub = unsafe { d_topk_bf16.as_mut_i32_ptr().add(sub_off * k_top) };
                cublas.linear_bf16_nt((sub_t * 4) as i32, s_len as i32, d as i32, q_sub, d_k_bf16.as_ptr(), d_scratch.as_mut_ptr(), true).unwrap();
                unsafe {
                    launch_nemo_dsa_indexer_reduce_f32(d_scratch.as_f32_ptr(), w_sub, d_scores_ref.as_mut_f32_ptr(), sub_t as i32, s_len as i32, (seq_start + sub_off) as i32, w_scale);
                    launch_nemo_dsa_topk_select(d_scores_ref.as_f32_ptr(), tk_sub, sub_t as i32, (seq_start + sub_off) as i32, s_len as i32, k_top as i32);
                }
                sub_off += sub_t;
            }
            crate::cuda::sync().unwrap();

            // Fused FP8 TC path (ONE launch, ZERO [T, S] / [T, 4, S]!)
            let t0 = std::time::Instant::now();
            unsafe {
                launch_nemo_dsa_indexer_topk_fp8_tc(
                    d_q.as_ptr(), d_w.as_ptr(), d_k_fp8.as_u8_ptr(), d_k_sc.as_f32_ptr(),
                    d_topk_fp8.as_mut_i32_ptr(), d_scratch.as_mut_ptr(), d_scratch.len_bytes(),
                    t_q as i32, s_len as i32, seq_start as i32, k_top as i32, w_scale,
                );
            }
            crate::cuda::sync().unwrap();
            let fp8_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut ref_ids = vec![0i32; t_q * k_top];
            let mut fp8_ids = vec![0i32; t_q * k_top];
            d_topk_bf16.copy_to_host_slice(&mut ref_ids).unwrap();
            d_topk_fp8.copy_to_host_slice(&mut fp8_ids).unwrap();

            let mut min_ov = 1.0f64;
            let mut sum_ov = 0.0f64;
            for t in 0..t_q {
                let rset: HashSet<i32> = ref_ids[t * k_top..(t + 1) * k_top].iter().copied().collect();
                let fset: HashSet<i32> = fp8_ids[t * k_top..(t + 1) * k_top].iter().copied().collect();
                assert_eq!(fset.len(), k_top, "S={s_len} t={t}: duplicate or missing indices in FP8 top-k (unique={})", fset.len());
                for &id in &fset {
                    assert!(id >= 0 && (id as usize) <= seq_start + t, "S={s_len} t={t}: invalid/non-causal id={id}");
                }
                let inter = rset.intersection(&fset).count();
                let ov = inter as f64 / k_top as f64;
                if ov < min_ov { min_ov = ov; }
                sum_ov += ov;
            }
            let mean_ov = sum_ov / t_q as f64;
            eprintln!("DSA_IDX_OVERLAP S={:7} | mean={:.2}% min={:.2}% | fp8_tc={:.2}ms (T={})", s_len, mean_ov * 100.0, min_ov * 100.0, fp8_ms, t_q);
            assert!(mean_ov >= 0.94, "S={s_len}: mean overlap {:.2}% too low", mean_ov * 100.0);
        }

        // Benchmark standalone T=8192 at S=262144 (1 layer) when NEMO_TEST_IDX_FULL=1
        if full {
            let t_b = 8192usize;
            let s_b = 262_144usize;
            let d_qb = DeviceBuf::alloc(t_b * h * d * 2).unwrap();
            let d_wb = DeviceBuf::alloc(t_b * h * 2).unwrap();
            let d_kb = DeviceBuf::alloc(s_b * d).unwrap();
            let d_ks = DeviceBuf::alloc(s_b * 4).unwrap();
            let d_tk = DeviceBuf::alloc(t_b * k_top * 4).unwrap();
            let d_sc = DeviceBuf::alloc(368 * 1024 * 1024).unwrap();
            // Fill with non-zero realistic data
            let mut k_bytes = vec![0x3Cu8; s_b * d];
            for (i, b) in k_bytes.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(2654435761) >> 24) & 0x7F) as u8;
            }
            d_kb.copy_from_host(&k_bytes).unwrap();
            let ks_f32 = vec![0.01f32; s_b];
            d_ks.copy_from_host(unsafe { std::slice::from_raw_parts(ks_f32.as_ptr() as *const u8, s_b * 4) }).unwrap();
            for _ in 0..2 {
                unsafe {
                    launch_nemo_dsa_indexer_topk_fp8_tc(
                        d_qb.as_ptr(), d_wb.as_ptr(), d_kb.as_u8_ptr(), d_ks.as_f32_ptr(),
                        d_tk.as_mut_i32_ptr(), d_sc.as_mut_ptr(), d_sc.len_bytes(),
                        t_b as i32, s_b as i32, (s_b - t_b) as i32, k_top as i32, w_scale,
                    );
                }
            }
            crate::cuda::sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..4 {
                unsafe {
                    launch_nemo_dsa_indexer_topk_fp8_tc(
                        d_qb.as_ptr(), d_wb.as_ptr(), d_kb.as_u8_ptr(), d_ks.as_f32_ptr(),
                        d_tk.as_mut_i32_ptr(), d_sc.as_mut_ptr(), d_sc.len_bytes(),
                        t_b as i32, s_b as i32, (s_b - t_b) as i32, k_top as i32, w_scale,
                    );
                }
            }
            crate::cuda::sync().unwrap();
            let per_layer_ms = t0.elapsed().as_secs_f64() * 1000.0 / 4.0;
            eprintln!("DSA_IDX_BENCH T=8192 S=262144 | {:.2}ms/layer | 8-layer={:.2}ms", per_layer_ms, per_layer_ms * 8.0);
        }

        // Also test batched decode FP8 reader vs BF16 reader!
        {
            let s_dec = 9580usize;
            let b_dec = 1usize;
            let step_t = 3usize;
            let mut k_raw = vec![bf16::ZERO; s_dec * d];
            for v in &mut k_raw { *v = bf16::from_f32(next_f32()); }
            let d_k_raw = DeviceBuf::alloc(s_dec * d * 2).unwrap();
            let d_k_bf16 = DeviceBuf::alloc(s_dec * d * 2).unwrap();
            let d_k_fp8 = DeviceBuf::alloc(s_dec * d).unwrap();
            let d_k_sc = DeviceBuf::alloc(s_dec * 4).unwrap();
            d_k_raw.copy_from_host(unsafe { std::slice::from_raw_parts(k_raw.as_ptr() as *const u8, k_raw.len() * 2) }).unwrap();
            unsafe {
                launch_nemo_layernorm_affine(d_k_raw.as_ptr(), d_ln_w.as_ptr(), d_ln_b.as_ptr(), d_k_bf16.as_mut_ptr(), s_dec as i32, d as i32, 1e-6);
                launch_nemo_idx_k_layernorm_write_fp8(d_k_raw.as_ptr(), d_ln_w.as_ptr(), d_ln_b.as_ptr(), d_k_fp8.as_mut_u8_ptr(), d_k_sc.as_mut_f32_ptr(), s_dec as i32, 0, 1e-6);
            }
            let d_scores_b = DeviceBuf::alloc(step_t * s_dec * 4).unwrap();
            let d_scores_f = DeviceBuf::alloc(step_t * s_dec * 4).unwrap();
            let d_kptr_b = DeviceBuf::alloc(8).unwrap();
            let d_kptr_f = DeviceBuf::alloc(8).unwrap();
            let d_ksptr_f = DeviceBuf::alloc(8).unwrap();
            let d_s0 = DeviceBuf::alloc(4).unwrap();
            let d_utk = DeviceBuf::alloc(4).unwrap();
            let kb_u64 = [d_k_bf16.as_ptr() as u64];
            let kf_u64 = [d_k_fp8.as_ptr() as u64];
            let ksf_u64 = [d_k_sc.as_ptr() as u64];
            let s0_i32 = [(s_dec - step_t) as i32];
            let utk_i32 = [1i32];
            d_kptr_b.copy_from_host(unsafe { std::slice::from_raw_parts(kb_u64.as_ptr() as *const u8, 8) }).unwrap();
            d_kptr_f.copy_from_host(unsafe { std::slice::from_raw_parts(kf_u64.as_ptr() as *const u8, 8) }).unwrap();
            d_ksptr_f.copy_from_host(unsafe { std::slice::from_raw_parts(ksf_u64.as_ptr() as *const u8, 8) }).unwrap();
            d_s0.copy_from_host(unsafe { std::slice::from_raw_parts(s0_i32.as_ptr() as *const u8, 4) }).unwrap();
            d_utk.copy_from_host(unsafe { std::slice::from_raw_parts(utk_i32.as_ptr() as *const u8, 4) }).unwrap();
            unsafe {
                launch_nemo_dsa_indexer_scores_batched(
                    d_q.as_ptr(), d_w.as_ptr(), d_kptr_b.as_ptr() as *const *const std::ffi::c_void,
                    d_s0.as_i32_ptr(), d_utk.as_i32_ptr(), d_scores_b.as_mut_f32_ptr(),
                    b_dec as i32, step_t as i32, h as i32, d as i32, s_dec as i32, w_scale,
                );
                launch_nemo_dsa_indexer_scores_batched_fp8(
                    d_q.as_ptr(), d_w.as_ptr(), d_kptr_f.as_ptr() as *const *const u8,
                    d_ksptr_f.as_ptr() as *const *const f32,
                    d_s0.as_i32_ptr(), d_utk.as_i32_ptr(), d_scores_f.as_mut_f32_ptr(),
                    b_dec as i32, step_t as i32, h as i32, d as i32, s_dec as i32, w_scale,
                );
            }
            crate::cuda::sync().unwrap();
            let mut sb = vec![0.0f32; step_t * s_dec];
            let mut sf = vec![0.0f32; step_t * s_dec];
            d_scores_b.copy_to_host_slice(&mut sb).unwrap();
            d_scores_f.copy_to_host_slice(&mut sf).unwrap();
            let mut max_rel = 0.0f32;
            let mut sum_abs = 0.0f64;
            let mut cnt_v = 0usize;
            for i in 0..sb.len() {
                if sb[i] > -1e30 {
                    let diff = (sb[i] - sf[i]).abs();
                    sum_abs += diff as f64;
                    let rel = diff / sb[i].abs().max(1.0);
                    if rel > max_rel { max_rel = rel; }
                    cnt_v += 1;
                }
            }
            eprintln!("BATCHED_DEC_FP8_CHECK mean_abs={:.5} max_rel={:.5} (n={})", sum_abs / cnt_v as f64, max_rel, cnt_v);
            assert!(max_rel < 0.15, "batched decode FP8 mismatch: max_rel={max_rel}");
        }
    }

    #[test]
    fn test_mxf8f4_moe_parity() {
        use half::bf16;
        let t = 366usize;
        let e = 512usize;
        let topk = 10usize;
        let lat = 768usize;
        let e_hid = 4096usize;
        let clamp_scale = 16.0f32;
        let eps = 1e-5f32;

        let mut rng: u64 = 0xdead_beef_cafe_1234;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        // Random x_latent [T, 768] BF16
        let mut h_x = vec![bf16::ZERO; t * lat];
        for v in &mut h_x {
            let f = ((next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            *v = bf16::from_f32(f * 0.5);
        }
        // Skewed routing so some experts have cnt > 32 (exercises m0 > 0 tiles!)
        let mut h_topk_ids = vec![0i32; t * topk];
        let mut h_topk_w = vec![0.0f32; t * topk];
        for tok in 0..t {
            for k in 0..topk {
                h_topk_ids[tok * topk + k] = k as i32;
                h_topk_w[tok * topk + k] = 0.316;
            }
        }
        // Random MXFP4 w1 [E, 4096, 384], w1_sc [E, 4096, 24], w2_col [E, 4096, 384], w2_sc [E, 128, 768]
        let mut h_w1 = vec![0u8; e * e_hid * 384];
        for (i, b) in h_w1.iter_mut().enumerate() { *b = (((i * 73) ^ (i >> 9) ^ (i >> 17)) & 0xFF) as u8; }
        let mut h_w1_sc = vec![121u8; e * e_hid * 24];
        for (i, b) in h_w1_sc.iter_mut().enumerate() { *b = (119 + ((i * 17 ^ (i >> 5)) & 7)) as u8; }
        let mut h_w2 = vec![0u8; e * e_hid * 384];
        for (i, b) in h_w2.iter_mut().enumerate() { *b = (((i * 131) ^ (i >> 10) ^ (i >> 18)) & 0xFF) as u8; }
        let mut h_w2_sc = vec![121u8; e * 128 * lat];
        for (i, b) in h_w2_sc.iter_mut().enumerate() { *b = (119 + ((i * 29 ^ (i >> 4)) & 7)) as u8; }
        let h_norm: Vec<bf16> = (0..lat).map(|i| bf16::from_f32(0.5 + ((i * 13) % 17) as f32 * 0.1)).collect();

        let d_x = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_x.as_ptr() as *const u8, h_x.len() * 2) }).unwrap();
        let d_ids = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_topk_ids.as_ptr() as *const u8, h_topk_ids.len() * 4) }).unwrap();
        let d_w = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_topk_w.as_ptr() as *const u8, h_topk_w.len() * 4) }).unwrap();
        let d_w1 = DeviceBuf::from_bytes(&h_w1).unwrap();
        let d_w1_sc = DeviceBuf::from_bytes(&h_w1_sc).unwrap();
        let d_w2 = DeviceBuf::from_bytes(&h_w2).unwrap();
        let d_w2_sc = DeviceBuf::from_bytes(&h_w2_sc).unwrap();
        let d_norm = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_norm.as_ptr() as *const u8, h_norm.len() * 2) }).unwrap();

        let d_counts = DeviceBuf::alloc(e * 4).unwrap();
        let d_offsets = DeviceBuf::alloc((e + 1) * 4).unwrap();
        let d_sorted = DeviceBuf::alloc(t * topk * 4).unwrap();
        let d_mid = DeviceBuf::alloc(t * topk * e_hid * 2).unwrap();
        let d_out_ref = DeviceBuf::alloc(t * lat * 2).unwrap();
        let d_out_new = DeviceBuf::alloc(t * lat * 2).unwrap();
        let nan_v = vec![f32::NAN; t * topk * lat];
        let d_slot_out = DeviceBuf::from_bytes(unsafe {
            std::slice::from_raw_parts(nan_v.as_ptr() as *const u8, nan_v.len() * 4)
        }).unwrap();
        let d_scratch = DeviceBuf::alloc(64 * 1024 * 1024).unwrap();

        unsafe {
            launch_nemo_moe_bucket_experts(
                d_ids.as_i32_ptr(), d_counts.as_mut_i32_ptr(), d_offsets.as_mut_i32_ptr(),
                d_sorted.as_mut_i32_ptr(), (t * topk) as i32, e as i32,
            );
            // Reference: direct_grouped W1 + W2_col_sparse
            launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                d_x.as_ptr(), d_ids.as_i32_ptr(),
                d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(), d_sorted.as_i32_ptr(),
                d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                d_mid.as_mut_ptr(), t as i32, topk as i32, e_hid as i32, clamp_scale,
            );
            launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                d_mid.as_ptr(), d_ids.as_i32_ptr(), d_w.as_f32_ptr(),
                d_w2.as_u8_ptr(), d_w2_sc.as_u8_ptr(),
                d_out_ref.as_mut_ptr(), d_scratch.as_mut_f32_ptr(),
                t as i32, topk as i32, lat as i32, d_norm.as_ptr(), eps,
            );
            // New: mxf8f4 (FP32 slot_out)
            launch_nemo_mxfp4_moe_prefill_mxf8f4(
                d_x.as_ptr(), d_sorted.as_i32_ptr(), d_w.as_f32_ptr(),
                d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(),
                d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                d_w2.as_u8_ptr(), d_w2_sc.as_u8_ptr(),
                d_norm.as_ptr(), d_out_new.as_mut_ptr(), d_slot_out.as_mut_ptr(),
                d_scratch.as_mut_ptr(), t as i32, e as i32, topk as i32, clamp_scale, eps, 1, 1,
            );
        }
        crate::cuda::sync().unwrap();

        let mut ref_b = vec![0u16; t * lat];
        let mut new_b = vec![0u16; t * lat];
        d_out_ref.copy_to_host_slice(&mut ref_b).unwrap();
        d_out_new.copy_to_host_slice(&mut new_b).unwrap();
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut nn = 0.0f64;
        let mut max_abs = 0.0f32;
        for i in 0..ref_b.len() {
            let a = bf16::from_bits(ref_b[i]).to_f32();
            let b = bf16::from_bits(new_b[i]).to_f32();
            dot += (a as f64) * (b as f64);
            nr += (a as f64) * (a as f64);
            nn += (b as f64) * (b as f64);
            let d = (a - b).abs();
            if d > max_abs { max_abs = d; }
        }
        let cos = dot / (nr.sqrt() * nn.sqrt());
        eprintln!("MXF8F4_VS_REF T={t} cos={cos:.6} max_abs={max_abs:.5}");
        assert!(cos > 0.99, "mxf8f4 vs ref cos too low: {cos}");
        let mut slot_f = vec![0.0f32; t * topk * lat];
        d_slot_out.copy_to_host_slice(&mut slot_f).unwrap();
        let nan_cnt = slot_f.iter().filter(|v| v.is_nan()).count();
        assert_eq!(nan_cnt, 0, "slot_out has NaNs: {nan_cnt}");

        // Also test FP16 slot_out path (use_f32_slot = 0) with exact 2-byte buffer size (guards against OOB)!
        let d_slot_f16 = DeviceBuf::alloc(t * topk * lat * 2).unwrap();
        let d_out_f16 = DeviceBuf::alloc(t * lat * 2).unwrap();
        unsafe {
            launch_nemo_mxfp4_moe_prefill_mxf8f4(
                d_x.as_ptr(), d_sorted.as_i32_ptr(), d_w.as_f32_ptr(),
                d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(),
                d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                d_w2.as_u8_ptr(), d_w2_sc.as_u8_ptr(),
                d_norm.as_ptr(), d_out_f16.as_mut_ptr(), d_slot_f16.as_mut_ptr(),
                d_scratch.as_mut_ptr(), t as i32, e as i32, topk as i32, clamp_scale, eps, 1, 0,
            );
        }
        crate::cuda::sync().unwrap();
        let mut f16_b = vec![0u16; t * lat];
        d_out_f16.copy_to_host_slice(&mut f16_b).unwrap();
        let (mut f_dot, mut f_na, mut f_nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..new_b.len() {
            let a = bf16::from_bits(new_b[i]).to_f32() as f64;
            let b = bf16::from_bits(f16_b[i]).to_f32() as f64;
            f_dot += a * b; f_na += a * a; f_nb += b * b;
        }
        let f16_cos = f_dot / (f_na.sqrt() * f_nb.sqrt());
        eprintln!("MXF8F4_F16_SLOT_PARITY T={t} cos={f16_cos:.6}");
        assert!(f16_cos > 0.9999, "FP16 slot_out vs FP32 slot_out cos too low: {f16_cos}");

        // Compare mxf8f4(T=160) vs mxf8f4(T=366) on the EXACT SAME first 160 tokens!
        // With FP32 slot_out, they MUST be 100% bit-for-bit identical!
        let t_sub = 160usize;
        let d_out_sub = DeviceBuf::alloc(t_sub * lat * 2).unwrap();
        unsafe {
            launch_nemo_moe_bucket_experts(
                d_ids.as_i32_ptr(), d_counts.as_mut_i32_ptr(), d_offsets.as_mut_i32_ptr(),
                d_sorted.as_mut_i32_ptr(), (t_sub * topk) as i32, e as i32,
            );
            launch_nemo_mxfp4_moe_prefill_mxf8f4(
                d_x.as_ptr(), d_sorted.as_i32_ptr(), d_w.as_f32_ptr(),
                d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(),
                d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                d_w2.as_u8_ptr(), d_w2_sc.as_u8_ptr(),
                d_norm.as_ptr(), d_out_sub.as_mut_ptr(), d_slot_out.as_mut_ptr(),
                d_scratch.as_mut_ptr(), t_sub as i32, e as i32, topk as i32, clamp_scale, eps, 1, 1,
            );
        }
        crate::cuda::sync().unwrap();
        let mut sub_b = vec![0u16; t_sub * lat];
        d_out_sub.copy_to_host_slice(&mut sub_b).unwrap();
        let mut diff_cnt = 0usize;
        for i in 0..sub_b.len() {
            if sub_b[i] != new_b[i] {
                if diff_cnt < 5 {
                    eprintln!("  SUB_DIFF tok={} col={} sub={} full={}", i / lat, i % lat,
                        bf16::from_bits(sub_b[i]).to_f32(), bf16::from_bits(new_b[i]).to_f32());
                }
                diff_cnt += 1;
            }
        }
        eprintln!("EXACT_SUB_PARITY T=160 vs T=366: diff_cnt={diff_cnt}/{}", sub_b.len());
        // Also verify BM=128 (256-thread W2_COL=1 loader) at T=1025 matches T=160 (128-thread) BIT-FOR-BIT!
        let t_big = 1025usize;
        let mut h_x_big = vec![bf16::ZERO; t_big * lat];
        h_x_big[..t * lat].copy_from_slice(&h_x);
        let mut h_ids_big = vec![0i32; t_big * topk];
        h_ids_big[..t * topk].copy_from_slice(&h_topk_ids);
        let mut h_w_big = vec![0.316f32; t_big * topk];
        h_w_big[..t * topk].copy_from_slice(&h_topk_w);
        let d_x_big = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_x_big.as_ptr() as *const u8, h_x_big.len() * 2) }).unwrap();
        let d_ids_big = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_ids_big.as_ptr() as *const u8, h_ids_big.len() * 4) }).unwrap();
        let d_w_big = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_w_big.as_ptr() as *const u8, h_w_big.len() * 4) }).unwrap();
        let d_sorted_big = DeviceBuf::alloc(t_big * topk * 4).unwrap();
        let d_slot_big = DeviceBuf::alloc(t_big * topk * lat * 4).unwrap();
        let d_out_big = DeviceBuf::alloc(t_big * lat * 2).unwrap();
        unsafe {
            launch_nemo_moe_bucket_experts(
                d_ids_big.as_i32_ptr(), d_counts.as_mut_i32_ptr(), d_offsets.as_mut_i32_ptr(),
                d_sorted_big.as_mut_i32_ptr(), (t_big * topk) as i32, e as i32,
            );
            launch_nemo_mxfp4_moe_prefill_mxf8f4(
                d_x_big.as_ptr(), d_sorted_big.as_i32_ptr(), d_w_big.as_f32_ptr(),
                d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(),
                d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                d_w2.as_u8_ptr(), d_w2_sc.as_u8_ptr(),
                d_norm.as_ptr(), d_out_big.as_mut_ptr(), d_slot_big.as_mut_ptr(),
                d_scratch.as_mut_ptr(), t_big as i32, e as i32, topk as i32, clamp_scale, eps, 1, 1,
            );
        }
        crate::cuda::sync().unwrap();
        let mut big_b = vec![0u16; t_sub * lat];
        d_out_big.copy_to_host_slice(&mut big_b).unwrap();
        let diff_big = sub_b.iter().zip(big_b.iter()).filter(|(a, b)| a != b).count();
        eprintln!("EXACT_SUB_PARITY T=160 (BM=32/128t) vs T=1025 (BM=128/256t): diff_cnt={diff_big}/{}", sub_b.len());
        // Also test realistic random 512-expert routing at T=500 (average cnt ~ 10/expert, many cnt < 16 & some cnt = 0!)
        {
            let tr = 500usize;
            let mut hx = vec![bf16::ZERO; tr * lat];
            for v in &mut hx {
                let f = ((next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                *v = bf16::from_f32(f * 0.5);
            }
            let mut hids = vec![0i32; tr * topk];
            let mut hw = vec![0.0f32; tr * topk];
            for tok in 0..tr {
                for k in 0..topk {
                    hids[tok * topk + k] = (((tok * 37 + k * 53 + (next_u64() as usize & 7)) % e)) as i32;
                    hw[tok * topk + k] = 0.25 + 0.05 * (k as f32);
                }
            }
            let dx = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(hx.as_ptr() as *const u8, hx.len() * 2) }).unwrap();
            let dids = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(hids.as_ptr() as *const u8, hids.len() * 4) }).unwrap();
            let dw = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(hw.as_ptr() as *const u8, hw.len() * 4) }).unwrap();
            let dsorted = DeviceBuf::alloc(tr * topk * 4).unwrap();
            let dmid = DeviceBuf::alloc(tr * topk * e_hid * 2).unwrap();
            let dout_ref = DeviceBuf::alloc(tr * lat * 2).unwrap();
            let dout_new = DeviceBuf::alloc(tr * lat * 2).unwrap();
            let nan_v2 = vec![f32::NAN; tr * topk * lat];
            let dslot = DeviceBuf::from_bytes(unsafe {
                std::slice::from_raw_parts(nan_v2.as_ptr() as *const u8, nan_v2.len() * 4)
            }).unwrap();
            unsafe {
                launch_nemo_moe_bucket_experts(
                    dids.as_i32_ptr(), d_counts.as_mut_i32_ptr(), d_offsets.as_mut_i32_ptr(),
                    dsorted.as_mut_i32_ptr(), (tr * topk) as i32, e as i32,
                );
                launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                    dx.as_ptr(), dids.as_i32_ptr(),
                    d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(), dsorted.as_i32_ptr(),
                    d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                    dmid.as_mut_ptr(), tr as i32, topk as i32, e_hid as i32, clamp_scale,
                );
                launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                    dmid.as_ptr(), dids.as_i32_ptr(), dw.as_f32_ptr(),
                    d_w2.as_u8_ptr(), d_w2_sc.as_u8_ptr(),
                    dout_ref.as_mut_ptr(), d_scratch.as_mut_f32_ptr(),
                    tr as i32, topk as i32, lat as i32, d_norm.as_ptr(), eps,
                );
                launch_nemo_mxfp4_moe_prefill_mxf8f4(
                    dx.as_ptr(), dsorted.as_i32_ptr(), dw.as_f32_ptr(),
                    d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(),
                    d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                    d_w2.as_u8_ptr(), d_w2_sc.as_u8_ptr(),
                    d_norm.as_ptr(), dout_new.as_mut_ptr(), dslot.as_mut_ptr(),
                    d_scratch.as_mut_ptr(), tr as i32, e as i32, topk as i32, clamp_scale, eps, 1, 1,
                );
            }
            crate::cuda::sync().unwrap();
            let mut rb = vec![0u16; tr * lat];
            let mut nb = vec![0u16; tr * lat];
            dout_ref.copy_to_host_slice(&mut rb).unwrap();
            dout_new.copy_to_host_slice(&mut nb).unwrap();
            let (mut d, mut na, mut n_b) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..rb.len() {
                let a = bf16::from_bits(rb[i]).to_f32() as f64;
                let b = bf16::from_bits(nb[i]).to_f32() as f64;
                d += a * b; na += a * a; n_b += b * b;
            }
            let rcos = d / (na.sqrt() * n_b.sqrt());
            let mut sf = vec![0.0f32; tr * topk * lat];
            dslot.copy_to_host_slice(&mut sf).unwrap();
            let nans = sf.iter().filter(|v| v.is_nan()).count();
            eprintln!("RANDOM_512E_PARITY T={tr} cos={rcos:.6} nans={nans}/{}", sf.len());
            assert_eq!(nans, 0, "random 512E slot_out has NaNs!");
            assert!(rcos > 0.99, "random 512E cos too low: {rcos}");
        }
        assert_eq!(diff_big, 0, "mxf8f4(T=160) != mxf8f4(T=1025) on same tokens!");
        assert_eq!(diff_cnt, 0, "mxf8f4(T=160) != mxf8f4(T=366) on same tokens!");
    }

    #[test]
    fn test_phase2_kernels_parity() {
        use half::bf16;
        let mut rng: u64 = 0x1234_5678_abcd_ef01;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        // 1. Test P2: launch_nemo_gdp_prefill_wy vs launch_nemo_gdp_recurrent (T=64, H=24)
        {
            let t = 64usize;
            let h = 24usize;
            let q: Vec<bf16> = (0..t * h * 128).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            let k: Vec<bf16> = (0..t * h * 3 * 128).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            let v: Vec<bf16> = (0..t * h * 3 * 64).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            let g: Vec<f32> = (0..t * h).map(|_| -0.1 * (next_f32().abs())).collect();
            let beta: Vec<f32> = (0..t * h * 3).map(|_| 0.1 + 0.3 * next_f32().abs()).collect();
            let dq = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q.len() * 2) }).unwrap();
            let dk = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(k.as_ptr() as *const u8, k.len() * 2) }).unwrap();
            let dv = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }).unwrap();
            let dg = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(g.as_ptr() as *const u8, g.len() * 4) }).unwrap();
            let db = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(beta.as_ptr() as *const u8, beta.len() * 4) }).unwrap();
            let st_ref = DeviceBuf::alloc(h * 128 * 64 * 4).unwrap();
            let st_wy = DeviceBuf::alloc(h * 128 * 64 * 4).unwrap();
            st_ref.zero().unwrap();
            st_wy.zero().unwrap();
            let out_ref = DeviceBuf::alloc(t * h * 64 * 2).unwrap();
            let out_wy = DeviceBuf::alloc(t * h * 64 * 2).unwrap();
            let scratch = DeviceBuf::alloc(64 * 1024 * 1024).unwrap();
            unsafe {
                launch_nemo_gdp_recurrent(
                    dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_f32_ptr(), db.as_f32_ptr(),
                    st_ref.as_mut_f32_ptr(), std::ptr::null_mut(), out_ref.as_mut_ptr(),
                    t as i32, h as i32, 3, 128, 64,
                );
                launch_nemo_gdp_prefill_wy(
                    dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_f32_ptr(), db.as_f32_ptr(),
                    st_wy.as_mut_f32_ptr(), out_wy.as_mut_ptr(), scratch.as_mut_ptr(),
                    t as i32, h as i32,
                );
            }
            crate::cuda::sync().unwrap();
            let mut hr = vec![0u16; t * h * 64];
            let mut hw = vec![0u16; t * h * 64];
            out_ref.copy_to_host_slice(&mut hr).unwrap();
            out_wy.copy_to_host_slice(&mut hw).unwrap();
            let mut max_d = 0.0f32;
            let (mut dot, mut nr, mut nw) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..hr.len() {
                let a = bf16::from_bits(hr[i]).to_f32();
                let b = bf16::from_bits(hw[i]).to_f32();
                dot += (a as f64) * (b as f64); nr += (a as f64) * (a as f64); nw += (b as f64) * (b as f64);
                max_d = max_d.max((a - b).abs());
            }
            let cos = dot / (nr.sqrt() * nw.sqrt());
            eprintln!("P2_GDP_WY_PARITY cos={cos:.6} max_abs={max_d:.5}");
            assert!(cos > 0.999, "P2 GDP WY mismatch: cos={cos:.6} max_abs={max_d:.5}");
        }

        // 2. Test P4: nemo_dsa_mqa_attn_fp8_tc_kernel vs nemo_dsa_mqa_attn_bf16 (T=64, seq_start=0)
        {
            let t = 64usize;
            let hq = 16usize;
            let hd = 256usize;
            let q: Vec<bf16> = (0..t * hq * hd).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            let k: Vec<bf16> = (0..t * hd).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            let v: Vec<bf16> = (0..t * hd).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            let dq = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q.len() * 2) }).unwrap();
            let dk = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(k.as_ptr() as *const u8, k.len() * 2) }).unwrap();
            let dv = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }).unwrap();
            let dk_fp8 = DeviceBuf::alloc(t * hd).unwrap();
            let dv_fp8 = DeviceBuf::alloc(t * hd).unwrap();
            let dk_sc = DeviceBuf::alloc(t * 4).unwrap();
            let dv_sc = DeviceBuf::alloc(t * 4).unwrap();
            let out_bf16 = DeviceBuf::alloc(t * hq * hd * 2).unwrap();
            let out_fp8 = DeviceBuf::alloc(t * hq * hd * 2).unwrap();
            let scale = (hd as f32).powf(-0.5);
            unsafe {
                launch_nemo_kv_write_fp8(dk.as_ptr(), dk_fp8.as_mut_u8_ptr(), dk_sc.as_mut_f32_ptr(), t as i32, hd as i32, 0);
                launch_nemo_kv_write_fp8(dv.as_ptr(), dv_fp8.as_mut_u8_ptr(), dv_sc.as_mut_f32_ptr(), t as i32, hd as i32, 0);
                launch_nemo_dsa_mqa_attn_bf16(
                    dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), std::ptr::null(), out_bf16.as_mut_ptr(),
                    t as i32, hq as i32, hd as i32, 0, 2048, scale, (hq * hd) as i32,
                );
                launch_nemo_dsa_mqa_attn_fp8(
                    dq.as_ptr(), dk_fp8.as_u8_ptr(), dv_fp8.as_u8_ptr(),
                    dk_sc.as_f32_ptr(), dv_sc.as_f32_ptr(),
                    std::ptr::null(), out_fp8.as_mut_ptr(),
                    t as i32, hq as i32, hd as i32, 0, 2048, scale, (hq * hd) as i32,
                );
            }
            crate::cuda::sync().unwrap();
            let mut hb = vec![0u16; t * hq * hd];
            let mut hf = vec![0u16; t * hq * hd];
            out_bf16.copy_to_host_slice(&mut hb).unwrap();
            out_fp8.copy_to_host_slice(&mut hf).unwrap();
            let mut max_d = 0.0f32;
            let (mut dot, mut nb, mut nf) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..hb.len() {
                let a = bf16::from_bits(hb[i]).to_f32();
                let b = bf16::from_bits(hf[i]).to_f32();
                dot += (a as f64) * (b as f64); nb += (a as f64) * (a as f64); nf += (b as f64) * (b as f64);
                max_d = max_d.max((a - b).abs());
            }
            let cos = dot / (nb.sqrt() * nf.sqrt());
            eprintln!("P4_DSA_ATTN_PARITY cos={cos:.6} max_abs={max_d:.5}");
            assert!(cos > 0.995, "P4 DSA ATTN mismatch: cos={cos:.6} max_abs={max_d:.5}");
        }

        // 3. Test P3a: nemo_rmsnorm_gated_to_mxfp8_swizzle vs rmsnorm_gated + quantize_bf16_to_mxfp8_swizzle
        {
            let t = 95usize;
            let h = 24usize;
            let dv = 64usize;
            let k = h * dv;
            let o: Vec<bf16> = (0..t * k).map(|_| bf16::from_f32(next_f32())).collect();
            let z: Vec<bf16> = (0..t * k).map(|_| bf16::from_f32(next_f32())).collect();
            let w: Vec<bf16> = (0..k).map(|_| bf16::from_f32(0.5 + 0.5 * next_f32().abs())).collect();
            let do_b = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(o.as_ptr() as *const u8, o.len() * 2) }).unwrap();
            let dz_b = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(z.as_ptr() as *const u8, z.len() * 2) }).unwrap();
            let dw_b = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 2) }).unwrap();
            let mid = DeviceBuf::alloc(t * k * 2).unwrap();
            let num_k_tiles = ((k / 32) + 3) / 4;
            let sc_bytes = ((t + 127) / 128) * num_k_tiles * 512;
            let fp8_ref = DeviceBuf::alloc(t * k).unwrap();
            let sc_ref = DeviceBuf::alloc(sc_bytes).unwrap();
            let fp8_new = DeviceBuf::alloc(t * k).unwrap();
            let sc_new = DeviceBuf::alloc(sc_bytes).unwrap();
            unsafe {
                launch_nemo_rmsnorm_gated(do_b.as_ptr(), dz_b.as_ptr(), dw_b.as_ptr(), mid.as_mut_ptr(), t as i32, h as i32, dv as i32, 1, 1e-5);
                launch_quantize_bf16_to_mxfp8_swizzle(mid.as_ptr(), fp8_ref.as_mut_u8_ptr(), sc_ref.as_mut_u8_ptr(), t as i32, k as i32);
                launch_nemo_rmsnorm_gated_to_mxfp8_swizzle(do_b.as_ptr(), dz_b.as_ptr(), dw_b.as_ptr(), fp8_new.as_mut_u8_ptr(), sc_new.as_mut_u8_ptr(), t as i32, h as i32, 1, 1e-5);
            }
            crate::cuda::sync().unwrap();
            let mut r1 = vec![0u8; t * k]; let mut n1 = vec![0u8; t * k];
            let mut s1 = vec![0u8; sc_bytes]; let mut s2 = vec![0u8; sc_bytes];
            fp8_ref.copy_to_host_slice(&mut r1).unwrap(); fp8_new.copy_to_host_slice(&mut n1).unwrap();
            sc_ref.copy_to_host_slice(&mut s1).unwrap(); sc_new.copy_to_host_slice(&mut s2).unwrap();
            let df = r1.iter().zip(n1.iter()).filter(|(a, b)| a != b).count();
            let ds = s1.iter().zip(s2.iter()).filter(|(a, b)| a != b).count();
            eprintln!("P3a_RMSNORM_GATED_MXFP8 fp8_diff={df}/{} sc_diff={ds}/{}", r1.len(), s1.len());
            assert!(ds < 32 && df < r1.len() / 20, "P3a mismatch: fp8_diff={df} sc_diff={ds}");
        }

        // 4. Test P3b: nemo_scaled_clamped_relu2_to_fp8_rowwise vs reference
        {
            let t = 95usize;
            let k = 12288usize;
            let x: Vec<bf16> = (0..t * k).map(|_| bf16::from_f32(next_f32() * 100.0)).collect();
            let rs: Vec<f32> = (0..t).map(|_| 0.01 + 0.01 * next_f32().abs()).collect();
            let cs: Vec<f32> = (0..k).map(|_| 0.02 + 0.01 * next_f32().abs()).collect();
            let dx = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) }).unwrap();
            let drs = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(rs.as_ptr() as *const u8, rs.len() * 4) }).unwrap();
            let dcs = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4) }).unwrap();
            let dfp8 = DeviceBuf::alloc(t * k).unwrap();
            let dsc = DeviceBuf::alloc(t * 4).unwrap();
            unsafe {
                launch_nemo_scaled_clamped_relu2_to_fp8_rowwise(
                    dx.as_ptr(), drs.as_f32_ptr(), dcs.as_f32_ptr(), 1,
                    dfp8.as_mut_u8_ptr(), dsc.as_mut_f32_ptr(), t as i32, k as i32, 16.0,
                );
            }
            crate::cuda::sync().unwrap();
            let mut h_sc = vec![0.0f32; t];
            dsc.copy_to_host_slice(&mut h_sc).unwrap();
            let mut max_sc_err = 0.0f32;
            for r in 0..t {
                let mut amax = 0.0f32;
                for c in 0..k {
                    let v = x[r * k + c].to_f32() * rs[r] * cs[c];
                    let y = if v > 0.0 { 16.0 * ((v * v) / 16.0).tanh() } else { 0.0 };
                    amax = amax.max(y);
                }
                let exp_sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
                max_sc_err = max_sc_err.max((h_sc[r] - exp_sc).abs());
            }
            eprintln!("P3b_DENSE_FFN_FP8 max_sc_err={max_sc_err:.6}");
            assert!(max_sc_err < 1e-4, "P3b mismatch: max_sc_err={max_sc_err}");
        }
    }

    #[test]
    fn test_phase3a_decode_parity() {
        use crate::cuda::*;
        use half::bf16;
        let _ = CublasHandle::new().unwrap();

        let mut seed: u64 = 0x55aa_1234_9876_fedc;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        };

        // 1. D3: launch_muse_nvfp4_mma_gemm vs launch_nvfp4_gemv_nt (both N=768 J_TILES=1 and N=1536 J_TILES=2)
        for &n in &[768usize, 1536usize] {
            let k = 3072usize;
            let w_bf16: Vec<bf16> = (0..n * k).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            let dw_bf16 = DeviceBuf::from_bytes(unsafe {
                std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)
            }).unwrap();
            let d_fp4 = DeviceBuf::alloc(n * (k / 2)).unwrap();
            let d_sc = DeviceBuf::alloc(n * (k / 16)).unwrap();
            let d_rsc = DeviceBuf::alloc(n * 4).unwrap();
            let d_wm = DeviceBuf::alloc(n * (k / 2)).unwrap();
            let d_sm = DeviceBuf::alloc(n * (k / 16)).unwrap();
            unsafe {
                launch_quantize_bf16_to_nvfp4_group16(
                    dw_bf16.as_ptr(), d_fp4.as_mut_u8_ptr(), d_sc.as_mut_u8_ptr(), d_rsc.as_mut_f32_ptr(), n as i32, k as i32,
                );
                launch_muse_repack_mma(
                    d_fp4.as_u8_ptr(), d_sc.as_u8_ptr(), d_wm.as_mut_u8_ptr(), d_sm.as_mut_u8_ptr(), n as i32, k as i32,
                );
            }
            for &m in &[1usize, 3, 12, 24] {
                let a_bf16: Vec<bf16> = (0..m * k).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
                let da = DeviceBuf::from_bytes(unsafe {
                    std::slice::from_raw_parts(a_bf16.as_ptr() as *const u8, a_bf16.len() * 2)
                }).unwrap();
                let dc_ref = DeviceBuf::alloc(m * n * 4).unwrap();
                let dc_mma = DeviceBuf::alloc(m * n * 4).unwrap();
                unsafe {
                    if m == 1 {
                        launch_nvfp4_gemv_nt(da.as_ptr(), d_fp4.as_u8_ptr(), d_sc.as_u8_ptr(), d_rsc.as_f32_ptr(), dc_ref.as_mut_ptr(), n as i32, k as i32, 1);
                    } else {
                        for r in 0..m {
                            let ap = (da.as_u8_ptr()).add(r * k * 2) as *const std::ffi::c_void;
                            let cp = (dc_ref.as_mut_u8_ptr()).add(r * n * 4) as *mut std::ffi::c_void;
                            launch_nvfp4_gemv_nt(ap, d_fp4.as_u8_ptr(), d_sc.as_u8_ptr(), d_rsc.as_f32_ptr(), cp, n as i32, k as i32, 1);
                        }
                    }
                    launch_muse_nvfp4_mma_gemm(
                        da.as_ptr(), m as i32, k as i32,
                        d_wm.as_u8_ptr(), d_sm.as_u8_ptr(), d_rsc.as_f32_ptr(),
                        dc_mma.as_mut_ptr(), n as i32, n as i32, k as i32, 1,
                    );
                }
                crate::cuda::sync().unwrap();
                let mut h_ref = vec![0.0f32; m * n];
                let mut h_mma = vec![0.0f32; m * n];
                dc_ref.copy_to_host_slice(&mut h_ref).unwrap();
                dc_mma.copy_to_host_slice(&mut h_mma).unwrap();
                let mut max_abs = 0.0f32;
                let mut dot = 0.0f64; let mut n1 = 0.0f64; let mut n2 = 0.0f64;
                for i in 0..m * n {
                    let a = h_ref[i]; let b = h_mma[i];
                    max_abs = max_abs.max((a - b).abs());
                    dot += (a as f64) * (b as f64);
                    n1 += (a as f64) * (a as f64);
                    n2 += (b as f64) * (b as f64);
                }
                let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-12);
                eprintln!("D3_NVFP4_MMA m={m:2} f32 cos={cos:.6} max_abs={max_abs:.5}");
                assert!(cos > 0.9999 && max_abs < 0.05, "D3 f32 mismatch m={m}: cos={cos} max_abs={max_abs}");

                // Also test BF16 output (out_f32 = 0)!
                let dc_ref16 = DeviceBuf::alloc(m * n * 2).unwrap();
                let dc_mma16 = DeviceBuf::alloc(m * n * 2).unwrap();
                unsafe {
                    for r in 0..m {
                        let ap = da.as_u8_ptr().add(r * k * 2) as *const std::ffi::c_void;
                        let cp = dc_ref16.as_mut_u8_ptr().add(r * n * 2) as *mut std::ffi::c_void;
                        launch_nvfp4_gemv_nt(ap, d_fp4.as_u8_ptr(), d_sc.as_u8_ptr(), d_rsc.as_f32_ptr(), cp, n as i32, k as i32, 0);
                    }
                    launch_muse_nvfp4_mma_gemm(
                        da.as_ptr(), m as i32, k as i32,
                        d_wm.as_u8_ptr(), d_sm.as_u8_ptr(), d_rsc.as_f32_ptr(),
                        dc_mma16.as_mut_ptr(), n as i32, n as i32, k as i32, 0,
                    );
                }
                crate::cuda::sync().unwrap();
                let mut h_r16 = vec![bf16::from_f32(0.0); m * n];
                let mut h_m16 = vec![bf16::from_f32(0.0); m * n];
                dc_ref16.copy_to_host_slice(&mut h_r16).unwrap();
                dc_mma16.copy_to_host_slice(&mut h_m16).unwrap();
                let mut max_abs16 = 0.0f32;
                for i in 0..m * n {
                    max_abs16 = max_abs16.max((h_r16[i].to_f32() - h_m16[i].to_f32()).abs());
                }
                eprintln!("D3_NVFP4_MMA m={m:2} bf16 max_abs={max_abs16:.5}");
                assert!(max_abs16 < 0.05, "D3 bf16 mismatch m={m}: max_abs={max_abs16}");
            }
            // Verify CublasHandle::linear_nvfp4_nt tiles M > 64 safely without touching dummy 16B legacy buffers
            {
                let m = 72usize;
                let a_bf16: Vec<bf16> = (0..m * k).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
                let da = DeviceBuf::from_bytes(unsafe {
                    std::slice::from_raw_parts(a_bf16.as_ptr() as *const u8, a_bf16.len() * 2)
                }).unwrap();
                let dc_ref = DeviceBuf::alloc(m * n * 4).unwrap();
                let dc_tiled = DeviceBuf::alloc(m * n * 4).unwrap();
                let dummy_scratch = DeviceBuf::alloc(256).unwrap();
                unsafe {
                    for r in 0..m {
                        let ap = da.as_u8_ptr().add(r * k * 2) as *const std::ffi::c_void;
                        let cp = dc_ref.as_mut_u8_ptr().add(r * n * 4) as *mut std::ffi::c_void;
                        launch_nvfp4_gemv_nt(ap, d_fp4.as_u8_ptr(), d_sc.as_u8_ptr(), d_rsc.as_f32_ptr(), cp, n as i32, k as i32, 1);
                    }
                }
                let nv_mma = crate::safetensors::Nvfp4Weight {
                    data: DeviceBuf::alloc(16).unwrap(),
                    scale_fp8: DeviceBuf::alloc(16).unwrap(),
                    scale_fp8_swz: DeviceBuf::alloc(16).unwrap(),
                    row_scale: d_rsc,
                    wm: Some(d_wm),
                    sm: Some(d_sm),
                    n: n as i32,
                    k: k as i32,
                };
                let cublas = CublasHandle::new().unwrap();
                cublas.linear_nvfp4_nt(m as i32, &nv_mma, da.as_ptr(), dc_tiled.as_mut_ptr(), true, &dummy_scratch).unwrap();
                crate::cuda::sync().unwrap();
                let mut h_ref = vec![0.0f32; m * n];
                let mut h_tiled = vec![0.0f32; m * n];
                dc_ref.copy_to_host_slice(&mut h_ref).unwrap();
                dc_tiled.copy_to_host_slice(&mut h_tiled).unwrap();
                let max_abs = h_ref.iter().zip(h_tiled.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("D3_NVFP4_MMA m={m:2} tiled f32 max_abs={max_abs:.5}");
                assert!(max_abs < 0.05, "D3 tiled m=72 mismatch: max_abs={max_abs}");
            }
        }

        // 2. D2: launch_q2_bf16_lmhead_rescore_k3072_mma & argmax vs launch_q2_bf16_lmhead_rescore_k3072_rt
        {
            let n = 16384usize;
            let k = 3072usize;
            let w_bf16: Vec<bf16> = (0..n * k).map(|_| bf16::from_f32(next_f32() * 0.25)).collect();
            let dw_bf16 = DeviceBuf::from_bytes(unsafe {
                std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)
            }).unwrap();
            let d_q2 = DeviceBuf::alloc(n * (k / 4)).unwrap();
            let d_q2_sc = DeviceBuf::alloc(n * (k / 64) * 2).unwrap();
            unsafe {
                launch_quantize_bf16_to_q2_group64(dw_bf16.as_ptr(), d_q2.as_mut_u8_ptr(), d_q2_sc.as_mut_ptr(), n as i32, k as i32);
            }
            let d_cand = DeviceBuf::alloc(1024 * 1024).unwrap();
            for &m in &[1usize, 3, 12, 24] {
                let mut x_bf16: Vec<bf16> = (0..m * k).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
                // Plant a clear peak row for each m so argmax is unambiguous
                let mut planted = Vec::new();
                for r in 0..m {
                    let target_row = (r * 997 + 1234) % n;
                    planted.push(target_row as i32);
                    for j in 0..k {
                        x_bf16[r * k + j] = bf16::from_f32(w_bf16[target_row * k + j].to_f32() * 2.0 + next_f32() * 0.05);
                    }
                }
                let dx = DeviceBuf::from_bytes(unsafe {
                    std::slice::from_raw_parts(x_bf16.as_ptr() as *const u8, x_bf16.len() * 2)
                }).unwrap();
                let dy_ref = DeviceBuf::alloc(m * n * 4).unwrap();
                let dy_mma = DeviceBuf::alloc(m * n * 4).unwrap();
                let d_arg_ref = DeviceBuf::alloc(m * 4).unwrap();
                let d_arg_mma = DeviceBuf::alloc(m * 4).unwrap();
                unsafe {
                    let mut off = 0usize;
                    while off < m {
                        let ch = (m - off).min(8);
                        launch_q2_bf16_lmhead_rescore_k3072_rt(
                            dx.as_u8_ptr().add(off * k * 2) as *const std::ffi::c_void,
                            d_q2.as_u8_ptr(), d_q2_sc.as_ptr(), dw_bf16.as_ptr(),
                            d_cand.as_mut_i32_ptr(), dy_ref.as_mut_f32_ptr().add(off * n),
                            ch as i32, n as i32,
                        );
                        off += ch;
                    }
                    launch_argmax_batched_f32(dy_ref.as_f32_ptr(), d_arg_ref.as_mut_i32_ptr(), m as i32, n as i32);
                    launch_q2_bf16_lmhead_rescore_k3072_mma(
                        dx.as_ptr(), d_q2.as_u8_ptr(), d_q2_sc.as_ptr(), dw_bf16.as_ptr(),
                        d_cand.as_mut_i32_ptr(), dy_mma.as_mut_f32_ptr(), m as i32, n as i32,
                    );
                    launch_q2_bf16_lmhead_argmax_k3072_mma(
                        dx.as_ptr(), d_q2.as_u8_ptr(), d_q2_sc.as_ptr(), dw_bf16.as_ptr(),
                        d_cand.as_mut_i32_ptr(), d_arg_mma.as_mut_i32_ptr(), m as i32, n as i32,
                    );
                }
                crate::cuda::sync().unwrap();
                let mut h_arg_ref = vec![0i32; m];
                let mut h_arg_mma = vec![0i32; m];
                d_arg_ref.copy_to_host_slice(&mut h_arg_ref).unwrap();
                d_arg_mma.copy_to_host_slice(&mut h_arg_mma).unwrap();
                let mut h_y_ref = vec![0.0f32; m * n];
                let mut h_y_mma = vec![0.0f32; m * n];
                dy_ref.copy_to_host_slice(&mut h_y_ref).unwrap();
                dy_mma.copy_to_host_slice(&mut h_y_mma).unwrap();
                let mut arg_y_mma = vec![0i32; m];
                let mut q2_max_abs = 0.0f32;
                let mut q2_big_diffs = 0usize;
                for r in 0..m {
                    let mut bi = 0i32; let mut bv = -1e30f32;
                    for c in 0..n {
                        let v = h_y_mma[r * n + c];
                        if v > bv { bv = v; bi = c as i32; }
                        let vr = h_y_ref[r * n + c];
                        if v < -500.0 && vr < -500.0 {
                            let d = (v - vr).abs();
                            q2_max_abs = q2_max_abs.max(d);
                            if d > 0.25 { q2_big_diffs += 1; }
                        }
                    }
                    arg_y_mma[r] = bi;
                }
                eprintln!("D2_Q2_MMA m={m:2} q2_max_abs={q2_max_abs:.4} big_diffs={q2_big_diffs} ref={:?} mma_arg={:?}", &h_arg_ref[..m.min(4)], &h_arg_mma[..m.min(4)]);
                assert!(q2_max_abs < 0.25, "D2 q2 screen mismatch m={m}: q2_max_abs={q2_max_abs}");
                assert_eq!(h_arg_ref, planted, "D2 ref failed m={m}");
                assert_eq!(arg_y_mma, planted, "D2 mma_y failed m={m}");
                assert_eq!(h_arg_mma, planted, "D2 mma_arg failed m={m}");
            }

            // Flat/near-tie distribution test: forces need_full[m] == 1 in top-64 margin check
            // and verifies the zero-sync GPU fallback (rows 64..1023) matches full-1024 argmax
            // across M = 1 (parts=48), M = 3 (parts=24), M = 32 (max scratch boundary).
            for &m in &[1usize, 3, 32] {
                let x_flat: Vec<bf16> = (0..m * k).map(|_| bf16::from_f32(next_f32() * 0.25)).collect();
                let dx = DeviceBuf::from_bytes(unsafe {
                    std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, x_flat.len() * 2)
                }).unwrap();
                let dy_mma = DeviceBuf::alloc(m * n * 4).unwrap();
                let d_arg_ref = DeviceBuf::alloc(m * 4).unwrap();
                let d_arg_top64 = DeviceBuf::alloc(m * 4).unwrap();
                unsafe {
                    launch_q2_bf16_lmhead_rescore_k3072_mma(
                        dx.as_ptr(), d_q2.as_u8_ptr(), d_q2_sc.as_ptr(), dw_bf16.as_ptr(),
                        d_cand.as_mut_i32_ptr(), dy_mma.as_mut_f32_ptr(), m as i32, n as i32,
                    );
                    launch_argmax_batched_f32(dy_mma.as_f32_ptr(), d_arg_ref.as_mut_i32_ptr(), m as i32, n as i32);
                    launch_q2_bf16_lmhead_argmax_k3072_mma(
                        dx.as_ptr(), d_q2.as_u8_ptr(), d_q2_sc.as_ptr(), dw_bf16.as_ptr(),
                        d_cand.as_mut_i32_ptr(), d_arg_top64.as_mut_i32_ptr(), m as i32, n as i32,
                    );
                }
                crate::cuda::sync().unwrap();
                let mut h_arg_ref = vec![0i32; m];
                let mut h_arg_top64 = vec![0i32; m];
                d_arg_ref.copy_to_host_slice(&mut h_arg_ref).unwrap();
                d_arg_top64.copy_to_host_slice(&mut h_arg_top64).unwrap();
                let mut h_cand_full = vec![0i32; 70000];
                d_cand.copy_to_host_slice(&mut h_cand_full).unwrap();
                let triggered: usize = h_cand_full[69696..69696 + m].iter().filter(|&&v| v != 0).count();
                eprintln!("D2_Q2_FALLBACK m={m:2} triggered={triggered}/{m} ref={:?} top64={:?}", &h_arg_ref[..m.min(4)], &h_arg_top64[..m.min(4)]);
                assert!(triggered > 0, "D2 flat distribution must exercise need_full fallback (m={m})");
                assert_eq!(h_arg_top64, h_arg_ref, "D2 top64 fallback argmax mismatch at m={m}");
            }
        }

        // 3. NEW-1: nemo_wide_write_read_rmsnorm<HAS_SC=true> vs separate wide_write + 2x wide_read_rmsnorm
        {
            let t = 6usize;
            let s = 3usize;
            let d = 3072usize;
            let st_h: Vec<bf16> = (0..t * s * d).map(|_| bf16::from_f32(next_f32())).collect();
            let u_h: Vec<bf16> = (0..t * d).map(|_| bf16::from_f32(next_f32())).collect();
            let eu_h: Vec<bf16> = (0..t * d).map(|_| bf16::from_f32(next_f32())).collect();
            let wl_h: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
            let rl_h: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
            let rdl_h: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
            let nw_h: Vec<bf16> = (0..d).map(|_| bf16::from_f32(0.5 + next_f32().abs())).collect();
            let sc_rdl_h: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
            let sc_nw_h: Vec<bf16> = (0..d).map(|_| bf16::from_f32(0.5 + next_f32().abs())).collect();

            let to_dev = |v: &[bf16]| DeviceBuf::from_bytes(unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2)
            }).unwrap();
            let d_st_ref = to_dev(&st_h);
            let d_st_new = to_dev(&st_h);
            let d_u = to_dev(&u_h);
            let d_eu = to_dev(&eu_h);
            let d_wl = to_dev(&wl_h);
            let d_rl = to_dev(&rl_h);
            let d_rdl = to_dev(&rdl_h);
            let d_nw = to_dev(&nw_h);
            let d_sc_rdl = to_dev(&sc_rdl_h);
            let d_sc_nw = to_dev(&sc_nw_h);

            let d_out_ref = DeviceBuf::alloc(t * d * 2).unwrap();
            let d_sc_ref = DeviceBuf::alloc(t * d * 2).unwrap();
            let d_out_new = DeviceBuf::alloc(t * d * 2).unwrap();
            let d_sc_new = DeviceBuf::alloc(t * d * 2).unwrap();
            unsafe {
                launch_nemo_wide_write(d_st_ref.as_mut_ptr(), d_u.as_ptr(), d_eu.as_ptr(), d_wl.as_ptr(), d_rl.as_ptr(), t as i32, s as i32, d as i32, 0.5);
                launch_nemo_wide_read_rmsnorm(d_st_ref.as_ptr(), d_rdl.as_ptr(), d_nw.as_ptr(), d_out_ref.as_mut_ptr(), t as i32, s as i32, d as i32, 1e-5);
                launch_nemo_wide_read_rmsnorm(d_st_ref.as_ptr(), d_sc_rdl.as_ptr(), d_sc_nw.as_ptr(), d_sc_ref.as_mut_ptr(), t as i32, s as i32, d as i32, 1e-5);
                launch_nemo_wide_write_read_rmsnorm(
                    d_st_new.as_mut_ptr(), d_u.as_ptr(), d_eu.as_ptr(), d_wl.as_ptr(), d_rl.as_ptr(),
                    d_rdl.as_ptr(), d_nw.as_ptr(), d_out_new.as_mut_ptr(),
                    d_sc_rdl.as_ptr(), d_sc_nw.as_ptr(), d_sc_new.as_mut_ptr(),
                    t as i32, s as i32, d as i32, 0.5, 1e-5,
                );
            }
            crate::cuda::sync().unwrap();
            let mut h_o1 = vec![bf16::from_f32(0.0); t * d]; let mut h_o2 = vec![bf16::from_f32(0.0); t * d];
            let mut h_s1 = vec![bf16::from_f32(0.0); t * d]; let mut h_s2 = vec![bf16::from_f32(0.0); t * d];
            d_out_ref.copy_to_host_slice(&mut h_o1).unwrap(); d_out_new.copy_to_host_slice(&mut h_o2).unwrap();
            d_sc_ref.copy_to_host_slice(&mut h_s1).unwrap(); d_sc_new.copy_to_host_slice(&mut h_s2).unwrap();
            let mut max_o = 0.0f32; let mut max_s = 0.0f32;
            for i in 0..t * d {
                max_o = max_o.max((h_o1[i].to_f32() - h_o2[i].to_f32()).abs());
                max_s = max_s.max((h_s1[i].to_f32() - h_s2[i].to_f32()).abs());
            }
            eprintln!("NEW1_WIDE_SC max_o={max_o:.6} max_s={max_s:.6}");
            assert!(max_o < 1e-2 && max_s < 1e-2, "NEW1 mismatch: max_o={max_o} max_s={max_s}");
        }

        // 4. D1: launch_nemo_mxfp4_moe_w1_relu2_grouped_k768 (cnt=1, 3, 8, 17) vs launch_nemo_mxfp4_moe_w1_relu2
        {
            let t = 29usize;
            let e = 512usize;
            let topk = 10usize;
            let lat = 768usize;
            let e_hid = 4096usize;
            let clamp_scale = 16.0f32;
            let h_x: Vec<bf16> = (0..t * lat).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
            // Craft topk_ids so experts have cnt=1, 3, 8, 17!
            let mut h_ids = vec![0i32; t * topk];
            for tok in 0..t {
                for k in 0..topk {
                    h_ids[tok * topk + k] = match k {
                        0 => (tok % 2) as i32,              // experts 0 (cnt=15), 1 (cnt=14)
                        1 => (2 + tok % 4) as i32,          // cnt=7..8
                        2 => (6 + tok % 10) as i32,         // cnt=2..3
                        _ => (20 + (tok * 7 + k) % 480) as i32, // mostly cnt=1
                    };
                }
            }
            let h_w1: Vec<u8> = (0..e * e_hid * (lat / 2)).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let h_w1_sc: Vec<u8> = (0..e * e_hid * (lat / 32)).map(|i| (124 + (i % 5)) as u8).collect();
            let d_x = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_x.as_ptr() as *const u8, h_x.len() * 2) }).unwrap();
            let d_ids = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_ids.as_ptr() as *const u8, h_ids.len() * 4) }).unwrap();
            let d_w1 = DeviceBuf::from_bytes(&h_w1).unwrap();
            let d_w1_sc = DeviceBuf::from_bytes(&h_w1_sc).unwrap();
            let d_counts = DeviceBuf::alloc(e * 4).unwrap();
            let d_offsets = DeviceBuf::alloc((e + 1) * 4).unwrap();
            let d_sorted = DeviceBuf::alloc(t * topk * 4).unwrap();
            let d_mid_ref = DeviceBuf::alloc(t * topk * e_hid * 2).unwrap();
            let d_mid_grp = DeviceBuf::alloc(t * topk * e_hid * 2).unwrap();
            unsafe {
                launch_nemo_moe_bucket_experts(
                    d_ids.as_i32_ptr(), d_counts.as_mut_i32_ptr(), d_offsets.as_mut_i32_ptr(),
                    d_sorted.as_mut_i32_ptr(), (t * topk) as i32, e as i32,
                );
                launch_nemo_mxfp4_moe_w1_relu2(
                    d_x.as_ptr(), d_ids.as_i32_ptr(), d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                    d_mid_ref.as_mut_ptr(), t as i32, topk as i32, e_hid as i32, lat as i32, clamp_scale,
                );
                launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                    d_x.as_ptr(), d_ids.as_i32_ptr(),
                    d_counts.as_i32_ptr(), d_offsets.as_i32_ptr(), d_sorted.as_i32_ptr(),
                    d_w1.as_u8_ptr(), d_w1_sc.as_u8_ptr(),
                    d_mid_grp.as_mut_ptr(), t as i32, topk as i32, e_hid as i32, clamp_scale,
                );
            }
            crate::cuda::sync().unwrap();
            let mut r1 = vec![0u16; t * topk * e_hid];
            let mut r2 = vec![0u16; t * topk * e_hid];
            d_mid_ref.copy_to_host_slice(&mut r1).unwrap();
            d_mid_grp.copy_to_host_slice(&mut r2).unwrap();
            let diffs = r1.iter().zip(r2.iter()).filter(|(a, b)| a != b).count();
            eprintln!("D1_MOE_W1_GROUPED bitwise_diffs={diffs}/{}", r1.len());
            assert_eq!(diffs, 0, "D1 mismatch: {diffs} diffs");
        }
    }

    /// Key-parallel DSA attention vs the single-CTA kernel and an f64 host reference.
    #[test]
    fn test_dsa_attn_split_parity() {
        let _guard = crate::gen_defaults::test_support::lock_global_state();
        crate::cuda::init_device(0).unwrap();
        let (hq, d, topk, ctx) = (16usize, 256usize, 2048usize, 3000usize);
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 24) as f32 };
        let bytes = |v: &[u8]| { let b = DeviceBuf::alloc(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
        fn raw<T>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        }
        // E4M3 magnitudes up to 15.0 (0x57..), random sign.
        let mut fp8 = |n: usize| -> Vec<u8> { (0..n).map(|_| { let r = (rnd() * 256.0) as u8; (r & 0x80) | (0x28 + (r & 0x7f) % 0x30) }).collect() };
        let dec8 = |x: u8| -> f64 {
            let (e, m) = (((x >> 3) & 15) as i32, (x & 7) as f64);
            let v = if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) };
            if x & 0x80 != 0 { -v } else { v }
        };
        let lut: Vec<f64> = (0..=255u8).map(dec8).collect();
        for &(b, step_t, start) in &[(1usize, 1usize, 0usize), (1, 3, 40), (1, 1, 64), (2, 3, 700), (1, 1, 2047), (1, 4, 2500), (2, 5, 2990)] {
            let t_tot = b * step_t;
            let (kc, vc): (Vec<_>, Vec<_>) = (0..b).map(|_| (fp8(ctx * d), fp8(ctx * d))).unzip();
            let sc: Vec<f32> = (0..ctx).map(|i| 0.02 + 0.0001 * (i % 97) as f32).collect();
            let qh: Vec<half::bf16> = fp8(t_tot * hq * d).iter().map(|&x| half::bf16::from_f64(dec8(x) * 0.5)).collect();
            // Distinct positions per row, as the top-k selector emits them.
            let tk: Vec<i32> = (0..t_tot).flat_map(|r| { let n = start + r % step_t + 1; (0..topk).map(move |i| if n > topk { ((i * 1009 + r) % n) as i32 } else { -1 }) }).collect();
            let gcd_ok = |n: usize| n % 1009 != 0;
            assert!((0..step_t).all(|t| start + t + 1 <= topk || gcd_ok(start + t + 1)));
            let (kd, vd): (Vec<_>, Vec<_>) = (kc.iter().map(|v| bytes(v)).collect(), vc.iter().map(|v| bytes(v)).collect());
            let (scd, qd, tkd) = (bytes(raw(&sc)), bytes(raw(&qh)), bytes(raw(&tk)));
            let ptrs = |v: &[DeviceBuf]| bytes(raw(&v.iter().map(|x| x.as_ptr() as u64).collect::<Vec<_>>()));
            let (kp, vp) = (ptrs(&kd), ptrs(&vd));
            let sp = bytes(raw(&vec![scd.as_ptr() as u64; b]));
            let ss = bytes(raw(&vec![start as i32; b]));
            let fl = bytes(raw(&vec![1i32; b]));
            let part = DeviceBuf::alloc(t_tot * 32 * hq * 258 * 4).unwrap();
            let mut outs = Vec::new();
            for split in [false, true] {
                let o = DeviceBuf::alloc(t_tot * hq * d * 2).unwrap();
                unsafe {
                    launch_nemo_dsa_mqa_attn_batched_fp8(
                        qd.as_ptr(), kp.as_ptr() as *const *const u8, vp.as_ptr() as *const *const u8,
                        sp.as_ptr() as *const *const f32, sp.as_ptr() as *const *const f32,
                        ss.as_i32_ptr(), tkd.as_i32_ptr(), fl.as_i32_ptr(), o.as_mut_ptr(),
                        b as i32, step_t as i32, hq as i32, d as i32, topk as i32, 1.0 / 16.0, (hq * d) as i32,
                        if split { part.as_mut_ptr() } else { std::ptr::null_mut() }, part.len_bytes(),
                    );
                }
                let mut h = vec![half::bf16::ZERO; t_tot * hq * d];
                o.copy_to_host_slice(&mut h).unwrap();
                outs.push(h);
            }
            let (mut e_old, mut e_new, mut rn) = (0f64, 0f64, 0f64);
            for r in 0..t_tot {
                let n = start + r % step_t + 1;
                let keys: Vec<usize> = if n > topk { tk[r * topk..][..topk].iter().map(|&x| x as usize).collect() } else { (0..n).collect() };
                for h in 0..hq {
                    let q: Vec<f64> = qh[(r * hq + h) * d..][..d].iter().map(|x| x.to_f64()).collect();
                    let kb = &kc[r / step_t]; let vb = &vc[r / step_t];
                    let s: Vec<f64> = keys.iter().map(|&p| (0..d).map(|i| q[i] * lut[kb[p * d + i] as usize]).sum::<f64>() * sc[p] as f64 / 16.0).collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let l: f64 = w.iter().sum();
                    for i in 0..d {
                        let v: f64 = keys.iter().zip(&w).map(|(&p, w)| w * sc[p] as f64 * lut[vb[p * d + i] as usize]).sum::<f64>() / l;
                        let at = (r * hq + h) * d + i;
                        e_old += (outs[0][at].to_f64() - v).powi(2);
                        e_new += (outs[1][at].to_f64() - v).powi(2);
                        rn += v * v;
                    }
                }
            }
            let (e_old, e_new) = ((e_old / rn).sqrt(), (e_new / rn).sqrt());
            let bitwise = outs[0].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("DSA_SPLIT B={} step_t={} start={} rel_err old={:.2e} split={:.2e} bitwise={}", b, step_t, start, e_old, e_new, bitwise);
            if start + step_t <= 64 { assert!(bitwise); }
            assert!(e_new < 5e-3 && e_new <= e_old * 1.05, "split kernel less accurate");
        }
    }

    /// Multi-CTA top-k and Tensor-Core indexer vs the old kernels and an f64 host reference.
    #[test]
    fn test_dsa_topk_indexer_split_parity() {
        let _guard = crate::gen_defaults::test_support::lock_global_state();
        crate::cuda::init_device(0).unwrap();
        fn dev<T>(v: &[T]) -> DeviceBuf {
            DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }).unwrap()
        }
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 24) as f32 };
        let dec8 = |x: u8| -> f64 {
            let (e, m) = (((x >> 3) & 15) as i32, (x & 7) as f64);
            let v = if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) };
            if x & 0x80 != 0 { -v } else { v }
        };
        let lut: Vec<f64> = (0..=255u8).map(dec8).collect();
        let (ctx, k) = (40000usize, 2048usize);
        let kc: Vec<u8> = (0..ctx * 128).map(|_| { let r = (rnd() * 256.0) as u8; (r & 0x80) | (0x20 + (r & 0x7f) % 0x38) }).collect();
        let ks: Vec<f32> = (0..ctx).map(|_| 0.01 + 0.02 * rnd()).collect();
        let (kd, ksd) = (dev(&kc), dev(&ks));
        let part = DeviceBuf::alloc(32 * 32 * 2048).unwrap();
        // (B, step_t, start, flags): below K, crossing K, unaligned lengths, a slot without top-k, step_t 16.
        for &(b, step_t, start, off_slot) in &[(1usize, 1usize, 2600usize, false), (1, 3, 2047, false), (2, 3, 5001, true), (1, 8, 39990, false), (1, 16, 33003, false)] {
            let (rows, stride) = (b * step_t, ctx);
            let q: Vec<half::bf16> = (0..rows * 512).map(|_| half::bf16::from_f32(rnd() * 2.0 - 1.0)).collect();
            let w: Vec<half::bf16> = (0..rows * 4).map(|_| half::bf16::from_f32(rnd() - 0.3)).collect();
            let flags: Vec<i32> = (0..b).map(|i| if off_slot && i == 1 { 0 } else { 1 }).collect();
            let (qd, wd, fd) = (dev(&q), dev(&w), dev(&flags));
            let (kp, sp, ss) = (dev(&vec![kd.as_ptr() as u64; b]), dev(&vec![ksd.as_ptr() as u64; b]), dev(&vec![start as i32; b]));
            let run = |split: &str| -> (Vec<f32>, Vec<i32>) {
                std::env::set_var("NEMO_DSA_SPLIT", split);
                let sc = dev(&vec![0f32; rows * stride]);
                let ids = dev(&vec![-7i32; rows * k]);
                unsafe {
                    launch_nemo_dsa_indexer_scores_batched_fp8(
                        qd.as_ptr(), wd.as_ptr(), kp.as_ptr() as *const *const u8, sp.as_ptr() as *const *const f32,
                        ss.as_i32_ptr(), fd.as_i32_ptr(), sc.as_mut_f32_ptr(), b as i32, step_t as i32, 4, 128, stride as i32, 0.0442,
                    );
                    launch_nemo_dsa_topk_select_batched(
                        sc.as_f32_ptr(), ss.as_i32_ptr(), fd.as_i32_ptr(), ids.as_mut_i32_ptr(),
                        b as i32, step_t as i32, stride as i32, k as i32, part.as_mut_ptr(), part.len_bytes(),
                    );
                }
                let (mut hs, mut hi) = (vec![0f32; rows * stride], vec![0i32; rows * k]);
                sc.copy_to_host_slice(&mut hs).unwrap();
                ids.copy_to_host_slice(&mut hi).unwrap();
                std::env::remove_var("NEMO_DSA_SPLIT");
                (hs, hi)
            };
            let (old_s, old_i) = run("0");
            let (new_s, new_i) = run("1");
            assert_eq!(new_i, run("1").1, "top-k must be deterministic");
            let (mut e_old, mut e_new, mut rn, mut overlap, mut n_sel) = (0f64, 0f64, 0f64, 0usize, 0usize);
            for r in 0..rows {
                let n = start + r % step_t + 1;
                if flags[r / step_t] == 0 {
                    assert!(new_i[r * k..][..k].iter().all(|&x| x == -7) && new_s[r * stride..][..n].iter().all(|&x| x == 0.0));
                    continue;
                }
                for j in (0..n).step_by(7).chain([n - 1]) {
                    let v: f64 = (0..4).map(|h| {
                        let dot: f64 = (0..128).map(|i| q[(r * 4 + h) * 128 + i].to_f64() * lut[kc[j * 128 + i] as usize]).sum();
                        w[r * 4 + h].to_f64() * 0.0442f32 as f64 * (dot.max(0.0) * ks[j] as f64)
                    }).sum();
                    e_old += (old_s[r * stride + j] as f64 - v).powi(2);
                    e_new += (new_s[r * stride + j] as f64 - v).powi(2);
                    rn += v * v;
                }
                let s = &new_s[r * stride..][..n];
                let sel = &new_i[r * k..][..k];
                if n <= k {
                    assert!((0..k).all(|i| sel[i] == if i < n { i as i32 } else { -1 }));
                    continue;
                }
                let set: std::collections::HashSet<i32> = sel.iter().cloned().collect();
                assert!(set.len() == k && sel.iter().all(|&x| x >= 0 && (x as usize) < n), "ids must be distinct and in range");
                // Only the split bin may be cut: no dropped key beats a kept key by more than one bin.
                let (lo, hi) = s.iter().fold((f32::MAX, f32::MIN), |a, &x| (a.0.min(x), a.1.max(x)));
                let kept = sel.iter().map(|&x| s[x as usize]).fold(f32::MAX, f32::min);
                let dropped = (0..n).filter(|&x| !set.contains(&(x as i32))).map(|x| s[x]).fold(f32::MIN, f32::max);
                assert!(dropped - kept <= (hi - lo) / 255.0 * 1.001, "row {} kept {} dropped {}", r, kept, dropped);
                overlap += old_i[r * k..][..k].iter().filter(|x| set.contains(x)).count();
                n_sel += k;
            }
            let (e_old, e_new) = ((e_old / rn).sqrt(), (e_new / rn).sqrt());
            println!("DSA_TOPK B={} step_t={} start={} score rel_err old={:.2e} tc={:.2e} | same ids {}/{}", b, step_t, start, e_old, e_new, overlap, n_sel);
            assert!(e_new < 1e-6 && e_new < e_old * 4.0 + 1e-7);
        }
    }

    #[test]
    fn test_gdp_pipeline_bitwise_parity() {
        use half::bf16;
        let _guard = crate::gen_defaults::test_support::lock_global_state();
        let (t, h) = (2048usize, 24usize);
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let mut bf = |n: usize, s: f32| -> DeviceBuf {
            let v: Vec<bf16> = (0..n).map(|_| bf16::from_f32(next_f32() * s)).collect();
            DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n * 2) }).unwrap()
        };
        let qkvz = bf(t * 18432, 0.5);
        let (wq, wk, wv) = (bf(3072 * 4, 0.5), bf(9216 * 4, 0.5), bf(4608 * 4, 0.5));
        let (cq0, ck0, cv0) = (bf(3072 * 3, 0.5), bf(9216 * 3, 0.5), bf(4608 * 3, 0.5));
        let f32s = |v: Vec<f32>| DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
        let g = f32s((0..t * h).map(|i| -0.001 - 0.01 * ((i * 37 % 101) as f32 / 101.0)).collect());
        let beta = f32s((0..t * h * 3).map(|i| 0.1 + 0.3 * ((i * 53 % 97) as f32 / 97.0)).collect());
        let row_scale = f32s((0..t).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect());
        let col_scale = f32s((0..18432).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect());
        let scratch = DeviceBuf::alloc(96 * 1024 * 1024).unwrap();

        // Pipelined 16 KiB-SMEM path vs the serial NEMO_GDP_PIPE=0 path: full and partial last
        // sub-batches (2048, 208, 192, 96) and a single un-pipelined sub-batch (80, 32).
        for &tt in &[t, 208, 192, 96, 80, 32] {
            let run = |pipe: &str| -> (Vec<u16>, Vec<u32>, Vec<u16>, f64) {
                std::env::set_var("NEMO_GDP_PIPE", pipe);
                let out = DeviceBuf::alloc(tt * h * 64 * 2).unwrap();
                let state = DeviceBuf::alloc(h * 128 * 64 * 4).unwrap();
                let (cq, ck, cv) = (
                    DeviceBuf::alloc(cq0.len_bytes()).unwrap(),
                    DeviceBuf::alloc(ck0.len_bytes()).unwrap(),
                    DeviceBuf::alloc(cv0.len_bytes()).unwrap(),
                );
                let reps = std::env::var("NEMO_TEST_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3usize);
                let mut times = Vec::with_capacity(reps);
                for _ in 0..reps {
                    state.zero().unwrap();
                    cq.copy_from_raw_device(cq0.as_ptr(), cq0.len_bytes()).unwrap();
                    ck.copy_from_raw_device(ck0.as_ptr(), ck0.len_bytes()).unwrap();
                    cv.copy_from_raw_device(cv0.as_ptr(), cv0.len_bytes()).unwrap();
                    crate::cuda::sync().unwrap();
                    let t0 = std::time::Instant::now();
                    unsafe {
                        launch_nemo_gdp_prefill_wy_fused_conv(
                            qkvz.as_ptr(), row_scale.as_f32_ptr(), col_scale.as_f32_ptr(), 1,
                            cq.as_mut_ptr(), ck.as_mut_ptr(), cv.as_mut_ptr(),
                            wq.as_ptr(), wk.as_ptr(), wv.as_ptr(),
                            g.as_f32_ptr(), beta.as_f32_ptr(),
                            state.as_mut_f32_ptr(), out.as_mut_ptr(),
                            scratch.as_mut_ptr(), std::ptr::null_mut(), tt as i32, h as i32,
                        );
                    }
                    crate::cuda::sync().unwrap();
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                std::env::remove_var("NEMO_GDP_PIPE");
                let mut ho = vec![0u16; tt * h * 64];
                let mut hs = vec![0u32; h * 128 * 64];
                let mut hc = vec![0u16; 9216 * 3];
                out.copy_to_host_slice(&mut ho).unwrap();
                state.copy_to_host_slice(&mut hs).unwrap();
                ck.copy_to_host_slice(&mut hc).unwrap();
                times.sort_by(|x, y| x.total_cmp(y));
                (ho, hs, hc, times[reps / 2])
            };
            let a = run("0");
            let b = run("1");
            let nonzero = a.0.iter().filter(|&&x| x & 0x7fff != 0).count();
            let finite = a.0.iter().all(|&x| bf16::from_bits(x).is_finite());
            eprintln!("GDP_PIPE T={tt} serial={:.3}ms pipe={:.3}ms nonzero={nonzero}/{} finite={finite}", a.3, b.3, a.0.len());
            assert!(finite && nonzero * 2 > a.0.len());
            assert!(a.0 == b.0, "GDP pipeline output differs at T={tt}");
            assert!(a.1 == b.1, "GDP pipeline state differs at T={tt}");
            assert!(a.2 == b.2, "GDP pipeline conv state differs at T={tt}");
        }
    }

    #[test]
    fn test_gdp_replay_hist_parity() {
        use half::bf16;
        let mut seed = 0xD250_BEEF_1234_5678u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        };

        let b = 2usize;
        let step_t = 4usize; // MTP-3 verify (pos=0, 1, 2)
        let h = 24usize;
        let nh = 3usize;
        let dk = 128usize;
        let dv = 64usize;
        let n_gdp = 2usize;
        let ssm_elems = h * dk * dv;
        let ssm_bytes = ssm_elems * 4;
        let rp_stride = 4 + nh * 192;
        let ssm_hist_bytes = ssm_bytes + (NEMO_MAX_VERIFY_T.saturating_sub(2)) * h * rp_stride * 4;

        let h_init: Vec<f32> = (0..b * n_gdp * ssm_elems).map(|_| next_f32() * 0.2).collect();
        let h_q: Vec<bf16> = (0..b * step_t * h * dk).map(|_| bf16::from_f32(next_f32() * 0.3)).collect();
        let h_k: Vec<bf16> = (0..b * step_t * h * nh * dk).map(|_| bf16::from_f32(next_f32() * 0.3)).collect();
        let h_v: Vec<bf16> = (0..b * step_t * h * nh * dv).map(|_| bf16::from_f32(next_f32() * 0.3)).collect();
        let h_g: Vec<f32> = (0..b * step_t * h).map(|_| -0.05 - next_f32().abs() * 0.3).collect();
        let h_beta: Vec<f32> = (0..b * step_t * h * nh).map(|_| 0.1 + next_f32().abs() * 0.5).collect();

        let dq = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_q.as_ptr() as *const u8, h_q.len() * 2) }).unwrap();
        let dk_buf = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_k.as_ptr() as *const u8, h_k.len() * 2) }).unwrap();
        let dv_buf = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_v.as_ptr() as *const u8, h_v.len() * 2) }).unwrap();
        let dg = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_g.as_ptr() as *const u8, h_g.len() * 4) }).unwrap();
        let dbeta = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_beta.as_ptr() as *const u8, h_beta.len() * 4) }).unwrap();
        let dout = DeviceBuf::alloc(b * step_t * h * dv * 2).unwrap();

        // Allocate per-slot, per-layer SSM state + compact hist + dummy conv hist (for restore_entries layout)
        let mut ssm_bufs: Vec<Vec<DeviceBuf>> = Vec::new();
        let mut hist_bufs: Vec<Vec<DeviceBuf>> = Vec::new();
        let mut conv_dsts: Vec<Vec<DeviceBuf>> = Vec::new();
        let mut conv_hists: Vec<Vec<DeviceBuf>> = Vec::new();
        let mut restore_entries_dev: Vec<DeviceBuf> = Vec::new();
        for slot in 0..b {
            let mut sb = Vec::new();
            let mut hb = Vec::new();
            let mut cd = Vec::new();
            let mut ch = Vec::new();
            for l in 0..n_gdp {
                let off = (slot * n_gdp + l) * ssm_elems;
                let sbuf = DeviceBuf::from_bytes(unsafe {
                    std::slice::from_raw_parts(h_init[off..off + ssm_elems].as_ptr() as *const u8, ssm_bytes)
                }).unwrap();
                sb.push(sbuf);
                hb.push(DeviceBuf::alloc(ssm_hist_bytes).unwrap());
                for _ in 0..3 {
                    cd.push(DeviceBuf::alloc(256).unwrap());
                    ch.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * 256).unwrap());
                }
            }
            let mut entries = Vec::with_capacity(n_gdp * 4 * 3);
            for l in 0..n_gdp {
                entries.push(sb[l].as_ptr() as u64);
                entries.push(hb[l].as_ptr() as u64);
                entries.push(ssm_bytes as u64);
            }
            for i in 0..n_gdp * 3 {
                entries.push(cd[i].as_ptr() as u64);
                entries.push(ch[i].as_ptr() as u64);
                entries.push(256u64);
            }
            let dent = DeviceBuf::from_bytes(unsafe {
                std::slice::from_raw_parts(entries.as_ptr() as *const u8, entries.len() * 8)
            }).unwrap();
            ssm_bufs.push(sb);
            hist_bufs.push(hb);
            conv_dsts.push(cd);
            conv_hists.push(ch);
            restore_entries_dev.push(dent);
        }

        // Run step_t=4 with hist recording on each layer
        for l in 0..n_gdp {
            let s_ptrs: Vec<u64> = (0..b).map(|slot| ssm_bufs[slot][l].as_ptr() as u64).collect();
            let h_ptrs: Vec<u64> = (0..b).map(|slot| hist_bufs[slot][l].as_ptr() as u64).collect();
            let d_sptrs = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(s_ptrs.as_ptr() as *const u8, s_ptrs.len() * 8) }).unwrap();
            let d_hptrs = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(h_ptrs.as_ptr() as *const u8, h_ptrs.len() * 8) }).unwrap();
            unsafe {
                launch_nemo_gdp_recurrent_batched(
                    dq.as_ptr(), dk_buf.as_ptr(), dv_buf.as_ptr(),
                    dg.as_f32_ptr(), dbeta.as_f32_ptr(),
                    d_sptrs.as_ptr() as *const *mut f32,
                    d_hptrs.as_ptr() as *const *mut f32,
                    dout.as_mut_ptr(),
                    b as i32, step_t as i32, h as i32, nh as i32,
                );
            }
        }
        crate::cuda::sync().unwrap();

        // For each pos in 0..=2, restore from hist and compare bitwise against fresh step_t=(pos+1) reference!
        for pos in 0..=2usize {
            let ref_t = pos + 1;
            // Pack first ref_t steps of each slot contiguously for reference batched run
            let mut rq = Vec::with_capacity(b * ref_t * h * dk);
            let mut rk = Vec::with_capacity(b * ref_t * h * nh * dk);
            let mut rv = Vec::with_capacity(b * ref_t * h * nh * dv);
            let mut rg = Vec::with_capacity(b * ref_t * h);
            let mut rb = Vec::with_capacity(b * ref_t * h * nh);
            for slot in 0..b {
                rq.extend_from_slice(&h_q[slot * step_t * h * dk..(slot * step_t + ref_t) * h * dk]);
                rk.extend_from_slice(&h_k[slot * step_t * h * nh * dk..(slot * step_t + ref_t) * h * nh * dk]);
                rv.extend_from_slice(&h_v[slot * step_t * h * nh * dv..(slot * step_t + ref_t) * h * nh * dv]);
                rg.extend_from_slice(&h_g[slot * step_t * h..(slot * step_t + ref_t) * h]);
                rb.extend_from_slice(&h_beta[slot * step_t * h * nh..(slot * step_t + ref_t) * h * nh]);
            }
            let drq = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(rq.as_ptr() as *const u8, rq.len() * 2) }).unwrap();
            let drk = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(rk.as_ptr() as *const u8, rk.len() * 2) }).unwrap();
            let drv = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(rv.as_ptr() as *const u8, rv.len() * 2) }).unwrap();
            let drg = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(rg.as_ptr() as *const u8, rg.len() * 4) }).unwrap();
            let drb = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(rb.as_ptr() as *const u8, rb.len() * 4) }).unwrap();

            for slot in 0..b {
                unsafe {
                    launch_nemo_restore_gdp_hist(
                        restore_entries_dev[slot].as_ptr() as *const u64,
                        n_gdp as i32, h as i32, nh as i32, pos as i32,
                    );
                }
            }
            crate::cuda::sync().unwrap();

            for l in 0..n_gdp {
                let mut ref_bufs = Vec::new();
                for slot in 0..b {
                    let off = (slot * n_gdp + l) * ssm_elems;
                    ref_bufs.push(DeviceBuf::from_bytes(unsafe {
                        std::slice::from_raw_parts(h_init[off..off + ssm_elems].as_ptr() as *const u8, ssm_bytes)
                    }).unwrap());
                }
                let s_ptrs: Vec<u64> = (0..b).map(|slot| ref_bufs[slot].as_ptr() as u64).collect();
                let d_sptrs = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(s_ptrs.as_ptr() as *const u8, s_ptrs.len() * 8) }).unwrap();
                unsafe {
                    launch_nemo_gdp_recurrent_batched(
                        drq.as_ptr(), drk.as_ptr(), drv.as_ptr(),
                        drg.as_f32_ptr(), drb.as_f32_ptr(),
                        d_sptrs.as_ptr() as *const *mut f32,
                        std::ptr::null(),
                        dout.as_mut_ptr(),
                        b as i32, ref_t as i32, h as i32, nh as i32,
                    );
                }
                crate::cuda::sync().unwrap();

                for slot in 0..b {
                    let mut got = vec![0.0f32; ssm_elems];
                    let mut exp = vec![0.0f32; ssm_elems];
                    ssm_bufs[slot][l].copy_to_host_slice(&mut got).unwrap();
                    ref_bufs[slot].copy_to_host_slice(&mut exp).unwrap();
                    let max_abs = got.iter().zip(exp.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    eprintln!("D2_5_GDP_REPLAY pos={pos} layer={l} slot={slot} max_abs={max_abs:.8}");
                    assert_eq!(max_abs, 0.0, "D2-5 GDP replay mismatch at pos={pos} layer={l} slot={slot}: max_abs={max_abs}");
                }
            }
        }
        let _ = (conv_dsts, conv_hists);
    }

    #[test]
    fn test_wide_write_read_rmsnorm_mxfp8_parity() {
        use half::bf16;
        let mut seed = 0x0002_4444_ABCD_EF01u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        };

        let t = 135usize; // non-multiple of 128 -> exercises padded zero-scale tail rows!
        let padded_t = ((t + 127) / 128) * 128;
        let s = 3usize;
        let d = 3072usize;
        let max_forget = 0.25f32;
        let eps = 1e-6f32;

        let h_st: Vec<bf16> = (0..t * s * d).map(|_| bf16::from_f32(next_f32() * 0.5)).collect();
        let h_u: Vec<bf16> = (0..t * d).map(|_| bf16::from_f32(next_f32() * 0.3)).collect();
        let h_eu: Vec<bf16> = (0..t * d).map(|_| bf16::from_f32(next_f32() * 0.2)).collect();
        let h_wl: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
        let h_rl: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
        let h_rd: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
        let h_nw: Vec<bf16> = (0..d).map(|_| bf16::from_f32(1.0 + next_f32() * 0.2)).collect();
        let h_sc_rd: Vec<bf16> = (0..s).map(|_| bf16::from_f32(next_f32())).collect();
        let h_sc_nw: Vec<bf16> = (0..d).map(|_| bf16::from_f32(1.0 + next_f32() * 0.2)).collect();

        let to_dev = |v: &[bf16]| DeviceBuf::from_bytes(unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2)
        }).unwrap();

        let du = to_dev(&h_u);
        let deu = to_dev(&h_eu);
        let dwl = to_dev(&h_wl);
        let drl = to_dev(&h_rl);
        let drd = to_dev(&h_rd);
        let dnw = to_dev(&h_nw);
        let dsc_rd = to_dev(&h_sc_rd);
        let dsc_nw = to_dev(&h_sc_nw);

        let sc_bytes = (padded_t / 128) * (d / 128) * 512;
        for &has_sc in &[false, true] {
            let dst_ref = to_dev(&h_st);
            let dst_fused = to_dev(&h_st);
            let dout_bf16 = DeviceBuf::alloc(t * d * 2).unwrap();
            let dsc_out_ref = DeviceBuf::alloc(t * d * 2).unwrap();
            let dsc_out_fused = DeviceBuf::alloc(t * d * 2).unwrap();
            let dfp8_ref = DeviceBuf::alloc(t * d).unwrap();
            let dsc_ref = DeviceBuf::alloc(sc_bytes).unwrap();
            let dfp8_fused = DeviceBuf::alloc(t * d).unwrap();
            // Fill scale buffers with 0xAA to verify padded tail rows are actively zeroed!
            let dsc_fused = DeviceBuf::from_bytes(&vec![0xAAu8; sc_bytes]).unwrap();

            unsafe {
                launch_nemo_wide_write_read_rmsnorm(
                    dst_ref.as_mut_ptr(), du.as_ptr(), deu.as_ptr(),
                    dwl.as_ptr(), drl.as_ptr(), drd.as_ptr(), dnw.as_ptr(),
                    dout_bf16.as_mut_ptr(),
                    if has_sc { dsc_rd.as_ptr() } else { std::ptr::null() },
                    if has_sc { dsc_nw.as_ptr() } else { std::ptr::null() },
                    if has_sc { dsc_out_ref.as_mut_ptr() } else { std::ptr::null_mut() },
                    t as i32, s as i32, d as i32, max_forget, eps,
                );
                launch_quantize_bf16_to_mxfp8_swizzle(
                    dout_bf16.as_ptr(), dfp8_ref.as_mut_u8_ptr(), dsc_ref.as_mut_u8_ptr(),
                    t as i32, d as i32,
                );
                launch_nemo_wide_write_read_rmsnorm_mxfp8(
                    dst_fused.as_mut_ptr(), du.as_ptr(), deu.as_ptr(),
                    dwl.as_ptr(), drl.as_ptr(), drd.as_ptr(), dnw.as_ptr(),
                    dfp8_fused.as_mut_u8_ptr(), dsc_fused.as_mut_u8_ptr(),
                    if has_sc { dsc_rd.as_ptr() } else { std::ptr::null() },
                    if has_sc { dsc_nw.as_ptr() } else { std::ptr::null() },
                    if has_sc { dsc_out_fused.as_mut_ptr() } else { std::ptr::null_mut() },
                    t as i32, s as i32, d as i32, max_forget, eps,
                );
            }
            crate::cuda::sync().unwrap();

            // 1. Streams must match bitwise
            let mut st1 = vec![0u16; t * s * d];
            let mut st2 = vec![0u16; t * s * d];
            dst_ref.copy_to_host_slice(&mut st1).unwrap();
            dst_fused.copy_to_host_slice(&mut st2).unwrap();
            assert_eq!(st1, st2, "streams mismatch for has_sc={has_sc}");

            // 2. Shortcut output must match bitwise
            if has_sc {
                let mut sc1 = vec![0u16; t * d];
                let mut sc2 = vec![0u16; t * d];
                dsc_out_ref.copy_to_host_slice(&mut sc1).unwrap();
                dsc_out_fused.copy_to_host_slice(&mut sc2).unwrap();
                assert_eq!(sc1, sc2, "sc_out mismatch");
            }

            // 3. FP8 and swizzled UE8M0 scales match closely (only tiny f32 vs bf16 rounding diffs)
            let mut fp8_1 = vec![0u8; t * d];
            let mut fp8_2 = vec![0u8; t * d];
            let mut u8_1 = vec![0u8; sc_bytes];
            let mut u8_2 = vec![0u8; sc_bytes];
            dfp8_ref.copy_to_host_slice(&mut fp8_1).unwrap();
            dfp8_fused.copy_to_host_slice(&mut fp8_2).unwrap();
            dsc_ref.copy_to_host_slice(&mut u8_1).unwrap();
            dsc_fused.copy_to_host_slice(&mut u8_2).unwrap();
            let fp8_diffs = fp8_1.iter().zip(fp8_2.iter()).filter(|(a, b)| a != b).count();
            let sc_diffs = u8_1.iter().zip(u8_2.iter()).filter(|(a, b)| a != b).count();
            eprintln!("P2_4_WIDE_MXFP8 has_sc={has_sc} fp8_diffs={fp8_diffs}/{} sc_diffs={sc_diffs}/{sc_bytes}", fp8_1.len());
            assert!(sc_diffs * 100 < sc_bytes, "too many scale diffs: {sc_diffs}/{sc_bytes}");
            assert!(fp8_diffs * 20 < fp8_1.len(), "too many fp8 diffs: {fp8_diffs}/{}", fp8_1.len());
        }
    }

}
