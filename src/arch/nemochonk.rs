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
    cublaslt_gemm_mxfp8_nt, launch_argmax_batched_f32, launch_argmax_f32, launch_embed_lookup_bf16,
    launch_nemo_add_rmsnorm_bf16, launch_nemo_bf16_to_f32,
    launch_nemo_causal_conv1d_silu, launch_nemo_clamped_relu2, launch_nemo_concat_2x_bf16,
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
    launch_nemo_gdp_recurrent, launch_nemo_gdp_recurrent_batched,
    launch_nemo_kv_write_batched_bf16, launch_nemo_kv_write_batched_fp8, launch_nemo_kv_write_bf16,
    launch_nemo_kv_write_fp8, launch_nemo_kv_write_from_qkv_batched_bf16,
    launch_nemo_kv_write_from_qkv_batched_fp8, launch_nemo_kv_write_from_qkv_bf16,
    launch_nemo_kv_write_from_qkv_fp8, launch_nemo_layernorm_affine, launch_nemo_moe_bucket_experts,
    launch_nemo_moe_reduce_slots_bf16, launch_nemo_mtp_norm_concat_bf16,
    launch_nemo_dequant_mxfp4_col_to_bf16,
    launch_nemo_mxfp4_col_to_mxfp8_swizzle,
    launch_nemo_mxfp4_moe_prefill_multi, launch_nemo_mxfp4_moe_prefill_mxf8f4,
    launch_nemo_mxfp4_moe_w1_relu2, launch_nemo_mxfp4_moe_w1_relu2_grouped_k768,
    launch_nemo_mxfp4_moe_w2_accum, launch_nemo_mxfp4_moe_w2_col_sparse_k4096,
    launch_nemo_mxfp4_moe_w2_col_unique_sparse_k4096, launch_nemo_mxfp4_moe_w2_unique_k4096,
    launch_nemo_mxfp4_to_mxfp8_swizzle, launch_nemo_restore_gdp_hist, launch_nemo_rmsnorm_gated,
    launch_nemo_scatter_add_weighted_f32, launch_nemo_scatter_rows_bf16,
    launch_nemo_sigmoid_bias_topk, launch_nemo_split_qkvz_bf16,
    launch_nemo_split_qkvz_conv1d_prefill_scaled,
    launch_nemo_split_qkvz_conv1d_silu_batched,
    launch_nemo_transpose_mxfp4_experts_inplace,
    launch_nemo_wide_init_from_emb,
    launch_nemo_wide_read_rmsnorm, launch_nemo_wide_read_rmsnorm_copy, launch_nemo_wide_write,
    launch_nemo_wide_write_read_rmsnorm,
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

/// `-` sublayer: Dense Squared-ReLU FFN (FP8).
pub struct NemoDenseFfnWeights {
    pub norm: DeviceBuf,
    pub conn: NemoWideResidualWeights,
    pub w1: LinearWeight, // [12288, 3072]
    pub w2: LinearWeight, // [3072, 12288]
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
    pub experts_w2: Mxfp4Weight,           // stacked [512, 768, 2048] U8 + [512, 768, 128] UE8M0
    pub shared_w1: LinearWeight,           // [4096, 3072]
    pub shared_w2: LinearWeight,           // [3072, 4096]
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

pub struct NemoChonkWeights {
    pub config: NemoChonkConfig,
    pub tok_embeddings: DeviceBuf,
    pub wide_residual_readout: DeviceBuf,
    pub norm: DeviceBuf,
    pub output: LinearWeight,
    pub layers: Vec<NemoLayerWeights>,
    pub mtp: Option<NemoMtpWeights>,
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
            _ => (LinearDtype::Dual, LinearDtype::Fp8, LinearDtype::Dual), // selective Dual W4A16 on GDP + FFN + MoE shared/latent (DSA stays FP8)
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
                    idx_wq_b: st.upload_device_linear(&format!("{}.attention.indexer.wq_b.weight", p), dsa_dtype)?,
                    idx_wk: st.upload_device(&format!("{}.attention.indexer.wk.weight", p))?,
                    idx_weights_proj: st.upload_device(&format!("{}.attention.indexer.weights_proj.weight", p))?,
                    })
                }
                NemoLayerKind::DenseFfn => NemoLayerWeights::DenseFfn(NemoDenseFfnWeights {
                    norm: st.upload_device(&format!("{}.ffn_norm.weight", p))?,
                    conn: NemoWideResidualWeights::load(&st, &format!("{}.ffn_connection", p))?,
                    w1: st.upload_device_linear(&format!("{}.ffn.ffn.w1.weight", p), ffn_dtype)?,
                    w2: st.upload_device_linear(&format!("{}.ffn.ffn.w2.weight", p), ffn_dtype)?,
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
                    experts_w2: st.upload_device_mxfp4_experts_stacked(&mp, "w2", config.moe.num_experts)?,
                    shared_w1: st.upload_device_linear(&format!("{}.shared_experts.w1.weight", mp), ffn_dtype)?,
                    shared_w2: st.upload_device_linear(&format!("{}.shared_experts.w2.weight", mp), ffn_dtype)?,
                    shortcut_pre_norm: st.upload_device(&format!("{}.shortcut_moe_pre_norm.weight", mp))?,
                    shortcut_read_logit: st.upload_device(&format!("{}.shortcut_moe_reader.read_logit", mp))?,
                    })
                }
            };
            layers.push(lw);
        }

        let mtp_dtype = if ffn_dtype == LinearDtype::Fp8 { LinearDtype::Fp8 } else { LinearDtype::Nvfp4 };
        let mtp = if config.mtp.is_some() {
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

        tracing::info!(
            "Loaded NemoChonk weights: {} sublayers (dim={}, experts={}, top_k={}, latent={}, mtp={}, sparse_fc2={})",
            layers.len(),
            config.dim,
            config.moe.num_experts,
            config.moe.num_experts_per_tok,
            config.moe.expert_latent_dim,
            mtp.is_some(),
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
            w2_is_col,
        })
    }
}

/// Maximum tokens per speculative verify step (`1` anchor + up to `7` drafts).
pub const NEMO_MAX_VERIFY_T: usize = 8;

/// Maximum concurrent resident session slots for NemoChonk-Nano-95B (tiered KV slots;
/// `4 x 1M` primary + up to `8 x 256K` secondary fits the 128 GB Spark budget).
pub const NEMO_MAX_SLOTS: usize = 12;

/// Chunk limit for direct grouped MXFP4 prefill MoE (no host sync, master weights read once).
pub const NEMO_MOE_DIRECT_PREFILL_MAX_T: usize = 128;

fn nemo_moe_group_min_t() -> usize {
    static GROUP_MIN_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GROUP_MIN_T.get_or_init(|| {
        std::env::var("NEMO_MOE_GROUP_MIN_T")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(6)
    })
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
    pub restore_entries: DeviceBuf,      // [32*4*3] u64 = (dst, src_base, n_bytes) for 1-launch GPU restore
    pub num_restore_entries: usize,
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
        for _ in 0..n_gdp {
            gdp_ssm_hist.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * ssm_bytes)?);
            gdp_conv_q_hist.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * conv_q_bytes)?);
            gdp_conv_k_hist.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * conv_k_bytes)?);
            gdp_conv_v_hist.push(DeviceBuf::alloc(NEMO_MAX_VERIFY_T * conv_v_bytes)?);
        }

        let mut entries: Vec<u64> = Vec::with_capacity(n_gdp * 4 * 3);
        for i in 0..n_gdp {
            entries.push(gdp_ssm[i].as_ptr() as u64);
            entries.push(gdp_ssm_hist[i].as_ptr() as u64);
            entries.push(gdp_ssm[i].len_bytes() as u64);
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
            num_restore_entries: n_gdp * 4,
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

    /// Zero-rollback MTP restore: single GPU kernel copies all 32 GDP layers' SSM + conv states (~0.04 ms).
    pub fn restore_gdp_from_hist(&mut self, pos: usize, new_seq_len: usize) -> Result<()> {
        unsafe {
            launch_nemo_restore_gdp_hist(
                self.restore_entries.as_ptr() as *const u64,
                self.num_restore_entries as i32,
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
    pub streams_pre_attn: DeviceBuf, // [max_t, 3, dim] BF16 (for shortcut_moe_pos1)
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
    pub dsa_q: DeviceBuf,            // [max_t, 16*256] BF16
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
    // CUDA Graph caches (keyed by shape; 1 warm-up pass then captured replay)
    pub decode_graphs: RefCell<HashMap<(usize, usize, bool, bool, bool), Option<CudaGraphExec>>>,
    pub mtp_graphs: RefCell<HashMap<(usize, bool, bool), Option<CudaGraphExec>>>,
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
            streams_pre_attn: DeviceBuf::alloc(max_t * s * d * 2)?,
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
            mtp_draft_out: DeviceBuf::alloc(4 * NEMO_MAX_SLOTS * 4)?,
            sample_ids: DeviceBuf::alloc(32 * 20 * 4)?,
            sample_vals: DeviceBuf::alloc(32 * 20 * 4)?,
            batch_ptrs: DeviceBuf::alloc(64 * 1024)?,
            batch_seq_starts: DeviceBuf::alloc(16 * 4)?,
            batch_use_topk: DeviceBuf::alloc(16 * 4)?,
            decode_graphs: RefCell::new(HashMap::new()),
            mtp_graphs: RefCell::new(HashMap::new()),
        })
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
    fn layer_write_conn(&self, idx: usize) -> (*const std::ffi::c_void, *const std::ffi::c_void) {
        match &self.weights.layers[idx] {
            NemoLayerWeights::Gdp(g) => (g.conn.write_logit.as_ptr(), g.conn.retention_logit.as_ptr()),
            NemoLayerWeights::Dsa(a) => (a.conn.write_logit.as_ptr(), a.conn.retention_logit.as_ptr()),
            NemoLayerWeights::DenseFfn(f) => (f.conn.write_logit.as_ptr(), f.conn.retention_logit.as_ptr()),
            NemoLayerWeights::Moe(m) => (m.conn.write_logit.as_ptr(), m.conn.retention_logit.as_ptr()),
        }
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
        self.forward_chunk_internal(cublas, cache, ws, tokens, compute_logits, false)
    }

    fn forward_chunk_internal(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        tokens: &[i32],
        compute_logits: bool,
        save_gdp_hist: bool,
    ) -> Result<()> {
        let t = tokens.len();
        if t == 0 || t > ws.max_t {
            bail!("NemoChonk forward_chunk: invalid T={} (max_t={})", t, ws.max_t);
        }
        if cache.seq_len + t > cache.max_ctx {
            bail!(
                "NemoChonk context overflow: seq_len {} + {} > max_ctx {}",
                cache.seq_len,
                t,
                cache.max_ctx
            );
        }

        let cfg = &self.weights.config;
        let d = cfg.dim as i32;
        let s = cfg.num_residuals() as i32;
        let ti = t as i32;
        let eps = cfg.norm_eps;
        let max_forget = 0.1f32; // params.json residual.wide_residual.retention.max_forget
        let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

        // 1. Token embeddings -> replicate into 3-stream wide residual
        let id_bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr() as *const u8, t * 4)
        };
        ws.d_token_ids.copy_from_host_async(id_bytes)?;
        unsafe {
            launch_embed_lookup_bf16(
                ws.d_token_ids.as_i32_ptr(),
                self.weights.tok_embeddings.as_ptr(),
                ws.emb.as_mut_ptr(),
                ti,
                d,
            );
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
            let cp0 = if self.layer_kinds.get(1).copied() == Some(NemoLayerKind::Moe) && cfg.moe.shortcut_moe_pos1 {
                ws.streams_pre_attn.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            unsafe {
                launch_nemo_wide_read_rmsnorm_copy(
                    ws.streams.as_ptr(), r0, n0, ws.normed.as_mut_ptr(), cp0, ti, s, d, eps,
                );
            }
        }

        for (layer_i, layer) in self.weights.layers.iter().enumerate() {
            let lt0 = if profile { let _ = crate::cuda::sync(); Some(std::time::Instant::now()) } else { None };
            let mut has_extra_out = false;

            match layer {
                NemoLayerWeights::Gdp(g) => {
                    let q_dim = h_gdp * dk;
                    let k_dim = h_gdp * nh * dk;
                    let v_dim = h_gdp * nh * dv;
                    let o_dim = h_gdp * dv;
                    let use_fused_conv_prefill = !save_gdp_hist && t >= 16;
                    let qkvz_scales = if use_fused_conv_prefill {
                        cublas.linear_weight_nt_maybe_noscale(ti, &g.w_qkvz, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), &ws.dequant_scratch)?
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
                    let use_fused_db_proj = t <= 4 && (d & 7) == 0;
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
                    unsafe {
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
                        let use_wy = !save_gdp_hist
                            && t >= 32
                            && dk == 128
                            && dv == 64
                            && nh == 3
                            && ws.dequant_scratch.len_bytes() >= 96 * 1024 * 1024
                            && std::env::var("NEMO_GDP_WY").as_deref() != Ok("0");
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
                        launch_nemo_rmsnorm_gated(
                            ws.gdp_o.as_ptr(), ws.gdp_z.as_ptr(), g.o_norm.as_ptr(),
                            ws.gdp_o_normed.as_mut_ptr(), ti, h_gdp, dv, per_head_onorm, eps,
                        );
                    }
                    let lt_wo = if let Some(tr) = lt_rec {
                        let _ = crate::cuda::sync();
                        t_gdp_rec += tr.elapsed().as_secs_f64() * 1000.0;
                        Some(std::time::Instant::now())
                    } else { None };
                    cublas.linear_weight_nt(ti, &g.wo, ws.gdp_o_normed.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    if let Some(tw) = lt_wo {
                        let _ = crate::cuda::sync();
                        t_gdp_lin += tw.elapsed().as_secs_f64() * 1000.0;
                    }
                    gdp_idx += 1;
                }

                NemoLayerWeights::Dsa(a) => {
                    let dsa_q_dim = hq * hd;
                    let dsa_q_stride = dsa_q_dim + 2 * hd;
                    cublas.linear_weight_nt(ti, &a.w_qkv, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    unsafe {
                        if cache.kv_fp8 {
                            launch_nemo_kv_write_from_qkv_fp8(
                                ws.gdp_qkvz.as_ptr(),
                                cache.dsa_k[dsa_idx].as_mut_u8_ptr(),
                                cache.dsa_v[dsa_idx].as_mut_u8_ptr(),
                                cache.dsa_k_scale[dsa_idx].as_mut_f32_ptr(),
                                cache.dsa_v_scale[dsa_idx].as_mut_f32_ptr(),
                                ti, dsa_q_dim, hd, cache.seq_len as i32,
                            );
                        } else {
                            launch_nemo_kv_write_from_qkv_bf16(
                                ws.gdp_qkvz.as_ptr(),
                                cache.dsa_k[dsa_idx].as_mut_ptr(),
                                cache.dsa_v[dsa_idx].as_mut_ptr(),
                                ti, dsa_q_dim, hd, cache.seq_len as i32,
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
                                cache.seq_len as i32,
                                cfg.dsa.norm_eps,
                            );
                        } else {
                            launch_nemo_layernorm_affine(
                                ws.dsa_idx_k_raw.as_ptr(), a.idx_k_norm_w.as_ptr(), a.idx_k_norm_b.as_ptr(),
                                ws.dsa_idx_k_norm.as_mut_ptr(), ti, idx_d, cfg.dsa.norm_eps,
                            );
                            launch_nemo_kv_write_bf16(
                                ws.dsa_idx_k_norm.as_ptr(), cache.dsa_idx_k[dsa_idx].as_mut_ptr(),
                                ti, idx_d, cache.seq_len as i32,
                            );
                        }
                    }
                    let seq_end = cache.seq_len + t;
                    let first_sparse_t = cfg.dsa.topk.saturating_sub(cache.seq_len).min(t);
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
                                    (cache.seq_len + first_sparse_t) as i32,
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
                                        (cache.seq_len + first_sparse_t + sub_off) as i32,
                                        w_scale,
                                    );
                                    launch_nemo_dsa_topk_select(
                                        ws.dsa_idx_scores.as_f32_ptr(),
                                        tk_sub,
                                        sub_t as i32,
                                        (cache.seq_len + first_sparse_t + sub_off) as i32,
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
                                            (cache.seq_len + first_sparse_t + sub_off) as i32, seq_end as i32, w_scale,
                                        );
                                    } else {
                                        launch_nemo_dsa_indexer_scores(
                                            q_sub, w_sub, cache.dsa_idx_k[dsa_idx].as_ptr(),
                                            ws.dsa_idx_scores.as_mut_f32_ptr(), sub_t as i32, idx_h, idx_d,
                                            (cache.seq_len + first_sparse_t + sub_off) as i32, seq_end as i32, w_scale,
                                        );
                                    }
                                    launch_nemo_dsa_topk_select(
                                        ws.dsa_idx_scores.as_f32_ptr(), tk_sub,
                                        sub_t as i32, (cache.seq_len + first_sparse_t + sub_off) as i32, seq_end as i32, cfg.dsa.topk as i32,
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
                                    dense_cnt as i32, hq, hd, cache.seq_len as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                );
                            } else {
                                launch_nemo_dsa_mqa_attn_bf16(
                                    ws.gdp_qkvz.as_ptr(), cache.dsa_k[dsa_idx].as_ptr(), cache.dsa_v[dsa_idx].as_ptr(),
                                    std::ptr::null(), ws.dsa_o.as_mut_ptr(),
                                    dense_cnt as i32, hq, hd, cache.seq_len as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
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
                                    t_sparse as i32, hq, hd, (cache.seq_len + first_sparse_t) as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
                                );
                            } else {
                                launch_nemo_dsa_mqa_attn_bf16(
                                    q_sp, cache.dsa_k[dsa_idx].as_ptr(), cache.dsa_v[dsa_idx].as_ptr(),
                                    ws.dsa_topk_ids.as_i32_ptr(), o_sp,
                                    t_sparse as i32, hq, hd, (cache.seq_len + first_sparse_t) as i32, cfg.dsa.topk as i32, attn_scale, dsa_q_stride,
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
                    cublas.linear_weight_nt(ti, &f.w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    unsafe {
                        launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t as i64) * (hid as i64), clamp_scale);
                    }
                    cublas.linear_weight_nt(ti, &f.w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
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

                    // Shared expert reads post-attention streams (ws.normed already computed by fused wide_write_read_rmsnorm)
                    cublas.linear_weight_nt(ti, &m.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    unsafe {
                        launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t as i64) * (e_hid as i64), clamp_scale);
                    }
                    cublas.linear_weight_nt(ti, &m.shared_w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    let lt_routed = if let Some(t0) = lt0 {
                        let _ = crate::cuda::sync();
                        t_moe_shared += t0.elapsed().as_secs_f64() * 1000.0;
                        Some(std::time::Instant::now())
                    } else { None };

                    // Routed latent MoE reads pre-attention shortcut streams (when shortcut_moe_pos1)
                    let routed_src_streams = if cfg.moe.shortcut_moe_pos1 {
                        ws.streams_pre_attn.as_ptr()
                    } else {
                        ws.streams.as_ptr()
                    };
                    unsafe {
                        launch_nemo_wide_read_rmsnorm(
                            routed_src_streams,
                            m.shortcut_read_logit.as_ptr(),
                            m.shortcut_pre_norm.as_ptr(),
                            ws.normed_shortcut.as_mut_ptr(),
                            ti, s, d, eps,
                        );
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
                    if t >= 24 && lat == 768 {
                        let mxf8f4_needed = t * (topk as usize) * (e_hid as usize + (e_hid as usize) / 32)
                            + t * ((lat as usize) * 4 + (lat as usize) + (lat as usize) / 32)
                            + 4096;
                        let use_mxf8f4 = e == 512
                            && e_hid == 4096
                            && t >= 128
                            && mxf8f4_needed <= ws.dequant_scratch.len_bytes()
                            && std::env::var("NEMO_MOE_MXF8F4").as_deref() != Ok("0");
                        let direct_grouped = !use_mxf8f4 && t <= NEMO_MOE_DIRECT_PREFILL_MAX_T && e == 512 && e_hid == 4096;
                        if use_mxf8f4 {
                            // Native Blackwell sm_120a/sm_121a mxf8f6f4 (MXFP8 act x MXFP4 weight)
                            // fused grouped MoE prefill: zero w_fp4->w_fp8 conversion, zero CPU sync!
                            unsafe {
                                launch_nemo_moe_bucket_experts(
                                    ws.topk_ids.as_i32_ptr(),
                                    ws.moe_expert_counts.as_mut_i32_ptr(),
                                    ws.moe_expert_offsets.as_mut_i32_ptr(),
                                    ws.moe_sorted_ts.as_mut_i32_ptr(),
                                    ti * topk,
                                    e,
                                );
                                launch_nemo_mxfp4_moe_prefill_mxf8f4(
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
                                    ws.dequant_scratch.as_mut_ptr(),
                                    ti,
                                    e,
                                    topk,
                                    clamp_scale,
                                    eps,
                                    if self.weights.w2_is_col { 1 } else { 0 },
                                );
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
                                    // High-occupancy single-token sparse FC2 avoids 32-reg pressure and
                                    // mask-union density blowup of 2-token unique_sparse while relying on L2 for repeats.
                                    launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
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
                    cublas.linear_weight_nt(ti, &m.routed_up_proj, ws.moe_latent_norm.as_ptr(), ws.extra_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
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
                let next_cp = if self.layer_kinds.get(layer_i + 2).copied() == Some(NemoLayerKind::Moe)
                    && cfg.moe.shortcut_moe_pos1
                {
                    ws.streams_pre_attn.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                unsafe {
                    launch_nemo_wide_write_read_rmsnorm(
                        ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                        wl, rl, next_r, next_n, ws.normed.as_mut_ptr(), next_cp,
                        ti, s, d, max_forget, eps,
                    );
                }
            } else {
                unsafe {
                    launch_nemo_wide_write(
                        ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                        wl, rl, ti, s, d, max_forget,
                    );
                }
            }
        }

        cache.seq_len += t;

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
            let cp0 = if self.layer_kinds.get(1).copied() == Some(NemoLayerKind::Moe) && cfg.moe.shortcut_moe_pos1 {
                ws.streams_pre_attn.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            unsafe {
                launch_nemo_wide_read_rmsnorm_copy(
                    ws.streams.as_ptr(), r0, n0, ws.normed.as_mut_ptr(), cp0, ti, s, d, eps,
                );
            }
        }

        for (layer_i, layer) in self.weights.layers.iter().enumerate() {
            let mut has_extra_out = false;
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
                    unsafe {
                        launch_nemo_rmsnorm_gated(
                            ws.gdp_o.as_ptr(), ws.gdp_z.as_ptr(), g.o_norm.as_ptr(),
                            ws.gdp_o_normed.as_mut_ptr(), ti, h_gdp, dv, per_head_onorm, eps,
                        );
                    }
                    cublas.linear_weight_nt(ti, &g.wo, ws.gdp_o_normed.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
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
                    cublas.linear_weight_nt(ti, &f.w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    unsafe {
                        launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t_tot as i64) * (hid as i64), clamp_scale);
                    }
                    cublas.linear_weight_nt(ti, &f.w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                }

                NemoLayerWeights::Moe(m) => {
                    let e = cfg.moe.num_experts as i32;
                    let topk = cfg.moe.num_experts_per_tok as i32;
                    let lat = cfg.moe.expert_latent_dim as i32;
                    let e_hid = cfg.moe.expert_hidden_dim as i32;

                    cublas.linear_weight_nt(ti, &m.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    unsafe {
                        launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t_tot as i64) * (e_hid as i64), clamp_scale);
                    }
                    cublas.linear_weight_nt(ti, &m.shared_w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;

                    let routed_src_streams = if cfg.moe.shortcut_moe_pos1 { ws.streams_pre_attn.as_ptr() } else { ws.streams.as_ptr() };
                    unsafe {
                        launch_nemo_wide_read_rmsnorm(
                            routed_src_streams, m.shortcut_read_logit.as_ptr(), m.shortcut_pre_norm.as_ptr(),
                            ws.normed_shortcut.as_mut_ptr(), ti, s, d, eps,
                        );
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
                    let mxf8f4_needed = t_tot * (topk as usize) * (e_hid as usize + (e_hid as usize) / 32)
                        + t_tot * ((lat as usize) * 4 + (lat as usize) + (lat as usize) / 32)
                        + 4096;
                    let use_mxf8f4 = e == 512
                        && lat == 768
                        && e_hid == 4096
                        && t_tot >= 128
                        && mxf8f4_needed <= ws.dequant_scratch.len_bytes()
                        && std::env::var("NEMO_MOE_MXF8F4").as_deref() != Ok("0");
                    if use_mxf8f4 {
                        unsafe {
                            launch_nemo_moe_bucket_experts(
                                ws.topk_ids.as_i32_ptr(),
                                ws.moe_expert_counts.as_mut_i32_ptr(),
                                ws.moe_expert_offsets.as_mut_i32_ptr(),
                                ws.moe_sorted_ts.as_mut_i32_ptr(),
                                ti * topk, e,
                            );
                            launch_nemo_mxfp4_moe_prefill_mxf8f4(
                                ws.moe_latent_in.as_ptr(), ws.moe_sorted_ts.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                ws.moe_expert_counts.as_i32_ptr(), ws.moe_expert_offsets.as_i32_ptr(),
                                m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                m.routed_norm.as_ptr(), ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_ptr(),
                                ti, e, topk, clamp_scale, eps, if self.weights.w2_is_col { 1 } else { 0 },
                            );
                        }
                    } else {
                        unsafe {
                            launch_nemo_moe_bucket_experts(
                                ws.topk_ids.as_i32_ptr(),
                                ws.moe_expert_counts.as_mut_i32_ptr(),
                                ws.moe_expert_offsets.as_mut_i32_ptr(),
                                ws.moe_sorted_ts.as_mut_i32_ptr(),
                                ti * topk, e,
                            );
                            launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                                ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                                ws.moe_expert_counts.as_i32_ptr(), ws.moe_expert_offsets.as_i32_ptr(), ws.moe_sorted_ts.as_i32_ptr(),
                                m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                ws.moe_mid.as_mut_ptr(), ti, topk, e_hid, clamp_scale,
                            );
                            if self.weights.w2_is_col {
                                launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                                    ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                    m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                                    ti, topk, lat, m.routed_norm.as_ptr(), eps,
                                );
                            } else {
                                launch_nemo_mxfp4_moe_w2_unique_k4096(
                                    ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                    ws.moe_expert_counts.as_i32_ptr(), ws.moe_expert_offsets.as_i32_ptr(), ws.moe_sorted_ts.as_i32_ptr(),
                                    m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                                    ti, topk, lat, m.routed_norm.as_ptr(), eps,
                                );
                            }
                        }
                    }
                    cublas.linear_weight_nt(ti, &m.routed_up_proj, ws.moe_latent_norm.as_ptr(), ws.extra_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    has_extra_out = true;
                }
            }

            let (wl, rl) = self.layer_write_conn(layer_i);
            let extra_ptr = if has_extra_out { ws.extra_out.as_ptr() } else { std::ptr::null() };
            if layer_i + 1 < self.weights.layers.len() {
                let (next_r, next_n) = self.layer_read_norm(layer_i + 1);
                let next_cp = if self.layer_kinds.get(layer_i + 2).copied() == Some(NemoLayerKind::Moe)
                    && cfg.moe.shortcut_moe_pos1
                {
                    ws.streams_pre_attn.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                unsafe {
                    launch_nemo_wide_write_read_rmsnorm(
                        ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                        wl, rl, next_r, next_n, ws.normed.as_mut_ptr(), next_cp,
                        ti, s, d, max_forget, eps,
                    );
                }
            } else {
                unsafe {
                    launch_nemo_wide_write(
                        ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                        wl, rl, ti, s, d, max_forget,
                    );
                }
            }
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
                let cp0 = if self.layer_kinds.get(1).copied() == Some(NemoLayerKind::Moe) && cfg.moe.shortcut_moe_pos1 {
                    ws.streams_pre_attn.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                unsafe {
                    launch_nemo_wide_read_rmsnorm_copy(
                        ws.streams.as_ptr(), r0, n0, ws.normed.as_mut_ptr(), cp0, ti, s, d, eps,
                    );
                }
            }

            for (layer_i, layer) in self.weights.layers.iter().enumerate() {
                let mut has_extra_out = false;
                let lt0 = p_sync(profile);
                match layer {
                    NemoLayerWeights::Gdp(g) => {
                        let q_dim = h_gdp * dk;
                        let k_dim = h_gdp * nh * dk;
                        let v_dim = h_gdp * nh * dv;
                        let o_dim = h_gdp * dv;
                        cublas.linear_weight_nt(ti, &g.w_qkvz, ws.normed.as_ptr(), ws.gdp_qkvz.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        let use_fused_db_proj = t_tot <= 4 && (d & 7) == 0;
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
                                ws.gdp_v.as_mut_ptr(), ws.gdp_z.as_mut_ptr(),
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
                            launch_nemo_rmsnorm_gated(
                                ws.gdp_o.as_ptr(), ws.gdp_z.as_ptr(), g.o_norm.as_ptr(),
                                ws.gdp_o_normed.as_mut_ptr(), ti, h_gdp, dv, per_head_onorm, eps,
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
                        cublas.linear_weight_nt(ti, &f.w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        unsafe {
                            launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t_tot as i64) * (hid as i64), clamp_scale);
                        }
                        cublas.linear_weight_nt(ti, &f.w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        if let Some(t0) = lt0 { let _ = crate::cuda::sync(); t_dense += t0.elapsed().as_secs_f64() * 1000.0; }
                    }

                    NemoLayerWeights::Moe(m) => {
                        let e = cfg.moe.num_experts as i32;
                        let topk = cfg.moe.num_experts_per_tok as i32;
                        let lat = cfg.moe.expert_latent_dim as i32;
                        let e_hid = cfg.moe.expert_hidden_dim as i32;
                        cublas.linear_weight_nt(ti, &m.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        unsafe {
                            launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (t_tot as i64) * (e_hid as i64), clamp_scale);
                        }
                        cublas.linear_weight_nt(ti, &m.shared_w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;

                        let routed_src_streams = if cfg.moe.shortcut_moe_pos1 { ws.streams_pre_attn.as_ptr() } else { ws.streams.as_ptr() };
                        unsafe {
                            launch_nemo_wide_read_rmsnorm(
                                routed_src_streams, m.shortcut_read_logit.as_ptr(), m.shortcut_pre_norm.as_ptr(),
                                ws.normed_shortcut.as_mut_ptr(), ti, s, d, eps,
                            );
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
                        let grouped_moe = t_tot >= nemo_moe_group_min_t()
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
                        cublas.linear_weight_nt(ti, &m.routed_down_proj, ws.normed_shortcut.as_ptr(), ws.moe_latent_in.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        let lt_w1 = if let Some(t0) = lt0 { let _ = crate::cuda::sync(); t_moe_sh += t0.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };
                        unsafe {
                            if grouped_moe {
                                launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                                    ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                                    ws.moe_expert_counts.as_i32_ptr(),
                                    ws.moe_expert_offsets.as_i32_ptr(),
                                    ws.moe_sorted_ts.as_i32_ptr(),
                                    m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_mid.as_mut_ptr(), ti, topk, e_hid, clamp_scale,
                                );
                                let lt_w2 = if let Some(tw1) = lt_w1 { let _ = crate::cuda::sync(); t_moe_w1 += tw1.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };
                                if self.weights.w2_is_col {
                                    // High-occupancy single-token sparse FC2 avoids 32-reg pressure and
                                    // mask-union density blowup of 2-token unique_sparse while relying on L2 for repeats.
                                    launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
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
                                if let Some(tw2) = lt_w2 { let _ = crate::cuda::sync(); t_moe_w2 += tw2.elapsed().as_secs_f64() * 1000.0; }
                            } else {
                                launch_nemo_mxfp4_moe_w1_relu2(
                                    ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                                    m.experts_w1.data.as_u8_ptr(), m.experts_w1.scale_ue8m0.as_u8_ptr(),
                                    ws.moe_mid.as_mut_ptr(), ti, topk, e_hid, lat, clamp_scale,
                                );
                                let lt_w2 = if let Some(tw1) = lt_w1 { let _ = crate::cuda::sync(); t_moe_w1 += tw1.elapsed().as_secs_f64() * 1000.0; Some(std::time::Instant::now()) } else { None };
                                if self.weights.w2_is_col {
                                    launch_nemo_mxfp4_moe_w2_col_sparse_k4096(
                                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                        ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                                        ti, topk, lat, m.routed_norm.as_ptr(), eps,
                                    );
                                } else {
                                    launch_nemo_mxfp4_moe_w2_accum(
                                        ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                                        m.experts_w2.data.as_u8_ptr(), m.experts_w2.scale_ue8m0.as_u8_ptr(),
                                        ws.moe_latent_norm.as_mut_ptr(), ws.dequant_scratch.as_mut_f32_ptr(),
                                        ti, topk, lat, e_hid, m.routed_norm.as_ptr(), eps,
                                    );
                                }
                                if e_hid != 4096 {
                                    launch_rmsnorm_plain_bf16(
                                        ws.moe_latent_norm.as_ptr(), m.routed_norm.as_ptr(),
                                        ws.moe_latent_norm.as_mut_ptr(), ti, lat, eps,
                                    );
                                }
                                if let Some(tw2) = lt_w2 { let _ = crate::cuda::sync(); t_moe_w2 += tw2.elapsed().as_secs_f64() * 1000.0; }
                            }
                        }
                        let lt_up = p_sync(profile);
                        cublas.linear_weight_nt(ti, &m.routed_up_proj, ws.moe_latent_norm.as_ptr(), ws.extra_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        if let Some(tu) = lt_up { let _ = crate::cuda::sync(); t_moe_up += tu.elapsed().as_secs_f64() * 1000.0; }
                        has_extra_out = true;
                    }
                }

                // Fused wide_write (layer_i) + wide_read_rmsnorm (layer_i + 1 or final readout!)
                let lt_wide = p_sync(profile);
                let (wl, rl) = self.layer_write_conn(layer_i);
                let extra_ptr = if has_extra_out { ws.extra_out.as_ptr() } else { std::ptr::null() };
                if layer_i + 1 < self.weights.layers.len() {
                    let (next_r, next_n) = self.layer_read_norm(layer_i + 1);
                    let next_cp = if self.layer_kinds.get(layer_i + 2).copied() == Some(NemoLayerKind::Moe)
                        && cfg.moe.shortcut_moe_pos1
                    {
                        ws.streams_pre_attn.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl, next_r, next_n, ws.normed.as_mut_ptr(), next_cp,
                            ti, s, d, max_forget, eps,
                        );
                    }
                } else {
                    unsafe {
                        launch_nemo_wide_write_read_rmsnorm(
                            ws.streams.as_mut_ptr(), ws.sub_out.as_ptr(), extra_ptr,
                            wl, rl,
                            self.weights.wide_residual_readout.as_ptr(), self.weights.norm.as_ptr(),
                            ws.verify_hidden.as_mut_ptr(), std::ptr::null_mut(),
                            ti, s, d, max_forget, eps,
                        );
                    }
                }
                if let Some(tw) = lt_wide { let _ = crate::cuda::sync(); t_wide += tw.elapsed().as_secs_f64() * 1000.0; }
            }

            // 3. Batched Q2/BF16 LM-head + batched argmax (verify_hidden already computed by final fused wide_write_read_rmsnorm!)
            let lt_lm = p_sync(profile);
            cublas.linear_weight_nt(
                ti,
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
                    ti,
                    cfg.vocab_size as i32,
                );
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
            && step_t <= 4
            && std::env::var("NEMO_NO_GRAPH").as_deref() != Ok("1");
        if use_graph {
            let key = (b_cnt, step_t, save_gdp_hist, kv_fp8, any_topk);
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

        let emit_mtp_step = |any_topk: bool| -> Result<()> {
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
            cublas.linear_weight_nt(bi, &mtp.shared_w1, ws.normed.as_ptr(), ws.ffn_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
            unsafe {
                launch_nemo_clamped_relu2(ws.ffn_mid.as_ptr(), ws.ffn_mid.as_mut_ptr(), (b_cnt as i64) * (e_hid as i64), clamp_scale);
            }
            cublas.linear_weight_nt(bi, &mtp.shared_w2, ws.ffn_mid.as_ptr(), ws.sub_out.as_mut_ptr(), false, &ws.dequant_scratch)?;

            unsafe {
                launch_rmsnorm_plain_bf16(ws.mtp_h.as_ptr(), mtp.shortcut_pre_norm.as_ptr(), ws.normed_shortcut.as_mut_ptr(), bi, d, eps);
            }
            cublas.linear_bf16_nt(bi, e, d, ws.normed_shortcut.as_ptr(), mtp.gate.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
            unsafe {
                launch_nemo_sigmoid_bias_topk(
                    ws.router_logits.as_f32_ptr(), mtp.router_biases.as_f32_ptr(),
                    ws.topk_ids.as_mut_i32_ptr(), ws.topk_weights.as_mut_f32_ptr(),
                    bi, e, topk, cfg.moe.routed_scale,
                );
            }
            let mtp_grouped_moe = b_cnt >= nemo_moe_group_min_t() && e == 512 && lat == 768 && e_hid == 4096;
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
                    launch_nemo_mxfp4_moe_w1_relu2_grouped_k768(
                        ws.moe_latent_in.as_ptr(), ws.topk_ids.as_i32_ptr(),
                        ws.moe_expert_counts.as_i32_ptr(),
                        ws.moe_expert_offsets.as_i32_ptr(),
                        ws.moe_sorted_ts.as_i32_ptr(),
                        mtp.experts_w1.data.as_u8_ptr(), mtp.experts_w1.scale_ue8m0.as_u8_ptr(),
                        ws.moe_mid.as_mut_ptr(), bi, topk, e_hid, clamp_scale,
                    );
                    if self.weights.w2_is_col {
                        launch_nemo_mxfp4_moe_w2_col_unique_sparse_k4096(
                            ws.moe_mid.as_ptr(), ws.topk_ids.as_i32_ptr(), ws.topk_weights.as_f32_ptr(),
                            ws.moe_expert_counts.as_i32_ptr(),
                            ws.moe_expert_offsets.as_i32_ptr(),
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
            cublas.linear_weight_nt(bi, &self.weights.output, ws.normed.as_ptr(), ws.logits.as_mut_ptr(), true, &ws.dequant_scratch)?;
            unsafe {
                launch_argmax_batched_f32(ws.logits.as_f32_ptr(), ws.argmax_out.as_mut_i32_ptr(), bi, cfg.vocab_size as i32);
            }
            Ok(())
        };

        let use_graph = std::env::var("NEMO_NO_GRAPH").as_deref() != Ok("1");
        ws.d_token_ids.copy_from_host_async(unsafe {
            std::slice::from_raw_parts(cur_toks.as_ptr() as *const u8, b_cnt * 4)
        })?;
        for step in 0..k {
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
                let key = (b_cnt, kv_fp8, any_topk);
                let mut graphs = ws.mtp_graphs.borrow_mut();
                match graphs.get(&key) {
                    Some(Some(g)) => {
                        g.launch()?;
                    }
                    Some(None) => {
                        if CudaGraphExec::begin_capture().is_ok() {
                            let step_res = emit_mtp_step(any_topk);
                            if step_res.is_ok() {
                                if let Ok(g) = CudaGraphExec::end_capture() {
                                    g.launch()?;
                                    graphs.insert(key, Some(g));
                                } else {
                                    graphs.remove(&key);
                                    emit_mtp_step(any_topk)?;
                                }
                            } else {
                                let _ = CudaGraphExec::end_capture();
                                step_res?;
                            }
                        } else {
                            emit_mtp_step(any_topk)?;
                        }
                    }
                    None => {
                        emit_mtp_step(any_topk)?;
                        graphs.insert(key, None);
                    }
                }
            } else {
                emit_mtp_step(any_topk)?;
            }
            // Keep drafted tokens on GPU between steps (zero mid-step CPU syncs!)
            ws.mtp_draft_out.copy_from_raw_device_offset(step * b_cnt * 4, ws.argmax_out.as_ptr(), b_cnt * 4)?;
            if step + 1 < k {
                ws.d_token_ids.copy_from_raw_device(ws.argmax_out.as_ptr(), b_cnt * 4)?;
            }
        }
        let mut all_drafts = vec![0i32; k * b_cnt];
        ws.mtp_draft_out.copy_to_host_slice(&mut all_drafts)?;
        for step in 0..k {
            for b in 0..b_cnt {
                drafts[b].push(all_drafts[step * b_cnt + b]);
            }
        }
        Ok(drafts)
    }

    /// Run `tokens` (`1 <= T <= 8`) through all 72 sublayers, computing greedy argmax
    /// AND saving each position's post-norm hidden state into `ws.verify_hidden[0..T]`.
    pub fn forward_verify_batch(
        &self,
        cublas: &CublasHandle,
        cache: &mut NemoSessionCache,
        ws: &NemoWorkspace,
        tokens: &[i32],
    ) -> Result<Vec<i32>> {
        let t = tokens.len();
        if t == 0 || t > 8 {
            bail!("forward_verify_batch: expected 1..=8 tokens, got {}", t);
        }
        self.forward_chunk_internal(cublas, cache, ws, tokens, false, true)?;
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
            launch_rmsnorm_plain_bf16(ws.emb.as_ptr(), mtp.mtp_norm_e.as_ptr(), ws.mtp_e_norm.as_mut_ptr(), mi, d, eps);
            launch_rmsnorm_plain_bf16(ws.sub_out.as_ptr(), mtp.mtp_norm_h.as_ptr(), ws.mtp_h_norm.as_mut_ptr(), mi, d, eps);
            launch_nemo_concat_2x_bf16(ws.mtp_e_norm.as_ptr(), ws.mtp_h_norm.as_ptr(), ws.mtp_cat.as_mut_ptr(), mi, d);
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
            launch_rmsnorm_plain_bf16(ws.emb.as_ptr(), mtp.mtp_norm_e.as_ptr(), ws.mtp_e_norm.as_mut_ptr(), mi, d, eps);
            launch_rmsnorm_plain_bf16(ws.sub_out.as_ptr(), mtp.mtp_norm_h.as_ptr(), ws.mtp_h_norm.as_mut_ptr(), mi, d, eps);
            launch_nemo_concat_2x_bf16(ws.mtp_e_norm.as_ptr(), ws.mtp_h_norm.as_ptr(), ws.mtp_cat.as_mut_ptr(), mi, d);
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
        let fwd_res = self.forward_chunk_internal(cublas, cache, ws, &prompt_ids[off..end], false, false);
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
        if n_rows == 0 || n_rows > 32 || temps.len() != n_rows || top_ps.len() != n_rows {
            bail!("sample_logits_rows: invalid n_rows={} temps={} top_ps={}", n_rows, temps.len(), top_ps.len());
        }
        unsafe {
            crate::cuda::launch_topk20_batched_f32(
                ws.logits.as_f32_ptr(),
                ws.sample_ids.as_mut_i32_ptr(),
                ws.sample_vals.as_mut_f32_ptr(),
                n_rows as i32,
                self.weights.config.vocab_size as i32,
            );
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
}
