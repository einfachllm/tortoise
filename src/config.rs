use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

use crate::safetensors::swizzled_scale_bytes;

/// PLE n-gram embedding table quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleEmbeddingDtype {
    /// FP8 E4M3FN rows (e.g. Qwen4-35B-A3B-NVFP4).
    Fp8E4M3,
    /// NVFP4 block-16 packed rows + FP8 E4M3 scales (e.g. Qwen3.8-Flash-Next-FP4).
    Nvfp4,
}

/// Exact per-expert byte layout for NVFP4 MoE weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertByteLayout {
    pub hidden_size: usize,
    pub moe_inter: usize,
    /// Single gate or up weight bytes: `moe_inter * (hidden_size / 2)`.
    pub gate_w_bytes: usize,
    /// Combined `[gate; up]` weight bytes: `2 * gate_w_bytes`.
    pub gate_up_w_bytes: usize,
    /// Single gate or up linear FP8 scale bytes: `moe_inter * (hidden_size / 16)`.
    pub gate_s_bytes: usize,
    /// Combined `[gate; up]` linear FP8 scale bytes.
    pub gate_up_s_bytes: usize,
    /// Single gate or up swizzled UE4M3 scale bytes.
    pub gate_s_swz_bytes: usize,
    /// Combined `[gate; up]` swizzled UE4M3 scale bytes.
    pub gate_up_s_swz_bytes: usize,
    /// Down projection weight bytes: `hidden_size * (moe_inter / 2)`.
    pub down_w_bytes: usize,
    /// Down projection linear FP8 scale bytes: `hidden_size * (moe_inter / 16)`.
    pub down_s_bytes: usize,
    /// Down projection swizzled UE4M3 scale bytes.
    pub down_s_swz_bytes: usize,
}

impl ExpertByteLayout {
    pub fn new(hidden_size: usize, moe_inter: usize) -> Self {
        let gate_w_bytes = moe_inter * (hidden_size / 2);
        let gate_s_bytes = moe_inter * (hidden_size / 16);
        let gate_s_swz_bytes = swizzled_scale_bytes(moe_inter, hidden_size / 16);
        let down_w_bytes = hidden_size * (moe_inter / 2);
        let down_s_bytes = hidden_size * (moe_inter / 16);
        let down_s_swz_bytes = swizzled_scale_bytes(hidden_size, moe_inter / 16);
        Self {
            hidden_size,
            moe_inter,
            gate_w_bytes,
            gate_up_w_bytes: 2 * gate_w_bytes,
            gate_s_bytes,
            gate_up_s_bytes: 2 * gate_s_bytes,
            gate_s_swz_bytes,
            gate_up_s_swz_bytes: 2 * gate_s_swz_bytes,
            down_w_bytes,
            down_s_bytes,
            down_s_swz_bytes,
        }
    }

    /// Raw on-disk NVFP4 bytes per expert (weights + linear scales, excluding swizzled copies).
    #[inline]
    pub fn raw_disk_bytes(&self) -> usize {
        self.gate_up_w_bytes + self.gate_up_s_bytes + self.down_w_bytes + self.down_s_bytes
    }

    /// Total GPU/unified-RAM slot bytes per expert (weights + linear scales + swizzled scales).
    #[inline]
    pub fn total_slot_bytes(&self) -> usize {
        self.gate_up_w_bytes
            + self.gate_up_s_bytes
            + self.gate_up_s_swz_bytes
            + self.down_w_bytes
            + self.down_s_bytes
            + self.down_s_swz_bytes
    }
}

/// Vision encoder config (`qwen4_moe_vision`) parsed from `config.json`.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
}

/// Architecture configuration for the Qwen4 / Qwen3.8-Flash-Next model family,
/// parsed from Hugging Face `config.json`.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub max_position_embeddings: usize,
    pub full_attention_interval: usize,
    pub layer_types: Vec<String>,

    // Gated DeltaNet (linear_attention)
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_key_head_dim: usize,
    pub gdn_val_head_dim: usize,
    pub gdn_conv_kernel_dim: usize,

    // Qwen Sparse Attention (full_attention)
    pub qsa_q_heads: usize,
    pub qsa_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub qsa_idx_n_heads: usize,
    pub qsa_idx_kv_heads: usize,
    pub qsa_idx_head_dim: usize,
    pub qsa_idx_budget: usize,
    pub qsa_idx_compress_ratio: usize,

    // MoE
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,

    // PLE (N-gram / Engram table)
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_ngram_shards: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_ngram_size: usize,
    pub ple_embedding_dtype: PleEmbeddingDtype,

    // MTP
    pub mtp_num_hidden_layers: usize,

    // Vision + M-RoPE
    pub vision: Option<VisionConfig>,
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
    pub image_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
}

#[derive(Debug, Deserialize, Default)]
struct RawVisionConfig {
    depth: Option<usize>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_heads: Option<usize>,
    in_channels: Option<usize>,
    patch_size: Option<usize>,
    temporal_patch_size: Option<usize>,
    spatial_merge_size: Option<usize>,
    num_position_embeddings: Option<usize>,
    out_hidden_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawRootConfig {
    model_type: Option<String>,
    text_config: Option<RawTextConfig>,
    vision_config: Option<RawVisionConfig>,
    image_token_id: Option<i32>,
    vision_start_token_id: Option<i32>,
    vision_end_token_id: Option<i32>,
    #[serde(flatten)]
    flat: RawTextConfig,
}

#[derive(Debug, Deserialize, Default)]
struct RawRopeParams {
    rope_theta: Option<f32>,
    partial_rotary_factor: Option<f32>,
    mrope_interleaved: Option<bool>,
    mrope_section: Option<[usize; 3]>,
}

#[derive(Debug, Deserialize, Default)]
struct RawTextConfig {
    model_type: Option<String>,
    hidden_size: Option<usize>,
    hc_count: Option<usize>,
    hc_lowrank: Option<usize>,
    num_hidden_layers: Option<usize>,
    vocab_size: Option<usize>,
    rms_norm_eps: Option<f32>,
    rope_theta: Option<f32>,
    partial_rotary_factor: Option<f32>,
    rope_parameters: Option<RawRopeParams>,
    max_position_embeddings: Option<usize>,
    full_attention_interval: Option<usize>,
    layer_types: Option<Vec<String>>,

    linear_num_key_heads: Option<usize>,
    linear_num_value_heads: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_conv_kernel_dim: Option<usize>,

    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    indexer_n_heads: Option<usize>,
    indexer_kv_heads: Option<usize>,
    indexer_head_dim: Option<usize>,
    indexer_budget: Option<usize>,
    indexer_compress_ratio: Option<usize>,

    num_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,

    ple_layer_ids: Option<Vec<usize>>,
    ple_embed_dim: Option<usize>,
    ple_conv_kernel_size: Option<usize>,
    split_ngram_parts: Option<usize>,
    heads_per_ngram: Option<usize>,
    ngram_size: Option<usize>,
    ple_embedding_dtype: Option<String>,

    mtp_num_hidden_layers: Option<usize>,
}

impl ModelConfig {
    /// Preset matching `Qwen4-35B-A3B-NVFP4`.
    pub fn qwen4_35b_a3b() -> Self {
        let num_layers = 40;
        let layer_types = (0..num_layers)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention".to_string()
                } else {
                    "linear_attention".to_string()
                }
            })
            .collect();
        Self {
            model_type: "qwen4_moe".to_string(),
            hidden_size: 2048,
            hc_count: 4,
            hc_lowrank: 256,
            num_layers,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            max_position_embeddings: 1_048_576,
            full_attention_interval: 4,
            layer_types,
            gdn_k_heads: 16,
            gdn_v_heads: 32,
            gdn_key_head_dim: 128,
            gdn_val_head_dim: 128,
            gdn_conv_kernel_dim: 4,
            qsa_q_heads: 16,
            qsa_kv_heads: 2,
            qsa_head_dim: 256,
            qsa_idx_n_heads: 4,
            qsa_idx_kv_heads: 1,
            qsa_idx_head_dim: 128,
            qsa_idx_budget: 2048,
            qsa_idx_compress_ratio: 4,
            num_experts: 256,
            top_k: 8,
            moe_inter: 512,
            shared_inter: 512,
            ple_layer_ids: vec![2],
            ple_embed_dim: 2048,
            ple_conv_kernel_size: 4,
            ple_ngram_shards: 128,
            ple_heads_per_ngram: 8,
            ple_ngram_size: 3,
            ple_embedding_dtype: PleEmbeddingDtype::Fp8E4M3,
            mtp_num_hidden_layers: 1,
            vision: None,
            mrope_interleaved: true,
            mrope_section: [11, 11, 10],
            image_token_id: 248_056,
            vision_start_token_id: 248_053,
            vision_end_token_id: 248_054,
        }
    }

    /// Preset matching `Qwen3.8-Flash-Next` (`qwen4_exp`).
    #[allow(dead_code)]
    pub fn qwen38_flash_next() -> Self {
        let num_layers = 48;
        let layer_types = (0..num_layers)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention".to_string()
                } else {
                    "linear_attention".to_string()
                }
            })
            .collect();
        Self {
            model_type: "qwen4_exp".to_string(),
            hidden_size: 2560,
            hc_count: 4,
            hc_lowrank: 320,
            num_layers,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            max_position_embeddings: 262_144,
            full_attention_interval: 4,
            layer_types,
            gdn_k_heads: 16,
            gdn_v_heads: 48,
            gdn_key_head_dim: 128,
            gdn_val_head_dim: 128,
            gdn_conv_kernel_dim: 4,
            qsa_q_heads: 24,
            qsa_kv_heads: 2,
            qsa_head_dim: 256,
            qsa_idx_n_heads: 4,
            qsa_idx_kv_heads: 1,
            qsa_idx_head_dim: 128,
            qsa_idx_budget: 2048,
            qsa_idx_compress_ratio: 4,
            num_experts: 512,
            top_k: 10,
            moe_inter: 640,
            shared_inter: 640,
            ple_layer_ids: vec![2],
            ple_embed_dim: 2560,
            ple_conv_kernel_size: 4,
            ple_ngram_shards: 128,
            ple_heads_per_ngram: 8,
            ple_ngram_size: 3,
            ple_embedding_dtype: PleEmbeddingDtype::Nvfp4,
            mtp_num_hidden_layers: 1,
            vision: None,
            mrope_interleaved: false,
            mrope_section: [11, 11, 10],
            image_token_id: 248_056,
            vision_start_token_id: 248_053,
            vision_end_token_id: 248_054,
        }
    }

    /// Parse `config.json` from a Hugging Face model directory (reads only JSON metadata).
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {:?}", path))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let root: RawRootConfig = serde_json::from_str(json)?;
        let tc = root.text_config.unwrap_or(root.flat);
        let model_type = root
            .model_type
            .or(tc.model_type)
            .unwrap_or_else(|| "qwen4_moe".to_string());

        let hidden_size = tc.hidden_size.context("missing hidden_size in config.json")?;
        let num_layers = tc
            .num_hidden_layers
            .context("missing num_hidden_layers in config.json")?;
        let full_attention_interval = tc.full_attention_interval.unwrap_or(4);
        let layer_types = tc.layer_types.unwrap_or_else(|| {
            (0..num_layers)
                .map(|i| {
                    if (i + 1) % full_attention_interval == 0 {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect()
        });
        if layer_types.len() != num_layers {
            bail!(
                "layer_types len ({}) != num_hidden_layers ({})",
                layer_types.len(),
                num_layers
            );
        }

        let rope_theta = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(tc.rope_theta)
            .unwrap_or(10_000_000.0);
        let partial_rotary_factor = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .or(tc.partial_rotary_factor)
            .unwrap_or(0.25);

        let ple_embedding_dtype = match tc.ple_embedding_dtype.as_deref() {
            Some(s) if s.eq_ignore_ascii_case("nvfp4") => PleEmbeddingDtype::Nvfp4,
            _ => PleEmbeddingDtype::Fp8E4M3,
        };

        let mrope_interleaved = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.mrope_interleaved)
            .unwrap_or(false);
        let mrope_section = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.mrope_section)
            .unwrap_or([11, 11, 10]);
        let vision = root.vision_config.map(|vc| VisionConfig {
            depth: vc.depth.unwrap_or(27),
            hidden_size: vc.hidden_size.unwrap_or(1152),
            intermediate_size: vc.intermediate_size.unwrap_or(4304),
            num_heads: vc.num_heads.unwrap_or(16),
            in_channels: vc.in_channels.unwrap_or(3),
            patch_size: vc.patch_size.unwrap_or(16),
            temporal_patch_size: vc.temporal_patch_size.unwrap_or(2),
            spatial_merge_size: vc.spatial_merge_size.unwrap_or(2),
            num_position_embeddings: vc.num_position_embeddings.unwrap_or(2304),
            out_hidden_size: vc.out_hidden_size.unwrap_or(hidden_size),
        });

        Ok(Self {
            model_type,
            hidden_size,
            hc_count: tc.hc_count.unwrap_or(4),
            hc_lowrank: tc.hc_lowrank.unwrap_or(hidden_size / 8),
            num_layers,
            vocab_size: tc.vocab_size.unwrap_or(248_320),
            rms_norm_eps: tc.rms_norm_eps.unwrap_or(1e-6),
            rope_theta,
            partial_rotary_factor,
            max_position_embeddings: tc.max_position_embeddings.unwrap_or(262_144),
            full_attention_interval,
            layer_types,
            gdn_k_heads: tc.linear_num_key_heads.unwrap_or(16),
            gdn_v_heads: tc.linear_num_value_heads.unwrap_or(32),
            gdn_key_head_dim: tc.linear_key_head_dim.unwrap_or(128),
            gdn_val_head_dim: tc.linear_value_head_dim.unwrap_or(128),
            gdn_conv_kernel_dim: tc.linear_conv_kernel_dim.unwrap_or(4),
            qsa_q_heads: tc.num_attention_heads.unwrap_or(16),
            qsa_kv_heads: tc.num_key_value_heads.unwrap_or(2),
            qsa_head_dim: tc.head_dim.unwrap_or(256),
            qsa_idx_n_heads: tc.indexer_n_heads.unwrap_or(4),
            qsa_idx_kv_heads: tc.indexer_kv_heads.unwrap_or(1),
            qsa_idx_head_dim: tc.indexer_head_dim.unwrap_or(128),
            qsa_idx_budget: tc.indexer_budget.unwrap_or(2048),
            qsa_idx_compress_ratio: tc.indexer_compress_ratio.unwrap_or(4),
            num_experts: tc.num_experts.unwrap_or(256),
            top_k: tc.num_experts_per_tok.unwrap_or(8),
            moe_inter: tc.moe_intermediate_size.unwrap_or(512),
            shared_inter: tc.shared_expert_intermediate_size.unwrap_or(512),
            ple_layer_ids: tc.ple_layer_ids.unwrap_or_else(|| vec![2]),
            ple_embed_dim: tc.ple_embed_dim.unwrap_or(hidden_size),
            ple_conv_kernel_size: tc.ple_conv_kernel_size.unwrap_or(4),
            ple_ngram_shards: tc.split_ngram_parts.unwrap_or(128),
            ple_heads_per_ngram: tc.heads_per_ngram.unwrap_or(8),
            ple_ngram_size: tc.ngram_size.unwrap_or(3),
            ple_embedding_dtype,
            mtp_num_hidden_layers: tc.mtp_num_hidden_layers.unwrap_or(0),
            vision,
            mrope_interleaved,
            mrope_section,
            image_token_id: root.image_token_id.unwrap_or(248_056),
            vision_start_token_id: root.vision_start_token_id.unwrap_or(248_053),
            vision_end_token_id: root.vision_end_token_id.unwrap_or(248_054),
        })
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hidden_size * self.hc_count
    }

    #[inline]
    pub fn gdn_qkv_dim(&self) -> usize {
        self.gdn_k_heads * self.gdn_key_head_dim * 2 + self.gdn_v_heads * self.gdn_val_head_dim
    }

    #[inline]
    pub fn gdn_v_dim(&self) -> usize {
        self.gdn_v_heads * self.gdn_val_head_dim
    }

    #[inline]
    pub fn qsa_q_dim(&self) -> usize {
        self.qsa_q_heads * self.qsa_head_dim
    }

    #[inline]
    pub fn qsa_kv_dim(&self) -> usize {
        self.qsa_kv_heads * self.qsa_head_dim
    }

    #[inline]
    pub fn qsa_idx_q_dim(&self) -> usize {
        self.qsa_idx_n_heads * self.qsa_idx_head_dim
    }

    #[inline]
    pub fn qsa_idx_qk_dim(&self) -> usize {
        (self.qsa_idx_n_heads + self.qsa_idx_kv_heads) * self.qsa_idx_head_dim
    }

    /// 0-indexed layer index where PLE runs (Hugging Face `ple_layer_ids` is 1-indexed, e.g. `[2]` -> layer `1`).
    #[inline]
    pub fn ple_layer_idx(&self) -> Option<usize> {
        self.ple_layer_ids
            .first()
            .and_then(|&id| id.checked_sub(1))
    }

    /// Total PLE n-gram heads across bigram + trigram (`heads_per_ngram * (ngram_size - 1)` = 16).
    #[inline]
    pub fn ple_total_heads(&self) -> usize {
        self.ple_heads_per_ngram * self.ple_ngram_size.saturating_sub(1).max(1)
    }

    /// Dimension per PLE n-gram head (128 for H=2048, 160 for H=2560).
    #[inline]
    pub fn ple_head_dim(&self) -> usize {
        self.ple_embed_dim / self.ple_total_heads()
    }

    #[inline]
    pub fn is_full_attn_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .map(|t| t == "full_attention")
            .unwrap_or_else(|| (layer_idx + 1) % self.full_attention_interval == 0)
    }

    pub fn num_full_attn_layers(&self) -> usize {
        (0..self.num_layers)
            .filter(|&l| self.is_full_attn_layer(l))
            .count()
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.num_layers - self.num_full_attn_layers()
    }

    #[inline]
    pub fn expert_layout(&self) -> ExpertByteLayout {
        ExpertByteLayout::new(self.hidden_size, self.moe_inter)
    }

    /// Total number of routed experts across all layers (`num_layers * num_experts`).
    #[inline]
    pub fn total_routed_experts(&self) -> usize {
        self.num_layers * self.num_experts
    }

    /// Total GPU/unified-RAM bytes required to hold ALL routed experts resident simultaneously.
    #[inline]
    pub fn total_resident_expert_bytes(&self) -> usize {
        self.total_routed_experts() * self.expert_layout().total_slot_bytes()
    }

    /// Active expert bytes read per single decode token (`num_layers * top_k * raw_disk_bytes`).
    #[inline]
    pub fn active_expert_bytes_per_token(&self) -> usize {
        self.num_layers * self.top_k * self.expert_layout().raw_disk_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_presets_dimensions() {
        let q4 = ModelConfig::qwen4_35b_a3b();
        assert_eq!(q4.hc_dim(), 8192);
        assert_eq!(q4.gdn_qkv_dim(), 8192);
        assert_eq!(q4.gdn_v_dim(), 4096);
        assert_eq!(q4.qsa_q_dim(), 4096);
        assert_eq!(q4.qsa_kv_dim(), 512);
        assert_eq!(q4.qsa_idx_qk_dim(), 640);
        assert_eq!(q4.ple_layer_idx(), Some(1));
        assert_eq!(q4.ple_head_dim(), 128);
        assert_eq!(q4.num_full_attn_layers(), 10);
        assert_eq!(q4.num_gdn_layers(), 30);

        let fnx = ModelConfig::qwen38_flash_next();
        assert_eq!(fnx.hc_dim(), 10240);
        assert_eq!(fnx.gdn_qkv_dim(), 10240);
        assert_eq!(fnx.gdn_v_dim(), 6144);
        assert_eq!(fnx.qsa_q_dim(), 6144);
        assert_eq!(fnx.qsa_kv_dim(), 512);
        assert_eq!(fnx.ple_layer_idx(), Some(1));
        assert_eq!(fnx.ple_head_dim(), 160);
        assert_eq!(fnx.num_full_attn_layers(), 12);
        assert_eq!(fnx.num_gdn_layers(), 36);
        assert_eq!(fnx.total_routed_experts(), 48 * 512);
    }

    #[test]
    fn test_parse_real_local_configs_if_present() {
        let q4_dir = Path::new("/home/einfachllm/models/Qwen4-35B-A3B-NVFP4");
        if q4_dir.join("config.json").exists() {
            let cfg = ModelConfig::from_model_dir(q4_dir).expect("parse Qwen4 config.json");
            assert_eq!(cfg.model_type, "qwen4_moe");
            assert_eq!(cfg.hidden_size, 2048);
            assert_eq!(cfg.num_layers, 40);
            assert_eq!(cfg.num_experts, 256);
            assert_eq!(cfg.top_k, 8);
            assert_eq!(cfg.moe_inter, 512);
            assert_eq!(cfg.ple_head_dim(), 128);
            assert_eq!(cfg.ple_embedding_dtype, PleEmbeddingDtype::Fp8E4M3);
        }

        let fnx_dir = Path::new("/home/einfachllm/models/Qwen3.8-Flash-Next-FP4-Local");
        if fnx_dir.join("config.json").exists() {
            let cfg = ModelConfig::from_model_dir(fnx_dir).expect("parse Flash-Next config.json");
            assert_eq!(cfg.model_type, "qwen4_exp");
            assert_eq!(cfg.hidden_size, 2560);
            assert_eq!(cfg.hc_lowrank, 320);
            assert_eq!(cfg.num_layers, 48);
            assert_eq!(cfg.gdn_v_heads, 48);
            assert_eq!(cfg.qsa_q_heads, 24);
            assert_eq!(cfg.num_experts, 512);
            assert_eq!(cfg.top_k, 10);
            assert_eq!(cfg.moe_inter, 640);
            assert_eq!(cfg.ple_head_dim(), 160);
            assert_eq!(cfg.ple_embedding_dtype, PleEmbeddingDtype::Nvfp4);
        }
    }
}
