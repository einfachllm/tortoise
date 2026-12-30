use anyhow::{Context, Result};
use memmap2::Mmap;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::ffi::c_void;
use std::fs::File;
use std::path::Path;
use tracing::info;

use crate::cuda::*;
use crate::arch::{EngineModel, VOCAB_SIZE};
use crate::safetensors::{Fp8Weight, LinearWeight, Nvfp4Weight};

pub const DFLASH_LAYERS: usize = 5;
pub const DFLASH_BLOCK_SIZE: usize = 8;
pub const DFLASH_MAX_BATCH_T: usize = 64;
pub const DFLASH_MAX_BATCH_SLOTS: usize = 56;
pub const DFLASH_MASK_TOKEN_ID: i32 = 248077;
pub const DFLASH_SLIDING_WINDOW: usize = 2048;
pub const DFLASH_SELECTOR_RANK: usize = 256;
pub const DFLASH_SELECTOR_TOPK: usize = 16;
/// Next-layer `attn_hc` pre-mixed readout tap layers (matching Qwen4-35B-A3B DFlash2 training).
pub const DFLASH_TARGET_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
/// Completed-layer 4-stream HC-mean tap layers for Qwen3.8-Flash-Next DFlash2 (`[5,15,25,35,45]` -> captured right after `run_hc_pre_with_inject` at `l = [6,16,26,36,46]`).
pub const DFLASH_EXP_CAPTURE_AT_LAYERS: [usize; 5] = [6, 16, 26, 36, 46];
/// Default hot-vocab size for the draft LM head (target verification stays full 248,320 vocab = 100% lossless).
pub const DFLASH_DEFAULT_HOT_VOCAB: usize = 65536;

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub mask_token_id: i32,
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub selector_top_k: usize,
    pub vocab_size: usize,
    pub no_rope_layers: Vec<usize>,
    pub target_layer_ids: Vec<usize>,
}

impl DFlash2Config {
    pub fn from_dir(draft_dir: &Path) -> Result<Self> {
        let cfg_path = draft_dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("Failed to read {:?}", cfg_path))?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let dc = v.get("dflash_config");
        let hidden_size = v.get("hidden_size").and_then(|x| x.as_u64()).unwrap_or(2048) as usize;
        let intermediate_size = v.get("intermediate_size").and_then(|x| x.as_u64()).unwrap_or(6144) as usize;
        let num_hidden_layers = v.get("num_hidden_layers").and_then(|x| x.as_u64()).unwrap_or(DFLASH_LAYERS as u64) as usize;
        let num_attention_heads = v.get("num_attention_heads").and_then(|x| x.as_u64()).unwrap_or(16) as usize;
        let num_key_value_heads = v.get("num_key_value_heads").and_then(|x| x.as_u64()).unwrap_or(2) as usize;
        let head_dim = v.get("head_dim").and_then(|x| x.as_u64()).unwrap_or(128) as usize;
        let sliding_window = v.get("sliding_window").and_then(|x| x.as_u64()).unwrap_or(DFLASH_SLIDING_WINDOW as u64) as usize;
        let rms_norm_eps = v.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let rope_theta = v.get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .or_else(|| v.get("rope_theta").and_then(|x| x.as_f64()))
            .unwrap_or(10_000_000.0) as f32;
        let mask_token_id = dc
            .and_then(|d| d.get("mask_token_id"))
            .and_then(|x| x.as_i64())
            .unwrap_or(DFLASH_MASK_TOKEN_ID as i64) as i32;
        let block_size = dc
            .and_then(|d| d.get("block_size"))
            .and_then(|x| x.as_u64())
            .unwrap_or(DFLASH_BLOCK_SIZE as u64) as usize;
        let conv_group_size = dc
            .and_then(|d| d.get("conv_group_size"))
            .and_then(|x| x.as_u64())
            .unwrap_or(16) as usize;
        let conv_kernel_size = dc
            .and_then(|d| d.get("conv_kernel_size"))
            .and_then(|x| x.as_u64())
            .unwrap_or(2) as usize;
        let selector_top_k = dc
            .and_then(|d| d.get("selector_top_k"))
            .and_then(|x| x.as_u64())
            .unwrap_or(DFLASH_SELECTOR_TOPK as u64) as usize;
        let vocab_size = v.get("vocab_size")
            .or_else(|| v.get("draft_vocab_size"))
            .and_then(|x| x.as_u64())
            .unwrap_or(VOCAB_SIZE as u64) as usize;
        let no_rope_layers = v.get("no_rope_layers")
            .and_then(|x| x.as_array())
            .map(|arr| arr.iter().filter_map(|e| e.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let target_layer_ids = dc
            .and_then(|d| d.get("target_layer_ids"))
            .and_then(|x| x.as_array())
            .map(|arr| arr.iter().filter_map(|e| e.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_else(|| vec![19, 23, 27, 31, 35]);
        anyhow::ensure!(head_dim == 128, "DFlash2 only supports head_dim=128, got {}", head_dim);
        anyhow::ensure!(conv_group_size == 16, "DFlash2 only supports conv_group_size=16, got {}", conv_group_size);
        anyhow::ensure!(matches!(conv_kernel_size, 2 | 4), "DFlash2 conv_kernel_size must be 2 or 4, got {}", conv_kernel_size);
        anyhow::ensure!(matches!(selector_top_k, 16 | 32), "DFlash2 selector_top_k must be 16 or 32, got {}", selector_top_k);
        anyhow::ensure!(hidden_size % 16 == 0, "DFlash2 hidden_size must be a multiple of 16, got {}", hidden_size);
        anyhow::ensure!(
            num_attention_heads % num_key_value_heads == 0,
            "DFlash2 num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
            num_attention_heads, num_key_value_heads
        );
        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            sliding_window,
            rms_norm_eps,
            rope_theta,
            mask_token_id,
            block_size,
            conv_group_size,
            conv_kernel_size,
            selector_top_k,
            vocab_size,
            no_rope_layers,
            target_layer_ids,
        })
    }

    pub fn q_dim(&self) -> usize { self.num_attention_heads * self.head_dim }
    pub fn kv_dim(&self) -> usize { self.num_key_value_heads * self.head_dim }
    pub fn conv_proj_dim(&self) -> usize { 2 * self.conv_kernel_size * (self.hidden_size / self.conv_group_size) }
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.no_rope_layers.contains(&layer_idx) { 0.0 } else { self.rope_theta }
    }
}

#[derive(Debug, Deserialize)]
struct SingleTensorMeta {
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct SingleSafeTensors {
    mmap: Mmap,
    data_start: usize,
    tensors: FxHashMap<String, SingleTensorMeta>,
}

impl SingleSafeTensors {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Failed to open {:?}", path))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hlen;
        let val: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])?;
        let mut tensors = FxHashMap::default();
        if let Some(obj) = val.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" { continue; }
                tensors.insert(k.clone(), serde_json::from_value(v.clone())?);
            }
        }
        Ok(Self { mmap, data_start, tensors })
    }

    fn get_bytes(&self, name: &str) -> Result<&[u8]> {
        let m = self.tensors.get(name).with_context(|| format!("Missing DFlash2 tensor: {}", name))?;
        let s = self.data_start + m.data_offsets[0];
        let e = self.data_start + m.data_offsets[1];
        Ok(&self.mmap[s..e])
    }

    fn upload_device(&self, name: &str) -> Result<DeviceBuf> {
        DeviceBuf::from_bytes(self.get_bytes(name)?)
    }

    fn upload_device_fp8(&self, name: &str) -> Result<Fp8Weight> {
        let m = self.tensors.get(name).with_context(|| format!("Missing DFlash2 tensor: {}", name))?;
        let s = self.data_start + m.data_offsets[0];
        let e = self.data_start + m.data_offsets[1];
        let n = m.shape[0] as i32;
        let k = m.shape[1] as i32;
        let tmp = DeviceBuf::from_bytes(&self.mmap[s..e])?;
        let data = DeviceBuf::alloc((n as usize) * (k as usize))?;
        let scale = DeviceBuf::alloc((n as usize) * 4)?;
        unsafe {
            launch_quantize_bf16_to_fp8_rowwise(tmp.as_ptr(), data.as_mut_u8_ptr(), scale.as_mut_f32_ptr(), n, k);
        }
        // Also build Blackwell MXFP8 (VEC32_UE8M0) copy so batched C=4/C=8 drafting (M >= 32)
        // uses 172-TFLOPS MXFP8 Tensor Cores without scale_outer_bf16 passes!
        let (mx_data, mx_scale) = if (k & 31) == 0 && (n & 15) == 0 && n < 8192 && k < 8192 {
            let num_k_tiles = ((k as usize / 32) + 3) / 4;
            let sc_bytes = ((n as usize + 127) / 128) * num_k_tiles * 512;
            let mxd = DeviceBuf::alloc((n as usize) * (k as usize))?;
            let mxs = DeviceBuf::alloc(sc_bytes)?;
            unsafe {
                crate::cuda::launch_quantize_bf16_to_mxfp8_swizzle(
                    tmp.as_ptr(),
                    mxd.as_mut_u8_ptr(),
                    mxs.as_mut_u8_ptr(),
                    n,
                    k,
                );
            }
            (Some(mxd), Some(mxs))
        } else {
            (None, None)
        };
        sync()?;
        Ok(Fp8Weight { data, scale, mx_data, mx_scale, n, k })
    }

    /// Upload a DFlash2 weight as Dual (NVFP4 W4A16 MMA for B=1..4 M<=32 + MXFP8/FP8 for C=8 M>32).
    /// Halves B=1 draft weight bandwidth (~230 MB -> ~122 MB) with 100% lossless target verification!
    fn upload_device_dual(&self, name: &str) -> Result<LinearWeight> {
        let force_fp8 = std::env::var("TORTOISE_DFLASH_BODY_FP8").as_deref() == Ok("1");
        let fp8 = self.upload_device_fp8(name)?;
        if force_fp8 || (fp8.n & 31) != 0 || (fp8.k & 127) != 0 {
            return Ok(LinearWeight::Fp8(fp8));
        }
        let m = self.tensors.get(name).with_context(|| format!("Missing DFlash2 tensor: {}", name))?;
        let s = self.data_start + m.data_offsets[0];
        let e = self.data_start + m.data_offsets[1];
        let n = fp8.n;
        let k = fp8.k;
        let tmp_bf16 = DeviceBuf::from_bytes(&self.mmap[s..e])?;
        let tmp_data = DeviceBuf::alloc((n as usize) * (k as usize / 2))?;
        let tmp_sc = DeviceBuf::alloc((n as usize) * (k as usize / 16))?;
        let row_scale = DeviceBuf::alloc((n as usize) * 4)?;
        let wm = DeviceBuf::alloc((n as usize) * (k as usize / 2))?;
        let sm = DeviceBuf::alloc((n as usize) * (k as usize / 16))?;
        unsafe {
            launch_quantize_bf16_to_nvfp4_group16(
                tmp_bf16.as_ptr(), tmp_data.as_mut_u8_ptr(), tmp_sc.as_mut_u8_ptr(), row_scale.as_mut_f32_ptr(), n, k,
            );
            launch_muse_repack_mma(
                tmp_data.as_u8_ptr(), tmp_sc.as_u8_ptr(), wm.as_mut_u8_ptr(), sm.as_mut_u8_ptr(), n, k,
            );
        }
        sync()?;
        let nvfp4 = Nvfp4Weight {
            data: DeviceBuf::alloc(16)?,
            scale_fp8: DeviceBuf::alloc(16)?,
            scale_fp8_swz: DeviceBuf::alloc(16)?,
            row_scale,
            wm: Some(wm),
            sm: Some(sm),
            n,
            k,
        };
        Ok(LinearWeight::Dual { fp8, nvfp4 })
    }
}

pub struct DFlash2LayerWeights {
    pub input_layernorm: DeviceBuf,
    pub post_attention_layernorm: DeviceBuf,
    pub attn_conv_base: DeviceBuf, // [2, 2, 2048] bf16
    pub attn_conv_proj: DeviceBuf, // [512, 2048] bf16
    pub mlp_conv_base: DeviceBuf,  // [2, 2, 2048] bf16
    pub mlp_conv_proj: DeviceBuf,  // [512, 2048] bf16
    pub q_proj: LinearWeight,      // [2048, 2048] dual nvfp4/fp8
    pub k_proj: DeviceBuf,         // [256, 2048] bf16
    pub v_proj: DeviceBuf,         // [256, 2048] bf16
    pub o_proj: LinearWeight,      // [2048, 2048] dual nvfp4/fp8
    pub q_norm: DeviceBuf,         // [128] bf16
    pub k_norm: DeviceBuf,         // [128] bf16
    pub gate_proj: LinearWeight,   // [6144, 2048] dual nvfp4/fp8
    pub up_proj: LinearWeight,     // [6144, 2048] dual nvfp4/fp8
    pub down_proj: LinearWeight,   // [2048, 6144] dual nvfp4/fp8
}

pub enum DraftLmHead {
    /// Shares `target.lm_head()` Q2+BF16 buffers directly with `N = hot_vocab` (0 extra VRAM!).
    SharedTargetQ2,
    /// Standalone `[hot_vocab, H]` Q2 screen + BF16 rescore (4x less DRAM than FP8, 0 unary_logits traffic!).
    Q2Bf16 {
        q2_data: DeviceBuf,
        q2_scale: DeviceBuf,
        bf16_data: DeviceBuf,
    },
    /// Legacy FP8 `[hot_vocab, H]` draft LM head (fallback or `TORTOISE_DFLASH_HEAD_FP8=1`).
    Fp8(Fp8Weight),
}

pub struct DFlash2Model {
    pub config: DFlash2Config,
    pub fc: LinearWeight,           // [H, 5*H] dual nvfp4/fp8
    pub hidden_norm: DeviceBuf,     // [H] bf16
    pub norm: DeviceBuf,            // [H] bf16
    pub layers: Vec<DFlash2LayerWeights>,
    pub selector_h_proj: DeviceBuf, // [256, H] bf16
    pub pred_cb: DeviceBuf,         // [VOCAB_SIZE, 256] bf16 (GPU-resident!)
    pub succ_cb: DeviceBuf,         // [hot_vocab, 256] bf16 (GPU-resident!)
    pub draft_lm_head: DraftLmHead,
    pub hot_vocab: usize,
}

pub struct DFlash2Snapshot {
    pub ctx_len: usize,
    pub k_caches: Vec<DeviceBuf>,
    pub v_caches: Vec<DeviceBuf>,
}

pub struct DFlash2Cache {
    pub ctx_len: usize,
    pub cache_bytes: usize,
    pub k_caches: Vec<DeviceBuf>, // num_layers x [sliding_window, kv_dim] bf16
    pub v_caches: Vec<DeviceBuf>,
}

impl DFlash2Cache {
    pub fn new(cfg: &DFlash2Config) -> Result<Self> {
        let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let cache_bytes = cfg.sliding_window * cfg.kv_dim() * 2;
        for _ in 0..cfg.num_hidden_layers {
            k_caches.push(DeviceBuf::alloc_zeroed(cache_bytes)?);
            v_caches.push(DeviceBuf::alloc_zeroed(cache_bytes)?);
        }
        Ok(Self { ctx_len: 0, cache_bytes, k_caches, v_caches })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn snapshot(&self) -> Result<DFlash2Snapshot> {
        let bytes = self.cache_bytes;
        let n_layers = self.k_caches.len();
        let mut k_caches = Vec::with_capacity(n_layers);
        let mut v_caches = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let kb = DeviceBuf::alloc(bytes)?;
            let vb = DeviceBuf::alloc(bytes)?;
            kb.copy_from_raw_device(self.k_caches[l].as_ptr(), bytes)?;
            vb.copy_from_raw_device(self.v_caches[l].as_ptr(), bytes)?;
            k_caches.push(kb);
            v_caches.push(vb);
        }
        Ok(DFlash2Snapshot { ctx_len: self.ctx_len, k_caches, v_caches })
    }

    pub fn restore(&mut self, snap: &DFlash2Snapshot) -> Result<()> {
        let bytes = self.cache_bytes;
        for l in 0..self.k_caches.len() {
            self.k_caches[l].copy_from_raw_device(snap.k_caches[l].as_ptr(), bytes)?;
            self.v_caches[l].copy_from_raw_device(snap.v_caches[l].as_ptr(), bytes)?;
        }
        self.ctx_len = snap.ctx_len;
        Ok(())
    }
}

pub struct DFlash2Workspace {
    pub ctx_proj: DeviceBuf,      // [max_t, 2048] bf16
    pub ctx_k: DeviceBuf,         // [max_t, 256] bf16
    pub ctx_v: DeviceBuf,         // [max_t, 256] bf16

    pub blk_ids: DeviceBuf,       // [DFLASH_MAX_BATCH_T] i32
    pub d_pos: DeviceBuf,         // [8] i32 (for single & batched CUDA Graph replay)
    pub d_ctx_len: DeviceBuf,     // [8] i32 (for single & batched CUDA Graph replay)
    pub blk_h: DeviceBuf,         // [DFLASH_MAX_BATCH_T, 2048] bf16
    pub blk_norm: DeviceBuf,      // [DFLASH_MAX_BATCH_T, 2048] bf16
    pub blk_prop_h: DeviceBuf,    // [DFLASH_MAX_BATCH_SLOTS, 2048] bf16 (packed proposal hidden states)
    pub blk_conv_c: DeviceBuf,    // [DFLASH_MAX_BATCH_T, 512] bf16
    pub blk_conv_out: DeviceBuf,  // [DFLASH_MAX_BATCH_T, 2048] bf16
    pub blk_q: DeviceBuf,         // [DFLASH_MAX_BATCH_T, 2048] bf16
    pub blk_k: DeviceBuf,         // [DFLASH_MAX_BATCH_T, 256] bf16
    pub blk_v: DeviceBuf,         // [DFLASH_MAX_BATCH_T, 256] bf16
    pub blk_attn: DeviceBuf,      // [DFLASH_MAX_BATCH_T, 2048] bf16
    pub blk_o: DeviceBuf,         // [DFLASH_MAX_BATCH_T, 2048] bf16
    pub blk_g: DeviceBuf,         // [DFLASH_MAX_BATCH_T, 6144] bf16
    pub blk_u: DeviceBuf,         // [DFLASH_MAX_BATCH_T, 6144] bf16
    pub blk_mlp: DeviceBuf,       // [DFLASH_MAX_BATCH_T, 2048] bf16

    pub unary_logits: DeviceBuf,  // [DFLASH_MAX_BATCH_SLOTS, hot_vocab] f32
    pub topk_ids: DeviceBuf,      // [DFLASH_MAX_BATCH_SLOTS, 16] i32
    pub topk_vals: DeviceBuf,     // [DFLASH_MAX_BATCH_SLOTS, 16] f32
    pub sel_h: DeviceBuf,         // [DFLASH_MAX_BATCH_SLOTS, 256] bf16

    /// Persistent CUDA Graphs per (slot_idx, blk_sz) for zero-overhead drafting!
    pub draft_graphs: Vec<Vec<Option<CudaGraphExec>>>,
    /// Persistent CUDA Graphs per (slot_idx, n_accept 1..=8) for zero-overhead context ingest!
    pub ingest_graphs: Vec<Vec<Option<CudaGraphExec>>>,
    pub d_ingest_pos: DeviceBuf,
    /// Persistent batched draft CUDA Graphs keyed by (sorted slot_indices, blk_sz)
    pub batch_draft_graphs: std::collections::HashMap<(Vec<usize>, usize), CudaGraphExec>,
    pub batch_draft_hits: std::collections::HashMap<(Vec<usize>, usize), u32>,
}

impl DFlash2Workspace {
    pub fn new(cfg: &DFlash2Config, max_t: usize, hot_vocab: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let conv_proj_dim = cfg.conv_proj_dim();
        let inter = cfg.intermediate_size;
        Ok(Self {
            ctx_proj: DeviceBuf::alloc(max_t * h * 2)?,
            ctx_k: DeviceBuf::alloc(max_t * kv_dim * 2)?,
            ctx_v: DeviceBuf::alloc(max_t * kv_dim * 2)?,

            blk_ids: DeviceBuf::alloc((DFLASH_MAX_BATCH_T + 2) * 4)?,
            d_pos: DeviceBuf::alloc(8 * 4)?,
            d_ctx_len: DeviceBuf::alloc(8 * 4)?,
            blk_h: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * h * 2)?,
            blk_norm: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * h * 2)?,
            blk_prop_h: DeviceBuf::alloc(DFLASH_MAX_BATCH_SLOTS * h * 2)?,
            blk_conv_c: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * conv_proj_dim * 2)?,
            blk_conv_out: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * h * 2)?,
            blk_q: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * q_dim * 2)?,
            blk_k: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * kv_dim * 2)?,
            blk_v: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * kv_dim * 2)?,
            blk_attn: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * q_dim * 2)?,
            blk_o: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * h * 2)?,
            blk_g: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * inter * 2)?,
            blk_u: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * inter * 2)?,
            blk_mlp: DeviceBuf::alloc(DFLASH_MAX_BATCH_T * h * 2)?,

            unary_logits: DeviceBuf::alloc(DFLASH_MAX_BATCH_SLOTS * hot_vocab * 4)?,
            topk_ids: DeviceBuf::alloc(DFLASH_MAX_BATCH_SLOTS * cfg.selector_top_k * 4)?,
            topk_vals: DeviceBuf::alloc(DFLASH_MAX_BATCH_SLOTS * cfg.selector_top_k * 4)?,
            sel_h: DeviceBuf::alloc(DFLASH_MAX_BATCH_SLOTS * DFLASH_SELECTOR_RANK * 2)?,
            draft_graphs: (0..12).map(|_| (0..=cfg.block_size.max(DFLASH_BLOCK_SIZE)).map(|_| None).collect()).collect(),
            ingest_graphs: (0..12).map(|_| (0..=cfg.block_size.max(DFLASH_BLOCK_SIZE)).map(|_| None).collect()).collect(),
            d_ingest_pos: DeviceBuf::alloc(4)?,
            batch_draft_graphs: std::collections::HashMap::new(),
            batch_draft_hits: std::collections::HashMap::new(),
        })
    }
}

fn build_hot_vocab_draft_head(target_head: &LinearWeight, hot_vocab: usize, h: usize) -> Result<DraftLmHead> {
    let force_fp8 = std::env::var("TORTOISE_DFLASH_HEAD_FP8").as_deref() == Ok("1");
    if !force_fp8 && matches!(h, 2048 | 2560 | 3072) {
        if let LinearWeight::Q2Bf16 { n, k, .. } = target_head {
            if *k as usize == h && hot_vocab <= *n as usize {
                return Ok(DraftLmHead::SharedTargetQ2);
            }
        }
        let n = hot_vocab as i32;
        let k = h as i32;
        let bf16_data = DeviceBuf::alloc(hot_vocab * h * 2)?;
        match target_head {
            LinearWeight::Q2Bf16 { bf16_data: src, .. } | LinearWeight::Bf16 { data: src, .. } => {
                bf16_data.copy_from_raw_device(src.as_ptr(), hot_vocab * h * 2)?;
            }
            LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => {
                unsafe {
                    launch_dequant_fp8_to_bf16_rowwise(fw.data.as_u8_ptr(), fw.scale.as_f32_ptr(), bf16_data.as_mut_ptr(), n, k);
                }
            }
            LinearWeight::Nvfp4(nw) => {
                unsafe {
                    launch_dequant_nvfp4_group16_to_bf16(
                        nw.data.as_u8_ptr(), nw.scale_fp8.as_u8_ptr(), nw.row_scale.as_f32_ptr(),
                        bf16_data.as_mut_ptr(), n, k,
                    );
                }
            }
        }
        let q2_data = DeviceBuf::alloc(hot_vocab * (h / 4))?;
        let q2_scale = DeviceBuf::alloc(hot_vocab * (h / 64) * 2)?;
        unsafe {
            launch_quantize_bf16_to_q2_group64(bf16_data.as_ptr(), q2_data.as_mut_u8_ptr(), q2_scale.as_mut_ptr(), n, k);
        }
        sync()?;
        return Ok(DraftLmHead::Q2Bf16 { q2_data, q2_scale, bf16_data });
    }
    Ok(DraftLmHead::Fp8(build_hot_vocab_fp8_head(target_head, hot_vocab, h)?))
}

fn build_hot_vocab_fp8_head(target_head: &LinearWeight, hot_vocab: usize, h: usize) -> Result<Fp8Weight> {
    let n = hot_vocab as i32;
    let k = h as i32;
    let data = DeviceBuf::alloc(hot_vocab * h)?;
    let scale = DeviceBuf::alloc(hot_vocab * 4)?;
    match target_head {
        LinearWeight::Q2Bf16 { bf16_data, .. } | LinearWeight::Bf16 { data: bf16_data, .. } => {
            unsafe {
                launch_quantize_bf16_to_fp8_rowwise(bf16_data.as_ptr(), data.as_mut_u8_ptr(), scale.as_mut_f32_ptr(), n, k);
            }
        }
        LinearWeight::Fp8(fw) | LinearWeight::Dual { fp8: fw, .. } => {
            data.copy_from_raw_device(fw.data.as_ptr(), hot_vocab * h)?;
            scale.copy_from_raw_device(fw.scale.as_ptr(), hot_vocab * 4)?;
        }
        LinearWeight::Nvfp4(nw) => {
            let tmp_bf16 = DeviceBuf::alloc(hot_vocab * h * 2)?;
            unsafe {
                launch_dequant_nvfp4_group16_to_bf16(
                    nw.data.as_u8_ptr(), nw.scale_fp8.as_u8_ptr(), nw.row_scale.as_f32_ptr(),
                    tmp_bf16.as_mut_ptr(), n, k,
                );
                launch_quantize_bf16_to_fp8_rowwise(tmp_bf16.as_ptr(), data.as_mut_u8_ptr(), scale.as_mut_f32_ptr(), n, k);
            }
        }
    }
    sync()?;
    Ok(Fp8Weight { data, scale, mx_data: None, mx_scale: None, n, k })
}

impl DFlash2Model {
    pub fn load(draft_dir: &Path, target: &EngineModel) -> Result<Self> {
        Self::load_with_head(draft_dir, target.hidden_size(), VOCAB_SIZE, target.lm_head())
    }

    pub fn load_with_head(
        draft_dir: &Path,
        target_hidden: usize,
        target_vocab: usize,
        target_lm_head: &LinearWeight,
    ) -> Result<Self> {
        let config = DFlash2Config::from_dir(draft_dir)?;
        anyhow::ensure!(
            config.hidden_size == target_hidden,
            "DFlash2 hidden_size ({}) != target hidden_size ({})",
            config.hidden_size, target_hidden
        );
        let st_path = draft_dir.join("model.safetensors");
        info!(
            "Loading DFlash2 drafter from {:?} (H={}, inter={}, Q={}x{}, KV={}x{}, blk={}, k_conv={}, sel_k={}, rope_theta={}, no_rope={:?})",
            st_path, config.hidden_size, config.intermediate_size,
            config.num_attention_heads, config.head_dim,
            config.num_key_value_heads, config.head_dim,
            config.block_size, config.conv_kernel_size, config.selector_top_k,
            config.rope_theta, config.no_rope_layers
        );
        let st = SingleSafeTensors::open(&st_path)?;

        let max_vocab = config.vocab_size.min(target_vocab);
        let default_hot_vocab = if matches!(target_lm_head, LinearWeight::Q2Bf16 { .. }) && max_vocab >= 260_000 {
            max_vocab
        } else {
            DFLASH_DEFAULT_HOT_VOCAB
        };
        let hot_vocab = std::env::var("TORTOISE_DFLASH_HOT_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_hot_vocab)
            .clamp(4096, max_vocab) & !15;

        let fc = st.upload_device_dual("fc.weight")?;
        let hidden_norm = st.upload_device("hidden_norm.weight")?;
        let norm = st.upload_device("norm.weight")?;
        let selector_h_proj = st.upload_device("candidate_selector.hidden_projection.weight")?;
        let pred_cb = st.upload_device("candidate_selector.predecessor_codebook")?;
        let succ_bytes = st.get_bytes("candidate_selector.successor_codebook")?;
        let succ_cb = DeviceBuf::from_bytes(&succ_bytes[..hot_vocab * DFLASH_SELECTOR_RANK * 2])?;
        let draft_lm_head = build_hot_vocab_draft_head(target_lm_head, hot_vocab, config.hidden_size)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let p = format!("layers.{}", l);
            layers.push(DFlash2LayerWeights {
                input_layernorm: st.upload_device(&format!("{}.input_layernorm.weight", p))?,
                post_attention_layernorm: st.upload_device(&format!("{}.post_attention_layernorm.weight", p))?,
                attn_conv_base: st.upload_device(&format!("{}.attention_conv.base_kernel", p))?,
                attn_conv_proj: st.upload_device(&format!("{}.attention_conv.kernel_projection.weight", p))?,
                mlp_conv_base: st.upload_device(&format!("{}.mlp_conv.base_kernel", p))?,
                mlp_conv_proj: st.upload_device(&format!("{}.mlp_conv.kernel_projection.weight", p))?,
                q_proj: st.upload_device_dual(&format!("{}.self_attn.q_proj.weight", p))?,
                k_proj: st.upload_device(&format!("{}.self_attn.k_proj.weight", p))?,
                v_proj: st.upload_device(&format!("{}.self_attn.v_proj.weight", p))?,
                o_proj: st.upload_device_dual(&format!("{}.self_attn.o_proj.weight", p))?,
                q_norm: st.upload_device(&format!("{}.self_attn.q_norm.weight", p))?,
                k_norm: st.upload_device(&format!("{}.self_attn.k_norm.weight", p))?,
                gate_proj: st.upload_device_dual(&format!("{}.mlp.gate_proj.weight", p))?,
                up_proj: st.upload_device_dual(&format!("{}.mlp.up_proj.weight", p))?,
                down_proj: st.upload_device_dual(&format!("{}.mlp.down_proj.weight", p))?,
            });
        }
        sync()?;
        let head_desc = match &draft_lm_head {
            DraftLmHead::SharedTargetQ2 => "shared Q2+BF16 head (0 extra VRAM)",
            DraftLmHead::Q2Bf16 { .. } => "Q2+BF16 head",
            DraftLmHead::Fp8(_) => "FP8 head",
        };
        let body_desc = match &fc {
            LinearWeight::Dual { .. } => "Dual NVFP4-MMA/MXFP8",
            _ => "FP8",
        };
        info!(
            "Loaded DFlash2 drafter ({} {} layers + {} fc + {}K hot-vocab {} + GPU CandidateSelector, taps={:?})",
            config.num_hidden_layers, body_desc, body_desc, hot_vocab / 1024, head_desc, config.target_layer_ids
        );
        Ok(Self { config, fc, hidden_norm, norm, layers, selector_h_proj, pred_cb, succ_cb, draft_lm_head, hot_vocab })
    }

    /// Ingest `n` newly verified target tokens' 5-layer taps `[n, 5*H]` into DFlash2 sliding KV cache.
    pub fn ingest_context_ptr(
        &self,
        cublas: &CublasHandle,
        scratch: &DeviceBuf,
        ws: &DFlash2Workspace,
        cache: &mut DFlash2Cache,
        taps_ptr: *const c_void,
        n: usize,
        start_pos: usize,
    ) -> Result<()> {
        if n == 0 { return Ok(()); }
        let ni = n as i32;
        let h = self.config.hidden_size as i32;
        let kv_dim = self.config.kv_dim() as i32;
        let q_heads = self.config.num_attention_heads as i32;
        let kv_heads = self.config.num_key_value_heads as i32;
        let eps = self.config.rms_norm_eps;
        let rope_theta = self.config.rope_theta;
        let win = self.config.sliding_window as i32;

        cublas.linear_weight_nt(ni, &self.fc, taps_ptr, ws.ctx_proj.as_mut_ptr(), false, scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.ctx_proj.as_ptr(), self.hidden_norm.as_ptr(), ws.ctx_proj.as_mut_ptr(), ni, h, eps);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            let l_theta = self.config.layer_rope_theta(l);
            cublas.linear_bf16_nt(ni, kv_dim, h, ws.ctx_proj.as_ptr(), layer.k_proj.as_ptr(), ws.ctx_k.as_mut_ptr(), false)?;
            cublas.linear_bf16_nt(ni, kv_dim, h, ws.ctx_proj.as_ptr(), layer.v_proj.as_ptr(), ws.ctx_v.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_qk_norm_rope_bf16(
                    std::ptr::null_mut(), ws.ctx_k.as_mut_ptr(),
                    std::ptr::null(), layer.k_norm.as_ptr(),
                    ni, q_heads, kv_heads, start_pos as i32, std::ptr::null(), eps, l_theta,
                );
                launch_dflash_kv_write_bf16(
                    ws.ctx_k.as_ptr(), ws.ctx_v.as_ptr(),
                    cache.k_caches[l].as_mut_ptr(), cache.v_caches[l].as_mut_ptr(),
                    ni, kv_dim, start_pos as i32, win,
                );
            }
        }
        cache.ctx_len = start_pos + n;
        Ok(())
    }

    /// CUDA-graphed context ingest for `n = 1..=block_size` from a fixed `taps_ptr` (e.g. `ws.dflash_taps()`).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context_ptr_graphed(
        &self,
        cublas: &CublasHandle,
        scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        cache: &mut DFlash2Cache,
        taps_ptr: *const c_void,
        n: usize,
        start_pos: usize,
        graph_slot: Option<usize>,
    ) -> Result<()> {
        if n == 0 { return Ok(()); }
        let Some(slot_idx) = graph_slot.filter(|&s| s < ws.ingest_graphs.len() && n < ws.ingest_graphs[s].len()) else {
            return self.ingest_context_ptr(cublas, scratch, ws, cache, taps_ptr, n, start_pos);
        };
        let pos_i32 = start_pos as i32;
        ws.d_ingest_pos.copy_from_host_async(&pos_i32.to_le_bytes())?;
        if ws.ingest_graphs[slot_idx][n].is_none() {
            let ni = n as i32;
            let h = self.config.hidden_size as i32;
            let kv_dim = self.config.kv_dim() as i32;
            let q_heads = self.config.num_attention_heads as i32;
            let kv_heads = self.config.num_key_value_heads as i32;
            let eps = self.config.rms_norm_eps;
            let win = self.config.sliding_window as i32;
            let d_pos = ws.d_ingest_pos.as_i32_ptr();
            sync()?;
            CudaGraphExec::begin_capture()?;
            let res = (|| -> Result<()> {
                cublas.linear_weight_nt(ni, &self.fc, taps_ptr, ws.ctx_proj.as_mut_ptr(), false, scratch)?;
                unsafe {
                    launch_rmsnorm_plain_bf16(ws.ctx_proj.as_ptr(), self.hidden_norm.as_ptr(), ws.ctx_proj.as_mut_ptr(), ni, h, eps);
                }
                for (l, layer) in self.layers.iter().enumerate() {
                    let l_theta = self.config.layer_rope_theta(l);
                    cublas.linear_bf16_nt(ni, kv_dim, h, ws.ctx_proj.as_ptr(), layer.k_proj.as_ptr(), ws.ctx_k.as_mut_ptr(), false)?;
                    cublas.linear_bf16_nt(ni, kv_dim, h, ws.ctx_proj.as_ptr(), layer.v_proj.as_ptr(), ws.ctx_v.as_mut_ptr(), false)?;
                    unsafe {
                        launch_dflash_qk_norm_rope_bf16(
                            std::ptr::null_mut(), ws.ctx_k.as_mut_ptr(),
                            std::ptr::null(), layer.k_norm.as_ptr(),
                            ni, q_heads, kv_heads, 0, d_pos, eps, l_theta,
                        );
                        launch_dflash_kv_write_bf16_dpos(
                            ws.ctx_k.as_ptr(), ws.ctx_v.as_ptr(),
                            cache.k_caches[l].as_mut_ptr(), cache.v_caches[l].as_mut_ptr(),
                            ni, kv_dim, d_pos, win,
                        );
                    }
                }
                Ok(())
            })();
            let graph = CudaGraphExec::end_capture()?;
            res?;
            ws.ingest_graphs[slot_idx][n] = Some(graph);
        }
        ws.ingest_graphs[slot_idx][n].as_ref().unwrap().launch()?;
        cache.ctx_len = start_pos + n;
        Ok(())
    }

    /// Batched context ingest for `B` slots whose target taps live contiguously in `taps_base_ptr`
    /// (`[total_t, 5 * H]`). Reads `fc` and `k_proj`/`v_proj` weights ONCE instead of `B` times!
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context_batch(
        &self,
        cublas: &CublasHandle,
        scratch: &DeviceBuf,
        ws: &DFlash2Workspace,
        caches: &mut [&mut DFlash2Cache],
        taps_base_ptr: *const c_void,
        row_offsets: &[usize],
        n_accepts: &[usize],
        start_positions: &[usize],
        total_t: usize,
    ) -> Result<()> {
        let b = caches.len();
        if b == 0 || total_t == 0 { return Ok(()); }
        let ti = total_t as i32;
        let h = self.config.hidden_size as i32;
        let kv_dim = self.config.kv_dim();
        let kv_dim_i = kv_dim as i32;
        let q_heads = self.config.num_attention_heads as i32;
        let kv_heads = self.config.num_key_value_heads as i32;
        let eps = self.config.rms_norm_eps;
        let rope_theta = self.config.rope_theta;
        let win = self.config.sliding_window as i32;

        cublas.linear_weight_nt(ti, &self.fc, taps_base_ptr, ws.ctx_proj.as_mut_ptr(), false, scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.ctx_proj.as_ptr(), self.hidden_norm.as_ptr(), ws.ctx_proj.as_mut_ptr(), ti, h, eps);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            let l_theta = self.config.layer_rope_theta(l);
            cublas.linear_bf16_nt(ti, kv_dim_i, h, ws.ctx_proj.as_ptr(), layer.k_proj.as_ptr(), ws.ctx_k.as_mut_ptr(), false)?;
            cublas.linear_bf16_nt(ti, kv_dim_i, h, ws.ctx_proj.as_ptr(), layer.v_proj.as_ptr(), ws.ctx_v.as_mut_ptr(), false)?;
            for i in 0..b {
                let n = n_accepts[i];
                if n == 0 { continue; }
                let off_bytes = row_offsets[i] * kv_dim * 2;
                unsafe {
                    let k_ptr = (ws.ctx_k.as_mut_ptr() as *mut u8).add(off_bytes) as *mut c_void;
                    let v_ptr = (ws.ctx_v.as_ptr() as *const u8).add(off_bytes) as *const c_void;
                    launch_dflash_qk_norm_rope_bf16(
                        std::ptr::null_mut(), k_ptr,
                        std::ptr::null(), layer.k_norm.as_ptr(),
                        n as i32, q_heads, kv_heads, start_positions[i] as i32, std::ptr::null(), eps, l_theta,
                    );
                    launch_dflash_kv_write_bf16(
                        k_ptr as *const c_void, v_ptr,
                        caches[i].k_caches[l].as_mut_ptr(), caches[i].v_caches[l].as_mut_ptr(),
                        n as i32, kv_dim_i, start_positions[i] as i32, win,
                    );
                }
            }
        }
        for i in 0..b {
            caches[i].ctx_len = start_positions[i] + n_accepts[i];
        }
        Ok(())
    }

    fn run_draft_lm_head_topk(
        &self,
        cublas: &CublasHandle,
        target_lm_head: &LinearWeight,
        target_deq_scratch: &DeviceBuf,
        ws: &DFlash2Workspace,
        prop_h: *const c_void,
        slots: i32,
    ) -> Result<()> {
        let h = self.config.hidden_size as i32;
        let n = self.hot_vocab as i32;
        let topk = self.config.selector_top_k as i32;
        match &self.draft_lm_head {
            DraftLmHead::SharedTargetQ2 => {
                if let LinearWeight::Q2Bf16 { q2_data, q2_scale, bf16_data, .. } = target_lm_head {
                    unsafe {
                        launch_q2_bf16_lmhead_topk_mma(
                            prop_h,
                            q2_data.as_u8_ptr(),
                            q2_scale.as_ptr(),
                            bf16_data.as_ptr(),
                            target_deq_scratch.as_mut_i32_ptr(),
                            ws.topk_ids.as_mut_i32_ptr(),
                            ws.topk_vals.as_mut_f32_ptr(),
                            slots,
                            n,
                            h,
                            topk,
                        );
                    }
                    return Ok(());
                }
                anyhow::bail!("SharedTargetQ2 requires Q2Bf16 target lm_head");
            }
            DraftLmHead::Q2Bf16 { q2_data, q2_scale, bf16_data } => {
                unsafe {
                    launch_q2_bf16_lmhead_topk_mma(
                        prop_h,
                        q2_data.as_u8_ptr(),
                        q2_scale.as_ptr(),
                        bf16_data.as_ptr(),
                        target_deq_scratch.as_mut_i32_ptr(),
                        ws.topk_ids.as_mut_i32_ptr(),
                        ws.topk_vals.as_mut_f32_ptr(),
                        slots,
                        n,
                        h,
                        topk,
                    );
                }
                Ok(())
            }
            DraftLmHead::Fp8(fw) => {
                cublas.linear_fp8_nt(slots, fw, prop_h, ws.unary_logits.as_mut_ptr(), true, target_deq_scratch)?;
                unsafe {
                    launch_topk16_f32(ws.unary_logits.as_f32_ptr(), ws.topk_ids.as_mut_i32_ptr(), ws.topk_vals.as_mut_f32_ptr(), slots, n);
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_draft_ops_raw(
        &self,
        cublas: &CublasHandle,
        embed_weight: &DeviceBuf,
        target_lm_head: &LinearWeight,
        target_deq_scratch: &DeviceBuf,
        ws: &DFlash2Workspace,
        cache: &DFlash2Cache,
        blk_sz: usize,
        anchor_pos: usize,
        d_pos: *const i32,
        d_ctx_len: *const i32,
        trim_thresh: f32,
    ) -> Result<()> {
        let bi = blk_sz as i32;
        let h = self.config.hidden_size;
        let hi = h as i32;
        let kv_dim = self.config.kv_dim() as i32;
        let conv_proj_dim = self.config.conv_proj_dim() as i32;
        let k_conv = self.config.conv_kernel_size as i32;
        let k_cand = self.config.selector_top_k as i32;
        let inter = self.config.intermediate_size as i32;
        let q_heads = self.config.num_attention_heads as i32;
        let kv_heads = self.config.num_key_value_heads as i32;
        let eps = self.config.rms_norm_eps;
        let win = self.config.sliding_window as i32;

        unsafe {
            launch_embed_lookup_bf16(ws.blk_ids.as_i32_ptr(), embed_weight.as_ptr(), ws.blk_h.as_mut_ptr(), bi, hi);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            let l_theta = self.config.layer_rope_theta(l);
            unsafe {
                launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), layer.input_layernorm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, hi, eps);
            }
            cublas.linear_bf16_nt(bi, conv_proj_dim, hi, ws.blk_norm.as_ptr(), layer.attn_conv_proj.as_ptr(), ws.blk_conv_c.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_grouped_conv_k_bf16(ws.blk_norm.as_ptr(), ws.blk_conv_c.as_ptr(), layer.attn_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, hi, 0, k_conv);
            }
            cublas.linear_weight_nt(bi, &layer.q_proj, ws.blk_conv_out.as_ptr(), ws.blk_q.as_mut_ptr(), false, target_deq_scratch)?;
            cublas.linear_bf16_nt(bi, kv_dim, hi, ws.blk_conv_out.as_ptr(), layer.k_proj.as_ptr(), ws.blk_k.as_mut_ptr(), false)?;
            cublas.linear_bf16_nt(bi, kv_dim, hi, ws.blk_conv_out.as_ptr(), layer.v_proj.as_ptr(), ws.blk_v.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_qk_norm_rope_bf16(
                    ws.blk_q.as_mut_ptr(), ws.blk_k.as_mut_ptr(),
                    layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                    bi, q_heads, kv_heads, anchor_pos as i32, d_pos, eps, l_theta,
                );
                launch_dflash_block_attn_bf16(
                    ws.blk_q.as_ptr(), cache.k_caches[l].as_ptr(), cache.v_caches[l].as_ptr(),
                    ws.blk_k.as_ptr(), ws.blk_v.as_ptr(), ws.blk_attn.as_mut_ptr(),
                    bi, q_heads, kv_heads, cache.ctx_len as i32, d_ctx_len, win,
                );
            }
            cublas.linear_weight_nt(bi, &layer.o_proj, ws.blk_attn.as_ptr(), ws.blk_o.as_mut_ptr(), false, target_deq_scratch)?;
            unsafe {
                launch_dflash_grouped_conv_k_bf16(ws.blk_o.as_ptr(), ws.blk_conv_c.as_ptr(), layer.attn_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, hi, 1, k_conv);
                launch_add_bf16_inplace(ws.blk_h.as_mut_ptr(), ws.blk_conv_out.as_mut_ptr(), bi * hi);
            }

            unsafe {
                launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), layer.post_attention_layernorm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, hi, eps);
            }
            cublas.linear_bf16_nt(bi, conv_proj_dim, hi, ws.blk_norm.as_ptr(), layer.mlp_conv_proj.as_ptr(), ws.blk_conv_c.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_grouped_conv_k_bf16(ws.blk_norm.as_ptr(), ws.blk_conv_c.as_ptr(), layer.mlp_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, hi, 0, k_conv);
            }
            cublas.linear_weight_nt(bi, &layer.gate_proj, ws.blk_conv_out.as_ptr(), ws.blk_g.as_mut_ptr(), false, target_deq_scratch)?;
            cublas.linear_weight_nt(bi, &layer.up_proj, ws.blk_conv_out.as_ptr(), ws.blk_u.as_mut_ptr(), false, target_deq_scratch)?;
            unsafe {
                launch_silu_mul_bf16(ws.blk_g.as_ptr(), ws.blk_u.as_ptr(), ws.blk_g.as_mut_ptr(), bi * inter);
            }
            cublas.linear_weight_nt(bi, &layer.down_proj, ws.blk_g.as_ptr(), ws.blk_mlp.as_mut_ptr(), false, target_deq_scratch)?;
            unsafe {
                launch_dflash_grouped_conv_k_bf16(ws.blk_mlp.as_ptr(), ws.blk_conv_c.as_ptr(), layer.mlp_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, hi, 1, k_conv);
                launch_add_bf16_inplace(ws.blk_h.as_mut_ptr(), ws.blk_conv_out.as_mut_ptr(), bi * hi);
            }
        }

        unsafe {
            launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), self.norm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, hi, eps);
        }

        let prop_h = unsafe { (ws.blk_norm.as_ptr() as *const u8).add(h * 2) as *const c_void };
        let slots = (blk_sz - 1) as i32;

        // Hot-vocab draft LM head -> GPU Top-K + GPU CandidateSelector!
        self.run_draft_lm_head_topk(cublas, target_lm_head, target_deq_scratch, ws, prop_h, slots)?;
        cublas.linear_bf16_nt(slots, DFLASH_SELECTOR_RANK as i32, hi, prop_h, self.selector_h_proj.as_ptr(), ws.sel_h.as_mut_ptr(), false)?;
        unsafe {
            if trim_thresh > 0.0 {
                launch_dflash_candidate_selector_k_trim_bf16(
                    ws.blk_ids.as_mut_i32_ptr(),
                    ws.topk_ids.as_i32_ptr(),
                    ws.topk_vals.as_f32_ptr(),
                    ws.sel_h.as_ptr(),
                    self.pred_cb.as_ptr(),
                    self.succ_cb.as_ptr(),
                    slots,
                    k_cand,
                    trim_thresh,
                );
            } else {
                launch_dflash_candidate_selector_k_bf16(
                    ws.blk_ids.as_mut_i32_ptr(),
                    ws.topk_ids.as_i32_ptr(),
                    ws.topk_vals.as_f32_ptr(),
                    ws.sel_h.as_ptr(),
                    self.pred_cb.as_ptr(),
                    self.succ_cb.as_ptr(),
                    slots,
                    k_cand,
                );
            }
        }
        Ok(())
    }

    /// Draft `block_size - 1` proposals following `anchor_tok` -> returns `[anchor_tok, d1..d_{k}]` (`block_size` tokens).
    /// When `graph_slot` is `Some(slot)`, captures and replays a persistent CUDA Graph per `(slot, block_size)`.
    pub fn draft_block(
        &self,
        target: &EngineModel,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        cache: &DFlash2Cache,
        anchor_tok: i32,
        anchor_pos: usize,
        block_size: usize,
        graph_slot: Option<usize>,
    ) -> Result<Vec<i32>> {
        self.draft_block_raw(
            target.cublas(), target.embed_weight(), target.lm_head(),
            target_deq_scratch, ws, cache, anchor_tok, anchor_pos, block_size, graph_slot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_block_inner(
        &self,
        cublas: &CublasHandle,
        embed_weight: &DeviceBuf,
        target_lm_head: &LinearWeight,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        cache: &DFlash2Cache,
        anchor_tok: i32,
        anchor_pos: usize,
        block_size: usize,
        trim_thresh: f32,
        graph_slot: Option<usize>,
    ) -> Result<Vec<i32>> {
        let blk_sz = block_size.clamp(2, self.config.block_size);
        let do_trim = trim_thresh > 0.0 && blk_sz > 2;
        let out_len = if do_trim { blk_sz + 1 } else { blk_sz };
        let mut blk = vec![self.config.mask_token_id; out_len];
        blk[0] = anchor_tok;
        if do_trim { blk[blk_sz] = blk_sz as i32; }
        let id_bytes = unsafe { std::slice::from_raw_parts(blk.as_ptr() as *const u8, blk_sz * 4) };
        ws.blk_ids.copy_from_host_async(id_bytes)?;

        if let Some(slot_idx) = graph_slot.filter(|&s| s < ws.draft_graphs.len()) {
            let pos_i32 = anchor_pos as i32;
            let ctx_i32 = cache.ctx_len as i32;
            ws.d_pos.copy_from_host_async(&pos_i32.to_le_bytes())?;
            ws.d_ctx_len.copy_from_host_async(&ctx_i32.to_le_bytes())?;
            if ws.draft_graphs[slot_idx][blk_sz].is_none() {
                sync()?;
                CudaGraphExec::begin_capture()?;
                let res = self.execute_draft_ops_raw(
                    cublas, embed_weight, target_lm_head, target_deq_scratch, ws, cache, blk_sz,
                    0, ws.d_pos.as_i32_ptr(), ws.d_ctx_len.as_i32_ptr(),
                    if do_trim { trim_thresh } else { 0.0 },
                );
                let graph = CudaGraphExec::end_capture()?;
                res?;
                ws.draft_graphs[slot_idx][blk_sz] = Some(graph);
            }
            ws.draft_graphs[slot_idx][blk_sz].as_ref().unwrap().launch()?;
        } else {
            self.execute_draft_ops_raw(
                cublas, embed_weight, target_lm_head, target_deq_scratch, ws, cache, blk_sz,
                anchor_pos, std::ptr::null(), std::ptr::null(),
                if do_trim { trim_thresh } else { 0.0 },
            )?;
        }

        let out_bytes = unsafe { std::slice::from_raw_parts_mut(blk.as_mut_ptr() as *mut u8, out_len * 4) };
        ws.blk_ids.copy_to_host(out_bytes)?;
        if do_trim {
            let keep = (blk[blk_sz] as usize).clamp(2, blk_sz);
            blk.truncate(keep);
        }
        Ok(blk)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_raw(
        &self,
        cublas: &CublasHandle,
        embed_weight: &DeviceBuf,
        target_lm_head: &LinearWeight,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        cache: &DFlash2Cache,
        anchor_tok: i32,
        anchor_pos: usize,
        block_size: usize,
        graph_slot: Option<usize>,
    ) -> Result<Vec<i32>> {
        self.draft_block_inner(
            cublas, embed_weight, target_lm_head, target_deq_scratch, ws, cache,
            anchor_tok, anchor_pos, block_size, 0.0, graph_slot,
        )
    }

    /// Confidence-trimmed adaptive draft for B=1: drafts `max_block_size` via CUDA Graph,
    /// computes `cum_p >= trim_thresh` on-device inside CandidateSelector, and returns
    /// trimmed `2..=max_block_size` tokens in a SINGLE 36-byte D2H transfer!
    pub fn draft_block_adaptive(
        &self,
        target: &EngineModel,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        cache: &DFlash2Cache,
        anchor_tok: i32,
        anchor_pos: usize,
        max_block_size: usize,
        trim_thresh: f32,
        graph_slot: Option<usize>,
    ) -> Result<Vec<i32>> {
        self.draft_block_adaptive_raw(
            target.cublas(), target.embed_weight(), target.lm_head(),
            target_deq_scratch, ws, cache, anchor_tok, anchor_pos, max_block_size, trim_thresh, graph_slot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_adaptive_raw(
        &self,
        cublas: &CublasHandle,
        embed_weight: &DeviceBuf,
        target_lm_head: &LinearWeight,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        cache: &DFlash2Cache,
        anchor_tok: i32,
        anchor_pos: usize,
        max_block_size: usize,
        trim_thresh: f32,
        graph_slot: Option<usize>,
    ) -> Result<Vec<i32>> {
        self.draft_block_inner(
            cublas, embed_weight, target_lm_head, target_deq_scratch, ws, cache,
            anchor_tok, anchor_pos, max_block_size, trim_thresh, graph_slot,
        )
    }

    /// Batched DFlash2 drafting for `B = 2..=8` slots in ONE forward pass (reads DFlash2 FP8 weights once!).
    pub fn draft_batch(
        &self,
        target: &EngineModel,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        caches: &[&DFlash2Cache],
        slot_indices: &[usize],
        anchor_toks: &[i32],
        anchor_positions: &[usize],
        block_size: usize,
    ) -> Result<Vec<Vec<i32>>> {
        self.draft_batch_raw(
            target.cublas(), target.embed_weight(), target.lm_head(),
            target_deq_scratch, ws, caches, slot_indices, anchor_toks, anchor_positions, block_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch_raw(
        &self,
        cublas: &CublasHandle,
        embed_weight: &DeviceBuf,
        target_lm_head: &LinearWeight,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        caches: &[&DFlash2Cache],
        slot_indices: &[usize],
        anchor_toks: &[i32],
        anchor_positions: &[usize],
        block_size: usize,
    ) -> Result<Vec<Vec<i32>>> {
        let b = caches.len();
        let blk_sz = block_size.clamp(2, self.config.block_size);
        let total_t = b * blk_sz;
        let slots_per = blk_sz - 1;
        let total_slots = b * slots_per;
        anyhow::ensure!(
            b >= 1 && b <= 8 && slot_indices.len() == b && total_t <= DFLASH_MAX_BATCH_T && total_slots <= DFLASH_MAX_BATCH_SLOTS,
            "draft_batch: B={} blk_sz={} exceeds workspace limits", b, blk_sz
        );

        let mut flat_ids = vec![self.config.mask_token_id; total_t];
        let mut pos_i32 = [0i32; 8];
        let mut ctx_i32 = [0i32; 8];
        for i in 0..b {
            flat_ids[i * blk_sz] = anchor_toks[i];
            pos_i32[i] = anchor_positions[i] as i32;
            ctx_i32[i] = caches[i].ctx_len as i32;
        }
        let id_bytes = unsafe { std::slice::from_raw_parts(flat_ids.as_ptr() as *const u8, total_t * 4) };
        ws.blk_ids.copy_from_host_async(id_bytes)?;

        let h = self.config.hidden_size;
        let hi = h as i32;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let kv_dim_i = kv_dim as i32;
        let conv_proj_dim = self.config.conv_proj_dim();
        let conv_proj_dim_i = conv_proj_dim as i32;
        let k_conv = self.config.conv_kernel_size as i32;
        let k_cand = self.config.selector_top_k;
        let inter_i = self.config.intermediate_size as i32;
        let q_heads = self.config.num_attention_heads as i32;
        let kv_heads = self.config.num_key_value_heads as i32;
        let eps = self.config.rms_norm_eps;
        let win = self.config.sliding_window as i32;

        let run_ops = |ws_ref: &DFlash2Workspace, use_dev_ptrs: bool| -> Result<()> {
            let ti = total_t as i32;
            let bi = blk_sz as i32;
            unsafe {
                launch_embed_lookup_bf16(ws_ref.blk_ids.as_i32_ptr(), embed_weight.as_ptr(), ws_ref.blk_h.as_mut_ptr(), ti, hi);
            }

            for (l, layer) in self.layers.iter().enumerate() {
                let l_theta = self.config.layer_rope_theta(l);
                unsafe {
                    launch_rmsnorm_plain_bf16(ws_ref.blk_h.as_ptr(), layer.input_layernorm.as_ptr(), ws_ref.blk_norm.as_mut_ptr(), ti, hi, eps);
                }
                cublas.linear_bf16_nt(ti, conv_proj_dim_i, hi, ws_ref.blk_norm.as_ptr(), layer.attn_conv_proj.as_ptr(), ws_ref.blk_conv_c.as_mut_ptr(), false)?;
                for i in 0..b {
                    unsafe {
                        let norm_p = (ws_ref.blk_norm.as_ptr() as *const u8).add(i * blk_sz * h * 2) as *const c_void;
                        let conv_c_p = (ws_ref.blk_conv_c.as_ptr() as *const u8).add(i * blk_sz * conv_proj_dim * 2) as *const c_void;
                        let conv_out_p = (ws_ref.blk_conv_out.as_mut_ptr() as *mut u8).add(i * blk_sz * h * 2) as *mut c_void;
                        launch_dflash_grouped_conv_k_bf16(norm_p, conv_c_p, layer.attn_conv_base.as_ptr(), conv_out_p, bi, hi, 0, k_conv);
                    }
                }
                cublas.linear_weight_nt(ti, &layer.q_proj, ws_ref.blk_conv_out.as_ptr(), ws_ref.blk_q.as_mut_ptr(), false, target_deq_scratch)?;
                cublas.linear_bf16_nt(ti, kv_dim_i, hi, ws_ref.blk_conv_out.as_ptr(), layer.k_proj.as_ptr(), ws_ref.blk_k.as_mut_ptr(), false)?;
                cublas.linear_bf16_nt(ti, kv_dim_i, hi, ws_ref.blk_conv_out.as_ptr(), layer.v_proj.as_ptr(), ws_ref.blk_v.as_mut_ptr(), false)?;
                for i in 0..b {
                    unsafe {
                        let q_p = (ws_ref.blk_q.as_mut_ptr() as *mut u8).add(i * blk_sz * q_dim * 2) as *mut c_void;
                        let k_p = (ws_ref.blk_k.as_mut_ptr() as *mut u8).add(i * blk_sz * kv_dim * 2) as *mut c_void;
                        let v_p = (ws_ref.blk_v.as_ptr() as *const u8).add(i * blk_sz * kv_dim * 2) as *const c_void;
                        let attn_p = (ws_ref.blk_attn.as_mut_ptr() as *mut u8).add(i * blk_sz * q_dim * 2) as *mut c_void;
                        let d_pos_p = if use_dev_ptrs { ws_ref.d_pos.as_i32_ptr().add(i) } else { std::ptr::null() };
                        let d_ctx_p = if use_dev_ptrs { ws_ref.d_ctx_len.as_i32_ptr().add(i) } else { std::ptr::null() };
                        launch_dflash_qk_norm_rope_bf16(
                            q_p, k_p, layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                            bi, q_heads, kv_heads, anchor_positions[i] as i32, d_pos_p, eps, l_theta,
                        );
                        launch_dflash_block_attn_bf16(
                            q_p as *const c_void, caches[i].k_caches[l].as_ptr(), caches[i].v_caches[l].as_ptr(),
                            k_p as *const c_void, v_p, attn_p,
                            bi, q_heads, kv_heads, caches[i].ctx_len as i32, d_ctx_p, win,
                        );
                    }
                }
                cublas.linear_weight_nt(ti, &layer.o_proj, ws_ref.blk_attn.as_ptr(), ws_ref.blk_o.as_mut_ptr(), false, target_deq_scratch)?;
                for i in 0..b {
                    unsafe {
                        let o_p = (ws_ref.blk_o.as_ptr() as *const u8).add(i * blk_sz * h * 2) as *const c_void;
                        let conv_c_p = (ws_ref.blk_conv_c.as_ptr() as *const u8).add(i * blk_sz * conv_proj_dim * 2) as *const c_void;
                        let conv_out_p = (ws_ref.blk_conv_out.as_mut_ptr() as *mut u8).add(i * blk_sz * h * 2) as *mut c_void;
                        launch_dflash_grouped_conv_k_bf16(o_p, conv_c_p, layer.attn_conv_base.as_ptr(), conv_out_p, bi, hi, 1, k_conv);
                    }
                }
                unsafe {
                    launch_add_bf16_inplace(ws_ref.blk_h.as_mut_ptr(), ws_ref.blk_conv_out.as_mut_ptr(), ti * hi);
                    launch_rmsnorm_plain_bf16(ws_ref.blk_h.as_ptr(), layer.post_attention_layernorm.as_ptr(), ws_ref.blk_norm.as_mut_ptr(), ti, hi, eps);
                }
                cublas.linear_bf16_nt(ti, conv_proj_dim_i, hi, ws_ref.blk_norm.as_ptr(), layer.mlp_conv_proj.as_ptr(), ws_ref.blk_conv_c.as_mut_ptr(), false)?;
                for i in 0..b {
                    unsafe {
                        let norm_p = (ws_ref.blk_norm.as_ptr() as *const u8).add(i * blk_sz * h * 2) as *const c_void;
                        let conv_c_p = (ws_ref.blk_conv_c.as_ptr() as *const u8).add(i * blk_sz * conv_proj_dim * 2) as *const c_void;
                        let conv_out_p = (ws_ref.blk_conv_out.as_mut_ptr() as *mut u8).add(i * blk_sz * h * 2) as *mut c_void;
                        launch_dflash_grouped_conv_k_bf16(norm_p, conv_c_p, layer.mlp_conv_base.as_ptr(), conv_out_p, bi, hi, 0, k_conv);
                    }
                }
                cublas.linear_weight_nt(ti, &layer.gate_proj, ws_ref.blk_conv_out.as_ptr(), ws_ref.blk_g.as_mut_ptr(), false, target_deq_scratch)?;
                cublas.linear_weight_nt(ti, &layer.up_proj, ws_ref.blk_conv_out.as_ptr(), ws_ref.blk_u.as_mut_ptr(), false, target_deq_scratch)?;
                unsafe {
                    launch_silu_mul_bf16(ws_ref.blk_g.as_ptr(), ws_ref.blk_u.as_ptr(), ws_ref.blk_g.as_mut_ptr(), ti * inter_i);
                }
                cublas.linear_weight_nt(ti, &layer.down_proj, ws_ref.blk_g.as_ptr(), ws_ref.blk_mlp.as_mut_ptr(), false, target_deq_scratch)?;
                for i in 0..b {
                    unsafe {
                        let mlp_p = (ws_ref.blk_mlp.as_ptr() as *const u8).add(i * blk_sz * h * 2) as *const c_void;
                        let conv_c_p = (ws_ref.blk_conv_c.as_ptr() as *const u8).add(i * blk_sz * conv_proj_dim * 2) as *const c_void;
                        let conv_out_p = (ws_ref.blk_conv_out.as_mut_ptr() as *mut u8).add(i * blk_sz * h * 2) as *mut c_void;
                        launch_dflash_grouped_conv_k_bf16(mlp_p, conv_c_p, layer.mlp_conv_base.as_ptr(), conv_out_p, bi, hi, 1, k_conv);
                    }
                }
                unsafe {
                    launch_add_bf16_inplace(ws_ref.blk_h.as_mut_ptr(), ws_ref.blk_conv_out.as_mut_ptr(), ti * hi);
                }
            }

            unsafe {
                launch_rmsnorm_plain_bf16(ws_ref.blk_h.as_ptr(), self.norm.as_ptr(), ws_ref.blk_norm.as_mut_ptr(), ti, hi, eps);
            }

            let prop_bytes = slots_per * h * 2;
            for i in 0..b {
                unsafe {
                    let src_p = (ws_ref.blk_norm.as_ptr() as *const u8).add((i * blk_sz + 1) * h * 2) as *const c_void;
                    let dst_p = (ws_ref.blk_prop_h.as_mut_ptr() as *mut u8).add(i * prop_bytes) as *mut c_void;
                    memcpy_d2d(dst_p, src_p, prop_bytes)?;
                }
            }

            let si = total_slots as i32;
            self.run_draft_lm_head_topk(cublas, target_lm_head, target_deq_scratch, ws_ref, ws_ref.blk_prop_h.as_ptr(), si)?;
            cublas.linear_bf16_nt(si, DFLASH_SELECTOR_RANK as i32, hi, ws_ref.blk_prop_h.as_ptr(), self.selector_h_proj.as_ptr(), ws_ref.sel_h.as_mut_ptr(), false)?;

            for i in 0..b {
                unsafe {
                    let ids_p = ws_ref.blk_ids.as_mut_i32_ptr().add(i * blk_sz);
                    let topk_ids_p = ws_ref.topk_ids.as_i32_ptr().add(i * slots_per * k_cand);
                    let topk_vals_p = ws_ref.topk_vals.as_f32_ptr().add(i * slots_per * k_cand);
                    let sel_h_p = (ws_ref.sel_h.as_ptr() as *const u8).add(i * slots_per * DFLASH_SELECTOR_RANK * 2) as *const c_void;
                    launch_dflash_candidate_selector_k_bf16(
                        ids_p, topk_ids_p, topk_vals_p, sel_h_p,
                        self.pred_cb.as_ptr(), self.succ_cb.as_ptr(), slots_per as i32, k_cand as i32,
                    );
                }
            }
            Ok(())
        };

        static USE_BATCH_DRAFT_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_graph = *USE_BATCH_DRAFT_GRAPH.get_or_init(|| {
            std::env::var("TORTOISE_BATCH_VERIFY_GRAPH").as_deref() != Ok("0")
        });

        let key = (slot_indices.to_vec(), blk_sz);
        let hits = if use_graph {
            let h = ws.batch_draft_hits.entry(key.clone()).or_insert(0);
            *h = h.saturating_add(1);
            *h
        } else {
            0
        };

        let capture_min = if b == 8 || b == 4 || b == 2 { 2 } else { 4 };
        if use_graph && (ws.batch_draft_graphs.contains_key(&key) || hits >= capture_min) {
            let pos_bytes = unsafe { std::slice::from_raw_parts(pos_i32.as_ptr() as *const u8, b * 4) };
            let ctx_bytes = unsafe { std::slice::from_raw_parts(ctx_i32.as_ptr() as *const u8, b * 4) };
            ws.d_pos.copy_from_host_async(pos_bytes)?;
            ws.d_ctx_len.copy_from_host_async(ctx_bytes)?;
            if !ws.batch_draft_graphs.contains_key(&key) {
                if ws.batch_draft_graphs.len() >= 48 {
                    ws.batch_draft_graphs.clear();
                    ws.batch_draft_hits.clear();
                }
                sync()?;
                CudaGraphExec::begin_capture()?;
                let res = run_ops(ws, true);
                let graph = CudaGraphExec::end_capture()?;
                res?;
                ws.batch_draft_graphs.insert(key.clone(), graph);
            }
            ws.batch_draft_graphs.get(&key).unwrap().launch()?;
        } else {
            run_ops(ws, false)?;
        }

        let out_bytes = unsafe { std::slice::from_raw_parts_mut(flat_ids.as_mut_ptr() as *mut u8, total_t * 4) };
        ws.blk_ids.copy_to_host(out_bytes)?;
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            out.push(flat_ids[i * blk_sz..(i + 1) * blk_sz].to_vec());
        }
        Ok(out)
    }

    /// Confidence-trimmed batched draft: runs `draft_batch(..., max_block_size)`, reads the top-16
    /// draft logits (`<= 3.5 KB`), and computes each slot's confident verify length `2..=max_block_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch_adaptive(
        &self,
        target: &EngineModel,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        caches: &[&DFlash2Cache],
        slot_indices: &[usize],
        anchor_toks: &[i32],
        anchor_positions: &[usize],
        max_block_size: usize,
        trim_thresh: f32,
    ) -> Result<(Vec<Vec<i32>>, Vec<usize>)> {
        self.draft_batch_adaptive_raw(
            target.cublas(), target.embed_weight(), target.lm_head(),
            target_deq_scratch, ws, caches, slot_indices, anchor_toks, anchor_positions, max_block_size, trim_thresh,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch_adaptive_raw(
        &self,
        cublas: &CublasHandle,
        embed_weight: &DeviceBuf,
        target_lm_head: &LinearWeight,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        caches: &[&DFlash2Cache],
        slot_indices: &[usize],
        anchor_toks: &[i32],
        anchor_positions: &[usize],
        max_block_size: usize,
        trim_thresh: f32,
    ) -> Result<(Vec<Vec<i32>>, Vec<usize>)> {
        let b = caches.len();
        let max_blk = max_block_size.clamp(2, self.config.block_size);
        let drafts = self.draft_batch_raw(
            cublas, embed_weight, target_lm_head, target_deq_scratch, ws, caches,
            slot_indices, anchor_toks, anchor_positions, max_blk,
        )?;
        let k_cand = self.config.selector_top_k;
        let slots_per = max_blk - 1;
        let total_slots = b * slots_per;
        let mut topk_vals = vec![0.0f32; total_slots * k_cand];
        let v_bytes = unsafe { std::slice::from_raw_parts_mut(topk_vals.as_mut_ptr() as *mut u8, topk_vals.len() * 4) };
        ws.topk_vals.copy_to_host(v_bytes)?;

        let mut lens = Vec::with_capacity(b);
        for i in 0..b {
            let mut cum_p = 1.0f32;
            let mut keep = 1usize; // anchor token
            for s in 0..slots_per {
                let row = &topk_vals[(i * slots_per + s) * k_cand..(i * slots_per + s + 1) * k_cand];
                let mut max_v = f32::NEG_INFINITY;
                for &v in row { if v > max_v { max_v = v; } }
                let mut sum_e = 0.0f32;
                for &v in row { sum_e += (v - max_v).exp(); }
                let p_top1 = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                cum_p *= p_top1;
                if keep == 1 || cum_p >= trim_thresh {
                    keep += 1;
                } else {
                    break;
                }
            }
            lens.push(keep.clamp(2, max_blk));
        }
        Ok((drafts, lens))
    }
}
