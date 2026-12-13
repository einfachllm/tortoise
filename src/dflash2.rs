use anyhow::{Context, Result};
use memmap2::Mmap;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::ffi::c_void;
use std::fs::File;
use std::path::Path;
use tracing::info;

use crate::cuda::*;
use crate::model::{Qwen4Model, H, RMS_EPS, ROPE_THETA, VOCAB_SIZE};
use crate::safetensors::{Fp8Weight, LinearWeight};

pub const DFLASH_LAYERS: usize = 5;
pub const DFLASH_BLOCK_SIZE: usize = 8;
pub const DFLASH_MASK_TOKEN_ID: i32 = 248077;
pub const DFLASH_SLIDING_WINDOW: usize = 2048;
pub const DFLASH_INTER: usize = 6144;
pub const DFLASH_SELECTOR_RANK: usize = 256;
pub const DFLASH_SELECTOR_TOPK: usize = 16;
/// Next-layer `attn_hc` pre-mixed readout tap layers (matching Qwen4 DFlash2 training).
pub const DFLASH_TARGET_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
/// Default hot-vocab size for the draft LM head (target verification stays full 248,320 vocab = 100% lossless).
pub const DFLASH_DEFAULT_HOT_VOCAB: usize = 65536;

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
        sync()?;
        Ok(Fp8Weight { data, scale, n, k })
    }
}

pub struct DFlash2LayerWeights {
    pub input_layernorm: DeviceBuf,
    pub post_attention_layernorm: DeviceBuf,
    pub attn_conv_base: DeviceBuf, // [2, 2, 2048] bf16
    pub attn_conv_proj: DeviceBuf, // [512, 2048] bf16
    pub mlp_conv_base: DeviceBuf,  // [2, 2, 2048] bf16
    pub mlp_conv_proj: DeviceBuf,  // [512, 2048] bf16
    pub q_proj: Fp8Weight,         // [2048, 2048] fp8
    pub k_proj: DeviceBuf,         // [256, 2048] bf16
    pub v_proj: DeviceBuf,         // [256, 2048] bf16
    pub o_proj: Fp8Weight,         // [2048, 2048] fp8
    pub q_norm: DeviceBuf,         // [128] bf16
    pub k_norm: DeviceBuf,         // [128] bf16
    pub gate_proj: Fp8Weight,      // [6144, 2048] fp8
    pub up_proj: Fp8Weight,        // [6144, 2048] fp8
    pub down_proj: Fp8Weight,      // [2048, 6144] fp8
}

pub struct DFlash2Model {
    pub fc: Fp8Weight,              // [2048, 10240] fp8
    pub hidden_norm: DeviceBuf,     // [2048] bf16
    pub norm: DeviceBuf,            // [2048] bf16
    pub layers: Vec<DFlash2LayerWeights>,
    pub selector_h_proj: DeviceBuf, // [256, 2048] bf16
    pub pred_cb: DeviceBuf,         // [VOCAB_SIZE, 256] bf16 (GPU-resident!)
    pub succ_cb: DeviceBuf,         // [hot_vocab, 256] bf16 (GPU-resident!)
    pub draft_lm_head: Fp8Weight,   // [hot_vocab, 2048] fp8
    pub hot_vocab: usize,
}

pub struct DFlash2Snapshot {
    pub ctx_len: usize,
    pub k_caches: Vec<DeviceBuf>,
    pub v_caches: Vec<DeviceBuf>,
}

pub struct DFlash2Cache {
    pub ctx_len: usize,
    pub k_caches: Vec<DeviceBuf>, // 5 x [2048, 2, 128] bf16 (5 MB total)
    pub v_caches: Vec<DeviceBuf>,
}

impl DFlash2Cache {
    pub fn new() -> Result<Self> {
        let mut k_caches = Vec::with_capacity(DFLASH_LAYERS);
        let mut v_caches = Vec::with_capacity(DFLASH_LAYERS);
        let bytes = DFLASH_SLIDING_WINDOW * 256 * 2;
        for _ in 0..DFLASH_LAYERS {
            k_caches.push(DeviceBuf::alloc_zeroed(bytes)?);
            v_caches.push(DeviceBuf::alloc_zeroed(bytes)?);
        }
        Ok(Self { ctx_len: 0, k_caches, v_caches })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn snapshot(&self) -> Result<DFlash2Snapshot> {
        let bytes = DFLASH_SLIDING_WINDOW * 256 * 2;
        let mut k_caches = Vec::with_capacity(DFLASH_LAYERS);
        let mut v_caches = Vec::with_capacity(DFLASH_LAYERS);
        for l in 0..DFLASH_LAYERS {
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
        let bytes = DFLASH_SLIDING_WINDOW * 256 * 2;
        for l in 0..DFLASH_LAYERS {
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

    pub blk_ids: DeviceBuf,       // [8] i32
    pub d_pos: DeviceBuf,         // [1] i32 (for CUDA Graph replay)
    pub d_ctx_len: DeviceBuf,     // [1] i32 (for CUDA Graph replay)
    pub blk_h: DeviceBuf,         // [8, 2048] bf16
    pub blk_norm: DeviceBuf,      // [8, 2048] bf16
    pub blk_conv_c: DeviceBuf,    // [8, 512] bf16
    pub blk_conv_out: DeviceBuf,  // [8, 2048] bf16
    pub blk_q: DeviceBuf,         // [8, 2048] bf16
    pub blk_k: DeviceBuf,         // [8, 256] bf16
    pub blk_v: DeviceBuf,         // [8, 256] bf16
    pub blk_attn: DeviceBuf,      // [8, 2048] bf16
    pub blk_o: DeviceBuf,         // [8, 2048] bf16
    pub blk_g: DeviceBuf,         // [8, 6144] bf16
    pub blk_u: DeviceBuf,         // [8, 6144] bf16
    pub blk_mlp: DeviceBuf,       // [8, 2048] bf16

    pub unary_logits: DeviceBuf,  // [7, hot_vocab] f32
    pub topk_ids: DeviceBuf,      // [7, 16] i32
    pub topk_vals: DeviceBuf,     // [7, 16] f32
    pub sel_h: DeviceBuf,         // [7, 256] bf16

    /// Persistent CUDA Graphs per (slot_idx, blk_sz) for zero-overhead drafting!
    pub draft_graphs: Vec<Vec<Option<CudaGraphExec>>>,
}

impl DFlash2Workspace {
    pub fn new(max_t: usize, hot_vocab: usize) -> Result<Self> {
        Ok(Self {
            ctx_proj: DeviceBuf::alloc(max_t * H * 2)?,
            ctx_k: DeviceBuf::alloc(max_t * 256 * 2)?,
            ctx_v: DeviceBuf::alloc(max_t * 256 * 2)?,

            blk_ids: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * 4)?,
            d_pos: DeviceBuf::alloc(4)?,
            d_ctx_len: DeviceBuf::alloc(4)?,
            blk_h: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * H * 2)?,
            blk_norm: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * H * 2)?,
            blk_conv_c: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * 512 * 2)?,
            blk_conv_out: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * H * 2)?,
            blk_q: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * H * 2)?,
            blk_k: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * 256 * 2)?,
            blk_v: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * 256 * 2)?,
            blk_attn: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * H * 2)?,
            blk_o: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * H * 2)?,
            blk_g: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * DFLASH_INTER * 2)?,
            blk_u: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * DFLASH_INTER * 2)?,
            blk_mlp: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * H * 2)?,

            unary_logits: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * hot_vocab * 4)?,
            topk_ids: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * DFLASH_SELECTOR_TOPK * 4)?,
            topk_vals: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * DFLASH_SELECTOR_TOPK * 4)?,
            sel_h: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * DFLASH_SELECTOR_RANK * 2)?,
            draft_graphs: (0..8).map(|_| (0..=DFLASH_BLOCK_SIZE).map(|_| None).collect()).collect(),
        })
    }
}

fn build_hot_vocab_fp8_head(target_head: &LinearWeight, hot_vocab: usize) -> Result<Fp8Weight> {
    let n = hot_vocab as i32;
    let k = H as i32;
    let data = DeviceBuf::alloc(hot_vocab * H)?;
    let scale = DeviceBuf::alloc(hot_vocab * 4)?;
    match target_head {
        LinearWeight::Q2Bf16 { bf16_data, .. } | LinearWeight::Bf16 { data: bf16_data, .. } => {
            unsafe {
                launch_quantize_bf16_to_fp8_rowwise(bf16_data.as_ptr(), data.as_mut_u8_ptr(), scale.as_mut_f32_ptr(), n, k);
            }
        }
        LinearWeight::Fp8(fw) => {
            data.copy_from_raw_device(fw.data.as_ptr(), hot_vocab * H)?;
            scale.copy_from_raw_device(fw.scale.as_ptr(), hot_vocab * 4)?;
        }
        LinearWeight::Nvfp4(nw) => {
            let tmp_bf16 = DeviceBuf::alloc(hot_vocab * H * 2)?;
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
    Ok(Fp8Weight { data, scale, n, k })
}

impl DFlash2Model {
    pub fn load(draft_dir: &Path, target: &Qwen4Model) -> Result<Self> {
        let st_path = draft_dir.join("model.safetensors");
        info!("Loading Qwen4-35B-A3B-Dflash2 from {:?}", st_path);
        let st = SingleSafeTensors::open(&st_path)?;

        let hot_vocab = std::env::var("TORTOISE_DFLASH_HOT_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DFLASH_DEFAULT_HOT_VOCAB)
            .clamp(4096, VOCAB_SIZE) & !15;

        let fc = st.upload_device_fp8("fc.weight")?;
        let hidden_norm = st.upload_device("hidden_norm.weight")?;
        let norm = st.upload_device("norm.weight")?;
        let selector_h_proj = st.upload_device("candidate_selector.hidden_projection.weight")?;
        let pred_cb = st.upload_device("candidate_selector.predecessor_codebook")?;
        let succ_bytes = st.get_bytes("candidate_selector.successor_codebook")?;
        let succ_cb = DeviceBuf::from_bytes(&succ_bytes[..hot_vocab * DFLASH_SELECTOR_RANK * 2])?;
        let draft_lm_head = build_hot_vocab_fp8_head(&target.lm_head, hot_vocab)?;

        let mut layers = Vec::with_capacity(DFLASH_LAYERS);
        for l in 0..DFLASH_LAYERS {
            let p = format!("layers.{}", l);
            layers.push(DFlash2LayerWeights {
                input_layernorm: st.upload_device(&format!("{}.input_layernorm.weight", p))?,
                post_attention_layernorm: st.upload_device(&format!("{}.post_attention_layernorm.weight", p))?,
                attn_conv_base: st.upload_device(&format!("{}.attention_conv.base_kernel", p))?,
                attn_conv_proj: st.upload_device(&format!("{}.attention_conv.kernel_projection.weight", p))?,
                mlp_conv_base: st.upload_device(&format!("{}.mlp_conv.base_kernel", p))?,
                mlp_conv_proj: st.upload_device(&format!("{}.mlp_conv.kernel_projection.weight", p))?,
                q_proj: st.upload_device_fp8(&format!("{}.self_attn.q_proj.weight", p))?,
                k_proj: st.upload_device(&format!("{}.self_attn.k_proj.weight", p))?,
                v_proj: st.upload_device(&format!("{}.self_attn.v_proj.weight", p))?,
                o_proj: st.upload_device_fp8(&format!("{}.self_attn.o_proj.weight", p))?,
                q_norm: st.upload_device(&format!("{}.self_attn.q_norm.weight", p))?,
                k_norm: st.upload_device(&format!("{}.self_attn.k_norm.weight", p))?,
                gate_proj: st.upload_device_fp8(&format!("{}.mlp.gate_proj.weight", p))?,
                up_proj: st.upload_device_fp8(&format!("{}.mlp.up_proj.weight", p))?,
                down_proj: st.upload_device_fp8(&format!("{}.mlp.down_proj.weight", p))?,
            });
        }
        sync()?;
        info!(
            "Loaded DFlash2 drafter (5 FP8 layers + FP8 fc + {}K hot-vocab FP8 head + GPU CandidateSelector, taps={:?})",
            hot_vocab / 1024, DFLASH_TARGET_LAYERS
        );
        Ok(Self { fc, hidden_norm, norm, layers, selector_h_proj, pred_cb, succ_cb, draft_lm_head, hot_vocab })
    }

    /// Ingest `n` newly verified target tokens' 5-layer taps `[n, 10240]` into DFlash2 sliding KV cache.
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
        cublas.linear_fp8_nt(ni, &self.fc, taps_ptr, ws.ctx_proj.as_mut_ptr(), false, scratch)?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.ctx_proj.as_ptr(), self.hidden_norm.as_ptr(), ws.ctx_proj.as_mut_ptr(), ni, H as i32, RMS_EPS);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            cublas.linear_bf16_nt(ni, 256, H as i32, ws.ctx_proj.as_ptr(), layer.k_proj.as_ptr(), ws.ctx_k.as_mut_ptr(), false)?;
            cublas.linear_bf16_nt(ni, 256, H as i32, ws.ctx_proj.as_ptr(), layer.v_proj.as_ptr(), ws.ctx_v.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_qk_norm_rope_bf16(
                    std::ptr::null_mut(), ws.ctx_k.as_mut_ptr(),
                    std::ptr::null(), layer.k_norm.as_ptr(),
                    ni, start_pos as i32, std::ptr::null(), RMS_EPS, ROPE_THETA,
                );
                launch_dflash_kv_write_bf16(
                    ws.ctx_k.as_ptr(), ws.ctx_v.as_ptr(),
                    cache.k_caches[l].as_mut_ptr(), cache.v_caches[l].as_mut_ptr(),
                    ni, start_pos as i32, DFLASH_SLIDING_WINDOW as i32,
                );
            }
        }
        cache.ctx_len = start_pos + n;
        Ok(())
    }

    fn execute_draft_ops(
        &self,
        target: &Qwen4Model,
        target_deq_scratch: &DeviceBuf,
        ws: &DFlash2Workspace,
        cache: &DFlash2Cache,
        blk_sz: usize,
        anchor_pos: usize,
        d_pos: *const i32,
        d_ctx_len: *const i32,
    ) -> Result<()> {
        let bi = blk_sz as i32;
        unsafe {
            launch_embed_lookup_bf16(ws.blk_ids.as_i32_ptr(), target.embed_weight.as_ptr(), ws.blk_h.as_mut_ptr(), bi, H as i32);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            unsafe {
                launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), layer.input_layernorm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, H as i32, RMS_EPS);
            }
            target.cublas.linear_bf16_nt(bi, 512, H as i32, ws.blk_norm.as_ptr(), layer.attn_conv_proj.as_ptr(), ws.blk_conv_c.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_grouped_conv_bf16(ws.blk_norm.as_ptr(), ws.blk_conv_c.as_ptr(), layer.attn_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, 0);
            }
            target.cublas.linear_fp8_nt(bi, &layer.q_proj, ws.blk_conv_out.as_ptr(), ws.blk_q.as_mut_ptr(), false, target_deq_scratch)?;
            target.cublas.linear_bf16_nt(bi, 256, H as i32, ws.blk_conv_out.as_ptr(), layer.k_proj.as_ptr(), ws.blk_k.as_mut_ptr(), false)?;
            target.cublas.linear_bf16_nt(bi, 256, H as i32, ws.blk_conv_out.as_ptr(), layer.v_proj.as_ptr(), ws.blk_v.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_qk_norm_rope_bf16(
                    ws.blk_q.as_mut_ptr(), ws.blk_k.as_mut_ptr(),
                    layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                    bi, anchor_pos as i32, d_pos, RMS_EPS, ROPE_THETA,
                );
                launch_dflash_block_attn_bf16(
                    ws.blk_q.as_ptr(), cache.k_caches[l].as_ptr(), cache.v_caches[l].as_ptr(),
                    ws.blk_k.as_ptr(), ws.blk_v.as_ptr(), ws.blk_attn.as_mut_ptr(),
                    bi, cache.ctx_len as i32, d_ctx_len, DFLASH_SLIDING_WINDOW as i32,
                );
            }
            target.cublas.linear_fp8_nt(bi, &layer.o_proj, ws.blk_attn.as_ptr(), ws.blk_o.as_mut_ptr(), false, target_deq_scratch)?;
            unsafe {
                launch_dflash_grouped_conv_bf16(ws.blk_o.as_ptr(), ws.blk_conv_c.as_ptr(), layer.attn_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, 1);
                launch_add_bf16_inplace(ws.blk_h.as_mut_ptr(), ws.blk_conv_out.as_mut_ptr(), bi * H as i32);
            }

            unsafe {
                launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), layer.post_attention_layernorm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, H as i32, RMS_EPS);
            }
            target.cublas.linear_bf16_nt(bi, 512, H as i32, ws.blk_norm.as_ptr(), layer.mlp_conv_proj.as_ptr(), ws.blk_conv_c.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_grouped_conv_bf16(ws.blk_norm.as_ptr(), ws.blk_conv_c.as_ptr(), layer.mlp_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, 0);
            }
            target.cublas.linear_fp8_nt(bi, &layer.gate_proj, ws.blk_conv_out.as_ptr(), ws.blk_g.as_mut_ptr(), false, target_deq_scratch)?;
            target.cublas.linear_fp8_nt(bi, &layer.up_proj, ws.blk_conv_out.as_ptr(), ws.blk_u.as_mut_ptr(), false, target_deq_scratch)?;
            unsafe {
                launch_silu_mul_bf16(ws.blk_g.as_ptr(), ws.blk_u.as_ptr(), ws.blk_g.as_mut_ptr(), bi * DFLASH_INTER as i32);
            }
            target.cublas.linear_fp8_nt(bi, &layer.down_proj, ws.blk_g.as_ptr(), ws.blk_mlp.as_mut_ptr(), false, target_deq_scratch)?;
            unsafe {
                launch_dflash_grouped_conv_bf16(ws.blk_mlp.as_ptr(), ws.blk_conv_c.as_ptr(), layer.mlp_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, 1);
                launch_add_bf16_inplace(ws.blk_h.as_mut_ptr(), ws.blk_conv_out.as_mut_ptr(), bi * H as i32);
            }
        }

        unsafe {
            launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), self.norm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, H as i32, RMS_EPS);
        }

        let prop_h = unsafe { (ws.blk_norm.as_ptr() as *const u8).add(H * 2) as *const c_void };
        let slots = (blk_sz - 1) as i32;

        // Hot-vocab FP8 draft LM head + GPU Top-16 + GPU CandidateSelector!
        target.cublas.linear_fp8_nt(slots, &self.draft_lm_head, prop_h, ws.unary_logits.as_mut_ptr(), true, target_deq_scratch)?;
        unsafe {
            launch_topk16_f32(ws.unary_logits.as_f32_ptr(), ws.topk_ids.as_mut_i32_ptr(), ws.topk_vals.as_mut_f32_ptr(), slots, self.hot_vocab as i32);
        }
        target.cublas.linear_bf16_nt(slots, DFLASH_SELECTOR_RANK as i32, H as i32, prop_h, self.selector_h_proj.as_ptr(), ws.sel_h.as_mut_ptr(), false)?;
        unsafe {
            launch_dflash_candidate_selector_bf16(
                ws.blk_ids.as_mut_i32_ptr(),
                ws.topk_ids.as_i32_ptr(),
                ws.topk_vals.as_f32_ptr(),
                ws.sel_h.as_ptr(),
                self.pred_cb.as_ptr(),
                self.succ_cb.as_ptr(),
                slots,
            );
        }
        Ok(())
    }

    /// Draft `block_size - 1` proposals following `anchor_tok` -> returns `[anchor_tok, d1..d_{k}]` (`block_size` tokens).
    /// When `graph_slot` is `Some(slot)`, captures and replays a persistent CUDA Graph per `(slot, block_size)`.
    pub fn draft_block(
        &self,
        target: &Qwen4Model,
        target_deq_scratch: &DeviceBuf,
        ws: &mut DFlash2Workspace,
        cache: &DFlash2Cache,
        anchor_tok: i32,
        anchor_pos: usize,
        block_size: usize,
        graph_slot: Option<usize>,
    ) -> Result<Vec<i32>> {
        let blk_sz = block_size.clamp(2, DFLASH_BLOCK_SIZE);
        let mut blk = vec![DFLASH_MASK_TOKEN_ID; blk_sz];
        blk[0] = anchor_tok;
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
                let res = self.execute_draft_ops(
                    target, target_deq_scratch, ws, cache, blk_sz,
                    0, ws.d_pos.as_i32_ptr(), ws.d_ctx_len.as_i32_ptr(),
                );
                let graph = CudaGraphExec::end_capture()?;
                res?;
                ws.draft_graphs[slot_idx][blk_sz] = Some(graph);
            }
            ws.draft_graphs[slot_idx][blk_sz].as_ref().unwrap().launch()?;
        } else {
            self.execute_draft_ops(
                target, target_deq_scratch, ws, cache, blk_sz,
                anchor_pos, std::ptr::null(), std::ptr::null(),
            )?;
        }

        let out_bytes = unsafe { std::slice::from_raw_parts_mut(blk.as_mut_ptr() as *mut u8, blk_sz * 4) };
        ws.blk_ids.copy_to_host(out_bytes)?;
        Ok(blk)
    }
}
