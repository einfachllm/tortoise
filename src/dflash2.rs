use anyhow::{bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::ffi::c_void;
use std::fs::File;
use std::path::Path;
use tracing::info;

use crate::cuda::*;
use crate::model::{Qwen4Model, H, RMS_EPS, ROPE_THETA, VOCAB_SIZE};
use crate::safetensors::Fp8Weight;

pub const DFLASH_LAYERS: usize = 5;
pub const DFLASH_BLOCK_SIZE: usize = 8;
pub const DFLASH_MASK_TOKEN_ID: i32 = 248077;
pub const DFLASH_SLIDING_WINDOW: usize = 2048;
pub const DFLASH_INTER: usize = 6144;
pub const DFLASH_SELECTOR_RANK: usize = 256;
pub const DFLASH_SELECTOR_TOPK: usize = 16;
pub const DFLASH_TARGET_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];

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
    st: SingleSafeTensors, // kept open for zero-copy mmap CandidateSelector codebooks!
    pub fc: DeviceBuf,              // [2048, 10240] bf16
    pub hidden_norm: DeviceBuf,     // [2048] bf16
    pub norm: DeviceBuf,            // [2048] bf16
    pub layers: Vec<DFlash2LayerWeights>,
    pub selector_h_proj: DeviceBuf, // [256, 2048] bf16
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
}

pub struct DFlash2Workspace {
    pub ctx_proj: DeviceBuf,      // [max_t, 2048] bf16
    pub ctx_k: DeviceBuf,         // [max_t, 256] bf16
    pub ctx_v: DeviceBuf,         // [max_t, 256] bf16

    pub blk_ids: DeviceBuf,       // [8] i32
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

    pub unary_logits: DeviceBuf,  // [7, VOCAB_SIZE] f32
    pub topk_ids: DeviceBuf,      // [7, 16] i32
    pub topk_vals: DeviceBuf,     // [7, 16] f32
    pub sel_h: DeviceBuf,         // [7, 256] bf16
}

impl DFlash2Workspace {
    pub fn new(max_t: usize) -> Result<Self> {
        Ok(Self {
            ctx_proj: DeviceBuf::alloc(max_t * H * 2)?,
            ctx_k: DeviceBuf::alloc(max_t * 256 * 2)?,
            ctx_v: DeviceBuf::alloc(max_t * 256 * 2)?,

            blk_ids: DeviceBuf::alloc(DFLASH_BLOCK_SIZE * 4)?,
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

            unary_logits: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * VOCAB_SIZE * 4)?,
            topk_ids: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * DFLASH_SELECTOR_TOPK * 4)?,
            topk_vals: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * DFLASH_SELECTOR_TOPK * 4)?,
            sel_h: DeviceBuf::alloc((DFLASH_BLOCK_SIZE - 1) * DFLASH_SELECTOR_RANK * 2)?,
        })
    }
}

impl DFlash2Model {
    pub fn load(draft_dir: &Path) -> Result<Self> {
        let st_path = draft_dir.join("model.safetensors");
        info!("Loading Qwen4-35B-A3B-Dflash2 from {:?}", st_path);
        let st = SingleSafeTensors::open(&st_path)?;

        let fc = st.upload_device("fc.weight")?;
        let hidden_norm = st.upload_device("hidden_norm.weight")?;
        let norm = st.upload_device("norm.weight")?;
        let selector_h_proj = st.upload_device("candidate_selector.hidden_projection.weight")?;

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
        info!("Loaded DFlash2 drafter (5 FP8 layers, CandidateSelector mmap'd)");
        Ok(Self { st, fc, hidden_norm, norm, layers, selector_h_proj })
    }

    /// Ingest `n` newly verified target tokens' 5-layer taps `[n, 10240]` into DFlash2 sliding KV cache.
    pub fn ingest_context(
        &self,
        cublas: &CublasHandle,
        ws: &DFlash2Workspace,
        cache: &mut DFlash2Cache,
        taps_dev: &DeviceBuf,
        n: usize,
        start_pos: usize,
    ) -> Result<()> {
        self.ingest_context_ptr(cublas, ws, cache, taps_dev.as_ptr(), n, start_pos)
    }

    pub fn ingest_context_ptr(
        &self,
        cublas: &CublasHandle,
        ws: &DFlash2Workspace,
        cache: &mut DFlash2Cache,
        taps_ptr: *const c_void,
        n: usize,
        start_pos: usize,
    ) -> Result<()> {
        if n == 0 { return Ok(()); }
        let ni = n as i32;
        cublas.linear_bf16_nt(ni, H as i32, (5 * H) as i32, taps_ptr, self.fc.as_ptr(), ws.ctx_proj.as_mut_ptr(), false)?;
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
                    ni, start_pos as i32, RMS_EPS, ROPE_THETA,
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

    /// Draft `block_size - 1` proposals following `anchor_tok` -> returns `[anchor_tok, d1..d_{k}]` (`block_size` tokens).
    pub fn draft_block(
        &self,
        target: &Qwen4Model,
        target_deq_scratch: &DeviceBuf,
        ws: &DFlash2Workspace,
        cache: &DFlash2Cache,
        anchor_tok: i32,
        anchor_pos: usize,
        block_size: usize,
    ) -> Result<Vec<i32>> {
        let blk_sz = block_size.clamp(2, DFLASH_BLOCK_SIZE);
        let mut blk = vec![DFLASH_MASK_TOKEN_ID; blk_sz];
        blk[0] = anchor_tok;
        let id_bytes = unsafe { std::slice::from_raw_parts(blk.as_ptr() as *const u8, blk_sz * 4) };
        ws.blk_ids.copy_from_host_async(id_bytes)?;

        let bi = blk_sz as i32;
        unsafe {
            launch_embed_lookup_bf16(ws.blk_ids.as_i32_ptr(), target.embed_weight.as_ptr(), ws.blk_h.as_mut_ptr(), bi, H as i32);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Pre-norm -> attention_conv.prepare
            unsafe {
                launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), layer.input_layernorm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, H as i32, RMS_EPS);
            }
            target.cublas.linear_bf16_nt(bi, 512, H as i32, ws.blk_norm.as_ptr(), layer.attn_conv_proj.as_ptr(), ws.blk_conv_c.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_grouped_conv_bf16(ws.blk_norm.as_ptr(), ws.blk_conv_c.as_ptr(), layer.attn_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, 0);
            }
            // 2. Self-attention (context KV + bidirectional block KV)
            target.cublas.linear_fp8_nt(bi, &layer.q_proj, ws.blk_conv_out.as_ptr(), ws.blk_q.as_mut_ptr(), false, target_deq_scratch)?;
            target.cublas.linear_bf16_nt(bi, 256, H as i32, ws.blk_conv_out.as_ptr(), layer.k_proj.as_ptr(), ws.blk_k.as_mut_ptr(), false)?;
            target.cublas.linear_bf16_nt(bi, 256, H as i32, ws.blk_conv_out.as_ptr(), layer.v_proj.as_ptr(), ws.blk_v.as_mut_ptr(), false)?;
            unsafe {
                launch_dflash_qk_norm_rope_bf16(
                    ws.blk_q.as_mut_ptr(), ws.blk_k.as_mut_ptr(),
                    layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                    bi, anchor_pos as i32, RMS_EPS, ROPE_THETA,
                );
                launch_dflash_block_attn_bf16(
                    ws.blk_q.as_ptr(), cache.k_caches[l].as_ptr(), cache.v_caches[l].as_ptr(),
                    ws.blk_k.as_ptr(), ws.blk_v.as_ptr(), ws.blk_attn.as_mut_ptr(),
                    bi, cache.ctx_len as i32, DFLASH_SLIDING_WINDOW as i32,
                );
            }
            target.cublas.linear_fp8_nt(bi, &layer.o_proj, ws.blk_attn.as_ptr(), ws.blk_o.as_mut_ptr(), false, target_deq_scratch)?;
            unsafe {
                launch_dflash_grouped_conv_bf16(ws.blk_o.as_ptr(), ws.blk_conv_c.as_ptr(), layer.attn_conv_base.as_ptr(), ws.blk_conv_out.as_mut_ptr(), bi, 1);
                launch_add_bf16_inplace(ws.blk_h.as_mut_ptr(), ws.blk_conv_out.as_ptr(), bi * H as i32);
            }

            // 3. Post-attn norm -> mlp_conv.prepare -> MLP -> mlp_conv.finish + residual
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
                launch_add_bf16_inplace(ws.blk_h.as_mut_ptr(), ws.blk_conv_out.as_ptr(), bi * H as i32);
            }
        }

        // Final norm
        unsafe {
            launch_rmsnorm_plain_bf16(ws.blk_h.as_ptr(), self.norm.as_ptr(), ws.blk_norm.as_mut_ptr(), bi, H as i32, RMS_EPS);
        }

        // Proposals are slots 1..blk_sz (blk_sz - 1 tokens)
        let prop_h = unsafe { (ws.blk_norm.as_ptr() as *const u8).add(H * 2) as *const c_void };
        let n_slots = blk_sz - 1;
        let slots = n_slots as i32;

        // Target LM head on all proposal hidden states in ONE batched NVFP4 launch (reads lm_head ONCE!)
        target.cublas.linear_weight_nt(slots, &target.lm_head, prop_h, ws.unary_logits.as_mut_ptr(), true, target_deq_scratch)?;
        // Top-16 unary candidates per slot + selector hidden projection
        unsafe {
            launch_topk16_f32(ws.unary_logits.as_f32_ptr(), ws.topk_ids.as_mut_i32_ptr(), ws.topk_vals.as_mut_f32_ptr(), slots, VOCAB_SIZE as i32);
        }
        target.cublas.linear_bf16_nt(slots, DFLASH_SELECTOR_RANK as i32, H as i32, prop_h, self.selector_h_proj.as_ptr(), ws.sel_h.as_mut_ptr(), false)?;

        // Copy tiny outputs to host (< 4 KB total!) and run exact CandidateSelector greedy walk
        let mut cand_ids = vec![0i32; n_slots * DFLASH_SELECTOR_TOPK];
        let mut unary_vals = vec![0.0f32; n_slots * DFLASH_SELECTOR_TOPK];
        let mut h_proj_u16 = vec![0u16; n_slots * DFLASH_SELECTOR_RANK];
        ws.topk_ids.copy_to_host(unsafe { std::slice::from_raw_parts_mut(cand_ids.as_mut_ptr() as *mut u8, cand_ids.len() * 4) })?;
        ws.topk_vals.copy_to_host(unsafe { std::slice::from_raw_parts_mut(unary_vals.as_mut_ptr() as *mut u8, unary_vals.len() * 4) })?;
        ws.sel_h.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_proj_u16.as_mut_ptr() as *mut u8, h_proj_u16.len() * 2) })?;

        let pred_cb = self.st.get_bytes("candidate_selector.predecessor_codebook")?;
        let succ_cb = self.st.get_bytes("candidate_selector.successor_codebook")?;

        let read_cb_row = |cb: &[u8], tok: i32| -> [f32; DFLASH_SELECTOR_RANK] {
            let mut out = [0.0f32; DFLASH_SELECTOR_RANK];
            let off = (tok as usize) * DFLASH_SELECTOR_RANK * 2;
            for r in 0..DFLASH_SELECTOR_RANK {
                let bits = u16::from_le_bytes([cb[off + r * 2], cb[off + r * 2 + 1]]);
                out[r] = bf16::from_bits(bits).to_f32();
            }
            out
        };

        let mut pred_tok = anchor_tok;
        for s in 0..n_slots {
            let pred_vec = read_cb_row(pred_cb, pred_tok);
            let mut ph = [0.0f32; DFLASH_SELECTOR_RANK];
            for r in 0..DFLASH_SELECTOR_RANK {
                ph[r] = pred_vec[r] * bf16::from_bits(h_proj_u16[s * DFLASH_SELECTOR_RANK + r]).to_f32();
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_tok = cand_ids[s * DFLASH_SELECTOR_TOPK];
            for c in 0..DFLASH_SELECTOR_TOPK {
                let cid = cand_ids[s * DFLASH_SELECTOR_TOPK + c];
                let succ_vec = read_cb_row(succ_cb, cid);
                let mut dot = 0.0f32;
                for r in 0..DFLASH_SELECTOR_RANK {
                    dot += ph[r] * succ_vec[r];
                }
                let score = unary_vals[s * DFLASH_SELECTOR_TOPK + c] + dot;
                if score > best_score {
                    best_score = score;
                    best_tok = cid;
                }
            }
            blk[s + 1] = best_tok;
            pred_tok = best_tok;
        }

        Ok(blk)
    }
}
