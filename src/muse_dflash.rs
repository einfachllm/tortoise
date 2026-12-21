//! DFlash2 block-diffusion drafter for Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-NVFP4-assistant`).
//!
//! 5 bidirectional layers (H=6656, 32 Q / 8 KV heads, SwiGLU 19968, W4A16 NVFP4 linears) with
//! per-layer dynamic grouped convolutions, conditioned on 5 target taps (layers 1/13/25/37/49)
//! projected by `fc` into a 2048-token sliding context KV cache. Drafts a 16-token block
//! `[anchor, MASK x 15]` in one pass, ranks the target lm_head's hot-vocab top-16 per position with
//! the low-rank CandidateSelector, and greedily walks the selector on the GPU.

use anyhow::{bail, Context, Result};
use std::ffi::c_void;
use std::path::Path;
use tracing::info;

use crate::arch::muse::{
    launch_muse_dequant_nvfp4_to_fp8_rowwise, launch_muse_embed_nvfp4, launch_muse_silu_mul,
    load_nvfp4_concat, MuseLinear, MuseModel, MUSE_ROLLBACK_SLACK,
};
use crate::cuda::*;
use crate::safetensors::ShardedSafeTensors;

extern "C" {
    fn launch_muse_df_qk_norm_rope(
        x: *mut c_void, w: *const c_void, t: i32, heads: i32, row_stride: i32, p0: i32, d_p0: *const i32,
        inv_freq: *const f32, eps: f32,
    );
    fn launch_muse_df_block_attn(
        q: *const c_void, k_ptrs: *const *const c_void, v_ptrs: *const *const c_void,
        block_k: *const c_void, block_v: *const c_void, out: *mut c_void,
        b: i32, blk: i32, nq: i32, nkv: i32, d_ctx: *const i32, window: i32, cap: i32,
    );
}

pub const DF_SELECTOR_RANK: usize = 256;
pub const DF_TOPK: usize = 16;
/// Rows (`slots * block`) one drafter pass can hold.
pub const DF_MAX_ROWS: usize = 16;

#[derive(Debug, Clone)]
pub struct MuseDraftConfig {
    pub hidden: usize,
    pub inter: usize,
    pub n_layers: usize,
    pub nq: usize,
    pub nkv: usize,
    pub eps: f32,
    pub theta: f32,
    pub block: usize,
    pub mask_id: i32,
    pub taps: Vec<usize>,
    pub window: usize,
}

impl MuseDraftConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let dc = &v["dflash_config"];
        let u = |x: &serde_json::Value, d: u64| x.as_u64().unwrap_or(d) as usize;
        let cfg = Self {
            hidden: u(&v["hidden_size"], 6656),
            inter: u(&v["intermediate_size"], 19968),
            n_layers: u(&v["num_hidden_layers"], 5),
            nq: u(&v["num_attention_heads"], 32),
            nkv: u(&v["num_key_value_heads"], 8),
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            theta: v["rope_parameters"]["rope_theta"].as_f64().unwrap_or(500000.0) as f32,
            block: u(&dc["block_size"], 16),
            mask_id: dc["mask_token_id"].as_i64().unwrap_or(201818) as i32,
            taps: dc["target_layer_ids"].as_array().context("dflash_config.target_layer_ids")?
                .iter().filter_map(|x| x.as_u64().map(|y| y as usize)).collect(),
            window: u(&v["sliding_window"], 2048),
        };
        if u(&v["head_dim"], 128) != 128 || u(&dc["conv_group_size"], 16) != 16 || u(&dc["selector_rank"], 256) != DF_SELECTOR_RANK
            || u(&dc["selector_top_k"], 16) != DF_TOPK || cfg.block > 16 {
            bail!("Unsupported Muse DFlash2 drafter config");
        }
        Ok(cfg)
    }
    pub fn q_dim(&self) -> usize { self.nq * 128 }
    pub fn kv_dim(&self) -> usize { self.nkv * 128 }
    /// Context ring slots: the attention window plus the same rollback room as the target's rings.
    pub fn ring_cap(&self) -> usize { self.window + MUSE_ROLLBACK_SLACK }
    pub fn conv_dim(&self) -> usize { 4 * (self.hidden / 16) }
}

pub struct DraftLayer {
    w_in: DeviceBuf,
    w_post: DeviceBuf,
    attn_conv_base: DeviceBuf,
    attn_conv_proj: DeviceBuf,
    mlp_conv_base: DeviceBuf,
    mlp_conv_proj: DeviceBuf,
    q: MuseLinear,
    k: MuseLinear,
    v: MuseLinear,
    o: MuseLinear,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    gate_up: MuseLinear,
    down: MuseLinear,
}

pub struct MuseDrafter {
    pub cfg: MuseDraftConfig,
    fc: MuseLinear,
    hidden_norm: DeviceBuf,
    norm: DeviceBuf,
    layers: Vec<DraftLayer>,
    sel_proj: DeviceBuf,
    pred_cb: DeviceBuf,
    succ_cb: DeviceBuf,
    inv_freq: DeviceBuf,
    pub hot_vocab: usize,
}

pub struct DraftCache {
    pub k: Vec<DeviceBuf>,
    pub v: Vec<DeviceBuf>,
    pub ctx_len: usize,
}

pub struct DraftWs {
    max_ctx_t: usize,
    blk_ids: DeviceBuf,
    d_meta: DeviceBuf, // [anchor_pos; DF_MAX_ROWS], [ctx_len; DF_MAX_ROWS]
    kv_ptrs: DeviceBuf, // per layer: [K ptr; DF_MAX_ROWS], [V ptr; DF_MAX_ROWS]
    h: DeviceBuf,
    norm: DeviceBuf,
    conv_c: DeviceBuf,
    conv_out: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    attn: DeviceBuf,
    o: DeviceBuf,
    gu: DeviceBuf,
    act: DeviceBuf,
    logits: DeviceBuf,
    topk_ids: DeviceBuf,
    topk_vals: DeviceBuf,
    sel_h: DeviceBuf,
    ctx: DeviceBuf,
    ctx_k: DeviceBuf,
    ctx_v: DeviceBuf,
    wdeq: DeviceBuf,
    /// Keyed by (slots, block); cache pointers and positions are read from device tables.
    graphs: std::collections::HashMap<(usize, usize), CudaGraphExec>,
}

fn bf16_buf(st: &ShardedSafeTensors, name: &str) -> Result<DeviceBuf> {
    let (b, m) = st.get_bytes(name)?;
    if m.dtype != "BF16" {
        bail!("{}: expected BF16, got {}", name, m.dtype);
    }
    DeviceBuf::from_bytes(b)
}

impl MuseDrafter {
    pub fn load(dir: &Path, target: &MuseModel) -> Result<Self> {
        let cfg = MuseDraftConfig::from_dir(dir)?;
        if cfg.hidden != target.cfg.hidden {
            bail!("drafter hidden {} != target hidden {}", cfg.hidden, target.cfg.hidden);
        }
        let st = ShardedSafeTensors::open(dir)?;
        let lin = |p: &str| -> Result<MuseLinear> { MuseLinear::new(load_nvfp4_concat(&st, &[p.to_string()], false)?, false) };
        let mut layers = Vec::new();
        for l in 0..cfg.n_layers {
            let p = format!("layers.{}", l);
            layers.push(DraftLayer {
                w_in: bf16_buf(&st, &format!("{}.input_layernorm.weight", p))?,
                w_post: bf16_buf(&st, &format!("{}.post_attention_layernorm.weight", p))?,
                attn_conv_base: bf16_buf(&st, &format!("{}.attention_conv.base_kernel", p))?,
                attn_conv_proj: bf16_buf(&st, &format!("{}.attention_conv.kernel_projection.weight", p))?,
                mlp_conv_base: bf16_buf(&st, &format!("{}.mlp_conv.base_kernel", p))?,
                mlp_conv_proj: bf16_buf(&st, &format!("{}.mlp_conv.kernel_projection.weight", p))?,
                q: lin(&format!("{}.self_attn.q_proj", p))?,
                k: lin(&format!("{}.self_attn.k_proj", p))?,
                v: lin(&format!("{}.self_attn.v_proj", p))?,
                o: lin(&format!("{}.self_attn.o_proj", p))?,
                q_norm: bf16_buf(&st, &format!("{}.self_attn.q_norm.weight", p))?,
                k_norm: bf16_buf(&st, &format!("{}.self_attn.k_norm.weight", p))?,
                gate_up: MuseLinear::new(
                    load_nvfp4_concat(&st, &[format!("{}.mlp.gate_proj", p), format!("{}.mlp.up_proj", p)], false)?,
                    false,
                )?,
                down: lin(&format!("{}.mlp.down_proj", p))?,
            });
        }
        let fc = MuseLinear::new(load_nvfp4_concat(&st, &["fc".to_string()], false)?, true)?;
        let hot_vocab = std::env::var("MUSE_DF_HOT_VOCAB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(usize::MAX);
        let hot_vocab = (hot_vocab.clamp(4096, target.cfg.vocab) / 32) * 32;
        let inv: Vec<f32> = (0..64).map(|i| 1.0f32 / cfg.theta.powf((2 * i) as f32 / 128.0)).collect();
        let me = Self {
            fc,
            hidden_norm: bf16_buf(&st, "hidden_norm.weight")?,
            norm: bf16_buf(&st, "norm.weight")?,
            layers,
            sel_proj: bf16_buf(&st, "candidate_selector.hidden_projection.weight")?,
            pred_cb: bf16_buf(&st, "candidate_selector.predecessor_codebook")?,
            succ_cb: bf16_buf(&st, "candidate_selector.successor_codebook")?,
            inv_freq: DeviceBuf::from_slice(&inv)?,
            hot_vocab,
            cfg,
        };
        sync()?;
        info!(
            "Loaded Muse DFlash2 drafter: {} layers, block {}, taps {:?}, hot vocab {}K",
            me.cfg.n_layers, me.cfg.block, me.cfg.taps, hot_vocab / 1024
        );
        Ok(me)
    }

    pub fn alloc_cache(&self) -> Result<DraftCache> {
        let bytes = self.cfg.ring_cap() * self.cfg.kv_dim() * 2;
        let mut k = Vec::new();
        let mut v = Vec::new();
        for _ in 0..self.cfg.n_layers {
            k.push(DeviceBuf::alloc_zeroed(bytes)?);
            v.push(DeviceBuf::alloc_zeroed(bytes)?);
        }
        Ok(DraftCache { k, v, ctx_len: 0 })
    }

    pub fn alloc_ws(&self, max_ctx_t: usize) -> Result<DraftWs> {
        let c = &self.cfg;
        let b = DF_MAX_ROWS;
        let h = c.hidden;
        Ok(DraftWs {
            max_ctx_t,
            blk_ids: DeviceBuf::alloc(64)?,
            d_meta: DeviceBuf::alloc(2 * DF_MAX_ROWS * 4)?,
            kv_ptrs: DeviceBuf::alloc(c.n_layers * 2 * DF_MAX_ROWS * 8)?,
            h: DeviceBuf::alloc(b * h * 2)?,
            norm: DeviceBuf::alloc(b * h * 2)?,
            conv_c: DeviceBuf::alloc(b * c.conv_dim() * 2)?,
            conv_out: DeviceBuf::alloc(b * h * 2)?,
            q: DeviceBuf::alloc(b * c.q_dim() * 2)?,
            k: DeviceBuf::alloc(b * c.kv_dim() * 2)?,
            v: DeviceBuf::alloc(b * c.kv_dim() * 2)?,
            attn: DeviceBuf::alloc(b * c.q_dim() * 2)?,
            o: DeviceBuf::alloc(b * h * 2)?,
            gu: DeviceBuf::alloc(b * 2 * c.inter * 2)?,
            act: DeviceBuf::alloc(b * c.inter * 2)?,
            logits: DeviceBuf::alloc(b * self.hot_vocab * 4)?,
            topk_ids: DeviceBuf::alloc(b * DF_TOPK * 4)?,
            topk_vals: DeviceBuf::alloc(b * DF_TOPK * 4)?,
            sel_h: DeviceBuf::alloc(b * DF_SELECTOR_RANK * 2)?,
            ctx: DeviceBuf::alloc(max_ctx_t * h * 2)?,
            ctx_k: DeviceBuf::alloc(max_ctx_t * c.kv_dim() * 2)?,
            ctx_v: DeviceBuf::alloc(max_ctx_t * c.kv_dim() * 2)?,
            wdeq: DeviceBuf::alloc(h * self.fc.w.k as usize * 2)?,
            graphs: std::collections::HashMap::new(),
        })
    }

    /// NVFP4 linear: tensor cores for m <= 16, else dequant + cuBLAS BF16 (W4A16 as trained).
    fn lin(&self, cublas: &CublasHandle, ws: &DraftWs, m: usize, l: &MuseLinear, a: *const c_void, c: *mut c_void) -> Result<()> {
        if m <= 16 {
            l.gemm_small(m, a, c, l.w.n as usize, false);
            return Ok(());
        }
        if l.w.data.len_bytes() < (l.w.n as usize) * (l.w.k as usize) / 2 {
            // no original layout kept: process in chunks of 16 rows on tensor cores
            let mut off = 0;
            while off < m {
                let ch = (m - off).min(16);
                unsafe {
                    let ap = (a as *const u8).add(off * l.w.k as usize * 2) as *const c_void;
                    let cp = (c as *mut u8).add(off * l.w.n as usize * 2) as *mut c_void;
                    l.gemm_small(ch, ap, cp, l.w.n as usize, false);
                }
                off += ch;
            }
            return Ok(());
        }
        // Native Blackwell FP8 Tensor Cores for DFlash2 prompt ingest (m > 16): half the dequant bytes + 2x compute!
        let w = &l.w;
        if (w.k & 15) == 0 && (w.n & 15) == 0 {
            let w_fp8_bytes = ((w.n as usize) * (w.k as usize) + 255) & !255;
            let w_sc_bytes = ((w.n as usize) * 4 + 255) & !255;
            let a_fp8_bytes = (m * (w.k as usize) + 255) & !255;
            let a_sc_bytes = (m * 4 + 255) & !255;
            if w_fp8_bytes + w_sc_bytes + a_fp8_bytes + a_sc_bytes <= ws.wdeq.len_bytes() {
                let base = ws.wdeq.as_mut_u8_ptr();
                let w_fp8 = base;
                let w_sc = unsafe { base.add(w_fp8_bytes) as *mut f32 };
                let a_fp8 = unsafe { base.add(w_fp8_bytes + w_sc_bytes) };
                let a_sc = unsafe { base.add(w_fp8_bytes + w_sc_bytes + a_fp8_bytes) as *mut f32 };
                unsafe {
                    launch_muse_dequant_nvfp4_to_fp8_rowwise(
                        w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(),
                        w_fp8, w_sc, w.n, w.k,
                    );
                    launch_quantize_bf16_to_fp8_rowwise(a, a_fp8, a_sc, m as i32, w.k);
                    if cublaslt_gemm_fp8_nt(m as i32, w.n, w.k, a_fp8, a_sc, w_fp8, w_sc, c, 0) == 0 {
                        return Ok(());
                    }
                }
            }
        }
        unsafe {
            launch_dequant_nvfp4_group16_to_bf16(
                l.w.data.as_u8_ptr(), l.w.scale_fp8.as_u8_ptr(), l.w.row_scale.as_f32_ptr(), ws.wdeq.as_mut_ptr(), l.w.n, l.w.k,
            );
        }
        cublas.linear_bf16_nt(m as i32, l.w.n, l.w.k, a, ws.wdeq.as_ptr(), c, false)
    }

    /// Ingest `n` verified target positions (taps `[n, n_taps * H]` bf16 at `taps`) starting at `start_pos`.
    pub fn ingest(&self, cublas: &CublasHandle, ws: &DraftWs, cache: &mut DraftCache, taps: *const c_void, n: usize, start_pos: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let row_taps = c.taps.len() * h;
        // only the last `window` positions matter
        let skip = n.saturating_sub(c.window);
        let mut off = skip;
        while off < n {
            let m = (n - off).min(ws.max_ctx_t);
            let pos = start_pos + off;
            let tp = unsafe { (taps as *const u8).add(off * row_taps * 2) as *const c_void };
            self.lin(cublas, ws, m, &self.fc, tp, ws.ctx.as_mut_ptr())?;
            unsafe {
                launch_rmsnorm_plain_bf16(ws.ctx.as_ptr(), self.hidden_norm.as_ptr(), ws.ctx.as_mut_ptr(), m as i32, h as i32, c.eps);
            }
            for (l, layer) in self.layers.iter().enumerate() {
                self.lin(cublas, ws, m, &layer.k, ws.ctx.as_ptr(), ws.ctx_k.as_mut_ptr())?;
                self.lin(cublas, ws, m, &layer.v, ws.ctx.as_ptr(), ws.ctx_v.as_mut_ptr())?;
                unsafe {
                    launch_muse_df_qk_norm_rope(
                        ws.ctx_k.as_mut_ptr(), layer.k_norm.as_ptr(), m as i32, c.nkv as i32, c.kv_dim() as i32,
                        pos as i32, std::ptr::null(), self.inv_freq.as_f32_ptr(), c.eps,
                    );
                    crate::arch::muse::launch_muse_kv_store(
                        ws.ctx_k.as_ptr(), ws.ctx_v.as_ptr(), cache.k[l].as_mut_ptr(), cache.v[l].as_mut_ptr(),
                        m as i32, c.kv_dim() as i32, pos as i32, std::ptr::null(), c.ring_cap() as i32,
                    );
                }
            }
            off += m;
        }
        cache.ctx_len = start_pos + n;
        Ok(())
    }

    /// Batched ingest for `B` slots whose taps sit contiguously, `stride` rows per slot, at
    /// `taps[bi * stride * n_taps * H ..]`. Shares `fc`, `hidden_norm`, and per-layer `k`/`v`
    /// projections across all rows so weights are read once instead of `B` times.
    /// Targets are `(cache, start_pos, n)` with `n <= stride` accepted rows; `None` (stale slot) is skipped.
    pub fn ingest_batched(
        &self,
        cublas: &CublasHandle,
        ws: &DraftWs,
        taps: *const c_void,
        stride: usize,
        targets: &mut [Option<(&mut DraftCache, usize, usize)>],
    ) -> Result<()> {
        let rows = targets.len() * stride;
        if rows == 0 || !targets.iter().any(|t| t.is_some()) {
            return Ok(());
        }
        let c = &self.cfg;
        let h = c.hidden;
        let kv_dim = c.kv_dim();
        let slot_bytes = stride * kv_dim * 2;
        self.lin(cublas, ws, rows, &self.fc, taps, ws.ctx.as_mut_ptr())?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.ctx.as_ptr(), self.hidden_norm.as_ptr(), ws.ctx.as_mut_ptr(), rows as i32, h as i32, c.eps);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            self.lin(cublas, ws, rows, &layer.k, ws.ctx.as_ptr(), ws.ctx_k.as_mut_ptr())?;
            self.lin(cublas, ws, rows, &layer.v, ws.ctx.as_ptr(), ws.ctx_v.as_mut_ptr())?;
            for (bi, slot) in targets.iter_mut().enumerate() {
                if let Some((cache, pos, n)) = slot {
                    unsafe {
                        let k_rows = (ws.ctx_k.as_mut_ptr() as *mut u8).add(bi * slot_bytes) as *mut c_void;
                        let v_rows = (ws.ctx_v.as_ptr() as *const u8).add(bi * slot_bytes) as *const c_void;
                        launch_muse_df_qk_norm_rope(
                            k_rows, layer.k_norm.as_ptr(), *n as i32, c.nkv as i32, kv_dim as i32,
                            *pos as i32, std::ptr::null(), self.inv_freq.as_f32_ptr(), c.eps,
                        );
                        crate::arch::muse::launch_muse_kv_store(
                            k_rows as *const c_void, v_rows, cache.k[l].as_mut_ptr(), cache.v[l].as_mut_ptr(),
                            *n as i32, kv_dim as i32, *pos as i32, std::ptr::null(), c.ring_cap() as i32,
                        );
                    }
                }
            }
        }
        for (cache, pos, n) in targets.iter_mut().flatten() {
            cache.ctx_len = *pos + *n;
        }
        Ok(())
    }

    fn draft_ops(&self, cublas: &CublasHandle, target: &MuseModel, ws: &DraftWs, n_slots: usize, blk: usize) -> Result<()> {
        let c = &self.cfg;
        let rows = n_slots * blk;
        let (b, h) = (rows as i32, c.hidden as i32);
        let d_pos = ws.d_meta.as_i32_ptr();
        let d_ctx = unsafe { ws.d_meta.as_i32_ptr().add(DF_MAX_ROWS) };
        // Rows of slot `i` start at `i * blk`; the convolution, RoPE and selector run per slot.
        let row = |buf: &DeviceBuf, r: usize, elems: usize| unsafe { (buf.as_mut_ptr() as *mut u8).add(r * elems * 2) as *mut c_void };
        let conv = |x: &DeviceBuf, base: &DeviceBuf, side: i32| {
            for i in 0..n_slots {
                unsafe {
                    launch_dflash_grouped_conv_bf16(
                        row(x, i * blk, c.hidden), row(&ws.conv_c, i * blk, c.conv_dim()), base.as_ptr(),
                        row(&ws.conv_out, i * blk, c.hidden), blk as i32, h, side,
                    );
                }
            }
        };
        unsafe {
            launch_muse_embed_nvfp4(
                ws.blk_ids.as_i32_ptr(), target.embed.data.as_u8_ptr(), target.embed.scale_fp8.as_u8_ptr(),
                // raw (un-normalized) target embedding rows: measured best acceptance
                target.embed.row_scale.as_f32_ptr(), ws.h.as_mut_ptr(), std::ptr::null_mut(), b, h, 0.0,
            );
        }
        for (l, layer) in self.layers.iter().enumerate() {
            unsafe {
                launch_rmsnorm_plain_bf16(ws.h.as_ptr(), layer.w_in.as_ptr(), ws.norm.as_mut_ptr(), b, h, c.eps);
            }
            cublas.linear_bf16_nt(b, c.conv_dim() as i32, h, ws.norm.as_ptr(), layer.attn_conv_proj.as_ptr(), ws.conv_c.as_mut_ptr(), false)?;
            conv(&ws.norm, &layer.attn_conv_base, 0);
            layer.q.gemm_small(rows, ws.conv_out.as_ptr(), ws.q.as_mut_ptr(), c.q_dim(), false);
            layer.k.gemm_small(rows, ws.conv_out.as_ptr(), ws.k.as_mut_ptr(), c.kv_dim(), false);
            layer.v.gemm_small(rows, ws.conv_out.as_ptr(), ws.v.as_mut_ptr(), c.kv_dim(), false);
            unsafe {
                for i in 0..n_slots {
                    let p = d_pos.add(i);
                    launch_muse_df_qk_norm_rope(row(&ws.q, i * blk, c.q_dim()), layer.q_norm.as_ptr(), blk as i32, c.nq as i32, c.q_dim() as i32, 0, p, self.inv_freq.as_f32_ptr(), c.eps);
                    launch_muse_df_qk_norm_rope(row(&ws.k, i * blk, c.kv_dim()), layer.k_norm.as_ptr(), blk as i32, c.nkv as i32, c.kv_dim() as i32, 0, p, self.inv_freq.as_f32_ptr(), c.eps);
                }
                let k_ptrs = (ws.kv_ptrs.as_ptr() as *const *const c_void).add(l * 2 * DF_MAX_ROWS);
                launch_muse_df_block_attn(
                    ws.q.as_ptr(), k_ptrs, k_ptrs.add(DF_MAX_ROWS), ws.k.as_ptr(), ws.v.as_ptr(), ws.attn.as_mut_ptr(),
                    n_slots as i32, blk as i32, c.nq as i32, c.nkv as i32, d_ctx, c.window as i32, c.ring_cap() as i32,
                );
            }
            layer.o.gemm_small(rows, ws.attn.as_ptr(), ws.o.as_mut_ptr(), c.hidden, false);
            conv(&ws.o, &layer.attn_conv_base, 1);
            unsafe {
                launch_add_bf16_inplace(ws.h.as_mut_ptr(), ws.conv_out.as_ptr(), b * h);
                launch_rmsnorm_plain_bf16(ws.h.as_ptr(), layer.w_post.as_ptr(), ws.norm.as_mut_ptr(), b, h, c.eps);
            }
            cublas.linear_bf16_nt(b, c.conv_dim() as i32, h, ws.norm.as_ptr(), layer.mlp_conv_proj.as_ptr(), ws.conv_c.as_mut_ptr(), false)?;
            conv(&ws.norm, &layer.mlp_conv_base, 0);
            layer.gate_up.gemm_small(rows, ws.conv_out.as_ptr(), ws.gu.as_mut_ptr(), 2 * c.inter, false);
            unsafe {
                launch_muse_silu_mul(ws.gu.as_ptr(), ws.act.as_mut_ptr(), b, c.inter as i32);
            }
            layer.down.gemm_small(rows, ws.act.as_ptr(), ws.o.as_mut_ptr(), c.hidden, false);
            conv(&ws.o, &layer.mlp_conv_base, 1);
            unsafe {
                launch_add_bf16_inplace(ws.h.as_mut_ptr(), ws.conv_out.as_ptr(), b * h);
            }
        }
        unsafe {
            launch_rmsnorm_plain_bf16(ws.h.as_ptr(), self.norm.as_ptr(), ws.norm.as_mut_ptr(), b, h, c.eps);
        }
        // One slot: rows 1.. only. Several: all rows (the anchor rows are ignored), weights are read once either way.
        let skip = if n_slots == 1 { 1 } else { 0 };
        let n_prop = rows - skip;
        let prop = row(&ws.norm, skip, c.hidden) as *const c_void;
        target.lm_head.gemm_small_rows(n_prop, prop, ws.logits.as_mut_ptr(), self.hot_vocab, true, self.hot_vocab);
        // raw lm_head logits (no Muse softcap / multiplier): measured best acceptance
        unsafe {
            launch_topk16_f32(ws.logits.as_f32_ptr(), ws.topk_ids.as_mut_i32_ptr(), ws.topk_vals.as_mut_f32_ptr(), n_prop as i32, self.hot_vocab as i32);
        }
        cublas.linear_bf16_nt(n_prop as i32, DF_SELECTOR_RANK as i32, h, prop, self.sel_proj.as_ptr(), ws.sel_h.as_mut_ptr(), false)?;
        for i in 0..n_slots {
            let r = i * blk + 1 - skip;
            unsafe {
                launch_dflash_candidate_selector_bf16(
                    ws.blk_ids.as_mut_i32_ptr().add(i * blk), ws.topk_ids.as_i32_ptr().add(r * DF_TOPK), ws.topk_vals.as_f32_ptr().add(r * DF_TOPK),
                    row(&ws.sel_h, r, DF_SELECTOR_RANK), self.pred_cb.as_ptr(), self.succ_cb.as_ptr(), blk as i32 - 1,
                );
            }
        }
        Ok(())
    }

    /// Draft `blk - 1` tokens after each `(cache, anchor, anchor_pos)` in one drafter pass;
    /// returns `[anchor, d1 .. d_{blk-1}]` per slot, concatenated.
    pub fn draft(&self, cublas: &CublasHandle, target: &MuseModel, ws: &mut DraftWs, slots: &[(&DraftCache, i32, usize)], blk: usize) -> Result<Vec<i32>> {
        fn bytes<T>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        }
        let b = slots.len();
        if b == 0 || blk < 2 || blk > self.cfg.block || b * blk > DF_MAX_ROWS {
            bail!("draft: {} slot(s) x block {} not supported", b, blk);
        }
        let mut ids = vec![self.cfg.mask_id; b * blk];
        let mut meta = [0i32; 2 * DF_MAX_ROWS];
        let mut ptrs = vec![0u64; self.layers.len() * 2 * DF_MAX_ROWS];
        for (i, (cache, anchor, pos)) in slots.iter().enumerate() {
            ids[i * blk] = *anchor;
            meta[i] = *pos as i32;
            meta[DF_MAX_ROWS + i] = cache.ctx_len as i32;
            for l in 0..self.layers.len() {
                ptrs[l * 2 * DF_MAX_ROWS + i] = cache.k[l].as_ptr() as u64;
                ptrs[(l * 2 + 1) * DF_MAX_ROWS + i] = cache.v[l].as_ptr() as u64;
            }
        }
        ws.blk_ids.copy_from_host_async(bytes(&ids))?;
        ws.d_meta.copy_from_host_async(bytes(&meta))?;
        ws.kv_ptrs.copy_from_host_async(bytes(&ptrs))?;
        let key = (b, blk);
        if std::env::var_os("MUSE_NO_GRAPH").is_some() {
            self.draft_ops(cublas, target, ws, b, blk)?;
        } else {
            if !ws.graphs.contains_key(&key) {
                sync()?;
                CudaGraphExec::begin_capture()?;
                let r = self.draft_ops(cublas, target, ws, b, blk);
                let g = CudaGraphExec::end_capture()?;
                r?;
                ws.graphs.insert(key, g);
            }
            ws.graphs[&key].launch()?;
        }
        let ob = unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, b * blk * 4) };
        ws.blk_ids.copy_to_host(ob)?;
        Ok(ids)
    }
}
