//! DFlash2 block-diffusion drafter for Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-NVFP4-assistant`).
//!
//! 5 bidirectional layers (H=6656, 32 Q / 8 KV heads, SwiGLU 19968, W4A16 NVFP4 linears) with
//! per-layer dynamic grouped convolutions, conditioned on 5 target taps (layers 1/13/25/37/49)
//! projected by `fc` into a 2048-token sliding context KV cache. Drafts a 16-token block
//! `[anchor, MASK x 15]` in one pass, ranks the target lm_head's hot-vocab top-16 per position with
//! the low-rank CandidateSelector, and greedily walks the selector on the GPU.

use half::bf16;
use anyhow::{bail, Context, Result};
use std::ffi::c_void;
use std::path::Path;
use tracing::info;

use crate::arch::muse::{
    launch_muse_dequant_nvfp4_to_fp8_rowwise, launch_muse_embed_nvfp4, launch_muse_kv_store_strided,
    launch_muse_quant_bf16_to_nvfp4, launch_muse_silu_mul, load_nvfp4_concat, MuseLinear, MuseModel,
    MUSE_ROLLBACK_SLACK,
};
use crate::cuda::*;
use crate::safetensors::{swizzled_scale_bytes, Nvfp4Weight, ShardedSafeTensors};

extern "C" {
    fn launch_muse_df_qk_norm_rope(
        x: *mut c_void, w: *const c_void, t: i32, heads: i32, row_stride: i32, p0: i32, d_p0: *const i32,
        inv_freq: *const f32, eps: f32,
    );
    fn launch_muse_df_block_attn(
        q: *const c_void, k_ptrs: *const *const c_void, v_ptrs: *const *const c_void,
        block_k: *const c_void, block_v: *const c_void, out: *mut c_void,
        b: i32, blk: i32, nq: i32, nkv: i32, q_row_stride: i32, blk_kv_stride: i32,
        d_ctx: *const i32, window: i32, cap: i32,
    );
}

pub const DF_SELECTOR_RANK: usize = 256;
pub const DF_TOPK: usize = 16;
/// Rows (`slots * block`) one drafter pass can hold.
pub const DF_MAX_ROWS: usize = 64;
/// Longest single-slot draft. The drafter was trained on 16-token blocks but stays useful beyond.
pub const DF_MAX_BLOCK: usize = 32;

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
    pub fn qkv_dim(&self) -> usize { self.q_dim() + 2 * self.kv_dim() }
    /// Context ring slots: the attention window plus the same rollback room as the target's rings.
    pub fn ring_cap(&self) -> usize { self.window + MUSE_ROLLBACK_SLACK }
    pub fn conv_dim(&self) -> usize { 4 * (self.hidden / 16) }
}

enum ConvProj {
    Bf16(DeviceBuf),
    Nvfp4(MuseLinear),
}

pub struct DraftLayer {
    w_in: DeviceBuf,
    w_post: DeviceBuf,
    attn_conv_base: DeviceBuf,
    attn_conv_proj: ConvProj,
    mlp_conv_base: DeviceBuf,
    mlp_conv_proj: ConvProj,
    qkv: MuseLinear,
    kv: MuseLinear,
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
    /// Host copies of the selector codebooks (bf16), for `build_tree`.
    host_pred: Vec<u16>,
    host_succ: Vec<u16>,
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
    qkv: DeviceBuf,
    attn: DeviceBuf,
    o: DeviceBuf,
    gu: DeviceBuf,
    act: DeviceBuf,
    logits: DeviceBuf,
    topk_ids: DeviceBuf,
    topk_vals: DeviceBuf,
    sel_h: DeviceBuf,
    ctx: DeviceBuf,
    ctx_kv: DeviceBuf,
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

fn load_conv_proj(st: &ShardedSafeTensors, name: &str, n: usize, k: usize, use_nvfp4: bool) -> Result<ConvProj> {
    let bf16 = bf16_buf(st, name)?;
    if !use_nvfp4 || n % 32 != 0 || k % 128 != 0 {
        return Ok(ConvProj::Bf16(bf16));
    }
    let data = DeviceBuf::alloc(n * k / 2)?;
    let scale_fp8 = DeviceBuf::alloc(n * k / 16)?;
    let scale_fp8_swz = DeviceBuf::alloc(swizzled_scale_bytes(n, k / 16))?;
    let row_scale = DeviceBuf::alloc(n * 4)?;
    unsafe {
        launch_muse_quant_bf16_to_nvfp4(
            bf16.as_ptr(), data.as_mut_u8_ptr(), scale_fp8.as_mut_u8_ptr(), row_scale.as_mut_f32_ptr(),
            n as i32, k as i32,
        );
        launch_swizzle_fp8_scales(scale_fp8.as_u8_ptr(), scale_fp8_swz.as_mut_u8_ptr(), n as i32, (k / 16) as i32);
    }
    let w = Nvfp4Weight {
        data,
        scale_fp8,
        scale_fp8_swz,
        row_scale,
        wm: None,
        sm: None,
        n: n as i32,
        k: k as i32,
    };
    Ok(ConvProj::Nvfp4(MuseLinear::new(w, true)?))
}

/// Tokens to verify in one pass: row 0 is the anchor, every other row continues its parent.
pub struct DraftTree {
    pub ids: Vec<i32>,
    pub depth: Vec<i32>,
    /// Per row, the rows it sees: its ancestors and itself.
    pub seen: Vec<u32>,
}

impl DraftTree {
    /// Row holding `token` as a continuation of `row`.
    pub fn child(&self, row: usize, token: i32) -> Option<usize> {
        (row + 1..self.ids.len()).find(|&r| self.ids[r] == token && self.seen[r] ^ (1 << r) == self.seen[row])
    }
}

/// Softens the selector's scores so that path probabilities match measured acceptance.
const TREE_TEMPERATURE: f32 = 1.8;
/// Tree sizes and the measured duration of a whole decode round with each, in ms.
const TREE_SIZES: [(usize, f32); 2] = [(16, 85.1), (24, 89.1)];

/// Best-first search over `candidates(position, previous token) -> (token, log-probability)`.
fn best_tree(anchor: i32, positions: usize, candidates: impl Fn(usize, i32) -> [(i32, f32); DF_TOPK]) -> DraftTree {
    struct Node {
        id: i32,
        parent: usize,
        depth: usize,
        lp: f32,
    }
    let max_t = TREE_SIZES[TREE_SIZES.len() - 1].0;
    let mut nodes = vec![Node { id: anchor, parent: 0, depth: 0, lp: 0.0 }];
    let mut open: Vec<Node> = Vec::new();
    // expected accepted tokens (including the one the target adds) with the first `t` nodes
    let mut expected = vec![1.0f32];
    let mut last = 0;
    loop {
        let (id, depth, lp) = (nodes[last].id, nodes[last].depth, nodes[last].lp);
        if depth < positions {
            open.extend(candidates(depth, id).map(|(id, p)| Node { id, parent: last, depth: depth + 1, lp: lp + p }));
        }
        if nodes.len() == max_t {
            break;
        }
        let Some(best) = (0..open.len()).max_by(|&a, &b| open[a].lp.total_cmp(&open[b].lp)) else { break };
        let node = open.swap_remove(best);
        expected.push(expected[expected.len() - 1] + node.lp.exp());
        nodes.push(node);
        last = nodes.len() - 1;
    }
    let size = TREE_SIZES
        .iter()
        .filter(|s| s.0 <= nodes.len())
        .max_by(|a, b| (expected[a.0 - 1] / a.1).total_cmp(&(expected[b.0 - 1] / b.1)))
        .map(|s| s.0)
        .unwrap_or(nodes.len());
    nodes.truncate(size);
    // The likeliest path goes first: accepting it then needs no K/V moves.
    let mut order = vec![0usize];
    while let Some(next) = (1..nodes.len()).find(|&i| nodes[i].parent == order[order.len() - 1]) {
        order.push(next); // children were added in order of probability
    }
    let rest: Vec<usize> = (1..nodes.len()).filter(|i| !order.contains(i)).collect();
    order.extend(rest);
    let mut row = vec![0usize; nodes.len()];
    let mut tree = DraftTree { ids: Vec::new(), depth: Vec::new(), seen: Vec::new() };
    for (r, &i) in order.iter().enumerate() {
        row[i] = r;
        let up = if i == 0 { 0 } else { tree.seen[row[nodes[i].parent]] };
        tree.ids.push(nodes[i].id);
        tree.depth.push(nodes[i].depth as i32);
        tree.seen.push(up | 1 << r);
    }
    tree
}

impl MuseDrafter {
    pub fn load(dir: &Path, target: &MuseModel) -> Result<Self> {
        let cfg = MuseDraftConfig::from_dir(dir)?;
        if cfg.hidden != target.cfg.hidden {
            bail!("drafter hidden {} != target hidden {}", cfg.hidden, target.cfg.hidden);
        }
        let st = ShardedSafeTensors::open(dir)?;
        let conv_nvfp4 = std::env::var("MUSE_DF_CONV_BF16").as_deref() != Ok("1");
        let lin = |p: &str| -> Result<MuseLinear> { MuseLinear::new(load_nvfp4_concat(&st, &[p.to_string()], true)?, true) };
        let lin_fp8 = |p: &str| -> Result<MuseLinear> { MuseLinear::new_with_fp8(load_nvfp4_concat(&st, &[p.to_string()], false)?, false, true) };
        let mut layers = Vec::new();
        for l in 0..cfg.n_layers {
            let p = format!("layers.{}", l);
            let qp = format!("{}.self_attn.q_proj", p);
            let kp = format!("{}.self_attn.k_proj", p);
            let vp = format!("{}.self_attn.v_proj", p);
            layers.push(DraftLayer {
                w_in: bf16_buf(&st, &format!("{}.input_layernorm.weight", p))?,
                w_post: bf16_buf(&st, &format!("{}.post_attention_layernorm.weight", p))?,
                attn_conv_base: bf16_buf(&st, &format!("{}.attention_conv.base_kernel", p))?,
                attn_conv_proj: load_conv_proj(&st, &format!("{}.attention_conv.kernel_projection.weight", p), cfg.conv_dim(), cfg.hidden, conv_nvfp4)?,
                mlp_conv_base: bf16_buf(&st, &format!("{}.mlp_conv.base_kernel", p))?,
                mlp_conv_proj: load_conv_proj(&st, &format!("{}.mlp_conv.kernel_projection.weight", p), cfg.conv_dim(), cfg.hidden, conv_nvfp4)?,
                qkv: MuseLinear::new(load_nvfp4_concat(&st, &[qp, kp.clone(), vp.clone()], true)?, true)?,
                kv: MuseLinear::new_with_fp8(load_nvfp4_concat(&st, &[kp, vp], false)?, false, true)?,
                o: lin(&format!("{}.self_attn.o_proj", p))?,
                q_norm: bf16_buf(&st, &format!("{}.self_attn.q_norm.weight", p))?,
                k_norm: bf16_buf(&st, &format!("{}.self_attn.k_norm.weight", p))?,
                gate_up: MuseLinear::new(
                    load_nvfp4_concat(&st, &[format!("{}.mlp.gate_proj", p), format!("{}.mlp.up_proj", p)], true)?,
                    true,
                )?,
                down: lin(&format!("{}.mlp.down_proj", p))?,
            });
        }
        let fc = lin_fp8("fc")?;
        let hot_vocab = std::env::var("MUSE_DF_HOT_VOCAB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(usize::MAX);
        let hot_vocab = (hot_vocab.clamp(4096, target.cfg.vocab) / 32) * 32;
        let inv: Vec<f32> = (0..64).map(|i| 1.0f32 / cfg.theta.powf((2 * i) as f32 / 128.0)).collect();
        let host = |name: &str| -> Result<Vec<u16>> {
            Ok(st.get_bytes(name)?.0.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        let me = Self {
            host_pred: host("candidate_selector.predecessor_codebook")?,
            host_succ: host("candidate_selector.successor_codebook")?,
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
            blk_ids: DeviceBuf::alloc(DF_MAX_ROWS * 4)?,
            d_meta: DeviceBuf::alloc(2 * DF_MAX_ROWS * 4)?,
            kv_ptrs: DeviceBuf::alloc(c.n_layers * 2 * DF_MAX_ROWS * 8)?,
            h: DeviceBuf::alloc(b * h * 2)?,
            norm: DeviceBuf::alloc(b * h * 2)?,
            conv_c: DeviceBuf::alloc(b * c.conv_dim() * 2)?,
            conv_out: DeviceBuf::alloc(b * h * 2)?,
            qkv: DeviceBuf::alloc(b * c.qkv_dim() * 2)?,
            attn: DeviceBuf::alloc(b * c.q_dim() * 2)?,
            o: DeviceBuf::alloc(b * h * 2)?,
            gu: DeviceBuf::alloc(b * 2 * c.inter * 2)?,
            act: DeviceBuf::alloc(b * c.inter * 2)?,
            logits: DeviceBuf::alloc(b * self.hot_vocab * 4)?,
            topk_ids: DeviceBuf::alloc(b * DF_TOPK * 4)?,
            topk_vals: DeviceBuf::alloc(b * DF_TOPK * 4)?,
            sel_h: DeviceBuf::alloc(b * DF_SELECTOR_RANK * 2)?,
            ctx: DeviceBuf::alloc(max_ctx_t * h * 2)?,
            ctx_kv: DeviceBuf::alloc(max_ctx_t * 2 * c.kv_dim() * 2)?,
            wdeq: DeviceBuf::alloc(h * self.fc.w.k as usize * 2)?,
            graphs: std::collections::HashMap::new(),
        })
    }

    /// Drafter linear inside `draft_ops`: custom W4A16 MMA for `rows <= 32`, cuBLASLt native
    /// Blackwell NVFP4 FP4×FP4 Tensor Cores for `33 <= rows <= 64` (avoids m64 register pressure).
    fn draft_lin(&self, ws: &DraftWs, rows: usize, l: &MuseLinear, a: *const c_void, c: *mut c_void) {
        if rows > 32 && (l.w.n & 15) == 0 && (l.w.k & 63) == 0 {
            let act_fp4_bytes = (rows * (l.w.k as usize / 2) + 255) & !255;
            let act_sc_bytes = ((rows + 127) / 128) * ((l.w.k as usize / 16 + 3) / 4) * 512;
            let act_sc_aligned = (act_sc_bytes + 255) & !255;
            if act_fp4_bytes + act_sc_aligned + 16 <= ws.wdeq.len_bytes() {
                let base = ws.wdeq.as_mut_u8_ptr();
                let act_fp4 = base;
                let act_sc = unsafe { base.add(act_fp4_bytes) };
                let act_s2 = unsafe { base.add(act_fp4_bytes + act_sc_aligned) as *mut f32 };
                unsafe {
                    launch_quantize_bf16_act_to_nvfp4_swizzled(a, act_fp4, act_sc, act_s2, rows as i32, l.w.k);
                    if cublaslt_gemm_nvfp4_nt(
                        rows as i32, l.w.n, l.w.k,
                        act_fp4, act_sc,
                        l.w.data.as_u8_ptr(), l.w.scale_fp8_swz.as_u8_ptr(),
                        c,
                    ) == 0 {
                        launch_scale_rows_bf16(c, l.w.row_scale.as_f32_ptr(), act_s2, rows as i32, l.w.n);
                        return;
                    }
                }
            }
        }
        l.gemm_small(rows, a, c, l.w.n as usize, false);
    }

    /// NVFP4 linear: tensor cores for m <= 64, else pre-cached FP8 TC GEMM (prompt ingest),
    /// else dequant + cuBLAS BF16.
    fn lin(&self, cublas: &CublasHandle, ws: &DraftWs, m: usize, l: &MuseLinear, a: *const c_void, c: *mut c_void) -> Result<()> {
        if m <= 64 {
            l.gemm_small(m, a, c, l.w.n as usize, false);
            return Ok(());
        }
        let w = &l.w;
        if let (Some(fw), Some(fsc)) = (&l.fp8_w, &l.fp8_sc) {
            let a_fp8_bytes = (m * (w.k as usize) + 255) & !255;
            let a_sc_bytes = (m * 4 + 255) & !255;
            if a_fp8_bytes + a_sc_bytes <= ws.wdeq.len_bytes() {
                let base = ws.wdeq.as_mut_u8_ptr();
                let a_fp8 = base;
                let a_sc = unsafe { base.add(a_fp8_bytes) as *mut f32 };
                unsafe {
                    launch_quantize_bf16_to_fp8_rowwise(a, a_fp8, a_sc, m as i32, w.k);
                    if cublaslt_gemm_fp8_nt(m as i32, w.n, w.k, a_fp8, a_sc, fw.as_u8_ptr(), fsc.as_f32_ptr(), c, 0) == 0 {
                        return Ok(());
                    }
                }
            }
        }
        if l.w.data.len_bytes() < (l.w.n as usize) * (l.w.k as usize) / 2 {
            // no original layout kept: process in chunks of 64 rows on tensor cores
            let mut off = 0;
            while off < m {
                let ch = (m - off).min(64);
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
                let kv_dim = c.kv_dim();
                let kv2 = 2 * kv_dim;
                self.lin(cublas, ws, m, &layer.kv, ws.ctx.as_ptr(), ws.ctx_kv.as_mut_ptr())?;
                unsafe {
                    let k_ptr = ws.ctx_kv.as_mut_ptr();
                    let v_ptr = (ws.ctx_kv.as_ptr() as *const u8).add(kv_dim * 2) as *const c_void;
                    launch_muse_df_qk_norm_rope(
                        k_ptr, layer.k_norm.as_ptr(), m as i32, c.nkv as i32, kv2 as i32,
                        pos as i32, std::ptr::null(), self.inv_freq.as_f32_ptr(), c.eps,
                    );
                    launch_muse_kv_store_strided(
                        k_ptr as *const c_void, v_ptr, kv2 as i32,
                        cache.k[l].as_mut_ptr(), cache.v[l].as_mut_ptr(),
                        m as i32, kv_dim as i32, pos as i32, std::ptr::null(), c.ring_cap() as i32,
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
        let kv2 = 2 * kv_dim;
        let slot_bytes = stride * kv2 * 2;
        self.lin(cublas, ws, rows, &self.fc, taps, ws.ctx.as_mut_ptr())?;
        unsafe {
            launch_rmsnorm_plain_bf16(ws.ctx.as_ptr(), self.hidden_norm.as_ptr(), ws.ctx.as_mut_ptr(), rows as i32, h as i32, c.eps);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            self.lin(cublas, ws, rows, &layer.kv, ws.ctx.as_ptr(), ws.ctx_kv.as_mut_ptr())?;
            for (bi, slot) in targets.iter_mut().enumerate() {
                if let Some((cache, pos, n)) = slot {
                    unsafe {
                        let k_rows = (ws.ctx_kv.as_mut_ptr() as *mut u8).add(bi * slot_bytes) as *mut c_void;
                        let v_rows = (ws.ctx_kv.as_ptr() as *const u8).add(bi * slot_bytes + kv_dim * 2) as *const c_void;
                        launch_muse_df_qk_norm_rope(
                            k_rows, layer.k_norm.as_ptr(), *n as i32, c.nkv as i32, kv2 as i32,
                            *pos as i32, std::ptr::null(), self.inv_freq.as_f32_ptr(), c.eps,
                        );
                        launch_muse_kv_store_strided(
                            k_rows as *const c_void, v_rows, kv2 as i32,
                            cache.k[l].as_mut_ptr(), cache.v[l].as_mut_ptr(),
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
        let qkv_dim = c.qkv_dim();
        let q_dim = c.q_dim();
        let kv_dim = c.kv_dim();
        for (l, layer) in self.layers.iter().enumerate() {
            unsafe {
                launch_rmsnorm_plain_bf16(ws.h.as_ptr(), layer.w_in.as_ptr(), ws.norm.as_mut_ptr(), b, h, c.eps);
            }
            match &layer.attn_conv_proj {
                ConvProj::Bf16(w) => cublas.linear_bf16_nt(b, c.conv_dim() as i32, h, ws.norm.as_ptr(), w.as_ptr(), ws.conv_c.as_mut_ptr(), false)?,
                ConvProj::Nvfp4(lin) => self.draft_lin(ws, rows, lin, ws.norm.as_ptr(), ws.conv_c.as_mut_ptr()),
            }
            conv(&ws.norm, &layer.attn_conv_base, 0);
            self.draft_lin(ws, rows, &layer.qkv, ws.conv_out.as_ptr(), ws.qkv.as_mut_ptr());
            unsafe {
                let q_base = ws.qkv.as_mut_ptr() as *mut u8;
                let k_base = q_base.add(q_dim * 2);
                let v_base = k_base.add(kv_dim * 2);
                for i in 0..n_slots {
                    let p = d_pos.add(i);
                    let row_off = i * blk * qkv_dim * 2;
                    launch_muse_df_qk_norm_rope(q_base.add(row_off) as *mut c_void, layer.q_norm.as_ptr(), blk as i32, c.nq as i32, qkv_dim as i32, 0, p, self.inv_freq.as_f32_ptr(), c.eps);
                    launch_muse_df_qk_norm_rope(k_base.add(row_off) as *mut c_void, layer.k_norm.as_ptr(), blk as i32, c.nkv as i32, qkv_dim as i32, 0, p, self.inv_freq.as_f32_ptr(), c.eps);
                }
                let k_ptrs = (ws.kv_ptrs.as_ptr() as *const *const c_void).add(l * 2 * DF_MAX_ROWS);
                launch_muse_df_block_attn(
                    q_base as *const c_void, k_ptrs, k_ptrs.add(DF_MAX_ROWS),
                    k_base as *const c_void, v_base as *const c_void, ws.attn.as_mut_ptr(),
                    n_slots as i32, blk as i32, c.nq as i32, c.nkv as i32, qkv_dim as i32, qkv_dim as i32,
                    d_ctx, c.window as i32, c.ring_cap() as i32,
                );
            }
            self.draft_lin(ws, rows, &layer.o, ws.attn.as_ptr(), ws.o.as_mut_ptr());
            conv(&ws.o, &layer.attn_conv_base, 1);
            unsafe {
                launch_add_bf16_inplace(ws.h.as_mut_ptr(), ws.conv_out.as_ptr(), b * h);
                launch_rmsnorm_plain_bf16(ws.h.as_ptr(), layer.w_post.as_ptr(), ws.norm.as_mut_ptr(), b, h, c.eps);
            }
            match &layer.mlp_conv_proj {
                ConvProj::Bf16(w) => cublas.linear_bf16_nt(b, c.conv_dim() as i32, h, ws.norm.as_ptr(), w.as_ptr(), ws.conv_c.as_mut_ptr(), false)?,
                ConvProj::Nvfp4(lin) => self.draft_lin(ws, rows, lin, ws.norm.as_ptr(), ws.conv_c.as_mut_ptr()),
            }
            conv(&ws.norm, &layer.mlp_conv_base, 0);
            self.draft_lin(ws, rows, &layer.gate_up, ws.conv_out.as_ptr(), ws.gu.as_mut_ptr());
            unsafe {
                launch_muse_silu_mul(ws.gu.as_ptr(), ws.act.as_mut_ptr(), b, c.inter as i32);
            }
            self.draft_lin(ws, rows, &layer.down, ws.act.as_ptr(), ws.o.as_mut_ptr());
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

    /// Launch one drafter pass asynchronously on the GPU, leaving `[anchor, d1 .. d_{blk-1}]`
    /// per slot in `ws.blk_ids` and optionally copying it D2D into `dst_ids` (zero CPU-GPU sync bubble!).
    pub fn draft_to_device(
        &self,
        cublas: &CublasHandle,
        target: &MuseModel,
        ws: &mut DraftWs,
        slots: &[(&DraftCache, i32, usize)],
        blk: usize,
        dst_ids: Option<&DeviceBuf>,
    ) -> Result<()> {
        fn bytes<T>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        }
        let b = slots.len();
        if b == 0 || blk < 2 || blk > DF_MAX_BLOCK || b * blk > DF_MAX_ROWS {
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
        if let Some(dst) = dst_ids {
            dst.copy_from_raw_device(ws.blk_ids.as_ptr(), b * blk * 4)?;
        }
        Ok(())
    }

    /// Build the token tree most likely to contain the target's continuation, from the candidates
    /// of the last single-slot `blk`-row drafter pass. Expands nodes best-first by path probability
    /// and picks the size with the most expected tokens per second.
    pub fn build_tree(&self, ws: &DraftWs, anchor: i32, blk: usize) -> Result<DraftTree> {
        const R: usize = DF_SELECTOR_RANK;
        let n = blk - 1;
        let mut cand = vec![0i32; n * DF_TOPK];
        let mut val = vec![0f32; n * DF_TOPK];
        let mut sel = vec![0u16; n * R];
        ws.topk_ids.copy_to_host_slice(&mut cand)?;
        ws.topk_vals.copy_to_host_slice(&mut val)?;
        ws.sel_h.copy_to_host_slice(&mut sel)?;
        // log-probabilities of position `d`'s candidates after token `prev` (the selector's scores)
        let children = |d: usize, prev: i32| -> [f32; DF_TOPK] {
            let pr = &self.host_pred[prev as usize * R..][..R];
            let mut q = [0f32; R];
            for (q, (&p, &h)) in q.iter_mut().zip(pr.iter().zip(&sel[d * R..][..R])) {
                *q = bf16::from_bits(p).to_f32() * bf16::from_bits(h).to_f32();
            }
            let mut s = [0f32; DF_TOPK];
            for (c, s) in s.iter_mut().enumerate() {
                let id = cand[d * DF_TOPK + c] as usize;
                let su = &self.host_succ[id * R..][..R];
                let dot: f32 = q.iter().zip(su).map(|(a, &b)| a * bf16::from_bits(b).to_f32()).sum();
                *s = (val[d * DF_TOPK + c] + dot) / TREE_TEMPERATURE;
            }
            let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z = s.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
            s.map(|x| x - m - z)
        };
        Ok(best_tree(anchor, n, |d, prev| {
            let lp = children(d, prev);
            std::array::from_fn(|c| (cand[d * DF_TOPK + c], lp[c]))
        }))
    }

    /// Read back `n` drafted token IDs from `ws.blk_ids` (call after target verify has launched/synced).
    pub fn read_drafted_ids(ws: &DraftWs, n: usize) -> Result<Vec<i32>> {
        let mut ids = vec![0i32; n];
        let ob = unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, n * 4) };
        ws.blk_ids.copy_to_host(ob)?;
        Ok(ids)
    }

    /// Draft `blk - 1` tokens after each `(cache, anchor, anchor_pos)` in one drafter pass;
    /// returns `[anchor, d1 .. d_{blk-1}]` per slot, concatenated.
    pub fn draft(&self, cublas: &CublasHandle, target: &MuseModel, ws: &mut DraftWs, slots: &[(&DraftCache, i32, usize)], blk: usize) -> Result<Vec<i32>> {
        self.draft_to_device(cublas, target, ws, slots, blk, None)?;
        Self::read_drafted_ids(ws, slots.len() * blk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Token `10 * d + c` for candidate `c` at position `d`; candidate 0 has probability `p`.
    fn tree(p: f32) -> DraftTree {
        best_tree(7, 15, |d, _| std::array::from_fn(|c| ((100 * (d + 1) + c) as i32, if c == 0 { p.ln() } else { ((1.0 - p) / 15.0).ln() })))
    }

    #[test]
    fn certain_drafts_become_a_chain_and_uncertain_ones_a_bushy_tree() {
        let t = tree(0.999);
        assert_eq!(t.ids.len(), 16);
        assert_eq!(t.depth, (0..16).collect::<Vec<_>>());
        assert_eq!(t.seen[15], 0xffff);
        let t = tree(0.4);
        assert_eq!(t.ids.len(), 24);
        assert!(*t.depth.iter().max().unwrap() < 10);
        for r in 1..t.ids.len() {
            // every row sees exactly its ancestors and itself, all in earlier rows
            assert_eq!(t.seen[r].count_ones() as i32, t.depth[r] + 1);
            assert_eq!(31 - t.seen[r].leading_zeros(), r as u32);
        }
        let hit = t.child(0, 100).unwrap();
        assert_eq!((hit, t.depth[hit]), (1, 1));
        assert_eq!(t.child(0, 200), None);
        assert_eq!(t.child(hit, 200), Some(2));
    }
}
