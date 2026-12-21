//! Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `model_type: muse_glimmer`) — text model.
//!
//! Dense 52-layer transformer (H=6656, FFN 19968 SwiGLU), Gemma2-style sandwich norms with
//! `(1 + w)` weights, gated GQA attention (32 Q / 2 KV heads, head_dim 128) with weightless
//! per-head QK RMSNorm and `q *= qk_scale_factor`, RoPE (θ=5e5) on the 39 sliding-window
//! (2048) layers only and NoPE on the 13 global layers, weightless-normed NVFP4 embedding,
//! and `T * tanh(logits * output_multiplier / T)` softcapped logits.
//!
//! All linears (incl. embedding and lm_head) are ModelOpt NVFP4 (1x16 FP8 block scales +
//! FP32 tensor scale). KV cache is BF16: ring buffers of `window + MUSE_ROLLBACK_SLACK` for local layers and
//! `max_ctx` for global layers.

use anyhow::{bail, Context, Result};
use std::ffi::c_void;
use std::path::Path;
use tracing::info;

use crate::cuda::{
    cublaslt_gemm_fp8_nt, cublaslt_gemm_nvfp4_nt, launch_argmax_batched_f32,
    launch_copy_block_in_tap_bf16, launch_dequant_nvfp4_group16_to_bf16,
    launch_nvfp4_gemm_small_m_nt, launch_quantize_bf16_to_fp8_rowwise, launch_scale_rows_bf16,
    launch_swizzle_fp8_scales, CublasHandle, DeviceBuf,
};
use crate::safetensors::{swizzled_scale_bytes, Nvfp4Weight, ShardedSafeTensors};

extern "C" {
    pub fn launch_muse_embed_nvfp4(
        ids: *const i32, w_fp4: *const u8, w_sc: *const u8, w_row_scale: *const f32,
        out_raw: *mut c_void, out_norm: *mut c_void, t: i32, h: i32, eps: f32,
    );
    fn launch_muse_rmsnorm(x: *const c_void, w: *const f32, out: *mut c_void, t: i32, h: i32, eps: f32);
    fn launch_muse_norm_add_norm(
        resid: *mut c_void, y: *const c_void, w1: *const f32, eps1: f32,
        w2: *const f32, eps2: f32, h_out: *mut c_void, t: i32, h: i32,
    );
    fn launch_muse_norm_add_norm_nvfp4(
        resid: *mut c_void, y: *const c_void, w1: *const f32, eps1: f32,
        w2: *const f32, eps2: f32, dst_fp4: *mut u8, dst_scale_swz: *mut u8, t: i32, h: i32,
    );
    fn launch_muse_norm_add_norm_fp8(
        resid: *mut c_void, y: *const c_void, w1: *const f32, eps1: f32,
        w2: *const f32, eps2: f32, dst_fp8: *mut u8, dst_scale: *mut f32, t: i32, h: i32,
    );
    fn launch_muse_qk_prep(
        qkvg: *const c_void, ld: i32, q_out: *mut c_void, k_new: *mut c_void, v_new: *mut c_void,
        k_cache: *mut c_void, v_cache: *mut c_void, cap: i32,
        t: i32, nq: i32, nkv: i32, p0: i32, d_p0: *const i32, inv_freq: *const f32, q_scale: f32, eps: f32,
    );
    pub fn launch_muse_kv_store(
        k_new: *const c_void, v_new: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void,
        t: i32, row_elems: i32, p0: i32, d_p0: *const i32, cap: i32,
    );
    fn launch_muse_attn(
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void, cap: i32,
        k_new: *const c_void, v_new: *const c_void, t: i32, p0: i32, d_p0: *const i32, window: i32, nq: i32, nkv: i32,
        scale: f32, n_split: i32, part_o: *mut f32, part_ml: *mut f32,
        out: *mut c_void, gate: *const c_void, gate_ld: i32,
    );
    pub fn launch_muse_silu_mul(gu: *const c_void, out: *mut c_void, t: i32, i: i32);
    fn launch_muse_silu_mul_nvfp4(gu: *const c_void, dst_fp4: *mut u8, dst_scale_swz: *mut u8, t: i32, i: i32);
    pub fn launch_muse_dequant_nvfp4_to_fp8_rowwise(
        w_fp4: *const u8, w_scale: *const u8, w_row_scale: *const f32,
        dst_fp8: *mut u8, dst_row_scale: *mut f32, n: i32, k: i32,
    );
    pub fn launch_muse_softcap(x: *mut f32, n: i64, mult: f32, cap: f32);
    fn launch_muse_repack_mma(w: *const u8, s: *const u8, wm: *mut u8, sm: *mut u8, n: i32, k: i32);
    fn launch_muse_nvfp4_mma_gemm(
        a: *const c_void, m: i32, lda: i32, wm: *const u8, sm: *const u8, row_scale: *const f32,
        c: *mut c_void, ldc: i32, n: i32, k: i32, out_f32: i32,
    );
    fn launch_muse_nvfp4_mma_gemm_softcap(
        a: *const c_void, m: i32, lda: i32, wm: *const u8, sm: *const u8, row_scale: *const f32,
        c: *mut c_void, ldc: i32, n: i32, k: i32, sc_mult: f32, sc_cap: f32,
    );
    fn launch_muse_qk_prep_batched(
        qkvg: *const c_void, ld: i32, q_out: *mut c_void, k_new: *mut c_void, v_new: *mut c_void,
        k_ptrs: *const *mut c_void, v_ptrs: *const *mut c_void, cap: i32,
        b: i32, nq: i32, nkv: i32, d_pos: *const i32, inv_freq: *const f32, q_scale: f32, eps: f32,
    );
    fn launch_muse_kv_store_batched(
        k_new: *const c_void, v_new: *const c_void, k_ptrs: *const *mut c_void, v_ptrs: *const *mut c_void,
        b: i32, row_elems: i32, d_pos: *const i32, cap: i32,
    );
    fn launch_muse_attn_batched(
        q: *const c_void, k_ptrs: *const *const c_void, v_ptrs: *const *const c_void, cap: i32,
        k_new: *const c_void, v_new: *const c_void, b: i32, d_pos: *const i32, window: i32, nq: i32, nkv: i32,
        scale: f32, n_split: i32, part_o: *mut f32, part_ml: *mut f32,
        out: *mut c_void, gate: *const c_void, gate_ld: i32,
    );
    fn launch_muse_attn_batched_blk(
        q: *const c_void, k_ptrs_slot: *const *const c_void, v_ptrs_slot: *const *const c_void, cap: i32,
        k_new: *const c_void, v_new: *const c_void, b: i32, blk: i32, d_pos_slot: *const i32,
        window: i32, nq: i32, nkv: i32, scale: f32, n_split: i32,
        part_o: *mut f32, part_ml: *mut f32, out: *mut c_void, gate: *const c_void, gate_ld: i32,
    );
    fn launch_muse_topk_f32(
        logits: *const f32, out_ids: *mut i32, out_vals: *mut f32, out_cnt: *mut i32,
        rows: i32, v: i32, k: i32,
    );
}

/// NVFP4 linear with the original ModelOpt layout (prefill GEMMs) plus an mma-native repack
/// (`M <= 16` tensor-core W4A16 kernel for decode / speculative verify).
pub struct MuseLinear {
    pub w: Nvfp4Weight,
    pub wm: DeviceBuf,
    pub sm: DeviceBuf,
}

impl MuseLinear {
    pub fn new(w: Nvfp4Weight, keep_orig: bool) -> Result<Self> {
        let (n, k) = (w.n as usize, w.k as usize);
        if n % 32 != 0 || k % 128 != 0 {
            bail!("MuseLinear: N={} K={} must be multiples of 32 / 128", n, k);
        }
        let wm = DeviceBuf::alloc(n * k / 2)?;
        let sm = DeviceBuf::alloc(n * k / 16)?;
        unsafe {
            launch_muse_repack_mma(w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), wm.as_mut_u8_ptr(), sm.as_mut_u8_ptr(), w.n, w.k);
        }
        crate::cuda::sync()?;
        let w = if keep_orig {
            w
        } else {
            Nvfp4Weight { data: DeviceBuf::alloc(256)?, scale_fp8: DeviceBuf::alloc(256)?, scale_fp8_swz: DeviceBuf::alloc(256)?, row_scale: w.row_scale, n: w.n, k: w.k }
        };
        Ok(Self { w, wm, sm })
    }

    /// `c[m, N] = a[m, K] W^T` for `m <= 16` on tensor cores (BF16 activations).
    pub fn gemm_small(&self, m: usize, a: *const c_void, c: *mut c_void, ldc: usize, out_f32: bool) {
        self.gemm_small_rows(m, a, c, ldc, out_f32, self.w.n as usize);
    }

    /// Like [`gemm_small`] restricted to the first `n_rows` output rows (multiple of 32), e.g. a hot-vocab lm_head.
    pub fn gemm_small_rows(&self, m: usize, a: *const c_void, c: *mut c_void, ldc: usize, out_f32: bool, n_rows: usize) {
        debug_assert!(m <= 16 && n_rows % 32 == 0 && n_rows <= self.w.n as usize);
        unsafe {
            launch_muse_nvfp4_mma_gemm(
                a, m as i32, self.w.k, self.wm.as_u8_ptr(), self.sm.as_u8_ptr(), self.w.row_scale.as_f32_ptr(),
                c, ldc as i32, n_rows as i32, self.w.k, out_f32 as i32,
            );
        }
    }
}

/// Largest pass that may write K/V into the ring before its attention reads it.
pub const MUSE_FUSED_KV_MAX_T: usize = 64;
/// Extra ring slots beyond the sliding window: how far a slot can be rolled back for prefix reuse.
/// Covers a full default-length reply (4096 tokens) that the client does not send back verbatim.
pub const MUSE_ROLLBACK_SLACK: usize = 4096 + 64;
pub const MUSE_MAX_SPLITS: usize = 32;
pub const MUSE_MAX_SPLIT_T: usize = 64;
pub const MUSE_MAX_LOGIT_ROWS: usize = 64;
pub const MUSE_MAX_BATCH: usize = 16;
pub const MUSE_GPU_TOPK_MAX: usize = 128;

#[derive(Debug, Clone)]
pub struct MuseConfig {
    pub hidden: usize,
    pub inter: usize,
    pub n_layers: usize,
    pub nq: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub window: usize,
    pub rms_eps: f32,
    pub post_eps: f32,
    pub qk_scale: f32,
    pub out_mult: f32,
    pub softcap: f32,
    pub rope_theta: Vec<f32>,
    pub sliding: Vec<bool>,
    pub max_pos: usize,
    pub bos: i32,
    pub eos: Vec<i32>,
}

impl MuseConfig {
    pub fn is_muse_dir(dir: &Path) -> bool {
        std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .map(|v| v["model_type"].as_str() == Some("muse_glimmer"))
            .unwrap_or(false)
    }

    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let t = &v["text_config"];
        let u = |k: &str| -> Result<usize> { t[k].as_u64().map(|x| x as usize).with_context(|| format!("text_config.{} missing", k)) };
        let f = |k: &str, d: f64| -> f32 { t[k].as_f64().unwrap_or(d) as f32 };
        let n_layers = u("num_hidden_layers")?;
        let base_theta = t["rope_parameters"]["rope_theta"].as_f64().unwrap_or(500000.0) as f32;
        let rope_theta: Vec<f32> = match t["layer_rope_theta"].as_array() {
            Some(a) => a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect(),
            None => (0..n_layers).map(|i| if (n_layers - 1 - i) % 4 == 0 { 0.0 } else { base_theta }).collect(),
        };
        let sliding: Vec<bool> = match t["layer_types"].as_array() {
            Some(a) => a.iter().map(|x| x.as_str() == Some("sliding_attention")).collect(),
            None => (0..n_layers).map(|i| (n_layers - 1 - i) % 4 != 0).collect(),
        };
        if rope_theta.len() != n_layers || sliding.len() != n_layers {
            bail!("Muse config: layer_rope_theta/layer_types length mismatch");
        }
        let eos = match t["eos_token_id"].as_array() {
            Some(a) => a.iter().filter_map(|x| x.as_i64().map(|y| y as i32)).collect(),
            None => vec![t["eos_token_id"].as_i64().unwrap_or(200001) as i32],
        };
        let mut eos = eos;
        for e in [200001, 200008] {
            if !eos.contains(&e) {
                eos.push(e);
            }
        }
        let cfg = Self {
            hidden: u("hidden_size")?,
            inter: u("intermediate_size")?,
            n_layers,
            nq: u("num_attention_heads")?,
            nkv: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            vocab: u("vocab_size")?,
            window: u("sliding_window")?,
            rms_eps: f("rms_norm_eps", 1e-5),
            post_eps: f("post_norm_eps", 1e-8),
            qk_scale: f("qk_scale_factor", 3.87),
            out_mult: f("output_multiplier", 0.19611613513818404),
            softcap: f("final_logit_softcapping", 20.0),
            rope_theta,
            sliding,
            max_pos: t["max_position_embeddings"].as_u64().unwrap_or(1 << 20) as usize,
            bos: t["bos_token_id"].as_i64().unwrap_or(200000) as i32,
            eos,
        };
        if cfg.head_dim != 128 || cfg.nq % cfg.nkv != 0 || cfg.nq / cfg.nkv != 16 {
            bail!("Muse kernels require head_dim=128 and 16 Q heads per KV head (got {} / {}:{})", cfg.head_dim, cfg.nq, cfg.nkv);
        }
        Ok(cfg)
    }

    pub fn q_dim(&self) -> usize { self.nq * self.head_dim }
    pub fn kv_dim(&self) -> usize { self.nkv * self.head_dim }
    pub fn qkvg_dim(&self) -> usize { 2 * self.q_dim() + 2 * self.kv_dim() }
}

pub struct MuseLayer {
    pub qkvg: MuseLinear,
    pub o: MuseLinear,
    pub gate_up: MuseLinear,
    pub down: MuseLinear,
    pub w_in: DeviceBuf,
    pub w_post_attn: DeviceBuf,
    pub w_pre_ff: DeviceBuf,
    pub w_post_ff: DeviceBuf,
}

pub struct MuseModel {
    pub cfg: MuseConfig,
    pub layers: Vec<MuseLayer>,
    pub embed: Nvfp4Weight,
    pub lm_head: MuseLinear,
    pub w_final: DeviceBuf,
    pub inv_freq: DeviceBuf,
    /// Layer indices whose output hidden state is captured as DFlash2 target taps.
    pub tap_layers: Vec<usize>,
}

pub struct MuseCache {
    pub k: Vec<DeviceBuf>,
    pub v: Vec<DeviceBuf>,
    pub cap: Vec<usize>,
    pub seq_len: usize,
    pub max_ctx: usize,
    /// One past the highest position ever written into the ring buffers, including speculative
    /// draft slots that were later rejected (`seq_len` is rolled back, the K/V writes are not).
    /// A rollback to `p` keeps the sliding-window rings exact only while `hwm - p <= rollback`.
    pub hwm: usize,
    /// Ring slots beyond the sliding window (`usize::MAX` when the rings hold the whole context).
    pub rollback: usize,
}

impl MuseCache {
    /// Forget everything (next prefill starts at 0; the full rewrite makes every ring slot valid again).
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.hwm = 0;
    }

    /// Whether rolling back to `pos` keeps every sliding-window slot the new queries can see intact.
    pub fn can_roll_back_to(&self, pos: usize) -> bool {
        self.hwm.max(self.seq_len).saturating_sub(pos) <= self.rollback
    }
}

pub struct MuseWorkspace {
    pub max_t: usize,
    pub ids: DeviceBuf,
    pub x: DeviceBuf,
    pub h: DeviceBuf,
    pub qkvg: DeviceBuf,
    pub q: DeviceBuf,
    pub k_new: DeviceBuf,
    pub v_new: DeviceBuf,
    pub attn: DeviceBuf,
    pub o: DeviceBuf,
    pub gu: DeviceBuf,
    pub act: DeviceBuf,
    pub part_o: DeviceBuf,
    pub part_ml: DeviceBuf,
    pub logits: DeviceBuf,
    pub argmax: DeviceBuf,
    pub topk_ids: DeviceBuf,
    pub topk_vals: DeviceBuf,
    pub topk_cnt: DeviceBuf,
    pub scratch: DeviceBuf,
    /// BF16 dequantized weight scratch for W4A16 prefill GEMMs (attention projections).
    pub wdeq: DeviceBuf,
    /// DFlash2 target taps `[max_t, n_taps, H]` bf16.
    pub taps: DeviceBuf,
    pub d_p0: DeviceBuf,
    pub b_pos: DeviceBuf,
    pub b_k_ptrs: DeviceBuf,
    pub b_v_ptrs: DeviceBuf,
    pub bv_slot_pos: DeviceBuf,
    pub bv_slot_k_ptrs: DeviceBuf,
    pub bv_slot_v_ptrs: DeviceBuf,
    pub graphs: std::collections::HashMap<(usize, usize, usize, usize), crate::cuda::CudaGraphExec>,
    pub graphs_batched: std::collections::HashMap<usize, crate::cuda::CudaGraphExec>,
    pub graphs_batched_verify: std::collections::HashMap<(usize, usize, usize), crate::cuda::CudaGraphExec>,
}

fn f32_weight_from_bf16(st: &ShardedSafeTensors, name: &str, one_plus: bool) -> Result<DeviceBuf> {
    let (bytes, meta) = st.get_bytes(name)?;
    let vals: Vec<f32> = match meta.dtype.as_str() {
        "BF16" => bytes.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F32" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        other => bail!("{}: unexpected dtype {}", name, other),
    };
    let vals: Vec<f32> = if one_plus { vals.iter().map(|w| 1.0 + w).collect() } else { vals };
    DeviceBuf::from_slice(&vals)
}

/// Load ModelOpt NVFP4 linears `prefix.weight` (+ `weight_scale`, `weight_scale_2`) and concatenate them along N.
pub fn load_nvfp4_concat(st: &ShardedSafeTensors, prefixes: &[String], swizzle: bool) -> Result<Nvfp4Weight> {
    let mut k = 0usize;
    let mut total_n = 0usize;
    let mut parts = Vec::new();
    for p in prefixes {
        let (wb, wm) = st.get_bytes(&format!("{}.weight", p))?;
        if wm.dtype != "U8" || wm.shape.len() != 2 {
            bail!("{}.weight: expected U8 [N, K/2] NVFP4, got {} {:?}", p, wm.dtype, wm.shape);
        }
        let (sb, sm) = st.get_bytes(&format!("{}.weight_scale", p))?;
        if sm.dtype != "F8_E4M3" {
            bail!("{}.weight_scale: expected F8_E4M3, got {}", p, sm.dtype);
        }
        let s2 = st.read_f32_scalar(&format!("{}.weight_scale_2", p))?;
        let (n, kk) = (wm.shape[0], wm.shape[1] * 2);
        if k == 0 {
            k = kk;
        } else if k != kk {
            bail!("load_nvfp4_concat: K mismatch for {}", p);
        }
        total_n += n;
        parts.push((wb, sb, s2, n));
    }
    let data = DeviceBuf::alloc(total_n * k / 2)?;
    let scale_fp8 = DeviceBuf::alloc(total_n * k / 16)?;
    let mut row_scale = Vec::with_capacity(total_n);
    let (mut off_d, mut off_s) = (0usize, 0usize);
    for (wb, sb, s2, n) in &parts {
        data.copy_from_host_offset(off_d, wb)?;
        scale_fp8.copy_from_host_offset(off_s, sb)?;
        off_d += wb.len();
        off_s += sb.len();
        row_scale.extend(std::iter::repeat(*s2).take(*n));
    }
    let row_scale = DeviceBuf::from_slice(&row_scale)?;
    let scale_fp8_swz = if swizzle {
        let b = DeviceBuf::alloc(swizzled_scale_bytes(total_n, k / 16))?;
        unsafe {
            launch_swizzle_fp8_scales(scale_fp8.as_u8_ptr(), b.as_mut_u8_ptr(), total_n as i32, (k / 16) as i32);
        }
        b
    } else {
        DeviceBuf::alloc(256)?
    };
    Ok(Nvfp4Weight { data, scale_fp8, scale_fp8_swz, row_scale, n: total_n as i32, k: k as i32 })
}

impl MuseModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = MuseConfig::from_model_dir(dir)?;
        let t0 = std::time::Instant::now();
        let st = ShardedSafeTensors::open(dir)?;
        let pre = "model.language_model";
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("{}.layers.{}", pre, l);
            let a = |m: &str| format!("{}.self_attn.{}", p, m);
            let f = |m: &str| format!("{}.mlp.{}", p, m);
            layers.push(MuseLayer {
                qkvg: MuseLinear::new(load_nvfp4_concat(&st, &[a("q_proj"), a("k_proj"), a("v_proj"), a("gate_proj")], false)?, true)?,
                o: MuseLinear::new(load_nvfp4_concat(&st, &[a("o_proj")], false)?, true)?,
                gate_up: MuseLinear::new(load_nvfp4_concat(&st, &[f("gate_proj"), f("up_proj")], true)?, true)?,
                down: MuseLinear::new(load_nvfp4_concat(&st, &[f("down_proj")], true)?, true)?,
                w_in: f32_weight_from_bf16(&st, &format!("{}.input_layernorm.weight", p), true)?,
                w_post_attn: f32_weight_from_bf16(&st, &format!("{}.post_attention_layernorm.weight", p), true)?,
                w_pre_ff: f32_weight_from_bf16(&st, &format!("{}.pre_feedforward_layernorm.weight", p), true)?,
                w_post_ff: f32_weight_from_bf16(&st, &format!("{}.post_feedforward_layernorm.weight", p), true)?,
            });
        }
        let embed = load_nvfp4_concat(&st, &[format!("{}.embed_tokens", pre)], false)?;
        let lm_head = MuseLinear::new(load_nvfp4_concat(&st, &["lm_head".to_string()], false)?, false)?;
        let w_final = f32_weight_from_bf16(&st, &format!("{}.norm.weight", pre), false)?;
        let theta = cfg.rope_theta.iter().cloned().find(|&t| t > 0.0).unwrap_or(500000.0);
        let inv: Vec<f32> = (0..64).map(|i| 1.0f32 / theta.powf((2 * i) as f32 / 128.0)).collect();
        let inv_freq = DeviceBuf::from_slice(&inv)?;
        if cfg.rope_theta.iter().any(|&t| t > 0.0 && t != theta) {
            bail!("Muse: multiple distinct non-zero rope thetas are not supported");
        }
        crate::cuda::sync()?;
        info!(
            "Loaded Muse Glimmer text model: {} layers ({} local SWA-{} + {} global NoPE), H={}, FFN={}, vocab={} in {:.1}s",
            cfg.n_layers,
            cfg.sliding.iter().filter(|&&s| s).count(),
            cfg.window,
            cfg.sliding.iter().filter(|&&s| !s).count(),
            cfg.hidden,
            cfg.inter,
            cfg.vocab,
            t0.elapsed().as_secs_f32()
        );
        Ok(Self { cfg, layers, embed, lm_head, w_final, inv_freq, tap_layers: Vec::new() })
    }

    pub fn alloc_cache(&self, max_ctx: usize) -> Result<MuseCache> {
        let row = self.cfg.kv_dim() * 2;
        let ring_cap = self.cfg.window + MUSE_ROLLBACK_SLACK;
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut cap = Vec::new();
        for l in 0..self.cfg.n_layers {
            let c = if self.cfg.sliding[l] { ring_cap.min(max_ctx) } else { max_ctx };
            k.push(DeviceBuf::alloc(c * row)?);
            v.push(DeviceBuf::alloc(c * row)?);
            cap.push(c);
        }
        Ok(MuseCache { k, v, cap, seq_len: 0, max_ctx, hwm: 0, rollback: if ring_cap >= max_ctx { usize::MAX } else { MUSE_ROLLBACK_SLACK } })
    }

    pub fn alloc_workspace(&self, max_t: usize, n_taps: usize) -> Result<MuseWorkspace> {
        let c = &self.cfg;
        let b = 2usize;
        let split_rows = MUSE_MAX_SPLITS * MUSE_MAX_SPLIT_T * c.nq;
        // linear scratch: NVFP4 activation quant for M=max_t, K up to inter (+ swizzled scales)
        let k_max = c.inter.max(c.hidden);
        let scratch = max_t * k_max / 2 + ((max_t + 127) / 128) * ((k_max / 16 + 3) / 4) * 512 + (1 << 20);
        Ok(MuseWorkspace {
            max_t,
            ids: DeviceBuf::alloc(max_t * 4)?,
            x: DeviceBuf::alloc(max_t * c.hidden * b)?,
            h: DeviceBuf::alloc(max_t * c.hidden * b)?,
            qkvg: DeviceBuf::alloc(max_t * c.qkvg_dim() * b)?,
            q: DeviceBuf::alloc(max_t * c.q_dim() * b)?,
            k_new: DeviceBuf::alloc(max_t * c.kv_dim() * b)?,
            v_new: DeviceBuf::alloc(max_t * c.kv_dim() * b)?,
            attn: DeviceBuf::alloc(max_t * c.q_dim() * b)?,
            o: DeviceBuf::alloc(max_t * c.hidden * b)?,
            gu: DeviceBuf::alloc(max_t * 2 * c.inter * b)?,
            act: DeviceBuf::alloc(max_t * c.inter * b)?,
            part_o: DeviceBuf::alloc(split_rows * 128 * 4)?,
            part_ml: DeviceBuf::alloc(split_rows * 2 * 4)?,
            logits: DeviceBuf::alloc(MUSE_MAX_LOGIT_ROWS * c.vocab * 4)?,
            argmax: DeviceBuf::alloc(MUSE_MAX_LOGIT_ROWS * 4)?,
            topk_ids: DeviceBuf::alloc(MUSE_MAX_LOGIT_ROWS * MUSE_GPU_TOPK_MAX * 4)?,
            topk_vals: DeviceBuf::alloc(MUSE_MAX_LOGIT_ROWS * MUSE_GPU_TOPK_MAX * 4)?,
            topk_cnt: DeviceBuf::alloc(MUSE_MAX_LOGIT_ROWS * 4)?,
            scratch: DeviceBuf::alloc(scratch)?,
            wdeq: DeviceBuf::alloc(c.qkvg_dim().max(c.hidden) * c.hidden.max(c.q_dim()) * b)?,
            taps: DeviceBuf::alloc(max_t.max(1) * n_taps.max(1) * c.hidden * b)?,
            d_p0: DeviceBuf::alloc(16)?,
            b_pos: DeviceBuf::alloc(MUSE_MAX_BATCH * 4)?,
            b_k_ptrs: DeviceBuf::alloc(c.n_layers * MUSE_MAX_BATCH * 8)?,
            b_v_ptrs: DeviceBuf::alloc(c.n_layers * MUSE_MAX_BATCH * 8)?,
            bv_slot_pos: DeviceBuf::alloc(MUSE_MAX_BATCH * 4)?,
            bv_slot_k_ptrs: DeviceBuf::alloc(c.n_layers * MUSE_MAX_BATCH * 8)?,
            bv_slot_v_ptrs: DeviceBuf::alloc(c.n_layers * MUSE_MAX_BATCH * 8)?,
            graphs: std::collections::HashMap::new(),
            graphs_batched: std::collections::HashMap::new(),
            graphs_batched_verify: std::collections::HashMap::new(),
        })
    }

    /// NVFP4 linear `c[m, N] = a[m, K] W^T`. Small m: W4A16 CUDA-core kernels (exact BF16 activations).
    /// Large m: `a4 = true` -> FP4 tensor cores with dynamic NVFP4 activations (MLP, as trained);
    /// `a4 = false` -> dequantized BF16 weight + cuBLAS BF16 GEMM (attention projections, as trained).
    pub fn linear(&self, cublas: &CublasHandle, ws: &MuseWorkspace, m: usize, lin: &MuseLinear, a: *const c_void, c: *mut c_void, a4: bool) -> Result<()> {
        let w = &lin.w;
        if m <= 16 {
            if std::env::var_os("MUSE_LEGACY_SMALLM").is_some() {
                let mut off = 0usize;
                while off < m {
                    let chunk = (m - off).min(8);
                    unsafe {
                        let ap = (a as *const u8).add(off * w.k as usize * 2) as *const c_void;
                        let cp = (c as *mut u8).add(off * w.n as usize * 2) as *mut c_void;
                        launch_nvfp4_gemm_small_m_nt(ap, w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(), cp, chunk as i32, w.n, w.k, 0);
                    }
                    off += chunk;
                }
                return Ok(());
            }
            lin.gemm_small(m, a, c, w.n as usize, false);
            return Ok(());
        }
        if a4 {
            return cublas.linear_nvfp4_nt(m as i32, w, a, c, false, &ws.scratch);
        }
        // Native Blackwell FP8 Tensor Cores for attention projections (qkvg / o) at M > 16:
        // Dequants NVFP4 -> rowwise FP8 (half the bytes of BF16!) and runs 170+ TFLOPS cublaslt_gemm_fp8_nt!
        static USE_ATTN_FP8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_attn_fp8 = *USE_ATTN_FP8.get_or_init(|| std::env::var("MUSE_ATTN_BF16").as_deref() != Ok("1"));
        if use_attn_fp8 && (w.k & 15) == 0 && (w.n & 15) == 0 {
            let w_fp8_bytes = ((w.n as usize) * (w.k as usize) + 255) & !255;
            let w_sc_bytes = ((w.n as usize) * 4 + 255) & !255;
            let a_fp8_bytes = (m * (w.k as usize) + 255) & !255;
            let a_sc_bytes = (m * 4 + 255) & !255;
            if w_fp8_bytes + w_sc_bytes <= ws.wdeq.len_bytes()
                && a_fp8_bytes + a_sc_bytes <= ws.scratch.len_bytes()
            {
                let w_base = ws.wdeq.as_mut_u8_ptr();
                let w_fp8 = w_base;
                let w_sc = unsafe { w_base.add(w_fp8_bytes) as *mut f32 };
                let a_base = ws.scratch.as_mut_u8_ptr();
                let a_fp8 = a_base;
                let a_sc = unsafe { a_base.add(a_fp8_bytes) as *mut f32 };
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
                w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(), ws.wdeq.as_mut_ptr(), w.n, w.k,
            );
        }
        cublas.linear_bf16_nt(m as i32, w.n, w.k, a, ws.wdeq.as_ptr(), c, false)
    }

    /// Run FP8 TC linear when activation `a_fp8`/`a_sc` is ALREADY quantized in `ws.scratch` (fused from previous norm_add_norm_fp8).
    fn linear_prequant_fp8(&self, ws: &MuseWorkspace, m: usize, lin: &MuseLinear, c: *mut c_void) -> bool {
        let w = &lin.w;
        let w_fp8_bytes = ((w.n as usize) * (w.k as usize) + 255) & !255;
        let w_sc_bytes = ((w.n as usize) * 4 + 255) & !255;
        let a_fp8_bytes = (m * (w.k as usize) + 255) & !255;
        let a_sc_bytes = (m * 4 + 255) & !255;
        if w_fp8_bytes + w_sc_bytes > ws.wdeq.len_bytes()
            || a_fp8_bytes + a_sc_bytes > ws.scratch.len_bytes()
        {
            return false;
        }
        let w_base = ws.wdeq.as_mut_u8_ptr();
        let w_fp8 = w_base;
        let w_sc = unsafe { w_base.add(w_fp8_bytes) as *mut f32 };
        let a_base = ws.scratch.as_u8_ptr();
        let a_fp8 = a_base;
        let a_sc = unsafe { a_base.add(a_fp8_bytes) as *const f32 };
        unsafe {
            launch_muse_dequant_nvfp4_to_fp8_rowwise(
                w.data.as_u8_ptr(), w.scale_fp8.as_u8_ptr(), w.row_scale.as_f32_ptr(),
                w_fp8, w_sc, w.n, w.k,
            );
            cublaslt_gemm_fp8_nt(m as i32, w.n, w.k, a_fp8, a_sc, w_fp8, w_sc, c, 0) == 0
        }
    }

    /// Fused post-attn norm + residual add + pre-FF norm + NVFP4 quant + gate_up for M > 16 (zero ws.h DRAM traffic!).
    fn norm_add_norm_and_gate_up(&self, cublas: &CublasHandle, ws: &MuseWorkspace, m: usize, layer: &MuseLayer) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        if m > 16 && (h & 63) == 0 && h <= 8192 && (layer.gate_up.w.n & 15) == 0 {
            let act_fp4_bytes = (m * (h / 2) + 255) & !255;
            let act_sc_bytes = ((m + 127) / 128) * ((h / 16 + 3) / 4) * 512;
            if act_fp4_bytes + act_sc_bytes <= ws.scratch.len_bytes() {
                let base = ws.scratch.as_mut_u8_ptr();
                let act_fp4 = base;
                let act_sc = unsafe { base.add(act_fp4_bytes) };
                unsafe {
                    launch_muse_norm_add_norm_nvfp4(
                        ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_attn.as_f32_ptr(), c.post_eps,
                        layer.w_pre_ff.as_f32_ptr(), c.rms_eps, act_fp4, act_sc, m as i32, h as i32,
                    );
                    if cublaslt_gemm_nvfp4_nt(
                        m as i32, layer.gate_up.w.n, layer.gate_up.w.k,
                        act_fp4, act_sc,
                        layer.gate_up.w.data.as_u8_ptr(), layer.gate_up.w.scale_fp8_swz.as_u8_ptr(),
                        ws.gu.as_mut_ptr(),
                    ) == 0 {
                        launch_scale_rows_bf16(
                            ws.gu.as_mut_ptr(), layer.gate_up.w.row_scale.as_f32_ptr(), std::ptr::null(),
                            m as i32, layer.gate_up.w.n,
                        );
                        return Ok(());
                    }
                }
            }
        }
        unsafe {
            launch_muse_norm_add_norm(
                ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_attn.as_f32_ptr(), c.post_eps,
                layer.w_pre_ff.as_f32_ptr(), c.rms_eps, ws.h.as_mut_ptr(), m as i32, h as i32,
            );
        }
        self.linear(cublas, ws, m, &layer.gate_up, ws.h.as_ptr(), ws.gu.as_mut_ptr(), true)
    }

    /// Fused SwiGLU + NVFP4 activation quantization + down-projection for M > 16 (zero ws.act DRAM traffic!).
    fn silu_mul_and_down(&self, cublas: &CublasHandle, ws: &MuseWorkspace, m: usize, down: &MuseLinear) -> Result<()> {
        let i = self.cfg.inter;
        if m > 16 && (i & 63) == 0 && (down.w.n & 15) == 0 {
            let act_fp4_bytes = (m * (i / 2) + 255) & !255;
            let act_sc_bytes = ((m + 127) / 128) * ((i / 16 + 3) / 4) * 512;
            if act_fp4_bytes + act_sc_bytes <= ws.scratch.len_bytes() {
                let base = ws.scratch.as_mut_u8_ptr();
                let act_fp4 = base;
                let act_sc = unsafe { base.add(act_fp4_bytes) };
                unsafe {
                    launch_muse_silu_mul_nvfp4(ws.gu.as_ptr(), act_fp4, act_sc, m as i32, i as i32);
                    if cublaslt_gemm_nvfp4_nt(
                        m as i32, down.w.n, down.w.k,
                        act_fp4, act_sc,
                        down.w.data.as_u8_ptr(), down.w.scale_fp8_swz.as_u8_ptr(),
                        ws.o.as_mut_ptr(),
                    ) == 0 {
                        launch_scale_rows_bf16(
                            ws.o.as_mut_ptr(), down.w.row_scale.as_f32_ptr(), std::ptr::null(),
                            m as i32, down.w.n,
                        );
                        return Ok(());
                    }
                }
            }
        }
        unsafe {
            launch_muse_silu_mul(ws.gu.as_ptr(), ws.act.as_mut_ptr(), m as i32, i as i32);
        }
        self.linear(cublas, ws, m, down, ws.act.as_ptr(), ws.o.as_mut_ptr(), true)
    }

    /// Split-K factor for attention: depends only on T so decode/verify steps can be CUDA-graphed
    /// (the kernel divides the actual key range at run time; empty splits are skipped in the merge).
    fn attn_splits(&self, t: usize) -> usize {
        if t > MUSE_MAX_SPLIT_T {
            return 1;
        }
        let row_tiles = (t * 16 + 63) / 64;
        let want = (96 + 2 * row_tiles - 1) / (2 * row_tiles);
        want.min(MUSE_MAX_SPLITS).max(1)
    }

    /// Like [`forward`] but replays a per-`(T, logit_rows)` CUDA graph for `T <= 16`.
    pub fn forward_graphed(
        &self,
        cublas: &CublasHandle,
        cache: &mut MuseCache,
        ws: &mut MuseWorkspace,
        ids: &[i32],
        logit_rows: usize,
    ) -> Result<()> {
        let t = ids.len();
        if t > 16 || std::env::var_os("MUSE_NO_GRAPH").is_some() {
            return self.forward(cublas, cache, ws, ids, logit_rows);
        }
        let p0 = cache.seq_len;
        if p0 + t > cache.max_ctx {
            bail!("Muse forward: context overflow ({} + {} > {})", p0, t, cache.max_ctx);
        }
        let id_bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, t * 4) };
        ws.ids.copy_from_host_async(id_bytes)?;
        ws.d_p0.copy_from_host_async(&(p0 as i32).to_le_bytes())?;
        let key = (t, logit_rows, cache.k[0].as_ptr() as usize, self.tap_layers.len());
        if !ws.graphs.contains_key(&key) {
            crate::cuda::sync()?;
            crate::cuda::CudaGraphExec::begin_capture()?;
            let res = self.forward_device_p(cublas, cache, ws, t, p0, ws.d_p0.as_i32_ptr(), logit_rows);
            let g = crate::cuda::CudaGraphExec::end_capture()?;
            res?;
            ws.graphs.insert(key, g);
        }
        ws.graphs[&key].launch()?;
        cache.seq_len = p0 + t;
        cache.hwm = cache.hwm.max(p0 + t);
        Ok(())
    }

    /// Batched decode step for `B` active slots (`1 <= B <= MUSE_MAX_BATCH`), 1 token per slot.
    /// Computes softcapped f32 logits for all `B` slots in `ws.logits[0..B]` and advances each
    /// slot's `seq_len` and `hwm` by 1. Replays a per-`B` CUDA graph unless `MUSE_NO_GRAPH` is set.
    pub fn forward_batched_graphed(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut MuseCache],
        ws: &mut MuseWorkspace,
        ids: &[i32],
    ) -> Result<()> {
        let b = ids.len();
        if b == 0 || b > MUSE_MAX_BATCH || caches.len() != b {
            bail!("Muse forward_batched: invalid batch size B={} (caches={})", b, caches.len());
        }
        let n_layers = self.cfg.n_layers;
        let mut pos_host = [0i32; MUSE_MAX_BATCH];
        for (i, c) in caches.iter().enumerate() {
            if c.seq_len + 1 > c.max_ctx {
                bail!("Muse forward_batched: slot {} context overflow ({} + 1 > {})", i, c.seq_len, c.max_ctx);
            }
            pos_host[i] = c.seq_len as i32;
        }
        let mut k_ptrs_host = vec![0u64; n_layers * b];
        let mut v_ptrs_host = vec![0u64; n_layers * b];
        let mut cap_per_layer = vec![0usize; n_layers];
        for l in 0..n_layers {
            cap_per_layer[l] = caches[0].cap[l];
            for (i, c) in caches.iter().enumerate() {
                debug_assert_eq!(c.cap[l], cap_per_layer[l]);
                k_ptrs_host[l * b + i] = c.k[l].as_ptr() as u64;
                v_ptrs_host[l * b + i] = c.v[l].as_ptr() as u64;
            }
        }
        let id_bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, b * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(pos_host.as_ptr() as *const u8, b * 4) };
        let kp_bytes = unsafe { std::slice::from_raw_parts(k_ptrs_host.as_ptr() as *const u8, k_ptrs_host.len() * 8) };
        let vp_bytes = unsafe { std::slice::from_raw_parts(v_ptrs_host.as_ptr() as *const u8, v_ptrs_host.len() * 8) };
        ws.ids.copy_from_host_async(id_bytes)?;
        ws.b_pos.copy_from_host_async(pos_bytes)?;
        ws.b_k_ptrs.copy_from_host_async(kp_bytes)?;
        ws.b_v_ptrs.copy_from_host_async(vp_bytes)?;

        if std::env::var_os("MUSE_NO_GRAPH").is_some() {
            self.forward_batched_device(cublas, ws, b, &cap_per_layer)?;
        } else {
            if !ws.graphs_batched.contains_key(&b) {
                crate::cuda::sync()?;
                crate::cuda::CudaGraphExec::begin_capture()?;
                let res = self.forward_batched_device(cublas, ws, b, &cap_per_layer);
                let g = crate::cuda::CudaGraphExec::end_capture()?;
                res?;
                ws.graphs_batched.insert(b, g);
            }
            ws.graphs_batched[&b].launch()?;
        }
        for c in caches.iter_mut() {
            c.seq_len += 1;
            c.hwm = c.hwm.max(c.seq_len);
        }
        Ok(())
    }

    fn forward_batched_device(
        &self,
        cublas: &CublasHandle,
        ws: &MuseWorkspace,
        b: usize,
        cap_per_layer: &[usize],
    ) -> Result<()> {
        let c = &self.cfg;
        let bi = b as i32;
        let hi = c.hidden as i32;
        let n_taps = self.tap_layers.len();
        let n_split = ((96 + 2 * b - 1) / (2 * b)).clamp(1, MUSE_MAX_SPLITS);
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        unsafe {
            launch_muse_embed_nvfp4(
                ws.ids.as_i32_ptr(), self.embed.data.as_u8_ptr(), self.embed.scale_fp8.as_u8_ptr(),
                self.embed.row_scale.as_f32_ptr(), std::ptr::null_mut(), ws.x.as_mut_ptr(), bi, hi, c.rms_eps,
            );
            launch_muse_rmsnorm(ws.x.as_ptr(), self.layers[0].w_in.as_f32_ptr(), ws.h.as_mut_ptr(), bi, hi, c.rms_eps);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            self.linear(cublas, ws, b, &layer.qkvg, ws.h.as_ptr(), ws.qkvg.as_mut_ptr(), false)?;
            let window = if c.sliding[l] { c.window } else { 0 };
            let cap = cap_per_layer[l] as i32;
            unsafe {
                let kp = (ws.b_k_ptrs.as_ptr() as *const *const c_void).add(l * b);
                let vp = (ws.b_v_ptrs.as_ptr() as *const *const c_void).add(l * b);
                let kp_mut = (ws.b_k_ptrs.as_ptr() as *const *mut c_void).add(l * b);
                let vp_mut = (ws.b_v_ptrs.as_ptr() as *const *mut c_void).add(l * b);
                launch_muse_qk_prep_batched(
                    ws.qkvg.as_ptr(), c.qkvg_dim() as i32, ws.q.as_mut_ptr(), ws.k_new.as_mut_ptr(), ws.v_new.as_mut_ptr(),
                    kp_mut, vp_mut, cap,
                    bi, c.nq as i32, c.nkv as i32, ws.b_pos.as_i32_ptr(),
                    if c.rope_theta[l] > 0.0 { self.inv_freq.as_f32_ptr() } else { std::ptr::null() },
                    c.qk_scale, c.rms_eps,
                );
                let gate = (ws.qkvg.as_ptr() as *const u8).add((c.q_dim() + 2 * c.kv_dim()) * 2) as *const c_void;
                launch_muse_attn_batched(
                    ws.q.as_ptr(), kp, vp, cap,
                    ws.k_new.as_ptr(), ws.v_new.as_ptr(), bi, ws.b_pos.as_i32_ptr(), window as i32, c.nq as i32, c.nkv as i32,
                    scale, n_split as i32, ws.part_o.as_mut_f32_ptr(), ws.part_ml.as_mut_f32_ptr(),
                    ws.attn.as_mut_ptr(), gate, c.qkvg_dim() as i32,
                );
            }
            self.linear(cublas, ws, b, &layer.o, ws.attn.as_ptr(), ws.o.as_mut_ptr(), false)?;
            unsafe {
                launch_muse_norm_add_norm(
                    ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_attn.as_f32_ptr(), c.post_eps,
                    layer.w_pre_ff.as_f32_ptr(), c.rms_eps, ws.h.as_mut_ptr(), bi, hi,
                );
            }
            self.linear(cublas, ws, b, &layer.gate_up, ws.h.as_ptr(), ws.gu.as_mut_ptr(), true)?;
            unsafe {
                launch_muse_silu_mul(ws.gu.as_ptr(), ws.act.as_mut_ptr(), bi, c.inter as i32);
            }
            self.linear(cublas, ws, b, &layer.down, ws.act.as_ptr(), ws.o.as_mut_ptr(), true)?;
            let next_w = if l + 1 < c.n_layers { self.layers[l + 1].w_in.as_f32_ptr() } else { self.w_final.as_f32_ptr() };
            unsafe {
                launch_muse_norm_add_norm(
                    ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_ff.as_f32_ptr(), c.post_eps,
                    next_w, c.rms_eps, ws.h.as_mut_ptr(), bi, hi,
                );
            }
            if let Some(tap_idx) = self.tap_layers.iter().position(|&x| x == l) {
                unsafe {
                    launch_copy_block_in_tap_bf16(ws.x.as_ptr(), ws.taps.as_mut_ptr(), bi, hi, tap_idx as i32, n_taps as i32);
                }
            }
        }
        self.compute_logits(cublas, ws, b, b)?;
        Ok(())
    }

    /// Batched speculative verify pass for `B` active slots, each with `blk` contiguous tokens
    /// (`total_t = B * blk <= MUSE_MAX_BATCH`). Packed input `ids` has slot `i`'s draft block at
    /// `ids[i * blk .. (i + 1) * blk]`. Computes logits for all `total_t` tokens into `ws.logits`
    /// and captures DFlash2 target taps into `ws.taps[0..total_t]`. Advances each slot's `seq_len`
    /// and `hwm` by `blk` (caller rolls `seq_len` back to `anchor_pos + n_accept`).
    pub fn forward_batched_verify_graphed(
        &self,
        cublas: &CublasHandle,
        caches: &mut [&mut MuseCache],
        ws: &mut MuseWorkspace,
        ids: &[i32],
        b: usize,
        blk: usize,
    ) -> Result<()> {
        let total_t = b * blk;
        if b == 0 || blk == 0 || total_t > MUSE_MAX_BATCH || caches.len() != b || ids.len() != total_t {
            bail!("Muse forward_batched_verify: invalid B={} blk={} (caches={}, ids={})", b, blk, caches.len(), ids.len());
        }
        let cap_per_layer = self.upload_verify_meta(caches, ws, b, blk)?;
        let id_bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, total_t * 4) };
        ws.ids.copy_from_host_async(id_bytes)?;

        let key = (b, blk, self.tap_layers.len());
        if std::env::var_os("MUSE_NO_GRAPH").is_some() {
            self.forward_batched_verify_device(cublas, ws, b, blk, &cap_per_layer)?;
        } else {
            if !ws.graphs_batched_verify.contains_key(&key) {
                crate::cuda::sync()?;
                crate::cuda::CudaGraphExec::begin_capture()?;
                let res = self.forward_batched_verify_device(cublas, ws, b, blk, &cap_per_layer);
                let g = crate::cuda::CudaGraphExec::end_capture()?;
                res?;
                ws.graphs_batched_verify.insert(key, g);
            }
            ws.graphs_batched_verify[&key].launch()?;
        }
        for c in caches.iter_mut() {
            c.seq_len += blk;
            c.hwm = c.hwm.max(c.seq_len);
        }
        Ok(())
    }

    /// Upload per-slot / per-row positions and K/V pointers for a `B x blk` verify group into
    /// `ws.b_pos`, `ws.b_*_ptrs` (per row) and `ws.bv_slot_*` (per slot). Returns the per-layer ring caps.
    fn upload_verify_meta(&self, caches: &[&mut MuseCache], ws: &MuseWorkspace, b: usize, blk: usize) -> Result<Vec<usize>> {
        let total_t = b * blk;
        let n_layers = self.cfg.n_layers;
        let mut slot_pos_host = [0i32; MUSE_MAX_BATCH];
        let mut flat_pos_host = [0i32; MUSE_MAX_BATCH];
        for (i, c) in caches.iter().enumerate() {
            if c.seq_len + blk > c.max_ctx {
                bail!("Muse verify: slot {} context overflow ({} + {} > {})", i, c.seq_len, blk, c.max_ctx);
            }
            slot_pos_host[i] = c.seq_len as i32;
            for j in 0..blk {
                flat_pos_host[i * blk + j] = (c.seq_len + j) as i32;
            }
        }
        let mut slot_k_ptrs = vec![0u64; n_layers * b];
        let mut slot_v_ptrs = vec![0u64; n_layers * b];
        let mut flat_k_ptrs = vec![0u64; n_layers * total_t];
        let mut flat_v_ptrs = vec![0u64; n_layers * total_t];
        let mut cap_per_layer = vec![0usize; n_layers];
        for l in 0..n_layers {
            cap_per_layer[l] = caches[0].cap[l];
            for (i, c) in caches.iter().enumerate() {
                debug_assert_eq!(c.cap[l], cap_per_layer[l]);
                let kp = c.k[l].as_ptr() as u64;
                let vp = c.v[l].as_ptr() as u64;
                slot_k_ptrs[l * b + i] = kp;
                slot_v_ptrs[l * b + i] = vp;
                for j in 0..blk {
                    flat_k_ptrs[l * total_t + i * blk + j] = kp;
                    flat_v_ptrs[l * total_t + i * blk + j] = vp;
                }
            }
        }
        fn bytes<T>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        }
        ws.b_pos.copy_from_host_async(bytes(&flat_pos_host[..total_t]))?;
        ws.b_k_ptrs.copy_from_host_async(bytes(&flat_k_ptrs))?;
        ws.b_v_ptrs.copy_from_host_async(bytes(&flat_v_ptrs))?;
        ws.bv_slot_pos.copy_from_host_async(bytes(&slot_pos_host[..b]))?;
        ws.bv_slot_k_ptrs.copy_from_host_async(bytes(&slot_k_ptrs))?;
        ws.bv_slot_v_ptrs.copy_from_host_async(bytes(&slot_v_ptrs))?;
        Ok(cap_per_layer)
    }

    /// Mixed prefill + speculative-verify pass: one prompt chunk `pf_ids` for `pf_cache` (rows
    /// `0..t_p`) and a `B x blk` verify group for `caches` (rows `t_p..t_p + B*blk`, packed like
    /// [`forward_batched_verify_graphed`]) share every linear layer, so the weights are read once.
    /// Attention runs per segment with the existing kernels.
    ///
    /// Logits: `ws.logits[0]` is the chunk's last row when `pf_logit`, followed by the `B*blk`
    /// verify rows. Taps: `ws.taps[0..t_p]` chunk rows, `ws.taps[t_p..]` verify rows.
    /// Advances `pf_cache` by `t_p` and every verify cache by `blk` (caller rolls verify back).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mixed(
        &self,
        cublas: &CublasHandle,
        pf_cache: &mut MuseCache,
        pf_ids: &[i32],
        pf_logit: bool,
        caches: &mut [&mut MuseCache],
        ws: &mut MuseWorkspace,
        v_ids: &[i32],
        b: usize,
        blk: usize,
    ) -> Result<()> {
        let t_p = pf_ids.len();
        let total_t = b * blk;
        if t_p == 0 || b == 0 || blk == 0 || total_t > MUSE_MAX_BATCH || caches.len() != b || v_ids.len() != total_t {
            bail!("Muse forward_mixed: invalid T_p={} B={} blk={} (caches={}, ids={})", t_p, b, blk, caches.len(), v_ids.len());
        }
        if t_p + total_t > ws.max_t {
            bail!("Muse forward_mixed: {} + {} rows exceed workspace ({})", t_p, total_t, ws.max_t);
        }
        let p0 = pf_cache.seq_len;
        if p0 + t_p > pf_cache.max_ctx {
            bail!("Muse forward_mixed: context overflow ({} + {} > {})", p0, t_p, pf_cache.max_ctx);
        }
        let cap_per_layer = self.upload_verify_meta(caches, ws, b, blk)?;
        let mut ids = Vec::with_capacity(t_p + total_t);
        ids.extend_from_slice(pf_ids);
        ids.extend_from_slice(v_ids);
        let id_bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) };
        ws.ids.copy_from_host_async(id_bytes)?;

        self.forward_mixed_device(cublas, pf_cache, ws, t_p, p0, b, blk, &cap_per_layer, pf_logit)?;

        pf_cache.seq_len = p0 + t_p;
        pf_cache.hwm = pf_cache.hwm.max(p0 + t_p);
        for c in caches.iter_mut() {
            c.seq_len += blk;
            c.hwm = c.hwm.max(c.seq_len);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mixed_device(
        &self,
        cublas: &CublasHandle,
        pf_cache: &MuseCache,
        ws: &MuseWorkspace,
        t_p: usize,
        p0: usize,
        b: usize,
        blk: usize,
        cap_per_layer: &[usize],
        pf_logit: bool,
    ) -> Result<()> {
        let c = &self.cfg;
        let total_t = b * blk;
        let t = t_p + total_t;
        let ti = t as i32;
        let hi = c.hidden as i32;
        let n_taps = self.tap_layers.len();
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let pf_split = self.attn_splits(t_p);
        let row_tiles_per_slot = (blk * (c.nq / c.nkv) + 63) / 64;
        let v_split = ((96 + 2 * b * row_tiles_per_slot - 1) / (2 * b * row_tiles_per_slot)).clamp(1, MUSE_MAX_SPLITS);
        // Byte offsets of the verify rows inside the per-row activation buffers.
        let off_qkvg = t_p * c.qkvg_dim() * 2;
        let off_q = t_p * c.q_dim() * 2;
        let off_kv = t_p * c.kv_dim() * 2;
        let gate_col = (c.q_dim() + 2 * c.kv_dim()) * 2;
        unsafe {
            launch_muse_embed_nvfp4(
                ws.ids.as_i32_ptr(), self.embed.data.as_u8_ptr(), self.embed.scale_fp8.as_u8_ptr(),
                self.embed.row_scale.as_f32_ptr(), std::ptr::null_mut(), ws.x.as_mut_ptr(), ti, hi, c.rms_eps,
            );
            launch_muse_rmsnorm(ws.x.as_ptr(), self.layers[0].w_in.as_f32_ptr(), ws.h.as_mut_ptr(), ti, hi, c.rms_eps);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            self.linear(cublas, ws, t, &layer.qkvg, ws.h.as_ptr(), ws.qkvg.as_mut_ptr(), false)?;
            let window = if c.sliding[l] { c.window } else { 0 };
            let inv_freq = if c.rope_theta[l] > 0.0 { self.inv_freq.as_f32_ptr() } else { std::ptr::null() };
            unsafe {
                let qkvg = ws.qkvg.as_ptr() as *const u8;
                let q = ws.q.as_mut_ptr() as *mut u8;
                let k_new = ws.k_new.as_mut_ptr() as *mut u8;
                let v_new = ws.v_new.as_mut_ptr() as *mut u8;
                let attn = ws.attn.as_mut_ptr() as *mut u8;

                // Segment 1: prompt chunk (contiguous positions p0.. in `pf_cache`).
                let fuse_pf_kv = t_p <= MUSE_FUSED_KV_MAX_T;
                launch_muse_qk_prep(
                    qkvg as *const c_void, c.qkvg_dim() as i32, q as *mut c_void, k_new as *mut c_void, v_new as *mut c_void,
                    if fuse_pf_kv { pf_cache.k[l].as_mut_ptr() } else { std::ptr::null_mut() },
                    if fuse_pf_kv { pf_cache.v[l].as_mut_ptr() } else { std::ptr::null_mut() },
                    pf_cache.cap[l] as i32,
                    t_p as i32, c.nq as i32, c.nkv as i32, p0 as i32, std::ptr::null(), inv_freq, c.qk_scale, c.rms_eps,
                );
                launch_muse_attn(
                    q as *const c_void, pf_cache.k[l].as_ptr(), pf_cache.v[l].as_ptr(), pf_cache.cap[l] as i32,
                    k_new as *const c_void, v_new as *const c_void, t_p as i32, p0 as i32, std::ptr::null(),
                    window as i32, c.nq as i32, c.nkv as i32, scale, pf_split as i32,
                    ws.part_o.as_mut_f32_ptr(), ws.part_ml.as_mut_f32_ptr(),
                    attn as *mut c_void, qkvg.add(gate_col) as *const c_void, c.qkvg_dim() as i32,
                );
                if !fuse_pf_kv {
                    launch_muse_kv_store(
                        k_new as *const c_void, v_new as *const c_void, pf_cache.k[l].as_mut_ptr(), pf_cache.v[l].as_mut_ptr(),
                        t_p as i32, c.kv_dim() as i32, p0 as i32, std::ptr::null(), pf_cache.cap[l] as i32,
                    );
                }

                // Segment 2: B x blk verify rows (per-row positions / cache pointers, blk <= MUSE_FUSED_KV_MAX_T).
                let cap = cap_per_layer[l] as i32;
                let skp = (ws.bv_slot_k_ptrs.as_ptr() as *const *const c_void).add(l * b);
                let svp = (ws.bv_slot_v_ptrs.as_ptr() as *const *const c_void).add(l * b);
                let fkp_mut = (ws.b_k_ptrs.as_ptr() as *const *mut c_void).add(l * total_t);
                let fvp_mut = (ws.b_v_ptrs.as_ptr() as *const *mut c_void).add(l * total_t);
                launch_muse_qk_prep_batched(
                    qkvg.add(off_qkvg) as *const c_void, c.qkvg_dim() as i32,
                    q.add(off_q) as *mut c_void, k_new.add(off_kv) as *mut c_void, v_new.add(off_kv) as *mut c_void,
                    fkp_mut, fvp_mut, cap,
                    total_t as i32, c.nq as i32, c.nkv as i32, ws.b_pos.as_i32_ptr(), inv_freq, c.qk_scale, c.rms_eps,
                );
                launch_muse_attn_batched_blk(
                    q.add(off_q) as *const c_void, skp, svp, cap,
                    k_new.add(off_kv) as *const c_void, v_new.add(off_kv) as *const c_void,
                    b as i32, blk as i32, ws.bv_slot_pos.as_i32_ptr(),
                    window as i32, c.nq as i32, c.nkv as i32, scale, v_split as i32,
                    ws.part_o.as_mut_f32_ptr(), ws.part_ml.as_mut_f32_ptr(),
                    attn.add(off_q) as *mut c_void, qkvg.add(off_qkvg + gate_col) as *const c_void, c.qkvg_dim() as i32,
                );
            }
            self.linear(cublas, ws, t, &layer.o, ws.attn.as_ptr(), ws.o.as_mut_ptr(), false)?;
            self.norm_add_norm_and_gate_up(cublas, ws, t, layer)?;
            self.silu_mul_and_down(cublas, ws, t, &layer.down)?;
            let next_w = if l + 1 < c.n_layers { self.layers[l + 1].w_in.as_f32_ptr() } else { self.w_final.as_f32_ptr() };
            unsafe {
                launch_muse_norm_add_norm(
                    ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_ff.as_f32_ptr(), c.post_eps,
                    next_w, c.rms_eps, ws.h.as_mut_ptr(), ti, hi,
                );
            }
            if let Some(tap_idx) = self.tap_layers.iter().position(|&x| x == l) {
                unsafe {
                    launch_copy_block_in_tap_bf16(ws.x.as_ptr(), ws.taps.as_mut_ptr(), ti, hi, tap_idx as i32, n_taps as i32);
                }
            }
        }
        // The chunk's last row (t_p - 1) directly precedes the verify rows, so "last rows" covers both.
        self.compute_logits(cublas, ws, t, total_t + pf_logit as usize)?;
        Ok(())
    }

    fn forward_batched_verify_device(
        &self,
        cublas: &CublasHandle,
        ws: &MuseWorkspace,
        b: usize,
        blk: usize,
        cap_per_layer: &[usize],
    ) -> Result<()> {
        let c = &self.cfg;
        let total_t = b * blk;
        let ti = total_t as i32;
        let hi = c.hidden as i32;
        let n_taps = self.tap_layers.len();
        let row_tiles_per_slot = (blk * (c.nq / c.nkv) + 63) / 64;
        let n_split = ((96 + 2 * b * row_tiles_per_slot - 1) / (2 * b * row_tiles_per_slot)).clamp(1, MUSE_MAX_SPLITS);
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        unsafe {
            launch_muse_embed_nvfp4(
                ws.ids.as_i32_ptr(), self.embed.data.as_u8_ptr(), self.embed.scale_fp8.as_u8_ptr(),
                self.embed.row_scale.as_f32_ptr(), std::ptr::null_mut(), ws.x.as_mut_ptr(), ti, hi, c.rms_eps,
            );
            launch_muse_rmsnorm(ws.x.as_ptr(), self.layers[0].w_in.as_f32_ptr(), ws.h.as_mut_ptr(), ti, hi, c.rms_eps);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            self.linear(cublas, ws, total_t, &layer.qkvg, ws.h.as_ptr(), ws.qkvg.as_mut_ptr(), false)?;
            let window = if c.sliding[l] { c.window } else { 0 };
            let cap = cap_per_layer[l] as i32;
            unsafe {
                let skp = (ws.bv_slot_k_ptrs.as_ptr() as *const *const c_void).add(l * b);
                let svp = (ws.bv_slot_v_ptrs.as_ptr() as *const *const c_void).add(l * b);
                let fkp_mut = (ws.b_k_ptrs.as_ptr() as *const *mut c_void).add(l * total_t);
                let fvp_mut = (ws.b_v_ptrs.as_ptr() as *const *mut c_void).add(l * total_t);
                launch_muse_qk_prep_batched(
                    ws.qkvg.as_ptr(), c.qkvg_dim() as i32, ws.q.as_mut_ptr(), ws.k_new.as_mut_ptr(), ws.v_new.as_mut_ptr(),
                    fkp_mut, fvp_mut, cap,
                    ti, c.nq as i32, c.nkv as i32, ws.b_pos.as_i32_ptr(),
                    if c.rope_theta[l] > 0.0 { self.inv_freq.as_f32_ptr() } else { std::ptr::null() },
                    c.qk_scale, c.rms_eps,
                );
                let gate = (ws.qkvg.as_ptr() as *const u8).add((c.q_dim() + 2 * c.kv_dim()) * 2) as *const c_void;
                launch_muse_attn_batched_blk(
                    ws.q.as_ptr(), skp, svp, cap,
                    ws.k_new.as_ptr(), ws.v_new.as_ptr(), b as i32, blk as i32, ws.bv_slot_pos.as_i32_ptr(),
                    window as i32, c.nq as i32, c.nkv as i32, scale, n_split as i32,
                    ws.part_o.as_mut_f32_ptr(), ws.part_ml.as_mut_f32_ptr(),
                    ws.attn.as_mut_ptr(), gate, c.qkvg_dim() as i32,
                );
            }
            self.linear(cublas, ws, total_t, &layer.o, ws.attn.as_ptr(), ws.o.as_mut_ptr(), false)?;
            unsafe {
                launch_muse_norm_add_norm(
                    ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_attn.as_f32_ptr(), c.post_eps,
                    layer.w_pre_ff.as_f32_ptr(), c.rms_eps, ws.h.as_mut_ptr(), ti, hi,
                );
            }
            self.linear(cublas, ws, total_t, &layer.gate_up, ws.h.as_ptr(), ws.gu.as_mut_ptr(), true)?;
            unsafe {
                launch_muse_silu_mul(ws.gu.as_ptr(), ws.act.as_mut_ptr(), ti, c.inter as i32);
            }
            self.linear(cublas, ws, total_t, &layer.down, ws.act.as_ptr(), ws.o.as_mut_ptr(), true)?;
            let next_w = if l + 1 < c.n_layers { self.layers[l + 1].w_in.as_f32_ptr() } else { self.w_final.as_f32_ptr() };
            unsafe {
                launch_muse_norm_add_norm(
                    ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_ff.as_f32_ptr(), c.post_eps,
                    next_w, c.rms_eps, ws.h.as_mut_ptr(), ti, hi,
                );
            }
            if let Some(tap_idx) = self.tap_layers.iter().position(|&x| x == l) {
                unsafe {
                    launch_copy_block_in_tap_bf16(ws.x.as_ptr(), ws.taps.as_mut_ptr(), ti, hi, tap_idx as i32, n_taps as i32);
                }
            }
        }
        self.compute_logits(cublas, ws, total_t, total_t)?;
        Ok(())
    }

    /// Run `ids` (positions `cache.seq_len ..`) through the model, appending K/V to the cache.
    /// `logit_rows`: compute softcapped f32 logits for the last `logit_rows` tokens into `ws.logits`.
    pub fn forward(
        &self,
        cublas: &CublasHandle,
        cache: &mut MuseCache,
        ws: &MuseWorkspace,
        ids: &[i32],
        logit_rows: usize,
    ) -> Result<()> {
        let t = ids.len();
        if t == 0 || t > ws.max_t {
            bail!("Muse forward: T={} out of range (max {})", t, ws.max_t);
        }
        let p0 = cache.seq_len;
        if p0 + t > cache.max_ctx {
            bail!("Muse forward: context overflow ({} + {} > {})", p0, t, cache.max_ctx);
        }
        let id_bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, t * 4) };
        ws.ids.copy_from_host_async(id_bytes)?;
        self.forward_device(cublas, cache, ws, t, p0, logit_rows)?;
        cache.seq_len = p0 + t;
        cache.hwm = cache.hwm.max(p0 + t);
        Ok(())
    }

    /// Forward with token ids already in `ws.ids`. Does not advance `cache.seq_len`.
    pub fn forward_device(
        &self,
        cublas: &CublasHandle,
        cache: &MuseCache,
        ws: &MuseWorkspace,
        t: usize,
        p0: usize,
        logit_rows: usize,
    ) -> Result<()> {
        self.forward_device_p(cublas, cache, ws, t, p0, std::ptr::null(), logit_rows)
    }

    /// `d_p0`: optional device pointer holding the start position (CUDA-graph replay); overrides `p0`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_device_p(
        &self,
        cublas: &CublasHandle,
        cache: &MuseCache,
        ws: &MuseWorkspace,
        t: usize,
        p0: usize,
        d_p0: *const i32,
        logit_rows: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let ti = t as i32;
        let hi = c.hidden as i32;
        let n_taps = self.tap_layers.len();
        unsafe {
            launch_muse_embed_nvfp4(
                ws.ids.as_i32_ptr(), self.embed.data.as_u8_ptr(), self.embed.scale_fp8.as_u8_ptr(),
                self.embed.row_scale.as_f32_ptr(), std::ptr::null_mut(), ws.x.as_mut_ptr(), ti, hi, c.rms_eps,
            );
            launch_muse_rmsnorm(ws.x.as_ptr(), self.layers[0].w_in.as_f32_ptr(), ws.h.as_mut_ptr(), ti, hi, c.rms_eps);
        }
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let profile = d_p0.is_null() && std::env::var_os("MUSE_PROFILE").is_some();
        let (mut t_qkvg, mut t_attn, mut t_o, t_norm1, mut t_gu, t_act, mut t_dn, mut t_norm2) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mark = |on: bool| -> Option<std::time::Instant> {
            if on { let _ = crate::cuda::sync(); Some(std::time::Instant::now()) } else { None }
        };
        let add_ms = |acc: &mut f64, s: Option<std::time::Instant>| {
            if let Some(t0) = s { let _ = crate::cuda::sync(); *acc += t0.elapsed().as_secs_f64() * 1e3; }
        };
        let fuse_fp8_qkvg = t > 16
            && (c.hidden & 7) == 0
            && (c.hidden >> 3) <= 1024
            && std::env::var("MUSE_ATTN_BF16").as_deref() != Ok("1");
        let a_fp8_bytes = (t * c.hidden + 255) & !255;
        let a_sc_bytes = (t * 4 + 255) & !255;
        let can_fuse_fp8_qkvg = fuse_fp8_qkvg && (a_fp8_bytes + a_sc_bytes <= ws.scratch.len_bytes());
        let mut h_prequant_fp8 = false;
        for (l, layer) in self.layers.iter().enumerate() {
            let s0 = mark(profile);
            if h_prequant_fp8 {
                if !self.linear_prequant_fp8(ws, t, &layer.qkvg, ws.qkvg.as_mut_ptr()) {
                    self.linear(cublas, ws, t, &layer.qkvg, ws.h.as_ptr(), ws.qkvg.as_mut_ptr(), false)?;
                }
                h_prequant_fp8 = false;
            } else {
                self.linear(cublas, ws, t, &layer.qkvg, ws.h.as_ptr(), ws.qkvg.as_mut_ptr(), false)?;
            }
            add_ms(&mut t_qkvg, s0);
            let s1 = mark(profile);
            let window = if c.sliding[l] { c.window } else { 0 };
            let n_split = self.attn_splits(t);
            let fuse_kv = t <= MUSE_FUSED_KV_MAX_T;
            unsafe {
                launch_muse_qk_prep(
                    ws.qkvg.as_ptr(), c.qkvg_dim() as i32, ws.q.as_mut_ptr(), ws.k_new.as_mut_ptr(), ws.v_new.as_mut_ptr(),
                    if fuse_kv { cache.k[l].as_mut_ptr() } else { std::ptr::null_mut() },
                    if fuse_kv { cache.v[l].as_mut_ptr() } else { std::ptr::null_mut() },
                    cache.cap[l] as i32,
                    ti, c.nq as i32, c.nkv as i32, p0 as i32, d_p0,
                    if c.rope_theta[l] > 0.0 { self.inv_freq.as_f32_ptr() } else { std::ptr::null() },
                    c.qk_scale, c.rms_eps,
                );
                let gate = (ws.qkvg.as_ptr() as *const u8).add((c.q_dim() + 2 * c.kv_dim()) * 2) as *const c_void;
                launch_muse_attn(
                    ws.q.as_ptr(), cache.k[l].as_ptr(), cache.v[l].as_ptr(), cache.cap[l] as i32,
                    ws.k_new.as_ptr(), ws.v_new.as_ptr(), ti, p0 as i32, d_p0, window as i32, c.nq as i32, c.nkv as i32,
                    scale, n_split as i32, ws.part_o.as_mut_f32_ptr(), ws.part_ml.as_mut_f32_ptr(),
                    ws.attn.as_mut_ptr(), gate, c.qkvg_dim() as i32,
                );
                if !fuse_kv {
                    launch_muse_kv_store(
                        ws.k_new.as_ptr(), ws.v_new.as_ptr(), cache.k[l].as_mut_ptr(), cache.v[l].as_mut_ptr(),
                        ti, c.kv_dim() as i32, p0 as i32, d_p0, cache.cap[l] as i32,
                    );
                }
            }
            add_ms(&mut t_attn, s1);
            let s2 = mark(profile);
            self.linear(cublas, ws, t, &layer.o, ws.attn.as_ptr(), ws.o.as_mut_ptr(), false)?;
            add_ms(&mut t_o, s2);
            let s3 = mark(profile);
            self.norm_add_norm_and_gate_up(cublas, ws, t, layer)?;
            add_ms(&mut t_gu, s3);
            let s5 = mark(profile);
            self.silu_mul_and_down(cublas, ws, t, &layer.down)?;
            add_ms(&mut t_dn, s5);
            let s7 = mark(profile);
            let next_w = if l + 1 < c.n_layers { self.layers[l + 1].w_in.as_f32_ptr() } else { self.w_final.as_f32_ptr() };
            if can_fuse_fp8_qkvg && l + 1 < c.n_layers {
                let a_base = ws.scratch.as_mut_u8_ptr();
                let a_fp8 = a_base;
                let a_sc = unsafe { a_base.add(a_fp8_bytes) as *mut f32 };
                unsafe {
                    launch_muse_norm_add_norm_fp8(
                        ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_ff.as_f32_ptr(), c.post_eps,
                        next_w, c.rms_eps, a_fp8, a_sc, ti, hi,
                    );
                }
                h_prequant_fp8 = true;
            } else {
                unsafe {
                    launch_muse_norm_add_norm(
                        ws.x.as_mut_ptr(), ws.o.as_ptr(), layer.w_post_ff.as_f32_ptr(), c.post_eps,
                        next_w, c.rms_eps, ws.h.as_mut_ptr(), ti, hi,
                    );
                }
            }
            add_ms(&mut t_norm2, s7);
            if let Some(tap_idx) = self.tap_layers.iter().position(|&x| x == l) {
                unsafe {
                    launch_copy_block_in_tap_bf16(ws.x.as_ptr(), ws.taps.as_mut_ptr(), ti, hi, tap_idx as i32, n_taps as i32);
                }
            }
        }
        let s_lm = mark(profile);
        if logit_rows > 0 {
            self.compute_logits(cublas, ws, t, logit_rows)?;
        }
        let mut t_lm = 0.0f64;
        add_ms(&mut t_lm, s_lm);
        if profile {
            let tot = t_qkvg + t_attn + t_o + t_norm1 + t_gu + t_act + t_dn + t_norm2 + t_lm;
            eprintln!(
                "[MUSE_PROFILE T={}] total={:.2}ms | qkvg={:.2} attn={:.2} o={:.2} norm1={:.2} gu={:.2} act={:.2} dn={:.2} norm2={:.2} lm={:.2}",
                t, tot, t_qkvg, t_attn, t_o, t_norm1, t_gu, t_act, t_dn, t_norm2, t_lm
            );
        }
        Ok(())
    }

    /// lm_head + softcap on the last `rows` of `ws.h` (already final-normed) -> `ws.logits[0..rows]`.
    pub fn compute_logits(&self, cublas: &CublasHandle, ws: &MuseWorkspace, t: usize, rows: usize) -> Result<()> {
        let c = &self.cfg;
        let rows = rows.min(t).min(MUSE_MAX_LOGIT_ROWS);
        let first = t - rows;
        let mut off = 0usize;
        let _ = cublas;
        while off < rows {
            let chunk = (rows - off).min(16);
            let a = unsafe { (ws.h.as_ptr() as *const u8).add((first + off) * c.hidden * 2) as *const c_void };
            let out = unsafe { (ws.logits.as_mut_ptr() as *mut f32).add(off * c.vocab) as *mut c_void };
            unsafe {
                launch_muse_nvfp4_mma_gemm_softcap(
                    a, chunk as i32, self.lm_head.w.k,
                    self.lm_head.wm.as_u8_ptr(), self.lm_head.sm.as_u8_ptr(),
                    self.lm_head.w.row_scale.as_f32_ptr(),
                    out, c.vocab as i32, self.lm_head.w.n, self.lm_head.w.k,
                    c.out_mult, c.softcap,
                );
            }
            off += chunk;
        }
        Ok(())
    }

    /// Greedy argmax over the first `rows` logit rows.
    pub fn argmax_rows(&self, ws: &MuseWorkspace, rows: usize) -> Result<Vec<i32>> {
        unsafe {
            launch_argmax_batched_f32(ws.logits.as_f32_ptr(), ws.argmax.as_mut_i32_ptr(), rows as i32, self.cfg.vocab as i32);
        }
        let mut out = vec![0i32; rows];
        ws.argmax.copy_to_host_slice(&mut out)?;
        Ok(out)
    }

    /// Exact GPU Top-K (`1 <= k <= MUSE_GPU_TOPK_MAX`) over the first `rows` logit rows.
    /// Returns `(ids[rows*k], vals[rows*k], cnt[rows])` sorted descending per row; ignores non-finite logits.
    pub fn topk_rows(&self, ws: &MuseWorkspace, rows: usize, k: usize) -> Result<(Vec<i32>, Vec<f32>, Vec<i32>)> {
        let k = k.clamp(1, MUSE_GPU_TOPK_MAX);
        unsafe {
            launch_muse_topk_f32(
                ws.logits.as_f32_ptr(),
                ws.topk_ids.as_mut_i32_ptr(),
                ws.topk_vals.as_mut_f32_ptr(),
                ws.topk_cnt.as_mut_i32_ptr(),
                rows as i32,
                self.cfg.vocab as i32,
                k as i32,
            );
        }
        let mut ids = vec![0i32; rows * k];
        let mut vals = vec![0.0f32; rows * k];
        let mut cnt = vec![0i32; rows];
        ws.topk_ids.copy_to_host_slice(&mut ids)?;
        ws.topk_vals.copy_to_host_slice(&mut vals)?;
        ws.topk_cnt.copy_to_host_slice(&mut cnt)?;
        Ok((ids, vals, cnt))
    }
}
