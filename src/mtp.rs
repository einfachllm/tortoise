use anyhow::Result;
use std::ffi::c_void;
use std::path::Path;
use tracing::info;

use crate::config::ModelConfig;
use crate::cuda::*;
use crate::arch::{EngineModel, RMS_EPS, ROPE_THETA};
use crate::safetensors::ShardedSafeTensors;

pub struct MtpHcWeights {
    pub hc_norm: DeviceBuf,              // [hc_dim] bf16
    pub mix_down: DeviceBuf,             // [hc_lowrank, hc_dim] bf16
    pub mix_up: DeviceBuf,               // [hc_dim, hc_lowrank] bf16
    pub block_inject: Option<DeviceBuf>, // [hc_count, hc_dim] bf16
}

pub enum MtpExperts {
    /// Packed BF16 routed experts (Qwen4-35B-A3B).
    Bf16 {
        gate_up: DeviceBuf, // [E, 2*moe_inter, H] bf16
        down: DeviceBuf,    // [E, H, moe_inter] bf16
    },
    /// Block-128x128 FP8 E4M3 routed experts (Qwen3.8-Flash-Next).
    Fp8Block128 {
        w_gate_up: DeviceBuf, // [E, 2*moe_inter, H] u8 (fp8 e4m3)
        s_gate_up: DeviceBuf, // [E, 2*(moe_inter/128), H/128] bf16
        w_down: DeviceBuf,    // [E, H, moe_inter] u8 (fp8 e4m3)
        s_down: DeviceBuf,    // [E, H/128, moe_inter/128] bf16
    },
}

pub struct MtpModel {
    pub config: ModelConfig,
    pub pre_fc_norm_embedding: DeviceBuf, // [H] bf16
    pub pre_fc_norm_hidden: DeviceBuf,    // [hc_dim] bf16
    pub fc_embedding: DeviceBuf,          // [H, H] bf16
    pub fc_hidden: DeviceBuf,             // [H, H] bf16

    pub attn_hc: MtpHcWeights,
    pub q_proj: DeviceBuf,  // [2*qsa_q_dim, H] bf16
    pub k_proj: DeviceBuf,  // [qsa_kv_dim, H] bf16
    pub v_proj: DeviceBuf,  // [qsa_kv_dim, H] bf16
    pub o_proj: DeviceBuf,  // [H, qsa_q_dim] bf16
    pub q_norm: DeviceBuf,  // [qsa_head_dim] bf16
    pub k_norm: DeviceBuf,  // [qsa_head_dim] bf16

    pub mlp_hc: MtpHcWeights,
    pub router_w: DeviceBuf,          // [E, H] bf16
    pub experts: MtpExperts,
    pub shared_gate: DeviceBuf,       // [shared_inter, H] bf16
    pub shared_up: DeviceBuf,         // [shared_inter, H] bf16
    pub shared_down: DeviceBuf,       // [H, shared_inter] bf16
    pub shared_gate_proj: DeviceBuf,  // [1, H] bf16

    pub final_hc: MtpHcWeights,
}

pub struct MtpCache {
    pub qsa_kv_dim: usize,
    pub qsa_kv_heads: usize,
    pub hc_dim: usize,
    pub k_cache: DeviceBuf, // [max_ctx, qsa_kv_heads, qsa_head_dim] fp8
    pub v_cache: DeviceBuf,
    pub k_scale: DeviceBuf, // [max_ctx, qsa_kv_heads] f32
    pub v_scale: DeviceBuf,
    pub pending_hyper: DeviceBuf, // [1, hc_dim] bf16
    pub seq_len: usize,
}

pub struct MtpSnapshot {
    pub k_cache: Vec<u8>,
    pub v_cache: Vec<u8>,
    pub k_scale: Vec<u8>,
    pub v_scale: Vec<u8>,
    pub pending_hyper: Vec<u8>,
    pub seq_len: usize,
}

impl MtpCache {
    pub fn new(cfg: &ModelConfig, max_ctx: usize) -> Result<Self> {
        let qsa_kv_dim = cfg.qsa_kv_dim();
        let qsa_kv_heads = cfg.qsa_kv_heads;
        let hc_dim = cfg.hc_dim();
        Ok(Self {
            qsa_kv_dim,
            qsa_kv_heads,
            hc_dim,
            k_cache: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_dim)?,
            v_cache: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_dim)?,
            k_scale: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_heads * 4)?,
            v_scale: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_heads * 4)?,
            pending_hyper: DeviceBuf::alloc_zeroed(hc_dim * 2)?,
            seq_len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn snapshot(&self) -> Result<MtpSnapshot> {
        let n = self.seq_len;
        let kv_bytes = n * self.qsa_kv_dim;
        let sc_bytes = n * self.qsa_kv_heads * 4;
        let mut k_cache = vec![0u8; kv_bytes];
        let mut v_cache = vec![0u8; kv_bytes];
        let mut k_scale = vec![0u8; sc_bytes];
        let mut v_scale = vec![0u8; sc_bytes];
        let mut pending_hyper = vec![0u8; self.hc_dim * 2];
        if n > 0 {
            self.k_cache.copy_to_host(&mut k_cache)?;
            self.v_cache.copy_to_host(&mut v_cache)?;
            self.k_scale.copy_to_host(&mut k_scale)?;
            self.v_scale.copy_to_host(&mut v_scale)?;
        }
        self.pending_hyper.copy_to_host(&mut pending_hyper)?;
        Ok(MtpSnapshot { k_cache, v_cache, k_scale, v_scale, pending_hyper, seq_len: n })
    }

    pub fn restore(&mut self, snap: &MtpSnapshot) -> Result<()> {
        self.seq_len = snap.seq_len;
        if snap.seq_len > 0 {
            self.k_cache.copy_from_host_async(&snap.k_cache)?;
            self.v_cache.copy_from_host_async(&snap.v_cache)?;
            self.k_scale.copy_from_host_async(&snap.k_scale)?;
            self.v_scale.copy_from_host_async(&snap.v_scale)?;
        }
        self.pending_hyper.copy_from_host_async(&snap.pending_hyper)?;
        Ok(())
    }
}

pub struct MtpWorkspace {
    pub tok_ids: DeviceBuf,       // [max_t] i32
    pub emb: DeviceBuf,           // [max_t, H] bf16
    pub emb_norm: DeviceBuf,      // [max_t, H] bf16
    pub emb_proj: DeviceBuf,      // [max_t, H] bf16
    pub hid_norm: DeviceBuf,      // [max_t, hc_dim] bf16
    pub hid_proj: DeviceBuf,      // [max_t, hc_dim] bf16
    pub hyper: DeviceBuf,         // [max_t, hc_dim] bf16
    pub hyper_norm: DeviceBuf,    // [max_t, hc_dim] bf16
    pub hc_mid: DeviceBuf,        // [max_t, hc_lowrank] bf16
    pub hc_mix_pre: DeviceBuf,    // [max_t, hc_dim] bf16
    pub hc_inj_pre: DeviceBuf,    // [max_t, hc_count] bf16
    pub block_in: DeviceBuf,      // [max_t, H] bf16
    pub block_out: DeviceBuf,     // [max_t, H] bf16
    pub qkv_buf: DeviceBuf,       // [max_t, 2*qsa_q_dim] bf16
    pub k_buf: DeviceBuf,         // [max_t, qsa_kv_dim] bf16
    pub v_buf: DeviceBuf,         // [max_t, qsa_kv_dim] bf16
    pub q_buf: DeviceBuf,         // [max_t, qsa_q_dim] bf16
    pub q_gate: DeviceBuf,        // [max_t, qsa_q_dim] bf16
    pub attn_out: DeviceBuf,      // [max_t, qsa_q_dim] bf16
    pub router_logits: DeviceBuf, // [max_t, num_experts] f32
    pub topk_idx: DeviceBuf,      // [max_t, top_k] i32
    pub topk_w: DeviceBuf,        // [max_t, top_k] f32
    pub moe_inter: DeviceBuf,     // [max_t * top_k, moe_inter] bf16
    pub shared_g: DeviceBuf,      // [max_t, shared_inter] bf16
    pub shared_u: DeviceBuf,      // [max_t, shared_inter] bf16
    pub shared_out: DeviceBuf,    // [max_t, H] bf16
    pub shared_logit: DeviceBuf,  // [max_t] bf16
    pub last_hyper: DeviceBuf,    // [1, hc_dim] bf16 (saved for MTP=2 chaining)
    pub logits: DeviceBuf,        // [vocab_size] f32
    pub argmax_dev: DeviceBuf,    // [1] i32
}

impl MtpWorkspace {
    pub fn new(cfg: &ModelConfig, max_t: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc_dim = cfg.hc_dim();
        let hc_lowrank = cfg.hc_lowrank;
        let hc_count = cfg.hc_count;
        let qsa_q_dim = cfg.qsa_q_dim();
        let qsa_kv_dim = cfg.qsa_kv_dim();
        Ok(Self {
            tok_ids: DeviceBuf::alloc(max_t * 4)?,
            emb: DeviceBuf::alloc(max_t * h * 2)?,
            emb_norm: DeviceBuf::alloc(max_t * h * 2)?,
            emb_proj: DeviceBuf::alloc(max_t * h * 2)?,
            hid_norm: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hid_proj: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hyper: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hyper_norm: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hc_mid: DeviceBuf::alloc(max_t * hc_lowrank * 2)?,
            hc_mix_pre: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hc_inj_pre: DeviceBuf::alloc(max_t * hc_count * 2)?,
            block_in: DeviceBuf::alloc(max_t * h * 2)?,
            block_out: DeviceBuf::alloc(max_t * h * 2)?,
            qkv_buf: DeviceBuf::alloc(max_t * (2 * qsa_q_dim) * 2)?,
            k_buf: DeviceBuf::alloc(max_t * qsa_kv_dim * 2)?,
            v_buf: DeviceBuf::alloc(max_t * qsa_kv_dim * 2)?,
            q_buf: DeviceBuf::alloc(max_t * qsa_q_dim * 2)?,
            q_gate: DeviceBuf::alloc(max_t * qsa_q_dim * 2)?,
            attn_out: DeviceBuf::alloc(max_t * qsa_q_dim * 2)?,
            router_logits: DeviceBuf::alloc(max_t * cfg.num_experts * 4)?,
            topk_idx: DeviceBuf::alloc(max_t * cfg.top_k * 4)?,
            topk_w: DeviceBuf::alloc(max_t * cfg.top_k * 4)?,
            moe_inter: DeviceBuf::alloc(max_t * cfg.top_k * cfg.moe_inter * 2)?,
            shared_g: DeviceBuf::alloc(max_t * cfg.shared_inter * 2)?,
            shared_u: DeviceBuf::alloc(max_t * cfg.shared_inter * 2)?,
            shared_out: DeviceBuf::alloc(max_t * h * 2)?,
            shared_logit: DeviceBuf::alloc(max_t * 2)?,
            last_hyper: DeviceBuf::alloc(hc_dim * 2)?,
            logits: DeviceBuf::alloc(cfg.vocab_size * 4)?,
            argmax_dev: DeviceBuf::alloc(4)?,
        })
    }
}

impl MtpModel {
    pub fn load(model_dir: &Path, cfg: &ModelConfig) -> Result<Self> {
        info!(
            "Loading native {} MTP layer from {:?} (H={}, experts={}, top_k={})",
            cfg.model_type, model_dir, cfg.hidden_size, cfg.num_experts, cfg.top_k
        );
        let st = ShardedSafeTensors::open(model_dir)?;
        let up = |name: &str| -> Result<DeviceBuf> {
            DeviceBuf::from_bytes(st.get_bytes(name)?.0)
        };
        let load_hc = |prefix: &str, has_inj: bool| -> Result<MtpHcWeights> {
            Ok(MtpHcWeights {
                hc_norm: up(&format!("{}.hc_norm.weight", prefix))?,
                mix_down: up(&format!("{}.input_mix_weight_down.weight", prefix))?,
                mix_up: up(&format!("{}.input_mix_weight_up.weight", prefix))?,
                block_inject: if has_inj {
                    Some(up(&format!("{}.block_inject_weight.weight", prefix))?)
                } else {
                    None
                },
            })
        };

        let p = "mtp.layers.0";
        let experts = if st.get_bytes(&format!("{}.mlp.experts.gate_up_proj", p)).is_ok() {
            MtpExperts::Bf16 {
                gate_up: up(&format!("{}.mlp.experts.gate_up_proj", p))?,
                down: up(&format!("{}.mlp.experts.down_proj", p))?,
            }
        } else {
            // Pack per-expert FP8 E4M3 weights + block-128x128 BF16 scales (Qwen3.8-Flash-Next)
            let num_e = cfg.num_experts;
            let h = cfg.hidden_size;
            let inter = cfg.moe_inter;
            let gw_bytes = inter * h;
            let gs_bytes = (inter / 128) * (h / 128) * 2;
            let dw_bytes = h * inter;
            let ds_bytes = (h / 128) * (inter / 128) * 2;

            let w_gate_up = DeviceBuf::alloc(num_e * 2 * gw_bytes)?;
            let s_gate_up = DeviceBuf::alloc(num_e * 2 * gs_bytes)?;
            let w_down = DeviceBuf::alloc(num_e * dw_bytes)?;
            let s_down = DeviceBuf::alloc(num_e * ds_bytes)?;

            let mut host_w_gu = vec![0u8; num_e * 2 * gw_bytes];
            let mut host_s_gu = vec![0u8; num_e * 2 * gs_bytes];
            let mut host_w_dn = vec![0u8; num_e * dw_bytes];
            let mut host_s_dn = vec![0u8; num_e * ds_bytes];

            let load_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(12))
                .unwrap_or(8)
                .max(1);
            let chunk_e = (num_e + load_threads - 1) / load_threads;
            let st_ref = &st;
            let mut w_gu_chunks = host_w_gu.chunks_mut(chunk_e * 2 * gw_bytes);
            let mut s_gu_chunks = host_s_gu.chunks_mut(chunk_e * 2 * gs_bytes);
            let mut w_dn_chunks = host_w_dn.chunks_mut(chunk_e * dw_bytes);
            let mut s_dn_chunks = host_s_dn.chunks_mut(chunk_e * ds_bytes);

            let pack_res: Result<()> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut e_start = 0usize;
                while let (Some(w_gu_c), Some(s_gu_c), Some(w_dn_c), Some(s_dn_c)) = (
                    w_gu_chunks.next(), s_gu_chunks.next(), w_dn_chunks.next(), s_dn_chunks.next(),
                ) {
                    let e0 = e_start;
                    let count = w_dn_c.len() / dw_bytes;
                    e_start += count;
                    handles.push(scope.spawn(move || -> Result<()> {
                        for local_e in 0..count {
                            let e = e0 + local_e;
                            let ep = format!("{}.mlp.experts.{}", p, e);
                            let (gw, _) = st_ref.get_bytes(&format!("{}.gate_proj.weight", ep))?;
                            let (gs, _) = st_ref.get_bytes(&format!("{}.gate_proj.weight_scale_inv", ep))?;
                            let (uw, _) = st_ref.get_bytes(&format!("{}.up_proj.weight", ep))?;
                            let (us, _) = st_ref.get_bytes(&format!("{}.up_proj.weight_scale_inv", ep))?;
                            let (dw, _) = st_ref.get_bytes(&format!("{}.down_proj.weight", ep))?;
                            let (ds, _) = st_ref.get_bytes(&format!("{}.down_proj.weight_scale_inv", ep))?;

                            w_gu_c[(2 * local_e) * gw_bytes..(2 * local_e + 1) * gw_bytes].copy_from_slice(gw);
                            w_gu_c[(2 * local_e + 1) * gw_bytes..(2 * local_e + 2) * gw_bytes].copy_from_slice(uw);
                            s_gu_c[(2 * local_e) * gs_bytes..(2 * local_e + 1) * gs_bytes].copy_from_slice(gs);
                            s_gu_c[(2 * local_e + 1) * gs_bytes..(2 * local_e + 2) * gs_bytes].copy_from_slice(us);
                            w_dn_c[local_e * dw_bytes..(local_e + 1) * dw_bytes].copy_from_slice(dw);
                            s_dn_c[local_e * ds_bytes..(local_e + 1) * ds_bytes].copy_from_slice(ds);
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| anyhow::anyhow!("MTP expert loader thread panicked"))??;
                }
                Ok(())
            });
            pack_res?;

            w_gate_up.copy_from_host(&host_w_gu)?;
            s_gate_up.copy_from_host(&host_s_gu)?;
            w_down.copy_from_host(&host_w_dn)?;
            s_down.copy_from_host(&host_s_dn)?;
            MtpExperts::Fp8Block128 { w_gate_up, s_gate_up, w_down, s_down }
        };

        let m = Self {
            config: cfg.clone(),
            pre_fc_norm_embedding: up("mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: up("mtp.pre_fc_norm_hidden.weight")?,
            fc_embedding: up("mtp.fc_embedding.weight")?,
            fc_hidden: up("mtp.fc_hidden.weight")?,
            attn_hc: load_hc(&format!("{}.attn_hyper_connection", p), true)?,
            q_proj: up(&format!("{}.self_attn.q_proj.weight", p))?,
            k_proj: up(&format!("{}.self_attn.k_proj.weight", p))?,
            v_proj: up(&format!("{}.self_attn.v_proj.weight", p))?,
            o_proj: up(&format!("{}.self_attn.o_proj.weight", p))?,
            q_norm: up(&format!("{}.self_attn.q_norm.weight", p))?,
            k_norm: up(&format!("{}.self_attn.k_norm.weight", p))?,
            mlp_hc: load_hc(&format!("{}.mlp_hyper_connection", p), true)?,
            router_w: up(&format!("{}.mlp.gate.weight", p))?,
            experts,
            shared_gate: up(&format!("{}.mlp.shared_expert.gate_proj.weight", p))?,
            shared_up: up(&format!("{}.mlp.shared_expert.up_proj.weight", p))?,
            shared_down: up(&format!("{}.mlp.shared_expert.down_proj.weight", p))?,
            shared_gate_proj: up(&format!("{}.mlp.shared_expert_gate.weight", p))?,
            final_hc: load_hc("mtp.hyper_connection_mixer", false)?,
        };
        sync()?;
        let kind = match m.experts {
            MtpExperts::Bf16 { .. } => "BF16",
            MtpExperts::Fp8Block128 { .. } => "FP8-blk128",
        };
        info!("Loaded native {} {} MTP layer successfully", cfg.model_type, kind);
        Ok(m)
    }

    fn run_hc_pre(&self, cublas: &CublasHandle, ws: &MtpWorkspace, hc: &MtpHcWeights, t: usize) -> Result<()> {
        let ti = t as i32;
        let h = self.config.hidden_size;
        let hc_dim = self.config.hc_dim();
        let hc_lowrank = self.config.hc_lowrank;
        let hc_count = self.config.hc_count;
        unsafe {
            launch_group_rmsnorm_1pw_bf16(
                ws.hyper.as_ptr(), hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                ti, hc_dim as i32, h as i32, RMS_EPS,
            );
        }
        cublas.linear_bf16_nt(ti, hc_lowrank as i32, hc_dim as i32, ws.hyper_norm.as_ptr(), hc.mix_down.as_ptr(), ws.hc_mid.as_mut_ptr(), false)?;
        unsafe {
            launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (t * hc_lowrank) as i32, 0.25);
        }
        cublas.linear_bf16_nt(ti, hc_dim as i32, hc_lowrank as i32, ws.hc_mid.as_ptr(), hc.mix_up.as_ptr(), ws.hc_mix_pre.as_mut_ptr(), false)?;
        unsafe {
            launch_hc_mix_streams_bf16(ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(), ws.block_in.as_mut_ptr(), ti, h as i32);
        }
        if let Some(ref inj_w) = hc.block_inject {
            cublas.linear_bf16_nt(ti, hc_count as i32, hc_dim as i32, ws.hyper_norm.as_ptr(), inj_w.as_ptr(), ws.hc_inj_pre.as_mut_ptr(), false)?;
        }
        Ok(())
    }

    /// Run MTP layer on `t` pairs `(target_hyper_ptr[0..t], tokens[0..t])` at `start_pos`.
    /// Saves last row's output `hyper` into `ws.last_hyper`.
    /// If `predict_next`, projects last row through `target.lm_head` and returns greedy argmax token.
    pub fn forward(
        &self,
        target: &EngineModel,
        target_deq_scratch: &DeviceBuf,
        ws: &MtpWorkspace,
        cache: &mut MtpCache,
        target_hyper_ptr: *const c_void,
        tokens: &[i32],
        start_pos: usize,
        predict_next: bool,
    ) -> Result<Option<i32>> {
        let t = tokens.len();
        if t == 0 { return Ok(None); }
        let ti = t as i32;
        let h = self.config.hidden_size;
        let hc_dim = self.config.hc_dim();
        let hc_count = self.config.hc_count;
        let qsa_q_heads = self.config.qsa_q_heads;
        let qsa_head_dim = self.config.qsa_head_dim;
        let qsa_q_dim = self.config.qsa_q_dim();
        let qsa_kv_dim = self.config.qsa_kv_dim();
        let num_experts = self.config.num_experts;
        let top_k = self.config.top_k;
        let moe_inter = self.config.moe_inter;
        let shared_inter = self.config.shared_inter;
        let vocab_size = self.config.vocab_size;

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, t * 4) };
        ws.tok_ids.copy_from_host_async(tok_bytes)?;

        unsafe {
            launch_embed_lookup_bf16(ws.tok_ids.as_i32_ptr(), target.embed_weight().as_ptr(), ws.emb.as_mut_ptr(), ti, h as i32);
            launch_group_rmsnorm_1pw_bf16(ws.emb.as_ptr(), self.pre_fc_norm_embedding.as_ptr(), ws.emb_norm.as_mut_ptr(), ti, h as i32, h as i32, RMS_EPS);
            launch_group_rmsnorm_1pw_bf16(target_hyper_ptr, self.pre_fc_norm_hidden.as_ptr(), ws.hid_norm.as_mut_ptr(), ti, hc_dim as i32, h as i32, RMS_EPS);
        }
        target.cublas().linear_bf16_nt(ti, h as i32, h as i32, ws.emb_norm.as_ptr(), self.fc_embedding.as_ptr(), ws.emb_proj.as_mut_ptr(), false)?;
        target.cublas().linear_bf16_nt((t * hc_count) as i32, h as i32, h as i32, ws.hid_norm.as_ptr(), self.fc_hidden.as_ptr(), ws.hid_proj.as_mut_ptr(), false)?;
        unsafe {
            launch_mtp_fuse_hyper_bf16(ws.hid_proj.as_ptr(), ws.emb_proj.as_ptr(), ws.hyper.as_mut_ptr(), ti, h as i32);
        }

        // 1. Attention HC + QSA (KV cache write)
        self.run_hc_pre(target.cublas(), ws, &self.attn_hc, t)?;
        target.cublas().linear_bf16_nt(ti, qsa_kv_dim as i32, h as i32, ws.block_in.as_ptr(), self.k_proj.as_ptr(), ws.k_buf.as_mut_ptr(), false)?;
        target.cublas().linear_bf16_nt(ti, qsa_kv_dim as i32, h as i32, ws.block_in.as_ptr(), self.v_proj.as_ptr(), ws.v_buf.as_mut_ptr(), false)?;
        if !predict_next {
            // Single-layer MTP: prefill ingest only needs K/V written to MTP's KV cache!
            unsafe {
                launch_qsa_qk_norm_rope_cache_fp8(
                    ws.q_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                    self.q_norm.as_ptr(), self.k_norm.as_ptr(),
                    cache.k_cache.as_mut_u8_ptr(), cache.v_cache.as_mut_u8_ptr(),
                    cache.k_scale.as_mut_f32_ptr(), cache.v_scale.as_mut_f32_ptr(),
                    ti, qsa_q_heads as i32, start_pos as i32, std::ptr::null(), RMS_EPS, ROPE_THETA,
                );
            }
            cache.seq_len = start_pos + t;
            return Ok(None);
        }
        target.cublas().linear_bf16_nt(ti, (2 * qsa_q_dim) as i32, h as i32, ws.block_in.as_ptr(), self.q_proj.as_ptr(), ws.qkv_buf.as_mut_ptr(), false)?;
        unsafe {
            launch_qsa_split_q_gate_bf16(ws.qkv_buf.as_ptr(), ws.q_buf.as_mut_ptr(), ws.q_gate.as_mut_ptr(), ti, qsa_q_heads as i32, qsa_head_dim as i32);
            launch_qsa_qk_norm_rope_cache_fp8(
                ws.q_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                self.q_norm.as_ptr(), self.k_norm.as_ptr(),
                cache.k_cache.as_mut_u8_ptr(), cache.v_cache.as_mut_u8_ptr(),
                cache.k_scale.as_mut_f32_ptr(), cache.v_scale.as_mut_f32_ptr(),
                ti, qsa_q_heads as i32, start_pos as i32, std::ptr::null(), RMS_EPS, ROPE_THETA,
            );
            launch_qsa_attention_fp8(
                ws.q_buf.as_ptr(),
                cache.k_cache.as_u8_ptr(), cache.v_cache.as_u8_ptr(),
                cache.k_scale.as_f32_ptr(), cache.v_scale.as_f32_ptr(),
                ws.attn_out.as_mut_ptr(), ti, qsa_q_heads as i32, start_pos as i32, std::ptr::null(),
            );
            launch_sigmoid_gate_mul_bf16(ws.attn_out.as_mut_ptr(), ws.q_gate.as_ptr(), (t * qsa_q_dim) as i32);
        }
        target.cublas().linear_bf16_nt(ti, h as i32, qsa_q_dim as i32, ws.attn_out.as_ptr(), self.o_proj.as_ptr(), ws.block_out.as_mut_ptr(), false)?;
        unsafe {
            launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), ti, h as i32);
        }

        // 2. MLP HC + Routed MoE (BF16 or FP8 block-128) + Shared Expert
        self.run_hc_pre(target.cublas(), ws, &self.mlp_hc, t)?;
        target.cublas().linear_bf16_nt(ti, num_experts as i32, h as i32, ws.block_in.as_ptr(), self.router_w.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
        unsafe {
            launch_moe_softmax_topk(ws.router_logits.as_f32_ptr(), ws.topk_idx.as_mut_i32_ptr(), ws.topk_w.as_mut_f32_ptr(), ti, num_experts as i32, top_k as i32);
            match &self.experts {
                MtpExperts::Bf16 { gate_up, down } => {
                    launch_moe_bf16_gate_up_silu(
                        ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(), gate_up.as_ptr(),
                        ws.moe_inter.as_mut_ptr(), ti, top_k as i32, h as i32, moe_inter as i32,
                    );
                    launch_moe_bf16_down_reduce(
                        ws.moe_inter.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                        down.as_ptr(), ws.block_out.as_mut_ptr(), ti, top_k as i32, h as i32, moe_inter as i32,
                    );
                }
                MtpExperts::Fp8Block128 { w_gate_up, s_gate_up, w_down, s_down } => {
                    launch_moe_fp8_blk128_gate_up_silu(
                        ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(),
                        w_gate_up.as_u8_ptr(), s_gate_up.as_ptr(),
                        ws.moe_inter.as_mut_ptr(), ti, top_k as i32, h as i32, moe_inter as i32,
                    );
                    launch_moe_fp8_blk128_down_reduce(
                        ws.moe_inter.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                        w_down.as_u8_ptr(), s_down.as_ptr(),
                        ws.block_out.as_mut_ptr(), ti, top_k as i32, h as i32, moe_inter as i32,
                    );
                }
            }
        }
        target.cublas().linear_bf16_nt(ti, shared_inter as i32, h as i32, ws.block_in.as_ptr(), self.shared_gate.as_ptr(), ws.shared_g.as_mut_ptr(), false)?;
        target.cublas().linear_bf16_nt(ti, shared_inter as i32, h as i32, ws.block_in.as_ptr(), self.shared_up.as_ptr(), ws.shared_u.as_mut_ptr(), false)?;
        unsafe {
            launch_silu_mul_bf16(ws.shared_g.as_ptr(), ws.shared_u.as_ptr(), ws.shared_g.as_mut_ptr(), (t * shared_inter) as i32);
        }
        target.cublas().linear_bf16_nt(ti, h as i32, shared_inter as i32, ws.shared_g.as_ptr(), self.shared_down.as_ptr(), ws.shared_out.as_mut_ptr(), false)?;
        target.cublas().linear_bf16_nt(ti, 1, h as i32, ws.block_in.as_ptr(), self.shared_gate_proj.as_ptr(), ws.shared_logit.as_mut_ptr(), false)?;
        unsafe {
            launch_shared_expert_gate_add_bf16(ws.block_out.as_mut_ptr(), ws.shared_out.as_ptr(), ws.shared_logit.as_ptr(), ti, h as i32);
            launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), ti, h as i32);
        }

        cache.seq_len = start_pos + t;

        if !predict_next {
            return Ok(None);
        }

        // Save last row of MTP hyper for MTP=2 chaining
        let last_h_src = unsafe { (ws.hyper.as_ptr() as *const u8).add((t - 1) * hc_dim * 2) as *const c_void };
        ws.last_hyper.copy_from_raw_device(last_h_src, hc_dim * 2)?;

        // Final HC mixer on last row -> target.lm_head -> argmax
        self.run_hc_pre(target.cublas(), ws, &self.final_hc, t)?;
        let last_in = unsafe { (ws.block_in.as_ptr() as *const u8).add((t - 1) * h * 2) as *const c_void };
        target.cublas().linear_weight_nt(1, target.lm_head(), last_in, ws.logits.as_mut_ptr(), true, target_deq_scratch)?;
        unsafe {
            launch_argmax_f32(ws.logits.as_f32_ptr(), ws.argmax_dev.as_mut_i32_ptr(), vocab_size as i32);
        }
        let mut tok = 0i32;
        let b = unsafe { std::slice::from_raw_parts_mut(&mut tok as *mut i32 as *mut u8, 4) };
        ws.argmax_dev.copy_to_host(b)?;
        Ok(Some(tok))
    }
}
