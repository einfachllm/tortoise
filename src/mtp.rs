use anyhow::Result;
use std::ffi::c_void;
use std::path::Path;
use tracing::info;

use crate::cuda::*;
use crate::model::{
    Qwen4Model, H, HC_COUNT, HC_DIM, HC_LOWRANK, MOE_INTER, NUM_EXPERTS, QSA_HEAD_DIM,
    QSA_KV_DIM, QSA_KV_HEADS, QSA_Q_DIM, QSA_Q_HEADS, RMS_EPS, ROPE_THETA, SHARED_INTER,
    TOP_K, VOCAB_SIZE,
};
use crate::safetensors::ShardedSafeTensors;

pub struct MtpHcWeights {
    pub hc_norm: DeviceBuf,              // [8192] bf16
    pub mix_down: DeviceBuf,             // [256, 8192] bf16
    pub mix_up: DeviceBuf,               // [8192, 256] bf16
    pub block_inject: Option<DeviceBuf>, // [4, 8192] bf16
}

pub struct MtpModel {
    pub pre_fc_norm_embedding: DeviceBuf, // [2048] bf16
    pub pre_fc_norm_hidden: DeviceBuf,    // [8192] bf16
    pub fc_embedding: DeviceBuf,          // [2048, 2048] bf16
    pub fc_hidden: DeviceBuf,             // [2048, 2048] bf16

    pub attn_hc: MtpHcWeights,
    pub q_proj: DeviceBuf,  // [8192, 2048] bf16
    pub k_proj: DeviceBuf,  // [512, 2048] bf16
    pub v_proj: DeviceBuf,  // [512, 2048] bf16
    pub o_proj: DeviceBuf,  // [2048, 4096] bf16
    pub q_norm: DeviceBuf,  // [256] bf16
    pub k_norm: DeviceBuf,  // [256] bf16

    pub mlp_hc: MtpHcWeights,
    pub router_w: DeviceBuf,          // [256, 2048] bf16
    pub experts_gate_up: DeviceBuf,   // [256, 1024, 2048] bf16
    pub experts_down: DeviceBuf,      // [256, 2048, 512] bf16
    pub shared_gate: DeviceBuf,       // [512, 2048] bf16
    pub shared_up: DeviceBuf,         // [512, 2048] bf16
    pub shared_down: DeviceBuf,       // [2048, 512] bf16
    pub shared_gate_proj: DeviceBuf,  // [1, 2048] bf16

    pub final_hc: MtpHcWeights,
}

pub struct MtpCache {
    pub k_cache: DeviceBuf, // [max_ctx, 2, 256] fp8
    pub v_cache: DeviceBuf,
    pub k_scale: DeviceBuf, // [max_ctx, 2] f32
    pub v_scale: DeviceBuf,
    pub pending_hyper: DeviceBuf, // [1, 8192] bf16 (last target hyper awaiting shifted token)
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
    pub fn new(max_ctx: usize) -> Result<Self> {
        Ok(Self {
            k_cache: DeviceBuf::alloc_zeroed(max_ctx * QSA_KV_DIM)?,
            v_cache: DeviceBuf::alloc_zeroed(max_ctx * QSA_KV_DIM)?,
            k_scale: DeviceBuf::alloc_zeroed(max_ctx * QSA_KV_HEADS * 4)?,
            v_scale: DeviceBuf::alloc_zeroed(max_ctx * QSA_KV_HEADS * 4)?,
            pending_hyper: DeviceBuf::alloc_zeroed(HC_DIM * 2)?,
            seq_len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn snapshot(&self) -> Result<MtpSnapshot> {
        let n = self.seq_len;
        let kv_bytes = n * QSA_KV_DIM;
        let sc_bytes = n * QSA_KV_HEADS * 4;
        let mut k_cache = vec![0u8; kv_bytes];
        let mut v_cache = vec![0u8; kv_bytes];
        let mut k_scale = vec![0u8; sc_bytes];
        let mut v_scale = vec![0u8; sc_bytes];
        let mut pending_hyper = vec![0u8; HC_DIM * 2];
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
    pub emb: DeviceBuf,           // [max_t, 2048] bf16
    pub emb_norm: DeviceBuf,      // [max_t, 2048] bf16
    pub emb_proj: DeviceBuf,      // [max_t, 2048] bf16
    pub hid_norm: DeviceBuf,      // [max_t, 8192] bf16
    pub hid_proj: DeviceBuf,      // [max_t, 8192] bf16
    pub hyper: DeviceBuf,         // [max_t, 8192] bf16
    pub hyper_norm: DeviceBuf,    // [max_t, 8192] bf16
    pub hc_mid: DeviceBuf,        // [max_t, 256] bf16
    pub hc_mix_pre: DeviceBuf,    // [max_t, 8192] bf16
    pub hc_inj_pre: DeviceBuf,    // [max_t, 4] bf16
    pub block_in: DeviceBuf,      // [max_t, 2048] bf16
    pub block_out: DeviceBuf,     // [max_t, 2048] bf16
    pub qkv_buf: DeviceBuf,       // [max_t, 8192] bf16
    pub k_buf: DeviceBuf,         // [max_t, 512] bf16
    pub v_buf: DeviceBuf,         // [max_t, 512] bf16
    pub q_buf: DeviceBuf,         // [max_t, 4096] bf16
    pub q_gate: DeviceBuf,        // [max_t, 4096] bf16
    pub attn_out: DeviceBuf,      // [max_t, 4096] bf16
    pub router_logits: DeviceBuf, // [max_t, 256] f32
    pub topk_idx: DeviceBuf,      // [max_t, 8] i32
    pub topk_w: DeviceBuf,        // [max_t, 8] f32
    pub moe_inter: DeviceBuf,     // [max_t * 8, 512] bf16
    pub shared_g: DeviceBuf,      // [max_t, 512] bf16
    pub shared_u: DeviceBuf,      // [max_t, 512] bf16
    pub shared_out: DeviceBuf,    // [max_t, 2048] bf16
    pub shared_logit: DeviceBuf,  // [max_t] bf16
    pub last_hyper: DeviceBuf,    // [1, 8192] bf16 (saved for MTP=2 chaining)
    pub logits: DeviceBuf,        // [VOCAB_SIZE] f32
    pub argmax_dev: DeviceBuf,    // [1] i32
}

impl MtpWorkspace {
    pub fn new(max_t: usize) -> Result<Self> {
        Ok(Self {
            tok_ids: DeviceBuf::alloc(max_t * 4)?,
            emb: DeviceBuf::alloc(max_t * H * 2)?,
            emb_norm: DeviceBuf::alloc(max_t * H * 2)?,
            emb_proj: DeviceBuf::alloc(max_t * H * 2)?,
            hid_norm: DeviceBuf::alloc(max_t * HC_DIM * 2)?,
            hid_proj: DeviceBuf::alloc(max_t * HC_DIM * 2)?,
            hyper: DeviceBuf::alloc(max_t * HC_DIM * 2)?,
            hyper_norm: DeviceBuf::alloc(max_t * HC_DIM * 2)?,
            hc_mid: DeviceBuf::alloc(max_t * HC_LOWRANK * 2)?,
            hc_mix_pre: DeviceBuf::alloc(max_t * HC_DIM * 2)?,
            hc_inj_pre: DeviceBuf::alloc(max_t * HC_COUNT * 2)?,
            block_in: DeviceBuf::alloc(max_t * H * 2)?,
            block_out: DeviceBuf::alloc(max_t * H * 2)?,
            qkv_buf: DeviceBuf::alloc(max_t * 8192 * 2)?,
            k_buf: DeviceBuf::alloc(max_t * QSA_KV_DIM * 2)?,
            v_buf: DeviceBuf::alloc(max_t * QSA_KV_DIM * 2)?,
            q_buf: DeviceBuf::alloc(max_t * QSA_Q_DIM * 2)?,
            q_gate: DeviceBuf::alloc(max_t * QSA_Q_DIM * 2)?,
            attn_out: DeviceBuf::alloc(max_t * QSA_Q_DIM * 2)?,
            router_logits: DeviceBuf::alloc(max_t * NUM_EXPERTS * 4)?,
            topk_idx: DeviceBuf::alloc(max_t * TOP_K * 4)?,
            topk_w: DeviceBuf::alloc(max_t * TOP_K * 4)?,
            moe_inter: DeviceBuf::alloc(max_t * TOP_K * MOE_INTER * 2)?,
            shared_g: DeviceBuf::alloc(max_t * SHARED_INTER * 2)?,
            shared_u: DeviceBuf::alloc(max_t * SHARED_INTER * 2)?,
            shared_out: DeviceBuf::alloc(max_t * H * 2)?,
            shared_logit: DeviceBuf::alloc(max_t * 2)?,
            last_hyper: DeviceBuf::alloc(HC_DIM * 2)?,
            logits: DeviceBuf::alloc(VOCAB_SIZE * 4)?,
            argmax_dev: DeviceBuf::alloc(4)?,
        })
    }
}

impl MtpModel {
    pub fn load(model_dir: &Path) -> Result<Self> {
        info!("Loading native Qwen4 BF16 MTP layer from {:?}", model_dir);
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
        let m = Self {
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
            experts_gate_up: up(&format!("{}.mlp.experts.gate_up_proj", p))?,
            experts_down: up(&format!("{}.mlp.experts.down_proj", p))?,
            shared_gate: up(&format!("{}.mlp.shared_expert.gate_proj.weight", p))?,
            shared_up: up(&format!("{}.mlp.shared_expert.up_proj.weight", p))?,
            shared_down: up(&format!("{}.mlp.shared_expert.down_proj.weight", p))?,
            shared_gate_proj: up(&format!("{}.mlp.shared_expert_gate.weight", p))?,
            final_hc: load_hc("mtp.hyper_connection_mixer", false)?,
        };
        sync()?;
        info!("Loaded native Qwen4 BF16 MTP layer (~1.65 GB)");
        Ok(m)
    }

    fn run_hc_pre(&self, cublas: &CublasHandle, ws: &MtpWorkspace, hc: &MtpHcWeights, t: usize) -> Result<()> {
        let ti = t as i32;
        unsafe {
            launch_group_rmsnorm_1pw_bf16(
                ws.hyper.as_ptr(), hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                ti, HC_DIM as i32, H as i32, RMS_EPS,
            );
        }
        cublas.linear_bf16_nt(ti, HC_LOWRANK as i32, HC_DIM as i32, ws.hyper_norm.as_ptr(), hc.mix_down.as_ptr(), ws.hc_mid.as_mut_ptr(), false)?;
        unsafe {
            launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (t * HC_LOWRANK) as i32, 0.25);
        }
        cublas.linear_bf16_nt(ti, HC_DIM as i32, HC_LOWRANK as i32, ws.hc_mid.as_ptr(), hc.mix_up.as_ptr(), ws.hc_mix_pre.as_mut_ptr(), false)?;
        unsafe {
            launch_hc_mix_streams_bf16(ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(), ws.block_in.as_mut_ptr(), ti, H as i32);
        }
        if let Some(ref inj_w) = hc.block_inject {
            cublas.linear_bf16_nt(ti, HC_COUNT as i32, HC_DIM as i32, ws.hyper_norm.as_ptr(), inj_w.as_ptr(), ws.hc_inj_pre.as_mut_ptr(), false)?;
        }
        Ok(())
    }

    /// Run MTP layer on `t` pairs `(target_hyper_ptr[0..t], tokens[0..t])` at `start_pos`.
    /// Saves last row's output `hyper` into `ws.last_hyper`.
    /// If `predict_next`, projects last row through `target.lm_head` and returns greedy argmax token.
    pub fn forward(
        &self,
        target: &Qwen4Model,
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

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, t * 4) };
        ws.tok_ids.copy_from_host_async(tok_bytes)?;

        unsafe {
            launch_embed_lookup_bf16(ws.tok_ids.as_i32_ptr(), target.embed_weight.as_ptr(), ws.emb.as_mut_ptr(), ti, H as i32);
            launch_group_rmsnorm_1pw_bf16(ws.emb.as_ptr(), self.pre_fc_norm_embedding.as_ptr(), ws.emb_norm.as_mut_ptr(), ti, H as i32, H as i32, RMS_EPS);
            launch_group_rmsnorm_1pw_bf16(target_hyper_ptr, self.pre_fc_norm_hidden.as_ptr(), ws.hid_norm.as_mut_ptr(), ti, HC_DIM as i32, H as i32, RMS_EPS);
        }
        target.cublas.linear_bf16_nt(ti, H as i32, H as i32, ws.emb_norm.as_ptr(), self.fc_embedding.as_ptr(), ws.emb_proj.as_mut_ptr(), false)?;
        target.cublas.linear_bf16_nt((t * HC_COUNT) as i32, H as i32, H as i32, ws.hid_norm.as_ptr(), self.fc_hidden.as_ptr(), ws.hid_proj.as_mut_ptr(), false)?;
        unsafe {
            launch_mtp_fuse_hyper_bf16(ws.hid_proj.as_ptr(), ws.emb_proj.as_ptr(), ws.hyper.as_mut_ptr(), ti, H as i32);
        }

        // 1. Attention HC + QSA (KV cache write)
        self.run_hc_pre(&target.cublas, ws, &self.attn_hc, t)?;
        target.cublas.linear_bf16_nt(ti, QSA_KV_DIM as i32, H as i32, ws.block_in.as_ptr(), self.k_proj.as_ptr(), ws.k_buf.as_mut_ptr(), false)?;
        target.cublas.linear_bf16_nt(ti, QSA_KV_DIM as i32, H as i32, ws.block_in.as_ptr(), self.v_proj.as_ptr(), ws.v_buf.as_mut_ptr(), false)?;
        if !predict_next {
            // Single-layer MTP: prefill ingest only needs K/V written to MTP's KV cache!
            unsafe {
                launch_qsa_qk_norm_rope_cache_fp8(
                    ws.q_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                    self.q_norm.as_ptr(), self.k_norm.as_ptr(),
                    cache.k_cache.as_mut_u8_ptr(), cache.v_cache.as_mut_u8_ptr(),
                    cache.k_scale.as_mut_f32_ptr(), cache.v_scale.as_mut_f32_ptr(),
                    ti, QSA_Q_HEADS as i32, start_pos as i32, std::ptr::null(), RMS_EPS, ROPE_THETA,
                );
            }
            cache.seq_len = start_pos + t;
            return Ok(None);
        }
        target.cublas.linear_bf16_nt(ti, 8192, H as i32, ws.block_in.as_ptr(), self.q_proj.as_ptr(), ws.qkv_buf.as_mut_ptr(), false)?;
        unsafe {
            launch_qsa_split_q_gate_bf16(ws.qkv_buf.as_ptr(), ws.q_buf.as_mut_ptr(), ws.q_gate.as_mut_ptr(), ti, QSA_Q_HEADS as i32, QSA_HEAD_DIM as i32);
            launch_qsa_qk_norm_rope_cache_fp8(
                ws.q_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                self.q_norm.as_ptr(), self.k_norm.as_ptr(),
                cache.k_cache.as_mut_u8_ptr(), cache.v_cache.as_mut_u8_ptr(),
                cache.k_scale.as_mut_f32_ptr(), cache.v_scale.as_mut_f32_ptr(),
                ti, QSA_Q_HEADS as i32, start_pos as i32, std::ptr::null(), RMS_EPS, ROPE_THETA,
            );
            launch_qsa_attention_fp8(
                ws.q_buf.as_ptr(),
                cache.k_cache.as_u8_ptr(), cache.v_cache.as_u8_ptr(),
                cache.k_scale.as_f32_ptr(), cache.v_scale.as_f32_ptr(),
                ws.attn_out.as_mut_ptr(), ti, QSA_Q_HEADS as i32, start_pos as i32, std::ptr::null(),
            );
            launch_sigmoid_gate_mul_bf16(ws.attn_out.as_mut_ptr(), ws.q_gate.as_ptr(), (t * QSA_Q_DIM) as i32);
        }
        target.cublas.linear_bf16_nt(ti, H as i32, QSA_Q_DIM as i32, ws.attn_out.as_ptr(), self.o_proj.as_ptr(), ws.block_out.as_mut_ptr(), false)?;
        unsafe {
            launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), ti, H as i32);
        }

        // 2. MLP HC + BF16 256-expert MoE + Shared Expert
        self.run_hc_pre(&target.cublas, ws, &self.mlp_hc, t)?;
        target.cublas.linear_bf16_nt(ti, NUM_EXPERTS as i32, H as i32, ws.block_in.as_ptr(), self.router_w.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
        unsafe {
            launch_moe_softmax_topk(ws.router_logits.as_f32_ptr(), ws.topk_idx.as_mut_i32_ptr(), ws.topk_w.as_mut_f32_ptr(), ti, NUM_EXPERTS as i32, TOP_K as i32);
            launch_moe_bf16_gate_up_silu(
                ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(), self.experts_gate_up.as_ptr(),
                ws.moe_inter.as_mut_ptr(), ti, TOP_K as i32, H as i32, MOE_INTER as i32,
            );
            launch_moe_bf16_down_reduce(
                ws.moe_inter.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                self.experts_down.as_ptr(), ws.block_out.as_mut_ptr(), ti, TOP_K as i32, H as i32, MOE_INTER as i32,
            );
        }
        target.cublas.linear_bf16_nt(ti, SHARED_INTER as i32, H as i32, ws.block_in.as_ptr(), self.shared_gate.as_ptr(), ws.shared_g.as_mut_ptr(), false)?;
        target.cublas.linear_bf16_nt(ti, SHARED_INTER as i32, H as i32, ws.block_in.as_ptr(), self.shared_up.as_ptr(), ws.shared_u.as_mut_ptr(), false)?;
        unsafe {
            launch_silu_mul_bf16(ws.shared_g.as_ptr(), ws.shared_u.as_ptr(), ws.shared_g.as_mut_ptr(), (t * SHARED_INTER) as i32);
        }
        target.cublas.linear_bf16_nt(ti, H as i32, SHARED_INTER as i32, ws.shared_g.as_ptr(), self.shared_down.as_ptr(), ws.shared_out.as_mut_ptr(), false)?;
        target.cublas.linear_bf16_nt(ti, 1, H as i32, ws.block_in.as_ptr(), self.shared_gate_proj.as_ptr(), ws.shared_logit.as_mut_ptr(), false)?;
        unsafe {
            launch_shared_expert_gate_add_bf16(ws.block_out.as_mut_ptr(), ws.shared_out.as_ptr(), ws.shared_logit.as_ptr(), ti, H as i32);
            launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), ti, H as i32);
        }

        cache.seq_len = start_pos + t;

        if !predict_next {
            return Ok(None);
        }

        // Save last row of MTP hyper for MTP=2 chaining
        let last_h_src = unsafe { (ws.hyper.as_ptr() as *const u8).add((t - 1) * HC_DIM * 2) as *const c_void };
        ws.last_hyper.copy_from_raw_device(last_h_src, HC_DIM * 2)?;

        // Final HC mixer on last row -> target.lm_head -> argmax
        self.run_hc_pre(&target.cublas, ws, &self.final_hc, t)?;
        let last_in = unsafe { (ws.block_in.as_ptr() as *const u8).add((t - 1) * H * 2) as *const c_void };
        target.cublas.linear_weight_nt(1, &target.lm_head, last_in, ws.logits.as_mut_ptr(), true, target_deq_scratch)?;
        unsafe {
            launch_argmax_f32(ws.logits.as_f32_ptr(), ws.argmax_dev.as_mut_i32_ptr(), VOCAB_SIZE as i32);
        }
        let mut tok = 0i32;
        let b = unsafe { std::slice::from_raw_parts_mut(&mut tok as *mut i32 as *mut u8, 4) };
        ws.argmax_dev.copy_to_host(b)?;
        Ok(Some(tok))
    }
}
