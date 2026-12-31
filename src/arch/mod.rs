//! Model architecture registry and zero-overhead enum dispatch.
//!
//! Each supported model family lives in its own submodule under `src/arch/`:
//! - [`qwen4`]: `Qwen4-35B-A3B` (`qwen4_moe`) and `Qwen3.8-Flash-Next` (`qwen4_exp`)
//!   — 4-stream Hyper-Connections, PLE n-gram table, GDN + QSA sparse attention, NVFP4 MoE.
//! - Future architectures (e.g. `qwen35` for `Qwen3.8-27B`, `gemma4` for `Gemma4-31B`)
//!   plug in here as additional variants of [`EngineModel`], [`EngineCache`],
//!   [`EngineWorkspace`], and [`EngineSnapshot`] without touching the scheduler or API layers.

pub mod decision;
pub mod muse;
pub mod muse_vision;
pub mod nemochonk;
pub mod qwen4;
pub mod qwen4_vision;

use anyhow::Result;
use std::path::Path;

use crate::config::ModelConfig;
use crate::cuda::{CublasHandle, DeviceBuf};
use crate::expert_cache::ExpertStorageMode;
use crate::safetensors::{DenseSchedule, LinearDtype, LinearWeight};

pub use qwen4::{PREFILL_CHUNK, RMS_EPS, ROPE_THETA, VOCAB_SIZE};

/// Loaded model instance dispatched by architecture.
pub enum EngineModel {
    Qwen4(qwen4::Qwen4Model),
}

/// Per-slot KV / recurrent state cache dispatched by architecture.
pub enum EngineCache {
    Qwen4(qwen4::SessionCache),
}

/// Reusable GPU scratchpad and CUDA-graph pool dispatched by architecture.
pub enum EngineWorkspace {
    Qwen4(qwen4::Workspace),
}

/// Contiguous GPU-to-GPU prefix-cache snapshot dispatched by architecture.
pub enum EngineSnapshot {
    Qwen4(qwen4::CacheSnapshot),
}

impl EngineSnapshot {
    pub fn seq_len(&self) -> usize {
        match self {
            Self::Qwen4(s) => s.seq_len,
        }
    }

    pub fn len_bytes(&self) -> usize {
        match self {
            Self::Qwen4(s) => s.data.len_bytes(),
        }
    }
}

impl EngineCache {
    pub fn seq_len(&self) -> usize {
        match self {
            Self::Qwen4(c) => c.seq_len,
        }
    }

    pub fn rope_delta(&self) -> i32 {
        match self {
            Self::Qwen4(c) => c.rope_delta,
        }
    }

    pub fn set_rope_delta(&mut self, delta: i32) {
        match self {
            Self::Qwen4(c) => c.rope_delta = delta,
        }
    }

    pub fn max_ctx(&self) -> usize {
        match self {
            Self::Qwen4(c) => c.max_ctx,
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Qwen4(c) => c.reset(),
        }
    }

    pub fn snapshot(&self) -> Result<EngineSnapshot> {
        match self {
            Self::Qwen4(c) => Ok(EngineSnapshot::Qwen4(c.snapshot()?)),
        }
    }

    pub fn restore(&mut self, snap: &EngineSnapshot) -> Result<()> {
        match (self, snap) {
            (Self::Qwen4(c), EngineSnapshot::Qwen4(s)) => c.restore(s),
        }
    }
}

impl EngineWorkspace {
    pub fn dequant_scratch(&self) -> &DeviceBuf {
        match self {
            Self::Qwen4(ws) => &ws.dequant_scratch,
        }
    }

    pub fn dflash_taps(&self) -> &DeviceBuf {
        match self {
            Self::Qwen4(ws) => &ws.dflash_taps,
        }
    }

    pub fn hyper(&self) -> &DeviceBuf {
        match self {
            Self::Qwen4(ws) => &ws.hyper,
        }
    }

    pub fn logits(&self) -> &DeviceBuf {
        match self {
            Self::Qwen4(ws) => &ws.logits,
        }
    }
}

impl EngineModel {
    /// Detect the model architecture from `config.json` and load weights onto GPU.
    pub fn load_with_options(
        model_dir: &Path,
        dense_sched: DenseSchedule,
        lm_head_dtype: LinearDtype,
        hc_dtype: LinearDtype,
        expert_mode: ExpertStorageMode,
    ) -> Result<Self> {
        let model = qwen4::Qwen4Model::load_with_options(
            model_dir,
            dense_sched,
            lm_head_dtype,
            hc_dtype,
            expert_mode,
        )?;
        Ok(Self::Qwen4(model))
    }

    pub fn config(&self) -> &ModelConfig {
        match self {
            Self::Qwen4(m) => &m.config,
        }
    }

    pub fn hidden_size(&self) -> usize {
        self.config().hidden_size
    }

    pub fn hc_dim(&self) -> usize {
        self.config().hc_dim()
    }

    pub fn cublas(&self) -> &CublasHandle {
        match self {
            Self::Qwen4(m) => &m.cublas,
        }
    }

    pub fn embed_weight(&self) -> &DeviceBuf {
        match self {
            Self::Qwen4(m) => &m.embed_weight,
        }
    }

    pub fn lm_head(&self) -> &LinearWeight {
        match self {
            Self::Qwen4(m) => &m.lm_head,
        }
    }

    pub fn has_vision(&self) -> bool {
        match self {
            Self::Qwen4(m) => m.has_vision(),
        }
    }

    pub fn encode_image_patches(&self, img: &qwen4_vision::Qwen4ImageInput) -> Result<DeviceBuf> {
        match self {
            Self::Qwen4(m) => m.encode_image_patches(img),
        }
    }

    pub fn new_workspace(&self, max_t: usize, max_ctx: usize) -> Result<EngineWorkspace> {
        match self {
            Self::Qwen4(m) => Ok(EngineWorkspace::Qwen4(qwen4::Workspace::new(&m.config, max_t, max_ctx)?)),
        }
    }

    pub fn new_cache(&self, max_ctx: usize) -> Result<EngineCache> {
        match self {
            Self::Qwen4(m) => Ok(EngineCache::Qwen4(qwen4::SessionCache::new(&m.config, max_ctx)?)),
        }
    }

    pub fn forward_chunk(
        &self,
        ws: &mut EngineWorkspace,
        cache: &mut EngineCache,
        slot_idx: usize,
        tokens: &[i32],
        need_logits: bool,
        record_taps: bool,
    ) -> Result<()> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.forward_chunk(w, c, slot_idx, tokens, need_logits, record_taps)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk_with_vision(
        &self,
        ws: &mut EngineWorkspace,
        cache: &mut EngineCache,
        slot_idx: usize,
        tokens: &[i32],
        need_logits: bool,
        record_taps: bool,
        vision: Option<(&DeviceBuf, &[i32], usize)>,
        mrope_pos: Option<&[[i32; 3]]>,
    ) -> Result<()> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.forward_chunk_with_vision(w, c, slot_idx, tokens, need_logits, record_taps, vision, mrope_pos)
            }
        }
    }

    pub fn forward_prefill_batch(
        &self,
        ws: &mut EngineWorkspace,
        caches: &mut [&mut EngineCache],
        chunks: &[&[i32]],
        need_logits: &[bool],
        record_taps: bool,
    ) -> Result<()> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                let mut inner: Vec<&mut qwen4::SessionCache> = caches
                    .iter_mut()
                    .map(|c| match c {
                        EngineCache::Qwen4(sc) => sc,
                    })
                    .collect();
                m.forward_prefill_batch(w, &mut inner, chunks, need_logits, record_taps)
            }
        }
    }

    pub fn compute_prompt_logprobs(
        &self,
        ws: &mut EngineWorkspace,
        cache: &mut EngineCache,
        tokens: &[i32],
    ) -> Result<Vec<Option<f32>>> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.compute_prompt_logprobs(w, c, tokens)
            }
        }
    }

    pub fn sample_next_token(
        &self,
        ws: &mut EngineWorkspace,
        temp: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
    ) -> Result<i32> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                m.sample_next_token(w, temp, top_p, presence_penalty, seen)
            }
        }
    }

    pub fn sample_logits_row(
        &self,
        ws: &mut EngineWorkspace,
        row: usize,
        temp: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
    ) -> Result<i32> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                m.sample_logits_row(w, row, temp, top_p, presence_penalty, seen)
            }
        }
    }

    pub fn decode_batch_slots(
        &self,
        ws: &mut EngineWorkspace,
        caches: &mut [&mut EngineCache],
        tokens: &[i32],
    ) -> Result<()> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                let mut inner: Vec<&mut qwen4::SessionCache> = caches
                    .iter_mut()
                    .map(|c| match c {
                        EngineCache::Qwen4(sc) => sc,
                    })
                    .collect();
                m.decode_batch_slots(w, &mut inner, tokens)
            }
        }
    }

    pub fn sample_batch_greedy(&self, ws: &EngineWorkspace, b: usize) -> Result<Vec<i32>> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => m.sample_batch_greedy(w, b),
        }
    }

    pub fn sample_batch_topk20(
        &self,
        ws: &EngineWorkspace,
        temps: &[f32],
        top_ps: &[f32],
        presence_penalties: &[f32],
        seen_tokens: &[&std::collections::HashSet<i32>],
    ) -> Result<Vec<i32>> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                m.sample_batch_topk20(w, temps, top_ps, presence_penalties, seen_tokens)
            }
        }
    }

    pub fn prefault_ple_token(&self, cache: &EngineCache, tok: i32) {
        match (self, cache) {
            (Self::Qwen4(m), EngineCache::Qwen4(c)) => m.prefault_ple_token(c, tok),
        }
    }

    pub fn verify_block_k(
        &self,
        ws: &mut EngineWorkspace,
        cache: &mut EngineCache,
        draft_block: &[i32],
        graph_slot: Option<usize>,
        record_taps: bool,
    ) -> Result<(Vec<i32>, [i32; 2])> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.verify_block_k(w, c, draft_block, graph_slot, record_taps)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_block_k_stochastic(
        &self,
        ws: &mut EngineWorkspace,
        cache: &mut EngineCache,
        draft_block: &[i32],
        temp: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
        record_taps: bool,
        graph_slot: Option<usize>,
    ) -> Result<(usize, i32, [i32; 2])> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.verify_block_k_stochastic(w, c, draft_block, temp, top_p, presence_penalty, seen, record_taps, graph_slot)
            }
        }
    }

    pub fn rollback_verify_k(
        &self,
        ws: &mut EngineWorkspace,
        cache: &mut EngineCache,
        start_pos: usize,
        old_ple_prev: [i32; 2],
        draft_block: &[i32],
        n_accept: usize,
        graph_slot: Option<usize>,
    ) -> Result<()> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.rollback_verify_k(w, c, start_pos, old_ple_prev, draft_block, n_accept, graph_slot)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch_dflash(
        &self,
        ws: &mut EngineWorkspace,
        caches: &mut [&mut EngineCache],
        slot_indices: &[usize],
        drafts: &[Vec<i32>],
        temps: &[f32],
        top_ps: &[f32],
        presence_penalties: &[f32],
        seen_tokens: &[&std::collections::HashSet<i32>],
    ) -> Result<(Vec<(usize, i32)>, Vec<[i32; 2]>)> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                let mut inner: Vec<&mut qwen4::SessionCache> = caches
                    .iter_mut()
                    .map(|c| match c {
                        EngineCache::Qwen4(sc) => sc,
                    })
                    .collect();
                m.verify_batch_dflash(w, &mut inner, slot_indices, drafts, temps, top_ps, presence_penalties, seen_tokens)
            }
        }
    }

    pub fn rollback_batch_dflash_slot(
        &self,
        ws: &EngineWorkspace,
        cache: &mut EngineCache,
        slot_pos: usize,
        blk_sz: usize,
        start_pos: usize,
        n_accept: usize,
        old_ple_prev: [i32; 2],
        draft_block: &[i32],
    ) -> Result<()> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.rollback_batch_dflash_slot(w, c, slot_pos, blk_sz, start_pos, n_accept, old_ple_prev, draft_block)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rollback_batch_dflash(
        &self,
        ws: &mut EngineWorkspace,
        caches: &mut [&mut EngineCache],
        slot_indices: &[usize],
        blk_sz: usize,
        start_positions: &[usize],
        n_accepts: &[usize],
        old_ples: &[[i32; 2]],
        drafts: &[Vec<i32>],
    ) -> Result<()> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                let mut inner: Vec<&mut qwen4::SessionCache> = caches
                    .iter_mut()
                    .map(|c| match c {
                        EngineCache::Qwen4(sc) => sc,
                    })
                    .collect();
                m.rollback_batch_dflash(w, &mut inner, slot_indices, blk_sz, start_positions, n_accepts, old_ples, drafts)
            }
        }
    }

    pub fn verify_batch_mtp1(
        &self,
        ws: &mut EngineWorkspace,
        caches: &mut [&mut EngineCache],
        drafts: &[[i32; 2]],
        temps: &[f32],
        top_ps: &[f32],
    ) -> Result<(Vec<(usize, i32)>, Vec<[i32; 2]>)> {
        match (self, ws) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w)) => {
                let mut inner: Vec<&mut qwen4::SessionCache> = caches
                    .iter_mut()
                    .map(|c| match c {
                        EngineCache::Qwen4(sc) => sc,
                    })
                    .collect();
                m.verify_batch_mtp1(w, &mut inner, drafts, temps, top_ps)
            }
        }
    }

    pub fn rollback_batch_mtp1_slot(
        &self,
        ws: &EngineWorkspace,
        cache: &mut EngineCache,
        slot_pos: usize,
        start_pos: usize,
        old_ple_prev: [i32; 2],
        draft0: i32,
    ) -> Result<()> {
        match (self, ws, cache) {
            (Self::Qwen4(m), EngineWorkspace::Qwen4(w), EngineCache::Qwen4(c)) => {
                m.rollback_batch_mtp1_slot(w, c, slot_pos, start_pos, old_ple_prev, draft0)
            }
        }
    }
}
