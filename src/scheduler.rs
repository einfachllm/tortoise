use anyhow::Result;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Instant;
use tokio::sync::mpsc;
use tracing::{error, info, warn};

use crate::dflash2::{DFlash2Cache, DFlash2Model, DFlash2Snapshot, DFlash2Workspace, DFLASH_BLOCK_SIZE, DFLASH_SLIDING_WINDOW};
use crate::arch::{EngineCache, EngineModel, EngineSnapshot, EngineWorkspace, PREFILL_CHUNK};
use crate::mtp::{MtpCache, MtpModel, MtpSnapshot, MtpWorkspace};
use crate::responses_api::{ResponseObject, ResponseStore, StoredResponse};
use crate::suffix::SuffixAutomaton;
use crate::telemetry::{ActiveBanner, SlotSnapshot, Telemetry};
use crate::tokenizer::{ENDOFTEXT_ID, IM_END_ID};

pub struct InferenceJob {
    pub resp_id: String,
    pub previous_response_id: Option<String>,
    pub delta_tokens: Vec<i32>,
    pub system_prefix_len: usize,
    pub max_output_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub store: bool,
    pub ignore_eos: bool,
    pub cache_prompt: bool,
    pub cache_salt: Option<String>,
    pub images: Vec<crate::arch::qwen4_vision::Qwen4ImageInput>,
    pub mrope_pos: Option<Vec<[i32; 3]>>,
    pub rope_delta: i32,
    pub prompt_logprobs_tx: Option<tokio::sync::oneshot::Sender<Result<Vec<Option<f32>>, String>>>,
    pub token_tx: mpsc::UnboundedSender<JobEvent>,
    pub finalize_tx: Option<tokio::sync::oneshot::Sender<FinalizeHandle>>,
}

pub enum JobEvent {
    Token(i32),
    Done {
        hit_eos: bool,
        prefill_ms: f64,
        decode_tok_s: f64,
        output_tokens: usize,
        prefix_cached: usize,
    },
    Error(String),
}

pub struct FinalizeHandle {
    pub snapshot: Option<EngineSnapshot>,
}

fn needed_context_tokens(base_prompt_tokens: usize, max_output_tokens: usize) -> usize {
    base_prompt_tokens
        .saturating_add(max_output_tokens.min(8192))
        .saturating_add(64)
}

fn target_context_tokens(
    base_prompt_tokens: usize,
    max_output_tokens: usize,
    max_context: usize,
) -> usize {
    base_prompt_tokens
        .saturating_add(max_output_tokens)
        .saturating_add(1)
        .min(max_context)
}

fn slot_max_output_tokens(
    requested: usize,
    slot_max_ctx: usize,
    prompt_tokens: usize,
    store: bool,
) -> usize {
    let room = slot_max_ctx.saturating_sub(prompt_tokens);
    // Stored responses append the final turned token plus `<|im_end|>`; keep room for the terminator.
    let room = if store { room.saturating_sub(1) } else { room };
    requested.min(room)
}

fn is_eos_token(token: i32, ignore_eos: bool) -> bool {
    !ignore_eos && (token == IM_END_ID || token == ENDOFTEXT_ID)
}

/// How many cache positions (anchor + accepted drafts) to keep after a speculative verify step.
/// Drafts after an EOS/length stop were never emitted and must not leak into the cache; the EOS
/// token itself is replaced by the assistant terminator during finalization rather than stored.
fn spec_rollback_keep(
    accepted_drafts: &[i32],
    max_output_tokens: usize,
    output_tokens_before: usize,
    ignore_eos: bool,
) -> usize {
    let mut out = output_tokens_before;
    for (idx, &tok) in accepted_drafts.iter().enumerate() {
        out += 1;
        if is_eos_token(tok, ignore_eos) {
            return 1 + idx;
        }
        if out >= max_output_tokens {
            return 1 + idx + 1;
        }
    }
    1 + accepted_drafts.len()
}

fn append_snapshot_token(
    model: &EngineModel,
    workspace: &mut EngineWorkspace,
    slot: &mut GpuSlot,
    slot_idx: usize,
    token: i32,
    batched: bool,
) {
    if slot.cache.seq_len() >= slot.cache.max_ctx() {
        warn!(
            "store snapshot: slot {} context full at {}; skipping token append",
            slot_idx,
            slot.cache.max_ctx()
        );
        return;
    }
    let res = if batched {
        let mut c_ref = [&mut slot.cache];
        model.decode_batch_slots(workspace, &mut c_ref, &[token])
    } else {
        model.forward_chunk(workspace, &mut slot.cache, slot_idx, &[token], false, false)
    };
    if let Err(e) = res {
        warn!("store snapshot token append failed on slot {}: {:?}", slot_idx, e);
    }
}

/// Leave the target cache matching the emitted response for stored `previous_response_id`
/// continuation: include the final content token when it was never fed, then close the assistant
/// turn with `<|im_end|>` (or just `<|im_end|>` on EOS, replacing the EOS token).
#[allow(clippy::too_many_arguments)]
fn finalize_store_cache(
    model: &EngineModel,
    workspace: &mut EngineWorkspace,
    slot: &mut GpuSlot,
    slot_idx: usize,
    store: bool,
    hit_eos: bool,
    last_emitted_not_cached: Option<i32>,
    batched: bool,
) {
    if !store {
        return;
    }
    if hit_eos {
        append_snapshot_token(model, workspace, slot, slot_idx, IM_END_ID, batched);
    } else {
        if let Some(tok) = last_emitted_not_cached {
            append_snapshot_token(model, workspace, slot, slot_idx, tok, batched);
        }
        append_snapshot_token(model, workspace, slot, slot_idx, IM_END_ID, batched);
    }
}

struct ActiveJob {
    slot_idx: usize,
    resp_id: String,
    next_tok: i32,
    output_tokens: usize,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    presence_penalty: f32,
    seen_tokens: std::collections::HashSet<i32>,
    store: bool,
    ignore_eos: bool,
    use_dflash: bool,
    df_steps: usize,
    df_acc_total: usize,
    use_mtp: bool,
    mtp_drafts: Vec<i32>,
    mtp_steps: usize,
    mtp_acc_total: usize,
    sam_steps: usize,
    sam_acc_total: usize,
    prefix_cached: usize,
    prefill_ms: f64,
    decode_t0: Instant,
    token_tx: mpsc::UnboundedSender<JobEvent>,
    finalize_tx: Option<tokio::sync::oneshot::Sender<FinalizeHandle>>,
}

/// A job that owns a GPU slot and is still prefilling its prompt.
/// Prefill runs in chunks interleaved with decode steps (see `SchedulerConfig`),
/// so decoding agents are never frozen for a whole prompt.
struct PrefillJob {
    job: InferenceJob,
    slot_idx: usize,
    off: usize,
    prefix_matched: usize,
    use_dflash: bool,
    use_mtp: bool,
    want_sys_snap: bool,
    vision_emb: Option<crate::cuda::DeviceBuf>,
    has_vision: bool,
    admitted_at: Instant,
    compute_ms: f64,
    admit_seq: u64,
}

impl PrefillJob {
    fn remaining(&self) -> usize {
        self.job.delta_tokens.len().saturating_sub(self.off)
    }
}

/// Chunked-prefill policy.
#[derive(Clone, Copy, Debug)]
pub struct SchedulerConfig {
    /// Max prefill tokens per step (across sequences) while other agents are decoding.
    /// Smaller = less decode jitter, larger = more efficient prefill.
    pub prefill_chunk_busy: usize,
    /// Target share of GPU time spent on prefill while agents are decoding (0.05..=1.0).
    /// 1.0 = prefill always runs when pending (one chunk per decode step).
    pub prefill_share: f64,
    /// Max tokens packed into one prefill forward pass (across sequences) when no agent is
    /// decoding. Also sizes the activation workspace (PREFILL_CHUNK..=4096).
    pub prefill_batch_tokens: usize,
    /// Enable CPU Suffix Automaton (SAM-Decoding) speculative drafting.
    pub use_suffix: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self { prefill_chunk_busy: 2048, prefill_share: 1.0, prefill_batch_tokens: 8192, use_suffix: false }
    }
}

struct GpuSlot {
    cache: EngineCache,
    df_cache: Option<DFlash2Cache>,
    mtp_cache: Option<MtpCache>,
    sam: SuffixAutomaton,
    busy: bool,
    resident_resp_id: Option<String>,
    last_used: u64,
}

struct PrefixEntry {
    tokens: Vec<i32>,
    salt: Option<String>,
    snapshot: EngineSnapshot,
    df_snapshot: Option<DFlash2Snapshot>,
    mtp_snapshot: Option<MtpSnapshot>,
    last_used: u64,
}

const MAX_SYSTEM_PREFIXES: usize = 8;
/// Sequences per packed prefill pass (bounded by the 8 logits rows of `verify_logits`).
const MAX_PREFILL_SEQS: usize = 8;
/// Upper bound for the packed prefill workspace (MoE activation scratch is sized for this).
const MAX_PREFILL_BATCH_TOKENS: usize = 16384;
const MAX_TURN_PREFIXES: usize = 24;
const MAX_TURN_PREFIX_BYTES: usize = 24 * 1024 * 1024 * 1024; // 24 GiB cap (auto-scaled down when host RAM is tight)
const DEFAULT_MAX_QUEUED_JOBS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    QueueFull,
    Closed,
}

fn read_mem_available_bytes() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Evict LRU turn-prefix entries BEFORE allocating a new large snapshot so host RAM never spikes past `max_bytes`.
fn evict_turn_prefix_before_snapshot(
    turn_cache: &mut Vec<PrefixEntry>,
    seq_len: usize,
    max_bytes: usize,
) {
    // Conservative upper bound (~16 KiB/tok FP8 QSA KV + 64 MiB SSM/metadata)
    let est_new_bytes = seq_len.saturating_mul(16 * 1024).saturating_add(64 * 1024 * 1024);
    loop {
        let total_bytes: usize = turn_cache.iter().map(|e| e.snapshot.len_bytes()).sum();
        if turn_cache.is_empty() || total_bytes.saturating_add(est_new_bytes) <= max_bytes {
            break;
        }
        if let Some((lru, _)) = turn_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            turn_cache.remove(lru);
        } else {
            break;
        }
    }
}

fn insert_system_prefix(
    sys_cache: &mut Vec<PrefixEntry>,
    tokens: Vec<i32>,
    salt: Option<String>,
    snapshot: EngineSnapshot,
    df_snapshot: Option<DFlash2Snapshot>,
    mtp_snapshot: Option<MtpSnapshot>,
    tick: u64,
) {
    if let Some(e) = sys_cache.iter_mut().find(|e| e.salt == salt && e.tokens == tokens) {
        e.last_used = tick;
        if e.df_snapshot.is_none() && df_snapshot.is_some() {
            e.df_snapshot = df_snapshot;
        }
        if e.mtp_snapshot.is_none() && mtp_snapshot.is_some() {
            e.mtp_snapshot = mtp_snapshot;
        }
        return;
    }
    if sys_cache.len() >= MAX_SYSTEM_PREFIXES {
        if let Some((lru, _)) = sys_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            sys_cache.remove(lru);
        }
    }
    sys_cache.push(PrefixEntry {
        tokens,
        salt,
        snapshot,
        df_snapshot,
        mtp_snapshot,
        last_used: tick,
    });
}

fn insert_turn_prefix(
    turn_cache: &mut Vec<PrefixEntry>,
    tokens: Vec<i32>,
    salt: Option<String>,
    snapshot: EngineSnapshot,
    df_snapshot: Option<DFlash2Snapshot>,
    mtp_snapshot: Option<MtpSnapshot>,
    tick: u64,
    max_bytes: usize,
) {
    if let Some(e) = turn_cache.iter_mut().find(|e| e.salt == salt && e.tokens == tokens) {
        e.last_used = tick;
        if e.df_snapshot.is_none() && df_snapshot.is_some() {
            e.df_snapshot = df_snapshot;
        }
        if e.mtp_snapshot.is_none() && mtp_snapshot.is_some() {
            e.mtp_snapshot = mtp_snapshot;
        }
        return;
    }
    let ancestor = turn_cache
        .iter()
        .enumerate()
        .filter(|(_, e)| e.salt == salt && e.tokens.len() < tokens.len() && tokens.starts_with(&e.tokens))
        .max_by_key(|(_, e)| e.tokens.len())
        .map(|(i, _)| i);
    if let Some(idx) = ancestor {
        turn_cache[idx] = PrefixEntry {
            tokens,
            salt,
            snapshot,
            df_snapshot,
            mtp_snapshot,
            last_used: tick,
        };
    } else {
        turn_cache.push(PrefixEntry {
            tokens,
            salt,
            snapshot,
            df_snapshot,
            mtp_snapshot,
            last_used: tick,
        });
    }

    // Enforce count & memory budget (LRU eviction)
    loop {
        let total_bytes: usize = turn_cache.iter().map(|e| e.snapshot.len_bytes()).sum();
        if turn_cache.len() <= MAX_TURN_PREFIXES && (total_bytes <= max_bytes || turn_cache.len() <= 1) {
            break;
        }
        if let Some((lru, _)) = turn_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            turn_cache.remove(lru);
        } else {
            break;
        }
    }
}

pub struct BatchSchedulerHandle {
    pub job_tx: mpsc::UnboundedSender<InferenceJob>,
    pub store: Arc<StdMutex<ResponseStore>>,
    pub max_context: usize,
    queued: Arc<AtomicUsize>,
    max_queued: usize,
}

impl BatchSchedulerHandle {
    pub fn is_healthy(&self) -> bool {
        !crate::cuda::is_gpu_dead() && !self.job_tx.is_closed()
    }

    pub fn submit(&self, job: InferenceJob) -> Result<(), SubmitError> {
        if !self.is_healthy() {
            return Err(SubmitError::Closed);
        }
        let mut cur = self.queued.load(Ordering::Acquire);
        loop {
            if cur >= self.max_queued {
                return Err(SubmitError::QueueFull);
            }
            match self.queued.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
        if self.job_tx.send(job).is_err() {
            self.queued.fetch_sub(1, Ordering::AcqRel);
            return Err(SubmitError::Closed);
        }
        Ok(())
    }
}

fn check_fatal_gpu_and_exit(
    active: &mut Vec<ActiveJob>,
    prefilling: &mut Vec<PrefillJob>,
    pending: &mut VecDeque<InferenceJob>,
) {
    let _ = crate::cuda::check_last_error();
    if !crate::cuda::is_gpu_dead() {
        return;
    }
    let code = crate::cuda::fatal_gpu_error_code().unwrap_or(-1);
    error!(
        "FATAL unrecoverable CUDA error (code={}); failing in-flight jobs, marking /health 503, and exiting so supervisor can restart",
        code
    );
    let msg = format!("fatal GPU error (CUDA code {}); server restarting", code);
    for a in active.drain(..) {
        let _ = a.token_tx.send(JobEvent::Error(msg.clone()));
    }
    for p in prefilling.drain(..) {
        let _ = p.job.token_tx.send(JobEvent::Error(msg.clone()));
    }
    for j in pending.drain(..) {
        let _ = j.token_tx.send(JobEvent::Error(msg.clone()));
    }
    std::thread::sleep(std::time::Duration::from_millis(250));
    std::process::exit(1);
}

pub fn spawn_scheduler(
    model: EngineModel,
    dflash: Option<(DFlash2Model, usize)>,
    mtp: Option<(MtpModel, usize)>,
    max_context: usize,
    max_slots: usize,
    max_stored_responses: usize,
    config: SchedulerConfig,
    telemetry: Arc<Telemetry>,
) -> Result<BatchSchedulerHandle> {
    let max_slots = max_slots.clamp(1, 8);
    let prefill_batch_tokens = config.prefill_batch_tokens.clamp(PREFILL_CHUNK, MAX_PREFILL_BATCH_TOKENS);
    let prefill_chunk_busy = config.prefill_chunk_busy.clamp(16, prefill_batch_tokens);
    let prefill_share = config.prefill_share.clamp(0.05, 1.0);
    let use_suffix = config.use_suffix;
    let df_num_experts = model.config().num_experts;
    let df_trim_thresh: f32 = std::env::var("TORTOISE_DFLASH_TRIM_THRESH")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.50);
    let df_max_batch: usize = std::env::var("TORTOISE_DFLASH_MAX_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8)
        .clamp(1, 8);
    let df_batch_blk_override: Option<usize> = std::env::var("TORTOISE_DFLASH_BATCH_BLK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(2, 8));
    let df_batch_blk_default = |b: usize, num_experts: usize| -> usize {
        if num_experts >= 512 {
            // 512-expert models (Flash-Next):
            // - B=3..=4: per-slot varlen adaptive drafting up to blk_sz=6 (T<=24) lifts C4 from 100.7 -> 112.6 tok/s.
            // - B=2 and B>=5: fixed blk_sz=4 (T<=32) lifts C8 from 128.3 -> 142.7-148.2 tok/s.
            if (3..=4).contains(&b) { 6 } else { 4 }
        } else if b <= 2 {
            // Qwen4-35B-A3B: fixed blk_sz=4 batched DFlash2 at B=2 avoids varlen capture overhead and lifts C2 to ~179+ tok/s.
            4
        } else if b <= 4 {
            // Qwen4-35B-A3B: per-slot varlen adaptive up to blk_sz=8 at B=3..4 lifts C4!
            8
        } else {
            // Qwen4-35B-A3B: per-slot varlen adaptive up to blk_sz=6 at B=5..8 lifts C8!
            6
        }
    };
    // Decode time earns prefill credit at this rate (share 0.5 -> 1 ms decode buys 1 ms prefill).
    let credit_rate = if prefill_share >= 1.0 { f64::INFINITY } else { prefill_share / (1.0 - prefill_share) };
    let max_queued: usize = std::env::var("TORTOISE_MAX_QUEUE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_QUEUED_JOBS)
        .max(1);
    let queued = Arc::new(AtomicUsize::new(0));
    let queued_bg = queued.clone();
    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<InferenceJob>();

    let mut workspace = model.new_workspace(prefill_batch_tokens, max_context)?;
    let mut df_ws = if let Some((ref df, _)) = dflash {
        Some(DFlash2Workspace::new(&df.config, prefill_batch_tokens, df.hot_vocab)?)
    } else {
        None
    };
    let model_h = model.hidden_size();
    let hc_dim = model.hc_dim();
    let mtp_ws = if mtp.is_some() {
        Some(MtpWorkspace::new(model.config(), PREFILL_CHUNK)?)
    } else {
        None
    };
    let is_flash_next = model.config().num_experts >= 512;
    let (full_slots, short_slot_ctx) = if is_flash_next
        && !crate::arch::qwen4::kv_q4_enabled()
        && max_context > 32768
        && max_slots > 4
    {
        (4, 32768usize.min(max_context))
    } else if !is_flash_next
        && !crate::arch::qwen4::kv_q4_enabled()
        && max_context > 270_336
        && max_slots > 2
    {
        (2, 270_336usize.min(max_context))
    } else {
        (max_slots, max_context)
    };
    let mut slots = Vec::with_capacity(max_slots);
    for slot_i in 0..max_slots {
        let slot_ctx = if slot_i < full_slots { max_context } else { short_slot_ctx };
        slots.push(GpuSlot {
            cache: model.new_cache(slot_ctx)?,
            df_cache: if let Some((ref df, _)) = dflash { Some(DFlash2Cache::new(&df.config)?) } else { None },
            mtp_cache: if mtp.is_some() { Some(MtpCache::new(model.config(), slot_ctx)?) } else { None },
            sam: SuffixAutomaton::new(if use_suffix { 65536 } else { 16 }),
            busy: false,
            resident_resp_id: None,
            last_used: 0,
        });
    }
    let max_turn_prefix_bytes = match read_mem_available_bytes() {
        Some(avail) => {
            // Keep at least 6 GiB of host RAM headroom so 256K snapshots never trigger OOM on 128 GB UMA.
            let headroom = 6 * 1024 * 1024 * 1024usize;
            avail
                .saturating_sub(headroom)
                .clamp(4 * 1024 * 1024 * 1024, MAX_TURN_PREFIX_BYTES)
        }
        None => MAX_TURN_PREFIX_BYTES,
    };
    let store = Arc::new(StdMutex::new(ResponseStore::new(max_stored_responses, max_turn_prefix_bytes)));
    let store_bg = store.clone();
    if full_slots < max_slots {
        info!(
            "Qwen4 Continuous Batching Scheduler ready: {} resident GPU slots ({}x{} + {}x{} tiered KV, prefix_cache_cap={:.1} GiB, chunked+batched prefill: batch_tokens={}, busy_tokens={}, share={:.2})",
            max_slots, full_slots, max_context, max_slots - full_slots, short_slot_ctx,
            max_turn_prefix_bytes as f64 / (1024.0 * 1024.0 * 1024.0), prefill_batch_tokens, prefill_chunk_busy, prefill_share
        );
    } else {
        info!(
            "Qwen4 Continuous Batching Scheduler ready: {} resident GPU slots (max_context={}, prefix_cache_cap={:.1} GiB, chunked+batched prefill: batch_tokens={}, busy_tokens={}, share={:.2})",
            max_slots, max_context, max_turn_prefix_bytes as f64 / (1024.0 * 1024.0 * 1024.0), prefill_batch_tokens, prefill_chunk_busy, prefill_share
        );
    }

    std::thread::Builder::new()
        .name("qwen4-gpu-scheduler".to_string())
        .spawn(move || {
            if let Err(e) = crate::cuda::init_device(0) {
                error!("FATAL: qwen4-gpu-scheduler cuda::init_device(0) failed: {:?}", e);
                crate::cuda::mark_gpu_dead(-1);
                return;
            }
            let mut pending: VecDeque<InferenceJob> = VecDeque::new();
            let mut active: Vec<ActiveJob> = Vec::new();
            let mut prefilling: Vec<PrefillJob> = Vec::new();
            let mut sys_prefix_cache: Vec<PrefixEntry> = Vec::new();
            let mut turn_prefix_cache: Vec<PrefixEntry> = Vec::new();
            let prefix_cache_enabled = crate::gen_defaults::prefix_cache_enabled();
            if !prefix_cache_enabled {
                info!("Prefix caching disabled");
            }
            let mut tick: u64 = 0;
            // Prefill credit in ms: decode steps earn it, prefill chunks spend it (only while agents decode).
            let mut prefill_credit_ms: f64 = 0.0;
            let mut last_tel_push = Instant::now();

            let push_tel = |slots: &[GpuSlot], active: &[ActiveJob], prefilling: &[PrefillJob], pending: &VecDeque<InferenceJob>| {
                let state = if !active.is_empty() {
                    "decoding"
                } else if !prefilling.is_empty() {
                    "prefilling"
                } else {
                    "idle"
                };
                let (out_toks, max_out, elapsed_s) = if let Some(a) = active.first() {
                    (a.output_tokens, a.max_output_tokens, a.decode_t0.elapsed().as_secs_f64())
                } else if let Some(p) = prefilling.first() {
                    (p.off, p.job.delta_tokens.len(), p.admitted_at.elapsed().as_secs_f64())
                } else {
                    (0, 0, 0.0)
                };
                let slot_snaps: Vec<SlotSnapshot> = slots
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let act = active.iter().find(|a| a.slot_idx == i);
                        SlotSnapshot {
                            id: i + 1,
                            busy: s.busy,
                            seq_len: s.cache.seq_len(),
                            max_ctx: s.cache.max_ctx(),
                            resp_id: act.map(|a| a.resp_id.clone()).or_else(|| s.resident_resp_id.clone()),
                            output_tokens: act.map(|a| a.output_tokens).unwrap_or(0),
                            max_output_tokens: act.map(|a| a.max_output_tokens).unwrap_or(0),
                        }
                    })
                    .collect();
                telemetry.update_scheduler_state(
                    active.len() + prefilling.len(),
                    pending.len(),
                    ActiveBanner {
                        state: state.to_string(),
                        output_tokens: out_toks,
                        max_output_tokens: max_out,
                        active_sessions: active.len() + prefilling.len(),
                        elapsed_s,
                    },
                    slot_snaps,
                );
            };

            loop {
                // 1. Wait if idle, else drain all newly arrived concurrent requests
                if active.is_empty() && pending.is_empty() && prefilling.is_empty() {
                    push_tel(&slots, &active, &prefilling, &pending);
                    last_tel_push = Instant::now();
                    match job_rx.blocking_recv() {
                        Some(j) => pending.push_back(j),
                        None => break,
                    }
                } else if last_tel_push.elapsed().as_millis() >= 150 {
                    push_tel(&slots, &active, &prefilling, &pending);
                    last_tel_push = Instant::now();
                }
                while let Ok(j) = job_rx.try_recv() {
                    pending.push_back(j);
                }

                // 2. Admit all pending jobs into free GPU slots (capacity-aware for tiered KV slots)
                while let Some(front) = pending.front() {
                    let prev_snapshot_len = if front.prompt_logprobs_tx.is_none() {
                        front
                            .previous_response_id
                            .as_ref()
                            .and_then(|id| {
                                store_bg
                                    .lock()
                                    .unwrap()
                                    .get(id)
                                    .map(|s| s.snapshot.seq_len())
                            })
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let base_prompt_len = if front.previous_response_id.is_some() {
                        prev_snapshot_len.saturating_add(front.delta_tokens.len())
                    } else {
                        front.delta_tokens.len()
                    };
                    let needed_ctx = if front.prompt_logprobs_tx.is_some() {
                        front.delta_tokens.len().saturating_add(16).min(max_context)
                    } else {
                        needed_context_tokens(base_prompt_len, front.max_output_tokens).min(max_context)
                    };
                    if !slots.iter().any(|s| !s.busy && s.cache.max_ctx() >= needed_ctx) {
                        break;
                    }
                    let target_ctx = if front.prompt_logprobs_tx.is_some() {
                        needed_ctx
                    } else {
                        target_context_tokens(base_prompt_len, front.max_output_tokens, max_context)
                    };
                    let selection_ctx = if slots.iter().any(|s| !s.busy && s.cache.max_ctx() >= target_ctx) {
                        target_ctx
                    } else {
                        needed_ctx
                    };
                    let mut job = pending.pop_front().unwrap();
                    queued_bg.fetch_sub(1, Ordering::AcqRel);
                    if job.prompt_logprobs_tx.is_none() && job.token_tx.is_closed() {
                        info!("job_cancelled_queued resp={}", job.resp_id);
                        continue;
                    }
                    tick += 1;

                    let chosen_slot = if let Some(ref prev_id) = job.previous_response_id {
                        slots
                            .iter()
                            .enumerate()
                            .find(|(_, s)| !s.busy && s.cache.max_ctx() >= selection_ctx && s.resident_resp_id.as_deref() == Some(prev_id.as_str()))
                            .map(|(i, _)| i)
                    } else {
                        None
                    }
                    .unwrap_or_else(|| {
                        // Prefer smallest-capacity free slot that fits, reusing lowest slot indices first
                        // so captured CUDA graphs on slots [0..k] stay warm across repeated rounds.
                        slots
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| !s.busy && s.cache.max_ctx() >= selection_ctx)
                            .min_by_key(|(i, s)| (s.cache.max_ctx(), s.resident_resp_id.is_some(), *i))
                            .map(|(i, _)| i)
                            .unwrap()
                    });

                    let base_prompt_len = if job.previous_response_id.is_some() {
                        prev_snapshot_len.saturating_add(job.delta_tokens.len())
                    } else {
                        job.delta_tokens.len()
                    };
                    if job.prompt_logprobs_tx.is_none() {
                        let clamped = slot_max_output_tokens(
                            job.max_output_tokens,
                            slots[chosen_slot].cache.max_ctx(),
                            base_prompt_len,
                            job.store,
                        );
                        if clamped == 0 {
                            let _ = job.token_tx.send(JobEvent::Error(format!(
                                "context_length_exceeded: prompt ({} tokens) leaves no room for output in slot context {}",
                                base_prompt_len,
                                slots[chosen_slot].cache.max_ctx()
                            )));
                            continue;
                        }
                        if clamped < job.max_output_tokens {
                            info!(
                                "clamped max_output_tokens resp={} from {} to {} (slot_ctx={} prompt={})",
                                job.resp_id,
                                job.max_output_tokens,
                                clamped,
                                slots[chosen_slot].cache.max_ctx(),
                                base_prompt_len
                            );
                            job.max_output_tokens = clamped;
                        }
                    }

                    let slot = &mut slots[chosen_slot];
                    if let Some(lp_tx) = job.prompt_logprobs_tx.take() {
                        slot.busy = true;
                        slot.last_used = tick;
                        slot.resident_resp_id = None;
                        let res = model
                            .compute_prompt_logprobs(&mut workspace, &mut slot.cache, &job.delta_tokens)
                            .map_err(|e| e.to_string());
                        slot.busy = false;
                        let _ = lp_tx.send(res);
                        continue;
                    }
                    slot.busy = true;
                    slot.last_used = tick;

                    let has_vision = !job.images.is_empty();
                    let mut use_dflash = dflash.is_some() && !has_vision;
                    let mut use_mtp = mtp.is_some() && !has_vision;
                    if has_vision {
                        job.cache_prompt = false;
                    }
                    let mut prefix_matched = 0usize;
                    let cache_ready = if let Some(ref prev_id) = job.previous_response_id {
                        if slot.resident_resp_id.as_deref() == Some(prev_id.as_str()) {
                            // Finalized store tokens (last token + `<|im_end|>`) are only ingested into
                            // the target cache, so reuse the resident target cache but skip stale draft caches.
                            use_dflash = false;
                            use_mtp = false;
                            if let Some(ref mut dc) = slot.df_cache {
                                dc.reset();
                            }
                            if let Some(ref mut mc) = slot.mtp_cache {
                                mc.reset();
                            }
                            Ok(())
                        } else {
                            use_dflash = false;
                            use_mtp = false;
                            let guard = store_bg.lock().unwrap();
                            if let Some(stored) = guard.get(prev_id) {
                                slot.cache.restore(&stored.snapshot)
                            } else {
                                Err(anyhow::anyhow!("previous_response_not_found: {}", prev_id))
                            }
                        }
                    } else if !prefix_cache_enabled || !job.cache_prompt {
                        if let Some(ref mut dc) = slot.df_cache {
                            dc.reset();
                        }
                        if let Some(ref mut mc) = slot.mtp_cache {
                            mc.reset();
                        }
                        slot.cache.reset()
                    } else {
                        // Search BOTH pinned system_tools cache and per-agent turn cache for longest prefix match
                        let best_turn = turn_prefix_cache
                            .iter()
                            .enumerate()
                            .filter(|(_, e)| {
                                e.salt == job.cache_salt
                                    && e.tokens.len() < job.delta_tokens.len()
                                    && job.delta_tokens.starts_with(&e.tokens)
                            })
                            .max_by_key(|(_, e)| e.tokens.len())
                            .map(|(i, e)| (i, e.tokens.len()));
                        let best_sys = sys_prefix_cache
                            .iter()
                            .enumerate()
                            .filter(|(_, e)| {
                                e.salt == job.cache_salt
                                    && e.tokens.len() < job.delta_tokens.len()
                                    && job.delta_tokens.starts_with(&e.tokens)
                            })
                            .max_by_key(|(_, e)| e.tokens.len())
                            .map(|(i, e)| (i, e.tokens.len()));

                        let chosen = match (best_turn, best_sys) {
                            (Some((ti, tl)), Some((si, sl))) => {
                                if tl >= sl { Some((false, ti)) } else { Some((true, si)) }
                            }
                            (Some((ti, _)), None) => Some((false, ti)),
                            (None, Some((si, _))) => Some((true, si)),
                            (None, None) => None,
                        };

                        if let Some((is_sys, idx)) = chosen {
                            let rt0 = Instant::now();
                            let entry = if is_sys { &mut sys_prefix_cache[idx] } else { &mut turn_prefix_cache[idx] };
                            entry.last_used = tick;
                            let matched = entry.tokens.len();
                            let r = slot.cache.restore(&entry.snapshot);
                            if r.is_ok() {
                                prefix_matched = matched;
                                if use_dflash {
                                    if let (Some(ref ds), Some(ref mut dc)) = (&entry.df_snapshot, &mut slot.df_cache) {
                                        if dc.restore(ds).is_err() {
                                            use_dflash = false;
                                        }
                                    } else {
                                        use_dflash = false;
                                    }
                                }
                                if use_mtp {
                                    if let (Some(ref ms), Some(ref mut mc)) = (&entry.mtp_snapshot, &mut slot.mtp_cache) {
                                        if mc.restore(ms).is_err() {
                                            use_mtp = false;
                                        }
                                    } else {
                                        use_mtp = false;
                                    }
                                }
                                info!(
                                    "prefix_cache_hit resp={} kind={} matched={}/{} ({:.1}% saved, restore={:.1}ms)",
                                    job.resp_id,
                                    if is_sys { "system_tools" } else { "turn" },
                                    prefix_matched,
                                    job.delta_tokens.len(),
                                    100.0 * prefix_matched as f64 / job.delta_tokens.len() as f64,
                                    rt0.elapsed().as_secs_f64() * 1000.0
                                );
                                r
                            } else {
                                warn!(
                                    "prefix_cache_restore_failed resp={} kind={} matched={} err={:#}; falling back to cold prefill",
                                    job.resp_id,
                                    if is_sys { "system_tools" } else { "turn" },
                                    matched,
                                    r.as_ref().err().unwrap()
                                );
                                prefix_matched = 0;
                                if let Some(ref mut dc) = slot.df_cache {
                                    dc.reset();
                                }
                                if let Some(ref mut mc) = slot.mtp_cache {
                                    mc.reset();
                                }
                                slot.cache.reset()
                            }
                        } else {
                            if let Some(ref mut dc) = slot.df_cache {
                                dc.reset();
                            }
                            if let Some(ref mut mc) = slot.mtp_cache {
                                mc.reset();
                            }
                            slot.cache.reset()
                        }
                    };

                    if let Err(e) = cache_ready {
                        slot.busy = false;
                        slot.resident_resp_id = None;
                        let _ = job.token_tx.send(JobEvent::Error(e.to_string()));
                        continue;
                    }

                    let vision_emb = if has_vision {
                        let imgs = std::mem::take(&mut job.images);
                        let mut encoded: Vec<crate::cuda::DeviceBuf> = Vec::with_capacity(imgs.len());
                        let mut total_bytes = 0usize;
                        let mut enc_err: Option<String> = None;
                        for img in &imgs {
                            match model.encode_image_patches(img) {
                                Ok(buf) => {
                                    total_bytes += buf.len_bytes();
                                    encoded.push(buf);
                                }
                                Err(e) => {
                                    enc_err = Some(format!("Vision encoding failed: {}", e));
                                    break;
                                }
                            }
                        }
                        if let Some(msg) = enc_err {
                            slot.busy = false;
                            slot.resident_resp_id = None;
                            let _ = job.token_tx.send(JobEvent::Error(msg));
                            continue;
                        }
                        if encoded.len() == 1 {
                            Some(encoded.pop().unwrap())
                        } else {
                            match crate::cuda::DeviceBuf::alloc(total_bytes.max(16)) {
                                Ok(cat) => {
                                    let mut off_b = 0usize;
                                    let mut copy_ok = true;
                                    for buf in &encoded {
                                        let nb = buf.len_bytes();
                                        let dst = unsafe { cat.as_mut_u8_ptr().add(off_b) as *mut std::ffi::c_void };
                                        if buf.copy_to_raw_device(dst, nb).is_err() {
                                            copy_ok = false;
                                            break;
                                        }
                                        off_b += nb;
                                    }
                                    if !copy_ok {
                                        slot.busy = false;
                                        slot.resident_resp_id = None;
                                        let _ = job.token_tx.send(JobEvent::Error("Vision embedding concat failed".to_string()));
                                        continue;
                                    }
                                    Some(cat)
                                }
                                Err(e) => {
                                    slot.busy = false;
                                    slot.resident_resp_id = None;
                                    let _ = job.token_tx.send(JobEvent::Error(e.to_string()));
                                    continue;
                                }
                            }
                        }
                    } else {
                        None
                    };
                    if has_vision {
                        slot.cache.set_rope_delta(job.rope_delta);
                    }

                    if use_suffix && !has_vision {
                        if job.previous_response_id.is_none() {
                            slot.sam.reset();
                        }
                        slot.sam.extend_slice(&job.delta_tokens);
                    }

                    // Queue for chunked prefill (no forward pass here, so decoding agents keep running).
                    // The slot's cache no longer matches any stored response once prefill starts.
                    slot.resident_resp_id = None;
                    if job.delta_tokens.len() <= prefix_matched {
                        slot.busy = false;
                        let _ = job.token_tx.send(JobEvent::Error("empty_prompt: nothing to prefill".to_string()));
                        continue;
                    }
                    let want_sys_snap = job.cache_prompt
                        && !has_vision
                        && job.previous_response_id.is_none()
                        && job.system_prefix_len >= 512
                        && job.system_prefix_len < job.delta_tokens.len()
                        && prefix_matched < job.system_prefix_len;
                    prefilling.push(PrefillJob {
                        job,
                        slot_idx: chosen_slot,
                        off: prefix_matched,
                        prefix_matched,
                        use_dflash,
                        use_mtp,
                        want_sys_snap,
                        vision_emb,
                        has_vision,
                        admitted_at: Instant::now(),
                        compute_ms: 0.0,
                        admit_seq: tick,
                    });
                }

                // Drop prefilling jobs whose client disconnected
                prefilling.retain(|p| {
                    if p.job.token_tx.is_closed() {
                        info!(
                            "job_cancelled_prefill resp={} slot={} at={}/{}",
                            p.job.resp_id, p.slot_idx, p.off, p.job.delta_tokens.len()
                        );
                        slots[p.slot_idx].busy = false;
                        slots[p.slot_idx].resident_resp_id = None;
                        false
                    } else {
                        true
                    }
                });
                if prefilling.is_empty() {
                    prefill_credit_ms = 0.0;
                }

                // 2b. Run ONE prefill step, interleaved with decode steps.
                //     The step packs chunks from SEVERAL prefilling jobs into one forward pass
                //     (shortest-remaining-first), up to a token budget:
                //     - No agent decoding: `prefill_batch_tokens`, no throttling.
                //     - Agents decoding: `prefill_chunk_busy`, and only while prefill credit >= 0
                //       (decode time earns credit at `credit_rate`, prefill time spends it).
                //     DFlash jobs are prefilled alone (their draft cache ingests per-sequence taps).
                let decoders_waiting = !active.is_empty();
                if !prefilling.is_empty() && (!decoders_waiting || prefill_credit_ms >= 0.0) {
                    let mut order: Vec<usize> = (0..prefilling.len()).collect();
                    order.sort_by_key(|&i| (prefilling[i].remaining(), prefilling[i].admit_seq));

                    // plan entries: (index into `prefilling`, chunk start, chunk end)
                    let mut plan: Vec<(usize, usize, usize)> = Vec::new();
                    let mut budget = if decoders_waiting { prefill_chunk_busy } else { prefill_batch_tokens };
                    for &i in &order {
                        if budget == 0 || plan.len() >= MAX_PREFILL_SEQS {
                            break;
                        }
                        let p = &prefilling[i];
                        if p.has_vision && !plan.is_empty() {
                            continue;
                        }
                        let cap = budget;
                        let total = p.job.delta_tokens.len();
                        let mut end = (p.off + cap).min(total);
                        if p.want_sys_snap && p.off < p.job.system_prefix_len && end > p.job.system_prefix_len {
                            end = p.job.system_prefix_len;
                        }
                        plan.push((i, p.off, end));
                        budget -= end - p.off;
                        if p.has_vision {
                            break;
                        }
                    }
                    let step_tokens: usize = plan.iter().map(|&(_, off, end)| end - off).sum();
                    let plan_has_vision = plan.iter().any(|&(pi, _, _)| prefilling[pi].has_vision);
                    let plan_finishing = plan
                        .iter()
                        .filter(|&&(pi, _, end)| end == prefilling[pi].job.delta_tokens.len())
                        .count();
                    static MIXED_PREFILL_DECODE_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let mixed_enabled = *MIXED_PREFILL_DECODE_ENV.get_or_init(|| {
                        std::env::var("TORTOISE_MIXED_PREFILL_DECODE").as_deref() != Ok("0")
                    });
                    let mixed_decode = mixed_enabled
                        && decoders_waiting
                        && !plan_has_vision
                        && active.len() <= 8
                        && plan_finishing + active.len() <= DFLASH_BLOCK_SIZE
                        && step_tokens + active.len() <= prefill_batch_tokens
                        && active.iter().all(|a| {
                            !a.use_mtp
                                && slots[a.slot_idx].cache.rope_delta() == 0
                                && slots[a.slot_idx].cache.seq_len() + 1 <= slots[a.slot_idx].cache.max_ctx()
                        });
                    let batched = plan.len() > 1 || mixed_decode;
                    let mut mixed_dec_starts: [usize; 8] = [0; 8];
                    let mut mixed_dec_toks: [i32; 8] = [0; 8];
                    let mixed_dec_count = if mixed_decode { active.len() } else { 0 };
                    if mixed_decode {
                        for (i, a) in active.iter().enumerate() {
                            mixed_dec_starts[i] = slots[a.slot_idx].cache.seq_len();
                            mixed_dec_toks[i] = a.next_tok;
                        }
                    }

                    let ct0 = Instant::now();
                    let mut res = if !batched {
                        let (pi, off, end) = plan[0];
                        let p = &prefilling[pi];
                        let slot = &mut slots[p.slot_idx];
                        let total = p.job.delta_tokens.len();
                        let is_last = end == total;
                        let chunk_start = slot.cache.seq_len();
                        let df_keep_start = total.saturating_sub(DFLASH_SLIDING_WINDOW);
                        let need_dflash_taps = p.use_dflash && end > df_keep_start;
                        let r = if p.has_vision {
                            let img_offset = p.job.delta_tokens[..off]
                                .iter()
                                .filter(|&&t| t == crate::tokenizer::IMAGE_PAD_ID || t == crate::tokenizer::VIDEO_PAD_ID)
                                .count();
                            let positions: Vec<i32> = p.job.delta_tokens[off..end]
                                .iter()
                                .enumerate()
                                .filter_map(|(idx, &t)| {
                                    if t == crate::tokenizer::IMAGE_PAD_ID || t == crate::tokenizer::VIDEO_PAD_ID {
                                        Some(idx as i32)
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            let vis_arg = p.vision_emb.as_ref().map(|buf| (buf, positions.as_slice(), img_offset));
                            let mrope_slice = p.job.mrope_pos.as_ref().map(|mp| &mp[off..end]);
                            model.forward_chunk_with_vision(
                                &mut workspace,
                                &mut slot.cache,
                                p.slot_idx,
                                &p.job.delta_tokens[off..end],
                                is_last,
                                need_dflash_taps,
                                vis_arg,
                                mrope_slice,
                            )
                        } else {
                            model.forward_chunk(
                                &mut workspace,
                                &mut slot.cache,
                                p.slot_idx,
                                &p.job.delta_tokens[off..end],
                                is_last,
                                need_dflash_taps,
                            )
                        };
                        if r.is_ok() && need_dflash_taps {
                            if let (Some((ref df, _)), Some(ref dws), Some(ref mut dc)) = (&dflash, &df_ws, &mut slot.df_cache) {
                                let ingest_start = off.max(df_keep_start);
                                let ingest_n = end - ingest_start;
                                let tap_row_off = ingest_start - off;
                                let taps_ptr = unsafe { (workspace.dflash_taps().as_ptr() as *const u8).add(tap_row_off * 5 * model_h * 2) as *const std::ffi::c_void };
                                let _ = df.ingest_context_ptr(model.cublas(), workspace.dequant_scratch(), dws, dc, taps_ptr, ingest_n, chunk_start + tap_row_off);
                            }
                        }
                        if r.is_ok() && p.use_mtp {
                            if let (Some((ref m, _)), Some(ref mws), Some(ref mut mc)) = (&mtp, &mtp_ws, &mut slot.mtp_cache) {
                                let n = end - off;
                                let mut ok = true;
                                if chunk_start > 0 {
                                    if m.forward(&model, workspace.dequant_scratch(), mws, mc, mc.pending_hyper.as_ptr(), &p.job.delta_tokens[off..off + 1], chunk_start - 1, false).is_err() {
                                        ok = false;
                                    }
                                }
                                if ok && n > 1 {
                                    let mut sub = 0usize;
                                    while sub < n - 1 {
                                        let step = (n - 1 - sub).min(PREFILL_CHUNK);
                                        let h_ptr = unsafe { (workspace.hyper().as_ptr() as *const u8).add(sub * hc_dim * 2) as *const std::ffi::c_void };
                                        if m.forward(&model, workspace.dequant_scratch(), mws, mc, h_ptr, &p.job.delta_tokens[off + 1 + sub..off + 1 + sub + step], chunk_start + sub, false).is_err() {
                                            ok = false;
                                            break;
                                        }
                                        sub += step;
                                    }
                                }
                                if ok && n > 0 {
                                    let last_src = unsafe { (workspace.hyper().as_ptr() as *const u8).add((n - 1) * hc_dim * 2) as *const std::ffi::c_void };
                                    let _ = mc.pending_hyper.copy_from_raw_device(last_src, hc_dim * 2);
                                }
                            }
                        }
                        r
                    } else {
                        // Every job owns a distinct slot, so these mutable cache borrows never alias.
                        let mut cache_ptrs: Vec<*mut EngineCache> = plan
                            .iter()
                            .map(|&(pi, _, _)| &mut slots[prefilling[pi].slot_idx].cache as *mut EngineCache)
                            .collect();
                        let mut chunks: Vec<&[i32]> = plan.iter().map(|&(pi, off, end)| &prefilling[pi].job.delta_tokens[off..end]).collect();
                        let mut need_logits: Vec<bool> = plan.iter().map(|&(pi, _, end)| end == prefilling[pi].job.delta_tokens.len()).collect();
                        let chunk_starts: Vec<usize> = plan.iter().map(|&(pi, _, _)| slots[prefilling[pi].slot_idx].cache.seq_len()).collect();
                        if mixed_decode {
                            for (i, a) in active.iter().enumerate() {
                                cache_ptrs.push(&mut slots[a.slot_idx].cache as *mut EngineCache);
                                chunks.push(&mixed_dec_toks[i..i + 1]);
                                need_logits.push(true);
                            }
                        }
                        let mut cache_refs: Vec<&mut EngineCache> = cache_ptrs.iter_mut().map(|p| unsafe { &mut **p }).collect();
                        let need_any_dflash_taps = plan.iter().any(|&(pi, _, end)| {
                            let p = &prefilling[pi];
                            let total = p.job.delta_tokens.len();
                            p.use_dflash && end > total.saturating_sub(DFLASH_SLIDING_WINDOW)
                        }) || (mixed_decode && active.iter().any(|a| a.use_dflash));
                        let r = model.forward_prefill_batch(&mut workspace, &mut cache_refs, &chunks, &need_logits, need_any_dflash_taps);
                        if r.is_ok() && need_any_dflash_taps {
                            if let (Some((ref df, _)), Some(ref dws)) = (&dflash, &df_ws) {
                                let mut row_off = 0usize;
                                for (k, &(pi, off, end)) in plan.iter().enumerate() {
                                    let n = end - off;
                                    let p = &prefilling[pi];
                                    let total = p.job.delta_tokens.len();
                                    let df_keep_start = total.saturating_sub(DFLASH_SLIDING_WINDOW);
                                    if p.use_dflash && end > df_keep_start {
                                        if let Some(ref mut dc) = slots[p.slot_idx].df_cache {
                                            let ingest_start = off.max(df_keep_start);
                                            let ingest_n = end - ingest_start;
                                            let tap_row_off = row_off + (ingest_start - off);
                                            let taps_ptr = unsafe { (workspace.dflash_taps().as_ptr() as *const u8).add(tap_row_off * 5 * model_h * 2) as *const std::ffi::c_void };
                                            let _ = df.ingest_context_ptr(model.cublas(), workspace.dequant_scratch(), dws, dc, taps_ptr, ingest_n, chunk_starts[k] + (ingest_start - off));
                                        }
                                    }
                                    row_off += n;
                                }
                                if mixed_decode {
                                    for (i, a) in active.iter().enumerate() {
                                        if a.use_dflash {
                                            if let Some(ref mut dc) = slots[a.slot_idx].df_cache {
                                                let taps_ptr = unsafe { (workspace.dflash_taps().as_ptr() as *const u8).add((row_off + i) * 5 * model_h * 2) as *const std::ffi::c_void };
                                                let _ = df.ingest_context_ptr(model.cublas(), workspace.dequant_scratch(), dws, dc, taps_ptr, 1, mixed_dec_starts[i]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if r.is_ok() {
                            if let (Some((ref m, _)), Some(ref mws)) = (&mtp, &mtp_ws) {
                                let mut row_off = 0usize;
                                for (k, &(pi, off, end)) in plan.iter().enumerate() {
                                    let n = end - off;
                                    let p = &prefilling[pi];
                                    if p.use_mtp && n > 0 {
                                        if let Some(ref mut mc) = slots[p.slot_idx].mtp_cache {
                                            let cs = chunk_starts[k];
                                            let mut ok = true;
                                            if cs > 0 {
                                                if m.forward(&model, workspace.dequant_scratch(), mws, mc, mc.pending_hyper.as_ptr(), &p.job.delta_tokens[off..off + 1], cs - 1, false).is_err() {
                                                    ok = false;
                                                }
                                            }
                                            if ok && n > 1 {
                                                let mut sub = 0usize;
                                                while sub < n - 1 {
                                                    let step = (n - 1 - sub).min(PREFILL_CHUNK);
                                                    let h_ptr = unsafe { (workspace.hyper().as_ptr() as *const u8).add((row_off + sub) * hc_dim * 2) as *const std::ffi::c_void };
                                                    if m.forward(&model, workspace.dequant_scratch(), mws, mc, h_ptr, &p.job.delta_tokens[off + 1 + sub..off + 1 + sub + step], cs + sub, false).is_err() {
                                                        ok = false;
                                                        break;
                                                    }
                                                    sub += step;
                                                }
                                            }
                                            if ok {
                                                let last_src = unsafe { (workspace.hyper().as_ptr() as *const u8).add((row_off + n - 1) * hc_dim * 2) as *const std::ffi::c_void };
                                                let _ = mc.pending_hyper.copy_from_raw_device(last_src, hc_dim * 2);
                                            }
                                        }
                                    }
                                    row_off += n;
                                }
                            }
                        }
                        r
                    };
                    // Synchronize so the fair-share accounting sees real GPU time.
                    if res.is_ok() {
                        res = crate::cuda::sync();
                    }
                    let step_ms = ct0.elapsed().as_secs_f64() * 1000.0;
                    if res.is_ok() {
                        telemetry.record_prefill_tokens(step_tokens, step_ms);
                    }
                    if decoders_waiting {
                        prefill_credit_ms -= step_ms;
                    }
                    if batched {
                        info!(
                            "prefill_batch seqs={} tokens={} time={:.1}ms ({:.0} tok/s)",
                            plan.len(), step_tokens, step_ms,
                            if step_ms > 0.0 { step_tokens as f64 / (step_ms / 1000.0) } else { 0.0 }
                        );
                    }

                    if let Err(e) = res {
                        let mut idx: Vec<usize> = plan.iter().map(|&(pi, _, _)| pi).collect();
                        idx.sort_unstable_by(|a, b| b.cmp(a));
                        for pi in idx {
                            let p = prefilling.swap_remove(pi);
                            slots[p.slot_idx].busy = false;
                            slots[p.slot_idx].resident_resp_id = None;
                            let _ = p.job.token_tx.send(JobEvent::Error(e.to_string()));
                        }
                    } else {
                        // (index into `prefilling`, logits row in verify_logits if batched)
                        let mut finished: Vec<(usize, Option<usize>)> = Vec::new();
                        let mut logits_row = 0usize;
                        for &(pi, off, end) in &plan {
                            let p = &mut prefilling[pi];
                            let slot = &mut slots[p.slot_idx];
                            let total = p.job.delta_tokens.len();
                            p.compute_ms += step_ms * (end - off) as f64 / step_tokens.max(1) as f64;
                            if prefix_cache_enabled && p.want_sys_snap && end == p.job.system_prefix_len {
                                if p.job.cache_salt.is_some() {
                                    evict_turn_prefix_before_snapshot(&mut turn_prefix_cache, slot.cache.seq_len(), max_turn_prefix_bytes.saturating_sub(store_bg.lock().unwrap().total_bytes()));
                                }
                                if let Ok(snap) = slot.cache.snapshot() {
                                    let df_snap = if p.use_dflash {
                                        slot.df_cache.as_ref().and_then(|dc| dc.snapshot().ok())
                                    } else {
                                        None
                                    };
                                    let mtp_snap = if p.use_mtp {
                                        slot.mtp_cache.as_ref().and_then(|mc| mc.snapshot().ok())
                                    } else {
                                        None
                                    };
                                    if p.job.cache_salt.is_some() {
                                        info!("prefix_cache_save resp={} kind=salted_replay tokens={}", p.job.resp_id, end);
                                        insert_turn_prefix(&mut turn_prefix_cache, p.job.delta_tokens[..end].to_vec(), p.job.cache_salt.clone(), snap, df_snap, mtp_snap, tick, max_turn_prefix_bytes);
                                    } else {
                                        info!("prefix_cache_save resp={} kind=system_tools tokens={} (pinned)", p.job.resp_id, end);
                                        insert_system_prefix(&mut sys_prefix_cache, p.job.delta_tokens[..end].to_vec(), None, snap, df_snap, mtp_snap, tick);
                                    }
                                }
                            }
                            p.off = end;
                            if end == total {
                                finished.push((pi, if batched { Some(logits_row) } else { None }));
                                logits_row += 1;
                            } else if total - p.prefix_matched > PREFILL_CHUNK {
                                info!(
                                    "prefill_progress resp={} {}/{} tokens ({:.1}s)",
                                    p.job.resp_id, end, total, p.admitted_at.elapsed().as_secs_f64()
                                );
                            }
                        }

                        // If we packed active decoding agents into this prefill pass, sample & emit
                        // their tokens immediately before any new prefill jobs are appended to `active`.
                        if mixed_decode && mixed_dec_count > 0 {
                            let dec_logits_base = logits_row;
                            let mut still_active = Vec::with_capacity(active.len());
                            for (i, mut a) in active.into_iter().enumerate() {
                                let slot = &mut slots[a.slot_idx];
                                let seen_opt = if a.presence_penalty.abs() > 1e-6 { Some(&a.seen_tokens) } else { None };
                                match model.sample_logits_row(&mut workspace, dec_logits_base + i, a.temperature, a.top_p, a.presence_penalty, seen_opt) {
                                    Err(e) => {
                                        slot.busy = false;
                                        let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                    }
                                    Ok(next_tok) => {
                                        if use_suffix { slot.sam.push(next_tok); }
                                        if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(next_tok); }
                                        a.output_tokens += 1;
                                        a.next_tok = next_tok;
                                        telemetry.record_decode_tokens(1);
                                        let _ = a.token_tx.send(JobEvent::Token(next_tok));
                                        let hit_eos = !a.ignore_eos && (next_tok == IM_END_ID || next_tok == ENDOFTEXT_ID);
                                        if hit_eos || a.output_tokens >= a.max_output_tokens {
                                            finalize_store_cache(
                                                &model,
                                                &mut workspace,
                                                slot,
                                                a.slot_idx,
                                                a.store,
                                                hit_eos,
                                                if hit_eos { None } else { Some(a.next_tok) },
                                                false,
                                            );
                                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                                        } else {
                                            still_active.push(a);
                                        }
                                    }
                                }
                            }
                            active = still_active;
                        }

                        // Remove highest index first so swap_remove never moves a pending index.
                        finished.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                        for (pi, row) in finished {
                            let p = prefilling.swap_remove(pi);
                            let PrefillJob { job, slot_idx, prefix_matched, use_dflash, mut use_mtp, admitted_at, compute_ms, .. } = p;
                            let slot = &mut slots[slot_idx];
                            let total = job.delta_tokens.len();
                            let tokens_to_prefill = total - prefix_matched;

                            if prefix_cache_enabled
                                && job.cache_prompt
                                && job.previous_response_id.is_none()
                                && job.delta_tokens.len() >= 1024
                                && job.delta_tokens.len() > job.system_prefix_len + 128
                                && prefix_matched < job.delta_tokens.len()
                            {
                                evict_turn_prefix_before_snapshot(&mut turn_prefix_cache, slot.cache.seq_len(), max_turn_prefix_bytes.saturating_sub(store_bg.lock().unwrap().total_bytes()));
                                if let Ok(snap) = slot.cache.snapshot() {
                                    let df_snap = if use_dflash {
                                        slot.df_cache.as_ref().and_then(|dc| dc.snapshot().ok())
                                    } else {
                                        None
                                    };
                                    let mtp_snap = if use_mtp {
                                        slot.mtp_cache.as_ref().and_then(|mc| mc.snapshot().ok())
                                    } else {
                                        None
                                    };
                                    insert_turn_prefix(&mut turn_prefix_cache, job.delta_tokens.clone(), job.cache_salt.clone(), snap, df_snap, mtp_snap, tick, max_turn_prefix_bytes);
                                }
                            }

                            // prefill_ms = admission -> first token (includes time interleaved with decode)
                            let prefill_ms = admitted_at.elapsed().as_secs_f64() * 1000.0;
                            info!(
                                "prefill_done resp={} slot={} total={} cached={} computed={} prefill={:.1}ms compute={:.1}ms ({:.0} tok/s compute)",
                                job.resp_id, slot_idx, total, prefix_matched, tokens_to_prefill,
                                prefill_ms, compute_ms,
                                if compute_ms > 0.0 { tokens_to_prefill as f64 / (compute_ms / 1000.0) } else { 0.0 }
                            );

                            // Logits are still in the workspace: no other forward ran since this step.
                            let sampled = match row {
                                None => model.sample_next_token(&mut workspace, job.temperature, job.top_p, job.presence_penalty, None),
                                Some(r) => model.sample_logits_row(&mut workspace, r, job.temperature, job.top_p, job.presence_penalty, None),
                            };
                            match sampled {
                                Err(e) => {
                                    slot.busy = false;
                                    let _ = job.token_tx.send(JobEvent::Error(e.to_string()));
                                }
                                Ok(first_tok) => {
                                    let _ = job.token_tx.send(JobEvent::Token(first_tok));
                                    let hit_eos = !job.ignore_eos && (first_tok == IM_END_ID || first_tok == ENDOFTEXT_ID);
                                    if hit_eos || job.max_output_tokens <= 1 {
                                        finalize_store_cache(
                                            &model,
                                            &mut workspace,
                                            slot,
                                            slot_idx,
                                            job.store,
                                            hit_eos,
                                            if hit_eos { None } else { Some(first_tok) },
                                            false,
                                        );
                                        finish_slot(slot, &job.resp_id, job.store, hit_eos, prefill_ms, 0.0, 1, prefix_matched, &job.token_tx, job.finalize_tx);
                                    } else {
                                        if use_suffix {
                                            slot.sam.push(first_tok);
                                        }
                                        let mut mtp_drafts = Vec::new();
                                        if use_mtp {
                                            if let (Some((ref m, mtp_k)), Some(ref mws), Some(ref mut mc)) = (&mtp, &mtp_ws, &mut slot.mtp_cache) {
                                                let pos = slot.cache.seq_len();
                                                if pos > 0 && pos + mtp_k + 1 <= slot.cache.max_ctx() {
                                                    match m.forward(&model, workspace.dequant_scratch(), mws, mc, mc.pending_hyper.as_ptr(), &[first_tok], pos - 1, true) {
                                                        Ok(Some(d1)) => {
                                                            mtp_drafts.push(first_tok);
                                                            mtp_drafts.push(d1);
                                                            let mut prev_d = d1;
                                                            for step in 1..*mtp_k {
                                                                if let Ok(Some(dn)) = m.forward(&model, workspace.dequant_scratch(), mws, mc, mws.last_hyper.as_ptr(), &[prev_d], pos + step - 1, true) {
                                                                    mtp_drafts.push(dn);
                                                                    prev_d = dn;
                                                                } else {
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                        _ => { use_mtp = false; }
                                                    }
                                                } else {
                                                    use_mtp = false;
                                                }
                                            }
                                        }
                                        let mut seen_tokens = std::collections::HashSet::new();
                                        if job.presence_penalty.abs() > 1e-6 {
                                            seen_tokens.insert(first_tok);
                                        }
                                        active.push(ActiveJob {
                                            slot_idx,
                                            resp_id: job.resp_id,
                                            next_tok: first_tok,
                                            output_tokens: 1,
                                            max_output_tokens: job.max_output_tokens,
                                            temperature: job.temperature,
                                            top_p: job.top_p,
                                            presence_penalty: job.presence_penalty,
                                            seen_tokens,
                                            store: job.store,
                                            ignore_eos: job.ignore_eos,
                                            use_dflash,
                                            df_steps: 0,
                                            df_acc_total: 0,
                                            use_mtp,
                                            mtp_drafts,
                                            mtp_steps: 0,
                                            mtp_acc_total: 0,
                                            sam_steps: 0,
                                            sam_acc_total: 0,
                                            prefix_cached: prefix_matched,
                                            prefill_ms,
                                            decode_t0: Instant::now(),
                                            token_tx: job.token_tx,
                                            finalize_tx: job.finalize_tx,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                // Drop any active jobs whose SSE client disconnected (frees GPU slots immediately!)
                active.retain(|a| {
                    if a.token_tx.is_closed() {
                        info!("job_cancelled_decode resp={} slot={} out={}", a.resp_id, a.slot_idx, a.output_tokens);
                        slots[a.slot_idx].busy = false;
                        slots[a.slot_idx].resident_resp_id = None;
                        false
                    } else {
                        true
                    }
                });

                if active.is_empty() {
                    continue;
                }

                // 3. Execute ONE decode step across ALL active parallel coding agents!
                let b = active.len();
                let step_t0 = Instant::now();

                if b == 1 {
                    let a = &mut active[0];
                    let slot = &mut slots[a.slot_idx];
                    let sam_min_match = if a.use_dflash { 6 } else if a.use_mtp { 5 } else { 3 };
                    let is_sampled = a.temperature > 1e-5 || a.presence_penalty.abs() > 1e-6;
                    let sam_max_draft = if is_sampled { 23 } else { 31 };
                    let sam_proposal = if use_suffix && slot.cache.rope_delta() == 0 {
                        slot.sam.draft(sam_min_match, sam_max_draft).map(|(mlen, mut toks)| {
                            // Scale verify length with proven SAM match length; cap short-context matches conservatively.
                            let cap = if is_sampled {
                                if mlen >= 16 { 23 } else if mlen >= 12 { 15 } else { 7 }
                            } else if mlen >= 16 {
                                31
                            } else if mlen >= 8 {
                                15
                            } else {
                                7
                            };
                            let want = toks.len().min(cap);
                            let bucket = [31usize, 23, 15, 7].into_iter().find(|&b| b <= want).unwrap_or(want);
                            toks.truncate(bucket);
                            (mlen, toks)
                        }).filter(|(_, toks)| slot.cache.seq_len() + 1 + toks.len() <= slot.cache.max_ctx())
                    } else {
                        None
                    };
                    if let Some((_mlen, sam_toks)) = sam_proposal {
                        let anchor_pos = slot.cache.seq_len();
                        let mut draft_blk = Vec::with_capacity(1 + sam_toks.len());
                        draft_blk.push(a.next_tok);
                        draft_blk.extend_from_slice(&sam_toks);
                        let k_draft = sam_toks.len();
                        let mut stoch_pre_rolled = false;
                        let (k, bonus, old_ple_prev) = if is_sampled {
                            match model.verify_block_k_stochastic(
                                &mut workspace,
                                &mut slot.cache,
                                &draft_blk,
                                a.temperature,
                                a.top_p,
                                a.presence_penalty,
                                Some(&a.seen_tokens),
                                a.use_dflash,
                                Some(a.slot_idx),
                            ) {
                                Ok(v) => { stoch_pre_rolled = true; v },
                                Err(e) => {
                                    error!("Suffix stochastic verify error: {:?}", e);
                                    slot.busy = false;
                                    let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                    active.clear();
                                    continue;
                                }
                            }
                        } else {
                            let (verified, old_ple_prev) = match model.verify_block_k(&mut workspace, &mut slot.cache, &draft_blk, Some(a.slot_idx), a.use_dflash) {
                                Ok(v) => v,
                                Err(e) => {
                                    error!("Suffix verify error: {:?}", e);
                                    slot.busy = false;
                                    let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                    active.clear();
                                    continue;
                                }
                            };
                            let mut k = 0usize;
                            while k < k_draft && verified[k] == draft_blk[k + 1] {
                                k += 1;
                            }
                            (k, verified[k], old_ple_prev)
                        };
                        let n_accept = k + 1;
                        a.sam_steps += 1;
                        a.sam_acc_total += n_accept;
                        telemetry.record_decode_tokens(n_accept);
                        telemetry.record_spec_round(n_accept, k_draft);

                        let rollback_keep = spec_rollback_keep(
                            &draft_blk[1..k + 1],
                            a.max_output_tokens,
                            a.output_tokens,
                            a.ignore_eos,
                        );
                        if !stoch_pre_rolled || rollback_keep != k + 1 {
                            let _ = model.rollback_verify_k(&mut workspace, &mut slot.cache, anchor_pos, old_ple_prev, &draft_blk, rollback_keep, Some(a.slot_idx));
                        }
                        if a.use_dflash {
                            if let (Some((ref df, _)), Some(ref mut dws), Some(ref mut dc)) = (&dflash, &mut df_ws, &mut slot.df_cache) {
                                let _ = df.ingest_context_ptr_graphed(model.cublas(), workspace.dequant_scratch(), dws, dc, workspace.dflash_taps().as_ptr(), rollback_keep, anchor_pos, Some(a.slot_idx));
                            }
                        }

                        let mut done = false;
                        let mut hit_eos = false;
                        let mut stopped_on_draft = false;
                        let mut acc_toks = Vec::with_capacity(n_accept);
                        for idx in 0..k {
                            let tok = draft_blk[idx + 1];
                            acc_toks.push(tok);
                            slot.sam.push(tok);
                            if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(tok); }
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = is_eos_token(tok, a.ignore_eos);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                                stopped_on_draft = true;
                                break;
                            }
                        }
                        if !done {
                            acc_toks.push(bonus);
                            slot.sam.push(bonus);
                            if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(bonus); }
                            a.output_tokens += 1;
                            a.next_tok = bonus;
                            let _ = a.token_tx.send(JobEvent::Token(bonus));
                            let is_eos = !a.ignore_eos && (bonus == IM_END_ID || bonus == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                            }
                        }
                        if !done {
                            if a.use_mtp {
                                if let (Some((ref m, mtp_k)), Some(ref mws), Some(ref mut mc)) = (&mtp, &mtp_ws, &mut slot.mtp_cache) {
                                    // If the next step ALSO has a suffix match, only update MTP KV cache (~0.1 ms, skip MoE/LM-head!).
                                    let next_has_sam = slot.sam.draft(sam_min_match, 7).is_some();
                                    match m.forward(&model, workspace.dequant_scratch(), mws, mc, workspace.hyper().as_ptr(), &acc_toks, anchor_pos, !next_has_sam) {
                                        Ok(Some(next_d1)) => {
                                            a.mtp_drafts.clear();
                                            a.mtp_drafts.push(bonus);
                                            a.mtp_drafts.push(next_d1);
                                            let mut prev_d = next_d1;
                                            for step in 1..*mtp_k {
                                                if let Ok(Some(next_dn)) = m.forward(&model, workspace.dequant_scratch(), mws, mc, mws.last_hyper.as_ptr(), &[prev_d], anchor_pos + n_accept + step - 1, true) {
                                                    a.mtp_drafts.push(next_dn);
                                                    prev_d = next_dn;
                                                } else {
                                                    break;
                                                }
                                            }
                                        }
                                        Ok(None) => {
                                            a.mtp_drafts.clear();
                                        }
                                        Err(_) => { a.use_mtp = false; }
                                    }
                                }
                            }
                        } else {
                            let a = active.remove(0);
                            info!("suffix_stats resp={} sam_steps={} sam_avg={:.2} mtp_steps={} mtp_avg={:.2}",
                                a.resp_id, a.sam_steps,
                                if a.sam_steps > 0 { a.sam_acc_total as f64 / a.sam_steps as f64 } else { 0.0 },
                                a.mtp_steps,
                                if a.mtp_steps > 0 { a.mtp_acc_total as f64 / a.mtp_steps as f64 } else { 0.0 });
                            finalize_store_cache(
                                &model,
                                &mut workspace,
                                slot,
                                a.slot_idx,
                                a.store,
                                hit_eos,
                                if !hit_eos && !stopped_on_draft { Some(bonus) } else { None },
                                false,
                            );
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    } else if a.use_dflash && dflash.as_ref().is_some_and(|_| slot.cache.seq_len() + 2 <= slot.cache.max_ctx()) {
                        let (ref df, df_blk_sz) = dflash.as_ref().unwrap();
                        let max_avail = slot.cache.max_ctx() - slot.cache.seq_len();
                        let draft_sz = if df_trim_thresh > 0.0 {
                            DFLASH_BLOCK_SIZE.min(max_avail)
                        } else {
                            (*df_blk_sz).min(max_avail)
                        };
                        let dws = df_ws.as_mut().unwrap();
                        let dc = slot.df_cache.as_mut().unwrap();
                        let anchor_pos = slot.cache.seq_len();
                        model.prefault_ple_token(&slot.cache, a.next_tok);
                        static PROF_DEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        let prof_dec = *PROF_DEC.get_or_init(|| std::env::var_os("TORTOISE_PROFILE_DECODE").is_some());
                        let t_df0 = if prof_dec { Some(Instant::now()) } else { None };
                        let draft_blk = match if df_trim_thresh > 0.0 {
                            df.draft_block_adaptive(&model, workspace.dequant_scratch(), dws, dc, a.next_tok, anchor_pos, draft_sz, df_trim_thresh, Some(a.slot_idx))
                        } else {
                            df.draft_block(&model, workspace.dequant_scratch(), dws, dc, a.next_tok, anchor_pos, draft_sz, Some(a.slot_idx))
                        } {
                            Ok(blk) => blk,
                            Err(e) => {
                                error!("DFlash2 draft error: {:?}", e);
                                a.use_dflash = false;
                                continue;
                            }
                        };
                        let t_vf0 = if prof_dec { Some(Instant::now()) } else { None };
                        let actual_blk = draft_blk.len();
                        let mut stoch_pre_rolled = false;
                        let (k, bonus, old_ple_prev) = if a.temperature <= 1e-5 && a.presence_penalty.abs() <= 1e-6 {
                            let (verified, old_ple_prev) = match model.verify_block_k(&mut workspace, &mut slot.cache, &draft_blk, Some(a.slot_idx), true) {
                                Ok(v) => v,
                                Err(e) => {
                                    error!("DFlash2 verify error: {:?}", e);
                                    slot.busy = false;
                                    let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                    active.clear();
                                    continue;
                                }
                            };
                            let mut k = 0usize;
                            while k < actual_blk - 1 && verified[k] == draft_blk[k + 1] {
                                k += 1;
                            }
                            (k, verified[k], old_ple_prev)
                        } else {
                            match model.verify_block_k_stochastic(
                                &mut workspace,
                                &mut slot.cache,
                                &draft_blk,
                                a.temperature,
                                a.top_p,
                                a.presence_penalty,
                                Some(&a.seen_tokens),
                                true,
                                Some(a.slot_idx),
                            ) {
                                Ok(v) => { stoch_pre_rolled = true; v },
                                Err(e) => {
                                    error!("DFlash2 stochastic verify error: {:?}", e);
                                    slot.busy = false;
                                    let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                    active.clear();
                                    continue;
                                }
                            }
                        };
                        let t_rb0 = if prof_dec { Some(Instant::now()) } else { None };
                        let n_accept = k + 1;
                        a.df_steps += 1;
                        a.df_acc_total += n_accept;
                        telemetry.record_decode_tokens(n_accept);
                        telemetry.record_spec_round(n_accept, actual_blk.saturating_sub(1));

                        let rollback_keep = spec_rollback_keep(
                            &draft_blk[1..k + 1],
                            a.max_output_tokens,
                            a.output_tokens,
                            a.ignore_eos,
                        );
                        if !stoch_pre_rolled || rollback_keep != k + 1 {
                            let _ = model.rollback_verify_k(&mut workspace, &mut slot.cache, anchor_pos, old_ple_prev, &draft_blk, rollback_keep, Some(a.slot_idx));
                        }
                        let t_ing0 = if prof_dec { let _ = crate::cuda::sync(); Some(Instant::now()) } else { None };
                        let _ = df.ingest_context_ptr_graphed(model.cublas(), workspace.dequant_scratch(), dws, dc, workspace.dflash_taps().as_ptr(), rollback_keep, anchor_pos, Some(a.slot_idx));
                        if prof_dec && a.df_steps <= 25 {
                            let _ = crate::cuda::sync();
                            let d_ms = t_vf0.unwrap().duration_since(t_df0.unwrap()).as_secs_f64() * 1000.0;
                            let v_ms = t_rb0.unwrap().duration_since(t_vf0.unwrap()).as_secs_f64() * 1000.0;
                            let r_ms = t_ing0.unwrap().duration_since(t_rb0.unwrap()).as_secs_f64() * 1000.0;
                            let i_ms = t_ing0.unwrap().elapsed().as_secs_f64() * 1000.0;
                            info!("DEC_PROF step={} blk={} acc={} | draft={:.2}ms verify={:.2}ms rollback={:.2}ms ingest={:.2}ms total={:.2}ms",
                                a.df_steps, actual_blk, n_accept, d_ms, v_ms, r_ms, i_ms, d_ms + v_ms + r_ms + i_ms);
                        }

                        let mut done = false;
                        let mut hit_eos = false;
                        let mut stopped_on_draft = false;
                        for idx in 0..k {
                            let tok = draft_blk[idx + 1];
                            if use_suffix { slot.sam.push(tok); }
                            if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(tok); }
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = is_eos_token(tok, a.ignore_eos);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                                stopped_on_draft = true;
                                break;
                            }
                        }
                        if !done {
                            if use_suffix { slot.sam.push(bonus); }
                            if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(bonus); }
                            a.output_tokens += 1;
                            a.next_tok = bonus;
                            let _ = a.token_tx.send(JobEvent::Token(bonus));
                            let is_eos = !a.ignore_eos && (bonus == IM_END_ID || bonus == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                            }
                        }
                        if done {
                            let a = active.remove(0);
                            if a.df_steps > 0 || a.sam_steps > 0 {
                                info!("dflash2_stats resp={} df_steps={} df_avg={:.2}/{} sam_steps={} sam_avg={:.2}",
                                    a.resp_id, a.df_steps,
                                    if a.df_steps > 0 { a.df_acc_total as f64 / a.df_steps as f64 } else { 0.0 },
                                    df_blk_sz, a.sam_steps,
                                    if a.sam_steps > 0 { a.sam_acc_total as f64 / a.sam_steps as f64 } else { 0.0 });
                            }
                            finalize_store_cache(
                                &model,
                                &mut workspace,
                                slot,
                                a.slot_idx,
                                a.store,
                                hit_eos,
                                if !hit_eos && !stopped_on_draft { Some(bonus) } else { None },
                                false,
                            );
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    } else if a.use_mtp && a.mtp_drafts.len() >= 2 && a.temperature <= 1e-5 && a.presence_penalty.abs() <= 1e-6 && slot.cache.seq_len() + a.mtp_drafts.len() <= slot.cache.max_ctx() {
                        let (ref m, mtp_k) = mtp.as_ref().unwrap();
                        let mws = mtp_ws.as_ref().unwrap();
                        let mc = slot.mtp_cache.as_mut().unwrap();
                        let anchor_pos = slot.cache.seq_len();
                        let k_draft = a.mtp_drafts.len() - 1;
                        let (verified, old_ple_prev) = match model.verify_block_k(&mut workspace, &mut slot.cache, &a.mtp_drafts, Some(a.slot_idx), false) {
                            Ok(v) => v,
                            Err(e) => {
                                error!("MTP verify error: {:?}", e);
                                slot.busy = false;
                                let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                active.clear();
                                continue;
                            }
                        };
                        let mut k = 0usize;
                        while k < k_draft && verified[k] == a.mtp_drafts[k + 1] {
                            k += 1;
                        }
                        let n_accept = k + 1;
                        let bonus = verified[k];
                        a.mtp_steps += 1;
                        a.mtp_acc_total += n_accept;
                        telemetry.record_decode_tokens(n_accept);
                        telemetry.record_spec_round(n_accept, k_draft);

                        let rollback_keep = spec_rollback_keep(
                            &a.mtp_drafts[1..k + 1],
                            a.max_output_tokens,
                            a.output_tokens,
                            a.ignore_eos,
                        );
                        let _ = model.rollback_verify_k(&mut workspace, &mut slot.cache, anchor_pos, old_ple_prev, &a.mtp_drafts, rollback_keep, Some(a.slot_idx));

                        let mut done = false;
                        let mut hit_eos = false;
                        let mut stopped_on_draft = false;
                        let mut mtp_toks = Vec::with_capacity(n_accept);
                        telemetry.record_decode_tokens(n_accept);
                        telemetry.record_spec_round(n_accept, 1);
                        for idx in 0..k {
                            let tok = a.mtp_drafts[idx + 1];
                            mtp_toks.push(tok);
                            if use_suffix { slot.sam.push(tok); }
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = is_eos_token(tok, a.ignore_eos);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                                stopped_on_draft = true;
                                break;
                            }
                        }
                        if !done {
                            mtp_toks.push(bonus);
                            if use_suffix { slot.sam.push(bonus); }
                            a.output_tokens += 1;
                            a.next_tok = bonus;
                            let _ = a.token_tx.send(JobEvent::Token(bonus));
                            let is_eos = !a.ignore_eos && (bonus == IM_END_ID || bonus == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                            }
                        }
                        if !done {
                            match m.forward(&model, workspace.dequant_scratch(), mws, mc, workspace.hyper().as_ptr(), &mtp_toks, anchor_pos, true) {
                                Ok(Some(next_d1)) => {
                                    a.mtp_drafts.clear();
                                    a.mtp_drafts.push(bonus);
                                    a.mtp_drafts.push(next_d1);
                                    let mut prev_d = next_d1;
                                    for step in 1..*mtp_k {
                                        if let Ok(Some(next_dn)) = m.forward(&model, workspace.dequant_scratch(), mws, mc, mws.last_hyper.as_ptr(), &[prev_d], anchor_pos + n_accept + step - 1, true) {
                                            a.mtp_drafts.push(next_dn);
                                            prev_d = next_dn;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                _ => { a.use_mtp = false; }
                            }
                        } else {
                            let a = active.remove(0);
                            if a.mtp_steps > 0 {
                                info!("mtp_stats resp={} steps={} avg_accept={:.2}/{}", a.resp_id, a.mtp_steps, a.mtp_acc_total as f64 / a.mtp_steps as f64, mtp_k + 1);
                            }
                            finalize_store_cache(
                                &model,
                                &mut workspace,
                                slot,
                                a.slot_idx,
                                a.store,
                                hit_eos,
                                if !hit_eos && !stopped_on_draft { Some(bonus) } else { None },
                                false,
                            );
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    } else {
                        // Ultra-fast 60.3 tok/s CUDA-Graphed T=1 NVFP4 decode!
                        if let Err(e) = model.forward_chunk(&mut workspace, &mut slot.cache, a.slot_idx, &[a.next_tok], true, false) {
                            error!("Single decode error: {:?}", e);
                            slot.busy = false;
                            let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                            active.clear();
                            continue;
                        }
                        let next_tok = match model.sample_next_token(&mut workspace, a.temperature, a.top_p, a.presence_penalty, Some(&a.seen_tokens)) {
                            Ok(t) => t,
                            Err(e) => {
                                slot.busy = false;
                                let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                active.clear();
                                continue;
                            }
                        };
                        if use_suffix { slot.sam.push(next_tok); }
                        if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(next_tok); }
                        a.output_tokens += 1;
                        a.next_tok = next_tok;
                        telemetry.record_decode_tokens(1);
                        let _ = a.token_tx.send(JobEvent::Token(next_tok));
                        let hit_eos = !a.ignore_eos && (next_tok == IM_END_ID || next_tok == ENDOFTEXT_ID);
                        if hit_eos || a.output_tokens >= a.max_output_tokens {
                            let a = active.remove(0);
                            finalize_store_cache(
                                &model,
                                &mut workspace,
                                slot,
                                a.slot_idx,
                                a.store,
                                hit_eos,
                                if hit_eos { None } else { Some(a.next_tok) },
                                false,
                            );
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    }
                } else if b <= df_max_batch
                    && dflash.is_some()
                    && active.iter().all(|a| {
                        let blk_sz = df_batch_blk_override.unwrap_or_else(|| df_batch_blk_default(b, df_num_experts)).min(64 / b);
                        blk_sz >= 2 && a.use_dflash && slots[a.slot_idx].cache.seq_len() + blk_sz <= slots[a.slot_idx].cache.max_ctx()
                    })
                {
                    // Batched DFlash2 speculative decode for B = 2..8: ONE batched draft pass + ONE batched verify!
                    // Sort active by slot_idx so CUDA graph cache keys are canonical regardless of arrival order.
                    active.sort_by_key(|a| a.slot_idx);
                    let (ref df, _) = dflash.as_ref().unwrap();
                    let blk_sz = df_batch_blk_override.unwrap_or_else(|| df_batch_blk_default(b, df_num_experts)).min(64 / b);
                    let slot_indices: Vec<usize> = active.iter().map(|a| a.slot_idx).collect();
                    let start_positions: Vec<usize> = slot_indices.iter().map(|&idx| slots[idx].cache.seq_len()).collect();
                    let anchor_toks: Vec<i32> = active.iter().map(|a| a.next_tok).collect();
                    let temps: Vec<f32> = active.iter().map(|a| a.temperature).collect();
                    let top_ps: Vec<f32> = active.iter().map(|a| a.top_p).collect();
                    let presence_penalties: Vec<f32> = active.iter().map(|a| a.presence_penalty).collect();
                    let dws = df_ws.as_mut().unwrap();
                    let adapt_mode: usize = std::env::var("TORTOISE_DFLASH_BATCH_ADAPT")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or_else(|| {
                            if df_num_experts >= 512 {
                                if (3..=4).contains(&b) { 4 } else { 0 }
                            } else if b >= 3 {
                                4
                            } else {
                                0
                            }
                        });
                    // Mixed per-slot Suffix Automaton + DFlash2 drafting for B=2..8:
                    // Any slot with a strong SAM match (>= 6 tokens) gets a zero-GPU-cost SAM proposal;
                    // if ALL slots hit SAM, skip DFlash2 draft entirely!
                    let sam_hits: Vec<Option<Vec<i32>>> = if use_suffix && blk_sz >= 2 {
                        active.iter().map(|a| {
                            if slots[a.slot_idx].cache.rope_delta() != 0 { return None; }
                            slots[a.slot_idx].sam.draft(6, blk_sz - 1).map(|(_mlen, toks)| toks)
                        }).collect()
                    } else {
                        vec![None; b]
                    };
                    let all_sam = use_suffix && sam_hits.iter().all(|h| h.is_some());
                    let (blk_sz, drafts) = if all_sam {
                        let v: Vec<Vec<i32>> = (0..b).map(|i| {
                            let toks = sam_hits[i].as_ref().unwrap();
                            let mut row = Vec::with_capacity(1 + toks.len());
                            row.push(anchor_toks[i]);
                            row.extend_from_slice(toks);
                            row
                        }).collect();
                        (blk_sz, v)
                    } else {
                        for a in &active {
                            model.prefault_ple_token(&slots[a.slot_idx].cache, a.next_tok);
                        }
                        let df_cache_refs: Vec<&DFlash2Cache> = slot_indices
                            .iter()
                            .map(|&idx| slots[idx].df_cache.as_ref().unwrap())
                            .collect();
                        let (eff_blk, mut d) = if adapt_mode > 0 {
                            match df.draft_batch_adaptive(
                                &model, workspace.dequant_scratch(), dws, &df_cache_refs,
                                &slot_indices, &anchor_toks, &start_positions, blk_sz, df_trim_thresh,
                            ) {
                                Ok((mut d, mut lens)) => {
                                    if adapt_mode == 4 {
                                        // True per-slot variable-length adaptive trimming!
                                        for (row, &l) in d.iter_mut().zip(lens.iter()) {
                                            row.truncate(l.clamp(2, blk_sz));
                                        }
                                        (blk_sz, d)
                                    } else {
                                        let eff = match adapt_mode {
                                            1 => {
                                                let sum: usize = lens.iter().sum();
                                                ((sum + b - 1) / b).clamp(2, blk_sz)
                                            }
                                            2 => {
                                                lens.sort_unstable();
                                                lens[(b * 3) / 4].clamp(2, blk_sz)
                                            }
                                            _ => *lens.iter().max().unwrap_or(&blk_sz),
                                        };
                                        for row in &mut d {
                                            row.truncate(eff);
                                        }
                                        (eff, d)
                                    }
                                }
                                Err(e) => {
                                    error!("Batched DFlash2 draft_batch_adaptive error (B={}): {:?}", b, e);
                                    for a in &mut active { a.use_dflash = false; }
                                    continue;
                                }
                            }
                        } else {
                            match df.draft_batch(
                                &model, workspace.dequant_scratch(), dws, &df_cache_refs,
                                &slot_indices, &anchor_toks, &start_positions, blk_sz,
                            ) {
                                Ok(d) => (blk_sz, d),
                                Err(e) => {
                                    error!("Batched DFlash2 draft_batch error (B={}): {:?}", b, e);
                                    for a in &mut active { a.use_dflash = false; }
                                    continue;
                                }
                            }
                        };
                        for i in 0..b {
                            if let Some(ref toks) = sam_hits[i] {
                                if 1 + toks.len() >= d[i].len() {
                                    let mut row = Vec::with_capacity(1 + toks.len());
                                    row.push(anchor_toks[i]);
                                    row.extend_from_slice(toks);
                                    d[i] = row;
                                }
                            }
                        }
                        (eff_blk, d)
                    };

                    let mut cache_ptrs: Vec<*mut EngineCache> = slot_indices
                        .iter()
                        .map(|&idx| &mut slots[idx].cache as *mut EngineCache)
                        .collect();
                    let mut cache_refs: Vec<&mut EngineCache> = cache_ptrs
                        .iter_mut()
                        .map(|p| unsafe { &mut **p })
                        .collect();

                    let seen_refs: Vec<&std::collections::HashSet<i32>> = active.iter().map(|a| &a.seen_tokens).collect();
                    let verified = match model.verify_batch_dflash(&mut workspace, &mut cache_refs, &slot_indices, &drafts, &temps, &top_ps, &presence_penalties, &seen_refs) {
                        Ok(v) => v,
                        Err(e) => {
                            error!("Batched DFlash2 verify error (B={}): {:?}", b, e);
                            for a in active.drain(..) {
                                slots[a.slot_idx].busy = false;
                                let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                            }
                            continue;
                        }
                    };
                    let (results, old_ples) = verified;
                    let rollback_keeps: Vec<usize> = (0..b)
                        .map(|i| {
                            let k = results[i].0.saturating_sub(1);
                            let accepted = &drafts[i][1..1 + k];
                            spec_rollback_keep(
                                accepted,
                                active[i].max_output_tokens,
                                active[i].output_tokens,
                                active[i].ignore_eos,
                            )
                        })
                        .collect();

                    // Batched CUDA-graphed rollback across all B slots in ONE graph launch!
                    {
                        let mut cache_ptrs: Vec<*mut EngineCache> = slot_indices
                            .iter()
                            .map(|&idx| &mut slots[idx].cache as *mut EngineCache)
                            .collect();
                        let mut cache_refs: Vec<&mut EngineCache> = cache_ptrs
                            .iter_mut()
                            .map(|p| unsafe { &mut **p })
                            .collect();
                        let _ = model.rollback_batch_dflash(
                            &mut workspace, &mut cache_refs, &slot_indices, blk_sz,
                            &start_positions, &rollback_keeps, &old_ples, &drafts,
                        );
                    }

                    // Batch DFlash2 context ingest ONCE across all B slots (reads fc & k/v_proj 1x instead of Bx!)
                    {
                        let mut df_ptrs: Vec<*mut DFlash2Cache> = Vec::with_capacity(b);
                        let mut row_offsets: Vec<usize> = Vec::with_capacity(b);
                        let mut n_accepts: Vec<usize> = Vec::with_capacity(b);
                        let mut ing_starts: Vec<usize> = Vec::with_capacity(b);
                        let mut cur_off = 0usize;
                        for i in 0..b {
                            let slen = drafts[i].len();
                            if let Some(ref mut dc) = slots[slot_indices[i]].df_cache {
                                df_ptrs.push(dc as *mut DFlash2Cache);
                                row_offsets.push(cur_off);
                                n_accepts.push(rollback_keeps[i]);
                                ing_starts.push(start_positions[i]);
                            }
                            cur_off += slen;
                        }
                        if !df_ptrs.is_empty() {
                            let mut df_refs: Vec<&mut DFlash2Cache> = df_ptrs.iter_mut().map(|p| unsafe { &mut **p }).collect();
                            let _ = df.ingest_context_batch(
                                model.cublas(), workspace.dequant_scratch(), dws, &mut df_refs,
                                workspace.dflash_taps().as_ptr(), &row_offsets, &n_accepts, &ing_starts, cur_off,
                            );
                        }
                    }

                    let mut still_active = Vec::with_capacity(b);
                    for (i, mut a) in active.into_iter().enumerate() {
                        let (n_accept, bonus) = results[i];
                        let k = n_accept - 1;
                        a.df_steps += 1;
                        a.df_acc_total += n_accept;
                        telemetry.record_decode_tokens(n_accept);
                        telemetry.record_spec_round(n_accept, blk_sz.saturating_sub(1));

                        let slot = &mut slots[a.slot_idx];

                        let mut done = false;
                        let mut hit_eos = false;
                        let mut stopped_on_draft = false;
                        for idx in 0..k {
                            let tok = drafts[i][idx + 1];
                            if use_suffix { slot.sam.push(tok); }
                            if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(tok); }
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = is_eos_token(tok, a.ignore_eos);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                                stopped_on_draft = true;
                                break;
                            }
                        }
                        if !done {
                            if use_suffix { slot.sam.push(bonus); }
                            if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(bonus); }
                            a.output_tokens += 1;
                            a.next_tok = bonus;
                            let _ = a.token_tx.send(JobEvent::Token(bonus));
                            let is_eos = !a.ignore_eos && (bonus == IM_END_ID || bonus == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                            }
                        }
                        if !done {
                            still_active.push(a);
                        } else {
                            if a.df_steps > 0 {
                                info!("dflash2_batch_stats resp={} B={} blk={} steps={} avg_accept={:.2}/{}", a.resp_id, b, blk_sz, a.df_steps, a.df_acc_total as f64 / a.df_steps as f64, blk_sz);
                            }
                            finalize_store_cache(
                                &model,
                                &mut workspace,
                                slot,
                                a.slot_idx,
                                a.store,
                                hit_eos,
                                if !hit_eos && !stopped_on_draft { Some(bonus) } else { None },
                                true,
                            );
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    }
                    active = still_active;
                } else if b <= 2
                    && mtp.is_some()
                    && active.iter().all(|a| a.use_mtp && a.mtp_drafts.len() >= 2 && slots[a.slot_idx].cache.seq_len() + 2 <= slots[a.slot_idx].cache.max_ctx())
                {
                    // Batched MTP=1 speculative decode for B = 2..4 concurrent agents (T = 2*B <= 8)!
                    let (ref m, _) = mtp.as_ref().unwrap();
                    let mws = mtp_ws.as_ref().unwrap();
                    let slot_indices: Vec<usize> = active.iter().map(|a| a.slot_idx).collect();
                    let start_positions: Vec<usize> = slot_indices.iter().map(|&idx| slots[idx].cache.seq_len()).collect();
                    let drafts: Vec<[i32; 2]> = active.iter().map(|a| [a.mtp_drafts[0], a.mtp_drafts[1]]).collect();
                    let temps: Vec<f32> = active.iter().map(|a| a.temperature).collect();
                    let top_ps: Vec<f32> = active.iter().map(|a| a.top_p).collect();

                    let mut cache_ptrs: Vec<*mut EngineCache> = slot_indices
                        .iter()
                        .map(|&idx| &mut slots[idx].cache as *mut EngineCache)
                        .collect();
                    let mut cache_refs: Vec<&mut EngineCache> = cache_ptrs
                        .iter_mut()
                        .map(|p| unsafe { &mut **p })
                        .collect();

                    let verified = match model.verify_batch_mtp1(&mut workspace, &mut cache_refs, &drafts, &temps, &top_ps) {
                        Ok(v) => v,
                        Err(e) => {
                            error!("Batched MTP=1 verify error (B={}): {:?}", b, e);
                            for a in active.drain(..) {
                                slots[a.slot_idx].busy = false;
                                let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                            }
                            continue;
                        }
                    };
                    let (results, old_ples) = verified;
                    let mtp_keeps: Vec<usize> = (0..b)
                        .map(|i| {
                            let k = results[i].0;
                            let accepted = &drafts[i][1..1 + k];
                            spec_rollback_keep(
                                accepted,
                                active[i].max_output_tokens,
                                active[i].output_tokens,
                                active[i].ignore_eos,
                            )
                        })
                        .collect();
                    for i in 0..b {
                        if mtp_keeps[i] == 1 {
                            let si = active[i].slot_idx;
                            let _ = model.rollback_batch_mtp1_slot(
                                &workspace,
                                &mut slots[si].cache,
                                i,
                                start_positions[i],
                                old_ples[i],
                                drafts[i][0],
                            );
                        }
                    }

                    let mut still_active = Vec::with_capacity(b);
                    for (i, mut a) in active.into_iter().enumerate() {
                        let (k, bonus) = results[i];
                        let n_accept = k + 1;
                        a.mtp_steps += 1;
                        a.mtp_acc_total += n_accept;

                        let slot = &mut slots[a.slot_idx];

                        let mut done = false;
                        let mut hit_eos = false;
                        let mut stopped_on_draft = false;
                        let mut mtp_toks = Vec::with_capacity(n_accept);
                        telemetry.record_decode_tokens(n_accept);
                        telemetry.record_spec_round(n_accept, 1);
                        if k == 1 {
                            let tok = drafts[i][1];
                            mtp_toks.push(tok);
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = is_eos_token(tok, a.ignore_eos);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                                stopped_on_draft = true;
                            }
                        }
                        if !done {
                            mtp_toks.push(bonus);
                            if use_suffix { slot.sam.push(bonus); }
                            a.output_tokens += 1;
                            a.next_tok = bonus;
                            let _ = a.token_tx.send(JobEvent::Token(bonus));
                            let is_eos = !a.ignore_eos && (bonus == IM_END_ID || bonus == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                            }
                        }
                        if !done {
                            let mc = slot.mtp_cache.as_mut().unwrap();
                            let h_ptr = unsafe { (workspace.hyper().as_ptr() as *const u8).add((i * 2) * hc_dim * 2) as *const std::ffi::c_void };
                            match m.forward(&model, workspace.dequant_scratch(), mws, mc, h_ptr, &mtp_toks, start_positions[i], true) {
                                Ok(Some(next_d1)) => {
                                    a.mtp_drafts.clear();
                                    a.mtp_drafts.push(bonus);
                                    a.mtp_drafts.push(next_d1);
                                }
                                _ => { a.use_mtp = false; }
                            }
                            still_active.push(a);
                        } else {
                            if a.mtp_steps > 0 {
                                info!("mtp_batch_stats resp={} B={} steps={} avg_accept={:.2}/2", a.resp_id, b, a.mtp_steps, a.mtp_acc_total as f64 / a.mtp_steps as f64);
                            }
                            finalize_store_cache(
                                &model,
                                &mut workspace,
                                slot,
                                a.slot_idx,
                                a.store,
                                hit_eos,
                                if !hit_eos && !stopped_on_draft { Some(bonus) } else { None },
                                true,
                            );
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    }
                    active = still_active;
                } else {
                    // TRUE CONTINUOUS BATCHING across all B active parallel coding agents!
                    let batch_tokens: Vec<i32> = active.iter().map(|a| a.next_tok).collect();
                    let slot_indices: Vec<usize> = active.iter().map(|a| a.slot_idx).collect();
                    let mut cache_ptrs: Vec<*mut EngineCache> = slot_indices
                        .iter()
                        .map(|&idx| &mut slots[idx].cache as *mut EngineCache)
                        .collect();
                    let mut cache_refs: Vec<&mut EngineCache> = cache_ptrs
                        .iter_mut()
                        .map(|p| unsafe { &mut **p })
                        .collect();

                    if let Err(e) = model.decode_batch_slots(&mut workspace, &mut cache_refs, &batch_tokens) {
                        error!("Batched decode error (B={}): {:?}", b, e);
                        for a in active.drain(..) {
                            slots[a.slot_idx].busy = false;
                            let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                        }
                        continue;
                    }

                    let all_greedy = active.iter().all(|a| a.temperature <= 1e-5 && a.presence_penalty.abs() <= 1e-6);
                    let sampled = if all_greedy {
                        model.sample_batch_greedy(&workspace, b)
                    } else {
                        let temps: Vec<f32> = active.iter().map(|a| a.temperature).collect();
                        let top_ps: Vec<f32> = active.iter().map(|a| a.top_p).collect();
                        let presence_penalties: Vec<f32> = active.iter().map(|a| a.presence_penalty).collect();
                        let seen_refs: Vec<&std::collections::HashSet<i32>> = active.iter().map(|a| &a.seen_tokens).collect();
                        model.sample_batch_topk20(&workspace, &temps, &top_ps, &presence_penalties, &seen_refs)
                    };

                    let sampled = match sampled {
                        Ok(v) => v,
                        Err(e) => {
                            for a in active.drain(..) {
                                slots[a.slot_idx].busy = false;
                                let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                            }
                            continue;
                        }
                    };

                    let mut still_active = Vec::with_capacity(active.len());
                    telemetry.record_decode_tokens(b);
                    for (mut a, next_tok) in active.into_iter().zip(sampled.into_iter()) {
                        if use_suffix { slots[a.slot_idx].sam.push(next_tok); }
                        if a.presence_penalty.abs() > 1e-6 { a.seen_tokens.insert(next_tok); }
                        a.output_tokens += 1;
                        a.next_tok = next_tok;
                        a.use_dflash = false; // df_cache not updated during batched steps
                        a.use_mtp = false;    // mtp_cache not updated during batched steps
                        let _ = a.token_tx.send(JobEvent::Token(next_tok));
                        let hit_eos = !a.ignore_eos && (next_tok == IM_END_ID || next_tok == ENDOFTEXT_ID);
                        if hit_eos || a.output_tokens >= a.max_output_tokens {
                            let slot = &mut slots[a.slot_idx];
                            finalize_store_cache(
                                &model,
                                &mut workspace,
                                slot,
                                a.slot_idx,
                                a.store,
                                hit_eos,
                                if hit_eos { None } else { Some(a.next_tok) },
                                true,
                            );
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        } else {
                            still_active.push(a);
                        }
                    }
                    active = still_active;
                }

                // Check for sticky/fatal CUDA errors after each scheduler step.
                check_fatal_gpu_and_exit(&mut active, &mut prefilling, &mut pending);

                // Decode time earns prefill credit (only matters while jobs are prefilling).
                if !prefilling.is_empty() {
                    if credit_rate.is_infinite() {
                        prefill_credit_ms = 0.0;
                    } else {
                        // Cap at one step's earnings so credit can't be banked into a long burst.
                        let earned = step_t0.elapsed().as_secs_f64() * 1000.0 * credit_rate;
                        prefill_credit_ms = (prefill_credit_ms + earned).min(earned);
                    }
                }
            }
        })?;

    Ok(BatchSchedulerHandle {
        job_tx,
        store,
        max_context,
        queued,
        max_queued,
    })
}

fn finish_slot(
    slot: &mut GpuSlot,
    resp_id: &str,
    store: bool,
    hit_eos: bool,
    prefill_ms: f64,
    decode_tok_s: f64,
    output_tokens: usize,
    prefix_cached: usize,
    token_tx: &mpsc::UnboundedSender<JobEvent>,
    finalize_tx: Option<tokio::sync::oneshot::Sender<FinalizeHandle>>,
) {
    let snapshot = if store { slot.cache.snapshot().ok() } else { None };
    slot.resident_resp_id = if store { Some(resp_id.to_string()) } else { None };
    slot.busy = false;
    if let Some(ftx) = finalize_tx {
        let _ = ftx.send(FinalizeHandle { snapshot });
    }
    let _ = token_tx.send(JobEvent::Done {
        hit_eos,
        prefill_ms,
        decode_tok_s,
        output_tokens,
        prefix_cached,
    });
}

pub fn store_completed_response(
    store: &Arc<StdMutex<ResponseStore>>,
    resp_id: String,
    response: ResponseObject,
    handle: FinalizeHandle,
    call_id_to_name: FxHashMap<String, String>,
) {
    if let Some(snapshot) = handle.snapshot {
        let mut g = store.lock().unwrap();
        g.insert(
            resp_id,
            StoredResponse {
                response,
                snapshot,
                call_id_to_name,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_reservation_includes_cached_prefix_and_slot_clamp() {
        assert_eq!(needed_context_tokens(1000, 4096), 1000 + 4096 + 64);
        assert_eq!(needed_context_tokens(1000, 100_000), 1000 + 8192 + 64);
        assert_eq!(target_context_tokens(1000, 50_000, 270_336), 51_001);
        assert_eq!(target_context_tokens(1000, 500_000, 270_336), 270_336);
        assert_eq!(slot_max_output_tokens(4096, 32_768, 30_000, true), 2767);
        assert_eq!(slot_max_output_tokens(4096, 32_768, 28_000, true), 4096);
        assert_eq!(slot_max_output_tokens(4096, 32_768, 30_000, false), 2768);
        assert_eq!(slot_max_output_tokens(4096, 32_768, 32_768, true), 0);
        assert_eq!(slot_max_output_tokens(4096, 32_768, 32_767, true), 0);
        assert_eq!(slot_max_output_tokens(4096, 32_768, 32_767, false), 1);
    }

    #[test]
    fn speculative_rollback_keep_excludes_unemitted_drafts() {
        // no drafts accepted: keep only the anchor
        assert_eq!(spec_rollback_keep(&[], 100, 1, false), 1);
        // all accepted drafts emitted, stop on bonus: keep anchor + all drafts
        assert_eq!(spec_rollback_keep(&[10, 11, 12], 100, 10, false), 4);
        // length stop on second emitted draft (output 5 -> 6 -> 7 reaches max 7): keep anchor + first two drafts
        assert_eq!(spec_rollback_keep(&[10, 11, 12], 7, 5, false), 3);
        // EOS on first accepted draft: keep anchor only (EOS is replaced by the terminator later)
        assert_eq!(spec_rollback_keep(&[IM_END_ID, 11, 12], 100, 10, false), 1);
        // ignore_eos treats IM_END as a normal emitted content token
        assert_eq!(spec_rollback_keep(&[IM_END_ID, ENDOFTEXT_ID], 100, 10, true), 3);
        assert_eq!(spec_rollback_keep(&[10, ENDOFTEXT_ID, 12], 100, 10, false), 2);
    }
}
