use anyhow::Result;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Instant;
use tokio::sync::mpsc;
use tracing::{error, info};

use crate::dflash2::{DFlash2Cache, DFlash2Model, DFlash2Workspace, DFLASH_SLIDING_WINDOW};
use crate::model::{CacheSnapshot, Qwen4Model, SessionCache, Workspace, H, HC_DIM, PREFILL_CHUNK};
use crate::mtp::{MtpCache, MtpModel, MtpSnapshot, MtpWorkspace};
use crate::responses_api::{ResponseObject, ResponseStore, StoredResponse};
use crate::tokenizer::{ENDOFTEXT_ID, IM_END_ID};

pub struct InferenceJob {
    pub resp_id: String,
    pub previous_response_id: Option<String>,
    pub delta_tokens: Vec<i32>,
    pub system_prefix_len: usize,
    pub max_output_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub store: bool,
    pub ignore_eos: bool,
    pub cache_prompt: bool,
    pub cache_salt: Option<String>,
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
    pub snapshot: Option<CacheSnapshot>,
}

struct ActiveJob {
    slot_idx: usize,
    resp_id: String,
    next_tok: i32,
    output_tokens: usize,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    store: bool,
    ignore_eos: bool,
    use_dflash: bool,
    df_steps: usize,
    df_acc_total: usize,
    use_mtp: bool,
    mtp_drafts: Vec<i32>,
    mtp_steps: usize,
    mtp_acc_total: usize,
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
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self { prefill_chunk_busy: 2048, prefill_share: 1.0, prefill_batch_tokens: 8192 }
    }
}

impl SchedulerConfig {
    /// Clamps user-supplied values into the ranges the workspaces are sized for.
    pub fn normalized(self) -> Self {
        let prefill_batch_tokens = self.prefill_batch_tokens.clamp(PREFILL_CHUNK, MAX_PREFILL_BATCH_TOKENS);
        let prefill_share = if self.prefill_share.is_nan() { 1.0 } else { self.prefill_share.clamp(0.05, 1.0) };
        Self {
            prefill_chunk_busy: self.prefill_chunk_busy.clamp(16, prefill_batch_tokens),
            prefill_share,
            prefill_batch_tokens,
        }
    }

    /// Prefill credit earned per ms of decode (share 0.5 -> 1 ms decode buys 1 ms prefill).
    /// `INFINITY` means prefill always runs when pending.
    pub fn credit_rate(&self) -> f64 {
        if self.prefill_share >= 1.0 {
            f64::INFINITY
        } else {
            self.prefill_share / (1.0 - self.prefill_share)
        }
    }
}

/// Hard limit on resident GPU slots (batched decode graphs and `verify_logits` hold 8 rows).
pub const MAX_SLOTS: usize = 8;

/// Longest cached prefix of `tokens` under the same `salt`.
/// A prefix must be strictly shorter than `tokens`, so at least one token is left to prefill.
/// Returns `(entry index, prefix length)`.
fn longest_prefix<'a>(
    entries: impl Iterator<Item = (&'a [i32], Option<&'a str>)>,
    tokens: &[i32],
    salt: Option<&str>,
) -> Option<(usize, usize)> {
    entries
        .enumerate()
        .filter(|(_, (t, s))| *s == salt && t.len() < tokens.len() && tokens.starts_with(t))
        .map(|(i, (t, _))| (i, t.len()))
        .max_by_key(|&(_, len)| len)
}

/// Chooses between the best turn-cache and system-cache hits; ties go to the turn cache.
/// Returns `(is_system, index)`.
fn pick_prefix(best_turn: Option<(usize, usize)>, best_sys: Option<(usize, usize)>) -> Option<(bool, usize)> {
    match (best_turn, best_sys) {
        (Some((ti, tl)), Some((si, sl))) => Some(if tl >= sl { (false, ti) } else { (true, si) }),
        (Some((ti, _)), None) => Some((false, ti)),
        (None, Some((si, _))) => Some((true, si)),
        (None, None) => None,
    }
}

/// Part of the prefill chunk `[off, end)` of a `total`-token prompt that DFlash2 must ingest:
/// only the last `DFLASH_SLIDING_WINDOW` prompt tokens are visible to the drafter.
/// Returns `(row offset inside the chunk, row count)`; the count never exceeds the window.
pub(crate) fn dflash_ingest_window(off: usize, end: usize, total: usize) -> Option<(usize, usize)> {
    let keep_start = total.saturating_sub(DFLASH_SLIDING_WINDOW);
    if end <= keep_start || end <= off {
        return None;
    }
    let ingest_start = off.max(keep_start);
    Some((ingest_start - off, end - ingest_start))
}

/// Splits `n` rows into consecutive `(start, len)` pieces of at most `max` rows.
pub(crate) fn sub_chunks(n: usize, max: usize) -> impl Iterator<Item = (usize, usize)> {
    let max = max.max(1);
    (0..n).step_by(max).map(move |s| (s, (n - s).min(max)))
}

struct GpuSlot {
    cache: SessionCache,
    df_cache: Option<DFlash2Cache>,
    mtp_cache: Option<MtpCache>,
    busy: bool,
    resident_resp_id: Option<String>,
    last_used: u64,
}

struct PrefixEntry {
    tokens: Vec<i32>,
    salt: Option<String>,
    snapshot: CacheSnapshot,
    mtp_snapshot: Option<MtpSnapshot>,
    last_used: u64,
}

const MAX_SYSTEM_PREFIXES: usize = 8;
/// Sequences per packed prefill pass (bounded by the 8 logits rows of `verify_logits`).
const MAX_PREFILL_SEQS: usize = 8;
/// Upper bound for the packed prefill workspace (MoE activation scratch is sized for this).
const MAX_PREFILL_BATCH_TOKENS: usize = 8192;
const MAX_TURN_PREFIXES: usize = 24;
const MAX_TURN_PREFIX_BYTES: usize = 24 * 1024 * 1024 * 1024; // 24 GiB cap (safe for 16+ agents on 128 GB GB10)

fn insert_system_prefix(
    sys_cache: &mut Vec<PrefixEntry>,
    tokens: Vec<i32>,
    salt: Option<String>,
    snapshot: CacheSnapshot,
    mtp_snapshot: Option<MtpSnapshot>,
    tick: u64,
) {
    if let Some(e) = sys_cache.iter_mut().find(|e| e.salt == salt && e.tokens == tokens) {
        e.last_used = tick;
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
        mtp_snapshot,
        last_used: tick,
    });
}

fn insert_turn_prefix(
    turn_cache: &mut Vec<PrefixEntry>,
    tokens: Vec<i32>,
    salt: Option<String>,
    snapshot: CacheSnapshot,
    mtp_snapshot: Option<MtpSnapshot>,
    tick: u64,
) {
    if let Some(e) = turn_cache.iter_mut().find(|e| e.salt == salt && e.tokens == tokens) {
        e.last_used = tick;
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
            mtp_snapshot,
            last_used: tick,
        };
    } else {
        turn_cache.push(PrefixEntry {
            tokens,
            salt,
            snapshot,
            mtp_snapshot,
            last_used: tick,
        });
    }

    // Enforce count & memory budget (LRU eviction)
    loop {
        let total_bytes: usize = turn_cache.iter().map(|e| e.snapshot.data.len_bytes()).sum();
        if turn_cache.len() <= MAX_TURN_PREFIXES && (total_bytes <= MAX_TURN_PREFIX_BYTES || turn_cache.len() <= 1) {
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
}

pub fn spawn_scheduler(
    model: Qwen4Model,
    dflash: Option<(DFlash2Model, usize)>,
    mtp: Option<(MtpModel, usize)>,
    max_context: usize,
    max_slots: usize,
    max_stored_responses: usize,
    config: SchedulerConfig,
) -> Result<BatchSchedulerHandle> {
    let max_slots = max_slots.clamp(1, MAX_SLOTS);
    let config = config.normalized();
    let SchedulerConfig { prefill_batch_tokens, prefill_chunk_busy, prefill_share } = config;
    let credit_rate = config.credit_rate();
    let store = Arc::new(StdMutex::new(ResponseStore::<StoredResponse>::new(max_stored_responses)));
    let store_bg = store.clone();
    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<InferenceJob>();

    let mut workspace = Workspace::new(prefill_batch_tokens, max_context)?;
    let df_ws = if dflash.is_some() {
        // Prefill chunks are no longer capped for DFlash2, so the ingest scratch must hold
        // the whole sliding window (see `dflash_ingest_window`).
        Some(DFlash2Workspace::new(DFLASH_SLIDING_WINDOW)?)
    } else {
        None
    };
    let mtp_ws = if mtp.is_some() {
        Some(MtpWorkspace::new(PREFILL_CHUNK)?)
    } else {
        None
    };
    let mut slots = Vec::with_capacity(max_slots);
    for _ in 0..max_slots {
        slots.push(GpuSlot {
            cache: SessionCache::new(max_context)?,
            df_cache: if dflash.is_some() { Some(DFlash2Cache::new()?) } else { None },
            mtp_cache: if mtp.is_some() { Some(MtpCache::new(max_context)?) } else { None },
            busy: false,
            resident_resp_id: None,
            last_used: 0,
        });
    }
    info!(
        "Qwen4 Continuous Batching Scheduler ready: {} resident GPU slots (max_context={}, chunked+batched prefill: batch_tokens={}, busy_tokens={}, share={:.2})",
        max_slots, max_context, prefill_batch_tokens, prefill_chunk_busy, prefill_share
    );

    std::thread::Builder::new()
        .name("qwen4-gpu-scheduler".to_string())
        .spawn(move || {
            let _ = crate::cuda::init_device(0);
            let mut pending: VecDeque<InferenceJob> = VecDeque::new();
            let mut active: Vec<ActiveJob> = Vec::new();
            let mut prefilling: Vec<PrefillJob> = Vec::new();
            let mut sys_prefix_cache: Vec<PrefixEntry> = Vec::new();
            let mut turn_prefix_cache: Vec<PrefixEntry> = Vec::new();
            let mut tick: u64 = 0;
            // Prefill credit in ms: decode steps earn it, prefill chunks spend it (only while agents decode).
            let mut prefill_credit_ms: f64 = 0.0;

            loop {
                // 1. Wait if idle, else drain all newly arrived concurrent requests
                if active.is_empty() && pending.is_empty() && prefilling.is_empty() {
                    match job_rx.blocking_recv() {
                        Some(j) => pending.push_back(j),
                        None => break,
                    }
                }
                while let Ok(j) = job_rx.try_recv() {
                    pending.push_back(j);
                }

                // 2. Admit all pending jobs into free GPU slots
                while !pending.is_empty() {
                    if !slots.iter().any(|s| !s.busy) {
                        break;
                    }
                    let mut job = pending.pop_front().unwrap();
                    if job.prompt_logprobs_tx.is_none() && job.token_tx.is_closed() {
                        info!("job_cancelled_queued resp={}", job.resp_id);
                        continue;
                    }
                    tick += 1;

                    let chosen_slot = if let Some(ref prev_id) = job.previous_response_id {
                        slots
                            .iter()
                            .enumerate()
                            .find(|(_, s)| !s.busy && s.resident_resp_id.as_deref() == Some(prev_id.as_str()))
                            .map(|(i, _)| i)
                    } else {
                        None
                    }
                    .unwrap_or_else(|| {
                        slots
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| !s.busy)
                            .min_by_key(|(_, s)| s.last_used)
                            .map(|(i, _)| i)
                            .unwrap()
                    });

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

                    let mut use_dflash = dflash.is_some();
                    let mut use_mtp = mtp.is_some();
                    let mut prefix_matched = 0usize;
                    let cache_ready = if let Some(ref prev_id) = job.previous_response_id {
                        if slot.resident_resp_id.as_deref() == Some(prev_id.as_str()) {
                            use_mtp = false;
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
                    } else if !job.cache_prompt {
                        if let Some(ref mut dc) = slot.df_cache {
                            dc.reset();
                        }
                        if let Some(ref mut mc) = slot.mtp_cache {
                            mc.reset();
                        }
                        slot.cache.reset()
                    } else {
                        // Search BOTH pinned system_tools cache and per-agent turn cache for longest prefix match
                        let salt = job.cache_salt.as_deref();
                        let best_turn = longest_prefix(
                            turn_prefix_cache.iter().map(|e| (e.tokens.as_slice(), e.salt.as_deref())),
                            &job.delta_tokens,
                            salt,
                        );
                        let best_sys = longest_prefix(
                            sys_prefix_cache.iter().map(|e| (e.tokens.as_slice(), e.salt.as_deref())),
                            &job.delta_tokens,
                            salt,
                        );
                        let chosen = pick_prefix(best_turn, best_sys);

                        if let Some((is_sys, idx)) = chosen {
                            use_dflash = false;
                            let rt0 = Instant::now();
                            let entry = if is_sys { &mut sys_prefix_cache[idx] } else { &mut turn_prefix_cache[idx] };
                            entry.last_used = tick;
                            prefix_matched = entry.tokens.len();
                            let r = slot.cache.restore(&entry.snapshot);
                            if r.is_ok() && use_mtp {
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

                    // Queue for chunked prefill (no forward pass here, so decoding agents keep running).
                    // The slot's cache no longer matches any stored response once prefill starts.
                    slot.resident_resp_id = None;
                    if job.delta_tokens.len() <= prefix_matched {
                        slot.busy = false;
                        let _ = job.token_tx.send(JobEvent::Error("empty_prompt: nothing to prefill".to_string()));
                        continue;
                    }
                    let want_sys_snap = job.cache_prompt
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
                        if p.use_dflash && !plan.is_empty() {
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
                        if p.use_dflash {
                            break;
                        }
                    }
                    let step_tokens: usize = plan.iter().map(|&(_, off, end)| end - off).sum();
                    let batched = plan.len() > 1;

                    let ct0 = Instant::now();
                    let mut res = if !batched {
                        let (pi, off, end) = plan[0];
                        let p = &prefilling[pi];
                        let slot = &mut slots[p.slot_idx];
                        let total = p.job.delta_tokens.len();
                        let is_last = end == total;
                        let chunk_start = slot.cache.seq_len;
                        let df_window = if p.use_dflash { dflash_ingest_window(off, end, total) } else { None };
                        let need_dflash_taps = df_window.is_some();
                        let r = model.forward_chunk(
                            &mut workspace,
                            &mut slot.cache,
                            p.slot_idx,
                            &p.job.delta_tokens[off..end],
                            is_last,
                            need_dflash_taps,
                        );
                        if let (true, Some((tap_row_off, ingest_n))) = (r.is_ok(), df_window) {
                            if let (Some((ref df, _)), Some(ref dws), Some(ref mut dc)) = (&dflash, &df_ws, &mut slot.df_cache) {
                                let taps_ptr = unsafe { (workspace.dflash_taps.as_ptr() as *const u8).add(tap_row_off * 5 * H * 2) as *const std::ffi::c_void };
                                if let Err(e) = df.ingest_context_ptr(&model.cublas, dws, dc, taps_ptr, ingest_n, chunk_start + tap_row_off) {
                                    error!("DFlash2 ingest error: {:?}", e);
                                }
                            }
                        }
                        if r.is_ok() && p.use_mtp {
                            if let (Some((ref m, _)), Some(ref mws), Some(ref mut mc)) = (&mtp, &mtp_ws, &mut slot.mtp_cache) {
                                let n = end - off;
                                let mut ok = true;
                                if chunk_start > 0 {
                                    if m.forward(&model, &workspace.dequant_scratch, mws, mc, mc.pending_hyper.as_ptr(), &p.job.delta_tokens[off..off + 1], chunk_start - 1, false).is_err() {
                                        ok = false;
                                    }
                                }
                                if ok && n > 1 {
                                    for (sub, step) in sub_chunks(n - 1, PREFILL_CHUNK) {
                                        let h_ptr = unsafe { (workspace.hyper.as_ptr() as *const u8).add(sub * HC_DIM * 2) as *const std::ffi::c_void };
                                        if m.forward(&model, &workspace.dequant_scratch, mws, mc, h_ptr, &p.job.delta_tokens[off + 1 + sub..off + 1 + sub + step], chunk_start + sub, false).is_err() {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok && n > 0 {
                                    let last_src = unsafe { (workspace.hyper.as_ptr() as *const u8).add((n - 1) * HC_DIM * 2) as *const std::ffi::c_void };
                                    let _ = mc.pending_hyper.copy_from_raw_device(last_src, HC_DIM * 2);
                                }
                            }
                        }
                        r
                    } else {
                        // Every job owns a distinct slot, so these mutable cache borrows never alias.
                        let mut cache_ptrs: Vec<*mut SessionCache> = plan
                            .iter()
                            .map(|&(pi, _, _)| &mut slots[prefilling[pi].slot_idx].cache as *mut SessionCache)
                            .collect();
                        let mut cache_refs: Vec<&mut SessionCache> = cache_ptrs.iter_mut().map(|p| unsafe { &mut **p }).collect();
                        let chunks: Vec<&[i32]> = plan.iter().map(|&(pi, off, end)| &prefilling[pi].job.delta_tokens[off..end]).collect();
                        let need_logits: Vec<bool> = plan.iter().map(|&(pi, _, end)| end == prefilling[pi].job.delta_tokens.len()).collect();
                        let chunk_starts: Vec<usize> = plan.iter().map(|&(pi, _, _)| slots[prefilling[pi].slot_idx].cache.seq_len).collect();
                        let r = model.forward_prefill_batch(&mut workspace, &mut cache_refs, &chunks, &need_logits);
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
                                                if m.forward(&model, &workspace.dequant_scratch, mws, mc, mc.pending_hyper.as_ptr(), &p.job.delta_tokens[off..off + 1], cs - 1, false).is_err() {
                                                    ok = false;
                                                }
                                            }
                                            if ok && n > 1 {
                                                let mut sub = 0usize;
                                                while sub < n - 1 {
                                                    let step = (n - 1 - sub).min(PREFILL_CHUNK);
                                                    let h_ptr = unsafe { (workspace.hyper.as_ptr() as *const u8).add((row_off + sub) * HC_DIM * 2) as *const std::ffi::c_void };
                                                    if m.forward(&model, &workspace.dequant_scratch, mws, mc, h_ptr, &p.job.delta_tokens[off + 1 + sub..off + 1 + sub + step], cs + sub, false).is_err() {
                                                        ok = false;
                                                        break;
                                                    }
                                                    sub += step;
                                                }
                                            }
                                            if ok {
                                                let last_src = unsafe { (workspace.hyper.as_ptr() as *const u8).add((row_off + n - 1) * HC_DIM * 2) as *const std::ffi::c_void };
                                                let _ = mc.pending_hyper.copy_from_raw_device(last_src, HC_DIM * 2);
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
                            if p.want_sys_snap && end == p.job.system_prefix_len {
                                if let Ok(snap) = slot.cache.snapshot() {
                                    let mtp_snap = if p.use_mtp {
                                        slot.mtp_cache.as_ref().and_then(|mc| mc.snapshot().ok())
                                    } else {
                                        None
                                    };
                                    if p.job.cache_salt.is_some() {
                                        info!("prefix_cache_save resp={} kind=salted_replay tokens={}", p.job.resp_id, end);
                                        insert_turn_prefix(&mut turn_prefix_cache, p.job.delta_tokens[..end].to_vec(), p.job.cache_salt.clone(), snap, mtp_snap, tick);
                                    } else {
                                        info!("prefix_cache_save resp={} kind=system_tools tokens={} (pinned)", p.job.resp_id, end);
                                        insert_system_prefix(&mut sys_prefix_cache, p.job.delta_tokens[..end].to_vec(), None, snap, mtp_snap, tick);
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

                        // Remove highest index first so swap_remove never moves a pending index.
                        finished.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                        for (pi, row) in finished {
                            let p = prefilling.swap_remove(pi);
                            let PrefillJob { job, slot_idx, prefix_matched, use_dflash, mut use_mtp, admitted_at, compute_ms, .. } = p;
                            let slot = &mut slots[slot_idx];
                            let total = job.delta_tokens.len();
                            let tokens_to_prefill = total - prefix_matched;

                            if job.cache_prompt
                                && job.previous_response_id.is_none()
                                && job.delta_tokens.len() >= 1024
                                && job.delta_tokens.len() > job.system_prefix_len + 128
                                && prefix_matched < job.delta_tokens.len()
                            {
                                if let Ok(snap) = slot.cache.snapshot() {
                                    let mtp_snap = if use_mtp {
                                        slot.mtp_cache.as_ref().and_then(|mc| mc.snapshot().ok())
                                    } else {
                                        None
                                    };
                                    insert_turn_prefix(&mut turn_prefix_cache, job.delta_tokens.clone(), job.cache_salt.clone(), snap, mtp_snap, tick);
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
                                None => model.sample_next_token(&mut workspace, job.temperature, job.top_p),
                                Some(r) => model.sample_logits_row(&mut workspace, r, job.temperature, job.top_p),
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
                                        if hit_eos && job.store {
                                            let _ = model.forward_chunk(&mut workspace, &mut slot.cache, slot_idx, &[IM_END_ID], false, false);
                                        }
                                        finish_slot(slot, &job.resp_id, job.store, hit_eos, prefill_ms, 0.0, 1, prefix_matched, &job.token_tx, job.finalize_tx);
                                    } else {
                                        let mut mtp_drafts = Vec::new();
                                        if use_mtp {
                                            if let (Some((ref m, mtp_k)), Some(ref mws), Some(ref mut mc)) = (&mtp, &mtp_ws, &mut slot.mtp_cache) {
                                                let pos = slot.cache.seq_len;
                                                if pos > 0 && pos + mtp_k + 1 <= slot.cache.max_ctx {
                                                    match m.forward(&model, &workspace.dequant_scratch, mws, mc, mc.pending_hyper.as_ptr(), &[first_tok], pos - 1, true) {
                                                        Ok(Some(d1)) => {
                                                            mtp_drafts.push(first_tok);
                                                            mtp_drafts.push(d1);
                                                            let mut prev_d = d1;
                                                            for step in 1..*mtp_k {
                                                                if let Ok(Some(dn)) = m.forward(&model, &workspace.dequant_scratch, mws, mc, mws.last_hyper.as_ptr(), &[prev_d], pos + step - 1, true) {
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
                                        active.push(ActiveJob {
                                            slot_idx,
                                            resp_id: job.resp_id,
                                            next_tok: first_tok,
                                            output_tokens: 1,
                                            max_output_tokens: job.max_output_tokens,
                                            temperature: job.temperature,
                                            top_p: job.top_p,
                                            store: job.store,
                                            ignore_eos: job.ignore_eos,
                                            use_dflash,
                                            df_steps: 0,
                                            df_acc_total: 0,
                                            use_mtp,
                                            mtp_drafts,
                                            mtp_steps: 0,
                                            mtp_acc_total: 0,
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
                    if a.use_dflash && dflash.as_ref().is_some_and(|&(_, blk_sz)| slot.cache.seq_len + blk_sz <= slot.cache.max_ctx) {
                        let (ref df, df_blk_sz) = dflash.as_ref().unwrap();
                        let df_blk_sz = *df_blk_sz;
                        let dws = df_ws.as_ref().unwrap();
                        let dc = slot.df_cache.as_mut().unwrap();
                        let anchor_pos = slot.cache.seq_len;
                        let draft_blk = match df.draft_block(&model, &workspace.dequant_scratch, dws, dc, a.next_tok, anchor_pos, df_blk_sz) {
                            Ok(blk) => blk,
                            Err(e) => {
                                error!("DFlash2 draft error: {:?}", e);
                                a.use_dflash = false;
                                continue;
                            }
                        };
                        let (k, bonus, old_ple_prev) = if a.temperature <= 1e-5 {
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
                            while k < df_blk_sz - 1 && verified[k] == draft_blk[k + 1] {
                                k += 1;
                            }
                            (k, verified[k], old_ple_prev)
                        } else {
                            match model.verify_block_k_stochastic(&mut workspace, &mut slot.cache, &draft_blk, a.temperature, a.top_p, true) {
                                Ok(v) => v,
                                Err(e) => {
                                    error!("DFlash2 stochastic verify error: {:?}", e);
                                    slot.busy = false;
                                    let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                    active.clear();
                                    continue;
                                }
                            }
                        };
                        let n_accept = k + 1;
                        a.df_steps += 1;
                        a.df_acc_total += n_accept;

                        let _ = model.rollback_verify_k(&workspace, &mut slot.cache, anchor_pos, old_ple_prev, &draft_blk, n_accept);
                        let _ = df.ingest_context(&model.cublas, dws, dc, &workspace.dflash_taps, n_accept, anchor_pos);

                        let mut done = false;
                        let mut hit_eos = false;
                        for idx in 0..k {
                            let tok = draft_blk[idx + 1];
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = !a.ignore_eos && (tok == IM_END_ID || tok == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                                break;
                            }
                        }
                        if !done {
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
                            if a.df_steps > 0 {
                                info!("dflash2_stats resp={} steps={} avg_accept={:.2}/{}", a.resp_id, a.df_steps, a.df_acc_total as f64 / a.df_steps as f64, df_blk_sz);
                            }
                            if hit_eos && a.store {
                                let _ = model.forward_chunk(&mut workspace, &mut slot.cache, a.slot_idx, &[IM_END_ID], false, false);
                            }
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    } else if a.use_mtp && a.mtp_drafts.len() >= 2 && a.temperature <= 1e-5 && slot.cache.seq_len + a.mtp_drafts.len() <= slot.cache.max_ctx {
                        let (ref m, mtp_k) = mtp.as_ref().unwrap();
                        let mws = mtp_ws.as_ref().unwrap();
                        let mc = slot.mtp_cache.as_mut().unwrap();
                        let anchor_pos = slot.cache.seq_len;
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

                        let _ = model.rollback_verify_k(&workspace, &mut slot.cache, anchor_pos, old_ple_prev, &a.mtp_drafts, n_accept);

                        let mut done = false;
                        let mut hit_eos = false;
                        let mut mtp_toks = Vec::with_capacity(n_accept);
                        for idx in 0..k {
                            let tok = a.mtp_drafts[idx + 1];
                            mtp_toks.push(tok);
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = !a.ignore_eos && (tok == IM_END_ID || tok == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                                break;
                            }
                        }
                        if !done {
                            mtp_toks.push(bonus);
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
                            match m.forward(&model, &workspace.dequant_scratch, mws, mc, workspace.hyper.as_ptr(), &mtp_toks, anchor_pos, true) {
                                Ok(Some(next_d1)) => {
                                    a.mtp_drafts.clear();
                                    a.mtp_drafts.push(bonus);
                                    a.mtp_drafts.push(next_d1);
                                    let mut prev_d = next_d1;
                                    for step in 1..*mtp_k {
                                        if let Ok(Some(next_dn)) = m.forward(&model, &workspace.dequant_scratch, mws, mc, mws.last_hyper.as_ptr(), &[prev_d], anchor_pos + n_accept + step - 1, true) {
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
                            if hit_eos && a.store {
                                let _ = model.forward_chunk(&mut workspace, &mut slot.cache, a.slot_idx, &[IM_END_ID], false, false);
                            }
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
                        let next_tok = match model.sample_next_token(&mut workspace, a.temperature, a.top_p) {
                            Ok(t) => t,
                            Err(e) => {
                                slot.busy = false;
                                let _ = a.token_tx.send(JobEvent::Error(e.to_string()));
                                active.clear();
                                continue;
                            }
                        };
                        a.output_tokens += 1;
                        a.next_tok = next_tok;
                        let _ = a.token_tx.send(JobEvent::Token(next_tok));
                        let hit_eos = !a.ignore_eos && (next_tok == IM_END_ID || next_tok == ENDOFTEXT_ID);
                        if hit_eos || a.output_tokens >= a.max_output_tokens {
                            let a = active.remove(0);
                            if hit_eos && a.store {
                                let _ = model.forward_chunk(&mut workspace, &mut slot.cache, a.slot_idx, &[IM_END_ID], false, false);
                            }
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        }
                    }
                } else if b <= 2
                    && mtp.is_some()
                    && active.iter().all(|a| a.use_mtp && a.mtp_drafts.len() >= 2 && slots[a.slot_idx].cache.seq_len + 2 <= slots[a.slot_idx].cache.max_ctx)
                {
                    // Batched MTP=1 speculative decode for B = 2..4 concurrent agents (T = 2*B <= 8)!
                    let (ref m, _) = mtp.as_ref().unwrap();
                    let mws = mtp_ws.as_ref().unwrap();
                    let slot_indices: Vec<usize> = active.iter().map(|a| a.slot_idx).collect();
                    let start_positions: Vec<usize> = slot_indices.iter().map(|&idx| slots[idx].cache.seq_len).collect();
                    let drafts: Vec<[i32; 2]> = active.iter().map(|a| [a.mtp_drafts[0], a.mtp_drafts[1]]).collect();
                    let temps: Vec<f32> = active.iter().map(|a| a.temperature).collect();
                    let top_ps: Vec<f32> = active.iter().map(|a| a.top_p).collect();

                    let mut cache_ptrs: Vec<*mut SessionCache> = slot_indices
                        .iter()
                        .map(|&idx| &mut slots[idx].cache as *mut SessionCache)
                        .collect();
                    let mut cache_refs: Vec<&mut SessionCache> = cache_ptrs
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

                    let mut still_active = Vec::with_capacity(b);
                    for (i, mut a) in active.into_iter().enumerate() {
                        let (k, bonus) = results[i];
                        let n_accept = k + 1;
                        a.mtp_steps += 1;
                        a.mtp_acc_total += n_accept;

                        let slot = &mut slots[a.slot_idx];
                        if k == 0 {
                            let _ = model.rollback_batch_mtp1_slot(&workspace, &mut slot.cache, i, start_positions[i], old_ples[i], drafts[i][0]);
                        }

                        let mut done = false;
                        let mut hit_eos = false;
                        let mut mtp_toks = Vec::with_capacity(n_accept);
                        if k == 1 {
                            let tok = drafts[i][1];
                            mtp_toks.push(tok);
                            a.output_tokens += 1;
                            let _ = a.token_tx.send(JobEvent::Token(tok));
                            let is_eos = !a.ignore_eos && (tok == IM_END_ID || tok == ENDOFTEXT_ID);
                            if is_eos || a.output_tokens >= a.max_output_tokens {
                                hit_eos = is_eos;
                                done = true;
                            }
                        }
                        if !done {
                            mtp_toks.push(bonus);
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
                            let h_ptr = unsafe { (workspace.hyper.as_ptr() as *const u8).add((i * 2) * HC_DIM * 2) as *const std::ffi::c_void };
                            match m.forward(&model, &workspace.dequant_scratch, mws, mc, h_ptr, &mtp_toks, start_positions[i], true) {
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
                            if hit_eos && a.store {
                                let mut c_ref = [&mut slot.cache];
                                let _ = model.decode_batch_slots(&mut workspace, &mut c_ref, &[IM_END_ID]);
                            }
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
                    let mut cache_ptrs: Vec<*mut SessionCache> = slot_indices
                        .iter()
                        .map(|&idx| &mut slots[idx].cache as *mut SessionCache)
                        .collect();
                    let mut cache_refs: Vec<&mut SessionCache> = cache_ptrs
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

                    let all_greedy = active.iter().all(|a| a.temperature <= 1e-5);
                    let sampled = if all_greedy {
                        model.sample_batch_greedy(&workspace, b)
                    } else {
                        let temps: Vec<f32> = active.iter().map(|a| a.temperature).collect();
                        let top_ps: Vec<f32> = active.iter().map(|a| a.top_p).collect();
                        model.sample_batch_topk20(&workspace, &temps, &top_ps)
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
                    for (mut a, next_tok) in active.into_iter().zip(sampled.into_iter()) {
                        a.output_tokens += 1;
                        a.next_tok = next_tok;
                        a.use_dflash = false; // df_cache not updated during batched steps
                        a.use_mtp = false;    // mtp_cache not updated during batched steps
                        let _ = a.token_tx.send(JobEvent::Token(next_tok));
                        let hit_eos = !a.ignore_eos && (next_tok == IM_END_ID || next_tok == ENDOFTEXT_ID);
                        if hit_eos || a.output_tokens >= a.max_output_tokens {
                            let slot = &mut slots[a.slot_idx];
                            if hit_eos && a.store {
                                let mut c_ref = [&mut slot.cache];
                                let _ = model.decode_batch_slots(&mut workspace, &mut c_ref, &[IM_END_ID]);
                            }
                            let dec_s = a.decode_t0.elapsed().as_secs_f64();
                            let tps = if dec_s > 0.0 && a.output_tokens > 1 { (a.output_tokens - 1) as f64 / dec_s } else { 0.0 };
                            finish_slot(slot, &a.resp_id, a.store, hit_eos, a.prefill_ms, tps, a.output_tokens, a.prefix_cached, &a.token_tx, a.finalize_tx);
                        } else {
                            still_active.push(a);
                        }
                    }
                    active = still_active;
                }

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

    Ok(BatchSchedulerHandle { job_tx, store })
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

    fn cfg(busy: usize, share: f64, batch: usize) -> SchedulerConfig {
        SchedulerConfig { prefill_chunk_busy: busy, prefill_share: share, prefill_batch_tokens: batch }
    }

    #[test]
    fn default_config_is_already_normalized() {
        let d = SchedulerConfig::default();
        let n = d.normalized();
        assert_eq!((n.prefill_chunk_busy, n.prefill_batch_tokens), (d.prefill_chunk_busy, d.prefill_batch_tokens));
        assert_eq!(n.prefill_share, d.prefill_share);
    }

    #[test]
    fn config_clamps_to_workspace_limits() {
        let n = cfg(1_000_000, 7.0, 1_000_000).normalized();
        assert_eq!(n.prefill_batch_tokens, MAX_PREFILL_BATCH_TOKENS);
        assert_eq!(n.prefill_chunk_busy, MAX_PREFILL_BATCH_TOKENS);
        assert_eq!(n.prefill_share, 1.0);

        let n = cfg(0, 0.0, 0).normalized();
        assert_eq!(n.prefill_batch_tokens, PREFILL_CHUNK);
        assert_eq!(n.prefill_chunk_busy, 16);
        assert_eq!(n.prefill_share, 0.05);

        // busy chunk can never exceed the packed batch budget
        let n = cfg(4096, 0.5, 2048).normalized();
        assert_eq!(n.prefill_chunk_busy, 2048);
    }

    #[test]
    fn config_nan_share_falls_back_to_full_share() {
        assert_eq!(cfg(2048, f64::NAN, 8192).normalized().prefill_share, 1.0);
    }

    #[test]
    fn credit_rate_matches_share() {
        assert!(cfg(2048, 1.0, 8192).credit_rate().is_infinite());
        assert!((cfg(2048, 0.5, 8192).credit_rate() - 1.0).abs() < 1e-12);
        assert!((cfg(2048, 0.25, 8192).credit_rate() - 1.0 / 3.0).abs() < 1e-12);
    }

    fn entries<'a>(v: &'a [(Vec<i32>, Option<String>)]) -> impl Iterator<Item = (&'a [i32], Option<&'a str>)> {
        v.iter().map(|(t, s)| (t.as_slice(), s.as_deref()))
    }

    #[test]
    fn longest_prefix_picks_longest_matching_entry() {
        let cache = vec![
            (vec![1, 2], None),
            (vec![1, 2, 3, 4], None),
            (vec![1, 9, 9], None),
            (vec![1, 2, 3], None),
        ];
        assert_eq!(longest_prefix(entries(&cache), &[1, 2, 3, 4, 5], None), Some((1, 4)));
        assert_eq!(longest_prefix(entries(&cache), &[1, 2, 3, 7], None), Some((3, 3)));
        assert_eq!(longest_prefix(entries(&cache), &[7, 7, 7], None), None);
    }

    #[test]
    fn longest_prefix_requires_a_token_left_to_prefill() {
        let cache = vec![(vec![1, 2, 3], None)];
        assert_eq!(longest_prefix(entries(&cache), &[1, 2, 3], None), None);
        assert_eq!(longest_prefix(entries(&cache), &[1, 2, 3, 4], None), Some((0, 3)));
    }

    #[test]
    fn longest_prefix_never_crosses_cache_salts() {
        let cache = vec![(vec![1, 2, 3], Some("tenant-a".to_string())), (vec![1, 2], None)];
        let q = [1, 2, 3, 4];
        assert_eq!(longest_prefix(entries(&cache), &q, Some("tenant-a")), Some((0, 3)));
        assert_eq!(longest_prefix(entries(&cache), &q, Some("tenant-b")), None);
        assert_eq!(longest_prefix(entries(&cache), &q, None), Some((1, 2)));
    }

    #[test]
    fn pick_prefix_prefers_longer_and_turn_on_ties() {
        assert_eq!(pick_prefix(None, None), None);
        assert_eq!(pick_prefix(Some((2, 10)), None), Some((false, 2)));
        assert_eq!(pick_prefix(None, Some((1, 10))), Some((true, 1)));
        assert_eq!(pick_prefix(Some((2, 10)), Some((1, 11))), Some((true, 1)));
        assert_eq!(pick_prefix(Some((2, 11)), Some((1, 10))), Some((false, 2)));
        assert_eq!(pick_prefix(Some((2, 10)), Some((1, 10))), Some((false, 2)));
    }

    #[test]
    fn dflash_window_skips_chunks_before_the_window() {
        let total = 10_000;
        let keep = total - DFLASH_SLIDING_WINDOW;
        assert_eq!(dflash_ingest_window(0, keep, total), None);
        assert_eq!(dflash_ingest_window(0, keep + 1, total), Some((keep, 1)));
    }

    #[test]
    fn dflash_window_short_prompt_ingests_whole_chunk() {
        assert_eq!(dflash_ingest_window(0, 300, 300), Some((0, 300)));
        assert_eq!(dflash_ingest_window(100, 300, 300), Some((0, 200)));
        assert_eq!(dflash_ingest_window(300, 300, 300), None);
    }

    /// Regression test for v0.1.4: with the prefill cap removed, one chunk can cover the whole
    /// window, so the DFlash2 ingest workspace must be sized for `DFLASH_SLIDING_WINDOW` rows.
    #[test]
    fn dflash_window_never_exceeds_ingest_workspace() {
        for total in [1, 1023, 1024, 1025, 2047, 2048, 2049, 3000, 8192, 32_768, 100_000] {
            for chunk in [16, 512, 1024, 2048, 4096, MAX_PREFILL_BATCH_TOKENS] {
                let mut off = 0;
                let mut ingested = 0;
                while off < total {
                    let end = (off + chunk).min(total);
                    if let Some((row, n)) = dflash_ingest_window(off, end, total) {
                        assert!(n <= DFLASH_SLIDING_WINDOW, "total={total} chunk={chunk} n={n}");
                        assert!(row + n == end - off);
                        ingested += n;
                    }
                    off = end;
                }
                assert_eq!(ingested, total.min(DFLASH_SLIDING_WINDOW), "total={total} chunk={chunk}");
            }
        }
    }

    #[test]
    fn sub_chunks_cover_range_exactly() {
        assert_eq!(sub_chunks(0, 1024).count(), 0);
        assert_eq!(sub_chunks(5, 1024).collect::<Vec<_>>(), vec![(0, 5)]);
        assert_eq!(sub_chunks(2049, 1024).collect::<Vec<_>>(), vec![(0, 1024), (1024, 1024), (2048, 1)]);
        assert_eq!(sub_chunks(3, 0).collect::<Vec<_>>(), vec![(0, 1), (1, 1), (2, 1)]);
        for n in [1, 1023, 1024, 1025, 8191] {
            let total: usize = sub_chunks(n, PREFILL_CHUNK).map(|(_, l)| l).sum();
            assert_eq!(total, n);
            assert!(sub_chunks(n, PREFILL_CHUNK).all(|(_, l)| l >= 1 && l <= PREFILL_CHUNK));
        }
    }
}
