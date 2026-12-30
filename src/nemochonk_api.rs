//! OpenAI-compatible HTTP server, continuous-batching scheduler & selftest runner
//! for Mistral 5 / NemoChonk-Nano-95B.

use anyhow::Result;
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, Sse},
        IntoResponse,
    },
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio_stream::wrappers::ReceiverStream;

use crate::arch::nemochonk::{
    NemoCacheSnapshot, NemoChonkModel, NemoSessionCache, NemoWorkspace, NEMO_MAX_SLOTS,
    NEMO_MAX_VERIFY_T, NEMO_MTP_RARE_MAX,
};
use crate::dflash2::{DFlash2Cache, DFlash2Model, DFlash2Snapshot, DFlash2Workspace};
use crate::cuda::{self, CublasHandle, DeviceBuf};
use crate::suffix::SuffixAutomaton;
use crate::telemetry::{ActiveBanner, SlotSnapshot, Telemetry};
use crate::tekken::{
    TekkenPart, TekkenTokenizer, TekkenTurn, TEKKEN_ARGS_ID, TEKKEN_BOS_ID, TEKKEN_CALL_ID,
    TEKKEN_EOS_ID, TEKKEN_IMG_ID, TEKKEN_SYS_END_ID, TEKKEN_THINK_END_ID, TEKKEN_THINK_START_ID,
    TEKKEN_TOOL_CALLS_ID,
};
use crate::tokenizer::Utf8Stream;

pub struct NemoServerInner {
    pub model: NemoChonkModel,
    pub cublas: CublasHandle,
    pub cache: NemoSessionCache,
    pub ws: NemoWorkspace,
}

enum NemoEvent {
    Token(i32),
    PromptLogprobs(Vec<Option<f32>>),
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        finish_reason: &'static str,
        decode_s: f64,
        ttft_ms: f64,
    },
    Error(String),
}

pub struct NemoImageInput {
    pub patches_bf16: Vec<u16>,
    pub h_p: usize,
    pub w_p: usize,
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn preprocess_image_url(
    url: &str,
    max_image_size: usize,
    patch_size: usize,
    merge: usize,
) -> Result<NemoImageInput> {
    use base64::Engine as _;
    let raw_bytes = if let Some(rest) = url.strip_prefix("data:") {
        let comma = rest
            .find(',')
            .ok_or_else(|| anyhow::anyhow!("Invalid data: image URL (missing comma)"))?;
        let meta = &rest[..comma];
        let payload = &rest[comma + 1..];
        if !meta.contains(";base64") {
            anyhow::bail!("Only base64-encoded data: image URLs are supported");
        }
        let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(&cleaned)
            .map_err(|e| anyhow::anyhow!("Invalid base64 image data: {}", e))?
    } else if let Some(path) = url.strip_prefix("file://") {
        std::fs::read(path).map_err(|e| anyhow::anyhow!("Failed to read {}: {}", path, e))?
    } else {
        anyhow::bail!("Unsupported image_url scheme (expected data:image/...;base64,... or file://...)");
    };

    let img = image::load_from_memory(&raw_bytes)
        .map_err(|e| anyhow::anyhow!("Failed to decode image: {}", e))?
        .to_rgb8();
    let orig_w = img.width() as usize;
    let orig_h = img.height() as usize;
    if orig_w == 0 || orig_h == 0 {
        anyhow::bail!("Image has zero dimensions");
    }

    let unit = patch_size * merge; // 28
    let max_aligned = (max_image_size / unit).max(1) * unit;
    let (mut w, mut h) = if orig_w.max(orig_h) > max_image_size {
        let scale = (max_image_size as f64) / (orig_w.max(orig_h) as f64);
        (
            (orig_w as f64 * scale).round() as usize,
            (orig_h as f64 * scale).round() as usize,
        )
    } else {
        (orig_w, orig_h)
    };
    w = (((w + unit / 2) / unit).max(1) * unit).min(max_aligned);
    h = (((h + unit / 2) / unit).max(1) * unit).min(max_aligned);

    let resized = if w != orig_w || h != orig_h {
        image::imageops::resize(&img, w as u32, h as u32, image::imageops::FilterType::CatmullRom)
    } else {
        img
    };

    let h_p = h / patch_size;
    let w_p = w / patch_size;
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let inv_std = [1.0f32 / 0.26862954, 1.0f32 / 0.26130258, 1.0f32 / 0.27577711];
    let patch_dim = 3 * patch_size * patch_size;
    let mut patches_bf16 = Vec::with_capacity(h_p * w_p * patch_dim);
    let raw = resized.as_raw();
    for py_idx in 0..h_p {
        let y0 = py_idx * patch_size;
        for px_idx in 0..w_p {
            let x0 = px_idx * patch_size;
            for c in 0..3usize {
                let m = mean[c];
                let istd = inv_std[c];
                for dy in 0..patch_size {
                    let row_base = (y0 + dy) * w * 3;
                    for dx in 0..patch_size {
                        let px = raw[row_base + (x0 + dx) * 3 + c] as f32 * (1.0f32 / 255.0);
                        patches_bf16.push(f32_to_bf16((px - m) * istd));
                    }
                }
            }
        }
    }
    Ok(NemoImageInput {
        patches_bf16,
        h_p,
        w_p,
    })
}

pub struct NemoJob {
    id: String,
    api: &'static str,
    prompt_ids: Vec<i32>,
    images: Vec<NemoImageInput>,
    max_new: usize,
    temperature: f32,
    top_p: f32,
    ignore_eos: bool,
    eval_prompt_logprobs: bool,
    tx: tokio::sync::mpsc::UnboundedSender<NemoEvent>,
}

/// Smallest prefill chunk while other requests are streaming.
const CONTENDED_PREFILL_MIN: usize = 3072;
/// Shorter chunks are dominated by fixed cost and say little about prefill speed.
const MIN_TIMED_PREFILL: usize = 1024;
/// Target duration of one prefill chunk while other requests are streaming. Long enough to keep
/// prefill efficient, short enough that active streams pause well under 2 s.
const CONTENDED_PREFILL_TARGET_S: f64 = 1.2;
/// Without a measurement of its own, a request starting deeper than this gets the smallest chunk:
/// prefill slows down with depth, so another request's speed would be too optimistic.
const CONTENDED_PREFILL_BORROW_DEPTH: usize = 32_768;

/// Prefill chunk size for one request while others are streaming, from the speed of its latest
/// chunk (`own`), or from the latest chunk of any request (`last`) if it has none yet.
fn contended_prefill_budget(own: Option<f64>, last: Option<f64>, off: usize, max_t: usize) -> usize {
    let rate = own.or(if off <= CONTENDED_PREFILL_BORROW_DEPTH { last } else { None });
    let tokens = rate.map_or(0, |r| (r * CONTENDED_PREFILL_TARGET_S) as usize);
    tokens.max(CONTENDED_PREFILL_MIN).min(max_t)
}

struct RunningReq {
    id: String,
    api: &'static str,
    prompt_ids: Vec<i32>,
    fed_tokens: Vec<i32>,
    vision_emb: Option<DeviceBuf>,
    has_vision: bool,
    prefill_off: usize,
    /// Measured speed of this request's latest prefill chunk (tokens/s).
    prefill_tok_s: Option<f64>,
    cached_tokens: usize,
    sys_end_pos: Option<usize>,
    need_save_prefix: bool,
    prefill_done: bool,
    logprobs_out: Option<Vec<Option<f32>>>,
    max_new: usize,
    temperature: f32,
    top_p: f32,
    ignore_eos: bool,
    gen_count: usize,
    next_tok: i32,
    mtp_acc_num: f32,
    mtp_acc_den: f32,
    mtp_full_streak: u8,
    mtp_cur_k: usize,
    sam: SuffixAutomaton,
    tx: tokio::sync::mpsc::UnboundedSender<NemoEvent>,
    req_t0: Instant,
    dec_t0: Instant,
    ttft_ms: f64,
}

struct BatchSlot {
    id: usize,
    cache: NemoSessionCache,
    df_cache: Option<DFlash2Cache>,
    last_hidden: DeviceBuf,
    req: Option<RunningReq>,
}

struct PrefixEntry {
    tokens: Vec<i32>,
    snap: NemoCacheSnapshot,
    df_snap: Option<DFlash2Snapshot>,
    last_hidden: Option<Vec<u8>>,
    first_tok: Option<i32>,
    last_used: u64,
}

const MAX_SYSTEM_PREFIXES: usize = 8;
const MAX_TURN_PREFIXES: usize = 16;
const MAX_TURN_PREFIX_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB cap (auto-scaled to free GPU VRAM & RAM)
const MIN_VRAM_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024; // always preserve >= 2 GiB free VRAM
const MIN_TURN_PREFIX_TOKENS: usize = 64;
const MIN_TURN_DELTA_TOKENS: usize = 128; // skip redundant turn-end snapshot if prompt-end already covers within 128 tok
const MAX_CONTENDED_TURN_SNAP_TOKENS: usize = 65_536; // avoid multi-GB stall on other actively decoding slots
/// Below this temperature a request decodes greedily (argmax), enabling exact-hit prefix replay.
const GREEDY_TEMP: f32 = 1e-5;
/// Above this temperature MTP draft acceptance collapses, so the batch decodes without MTP.
const MTP_MAX_TEMP: f32 = 0.8;

/// Normalize a per-slot speculative draft batch to a uniform draft length
/// `k = min_b drafts[b].len()` (0 if empty) and pack `[start_tok_b, draft_b[0..k]]`
/// slot-major into `flat_tokens`.
///
/// Mixed batches (e.g. a CPU suffix draft of length `k_req` paired with a lone MTP
/// slot whose confidence-gated early-stop returned fewer tokens) can yield unequal
/// per-slot draft lengths, while `forward_batched_slots_ex` requires every slot in
/// the batch to have identical `step_t = 1 + k` (`flat_tokens.len() == B * step_t`).
fn build_uniform_verify_batch(
    start_toks: &[i32],
    drafts: &mut [Vec<i32>],
) -> (usize, usize, Vec<i32>) {
    debug_assert_eq!(start_toks.len(), drafts.len());
    let k = drafts.iter().map(|d| d.len()).min().unwrap_or(0);
    let step_t = 1 + k;
    let mut flat_tokens = Vec::with_capacity(start_toks.len() * step_t);
    for (b, d) in drafts.iter_mut().enumerate() {
        d.truncate(k);
        flat_tokens.push(start_toks[b]);
        flat_tokens.extend_from_slice(d);
    }
    (k, step_t, flat_tokens)
}

/// Replace greedy tokens with sampled ones for slots whose request uses `temperature > 0`.
/// `toks` holds `active_idxs.len() * step_t` rows laid out slot-major, matching `ws.logits`.
fn apply_sampling(
    model: &NemoChonkModel,
    ws: &NemoWorkspace,
    slots: &[BatchSlot],
    active_idxs: &[usize],
    step_t: usize,
    toks: &mut [i32],
) -> Result<()> {
    let mut temps = Vec::with_capacity(toks.len());
    let mut top_ps = Vec::with_capacity(toks.len());
    let mut any = false;
    for &si in active_idxs {
        let (t, p) = slots[si]
            .req
            .as_ref()
            .map(|r| (r.temperature, r.top_p))
            .unwrap_or((0.0, 1.0));
        any |= t > GREEDY_TEMP;
        for _ in 0..step_t {
            temps.push(t);
            top_ps.push(p);
        }
    }
    if !any {
        return Ok(());
    }
    let sampled = model.sample_precomputed_topk20_rows(ws, toks.len(), &temps, &top_ps)?;
    for (i, tok) in toks.iter_mut().enumerate() {
        if temps[i] > GREEDY_TEMP {
            *tok = sampled[i];
        }
    }
    Ok(())
}

fn read_mem_info_bytes() -> Option<(usize, usize)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb = None;
    let mut avail_kb = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok());
        }
    }
    Some((avail_kb?.saturating_mul(1024), total_kb?.saturating_mul(1024)))
}

/// Live available GPU memory in bytes. On unified-memory GPUs (e.g. DGX Spark / GB10, where
/// `cudaMemGetInfo().total` matches system `MemTotal`), `cudaMemGetInfo().free` excludes
/// reclaimable Linux page cache, so use `max(cuda_free, MemAvailable)`. On discrete GPUs,
/// use `cuda_free` strictly.
fn available_vram_bytes() -> Option<usize> {
    let cuda_info = crate::cuda::mem_get_info().ok();
    let mem_info = read_mem_info_bytes();
    match (cuda_info, mem_info) {
        (Some((c_free, c_tot)), Some((m_avail, m_tot))) => {
            if c_tot.saturating_mul(10) >= m_tot.saturating_mul(8) {
                Some(c_free.max(m_avail))
            } else {
                Some(c_free)
            }
        }
        (Some((c_free, _)), None) => Some(c_free),
        (None, Some((m_avail, _))) => Some(m_avail),
        (None, None) => None,
    }
}

fn estimate_snapshot_bytes(seq_len: usize, kv_fp8: bool) -> usize {
    // NemoChonk snapshot: ~28 MiB GDP states + ~6.7 KiB/tok FP8 or ~11.2 KiB/tok BF16 DSA+MTP KV
    let bytes_per_tok = if kv_fp8 { 8 * 1024 } else { 12 * 1024 };
    seq_len.saturating_mul(bytes_per_tok).saturating_add(32 * 1024 * 1024)
}

/// Evict LRU prefix entries and verify live GPU VRAM headroom before allocating a snapshot.
/// Accounts for BOTH `sys_cache` and `turn_cache` against the shared `max_bytes` budget,
/// evicting transient turn snapshots before shared system-prompt snapshots.
/// Never evicts anything if the external VRAM shortfall is already larger than both caches combined.
fn prepare_prefix_budget(
    sys_cache: &mut Vec<PrefixEntry>,
    turn_cache: &mut Vec<PrefixEntry>,
    seq_len: usize,
    max_bytes: usize,
    kv_fp8: bool,
) -> bool {
    let est_new_bytes = estimate_snapshot_bytes(seq_len, kv_fp8);
    if max_bytes == 0 || est_new_bytes > max_bytes {
        return false;
    }
    let need_vram = est_new_bytes.saturating_add(MIN_VRAM_HEADROOM_BYTES);
    let cache_bytes: usize = sys_cache
        .iter()
        .chain(turn_cache.iter())
        .map(|e| e.snap.len_bytes())
        .sum();
    if let Some(free) = available_vram_bytes() {
        let vram_deficit = need_vram.saturating_sub(free);
        if vram_deficit > cache_bytes {
            return false;
        }
    }
    loop {
        let total_bytes: usize = sys_cache
            .iter()
            .chain(turn_cache.iter())
            .map(|e| e.snap.len_bytes())
            .sum();
        let vram_ok = available_vram_bytes()
            .map(|free| free >= need_vram)
            .unwrap_or(true);
        if total_bytes.saturating_add(est_new_bytes) <= max_bytes && vram_ok {
            return true;
        }
        if let Some((lru, _)) = turn_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            turn_cache.remove(lru);
        } else if let Some((lru, _)) = sys_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            sys_cache.remove(lru);
        } else {
            return vram_ok && est_new_bytes <= max_bytes;
        }
    }
}

fn insert_system_prefix(
    sys_cache: &mut Vec<PrefixEntry>,
    turn_cache: &mut Vec<PrefixEntry>,
    tokens: Vec<i32>,
    snap: NemoCacheSnapshot,
    df_snap: Option<DFlash2Snapshot>,
    last_hidden: Option<Vec<u8>>,
    tick: u64,
    max_bytes: usize,
) {
    if let Some(e) = sys_cache.iter_mut().find(|e| e.tokens == tokens) {
        e.last_used = tick;
        if e.last_hidden.is_none() && last_hidden.is_some() {
            e.last_hidden = last_hidden;
        }
        if e.df_snap.is_none() && df_snap.is_some() {
            e.df_snap = df_snap;
        }
        return;
    }
    sys_cache.push(PrefixEntry {
        tokens,
        snap,
        df_snap,
        last_hidden,
        first_tok: None,
        last_used: tick,
    });
    while sys_cache.len() > MAX_SYSTEM_PREFIXES {
        if let Some((lru, _)) = sys_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            sys_cache.remove(lru);
        } else {
            break;
        }
    }
    loop {
        let total_bytes: usize = sys_cache
            .iter()
            .chain(turn_cache.iter())
            .map(|e| e.snap.len_bytes())
            .sum();
        if total_bytes <= max_bytes {
            break;
        }
        if let Some((lru, _)) = turn_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            turn_cache.remove(lru);
        } else if let Some((lru, _)) = sys_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            sys_cache.remove(lru);
        } else {
            break;
        }
    }
}

fn insert_turn_prefix(
    sys_cache: &[PrefixEntry],
    turn_cache: &mut Vec<PrefixEntry>,
    tokens: Vec<i32>,
    snap: NemoCacheSnapshot,
    df_snap: Option<DFlash2Snapshot>,
    last_hidden: Option<Vec<u8>>,
    first_tok: Option<i32>,
    tick: u64,
    max_bytes: usize,
) {
    if let Some(e) = turn_cache.iter_mut().find(|e| e.tokens == tokens) {
        e.last_used = tick;
        if e.last_hidden.is_none() && last_hidden.is_some() {
            e.last_hidden = last_hidden;
            e.first_tok = first_tok;
        }
        if e.df_snap.is_none() && df_snap.is_some() {
            e.df_snap = df_snap;
        }
        return;
    }
    // Only replace a same-kind ancestor (prompt-end replaces older prompt-end; turn-end replaces older turn-end)
    // so keeping the post-generation snapshot never evicts the current prompt-end snapshot needed for exact/sibling hits.
    let is_prompt_snap = first_tok.is_some();
    let ancestor = turn_cache
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.first_tok.is_some() == is_prompt_snap
                && e.tokens.len() < tokens.len()
                && tokens.starts_with(&e.tokens)
        })
        .max_by_key(|(_, e)| e.tokens.len())
        .map(|(i, _)| i);
    let entry = PrefixEntry {
        tokens,
        snap,
        df_snap,
        last_hidden,
        first_tok,
        last_used: tick,
    };
    if let Some(idx) = ancestor {
        turn_cache[idx] = entry;
    } else {
        turn_cache.push(entry);
    }
    let sys_bytes: usize = sys_cache.iter().map(|e| e.snap.len_bytes()).sum();
    loop {
        let turn_bytes: usize = turn_cache.iter().map(|e| e.snap.len_bytes()).sum();
        if turn_cache.len() <= MAX_TURN_PREFIXES && sys_bytes.saturating_add(turn_bytes) <= max_bytes {
            break;
        }
        if let Some((lru, _)) = turn_cache.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
            turn_cache.remove(lru);
        } else {
            break;
        }
    }
}

pub struct NemoAppState {
    pub job_tx: std::sync::mpsc::Sender<NemoJob>,
    pub tokenizer: TekkenTokenizer,
    pub vocab_size: usize,
    pub model_name: String,
    pub telemetry: Arc<Telemetry>,
}

#[derive(Deserialize)]
struct ChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMsg>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
}

fn default_max_tokens() -> usize {
    crate::gen_defaults::max_tokens()
}

fn clamp_max_tokens(requested: usize) -> usize {
    let min_clamped = requested.max(1);
    if let Ok(cap_str) = std::env::var("NEMO_MAX_TOKENS_CAP") {
        if let Ok(cap) = cap_str.parse::<usize>() {
            if cap > 0 {
                return min_clamped.min(cap);
            }
        }
    }
    min_clamped
}

#[derive(Deserialize)]
struct ChatMsg {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatToolCallIn>>,
}

#[derive(Deserialize)]
struct ChatToolCallIn {
    #[serde(default)]
    function: Option<ChatToolFnIn>,
}

#[derive(Deserialize)]
struct ChatToolFnIn {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CompPrompt {
    Text(String),
    Tokens(Vec<i32>),
    TextList(Vec<String>),
}

#[derive(Deserialize)]
struct CompReq {
    #[serde(default)]
    model: Option<String>,
    prompt: CompPrompt,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    logprobs: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
}

#[derive(Serialize)]
struct ModelsList {
    object: &'static str,
    data: Vec<ModelObj>,
}

#[derive(Serialize)]
struct ModelObj {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

fn msg_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => arr
            .iter()
            .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Resolve the NemoChonk MTP speculative depth (0 = off, 1..=3).
/// Precedence: no MTP head in checkpoint -> 0; `NEMO_NO_MTP=1` -> 0; `NEMO_MTP_K` (legacy override);
/// then `--mtp` / `MTP`; default 2.
pub fn resolve_nemo_mtp_k(cli_mtp: Option<usize>, has_mtp_weights: bool) -> usize {
    if !has_mtp_weights {
        return 0;
    }
    if std::env::var("NEMO_NO_MTP").map(|v| v == "1").unwrap_or(false) {
        return 0;
    }
    if let Some(k) = std::env::var("NEMO_MTP_K").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return k.min(3);
    }
    cli_mtp.unwrap_or(2).min(3)
}

pub fn nemo_mtp_label(mtp_k: usize) -> String {
    if mtp_k == 0 {
        "Standard".to_string()
    } else {
        format!("MTP-{}", mtp_k)
    }
}

/// Default secondary slot context length when NemoChonk runs with > 4 tiered slots on 128 GB Spark
/// (`4 x 1M` primary slots + `6 x 256K` secondary slots = 10 concurrent slots by default, ~107 GiB).
const NEMO_SECONDARY_SLOT_CTX: usize = 262_144;

/// Compute the per-slot `max_ctx` for slot `id` (`0..num_slots`).
/// Slots `0..4` always receive full `primary_max_ctx`; slots `4..8` use `256K` when
/// `num_slots > 4 && primary_max_ctx > 262_144` (override via `NEMO_SECONDARY_CTX`; `0` = uniform).
pub(crate) fn nemo_slot_max_ctx(id: usize, num_slots: usize, primary_max_ctx: usize) -> usize {
    if num_slots <= 4 || id < 4 || primary_max_ctx <= NEMO_SECONDARY_SLOT_CTX {
        return primary_max_ctx;
    }
    if let Ok(v) = std::env::var("NEMO_SECONDARY_CTX") {
        if let Ok(parsed) = v.trim().parse::<usize>() {
            if parsed == 0 {
                return primary_max_ctx;
            }
            return parsed.min(primary_max_ctx);
        }
    }
    NEMO_SECONDARY_SLOT_CTX
}

/// Pick the best free slot index for a request of `prompt_len` tokens (`min_need = prompt_len + 2`).
/// Prefers the smallest free slot that can fit `prompt_len + desired_reserve` (preserving 1M slots
/// for long-context requests), falling back to the smallest free slot that fits `prompt_len + 2`.
pub(crate) fn pick_best_free_slot(
    slot_capacities: &[(bool, usize)], // (is_free, max_ctx)
    prompt_len: usize,
    max_new: usize,
) -> Option<usize> {
    let min_need = prompt_len.saturating_add(1);
    let ideal_need = prompt_len.saturating_add(max_new.min(4096)).saturating_add(1);
    // 1. Smallest free slot fitting prompt + ideal output reserve
    if let Some((idx, _)) = slot_capacities
        .iter()
        .enumerate()
        .filter(|(_, &(free, cap))| free && cap >= ideal_need)
        .min_by_key(|(_, &(_, cap))| cap)
    {
        return Some(idx);
    }
    // 2. Otherwise smallest free slot fitting prompt + at least 2 tokens
    slot_capacities
        .iter()
        .enumerate()
        .filter(|(_, &(free, cap))| free && cap >= min_need)
        .min_by_key(|(_, &(_, cap))| cap)
        .map(|(idx, _)| idx)
}

/// Spawn the dedicated GPU continuous-batching scheduler for NemoChonk-Nano-95B.
/// Runs up to `num_slots` (1..=NEMO_MAX_SLOTS) concurrent sessions in true batched forward passes + batched MTP-2!
pub fn spawn_nemo_scheduler(
    model: NemoChonkModel,
    cublas: CublasHandle,
    slot0_cache: NemoSessionCache,
    ws: NemoWorkspace,
    num_slots: usize,
    mtp_k: usize,
    dflash: Option<DFlash2Model>,
    telemetry: Arc<Telemetry>,
) -> Result<std::sync::mpsc::Sender<NemoJob>> {
    let num_slots = num_slots.clamp(1, NEMO_MAX_SLOTS);
    let max_ctx = slot0_cache.max_ctx;
    let kv_fp8 = slot0_cache.kv_fp8;
    let dim_bytes = model.config().dim * 2;
    let df_cfg = dflash.as_ref().map(|d| d.config.clone());
    let mut slots = Vec::with_capacity(num_slots);
    slots.push(BatchSlot {
        id: 0,
        cache: slot0_cache,
        df_cache: df_cfg.as_ref().map(DFlash2Cache::new).transpose()?,
        last_hidden: DeviceBuf::alloc(dim_bytes)?,
        req: None,
    });
    let mut secondary_ctx_used: Option<usize> = None;
    for id in 1..num_slots {
        let s_ctx = nemo_slot_max_ctx(id, num_slots, max_ctx);
        if s_ctx < max_ctx {
            secondary_ctx_used = Some(s_ctx);
        }
        slots.push(BatchSlot {
            id,
            cache: NemoSessionCache::alloc(model.config(), s_ctx, kv_fp8)?,
            df_cache: df_cfg.as_ref().map(DFlash2Cache::new).transpose()?,
            last_hidden: DeviceBuf::alloc(dim_bytes)?,
            req: None,
        });
    }
    if let Some(sec_ctx) = secondary_ctx_used {
        let n_pri = slots.iter().filter(|s| s.cache.max_ctx == max_ctx).count();
        let n_sec = num_slots - n_pri;
        tracing::info!(
            "NemoChonk tiered slots ready: {}x{} + {}x{} ({} concurrent slots)",
            n_pri, max_ctx, n_sec, sec_ctx, num_slots
        );
    }

    let (tx, rx) = std::sync::mpsc::channel::<NemoJob>();

    std::thread::Builder::new()
        .name("nemo-scheduler".to_string())
        .spawn(move || {
            if let Err(e) = cuda::init_device(0) {
                tracing::error!("nemo-scheduler cuda::init_device failed: {}", e);
                return;
            }
            run_scheduler_loop(model, cublas, ws, slots, rx, mtp_k, dflash, telemetry);
        })?;

    Ok(tx)
}

fn publish_scheduler_telemetry(
    telemetry: &Telemetry,
    slots: &[BatchSlot],
    waiting: usize,
    state_label: &str,
) {
    let mut snaps = Vec::with_capacity(slots.len());
    let mut running = 0usize;
    let mut out_sum = 0usize;
    let mut max_sum = 0usize;
    let mut max_elapsed = 0.0f64;
    for s in slots {
        if let Some(ref r) = s.req {
            running += 1;
            out_sum = out_sum.saturating_add(r.gen_count);
            max_sum = max_sum.saturating_add(r.max_new);
            max_elapsed = max_elapsed.max(r.req_t0.elapsed().as_secs_f64());
            snaps.push(SlotSnapshot {
                id: s.id,
                busy: true,
                seq_len: s.cache.seq_len,
                max_ctx: s.cache.max_ctx,
                resp_id: Some(r.id.clone()),
                output_tokens: r.gen_count,
                max_output_tokens: r.max_new,
            });
        } else {
            snaps.push(SlotSnapshot {
                id: s.id,
                busy: false,
                seq_len: 0,
                max_ctx: s.cache.max_ctx,
                resp_id: None,
                output_tokens: 0,
                max_output_tokens: 0,
            });
        }
    }
    let banner_state = if running == 0 { "idle" } else { state_label };
    telemetry.update_scheduler_state(
        running,
        waiting,
        ActiveBanner {
            state: banner_state.to_string(),
            output_tokens: out_sum,
            max_output_tokens: max_sum,
            active_sessions: running,
            elapsed_s: max_elapsed,
        },
        snaps,
    );
}

fn finish_slot_req(
    slot: &mut BatchSlot,
    telemetry: &Telemetry,
    finish_reason: &'static str,
    sys_prefix_cache: &mut Vec<PrefixEntry>,
    turn_prefix_cache: &mut Vec<PrefixEntry>,
    tick: &mut u64,
    max_turn_prefix_bytes: usize,
    other_decoding: bool,
    prefix_cache_enabled: bool,
) {
    if let Some(r) = slot.req.take() {
        let gen_delta = r.fed_tokens.len().saturating_sub(r.prompt_ids.len());
        let worth_turn_snap = gen_delta >= MIN_TURN_DELTA_TOKENS
            || (gen_delta > 0 && r.prompt_ids.len() < MIN_TURN_PREFIX_TOKENS);
        let contended_huge = other_decoding && slot.cache.seq_len > MAX_CONTENDED_TURN_SNAP_TOKENS;
        // Save full conversation prefix (prompt + committed assistant tokens) for multi-turn reuse
        if prefix_cache_enabled
            && !r.has_vision
            && worth_turn_snap
            && !contended_huge
            && r.fed_tokens.len() == slot.cache.seq_len
            && r.fed_tokens.len() >= MIN_TURN_PREFIX_TOKENS
            && prepare_prefix_budget(
                sys_prefix_cache,
                turn_prefix_cache,
                slot.cache.seq_len,
                max_turn_prefix_bytes,
                slot.cache.kv_fp8,
            )
        {
            let mut lh_host = vec![0u8; slot.last_hidden.len_bytes()];
            if slot.last_hidden.copy_to_host(&mut lh_host).is_ok() {
                if let Ok(snap) = slot.cache.snapshot() {
                    *tick += 1;
                    let n_tok = r.fed_tokens.len();
                    let df_snap = slot.df_cache.as_ref().and_then(|dc| dc.snapshot().ok());
                    insert_turn_prefix(
                        sys_prefix_cache,
                        turn_prefix_cache,
                        r.fed_tokens,
                        snap,
                        df_snap,
                        Some(lh_host),
                        None,
                        *tick,
                        max_turn_prefix_bytes,
                    );
                    tracing::debug!(
                        "NemoChonk [slot {}] saved turn prefix ({} tokens, cache entries={})",
                        slot.id,
                        n_tok,
                        turn_prefix_cache.len()
                    );
                }
            }
        }
        let dec_s = r.dec_t0.elapsed().as_secs_f64();
        let tok_s = if dec_s > 0.0 { r.gen_count as f64 / dec_s } else { 0.0 };
        tracing::info!(
            "NemoChonk [slot {}] done: prompt={} (cached={}), out={} tok in {:.2}s ({:.1} tok/s, ttft={:.0}ms)",
            slot.id,
            r.prompt_ids.len(),
            r.cached_tokens,
            r.gen_count,
            dec_s,
            tok_s,
            r.ttft_ms
        );
        telemetry.record_completed_request(
            r.api,
            "ok",
            r.prompt_ids.len(),
            r.cached_tokens,
            r.gen_count,
            tok_s,
            r.ttft_ms,
        );
        let _ = r.tx.send(NemoEvent::Done {
            prompt_tokens: r.prompt_ids.len(),
            cached_tokens: r.cached_tokens,
            output_tokens: r.gen_count,
            finish_reason,
            decode_s: dec_s,
            ttft_ms: r.ttft_ms,
        });
    }
}

fn run_scheduler_loop(
    model: NemoChonkModel,
    cublas: CublasHandle,
    ws: NemoWorkspace,
    mut slots: Vec<BatchSlot>,
    rx: std::sync::mpsc::Receiver<NemoJob>,
    mtp_k: usize,
    dflash: Option<DFlash2Model>,
    telemetry: Arc<Telemetry>,
) {
    let mut df_ws = dflash
        .as_ref()
        .and_then(|df| DFlash2Workspace::new(&df.config, ws.max_t, df.hot_vocab).ok());
    let mut queue: VecDeque<NemoJob> = VecDeque::new();
    let mut sys_prefix_cache: Vec<PrefixEntry> = Vec::new();
    let mut turn_prefix_cache: Vec<PrefixEntry> = Vec::new();
    let mut tick: u64 = 0;
    let mut decode_burst_rem: usize = 0;
    let mut last_prefill_tok_s: Option<f64> = None;
    let prefix_cache_enabled = crate::gen_defaults::prefix_cache_enabled();
    let vram_budget = available_vram_bytes()
        .map(|free| free.saturating_sub(MIN_VRAM_HEADROOM_BYTES) / 2);
    let ram_budget = read_mem_info_bytes().map(|(avail, _)| avail / 3);
    let max_turn_prefix_bytes = match (vram_budget, ram_budget) {
        (Some(v), Some(r)) => v.min(r).min(MAX_TURN_PREFIX_BYTES),
        (Some(v), None) => v.min(MAX_TURN_PREFIX_BYTES),
        (None, Some(r)) => r.min(MAX_TURN_PREFIX_BYTES),
        (None, None) => MAX_TURN_PREFIX_BYTES,
    };
    if prefix_cache_enabled {
        tracing::info!(
            "NemoChonk prefix cache ready: sys_cap={}, turn_cap={} ({:.1} GiB max)",
            MAX_SYSTEM_PREFIXES,
            MAX_TURN_PREFIXES,
            max_turn_prefix_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    } else {
        tracing::info!("NemoChonk prefix caching disabled");
    }
    let d_bytes = model.config().dim * 2;
    let use_dflash_cfg = dflash.is_some() && df_ws.is_some() && ws.dflash_taps.is_some();
    let use_mtp_cfg = !use_dflash_cfg && model.weights.mtp.is_some() && mtp_k > 0;
    let use_suffix = std::env::var("NEMO_NO_SUFFIX").map(|v| v != "1").unwrap_or(true);
    let env_mtp_k = mtp_k.clamp(1, 7);
    tracing::info!(
        "NemoChonk speculative decoding: {}{}",
        if let Some(ref df) = dflash {
            format!("DFlash2 (block {}, {} layers)", df.config.block_size, df.config.num_hidden_layers)
        } else {
            nemo_mtp_label(if use_mtp_cfg { mtp_k } else { 0 })
        },
        if use_suffix { " + CPU Suffix Automaton" } else { "" }
    );

    publish_scheduler_telemetry(&telemetry, &slots, 0, "idle");

    loop {
        // 1. Drain incoming jobs; block if completely idle
        let any_busy = slots.iter().any(|s| s.req.is_some());
        if !any_busy && queue.is_empty() {
            match rx.recv() {
                Ok(job) => queue.push_back(job),
                Err(_) => break,
            }
        }
        while let Ok(job) = rx.try_recv() {
            queue.push_back(job);
        }

        // 2. Admit queued jobs into best-fitting free slots (smallest-fitting-tier first,
        // preserving 1M primary slots for long prompts and avoiding head-of-line blocking)
        let n_decoding_before_admit = slots
            .iter()
            .filter(|s| s.req.as_ref().map(|r| r.prefill_done).unwrap_or(false))
            .count();
        let global_max_ctx = slots.iter().map(|s| s.cache.max_ctx).max().unwrap_or(0);
        // Drop closed / invalid jobs up front
        let mut q_idx = 0usize;
        while q_idx < queue.len() {
            if queue[q_idx].tx.is_closed() {
                queue.remove(q_idx);
                continue;
            }
            let total = queue[q_idx].prompt_ids.len();
            if total == 0 {
                if let Some(job) = queue.remove(q_idx) {
                    let _ = job.tx.send(NemoEvent::Error("Prompt must not be empty".to_string()));
                }
                continue;
            }
            if total >= global_max_ctx {
                if let Some(job) = queue.remove(q_idx) {
                    let _ = job.tx.send(NemoEvent::Error(format!(
                        "Prompt length {} exceeds max_ctx {}",
                        total, global_max_ctx
                    )));
                }
                continue;
            }
            q_idx += 1;
        }

        loop {
            let caps: Vec<(bool, usize)> = slots
                .iter()
                .map(|s| (s.req.is_none(), s.cache.max_ctx))
                .collect();
            if !caps.iter().any(|&(free, _)| free) || queue.is_empty() {
                break;
            }
            // Find the first queued job that fits in some free slot
            let mut matched: Option<(usize, usize)> = None;
            for (qi, job) in queue.iter().enumerate() {
                if let Some(si) = pick_best_free_slot(&caps, job.prompt_ids.len(), job.max_new) {
                    matched = Some((qi, si));
                    break;
                }
            }
            let Some((qi, si)) = matched else {
                break;
            };
            let job = queue.remove(qi).unwrap();
            let slot = &mut slots[si];
            let total = job.prompt_ids.len();

            if job.eval_prompt_logprobs {
                if let Err(e) = slot.cache.reset() {
                    let _ = job.tx.send(NemoEvent::Error(e.to_string()));
                    continue;
                }
                let now = Instant::now();
                slot.req = Some(RunningReq {
                    id: job.id,
                    api: job.api,
                    prompt_ids: job.prompt_ids,
                    fed_tokens: Vec::new(),
                    vision_emb: None,
                    has_vision: false,
                    prefill_off: 0,
                    prefill_tok_s: None,
                    cached_tokens: 0,
                    sys_end_pos: None,
                    need_save_prefix: false,
                    prefill_done: false,
                    logprobs_out: Some(vec![None; total]),
                    max_new: 0,
                    temperature: 0.0,
                    top_p: 1.0,
                    ignore_eos: false,
                    gen_count: 0,
                    next_tok: 0,
                    mtp_acc_num: 0.65,
                    mtp_acc_den: 1.0,
                    mtp_full_streak: 0,
                    mtp_cur_k: 2,
                    sam: SuffixAutomaton::new(16),
                    tx: job.tx,
                    req_t0: now,
                    dec_t0: now,
                    ttft_ms: 0.0,
                });
                continue;
            }

            // Lookup longest matching prefix across both system & multi-turn caches
            // Exact full-prompt match is allowed when `last_hidden` + `first_tok` were cached.
            let has_images = !job.images.is_empty();
            let req_prefix_cache = prefix_cache_enabled && !has_images;
            let mut cached_tokens = 0usize;
            let mut exact_hit_first_tok: Option<i32> = None;
            let best_sys = if req_prefix_cache {
                sys_prefix_cache
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.tokens.len() < total && job.prompt_ids.starts_with(&e.tokens))
                    .max_by_key(|(_, e)| e.tokens.len())
                    .map(|(i, e)| (i, e.tokens.len()))
            } else {
                None
            };
            let best_turn = if req_prefix_cache {
                turn_prefix_cache
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        (e.tokens.len() < total
                            || (e.tokens.len() == total
                                && job.temperature <= GREEDY_TEMP
                                && e.last_hidden.is_some()
                                && e.first_tok.is_some()))
                            && job.prompt_ids.starts_with(&e.tokens)
                    })
                    .max_by_key(|(_, e)| e.tokens.len())
                    .map(|(i, e)| (i, e.tokens.len()))
            } else {
                None
            };

            let use_turn = match (best_turn, best_sys) {
                (Some((_, tl)), Some((_, sl))) => tl >= sl,
                (Some(_), None) => true,
                _ => false,
            };
            if use_turn {
                if let Some((idx, _)) = best_turn {
                    tick += 1;
                    let entry = &mut turn_prefix_cache[idx];
                    entry.last_used = tick;
                    if slot.cache.restore(&entry.snap).is_ok() {
                        if let (Some(ref mut dc), Some(ref ds)) = (&mut slot.df_cache, &entry.df_snap) {
                            let _ = dc.restore(ds);
                        } else if let Some(ref mut dc) = slot.df_cache {
                            dc.reset();
                        }
                        cached_tokens = entry.tokens.len();
                        if cached_tokens == total {
                            if let (Some(lh), Some(ft)) = (&entry.last_hidden, entry.first_tok) {
                                if slot.last_hidden.copy_from_host(lh).is_ok() {
                                    exact_hit_first_tok = Some(ft);
                                } else {
                                    cached_tokens = 0;
                                }
                            } else {
                                cached_tokens = 0;
                            }
                        } else if slot.cache.mtp_seq_len + 1 == slot.cache.seq_len {
                            // Fill the 1-token MTP KV bridge `(h[cached-1], prompt[cached])` so MTP stays aligned!
                            if let Some(lh) = &entry.last_hidden {
                                if slot.last_hidden.copy_from_host(lh).is_ok() {
                                    let _ = model.prefill_mtp_kv_one(
                                        &cublas,
                                        &mut slot.cache,
                                        &ws,
                                        &slot.last_hidden,
                                        job.prompt_ids[cached_tokens],
                                    );
                                }
                            }
                        }
                    }
                }
            } else if let Some((idx, _)) = best_sys {
                tick += 1;
                let entry = &mut sys_prefix_cache[idx];
                entry.last_used = tick;
                if slot.cache.restore(&entry.snap).is_ok() {
                    if let (Some(ref mut dc), Some(ref ds)) = (&mut slot.df_cache, &entry.df_snap) {
                        let _ = dc.restore(ds);
                    } else if let Some(ref mut dc) = slot.df_cache {
                        dc.reset();
                    }
                    cached_tokens = entry.tokens.len();
                    if cached_tokens < total && slot.cache.mtp_seq_len + 1 == slot.cache.seq_len {
                        if let Some(lh) = &entry.last_hidden {
                            if slot.last_hidden.copy_from_host(lh).is_ok() {
                                let _ = model.prefill_mtp_kv_one(
                                    &cublas,
                                    &mut slot.cache,
                                    &ws,
                                    &slot.last_hidden,
                                    job.prompt_ids[cached_tokens],
                                );
                            }
                        }
                    }
                }
            }
            if cached_tokens == 0 {
                if let Err(e) = slot.cache.reset() {
                    let _ = job.tx.send(NemoEvent::Error(e.to_string()));
                    continue;
                }
                if let Some(ref mut dc) = slot.df_cache {
                    dc.reset();
                }
            }

            let sys_end_pos = job
                .prompt_ids
                .iter()
                .position(|&id| id == TEKKEN_SYS_END_ID)
                .map(|p| p + 1)
                .filter(|&len| len >= 16 && len < total);
            let need_save_prefix = req_prefix_cache && sys_end_pos.map(|sp| cached_tokens < sp).unwrap_or(false);

            // Encode any attached images on GPU before prefill
            let vision_emb = if has_images {
                let mut bufs = Vec::with_capacity(job.images.len());
                let mut total_bytes = 0usize;
                let mut enc_err = None;
                let t_vis = Instant::now();
                for img in &job.images {
                    match model.encode_image_patches(&cublas, &img.patches_bf16, img.h_p, img.w_p) {
                        Ok(b) => {
                            total_bytes += b.len_bytes();
                            bufs.push(b);
                        }
                        Err(e) => {
                            enc_err = Some(e.to_string());
                            break;
                        }
                    }
                }
                if let Some(err_msg) = enc_err {
                    let _ = job.tx.send(NemoEvent::Error(err_msg));
                    continue;
                }
                tracing::info!(
                    "NemoChonk [slot {}] encoded {} image(s) ({} tokens) in {:.1}ms",
                    slot.id,
                    bufs.len(),
                    total_bytes / (d_bytes.max(1)),
                    t_vis.elapsed().as_secs_f64() * 1000.0
                );
                if bufs.len() == 1 {
                    Some(bufs.pop().unwrap())
                } else {
                    match DeviceBuf::alloc(total_bytes) {
                        Ok(concat) => {
                            let mut byte_off = 0usize;
                            let mut cp_err = None;
                            for b in &bufs {
                                let dst = unsafe { concat.as_mut_u8_ptr().add(byte_off) as *mut std::ffi::c_void };
                                if let Err(e) = b.copy_to_raw_device(dst, b.len_bytes()) {
                                    cp_err = Some(e.to_string());
                                    break;
                                }
                                byte_off += b.len_bytes();
                            }
                            if let Some(err_msg) = cp_err {
                                let _ = job.tx.send(NemoEvent::Error(err_msg));
                                continue;
                            }
                            Some(concat)
                        }
                        Err(e) => {
                            let _ = job.tx.send(NemoEvent::Error(e.to_string()));
                            continue;
                        }
                    }
                }
            } else {
                None
            };

            let max_new = job.max_new.min(slot.cache.max_ctx.saturating_sub(total));
            let now = Instant::now();
            if let Some(ft) = exact_hit_first_tok {
                let ttft_ms = now.elapsed().as_secs_f64() * 1000.0;
                tracing::info!(
                    "NemoChonk [slot {}] instant exact prefix hit ({}): prompt={} (cached={}), ttft={:.1}ms",
                    slot.id, job.id, total, cached_tokens, ttft_ms
                );
                let mut finish_reason: Option<&'static str> = None;
                let mut gen_count = 0usize;
                let mut next_tok = 0i32;
                if !job.ignore_eos && ft == TEKKEN_EOS_ID {
                    finish_reason = Some("stop");
                } else {
                    gen_count = 1;
                    if job.tx.send(NemoEvent::Token(ft)).is_err() {
                        finish_reason = Some("stop");
                    } else if gen_count >= max_new || slot.cache.seq_len + 1 >= slot.cache.max_ctx {
                        finish_reason = Some("length");
                    } else {
                        next_tok = ft;
                    }
                }
                let fed_tokens = job.prompt_ids.clone();
                let mut sam = SuffixAutomaton::new(65_536);
                if use_suffix {
                    sam.extend_slice(&job.prompt_ids);
                    if ft != TEKKEN_EOS_ID {
                        sam.push(ft);
                    }
                }
                slot.req = Some(RunningReq {
                    id: job.id,
                    api: job.api,
                    prompt_ids: job.prompt_ids,
                    fed_tokens,
                    vision_emb: None,
                    has_vision: false,
                    prefill_off: total,
                    prefill_tok_s: None,
                    cached_tokens,
                    sys_end_pos,
                    need_save_prefix: false,
                    prefill_done: true,
                    logprobs_out: None,
                    max_new,
                    temperature: job.temperature,
                    top_p: job.top_p,
                    ignore_eos: job.ignore_eos,
                    gen_count,
                    next_tok,
                    mtp_acc_num: 0.65,
                    mtp_acc_den: 1.0,
                    mtp_full_streak: 0,
                    mtp_cur_k: 2,
                    sam,
                    tx: job.tx,
                    req_t0: now,
                    dec_t0: Instant::now(),
                    ttft_ms,
                });
                if let Some(fr) = finish_reason {
                    finish_slot_req(slot, &telemetry, fr, &mut sys_prefix_cache, &mut turn_prefix_cache, &mut tick, max_turn_prefix_bytes, n_decoding_before_admit > 0, prefix_cache_enabled);
                }
                continue;
            }

            slot.req = Some(RunningReq {
                id: job.id,
                api: job.api,
                prompt_ids: job.prompt_ids,
                fed_tokens: Vec::new(),
                vision_emb,
                has_vision: has_images,
                prefill_off: cached_tokens,
                prefill_tok_s: None,
                cached_tokens,
                sys_end_pos,
                need_save_prefix,
                prefill_done: false,
                logprobs_out: None,
                max_new,
                temperature: job.temperature,
                top_p: job.top_p,
                ignore_eos: job.ignore_eos,
                gen_count: 0,
                next_tok: 0,
                mtp_acc_num: 0.65,
                    mtp_acc_den: 1.0,
                mtp_full_streak: 0,
                mtp_cur_k: 2,
                sam: SuffixAutomaton::new(65_536),
                tx: job.tx,
                req_t0: now,
                dec_t0: now,
                ttft_ms: 0.0,
            });
        }

        // 3. Advance prefill by 1 chunk for any prefilling slot(s)
        // Fast path: when >= 2 normal prefill slots are ready and fit together within `ws.max_t`,
        // pack them into ONE `forward_chunks_batched` call so all dense + 512-expert MoE weights
        // are read ONCE across all concurrent prefilling requests (2-3x faster C4/C8 TTFT!).
        let mut did_prefill = false;
        let n_decoding_during_prefill = slots
            .iter()
            .filter(|s| s.req.as_ref().map(|r| r.prefill_done).unwrap_or(false))
            .count();
        let skip_prefill_for_burst = if decode_burst_rem > 0 && n_decoding_during_prefill > 0 {
            decode_burst_rem -= 1;
            true
        } else {
            decode_burst_rem = 0;
            false
        };

        // Drop disconnected prefill slots up front
        for slot in slots.iter_mut() {
            if slot.req.as_ref().map(|r| !r.prefill_done && r.tx.is_closed()).unwrap_or(false) {
                slot.req.take();
            }
        }

        struct PackedPrefillItem {
            si: usize,
            tok_off: usize,
            off: usize,
            total: usize,
            end: usize,
            is_last: bool,
            save_sys_now: bool,
            req_id: String,
            cached: usize,
        }
        let mut packed: Vec<PackedPrefillItem> = Vec::new();
        let mut packed_tokens = 0usize;
        // When other slots are already decoding, cap the prefill chunk to about 1.2 s of work and
        // run 4 interleaved decode steps after it, so active streams stay below the 2.0 s
        // visible-gap target at any context depth while prefill throughput stays high.
        let prefill_budget = if n_decoding_during_prefill > 0 {
            slots
                .iter()
                .filter_map(|s| s.req.as_ref())
                .filter(|r| !r.prefill_done && r.logprobs_out.is_none())
                .map(|r| contended_prefill_budget(r.prefill_tok_s, last_prefill_tok_s, r.prefill_off, ws.max_t))
                .min()
                .unwrap_or(ws.max_t)
        } else {
            ws.max_t
        };
        for (si, slot) in slots.iter().enumerate() {
            if skip_prefill_for_burst {
                break;
            }
            let Some(r) = slot.req.as_ref() else { continue };
            if r.prefill_done || r.logprobs_out.is_some() || r.has_vision {
                continue;
            }
            let rem_budget = prefill_budget.saturating_sub(packed_tokens);
            if rem_budget == 0 {
                break;
            }
            let total = r.prompt_ids.len();
            let off = r.prefill_off;
            // Don't fragment a large prompt across extra chunks just to pad an already-large chunk
            // (preserves low per-stream TTFT on staggered 16K C4 while packing all concurrent short prompts!).
            if packed_tokens >= 4096 && total.saturating_sub(off) > rem_budget {
                continue;
            }
            let mut end = (off + rem_budget).min(total);
            if r.need_save_prefix {
                if let Some(sp) = r.sys_end_pos {
                    if off < sp && end > sp {
                        end = sp;
                    }
                }
            }
            if end <= off {
                continue;
            }
            let save_sys_now = r.need_save_prefix && Some(end) == r.sys_end_pos;
            packed.push(PackedPrefillItem {
                si,
                tok_off: packed_tokens,
                off,
                total,
                end,
                is_last: end == total,
                save_sys_now,
                req_id: r.id.clone(),
                cached: r.cached_tokens,
            });
            packed_tokens += end - off;
        }

        if packed.len() >= 2 {
            did_prefill = true;
            let ct0 = Instant::now();
            let batch_res = {
                let mut cache_refs: Vec<&mut NemoSessionCache> = Vec::with_capacity(packed.len());
                let mut slices: Vec<&[i32]> = Vec::with_capacity(packed.len());
                let mut is_lasts: Vec<bool> = Vec::with_capacity(packed.len());
                for item in &packed {
                    let c_ptr = &mut slots[item.si].cache as *mut NemoSessionCache;
                    cache_refs.push(unsafe { &mut *c_ptr });
                    let r_ptr = slots[item.si].req.as_ref().unwrap() as *const RunningReq;
                    slices.push(unsafe { &(&(*r_ptr).prompt_ids)[item.off..item.end] });
                    is_lasts.push(item.is_last);
                }
                model.forward_chunks_batched(&cublas, &mut cache_refs, &ws, &slices, &is_lasts)
            };
            match batch_res {
                Err(e) => {
                    for item in &packed {
                        if let Some(r) = slots[item.si].req.take() {
                            let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                        }
                    }
                }
                Ok(batch_out) => {
                    // If any finished slot uses temperature > GREEDY_TEMP, sample all logit rows in one call
                    let mut n_logit_rows = 0usize;
                    let mut any_sampled = false;
                    let mut temps = Vec::new();
                    let mut top_ps = Vec::new();
                    for (idx, item) in packed.iter().enumerate() {
                        if batch_out[idx].is_some() {
                            let r = slots[item.si].req.as_ref().unwrap();
                            temps.push(r.temperature);
                            top_ps.push(r.top_p);
                            if r.temperature > GREEDY_TEMP {
                                any_sampled = true;
                            }
                            n_logit_rows += 1;
                        }
                    }
                    let sampled_toks = if any_sampled && n_logit_rows > 0 {
                        model.sample_logits_rows(&ws, n_logit_rows, &temps, &top_ps).ok()
                    } else {
                        None
                    };

                    // Mid-prompt chunks return before the GPU is done; wait so the timing is real.
                    let _ = crate::cuda::sync();
                    for (idx, item) in packed.iter().enumerate() {
                        let slot = &mut slots[item.si];
                        let mtp_end = if item.save_sys_now {
                            item.end.saturating_sub(1)
                        } else {
                            item.end.min(item.total.saturating_sub(1))
                        };
                        if mtp_end > item.off {
                            let r = slot.req.as_ref().unwrap();
                            let _ = model.prefill_mtp_kv_from_streams_at(
                                &cublas,
                                &mut slot.cache,
                                &ws,
                                item.tok_off,
                                &r.prompt_ids[item.off + 1..mtp_end + 1],
                            );
                        }
                        if let (Some(ref df), Some(ref dws), Some(ref mut dc), Some(ref taps)) =
                            (&dflash, &df_ws, &mut slot.df_cache, &ws.dflash_taps)
                        {
                            let df_keep_start = item.total.saturating_sub(df.config.sliding_window);
                            if item.end > df_keep_start {
                                let keep_from = item.off.max(df_keep_start);
                                let n_ing = item.end - keep_from;
                                let row_off = item.tok_off + (keep_from - item.off);
                                let taps_ptr = unsafe {
                                    (taps.as_ptr() as *const u8).add(row_off * 5 * d_bytes) as *const std::ffi::c_void
                                };
                                let _ = df.ingest_context_ptr(&cublas, &ws.dequant_scratch, dws, dc, taps_ptr, n_ing, keep_from);
                            }
                        }
                        if item.save_sys_now {
                            let _ = model.extract_chunk_last_hidden_at(
                                &ws,
                                item.tok_off + (item.end - item.off) - 1,
                                &slot.last_hidden,
                            );
                            if prepare_prefix_budget(
                                &mut sys_prefix_cache,
                                &mut turn_prefix_cache,
                                item.end,
                                max_turn_prefix_bytes,
                                slot.cache.kv_fp8,
                            ) {
                                let mut lh_host = vec![0u8; d_bytes];
                                if slot.last_hidden.copy_to_host(&mut lh_host).is_ok() {
                                    if let Ok(snap) = slot.cache.snapshot() {
                                        let r = slot.req.as_ref().unwrap();
                                        tick += 1;
                                        let tokens = r.prompt_ids[..item.end].to_vec();
                                        let df_snap = slot.df_cache.as_ref().and_then(|dc| dc.snapshot().ok());
                                        insert_system_prefix(
                                            &mut sys_prefix_cache,
                                            &mut turn_prefix_cache,
                                            tokens,
                                            snap,
                                            df_snap,
                                            Some(lh_host),
                                            tick,
                                            max_turn_prefix_bytes,
                                        );
                                    }
                                }
                            }
                            if item.end < item.total {
                                let next_tok = slot.req.as_ref().unwrap().prompt_ids[item.end];
                                let _ = model.prefill_mtp_kv_one(
                                    &cublas,
                                    &mut slot.cache,
                                    &ws,
                                    &slot.last_hidden,
                                    next_tok,
                                );
                            }
                        }

                        let mut finish_reason: Option<&'static str> = None;
                        if let Some(r) = slot.req.as_mut() {
                            r.prefill_off = item.end;
                            if item.save_sys_now {
                                r.need_save_prefix = false;
                            }
                            if let Some((greedy_tok, out_idx)) = batch_out[idx] {
                                unsafe {
                                    let src = ws.verify_hidden.as_u8_ptr().add(out_idx * d_bytes) as *const std::ffi::c_void;
                                    let _ = slot.last_hidden.copy_from_raw_device(src, d_bytes);
                                }
                                let tok = if r.temperature > GREEDY_TEMP {
                                    sampled_toks.as_ref().map(|v| v[out_idx]).unwrap_or(greedy_tok)
                                } else {
                                    greedy_tok
                                };
                                r.fed_tokens = r.prompt_ids.clone();
                                if use_suffix {
                                    r.sam.extend_slice(&r.prompt_ids);
                                    if tok != TEKKEN_EOS_ID {
                                        r.sam.push(tok);
                                    }
                                }
                                let other_decoding = n_decoding_during_prefill > 0;
                                let contended_huge_prompt = other_decoding && item.total > MAX_CONTENDED_TURN_SNAP_TOKENS;
                                if prefix_cache_enabled
                                    && !contended_huge_prompt
                                    && item.total >= MIN_TURN_PREFIX_TOKENS
                                    && item.total.saturating_sub(item.cached) >= MIN_TURN_PREFIX_TOKENS
                                    && slot.cache.seq_len == item.total
                                    && prepare_prefix_budget(
                                        &mut sys_prefix_cache,
                                        &mut turn_prefix_cache,
                                        item.total,
                                        max_turn_prefix_bytes,
                                        slot.cache.kv_fp8,
                                    )
                                {
                                    let mut lh_host = vec![0u8; d_bytes];
                                    if slot.last_hidden.copy_to_host(&mut lh_host).is_ok() {
                                        if let Ok(snap) = slot.cache.snapshot() {
                                            tick += 1;
                                            let df_snap = slot.df_cache.as_ref().and_then(|dc| dc.snapshot().ok());
                                            insert_turn_prefix(
                                                &sys_prefix_cache,
                                                &mut turn_prefix_cache,
                                                r.prompt_ids.clone(),
                                                snap,
                                                df_snap,
                                                Some(lh_host),
                                                Some(greedy_tok),
                                                tick,
                                                max_turn_prefix_bytes,
                                            );
                                        }
                                    }
                                }
                                r.ttft_ms = r.req_t0.elapsed().as_secs_f64() * 1000.0;
                                r.dec_t0 = Instant::now();
                                r.prefill_done = true;
                                tracing::info!(
                                    "NemoChonk [slot {}] batched prefill done ({}): prompt={} (cached={}), ttft={:.0}ms",
                                    slot.id, item.req_id, item.total, item.cached, r.ttft_ms
                                );
                                if !r.ignore_eos && tok == TEKKEN_EOS_ID {
                                    finish_reason = Some("stop");
                                } else {
                                    r.gen_count += 1;
                                    if r.tx.send(NemoEvent::Token(tok)).is_err() {
                                        finish_reason = Some("stop");
                                    } else if r.gen_count >= r.max_new || slot.cache.seq_len + 1 >= slot.cache.max_ctx {
                                        finish_reason = Some("length");
                                    } else {
                                        r.next_tok = tok;
                                    }
                                }
                            }
                        }
                        if let Some(fr) = finish_reason {
                            finish_slot_req(slot, &telemetry, fr, &mut sys_prefix_cache, &mut turn_prefix_cache, &mut tick, max_turn_prefix_bytes, n_decoding_during_prefill > 0, prefix_cache_enabled);
                        }
                    }
                    let elapsed_s = ct0.elapsed().as_secs_f64();
                    telemetry.record_prefill_tokens(packed_tokens, elapsed_s * 1000.0);
                    if packed_tokens >= MIN_TIMED_PREFILL {
                        let rate = packed_tokens as f64 / elapsed_s.max(1e-6);
                        last_prefill_tok_s = Some(rate);
                        for item in &packed {
                            if let Some(r) = slots[item.si].req.as_mut() {
                                r.prefill_tok_s = Some(rate);
                            }
                        }
                    }
                }
            }
        }

        if !did_prefill && !skip_prefill_for_burst {
        for slot in slots.iter_mut() {
            let need_prefill = slot.req.as_ref().map(|r| !r.prefill_done).unwrap_or(false);
            if !need_prefill {
                continue;
            }
            if slot.req.as_ref().map(|r| r.tx.is_closed()).unwrap_or(false) {
                slot.req.take();
                continue;
            }
            did_prefill = true;

            if slot.req.as_ref().map(|r| r.logprobs_out.is_some()).unwrap_or(false) {
                let (off, total, end) = {
                    let r = slot.req.as_ref().unwrap();
                    let total = r.prompt_ids.len();
                    let off = r.prefill_off;
                    let end = (off + ws.max_t).min(total);
                    (off, total, end)
                };
                let ct0 = Instant::now();
                let lp_res = {
                    let r = slot.req.as_mut().unwrap();
                    let out = r.logprobs_out.as_mut().unwrap();
                    model.eval_prompt_logprobs_chunk(
                        &cublas,
                        &mut slot.cache,
                        &ws,
                        &r.prompt_ids,
                        off,
                        end,
                        out,
                    )
                };
                if let Err(e) = lp_res {
                    if let Some(r) = slot.req.take() {
                        let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                    }
                    continue;
                }
                telemetry.record_prefill_tokens(end - off, ct0.elapsed().as_secs_f64() * 1000.0);
                if end == total {
                    if let Some(r) = slot.req.take() {
                        if let Some(lps) = r.logprobs_out {
                            let _ = r.tx.send(NemoEvent::PromptLogprobs(lps));
                        }
                    }
                } else if let Some(r) = slot.req.as_mut() {
                    r.prefill_off = end;
                }
                continue;
            }

            let (off, total, end, is_last, save_sys_now, req_id, cached) = {
                let r = slot.req.as_ref().unwrap();
                let total = r.prompt_ids.len();
                let off = r.prefill_off;
                let mut end = (off + prefill_budget).min(total);
                if r.need_save_prefix {
                    if let Some(sp) = r.sys_end_pos {
                        if off < sp && end > sp {
                            end = sp;
                        }
                    }
                }
                let save_sys_now = r.need_save_prefix && Some(end) == r.sys_end_pos;
                (off, total, end, end == total, save_sys_now, r.id.clone(), r.cached_tokens)
            };

            let ct0 = Instant::now();
            let chunk_res = {
                let r = slot.req.as_ref().unwrap();
                if let Some(ref vemb) = r.vision_emb {
                    let img_offset = r.prompt_ids[..off]
                        .iter()
                        .filter(|&&id| id == TEKKEN_IMG_ID)
                        .count();
                    let positions: Vec<i32> = r.prompt_ids[off..end]
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &id)| if id == TEKKEN_IMG_ID { Some(i as i32) } else { None })
                        .collect();
                    let vis_arg = if positions.is_empty() {
                        None
                    } else {
                        Some((vemb, positions.as_slice(), img_offset))
                    };
                    model.forward_chunk_with_vision(
                        &cublas,
                        &mut slot.cache,
                        &ws,
                        &r.prompt_ids[off..end],
                        is_last,
                        vis_arg,
                    )
                } else {
                    model.forward_chunk(&cublas, &mut slot.cache, &ws, &r.prompt_ids[off..end], is_last)
                }
            };
            if let Err(e) = chunk_res {
                if let Some(r) = slot.req.take() {
                    let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                }
                continue;
            }
            // When saving a mid-prefill system-prompt snapshot at `end = sp < total`, stop MTP KV
            // at `end - 1` so Request 1's first user token (`prompt_ids[sp]`) is never baked into
            // the shared system snapshot; bridge `prompt_ids[sp]` immediately after snapshotting.
            let mtp_end = if save_sys_now {
                end.saturating_sub(1)
            } else {
                end.min(total.saturating_sub(1))
            };
            if mtp_end > off {
                let r = slot.req.as_ref().unwrap();
                let _ = model.prefill_mtp_kv_from_streams(
                    &cublas,
                    &mut slot.cache,
                    &ws,
                    &r.prompt_ids[off + 1..mtp_end + 1],
                );
            }
            if let (Some(ref df), Some(ref dws), Some(ref mut dc), Some(ref taps)) =
                (&dflash, &df_ws, &mut slot.df_cache, &ws.dflash_taps)
            {
                let df_keep_start = total.saturating_sub(df.config.sliding_window);
                if end > df_keep_start {
                    let keep_from = off.max(df_keep_start);
                    let n_ing = end - keep_from;
                    let row_off = keep_from - off;
                    let taps_ptr = unsafe {
                        (taps.as_ptr() as *const u8).add(row_off * 5 * d_bytes) as *const std::ffi::c_void
                    };
                    let _ = df.ingest_context_ptr(&cublas, &ws.dequant_scratch, dws, dc, taps_ptr, n_ing, keep_from);
                }
            }
            if save_sys_now {
                let _ = model.extract_chunk_last_hidden(&ws, end - off, &slot.last_hidden);
                if prepare_prefix_budget(
                    &mut sys_prefix_cache,
                    &mut turn_prefix_cache,
                    end,
                    max_turn_prefix_bytes,
                    slot.cache.kv_fp8,
                ) {
                    let mut lh_host = vec![0u8; d_bytes];
                    if slot.last_hidden.copy_to_host(&mut lh_host).is_ok() {
                        if let Ok(snap) = slot.cache.snapshot() {
                            let r = slot.req.as_ref().unwrap();
                            tick += 1;
                            let tokens = r.prompt_ids[..end].to_vec();
                            let df_snap = slot.df_cache.as_ref().and_then(|dc| dc.snapshot().ok());
                            insert_system_prefix(
                                &mut sys_prefix_cache,
                                &mut turn_prefix_cache,
                                tokens,
                                snap,
                                df_snap,
                                Some(lh_host),
                                tick,
                                max_turn_prefix_bytes,
                            );
                        }
                    }
                }
                if end < total {
                    let next_tok = slot.req.as_ref().unwrap().prompt_ids[end];
                    let _ = model.prefill_mtp_kv_one(
                        &cublas,
                        &mut slot.cache,
                        &ws,
                        &slot.last_hidden,
                        next_tok,
                    );
                }
            }
            // Mid-prompt chunks return before the GPU is done; wait so the timing is real.
            let _ = crate::cuda::sync();
            let elapsed_s = ct0.elapsed().as_secs_f64();
            telemetry.record_prefill_tokens(end - off, elapsed_s * 1000.0);
            if end - off >= MIN_TIMED_PREFILL {
                let rate = (end - off) as f64 / elapsed_s.max(1e-6);
                last_prefill_tok_s = Some(rate);
                if let Some(r) = slot.req.as_mut() {
                    r.prefill_tok_s = Some(rate);
                }
            }

            let mut finish_reason: Option<&'static str> = None;
            if let Some(r) = slot.req.as_mut() {
                r.prefill_off = end;
                if save_sys_now {
                    r.need_save_prefix = false;
                }
                if is_last {
                    r.vision_emb = None; // free GPU vision embeddings once prefill completes
                    let _ = slot.last_hidden.copy_from_raw_device(ws.last_hidden.as_ptr(), d_bytes);
                    let first_res = model.argmax_last(&ws).and_then(|greedy| {
                        if r.temperature > GREEDY_TEMP {
                            let s = model.sample_logits_rows(&ws, 1, &[r.temperature], &[r.top_p])?;
                            Ok((greedy, s[0]))
                        } else {
                            Ok((greedy, greedy))
                        }
                    });
                    match first_res {
                        Ok((greedy_tok, tok)) => {
                            r.fed_tokens = r.prompt_ids.clone();
                            if use_suffix {
                                r.sam.extend_slice(&r.prompt_ids);
                                if tok != TEKKEN_EOS_ID {
                                    r.sam.push(tok);
                                }
                            }
                            // Cache full prompt prefix (with last_hidden + first_tok for instant exact replay)
                            let other_decoding = n_decoding_during_prefill > 0;
                            let contended_huge_prompt = other_decoding && total > MAX_CONTENDED_TURN_SNAP_TOKENS;
                            if prefix_cache_enabled
                                && !r.has_vision
                                && !contended_huge_prompt
                                && total >= MIN_TURN_PREFIX_TOKENS
                                && total.saturating_sub(cached) >= MIN_TURN_PREFIX_TOKENS
                                && slot.cache.seq_len == total
                                && prepare_prefix_budget(
                                    &mut sys_prefix_cache,
                                    &mut turn_prefix_cache,
                                    total,
                                    max_turn_prefix_bytes,
                                    slot.cache.kv_fp8,
                                )
                            {
                                let mut lh_host = vec![0u8; d_bytes];
                                if slot.last_hidden.copy_to_host(&mut lh_host).is_ok() {
                                    if let Ok(snap) = slot.cache.snapshot() {
                                        tick += 1;
                                        let df_snap = slot.df_cache.as_ref().and_then(|dc| dc.snapshot().ok());
                                        insert_turn_prefix(
                                            &sys_prefix_cache,
                                            &mut turn_prefix_cache,
                                            r.prompt_ids.clone(),
                                            snap,
                                            df_snap,
                                            Some(lh_host),
                                            // Exact-hit replay is greedy-only, so cache the argmax token.
                                            Some(greedy_tok),
                                            tick,
                                            max_turn_prefix_bytes,
                                        );
                                    }
                                }
                            }
                            r.ttft_ms = r.req_t0.elapsed().as_secs_f64() * 1000.0;
                            r.dec_t0 = Instant::now();
                            r.prefill_done = true;
                            tracing::info!(
                                "NemoChonk [slot {}] prefill done ({}): prompt={} (cached={}), ttft={:.0}ms",
                                slot.id, req_id, total, cached, r.ttft_ms
                            );
                            if !r.ignore_eos && tok == TEKKEN_EOS_ID {
                                finish_reason = Some("stop");
                            } else {
                                r.gen_count += 1;
                                if r.tx.send(NemoEvent::Token(tok)).is_err() {
                                    finish_reason = Some("stop");
                                } else if r.gen_count >= r.max_new || slot.cache.seq_len + 1 >= slot.cache.max_ctx {
                                    finish_reason = Some("length");
                                } else {
                                    r.next_tok = tok;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                            finish_reason = Some("stop");
                        }
                    }
                }
            }
            if let Some(fr) = finish_reason {
                finish_slot_req(slot, &telemetry, fr, &mut sys_prefix_cache, &mut turn_prefix_cache, &mut tick, max_turn_prefix_bytes, n_decoding_during_prefill > 0, prefix_cache_enabled);
            }
            if n_decoding_during_prefill > 0 {
                break;
            }
        }
        }
        if did_prefill {
            publish_scheduler_telemetry(&telemetry, &slots, queue.len(), "prefilling");
            // Yield to decode after each prefill chunk whenever any slot is actively streaming
            // so staggered long-context streams never suffer multi-second visible token gaps.
            let any_decoding = slots
                .iter()
                .any(|s| s.req.as_ref().map(|r| r.prefill_done).unwrap_or(false));
            if !any_decoding {
                continue;
            }
            // Run 4 interleaved decode steps (~8 tokens in ~0.12s) before the next prefill chunk
            // so active streams flush reasoning/multi-token deltas with < 1.6s visible gap.
            decode_burst_rem = 3;
        }

        // 4. True Continuous-Batched Decode across ALL active decoding slots!
        // First drop any slot whose HTTP client disconnected
        let n_active_dec = slots.iter().filter(|s| s.req.as_ref().map(|r| r.prefill_done).unwrap_or(false)).count();
        for slot in slots.iter_mut() {
            if slot.req.as_ref().map(|r| r.tx.is_closed()).unwrap_or(false) {
                finish_slot_req(slot, &telemetry, "stop", &mut sys_prefix_cache, &mut turn_prefix_cache, &mut tick, max_turn_prefix_bytes, n_active_dec > 1, prefix_cache_enabled);
            }
        }

        let active_idxs: Vec<usize> = slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                if s.req.as_ref().map(|r| r.prefill_done).unwrap_or(false) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();

        if active_idxs.is_empty() {
            publish_scheduler_telemetry(&telemetry, &slots, queue.len(), "idle");
            continue;
        }

        let b_cnt = active_idxs.len();
        // With single-pass TC Q2/BF16 LM-head (M<=32), W4A16 NVFP4 MMA (M<=32),
        // widened grouped W1, high-occupancy sparse FC2, and CUDA-graphed batched DSA indexer:
        // - B=1..2: MTP-2 (T=3..6)
        // - B=3..4: MTP-2 (T=9..12, single-pass TC Q2 LM-head + W4A16 MMA; +15-25% C4 throughput)
        // - B=5..10: MTP-2 (T<=30, beats plain B=8 on C8 concurrency)
        // Override with NEMO_MTP_K_B4 / NEMO_MTP_K_B8 for sweeps.
        static K_B4_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        static K_B8_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let k_b4_cap = *K_B4_CAP.get_or_init(|| {
            std::env::var("NEMO_MTP_K_B4")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(2)
        });
        let k_b8_cap = *K_B8_CAP.get_or_init(|| {
            std::env::var("NEMO_MTP_K_B8")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(2)
        });
        static ADAPTIVE_MTP3: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let adaptive_mtp3 = *ADAPTIVE_MTP3.get_or_init(|| {
            std::env::var("NEMO_MTP_ADAPTIVE").as_deref() != Ok("0")
        });
        let max_step_for_b = (32 / b_cnt).min(NEMO_MAX_VERIFY_T);
        let mut target_k = match b_cnt {
            1..=2 => env_mtp_k,
            3..=4 => env_mtp_k.min(k_b4_cap),
            _ => env_mtp_k.min(k_b8_cap),
        };
        // Adaptive MTP depth policy (tunable via NEMO_MTP_POLICY: ema80 | fast_ema | streak | hybrid):
        static MTP_POLICY: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mtp_policy = *MTP_POLICY.get_or_init(|| {
            match std::env::var("NEMO_MTP_POLICY").as_deref() {
                Ok("fast_ema") => 1,
                Ok("streak") => 2,
                Ok("hybrid") => 3,
                _ => 0, // ema80 baseline
            }
        });
        if adaptive_mtp3 && env_mtp_k == 2 {
            let promote_tier = |cur: usize, max_cap: usize| -> usize {
                let next = match cur {
                    0 | 1 => 2,
                    2 => 3,
                    3 | 4 => 5,
                    _ => 7,
                };
                next.min(max_cap)
            };
            if b_cnt == 1 {
                let (p_hat, streak, cur_k) = slots[active_idxs[0]]
                    .req
                    .as_ref()
                    .map(|r| (r.mtp_acc_num / r.mtp_acc_den.max(1e-6), r.mtp_full_streak, r.mtp_cur_k))
                    .unwrap_or((0.65, 0, 2));
                target_k = match mtp_policy {
                    1 => {
                        // fast_ema (decay 0.55) with slightly earlier promotion
                        if p_hat >= 0.82 { 7 } else if p_hat >= 0.74 { 5 } else if p_hat >= 0.52 { 3 } else { 2 }
                    }
                    2 => {
                        // streak (AIMD: fast ramp on full accept, fast backoff on miss)
                        cur_k.clamp(2, 7)
                    }
                    3 => {
                        // hybrid: fast_ema base + immediate 1-tier boost after a 100%-accept step
                        let base = if p_hat >= 0.84 { 7 } else if p_hat >= 0.76 { 5 } else if p_hat >= 0.54 { 3 } else { 2 };
                        if streak >= 1 { promote_tier(base, 7) } else { base }
                    }
                    _ => {
                        // ema80 baseline
                        if p_hat >= 0.85 { 7 } else if p_hat >= 0.80 { 5 } else if p_hat >= 0.55 { 3 } else { 2 }
                    }
                };
            } else if b_cnt <= 8 {
                let mut sum_p = 0.0f32;
                let mut sum_k = 0usize;
                let mut all_streak = true;
                for &si in &active_idxs {
                    let (p_i, st_i, ck_i) = slots[si]
                        .req
                        .as_ref()
                        .map(|r| (r.mtp_acc_num / r.mtp_acc_den.max(1e-6), r.mtp_full_streak, r.mtp_cur_k))
                        .unwrap_or((0.65, 0, 2));
                    sum_p += p_i;
                    sum_k += ck_i;
                    all_streak &= st_i >= 1;
                }
                let mean_p = sum_p / (b_cnt as f32);
                let batch_cap = match b_cnt {
                    2..=4 => 7usize,
                    _ => k_b8_cap.max(3),
                };
                target_k = match mtp_policy {
                    1 => {
                        if mean_p >= 0.82 { 7.min(batch_cap) }
                        else if mean_p >= 0.75 { 5.min(batch_cap) }
                        else if mean_p >= 0.65 { 3.min(batch_cap) }
                        else if mean_p < 0.35 { 1 }
                        else { 2.min(batch_cap) }
                    }
                    2 => {
                        let mean_k = (sum_k + b_cnt / 2) / b_cnt;
                        mean_k.clamp(1, batch_cap)
                    }
                    3 => {
                        let base = if mean_p >= 0.84 { 7.min(batch_cap) }
                            else if mean_p >= 0.76 { 5.min(batch_cap) }
                            else if mean_p >= 0.68 { 3.min(batch_cap) }
                            else if mean_p < 0.35 { 1 }
                            else { 2.min(batch_cap) };
                        if all_streak { promote_tier(base, batch_cap) } else { base }
                    }
                    _ => {
                        if mean_p >= 0.85 { 7.min(batch_cap) }
                        else if mean_p >= 0.80 { 5.min(batch_cap) }
                        else if mean_p >= 0.72 { 3.min(batch_cap) }
                        else if mean_p < 0.35 { 1 }
                        else { 2.min(batch_cap) }
                    }
                };
            }
        }
        // With per-token draft confidence gating enabled, start from the max depth and let
        // draft_mtp_batched early-stop once cumulative confidence falls below the threshold.
        static CONF_TAU: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
            std::env::var("NEMO_MTP_CONF_TAU")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(0.5)
                .max(0.0)
        });
        static CONF_MAXK: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
            std::env::var("NEMO_MTP_CONF_MAXK")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(7)
        });
        if b_cnt == 1 && *CONF_TAU > 0.0 && *CONF_MAXK > 0 {
            target_k = target_k.max(*CONF_MAXK);
        }
        let min_rem_tokens = active_idxs
            .iter()
            .map(|&i| {
                let s = &slots[i];
                let r = s.req.as_ref().unwrap();
                r.max_new
                    .saturating_sub(r.gen_count)
                    .min(s.cache.max_ctx.saturating_sub(s.cache.seq_len + 2))
            })
            .min()
            .unwrap_or(0);
        let max_k_for_b = target_k
            .min(max_step_for_b.saturating_sub(1))
            .min(min_rem_tokens);
        let can_mtp = use_mtp_cfg
            && max_k_for_b > 0
            && active_idxs.iter().all(|&i| {
                let s = &slots[i];
                let r = s.req.as_ref().unwrap();
                s.cache.mtp_seq_len + 1 == s.cache.seq_len
                    && s.cache.seq_len + max_k_for_b + 1 < s.cache.max_ctx
                    && r.gen_count + max_k_for_b <= r.max_new
                    && r.temperature <= MTP_MAX_TEMP
            });

        let start_toks: Vec<i32> = active_idxs
            .iter()
            .map(|&i| slots[i].req.as_ref().unwrap().next_tok)
            .collect();

        // Zero-GPU-cost CPU Suffix Automaton front-end drafter (code/JSON/tool/multi-turn edits):
        // - If ALL active slots have a strong suffix match (>= 3 tokens), skip MTP drafting completely.
        // - If only a SUBSET of slots have suffix matches (>= max_k_for_b) during batched decode (B>1),
        //   mix per-slot Suffix drafts with MTP drafts for the remaining slots instead of aborting!
        let mut per_slot_suffix: Vec<Option<Vec<i32>>> = vec![None; b_cnt];
        let suffix_all_drafts: Option<Vec<Vec<i32>>> = if use_suffix
            && active_idxs.iter().all(|&i| {
                let s = &slots[i];
                let r = s.req.as_ref().unwrap();
                r.temperature <= MTP_MAX_TEMP
                    && s.cache.seq_len + 3 < s.cache.max_ctx
                    && r.gen_count + 2 <= r.max_new
            }) {
            let max_step_for_b = (32 / b_cnt).min(NEMO_MAX_VERIFY_T);
            let max_k_cap = max_step_for_b.saturating_sub(1);
            if max_k_cap >= 2 {
                let min_match = 4;
                let mut all_ok = true;
                let mut common_k = max_k_cap;
                for (b, &si) in active_idxs.iter().enumerate() {
                    let s = &slots[si];
                    let r = s.req.as_ref().unwrap();
                    let slot_cap = max_k_cap
                        .min(s.cache.max_ctx.saturating_sub(s.cache.seq_len + 2))
                        .min(r.max_new.saturating_sub(r.gen_count));
                    if slot_cap < 2 {
                        all_ok = false;
                        continue;
                    }
                    if let Some((mlen, mut d)) = r.sam.draft(min_match, slot_cap) {
                        // For jumps beyond 8 tokens require a longer proven suffix context (mlen >= 8).
                        if mlen < 8 && d.len() > 7 {
                            d.truncate(7);
                        }
                        let worth_it = if b_cnt == 1 {
                            d.len() >= 3 || (!use_mtp_cfg && !d.is_empty())
                        } else {
                            d.len() >= 3
                        };
                        if worth_it {
                            common_k = common_k.min(d.len());
                            per_slot_suffix[b] = Some(d);
                        } else {
                            if d.len() >= max_k_for_b && max_k_for_b >= 2 {
                                per_slot_suffix[b] = Some(d);
                            }
                            all_ok = false;
                        }
                    } else {
                        all_ok = false;
                    }
                }
                if all_ok && common_k >= 1 {
                    // Snap suffix batch size to small buckets within Nemo's fast T<=16 fused GEMM regime
                    // so persistent verify CUDA Graphs are reused and fused DB projections stay active.
                    let buckets = [15usize, 11, 7, 3];
                    let snapped = buckets.into_iter().find(|&b| b <= common_k).unwrap_or(common_k);
                    common_k = snapped.max(1);
                    let mut out = Vec::with_capacity(b_cnt);
                    for d_opt in &mut per_slot_suffix {
                        let mut d = d_opt.take().unwrap();
                        d.truncate(common_k);
                        out.push(d);
                    }
                    Some(out)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let df_max_blk = dflash.as_ref().map(|df| {
            static NEMO_DF_BLK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let env_blk = *NEMO_DF_BLK.get_or_init(|| {
                std::env::var("NEMO_DFLASH_BLK")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(16)
            });
            env_blk.min(df.config.block_size).min(max_step_for_b).min(min_rem_tokens + 1)
        }).unwrap_or(0);
        let can_dflash = use_dflash_cfg
            && b_cnt <= 4
            && df_max_blk >= 2
            && active_idxs.iter().all(|&i| {
                let s = &slots[i];
                let r = s.req.as_ref().unwrap();
                s.df_cache.as_ref().map(|dc| dc.ctx_len == s.cache.seq_len).unwrap_or(false)
                    && s.cache.seq_len + df_max_blk < s.cache.max_ctx
                    && r.gen_count + (df_max_blk - 1) <= r.max_new
                    && r.temperature <= MTP_MAX_TEMP
            });

        let spec_round: Option<(Vec<Vec<i32>>, Vec<bool>)> = if let Some(sd) = suffix_all_drafts {
            Some((sd, vec![false; b_cnt]))
        } else if can_dflash {
            let df = dflash.as_ref().unwrap();
            let dws = df_ws.as_mut().unwrap();
            static NEMO_DF_TRIM: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
            let trim_thresh = *NEMO_DF_TRIM.get_or_init(|| {
                std::env::var("NEMO_DFLASH_TRIM")
                    .ok()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .unwrap_or(0.05)
            });
            let df_res: Result<Vec<Vec<i32>>> = if b_cnt == 1 {
                let si = active_idxs[0];
                let dc = slots[si].df_cache.as_ref().unwrap();
                let pos = slots[si].cache.seq_len;
                df.draft_block_adaptive_raw(
                    &cublas,
                    &model.weights.tok_embeddings,
                    &model.weights.output,
                    &ws.dequant_scratch,
                    dws,
                    dc,
                    start_toks[0],
                    pos,
                    df_max_blk,
                    trim_thresh,
                    Some(slots[si].id),
                )
                .map(|blk| vec![blk[1..].to_vec()])
            } else {
                let dc_refs: Vec<&DFlash2Cache> = active_idxs
                    .iter()
                    .map(|&si| slots[si].df_cache.as_ref().unwrap())
                    .collect();
                let s_ids: Vec<usize> = active_idxs.iter().map(|&si| slots[si].id).collect();
                let poss: Vec<usize> = active_idxs.iter().map(|&si| slots[si].cache.seq_len).collect();
                df.draft_batch_raw(
                    &cublas,
                    &model.weights.tok_embeddings,
                    &model.weights.output,
                    &ws.dequant_scratch,
                    dws,
                    &dc_refs,
                    &s_ids,
                    &start_toks,
                    &poss,
                    df_max_blk,
                )
                .map(|blks| blks.into_iter().map(|b| b[1..].to_vec()).collect())
            };
            match df_res {
                Ok(d) => Some((d, vec![false; b_cnt])),
                Err(e) => {
                    for &si in &active_idxs {
                        if let Some(r) = slots[si].req.take() {
                            let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                        }
                    }
                    continue;
                }
            }
        } else if can_mtp {
            let k = max_k_for_b;
            let mut slot_used_mtp = vec![true; b_cnt];
            let mut mtp_b_indices: Vec<usize> = Vec::with_capacity(b_cnt);
            for b in 0..b_cnt {
                if let Some(ref sd) = per_slot_suffix[b] {
                    if sd.len() >= k {
                        slot_used_mtp[b] = false;
                        continue;
                    }
                }
                mtp_b_indices.push(b);
            }

            if mtp_b_indices.is_empty() {
                let mut out = Vec::with_capacity(b_cnt);
                for b in 0..b_cnt {
                    let mut d = per_slot_suffix[b].take().unwrap();
                    d.truncate(k);
                    out.push(d);
                }
                Some((out, slot_used_mtp))
            } else {
                // Load ONLY MTP-drafted slots' last_hidden into ws.mtp_h[0..mtp_b]
                let mut mtp_start_toks: Vec<i32> = Vec::with_capacity(mtp_b_indices.len());
                for (mb, &b) in mtp_b_indices.iter().enumerate() {
                    let si = active_idxs[b];
                    mtp_start_toks.push(start_toks[b]);
                    unsafe {
                        let dst = ws.mtp_h.as_mut_u8_ptr().add(mb * d_bytes) as *mut std::ffi::c_void;
                        let _ = slots[si].last_hidden.copy_to_raw_device(dst, d_bytes);
                    }
                }

                // Context rare IDs (recent tokens >= the 32K frequency shortlist) are exact-rescored
                // by the draft head so rare code/JSON identifiers outside the screen stay draftable.
                let rare_lists: Vec<Vec<i32>> = mtp_b_indices
                    .iter()
                    .map(|&b| {
                        let si = active_idxs[b];
                        let r = slots[si].req.as_ref().unwrap();
                        let mut seen = std::collections::HashSet::new();
                        let mut out = Vec::new();
                        // Bound the per-step host scan on long-context requests.
                        for t in std::iter::once(start_toks[b])
                            .chain(r.fed_tokens.iter().rev().copied().take(8192))
                            .chain(r.prompt_ids.iter().rev().copied().take(8192))
                        {
                            if t >= 32768 && seen.insert(t) {
                                out.push(t);
                                if out.len() >= NEMO_MTP_RARE_MAX {
                                    break;
                                }
                            }
                        }
                        out
                    })
                    .collect();

                // Collect mutable refs to MTP-drafted caches safely via raw ptrs (distinct indices)
                let drafts_res = {
                    let mut cache_refs: Vec<&mut NemoSessionCache> = Vec::with_capacity(mtp_b_indices.len());
                    for &b in &mtp_b_indices {
                        let si = active_idxs[b];
                        let ptr = &mut slots[si].cache as *mut NemoSessionCache;
                        cache_refs.push(unsafe { &mut *ptr });
                    }
                    model.draft_mtp_batched_rare(&cublas, &mut cache_refs, &ws, &mtp_start_toks, k, &rare_lists)
                };

                match drafts_res {
                    Ok(mtp_d) => {
                        let mut combined: Vec<Vec<i32>> = vec![Vec::new(); b_cnt];
                        for (mb, &b) in mtp_b_indices.iter().enumerate() {
                            combined[b] = mtp_d[mb].clone();
                        }
                        for b in 0..b_cnt {
                            if !slot_used_mtp[b] {
                                let mut d = per_slot_suffix[b].take().unwrap();
                                d.truncate(k);
                                combined[b] = d;
                            }
                        }
                        Some((combined, slot_used_mtp))
                    }
                    Err(e) => {
                        for &si in &active_idxs {
                            if let Some(r) = slots[si].req.take() {
                                let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                            }
                        }
                        continue;
                    }
                }
            }
        } else {
            None
        };

        if let Some((mut drafts, slot_used_mtp)) = spec_round {
            let (k, step_t, flat_tokens) = build_uniform_verify_batch(&start_toks, &mut drafts);

            let saved_seqs: Vec<usize> = active_idxs.iter().map(|&si| slots[si].cache.seq_len).collect();

            let all_greedy = active_idxs
                .iter()
                .all(|&si| slots[si].req.as_ref().map(|r| r.temperature <= GREEDY_TEMP).unwrap_or(true));
            let verify_res = {
                let mut cache_refs: Vec<&mut NemoSessionCache> = Vec::with_capacity(b_cnt);
                for &si in &active_idxs {
                    let ptr = &mut slots[si].cache as *mut NemoSessionCache;
                    cache_refs.push(unsafe { &mut *ptr });
                }
                model.forward_batched_slots_ex(&cublas, &mut cache_refs, &ws, step_t, &flat_tokens, true, all_greedy)
            };

            let verified = match verify_res.and_then(|mut v| {
                // Sampled verification: accept draft j iff the token sampled from the target at
                // position j equals it, so output follows the target distribution exactly.
                apply_sampling(&model, &ws, &slots, &active_idxs, step_t, &mut v)?;
                Ok(v)
            }) {
                Ok(v) => v,
                Err(e) => {
                    for &si in &active_idxs {
                        if let Some(r) = slots[si].req.take() {
                            let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                        }
                    }
                    continue;
                }
            };

            let mut total_emitted = 0usize;
            let mut total_drafted = 0usize;

            for (b, &si) in active_idxs.iter().enumerate() {
                let v_slice = &verified[b * step_t..(b + 1) * step_t];
                let d_slice = &drafts[b];
                let mut accepted = 0usize;
                for j in 0..k {
                    if v_slice[j] == d_slice[j] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                static TRACE_MTP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
                    std::env::var("NEMO_TRACE_MTP").as_deref() == Ok("1")
                });
                if *TRACE_MTP && b_cnt == 1 {
                    eprintln!(
                        "[NEMO_VERIFY k={} accepted={} start={} drafts={:?} verified={:?}]",
                        k, accepted, start_toks[b], d_slice, v_slice
                    );
                }
                total_emitted += 1 + accepted;
                total_drafted += k;
                let used_mtp_b = slot_used_mtp[b];
                if used_mtp_b && k > 0 {
                    if let Some(r) = slots[si].req.as_mut() {
                        let trials = (accepted + usize::from(accepted < k)) as f32;
                        let decay = match mtp_policy {
                            1 => 0.55f32,
                            3 => 0.60f32,
                            _ => 0.80f32,
                        };
                        r.mtp_acc_num = decay * r.mtp_acc_num + (1.0 - decay) * (accepted as f32);
                        r.mtp_acc_den = decay * r.mtp_acc_den + (1.0 - decay) * trials;
                        if accepted == k {
                            r.mtp_full_streak = r.mtp_full_streak.saturating_add(1);
                            // AIMD ramp-up for streak policy: 1 full accept at k<=3, 2 full accepts at k>=5
                            let need = if r.mtp_cur_k >= 5 { 2 } else { 1 };
                            if r.mtp_full_streak >= need {
                                r.mtp_cur_k = match r.mtp_cur_k {
                                    0 | 1 => 2,
                                    2 => 3,
                                    3 | 4 => 5,
                                    _ => 7,
                                };
                                r.mtp_full_streak = 0;
                            }
                        } else {
                            r.mtp_full_streak = 0;
                            if accepted == 0 {
                                r.mtp_cur_k = match r.mtp_cur_k {
                                    7 => 5,
                                    5 | 6 => 3,
                                    3 | 4 => 2,
                                    _ => if b_cnt >= 5 { 1 } else { 2 },
                                };
                            } else if accepted <= 1 && r.mtp_cur_k >= 5 {
                                r.mtp_cur_k = match r.mtp_cur_k {
                                    7 => 5,
                                    _ => 3,
                                };
                            }
                        }
                    }
                }

                // Keep MTP KV synchronized when suffix drafting bypassed draft_mtp_batched
                if used_mtp_b {
                    slots[si].cache.mtp_seq_len += 1 + accepted;
                } else if use_mtp_cfg && slots[si].cache.mtp_seq_len + 1 == saved_seqs[b] {
                    let mut committed = Vec::with_capacity(1 + accepted);
                    committed.push(start_toks[b]);
                    committed.extend_from_slice(&d_slice[..accepted]);
                    let slot = &mut slots[si];
                    let _ = model.prefill_mtp_kv_from_verify_hiddens(
                        &cublas,
                        &mut slot.cache,
                        &ws,
                        &slot.last_hidden,
                        b * step_t,
                        &committed,
                    );
                }

                // Update slot last_hidden, DFlash2 context KV, & zero-rollback GDP state
                if let (Some(ref df), Some(ref dws), Some(ref mut dc), Some(ref taps)) =
                    (&dflash, &df_ws, &mut slots[si].df_cache, &ws.dflash_taps)
                {
                    if dc.ctx_len == saved_seqs[b] {
                        let taps_ptr = unsafe {
                            (taps.as_ptr() as *const u8).add((b * step_t) * 5 * d_bytes) as *const std::ffi::c_void
                        };
                        let _ = df.ingest_context_ptr(&cublas, &ws.dequant_scratch, dws, dc, taps_ptr, 1 + accepted, saved_seqs[b]);
                    }
                }
                unsafe {
                    let src = ws.verify_hidden.as_u8_ptr().add((b * step_t + accepted) * d_bytes) as *const std::ffi::c_void;
                    let _ = slots[si].last_hidden.copy_from_raw_device(src, d_bytes);
                }
                if accepted < k {
                    let _ = slots[si].cache.restore_gdp_from_hist(accepted, saved_seqs[b] + 1 + accepted);
                }

                let bonus_tok = v_slice[accepted];
                let seq_full = slots[si].cache.seq_len + 1 >= slots[si].cache.max_ctx;
                let mut finish_reason: Option<&'static str> = None;
                if let Some(r) = slots[si].req.as_mut() {
                    // Track exact tokens committed into slot.cache (start_tok + accepted drafts)
                    r.fed_tokens.push(start_toks[b]);
                    r.fed_tokens.extend_from_slice(&d_slice[..accepted]);
                    // Emit accepted draft tokens
                    for j in 0..accepted {
                        let tok = d_slice[j];
                        if !r.ignore_eos && tok == TEKKEN_EOS_ID {
                            finish_reason = Some("stop");
                            break;
                        }
                        if use_suffix {
                            r.sam.push(tok);
                        }
                        r.gen_count += 1;
                        if r.tx.send(NemoEvent::Token(tok)).is_err() {
                            finish_reason = Some("stop");
                            break;
                        }
                        if r.gen_count >= r.max_new {
                            finish_reason = Some("length");
                            break;
                        }
                    }
                    // Emit bonus token (will be fed as next_tok on next step)
                    if finish_reason.is_none() {
                        if !r.ignore_eos && bonus_tok == TEKKEN_EOS_ID {
                            finish_reason = Some("stop");
                        } else {
                            if use_suffix {
                                r.sam.push(bonus_tok);
                            }
                            r.gen_count += 1;
                            if r.tx.send(NemoEvent::Token(bonus_tok)).is_err() {
                                finish_reason = Some("stop");
                            } else if r.gen_count >= r.max_new || seq_full {
                                finish_reason = Some("length");
                            } else {
                                r.next_tok = bonus_tok;
                            }
                        }
                    }
                }
                if let Some(fr) = finish_reason {
                    finish_slot_req(&mut slots[si], &telemetry, fr, &mut sys_prefix_cache, &mut turn_prefix_cache, &mut tick, max_turn_prefix_bytes, b_cnt > 1, prefix_cache_enabled);
                }
            }

            telemetry.record_decode_tokens(total_emitted);
            telemetry.record_spec_round(total_emitted, total_drafted);
        } else {
            // Keep MTP KV synchronized during B >= 3 plain decode in ONE batched pass over
            // mtp_linear/wk/wv so turn-end snapshots and B >= 3 -> B <= 2 transitions stay aligned
            // without paying B separate weight reads per step.
            if use_mtp_cfg && max_k_for_b > 0 {
                let mut mtp_caches: Vec<&mut NemoSessionCache> = Vec::with_capacity(b_cnt);
                let mut mtp_hiddens: Vec<&DeviceBuf> = Vec::with_capacity(b_cnt);
                let mut mtp_toks: Vec<i32> = Vec::with_capacity(b_cnt);
                for (b, &si) in active_idxs.iter().enumerate() {
                    if slots[si].cache.mtp_seq_len + 1 == slots[si].cache.seq_len {
                        let c_ptr = &mut slots[si].cache as *mut NemoSessionCache;
                        let h_ptr = &slots[si].last_hidden as *const DeviceBuf;
                        mtp_caches.push(unsafe { &mut *c_ptr });
                        mtp_hiddens.push(unsafe { &*h_ptr });
                        mtp_toks.push(start_toks[b]);
                    }
                }
                if !mtp_caches.is_empty() {
                    let _ = model.prefill_mtp_kv_batched(
                        &cublas,
                        &mut mtp_caches,
                        &mtp_hiddens,
                        &ws,
                        &mtp_toks,
                    );
                }
            }
            // Plain batched T=1 per active slot (B tokens in 1 forward pass!)
            let all_greedy = active_idxs
                .iter()
                .all(|&si| slots[si].req.as_ref().map(|r| r.temperature <= GREEDY_TEMP).unwrap_or(true));
            let step_res = {
                let mut cache_refs: Vec<&mut NemoSessionCache> = Vec::with_capacity(b_cnt);
                for &si in &active_idxs {
                    let ptr = &mut slots[si].cache as *mut NemoSessionCache;
                    cache_refs.push(unsafe { &mut *ptr });
                }
                model.forward_batched_slots_ex(&cublas, &mut cache_refs, &ws, 1, &start_toks, false, all_greedy)
            };
            let next_toks = match step_res.and_then(|mut v| {
                apply_sampling(&model, &ws, &slots, &active_idxs, 1, &mut v)?;
                Ok(v)
            }) {
                Ok(v) => v,
                Err(e) => {
                    for &si in &active_idxs {
                        if let Some(r) = slots[si].req.take() {
                            let _ = r.tx.send(NemoEvent::Error(e.to_string()));
                        }
                    }
                    continue;
                }
            };

            for (b, &si) in active_idxs.iter().enumerate() {
                let start_pos = slots[si].cache.seq_len.saturating_sub(1);
                if let (Some(ref df), Some(ref dws), Some(ref mut dc), Some(ref taps)) =
                    (&dflash, &df_ws, &mut slots[si].df_cache, &ws.dflash_taps)
                {
                    if dc.ctx_len == start_pos {
                        let taps_ptr = unsafe {
                            (taps.as_ptr() as *const u8).add(b * 5 * d_bytes) as *const std::ffi::c_void
                        };
                        let _ = df.ingest_context_ptr(&cublas, &ws.dequant_scratch, dws, dc, taps_ptr, 1, start_pos);
                    }
                }
                unsafe {
                    let src = ws.verify_hidden.as_u8_ptr().add(b * d_bytes) as *const std::ffi::c_void;
                    let _ = slots[si].last_hidden.copy_from_raw_device(src, d_bytes);
                }
                let tok = next_toks[b];
                let seq_full = slots[si].cache.seq_len + 1 >= slots[si].cache.max_ctx;
                let mut finish_reason: Option<&'static str> = None;
                if let Some(r) = slots[si].req.as_mut() {
                    r.fed_tokens.push(start_toks[b]);
                    if !r.ignore_eos && tok == TEKKEN_EOS_ID {
                        finish_reason = Some("stop");
                    } else {
                        if use_suffix {
                            r.sam.push(tok);
                        }
                        r.gen_count += 1;
                        if r.tx.send(NemoEvent::Token(tok)).is_err() {
                            finish_reason = Some("stop");
                        } else if r.gen_count >= r.max_new || seq_full {
                            finish_reason = Some("length");
                        } else {
                            r.next_tok = tok;
                        }
                    }
                }
                if let Some(fr) = finish_reason {
                    finish_slot_req(&mut slots[si], &telemetry, fr, &mut sys_prefix_cache, &mut turn_prefix_cache, &mut tick, max_turn_prefix_bytes, b_cnt > 1, prefix_cache_enabled);
                }
            }
            telemetry.record_decode_tokens(b_cnt);
        }

        publish_scheduler_telemetry(&telemetry, &slots, queue.len(), "decoding");
    }
}

fn generate_greedy(
    inner: &mut NemoServerInner,
    prompt_ids: &[i32],
    max_new_tokens: usize,
    mtp_k: usize,
) -> Result<(Vec<i32>, f64, f64, f64)> {
    inner.cache.reset()?;
    let t0 = Instant::now();
    let chunk_sz = inner.ws.max_t;
    let total = prompt_ids.len();
    let mut off = 0usize;
    while off < total {
        let end = (off + chunk_sz).min(total);
        let is_last = end == total;
        inner.model.forward_chunk(
            &inner.cublas,
            &mut inner.cache,
            &inner.ws,
            &prompt_ids[off..end],
            is_last,
        )?;
        let mtp_end = end.min(total.saturating_sub(1));
        if mtp_end > off {
            inner.model.prefill_mtp_kv_from_streams(
                &inner.cublas,
                &mut inner.cache,
                &inner.ws,
                &prompt_ids[off + 1..mtp_end + 1],
            )?;
        }
        off = end;
    }
    let mut next_tok = inner.model.argmax_last(&inner.ws)?;
    let prefill_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut generated = Vec::with_capacity(max_new_tokens.min(4096));
    let use_mtp = inner.model.weights.mtp.is_some() && mtp_k > 0;
    let profile = std::env::var("NEMO_PROFILE").map(|v| v == "1").unwrap_or(false);
    let mtp_k = mtp_k.clamp(1, 3);
    let mut steps = 0usize;

    while generated.len() < max_new_tokens {
        if next_tok == TEKKEN_EOS_ID {
            break;
        }
        generated.push(next_tok);
        if generated.len() >= max_new_tokens || inner.cache.seq_len + 1 >= inner.cache.max_ctx {
            break;
        }

        steps += 1;
        if use_mtp
            && inner.cache.seq_len + mtp_k + 1 < inner.cache.max_ctx
            && generated.len() + mtp_k <= max_new_tokens
        {
            let td0 = Instant::now();
            let drafts = inner.model.draft_mtp_k(
                &inner.cublas,
                &mut inner.cache,
                &inner.ws,
                next_tok,
                mtp_k,
            )?;
            let draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
            let saved_seq = inner.cache.seq_len;

            let mut verify_in = Vec::with_capacity(1 + drafts.len());
            verify_in.push(next_tok);
            verify_in.extend_from_slice(&drafts);
            let tv0 = Instant::now();
            let verified = inner.model.forward_verify_batch(
                &inner.cublas,
                &mut inner.cache,
                &inner.ws,
                &verify_in,
            )?;
            let verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;

            let mut accepted = 0usize;
            for j in 0..drafts.len() {
                if verified[j] == drafts[j] {
                    accepted += 1;
                } else {
                    break;
                }
            }

            let mut hit_eos = false;
            for j in 0..accepted {
                let tok = drafts[j];
                if tok == TEKKEN_EOS_ID {
                    hit_eos = true;
                    break;
                }
                generated.push(tok);
                if generated.len() >= max_new_tokens {
                    break;
                }
            }
            let bonus_tok = verified[accepted];
            let tr0 = Instant::now();
            inner.model.set_last_hidden_from_verify(&inner.ws, accepted)?;
            inner.cache.mtp_seq_len += 1 + accepted;
            if accepted < drafts.len() {
                inner.cache.restore_gdp_from_hist(accepted, saved_seq + 1 + accepted)?;
            }
            if profile {
                let _ = cuda::sync();
                let restore_ms = tr0.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[NEMO_MTP step={}] draft={:.2}ms verify={:.2}ms restore={:.2}ms accepted={}/{}",
                    steps, draft_ms, verify_ms, restore_ms, accepted, drafts.len()
                );
            }
            if hit_eos {
                break;
            }
            next_tok = bonus_tok;
        } else {
            inner.model.forward_chunk(
                &inner.cublas,
                &mut inner.cache,
                &inner.ws,
                &[next_tok],
                true,
            )?;
            next_tok = inner.model.argmax_last(&inner.ws)?;
        }
    }
    let decode_s = t1.elapsed().as_secs_f64();
    let avg_accept = if steps > 0 {
        generated.len() as f64 / steps as f64
    } else {
        1.0
    };
    Ok((generated, prefill_s, decode_s, avg_accept))
}

async fn handle_models(State(st): State<Arc<NemoAppState>>) -> impl IntoResponse {
    Json(ModelsList {
        object: "list",
        data: vec![ModelObj {
            id: st.model_name.clone(),
            object: "model",
            owned_by: "mistralai",
        }],
    })
}

async fn handle_telemetry(State(st): State<Arc<NemoAppState>>) -> impl IntoResponse {
    Json(st.telemetry.snapshot())
}

/// Parse generated Tekken v15 token IDs into `(reasoning, content, tool_calls)`.
fn parse_tekken_output(
    tok: &TekkenTokenizer,
    gen_ids: &[i32],
    start_in_think: bool,
) -> (Option<String>, String, Vec<serde_json::Value>) {
    let mut reasoning_ids: Vec<i32> = Vec::new();
    let mut content_ids: Vec<i32> = Vec::new();
    let mut tool_calls: Vec<serde_json::Value> = Vec::new();

    #[derive(PartialEq, Eq)]
    enum Mode {
        Think,
        Content,
        ToolName,
        ToolCallId,
        ToolArgs,
    }
    let mut mode = if start_in_think { Mode::Think } else { Mode::Content };
    let mut cur_name: Vec<i32> = Vec::new();
    let mut cur_id: Vec<i32> = Vec::new();
    let mut cur_args: Vec<i32> = Vec::new();

    let flush_call = |calls: &mut Vec<serde_json::Value>,
                      name_ids: &mut Vec<i32>,
                      id_ids: &mut Vec<i32>,
                      args_ids: &mut Vec<i32>| {
        if name_ids.is_empty() && args_ids.is_empty() {
            return;
        }
        let name = tok.decode(name_ids, true).trim().to_string();
        let raw_id = tok.decode(id_ids, true).trim().to_string();
        let call_id = if raw_id.is_empty() {
            format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..9])
        } else {
            raw_id
        };
        let args = tok.decode(args_ids, true).trim().to_string();
        let args = if args.is_empty() { "{}".to_string() } else { args };
        calls.push(serde_json::json!({
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": args,
            }
        }));
        name_ids.clear();
        id_ids.clear();
        args_ids.clear();
    };

    for &id in gen_ids {
        if id == TEKKEN_THINK_START_ID {
            mode = Mode::Think;
        } else if id == TEKKEN_THINK_END_ID {
            mode = Mode::Content;
        } else if id == TEKKEN_TOOL_CALLS_ID {
            flush_call(&mut tool_calls, &mut cur_name, &mut cur_id, &mut cur_args);
            mode = Mode::ToolName;
        } else if id == TEKKEN_CALL_ID {
            mode = Mode::ToolCallId;
        } else if id == TEKKEN_ARGS_ID {
            mode = Mode::ToolArgs;
        } else {
            match mode {
                Mode::Think => reasoning_ids.push(id),
                Mode::Content => content_ids.push(id),
                Mode::ToolName => cur_name.push(id),
                Mode::ToolCallId => cur_id.push(id),
                Mode::ToolArgs => cur_args.push(id),
            }
        }
    }
    flush_call(&mut tool_calls, &mut cur_name, &mut cur_id, &mut cur_args);

    let reasoning = if reasoning_ids.is_empty() {
        None
    } else {
        Some(tok.decode(&reasoning_ids, true))
    };
    let content = tok.decode(&content_ids, true);
    (reasoning, content, tool_calls)
}

async fn handle_chat(
    State(st): State<Arc<NemoAppState>>,
    Json(req): Json<ChatReq>,
) -> impl IntoResponse {
    enum OwnedPart {
        Text(String),
        Image { merged_h: usize, merged_w: usize },
    }
    let mut sys_parts: Vec<String> = Vec::new();
    let mut owned_turns: Vec<(String, String, Option<Vec<OwnedPart>>, Option<String>, Vec<(String, String)>)> = Vec::new();
    let mut images: Vec<NemoImageInput> = Vec::new();
    for m in &req.messages {
        if m.role == "system" {
            let txt = msg_text(&m.content);
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
        } else {
            let mut tcs = Vec::new();
            if let Some(ref calls) = m.tool_calls {
                for c in calls {
                    if let Some(ref f) = c.function {
                        let args_str = match &f.arguments {
                            serde_json::Value::String(s) => s.clone(),
                            other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                        };
                        tcs.push((f.name.clone(), args_str));
                    }
                }
            }
            let (txt, parts_opt) = if m.role == "user" {
                if let serde_json::Value::Array(arr) = &m.content {
                    let mut parts = Vec::with_capacity(arr.len());
                    let mut has_img = false;
                    for item in arr {
                        let typ = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        if typ == "image_url" || item.get("image_url").is_some() {
                            let url = item
                                .get("image_url")
                                .and_then(|u| u.get("url").or(Some(u)))
                                .and_then(|v| v.as_str())
                                .or_else(|| item.get("url").and_then(|v| v.as_str()));
                            let Some(url) = url else {
                                return (StatusCode::BAD_REQUEST, "image_url item missing url field").into_response();
                            };
                            let img_in = match preprocess_image_url(url, 1540, 14, 2) {
                                Ok(v) => v,
                                Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
                            };
                            let merged_h = img_in.h_p / 2;
                            let merged_w = img_in.w_p / 2;
                            images.push(img_in);
                            parts.push(OwnedPart::Image { merged_h, merged_w });
                            has_img = true;
                        } else if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                            parts.push(OwnedPart::Text(s.to_string()));
                        }
                    }
                    if has_img {
                        (String::new(), Some(parts))
                    } else {
                        (msg_text(&m.content), None)
                    }
                } else {
                    (msg_text(&m.content), None)
                }
            } else {
                (msg_text(&m.content), None)
            };
            owned_turns.push((m.role.clone(), txt, parts_opt, m.reasoning_content.clone(), tcs));
        }
    }
    let sys_joined = if sys_parts.is_empty() {
        None
    } else {
        Some(sys_parts.join("\n\n"))
    };
    let tools_json = req
        .tools
        .as_ref()
        .filter(|t| !t.is_empty())
        .and_then(|t| serde_json::to_string(t).ok());
    let tekken_parts_storage: Vec<Option<Vec<TekkenPart<'_>>>> = owned_turns
        .iter()
        .map(|(_, _, parts_opt, _, _)| {
            parts_opt.as_ref().map(|ps| {
                ps.iter()
                    .map(|p| match p {
                        OwnedPart::Text(s) => TekkenPart::Text(s.as_str()),
                        OwnedPart::Image { merged_h, merged_w } => TekkenPart::Image {
                            merged_h: *merged_h,
                            merged_w: *merged_w,
                        },
                    })
                    .collect()
            })
        })
        .collect();
    let turn_refs: Vec<TekkenTurn<'_>> = owned_turns
        .iter()
        .enumerate()
        .map(|(idx, (r, c, _, reas, tcs))| TekkenTurn {
            role: r.as_str(),
            content: c.as_str(),
            parts: tekken_parts_storage[idx].as_deref(),
            reasoning: reas.as_deref(),
            tool_calls: tcs.iter().map(|(n, a)| (n.as_str(), a.as_str())).collect(),
        })
        .collect();
    let disable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        == Some(false)
        || matches!(
            req.reasoning_effort.as_deref().map(|s| s.to_ascii_lowercase()).as_deref(),
            Some("none") | Some("off") | Some("disabled")
        );
    let effort = if disable_thinking {
        None
    } else {
        req.reasoning_effort.as_deref().or(Some("low"))
    };
    let start_in_think = effort.is_some();
    let prompt_ids = match st.tokenizer.build_chat_tokens_with_tools(
        sys_joined.as_deref(),
        tools_json.as_deref(),
        &turn_refs,
        effort,
        true,
    ) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let max_new = clamp_max_tokens(req.max_completion_tokens.unwrap_or(req.max_tokens));
    let (temperature, top_p) = crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p);
    let model_id = req.model.unwrap_or_else(|| st.model_name.clone());
    let cmpl_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());

    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<NemoEvent>();
    let job = NemoJob {
        id: cmpl_id.clone(),
        api: "chat",
        prompt_ids: prompt_ids.clone(),
        images,
        max_new,
        temperature,
        top_p,
        ignore_eos: req.ignore_eos,
        eval_prompt_logprobs: false,
        tx: ev_tx,
    };
    if st.job_tx.send(job).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, "scheduler unavailable").into_response();
    }

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        let st_bg = st.clone();
        tokio::spawn(async move {
            #[derive(PartialEq, Eq)]
            enum SMode {
                Think,
                Content,
                ToolName,
                ToolCallId,
                ToolArgs,
            }
            let mut mode = if start_in_think { SMode::Think } else { SMode::Content };
            let mut finish_reason = "stop";
            let mut saw_done = false;
            let mut gen_count = 0usize;
            let mut tool_idx: isize = -1;
            let mut cur_name: Vec<i32> = Vec::new();
            let mut cur_id: Vec<i32> = Vec::new();
            let mut emitted_header = false;
            let mut think_utf8 = Utf8Stream::default();
            let mut content_utf8 = Utf8Stream::default();
            let mut args_utf8 = Utf8Stream::default();

            let emit_tool_header = |idx: usize, name: &str, raw_id: &str| -> String {
                let cid = if raw_id.is_empty() {
                    format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..9])
                } else {
                    raw_id.to_string()
                };
                serde_json::json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "id": cid,
                                "type": "function",
                                "function": { "name": name, "arguments": "" }
                            }]
                        },
                        "finish_reason": serde_json::Value::Null
                    }]
                })
                .to_string()
            };

            let make_text_chunk = |is_think: bool, piece: &str| -> String {
                let delta = if is_think {
                    serde_json::json!({ "reasoning_content": piece })
                } else {
                    serde_json::json!({ "content": piece })
                };
                serde_json::json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{ "index": 0, "delta": delta, "finish_reason": serde_json::Value::Null }]
                })
                .to_string()
            };

            let make_args_chunk = |idx: usize, piece: &str| -> String {
                serde_json::json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "function": { "arguments": piece }
                            }]
                        },
                        "finish_reason": serde_json::Value::Null
                    }]
                })
                .to_string()
            };

            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    NemoEvent::Token(tok) => {
                        gen_count += 1;
                        if tok == TEKKEN_THINK_START_ID {
                            let tail = content_utf8.flush();
                            if !tail.is_empty() && tx.send(Ok(Event::default().data(make_text_chunk(false, &tail)))).await.is_err() {
                                return;
                            }
                            mode = SMode::Think;
                        } else if tok == TEKKEN_THINK_END_ID {
                            let tail = think_utf8.flush();
                            if !tail.is_empty() && tx.send(Ok(Event::default().data(make_text_chunk(true, &tail)))).await.is_err() {
                                return;
                            }
                            mode = SMode::Content;
                        } else if tok == TEKKEN_TOOL_CALLS_ID {
                            let tail_t = think_utf8.flush();
                            if !tail_t.is_empty() && tx.send(Ok(Event::default().data(make_text_chunk(true, &tail_t)))).await.is_err() {
                                return;
                            }
                            let tail_c = content_utf8.flush();
                            if !tail_c.is_empty() && tx.send(Ok(Event::default().data(make_text_chunk(false, &tail_c)))).await.is_err() {
                                return;
                            }
                            if tool_idx >= 0 {
                                let tail_a = args_utf8.flush();
                                if !tail_a.is_empty() && tx.send(Ok(Event::default().data(make_args_chunk(tool_idx as usize, &tail_a)))).await.is_err() {
                                    return;
                                }
                                if !emitted_header {
                                    let name = st_bg.tokenizer.decode(&cur_name, true).trim().to_string();
                                    let rid = st_bg.tokenizer.decode(&cur_id, true).trim().to_string();
                                    let payload = emit_tool_header(tool_idx as usize, &name, &rid);
                                    let _ = tx.send(Ok(Event::default().data(payload))).await;
                                }
                            }
                            tool_idx += 1;
                            cur_name.clear();
                            cur_id.clear();
                            emitted_header = false;
                            mode = SMode::ToolName;
                        } else if tok == TEKKEN_CALL_ID {
                            mode = SMode::ToolCallId;
                        } else if tok == TEKKEN_ARGS_ID {
                            if tool_idx >= 0 && !emitted_header {
                                let name = st_bg.tokenizer.decode(&cur_name, true).trim().to_string();
                                let rid = st_bg.tokenizer.decode(&cur_id, true).trim().to_string();
                                let payload = emit_tool_header(tool_idx as usize, &name, &rid);
                                if tx.send(Ok(Event::default().data(payload))).await.is_err() {
                                    return;
                                }
                                emitted_header = true;
                            }
                            mode = SMode::ToolArgs;
                        } else {
                            match mode {
                                SMode::Think | SMode::Content => {
                                    let bytes = st_bg.tokenizer.decode_token_bytes(tok, true);
                                    let piece = if mode == SMode::Think {
                                        think_utf8.push(bytes)
                                    } else {
                                        content_utf8.push(bytes)
                                    };
                                    if !piece.is_empty() {
                                        let chunk = make_text_chunk(mode == SMode::Think, &piece);
                                        if tx.send(Ok(Event::default().data(chunk))).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                                SMode::ToolName => cur_name.push(tok),
                                SMode::ToolCallId => cur_id.push(tok),
                                SMode::ToolArgs => {
                                    let bytes = st_bg.tokenizer.decode_token_bytes(tok, true);
                                    let piece = args_utf8.push(bytes);
                                    if !piece.is_empty() && tool_idx >= 0 {
                                        let chunk = make_args_chunk(tool_idx as usize, &piece);
                                        if tx.send(Ok(Event::default().data(chunk))).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    NemoEvent::Done { output_tokens, finish_reason: fr, .. } => {
                        let tail_t = think_utf8.flush();
                        if !tail_t.is_empty() {
                            let _ = tx.send(Ok(Event::default().data(make_text_chunk(true, &tail_t)))).await;
                        }
                        let tail_c = content_utf8.flush();
                        if !tail_c.is_empty() {
                            let _ = tx.send(Ok(Event::default().data(make_text_chunk(false, &tail_c)))).await;
                        }
                        if tool_idx >= 0 {
                            if !emitted_header {
                                let name = st_bg.tokenizer.decode(&cur_name, true).trim().to_string();
                                let rid = st_bg.tokenizer.decode(&cur_id, true).trim().to_string();
                                let payload = emit_tool_header(tool_idx as usize, &name, &rid);
                                let _ = tx.send(Ok(Event::default().data(payload))).await;
                            }
                            let tail_a = args_utf8.flush();
                            if !tail_a.is_empty() {
                                let _ = tx.send(Ok(Event::default().data(make_args_chunk(tool_idx as usize, &tail_a)))).await;
                            }
                        }
                        gen_count = output_tokens;
                        finish_reason = if tool_idx >= 0 { "tool_calls" } else { fr };
                        saw_done = true;
                        break;
                    }
                    NemoEvent::PromptLogprobs(_) => {}
                    NemoEvent::Error(msg) => {
                        let err_chunk = serde_json::json!({ "error": { "message": msg } });
                        let _ = tx.send(Ok(Event::default().data(err_chunk.to_string()))).await;
                        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                        return;
                    }
                }
            }
            if !saw_done {
                let err_chunk = serde_json::json!({ "error": { "message": "generation aborted" } });
                let _ = tx.send(Ok(Event::default().data(err_chunk.to_string()))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
            let final_chunk = serde_json::json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "model": model_id,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                "usage": {
                    "prompt_tokens": prompt_ids.len(),
                    "completion_tokens": gen_count,
                    "total_tokens": prompt_ids.len() + gen_count,
                }
            });
            let _ = tx.send(Ok(Event::default().data(final_chunk.to_string()))).await;
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        return Sse::new(ReceiverStream::new(rx)).into_response();
    }

    let mut gen_ids = Vec::new();
    let mut finish_reason = "stop";
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            NemoEvent::Token(tok) => gen_ids.push(tok),
            NemoEvent::PromptLogprobs(_) => {}
            NemoEvent::Done { finish_reason: fr, .. } => {
                finish_reason = fr;
                break;
            }
            NemoEvent::Error(msg) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response();
            }
        }
    }

    let (reasoning, content, tool_calls) =
        parse_tekken_output(&st.tokenizer, &gen_ids, start_in_think);
    let mut msg_obj = serde_json::json!({
        "role": "assistant",
        "content": if content.is_empty() && !tool_calls.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(content) },
        "reasoning_content": reasoning,
    });
    if !tool_calls.is_empty() {
        msg_obj["tool_calls"] = serde_json::Value::Array(tool_calls);
        finish_reason = "tool_calls";
    }

    let body = serde_json::json!({
        "id": cmpl_id,
        "object": "chat.completion",
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": msg_obj,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_ids.len(),
            "completion_tokens": gen_ids.len(),
            "total_tokens": prompt_ids.len() + gen_ids.len(),
        }
    });
    (StatusCode::OK, Json(body)).into_response()
}

fn validate_comp_req(
    req: &CompReq,
    vocab_size: usize,
    encode: impl FnOnce(&str) -> Vec<i32>,
) -> std::result::Result<Vec<i32>, String> {
    if req.stream && (req.echo || req.logprobs.is_some()) {
        return Err("stream=true cannot be combined with echo or logprobs".to_string());
    }
    if req.logprobs.is_some() && !req.echo {
        return Err("logprobs is only supported with echo=true".to_string());
    }

    let prompt_ids: Vec<i32> = match &req.prompt {
        CompPrompt::Text(s) => {
            let mut ids = vec![TEKKEN_BOS_ID];
            ids.extend(encode(s));
            ids
        }
        CompPrompt::Tokens(toks) => toks.clone(),
        CompPrompt::TextList(list) => {
            if list.is_empty() {
                return Err("prompt list must not be empty".to_string());
            }
            if list.len() > 1 {
                return Err("multiple prompts in a single request are not supported".to_string());
            }
            let mut ids = vec![TEKKEN_BOS_ID];
            ids.extend(encode(&list[0]));
            ids
        }
    };
    if prompt_ids.is_empty() {
        return Err("prompt must not be empty".to_string());
    }
    if let Some(&bad_id) = prompt_ids
        .iter()
        .find(|&&id| id < 0 || (id as usize) >= vocab_size)
    {
        return Err(format!(
            "prompt token ID {} is out of range (valid: 0..{})",
            bad_id, vocab_size
        ));
    }
    Ok(prompt_ids)
}

async fn handle_completions(
    State(st): State<Arc<NemoAppState>>,
    Json(req): Json<CompReq>,
) -> impl IntoResponse {
    let prompt_ids = match validate_comp_req(&req, st.vocab_size, |s| {
        st.tokenizer.encode_ordinary(s)
    }) {
        Ok(ids) => ids,
        Err(msg) => return (StatusCode::BAD_REQUEST, msg).into_response(),
    };
    let cmpl_id = format!("cmpl-{}", uuid::Uuid::new_v4());

    if req.echo && req.logprobs.is_some() {
        let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<NemoEvent>();
        let job = NemoJob {
            id: cmpl_id.clone(),
            api: "completions",
            prompt_ids: prompt_ids.clone(),
            images: Vec::new(),
            max_new: 0,
            temperature: 0.0,
            top_p: 1.0,
            ignore_eos: false,
            eval_prompt_logprobs: true,
            tx: ev_tx,
        };
        if st.job_tx.send(job).is_err() {
            return (StatusCode::SERVICE_UNAVAILABLE, "scheduler unavailable").into_response();
        }
        let lps = match ev_rx.recv().await {
            Some(NemoEvent::PromptLogprobs(v)) => v,
            Some(NemoEvent::Error(e)) => return (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
            _ => return (StatusCode::INTERNAL_SERVER_ERROR, "prompt logprobs aborted").into_response(),
        };
        let tokens_str: Vec<String> = prompt_ids
            .iter()
            .map(|&id| st.tokenizer.decode(&[id], false))
            .collect();
        let echo_text: String = match &req.prompt {
            CompPrompt::Text(s) => s.clone(),
            CompPrompt::TextList(list) => list[0].clone(),
            CompPrompt::Tokens(_) => st.tokenizer.decode(&prompt_ids, false),
        };
        let body = serde_json::json!({
            "id": cmpl_id,
            "object": "text_completion",
            "model": req.model.unwrap_or_else(|| st.model_name.clone()),
            "choices": [{
                "index": 0,
                "text": echo_text,
                "finish_reason": "length",
                "logprobs": {
                    "tokens": tokens_str,
                    "token_logprobs": lps,
                }
            }],
            "usage": {
                "prompt_tokens": prompt_ids.len(),
                "completion_tokens": 0,
                "total_tokens": prompt_ids.len(),
            }
        });
        return (StatusCode::OK, Json(body)).into_response();
    }

    let max_new = clamp_max_tokens(req.max_tokens);
    let (temperature, top_p) = crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p);
    let model_id = req.model.unwrap_or_else(|| st.model_name.clone());
    let prompt_len = prompt_ids.len();
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<NemoEvent>();
    let job = NemoJob {
        id: cmpl_id.clone(),
        api: "completions",
        prompt_ids,
        images: Vec::new(),
        max_new,
        temperature,
        top_p,
        ignore_eos: false,
        eval_prompt_logprobs: false,
        tx: ev_tx,
    };
    if st.job_tx.send(job).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, "scheduler unavailable").into_response();
    }

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        let st_bg = st.clone();
        let id_bg = cmpl_id.clone();
        let model_bg = model_id.clone();
        tokio::spawn(async move {
            let mut utf8 = Utf8Stream::default();
            let mut comp_toks = 0usize;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    NemoEvent::Token(tok) => {
                        comp_toks += 1;
                        let piece = utf8.push(st_bg.tokenizer.decode_token_bytes(tok, true));
                        if !piece.is_empty() {
                            let chunk = serde_json::json!({
                                "id": id_bg,
                                "object": "text_completion",
                                "model": model_bg,
                                "choices": [{
                                    "index": 0,
                                    "text": piece,
                                    "finish_reason": serde_json::Value::Null,
                                }],
                            });
                            if tx.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                                break;
                            }
                        }
                    }
                    NemoEvent::PromptLogprobs(_) => {}
                    NemoEvent::Done { cached_tokens, finish_reason, .. } => {
                        let tail = utf8.flush();
                        let chunk = serde_json::json!({
                            "id": id_bg,
                            "object": "text_completion",
                            "model": model_bg,
                            "choices": [{
                                "index": 0,
                                "text": tail,
                                "finish_reason": finish_reason,
                            }],
                            "usage": {
                                "prompt_tokens": prompt_len,
                                "completion_tokens": comp_toks,
                                "total_tokens": prompt_len + comp_toks,
                                "prompt_tokens_details": {
                                    "cached_tokens": cached_tokens,
                                },
                            },
                        });
                        let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                        break;
                    }
                    NemoEvent::Error(msg) => {
                        let err_chunk = serde_json::json!({
                            "error": { "message": msg, "type": "server_error" }
                        });
                        let _ = tx.send(Ok(Event::default().data(err_chunk.to_string()))).await;
                        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                        break;
                    }
                }
            }
        });
        return Sse::new(ReceiverStream::new(rx)).into_response();
    }

    let mut gen_ids = Vec::new();
    let mut finish_reason = "stop";
    let mut cached_tokens = 0usize;
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            NemoEvent::Token(tok) => gen_ids.push(tok),
            NemoEvent::PromptLogprobs(_) => {}
            NemoEvent::Done { finish_reason: fr, cached_tokens: ct, .. } => {
                finish_reason = fr;
                cached_tokens = ct;
                break;
            }
            NemoEvent::Error(msg) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response();
            }
        }
    }

    let text = st.tokenizer.decode(&gen_ids, true);
    let body = serde_json::json!({
        "id": cmpl_id,
        "object": "text_completion",
        "model": model_id,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": gen_ids.len(),
            "total_tokens": prompt_len + gen_ids.len(),
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens,
            },
        }
    });
    (StatusCode::OK, Json(body)).into_response()
}

#[derive(Deserialize)]
struct NemoTokenizeReq {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    add_special_tokens: Option<bool>,
}

async fn handle_tokenize(
    State(st): State<Arc<NemoAppState>>,
    Json(req): Json<NemoTokenizeReq>,
) -> impl IntoResponse {
    let text = req.prompt.or(req.content).unwrap_or_default();
    let mut tokens = Vec::new();
    if req.add_special_tokens.unwrap_or(false) {
        tokens.push(TEKKEN_BOS_ID);
    }
    tokens.extend(st.tokenizer.encode_ordinary(&text));
    let count = tokens.len();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "tokens": tokens,
            "count": count,
        })),
    )
}

async fn handle_health(State(st): State<Arc<NemoAppState>>) -> impl IntoResponse {
    if let Some(code) = crate::cuda::fatal_gpu_error_code() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"status": "unhealthy", "reason": format!("fatal_cuda_error({})", code)})),
        )
            .into_response();
    }
    Json(serde_json::json!({"status": "ok", "model": st.model_name})).into_response()
}

pub fn build_nemo_router(state: Arc<NemoAppState>) -> Router {
    Router::new()
        .route("/v1/models", get(handle_models))
        .route("/v1/telemetry", get(handle_telemetry))
        .route("/health", get(handle_health))
        .route("/v1/chat/completions", post(handle_chat))
        .route("/v1/completions", post(handle_completions))
        .route("/tokenize", post(handle_tokenize))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

/// Quick smoke-test: loads NemoChonk, runs greedy 32-token generation, checks finite logits.
/// Teacher-forced NLL through the decode path (`forward_batched_slots`, 4 tokens per step), which the
/// prompt-logprob endpoint never exercises. `text` is scored at a short and a long context, with the
/// reference decode kernels (run twice, as the noise floor) and with the default ones.
fn run_decode_nll(inner: &mut NemoServerInner, tok: &TekkenTokenizer, text: &str) -> Result<()> {
    use crate::arch::nemochonk::NemoSessionCache;
    const STEP: usize = 4;
    let mut ids = vec![TEKKEN_BOS_ID];
    ids.extend(tok.encode_ordinary(text));
    let n_eval = 2000usize;
    if ids.len() < 4 * n_eval { anyhow::bail!("NEMO_DECODE_NLL: need at least {} tokens, got {}", 4 * n_eval, ids.len()); }
    let long_start = ids.len() - n_eval - 1;
    let vocab = inner.model.weights.config.vocab_size as i32;
    for start in [256usize, long_start] {
        let mut c = NemoSessionCache::alloc(&inner.model.weights.config, start + n_eval + 64, inner.cache.kv_fp8)?;
        for chunk in ids[..start].chunks(8192) {
            inner.model.forward_chunk(&inner.cublas, &mut c, &inner.ws, chunk, false)?;
        }
        let snap = c.snapshot()?;
        let mut reference: Vec<f32> = Vec::new();
        for (name, on) in [("reference", "0"), ("reference repeat", "0"), ("default", "1")] {
            std::env::set_var("NEMO_DSA_SPLIT", on);
            std::env::set_var("NEMO_DECODE_FORK", on);
            inner.ws.decode_graphs.borrow_mut().clear();
            c.restore(&snap)?;
            let mut lps: Vec<f32> = Vec::with_capacity(n_eval);
            for i in (start..start + n_eval).step_by(STEP) {
                inner.model.forward_batched_slots(&inner.cublas, &mut [&mut c], &inner.ws, STEP, &ids[i..i + STEP], false)?;
                inner.cublas.linear_weight_full_nt(
                    STEP as i32, &inner.model.weights.output, inner.ws.verify_hidden.as_ptr(),
                    inner.ws.logits.as_mut_ptr(), true, &inner.ws.dequant_scratch,
                )?;
                inner.ws.d_token_ids.copy_from_host(unsafe {
                    std::slice::from_raw_parts(ids[i + 1..].as_ptr() as *const u8, STEP * 4)
                })?;
                unsafe {
                    crate::cuda::launch_logprob_targets_f32(
                        inner.ws.logits.as_f32_ptr(), inner.ws.d_token_ids.as_i32_ptr(),
                        inner.ws.argmax_out.as_mut_f32_ptr(), STEP as i32, vocab,
                    );
                }
                let mut lp = [0f32; STEP];
                inner.ws.argmax_out.copy_to_host_slice(&mut lp)?;
                lps.extend_from_slice(&lp);
            }
            let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
            if reference.is_empty() { reference = lps.clone(); }
            let diff: Vec<f32> = lps.iter().zip(&reference).map(|(a, b)| a - b).collect();
            println!(
                "DECODE_NLL ctx={:6}..{:6} {:17} nll={:.6} delta={:+.6} mean|dlogp|={:.6} max|dlogp|={:.4} non_finite={}",
                start, start + n_eval, name, -mean(&lps), -mean(&diff),
                diff.iter().map(|x| x.abs() as f64).sum::<f64>() / diff.len() as f64,
                diff.iter().fold(0f32, |m, x| m.max(x.abs())), lps.iter().filter(|x| !x.is_finite()).count(),
            );
        }
        std::env::remove_var("NEMO_DSA_SPLIT");
        std::env::remove_var("NEMO_DECODE_FORK");
        inner.ws.decode_graphs.borrow_mut().clear();
    }
    Ok(())
}

pub fn run_nemo_selftest(inner: &mut NemoServerInner, tok: &TekkenTokenizer, mtp_k: usize) -> Result<()> {
    if let Ok(path) = std::env::var("NEMO_DECODE_NLL") {
        return run_decode_nll(inner, tok, &std::fs::read_to_string(&path)?);
    }
    if std::env::var("NEMO_PROFILE_DECODE").as_deref() == Ok("1") {
        use crate::arch::nemochonk::NemoSessionCache;
        // FNV-1a over the final hidden states: equal hashes across runs = bitwise equal decode.
        let fnv = |v: &[i32]| v.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u32 as u64).wrapping_mul(0x100000001b3));
        let cfg = &inner.model.weights.config;
        let kv_fp8 = inner.cache.kv_fp8;
        let diverse_prompts = [
            "Write a Python implementation of a lock-free ring buffer with atomic head and tail pointers.",
            "Explain the geology of hydrothermal vents along the Mid-Atlantic Ridge and their ecosystems.",
            "In Rust, compare Pin<Box<T>> and Unpin when implementing self-referential async futures.",
            "Summarize the orbital mechanics of Lagrange points L1 through L5 in the Sun-Earth system.",
            "Implement a Go worker pool with graceful shutdown, context cancellation, and bounded retries.",
            "Describe how Kalman filters fuse IMU accelerometer and gyroscope measurements in robotics.",
            "Write a SQL query using window functions to compute 7-day rolling revenue retention by cohort.",
            "Explain the chemistry of lithium-iron-phosphate cathodes compared to NMC811 cells.",
        ];
        let mut slots: Vec<NemoSessionCache> = Vec::with_capacity(8);
        for p in &diverse_prompts {
            let mut c = NemoSessionCache::alloc(cfg, 4096, kv_fp8)?;
            let mut ids = vec![TEKKEN_BOS_ID];
            ids.extend(tok.encode_ordinary(p));
            inner.model.forward_chunk(&inner.cublas, &mut c, &inner.ws, &ids, false)?;
            slots.push(c);
        }
        cuda::sync()?;
        let mut cases: Vec<(usize, usize, usize)> = vec![
            (1, 1, 20),
            (1, 3, 15),
            (1, 4, 15),
            (1, 5, 15),
            (1, 6, 15),
            (1, 8, 15),
        ];
        if NEMO_MAX_VERIFY_T >= 16 {
            cases.push((1, 16, 10));
        }
        cases.extend_from_slice(&[(4, 1, 15), (8, 1, 15), (4, 3, 10), (8, 3, 10)]);
        for &(b, step_t, steps) in &cases {
            for s in slots.iter_mut().take(b) { s.seq_len = 64; }
            let toks: Vec<i32> = (0..(b * step_t)).map(|i| 1050 + (i as i32) * 373).collect();
            for _ in 0..3 {
                let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                let _ = inner.model.forward_batched_slots(&inner.cublas, &mut refs, &inner.ws, step_t, &toks, step_t > 1)?;
            }
            cuda::sync()?;
            let t0 = Instant::now();
            for _ in 0..steps {
                let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                let _ = inner.model.forward_batched_slots(&inner.cublas, &mut refs, &inner.ws, step_t, &toks, step_t > 1)?;
            }
            cuda::sync()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
            let mut hid = vec![0i32; b * step_t * cfg.dim / 2];
            inner.ws.verify_hidden.copy_to_host_slice(&mut hid)?;
            println!(
                "DIVERSE_DECODE B={} step_t={:2} T={:2} | {:6.2} ms/step | hidden={:016x}",
                b, step_t, b * step_t, ms, fnv(&hid)
            );
        }
        // Past `dsa.topk` tokens the DSA indexer + top-k path is active.
        for ctx in [2600usize, 32000, 128000] {
            let mut c = NemoSessionCache::alloc(cfg, ctx + 64, kv_fp8)?;
            let ids: Vec<i32> = (0..ctx as i32).map(|i| 1050 + (i % 60000 * 373) % 60000).collect();
            for chunk in ids.chunks(8192) {
                inner.model.forward_chunk(&inner.cublas, &mut c, &inner.ws, chunk, false)?;
            }
            for step_t in [1usize, 3, 8] {
                c.seq_len = ctx;
                let toks: Vec<i32> = (0..step_t).map(|i| 1050 + (i as i32) * 373).collect();
                let mut t0 = Instant::now();
                for i in 0..18 {
                    if i == 3 { cuda::sync()?; t0 = Instant::now(); }
                    let _ = inner.model.forward_batched_slots(&inner.cublas, &mut [&mut c], &inner.ws, step_t, &toks, step_t > 1)?;
                }
                cuda::sync()?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / 15.0;
                let mut hid = vec![0i32; step_t * cfg.dim / 2];
                inner.ws.verify_hidden.copy_to_host_slice(&mut hid)?;
                println!("DIVERSE_DECODE ctx={:6} step_t={:2} | {:6.2} ms/step | hidden={:016x}", ctx, step_t, ms, fnv(&hid));
            }
        }
        if inner.model.weights.mtp.is_some() {
            for &(b, k, steps) in &[(1usize, 2usize, 20usize), (1, 3, 20), (1, 5, 15), (4, 2, 15), (8, 2, 15)] {
                for s in slots.iter_mut().take(b) { s.seq_len = 64; s.mtp_seq_len = 64; }
                let start_toks: Vec<i32> = (0..b).map(|i| 1050 + (i as i32) * 373).collect();
                for _ in 0..3 {
                    let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                    let _ = inner.model.draft_mtp_batched(&inner.cublas, &mut refs, &inner.ws, &start_toks, k)?;
                }
                cuda::sync()?;
                let t0 = Instant::now();
                for _ in 0..steps {
                    let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                    let _ = inner.model.draft_mtp_batched(&inner.cublas, &mut refs, &inner.ws, &start_toks, k)?;
                }
                cuda::sync()?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
                println!(
                    "DIVERSE_DRAFT  B={} k={}       | {:6.2} ms/step",
                    b, k, ms
                );
            }
        }
        return Ok(());
    }
    if std::env::var("NEMO_BENCH_SUITE").as_deref() == Ok("1") {
        use crate::arch::nemochonk::NemoSessionCache;
        let sample = tok.encode_ordinary("The quick brown fox jumps over the lazy dog in Paris. ");
        let make_ids = |n: usize| -> Vec<i32> {
            let mut ids = Vec::with_capacity(n);
            ids.push(TEKKEN_BOS_ID);
            while ids.len() < n {
                ids.extend_from_slice(&sample);
            }
            ids.truncate(n);
            ids
        };
        // Warmup
        let w_ids = make_ids(16);
        inner.cache.reset()?;
        inner.model.forward_chunk(&inner.cublas, &mut inner.cache, &inner.ws, &w_ids, true)?;
        cuda::sync()?;

        // 1. Prefill benchmarks
        let mut pf_4096_tok = 0i32;
        let mut pf_cases: Vec<(usize, usize)> = vec![(64, 3), (128, 3), (512, 2), (4096, 1), (8192, 1)];
        if inner.cache.max_ctx >= 16384 {
            pf_cases.push((16384, 1));
        }
        for &(n_tok, reps) in &pf_cases {
            let ids = make_ids(n_tok);
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                inner.cache.reset()?;
                cuda::sync()?;
                let t0 = Instant::now();
                let chunk_sz = inner.ws.max_t;
                let mut off = 0usize;
                while off < n_tok {
                    let end = (off + chunk_sz).min(n_tok);
                    inner.model.forward_chunk(&inner.cublas, &mut inner.cache, &inner.ws, &ids[off..end], end == n_tok)?;
                    off = end;
                }
                cuda::sync()?;
                times.push(t0.elapsed().as_secs_f64());
                if n_tok == 4096 {
                    pf_4096_tok = inner.model.argmax_last(&inner.ws)?;
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let dt = times[times.len() / 2];
            println!(
                "BENCH_PREFILL T={:5} | {:8.2} ms | {:8.1} tok/s",
                n_tok,
                dt * 1000.0,
                n_tok as f64 / dt
            );
        }
        println!("CHECK_PREFILL_4096_ARGMAX={}", pf_4096_tok);

        // 2. Batched CUDA-graphed decode benchmarks (production path!)
        let cfg = &inner.model.weights.config;
        let kv_fp8 = inner.cache.kv_fp8;
        let mut slots: Vec<NemoSessionCache> = Vec::with_capacity(10);
        for _ in 0..10 {
            let mut c = NemoSessionCache::alloc(cfg, 4096, kv_fp8)?;
            // Seed each slot with 64 tokens so KV/GDP states are realistic
            let seed = make_ids(64);
            inner.model.forward_chunk(&inner.cublas, &mut c, &inner.ws, &seed, false)?;
            slots.push(c);
        }
        cuda::sync()?;

        // Plain batched decode: B=1, B=8, B=10 (step_t=1)
        for &(b, steps) in &[(1usize, 40usize), (8, 30), (10, 30)] {
            for s in slots.iter_mut().take(b) { s.seq_len = 64; }
            let toks = vec![1000i32; b];
            for _ in 0..4 {
                let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                let _ = inner.model.forward_batched_slots(&inner.cublas, &mut refs, &inner.ws, 1, &toks, false)?;
            }
            cuda::sync()?;
            let t0 = Instant::now();
            for _ in 0..steps {
                let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                let _ = inner.model.forward_batched_slots(&inner.cublas, &mut refs, &inner.ws, 1, &toks, false)?;
            }
            cuda::sync()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
            println!(
                "BENCH_DECODE_PLAIN B={:2} | {:6.2} ms/step | {:6.1} agg tok/s",
                b, ms, (b as f64) * 1000.0 / ms
            );
        }

        // MTP-2 batched decode: B=1, B=4, B=8 (draft k=2 + verify step_t=3)
        if inner.model.weights.mtp.is_some() {
            for &(b, steps) in &[(1usize, 30usize), (4, 25), (8, 20)] {
                for s in slots.iter_mut().take(b) { s.seq_len = 64; s.mtp_seq_len = 64; }
                let start_toks = vec![1000i32; b];
                let flat_toks = vec![1000i32; b * 3];
                for _ in 0..4 {
                    let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                    let _ = inner.model.draft_mtp_batched(&inner.cublas, &mut refs, &inner.ws, &start_toks, 2)?;
                    let _ = inner.model.forward_batched_slots(&inner.cublas, &mut refs, &inner.ws, 3, &flat_toks, true)?;
                }
                cuda::sync()?;
                let mut draft_s = 0.0f64;
                let mut verify_s = 0.0f64;
                for _ in 0..steps {
                    let mut refs: Vec<&mut NemoSessionCache> = slots.iter_mut().take(b).collect();
                    let td = Instant::now();
                    let _ = inner.model.draft_mtp_batched(&inner.cublas, &mut refs, &inner.ws, &start_toks, 2)?;
                    cuda::sync()?;
                    draft_s += td.elapsed().as_secs_f64();
                    let tv = Instant::now();
                    let _ = inner.model.forward_batched_slots(&inner.cublas, &mut refs, &inner.ws, 3, &flat_toks, true)?;
                    cuda::sync()?;
                    verify_s += tv.elapsed().as_secs_f64();
                }
                let d_ms = draft_s * 1000.0 / steps as f64;
                let v_ms = verify_s * 1000.0 / steps as f64;
                println!(
                    "BENCH_DECODE_MTP2  B={:2} | draft={:5.2}ms verify={:6.2}ms total={:6.2}ms/step",
                    b, d_ms, v_ms, d_ms + v_ms
                );
            }
        }
        drop(slots);

        // 3. Exact greedy parity check: mtp=0 vs mtp=2
        let prompt = "The capital of France is";
        let mut ids = vec![TEKKEN_BOS_ID];
        ids.extend(tok.encode_ordinary(prompt));
        let (gen0, _, _, _) = generate_greedy(inner, &ids, 32, 0)?;
        let (gen2, _, _, avg_acc) = generate_greedy(inner, &ids, 32, mtp_k)?;
        let match_ok = gen0 == gen2;
        println!("CHECK_GREEDY_MTP0_IDS={:?}", gen0);
        println!("CHECK_GREEDY_MTP2_MATCH={} mtp_avg={:.2}", match_ok, avg_acc);
        println!("CHECK_GREEDY_TEXT={}", tok.decode(&gen0, false));
        if !match_ok {
            anyhow::bail!("Greedy parity mismatch between mtp=0 and mtp={}: {:?} vs {:?}", mtp_k, gen0, gen2);
        }

        // 4. Batched prefill (`forward_chunks_batched`) exact greedy parity vs sequential `forward_chunk`
        // Covers mixed lengths >= 32 (so `launch_nemo_gdp_prefill_wy` runs on slot 0 and would clobber
        // `ws.dequant_scratch` if `rs_base` wasn't consumed across all slots first!).
        {
            let p_texts = [
                "Explain the geology of hydrothermal vents along the Mid-Atlantic Ridge and their ecosystems. ".repeat(5),
                "Write a Python implementation of a lock-free ring buffer with atomic head and tail pointers. ".repeat(7),
                "In Rust, compare Pin<Box<T>> and Unpin when implementing self-referential async futures. ".repeat(9),
            ];
            let p_ids: Vec<Vec<i32>> = p_texts
                .iter()
                .map(|t| {
                    let mut v = vec![TEKKEN_BOS_ID];
                    v.extend(tok.encode_ordinary(t));
                    v
                })
                .collect();
            let vocab = inner.model.weights.config.vocab_size;
            let mut seq_argmax = Vec::with_capacity(p_ids.len());
            let mut seq_logits: Vec<Vec<f32>> = Vec::with_capacity(p_ids.len());
            for ids in &p_ids {
                inner.cache.reset()?;
                inner.model.forward_chunk(&inner.cublas, &mut inner.cache, &inner.ws, ids, true)?;
                seq_argmax.push(inner.model.argmax_last(&inner.ws)?);
                let mut lv = vec![0.0f32; vocab];
                inner.ws.logits.copy_to_host_slice(&mut lv)?;
                seq_logits.push(lv);
            }
            let cfg = &inner.model.weights.config;
            let mut b_caches: Vec<NemoSessionCache> = (0..p_ids.len())
                .map(|_| NemoSessionCache::alloc(cfg, 4096, kv_fp8))
                .collect::<Result<Vec<_>>>()?;
            let mut refs: Vec<&mut NemoSessionCache> = b_caches.iter_mut().collect();
            let slices: Vec<&[i32]> = p_ids.iter().map(|v| v.as_slice()).collect();
            let compute = vec![true; p_ids.len()];
            let batch_out = inner.model.forward_chunks_batched(&inner.cublas, &mut refs, &inner.ws, &slices, &compute)?;
            let batch_argmax: Vec<i32> = batch_out.into_iter().map(|o| o.unwrap().0).collect();
            let mut batch_logits_all = vec![0.0f32; p_ids.len() * vocab];
            inner.ws.logits.copy_to_host_slice(&mut batch_logits_all)?;
            let mut min_cos = 1.0f64;
            for b in 0..p_ids.len() {
                let sl = &seq_logits[b];
                let bl = &batch_logits_all[b * vocab..(b + 1) * vocab];
                let (mut dot, mut ns, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                let (mut top1, mut top2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for i in 0..vocab {
                    let s = sl[i] as f64;
                    let bv = bl[i] as f64;
                    dot += s * bv;
                    ns += s * s;
                    nb += bv * bv;
                    if sl[i] > top1 {
                        top2 = top1;
                        top1 = sl[i];
                    } else if sl[i] > top2 {
                        top2 = sl[i];
                    }
                }
                let cos = dot / (ns.sqrt() * nb.sqrt() + 1e-30);
                if cos < min_cos { min_cos = cos; }
                let diff_at_seq = (sl[seq_argmax[b] as usize] - bl[seq_argmax[b] as usize]).abs();
                println!(
                    "CHECK_BATCHED_PREFILL_SLOT[{}] len={} seq={} batch={} cos={:.6} top2_margin={:.4} diff_at_seq={:.4}",
                    b, p_ids[b].len(), seq_argmax[b], batch_argmax[b], cos, top1 - top2, diff_at_seq
                );
            }
            let bp_ok = seq_argmax == batch_argmax;
            println!(
                "CHECK_BATCHED_PREFILL_PARITY={} min_cos={:.6} seq={:?} batch={:?}",
                bp_ok, min_cos, seq_argmax, batch_argmax
            );
            if !bp_ok && min_cos < 0.999 {
                anyhow::bail!(
                    "Batched prefill parity mismatch: min_cos={:.6} seq={:?} batch={:?}",
                    min_cos,
                    seq_argmax,
                    batch_argmax
                );
            }
        }
        return Ok(());
    }
    if let Ok(n_str) = std::env::var("NEMO_BENCH_PREFILL") {
        if let Ok(n_tok) = n_str.parse::<usize>() {
            if n_tok > 0 {
                inner.cache.reset()?;
                let mut ids = Vec::with_capacity(n_tok);
                ids.push(TEKKEN_BOS_ID);
                let sample = tok.encode_ordinary("The quick brown fox jumps over the lazy dog in Paris. ");
                while ids.len() < n_tok {
                    ids.extend_from_slice(&sample);
                }
                ids.truncate(n_tok);
                cuda::sync()?;
                let t0 = Instant::now();
                let chunk_sz = inner.ws.max_t;
                let mut off = 0usize;
                while off < n_tok {
                    let end = (off + chunk_sz).min(n_tok);
                    inner.model.forward_chunk(&inner.cublas, &mut inner.cache, &inner.ws, &ids[off..end], end == n_tok)?;
                    off = end;
                }
                cuda::sync()?;
                let dt = t0.elapsed().as_secs_f64();
                println!(
                    "NemoChonk prefill bench: {} tok in {:.3}s ({:.1} tok/s)",
                    n_tok, dt, n_tok as f64 / dt
                );
            }
        }
    }
    let prompt = "The capital of France is";
    let mut ids = vec![TEKKEN_BOS_ID];
    ids.extend(tok.encode_ordinary(prompt));
    let (gen_ids, prefill_s, decode_s, avg_accept) = generate_greedy(inner, &ids, 32, mtp_k)?;
    cuda::sync()?;
    let out_text = tok.decode(&gen_ids, false);
    let tps = if decode_s > 0.0 {
        gen_ids.len() as f64 / decode_s
    } else {
        0.0
    };
    println!(
        "NemoChonk selftest PASSED: prefill {} tok in {:.2}s, decode {} tok in {:.2}s ({:.1} tok/s, mtp_avg={:.2} tok/step)",
        ids.len(),
        prefill_s,
        gen_ids.len(),
        decode_s,
        tps,
        avg_accept
    );
    println!("Prompt: {}", prompt);
    println!("Output: {}", out_text);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen_defaults::test_support::lock_global_state;

    struct EnvGuard(Vec<(&'static str, Option<String>)>);
    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            let mut prev = Vec::with_capacity(vars.len());
            for &(k, v) in vars {
                prev.push((k, std::env::var(k).ok()));
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
            Self(prev)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, v) in self.0.drain(..) {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    #[test]
    fn resolve_nemo_mtp_k_precedence_and_clamping() {
        let _lock = lock_global_state();
        let _env = EnvGuard::set(&[("NEMO_NO_MTP", None), ("NEMO_MTP_K", None)]);

        // No MTP weights in checkpoint always returns 0
        assert_eq!(resolve_nemo_mtp_k(Some(3), false), 0);
        assert_eq!(resolve_nemo_mtp_k(None, false), 0);

        // Default when omitted is 2
        assert_eq!(resolve_nemo_mtp_k(None, true), 2);
        // CLI override and clamping to <= 3
        assert_eq!(resolve_nemo_mtp_k(Some(0), true), 0);
        assert_eq!(resolve_nemo_mtp_k(Some(1), true), 1);
        assert_eq!(resolve_nemo_mtp_k(Some(3), true), 3);
        assert_eq!(resolve_nemo_mtp_k(Some(9), true), 3);

        // Legacy NEMO_MTP_K overrides CLI
        {
            let _e = EnvGuard::set(&[("NEMO_MTP_K", Some("1"))]);
            assert_eq!(resolve_nemo_mtp_k(Some(3), true), 1);
        }
        {
            let _e = EnvGuard::set(&[("NEMO_MTP_K", Some("99"))]);
            assert_eq!(resolve_nemo_mtp_k(Some(0), true), 3);
        }
        // NEMO_NO_MTP=1 overrides everything
        {
            let _e = EnvGuard::set(&[("NEMO_NO_MTP", Some("1")), ("NEMO_MTP_K", Some("3"))]);
            assert_eq!(resolve_nemo_mtp_k(Some(3), true), 0);
        }
    }

    #[test]
    fn nemo_mtp_label_formats_standard_and_depths() {
        assert_eq!(nemo_mtp_label(0), "Standard");
        assert_eq!(nemo_mtp_label(1), "MTP-1");
        assert_eq!(nemo_mtp_label(2), "MTP-2");
        assert_eq!(nemo_mtp_label(3), "MTP-3");
    }

    #[test]
    fn clamp_max_tokens_enforces_min_and_env_cap() {
        let _lock = lock_global_state();
        let _env = EnvGuard::set(&[("NEMO_MAX_TOKENS_CAP", None)]);
        assert_eq!(clamp_max_tokens(0), 1);
        assert_eq!(clamp_max_tokens(4096), 4096);

        {
            let _e = EnvGuard::set(&[("NEMO_MAX_TOKENS_CAP", Some("1024"))]);
            assert_eq!(clamp_max_tokens(4096), 1024);
            assert_eq!(clamp_max_tokens(512), 512);
            assert_eq!(clamp_max_tokens(0), 1);
        }
        // Zero cap is ignored
        {
            let _e = EnvGuard::set(&[("NEMO_MAX_TOKENS_CAP", Some("0"))]);
            assert_eq!(clamp_max_tokens(4096), 4096);
        }
    }

    #[test]
    fn chat_and_comp_req_deserialize_with_gen_defaults() {
        let _lock = lock_global_state();
        crate::gen_defaults::init(0.3, 0.85, 2048);

        let chat: ChatReq = serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        assert_eq!(chat.max_tokens, 2048);
        assert_eq!(chat.max_completion_tokens, None);
        assert_eq!(chat.temperature, None);
        assert_eq!(chat.top_p, None);
        assert_eq!(crate::gen_defaults::sanitize_sampling(chat.temperature, chat.top_p), (0.3, 0.85));

        let chat_override: ChatReq = serde_json::from_str(
            r#"{"messages":[],"temperature":0.0,"top_p":0.5,"max_completion_tokens":128}"#,
        )
        .unwrap();
        assert_eq!(chat_override.max_completion_tokens, Some(128));
        assert_eq!(
            crate::gen_defaults::sanitize_sampling(chat_override.temperature, chat_override.top_p),
            (0.0, 0.5)
        );

        let comp: CompReq = serde_json::from_str(r#"{"prompt":"hello"}"#).unwrap();
        assert_eq!(comp.max_tokens, 2048);
        assert_eq!(comp.temperature, None);
        assert_eq!(comp.top_p, None);
        assert!(matches!(comp.prompt, CompPrompt::Text(ref s) if s == "hello"));

        let comp_toks: CompReq = serde_json::from_str(r#"{"prompt":[1,2,3],"stream":true}"#).unwrap();
        assert!(comp_toks.stream);
        assert!(matches!(comp_toks.prompt, CompPrompt::Tokens(ref v) if v == &[1, 2, 3]));

        crate::gen_defaults::init(
            crate::gen_defaults::DEFAULT_TEMPERATURE,
            crate::gen_defaults::DEFAULT_TOP_P,
            crate::gen_defaults::DEFAULT_MAX_TOKENS,
        );
    }

    #[test]
    fn msg_text_extracts_string_and_array_parts() {
        assert_eq!(msg_text(&serde_json::json!("hello")), "hello");
        assert_eq!(
            msg_text(&serde_json::json!([
                {"type": "text", "text": "part1 "},
                {"type": "image_url", "url": "x"},
                {"type": "text", "text": "part2"}
            ])),
            "part1 part2"
        );
        assert_eq!(msg_text(&serde_json::json!(null)), "");
    }

    #[test]
    fn comp_req_validation_rejects_bad_tokens_multi_prompt_and_option_combos() {
        let dummy_enc = |_s: &str| vec![42];

        // Out-of-range token IDs (negative and >= vocab_size)
        let neg: CompReq = serde_json::from_str(r#"{"prompt":[-1]}"#).unwrap();
        assert!(validate_comp_req(&neg, 100, dummy_enc).unwrap_err().contains("out of range"));

        let oob: CompReq = serde_json::from_str(r#"{"prompt":[1,100]}"#).unwrap();
        assert!(validate_comp_req(&oob, 100, dummy_enc).unwrap_err().contains("out of range"));

        // Empty token list
        let empty_toks: CompReq = serde_json::from_str(r#"{"prompt":[]}"#).unwrap();
        assert!(validate_comp_req(&empty_toks, 100, dummy_enc).is_err());

        // Multi-prompt list
        let multi: CompReq = serde_json::from_str(r#"{"prompt":["a","b"]}"#).unwrap();
        assert!(validate_comp_req(&multi, 100, dummy_enc).unwrap_err().contains("multiple prompts"));

        // stream + echo / logprobs, and logprobs without echo
        let stream_echo: CompReq = serde_json::from_str(r#"{"prompt":"hi","stream":true,"echo":true}"#).unwrap();
        assert!(validate_comp_req(&stream_echo, 100, dummy_enc).unwrap_err().contains("stream=true"));

        let stream_lp: CompReq = serde_json::from_str(r#"{"prompt":"hi","stream":true,"logprobs":1}"#).unwrap();
        assert!(validate_comp_req(&stream_lp, 100, dummy_enc).unwrap_err().contains("stream=true"));

        let lp_no_echo: CompReq = serde_json::from_str(r#"{"prompt":"hi","logprobs":1}"#).unwrap();
        assert!(validate_comp_req(&lp_no_echo, 100, dummy_enc).unwrap_err().contains("echo=true"));

        // Valid requests pass
        let ok_toks: CompReq = serde_json::from_str(r#"{"prompt":[0,99]}"#).unwrap();
        assert_eq!(validate_comp_req(&ok_toks, 100, dummy_enc).unwrap(), vec![0, 99]);

        let ok_list: CompReq = serde_json::from_str(r#"{"prompt":["hello"]}"#).unwrap();
        assert_eq!(validate_comp_req(&ok_list, 100, dummy_enc).unwrap(), vec![TEKKEN_BOS_ID, 42]);
    }

    #[test]
    fn snapshot_bytes_scales_with_kv_dtype() {
        let fp8 = estimate_snapshot_bytes(1024, true);
        let bf16 = estimate_snapshot_bytes(1024, false);
        assert_eq!(fp8, 1024 * 8 * 1024 + 32 * 1024 * 1024);
        assert_eq!(bf16, 1024 * 12 * 1024 + 32 * 1024 * 1024);
        assert!(bf16 > fp8);
    }

    #[test]
    fn tiered_slots_sizing_and_admission_preserve_1m_slots() {
        let primary = 1_048_576usize;
        // <= 4 slots: all uniform 1M
        for id in 0..4 {
            assert_eq!(nemo_slot_max_ctx(id, 4, primary), primary);
        }
        // 8 slots: 0..4 get 1M, 4..8 get 256K
        for id in 0..4 {
            assert_eq!(nemo_slot_max_ctx(id, 8, primary), primary);
        }
        for id in 4..8 {
            assert_eq!(nemo_slot_max_ctx(id, 8, primary), 262_144);
        }

        // Short prompt picks a 256K slot (index 4) first, preserving 1M slots (0..4)
        let mut caps = vec![
            (true, primary), (true, primary), (true, primary), (true, primary),
            (true, 262_144), (true, 262_144), (true, 262_144), (true, 262_144),
        ];
        assert_eq!(pick_best_free_slot(&caps, 8_192, 4096), Some(4));
        // Long prompt (>256K) picks a 1M slot (index 0)
        assert_eq!(pick_best_free_slot(&caps, 300_000, 4096), Some(0));
        // When all 256K slots are busy, short prompt spills cleanly into a 1M slot
        for c in &mut caps[4..8] {
            c.0 = false;
        }
        assert_eq!(pick_best_free_slot(&caps, 8_192, 4096), Some(0));
        // When all 1M slots are busy, >256K prompt returns None while <=256K still fits in 256K slot
        for c in &mut caps[0..4] {
            c.0 = false;
        }
        caps[4].0 = true;
        assert_eq!(pick_best_free_slot(&caps, 300_000, 4096), None);
        assert_eq!(pick_best_free_slot(&caps, 8_192, 4096), Some(4));
    }

    #[test]
    fn contended_prefill_budget_targets_chunk_time() {
        // No measurement yet: smallest chunk
        assert_eq!(contended_prefill_budget(None, None, 0, 8192), 3072);
        // Fast prefill fills the workspace, slow prefill shrinks towards the minimum
        assert_eq!(contended_prefill_budget(Some(7000.0), None, 0, 8192), 8192);
        assert_eq!(contended_prefill_budget(Some(4000.0), None, 0, 8192), 4800);
        assert_eq!(contended_prefill_budget(Some(1000.0), None, 0, 8192), 3072);
        // A new request borrows the latest speed only when it starts shallow
        assert_eq!(contended_prefill_budget(None, Some(5000.0), 0, 8192), 6000);
        assert_eq!(contended_prefill_budget(None, Some(5000.0), 100_000, 8192), 3072);
        // Its own speed wins, and a small workspace is never exceeded
        assert_eq!(contended_prefill_budget(Some(4000.0), Some(7000.0), 0, 8192), 4800);
        assert_eq!(contended_prefill_budget(None, None, 0, 2048), 2048);
    }

    #[test]
    fn uniform_verify_batch_truncates_mismatched_draft_lengths() {
        // Case 1 (suffix len=2 paired with early-stopped MTP len=1): previously produced B=2 step_t=3 tokens=5
        let mut drafts = vec![vec![11, 12], vec![21]];
        let (k, step_t, flat) = build_uniform_verify_batch(&[10, 20], &mut drafts);
        assert_eq!((k, step_t), (1, 2));
        assert_eq!(drafts, vec![vec![11], vec![21]]);
        assert_eq!(flat, vec![10, 11, 20, 21]);
        assert_eq!(flat.len(), 2 * step_t);

        // Case 2 (early-stopped MTP len=1 paired with suffix len=2): previously produced B=2 step_t=2 tokens=5
        let mut drafts = vec![vec![11], vec![21, 22]];
        let (k, step_t, flat) = build_uniform_verify_batch(&[10, 20], &mut drafts);
        assert_eq!((k, step_t), (1, 2));
        assert_eq!(drafts, vec![vec![11], vec![21]]);
        assert_eq!(flat, vec![10, 11, 20, 21]);
        assert_eq!(flat.len(), 2 * step_t);

        // Case 3 (B=3 with distinct draft lengths)
        let mut drafts = vec![vec![11, 12, 13, 14], vec![21, 22], vec![31, 32, 33]];
        let (k, step_t, flat) = build_uniform_verify_batch(&[10, 20, 30], &mut drafts);
        assert_eq!((k, step_t), (2, 3));
        assert_eq!(drafts, vec![vec![11, 12], vec![21, 22], vec![31, 32]]);
        assert_eq!(flat, vec![10, 11, 12, 20, 21, 22, 30, 31, 32]);
        assert_eq!(flat.len(), 3 * step_t);

        // Case 4 (empty draft in one slot degenerates cleanly to step_t=1)
        let mut drafts = vec![vec![11, 12], vec![]];
        let (k, step_t, flat) = build_uniform_verify_batch(&[10, 20], &mut drafts);
        assert_eq!((k, step_t), (0, 1));
        assert_eq!(drafts, vec![Vec::<i32>::new(), Vec::<i32>::new()]);
        assert_eq!(flat, vec![10, 20]);

        // Case 5 (already uniform lengths are preserved)
        let mut drafts = vec![vec![11, 12, 13], vec![21, 22, 23]];
        let (k, step_t, flat) = build_uniform_verify_batch(&[10, 20], &mut drafts);
        assert_eq!((k, step_t), (3, 4));
        assert_eq!(drafts, vec![vec![11, 12, 13], vec![21, 22, 23]]);
        assert_eq!(flat, vec![10, 11, 12, 13, 20, 21, 22, 23]);
    }

}
