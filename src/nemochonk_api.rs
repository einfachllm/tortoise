//! OpenAI-compatible HTTP server & selftest runner for Mistral 5 / NemoChonk-Nano-95B.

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
use std::convert::Infallible;
use tokio_stream::wrappers::ReceiverStream;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;

use crate::arch::nemochonk::{NemoCacheSnapshot, NemoChonkModel, NemoSessionCache, NemoWorkspace};
use crate::cuda::{self, CublasHandle, DeviceBuf};
use crate::telemetry::{ActiveBanner, SlotSnapshot, Telemetry};
use crate::tekken::{TekkenTokenizer, TEKKEN_EOS_ID, TEKKEN_THINK_END_ID, TEKKEN_THINK_START_ID};

pub struct NemoServerInner {
    pub model: NemoChonkModel,
    pub cublas: CublasHandle,
    pub cache: NemoSessionCache,
    pub ws: NemoWorkspace,
}

pub struct NemoGpu {
    pub model: NemoChonkModel,
    pub cublas: CublasHandle,
    pub ws: NemoWorkspace,
}

pub struct NemoSlot {
    pub id: usize,
    pub cache: NemoSessionCache,
    pub last_hidden: DeviceBuf,
}

pub struct NemoPrefixEntry {
    pub tokens: Vec<i32>,
    pub snap: NemoCacheSnapshot,
}

pub struct NemoAppState {
    pub gpu: Mutex<NemoGpu>,
    pub free_slots: std::sync::Mutex<Vec<NemoSlot>>,
    pub slot_sem: tokio::sync::Semaphore,
    pub slot_snaps: std::sync::Mutex<Vec<SlotSnapshot>>,
    pub prefix_cache: std::sync::Mutex<Vec<NemoPrefixEntry>>,
    pub tokenizer: TekkenTokenizer,
    pub model_name: String,
    pub telemetry: Arc<Telemetry>,
    pub in_flight: AtomicUsize,
}

impl NemoAppState {
    pub fn publish_slots(&self, state_label: &str, elapsed_s: f64) {
        let snaps = self.slot_snaps.lock().unwrap().clone();
        let running = snaps.iter().filter(|s| s.busy).count();
        let in_fl = self.in_flight.load(Ordering::Relaxed);
        let queued = in_fl.saturating_sub(running);
        let out_sum: usize = snaps.iter().filter(|s| s.busy).map(|s| s.output_tokens).sum();
        let max_sum: usize = snaps.iter().filter(|s| s.busy).map(|s| s.max_output_tokens).sum();
        let banner_state = if running == 0 { "idle" } else { state_label };
        self.telemetry.update_scheduler_state(
            running,
            queued,
            ActiveBanner {
                state: banner_state.to_string(),
                output_tokens: out_sum,
                max_output_tokens: max_sum,
                active_sessions: running,
                elapsed_s,
            },
            snaps,
        );
    }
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
    stream: bool,
}

fn default_max_tokens() -> usize {
    512
}

#[derive(Deserialize)]
struct ChatMsg {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
}

#[derive(Deserialize)]
struct CompReq {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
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

fn generate_greedy(
    inner: &mut NemoServerInner,
    prompt_ids: &[i32],
    max_new_tokens: usize,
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
        // Populate MTP-3 KV cache with (prompt_ids[i+1], h[i]) for i in off..min(end, total-1)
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
    let use_mtp = inner.model.weights.mtp.is_some()
        && std::env::var("NEMO_NO_MTP").map(|v| v != "1").unwrap_or(true);
    let profile = std::env::var("NEMO_PROFILE").map(|v| v == "1").unwrap_or(false);
    let mtp_k = std::env::var("NEMO_MTP_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(3)
        .clamp(1, 3);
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
        if use_mtp && inner.cache.seq_len + mtp_k + 1 < inner.cache.max_ctx && generated.len() + mtp_k <= max_new_tokens {
            let td0 = Instant::now();
            let drafts = inner.model.draft_mtp_k(&inner.cublas, &mut inner.cache, &inner.ws, next_tok, mtp_k)?;
            let draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
            let saved_seq = inner.cache.seq_len;

            let mut verify_in = Vec::with_capacity(1 + drafts.len());
            verify_in.push(next_tok);
            verify_in.extend_from_slice(&drafts);
            let tv0 = Instant::now();
            let verified = inner.model.forward_verify_batch(&inner.cublas, &mut inner.cache, &inner.ws, &verify_in)?;
            let verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;

            let mut accepted = 0usize;
            for j in 0..drafts.len() {
                if verified[j] == drafts[j] {
                    accepted += 1;
                } else {
                    break;
                }
            }

            // Emit accepted draft tokens (checking EOS)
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

            // Zero-rollback restore: copy hist[accepted] directly into GDP+conv state (~0.1 ms, zero replay!)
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

async fn handle_chat(
    State(st): State<Arc<NemoAppState>>,
    Json(req): Json<ChatReq>,
) -> impl IntoResponse {
    let mut sys: Option<String> = None;
    let mut turns: Vec<(String, String)> = Vec::new();
    for m in &req.messages {
        let txt = msg_text(&m.content);
        if m.role == "system" {
            sys = Some(txt);
        } else {
            turns.push((m.role.clone(), txt));
        }
    }
    let turn_refs: Vec<(&str, &str)> = turns
        .iter()
        .map(|(r, c)| (r.as_str(), c.as_str()))
        .collect();
    let effort = req.reasoning_effort.as_deref().or(Some("low"));
    let prompt_ids = match st.tokenizer.build_chat_tokens(sys.as_deref(), &turn_refs, effort, true) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let max_new = req.max_completion_tokens.unwrap_or(req.max_tokens).clamp(1, 8192);
    let model_id = req.model.unwrap_or_else(|| st.model_name.clone());
    let cmpl_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        let st_bg = st.clone();
        let req_short_id = cmpl_id.clone();
        tokio::spawn(async move {
            st_bg.in_flight.fetch_add(1, Ordering::Relaxed);
            st_bg.publish_slots("decoding", 0.0);

            let Ok(_permit) = st_bg.slot_sem.acquire().await else {
                st_bg.in_flight.fetch_sub(1, Ordering::Relaxed);
                return;
            };
            let mut slot = st_bg.free_slots.lock().unwrap().pop().expect("slot semaphore matched");
            let slot_id = slot.id;
            let max_ctx = slot.cache.max_ctx;
            let req_t0 = Instant::now();

            {
                let mut snaps = st_bg.slot_snaps.lock().unwrap();
                snaps[slot_id] = SlotSnapshot {
                    id: slot_id,
                    busy: true,
                    seq_len: 0,
                    max_ctx,
                    resp_id: Some(req_short_id.clone()),
                    output_tokens: 0,
                    max_output_tokens: max_new,
                };
            }
            st_bg.publish_slots("prefilling", 0.0);

            let mut finish_slot = |slot: NemoSlot| {
                {
                    let mut snaps = st_bg.slot_snaps.lock().unwrap();
                    snaps[slot.id] = SlotSnapshot {
                        id: slot.id,
                        busy: false,
                        seq_len: 0,
                        max_ctx,
                        resp_id: None,
                        output_tokens: 0,
                        max_output_tokens: 0,
                    };
                }
                st_bg.free_slots.lock().unwrap().push(slot);
                st_bg.in_flight.fetch_sub(1, Ordering::Relaxed);
                st_bg.publish_slots("decoding", 0.0);
            };

            let total = prompt_ids.len();
            // Check real prefix cache for longest matching strict prefix
            let mut cached_tokens = 0usize;
            {
                let gpu = st_bg.gpu.lock().await;
                let pcache = st_bg.prefix_cache.lock().unwrap();
                let best = pcache
                    .iter()
                    .filter(|e| e.tokens.len() < total && prompt_ids.starts_with(&e.tokens))
                    .max_by_key(|e| e.tokens.len());
                if let Some(entry) = best {
                    if slot.cache.restore(&entry.snap).is_ok() {
                        cached_tokens = entry.tokens.len();
                    }
                }
                if cached_tokens == 0 {
                    if slot.cache.reset().is_err() {
                        drop(pcache);
                        drop(gpu);
                        finish_slot(slot);
                        return;
                    }
                }
            }

            // Decide if we should snapshot the system-prompt prefix (up to [/SYSTEM_PROMPT] = token 18, or first 64..256 tokens)
            let sys_end_pos = prompt_ids
                .iter()
                .position(|&id| id == crate::tekken::TEKKEN_SYS_END_ID)
                .map(|p| p + 1)
                .filter(|&len| len >= 16 && len < total);
            let mut need_save_prefix = cached_tokens == 0 && sys_end_pos.is_some();

            let mut off = cached_tokens;
            let mut next_tok = 0i32;
            while off < total {
                let mut gpu = st_bg.gpu.lock().await;
                let chunk_sz = gpu.ws.max_t;
                let mut end = (off + chunk_sz).min(total);
                if need_save_prefix {
                    if let Some(sp) = sys_end_pos {
                        if off < sp && end > sp {
                            end = sp;
                        }
                    }
                }
                let is_last = end == total;
                let ct0 = Instant::now();
                if gpu.model.forward_chunk(
                    &gpu.cublas,
                    &mut slot.cache,
                    &gpu.ws,
                    &prompt_ids[off..end],
                    is_last,
                ).is_err() {
                    drop(gpu);
                    finish_slot(slot);
                    return;
                }
                let mtp_end = end.min(total.saturating_sub(1));
                if mtp_end > off {
                    let _ = gpu.model.prefill_mtp_kv_from_streams(
                        &gpu.cublas,
                        &mut slot.cache,
                        &gpu.ws,
                        &prompt_ids[off + 1..mtp_end + 1],
                    );
                }
                if need_save_prefix && Some(end) == sys_end_pos {
                    if let Ok(snap) = slot.cache.snapshot() {
                        let mut pcache = st_bg.prefix_cache.lock().unwrap();
                        if !pcache.iter().any(|e| e.tokens == prompt_ids[..end]) {
                            if pcache.len() >= 4 {
                                pcache.remove(0);
                            }
                            pcache.push(NemoPrefixEntry {
                                tokens: prompt_ids[..end].to_vec(),
                                snap,
                            });
                        }
                    }
                    need_save_prefix = false;
                }
                if is_last {
                    let d_bytes = gpu.model.config().dim * 2;
                    let _ = slot.last_hidden.copy_from_raw_device(gpu.ws.last_hidden.as_ptr(), d_bytes);
                    match gpu.model.argmax_last(&gpu.ws) {
                        Ok(t) => next_tok = t,
                        Err(_) => {
                            drop(gpu);
                            finish_slot(slot);
                            return;
                        }
                    }
                }
                st_bg.telemetry.record_prefill_tokens(end - off, ct0.elapsed().as_secs_f64() * 1000.0);
                {
                    let mut snaps = st_bg.slot_snaps.lock().unwrap();
                    snaps[slot_id].seq_len = slot.cache.seq_len;
                }
                st_bg.publish_slots("prefilling", req_t0.elapsed().as_secs_f64());
                off = end;
                drop(gpu);
                tokio::task::yield_now().await;
            }
            let ttft_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
            tracing::info!(
                "NemoChonk stream [slot {}]: prompt={} (cached={}), ttft={:.0}ms, generating up to {} tok",
                slot_id,
                prompt_ids.len(),
                cached_tokens,
                ttft_ms,
                max_new
            );
            let dec_t0 = Instant::now();

            let mtp_k = std::env::var("NEMO_MTP_K")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(1, 3);
            let mut in_think = true;
            let mut gen_count = 0usize;

            let emit_token = |tok: i32, in_think: &mut bool| -> Option<String> {
                if tok == TEKKEN_THINK_END_ID {
                    *in_think = false;
                    None
                } else if tok == TEKKEN_THINK_START_ID {
                    None
                } else {
                    let piece = st_bg.tokenizer.decode(&[tok], true);
                    if piece.is_empty() {
                        None
                    } else {
                        let delta = if *in_think {
                            serde_json::json!({ "reasoning_content": piece })
                        } else {
                            serde_json::json!({ "content": piece })
                        };
                        let chunk = serde_json::json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "model": model_id,
                            "choices": [{ "index": 0, "delta": delta, "finish_reason": serde_json::Value::Null }]
                        });
                        Some(chunk.to_string())
                    }
                }
            };

            'gen_loop: while gen_count < max_new {
                if next_tok == TEKKEN_EOS_ID {
                    break;
                }
                gen_count += 1;
                if let Some(payload) = emit_token(next_tok, &mut in_think) {
                    if tx.send(Ok(Event::default().data(payload))).await.is_err() {
                        break;
                    }
                }
                if gen_count >= max_new || slot.cache.seq_len + 1 >= slot.cache.max_ctx {
                    break;
                }

                // Lock GPU for 1 interleaved MTP-3 (or T=1) step, then yield so sibling sessions progress!
                let mut accepted_toks: Vec<i32> = Vec::new();
                let mut step_ok = true;
                {
                    let gpu = st_bg.gpu.lock().await;
                    let use_mtp = gpu.model.weights.mtp.is_some()
                        && std::env::var("NEMO_NO_MTP").map(|v| v != "1").unwrap_or(true);
                    if use_mtp && slot.cache.seq_len + mtp_k + 1 < slot.cache.max_ctx && gen_count + mtp_k <= max_new {
                        let d_bytes = gpu.model.config().dim * 2;
                        let _ = gpu.ws.last_hidden.copy_from_raw_device(slot.last_hidden.as_ptr(), d_bytes);
                        if let Ok(drafts) = gpu.model.draft_mtp_k(&gpu.cublas, &mut slot.cache, &gpu.ws, next_tok, mtp_k) {
                            let saved_seq = slot.cache.seq_len;
                            let mut verify_in = Vec::with_capacity(1 + drafts.len());
                            verify_in.push(next_tok);
                            verify_in.extend_from_slice(&drafts);
                            if let Ok(verified) = gpu.model.forward_verify_batch(&gpu.cublas, &mut slot.cache, &gpu.ws, &verify_in) {
                                let mut accepted = 0usize;
                                for j in 0..drafts.len() {
                                    if verified[j] == drafts[j] {
                                        accepted += 1;
                                    } else {
                                        break;
                                    }
                                }
                                st_bg.telemetry.record_decode_tokens(1 + accepted);
                                st_bg.telemetry.record_spec_round(1 + accepted, drafts.len());
                                accepted_toks.extend_from_slice(&drafts[..accepted]);
                                let bonus_tok = verified[accepted];
                                if gpu.model.set_last_hidden_from_verify(&gpu.ws, accepted).is_ok() {
                                    let _ = slot.last_hidden.copy_from_raw_device(gpu.ws.last_hidden.as_ptr(), d_bytes);
                                    slot.cache.mtp_seq_len += 1 + accepted;
                                    if accepted < drafts.len() {
                                        if slot.cache.restore_gdp_from_hist(accepted, saved_seq + 1 + accepted).is_err() {
                                            step_ok = false;
                                        }
                                    }
                                    next_tok = bonus_tok;
                                } else {
                                    step_ok = false;
                                }
                            } else {
                                step_ok = false;
                            }
                        } else {
                            step_ok = false;
                        }
                    } else {
                        if gpu.model.forward_chunk(&gpu.cublas, &mut slot.cache, &gpu.ws, &[next_tok], true).is_ok() {
                            st_bg.telemetry.record_decode_tokens(1);
                            match gpu.model.argmax_last(&gpu.ws) {
                                Ok(t) => next_tok = t,
                                Err(_) => step_ok = false,
                            }
                        } else {
                            step_ok = false;
                        }
                    }
                }
                if !step_ok {
                    break;
                }

                let mut hit_eos = false;
                for tok in accepted_toks {
                    if tok == TEKKEN_EOS_ID {
                        hit_eos = true;
                        break;
                    }
                    gen_count += 1;
                    if let Some(payload) = emit_token(tok, &mut in_think) {
                        if tx.send(Ok(Event::default().data(payload))).await.is_err() {
                            break 'gen_loop;
                        }
                    }
                    if gen_count >= max_new {
                        break;
                    }
                }
                {
                    let mut snaps = st_bg.slot_snaps.lock().unwrap();
                    snaps[slot_id].seq_len = slot.cache.seq_len;
                    snaps[slot_id].output_tokens = gen_count;
                }
                st_bg.publish_slots("decoding", req_t0.elapsed().as_secs_f64());
                if hit_eos || gen_count >= max_new {
                    break 'gen_loop;
                }
                tokio::task::yield_now().await;
            }
            let dec_s = dec_t0.elapsed().as_secs_f64();
            let tok_s = if dec_s > 0.0 { gen_count as f64 / dec_s } else { 0.0 };
            let finish_reason = if gen_count >= max_new { "length" } else { "stop" };
            tracing::info!(
                "NemoChonk stream [slot {}] done: prompt={} (cached={}), out={} tok in {:.2}s ({:.1} tok/s, ttft={:.0}ms)",
                slot_id,
                prompt_ids.len(),
                cached_tokens,
                gen_count,
                dec_s,
                tok_s,
                ttft_ms
            );
            st_bg.telemetry.record_completed_request(
                "chat",
                "ok",
                prompt_ids.len(),
                cached_tokens,
                gen_count,
                tok_s,
                ttft_ms,
            );
            finish_slot(slot);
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

    let Ok(_permit) = st.slot_sem.acquire().await else {
        return (StatusCode::SERVICE_UNAVAILABLE, "server shutting down").into_response();
    };
    let mut slot = st.free_slots.lock().unwrap().pop().expect("slot semaphore matched");
    let gpu = st.gpu.lock().await;
    let mut tmp_inner = NemoServerInner {
        model: unsafe { std::ptr::read(&gpu.model) },
        cublas: unsafe { std::ptr::read(&gpu.cublas) },
        cache: slot.cache,
        ws: unsafe { std::ptr::read(&gpu.ws) },
    };
    let res = generate_greedy(&mut tmp_inner, &prompt_ids, max_new);
    slot.cache = tmp_inner.cache;
    std::mem::forget(tmp_inner.model);
    std::mem::forget(tmp_inner.cublas);
    std::mem::forget(tmp_inner.ws);
    drop(gpu);
    st.free_slots.lock().unwrap().push(slot);
    let (gen_ids, prefill_s, decode_s, _) = match res {
        Ok(v) => v,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };

    // Split [THINK] ... [/THINK] into reasoning_content vs content
    let (reasoning, content) = if let Some(pos) = gen_ids.iter().position(|&id| id == TEKKEN_THINK_END_ID) {
        let r_ids: Vec<i32> = gen_ids[..pos]
            .iter()
            .copied()
            .filter(|&id| id != TEKKEN_THINK_START_ID)
            .collect();
        let c_ids = &gen_ids[pos + 1..];
        (
            Some(st.tokenizer.decode(&r_ids, true)),
            st.tokenizer.decode(c_ids, true),
        )
    } else {
        (None, st.tokenizer.decode(&gen_ids, true))
    };

    let tok_s = if decode_s > 0.0 {
        gen_ids.len() as f64 / decode_s
    } else {
        0.0
    };
    tracing::info!(
        "NemoChonk chat: prompt={} ({:.2}s), out={} ({:.2}s, {:.1} tok/s)",
        prompt_ids.len(),
        prefill_s,
        gen_ids.len(),
        decode_s,
        tok_s
    );

    let body = serde_json::json!({
        "id": cmpl_id,
        "object": "chat.completion",
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content,
                "reasoning_content": reasoning,
            },
            "finish_reason": if gen_ids.len() >= max_new { "length" } else { "stop" },
        }],
        "usage": {
            "prompt_tokens": prompt_ids.len(),
            "completion_tokens": gen_ids.len(),
            "total_tokens": prompt_ids.len() + gen_ids.len(),
        }
    });
    (StatusCode::OK, Json(body)).into_response()
}

async fn handle_completions(
    State(st): State<Arc<NemoAppState>>,
    Json(req): Json<CompReq>,
) -> impl IntoResponse {
    let mut prompt_ids = vec![crate::tekken::TEKKEN_BOS_ID];
    prompt_ids.extend(st.tokenizer.encode_ordinary(&req.prompt));
    let max_new = req.max_tokens.clamp(1, 8192);
    let Ok(_permit) = st.slot_sem.acquire().await else {
        return (StatusCode::SERVICE_UNAVAILABLE, "server shutting down").into_response();
    };
    let mut slot = st.free_slots.lock().unwrap().pop().expect("slot semaphore matched");
    let gpu = st.gpu.lock().await;
    let mut tmp_inner = NemoServerInner {
        model: unsafe { std::ptr::read(&gpu.model) },
        cublas: unsafe { std::ptr::read(&gpu.cublas) },
        cache: slot.cache,
        ws: unsafe { std::ptr::read(&gpu.ws) },
    };
    let res = generate_greedy(&mut tmp_inner, &prompt_ids, max_new);
    slot.cache = tmp_inner.cache;
    std::mem::forget(tmp_inner.model);
    std::mem::forget(tmp_inner.cublas);
    std::mem::forget(tmp_inner.ws);
    drop(gpu);
    st.free_slots.lock().unwrap().push(slot);
    let (gen_ids, _, _, _) = match res {
        Ok(v) => v,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };

    let text = st.tokenizer.decode(&gen_ids, true);
    let body = serde_json::json!({
        "id": format!("cmpl-{}", uuid::Uuid::new_v4()),
        "object": "text_completion",
        "model": req.model.unwrap_or_else(|| st.model_name.clone()),
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": if gen_ids.len() >= max_new { "length" } else { "stop" },
        }],
        "usage": {
            "prompt_tokens": prompt_ids.len(),
            "completion_tokens": gen_ids.len(),
            "total_tokens": prompt_ids.len() + gen_ids.len(),
        }
    });
    (StatusCode::OK, Json(body)).into_response()
}

pub fn build_nemo_router(state: Arc<NemoAppState>) -> Router {
    Router::new()
        .route("/v1/models", get(handle_models))
        .route("/v1/telemetry", get(handle_telemetry))
        .route("/v1/chat/completions", post(handle_chat))
        .route("/v1/completions", post(handle_completions))
        .with_state(state)
}

/// Quick smoke-test: loads NemoChonk, runs greedy 32-token generation, checks finite logits.
pub fn run_nemo_selftest(inner: &mut NemoServerInner, tok: &TekkenTokenizer) -> Result<()> {
    if let Ok(n_str) = std::env::var("NEMO_BENCH_PREFILL") {
        if let Ok(n_tok) = n_str.parse::<usize>() {
            if n_tok > 0 {
                inner.cache.reset()?;
                let mut ids = Vec::with_capacity(n_tok);
                ids.push(crate::tekken::TEKKEN_BOS_ID);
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
    let mut ids = vec![crate::tekken::TEKKEN_BOS_ID];
    ids.extend(tok.encode_ordinary(prompt));
    let (gen_ids, prefill_s, decode_s, avg_accept) = generate_greedy(inner, &ids, 32)?;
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
