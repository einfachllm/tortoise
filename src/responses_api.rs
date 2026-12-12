use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tracing::{error, info, warn};
use uuid::Uuid;

use crate::model::CacheSnapshot;
use crate::scheduler::{store_completed_response, BatchSchedulerHandle, InferenceJob, JobEvent};
use crate::tokenizer::{ParseEvent, Qwen4OutputParser, Qwen4Tokenizer};

pub struct StoredResponse {
    pub response: ResponseObject,
    pub snapshot: CacheSnapshot,
    pub call_id_to_name: FxHashMap<String, String>,
}

/// FIFO-bounded store of completed responses (oldest inserted is evicted first).
/// Generic so the eviction logic can be tested without GPU snapshots.
pub struct ResponseStore<T = StoredResponse> {
    map: FxHashMap<String, T>,
    order: VecDeque<String>,
    max_entries: usize,
}

impl ResponseStore<StoredResponse> {
    pub fn new(max_entries: usize) -> Self {
        Self::with_capacity(max_entries)
    }
}

impl<T> ResponseStore<T> {
    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        Self {
            map: FxHashMap::default(),
            order: VecDeque::new(),
            max_entries: max_entries.max(4),
        }
    }
    pub fn get(&self, id: &str) -> Option<&T> {
        self.map.get(id)
    }
    pub fn insert(&mut self, id: String, entry: T) {
        if !self.map.contains_key(&id) {
            self.order.push_back(id.clone());
        }
        self.map.insert(id, entry);
        while self.map.len() > self.max_entries {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
    }
    pub fn delete(&mut self, id: &str) -> bool {
        if self.map.remove(id).is_some() {
            self.order.retain(|k| k != id);
            true
        } else {
            false
        }
    }
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.map.len()
    }
}

pub struct AppState {
    pub scheduler: BatchSchedulerHandle,
    pub tokenizer: Arc<Qwen4Tokenizer>,
}

#[derive(Debug, Deserialize)]
pub struct CreateResponseRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub input: ResponseInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "default_store")]
    pub store: bool,
    #[serde(default)]
    pub reasoning: Option<ReasoningConfig>,
}

pub(crate) fn default_model() -> String { "qwen4-35b-a3b-nvfp4".to_string() }
fn default_store() -> bool { true }
pub(crate) const DEFAULT_TEMPERATURE: f32 = 0.7;
pub(crate) const DEFAULT_TOP_P: f32 = 0.95;

fn preview_one_line(s: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(max_chars.min(s.len()) + 3);
    for ch in s.chars().take(max_chars) {
        if ch == '\n' || ch == '\r' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

#[derive(Debug, Deserialize)]
pub struct ReasoningConfig {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseObject {
    pub id: String,
    pub object: &'static str,
    pub created_at: u64,
    pub status: &'static str,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    pub output: Vec<Value>,
    pub output_text: String,
    pub usage: UsageObject,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageObject {
    pub input_tokens: usize,
    pub input_tokens_details: InputTokensDetails,
    pub output_tokens: usize,
    pub output_tokens_details: OutputTokensDetails,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct InputTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputTokensDetails {
    pub reasoning_tokens: usize,
}

pub(crate) fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

pub(crate) fn gen_id(prefix: &str) -> String {
    format!("{}_{}", prefix, Uuid::new_v4().simple())
}

pub(crate) fn map_effort(effort: Option<&str>) -> &'static str {
    match effort {
        Some("none") | Some("off") => "off",
        Some("low") => "low",
        Some("xhigh") => "xhigh",
        _ => "high",
    }
}

pub(crate) fn extract_text_content(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for part in arr {
                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                } else if let Some(s) = part.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub(crate) fn render_tools_block(tok: &Qwen4Tokenizer, tools: &[Value], out: &mut Vec<i32>) {
    out.extend(tok.encode_segment(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
        true,
    ));
    for t in tools {
        let normalized = if t.get("type").and_then(|v| v.as_str()) == Some("function") && t.get("function").is_some() {
            t.clone()
        } else if let Some(obj) = t.as_object() {
            let mut inner = obj.clone();
            inner.remove("type");
            json!({ "type": "function", "function": Value::Object(inner) })
        } else {
            json!({ "type": "function", "function": t })
        };
        let s = serde_json::to_string(&normalized).unwrap_or_default();
        out.extend(tok.encode_segment(&s, false));
        out.extend(tok.encode_segment("\n", true));
    }
    out.extend(tok.encode_segment(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n",
        true,
    ));
    out.extend(tok.encode_segment(
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
        false,
    ));
    out.extend(tok.encode_segment("</tool_call>", true));
}

fn prepare_delta_tokens(
    state: &AppState,
    req: &CreateResponseRequest,
) -> Result<(Vec<i32>, usize, FxHashMap<String, String>, usize, bool), (StatusCode, Value)> {
    let tok = &state.tokenizer;
    let effort = map_effort(req.reasoning.as_ref().and_then(|r| r.effort.as_deref()));
    let thinking_open = effort != "off";

    let (cached_tokens, mut call_map, is_continuation) =
        if let Some(ref prev_id) = req.previous_response_id {
            let guard = state.scheduler.store.lock().unwrap();
            let stored = match guard.get(prev_id) {
                Some(s) => s,
                None => {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        json!({
                            "error": {
                                "message": format!("Previous response '{}' not found.", prev_id),
                                "type": "invalid_request_error",
                                "code": "previous_response_not_found"
                            }
                        }),
                    ));
                }
            };
            (stored.snapshot.seq_len, stored.call_id_to_name.clone(), true)
        } else {
            (0, FxHashMap::default(), false)
        };

    let mut ids: Vec<i32> = Vec::new();
    let mut system_prefix_len: usize = 0;

    if !is_continuation {
        // 1. Leading system turn: reasoning effort + tools (exact Qwen4ChatEncoder format!)
        ids.extend(tok.encode_segment("<|im_start|>system\n", true));
        ids.extend(tok.encode_segment(&format!("Reasoning effort is set to {}.", effort), false));
        if let Some(ref tools) = req.tools {
            if !tools.is_empty() {
                ids.extend(tok.encode_segment("\n\n", true));
                render_tools_block(tok, tools, &mut ids);
            }
        }
        ids.extend(tok.encode_segment("<|im_end|>\n", true));

        if let Some(ref instr) = req.instructions {
            if !instr.is_empty() {
                ids.extend(tok.encode_segment("<|im_start|>system\n", true));
                ids.extend(tok.encode_segment(instr, false));
                ids.extend(tok.encode_segment("<|im_end|>\n", true));
            }
        }
        system_prefix_len = ids.len();
    }

    match &req.input {
        ResponseInput::Text(text) => {
            ids.extend(tok.encode_segment("<|im_start|>user\n", true));
            ids.extend(tok.encode_segment(text, false));
            ids.extend(tok.encode_segment("<|im_end|>\n", true));
        }
        ResponseInput::Items(items) => {
            let mut seen_non_system = false;
            let mut pending_reasoning = String::new();
            for item in items {
                let item_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("message");
                match item_type {
                    "reasoning" => {
                        seen_non_system = true;
                        let mut r = String::new();
                        if let Some(c) = item.get("content") {
                            r = extract_text_content(c);
                        }
                        if r.is_empty() {
                            if let Some(s) = item.get("summary") {
                                r = extract_text_content(s);
                            }
                        }
                        if !r.is_empty() {
                            if !pending_reasoning.is_empty() {
                                pending_reasoning.push('\n');
                            }
                            pending_reasoning.push_str(&r);
                        }
                    }
                    "function_call_output" => {
                        seen_non_system = true;
                        pending_reasoning.clear();
                        let output_str = item
                            .get("output")
                            .map(|v| v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()))
                            .unwrap_or_default();
                        ids.extend(tok.encode_segment("<|im_start|>tool\n", true));
                        ids.extend(tok.encode_segment(&output_str, false));
                        ids.extend(tok.encode_segment("\n<|im_end|>\n", true));
                    }
                    "function_call" => {
                        seen_non_system = true;
                        let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                        if !call_id.is_empty() && !name.is_empty() {
                            call_map.insert(call_id.to_string(), name.to_string());
                        }
                        let args_val: Value = match item.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>", true));
                        if !pending_reasoning.is_empty() {
                            ids.extend(tok.encode_segment(&pending_reasoning, false));
                            pending_reasoning.clear();
                        }
                        ids.extend(tok.encode_segment("</think><tool_call>\n", true));
                        let mut body = format!("<function={}>\n", name);
                        if let Some(obj) = args_val.as_object() {
                            for (k, v) in obj {
                                let vs = v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string());
                                body.push_str(&format!("<parameter={}>\n{}\n</parameter>\n", k, vs));
                            }
                        }
                        body.push_str("</function>\n");
                        ids.extend(tok.encode_segment(&body, false));
                        ids.extend(tok.encode_segment("</tool_call><|im_end|>\n", true));
                    }
                    _ => {
                        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                        let text = item.get("content").map(extract_text_content).unwrap_or_default();
                        match role {
                            "system" | "developer" => {
                                ids.extend(tok.encode_segment("<|im_start|>system\n", true));
                                ids.extend(tok.encode_segment(&text, false));
                                ids.extend(tok.encode_segment("<|im_end|>\n", true));
                                if !seen_non_system && !is_continuation {
                                    system_prefix_len = ids.len();
                                }
                            }
                            "assistant" => {
                                seen_non_system = true;
                                ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>", true));
                                if !pending_reasoning.is_empty() {
                                    ids.extend(tok.encode_segment(&pending_reasoning, false));
                                    pending_reasoning.clear();
                                }
                                ids.extend(tok.encode_segment("</think>", true));
                                ids.extend(tok.encode_segment(text.trim(), false));
                                ids.extend(tok.encode_segment("<|im_end|>\n", true));
                            }
                            "tool" => {
                                seen_non_system = true;
                                pending_reasoning.clear();
                                ids.extend(tok.encode_segment("<|im_start|>tool\n", true));
                                ids.extend(tok.encode_segment(&text, false));
                                ids.extend(tok.encode_segment("\n<|im_end|>\n", true));
                            }
                            _ => {
                                seen_non_system = true;
                                pending_reasoning.clear();
                                ids.extend(tok.encode_segment("<|im_start|>user\n", true));
                                ids.extend(tok.encode_segment(&text, false));
                                ids.extend(tok.encode_segment("<|im_end|>\n", true));
                            }
                        }
                    }
                }
            }
        }
    }

    // Generation prompt (exact Qwen4ChatEncoder)
    ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>", true));
    if !thinking_open {
        ids.extend(tok.encode_segment("</think>", true));
    }

    Ok((ids, cached_tokens, call_map, system_prefix_len, thinking_open))
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/responses", post(create_response))
        .route("/responses", post(create_response))
        .route("/v1/responses/{response_id}", get(get_response).delete(delete_response))
        .route("/responses/{response_id}", get(get_response).delete(delete_response))
        .route("/v1/chat/completions", post(crate::chat_completions::create_chat_completion))
        .route("/chat/completions", post(crate::chat_completions::create_chat_completion))
        .route("/v1/completions", post(crate::chat_completions::create_completion))
        .route("/completions", post(crate::chat_completions::create_completion))
        .route("/tokenize", post(crate::chat_completions::tokenize_text))
        .route("/v1/tokenize", post(crate::chat_completions::tokenize_text))
        .route("/v1/models", get(list_models))
        .route("/models", get(list_models))
        .route("/health", get(health))
        .with_state(state)
}

async fn list_models() -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": "qwen4-35b-a3b-nvfp4",
            "object": "model",
            "owned_by": "qwen"
        }]
    }))
}

async fn health() -> impl IntoResponse {
    Json(json!({ "status": "ok", "model": "qwen4-35b-a3b-nvfp4", "api": "responses", "version": env!("CARGO_PKG_VERSION") }))
}

async fn get_response(State(state): State<Arc<AppState>>, AxumPath(response_id): AxumPath<String>) -> Response {
    let guard = state.scheduler.store.lock().unwrap();
    match guard.get(&response_id) {
        Some(stored) => Json(stored.response.clone()).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "not found"}}))).into_response(),
    }
}

async fn delete_response(State(state): State<Arc<AppState>>, AxumPath(response_id): AxumPath<String>) -> Response {
    let mut guard = state.scheduler.store.lock().unwrap();
    if guard.delete(&response_id) {
        Json(json!({"id": response_id, "object": "response.deleted", "deleted": true})).into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "not found"}}))).into_response()
    }
}

async fn create_response(State(state): State<Arc<AppState>>, Json(req): Json<CreateResponseRequest>) -> Response {
    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);
        let st = state.clone();
        tokio::spawn(async move {
            if let Err(e) = run_streaming(st, req, tx.clone()).await {
                error!("Streaming error: {:?}", e);
                let _ = tx.send(Ok(Event::default().event("error").data(json!({"type": "error", "error": {"message": e.to_string()}}).to_string()))).await;
            }
        });
        Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response()
    } else {
        match run_non_streaming(state, req).await {
            Ok(r) => Json(r).into_response(),
            Err((s, b)) => (s, Json(b)).into_response(),
        }
    }
}

async fn run_non_streaming(state: Arc<AppState>, req: CreateResponseRequest) -> Result<ResponseObject, (StatusCode, Value)> {
    let (delta_tokens, cached_tokens, mut call_map, system_prefix_len, thinking_open) = prepare_delta_tokens(&state, &req)?;
    let delta_len = delta_tokens.len();
    let max_new = req.max_output_tokens.unwrap_or(4096);
    let resp_id = gen_id("resp");
    let created_at = unix_now();

    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
    let (fin_tx, fin_rx) = oneshot::channel();
    state.scheduler.job_tx.send(InferenceJob {
        resp_id: resp_id.clone(),
        previous_response_id: req.previous_response_id.clone(),
        delta_tokens,
        system_prefix_len,
        max_output_tokens: max_new,
        temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
        top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
        store: req.store,
        ignore_eos: false,
        cache_prompt: true,
        cache_salt: None,
        prompt_logprobs_tx: None,
        token_tx: tok_tx,
        finalize_tx: Some(fin_tx),
    }).map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, json!({"error": {"message": "scheduler closed"}})))?;

    let mut parser = Qwen4OutputParser::new(thinking_open, req.tools.as_deref());
    let mut output_items = Vec::new();
    let mut output_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut in_reasoning = thinking_open;
    let mut hit_eos = false;

    let mut prefix_cached_tokens = 0usize;
    while let Some(ev) = tok_rx.recv().await {
        match ev {
            JobEvent::Token(tok) => {
                output_tokens += 1;
                for pev in parser.push_token(tok, &state.tokenizer) {
                    match pev {
                        ParseEvent::ThinkingStart => in_reasoning = true,
                        ParseEvent::ThinkingEnd => in_reasoning = false,
                        ParseEvent::ToolCall { name, arguments } => {
                            let call_id = gen_id("call");
                            call_map.insert(call_id.clone(), name.clone());
                            output_items.push(json!({
                                "id": gen_id("fc"),
                                "type": "function_call",
                                "status": "completed",
                                "call_id": call_id,
                                "name": name,
                                "arguments": arguments
                            }));
                        }
                        _ => {}
                    }
                }
                if in_reasoning { reasoning_tokens += 1; }
            }
            JobEvent::Done { hit_eos: eos, prefill_ms, decode_tok_s, output_tokens: out_n, prefix_cached } => {
                hit_eos = eos;
                prefix_cached_tokens = prefix_cached;
                let (_, truncated_tool_bytes) = parser.finish();
                if truncated_tool_bytes > 0 {
                    warn!(
                        "resp={} truncated inside unclosed <tool_call> ({} bytes dropped at out={} tokens)",
                        resp_id, truncated_tool_bytes, out_n
                    );
                }
                info!("resp={} cached={} delta={} prefill={:.1}ms out={} decode={:.1} tok/s", resp_id, cached_tokens + prefix_cached, delta_len, prefill_ms, out_n, decode_tok_s);
                break;
            }
            JobEvent::Error(m) => return Err((StatusCode::INTERNAL_SERVER_ERROR, json!({"error": {"message": m}}))),
        }
    }

    let mut final_output = Vec::new();
    if !parser.thinking_accum.is_empty() {
        final_output.push(json!({
            "id": gen_id("rs"), "type": "reasoning",
            "summary": [{"type": "summary_text", "text": parser.thinking_accum}],
            "content": [{"type": "reasoning_text", "text": parser.thinking_accum}]
        }));
    }
    if !parser.text_accum.is_empty() || output_items.is_empty() {
        final_output.push(json!({
            "id": gen_id("msg"), "type": "message", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": parser.text_accum, "annotations": []}]
        }));
    }
    final_output.extend(output_items);

    let total_input = cached_tokens + delta_len;
    let reported_cached = cached_tokens + prefix_cached_tokens;
    let response = ResponseObject {
        id: resp_id.clone(),
        object: "response",
        created_at,
        status: if hit_eos { "completed" } else { "incomplete" },
        model: req.model,
        previous_response_id: req.previous_response_id,
        output: final_output,
        output_text: parser.text_accum,
        usage: UsageObject {
            input_tokens: total_input,
            input_tokens_details: InputTokensDetails { cached_tokens: reported_cached },
            output_tokens,
            output_tokens_details: OutputTokensDetails { reasoning_tokens },
            total_tokens: total_input + output_tokens,
        },
    };
    if req.store {
        if let Ok(handle) = fin_rx.await {
            store_completed_response(&state.scheduler.store, resp_id, response.clone(), handle, call_map);
        }
    }
    Ok(response)
}

async fn run_streaming(state: Arc<AppState>, req: CreateResponseRequest, tx: mpsc::Sender<Result<Event, Infallible>>) -> anyhow::Result<()> {
    let (delta_tokens, cached_tokens, mut call_map, system_prefix_len, thinking_open) = match prepare_delta_tokens(&state, &req) {
        Ok(v) => v,
        Err((_, body)) => {
            let _ = tx.send(Ok(Event::default().event("error").data(body.to_string()))).await;
            return Ok(());
        }
    };
    let delta_len = delta_tokens.len();
    let max_new = req.max_output_tokens.unwrap_or(4096);
    let resp_id = gen_id("resp");
    let created_at = unix_now();
    let mut seq = 0usize;
    let temp = req.temperature.unwrap_or(DEFAULT_TEMPERATURE);
    let last_input_summary = match &req.input {
        ResponseInput::Text(s) => format!("text({})={:?}", s.len(), preview_one_line(s, 180)),
        ResponseInput::Items(items) => {
            let last = items.last();
            let last_t = last.and_then(|v| v.get("type").or_else(|| v.get("role")).and_then(|x| x.as_str())).unwrap_or("?");
            let last_body = last.map(|v| {
                if let Some(o) = v.get("output") {
                    o.as_str().map(|s| s.to_string()).unwrap_or_else(|| o.to_string())
                } else if let Some(c) = v.get("content") {
                    extract_text_content(c)
                } else {
                    v.to_string()
                }
            }).unwrap_or_default();
            format!("items(n={},last={})={:?}", items.len(), last_t, preview_one_line(&last_body, 180))
        }
    };
    info!("stream_req resp={} prev={:?} delta={} sys_prefix={} tools={} temp={:.2} in={}", resp_id, req.previous_response_id, delta_len, system_prefix_len, req.tools.as_ref().map(|t| t.len()).unwrap_or(0), temp, last_input_summary);

    let send_sse = |tx: &mpsc::Sender<Result<Event, Infallible>>, seq: &mut usize, ev: &str, mut p: Value| {
        p["type"] = Value::String(ev.to_string());
        p["sequence_number"] = json!(*seq);
        *seq += 1;
        let _ = tx.try_send(Ok(Event::default().event(ev).data(p.to_string())));
    };

    let init = json!({
        "id": resp_id, "object": "response", "created_at": created_at,
        "status": "in_progress", "model": req.model, "previous_response_id": req.previous_response_id, "output": []
    });
    send_sse(&tx, &mut seq, "response.created", json!({"response": init}));
    send_sse(&tx, &mut seq, "response.in_progress", json!({"response": init}));

    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
    let (fin_tx, fin_rx) = oneshot::channel();
    state.scheduler.job_tx.send(InferenceJob {
        resp_id: resp_id.clone(),
        previous_response_id: req.previous_response_id.clone(),
        delta_tokens,
        system_prefix_len,
        max_output_tokens: max_new,
        temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
        top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
        store: req.store,
        ignore_eos: false,
        cache_prompt: true,
        cache_salt: None,
        prompt_logprobs_tx: None,
        token_tx: tok_tx,
        finalize_tx: Some(fin_tx),
    })?;

    let mut parser = Qwen4OutputParser::new(thinking_open, req.tools.as_deref());
    let mut output_items: Vec<Value> = Vec::new();
    let mut output_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut in_reasoning = thinking_open;
    let mut hit_eos = false;
    let mut msg_id: Option<String> = None;
    let mut msg_idx = 0usize;
    let mut rs_id: Option<String> = None;
    let mut rs_idx = 0usize;

    let mut prefix_cached_tokens = 0usize;
    loop {
        let ev = tokio::select! {
            biased;
            _ = tx.closed() => {
                info!("stream_client_disconnected resp={} out={}", resp_id, output_tokens);
                return Ok(());
            }
            ev = tok_rx.recv() => match ev {
                Some(e) => e,
                None => break,
            },
        };
        match ev {
            JobEvent::Token(tok) => {
                output_tokens += 1;
                for pev in parser.push_token(tok, &state.tokenizer) {
                    match pev {
                        ParseEvent::ThinkingStart => {
                            in_reasoning = true;
                            let id = gen_id("rs");
                            rs_idx = output_items.len();
                            output_items.push(json!({"id": id, "type": "reasoning", "summary": [], "content": []}));
                            send_sse(&tx, &mut seq, "response.output_item.added", json!({"output_index": rs_idx, "item": output_items[rs_idx]}));
                            rs_id = Some(id);
                        }
                        ParseEvent::ThinkingDelta(d) => {
                            if let Some(ref id) = rs_id {
                                send_sse(&tx, &mut seq, "response.reasoning_summary_text.delta", json!({"item_id": id, "output_index": rs_idx, "summary_index": 0, "delta": d}));
                            }
                        }
                        ParseEvent::ThinkingEnd => {
                            in_reasoning = false;
                            if let Some(ref id) = rs_id {
                                let item = json!({"id": id, "type": "reasoning", "summary": [{"type": "summary_text", "text": parser.thinking_accum}], "content": [{"type": "reasoning_text", "text": parser.thinking_accum}]});
                                output_items[rs_idx] = item.clone();
                                send_sse(&tx, &mut seq, "response.output_item.done", json!({"output_index": rs_idx, "item": item}));
                            }
                        }
                        ParseEvent::TextDelta(d) => {
                            if msg_id.is_none() {
                                let id = gen_id("msg");
                                msg_idx = output_items.len();
                                let item = json!({"id": id, "type": "message", "status": "in_progress", "role": "assistant", "content": []});
                                output_items.push(item.clone());
                                send_sse(&tx, &mut seq, "response.output_item.added", json!({"output_index": msg_idx, "item": item}));
                                send_sse(&tx, &mut seq, "response.content_part.added", json!({"item_id": id, "output_index": msg_idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}));
                                msg_id = Some(id);
                            }
                            if let Some(ref id) = msg_id {
                                send_sse(&tx, &mut seq, "response.output_text.delta", json!({"item_id": id, "output_index": msg_idx, "content_index": 0, "delta": d}));
                            }
                        }
                        ParseEvent::ToolCall { name, arguments } => {
                            let fc_id = gen_id("fc");
                            let call_id = gen_id("call");
                            call_map.insert(call_id.clone(), name.clone());
                            let idx = output_items.len();
                            let item = json!({"id": fc_id, "type": "function_call", "status": "completed", "call_id": call_id, "name": name, "arguments": arguments});
                            output_items.push(item.clone());
                            send_sse(&tx, &mut seq, "response.output_item.added", json!({
                                "output_index": idx,
                                "item": {"id": fc_id, "type": "function_call", "status": "in_progress", "call_id": call_id, "name": name, "arguments": ""}
                            }));
                            send_sse(&tx, &mut seq, "response.function_call_arguments.delta", json!({"item_id": fc_id, "output_index": idx, "delta": arguments}));
                            send_sse(&tx, &mut seq, "response.function_call_arguments.done", json!({"item_id": fc_id, "output_index": idx, "arguments": arguments}));
                            send_sse(&tx, &mut seq, "response.output_item.done", json!({"output_index": idx, "item": item}));
                        }
                    }
                }
                if in_reasoning { reasoning_tokens += 1; }
            }
            JobEvent::Done { hit_eos: eos, prefill_ms, decode_tok_s, output_tokens: out_n, prefix_cached } => {
                hit_eos = eos;
                prefix_cached_tokens = prefix_cached;
                let (finish_events, truncated_tool_bytes) = parser.finish();
                for pev in finish_events {
                    match pev {
                        ParseEvent::ThinkingEnd => {
                            if let Some(ref id) = rs_id {
                                let item = json!({"id": id, "type": "reasoning", "summary": [{"type": "summary_text", "text": parser.thinking_accum}], "content": [{"type": "reasoning_text", "text": parser.thinking_accum}]});
                                output_items[rs_idx] = item.clone();
                                send_sse(&tx, &mut seq, "response.output_item.done", json!({"output_index": rs_idx, "item": item}));
                            }
                        }
                        ParseEvent::TextDelta(d) => {
                            if msg_id.is_none() {
                                let id = gen_id("msg");
                                msg_idx = output_items.len();
                                let item = json!({"id": id, "type": "message", "status": "in_progress", "role": "assistant", "content": []});
                                output_items.push(item.clone());
                                send_sse(&tx, &mut seq, "response.output_item.added", json!({"output_index": msg_idx, "item": item}));
                                send_sse(&tx, &mut seq, "response.content_part.added", json!({"item_id": id, "output_index": msg_idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}));
                                msg_id = Some(id);
                            }
                            if let Some(ref id) = msg_id {
                                send_sse(&tx, &mut seq, "response.output_text.delta", json!({"item_id": id, "output_index": msg_idx, "content_index": 0, "delta": d}));
                            }
                        }
                        _ => {}
                    }
                }
                if truncated_tool_bytes > 0 {
                    warn!(
                        "stream_done resp={} truncated inside unclosed <tool_call> ({} bytes dropped at out={} tokens)",
                        resp_id, truncated_tool_bytes, out_n
                    );
                }
                let tool_summaries: Vec<String> = output_items.iter()
                    .filter(|it| it.get("type").and_then(|v| v.as_str()) == Some("function_call"))
                    .map(|it| {
                        let n = it.get("name").and_then(|v| v.as_str()).unwrap_or("?");
                        let a = it.get("arguments").and_then(|v| v.as_str()).unwrap_or("");
                        format!("{}({})", n, preview_one_line(a, 180))
                    })
                    .collect();
                info!(
                    "stream_done resp={} delta={} prefill={:.1}ms out={} decode={:.1} tok/s think={}c text={}c tools={:?}",
                    resp_id, delta_len, prefill_ms, out_n, decode_tok_s,
                    parser.thinking_accum.len(), parser.text_accum.len(), tool_summaries
                );
                break;
            }
            JobEvent::Error(m) => {
                send_sse(&tx, &mut seq, "error", json!({"error": {"message": m}}));
                return Ok(());
            }
        }
    }

    if let Some(ref id) = msg_id {
        let part = json!({"type": "output_text", "text": parser.text_accum, "annotations": []});
        let item = json!({"id": id, "type": "message", "status": "completed", "role": "assistant", "content": [part.clone()]});
        output_items[msg_idx] = item.clone();
        send_sse(&tx, &mut seq, "response.output_text.done", json!({"item_id": id, "output_index": msg_idx, "content_index": 0, "text": parser.text_accum}));
        send_sse(&tx, &mut seq, "response.content_part.done", json!({"item_id": id, "output_index": msg_idx, "content_index": 0, "part": part}));
        send_sse(&tx, &mut seq, "response.output_item.done", json!({"output_index": msg_idx, "item": item}));
    }

    let total_input = cached_tokens + delta_len;
    let reported_cached = cached_tokens + prefix_cached_tokens;
    let final_resp = ResponseObject {
        id: resp_id.clone(),
        object: "response",
        created_at,
        status: if hit_eos { "completed" } else { "incomplete" },
        model: req.model,
        previous_response_id: req.previous_response_id,
        output: output_items,
        output_text: parser.text_accum,
        usage: UsageObject {
            input_tokens: total_input,
            input_tokens_details: InputTokensDetails { cached_tokens: reported_cached },
            output_tokens,
            output_tokens_details: OutputTokensDetails { reasoning_tokens },
            total_tokens: total_input + output_tokens,
        },
    };
    send_sse(&tx, &mut seq, "response.completed", json!({"response": final_resp}));
    if req.store {
        if let Ok(handle) = fin_rx.await {
            store_completed_response(&state.scheduler.store, resp_id, final_resp, handle, call_map);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn store_evicts_oldest_first() {
        let mut st: ResponseStore<u32> = ResponseStore::with_capacity(4);
        for i in 0..6 {
            st.insert(format!("r{i}"), i);
        }
        assert_eq!(st.len(), 4);
        assert!(st.get("r0").is_none() && st.get("r1").is_none());
        assert_eq!(st.get("r5"), Some(&5));
    }

    #[test]
    fn store_minimum_capacity_is_four() {
        let mut st: ResponseStore<u32> = ResponseStore::with_capacity(0);
        for i in 0..10 {
            st.insert(format!("r{i}"), i);
        }
        assert_eq!(st.len(), 4);
    }

    #[test]
    fn store_overwrite_keeps_single_order_entry() {
        let mut st: ResponseStore<u32> = ResponseStore::with_capacity(4);
        st.insert("a".into(), 1);
        st.insert("a".into(), 2);
        for k in ["b", "c", "d"] {
            st.insert(k.into(), 0);
        }
        assert_eq!(st.get("a"), Some(&2));
        st.insert("e".into(), 0);
        assert!(st.get("a").is_none());
        assert_eq!(st.len(), 4);
    }

    /// Deleting and re-inserting an id must not leave a stale entry that later evicts the new one.
    #[test]
    fn store_delete_then_reinsert_is_not_evicted_early() {
        let mut st: ResponseStore<u32> = ResponseStore::with_capacity(4);
        st.insert("a".into(), 1);
        assert!(st.delete("a"));
        assert!(!st.delete("a"));
        for k in ["b", "c", "d"] {
            st.insert(k.into(), 0);
        }
        st.insert("a".into(), 2);
        assert_eq!(st.len(), 4);
        assert_eq!(st.get("a"), Some(&2));
        st.insert("e".into(), 0);
        assert_eq!(st.get("a"), Some(&2), "re-inserted id was evicted by its stale predecessor");
        assert!(st.get("b").is_none());
    }

    #[test]
    fn effort_mapping() {
        assert_eq!(map_effort(Some("none")), "off");
        assert_eq!(map_effort(Some("off")), "off");
        assert_eq!(map_effort(Some("low")), "low");
        assert_eq!(map_effort(Some("xhigh")), "xhigh");
        assert_eq!(map_effort(Some("medium")), "high");
        assert_eq!(map_effort(None), "high");
    }

    #[test]
    fn text_content_from_string_and_parts() {
        assert_eq!(extract_text_content(&json!("hi")), "hi");
        assert_eq!(
            extract_text_content(&json!([{"type": "input_text", "text": "a"}, "b", {"type": "image"}, {"text": "c"}])),
            "abc"
        );
        assert_eq!(extract_text_content(&json!(42)), "");
    }

    #[test]
    fn preview_flattens_newlines_and_truncates_on_chars() {
        assert_eq!(preview_one_line("a\nb\rc", 10), "a b c");
        assert_eq!(preview_one_line("héllo wörld", 5), "héllo...");
        assert_eq!(preview_one_line("abc", 3), "abc");
    }

    #[test]
    fn gen_id_has_prefix_and_is_unique() {
        let a = gen_id("resp");
        let b = gen_id("resp");
        assert!(a.starts_with("resp_") && a.len() == 5 + 32);
        assert_ne!(a, b);
    }
}
