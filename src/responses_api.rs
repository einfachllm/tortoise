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
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::{error, info, warn};
use uuid::Uuid;

use crate::arch::EngineSnapshot;
use crate::scheduler::{store_completed_response, BatchSchedulerHandle, InferenceJob, JobEvent};
use crate::tokenizer::{ParseEvent, Qwen4OutputParser, Qwen4Tokenizer};

pub struct StoredResponse {
    pub response: ResponseObject,
    pub snapshot: EngineSnapshot,
    pub call_id_to_name: FxHashMap<String, String>,
}

pub struct ResponseStore {
    map: FxHashMap<String, StoredResponse>,
    order: VecDeque<String>,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
}

impl ResponseStore {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            map: FxHashMap::default(),
            order: VecDeque::new(),
            max_entries: max_entries.max(4),
            max_bytes,
            total_bytes: 0,
        }
    }
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
    pub fn get(&self, id: &str) -> Option<&StoredResponse> {
        self.map.get(id)
    }
    pub fn insert(&mut self, id: String, entry: StoredResponse) {
        let new_bytes = entry.snapshot.len_bytes();
        if let Some(prev) = self.map.insert(id.clone(), entry) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.snapshot.len_bytes());
        } else {
            self.order.push_back(id);
        }
        self.total_bytes = self.total_bytes.saturating_add(new_bytes);
        while self.map.len() > self.max_entries
            || (self.max_bytes > 0 && self.total_bytes > self.max_bytes && self.map.len() > 1)
        {
            if let Some(old) = self.order.pop_front() {
                if let Some(removed) = self.map.remove(&old) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.snapshot.len_bytes());
                }
            } else {
                break;
            }
        }
    }
    pub fn delete(&mut self, id: &str) -> bool {
        if let Some(removed) = self.map.remove(id) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.snapshot.len_bytes());
            true
        } else {
            false
        }
    }
}

pub(crate) fn check_prompt_context(
    prompt_tokens: usize,
    max_context: usize,
    allow_equal: bool,
) -> Result<(), (StatusCode, Value)> {
    let over = if allow_equal {
        prompt_tokens > max_context
    } else {
        prompt_tokens >= max_context
    };
    if over {
        return Err((
            StatusCode::BAD_REQUEST,
            json!({
                "error": {
                    "message": format!(
                        "This model's maximum context length is {} tokens. However, your messages resulted in {} tokens.",
                        max_context, prompt_tokens
                    ),
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded"
                }
            }),
        ));
    }
    Ok(())
}

pub(crate) fn submit_error_response(err: crate::scheduler::SubmitError) -> (StatusCode, Value) {
    match err {
        crate::scheduler::SubmitError::QueueFull => (
            StatusCode::TOO_MANY_REQUESTS,
            json!({
                "error": {
                    "message": "server busy: request queue is full",
                    "type": "rate_limit_error"
                }
            }),
        ),
        crate::scheduler::SubmitError::Closed => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "error": {
                    "message": "inference engine is unavailable",
                    "type": "server_error"
                }
            }),
        ),
    }
}

pub struct AppState {
    pub scheduler: BatchSchedulerHandle,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub model_name: String,
    pub is_flash_next: bool,
    pub vision_config: Option<crate::config::VisionConfig>,
    pub telemetry: Arc<crate::telemetry::Telemetry>,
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
pub(crate) fn default_presence_penalty(_temperature: f32) -> f32 { 0.0 }
fn default_store() -> bool { true }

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
        Some("medium") => "medium",
        Some("xhigh") => "xhigh",
        _ => "high",
    }
}

pub(crate) fn format_reasoning_instruction(effort: &str, is_flash_next: bool) -> &'static str {
    if is_flash_next {
        match effort {
            "off" | "medium" => "",
            "low" => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            _ => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
        }
    } else {
        match effort {
            "off" => "Reasoning effort is set to off.",
            "low" => "Reasoning effort is set to low.",
            "xhigh" => "Reasoning effort is set to xhigh.",
            _ => "Reasoning effort is set to high.",
        }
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

/// Format a JSON value matching Python's `json.dumps(v, ensure_ascii=False)`
/// (default `", "` and `": "` separators, preserving object key order).
/// Matches Qwen4's official `encoding_qwen4.py` tool schema and parameter rendering.
pub(crate) fn format_json_python_style(v: &Value) -> String {
    let mut out = String::new();
    write_json_python_style(v, &mut out);
    out
}

fn write_json_python_style(v: &Value, out: &mut String) {
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
            if let Ok(s) = serde_json::to_string(v) {
                out.push_str(&s);
            }
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json_python_style(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if let Ok(ks) = serde_json::to_string(k) {
                    out.push_str(&ks);
                }
                out.push_str(": ");
                write_json_python_style(val, out);
            }
            out.push('}');
        }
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
        let s = format_json_python_style(&normalized);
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

pub(crate) fn render_tools_block_flash_next(tok: &Qwen4Tokenizer, tools: &[Value], out: &mut Vec<i32>) {
    out.extend(tok.encode_segment(
        "# Tools\n\nYou have access to the following functions:\n\n<tools>",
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
        out.extend(tok.encode_segment("\n", true));
        out.extend(tok.encode_segment(&s, false));
    }
    out.extend(tok.encode_segment(
        "\n</tools>\n\n\
         If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
         <tool_call>\n\
         <function=example_function_name>\n\
         <parameter=example_parameter_1>\n\
         value_1\n\
         </parameter>\n\
         <parameter=example_parameter_2>\n\
         This is the value for the second parameter\n\
         that can span\n\
         multiple lines\n\
         </parameter>\n\
         </function>\n\
         </tool_call>\n\n\
         <IMPORTANT>\n\
         Reminder:\n\
         - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
         - Required parameters MUST be specified\n\
         - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
         - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
         </IMPORTANT>",
        true,
    ));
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
            (stored.snapshot.seq_len(), stored.call_id_to_name.clone(), true)
        } else {
            (0, FxHashMap::default(), false)
        };

    let mut ids: Vec<i32> = Vec::new();
    let mut system_prefix_len: usize = 0;

    if !is_continuation {
        // 1. Leading system turn: reasoning effort + tools
        let r_inst = format_reasoning_instruction(effort, state.is_flash_next);
        ids.extend(tok.encode_segment("<|im_start|>system\n", true));
        if !r_inst.is_empty() {
            ids.extend(tok.encode_segment(r_inst, false));
        }
        if let Some(ref tools) = req.tools {
            if !tools.is_empty() {
                if !r_inst.is_empty() {
                    ids.extend(tok.encode_segment("\n\n", true));
                }
                if state.is_flash_next {
                    render_tools_block_flash_next(tok, tools, &mut ids);
                } else {
                    render_tools_block(tok, tools, &mut ids);
                }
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
        .route("/v1/telemetry", get(get_telemetry))
        .route("/telemetry", get(get_telemetry))
        .route("/health", get(health))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

async fn get_telemetry(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.telemetry.snapshot())
}

async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "owned_by": "qwen"
        }]
    }))
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if let Some(code) = crate::cuda::fatal_gpu_error_code() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "unhealthy",
                "reason": format!("fatal_cuda_error({})", code),
                "model": state.model_name,
                "api": "responses"
            })),
        )
            .into_response();
    }
    if !state.scheduler.is_healthy() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "unhealthy",
                "reason": "scheduler_stopped",
                "model": state.model_name,
                "api": "responses"
            })),
        )
            .into_response();
    }
    Json(json!({ "status": "ok", "model": state.model_name, "api": "responses" })).into_response()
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
        let prepared = match prepare_delta_tokens(&state, &req) {
            Ok(p) => p,
            Err((s, b)) => return (s, Json(b)).into_response(),
        };
        let total_prompt = prepared.1.saturating_add(prepared.0.len());
        if let Err((s, b)) = check_prompt_context(total_prompt, state.scheduler.max_context, false) {
            return (s, Json(b)).into_response();
        }
        let resp_id = gen_id("resp");
        let max_new = req.max_output_tokens.unwrap_or_else(crate::gen_defaults::max_tokens);
        let (temp, top_p) = crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p);
        let (tok_tx, tok_rx) = mpsc::unbounded_channel();
        let (fin_tx, fin_rx) = oneshot::channel();
        let delta_len = prepared.0.len();
        if let Err(e) = state.scheduler.submit(InferenceJob {
            resp_id: resp_id.clone(),
            previous_response_id: req.previous_response_id.clone(),
            delta_tokens: prepared.0,
            system_prefix_len: prepared.3,
            max_output_tokens: max_new,
            temperature: temp,
            top_p,
            presence_penalty: 0.0,
            store: req.store,
            ignore_eos: false,
            cache_prompt: true,
            cache_salt: None,
            images: Vec::new(),
            mrope_pos: None,
            rope_delta: 0,
            prompt_logprobs_tx: None,
            token_tx: tok_tx,
            finalize_tx: Some(fin_tx),
        }) {
            let (s, b) = submit_error_response(e);
            return (s, Json(b)).into_response();
        }
        let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let st = state.clone();
        tokio::spawn(async move {
            if let Err(e) = run_streaming(
                st,
                req,
                resp_id,
                delta_len,
                prepared.1,
                prepared.2,
                prepared.3,
                prepared.4,
                temp,
                tok_rx,
                fin_rx,
                tx.clone(),
            )
            .await
            {
                error!("Streaming error: {:?}", e);
                let _ = tx.send(Ok(Event::default().event("error").data(json!({"type": "error", "error": {"message": e.to_string()}}).to_string())));
            }
        });
        Sse::new(UnboundedReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response()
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
    check_prompt_context(cached_tokens.saturating_add(delta_len), state.scheduler.max_context, false)?;
    let max_new = req.max_output_tokens.unwrap_or_else(crate::gen_defaults::max_tokens);
    let resp_id = gen_id("resp");
    let created_at = unix_now();

    let (temperature, top_p) = crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p);
    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
    let (fin_tx, fin_rx) = oneshot::channel();
    state.scheduler.submit(InferenceJob {
        resp_id: resp_id.clone(),
        previous_response_id: req.previous_response_id.clone(),
        delta_tokens,
        system_prefix_len,
        max_output_tokens: max_new,
        temperature,
        top_p,
        presence_penalty: 0.0,
        store: req.store,
        ignore_eos: false,
        cache_prompt: true,
        cache_salt: None,
        images: Vec::new(),
        mrope_pos: None,
        rope_delta: 0,
        prompt_logprobs_tx: None,
        token_tx: tok_tx,
        finalize_tx: Some(fin_tx),
    }).map_err(submit_error_response)?;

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
                let status = if !output_items.is_empty() { "Tool calls" } else if eos { "Done" } else { "Limit" };
                state.telemetry.record_completed_request("responses", status, cached_tokens + delta_len, cached_tokens + prefix_cached, out_n, decode_tok_s, prefill_ms);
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

#[allow(clippy::too_many_arguments)]
async fn run_streaming(
    state: Arc<AppState>,
    req: CreateResponseRequest,
    resp_id: String,
    delta_len: usize,
    cached_tokens: usize,
    mut call_map: FxHashMap<String, String>,
    system_prefix_len: usize,
    thinking_open: bool,
    temp: f32,
    mut tok_rx: mpsc::UnboundedReceiver<JobEvent>,
    fin_rx: oneshot::Receiver<crate::scheduler::FinalizeHandle>,
    tx: mpsc::UnboundedSender<Result<Event, Infallible>>,
) -> anyhow::Result<()> {
    let created_at = unix_now();
    let mut seq = 0usize;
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

    let send_sse = |tx: &mpsc::UnboundedSender<Result<Event, Infallible>>, seq: &mut usize, ev: &str, mut p: Value| {
        p["type"] = Value::String(ev.to_string());
        p["sequence_number"] = json!(*seq);
        *seq += 1;
        let _ = tx.send(Ok(Event::default().event(ev).data(p.to_string())));
    };

    let init = json!({
        "id": resp_id, "object": "response", "created_at": created_at,
        "status": "in_progress", "model": req.model, "previous_response_id": req.previous_response_id, "output": []
    });
    send_sse(&tx, &mut seq, "response.created", json!({"response": init}));
    send_sse(&tx, &mut seq, "response.in_progress", json!({"response": init}));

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
                let status = if !tool_summaries.is_empty() { "Tool calls" } else if eos { "Done" } else { "Limit" };
                state.telemetry.record_completed_request("responses", status, cached_tokens + delta_len, cached_tokens + prefix_cached, out_n, decode_tok_s, prefill_ms);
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
    use crate::gen_defaults::test_support::lock_global_state;

    #[test]
    fn create_response_request_serde_and_defaults() {
        let _lock = lock_global_state();
        crate::gen_defaults::init(0.5, 0.88, 3072);

        let req: CreateResponseRequest = serde_json::from_str(r#"{"input":"hello"}"#).unwrap();
        assert!(req.store);
        assert!(!req.stream);
        assert_eq!(req.max_output_tokens.unwrap_or_else(crate::gen_defaults::max_tokens), 3072);
        assert_eq!(
            crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p),
            (0.5, 0.88)
        );

        let req2: CreateResponseRequest = serde_json::from_str(
            r#"{"input":"hello","temperature":-2.0,"top_p":1.8,"max_output_tokens":64,"store":false}"#,
        )
        .unwrap();
        assert!(!req2.store);
        assert_eq!(req2.max_output_tokens, Some(64));
        assert_eq!(
            crate::gen_defaults::sanitize_sampling(req2.temperature, req2.top_p),
            (0.0, 1.0)
        );

        crate::gen_defaults::init(
            crate::gen_defaults::DEFAULT_TEMPERATURE,
            crate::gen_defaults::DEFAULT_TOP_P,
            crate::gen_defaults::DEFAULT_MAX_TOKENS,
        );
    }

    #[test]
    fn extract_text_content_and_helpers() {
        assert_eq!(extract_text_content(&json!("plain")), "plain");
        assert_eq!(
            extract_text_content(&json!([
                {"type": "input_text", "text": "a"},
                {"type": "output_text", "text": "b"}
            ])),
            "ab"
        );
        assert_eq!(default_presence_penalty(0.0), 0.0);
        assert_eq!(default_presence_penalty(0.7), 0.0);
        assert_eq!(map_effort(Some("none")), "off");
        assert_eq!(map_effort(Some("off")), "off");
        assert_eq!(map_effort(Some("low")), "low");
        assert_eq!(map_effort(Some("medium")), "medium");
        assert_eq!(map_effort(Some("xhigh")), "xhigh");
        assert_eq!(map_effort(None), "high");
    }
}
