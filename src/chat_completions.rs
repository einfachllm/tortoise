use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{error, info, warn};

use crate::responses_api::{
    default_model, extract_text_content, gen_id, map_effort, render_tools_block, unix_now,
    AppState, DEFAULT_TEMPERATURE, DEFAULT_TOP_P,
};
use crate::scheduler::{InferenceJob, JobEvent};
use crate::tokenizer::{ParseEvent, Qwen4OutputParser, ENDOFTEXT_ID, IM_END_ID};

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    pub cache_prompt: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

fn resolve_effort(req: &ChatCompletionRequest) -> &'static str {
    if let Some(ref kwargs) = req.chat_template_kwargs {
        if kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
            return "off";
        }
    }
    map_effort(req.reasoning_effort.as_deref())
}

fn resolve_cache_prompt(req: &ChatCompletionRequest, headers: &HeaderMap) -> bool {
    if let Some(cp) = req.cache_prompt {
        return cp;
    }
    if let Some(hv) = headers.get("cache-prompt").and_then(|v| v.to_str().ok()) {
        if hv.eq_ignore_ascii_case("false") || hv == "0" {
            return false;
        }
    }
    true
}

fn prepare_chat_tokens(
    state: &AppState,
    req: &ChatCompletionRequest,
) -> (Vec<i32>, usize, bool) {
    let tok = &state.tokenizer;
    let effort = resolve_effort(req);
    let thinking_open = effort != "off";

    let mut ids: Vec<i32> = Vec::new();
    ids.extend(tok.encode_segment("<|im_start|>system\n", true));
    ids.extend(tok.encode_segment(&format!("Reasoning effort is set to {}.", effort), false));
    if let Some(ref tools) = req.tools {
        if !tools.is_empty() {
            ids.extend(tok.encode_segment("\n\n", true));
            render_tools_block(tok, tools, &mut ids);
        }
    }
    ids.extend(tok.encode_segment("<|im_end|>\n", true));

    let mut system_prefix_len = ids.len();
    let mut seen_non_system = false;

    for msg in &req.messages {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let text = msg.get("content").map(extract_text_content).unwrap_or_default();
        match role {
            "system" | "developer" => {
                ids.extend(tok.encode_segment("<|im_start|>system\n", true));
                ids.extend(tok.encode_segment(&text, false));
                ids.extend(tok.encode_segment("<|im_end|>\n", true));
                if !seen_non_system {
                    system_prefix_len = ids.len();
                }
            }
            "assistant" => {
                seen_non_system = true;
                let reasoning = msg
                    .get("reasoning_content")
                    .or_else(|| msg.get("reasoning"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>", true));
                if !reasoning.is_empty() {
                    ids.extend(tok.encode_segment(reasoning, false));
                }
                ids.extend(tok.encode_segment("</think>", true));
                if !text.is_empty() {
                    ids.extend(tok.encode_segment(text.trim(), false));
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let func = tc.get("function").unwrap_or(tc);
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let args_val: Value = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str(s).unwrap_or_else(|_| json!({}))
                            }
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        ids.extend(tok.encode_segment("<tool_call>\n", true));
                        let mut body = format!("<function={}>\n", name);
                        if let Some(obj) = args_val.as_object() {
                            for (k, v) in obj {
                                let vs = v
                                    .as_str()
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| v.to_string());
                                body.push_str(&format!("<parameter={}>\n{}\n</parameter>\n", k, vs));
                            }
                        }
                        body.push_str("</function>\n");
                        ids.extend(tok.encode_segment(&body, false));
                        ids.extend(tok.encode_segment("</tool_call>", true));
                    }
                }
                ids.extend(tok.encode_segment("<|im_end|>\n", true));
            }
            "tool" => {
                seen_non_system = true;
                ids.extend(tok.encode_segment("<|im_start|>tool\n", true));
                ids.extend(tok.encode_segment(&text, false));
                ids.extend(tok.encode_segment("\n<|im_end|>\n", true));
            }
            _ => {
                seen_non_system = true;
                ids.extend(tok.encode_segment("<|im_start|>user\n", true));
                ids.extend(tok.encode_segment(&text, false));
                ids.extend(tok.encode_segment("<|im_end|>\n", true));
            }
        }
    }

    ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>", true));
    if !thinking_open {
        ids.extend(tok.encode_segment("</think>", true));
    }

    (ids, system_prefix_len, thinking_open)
}

pub async fn create_chat_completion(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let cache_prompt = resolve_cache_prompt(&req, &headers);
    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);
        let st = state.clone();
        tokio::spawn(async move {
            if let Err(e) = run_chat_streaming(st, req, cache_prompt, tx.clone()).await {
                error!("Chat streaming error: {:?}", e);
                let _ = tx
                    .send(Ok(Event::default().data(
                        json!({"error": {"message": e.to_string()}}).to_string(),
                    )))
                    .await;
            }
        });
        Sse::new(ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        match run_chat_non_streaming(state, req, cache_prompt).await {
            Ok(v) => Json(v).into_response(),
            Err((s, b)) => (s, Json(b)).into_response(),
        }
    }
}

async fn run_chat_non_streaming(
    state: Arc<AppState>,
    req: ChatCompletionRequest,
    cache_prompt: bool,
) -> Result<Value, (StatusCode, Value)> {
    let (delta_tokens, system_prefix_len, thinking_open) = prepare_chat_tokens(&state, &req);
    let prompt_tokens = delta_tokens.len();
    let max_new = req.max_completion_tokens.or(req.max_tokens).unwrap_or(4096);
    let id = gen_id("chatcmpl");
    let created = unix_now();
    let ignore_eos = req.ignore_eos.unwrap_or(false);

    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
    state
        .scheduler
        .job_tx
        .send(InferenceJob {
            resp_id: id.clone(),
            previous_response_id: None,
            delta_tokens,
            system_prefix_len,
            max_output_tokens: max_new,
            temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
            top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
            store: false,
            ignore_eos,
            cache_prompt,
            cache_salt: None,
            prompt_logprobs_tx: None,
            token_tx: tok_tx,
            finalize_tx: None,
        })
        .map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": {"message": "scheduler closed"}}),
            )
        })?;

    let mut parser = Qwen4OutputParser::new(thinking_open, req.tools.as_deref());
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut completion_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut in_reasoning = thinking_open;
    let mut hit_eos = false;
    let mut prefix_cached_tokens = 0usize;

    while let Some(ev) = tok_rx.recv().await {
        match ev {
            JobEvent::Token(tok) => {
                completion_tokens += 1;
                for pev in parser.push_token(tok, &state.tokenizer) {
                    match pev {
                        ParseEvent::ThinkingStart => in_reasoning = true,
                        ParseEvent::ThinkingEnd => in_reasoning = false,
                        ParseEvent::ToolCall { name, arguments } => {
                            tool_calls.push(json!({
                                "id": gen_id("call"),
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments
                                }
                            }));
                        }
                        _ => {}
                    }
                }
                if in_reasoning {
                    reasoning_tokens += 1;
                }
            }
            JobEvent::Done {
                hit_eos: eos,
                prefill_ms,
                decode_tok_s,
                output_tokens,
                prefix_cached,
            } => {
                hit_eos = eos;
                prefix_cached_tokens = prefix_cached;
                let (_, truncated_tool_bytes) = parser.finish();
                if truncated_tool_bytes > 0 {
                    warn!(
                        "chat_done id={} truncated inside unclosed <tool_call> ({} bytes dropped at out={} tokens)",
                        id, truncated_tool_bytes, output_tokens
                    );
                }
                info!(
                    "chat_done id={} prompt={} cached={} prefill={:.1}ms out={} decode={:.1} tok/s",
                    id, prompt_tokens, prefix_cached, prefill_ms, output_tokens, decode_tok_s
                );
                break;
            }
            JobEvent::Error(m) => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": {"message": m}}),
                ));
            }
        }
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if hit_eos {
        "stop"
    } else {
        "length"
    };

    let mut message = json!({
        "role": "assistant",
        "content": parser.text_accum,
    });
    if !parser.thinking_accum.is_empty() {
        message["reasoning_content"] = json!(parser.thinking_accum);
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = json!(tool_calls);
    }

    Ok(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": prefix_cached_tokens
            },
            "completion_tokens_details": {
                "reasoning_tokens": reasoning_tokens
            }
        }
    }))
}

async fn send_chunk(tx: &mpsc::Sender<Result<Event, Infallible>>, payload: Value) -> bool {
    tx.send(Ok(Event::default().data(payload.to_string())))
        .await
        .is_ok()
}

async fn run_chat_streaming(
    state: Arc<AppState>,
    req: ChatCompletionRequest,
    cache_prompt: bool,
    tx: mpsc::Sender<Result<Event, Infallible>>,
) -> anyhow::Result<()> {
    let (delta_tokens, system_prefix_len, thinking_open) = prepare_chat_tokens(&state, &req);
    let prompt_tokens = delta_tokens.len();
    let max_new = req.max_completion_tokens.or(req.max_tokens).unwrap_or(4096);
    let id = gen_id("chatcmpl");
    let created = unix_now();
    let model = req.model.clone();
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);
    let ignore_eos = req.ignore_eos.unwrap_or(false);

    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
    state
        .scheduler
        .job_tx
        .send(InferenceJob {
            resp_id: id.clone(),
            previous_response_id: None,
            delta_tokens,
            system_prefix_len,
            max_output_tokens: max_new,
            temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
            top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
            store: false,
            ignore_eos,
            cache_prompt,
            cache_salt: None,
            prompt_logprobs_tx: None,
            token_tx: tok_tx,
            finalize_tx: None,
        })
        .map_err(|_| anyhow::anyhow!("scheduler closed"))?;

    let mut parser = Qwen4OutputParser::new(thinking_open, req.tools.as_deref());
    let mut completion_tokens = 0usize;
    let mut reasoning_tokens = 0usize;
    let mut in_reasoning = thinking_open;
    let mut hit_eos = false;
    let mut prefix_cached_tokens = 0usize;
    let mut tool_call_index = 0usize;
    let mut sent_role = false;

    while let Some(ev) = tok_rx.recv().await {
        match ev {
            JobEvent::Token(tok) => {
                completion_tokens += 1;
                if !sent_role {
                    sent_role = true;
                    if !send_chunk(
                        &tx,
                        json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": Value::Null
                            }]
                        }),
                    )
                    .await
                    {
                        return Ok(());
                    }
                }
                for pev in parser.push_token(tok, &state.tokenizer) {
                    match pev {
                        ParseEvent::ThinkingStart => in_reasoning = true,
                        ParseEvent::ThinkingDelta(s) => {
                            if !send_chunk(
                                &tx,
                                json!({
                                    "id": id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"reasoning_content": s},
                                        "finish_reason": Value::Null
                                    }]
                                }),
                            )
                            .await
                            {
                                return Ok(());
                            }
                        }
                        ParseEvent::ThinkingEnd => in_reasoning = false,
                        ParseEvent::TextDelta(s) => {
                            if !send_chunk(
                                &tx,
                                json!({
                                    "id": id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"content": s},
                                        "finish_reason": Value::Null
                                    }]
                                }),
                            )
                            .await
                            {
                                return Ok(());
                            }
                        }
                        ParseEvent::ToolCall { name, arguments } => {
                            let idx = tool_call_index;
                            tool_call_index += 1;
                            if !send_chunk(
                                &tx,
                                json!({
                                    "id": id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": idx,
                                                "id": gen_id("call"),
                                                "type": "function",
                                                "function": {
                                                    "name": name,
                                                    "arguments": arguments
                                                }
                                            }]
                                        },
                                        "finish_reason": Value::Null
                                    }]
                                }),
                            )
                            .await
                            {
                                return Ok(());
                            }
                        }
                    }
                }
                if in_reasoning {
                    reasoning_tokens += 1;
                }
            }
            JobEvent::Done {
                hit_eos: eos,
                prefill_ms,
                decode_tok_s,
                output_tokens,
                prefix_cached,
            } => {
                hit_eos = eos;
                prefix_cached_tokens = prefix_cached;
                let (finish_events, truncated_tool_bytes) = parser.finish();
                for pev in finish_events {
                    if let ParseEvent::TextDelta(s) = pev {
                        let _ = send_chunk(
                            &tx,
                            json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": s},
                                    "finish_reason": Value::Null
                                }]
                            }),
                        )
                        .await;
                    }
                }
                if truncated_tool_bytes > 0 {
                    warn!(
                        "chat_stream_done id={} truncated inside unclosed <tool_call> ({} bytes dropped at out={} tokens)",
                        id, truncated_tool_bytes, output_tokens
                    );
                }
                info!(
                    "chat_stream_done id={} prompt={} cached={} prefill={:.1}ms out={} decode={:.1} tok/s",
                    id, prompt_tokens, prefix_cached, prefill_ms, output_tokens, decode_tok_s
                );
                break;
            }
            JobEvent::Error(m) => {
                let _ = send_chunk(&tx, json!({"error": {"message": m}})).await;
                return Ok(());
            }
        }
    }

    let finish_reason = if tool_call_index > 0 {
        "tool_calls"
    } else if hit_eos {
        "stop"
    } else {
        "length"
    };

    let _ = send_chunk(
        &tx,
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }]
        }),
    )
    .await;

    if include_usage {
        let _ = send_chunk(
            &tx,
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": prefix_cached_tokens
                    },
                    "completion_tokens_details": {
                        "reasoning_tokens": reasoning_tokens
                    }
                }
            }),
        )
        .await;
    }

    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    Ok(())
}

// ============================================================================
// OpenAI Legacy Completions API (/v1/completions)
// Supports string or raw token-ID prompts, streaming + include_usage, cache_salt,
// ignore_eos, and echo=true + logprobs (teacher-forced prompt NLL for fidelity).
// ============================================================================

#[derive(Deserialize)]
#[serde(untagged)]
enum CompletionPrompt {
    Text(String),
    Tokens(Vec<i32>),
    TextList(Vec<String>),
}

#[derive(Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: CompletionPrompt,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    pub echo: Option<bool>,
    #[serde(default)]
    pub logprobs: Option<u32>,
    #[serde(default)]
    pub cache_prompt: Option<bool>,
    #[serde(default)]
    pub cache_salt: Option<String>,
}

pub async fn create_completion(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let model = req.model.clone().unwrap_or_else(|| "Qwen/Qwen4-35B-A3B-NVFP4".to_string());
    let delta_tokens: Vec<i32> = match &req.prompt {
        CompletionPrompt::Text(s) => state.tokenizer.encode_segment(s, true),
        CompletionPrompt::Tokens(ids) => ids.clone(),
        CompletionPrompt::TextList(v) => v.first().map(|s| state.tokenizer.encode_segment(s, true)).unwrap_or_default(),
    };
    if delta_tokens.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "empty prompt", "type": "invalid_request_error"}})),
        )
            .into_response();
    }

    let id = gen_id("cmpl");
    let created = unix_now();
    let prompt_tokens = delta_tokens.len();

    // Teacher-forced prompt logprobs path (echo=true && logprobs.is_some())
    if req.echo.unwrap_or(false) && req.logprobs.is_some() {
        let (lp_tx, lp_rx) = tokio::sync::oneshot::channel();
        let (tok_tx, _tok_rx) = mpsc::unbounded_channel();
        if state
            .scheduler
            .job_tx
            .send(InferenceJob {
                resp_id: id.clone(),
                previous_response_id: None,
                delta_tokens,
                system_prefix_len: 0,
                max_output_tokens: 1,
                temperature: 0.0,
                top_p: 1.0,
                store: false,
                ignore_eos: true,
                cache_prompt: false,
                cache_salt: None,
                prompt_logprobs_tx: Some(lp_tx),
                token_tx: tok_tx,
                finalize_tx: None,
            })
            .is_err()
        {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "scheduler closed"}})),
            )
                .into_response();
        }
        return match lp_rx.await {
            Ok(Ok(token_logprobs)) => Json(json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": "",
                    "logprobs": {
                        "token_logprobs": token_logprobs
                    },
                    "finish_reason": "length"
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 0,
                    "total_tokens": prompt_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": 0
                    }
                }
            }))
            .into_response(),
            Ok(Err(e)) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": e}})),
            )
                .into_response(),
            Err(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": "prompt_logprobs channel closed"}})),
            )
                .into_response(),
        };
    }

    let max_new = req.max_tokens.unwrap_or(16).clamp(1, 32768);
    let ignore_eos = req.ignore_eos.unwrap_or(false);
    let cache_prompt = req.cache_prompt.unwrap_or(true);
    let cache_salt = req.cache_salt.clone();
    // For salted prefill pairs (e.g. RigMark cold/replay), snapshot at N-1 so exact-match replay hits N-1 cached tokens.
    let system_prefix_len = if cache_prompt && cache_salt.is_some() && prompt_tokens >= 1024 {
        prompt_tokens - 1
    } else {
        0
    };
    let temperature = req.temperature.unwrap_or(0.0);
    let top_p = req.top_p.unwrap_or(DEFAULT_TOP_P);
    let include_usage = req.stream_options.as_ref().map(|o| o.include_usage).unwrap_or(false);

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);
        let state_clone = state.clone();
        tokio::spawn(async move {
            let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
            if state_clone
                .scheduler
                .job_tx
                .send(InferenceJob {
                    resp_id: id.clone(),
                    previous_response_id: None,
                    delta_tokens,
                    system_prefix_len,
                    max_output_tokens: max_new,
                    temperature,
                    top_p,
                    store: false,
                    ignore_eos,
                    cache_prompt,
                    cache_salt,
                    prompt_logprobs_tx: None,
                    token_tx: tok_tx,
                    finalize_tx: None,
                })
                .is_err()
            {
                let _ = send_chunk(&tx, json!({"error": {"message": "scheduler closed"}})).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
            let mut completion_tokens = 0usize;
            let mut hit_eos = false;
            let mut prefix_cached_tokens = 0usize;
            while let Some(ev) = tok_rx.recv().await {
                match ev {
                    JobEvent::Token(tok_id) => {
                        if !ignore_eos && (tok_id == IM_END_ID || tok_id == ENDOFTEXT_ID) {
                            hit_eos = true;
                            continue;
                        }
                        completion_tokens += 1;
                        let piece = String::from_utf8_lossy(state_clone.tokenizer.decode_token_bytes(tok_id)).into_owned();
                        let _ = send_chunk(
                            &tx,
                            json!({
                                "id": id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "text": piece,
                                    "logprobs": Value::Null,
                                    "finish_reason": Value::Null
                                }]
                            }),
                        )
                        .await;
                    }
                    JobEvent::Done { hit_eos: eos, prefix_cached, .. } => {
                        hit_eos = hit_eos || eos;
                        prefix_cached_tokens = prefix_cached;
                        break;
                    }
                    JobEvent::Error(e) => {
                        let _ = send_chunk(&tx, json!({"error": {"message": e}})).await;
                        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                        return;
                    }
                }
            }
            let finish_reason = if hit_eos { "stop" } else { "length" };
            let _ = send_chunk(
                &tx,
                json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "logprobs": Value::Null,
                        "finish_reason": finish_reason
                    }]
                }),
            )
            .await;
            if include_usage {
                let _ = send_chunk(
                    &tx,
                    json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": prefix_cached_tokens
                            }
                        }
                    }),
                )
                .await;
            }
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        let stream = ReceiverStream::new(rx);
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
    if state
        .scheduler
        .job_tx
        .send(InferenceJob {
            resp_id: id.clone(),
            previous_response_id: None,
            delta_tokens,
            system_prefix_len,
            max_output_tokens: max_new,
            temperature,
            top_p,
            store: false,
            ignore_eos,
            cache_prompt,
            cache_salt,
            prompt_logprobs_tx: None,
            token_tx: tok_tx,
            finalize_tx: None,
        })
        .is_err()
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": "scheduler closed"}})),
        )
            .into_response();
    }

    let mut out_ids: Vec<i32> = Vec::new();
    let mut hit_eos = false;
    let mut prefix_cached_tokens = 0usize;
    while let Some(ev) = tok_rx.recv().await {
        match ev {
            JobEvent::Token(tok_id) => {
                if !ignore_eos && (tok_id == IM_END_ID || tok_id == ENDOFTEXT_ID) {
                    hit_eos = true;
                    continue;
                }
                out_ids.push(tok_id);
            }
            JobEvent::Done { hit_eos: eos, prefix_cached, .. } => {
                hit_eos = hit_eos || eos;
                prefix_cached_tokens = prefix_cached;
                break;
            }
            JobEvent::Error(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": e}})),
                )
                    .into_response();
            }
        }
    }
    let mut bytes = Vec::new();
    for &tid in &out_ids {
        bytes.extend_from_slice(state.tokenizer.decode_token_bytes(tid));
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let completion_tokens = out_ids.len();
    let finish_reason = if hit_eos { "stop" } else { "length" };
    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "text": text,
            "logprobs": Value::Null,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": prefix_cached_tokens
            }
        }
    }))
    .into_response()
}

#[derive(Deserialize)]
pub struct TokenizeRequest {
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub add_special_tokens: Option<bool>,
}

pub async fn tokenize_text(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    let text = req.prompt.or(req.content).unwrap_or_default();
    let allow_special = req.add_special_tokens.unwrap_or(false);
    let tokens = state.tokenizer.encode_segment(&text, allow_special);
    let count = tokens.len();
    Json(json!({
        "tokens": tokens,
        "count": count
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn req(v: Value) -> ChatCompletionRequest {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn minimal_request_gets_defaults() {
        let r = req(json!({"messages": [{"role": "user", "content": "hi"}]}));
        assert_eq!(r.model, default_model());
        assert!(!r.stream && r.tools.is_none() && r.cache_prompt.is_none());
    }

    #[test]
    fn effort_honours_enable_thinking_false() {
        let r = req(json!({"messages": [], "reasoning_effort": "xhigh",
                           "chat_template_kwargs": {"enable_thinking": false}}));
        assert_eq!(resolve_effort(&r), "off");
        let r = req(json!({"messages": [], "reasoning_effort": "low"}));
        assert_eq!(resolve_effort(&r), "low");
        let r = req(json!({"messages": [], "chat_template_kwargs": {"enable_thinking": true}}));
        assert_eq!(resolve_effort(&r), "high");
    }

    #[test]
    fn cache_prompt_body_overrides_header() {
        let mut h = HeaderMap::new();
        assert!(resolve_cache_prompt(&req(json!({"messages": []})), &h));
        h.insert("cache-prompt", "FALSE".parse().unwrap());
        assert!(!resolve_cache_prompt(&req(json!({"messages": []})), &h));
        h.insert("cache-prompt", "0".parse().unwrap());
        assert!(!resolve_cache_prompt(&req(json!({"messages": []})), &h));
        assert!(resolve_cache_prompt(&req(json!({"messages": [], "cache_prompt": true})), &h));
        h.insert("cache-prompt", "true".parse().unwrap());
        assert!(!resolve_cache_prompt(&req(json!({"messages": [], "cache_prompt": false})), &h));
    }
}
