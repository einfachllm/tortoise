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
    default_model, default_presence_penalty, extract_text_content, format_json_python_style,
    format_reasoning_instruction, gen_id, map_effort, render_tools_block,
    render_tools_block_flash_next, unix_now, AppState,
};
use crate::scheduler::{InferenceJob, JobEvent};
use crate::tokenizer::{ParseEvent, Qwen4OutputParser, Utf8Stream, ENDOFTEXT_ID, IM_END_ID};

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
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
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
        if req.reasoning_effort.is_none() {
            if let Some(kw_eff) = kwargs.get("reasoning_effort").and_then(|v| v.as_str()) {
                return map_effort(Some(kw_eff));
            }
        }
    }
    map_effort(req.reasoning_effort.as_deref())
}

fn resolve_preserve_thinking(req: &ChatCompletionRequest) -> bool {
    if let Some(ref kwargs) = req.chat_template_kwargs {
        if let Some(p) = kwargs.get("preserve_thinking").and_then(|v| v.as_bool()) {
            return p;
        }
    }
    req.preserve_thinking.unwrap_or(true)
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

fn build_mrope_positions(
    ids: &[i32],
    images: &[crate::arch::qwen4_vision::Qwen4ImageInput],
) -> (Vec<[i32; 3]>, i32) {
    let mut mrope = Vec::with_capacity(ids.len());
    let mut pos: i32 = 0;
    let mut img_idx: usize = 0;
    let mut i = 0usize;
    while i < ids.len() {
        if (ids[i] == crate::tokenizer::IMAGE_PAD_ID || ids[i] == crate::tokenizer::VIDEO_PAD_ID)
            && img_idx < images.len()
        {
            let img = &images[img_idx];
            let mh = img.merged_h() as i32;
            let mw = img.merged_w() as i32;
            let expected = (mh * mw) as usize;
            for r in 0..mh {
                for c in 0..mw {
                    mrope.push([pos, pos + r, pos + c]);
                }
            }
            pos += mh.max(mw).max(1);
            img_idx += 1;
            i += expected;
        } else {
            mrope.push([pos, pos, pos]);
            pos += 1;
            i += 1;
        }
    }
    let rope_delta = pos - (ids.len() as i32);
    (mrope, rope_delta)
}

fn encode_multimodal_user_content(
    state: &AppState,
    content: &Value,
    ids: &mut Vec<i32>,
    images: &mut Vec<crate::arch::qwen4_vision::Qwen4ImageInput>,
) -> Result<(), (StatusCode, Value)> {
    let tok = &state.tokenizer;
    match content {
        Value::String(s) => {
            ids.extend(tok.encode_segment(s, false));
            Ok(())
        }
        Value::Array(parts) => {
            for part in parts {
                let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if ptype == "image_url" || ptype == "image" || part.get("image_url").is_some() {
                    let Some(ref vcfg) = state.vision_config else {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            json!({"error": {"message": "This model does not have a vision encoder loaded", "type": "invalid_request_error"}}),
                        ));
                    };
                    let url = part
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                        .or_else(|| part.get("url").and_then(|u| u.as_str()))
                        .ok_or_else(|| (
                            StatusCode::BAD_REQUEST,
                            json!({"error": {"message": "Missing image_url.url in multimodal message", "type": "invalid_request_error"}}),
                        ))?;
                    let img = crate::arch::qwen4_vision::preprocess_qwen4_image_url(url, vcfg).map_err(|e| (
                        StatusCode::BAD_REQUEST,
                        json!({"error": {"message": format!("Failed to process image_url: {}", e), "type": "invalid_request_error"}}),
                    ))?;
                    let n_toks = img.num_merged_tokens();
                    ids.push(crate::tokenizer::VISION_START_ID);
                    ids.resize(ids.len() + n_toks, crate::tokenizer::IMAGE_PAD_ID);
                    ids.push(crate::tokenizer::VISION_END_ID);
                    images.push(img);
                } else if ptype == "video_url" || ptype == "video" || part.get("video_url").is_some() {
                    let Some(ref vcfg) = state.vision_config else {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            json!({"error": {"message": "This model does not have a vision encoder loaded", "type": "invalid_request_error"}}),
                        ));
                    };
                    let frames = if let Some(arr) = part.get("video").and_then(|v| v.as_array()) {
                        let urls: Vec<String> = arr
                            .iter()
                            .filter_map(|v| {
                                v.as_str()
                                    .or_else(|| v.get("url").and_then(|u| u.as_str()))
                                    .map(|s| s.to_string())
                            })
                            .collect();
                        crate::arch::qwen4_vision::preprocess_qwen4_video_frames(&urls, vcfg)
                    } else {
                        let url = part
                            .get("video_url")
                            .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                            .or_else(|| part.get("video").and_then(|v| v.as_str()))
                            .or_else(|| part.get("url").and_then(|u| u.as_str()))
                            .ok_or_else(|| (
                                StatusCode::BAD_REQUEST,
                                json!({"error": {"message": "Missing video_url.url in multimodal message", "type": "invalid_request_error"}}),
                            ))?;
                        crate::arch::qwen4_vision::preprocess_qwen4_video_url(url, vcfg)
                    }
                    .map_err(|e| (
                        StatusCode::BAD_REQUEST,
                        json!({"error": {"message": format!("Failed to process video: {}", e), "type": "invalid_request_error"}}),
                    ))?;
                    for (ts_sec, frame_img) in frames {
                        let ts_tag = format!("<{:.1} seconds>", ts_sec);
                        ids.extend(tok.encode_segment(&ts_tag, false));
                        let n_toks = frame_img.num_merged_tokens();
                        ids.push(crate::tokenizer::VISION_START_ID);
                        ids.resize(ids.len() + n_toks, crate::tokenizer::VIDEO_PAD_ID);
                        ids.push(crate::tokenizer::VISION_END_ID);
                        images.push(frame_img);
                    }
                } else if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    ids.extend(tok.encode_segment(t, false));
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[allow(clippy::type_complexity)]
fn prepare_chat_tokens(
    state: &AppState,
    req: &ChatCompletionRequest,
) -> Result<(Vec<i32>, usize, bool, Vec<crate::arch::qwen4_vision::Qwen4ImageInput>, Option<Vec<[i32; 3]>>, i32), (StatusCode, Value)> {
    if state.is_flash_next {
        return prepare_chat_tokens_flash_next(state, req);
    }
    let tok = &state.tokenizer;
    let effort = resolve_effort(req);
    let thinking_open = effort != "off";

    let mut ids: Vec<i32> = Vec::new();
    let mut images: Vec<crate::arch::qwen4_vision::Qwen4ImageInput> = Vec::new();
    ids.extend(tok.encode_segment("<|im_start|>system\n", true));
    ids.extend(tok.encode_segment(format_reasoning_instruction(effort, false), false));
    if let Some(ref tools) = req.tools {
        if !tools.is_empty() {
            ids.extend(tok.encode_segment("\n\n", true));
            render_tools_block(tok, tools, &mut ids);
        }
    }
    ids.extend(tok.encode_segment("<|im_end|>\n", true));

    let mut system_prefix_len = ids.len();
    let mut seen_non_system = false;
    let preserve_thinking = resolve_preserve_thinking(req);
    let last_user_idx = req
        .messages
        .iter()
        .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));

    for (msg_idx, msg) in req.messages.iter().enumerate() {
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
                let keep_reasoning = preserve_thinking
                    || last_user_idx.map(|u| msg_idx > u).unwrap_or(false);
                let reasoning = if keep_reasoning {
                    msg.get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                } else {
                    ""
                };
                ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>", true));
                if !reasoning.is_empty() {
                    ids.extend(tok.encode_segment(reasoning, false));
                }
                ids.extend(tok.encode_segment("</think>", true));
                let trimmed_text = text.trim();
                if !trimmed_text.is_empty() {
                    ids.extend(tok.encode_segment(trimmed_text, false));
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
                                    .unwrap_or_else(|| format_json_python_style(v));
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
                if let Some(content) = msg.get("content") {
                    encode_multimodal_user_content(state, content, &mut ids, &mut images)?;
                }
                ids.extend(tok.encode_segment("<|im_end|>\n", true));
            }
        }
    }

    ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>", true));
    if !thinking_open {
        ids.extend(tok.encode_segment("</think>", true));
    }

    let (mrope_pos, rope_delta) = if !images.is_empty() {
        let (mp, rd) = build_mrope_positions(&ids, &images);
        (Some(mp), rd)
    } else {
        (None, 0)
    };

    Ok((ids, system_prefix_len, thinking_open, images, mrope_pos, rope_delta))
}

/// Exact `chat_template.jinja` renderer for `Qwen3.8-Flash-Next` (`qwen4_exp`), with multimodal Vision/Video + `preserve_thinking`.
#[allow(clippy::type_complexity)]
fn prepare_chat_tokens_flash_next(
    state: &AppState,
    req: &ChatCompletionRequest,
) -> Result<(Vec<i32>, usize, bool, Vec<crate::arch::qwen4_vision::Qwen4ImageInput>, Option<Vec<[i32; 3]>>, i32), (StatusCode, Value)> {
    let tok = &state.tokenizer;
    let effort = resolve_effort(req);
    let thinking_open = effort != "off";
    let preserve_thinking = resolve_preserve_thinking(req);
    let r_inst = format_reasoning_instruction(effort, true);
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());

    // Collect leading system/developer message text (merged into the single system turn)
    let mut leading_sys_parts: Vec<String> = Vec::new();
    let mut first_non_sys = 0usize;
    for msg in &req.messages {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        if role == "system" || role == "developer" {
            let t = msg.get("content").map(extract_text_content).unwrap_or_default();
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                leading_sys_parts.push(trimmed.to_string());
            }
            first_non_sys += 1;
        } else {
            break;
        }
    }
    let leading_sys = leading_sys_parts.join("\n\n");

    let mut ids: Vec<i32> = Vec::new();
    if has_tools || !r_inst.is_empty() || !leading_sys.is_empty() {
        ids.extend(tok.encode_segment("<|im_start|>system\n", true));
        let mut need_sep = false;
        if !r_inst.is_empty() {
            ids.extend(tok.encode_segment(r_inst, false));
            need_sep = true;
        }
        if has_tools {
            if need_sep {
                ids.extend(tok.encode_segment("\n\n", true));
            }
            render_tools_block_flash_next(tok, req.tools.as_ref().unwrap(), &mut ids);
            need_sep = true;
        }
        if !leading_sys.is_empty() {
            if need_sep {
                ids.extend(tok.encode_segment("\n\n", true));
            }
            ids.extend(tok.encode_segment(&leading_sys, false));
        }
        ids.extend(tok.encode_segment("<|im_end|>\n", true));
    }

    let system_prefix_len = ids.len();
    let mut images: Vec<crate::arch::qwen4_vision::Qwen4ImageInput> = Vec::new();
    let rest = &req.messages[first_non_sys..];
    let last_user_idx = rest
        .iter()
        .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));
    for (i, msg) in rest.iter().enumerate() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let text = msg.get("content").map(extract_text_content).unwrap_or_default();
        let trimmed = text.trim();
        match role {
            "system" | "developer" => {
                ids.extend(tok.encode_segment("<|im_start|>system\n", true));
                ids.extend(tok.encode_segment(trimmed, false));
                ids.extend(tok.encode_segment("<|im_end|>\n", true));
            }
            "assistant" => {
                let keep_reasoning = preserve_thinking
                    || last_user_idx.map(|u| i > u).unwrap_or(false);
                let reasoning = if keep_reasoning {
                    msg.get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                } else {
                    ""
                };
                ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>\n", true));
                if !reasoning.is_empty() {
                    ids.extend(tok.encode_segment(reasoning, false));
                }
                ids.extend(tok.encode_segment("\n</think>\n\n", true));
                if !trimmed.is_empty() {
                    ids.extend(tok.encode_segment(trimmed, false));
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for (tc_idx, tc) in tcs.iter().enumerate() {
                        let func = tc.get("function").unwrap_or(tc);
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let args_val: Value = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str(s).unwrap_or_else(|_| json!({}))
                            }
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        if tc_idx == 0 {
                            if !trimmed.is_empty() {
                                ids.extend(tok.encode_segment("\n\n<tool_call>\n", true));
                            } else {
                                ids.extend(tok.encode_segment("<tool_call>\n", true));
                            }
                        } else {
                            ids.extend(tok.encode_segment("\n<tool_call>\n", true));
                        }
                        let mut body = format!("<function={}>\n", name);
                        if let Some(obj) = args_val.as_object() {
                            for (k, v) in obj {
                                let vs = v
                                    .as_str()
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| serde_json::to_string(v).unwrap_or_default());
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
                let prev_is_tool = i > 0
                    && rest[i - 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                let next_is_tool = i + 1 < rest.len()
                    && rest[i + 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                if !prev_is_tool {
                    ids.extend(tok.encode_segment("<|im_start|>user", true));
                }
                ids.extend(tok.encode_segment("\n<tool_response>\n", true));
                ids.extend(tok.encode_segment(trimmed, false));
                ids.extend(tok.encode_segment("\n</tool_response>", true));
                if !next_is_tool {
                    ids.extend(tok.encode_segment("<|im_end|>\n", true));
                }
            }
            _ => {
                ids.extend(tok.encode_segment("<|im_start|>user\n", true));
                if let Some(content) = msg.get("content") {
                    encode_multimodal_user_content(state, content, &mut ids, &mut images)?;
                }
                ids.extend(tok.encode_segment("<|im_end|>\n", true));
            }
        }
    }

    if thinking_open {
        ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>\n", true));
    } else {
        ids.extend(tok.encode_segment("<|im_start|>assistant\n<think>\n\n</think>\n\n", true));
    }

    let (mrope_pos, rope_delta) = if !images.is_empty() {
        let (mp, rd) = build_mrope_positions(&ids, &images);
        (Some(mp), rd)
    } else {
        (None, 0)
    };

    Ok((ids, system_prefix_len, thinking_open, images, mrope_pos, rope_delta))
}

pub async fn create_chat_completion(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let cache_prompt = resolve_cache_prompt(&req, &headers);
    if req.stream {
        let (delta_tokens, system_prefix_len, thinking_open, images, mrope_pos, rope_delta) = match prepare_chat_tokens(&state, &req) {
            Ok(v) => v,
            Err((s, b)) => return (s, Json(b)).into_response(),
        };
        let prompt_tokens = delta_tokens.len();
        if let Err((s, b)) = crate::responses_api::check_prompt_context(
            prompt_tokens,
            state.scheduler.max_context,
            false,
        ) {
            return (s, Json(b)).into_response();
        }
        let max_new = req
            .max_completion_tokens
            .or(req.max_tokens)
            .unwrap_or_else(crate::gen_defaults::max_tokens);
        let id = gen_id("chatcmpl");
        let ignore_eos = req.ignore_eos.unwrap_or(false);
        let (temperature, top_p) = crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p);
        let presence_penalty = req
            .presence_penalty
            .unwrap_or_else(|| default_presence_penalty(temperature))
            .clamp(-2.0, 2.0);
        let (tok_tx, tok_rx) = mpsc::unbounded_channel();
        if let Err(e) = state.scheduler.submit(InferenceJob {
            resp_id: id.clone(),
            previous_response_id: None,
            delta_tokens,
            system_prefix_len,
            max_output_tokens: max_new,
            temperature,
            top_p,
            presence_penalty,
            store: false,
            ignore_eos,
            cache_prompt,
            cache_salt: None,
            images,
            mrope_pos,
            rope_delta,
            prompt_logprobs_tx: None,
            token_tx: tok_tx,
            finalize_tx: None,
        }) {
            let (s, b) = crate::responses_api::submit_error_response(e);
            return (s, Json(b)).into_response();
        }
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);
        let st = state.clone();
        tokio::spawn(async move {
            if let Err(e) = run_chat_streaming(st, req, id, prompt_tokens, thinking_open, tok_rx, tx.clone()).await {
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
    let (delta_tokens, system_prefix_len, thinking_open, images, mrope_pos, rope_delta) = prepare_chat_tokens(&state, &req)?;
    let prompt_tokens = delta_tokens.len();
    crate::responses_api::check_prompt_context(prompt_tokens, state.scheduler.max_context, false)?;
    let max_new = req.max_completion_tokens.or(req.max_tokens).unwrap_or_else(crate::gen_defaults::max_tokens);
    let id = gen_id("chatcmpl");
    let created = unix_now();
    let ignore_eos = req.ignore_eos.unwrap_or(false);

    let (temperature, top_p) = crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p);
    let presence_penalty = req
        .presence_penalty
        .unwrap_or_else(|| default_presence_penalty(temperature))
        .clamp(-2.0, 2.0);
    let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
    state
        .scheduler
        .submit(InferenceJob {
            resp_id: id.clone(),
            previous_response_id: None,
            delta_tokens,
            system_prefix_len,
            max_output_tokens: max_new,
            temperature,
            top_p,
            presence_penalty,
            store: false,
            ignore_eos,
            cache_prompt,
            cache_salt: None,
            images,
            mrope_pos,
            rope_delta,
            prompt_logprobs_tx: None,
            token_tx: tok_tx,
            finalize_tx: None,
        })
        .map_err(crate::responses_api::submit_error_response)?;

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
                let status = if !tool_calls.is_empty() { "Tool calls" } else if eos { "Done" } else { "Limit" };
                state.telemetry.record_completed_request("chat", status, prompt_tokens, prefix_cached, output_tokens, decode_tok_s, prefill_ms);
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
    id: String,
    prompt_tokens: usize,
    thinking_open: bool,
    mut tok_rx: mpsc::UnboundedReceiver<JobEvent>,
    tx: mpsc::Sender<Result<Event, Infallible>>,
) -> anyhow::Result<()> {
    let created = unix_now();
    let model = req.model.clone();
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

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
                let status = if tool_call_index > 0 { "Tool calls" } else if eos { "Done" } else { "Limit" };
                state.telemetry.record_completed_request("chat", status, prompt_tokens, prefix_cached, output_tokens, decode_tok_s, prefill_ms);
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
    pub presence_penalty: Option<f32>,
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

fn validate_prompt_token_ids(tokens: &[i32]) -> Result<(), String> {
    if let Some(&bad) = tokens
        .iter()
        .find(|&&id| id < 0 || id as usize >= crate::arch::VOCAB_SIZE)
    {
        return Err(format!(
            "prompt token ID {} is out of range (valid: 0..{})",
            bad,
            crate::arch::VOCAB_SIZE
        ));
    }
    Ok(())
}

pub async fn create_completion(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let model = req.model.clone().unwrap_or_else(|| "Qwen/Qwen4-35B-A3B-NVFP4".to_string());
    let delta_tokens: Vec<i32> = match &req.prompt {
        CompletionPrompt::Text(s) => state.tokenizer.encode_segment(s, true),
        CompletionPrompt::Tokens(ids) => {
            if let Err(message) = validate_prompt_token_ids(ids) {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": message, "type": "invalid_request_error"}})),
                )
                    .into_response();
            }
            ids.clone()
        }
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
        if let Err((s, b)) = crate::responses_api::check_prompt_context(
            prompt_tokens,
            state.scheduler.max_context,
            true,
        ) {
            return (s, Json(b)).into_response();
        }
        let (lp_tx, lp_rx) = tokio::sync::oneshot::channel();
        let (tok_tx, _tok_rx) = mpsc::unbounded_channel();
        if let Err(e) = state.scheduler.submit(InferenceJob {
            resp_id: id.clone(),
            previous_response_id: None,
            delta_tokens,
            system_prefix_len: 0,
            max_output_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            presence_penalty: 0.0,
            store: false,
            ignore_eos: true,
            cache_prompt: false,
            cache_salt: None,
            images: Vec::new(),
            mrope_pos: None,
            rope_delta: 0,
            prompt_logprobs_tx: Some(lp_tx),
            token_tx: tok_tx,
            finalize_tx: None,
        }) {
            let (s, b) = crate::responses_api::submit_error_response(e);
            return (s, Json(b)).into_response();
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
    let temperature = crate::gen_defaults::sanitize_temperature(Some(req.temperature.unwrap_or(0.0)));
    let top_p = crate::gen_defaults::sanitize_top_p(req.top_p);
    let presence_penalty = req
        .presence_penalty
        .unwrap_or_else(|| default_presence_penalty(temperature))
        .clamp(-2.0, 2.0);
    let include_usage = req.stream_options.as_ref().map(|o| o.include_usage).unwrap_or(false);

    if let Err((s, b)) = crate::responses_api::check_prompt_context(
        prompt_tokens,
        state.scheduler.max_context,
        false,
    ) {
        return (s, Json(b)).into_response();
    }

    if req.stream {
        let (tok_tx, mut tok_rx) = mpsc::unbounded_channel();
        if let Err(e) = state.scheduler.submit(InferenceJob {
            resp_id: id.clone(),
            previous_response_id: None,
            delta_tokens,
            system_prefix_len,
            max_output_tokens: max_new,
            temperature,
            top_p,
            presence_penalty,
            store: false,
            ignore_eos,
            cache_prompt,
            cache_salt,
            images: Vec::new(),
            mrope_pos: None,
            rope_delta: 0,
            prompt_logprobs_tx: None,
            token_tx: tok_tx,
            finalize_tx: None,
        }) {
            let (s, b) = crate::responses_api::submit_error_response(e);
            return (s, Json(b)).into_response();
        }
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);
        let state_clone = state.clone();
        tokio::spawn(async move {
            let mut completion_tokens = 0usize;
            let mut hit_eos = false;
            let mut prefix_cached_tokens = 0usize;
            let mut utf8 = Utf8Stream::default();
            while let Some(ev) = tok_rx.recv().await {
                match ev {
                    JobEvent::Token(tok_id) => {
                        if !ignore_eos && (tok_id == IM_END_ID || tok_id == ENDOFTEXT_ID) {
                            hit_eos = true;
                            continue;
                        }
                        completion_tokens += 1;
                        let piece = utf8.push(state_clone.tokenizer.decode_token_bytes(tok_id));
                        if !piece.is_empty() {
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
                    }
                    JobEvent::Done { hit_eos: eos, prefill_ms, decode_tok_s, output_tokens, prefix_cached } => {
                        let tail = utf8.flush();
                        if !tail.is_empty() {
                            let _ = send_chunk(
                                &tx,
                                json!({
                                    "id": id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model,
                                    "choices": [{
                                        "index": 0,
                                        "text": tail,
                                        "logprobs": Value::Null,
                                        "finish_reason": Value::Null
                                    }]
                                }),
                            )
                            .await;
                        }
                        hit_eos = hit_eos || eos;
                        prefix_cached_tokens = prefix_cached;
                        let status = if hit_eos { "Done" } else { "Limit" };
                        state.telemetry.record_completed_request("completions", status, prompt_tokens, prefix_cached, output_tokens, decode_tok_s, prefill_ms);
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
    if let Err(e) = state.scheduler.submit(InferenceJob {
        resp_id: id.clone(),
        previous_response_id: None,
        delta_tokens,
        system_prefix_len,
        max_output_tokens: max_new,
        temperature,
        top_p,
        presence_penalty,
        store: false,
        ignore_eos,
        cache_prompt,
        cache_salt,
        images: Vec::new(),
        mrope_pos: None,
        rope_delta: 0,
        prompt_logprobs_tx: None,
        token_tx: tok_tx,
        finalize_tx: None,
    }) {
        let (s, b) = crate::responses_api::submit_error_response(e);
        return (s, Json(b)).into_response();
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
            JobEvent::Done { hit_eos: eos, prefill_ms, decode_tok_s, output_tokens, prefix_cached } => {
                hit_eos = hit_eos || eos;
                prefix_cached_tokens = prefix_cached;
                let status = if hit_eos { "Done" } else { "Limit" };
                state.telemetry.record_completed_request("completions", status, prompt_tokens, prefix_cached, output_tokens, decode_tok_s, prefill_ms);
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
    use crate::gen_defaults::test_support::lock_global_state;

    #[test]
    fn chat_completion_request_serde_and_sanitization() {
        let _lock = lock_global_state();
        crate::gen_defaults::init(0.6, 0.9, 1024);

        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(req.temperature, None);
        assert_eq!(req.top_p, None);
        assert_eq!(req.max_tokens, None);
        assert_eq!(req.max_completion_tokens, None);
        assert_eq!(
            req.max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or_else(crate::gen_defaults::max_tokens),
            1024
        );
        assert_eq!(
            crate::gen_defaults::sanitize_sampling(req.temperature, req.top_p),
            (0.6, 0.9)
        );

        let req2: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[],"temperature":9.0,"top_p":0.0,"max_tokens":500,"max_completion_tokens":250}"#,
        )
        .unwrap();
        // max_completion_tokens takes precedence over max_tokens
        assert_eq!(req2.max_completion_tokens.or(req2.max_tokens), Some(250));
        // Out-of-range temperature clamped to 2.0, invalid top_p=0.0 falls back to server default
        assert_eq!(
            crate::gen_defaults::sanitize_sampling(req2.temperature, req2.top_p),
            (2.0, 0.9)
        );

        crate::gen_defaults::init(
            crate::gen_defaults::DEFAULT_TEMPERATURE,
            crate::gen_defaults::DEFAULT_TOP_P,
            crate::gen_defaults::DEFAULT_MAX_TOKENS,
        );
    }

    #[test]
    fn completion_token_ids_are_range_checked() {
        assert!(validate_prompt_token_ids(&[0, 1, 100]).is_ok());
        assert!(validate_prompt_token_ids(&[crate::arch::VOCAB_SIZE as i32 - 1]).is_ok());
        assert!(validate_prompt_token_ids(&[-1]).is_err());
        assert!(validate_prompt_token_ids(&[100, crate::arch::VOCAB_SIZE as i32]).is_err());
        let err = validate_prompt_token_ids(&[crate::arch::VOCAB_SIZE as i32]).unwrap_err();
        assert!(err.contains("out of range"), "{err}");
    }

    #[test]
    fn completion_request_defaults_to_greedy_when_temperature_omitted() {
        let _lock = lock_global_state();
        crate::gen_defaults::init(0.8, 0.92, 4096);

        let req: CompletionRequest = serde_json::from_str(r#"{"prompt":"The capital"}"#).unwrap();
        let temp = crate::gen_defaults::sanitize_temperature(Some(req.temperature.unwrap_or(0.0)));
        let top_p = crate::gen_defaults::sanitize_top_p(req.top_p);
        assert_eq!(temp, 0.0);
        assert_eq!(top_p, 0.92);

        crate::gen_defaults::init(
            crate::gen_defaults::DEFAULT_TEMPERATURE,
            crate::gen_defaults::DEFAULT_TOP_P,
            crate::gen_defaults::DEFAULT_MAX_TOKENS,
        );
    }
}
