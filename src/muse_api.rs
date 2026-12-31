//! OpenAI-compatible server for Muse Glimmer 1.5 (single generation slot, DFlash2 speculative decoding).
//!
//! - Chat template rendered in Rust (mirrors `chat_template.jinja`: system preamble, reasoning strength,
//!   recipients, `<atem:function_calls>` tool calls, `<tool_output>` results).
//! - Output channels: `to=self` -> `reasoning_content`, `to=user` / `to=commentary` -> `content`,
//!   `to=<function>` -> `tool_calls`.
//! - Sampling: exact speculative rejection sampling against the target's temperature / top-k / top-p
//!   distribution (deterministic DFlash2 drafts), greedy when `temperature == 0`.

use anyhow::{bail, Context, Result};
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use rand::Rng;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;
use tracing::{error, info};

use crate::arch::muse_vision::{self, MuseImage};
use crate::arch::muse::{MuseCache, MuseModel, MuseWorkspace, PrefillSeg, MUSE_GPU_TOPK_MAX, MUSE_MAX_BATCH, MUSE_MAX_SLOTS, MUSE_MAX_TREE_T};
use crate::cuda::CublasHandle;
use crate::muse_dflash::{DraftCache, DraftWs, MuseDrafter};
use crate::muse_tokenizer::*;
use crate::suffix::SuffixAutomaton;
use crate::telemetry::{ActiveBanner, SlotSnapshot, Telemetry};

// ---------------------------------------------------------------------------------------------
// Chat template
// ---------------------------------------------------------------------------------------------

pub const MUSE_CUTOFF_DATE: &str = "2026-02-28";

fn effort_budget(e: &str) -> Option<u32> {
    match e {
        "low" => Some(8),
        "medium" => Some(32),
        "high" => Some(256),
        "xhigh" => Some(512),
        _ => None,
    }
}

fn esc(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}
fn esc_header(s: &str) -> String {
    esc(s).replace('\r', " ").replace('\n', " ")
}
fn esc_attr(s: &str) -> String {
    esc_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Python `json.dumps(ensure_ascii=False)` formatting (", " / ": " separators), key order preserved.
pub fn py_json(v: &Value) -> String {
    let mut s = String::new();
    py_json_into(v, &mut s);
    s
}
fn py_json_into(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json_into(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                py_json_into(x, out);
            }
            out.push('}');
        }
        Value::Number(n) => {
            // Python prints floats with a decimal point ("1.0"); serde_json prints integral f64 the same way.
            out.push_str(&n.to_string());
        }
        other => out.push_str(&serde_json::to_string(other).unwrap()),
    }
}

fn render_content(c: &Value) -> String {
    match c {
        Value::String(s) => esc(s),
        Value::Array(parts) => {
            let mut s = String::new();
            for p in parts {
                let t = p.get("type").and_then(|x| x.as_str()).unwrap_or("");
                match t {
                    "text" | "input_text" | "output_text" => s.push_str(&esc(p.get("text").and_then(|x| x.as_str()).unwrap_or(""))),
                    "image" | "input_image" | "image_url" => s.push_str("<|patch|>"),
                    "video" | "input_video" | "video_url" => s.push_str("<|video|>"),
                    _ => {}
                }
            }
            s
        }
        _ => String::new(),
    }
}

fn fn_line(name: &str, f: &Value, deferred: bool) -> String {
    let desc = f.get("description").and_then(|d| d.as_str()).unwrap_or("");
    if deferred {
        let d = format!("{} [deferred: use tool_search to load full schema]", desc);
        return format!(
            "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
            esc(&py_json(&json!(name))), esc(&py_json(&json!(d)))
        );
    }
    let p = f.get("parameters").cloned().unwrap_or(Value::Null);
    let ps = match &p {
        Value::Object(m) if m.is_empty() => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
        Value::Null => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
        Value::Object(m) if !m.contains_key("additionalProperties") => {
            let s = py_json(&p);
            format!("{}, \"additionalProperties\": false}}", &s[..s.len() - 1])
        }
        _ => py_json(&p),
    };
    format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", esc(&py_json(&json!(name))), esc(&py_json(&json!(desc))), esc(&ps))
}

fn tool_fn(t: &Value) -> &Value {
    t.get("function").unwrap_or(t)
}

fn render_tool_defs(tools: &[Value]) -> String {
    let mut s = String::new();
    s.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    s.push_str("Here are the functions available in JSONSchema format:\n");
    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;
    for t in tools {
        let f = tool_fn(t);
        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
        if !loose {
            meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
            loose = true;
        }
        let deferred = f.get("defer_loading").and_then(|x| x.as_bool()).unwrap_or(false);
        fns.push_str(&fn_line(name, f, deferred));
    }
    s.push_str(&format!("// Tool metadata{}\n// Function schemas{}", meta, fns));
    s.push_str("\n\n");
    s.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    s.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    s.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    s.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("Tool Use Constraints:\n");
    s.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    s
}

fn render_valid_recipients(tools: &[Value]) -> String {
    let mut s = String::from("Use the appropriate recipient for each message:\n\n");
    let mut rec: Vec<String> = vec!["\"self\"".into(), "\"commentary\"".into()];
    s.push_str("- \"self\": private reasoning and tool planning.\n");
    s.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if !tools.is_empty() {
        let mut names: Vec<String> = Vec::new();
        if let Some(first) = tools.iter().find_map(|t| tool_fn(t).get("name").and_then(|x| x.as_str())) {
            names.push(format!("[func_name] (e.g., {})", first));
        }
        names.sort();
        names.dedup();
        for n in names {
            rec.push(format!("\"{}\"", esc_header(&n)));
        }
        s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    rec.push("\"user\"".into());
    s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    s.push_str(&format!("\n# Valid recipients: {}.", rec.join(", ")));
    s
}

fn render_atem(name: &str, args: &serde_json::Map<String, Value>) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    for (k, v) in args {
        s.push_str(&format!("<atem:parameter name=\"{}\">", esc_attr(k)));
        match v {
            Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
            Value::Null => s.push_str("null"),
            Value::Object(_) | Value::Array(_) => s.push_str(&esc(&py_json(v))),
            Value::String(x) => s.push_str(&esc(x)),
            Value::Number(n) => s.push_str(&n.to_string()),
        }
        s.push_str("</atem:parameter>\n");
    }
    s.push_str("</atem:invoke>\n</atem:function_calls>");
    s
}

fn trim_py(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace())
}

pub fn civil_date_today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let z = secs.div_euclid(86400) + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{:02}-{:02}", if m <= 2 { y + 1 } else { y }, m, d)
}

/// Render the conversation exactly like `chat_template.jinja` (text + function tools).
pub fn render_chat(
    messages: &[Value],
    tools: &[Value],
    reasoning_effort: &str,
    current_date: Option<&str>,
    response_format: Option<&Value>,
    add_generation_prompt: bool,
) -> Result<String> {
    let budget = match effort_budget(reasoning_effort) {
        Some(b) => b,
        None => bail!("Unsupported reasoning_effort: {}. Expected one of: low, medium, high, xhigh.", reasoning_effort),
    };
    let mut out = String::from("<|begin_of_text|>");
    let role_of = |m: &Value| m.get("role").and_then(|r| r.as_str()).unwrap_or("").to_string();
    let mut rest: &[Value] = messages;
    let mut instructions: Option<String> = None;
    if let Some(m0) = messages.first() {
        let r = role_of(m0);
        if r == "system" || r == "developer" {
            let c = render_content(m0.get("content").unwrap_or(&Value::Null))
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            instructions = Some(c);
            rest = &messages[1..];
        }
    }
    let mut parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".into(),
        format!("Knowledge cutoff: {}.", MUSE_CUTOFF_DATE),
    ];
    if let Some(d) = current_date {
        parts.push(format!("Current date: {}.", d));
    }
    if let Some(ref i) = instructions {
        if !i.is_empty() {
            parts.push(i.clone());
        }
    }
    if !tools.is_empty() {
        parts.push(trim_py(&render_tool_defs(tools)).to_string());
    }
    if let Some(rf) = response_format {
        if rf.get("type").and_then(|x| x.as_str()) == Some("json_schema") {
            if let Some(schema) = rf.get("json_schema").and_then(|j| j.get("schema")).filter(|s| s.is_object()) {
                parts.push(format!(
                    "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                    esc(&py_json(schema))
                ));
            }
        }
    }
    if !instructions.as_deref().unwrap_or("").to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", budget));
    }
    parts.push(trim_py(&render_valid_recipients(tools)).to_string());
    out.push_str(&format!("<|start|>system<|message|>{}<|eot|>", parts.join("\n\n")));

    for (idx, m) in rest.iter().enumerate() {
        let role = role_of(m);
        let next_same = rest.get(idx + 1).map(|n| role_of(n) == role).unwrap_or(false);
        let end_token = if next_same { "<|eom|>" } else { "<|eot|>" };
        let content = m.get("content").unwrap_or(&Value::Null);
        match role.as_str() {
            "system" | "developer" => {
                out.push_str(&format!("<|start|>{}<|message|>{}<|eot|>", role, render_content(content)));
            }
            "user" => {
                out.push_str(&format!("<|start|>user<|message|>{}<|eot|>", render_content(content)));
            }
            "tool" => {
                let mut tname = m.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                if tname.is_empty() {
                    let tcid = m.get("tool_call_id").and_then(|x| x.as_str()).unwrap_or("");
                    tname = tcid.to_string();
                    for mm in messages {
                        if let Some(tcs) = mm.get("tool_calls").and_then(|x| x.as_array()) {
                            for tc in tcs {
                                if !tcid.is_empty() && tc.get("id").and_then(|x| x.as_str()) == Some(tcid) {
                                    if let Some(n) = tc.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()) {
                                        tname = n.to_string();
                                    }
                                }
                            }
                        }
                    }
                }
                if tname.is_empty() {
                    bail!("tool message has no name and no matching tool_call_id");
                }
                out.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                    esc_header(&tname), esc_attr(&tname), render_content(content)
                ));
            }
            "assistant" => {
                let reasoning = m
                    .get("reasoning_content")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| m.get("reasoning").and_then(|x| x.as_str()).filter(|s| !s.is_empty()));
                if let Some(r) = reasoning {
                    out.push_str(&format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(r)));
                }
                let body = render_content(content);
                let tcs = m.get("tool_calls").and_then(|x| x.as_array()).filter(|a| !a.is_empty());
                if let Some(tcs) = tcs {
                    if !body.is_empty() {
                        out.push_str(&format!("<|start|>assistant to=commentary<|message|>{}<|eom|>", body));
                    }
                    for (j, tc) in tcs.iter().enumerate() {
                        let f = tc.get("function").unwrap_or(&Value::Null);
                        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
                        let args = match f.get("arguments") {
                            Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                                Ok(Value::Object(o)) => o,
                                _ => bail!("tool_call.function.arguments must be a JSON object"),
                            },
                            Some(Value::Object(o)) => o.clone(),
                            None | Some(Value::Null) => serde_json::Map::new(),
                            _ => bail!("tool_call.function.arguments must be a JSON object"),
                        };
                        out.push_str(&format!("<|start|>assistant to={}<|message|>", esc_header(name)));
                        out.push_str(&render_atem(name, &args));
                        out.push_str(if j + 1 == tcs.len() { end_token } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || reasoning.is_none() {
                    let recipient = m.get("recipient").and_then(|x| x.as_str()).unwrap_or("user");
                    let end_turn = match recipient {
                        "user" => true,
                        "self" | "commentary" => false,
                        _ => m.get("end_turn").and_then(|x| x.as_bool()).unwrap_or(false),
                    };
                    out.push_str(&format!(
                        "<|start|>assistant to={}<|message|>{}{}",
                        esc_header(recipient), body, if end_turn { "<|eot|>" } else { "<|eom|>" }
                    ));
                }
            }
            _ => {}
        }
    }
    if add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Output parser (channels + tool calls)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
}

#[derive(PartialEq)]
enum PState {
    Header,
    Body,
    Between,
}

/// Incremental parser over generated token ids (generation starts right after `<|start|>assistant`).
pub struct OutputParser {
    state: PState,
    header: Vec<u8>,
    recipient: String,
    body_bytes: Vec<u8>,
    tool_body: String,
    tools: Vec<Value>,
}

/// Decode the complete UTF-8 prefix of `b`, keeping a trailing incomplete sequence for the next
/// token. Each invalid byte run becomes U+FFFD and decoding continues after it, so a valid
/// sequence that follows an invalid byte is not lost.
fn utf8_prefix(b: &mut Vec<u8>) -> String {
    let mut out = String::new();
    let mut pos = 0;
    while pos < b.len() {
        match std::str::from_utf8(&b[pos..]) {
            Ok(s) => {
                out.push_str(s);
                pos = b.len();
            }
            Err(e) => {
                let n = e.valid_up_to();
                out.push_str(std::str::from_utf8(&b[pos..pos + n]).unwrap_or_default());
                match e.error_len() {
                    Some(bad) => {
                        out.push(char::REPLACEMENT_CHARACTER);
                        pos += n + bad;
                    }
                    None => {
                        pos += n; // incomplete sequence at the end: wait for more bytes
                        break;
                    }
                }
            }
        }
    }
    b.drain(..pos);
    out
}

/// Decode everything left in `b`, an incomplete trailing sequence included (lossily): use when no
/// more bytes can follow (end of a message or of the generation).
fn utf8_flush(b: &mut Vec<u8>) -> String {
    let s = String::from_utf8_lossy(b).into_owned();
    b.clear();
    s
}

impl OutputParser {
    pub fn new(tools: Vec<Value>) -> Self {
        Self { state: PState::Header, header: Vec::new(), recipient: String::new(), body_bytes: Vec::new(), tool_body: String::new(), tools }
    }

    fn is_tool_recipient(&self) -> bool {
        !matches!(self.recipient.as_str(), "self" | "user" | "commentary" | "")
    }

    fn emit_text(&mut self, s: String, out: &mut Vec<Delta>) {
        if s.is_empty() {
            return;
        }
        if self.is_tool_recipient() {
            self.tool_body.push_str(&s);
        } else if self.recipient == "self" {
            out.push(Delta::Reasoning(s));
        } else {
            out.push(Delta::Content(s));
        }
    }

    fn end_message(&mut self, out: &mut Vec<Delta>) {
        let rest = utf8_flush(&mut self.body_bytes);
        self.emit_text(rest, out);
        if self.is_tool_recipient() {
            let body = std::mem::take(&mut self.tool_body);
            let (name, args) = parse_atem(&body, &self.recipient, &self.tools);
            out.push(Delta::ToolCall { name, arguments: args });
        }
        self.state = PState::Between;
    }

    pub fn push(&mut self, tok: &MuseTokenizer, id: i32, out: &mut Vec<Delta>) {
        match id {
            MUSE_START => {
                if self.state == PState::Body {
                    self.end_message(out);
                }
                self.state = PState::Header;
                self.header.clear();
            }
            MUSE_MESSAGE => {
                let h = String::from_utf8_lossy(&self.header).to_string();
                self.recipient = match h.find("to=") {
                    Some(p) => h[p + 3..].trim().to_string(),
                    None => "user".to_string(),
                };
                self.state = PState::Body;
                self.body_bytes.clear();
                self.tool_body.clear();
            }
            MUSE_EOM | MUSE_EOT_TURN | MUSE_EOT => {
                if self.state == PState::Body {
                    self.end_message(out);
                }
                self.state = PState::Between;
            }
            _ => {
                if tok.is_special(id) {
                    return;
                }
                let b = tok.decode_token_bytes(id);
                match self.state {
                    PState::Header => self.header.extend_from_slice(b),
                    PState::Body => {
                        self.body_bytes.extend_from_slice(b);
                        let s = utf8_prefix(&mut self.body_bytes);
                        self.emit_text(s, out);
                    }
                    PState::Between => {
                        // model kept talking without a header: treat as user-visible text
                        self.recipient = "user".into();
                        self.state = PState::Body;
                        self.body_bytes.extend_from_slice(b);
                        let s = utf8_prefix(&mut self.body_bytes);
                        self.emit_text(s, out);
                    }
                }
            }
        }
    }

    /// Flush at end of generation (e.g. max_tokens hit mid-message).
    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        if self.state == PState::Body {
            if self.is_tool_recipient() {
                // incomplete tool call: surface as content
                let rest = utf8_flush(&mut self.body_bytes);
                self.tool_body.push_str(&rest);
                let body = std::mem::take(&mut self.tool_body);
                out.push(Delta::Content(body));
                self.state = PState::Between;
            } else {
                self.end_message(out);
            }
        }
    }
}

fn xml_unescape(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

/// Parse an `<atem:function_calls>` body into (function name, JSON arguments string).
pub fn parse_atem(body: &str, recipient: &str, tools: &[Value]) -> (String, String) {
    let mut name = recipient.to_string();
    if let Some(p) = body.find("<atem:invoke name=\"") {
        let r = &body[p + 19..];
        if let Some(e) = r.find('"') {
            name = xml_unescape(&r[..e]);
        }
    }
    let props = tools
        .iter()
        .map(tool_fn)
        .find(|f| f.get("name").and_then(|x| x.as_str()) == Some(name.as_str()))
        .and_then(|f| f.get("parameters").and_then(|p| p.get("properties")).cloned());
    let mut args = serde_json::Map::new();
    let mut rest = body;
    while let Some(p) = rest.find("<atem:parameter name=\"") {
        let r = &rest[p + 22..];
        let Some(qe) = r.find("\">") else { break };
        let key = xml_unescape(&r[..qe]);
        let r2 = &r[qe + 2..];
        let (val, next) = match r2.find("</atem:parameter>") {
            Some(ve) => (&r2[..ve], &r2[ve + 17..]),
            None => (r2, ""),
        };
        let ty = props.as_ref().and_then(|pp| pp.get(&key)).and_then(|s| s.get("type")).and_then(|t| t.as_str()).unwrap_or("");
        let v = if ty == "string" {
            Value::String(val.to_string())
        } else {
            serde_json::from_str::<Value>(val.trim()).unwrap_or_else(|_| Value::String(val.to_string()))
        };
        args.insert(key, v);
        rest = next;
    }
    (name, Value::Object(args).to_string())
}

// ---------------------------------------------------------------------------------------------
// Engine (continuous batching, 1..=16 slots, LRU prefix reuse, hybrid DFlash2)
// ---------------------------------------------------------------------------------------------

pub enum EngineEv {
    Tok(i32),
    /// Log-probability of each prompt token given the tokens before it (`None` for the first).
    PromptLogprobs(Vec<Option<f32>>),
    Done { prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize, finish: &'static str, prefill_ms: f64, decode_tps: f64, accept_avg: f64 },
    Err(String),
}

pub struct EngineJob {
    pub req_id: String,
    pub api: &'static str,
    pub prompt: Vec<i32>,
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// Keep generating past end-of-text tokens until `max_new`.
    pub ignore_eos: bool,
    /// Score the prompt instead of generating: sends `EngineEv::PromptLogprobs`.
    pub prompt_logprobs: bool,
    /// Images (or video frame pairs) and the prompt position of their first token.
    pub images: Vec<(usize, MuseImage)>,
    pub tx: UnboundedSender<EngineEv>,
}

enum SlotPhase {
    Prefilling {
        off: usize,
        not_ingested: Option<(usize, usize)>,
    },
    Decoding {
        anchor: i32,
    },
}

/// Drafts and sampling parameters of one verify group (rows packed slot-major, `blk` per slot).
struct VerifyPrep {
    packed_ids: Vec<i32>,
    anchor_positions: Vec<usize>,
    params: Vec<(f32, f32, usize)>,
    any_greedy: bool,
}

/// One prompt chunk of a prefilling slot (`prompt[off..end]` of `n` tokens).
struct PrefillChunk {
    off: usize,
    end: usize,
    n: usize,
    is_last: bool,
    ids: Vec<i32>,
    /// Image embeddings inside this chunk: `(row, device address, rows)`.
    overlay: Vec<(usize, usize, usize)>,
}

struct ActiveJob {
    job: EngineJob,
    reuse: usize,
    phase: SlotPhase,
    t_start: Instant,
    t_dec: Option<Instant>,
    prefill_ms: f64,
    produced: usize,
    steps: usize,
    acc_total: usize,
    ema_accept: f32,
    sam: SuffixAutomaton,
    /// Collected scores of a `prompt_logprobs` job.
    logprobs: Vec<Option<f32>>,
    /// Encoded `job.images`, filled when prefill reaches them and freed once it has passed.
    encoded: Vec<Option<crate::cuda::DeviceBuf>>,
}

struct MuseSlot {
    id: usize,
    cache: MuseCache,
    dc: Option<DraftCache>,
    cached: Vec<i32>,
    last_used_tick: u64,
    /// True if tokens were decoded in `B >= 2` batched mode without ingesting taps into `dc`.
    dc_stale: bool,
    active: Option<ActiveJob>,
}

impl MuseSlot {
    fn reset_all(&mut self) {
        self.cached.clear();
        self.cache.reset();
        if let Some(ref mut dc) = self.dc {
            dc.ctx_len = 0;
        }
        self.dc_stale = false;
    }
}

/// Slots with the full context window when `--max-context` is above [`SECONDARY_SLOT_CTX`].
const PRIMARY_SLOTS: usize = 2;
/// Context of all further slots then: 8 full 1M slots would need 104 GiB of K/V.
const SECONDARY_SLOT_CTX: usize = 270_336;
/// Output room a slot must offer beyond the prompt, unless the request asks for less.
const OUTPUT_RESERVE: usize = 4096;

/// Context window of slot `id` (`MUSE_SECONDARY_CTX` overrides the smaller size; `0` = all equal).
fn slot_ctx(id: usize, max_ctx: usize, secondary: usize) -> usize {
    if id < PRIMARY_SLOTS || secondary == 0 { max_ctx } else { max_ctx.min(secondary) }
}

/// `2x1048576 + 6x270336` for the log.
fn slot_layout(ctx: impl Iterator<Item = usize>) -> String {
    let mut groups: Vec<(usize, usize)> = Vec::new();
    for c in ctx {
        match groups.last_mut() {
            Some(g) if g.1 == c => g.0 += 1,
            _ => groups.push((1, c)),
        }
    }
    groups.iter().map(|(n, c)| format!("{}x{}", n, c)).collect::<Vec<_>>().join(" + ")
}

/// Choose the best idle slot for `prompt`: longest reusable prefix first, then slots with room for
/// all `max_new` tokens, empty slots, smaller slots, and least-recently-used ones. Slots without
/// room for the prompt and a useful answer are left out, except the largest ones (`max_ctx`).
/// Returns `(slot_index, reusable_prefix_tokens)`.
fn select_idle_slot(
    candidates: &[(usize, &[i32], usize, u64)], // (slot_idx, cached_tokens, context window, last_used_tick)
    max_ctx: usize,
    max_new: usize,
    can_rollback: impl Fn(usize, usize) -> bool,
    prompt: &[i32],
    prefix_cache_enabled: bool,
) -> Option<(usize, usize)> {
    let n = prompt.len();
    let mut best = None;
    for &(idx, cached, ctx, tick) in candidates {
        if ctx < max_ctx && n + max_new.min(OUTPUT_RESERVE) > ctx {
            continue;
        }
        let reuse = if prefix_cache_enabled && n > 1 && !cached.is_empty() {
            let mut lcp = cached.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
            if lcp >= n {
                lcp = n - 1;
            }
            if lcp > 0 && can_rollback(idx, lcp) { lcp } else { 0 }
        } else {
            0
        };
        let smaller_older = std::cmp::Reverse((ctx, tick));
        let rank = (reuse, n + max_new <= ctx, cached.is_empty(), smaller_older);
        if best.as_ref().map_or(true, |(b, _)| rank > *b) {
            best = Some((rank, idx));
        }
    }
    best.map(|((reuse, ..), idx)| (idx, reuse))
}

pub struct MuseEngine {
    pub model: MuseModel,
    pub drafter: Option<MuseDrafter>,
    pub cublas: CublasHandle,
    slots: Vec<MuseSlot>,
    pub ws: MuseWorkspace,
    pub dws: Option<DraftWs>,
    pub draft_block: usize,
    pub prefix_cache_enabled: bool,
    pub max_ctx: usize,
    telemetry: Arc<Telemetry>,
    tick: u64,
    /// Slot index that last wrote `ws.taps` (guards mid-prefill cancel drafter ingest).
    ws_taps_owner: Option<usize>,
    /// Prompt-chunk size for mixed prefill + verify passes while other slots decode
    /// (`MUSE_MIXED_CHUNK`, default 1024; `0` = off: alternate full prefill chunks and decode steps).
    mixed_chunk: usize,
    /// One logits row, copied from the device only when `accept` / batched sampling inspects it.
    host_logits: Vec<f32>,
    /// Reusable candidate-index scratch for [`row_dist`] (one vocab-sized allocation per engine).
    sample_idx: Vec<u32>,
}

/// Average accepted tokens per step from which a slot verifies one long chain instead of a tree.
const PREDICTABLE_ACCEPT: f32 = 12.0;
/// Draft lengths (anchor included) for that chain, and for the candidates a tree is built from.
/// Fastest of 16 / 20 / 24 / 28 / 32 on the benchmark's code, JSON and prose prompts.
const LONG_DRAFT: usize = 24;
const TREE_DRAFT: usize = 20;

/// Nucleus (`top_p`) candidates are first looked for in a sorted head of this many tokens; the
/// whole candidate set is sorted only if the head holds less than `top_p` of the mass.
const NUCLEUS_HEAD: usize = 1024;

/// Sampling distribution for one logits row: (ids, probs) after temperature / top-k / top-p.
/// Non-finite logits are never candidates; `None` if no finite logit is left. `idx` is scratch.
/// Without top-p the ids are unordered (sorted only for small sets): callers must not rely on order.
fn row_dist(row: &[f32], temp: f32, top_k: usize, top_p: f32, idx: &mut Vec<u32>) -> Option<(Vec<i32>, Vec<f32>)> {
    idx.clear();
    idx.extend((0..row.len() as u32).filter(|&i| row[i as usize].is_finite()));
    if idx.is_empty() {
        return None;
    }
    // total order: no comparator panics, deterministic ties
    let desc = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]);
    let k = top_k.clamp(1, idx.len());
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, desc);
        idx.truncate(k);
    }
    let mx = idx.iter().map(|&i| row[i as usize]).fold(f32::NEG_INFINITY, f32::max);
    let w = |i: u32| (((row[i as usize] - mx) / temp).exp()) as f64;
    if top_p < 1.0 {
        let target = top_p as f64 * idx.iter().map(|&i| w(i)).sum::<f64>();
        let mut head = NUCLEUS_HEAD.min(idx.len());
        loop {
            if head < idx.len() {
                idx.select_nth_unstable_by(head - 1, desc);
            }
            idx[..head].sort_unstable_by(desc);
            let mut acc = 0.0f64;
            if let Some(c) = idx[..head].iter().position(|&i| {
                acc += w(i);
                acc >= target
            }) {
                idx.truncate(c + 1);
                break;
            }
            if head == idx.len() {
                break; // rounding left the running sum just short of the target: keep everything
            }
            head = idx.len();
        }
    } else if idx.len() <= NUCLEUS_HEAD {
        idx.sort_unstable_by(desc);
    }
    let z: f64 = idx.iter().map(|&i| w(i)).sum();
    let p: Vec<f32> = idx.iter().map(|&i| (w(i) / z) as f32).collect();
    Some((idx.iter().map(|&i| i as i32).collect(), p))
}

/// How many of the `n_accept` cache positions written in a step to keep when the stream stopped
/// after emitting `n_out` tokens of that step (anchor + emitted draft tokens; the trailing bonus
/// token is never in the cache). Unemitted tokens would only cost a needless rollback next turn.
fn kept_after_stop(n_accept: usize, n_out: usize) -> usize {
    1 + n_out.min(n_accept - 1)
}

fn sample_from(ids: &[i32], p: &[f32], rng: &mut impl Rng) -> i32 {
    let r: f32 = rng.gen();
    let mut acc = 0.0;
    for (i, &x) in p.iter().enumerate() {
        acc += x;
        if r < acc {
            return ids[i];
        }
    }
    *ids.last().unwrap()
}

/// Softmax + nucleus (`top_p`) distribution over an already-sorted-descending top-k slice.
fn topk_dist(ids: &[i32], vals: &[f32], temp: f32, top_p: f32) -> Option<(Vec<i32>, Vec<f32>)> {
    if ids.is_empty() {
        return None;
    }
    let mx = vals[0];
    let w: Vec<f64> = vals.iter().map(|&v| (((v - mx) / temp).exp()) as f64).collect();
    let mut cut = w.len();
    if top_p < 1.0 {
        let target = top_p as f64 * w.iter().sum::<f64>();
        let mut acc = 0.0f64;
        if let Some(c) = w.iter().position(|&x| {
            acc += x;
            acc >= target
        }) {
            cut = c + 1;
        }
    }
    let z: f64 = w[..cut].iter().sum();
    let p: Vec<f32> = w[..cut].iter().map(|&x| (x / z) as f32).collect();
    Some((ids[..cut].to_vec(), p))
}

impl MuseEngine {
    pub fn new(
        mut model: MuseModel,
        drafter: Option<MuseDrafter>,
        max_ctx: usize,
        num_slots: usize,
        draft_block: usize,
        prefix_cache_enabled: bool,
        telemetry: Arc<Telemetry>,
    ) -> Result<Self> {
        let num_slots = num_slots.clamp(1, MUSE_MAX_SLOTS);
        let cublas = CublasHandle::new()?;
        let n_taps = drafter.as_ref().map(|d| d.cfg.taps.len()).unwrap_or(0);
        let ws = model.alloc_workspace(2048, n_taps)?;
        let dws = match drafter {
            Some(ref d) => Some(d.alloc_ws(2048)?),
            None => None,
        };
        if let Some(ref d) = drafter {
            model.tap_layers = d.cfg.taps.clone();
        }
        let mut slots = Vec::with_capacity(num_slots);
        let secondary = std::env::var("MUSE_SECONDARY_CTX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(SECONDARY_SLOT_CTX);
        for id in 0..num_slots {
            let cache = model.alloc_cache(slot_ctx(id, max_ctx, secondary))?;
            let dc = match drafter {
                Some(ref d) => Some(d.alloc_cache()?),
                None => None,
            };
            slots.push(MuseSlot {
                id,
                cache,
                dc,
                cached: Vec::new(),
                last_used_tick: 0,
                dc_stale: false,
                active: None,
            });
        }
        let vocab = model.cfg.vocab;
        let mixed_chunk = std::env::var("MUSE_MIXED_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1024)
            .min(ws.max_t.saturating_sub(MUSE_MAX_BATCH));
        info!(
            "MuseEngine initialized: {} continuous-batching slot(s), context {}, prefix_cache={}, DFlash2={}, mixed prefill chunk={}",
            num_slots,
            slot_layout(slots.iter().map(|s| s.cache.max_ctx)),
            if prefix_cache_enabled { "on" } else { "off" },
            if drafter.is_some() { format!("block {}", draft_block) } else { "off".into() },
            if mixed_chunk > 0 { mixed_chunk.to_string() } else { "off".into() }
        );
        Ok(Self {
            model,
            drafter,
            cublas,
            slots,
            ws,
            dws,
            draft_block,
            prefix_cache_enabled,
            max_ctx,
            telemetry,
            tick: 0,
            ws_taps_owner: None,
            mixed_chunk,
            host_logits: vec![0.0; vocab],
            sample_idx: Vec::with_capacity(vocab),
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    /// Choose the next token(s) from `t` logit rows given the draft (`draft[0]` = anchor).
    /// Returns (number of accepted draft tokens k, next anchor token).
    fn accept(&mut self, draft: &[i32], t: usize, temp: f32, top_p: f32, top_k: usize) -> Result<(usize, i32)> {
        if temp <= 1e-5 {
            let verified = self.model.argmax_rows(&self.ws, t)?;
            let mut k = 0;
            while k + 1 < t && verified[k] == draft[k + 1] {
                k += 1;
            }
            return Ok((k, verified[k]));
        }
        let mut rng = rand::thread_rng();
        if (1..=MUSE_GPU_TOPK_MAX).contains(&top_k) {
            let (tk_ids, tk_vals, tk_cnt) = self.model.topk_rows(&self.ws, t, top_k)?;
            for i in 0..t {
                let m = (tk_cnt[i] as usize).min(top_k);
                let base = i * top_k;
                let Some((ids, p)) = topk_dist(&tk_ids[base..base + m], &tk_vals[base..base + m], temp, top_p) else {
                    bail!("logits row {} has no finite value (numerical blow-up)", i);
                };
                if i + 1 < t {
                    // Exact deterministic-draft target sampling: draw x ~ p_target; accept iff x == d.
                    let x = sample_from(&ids, &p, &mut rng);
                    if x == draft[i + 1] {
                        continue;
                    }
                    return Ok((i, x));
                }
                return Ok((i, sample_from(&ids, &p, &mut rng)));
            }
            unreachable!()
        }
        let v = self.model.cfg.vocab;
        for i in 0..t {
            // copy only the rows we get to (most steps reject early), ~0.8 MB each
            let row_bytes = unsafe { std::slice::from_raw_parts_mut(self.host_logits.as_mut_ptr() as *mut u8, v * 4) };
            self.ws.logits.copy_to_host_offset(i * v * 4, row_bytes)?;
            let Some((ids, p)) = row_dist(&self.host_logits, temp, top_k, top_p, &mut self.sample_idx) else {
                bail!("logits row {} has no finite value (numerical blow-up)", i);
            };
            if i + 1 < t {
                let x = sample_from(&ids, &p, &mut rng);
                if x == draft[i + 1] {
                    continue;
                }
                return Ok((i, x));
            }
            return Ok((i, sample_from(&ids, &p, &mut rng)));
        }
        unreachable!()
    }

    /// Sample one token from logit row `row_idx` in `ws.logits`.
    fn sample_row(&mut self, row_idx: usize, argmax_opt: Option<&[i32]>, temp: f32, top_p: f32, top_k: usize) -> Result<i32> {
        if temp <= 1e-5 {
            if let Some(am) = argmax_opt {
                return Ok(am[row_idx]);
            }
            let am = self.model.argmax_rows(&self.ws, row_idx + 1)?;
            return Ok(am[row_idx]);
        }
        let v = self.model.cfg.vocab;
        let row_bytes = unsafe { std::slice::from_raw_parts_mut(self.host_logits.as_mut_ptr() as *mut u8, v * 4) };
        self.ws.logits.copy_to_host_offset(row_idx * v * 4, row_bytes)?;
        let Some((ids, p)) = row_dist(&self.host_logits, temp, top_k, top_p, &mut self.sample_idx) else {
            bail!("logits row {} has no finite value (numerical blow-up)", row_idx);
        };
        let mut rng = rand::thread_rng();
        Ok(sample_from(&ids, &p, &mut rng))
    }

    fn publish_telemetry(&self, queued: usize, state: &str) {
        let mut running = 0usize;
        let mut out_sum = 0usize;
        let mut max_out_sum = 0usize;
        let mut max_elapsed = 0.0f64;
        let mut snaps = Vec::with_capacity(self.slots.len());
        for s in &self.slots {
            if let Some(ref act) = s.active {
                running += 1;
                out_sum += act.produced;
                max_out_sum += act.job.max_new;
                max_elapsed = max_elapsed.max(act.t_start.elapsed().as_secs_f64());
                snaps.push(SlotSnapshot {
                    id: s.id + 1,
                    busy: true,
                    seq_len: s.cache.seq_len,
                    max_ctx: s.cache.max_ctx,
                    resp_id: Some(act.job.req_id.clone()),
                    output_tokens: act.produced,
                    max_output_tokens: act.job.max_new,
                });
            } else {
                snaps.push(SlotSnapshot {
                    id: s.id + 1,
                    busy: false,
                    seq_len: s.cache.seq_len,
                    max_ctx: s.cache.max_ctx,
                    resp_id: None,
                    output_tokens: 0,
                    max_output_tokens: 0,
                });
            }
        }
        self.telemetry.update_scheduler_state(
            running,
            queued,
            ActiveBanner {
                state: state.to_string(),
                output_tokens: out_sum,
                max_output_tokens: max_out_sum,
                active_sessions: running,
                elapsed_s: max_elapsed,
            },
            snaps,
        );
    }

    fn finish_slot(&mut self, si: usize, finish: &'static str) {
        self.tick += 1;
        let tick = self.tick;
        let Some(act) = self.slots[si].active.take() else {
            return;
        };
        self.slots[si].last_used_tick = tick;
        let n = act.job.prompt.len();
        let dec_s = act.t_dec.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let decode_tps = if dec_s > 0.0 && act.produced > 1 { (act.produced - 1) as f64 / dec_s } else { 0.0 };
        let accept_avg = if act.steps > 0 { act.acc_total as f64 / act.steps as f64 } else { 0.0 };
        let status = if finish == "cancelled" { "cancelled" } else { "ok" };
        self.telemetry.record_completed_request(
            act.job.api,
            status,
            n,
            act.reuse,
            act.produced,
            decode_tps,
            act.prefill_ms,
        );
        if finish != "cancelled" {
            info!(
                "muse[slot {}]: prompt={} (reused {}) gen={} prefill={:.0}ms decode={:.1} tok/s accept={:.2} tok/step finish={}",
                si + 1, n, act.reuse, act.produced, act.prefill_ms, decode_tps, accept_avg, finish
            );
            let _ = act.job.tx.send(EngineEv::Done {
                prompt_tokens: n,
                completion_tokens: act.produced,
                cached_tokens: act.reuse,
                finish,
                prefill_ms: act.prefill_ms,
                decode_tps,
                accept_avg,
            });
        }
    }

    fn fail_slot(&mut self, si: usize, msg: String) {
        self.tick += 1;
        let tick = self.tick;
        self.slots[si].reset_all();
        self.slots[si].last_used_tick = tick;
        if let Some(act) = self.slots[si].active.take() {
            self.telemetry.record_completed_request(
                act.job.api,
                "error",
                act.job.prompt.len(),
                act.reuse,
                act.produced,
                0.0,
                act.prefill_ms,
            );
            let _ = act.job.tx.send(EngineEv::Err(msg));
        }
    }

    fn admit_from_queue(&mut self, queue: &mut VecDeque<EngineJob>) {
        queue.retain(|job| {
            let open = !job.tx.is_closed();
            if !open {
                info!("muse request dropped while queued: client already gone");
            }
            open
        });
        // In arrival order; a long prompt waiting for a large slot does not hold up shorter ones.
        let mut qi = 0;
        while let Some(job) = queue.get(qi) {
            let n = job.prompt.len();
            if n == 0 || n >= self.max_ctx {
                let why = if n == 0 {
                    "empty prompt".to_string()
                } else {
                    format!("prompt ({} tokens) exceeds the context window ({} tokens)", n, self.max_ctx)
                };
                let _ = job.tx.send(EngineEv::Err(why));
                queue.remove(qi);
                continue;
            }
            let candidates: Vec<(usize, &[i32], usize, u64)> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.active.is_none())
                .map(|(i, s)| (i, s.cached.as_slice(), s.cache.max_ctx, s.last_used_tick))
                .collect();
            if candidates.is_empty() {
                break;
            }
            let chosen = select_idle_slot(
                &candidates,
                self.max_ctx,
                job.max_new,
                |idx, lcp| self.slots[idx].cache.can_roll_back_to(lcp),
                &job.prompt,
                self.prefix_cache_enabled,
            );
            let Some((si, reuse)) = chosen else {
                qi += 1;
                continue;
            };
            let job = queue.remove(qi).unwrap();
            // Scoring needs every prompt token to run through the model.
            let reuse = if job.prompt_logprobs { 0 } else { reuse };
            self.tick += 1;
            let slot = &mut self.slots[si];
            slot.last_used_tick = self.tick;
            if reuse == 0 {
                slot.cache.reset();
                slot.dc_stale = false;
            }
            slot.cache.seq_len = reuse;
            slot.cached.truncate(reuse);
            if let Some(ref mut dc) = slot.dc {
                dc.ctx_len = dc.ctx_len.min(reuse);
                if reuse == 0 {
                    dc.ctx_len = 0;
                }
            }
            let mut sam = SuffixAutomaton::new(65_536);
            // Image positions hold content hashes (negative); the drafter must only see real tokens.
            sam.extend_slice(&job.prompt.iter().map(|&t| if t < 0 { MUSE_PATCH } else { t }).collect::<Vec<_>>());
            let encoded = job.images.iter().map(|_| None).collect();
            slot.active = Some(ActiveJob {
                job,
                reuse,
                phase: SlotPhase::Prefilling { off: reuse, not_ingested: None },
                t_start: Instant::now(),
                t_dec: None,
                prefill_ms: 0.0,
                produced: 0,
                steps: 0,
                acc_total: 0,
                ema_accept: 4.0,
                sam,
                logprobs: vec![None],
                encoded,
            });
        }
    }

    /// Run one prefill chunk (`<= ws.max_t` tokens) on slot `si`.
    fn step_prefill_slot(&mut self, si: usize) -> Result<()> {
        if self.slots[si].active.as_ref().is_some_and(|a| a.job.prompt_logprobs) {
            return self.step_score_slot(si);
        }
        let Some(chunk) = self.prefill_take_chunk(si, self.ws.max_t)? else {
            return Ok(());
        };
        let t_chunk = Instant::now();
        *self.ws.overlay.borrow_mut() = chunk.overlay.clone();
        self.model.forward(
            &self.cublas,
            &mut self.slots[si].cache,
            &self.ws,
            &chunk.ids,
            if chunk.is_last { 1 } else { 0 },
        )?;
        self.ws_taps_owner = Some(si);
        self.prefill_finish_chunk(si, &chunk, t_chunk)
    }

    /// Score one prompt chunk of a `prompt_logprobs` job; sends all scores after the last chunk.
    fn step_score_slot(&mut self, si: usize) -> Result<()> {
        let Some(chunk) = self.prefill_take_chunk(si, self.ws.max_t)? else {
            return Ok(());
        };
        let t_chunk = Instant::now();
        self.model.forward(&self.cublas, &mut self.slots[si].cache, &self.ws, &chunk.ids, 0)?;
        self.ws_taps_owner = None;
        let targets = {
            let act = self.slots[si].active.as_ref().unwrap();
            act.job.prompt[chunk.off + 1..(chunk.end + 1).min(chunk.n)].to_vec()
        };
        let lps = self.model.target_logprobs(&self.ws, &targets)?;
        self.telemetry.record_prefill_tokens(chunk.end - chunk.off, t_chunk.elapsed().as_secs_f64() * 1e3);
        let act = self.slots[si].active.as_mut().unwrap();
        act.logprobs.extend(lps.into_iter().map(Some));
        act.phase = SlotPhase::Prefilling { off: chunk.end, not_ingested: None };
        if chunk.is_last {
            act.prefill_ms = act.t_start.elapsed().as_secs_f64() * 1e3;
            let scores = std::mem::take(&mut act.logprobs);
            let _ = act.job.tx.send(EngineEv::PromptLogprobs(scores));
            self.finish_slot(si, "length");
            // The drafter never saw this prompt, so do not offer the slot for prefix reuse.
            self.slots[si].reset_all();
        }
        Ok(())
    }

    /// Next prompt chunk (`<= max_chunk` tokens) of prefilling slot `si`, or `None` if the
    /// client went away (the slot is then finished, keeping its prefilled prefix for reuse).
    fn prefill_take_chunk(&mut self, si: usize, max_chunk: usize) -> Result<Option<PrefillChunk>> {
        let (n, off, not_ingested, tx_closed) = {
            let act = self.slots[si].active.as_ref().unwrap();
            let SlotPhase::Prefilling { off, not_ingested } = act.phase else {
                return Ok(None);
            };
            (act.job.prompt.len(), off, not_ingested, act.job.tx.is_closed())
        };

        if tx_closed {
            // Keep the already-prefilled prefix for reuse; ingest any skipped drafter window if
            // `ws.taps` still belongs to this slot.
            if self.ws_taps_owner == Some(si) {
                if let (Some((a, b)), Some(d), Some(dc), Some(dws)) =
                    (not_ingested, &self.drafter, &mut self.slots[si].dc, &self.dws)
                {
                    d.ingest(&self.cublas, dws, dc, self.ws.taps.as_ptr(), b - a, a)?;
                    self.slots[si].dc_stale = false;
                }
            } else if not_ingested.is_some() {
                self.slots[si].dc_stale = true;
            }
            let kept = self.slots[si].cache.seq_len;
            if let Some(ref act) = self.slots[si].active {
                self.slots[si].cached = act.job.prompt[..kept.min(n)].to_vec();
            }
            info!(
                "muse[slot {}]: request cancelled during prefill at {}/{} tokens (prefix kept for reuse)",
                si + 1, kept, n
            );
            self.finish_slot(si, "cancelled");
            return Ok(None);
        }

        let end = (off + max_chunk.max(1)).min(n);
        let act = self.slots[si].active.as_mut().unwrap();
        let ids = act.job.prompt[off..end].iter().map(|&t| t.max(0)).collect();
        let mut overlay = Vec::new();
        for (i, (start, img)) in act.job.images.iter().enumerate() {
            let stop = start + img.tokens();
            if stop <= off {
                act.encoded[i] = None;
            } else if *start < end {
                if act.encoded[i].is_none() {
                    let Some(ref vision) = self.model.vision else { bail!("this model has no vision encoder") };
                    act.encoded[i] = Some(vision.encode(&self.cublas, img, None)?);
                }
                let (a, b) = ((*start).max(off), stop.min(end));
                let base = act.encoded[i].as_ref().unwrap().as_ptr() as usize;
                overlay.push((a - off, base + (a - start) * self.model.cfg.hidden * 2, b - a));
            }
        }
        Ok(Some(PrefillChunk { off, end, n, is_last: end == n, ids, overlay }))
    }

    /// Bookkeeping after `chunk` went through the model: drafter ingest of its taps (`ws.taps`
    /// rows `0..len`), telemetry, and on the last chunk sampling the first token from `ws.logits[0]`.
    fn prefill_finish_chunk(&mut self, si: usize, chunk: &PrefillChunk, t_chunk: Instant) -> Result<()> {
        self.prefill_finish_chunk_at(si, chunk, 0, 0, None, t_chunk)
    }

    /// Generalized [`prefill_finish_chunk`] for packed multi-prefill passes where this slot's taps
    /// start at `ws.taps[tap_off..]` and its last-token logits (when `is_last`) sit at `ws.logits[logit_row]`.
    fn prefill_finish_chunk_at(
        &mut self,
        si: usize,
        chunk: &PrefillChunk,
        logit_row: usize,
        tap_off: usize,
        argmax_opt: Option<&[i32]>,
        t_chunk: Instant,
    ) -> Result<()> {
        let PrefillChunk { off, end, n, is_last, .. } = *chunk;
        let (temp, top_p, top_k, max_new, ignore_eos) = {
            let act = self.slots[si].active.as_ref().unwrap();
            (act.job.temperature, act.job.top_p, act.job.top_k, act.job.max_new, act.job.ignore_eos)
        };
        let mut next_not_ingested = None;
        if let (Some(d), Some(dc), Some(dws)) = (&self.drafter, &mut self.slots[si].dc, &self.dws) {
            if end + d.cfg.window > n {
                let row_bytes = self.model.tap_layers.len() * self.model.cfg.hidden * 2;
                let taps = unsafe { (self.ws.taps.as_ptr() as *const u8).add(tap_off * row_bytes) as *const std::ffi::c_void };
                d.ingest(&self.cublas, dws, dc, taps, end - off, off)?;
                self.slots[si].dc_stale = false;
            } else {
                dc.ctx_len = end;
                next_not_ingested = Some((off, end));
            }
        }
        let chunk_ms = t_chunk.elapsed().as_secs_f64() * 1e3;
        self.telemetry.record_prefill_tokens(end - off, chunk_ms);

        if !is_last {
            if let Some(ref mut act) = self.slots[si].active {
                act.phase = SlotPhase::Prefilling { off: end, not_ingested: next_not_ingested };
            }
            return Ok(());
        }

        // Prefill finished: sample first token from ws.logits[logit_row].
        let anchor = if logit_row == 0 && argmax_opt.is_none() {
            let (k0, a) = self.accept(&[0], 1, temp, top_p, top_k)?;
            debug_assert_eq!(k0, 0);
            a
        } else {
            self.sample_row(logit_row, argmax_opt, temp, top_p, top_k)?
        };
        crate::cuda::sync()?;

        let eos = self.model.cfg.eos.clone();
        let (prefill_ms, send_ok) = {
            let slot = &mut self.slots[si];
            let act = slot.active.as_mut().unwrap();
            slot.cached = act.job.prompt.clone();
            act.prefill_ms = act.t_start.elapsed().as_secs_f64() * 1e3;
            act.produced = 1;
            act.sam.push(anchor);
            let ok = act.job.tx.send(EngineEv::Tok(anchor)).is_ok();
            (act.prefill_ms, ok)
        };
        let _ = prefill_ms;
        self.telemetry.record_decode_tokens(1);
        if !send_ok {
            self.finish_slot(si, "cancelled");
            return Ok(());
        }
        if !ignore_eos && eos.contains(&anchor) {
            self.finish_slot(si, "stop");
            return Ok(());
        }
        if 1 >= max_new {
            self.finish_slot(si, "length");
            return Ok(());
        }
        if let Some(ref mut act) = self.slots[si].active {
            act.t_dec = Some(Instant::now());
            act.phase = SlotPhase::Decoding { anchor };
        }
        Ok(())
    }

    /// Run one DFlash2 speculative decode step on a single active decoding slot `si`.
    fn step_decode_single(&mut self, si: usize) -> Result<()> {
        let (anchor, produced, max_new, temp, top_p, top_k, ema_accept) = {
            let act = self.slots[si].active.as_ref().unwrap();
            let SlotPhase::Decoding { anchor } = act.phase else {
                return Ok(());
            };
            (anchor, act.produced, act.job.max_new, act.job.temperature, act.job.top_p, act.job.top_k, act.ema_accept)
        };
        let anchor_pos = self.slots[si].cache.seq_len;
        let room = self.slots[si].cache.max_ctx.saturating_sub(anchor_pos);
        if room < 2 {
            self.finish_slot(si, "length");
            return Ok(());
        }
        // One slot can draft past the drafter's 16-token training block at almost no extra cost.
        let predictable = ema_accept >= PREDICTABLE_ACCEPT;
        let block = match (&self.drafter, self.draft_block) {
            (Some(_), 16) => if predictable { LONG_DRAFT } else { TREE_DRAFT },
            (_, b) => b,
        };
        let blk = block.min(room).min(max_new - produced + 1);
        let use_draft = !self.slots[si].dc_stale && blk >= 2;
        static USE_SUFFIX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_suffix = *USE_SUFFIX.get_or_init(|| std::env::var("MUSE_NO_SUFFIX").as_deref() != Ok("1"));
        static TREE_MODE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
        // 0 = off, 1 = always on, 2 = auto (activate on low-acceptance prose/reasoning, zero overhead on code/JSON)
        let tree_mode = *TREE_MODE.get_or_init(|| match std::env::var("MUSE_TREE").as_deref() {
            Ok("0") => 0,
            Ok("1") => 1,
            _ => 2,
        });
        let sam_draft = if use_suffix && blk >= 2 {
            let has_drafter = self.drafter.is_some() && use_draft;
            // When DFlash2 is active, only bypass it for high-confidence verbatim suffix matches (>= 32 tokens; shorter ones are accepted less than its own drafts);
            // when no drafter is active, fall back to a lower threshold (>= 4 tokens) for free speculation.
            let min_m = if has_drafter { 32usize } else { 4usize };
            let min_prop = min_m.min(blk - 1);
            self.slots[si].active.as_ref().and_then(|act| {
                act.sam.draft(min_m, blk - 1).and_then(|(_mlen, toks)| {
                    if toks.len() >= min_prop {
                        let mut v = Vec::with_capacity(1 + toks.len());
                        v.push(anchor);
                        v.extend_from_slice(&toks);
                        Some(v)
                    } else {
                        None
                    }
                })
            })
        } else {
            None
        };
        let use_tree = sam_draft.is_none()
            && use_draft
            && self.drafter.is_some()
            && self.slots[si].dc.is_some()
            && self.dws.is_some()
            && blk >= 8
            && room >= MUSE_MAX_TREE_T
            && (tree_mode == 1 || (tree_mode == 2 && !predictable));

        if use_tree {
            let tree = {
                let d = self.drafter.as_ref().unwrap();
                let dc = self.slots[si].dc.as_ref().unwrap();
                let dws = self.dws.as_mut().unwrap();
                d.draft_to_device(&self.cublas, &self.model, dws, &[(dc, anchor, anchor_pos)], blk, None)?;
                d.build_tree(dws, anchor, blk)?
            };
            self.model.forward_tree(&self.cublas, &mut self.slots[si].cache, &mut self.ws, &tree.ids, &tree.depth, &tree.seen)?;
            self.ws_taps_owner = Some(si);

            // Follow the target's own choices down the tree.
            let rows = tree.ids.len();
            let argmax = if temp <= 1e-5 { Some(self.model.argmax_rows(&self.ws, rows)?) } else { None };
            let gpu_topk = if argmax.is_none() && (1..=MUSE_GPU_TOPK_MAX).contains(&top_k) {
                Some(self.model.topk_rows(&self.ws, rows, top_k)?)
            } else {
                None
            };
            let mut path = vec![0usize];
            let mut emit: Vec<i32> = Vec::new();
            loop {
                let r = path[path.len() - 1];
                let tok = if let Some(ref a) = argmax {
                    a[r]
                } else if let Some((ref ids, ref vals, ref cnt)) = gpu_topk {
                    let m = (cnt[r] as usize).min(top_k);
                    let base = r * top_k;
                    let Some((ids, p)) = topk_dist(&ids[base..base + m], &vals[base..base + m], temp, top_p) else {
                        bail!("logits row {} has no finite value (numerical blow-up)", r);
                    };
                    sample_from(&ids, &p, &mut rand::thread_rng())
                } else {
                    self.sample_row(r, None, temp, top_p, top_k)?
                };
                emit.push(tok);
                match tree.child(r, tok) {
                    Some(c) => path.push(c),
                    None => break,
                }
            }
            let n_accept = path.len();
            let next_anchor = emit[n_accept - 1];
            // Move the accepted rows' K/V and drafter features behind each other. Sources never lie
            // before their target (parents come first), so ascending order is safe.
            let tap_row = self.model.tap_layers.len() * self.model.cfg.hidden * 2;
            for (d, &r) in path.iter().enumerate().filter(|&(d, &r)| d != r) {
                self.model.copy_kv_slot_all_layers(&mut self.slots[si].cache, anchor_pos + r, anchor_pos + d)?;
                if tap_row > 0 {
                    let src = unsafe { (self.ws.taps.as_ptr() as *const u8).add(r * tap_row) as *const std::ffi::c_void };
                    self.ws.taps.copy_from_raw_device_offset(d * tap_row, src, tap_row)?;
                }
            }
            self.slots[si].cache.seq_len = anchor_pos + n_accept;
            self.slots[si].cached.extend(path.iter().map(|&r| tree.ids[r]));

            if !self.slots[si].dc_stale {
                if let (Some(d), Some(dc), Some(dws)) = (&self.drafter, &mut self.slots[si].dc, &self.dws) {
                    d.ingest(&self.cublas, dws, dc, self.ws.taps.as_ptr(), n_accept, anchor_pos)?;
                }
            }

            let eos = self.model.cfg.eos.clone();
            let mut n_out = 0usize;
            let mut finish: Option<&'static str> = None;
            {
                let act = self.slots[si].active.as_mut().unwrap();
                act.steps += 1;
                act.acc_total += n_accept;
                act.ema_accept = 0.75 * act.ema_accept + 0.25 * (n_accept as f32);
                for tkn in emit {
                    if act.produced >= act.job.max_new {
                        finish = Some("length");
                        break;
                    }
                    act.produced += 1;
                    act.sam.push(tkn);
                    n_out += 1;
                    if act.job.tx.send(EngineEv::Tok(tkn)).is_err() {
                        info!("muse[slot {}]: request cancelled by client after {} tokens", si + 1, act.produced);
                        finish = Some("cancelled");
                        break;
                    }
                    if !act.job.ignore_eos && eos.contains(&tkn) {
                        finish = Some("stop");
                        break;
                    }
                }
                if finish.is_none() && act.produced >= act.job.max_new {
                    finish = Some("length");
                }
                if finish.is_none() {
                    act.phase = SlotPhase::Decoding { anchor: next_anchor };
                }
            }
            self.telemetry.record_decode_tokens(n_out);
            self.telemetry.record_spec_round(n_accept, blk - 1);
            if let Some(fr) = finish {
                let keep = kept_after_stop(n_accept, n_out);
                let new_len = anchor_pos + keep;
                self.slots[si].cache.seq_len = new_len;
                self.slots[si].cached.truncate(new_len);
                if let Some(ref mut dc) = self.slots[si].dc {
                    dc.ctx_len = dc.ctx_len.min(new_len);
                }
                self.finish_slot(si, fr);
            }
            return Ok(());
        }
        let (draft, t) = if let Some(sd) = sam_draft {
            let t = sd.len();
            self.model.forward_graphed(&self.cublas, &mut self.slots[si].cache, &mut self.ws, &sd, t)?;
            (sd, t)
        } else if use_draft && self.drafter.is_some() && self.slots[si].dc.is_some() && self.dws.is_some() {
            // Zero-bubble GPU handoff: launch drafter -> async D2D blk_ids -> launch target verify!
            {
                let d = self.drafter.as_ref().unwrap();
                let dc = self.slots[si].dc.as_ref().unwrap();
                let dws = self.dws.as_mut().unwrap();
                d.draft_to_device(&self.cublas, &self.model, dws, &[(dc, anchor, anchor_pos)], blk, Some(&self.ws.ids))?;
            }
            self.model.forward_graphed_device_ids(&self.cublas, &mut self.slots[si].cache, &mut self.ws, blk, blk)?;
            // For greedy/GPU-topk, accept() will launch argmax/topk first, or read_drafted_ids syncs once.
            // Launch argmax before reading drafted IDs when greedy so only one GPU->CPU sync happens!
            if temp <= 1e-5 {
                let verified = self.model.argmax_rows(&self.ws, blk)?;
                let draft = MuseDrafter::read_drafted_ids(self.dws.as_ref().unwrap(), blk)?;
                self.ws_taps_owner = Some(si);
                let mut k = 0;
                while k + 1 < blk && verified[k] == draft[k + 1] {
                    k += 1;
                }
                let next = verified[k];
                let n_accept = k + 1;
                self.slots[si].cache.seq_len = anchor_pos + n_accept;
                self.slots[si].cached.extend_from_slice(&draft[..n_accept]);
                if !self.slots[si].dc_stale {
                    if let (Some(d), Some(dc), Some(dws)) = (&self.drafter, &mut self.slots[si].dc, &self.dws) {
                        d.ingest(&self.cublas, dws, dc, self.ws.taps.as_ptr(), n_accept, anchor_pos)?;
                    }
                }
                let eos = self.model.cfg.eos.clone();
                let mut emit: Vec<i32> = draft[1..n_accept].to_vec();
                emit.push(next);
                let mut n_out = 0usize;
                let mut finish: Option<&'static str> = None;
                {
                    let act = self.slots[si].active.as_mut().unwrap();
                    act.steps += 1;
                    act.acc_total += n_accept;
                    act.ema_accept = 0.75 * act.ema_accept + 0.25 * (n_accept as f32);
                    for tkn in emit {
                        if act.produced >= act.job.max_new {
                            finish = Some("length");
                            break;
                        }
                        act.produced += 1;
                        act.sam.push(tkn);
                        n_out += 1;
                        if act.job.tx.send(EngineEv::Tok(tkn)).is_err() {
                            info!("muse[slot {}]: request cancelled by client after {} tokens", si + 1, act.produced);
                            finish = Some("cancelled");
                            break;
                        }
                        if !act.job.ignore_eos && eos.contains(&tkn) {
                            finish = Some("stop");
                            break;
                        }
                    }
                    if finish.is_none() && act.produced >= act.job.max_new {
                        finish = Some("length");
                    }
                    if finish.is_none() {
                        act.phase = SlotPhase::Decoding { anchor: next };
                    }
                }
                self.telemetry.record_decode_tokens(n_out);
                self.telemetry.record_spec_round(n_accept, blk - 1);
                if let Some(fr) = finish {
                    let keep = kept_after_stop(n_accept, n_out);
                    let new_len = anchor_pos + keep;
                    self.slots[si].cache.seq_len = new_len;
                    self.slots[si].cached.truncate(new_len);
                    if let Some(ref mut dc) = self.slots[si].dc {
                        dc.ctx_len = dc.ctx_len.min(new_len);
                    }
                    self.finish_slot(si, fr);
                }
                return Ok(());
            }
            let draft = MuseDrafter::read_drafted_ids(self.dws.as_ref().unwrap(), blk)?;
            (draft, blk)
        } else {
            let draft = vec![anchor];
            self.model.forward_graphed(&self.cublas, &mut self.slots[si].cache, &mut self.ws, &draft, 1)?;
            (draft, 1)
        };
        self.ws_taps_owner = Some(si);
        let (k, next) = self.accept(&draft, t, temp, top_p, top_k)?;
        let n_accept = k + 1;
        self.slots[si].cache.seq_len = anchor_pos + n_accept;
        self.slots[si].cached.extend_from_slice(&draft[..n_accept]);
        if !self.slots[si].dc_stale {
            if let (Some(d), Some(dc), Some(dws)) = (&self.drafter, &mut self.slots[si].dc, &self.dws) {
                d.ingest(&self.cublas, dws, dc, self.ws.taps.as_ptr(), n_accept, anchor_pos)?;
            }
        }

        let eos = self.model.cfg.eos.clone();
        let mut emit: Vec<i32> = draft[1..n_accept].to_vec();
        emit.push(next);
        let mut n_out = 0usize;
        let mut finish: Option<&'static str> = None;
        {
            let act = self.slots[si].active.as_mut().unwrap();
            act.steps += 1;
            act.acc_total += n_accept;
            act.ema_accept = 0.75 * act.ema_accept + 0.25 * (n_accept as f32);
            for tkn in emit {
                if act.produced >= act.job.max_new {
                    finish = Some("length");
                    break;
                }
                act.produced += 1;
                act.sam.push(tkn);
                n_out += 1;
                if act.job.tx.send(EngineEv::Tok(tkn)).is_err() {
                    info!("muse[slot {}]: request cancelled by client after {} tokens", si + 1, act.produced);
                    finish = Some("cancelled");
                    break;
                }
                if !act.job.ignore_eos && eos.contains(&tkn) {
                    finish = Some("stop");
                    break;
                }
            }
            if finish.is_none() && act.produced >= act.job.max_new {
                finish = Some("length");
            }
            if finish.is_none() {
                act.phase = SlotPhase::Decoding { anchor: next };
            }
        }
        self.telemetry.record_decode_tokens(n_out);
        if t > 1 {
            self.telemetry.record_spec_round(n_accept, t - 1);
        }
        if let Some(fr) = finish {
            // drop accepted-but-unemitted tokens (after EOS / max_tokens) from the reusable prefix
            let keep = kept_after_stop(n_accept, n_out);
            let new_len = anchor_pos + keep;
            self.slots[si].cache.seq_len = new_len;
            self.slots[si].cached.truncate(new_len);
            if let Some(ref mut dc) = self.slots[si].dc {
                dc.ctx_len = dc.ctx_len.min(new_len);
            }
            self.finish_slot(si, fr);
        }
        Ok(())
    }

    /// Run one graphed batched decode step across `active_ids` (`2..=16` decoding slots).
    fn step_decode_batched(&mut self, active_ids: &[usize]) -> Result<()> {
        let b = active_ids.len();
        let mut anchors = Vec::with_capacity(b);
        let mut anchor_positions = Vec::with_capacity(b);
        let mut params = Vec::with_capacity(b);
        let mut all_greedy = true;
        for &si in active_ids {
            let act = self.slots[si].active.as_ref().unwrap();
            let SlotPhase::Decoding { anchor } = act.phase else {
                unreachable!();
            };
            anchors.push(anchor);
            anchor_positions.push(self.slots[si].cache.seq_len);
            if act.job.temperature > 1e-5 {
                all_greedy = false;
            }
            params.push((act.job.temperature, act.job.top_p, act.job.top_k));
        }

        // Gather mutable references to each active slot's MuseCache without aliasing.
        let mut cache_ptrs: Vec<*mut MuseCache> = Vec::with_capacity(b);
        for &si in active_ids {
            cache_ptrs.push(&mut self.slots[si].cache as *mut MuseCache);
        }
        let mut cache_refs: Vec<&mut MuseCache> = cache_ptrs.into_iter().map(|p| unsafe { &mut *p }).collect();
        self.model.forward_batched_graphed(&self.cublas, &mut cache_refs, &mut self.ws, &anchors)?;
        drop(cache_refs);
        self.ws_taps_owner = None;
        let kept: Vec<(usize, usize, usize)> =
            active_ids.iter().zip(&anchor_positions).map(|(&si, &pos)| (si, pos, 1)).collect();
        self.ingest_taps_batched(&kept, 1, 0)?;

        let argmax_all = if all_greedy || params.iter().any(|&(t, _, _)| t <= 1e-5) {
            Some(self.model.argmax_rows(&self.ws, b)?)
        } else {
            None
        };
        let gpu_k = params
            .iter()
            .filter(|&&(t, _, k)| t > 1e-5 && (1..=MUSE_GPU_TOPK_MAX).contains(&k))
            .map(|&(_, _, k)| k)
            .max()
            .unwrap_or(0);
        let topk_all = if gpu_k > 0 {
            Some((gpu_k, self.model.topk_rows(&self.ws, b, gpu_k)?))
        } else {
            None
        };

        let eos = self.model.cfg.eos.clone();
        let mut rng = rand::thread_rng();
        let mut total_emitted = 0usize;
        let mut to_finish: Vec<(usize, &'static str)> = Vec::new();
        for (bi, &si) in active_ids.iter().enumerate() {
            let (temp, top_p, top_k) = params[bi];
            let next = if temp > 1e-5 && gpu_k > 0 && (1..=gpu_k).contains(&top_k) {
                let (gk, (ref tk_ids, ref tk_vals, ref tk_cnt)) = *topk_all.as_ref().unwrap();
                let m = (tk_cnt[bi] as usize).min(top_k);
                let base = bi * gk;
                let Some((ids, p)) = topk_dist(&tk_ids[base..base + m], &tk_vals[base..base + m], temp, top_p) else {
                    bail!("logits row {} has no finite value (numerical blow-up)", bi);
                };
                sample_from(&ids, &p, &mut rng)
            } else {
                self.sample_row(bi, argmax_all.as_deref(), temp, top_p, top_k)?
            };
            self.slots[si].cached.push(anchors[bi]);
            let cur_seq_len = self.slots[si].cache.seq_len;
            let slot_ctx = self.slots[si].cache.max_ctx;
            let act = self.slots[si].active.as_mut().unwrap();
            act.steps += 1;
            act.acc_total += 1;
            act.produced += 1;
            act.sam.push(next);
            total_emitted += 1;
            if act.job.tx.send(EngineEv::Tok(next)).is_err() {
                info!("muse[slot {}]: request cancelled by client after {} tokens", si + 1, act.produced);
                to_finish.push((si, "cancelled"));
            } else if !act.job.ignore_eos && eos.contains(&next) {
                to_finish.push((si, "stop"));
            } else if act.produced >= act.job.max_new || cur_seq_len + 1 >= slot_ctx {
                to_finish.push((si, "length"));
            } else {
                act.phase = SlotPhase::Decoding { anchor: next };
            }
        }
        self.telemetry.record_decode_tokens(total_emitted);
        for (si, fr) in to_finish {
            self.finish_slot(si, fr);
        }
        Ok(())
    }

    /// Hybrid batched DFlash2 speculative verify across `active_ids` (`2..=16` decoding slots),
    /// each drafting `blk` tokens (`B * blk <= MUSE_MAX_BATCH`).
    fn step_decode_batched_verify(&mut self, active_ids: &[usize], blk: usize) -> Result<()> {
        let b = active_ids.len();
        static USE_SUFFIX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_suffix = *USE_SUFFIX.get_or_init(|| std::env::var("MUSE_NO_SUFFIX").as_deref() != Ok("1"));

        // Check if any slot has a high-confidence verbatim suffix match; if none do, use zero-bubble GPU handoff!
        let has_any_sam = use_suffix
            && blk >= 2
            && active_ids.iter().any(|&si| {
                self.slots[si]
                    .active
                    .as_ref()
                    .and_then(|act| act.sam.draft(8, blk - 1))
                    .is_some_and(|(_, toks)| toks.len() >= blk - 1)
            });

        if !has_any_sam && blk >= 2 {
            let mut anchor_positions = Vec::with_capacity(b);
            let mut params = Vec::with_capacity(b);
            let mut anchors = Vec::with_capacity(b);
            let mut any_greedy = false;
            for &si in active_ids {
                let act = self.slots[si].active.as_ref().unwrap();
                let SlotPhase::Decoding { anchor } = act.phase else { unreachable!() };
                if act.job.temperature <= 1e-5 {
                    any_greedy = true;
                }
                anchor_positions.push(self.slots[si].cache.seq_len);
                params.push((act.job.temperature, act.job.top_p, act.job.top_k));
                anchors.push(anchor);
            }
            {
                let (Some(d), Some(dws)) = (&self.drafter, &mut self.dws) else {
                    bail!("step_decode_batched_verify called without drafter");
                };
                let mut reqs = Vec::with_capacity(b);
                for (bi, &si) in active_ids.iter().enumerate() {
                    let dc = self.slots[si].dc.as_ref().ok_or_else(|| anyhow::anyhow!("batched_verify: slot has no draft cache"))?;
                    reqs.push((dc, anchors[bi], anchor_positions[bi]));
                }
                d.draft_to_device(&self.cublas, &self.model, dws, &reqs, blk, Some(&self.ws.ids))?;
            }
            let mut cache_ptrs: Vec<*mut MuseCache> = Vec::with_capacity(b);
            for &si in active_ids {
                cache_ptrs.push(&mut self.slots[si].cache as *mut MuseCache);
            }
            let mut cache_refs: Vec<&mut MuseCache> = cache_ptrs.into_iter().map(|p| unsafe { &mut *p }).collect();
            self.model.forward_batched_verify_graphed_device_ids(&self.cublas, &mut cache_refs, &mut self.ws, b, blk)?;
            drop(cache_refs);
            self.ws_taps_owner = None;
            let packed_ids = MuseDrafter::read_drafted_ids(self.dws.as_ref().unwrap(), b * blk)?;
            let prep = VerifyPrep { packed_ids, anchor_positions, params, any_greedy };
            return self.verify_finish(active_ids, blk, &prep, 0, 0);
        }

        let prep = self.verify_prepare(active_ids, blk)?;
        let mut cache_ptrs: Vec<*mut MuseCache> = Vec::with_capacity(b);
        for &si in active_ids {
            cache_ptrs.push(&mut self.slots[si].cache as *mut MuseCache);
        }
        let mut cache_refs: Vec<&mut MuseCache> = cache_ptrs.into_iter().map(|p| unsafe { &mut *p }).collect();
        self.model.forward_batched_verify_graphed(&self.cublas, &mut cache_refs, &mut self.ws, &prep.packed_ids, b, blk)?;
        drop(cache_refs);
        self.ws_taps_owner = None;
        self.verify_finish(active_ids, blk, &prep, 0, 0)
    }

    /// Prepare `blk` tokens per slot in `active_ids`: `[anchor]` when `blk == 1` (plain decode,
    /// no drafter required), or anchor + `blk - 1` proposals (SuffixAutomaton for high-confidence
    /// verbatim matches, DFlash2 for the remaining slots) when `blk >= 2`.
    fn verify_prepare(&mut self, active_ids: &[usize], blk: usize) -> Result<VerifyPrep> {
        let b = active_ids.len();
        let mut prep = VerifyPrep {
            packed_ids: Vec::with_capacity(b * blk),
            anchor_positions: Vec::with_capacity(b),
            params: Vec::with_capacity(b),
            any_greedy: false,
        };
        let mut anchors = Vec::with_capacity(b);
        for &si in active_ids {
            let (anchor, temp, top_p, top_k) = {
                let act = self.slots[si].active.as_ref().unwrap();
                let SlotPhase::Decoding { anchor } = act.phase else { unreachable!() };
                (anchor, act.job.temperature, act.job.top_p, act.job.top_k)
            };
            if temp <= 1e-5 {
                prep.any_greedy = true;
            }
            let anchor_pos = self.slots[si].cache.seq_len;
            prep.anchor_positions.push(anchor_pos);
            prep.params.push((temp, top_p, top_k));
            anchors.push(anchor);
        }
        if blk == 1 {
            prep.packed_ids = anchors;
            return Ok(prep);
        }

        static USE_SUFFIX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_suffix = *USE_SUFFIX.get_or_init(|| std::env::var("MUSE_NO_SUFFIX").as_deref() != Ok("1"));

        let mut sam_hits: Vec<Option<Vec<i32>>> = Vec::with_capacity(b);
        let mut df_indices: Vec<usize> = Vec::new();
        for (bi, &si) in active_ids.iter().enumerate() {
            let hit = if use_suffix {
                self.slots[si]
                    .active
                    .as_ref()
                    .and_then(|act| act.sam.draft(8, blk - 1))
                    .and_then(|(_, toks)| if toks.len() >= blk - 1 { Some(toks) } else { None })
            } else {
                None
            };
            if hit.is_none() {
                df_indices.push(bi);
            }
            sam_hits.push(hit);
        }

        let df_packed = if !df_indices.is_empty() {
            let (Some(d), Some(dws)) = (&self.drafter, &mut self.dws) else {
                bail!("verify_prepare called without drafter");
            };
            let mut reqs = Vec::with_capacity(df_indices.len());
            for &bi in &df_indices {
                let si = active_ids[bi];
                let dc = self.slots[si].dc.as_ref().ok_or_else(|| anyhow::anyhow!("verify_prepare: slot has no draft cache"))?;
                reqs.push((dc, anchors[bi], prep.anchor_positions[bi]));
            }
            d.draft(&self.cublas, &self.model, dws, &reqs, blk)?
        } else {
            Vec::new()
        };

        let mut df_cursor = 0usize;
        for bi in 0..b {
            if let Some(ref toks) = sam_hits[bi] {
                prep.packed_ids.push(anchors[bi]);
                prep.packed_ids.extend_from_slice(&toks[..blk - 1]);
            } else {
                let off = df_cursor * blk;
                prep.packed_ids.extend_from_slice(&df_packed[off..off + blk]);
                df_cursor += 1;
            }
        }
        Ok(prep)
    }

    /// Feed accepted target taps to the drafter caches in one pass. `kept` lists `(slot, start_pos, n)`
    /// in batch order; slot `i`'s taps start at `ws.taps` row `tap_off + i * stride`.
    fn ingest_taps_batched(&mut self, kept: &[(usize, usize, usize)], stride: usize, tap_off: usize) -> Result<()> {
        let (Some(d), Some(dws)) = (&self.drafter, &self.dws) else {
            return Ok(());
        };
        let mut by_slot: Vec<Option<&mut DraftCache>> = self
            .slots
            .iter_mut()
            .map(|s| if s.dc_stale { None } else { s.dc.as_mut() })
            .collect();
        let mut targets: Vec<Option<(&mut DraftCache, usize, usize)>> =
            kept.iter().map(|&(si, pos, n)| by_slot[si].take().map(|dc| (dc, pos, n))).collect();
        let row_bytes = self.model.tap_layers.len() * self.model.cfg.hidden * 2;
        let taps = unsafe { (self.ws.taps.as_ptr() as *const u8).add(tap_off * row_bytes) as *const std::ffi::c_void };
        d.ingest_batched(&self.cublas, dws, taps, stride, &mut targets)
    }

    /// Accept/sample against the verify logits (`ws.logits` rows `logit_off..`), ingest the accepted
    /// taps (`ws.taps` rows `tap_off..`), stream tokens and finish slots that are done.
    fn verify_finish(&mut self, active_ids: &[usize], blk: usize, prep: &VerifyPrep, logit_off: usize, tap_off: usize) -> Result<()> {
        let b = active_ids.len();
        let total_t = b * blk;
        let packed_ids = &prep.packed_ids;
        let anchor_positions = &prep.anchor_positions;
        let params = &prep.params;
        let any_greedy = prep.any_greedy;
        let n_rows = logit_off + total_t;

        let argmax_all = if any_greedy {
            Some(self.model.argmax_rows(&self.ws, n_rows)?)
        } else {
            None
        };
        let gpu_k = params
            .iter()
            .filter(|&&(t, _, k)| t > 1e-5 && (1..=MUSE_GPU_TOPK_MAX).contains(&k))
            .map(|&(_, _, k)| k)
            .max()
            .unwrap_or(0);
        let topk_all = if gpu_k > 0 {
            Some((gpu_k, self.model.topk_rows(&self.ws, n_rows, gpu_k)?))
        } else {
            None
        };

        let eos = self.model.cfg.eos.clone();
        let v = self.model.cfg.vocab;
        let mut rng = rand::thread_rng();
        let mut total_emitted = 0usize;
        let mut total_accepted = 0usize;
        let mut to_finish: Vec<(usize, &'static str)> = Vec::new();

        for (bi, &si) in active_ids.iter().enumerate() {
            let (temp, top_p, top_k) = params[bi];
            let row_base = bi * blk;
            let lrow = logit_off + row_base;
            let draft = &packed_ids[row_base..row_base + blk];
            let anchor_pos = anchor_positions[bi];

            // Verify this slot's `blk` rows
            let (k, next) = if temp <= 1e-5 {
                let am = argmax_all.as_ref().unwrap();
                let mut k = 0usize;
                while k + 1 < blk && am[lrow + k] == draft[k + 1] {
                    k += 1;
                }
                (k, am[lrow + k])
            } else if gpu_k > 0 && (1..=gpu_k).contains(&top_k) {
                let (gk, (ref tk_ids, ref tk_vals, ref tk_cnt)) = *topk_all.as_ref().unwrap();
                let mut res = None;
                for i in 0..blk {
                    let r = lrow + i;
                    let m = (tk_cnt[r] as usize).min(top_k);
                    let off = r * gk;
                    let Some((ids, p)) = topk_dist(&tk_ids[off..off + m], &tk_vals[off..off + m], temp, top_p) else {
                        bail!("logits row {} has no finite value (numerical blow-up)", r);
                    };
                    let x = sample_from(&ids, &p, &mut rng);
                    if i + 1 < blk && x == draft[i + 1] {
                        continue;
                    }
                    res = Some((i, x));
                    break;
                }
                res.unwrap_or((blk - 1, draft[blk - 1]))
            } else {
                let mut res = None;
                for i in 0..blk {
                    let r = lrow + i;
                    let row_bytes = unsafe { std::slice::from_raw_parts_mut(self.host_logits.as_mut_ptr() as *mut u8, v * 4) };
                    self.ws.logits.copy_to_host_offset(r * v * 4, row_bytes)?;
                    let Some((ids, p)) = row_dist(&self.host_logits, temp, top_k, top_p, &mut self.sample_idx) else {
                        bail!("logits row {} has no finite value (numerical blow-up)", r);
                    };
                    let x = sample_from(&ids, &p, &mut rng);
                    if i + 1 < blk && x == draft[i + 1] {
                        continue;
                    }
                    res = Some((i, x));
                    break;
                }
                res.unwrap_or((blk - 1, draft[blk - 1]))
            };

            let n_accept = k + 1;
            total_accepted += n_accept;
            self.slots[si].cache.seq_len = anchor_pos + n_accept;
            self.slots[si].cached.extend_from_slice(&draft[..n_accept]);
            let mut emit: Vec<i32> = draft[1..n_accept].to_vec();
            emit.push(next);
            let mut n_out = 0usize;
            let mut finish: Option<&'static str> = None;
            {
                let cur_seq_len = self.slots[si].cache.seq_len;
                let slot_ctx = self.slots[si].cache.max_ctx;
                let act = self.slots[si].active.as_mut().unwrap();
                act.steps += 1;
                act.acc_total += n_accept;
                act.ema_accept = 0.75 * act.ema_accept + 0.25 * (n_accept as f32);
                for tkn in emit {
                    if act.produced >= act.job.max_new {
                        finish = Some("length");
                        break;
                    }
                    act.produced += 1;
                    act.sam.push(tkn);
                    n_out += 1;
                    total_emitted += 1;
                    if act.job.tx.send(EngineEv::Tok(tkn)).is_err() {
                        info!("muse[slot {}]: request cancelled by client after {} tokens", si + 1, act.produced);
                        finish = Some("cancelled");
                        break;
                    }
                    if !act.job.ignore_eos && eos.contains(&tkn) {
                        finish = Some("stop");
                        break;
                    }
                }
                if finish.is_none() && (act.produced >= act.job.max_new || cur_seq_len + 1 >= slot_ctx) {
                    finish = Some("length");
                }
                if finish.is_none() {
                    act.phase = SlotPhase::Decoding { anchor: next };
                }
            }
            if let Some(fr) = finish {
                let keep = kept_after_stop(n_accept, n_out);
                let new_len = anchor_pos + keep;
                self.slots[si].cache.seq_len = new_len;
                self.slots[si].cached.truncate(new_len);
                if let Some(ref mut dc) = self.slots[si].dc {
                    dc.ctx_len = dc.ctx_len.min(new_len);
                }
                to_finish.push((si, fr));
            }
        }
        // Ingest what each slot kept (`seq_len` already excludes tokens after a stop).
        let kept: Vec<(usize, usize, usize)> = active_ids
            .iter()
            .zip(anchor_positions)
            .map(|(&si, &pos)| (si, pos, self.slots[si].cache.seq_len - pos))
            .collect();
        self.ingest_taps_batched(&kept, blk, tap_off)?;
        self.telemetry.record_decode_tokens(total_emitted);
        if blk >= 2 {
            self.telemetry.record_spec_round(total_accepted, b * (blk - 1));
        }
        for (si, fr) in to_finish {
            self.finish_slot(si, fr);
        }
        Ok(())
    }

    /// Draft block for a speculative verify over `ids` (`1..=8` decoding slots that all have a
    /// fresh DraftCache), bounded by context room and remaining output; `< 2` means no speculation.
    fn hybrid_block(&self, ids: &[usize]) -> usize {
        let b = ids.len();
        if b == 0
            || b > MUSE_MAX_BATCH / 2
            || self.drafter.is_none()
            || self.draft_block < 2
            || !ids.iter().all(|&si| !self.slots[si].dc_stale && self.slots[si].dc.is_some())
        {
            return 1;
        }
        let min_room = ids.iter().map(|&si| self.slots[si].cache.max_ctx.saturating_sub(self.slots[si].cache.seq_len)).min().unwrap_or(0);
        let min_rem = ids
            .iter()
            .map(|&si| {
                let a = self.slots[si].active.as_ref().unwrap();
                a.job.max_new.saturating_sub(a.produced)
            })
            .min()
            .unwrap_or(0);
        let mut blk = (MUSE_MAX_BATCH / b).min(self.draft_block).min(min_room).min(min_rem + 1);
        // For B=3..=4, total_t=32 (blk=8) runs ~20ms faster than total_t=64 (blk=16) when
        // average acceptance is low (<6); only step up to blk>8 when sessions are accepting long spans.
        if b * blk > 32 && blk > 8 {
            let avg_ema: f32 = ids
                .iter()
                .filter_map(|&si| self.slots[si].active.as_ref().map(|a| a.ema_accept))
                .sum::<f32>()
                / (b as f32);
            if avg_ema < 6.0 {
                blk = (32 / b).max(1).min(blk);
            }
        }
        blk
    }

    /// One packed multi-prefill + optional verify pass: packs chunks from `pf_ids` (up to `pf_budget`
    /// total tokens) plus `blk` tokens for every slot in `dec_ids` (`dec_ids` may be empty for pure
    /// multi-slot prefill bursts), sharing all linear layers in one 30B weight read.
    fn step_packed_mixed(&mut self, pf_ids: &[usize], dec_ids: &[usize], blk: usize, pf_budget: usize) -> Result<()> {
        let b = dec_ids.len();
        let v_rows = if b > 0 { b * blk } else { 0 };
        let mut rem_budget = pf_budget.min(self.ws.max_t.saturating_sub(v_rows));
        let mut taken: Vec<(usize, PrefillChunk)> = Vec::with_capacity(pf_ids.len());
        for &psi in pf_ids {
            if rem_budget == 0 {
                break;
            }
            if let Some(chunk) = self.prefill_take_chunk(psi, rem_budget)? {
                rem_budget = rem_budget.saturating_sub(chunk.ids.len());
                taken.push((psi, chunk));
            }
        }
        if taken.is_empty() {
            return Ok(()); // all prefilling clients went away; decoding slots run on next iteration
        }
        let prep = if b > 0 {
            Some(self.verify_prepare(dec_ids, blk)?)
        } else {
            None
        };
        let t0 = Instant::now();
        let mut pf_ptrs: Vec<(*mut MuseCache, usize, bool)> = Vec::with_capacity(taken.len());
        let mut t_p = 0usize;
        let mut n_pf_logits = 0usize;
        let mut overlay = Vec::new();
        for (idx, &(psi, ref ch)) in taken.iter().enumerate() {
            overlay.extend(ch.overlay.iter().map(|&(row, src, n)| (t_p + row, src, n)));
            pf_ptrs.push((&mut self.slots[psi].cache as *mut MuseCache, idx, ch.is_last));
            t_p += ch.ids.len();
            if ch.is_last {
                n_pf_logits += 1;
            }
        }
        let mut cache_ptrs: Vec<*mut MuseCache> = Vec::with_capacity(b);
        for &si in dec_ids {
            cache_ptrs.push(&mut self.slots[si].cache as *mut MuseCache);
        }
        let mut pf_segs: Vec<PrefillSeg<'_>> = pf_ptrs
            .into_iter()
            .map(|(p, idx, want_logit)| PrefillSeg {
                cache: unsafe { &mut *p },
                ids: &taken[idx].1.ids,
                want_logit,
            })
            .collect();
        let mut cache_refs: Vec<&mut MuseCache> = cache_ptrs.into_iter().map(|p| unsafe { &mut *p }).collect();
        let v_ids: &[i32] = prep.as_ref().map(|p| p.packed_ids.as_slice()).unwrap_or(&[]);
        *self.ws.overlay.borrow_mut() = overlay;
        self.model.forward_packed_mixed(&self.cublas, &mut pf_segs, &mut cache_refs, &mut self.ws, v_ids, b, blk)?;
        drop(pf_segs);
        drop(cache_refs);

        self.ws_taps_owner = if taken.len() == 1 { Some(taken[0].0) } else { None };

        // Batched argmax across finished prefill rows when any greedy slot finished prefill.
        let any_pf_greedy = n_pf_logits > 0
            && taken.iter().any(|&(psi, ref ch)| {
                ch.is_last && self.slots[psi].active.as_ref().is_some_and(|a| a.job.temperature <= 1e-5)
            });
        let pf_argmax = if any_pf_greedy {
            Some(self.model.argmax_rows(&self.ws, n_pf_logits)?)
        } else {
            None
        };

        if let Some(ref prep) = prep {
            self.verify_finish(dec_ids, blk, prep, n_pf_logits, t_p)?;
        }
        let mut tap_off = 0usize;
        let mut logit_row = 0usize;
        for &(psi, ref chunk) in &taken {
            let lr = logit_row;
            if chunk.is_last {
                logit_row += 1;
            }
            self.prefill_finish_chunk_at(psi, chunk, lr, tap_off, pf_argmax.as_deref(), t0)?;
            tap_off += chunk.ids.len();
        }
        Ok(())
    }

    /// Run the continuous-batching scheduler loop until `rx` is closed.
    pub fn run_loop(&mut self, rx: std::sync::mpsc::Receiver<EngineJob>) {
        let mut queue: VecDeque<EngineJob> = VecDeque::new();
        self.publish_telemetry(0, "idle");
        loop {
            // Drain newly arrived jobs without blocking.
            while let Ok(job) = rx.try_recv() {
                queue.push_back(job);
            }
            let any_active = self.slots.iter().any(|s| s.active.is_some());
            if !any_active && queue.is_empty() {
                self.publish_telemetry(0, "idle");
                match rx.recv() {
                    Ok(job) => queue.push_back(job),
                    Err(_) => break,
                }
                while let Ok(job) = rx.try_recv() {
                    queue.push_back(job);
                }
            }

            self.admit_from_queue(&mut queue);

            // Drop any decoding slots whose client already disconnected.
            let mut cancelled_dec = Vec::new();
            for (si, s) in self.slots.iter().enumerate() {
                if let Some(ref act) = s.active {
                    if matches!(act.phase, SlotPhase::Decoding { .. }) && act.job.tx.is_closed() {
                        cancelled_dec.push(si);
                    }
                }
            }
            for si in cancelled_dec {
                self.finish_slot(si, "cancelled");
            }

            // 0. Packed multi-prefill + optional decode/verify pass:
            //    - When both prefilling and decoding slots exist (and mixed_chunk > 0): pack prefill chunks
            //      (up to mixed_chunk) alongside decoding slots in one forward.
            //    - When >= 2 slots are prefilling with no decoding slots yet (cold-start C4/C8/C16 burst):
            //      pack up to ws.max_t (2048) tokens across all prefilling slots in ONE forward!
            let pf_ids: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s.active.as_ref() {
                    // prompt-scoring jobs run on their own below
                    Some(a) if !a.job.prompt_logprobs && matches!(a.phase, SlotPhase::Prefilling { .. }) => Some(i),
                    _ => None,
                })
                .collect();
            let dec_ids: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s.active.as_ref().map(|a| &a.phase) {
                    Some(SlotPhase::Decoding { .. }) => Some(i),
                    _ => None,
                })
                .collect();

            if !pf_ids.is_empty() && ((self.mixed_chunk > 0 && !dec_ids.is_empty()) || (pf_ids.len() >= 2 && dec_ids.is_empty())) {
                let mut mixed_dec = Vec::with_capacity(dec_ids.len().min(MUSE_MAX_BATCH));
                for &si in &dec_ids {
                    if self.slots[si].cache.seq_len >= self.slots[si].cache.max_ctx {
                        self.finish_slot(si, "length");
                    } else if mixed_dec.len() < MUSE_MAX_BATCH {
                        mixed_dec.push(si);
                    }
                }
                let blk = if mixed_dec.is_empty() { 0 } else { self.hybrid_block(&mixed_dec).max(1) };
                let pf_budget = if mixed_dec.is_empty() { self.ws.max_t } else { self.mixed_chunk };
                self.publish_telemetry(queue.len(), if mixed_dec.is_empty() { "prefilling" } else { "decoding" });
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.step_packed_mixed(&pf_ids, &mixed_dec, blk, pf_budget)
                }));
                let err = match res {
                    Ok(Ok(())) => None,
                    Ok(Err(e)) => Some(e.to_string()),
                    Err(p) => Some(format!(
                        "internal error: {}",
                        p.downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| p.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".to_string())
                    )),
                };
                if let Some(m) = err {
                    error!(
                        "muse packed/mixed pass (pf={:?}, B={}, blk={}) failed: {}",
                        pf_ids,
                        mixed_dec.len(),
                        blk,
                        m
                    );
                    for si in pf_ids.iter().copied().chain(mixed_dec.iter().copied()) {
                        if self.slots[si].active.is_some() {
                            self.fail_slot(si, m.clone());
                        }
                    }
                }
                continue;
            }

            // 1. Run one prefill chunk if any slot is prefilling (interleaves smoothly with decoding slots).
            if let Some(si) = self
                .slots
                .iter()
                .position(|s| matches!(s.active.as_ref().map(|a| &a.phase), Some(SlotPhase::Prefilling { .. })))
            {
                self.publish_telemetry(queue.len(), "prefilling");
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.step_prefill_slot(si)));
                match res {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        error!("muse[slot {}] prefill failed: {:?}", si + 1, e);
                        self.fail_slot(si, e.to_string());
                    }
                    Err(p) => {
                        let m = p
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| p.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".to_string());
                        error!("muse[slot {}] prefill panicked (slot reset): {}", si + 1, m);
                        self.fail_slot(si, format!("internal error: {}", m));
                    }
                }
            }

            // 2. Run one decode step across all active decoding slots.
            let decoding_ids: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| match s.active.as_ref().map(|a| &a.phase) {
                    Some(SlotPhase::Decoding { .. }) => Some(i),
                    _ => None,
                })
                .collect();

            if decoding_ids.len() == 1 {
                let si = decoding_ids[0];
                self.publish_telemetry(queue.len(), "decoding");
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.step_decode_single(si)));
                match res {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        error!("muse[slot {}] decode failed: {:?}", si + 1, e);
                        self.fail_slot(si, e.to_string());
                    }
                    Err(p) => {
                        let m = p
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| p.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".to_string());
                        error!("muse[slot {}] decode panicked (slot reset): {}", si + 1, m);
                        self.fail_slot(si, format!("internal error: {}", m));
                    }
                }
            } else if decoding_ids.len() >= 2 {
                self.publish_telemetry(queue.len(), "decoding");
                // Hybrid batched DFlash2 for B = 2..=8 when all active slots have a valid DraftCache.
                let hybrid_blk = self.hybrid_block(&decoding_ids);

                let res = if hybrid_blk >= 2 {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        self.step_decode_batched_verify(&decoding_ids, hybrid_blk)
                    }))
                } else {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        self.step_decode_batched(&decoding_ids)
                    }))
                };
                match res {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        error!("muse batched decode (B={}) failed: {:?}", decoding_ids.len(), e);
                        for &si in &decoding_ids {
                            self.fail_slot(si, e.to_string());
                        }
                    }
                    Err(p) => {
                        let m = p
                            .downcast_ref::<&str>()
                            .map(|s| s.to_string())
                            .or_else(|| p.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".to_string());
                        error!("muse batched decode (B={}) panicked (slots reset): {}", decoding_ids.len(), m);
                        for &si in &decoding_ids {
                            self.fail_slot(si, format!("internal error: {}", m));
                        }
                    }
                }
            }
        }
    }
}

pub fn spawn_engine(mut engine: MuseEngine) -> std::sync::mpsc::SyncSender<EngineJob> {
    let queue_cap = (engine.num_slots() * 4).max(32);
    let (tx, rx) = std::sync::mpsc::sync_channel::<EngineJob>(queue_cap);
    std::thread::Builder::new()
        .name("muse-engine".into())
        .spawn(move || {
            engine.run_loop(rx);
        })
        .expect("spawn muse engine thread");
    tx
}

// ---------------------------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------------------------

pub struct MuseResponseStore {
    map: HashMap<String, Vec<Value>>,
    order: VecDeque<String>,
    max_entries: usize,
}

impl MuseResponseStore {
    pub fn new(max_entries: usize) -> Self {
        Self { map: HashMap::new(), order: VecDeque::new(), max_entries: max_entries.max(8) }
    }
    pub fn get(&self, id: &str) -> Option<&Vec<Value>> {
        self.map.get(id)
    }
    pub fn insert(&mut self, id: String, messages: Vec<Value>) {
        if !self.map.contains_key(&id) {
            self.order.push_back(id.clone());
        }
        self.map.insert(id, messages);
        while self.map.len() > self.max_entries {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
    }
}

pub struct MuseAppState {
    pub job_tx: std::sync::mpsc::SyncSender<EngineJob>,
    pub tokenizer: Arc<MuseTokenizer>,
    pub model_name: String,
    pub max_ctx: usize,
    pub has_vision: bool,
    pub default_effort: String,
    pub default_max_tokens: usize,
    /// Top-k when a request omits it (0 = off).
    pub default_top_k: usize,
    pub telemetry: Arc<Telemetry>,
    pub responses: Mutex<MuseResponseStore>,
}

#[derive(Deserialize)]
pub struct ChatReq {
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    #[serde(default)]
    stream: bool,
    reasoning_effort: Option<String>,
    reasoning: Option<Value>,
    response_format: Option<Value>,
    stream_options: Option<Value>,
    #[serde(default)]
    ignore_eos: bool,
}

#[derive(Deserialize)]
pub struct CompletionReq {
    model: Option<String>,
    prompt: Value,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<Value>,
    #[serde(default)]
    ignore_eos: bool,
    /// With `logprobs`: return the prompt with its log-probabilities instead of generating.
    #[serde(default)]
    echo: bool,
    logprobs: Option<u32>,
    /// Start a text prompt with the begin-of-text token, as the model's tokenizer does.
    #[serde(default = "default_true")]
    add_special_tokens: bool,
}

#[derive(Deserialize)]
struct TokenizeReq {
    #[serde(alias = "content")]
    prompt: String,
    #[serde(default)]
    add_special_tokens: bool,
}

/// Model-card top-k (`generation_config.json`); temperature / top-p follow the server-wide defaults
/// (`--temperature`, `--top-p`; the model card recommends temperature 1.0, top-p 0.95).
pub const MUSE_DEFAULT_TOP_K: usize = 64;

fn sampling(temp: Option<f32>, top_p: Option<f32>, top_k: Option<i64>, default_top_k: usize) -> Result<(f32, f32, usize), String> {
    if temp.is_some_and(|t| !t.is_finite() || !(0.0..=2.0).contains(&t)) {
        return Err("temperature must be between 0 and 2".into());
    }
    if top_p.is_some_and(|p| !p.is_finite() || p <= 0.0 || p > 1.0) {
        return Err("top_p must be in (0, 1]".into());
    }
    let (t, p) = crate::gen_defaults::sanitize_sampling(temp, top_p);
    let k = match top_k {
        None if default_top_k == 0 => usize::MAX,
        None => default_top_k,
        Some(k) if k <= 0 => usize::MAX,
        Some(k) => k as usize,
    };
    Ok((t, p, k))
}

fn bad_request(msg: impl Into<String>) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

async fn handle_models(State(st): State<Arc<MuseAppState>>) -> impl IntoResponse {
    Json(json!({"object": "list", "data": [{"id": st.model_name, "object": "model", "created": now_secs(), "owned_by": "tortoise", "max_model_len": st.max_ctx}]}))
}

async fn handle_health() -> impl IntoResponse {
    if let Some(code) = crate::cuda::fatal_gpu_error_code() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "unhealthy", "reason": format!("fatal_cuda_error({})", code)})),
        )
            .into_response();
    }
    Json(json!({"status": "ok"})).into_response()
}

async fn handle_telemetry(State(st): State<Arc<MuseAppState>>) -> impl IntoResponse {
    Json(st.telemetry.snapshot())
}

fn submit(
    st: &MuseAppState,
    req_id: String,
    api: &'static str,
    prompt: Vec<i32>,
    max_new: usize,
    s: (f32, f32, usize),
    ignore_eos: bool,
    prompt_logprobs: bool,
    images: Vec<(usize, MuseImage)>,
) -> Result<tokio::sync::mpsc::UnboundedReceiver<EngineEv>, Response> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let job = EngineJob { req_id, api, prompt, max_new, temperature: s.0, top_p: s.1, top_k: s.2, ignore_eos, prompt_logprobs, images, tx };
    match st.job_tx.try_send(job) {
        Ok(()) => Ok(rx),
        Err(std::sync::mpsc::TrySendError::Full(_)) => Err((
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": {"message": "server busy: request queue is full", "type": "rate_limit_error"}})),
        )
            .into_response()),
        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
            Err((StatusCode::SERVICE_UNAVAILABLE, "engine stopped").into_response())
        }
    }
}

/// An image or video attached to a message, in prompt order.
#[derive(Clone)]
enum MediaPart {
    Image(String),
    /// Frame or container URLs, and whether it is a single container / GIF.
    Video(Vec<String>, bool),
}

/// URL of a content part: `{"image_url": {"url": ..}}`, `{"image_url": ".."}` or `{"image": ".."}`.
fn part_url(p: &Value, keys: &[&str]) -> Value {
    keys.iter().map(|k| &p[*k]).find(|v| !v.is_null()).map(|v| if v.is_object() { v["url"].clone() } else { v.clone() }).unwrap_or(Value::Null)
}

/// Media parts in the order `render_content` emits their placeholders.
fn media_parts(messages: &[Value]) -> Vec<MediaPart> {
    let mut out = Vec::new();
    for p in messages.iter().filter_map(|m| m["content"].as_array()).flatten() {
        match p["type"].as_str().unwrap_or("") {
            "image" | "input_image" | "image_url" => {
                out.push(MediaPart::Image(part_url(p, &["image_url", "image", "url"]).as_str().unwrap_or("").to_string()));
            }
            "video" | "input_video" | "video_url" => out.push(match part_url(p, &["video_url", "video", "url"]) {
                Value::Array(a) => MediaPart::Video(a.iter().map(|u| u.as_str().unwrap_or("").to_string()).collect(), false),
                u => MediaPart::Video(vec![u.as_str().unwrap_or("").to_string()], true),
            }),
            _ => {}
        }
    }
    out
}

/// Placeholder ids for an image's tokens: negative content hashes, so that prefix reuse compares
/// image contents. The engine feeds the image embeddings at these positions.
fn image_token_ids(img: &MuseImage) -> impl Iterator<Item = i32> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (img.t, img.h, img.w, &img.patches).hash(&mut h);
    let seed = h.finish();
    (0..img.tokens() as u64).map(move |i| {
        let x = (seed ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        -1 - (x >> 33) as i32
    })
}

/// Tokenize a rendered chat and expand its image / video placeholders.
async fn encode_prompt(st: &Arc<MuseAppState>, text: &str, media: Vec<MediaPart>) -> Result<(Vec<i32>, Vec<(usize, MuseImage)>)> {
    let ids = st.tokenizer.encode_with_special(text);
    if media.is_empty() {
        return Ok((ids, Vec::new()));
    }
    if !st.has_vision {
        bail!("this server runs without the vision encoder; images and videos are not supported");
    }
    let tok = st.tokenizer.clone();
    let max_ctx = st.max_ctx;
    // Decoding and resizing is CPU work; keep it off the async threads.
    tokio::task::spawn_blocking(move || expand_media(&tok, &ids, &media, max_ctx)).await?
}

fn expand_media(tok: &MuseTokenizer, ids: &[i32], media: &[MediaPart], max_ctx: usize) -> Result<(Vec<i32>, Vec<(usize, MuseImage)>)> {
    let special = |s: &str| tok.special_id(s).with_context(|| format!("tokenizer has no {} token", s));
    let (patch, video) = (special("<|patch|>")?, special("<|video|>")?);
    if ids.iter().filter(|&&t| t == patch || t == video).count() != media.len() {
        bail!("images and videos are only supported in message content");
    }
    let mut parts = media.iter();
    let mut out = Vec::with_capacity(ids.len());
    let mut images = Vec::new();
    for &t in ids {
        if t != patch && t != video {
            out.push(t);
            continue;
        }
        match parts.next().unwrap() {
            MediaPart::Image(url) => {
                let img = muse_vision::preprocess_image_url(url)?;
                out.push(special("<|image_start|>")?);
                images.push((out.len(), img));
                out.extend(image_token_ids(&images.last().unwrap().1));
                out.push(special("<|image_end|>")?);
            }
            MediaPart::Video(urls, single) => {
                let groups = muse_vision::preprocess_video(urls, *single)?;
                let n = groups.len();
                out.push(special("<|vid_start|>")?);
                for (i, (secs, img)) in groups.into_iter().enumerate() {
                    out.extend(tok.encode_ordinary(&format!("Time: {:.1}s", secs)));
                    images.push((out.len(), img));
                    out.extend(image_token_ids(&images.last().unwrap().1));
                    out.push(special(if i + 1 < n { "<|vid_frame_separator|>" } else { "<|vid_end|>" })?);
                }
            }
        }
        if out.len() >= max_ctx {
            bail!("images and videos exceed the context window of {} tokens", max_ctx);
        }
    }
    Ok((out, images))
}

async fn handle_chat(State(st): State<Arc<MuseAppState>>, Json(req): Json<ChatReq>) -> Response {
    if req.messages.is_empty() {
        return bad_request("messages must not be empty");
    }
    let tool_choice_none = matches!(req.tool_choice.as_ref().and_then(|v| v.as_str()), Some("none"));
    let tools: Vec<Value> = if tool_choice_none { Vec::new() } else { req.tools.clone().unwrap_or_default() };
    let effort = req
        .reasoning_effort
        .clone()
        .or_else(|| req.reasoning.as_ref().and_then(|r| r.get("effort")).and_then(|e| e.as_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| st.default_effort.clone());
    let effort = match effort.as_str() {
        "minimal" | "none" => "low".to_string(),
        e => e.to_string(),
    };
    let today = civil_date_today();
    let text = match render_chat(&req.messages, &tools, &effort, Some(&today), req.response_format.as_ref(), true) {
        Ok(t) => t,
        Err(e) => return bad_request(e.to_string()),
    };
    let (prompt, images) = match encode_prompt(&st, &text, media_parts(&req.messages)).await {
        Ok(p) => p,
        Err(e) => return bad_request(e.to_string()),
    };
    if prompt.len() >= st.max_ctx {
        return bad_request(format!("prompt is {} tokens; the context window is {} tokens", prompt.len(), st.max_ctx));
    }
    let s = match sampling(req.temperature, req.top_p, req.top_k, st.default_top_k) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let max_new = req.max_completion_tokens.or(req.max_tokens).unwrap_or(st.default_max_tokens).max(1).min(st.max_ctx - prompt.len());
    let model_id = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = now_secs();
    let mut rx = match submit(&st, id.clone(), "chat", prompt, max_new, s, req.ignore_eos, false, images) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let tok = st.tokenizer.clone();
    let mut parser = OutputParser::new(tools);

    if !req.stream {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<Value> = Vec::new();
        let mut deltas = Vec::new();
        let mut done = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEv::Tok(t) => parser.push(&tok, t, &mut deltas),
                EngineEv::Done { .. } => {
                    done = Some(ev);
                    break;
                }
                EngineEv::PromptLogprobs(_) => {} // only sent to `score_prompt`
                EngineEv::Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response(),
            }
        }
        parser.finish(&mut deltas);
        for d in deltas {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall { name, arguments } => calls.push(json!({
                    "id": format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
                    "type": "function",
                    "function": {"name": name, "arguments": arguments}
                })),
            }
        }
        let Some(EngineEv::Done { prompt_tokens, completion_tokens, cached_tokens, finish, prefill_ms, decode_tps, accept_avg }) = done else {
            return (StatusCode::INTERNAL_SERVER_ERROR, "generation aborted").into_response();
        };
        let finish = if !calls.is_empty() { "tool_calls" } else { finish };
        let mut msg = json!({"role": "assistant", "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(content) }});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(reasoning);
        }
        if !calls.is_empty() {
            msg["tool_calls"] = Value::Array(calls);
        }
        return Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model_id,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens,
                      "prompt_tokens_details": {"cached_tokens": cached_tokens}},
            "timings": {"prefill_ms": prefill_ms, "decode_tok_per_s": decode_tps, "spec_accept_avg": accept_avg}
        }))
        .into_response();
    }

    let include_usage = req.stream_options.as_ref().and_then(|o| o.get("include_usage")).and_then(|b| b.as_bool()).unwrap_or(false);
    let stream = async_stream_chat(rx, parser, tok, id, created, model_id, include_usage);
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

fn chunk(id: &str, created: u64, model: &str, delta: Value, finish: Option<&str>) -> Event {
    Event::default().data(
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        .to_string(),
    )
}

fn async_stream_chat(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<EngineEv>,
    mut parser: OutputParser,
    tok: Arc<MuseTokenizer>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
) -> impl futures::Stream<Item = Result<Event, std::convert::Infallible>> {
    let (otx, orx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    tokio::spawn(async move {
        let _ = otx.send(Ok(chunk(&id, created, &model, json!({"role": "assistant", "content": ""}), None)));
        let mut n_calls = 0usize;
        let mut emit = |deltas: &mut Vec<Delta>, otx: &UnboundedSender<Result<Event, std::convert::Infallible>>| -> bool {
            for d in deltas.drain(..) {
                let delta = match d {
                    Delta::Reasoning(s) => json!({"reasoning_content": s}),
                    Delta::Content(s) => json!({"content": s}),
                    Delta::ToolCall { name, arguments } => {
                        n_calls += 1;
                        json!({"tool_calls": [{"index": n_calls - 1,
                            "id": format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
                            "type": "function", "function": {"name": name, "arguments": arguments}}]})
                    }
                };
                if otx.send(Ok(chunk(&id, created, &model, delta, None))).is_err() {
                    return false;
                }
            }
            true
        };
        let mut deltas = Vec::new();
        loop {
            // Race the disconnect: while the job is queued or prefilling no event arrives, and only
            // dropping `rx` lets the engine see `tx.is_closed()` and skip / stop the prefill.
            let ev = tokio::select! {
                biased;
                _ = otx.closed() => return,
                ev = rx.recv() => match ev {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                EngineEv::Tok(t) => {
                    parser.push(&tok, t, &mut deltas);
                    // also check when nothing was sent (headers, buffered tool calls)
                    if !emit(&mut deltas, &otx) || otx.is_closed() {
                        return; // client disconnected; dropping rx stops the engine
                    }
                }
                EngineEv::Done { prompt_tokens, completion_tokens, cached_tokens, finish, .. } => {
                    parser.finish(&mut deltas);
                    emit(&mut deltas, &otx);
                    let finish = if n_calls > 0 { "tool_calls" } else { finish };
                    let _ = otx.send(Ok(chunk(&id, created, &model, json!({}), Some(finish))));
                    if include_usage {
                        let _ = otx.send(Ok(Event::default().data(
                            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [],
                                   "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                             "total_tokens": prompt_tokens + completion_tokens,
                                             "prompt_tokens_details": {"cached_tokens": cached_tokens}}})
                            .to_string(),
                        )));
                    }
                    break;
                }
                EngineEv::PromptLogprobs(_) => {} // only sent to `score_prompt`
                EngineEv::Err(e) => {
                    let _ = otx.send(Ok(Event::default().data(json!({"error": {"message": e}}).to_string())));
                    break;
                }
            }
        }
        let _ = otx.send(Ok(Event::default().data("[DONE]")));
    });
    tokio_stream::wrappers::UnboundedReceiverStream::new(orx)
}

/// Token ids of a plain text, as used by `/v1/completions` prompts given as arrays.
async fn handle_tokenize(State(st): State<Arc<MuseAppState>>, Json(req): Json<TokenizeReq>) -> Response {
    let mut tokens = Vec::new();
    if req.add_special_tokens {
        tokens.push(crate::muse_tokenizer::MUSE_BOS);
    }
    tokens.extend(st.tokenizer.encode_ordinary(&req.prompt));
    Json(json!({"count": tokens.len(), "tokens": tokens})).into_response()
}

/// `echo=true` + `logprobs`: the prompt's own log-probabilities, nothing is generated.
async fn score_prompt(st: &MuseAppState, id: String, created: u64, model: String, prompt: Vec<i32>, s: (f32, f32, usize)) -> Response {
    let mut rx = match submit(st, id.clone(), "cmpl", prompt.clone(), 1, s, false, true, Vec::new()) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let mut scores = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEv::PromptLogprobs(v) => scores = Some(v),
            EngineEv::Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response(),
            EngineEv::Tok(_) | EngineEv::Done { .. } => {}
        }
    }
    let Some(scores) = scores else {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "prompt scoring aborted"}}))).into_response();
    };
    let tokens: Vec<String> = prompt.iter().map(|&t| st.tokenizer.decode(&[t])).collect();
    Json(json!({"id": id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"index": 0, "text": st.tokenizer.decode(&prompt), "finish_reason": "length",
                     "logprobs": {"tokens": tokens, "token_logprobs": scores}}],
        "usage": {"prompt_tokens": prompt.len(), "completion_tokens": 0, "total_tokens": prompt.len()}}))
    .into_response()
}

async fn handle_completions(State(st): State<Arc<MuseAppState>>, Json(req): Json<CompletionReq>) -> Response {
    let prompt = match &req.prompt {
        Value::String(s) => {
            let mut ids = st.tokenizer.encode_with_special(s);
            if req.add_special_tokens && ids.first() != Some(&MUSE_BOS) {
                ids.insert(0, MUSE_BOS);
            }
            ids
        }
        Value::Array(a) => match a.iter().map(|x| x.as_i64().and_then(|v| i32::try_from(v).ok())).collect::<Option<Vec<i32>>>() {
            Some(ids) => ids,
            None => return bad_request("prompt must be a string or an array of in-range token ids"),
        },
        _ => return bad_request("prompt must be a string or an array of token ids"),
    };
    if prompt.is_empty() || prompt.len() >= st.max_ctx {
        return bad_request("prompt is empty or exceeds the context window");
    }
    if prompt.iter().any(|&t| t < 0 || t as usize >= st.tokenizer.vocab_len()) {
        return bad_request("prompt contains out-of-range token ids");
    }
    let s = match sampling(req.temperature, req.top_p, req.top_k, st.default_top_k) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let max_new = req.max_tokens.unwrap_or(st.default_max_tokens).max(1).min(st.max_ctx - prompt.len());
    let model_id = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let id = format!("cmpl-{}", uuid::Uuid::new_v4());
    let created = now_secs();
    if req.logprobs.is_some() || req.echo {
        if !(req.echo && req.logprobs.is_some()) || req.stream {
            return bad_request("prompt scoring needs echo=true together with logprobs, without stream");
        }
        return score_prompt(&st, id, created, model_id, prompt, s).await;
    }
    let mut rx = match submit(&st, id.clone(), "cmpl", prompt, max_new, s, req.ignore_eos, false, Vec::new()) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let tok = st.tokenizer.clone();
    if req.stream {
        let include_usage = req.stream_options.as_ref().and_then(|o| o.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false);
        let (otx, orx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
        let text_chunk = {
            let (id, model_id) = (id.clone(), model_id.clone());
            move |s: &str, finish: Option<&str>| {
                Event::default().data(
                    json!({"id": id, "object": "text_completion", "created": created, "model": model_id,
                           "choices": [{"index": 0, "text": s, "finish_reason": finish}]})
                    .to_string(),
                )
            }
        };
        tokio::spawn(async move {
            let mut buf: Vec<u8> = Vec::new();
            loop {
                // see async_stream_chat: drop `rx` as soon as the client is gone, even mid-prefill
                let ev = tokio::select! {
                    biased;
                    _ = otx.closed() => return,
                    ev = rx.recv() => match ev {
                        Some(ev) => ev,
                        None => break,
                    },
                };
                match ev {
                    EngineEv::Tok(t) => {
                        if !tok.is_special(t) {
                            buf.extend_from_slice(tok.decode_token_bytes(t));
                        }
                        let s = utf8_prefix(&mut buf);
                        if (!s.is_empty() && otx.send(Ok(text_chunk(&s, None))).is_err()) || otx.is_closed() {
                            return;
                        }
                    }
                    EngineEv::Done { prompt_tokens, completion_tokens, cached_tokens, finish, .. } => {
                        let rest = utf8_flush(&mut buf); // max_tokens may stop mid-codepoint
                        if !rest.is_empty() {
                            let _ = otx.send(Ok(text_chunk(&rest, None)));
                        }
                        let _ = otx.send(Ok(text_chunk("", Some(finish))));
                        if include_usage {
                            let usage = json!({"id": id, "object": "text_completion", "created": created, "model": model_id, "choices": [],
                                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                          "total_tokens": prompt_tokens + completion_tokens,
                                          "prompt_tokens_details": {"cached_tokens": cached_tokens}}});
                            let _ = otx.send(Ok(Event::default().data(usage.to_string())));
                        }
                        break;
                    }
                    EngineEv::PromptLogprobs(_) => {} // only sent to `score_prompt`
                    EngineEv::Err(e) => {
                        let _ = otx.send(Ok(Event::default().data(json!({"error": {"message": e}}).to_string())));
                        break;
                    }
                }
            }
            let _ = otx.send(Ok(Event::default().data("[DONE]")));
        });
        return Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(orx)).keep_alive(KeepAlive::default()).into_response();
    }
    let mut ids = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEv::Tok(t) => ids.push(t),
            EngineEv::Done { prompt_tokens, completion_tokens, finish, .. } => {
                let text: String = String::from_utf8_lossy(
                    &ids.iter().filter(|&&t| !tok.is_special(t)).flat_map(|&t| tok.decode_token_bytes(t).to_vec()).collect::<Vec<u8>>(),
                )
                .to_string();
                return Json(json!({"id": id, "object": "text_completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}}))
                .into_response();
            }
            EngineEv::PromptLogprobs(_) => {} // only sent to `score_prompt`
            EngineEv::Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response(),
        }
    }
    (StatusCode::INTERNAL_SERVER_ERROR, "generation aborted").into_response()
}

#[derive(Deserialize)]
pub struct MuseResponsesReq {
    model: Option<String>,
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    #[serde(default)]
    stream: bool,
    #[serde(default = "default_true")]
    store: bool,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    text: Option<Value>,
}

fn default_true() -> bool {
    true
}

/// Convert OpenAI Responses API `input` (+ optional `instructions` and prior turn messages) into
/// chat messages accepted by [`render_chat`].
fn responses_input_to_messages(
    prior: Option<&[Value]>,
    instructions: Option<&str>,
    input: &Value,
) -> Result<Vec<Value>, String> {
    let mut msgs: Vec<Value> = Vec::new();
    if let Some(prev) = prior {
        msgs.extend_from_slice(prev);
        if let Some(inst) = instructions.filter(|s| !s.is_empty()) {
            if msgs.first().and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("system") {
                msgs[0] = json!({"role": "system", "content": inst});
            } else {
                msgs.insert(0, json!({"role": "system", "content": inst}));
            }
        }
    } else if let Some(inst) = instructions.filter(|s| !s.is_empty()) {
        msgs.push(json!({"role": "system", "content": inst}));
    }

    match input {
        Value::String(s) => {
            msgs.push(json!({"role": "user", "content": s}));
        }
        Value::Array(items) => {
            for item in items {
                let item_type = item.get("type").and_then(|t| t.as_str()).unwrap_or("");
                if item_type == "function_call_output" {
                    let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                    let output = match item.get("output") {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) => v.to_string(),
                        None => String::new(),
                    };
                    msgs.push(json!({"role": "tool", "tool_call_id": call_id, "content": output}));
                } else if item_type == "function_call" {
                    let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                    let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let arguments = item.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                    msgs.push(json!({
                        "role": "assistant",
                        "content": Value::Null,
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments}
                        }]
                    }));
                } else if let Some(role) = item.get("role").and_then(|r| r.as_str()) {
                    let content = item.get("content").cloned().unwrap_or(Value::String(String::new()));
                    msgs.push(json!({"role": role, "content": content}));
                } else if let Some(text) = item.as_str() {
                    msgs.push(json!({"role": "user", "content": text}));
                }
            }
        }
        _ => return Err("input must be a string or an array of items".into()),
    }

    if msgs.is_empty() {
        return Err("input must not be empty".into());
    }
    Ok(msgs)
}

fn build_response_object(
    resp_id: &str,
    created: u64,
    model_id: &str,
    status: &str,
    reasoning: &str,
    content: &str,
    calls: &[(String, String, String)], // (call_id, name, arguments)
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    let mut output: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning}]
        }));
    }
    if !content.is_empty() || calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content, "annotations": []}]
        }));
    }
    for (call_id, name, arguments) in calls {
        output.push(json!({
            "id": format!("fc_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "arguments": arguments
        }));
    }
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model_id,
        "output": output,
        "output_text": content,
        "usage": {
            "input_tokens": prompt_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    })
}

fn append_assistant_turn(msgs: &mut Vec<Value>, reasoning: &str, content: &str, calls: &[(String, String, String)]) {
    let mut msg = json!({
        "role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(content.to_string()) }
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = Value::String(reasoning.to_string());
    }
    if !calls.is_empty() {
        let tc: Vec<Value> = calls
            .iter()
            .map(|(cid, name, args)| {
                json!({"id": cid, "type": "function", "function": {"name": name, "arguments": args}})
            })
            .collect();
        msg["tool_calls"] = Value::Array(tc);
    }
    msgs.push(msg);
}

async fn handle_responses(State(st): State<Arc<MuseAppState>>, Json(req): Json<MuseResponsesReq>) -> Response {
    let prior = if let Some(ref prev_id) = req.previous_response_id {
        match st.responses.lock().unwrap().get(prev_id).cloned() {
            Some(m) => Some(m),
            None => return bad_request(format!("previous_response_id '{}' not found", prev_id)),
        }
    } else {
        None
    };
    let messages = match responses_input_to_messages(prior.as_deref(), req.instructions.as_deref(), &req.input) {
        Ok(m) => m,
        Err(e) => return bad_request(e),
    };
    let tool_choice_none = matches!(req.tool_choice.as_ref().and_then(|v| v.as_str()), Some("none"));
    let tools: Vec<Value> = if tool_choice_none { Vec::new() } else { req.tools.clone().unwrap_or_default() };
    let effort = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("effort"))
        .and_then(|e| e.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| st.default_effort.clone());
    let effort = match effort.as_str() {
        "minimal" | "none" => "low".to_string(),
        e => e.to_string(),
    };
    let response_format = req.text.as_ref().and_then(|t| t.get("format"));
    let today = civil_date_today();
    let text = match render_chat(&messages, &tools, &effort, Some(&today), response_format, true) {
        Ok(t) => t,
        Err(e) => return bad_request(e.to_string()),
    };
    let (prompt, images) = match encode_prompt(&st, &text, media_parts(&messages)).await {
        Ok(p) => p,
        Err(e) => return bad_request(e.to_string()),
    };
    if prompt.len() >= st.max_ctx {
        return bad_request(format!("prompt is {} tokens; the context window is {} tokens", prompt.len(), st.max_ctx));
    }
    let s = match sampling(req.temperature, req.top_p, req.top_k, st.default_top_k) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let max_new = req.max_output_tokens.unwrap_or(st.default_max_tokens).max(1).min(st.max_ctx - prompt.len());
    let model_id = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let resp_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
    let created = now_secs();
    let mut rx = match submit(&st, resp_id.clone(), "resp", prompt, max_new, s, false, false, images) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let tok = st.tokenizer.clone();
    let mut parser = OutputParser::new(tools);
    let store_flag = req.store;

    if !req.stream {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<(String, String, String)> = Vec::new();
        let mut deltas = Vec::new();
        let mut done = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEv::Tok(t) => parser.push(&tok, t, &mut deltas),
                EngineEv::Done { .. } => {
                    done = Some(ev);
                    break;
                }
                EngineEv::PromptLogprobs(_) => {} // only sent to `score_prompt`
                EngineEv::Err(e) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response();
                }
            }
        }
        parser.finish(&mut deltas);
        for d in deltas {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall { name, arguments } => {
                    let cid = format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
                    calls.push((cid, name, arguments));
                }
            }
        }
        let Some(EngineEv::Done { prompt_tokens, completion_tokens, cached_tokens, finish, .. }) = done else {
            return (StatusCode::INTERNAL_SERVER_ERROR, "generation aborted").into_response();
        };
        if store_flag {
            let mut full_msgs = messages;
            append_assistant_turn(&mut full_msgs, &reasoning, &content, &calls);
            st.responses.lock().unwrap().insert(resp_id.clone(), full_msgs);
        }
        let status = if finish == "length" { "incomplete" } else { "completed" };
        let obj = build_response_object(
            &resp_id,
            created,
            &model_id,
            status,
            &reasoning,
            &content,
            &calls,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
        );
        return Json(obj).into_response();
    }

    let (otx, orx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, std::convert::Infallible>>();
    let st_clone = st.clone();
    tokio::spawn(async move {
        let mut seq = 0usize;
        let mut send_ev = |name: &str, mut payload: Value| -> bool {
            payload["type"] = Value::String(name.to_string());
            payload["sequence_number"] = json!(seq);
            seq += 1;
            otx.send(Ok(Event::default().event(name).data(payload.to_string()))).is_ok()
        };
        let initial = json!({
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": "in_progress",
                "model": model_id,
                "output": []
            }
        });
        if !send_ev("response.created", initial) {
            return;
        }
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<(String, String, String)> = Vec::new();
        let mut deltas = Vec::new();
        let msg_item_id = format!("msg_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
        let rs_item_id = format!("rs_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
        loop {
            let ev = tokio::select! {
                biased;
                _ = otx.closed() => return,
                ev = rx.recv() => match ev {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                EngineEv::Tok(t) => {
                    parser.push(&tok, t, &mut deltas);
                    for d in deltas.drain(..) {
                        match d {
                            Delta::Reasoning(s) => {
                                reasoning.push_str(&s);
                                if !send_ev("response.reasoning_summary_text.delta", json!({
                                    "item_id": rs_item_id, "output_index": 0, "summary_index": 0, "delta": s
                                })) {
                                    return;
                                }
                            }
                            Delta::Content(s) => {
                                content.push_str(&s);
                                if !send_ev("response.output_text.delta", json!({
                                    "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": s
                                })) {
                                    return;
                                }
                            }
                            Delta::ToolCall { name, arguments } => {
                                let cid = format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
                                let fc_id = format!("fc_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
                                calls.push((cid.clone(), name.clone(), arguments.clone()));
                                if !send_ev("response.output_item.done", json!({
                                    "item": {
                                        "id": fc_id, "type": "function_call", "status": "completed",
                                        "call_id": cid, "name": name, "arguments": arguments
                                    }
                                })) {
                                    return;
                                }
                            }
                        }
                    }
                    if otx.is_closed() {
                        return;
                    }
                }
                EngineEv::Done { prompt_tokens, completion_tokens, cached_tokens, finish, .. } => {
                    parser.finish(&mut deltas);
                    for d in deltas.drain(..) {
                        match d {
                            Delta::Reasoning(s) => {
                                reasoning.push_str(&s);
                                let _ = send_ev("response.reasoning_summary_text.delta", json!({
                                    "item_id": rs_item_id, "output_index": 0, "summary_index": 0, "delta": s
                                }));
                            }
                            Delta::Content(s) => {
                                content.push_str(&s);
                                let _ = send_ev("response.output_text.delta", json!({
                                    "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": s
                                }));
                            }
                            Delta::ToolCall { name, arguments } => {
                                let cid = format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
                                calls.push((cid, name, arguments));
                            }
                        }
                    }
                    if store_flag {
                        let mut full_msgs = messages;
                        append_assistant_turn(&mut full_msgs, &reasoning, &content, &calls);
                        st_clone.responses.lock().unwrap().insert(resp_id.clone(), full_msgs);
                    }
                    let status = if finish == "length" { "incomplete" } else { "completed" };
                    let obj = build_response_object(
                        &resp_id,
                        created,
                        &model_id,
                        status,
                        &reasoning,
                        &content,
                        &calls,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                    );
                    let _ = send_ev("response.completed", json!({"response": obj}));
                    break;
                }
                EngineEv::PromptLogprobs(_) => {} // only sent to `score_prompt`
                EngineEv::Err(e) => {
                    let _ = send_ev("response.failed", json!({"error": {"message": e}}));
                    break;
                }
            }
        }
    });
    Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(orx)).keep_alive(KeepAlive::default()).into_response()
}

pub fn build_router(state: Arc<MuseAppState>) -> Router {
    Router::new()
        .route("/v1/models", get(handle_models))
        .route("/v1/telemetry", get(handle_telemetry))
        .route("/health", get(handle_health))
        .route("/v1/chat/completions", post(handle_chat))
        .route("/v1/completions", post(handle_completions))
        .route("/tokenize", post(handle_tokenize))
        .route("/v1/responses", post(handle_responses))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_dist_topk_topp() {
        let mut idx = Vec::new();
        let row = vec![0.0f32, 5.0, 4.0, -1.0, 3.0];
        let (ids, p) = row_dist(&row, 1.0, 3, 1.0, &mut idx).unwrap();
        assert_eq!(ids, vec![1, 2, 4]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let (ids, _) = row_dist(&row, 1.0, 5, 0.5, &mut idx).unwrap();
        assert_eq!(ids, vec![1]);
    }

    #[test]
    fn row_dist_non_finite() {
        let mut idx = Vec::new();
        let row = vec![f32::NAN, 2.0, f32::INFINITY, 1.0, f32::NEG_INFINITY, f32::NAN];
        let (ids, p) = row_dist(&row, 0.7, 64, 0.9, &mut idx).unwrap();
        assert_eq!(ids[0], 1);
        assert!(ids.iter().all(|&i| i == 1 || i == 3));
        assert!(p.iter().all(|x| x.is_finite()) && (p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(row_dist(&[f32::NAN, f32::INFINITY], 1.0, 64, 1.0, &mut idx).is_none());
    }

    #[test]
    fn row_dist_large_vocab_matches_full_sort() {
        // pseudo-random logits over a big vocab, top_k disabled: nucleus via the sorted head (steep)
        // and via the full-sort fallback (flat) must equal a reference full sort
        let mut idx = Vec::new();
        for (scale, top_p) in [(8.0f32, 0.9f32), (0.01, 0.95), (3.0, 0.5)] {
            let mut x = 12345u64;
            let row: Vec<f32> = (0..50_000)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % 100_000) as f32 / 100_000.0 * scale
                })
                .collect();
            let (ids, p) = row_dist(&row, 1.0, usize::MAX, top_p, &mut idx).unwrap();
            let mut all: Vec<usize> = (0..row.len()).collect();
            all.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let mx = row[all[0]];
            let w: Vec<f64> = all.iter().map(|&i| ((row[i] - mx).exp()) as f64).collect();
            let z: f64 = w.iter().sum();
            let mut acc = 0.0;
            let cut = w.iter().position(|&v| {
                acc += v;
                acc >= top_p as f64 * z
            }).unwrap() + 1;
            // ties have no defined order and the f64 sums differ in order: compare values, cut +-1
            assert!(ids.len().abs_diff(cut) <= 1, "scale {}: {} vs {}", scale, ids.len(), cut);
            assert!(ids.iter().zip(&all).all(|(&a, &b)| row[a as usize] == row[b]));
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }
        // no top-k / top-p: every finite id is a candidate
        let row = vec![1.0f32; 5000];
        let (ids, _) = row_dist(&row, 1.0, usize::MAX, 1.0, &mut idx).unwrap();
        assert_eq!(ids.len(), 5000);
    }

    #[test]
    fn utf8_prefix_keeps_incomplete_and_recovers_after_invalid() {
        // "é" = C3 A9; incomplete tail is kept for the next token
        let mut b = vec![b'a', 0xC3];
        assert_eq!(utf8_prefix(&mut b), "a");
        assert_eq!(b, vec![0xC3]);
        b.push(0xA9);
        assert_eq!(utf8_prefix(&mut b), "é");
        assert!(b.is_empty());
        // invalid byte followed by a valid but incomplete sequence: only the invalid byte is replaced
        let mut b = vec![b'x', 0xFF, 0xE2, 0x82];
        assert_eq!(utf8_prefix(&mut b), "x\u{FFFD}");
        assert_eq!(b, vec![0xE2, 0x82]);
        b.push(0xAC);
        assert_eq!(utf8_prefix(&mut b), "€");
        // flush at end of generation surfaces the dangling bytes instead of dropping them
        let mut b = vec![b'o', b'k', 0xE2, 0x82];
        assert_eq!(utf8_prefix(&mut b), "ok");
        assert_eq!(utf8_flush(&mut b), "\u{FFFD}");
        assert!(b.is_empty());
    }

    #[test]
    fn parser_flushes_incomplete_utf8_at_message_end() {
        let mut p = OutputParser::new(Vec::new());
        p.state = PState::Body;
        p.recipient = "user".into();
        p.body_bytes = vec![b'h', b'i', 0xC3];
        let mut out = Vec::new();
        p.finish(&mut out);
        let text: String = out.iter().map(|d| match d { Delta::Content(s) => s.clone(), _ => String::new() }).collect();
        assert_eq!(text, "hi\u{FFFD}");
    }

    #[test]
    fn stop_truncation_keeps_anchor_and_emitted_drafts() {
        // n_accept = anchor + 3 accepted drafts; bonus token is never cached
        assert_eq!(kept_after_stop(4, 1), 2); // EOS was the first accepted draft
        assert_eq!(kept_after_stop(4, 3), 4); // all drafts emitted, stopped on / before the bonus
        assert_eq!(kept_after_stop(4, 4), 4); // bonus emitted too
        assert_eq!(kept_after_stop(1, 1), 1); // nothing accepted: only the anchor
        assert_eq!(kept_after_stop(4, 0), 1); // max_tokens hit before this step emitted anything
    }

    #[test]
    fn ring_rollback_counts_rejected_draft_writes() {
        use crate::arch::muse::{MuseCache, MUSE_ROLLBACK_SLACK};
        let mut c = MuseCache { k: vec![], v: vec![], cap: vec![], seq_len: 9000, max_ctx: 65536, hwm: 9000, rollback: MUSE_ROLLBACK_SLACK };
        assert!(c.can_roll_back_to(9000 - MUSE_ROLLBACK_SLACK));
        assert!(!c.can_roll_back_to(9000 - MUSE_ROLLBACK_SLACK - 1));
        // a 16-token verify with only the anchor accepted wrote 15 slots past seq_len
        c.seq_len = 9001;
        c.hwm = 9016;
        assert!(!c.can_roll_back_to(9001 - MUSE_ROLLBACK_SLACK));
        assert!(c.can_roll_back_to(9016 - MUSE_ROLLBACK_SLACK));
        c.reset();
        assert_eq!((c.seq_len, c.hwm), (0, 0));
    }

    #[test]
    fn parse_atem_types() {
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}})];
        let body = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let (n, a) = parse_atem(body, "get_weather", &tools);
        assert_eq!(n, "get_weather");
        assert_eq!(a, r#"{"city":"Paris","days":3}"#);
    }

    #[test]
    fn py_json_separators() {
        let v: Value = serde_json::from_str(r#"{"a":[1,2],"b":{"c":"é"}}"#).unwrap();
        assert_eq!(py_json(&v), r#"{"a": [1, 2], "b": {"c": "é"}}"#);
    }

    #[test]
    fn civil_date_format() {
        let d = civil_date_today();
        assert_eq!(d.len(), 10);
        assert!(d.starts_with("20"));
    }

    #[test]
    fn select_idle_slot_prefers_longest_prefix_then_empty_then_lru() {
        let s0 = vec![1, 2, 3, 4, 5];
        let s1 = vec![1, 2, 3, 4, 5, 6, 7];
        let s2: Vec<i32> = vec![];
        let cands = vec![
            (0usize, s0.as_slice(), 100, 10u64),
            (1usize, s1.as_slice(), 100, 20u64),
            (2usize, s2.as_slice(), 100, 5u64),
        ];
        // Best prefix match wins (slot 1 matches 6 tokens vs slot 0 matching 5).
        let prompt = vec![1, 2, 3, 4, 5, 6, 99];
        assert_eq!(select_idle_slot(&cands, 100, 10, |_, _| true, &prompt, true), Some((1, 6)));
        // If rollback is disallowed on slot 1, fall back to slot 0.
        assert_eq!(select_idle_slot(&cands, 100, 10, |idx, _| idx != 1, &prompt, true), Some((0, 5)));
        // If no prefix matches (or prefix cache disabled), empty slot wins over non-empty.
        let disjoint = vec![9, 8, 7];
        assert_eq!(select_idle_slot(&cands, 100, 10, |_, _| true, &disjoint, true), Some((2, 0)));
        assert_eq!(select_idle_slot(&cands, 100, 10, |_, _| true, &prompt, false), Some((2, 0)));
        // When all slots are non-empty and disjoint, LRU (lowest tick) wins.
        let full_cands = vec![
            (0usize, s0.as_slice(), 100, 30u64),
            (1usize, s1.as_slice(), 100, 12u64),
        ];
        assert_eq!(select_idle_slot(&full_cands, 100, 10, |_, _| true, &disjoint, true), Some((1, 0)));
    }

    #[test]
    fn tiered_slots_keep_large_windows_for_long_prompts() {
        assert_eq!(slot_layout((0..8).map(|i| slot_ctx(i, 1 << 20, SECONDARY_SLOT_CTX))), "2x1048576 + 6x270336");
        assert_eq!(slot_layout((0..8).map(|i| slot_ctx(i, 131_072, SECONDARY_SLOT_CTX))), "8x131072");
        assert_eq!(slot_layout((0..3).map(|i| slot_ctx(i, 1 << 20, 0))), "3x1048576");
        let used = vec![7i32; 50];
        let pick = |c: &[(usize, &[i32], usize, u64)], n: usize, max_new: usize| {
            select_idle_slot(c, 100_000, max_new, |_, _| true, &vec![1; n], true).map(|s| s.0)
        };
        let big_small: [(usize, &[i32], usize, u64); 3] = [(0, &[], 100_000, 0), (1, &[], 20_000, 0), (2, &used, 20_000, 9)];
        assert_eq!(pick(&big_small, 1000, 500), Some(1)); // the small empty slot
        assert_eq!(pick(&big_small, 18_000, 500), Some(1));
        assert_eq!(pick(&big_small, 18_000, 4096), Some(0)); // no room for the answer in 20K
        assert_eq!(pick(&big_small, 1000, 50_000), Some(0)); // asks for more than a small slot holds
        assert_eq!(pick(&big_small[1..], 1000, 50_000), Some(1)); // but takes one if nothing else is idle
        assert_eq!(pick(&big_small[1..], 30_000, 10), None); // waits for a large slot
        assert_eq!(pick(&big_small, 99_999, 4096), Some(0));
        // an unused large slot is better than dropping another conversation
        assert_eq!(pick(&[big_small[0], big_small[2]], 1000, 500), Some(0));
    }

    #[test]
    fn topk_dist_matches_row_dist() {
        let mut idx = Vec::new();
        let row = vec![-2.0f32, 5.0, 4.0, -1.0, 3.0, 4.5, 0.5];
        let (r_ids, r_p) = row_dist(&row, 0.7, 4, 0.9, &mut idx).unwrap();
        let sorted_ids = vec![1i32, 5, 2, 4];
        let sorted_vals = vec![5.0f32, 4.5, 4.0, 3.0];
        let (t_ids, t_p) = topk_dist(&sorted_ids, &sorted_vals, 0.7, 0.9).unwrap();
        assert_eq!(r_ids, t_ids);
        for (a, b) in r_p.iter().zip(t_p.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn responses_input_conversion() {
        let m = responses_input_to_messages(None, Some("Be brief"), &json!("Hello")).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[1]["role"], "user");
        assert_eq!(m[1]["content"], "Hello");

        let arr = json!([
            {"role": "user", "content": "Check weather"},
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "22C sunny"}
        ]);
        let m2 = responses_input_to_messages(None, None, &arr).unwrap();
        assert_eq!(m2.len(), 3);
        assert_eq!(m2[1]["role"], "assistant");
        assert_eq!(m2[1]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(m2[2]["role"], "tool");
        assert_eq!(m2[2]["tool_call_id"], "c1");
    }
}
