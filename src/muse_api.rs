//! OpenAI-compatible server for Muse Glimmer 1.5 (single generation slot, DFlash2 speculative decoding).
//!
//! - Chat template rendered in Rust (mirrors `chat_template.jinja`: system preamble, reasoning strength,
//!   recipients, `<atem:function_calls>` tool calls, `<tool_output>` results).
//! - Output channels: `to=self` -> `reasoning_content`, `to=user` / `to=commentary` -> `content`,
//!   `to=<function>` -> `tool_calls`.
//! - Sampling: exact speculative rejection sampling against the target's temperature / top-k / top-p
//!   distribution (deterministic DFlash2 drafts), greedy when `temperature == 0`.

use anyhow::{bail, Result};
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
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;
use tracing::{error, info};

use crate::arch::muse::{MuseCache, MuseModel, MuseWorkspace};
use crate::cuda::CublasHandle;
use crate::muse_dflash::{DraftCache, DraftWs, MuseDrafter};
use crate::muse_tokenizer::*;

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
// Engine (single slot, runs on its own thread)
// ---------------------------------------------------------------------------------------------

pub enum EngineEv {
    Tok(i32),
    Done { prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize, finish: &'static str, prefill_ms: f64, decode_tps: f64, accept_avg: f64 },
    Err(String),
}

pub struct EngineJob {
    pub prompt: Vec<i32>,
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub tx: UnboundedSender<EngineEv>,
}

pub struct MuseEngine {
    pub model: MuseModel,
    pub drafter: Option<MuseDrafter>,
    pub cublas: CublasHandle,
    pub cache: MuseCache,
    pub ws: MuseWorkspace,
    pub dc: Option<DraftCache>,
    pub dws: Option<DraftWs>,
    pub cached: Vec<i32>,
    pub draft_block: usize,
    /// One logits row, copied from the device only when `accept` actually inspects it.
    host_logits: Vec<f32>,
    /// Reusable candidate-index scratch for [`row_dist`] (one vocab-sized allocation per engine).
    sample_idx: Vec<u32>,
}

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

impl MuseEngine {
    pub fn new(model: MuseModel, drafter: Option<MuseDrafter>, max_ctx: usize, draft_block: usize) -> Result<Self> {
        let cublas = CublasHandle::new()?;
        let n_taps = drafter.as_ref().map(|d| d.cfg.taps.len()).unwrap_or(0);
        let cache = model.alloc_cache(max_ctx)?;
        let ws = model.alloc_workspace(2048, n_taps)?;
        let (dc, dws) = match drafter {
            Some(ref d) => (Some(d.alloc_cache()?), Some(d.alloc_ws(2048)?)),
            None => (None, None),
        };
        let mut model = model;
        if let Some(ref d) = drafter {
            model.tap_layers = d.cfg.taps.clone();
        }
        let vocab = model.cfg.vocab;
        Ok(Self {
            model,
            drafter,
            cublas,
            cache,
            ws,
            dc,
            dws,
            cached: Vec::new(),
            draft_block,
            host_logits: vec![0.0; vocab],
            sample_idx: Vec::with_capacity(vocab),
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.cache.max_ctx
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
        let v = self.model.cfg.vocab;
        let mut rng = rand::thread_rng();
        for i in 0..t {
            // copy only the rows we get to (most steps reject early), ~0.8 MB each
            let row_bytes = unsafe { std::slice::from_raw_parts_mut(self.host_logits.as_mut_ptr() as *mut u8, v * 4) };
            self.ws.logits.copy_to_host_offset(i * v * 4, row_bytes)?;
            let Some((ids, mut p)) = row_dist(&self.host_logits, temp, top_k, top_p, &mut self.sample_idx) else {
                bail!("logits row {} has no finite value (numerical blow-up)", i);
            };
            if i + 1 < t {
                let d = draft[i + 1];
                let pd = ids.iter().position(|&x| x == d).map(|j| p[j]).unwrap_or(0.0);
                if pd > 0.0 && rng.gen::<f32>() < pd {
                    continue;
                }
                // reject: sample from the residual (target with the draft token removed)
                if let Some(j) = ids.iter().position(|&x| x == d) {
                    p[j] = 0.0;
                    let s: f32 = p.iter().sum();
                    if s > 0.0 {
                        for x in p.iter_mut() {
                            *x /= s;
                        }
                    } else {
                        return Ok((i, d));
                    }
                }
                return Ok((i, sample_from(&ids, &p, &mut rng)));
            }
            return Ok((i, sample_from(&ids, &p, &mut rng)));
        }
        unreachable!()
    }

    /// Prefill `ids[start..]` (positions `start..`), keeping drafter context for the last window.
    /// Returns `false` if the client went away between chunks; `cache.seq_len` (and the drafter's
    /// `ctx_len`) then mark the valid prefix `ids[..seq_len]`.
    fn prefill(&mut self, ids: &[i32], start: usize, tx: &UnboundedSender<EngineEv>) -> Result<bool> {
        let n = ids.len();
        self.cache.seq_len = start;
        if let Some(ref mut dc) = self.dc {
            dc.ctx_len = dc.ctx_len.min(start);
        }
        let mut off = start;
        // last chunk forwarded without drafter ingest (it was outside the final drafter window)
        let mut not_ingested: Option<(usize, usize)> = None;
        while off < n {
            if tx.is_closed() {
                // The kept prefix ends here, so the drafter needs its last window after all. The
                // skipped chunk's taps are still in `ws.taps`; a chunk is `ws.max_t` (2048) tokens,
                // i.e. a full drafter window. (Only resetting `ctx_len` would not help: `ingest`
                // sets it again and the ring slots would stay stale.)
                if let (Some((a, b)), Some(d), Some(dc), Some(dws)) = (not_ingested, &self.drafter, &mut self.dc, &self.dws) {
                    d.ingest(&self.cublas, dws, dc, self.ws.taps.as_ptr(), b - a, a)?;
                }
                return Ok(false);
            }
            let end = (off + self.ws.max_t).min(n);
            self.model.forward(&self.cublas, &mut self.cache, &mut self.ws, &ids[off..end], if end == n { 1 } else { 0 })?;
            if let (Some(d), Some(dc), Some(dws)) = (&self.drafter, &mut self.dc, &self.dws) {
                if end + d.cfg.window > n {
                    d.ingest(&self.cublas, dws, dc, self.ws.taps.as_ptr(), end - off, off)?;
                    not_ingested = None;
                } else {
                    dc.ctx_len = end;
                    not_ingested = Some((off, end));
                }
            }
            off = end;
        }
        Ok(true)
    }

    pub fn run_job(&mut self, job: EngineJob) {
        // A panic must not kill the engine thread: that would turn every later request into a 503.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_job_inner(&job)));
        let msg = match res {
            Ok(Ok(())) => return,
            Ok(Err(e)) => {
                error!("muse job failed: {:?}", e);
                e.to_string()
            }
            Err(p) => {
                let m = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
                let m = m.unwrap_or_else(|| "unknown panic".to_string());
                error!("muse engine panicked (state reset, engine keeps serving): {}", m);
                format!("internal error: {}", m)
            }
        };
        self.cached.clear();
        self.cache.reset();
        if let Some(ref mut dc) = self.dc {
            dc.ctx_len = 0;
        }
        let _ = job.tx.send(EngineEv::Err(msg));
    }

    fn run_job_inner(&mut self, job: &EngineJob) -> Result<()> {
        let prompt = &job.prompt;
        let n = prompt.len();
        if n == 0 {
            bail!("empty prompt");
        }
        if n + 1 >= self.max_ctx() {
            bail!("prompt ({} tokens) exceeds the context window ({} tokens)", n, self.max_ctx());
        }
        if job.tx.is_closed() {
            info!("muse request dropped before prefill: client already gone");
            return Ok(());
        }
        let t_start = Instant::now();
        // Prefix reuse. The SWA rings hold `window + MUSE_RING_SLACK` slots, so a rollback is exact
        // only while every position written since (rejected draft slots included, see
        // `MuseCache::hwm`) lies within the slack. The drafter ring has no slack: after a rollback
        // to a prompt shorter than its old context it sees a few stale slots until decode passes
        // them again. That only lowers acceptance (the target verifies every token).
        let mut lcp = self.cached.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
        if lcp >= n {
            lcp = n - 1;
        }
        let reuse = if lcp > 0 && self.cache.can_roll_back_to(lcp) { lcp } else { 0 };
        if reuse == 0 {
            self.cache.reset(); // a full rewrite from position 0 leaves no stale slot behind
        }
        self.cached.truncate(reuse);
        if !self.prefill(prompt, reuse, &job.tx)? {
            self.cached = prompt[..self.cache.seq_len].to_vec();
            info!("muse request cancelled during prefill at {}/{} tokens (prefix kept for reuse)", self.cache.seq_len, n);
            return Ok(());
        }
        self.cached = prompt.clone();
        let (k0, mut anchor) = {
            // first token from the last prompt row
            self.accept(&[0], 1, job.temperature, job.top_p, job.top_k)?
        };
        debug_assert_eq!(k0, 0);
        crate::cuda::sync()?;
        let prefill_ms = t_start.elapsed().as_secs_f64() * 1e3;
        let eos = self.model.cfg.eos.clone();
        let mut produced = 1usize;
        let (mut steps, mut acc_total) = (0usize, 0usize);
        let t_dec = Instant::now();
        let mut finish = "length";
        if job.tx.send(EngineEv::Tok(anchor)).is_err() {
            return Ok(());
        }
        if eos.contains(&anchor) {
            finish = "stop";
        }
        while finish == "length" && produced < job.max_new {
            let anchor_pos = self.cache.seq_len;
            let room = self.max_ctx() - anchor_pos;
            if room < 2 {
                break;
            }
            let blk = self.draft_block.min(room).min(job.max_new - produced + 1);
            let draft = match (&self.drafter, &self.dc, &mut self.dws) {
                (Some(d), Some(dc), Some(dws)) if blk >= 2 => d.draft(&self.cublas, &self.model, dws, dc, anchor, anchor_pos, blk)?,
                _ => vec![anchor],
            };
            let t = draft.len();
            self.model.forward_graphed(&self.cublas, &mut self.cache, &mut self.ws, &draft, t)?;
            let (k, next) = self.accept(&draft, t, job.temperature, job.top_p, job.top_k)?;
            let n_accept = k + 1;
            self.cache.seq_len = anchor_pos + n_accept;
            self.cached.extend_from_slice(&draft[..n_accept]);
            if let (Some(d), Some(dc), Some(dws)) = (&self.drafter, &mut self.dc, &self.dws) {
                d.ingest(&self.cublas, dws, dc, self.ws.taps.as_ptr(), n_accept, anchor_pos)?;
            }
            steps += 1;
            acc_total += n_accept;
            let mut emit: Vec<i32> = draft[1..n_accept].to_vec();
            emit.push(next);
            let (mut n_out, mut stopped) = (0usize, false);
            for tkn in emit {
                if produced >= job.max_new {
                    stopped = true;
                    break;
                }
                produced += 1;
                n_out += 1;
                if job.tx.send(EngineEv::Tok(tkn)).is_err() {
                    info!("muse request cancelled by client after {} tokens", produced);
                    return Ok(());
                }
                if eos.contains(&tkn) {
                    finish = "stop";
                    stopped = true;
                    break;
                }
            }
            if stopped {
                // drop accepted-but-unemitted tokens (after EOS / max_tokens) from the reusable prefix
                let keep = kept_after_stop(n_accept, n_out);
                self.cache.seq_len = anchor_pos + keep;
                self.cached.truncate(self.cache.seq_len);
                if let Some(ref mut dc) = self.dc {
                    dc.ctx_len = dc.ctx_len.min(self.cache.seq_len);
                }
            }
            anchor = next;
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let decode_tps = if dec_s > 0.0 && produced > 1 { (produced - 1) as f64 / dec_s } else { 0.0 };
        let accept_avg = if steps > 0 { acc_total as f64 / steps as f64 } else { 0.0 };
        info!(
            "muse request: prompt={} (reused {}) gen={} prefill={:.0}ms decode={:.1} tok/s accept={:.2}/{} finish={}",
            n, reuse, produced, prefill_ms, decode_tps, accept_avg, self.draft_block, finish
        );
        let _ = job.tx.send(EngineEv::Done {
            prompt_tokens: n,
            completion_tokens: produced,
            cached_tokens: reuse,
            finish,
            prefill_ms,
            decode_tps,
            accept_avg,
        });
        Ok(())
    }
}

pub fn spawn_engine(mut engine: MuseEngine) -> std::sync::mpsc::Sender<EngineJob> {
    let (tx, rx) = std::sync::mpsc::channel::<EngineJob>();
    std::thread::Builder::new()
        .name("muse-engine".into())
        .spawn(move || {
            while let Ok(job) = rx.recv() {
                engine.run_job(job);
            }
        })
        .expect("spawn muse engine thread");
    tx
}

// ---------------------------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------------------------

pub struct MuseAppState {
    /// `std::sync::mpsc::Sender` is `Sync` (Rust >= 1.72): no lock needed.
    pub job_tx: std::sync::mpsc::Sender<EngineJob>,
    pub tokenizer: Arc<MuseTokenizer>,
    pub model_name: String,
    pub max_ctx: usize,
    pub default_effort: String,
    pub default_max_tokens: usize,
    /// Top-k when a request omits it (0 = off).
    pub default_top_k: usize,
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
    Json(json!({"status": "ok"}))
}

fn submit(st: &MuseAppState, prompt: Vec<i32>, max_new: usize, s: (f32, f32, usize)) -> Result<tokio::sync::mpsc::UnboundedReceiver<EngineEv>, Response> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let job = EngineJob { prompt, max_new, temperature: s.0, top_p: s.1, top_k: s.2, tx };
    if st.job_tx.send(job).is_err() {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "engine stopped").into_response());
    }
    Ok(rx)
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
    let prompt = st.tokenizer.encode_with_special(&text);
    if prompt.len() + 1 >= st.max_ctx {
        return bad_request(format!("prompt is {} tokens; the context window is {} tokens", prompt.len(), st.max_ctx));
    }
    let s = match sampling(req.temperature, req.top_p, req.top_k, st.default_top_k) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let max_new = req.max_completion_tokens.or(req.max_tokens).unwrap_or(st.default_max_tokens).max(1).min(st.max_ctx - prompt.len() - 1);
    let model_id = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = now_secs();
    let mut rx = match submit(&st, prompt, max_new, s) {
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

async fn handle_completions(State(st): State<Arc<MuseAppState>>, Json(req): Json<CompletionReq>) -> Response {
    let prompt = match &req.prompt {
        Value::String(s) => st.tokenizer.encode_with_special(s),
        Value::Array(a) => match a.iter().map(|x| x.as_i64().and_then(|v| i32::try_from(v).ok())).collect::<Option<Vec<i32>>>() {
            Some(ids) => ids,
            None => return bad_request("prompt must be a string or an array of in-range token ids"),
        },
        _ => return bad_request("prompt must be a string or an array of token ids"),
    };
    if prompt.is_empty() || prompt.len() + 1 >= st.max_ctx {
        return bad_request("prompt is empty or exceeds the context window");
    }
    if prompt.iter().any(|&t| t < 0 || t as usize >= st.tokenizer.vocab_len()) {
        return bad_request("prompt contains out-of-range token ids");
    }
    let s = match sampling(req.temperature, req.top_p, req.top_k, st.default_top_k) {
        Ok(s) => s,
        Err(e) => return bad_request(e),
    };
    let max_new = req.max_tokens.unwrap_or(st.default_max_tokens).max(1).min(st.max_ctx - prompt.len() - 1);
    let model_id = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let id = format!("cmpl-{}", uuid::Uuid::new_v4());
    let created = now_secs();
    let mut rx = match submit(&st, prompt, max_new, s) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let tok = st.tokenizer.clone();
    if req.stream {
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
                    EngineEv::Done { finish, .. } => {
                        let rest = utf8_flush(&mut buf); // max_tokens may stop mid-codepoint
                        if !rest.is_empty() {
                            let _ = otx.send(Ok(text_chunk(&rest, None)));
                        }
                        let _ = otx.send(Ok(text_chunk("", Some(finish))));
                        break;
                    }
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
            EngineEv::Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response(),
        }
    }
    (StatusCode::INTERNAL_SERVER_ERROR, "generation aborted").into_response()
}

pub fn build_router(state: Arc<MuseAppState>) -> Router {
    Router::new()
        .route("/v1/models", get(handle_models))
        .route("/health", get(handle_health))
        .route("/v1/chat/completions", post(handle_chat))
        .route("/v1/completions", post(handle_completions))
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
        use crate::arch::muse::{MuseCache, MUSE_RING_SLACK};
        let mut c = MuseCache { k: vec![], v: vec![], cap: vec![], seq_len: 3000, max_ctx: 8192, hwm: 3000 };
        assert!(c.can_roll_back_to(3000 - MUSE_RING_SLACK));
        assert!(!c.can_roll_back_to(3000 - MUSE_RING_SLACK - 1));
        // a 16-token verify with only the anchor accepted wrote 15 slots past seq_len
        c.seq_len = 3001;
        c.hwm = 3016;
        assert!(!c.can_roll_back_to(3001 - 60)); // old check (cached.len() - lcp <= 64) allowed this
        assert!(c.can_roll_back_to(3016 - MUSE_RING_SLACK));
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
}
