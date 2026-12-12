use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use tracing::info;

pub const ENDOFTEXT_ID: i32 = 248044;
pub const IM_START_ID: i32 = 248045;
pub const IM_END_ID: i32 = 248046;
pub const TOOL_CALL_OPEN_ID: i32 = 248058;
pub const TOOL_CALL_CLOSE_ID: i32 = 248059;
pub const THINK_OPEN_ID: i32 = 248068;
pub const THINK_CLOSE_ID: i32 = 248069;

const QWEN4_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

pub struct Qwen4Tokenizer {
    encoder: FxHashMap<Vec<u8>, i32>,
    decoder: Vec<Vec<u8>>,
    special_to_id: FxHashMap<String, i32>,
    id_to_special: FxHashMap<i32, String>,
    special_list: Vec<(String, i32)>,
    regex: Regex,
}

impl Qwen4Tokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let model_path = model_dir.join("tiktoken.model");
        let file = File::open(&model_path)
            .with_context(|| format!("Failed to open {:?}", model_path))?;
        let reader = BufReader::new(file);

        let mut encoder: FxHashMap<Vec<u8>, i32> = FxHashMap::default();
        let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(248320);

        for line in reader.lines() {
            let line = line?;
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let b64 = match it.next() {
                Some(s) => s,
                None => continue,
            };
            let rank: i32 = it
                .next()
                .context("Missing rank in tiktoken.model")?
                .parse()?;
            let bytes = BASE64.decode(b64)?;
            let idx = rank as usize;
            if idx >= decoder.len() {
                decoder.resize(idx + 1, Vec::new());
            }
            decoder[idx] = bytes.clone();
            encoder.insert(bytes, rank);
        }

        let num_base = decoder.len();
        let mut special_to_id: FxHashMap<String, i32> = FxHashMap::default();
        let mut id_to_special: FxHashMap<i32, String> = FxHashMap::default();

        // Load known special tokens from tokenizer_config.json
        let cfg_path = model_dir.join("tokenizer_config.json");
        let mut known: FxHashMap<i32, String> = FxHashMap::default();
        if let Ok(cfg_str) = std::fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<Value>(&cfg_str) {
                if let Some(map) = val.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                    for (k, v) in map {
                        if let (Ok(id), Some(content)) = (
                            k.parse::<i32>(),
                            v.get("content").and_then(|c| c.as_str()),
                        ) {
                            known.insert(id, content.to_string());
                        }
                    }
                }
            }
        }

        let final_vocab = num_base + 276;
        if decoder.len() < final_vocab {
            decoder.resize(final_vocab, Vec::new());
        }
        let mut special_list: Vec<(String, i32)> = Vec::new();
        for id in (num_base as i32)..(final_vocab as i32) {
            let s = known
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{}|>", id));
            decoder[id as usize] = s.as_bytes().to_vec();
            special_to_id.insert(s.clone(), id);
            id_to_special.insert(id, s.clone());
            special_list.push((s, id));
        }
        // Sort longest first for greedy matching
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let regex = Regex::new(QWEN4_PAT_STR)?;
        info!(
            "Loaded Qwen4 BPE tokenizer: {} base tokens + {} special slots (vocab={})",
            num_base,
            special_list.len(),
            decoder.len()
        );
        Ok(Self {
            encoder,
            decoder,
            special_to_id,
            id_to_special,
            special_list,
            regex,
        })
    }

    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<i32> {
        if !allow_special {
            return self.encode_ordinary(text);
        }
        let mut out = Vec::new();
        let mut pos = 0;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            // Find earliest special token match
            let mut best: Option<(usize, usize, i32)> = None;
            for (sp, id) in &self.special_list {
                if let Some(rel) = text[pos..].find(sp.as_str()) {
                    let abs = pos + rel;
                    match best {
                        None => best = Some((abs, sp.len(), *id)),
                        Some((b_pos, b_len, _)) => {
                            if abs < b_pos || (abs == b_pos && sp.len() > b_len) {
                                best = Some((abs, sp.len(), *id));
                            }
                        }
                    }
                }
            }
            match best {
                Some((sp_pos, sp_len, id)) => {
                    if sp_pos > pos {
                        out.extend(self.encode_ordinary(&text[pos..sp_pos]));
                    }
                    out.push(id);
                    pos = sp_pos + sp_len;
                }
                None => {
                    out.extend(self.encode_ordinary(&text[pos..]));
                    break;
                }
            }
        }
        out
    }

    pub fn encode_ordinary(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for m in self.regex.find_iter(text).flatten() {
            let piece = m.as_str().as_bytes();
            if let Some(&id) = self.encoder.get(piece) {
                out.push(id);
            } else {
                self.bpe_encode(piece, &mut out);
            }
        }
        out
    }

    fn bpe_encode(&self, piece: &[u8], out: &mut Vec<i32>) {
        if piece.len() == 1 {
            if let Some(&id) = self.encoder.get(piece) {
                out.push(id);
            }
            return;
        }
        // Standard tiktoken byte-pair merge
        let mut parts: Vec<(usize, i32)> = (0..piece.len()).map(|i| (i, i32::MAX)).collect();
        parts.push((piece.len(), i32::MAX));

        let get_rank = |parts: &[(usize, i32)], i: usize| -> i32 {
            if i + 2 >= parts.len() {
                return i32::MAX;
            }
            let slice = &piece[parts[i].0..parts[i + 2].0];
            *self.encoder.get(slice).unwrap_or(&i32::MAX)
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        loop {
            let mut min_rank = i32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, r)) in parts.iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == i32::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            parts[min_idx].1 = get_rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
        }

        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&id) = self.encoder.get(slice) {
                out.push(id);
            }
        }
    }

    pub fn decode_token_bytes(&self, id: i32) -> &[u8] {
        let idx = id as usize;
        if idx < self.decoder.len() {
            &self.decoder[idx]
        } else {
            &[]
        }
    }

    #[allow(dead_code)]
    pub fn is_special(&self, id: i32) -> bool {
        self.id_to_special.contains_key(&id)
    }

    #[allow(dead_code)]
    pub fn special_id(&self, s: &str) -> Result<i32> {
        self.special_to_id
            .get(s)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("Unknown special token: {}", s))
    }
}

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences.
#[derive(Default)]
struct Utf8Stream {
    buf: Vec<u8>,
}

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(unsafe { std::str::from_utf8_unchecked(&self.buf[..valid]) });
                        self.buf.drain(..valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.buf.drain(..err_len);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

#[derive(Debug, Clone)]
pub enum ParseEvent {
    ThinkingStart,
    ThinkingDelta(String),
    ThinkingEnd,
    TextDelta(String),
    ToolCall { name: String, arguments: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Thinking,
    Text,
    ToolCall,
}

/// Streaming parser for Qwen4 assistant output (`<think>...</think>`, text, `<tool_call>...</tool_call>`).
/// Note: generation prompt ends with `<think>` (unless reasoning_effort=="off" which ends with `<think></think>`).
pub struct Qwen4OutputParser {
    mode: ParserMode,
    started_thinking: bool,
    utf8: Utf8Stream,
    tool_buf: String,
    tools: Vec<Value>,
    pub thinking_accum: String,
    pub text_accum: String,
}

impl Qwen4OutputParser {
    pub fn new(thinking_open: bool, tools: Option<&[Value]>) -> Self {
        Self {
            mode: if thinking_open {
                ParserMode::Thinking
            } else {
                ParserMode::Text
            },
            started_thinking: false,
            utf8: Utf8Stream::default(),
            tool_buf: String::new(),
            tools: tools.map(|t| t.to_vec()).unwrap_or_default(),
            thinking_accum: String::new(),
            text_accum: String::new(),
        }
    }

    pub fn push_token(&mut self, token_id: i32, tok: &Qwen4Tokenizer) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        if token_id == IM_END_ID || token_id == ENDOFTEXT_ID {
            let rem = self.utf8.flush();
            if !rem.is_empty() {
                self.emit_text(rem, &mut events);
            }
            if self.mode == ParserMode::Thinking && self.started_thinking {
                events.push(ParseEvent::ThinkingEnd);
                self.mode = ParserMode::Text;
            }
            return events;
        }
        if token_id == THINK_OPEN_ID {
            self.mode = ParserMode::Thinking;
            return events;
        }
        if token_id == THINK_CLOSE_ID {
            let rem = self.utf8.flush();
            if !rem.is_empty() && self.mode == ParserMode::Thinking {
                if !self.started_thinking {
                    self.started_thinking = true;
                    events.push(ParseEvent::ThinkingStart);
                }
                self.thinking_accum.push_str(&rem);
                events.push(ParseEvent::ThinkingDelta(rem));
            }
            if self.started_thinking {
                events.push(ParseEvent::ThinkingEnd);
            }
            self.mode = ParserMode::Text;
            return events;
        }
        if token_id == TOOL_CALL_OPEN_ID {
            let rem = self.utf8.flush();
            if !rem.is_empty() {
                self.emit_text(rem, &mut events);
            }
            self.tool_buf.clear();
            self.mode = ParserMode::ToolCall;
            return events;
        }
        if token_id == TOOL_CALL_CLOSE_ID {
            let rem = self.utf8.flush();
            self.tool_buf.push_str(&rem);
            if let Some((name, arguments)) = parse_qwen4_xml_tool_call(&self.tool_buf, &self.tools) {
                events.push(ParseEvent::ToolCall { name, arguments });
            }
            self.tool_buf.clear();
            self.mode = ParserMode::Text;
            return events;
        }

        let s = self.utf8.push(tok.decode_token_bytes(token_id));
        if !s.is_empty() {
            self.emit_text(s, &mut events);
        }
        events
    }

    /// Flush pending parser state when generation stops (e.g. `max_output_tokens` before EOS).
    /// Returns `(events, truncated_tool_bytes)` where `truncated_tool_bytes > 0` means an
    /// unclosed `<tool_call>` was cut off by the token limit.
    pub fn finish(&mut self) -> (Vec<ParseEvent>, usize) {
        let mut events = Vec::new();
        let rem = self.utf8.flush();
        if !rem.is_empty() {
            self.emit_text(rem, &mut events);
        }
        if self.mode == ParserMode::Thinking && self.started_thinking {
            events.push(ParseEvent::ThinkingEnd);
            self.mode = ParserMode::Text;
        }
        let mut truncated_tool_bytes = 0usize;
        if self.mode == ParserMode::ToolCall && !self.tool_buf.is_empty() {
            truncated_tool_bytes = self.tool_buf.len();
            let notice = format!(
                "\n[Truncated: tool call ({} bytes) exceeded max_output_tokens before closing </tool_call>. Try splitting the output into smaller chunks.]",
                truncated_tool_bytes
            );
            self.tool_buf.clear();
            self.mode = ParserMode::Text;
            self.text_accum.push_str(&notice);
            events.push(ParseEvent::TextDelta(notice));
        }
        (events, truncated_tool_bytes)
    }

    fn emit_text(&mut self, s: String, events: &mut Vec<ParseEvent>) {
        match self.mode {
            ParserMode::Thinking => {
                if !self.started_thinking {
                    self.started_thinking = true;
                    events.push(ParseEvent::ThinkingStart);
                }
                self.thinking_accum.push_str(&s);
                events.push(ParseEvent::ThinkingDelta(s));
            }
            ParserMode::Text => {
                self.text_accum.push_str(&s);
                events.push(ParseEvent::TextDelta(s));
            }
            ParserMode::ToolCall => {
                self.tool_buf.push_str(&s);
            }
        }
    }
}

fn infer_schema_type(schema: Option<&Value>) -> Option<&'static str> {
    let obj = schema?.as_object()?;
    if let Some(t) = obj.get("type") {
        if let Some(s) = t.as_str() {
            return match s.to_ascii_lowercase().as_str() {
                "string" => Some("string"),
                "integer" => Some("integer"),
                "number" => Some("number"),
                "boolean" => Some("boolean"),
                "object" => Some("object"),
                "array" => Some("array"),
                "null" => Some("null"),
                _ => None,
            };
        }
        if let Some(arr) = t.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.eq_ignore_ascii_case("null") {
                        return infer_schema_type(Some(&serde_json::json!({ "type": s })));
                    }
                }
            }
            return Some("null");
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(choices) = obj.get(union_key).and_then(|v| v.as_array()) {
            for choice in choices {
                if let Some(k) = infer_schema_type(Some(choice)) {
                    if k != "null" {
                        return Some(k);
                    }
                }
            }
        }
    }
    if obj.contains_key("properties") {
        return Some("object");
    }
    if obj.contains_key("items") {
        return Some("array");
    }
    if let Some(arr) = obj.get("enum").and_then(|v| v.as_array()) {
        let non_null: Vec<&Value> = arr.iter().filter(|v| !v.is_null()).collect();
        if non_null.is_empty() {
            return Some("null");
        }
        if non_null.iter().all(|v| v.is_string()) {
            return Some("string");
        }
        if non_null.iter().all(|v| v.is_boolean()) {
            return Some("boolean");
        }
        if non_null.iter().all(|v| v.is_i64() || v.is_u64()) {
            return Some("integer");
        }
        if non_null.iter().all(|v| v.is_number()) {
            return Some("number");
        }
    }
    None
}

fn decode_param_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = infer_schema_type(schema);
    if kind == Some("string") {
        return Value::String(raw.to_string());
    }
    let parsed = match serde_json::from_str::<Value>(raw) {
        Ok(v) => v,
        Err(_) => return Value::String(raw.to_string()),
    };
    match kind {
        Some("integer") => {
            if parsed.is_i64() || parsed.is_u64() {
                parsed
            } else if let Some(f) = parsed.as_f64() {
                if f.fract() == 0.0 && f.is_finite() {
                    serde_json::json!(f as i64)
                } else {
                    Value::String(raw.to_string())
                }
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if parsed.is_number() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if parsed.is_boolean() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if parsed.is_object() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if parsed.is_array() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if parsed.is_null() {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => parsed,
    }
}

fn find_tool_properties<'a>(function_name: &str, tools: &'a [Value]) -> Option<&'a serde_json::Map<String, Value>> {
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        if func.get("name").and_then(|v| v.as_str()) == Some(function_name) {
            return func
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|p| p.as_object());
        }
    }
    None
}

/// Parse Qwen4 XML tool call body (schema-aware, matching official qwen4_detector.py):
/// `<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>`
pub fn parse_qwen4_xml_tool_call(body: &str, tools: &[Value]) -> Option<(String, String)> {
    let body = body.replace("\r\n", "\n");
    let fn_start = body.find("<function=")?;
    let rest = &body[fn_start + "<function=".len()..];
    let fn_end = rest.find('>')?;
    let name = rest[..fn_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let after_name = &rest[fn_end + 1..];
    let fn_close = after_name.find("</function>").unwrap_or(after_name.len());
    let params_body = &after_name[..fn_close];
    let prop_schemas = find_tool_properties(&name, tools);

    let mut args = serde_json::Map::new();
    let mut cursor = params_body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(p_name_end) = after_p.find('>') else { break };
        let key = after_p[..p_name_end].trim().to_string();
        let mut val_start = &after_p[p_name_end + 1..];
        if let Some(stripped) = val_start.strip_prefix('\n') {
            val_start = stripped;
        }
        let Some(p_close) = val_start.find("</parameter>") else { break };
        let mut raw_val = &val_start[..p_close];
        if let Some(stripped) = raw_val.strip_suffix('\n') {
            raw_val = stripped;
        }
        let schema = prop_schemas.and_then(|m| m.get(&key));
        let val = decode_param_value(raw_val, schema);
        args.insert(key, val);
        cursor = &val_start[p_close + "</parameter>".len()..];
    }

    let args_json = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
    Some((name, args_json))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn utf8_stream_buffers_split_multibyte_chars() {
        let mut s = Utf8Stream::default();
        let bytes = "é€😀".as_bytes();
        let mut out = String::new();
        for b in bytes {
            out.push_str(&s.push(std::slice::from_ref(b)));
        }
        out.push_str(&s.flush());
        assert_eq!(out, "é€😀");
    }

    #[test]
    fn utf8_stream_replaces_invalid_bytes() {
        let mut s = Utf8Stream::default();
        assert_eq!(s.push(&[b'a', 0xff, b'b']), "a\u{FFFD}b");
        // incomplete trailing sequence is held back, then flushed lossily
        assert_eq!(s.push(&[0xe2, 0x82]), "");
        assert_eq!(s.flush(), "\u{FFFD}");
        assert_eq!(s.flush(), "");
    }

    #[test]
    fn schema_type_inference() {
        assert_eq!(infer_schema_type(None), None);
        assert_eq!(infer_schema_type(Some(&json!({"type": "Integer"}))), Some("integer"));
        assert_eq!(infer_schema_type(Some(&json!({"type": ["null", "number"]}))), Some("number"));
        assert_eq!(infer_schema_type(Some(&json!({"type": ["null"]}))), Some("null"));
        assert_eq!(infer_schema_type(Some(&json!({"anyOf": [{"type": "null"}, {"type": "boolean"}]}))), Some("boolean"));
        assert_eq!(infer_schema_type(Some(&json!({"properties": {}}))), Some("object"));
        assert_eq!(infer_schema_type(Some(&json!({"items": {}}))), Some("array"));
        assert_eq!(infer_schema_type(Some(&json!({"enum": ["a", null]}))), Some("string"));
        assert_eq!(infer_schema_type(Some(&json!({"enum": [1, 2]}))), Some("integer"));
        assert_eq!(infer_schema_type(Some(&json!({"enum": [1, 2.5]}))), Some("number"));
        assert_eq!(infer_schema_type(Some(&json!({"description": "x"}))), None);
    }

    #[test]
    fn param_values_follow_schema() {
        let s = |t: &str| json!({ "type": t });
        assert_eq!(decode_param_value("42", Some(&s("string"))), json!("42"));
        assert_eq!(decode_param_value("42", Some(&s("integer"))), json!(42));
        assert_eq!(decode_param_value("42.0", Some(&s("integer"))), json!(42));
        assert_eq!(decode_param_value("42.5", Some(&s("integer"))), json!("42.5"));
        assert_eq!(decode_param_value("true", Some(&s("boolean"))), json!(true));
        assert_eq!(decode_param_value("yes", Some(&s("boolean"))), json!("yes"));
        assert_eq!(decode_param_value("[1,2]", Some(&s("array"))), json!([1, 2]));
        assert_eq!(decode_param_value("{\"a\":1}", Some(&s("object"))), json!({"a": 1}));
        assert_eq!(decode_param_value("null", Some(&s("null"))), Value::Null);
        // no schema: JSON if it parses, else the raw string
        assert_eq!(decode_param_value("3", None), json!(3));
        assert_eq!(decode_param_value("src/main.rs", None), json!("src/main.rs"));
    }

    fn tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "recursive": {"type": "boolean"}
                }}
            }
        })]
    }

    #[test]
    fn xml_tool_call_parses_typed_arguments() {
        let body = "\n<function=read_file>\n<parameter=path>\n123\n</parameter>\n<parameter=start_line>\n10\n</parameter>\n<parameter=recursive>\nfalse\n</parameter>\n</function>\n";
        let (name, args) = parse_qwen4_xml_tool_call(body, &tools()).unwrap();
        assert_eq!(name, "read_file");
        let v: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v, json!({"path": "123", "start_line": 10, "recursive": false}));
    }

    #[test]
    fn xml_tool_call_keeps_multiline_values_and_crlf() {
        let body = "<function=write>\r\n<parameter=content>\r\nline1\r\n\r\nline2\r\n</parameter>\r\n</function>";
        let (name, args) = parse_qwen4_xml_tool_call(body, &[]).unwrap();
        assert_eq!(name, "write");
        let v: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["content"], json!("line1\n\nline2"));
    }

    #[test]
    fn xml_tool_call_tolerates_truncation() {
        // missing </function> and an unterminated parameter: keep what is complete
        let body = "<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n<parameter=start_line>\n1";
        let (name, args) = parse_qwen4_xml_tool_call(body, &tools()).unwrap();
        assert_eq!(name, "read_file");
        assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"path": "a.rs"}));
    }

    #[test]
    fn xml_tool_call_rejects_missing_name() {
        assert!(parse_qwen4_xml_tool_call("no function here", &[]).is_none());
        assert!(parse_qwen4_xml_tool_call("<function=>\n</function>", &[]).is_none());
        assert!(parse_qwen4_xml_tool_call("<function=abc", &[]).is_none());
    }
}
