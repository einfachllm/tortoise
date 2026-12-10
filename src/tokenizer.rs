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
    pub thinking_accum: String,
    pub text_accum: String,
}

impl Qwen4OutputParser {
    pub fn new(thinking_open: bool) -> Self {
        Self {
            mode: if thinking_open {
                ParserMode::Thinking
            } else {
                ParserMode::Text
            },
            started_thinking: false,
            utf8: Utf8Stream::default(),
            tool_buf: String::new(),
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
            if let Some((name, arguments)) = parse_qwen4_xml_tool_call(&self.tool_buf) {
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

/// Parse Qwen4 XML tool call body:
/// `<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>`
pub fn parse_qwen4_xml_tool_call(body: &str) -> Option<(String, String)> {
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
        // Try JSON decode for numbers/booleans/arrays/objects, fallback to string
        let val = serde_json::from_str::<Value>(raw_val)
            .unwrap_or_else(|_| Value::String(raw_val.to_string()));
        args.insert(key, val);
        cursor = &val_start[p_close + "</parameter>".len()..];
    }

    let args_json = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
    Some((name, args_json))
}
