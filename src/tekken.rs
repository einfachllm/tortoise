//! Native Rust Tekken (v15) byte-level BPE tokenizer for Mistral 5 / NemoChonk models.
//!
//! Loads `tekken.json` directly with zero Python dependency:
//! - IDs `0..num_special_tokens` (1000) are control/special tokens (`<s>`, `</s>`, `[INST]`,
//!   `[/INST]`, `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[MODEL_SETTINGS]`, etc.).
//! - IDs `num_special_tokens..vocab_size` map to `vocab[id - num_special_tokens]`, ranked
//!   for standard Tiktoken-style lowest-rank byte-pair merging.

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::path::Path;

// Canonical Tekken v15 special token IDs (Mistral 5 / NemoChonk)
pub const TEKKEN_UNK_ID: i32 = 0;
pub const TEKKEN_BOS_ID: i32 = 1;
pub const TEKKEN_EOS_ID: i32 = 2;
pub const TEKKEN_INST_START_ID: i32 = 3;
pub const TEKKEN_INST_END_ID: i32 = 4;
pub const TEKKEN_AVAIL_TOOLS_START_ID: i32 = 5;
pub const TEKKEN_AVAIL_TOOLS_END_ID: i32 = 6;
pub const TEKKEN_TOOL_RESULTS_START_ID: i32 = 7;
pub const TEKKEN_TOOL_RESULTS_END_ID: i32 = 8;
pub const TEKKEN_TOOL_CALLS_ID: i32 = 9;
pub const TEKKEN_IMG_ID: i32 = 10;
pub const TEKKEN_PAD_ID: i32 = 11;
pub const TEKKEN_IMG_BREAK_ID: i32 = 12;
pub const TEKKEN_IMG_END_ID: i32 = 13;
pub const TEKKEN_SYS_START_ID: i32 = 17;
pub const TEKKEN_SYS_END_ID: i32 = 18;
pub const TEKKEN_TOOL_CONTENT_ID: i32 = 19;
pub const TEKKEN_ARGS_ID: i32 = 32;
pub const TEKKEN_CALL_ID: i32 = 33;
pub const TEKKEN_THINK_START_ID: i32 = 34;
pub const TEKKEN_THINK_END_ID: i32 = 35;
pub const TEKKEN_MODEL_SETTINGS_START_ID: i32 = 36;
pub const TEKKEN_MODEL_SETTINGS_END_ID: i32 = 37;

#[derive(Deserialize)]
struct TekkenJson {
    config: TekkenConfigJson,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Deserialize)]
struct TekkenConfigJson {
    pattern: String,
    num_vocab_tokens: usize,
    #[serde(default)]
    default_vocab_size: usize,
    #[serde(default = "default_num_special")]
    default_num_special_tokens: usize,
    #[serde(default)]
    version: String,
}

fn default_num_special() -> usize {
    1000
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
}

pub struct TekkenTokenizer {
    pattern: Regex,
    num_special_tokens: usize,
    vocab_size: usize,
    version: String,
    /// `bytes -> rank` (0..vocab.len()); token_id = num_special_tokens + rank.
    bytes_to_rank: FxHashMap<Vec<u8>, u32>,
    /// `rank -> raw bytes`
    rank_to_bytes: Vec<Vec<u8>>,
    /// `special_id -> token_str`
    special_id_to_str: Vec<String>,
    /// `token_str -> special_id` (non-placeholder control tokens)
    special_str_to_id: FxHashMap<String, i32>,
}

/// Ordered content part for a multimodal Tekken user turn.
pub enum TekkenPart<'a> {
    Text(&'a str),
    Image { merged_h: usize, merged_w: usize },
}

/// Structured chat turn for Tekken v15 prompt building (supports reasoning + tool calls + tool results + vision).
pub struct TekkenTurn<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub parts: Option<&'a [TekkenPart<'a>]>,
    pub reasoning: Option<&'a str>,
    /// (name, arguments_json) pairs for assistant tool calls
    pub tool_calls: Vec<(&'a str, &'a str)>,
}

impl TekkenTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tekken.json");
        let raw = std::fs::read(&path)
            .with_context(|| format!("Failed to read {:?}", path))?;
        let parsed: TekkenJson = serde_json::from_slice(&raw)
            .with_context(|| format!("Failed to parse {:?}", path))?;

        let num_special = parsed.config.default_num_special_tokens;
        let vocab_size = if parsed.config.default_vocab_size > 0 {
            parsed.config.default_vocab_size
        } else {
            parsed.config.num_vocab_tokens
        };
        let bpe_count = vocab_size.saturating_sub(num_special).min(parsed.vocab.len());

        let mut bytes_to_rank = FxHashMap::with_capacity_and_hasher(bpe_count, Default::default());
        let mut rank_to_bytes = vec![Vec::new(); bpe_count];
        let b64 = base64::engine::general_purpose::STANDARD;

        for entry in parsed.vocab.into_iter().take(bpe_count) {
            let r = entry.rank as usize;
            if r >= bpe_count {
                continue;
            }
            let bytes = b64
                .decode(entry.token_bytes.as_bytes())
                .with_context(|| format!("Invalid base64 in tekken.json rank {}", entry.rank))?;
            bytes_to_rank.insert(bytes.clone(), entry.rank);
            rank_to_bytes[r] = bytes;
        }

        let mut special_id_to_str = vec![String::new(); num_special];
        let mut special_str_to_id = FxHashMap::default();
        for sp in parsed.special_tokens {
            let id = sp.rank as usize;
            if id < num_special {
                if !sp.token_str.starts_with("<SPECIAL_") {
                    special_str_to_id.insert(sp.token_str.clone(), id as i32);
                }
                special_id_to_str[id] = sp.token_str;
            }
        }

        let pattern = Regex::new(&parsed.config.pattern)
            .with_context(|| "Failed to compile Tekken pre-tokenization regex")?;

        tracing::info!(
            "Loaded Tekken {} tokenizer: {} special + {} BPE tokens (vocab={})",
            parsed.config.version,
            num_special,
            bpe_count,
            vocab_size
        );

        Ok(Self {
            pattern,
            num_special_tokens: num_special,
            vocab_size,
            version: parsed.config.version,
            bytes_to_rank,
            rank_to_bytes,
            special_id_to_str,
            special_str_to_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn special_id(&self, token: &str) -> Option<i32> {
        self.special_str_to_id.get(token).copied()
    }

    /// Encode plain text (no special-token splitting) using Tekken byte-level BPE.
    pub fn encode_ordinary(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut pos = 0usize;
        while pos < text.len() {
            match self.pattern.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        self.bpe_encode_bytes(text[pos..m.start()].as_bytes(), &mut out);
                    }
                    self.bpe_encode_bytes(m.as_str().as_bytes(), &mut out);
                    pos = m.end();
                }
                _ => {
                    self.bpe_encode_bytes(text[pos..].as_bytes(), &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Standard Tiktoken-style lowest-rank byte-pair merge on a single regex piece.
    fn bpe_encode_bytes(&self, piece: &[u8], out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&r) = self.bytes_to_rank.get(piece) {
            out.push((self.num_special_tokens as u32 + r) as i32);
            return;
        }
        if piece.len() == 1 {
            // Single byte fallback: Tekken ranks 0..255 are raw bytes 0x00..0xFF
            out.push((self.num_special_tokens + piece[0] as usize) as i32);
            return;
        }

        // Track split boundaries: parts[i] = byte offset in `piece`, sentinel at end
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 1 < piece.len() {
                self.bytes_to_rank
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for i in 0..parts.len().saturating_sub(2) {
                if parts[i].1 < min_rank {
                    min_rank = parts[i].1;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge parts[min_idx] and parts[min_idx + 1] by removing boundary min_idx + 1
            parts.remove(min_idx + 1);
            // Update rank at min_idx (new pair: parts[min_idx]..parts[min_idx+2])
            if min_idx + 2 < parts.len() {
                let slice = &piece[parts[min_idx].0..parts[min_idx + 2].0];
                parts[min_idx].1 = self.bytes_to_rank.get(slice).copied().unwrap_or(u32::MAX);
            } else {
                parts[min_idx].1 = u32::MAX;
            }
            // Update rank at min_idx - 1 (new pair: parts[min_idx-1]..parts[min_idx+1])
            if min_idx > 0 && min_idx + 1 < parts.len() {
                let slice = &piece[parts[min_idx - 1].0..parts[min_idx + 1].0];
                parts[min_idx - 1].1 = self.bytes_to_rank.get(slice).copied().unwrap_or(u32::MAX);
            }
        }

        for i in 0..parts.len().saturating_sub(1) {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&r) = self.bytes_to_rank.get(slice) {
                out.push((self.num_special_tokens as u32 + r) as i32);
            } else {
                for &b in slice {
                    out.push((self.num_special_tokens + b as usize) as i32);
                }
            }
        }
    }

    /// Return the raw byte slice for a single token ID (for incremental UTF-8 streaming).
    pub fn decode_token_bytes(&self, id: i32, skip_special_tokens: bool) -> &[u8] {
        if id < 0 {
            return &[];
        }
        let uid = id as usize;
        if uid < self.num_special_tokens {
            if !skip_special_tokens {
                if let Some(s) = self.special_id_to_str.get(uid) {
                    return s.as_bytes();
                }
            }
            &[]
        } else {
            let r = uid - self.num_special_tokens;
            self.rank_to_bytes.get(r).map(|b| b.as_slice()).unwrap_or(&[])
        }
    }

    /// Decode a sequence of token IDs to UTF-8 text.
    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 {
                continue;
            }
            let uid = id as usize;
            if uid < self.num_special_tokens {
                if !skip_special_tokens {
                    if let Some(s) = self.special_id_to_str.get(uid) {
                        bytes.extend_from_slice(s.as_bytes());
                    }
                }
            } else {
                let r = uid - self.num_special_tokens;
                if let Some(b) = self.rank_to_bytes.get(r) {
                    bytes.extend_from_slice(b);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Build a Mistral 5 / NemoChonk chat prompt token sequence.
    ///
    /// Format (Tekken v15):
    /// `<s>` `[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]`
    /// `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`
    /// `[INST]...[/INST]` `[THINK]...[/THINK]` assistant `</s>` ...
    /// Build a Mistral 5 / NemoChonk chat prompt token sequence with full Tekken v15 tool support.
    ///
    /// Format (Tekken v15 / Mistral Common v13+):
    /// `<s>` `[MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS]`
    /// `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`
    /// `[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]`
    /// `[INST]...[/INST]` `[THINK]...[/THINK]` text `[TOOL_CALLS]fn[ARGS]{...}` `</s>`
    /// `[TOOL_RESULTS]...[/TOOL_RESULTS]` `[THINK]`
    pub fn build_chat_tokens_with_tools(
        &self,
        system: Option<&str>,
        tools_json: Option<&str>,
        turns: &[TekkenTurn<'_>],
        reasoning_effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<Vec<i32>> {
        let mut ids = Vec::with_capacity(256);
        ids.push(TEKKEN_BOS_ID);

        if let Some(effort) = reasoning_effort {
            let norm = match effort.to_ascii_lowercase().as_str() {
                "low" => "low",
                "high" | "medium" | "default" => "high",
                "max" | "xhigh" => "max",
                other => bail!("Unsupported NemoChonk reasoning_effort '{}'", other),
            };
            ids.push(TEKKEN_MODEL_SETTINGS_START_ID);
            let settings_json = format!(r#"{{"reasoning_effort":"{}"}}"#, norm);
            ids.extend(self.encode_ordinary(&settings_json));
            ids.push(TEKKEN_MODEL_SETTINGS_END_ID);
        }

        if let Some(sys) = system {
            if !sys.is_empty() {
                ids.push(TEKKEN_SYS_START_ID);
                ids.extend(self.encode_ordinary(sys));
                ids.push(TEKKEN_SYS_END_ID);
            }
        }

        if let Some(tj) = tools_json {
            if !tj.is_empty() && tj != "[]" {
                ids.push(TEKKEN_AVAIL_TOOLS_START_ID);
                ids.extend(self.encode_ordinary(tj));
                ids.push(TEKKEN_AVAIL_TOOLS_END_ID);
            }
        }

        for turn in turns {
            match turn.role {
                "user" => {
                    ids.push(TEKKEN_INST_START_ID);
                    if let Some(parts) = turn.parts {
                        for part in parts {
                            match *part {
                                TekkenPart::Text(s) => {
                                    if !s.is_empty() {
                                        ids.extend(self.encode_ordinary(s));
                                    }
                                }
                                TekkenPart::Image { merged_h, merged_w } => {
                                    for r in 0..merged_h {
                                        for _ in 0..merged_w {
                                            ids.push(TEKKEN_IMG_ID);
                                        }
                                        if r + 1 < merged_h {
                                            ids.push(TEKKEN_IMG_BREAK_ID);
                                        } else {
                                            ids.push(TEKKEN_IMG_END_ID);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        ids.extend(self.encode_ordinary(turn.content));
                    }
                    ids.push(TEKKEN_INST_END_ID);
                }
                "assistant" => {
                    if let Some(r) = turn.reasoning {
                        if !r.is_empty() {
                            ids.push(TEKKEN_THINK_START_ID);
                            ids.extend(self.encode_ordinary(r));
                            ids.push(TEKKEN_THINK_END_ID);
                        }
                    }
                    if !turn.content.is_empty() {
                        ids.extend(self.encode_ordinary(turn.content));
                    }
                    for &(name, args) in &turn.tool_calls {
                        ids.push(TEKKEN_TOOL_CALLS_ID);
                        ids.extend(self.encode_ordinary(name));
                        ids.push(TEKKEN_ARGS_ID);
                        ids.extend(self.encode_ordinary(args));
                    }
                    ids.push(TEKKEN_EOS_ID);
                }
                "tool" => {
                    ids.push(TEKKEN_TOOL_RESULTS_START_ID);
                    ids.extend(self.encode_ordinary(turn.content));
                    ids.push(TEKKEN_TOOL_RESULTS_END_ID);
                }
                _ => {}
            }
        }

        if add_generation_prompt {
            if reasoning_effort.is_some() {
                ids.push(TEKKEN_THINK_START_ID);
            } else {
                // Close empty thinking block so NemoChonk immediately emits visible content
                ids.push(TEKKEN_THINK_START_ID);
                ids.push(TEKKEN_THINK_END_ID);
            }
        }
        Ok(ids)
    }

    pub fn build_chat_tokens(
        &self,
        system: Option<&str>,
        turns: &[(&str, &str)], // (role, content)
        reasoning_effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<Vec<i32>> {
        let mut ids = Vec::with_capacity(256);
        ids.push(TEKKEN_BOS_ID);

        if let Some(effort) = reasoning_effort {
            let norm = match effort.to_ascii_lowercase().as_str() {
                "low" => "low",
                "high" | "medium" | "default" => "high",
                "max" | "xhigh" => "max",
                other => bail!("Unsupported NemoChonk reasoning_effort '{}'", other),
            };
            ids.push(TEKKEN_MODEL_SETTINGS_START_ID);
            let settings_json = format!(r#"{{"reasoning_effort":"{}"}}"#, norm);
            ids.extend(self.encode_ordinary(&settings_json));
            ids.push(TEKKEN_MODEL_SETTINGS_END_ID);
        }

        if let Some(sys) = system {
            if !sys.is_empty() {
                ids.push(TEKKEN_SYS_START_ID);
                ids.extend(self.encode_ordinary(sys));
                ids.push(TEKKEN_SYS_END_ID);
            }
        }

        for &(role, content) in turns {
            match role {
                "user" => {
                    ids.push(TEKKEN_INST_START_ID);
                    ids.extend(self.encode_ordinary(content));
                    ids.push(TEKKEN_INST_END_ID);
                }
                "assistant" => {
                    ids.extend(self.encode_ordinary(content));
                    ids.push(TEKKEN_EOS_ID);
                }
                "tool" => {
                    ids.push(TEKKEN_TOOL_RESULTS_START_ID);
                    ids.extend(self.encode_ordinary(content));
                    ids.push(TEKKEN_TOOL_RESULTS_END_ID);
                }
                _ => {}
            }
        }

        if add_generation_prompt {
            if reasoning_effort.is_some() {
                ids.push(TEKKEN_THINK_START_ID);
            } else {
                // Close empty thinking block so NemoChonk immediately emits visible content
                ids.push(TEKKEN_THINK_START_ID);
                ids.push(TEKKEN_THINK_END_ID);
            }
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tekken_roundtrip_if_present() {
        let dir = Path::new("/home/einfachllm/models/models");
        if !dir.join("tekken.json").is_file() {
            return;
        }
        let tok = TekkenTokenizer::load(dir).expect("load tekken.json");
        assert_eq!(tok.vocab_size(), 262_144);
        assert_eq!(tok.special_id("<s>"), Some(1));
        assert_eq!(tok.special_id("</s>"), Some(2));
        assert_eq!(tok.special_id("[THINK]"), Some(34));
        assert_eq!(tok.special_id("[/THINK]"), Some(35));

        let sample = "Hello, world! 123456 — Rust + Blackwell sm_121: fn main() { println!(\"ok\"); }";
        let ids = tok.encode_ordinary(sample);
        assert!(!ids.is_empty());
        assert!(ids.iter().all(|&id| id >= 1000 && (id as usize) < 262_144));
        let decoded = tok.decode(&ids, true);
        assert_eq!(decoded, sample);
    }
}
