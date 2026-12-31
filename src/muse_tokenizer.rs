//! Muse Glimmer 1.5 byte-level BPE tokenizer (`tokenizer.json`: 200,000 BPE tokens + 2,048 specials).
//!
//! The vocabulary is tiktoken-derived (token id == merge rank), so rank-ordered pair merging
//! reproduces the Hugging Face `tokenizers` output.

use anyhow::{Context, Result};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::path::Path;
use tracing::info;

const MUSE_PAT_STR: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

pub const MUSE_BOS: i32 = 200000;
pub const MUSE_EOT: i32 = 200001; // <|end_of_text|>
pub const MUSE_EOM: i32 = 200007; // <|eom|>
pub const MUSE_EOT_TURN: i32 = 200008; // <|eot|>
/// Image placeholder; never a valid output token.
pub const MUSE_PATCH: i32 = 200092;
pub const MUSE_START: i32 = 200022; // <|start|>
pub const MUSE_MESSAGE: i32 = 200023; // <|message|>

pub struct MuseTokenizer {
    encoder: FxHashMap<Vec<u8>, i32>,
    decoder: Vec<Vec<u8>>,
    special_to_id: FxHashMap<String, i32>,
    special_ids: rustc_hash::FxHashSet<i32>,
    /// Specials that can appear in rendered chat text (sorted longest first).
    special_list: Vec<(String, i32)>,
    regex: Regex,
}

fn gpt2_unicode_to_byte() -> FxHashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = FxHashMap::default();
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

impl MuseTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let raw = std::fs::read_to_string(&path).with_context(|| format!("Failed to read {:?}", path))?;
        let v: Value = serde_json::from_str(&raw)?;
        let vocab = v["model"]["vocab"].as_object().context("tokenizer.json: model.vocab missing")?;
        let u2b = gpt2_unicode_to_byte();
        let mut encoder: FxHashMap<Vec<u8>, i32> = FxHashMap::default();
        let mut decoder: Vec<Vec<u8>> = Vec::new();
        for (tok, id) in vocab {
            let id = id.as_i64().context("bad vocab id")? as usize;
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                match u2b.get(&ch) {
                    Some(&b) => bytes.push(b),
                    None => {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            if id >= decoder.len() {
                decoder.resize(id + 1, Vec::new());
            }
            decoder[id] = bytes.clone();
            encoder.insert(bytes, id as i32);
        }
        let mut special_to_id = FxHashMap::default();
        let mut special_ids = rustc_hash::FxHashSet::default();
        let mut special_list = Vec::new();
        if let Some(added) = v["added_tokens"].as_array() {
            for a in added {
                let (Some(content), Some(id)) = (a["content"].as_str(), a["id"].as_i64()) else { continue };
                let id = id as i32;
                if id as usize >= decoder.len() {
                    decoder.resize(id as usize + 1, Vec::new());
                }
                decoder[id as usize] = content.as_bytes().to_vec();
                special_to_id.insert(content.to_string(), id);
                special_ids.insert(id);
                if !content.starts_with("<|reserved_special_token_") {
                    special_list.push((content.to_string(), id));
                }
            }
        }
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let regex = Regex::new(MUSE_PAT_STR)?;
        info!(
            "Loaded Muse BPE tokenizer: {} tokens ({} specials, {} matchable)",
            decoder.len(),
            special_ids.len(),
            special_list.len()
        );
        Ok(Self { encoder, decoder, special_to_id, special_ids, special_list, regex })
    }

    pub fn vocab_len(&self) -> usize {
        self.decoder.len()
    }

    /// Encode text, mapping literal special-token strings (e.g. `<|start|>`) to their ids.
    pub fn encode_with_special(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut best: Option<(usize, usize, i32)> = None;
            if let Some(rel) = rest.find("<|") {
                for (sp, id) in &self.special_list {
                    if rest[rel..].starts_with(sp.as_str()) {
                        best = Some((pos + rel, sp.len(), *id));
                        break;
                    }
                }
                if best.is_none() {
                    // "<|" not followed by a known special: encode through it and keep scanning.
                    let cut = pos + rel + 2;
                    // find next possible special after cut
                    let next = text[cut..].find("<|").map(|r| cut + r).unwrap_or(text.len());
                    // the ordinary span must not split a later special, so encode up to `next`
                    out.extend(self.encode_ordinary(&text[pos..next]));
                    pos = next;
                    continue;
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
                    out.extend(self.encode_ordinary(rest));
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
        let mut parts: Vec<(usize, i32)> = (0..piece.len()).map(|i| (i, i32::MAX)).collect();
        parts.push((piece.len(), i32::MAX));
        let rank = |parts: &[(usize, i32)], i: usize| -> i32 {
            if i + 2 >= parts.len() {
                return i32::MAX;
            }
            *self.encoder.get(&piece[parts[i].0..parts[i + 2].0]).unwrap_or(&i32::MAX)
        };
        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = rank(&parts, i);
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
            parts[min_idx].1 = rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = rank(&parts, min_idx - 1);
            }
        }
        for i in 0..parts.len() - 1 {
            if let Some(&id) = self.encoder.get(&piece[parts[i].0..parts[i + 1].0]) {
                out.push(id);
            }
        }
    }

    pub fn decode_token_bytes(&self, id: i32) -> &[u8] {
        self.decoder.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_special(&self, id: i32) -> bool {
        self.special_ids.contains(&id)
    }

    pub fn special_id(&self, s: &str) -> Option<i32> {
        self.special_to_id.get(s).copied()
    }
}
