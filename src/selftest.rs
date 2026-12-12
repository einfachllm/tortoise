//! `--selftest-prefill`: checks that batched (varlen) prefill matches sequential prefill.
//!
//! Runs 4 coherent prompts of different lengths (~1500, ~40, ~300, and 1 tokens) twice on
//! the real model:
//!   A) one sequence at a time with `forward_chunk` (the reference path), and
//!   B) packed together with `forward_prefill_batch`, in several steps with a 700-token
//!      budget so chunks of different sequences are mixed and split mid-prompt.
//! Then compares first-token logits (cosine similarity) and greedy continuations.
//!
//! Prefill uses per-batch dynamic NVFP4 activation quantization (and `t <= 64` vs `t > 64`
//! MoE paths), so small logit differences are expected across different batch sizes — even
//! sequential `forward_chunk` varies slightly when split into different chunk sizes. On
//! coherent prompts, logit cosine similarity should stay > 0.99 (the default pass threshold,
//! see `--selftest-min-cosine`) and greedy first tokens should match.

use anyhow::{bail, Result};
use tracing::info;

use crate::model::{Qwen4Model, SessionCache, Workspace, PREFILL_CHUNK, VOCAB_SIZE};
use crate::tokenizer::Qwen4Tokenizer;

const SELFTEST_CTX: usize = 8192;
const DECODE_STEPS: usize = 16;
const BATCH_BUDGET: usize = 700;
/// Default pass threshold for first-token logit cosine similarity (`--selftest-min-cosine`).
pub const DEFAULT_MIN_COSINE: f64 = 0.99;

fn build_prompts(tok: &Qwen4Tokenizer) -> Vec<Vec<i32>> {
    // 0) Long (~1500 tokens): repeated Rust / systems engineering text + concrete question
    let mut long_text = String::new();
    for i in 0..32 {
        long_text.push_str(&format!(
            "Section {}: Continuous batching packs prefill chunks from multiple concurrent requests into a single forward pass so that NVFP4 MoE expert GEMMs achieve high arithmetic intensity while keeping decode latency bounded on unified-memory GPUs.\n",
            i + 1
        ));
    }
    long_text.push_str("Question: What is the capital of France? Answer: The capital of France is");
    let mut p0 = tok.encode_ordinary(&long_text);
    p0.truncate(1500);
    // Re-append the clear ending so the next token is strongly peaked
    let tail = tok.encode_ordinary(" Question: What is the capital of France? Answer: The capital of France is");
    let keep = 1500usize.saturating_sub(tail.len());
    p0.truncate(keep);
    p0.extend_from_slice(&tail);

    // 1) Short (~40 tokens, tests t <= 64 ref vs t > 64 batched MoE path)
    let p1 = tok.encode_ordinary(
        "In Rust, a vector is a growable array type written as Vec<T>. \
         To create an empty vector of 32-bit integers, you write: let v: Vec<i32> = Vec::"
    );

    // 2) Medium (~300 tokens)
    let mut med_text = String::new();
    for i in 0..8 {
        med_text.push_str(&format!(
            "Step {}: Compute the dot product of the query and key vectors, scale by the inverse square root of the head dimension, apply causal masking, and accumulate the weighted values.\n",
            i + 1
        ));
    }
    med_text.push_str("In Python, to define a function named add that returns a + b, write:\ndef add(a, b):\n    ");
    let p2 = tok.encode_ordinary(&med_text);

    // 3) Single token (tests len == 1 segment inside a packed batch)
    let p3 = vec![tok.encode_ordinary("Hello")[0]];

    vec![p0, p1, p2, p3]
}

fn logits_to_host(ws: &Workspace) -> Result<Vec<f32>> {
    let mut v = vec![0f32; VOCAB_SIZE];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, VOCAB_SIZE * 4) };
    ws.logits.copy_to_host(b)?;
    Ok(v)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

/// Greedy-decode `DECODE_STEPS` tokens after `first` on `cache` (uses the slot's T=1 CUDA graph).
fn greedy_continue(model: &Qwen4Model, ws: &mut Workspace, cache: &mut SessionCache, slot: usize, first: i32) -> Result<Vec<i32>> {
    let mut out = vec![first];
    let mut tok = first;
    for _ in 0..DECODE_STEPS {
        model.forward_chunk(ws, cache, slot, &[tok], true, false)?;
        tok = model.sample_next_token(ws, 0.0, 1.0)?;
        out.push(tok);
    }
    Ok(out)
}

pub fn run(model: &Qwen4Model, tokenizer: &Qwen4Tokenizer, min_cosine: f64) -> Result<()> {
    crate::cuda::init_device(0)?;
    let prompts = build_prompts(tokenizer);
    let n = prompts.len();
    let mut ws = Workspace::new(2 * PREFILL_CHUNK, 4096)?;

    // A) Sequential reference (slots 0..n)
    let mut ref_logits = Vec::new();
    let mut ref_tokens = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let mut cache = SessionCache::new(SELFTEST_CTX)?;
        let mut off = 0;
        while off < p.len() {
            let end = (off + PREFILL_CHUNK).min(p.len());
            model.forward_chunk(&mut ws, &mut cache, i, &p[off..end], end == p.len(), false)?;
            off = end;
        }
        ref_logits.push(logits_to_host(&ws)?);
        let first = model.sample_next_token(&mut ws, 0.0, 1.0)?;
        ref_tokens.push(greedy_continue(model, &mut ws, &mut cache, i, first)?);
    }

    // B) Batched (slots n..2n, distinct from A because decode graphs are captured per slot)
    let mut caches: Vec<SessionCache> = (0..n).map(|_| SessionCache::new(SELFTEST_CTX)).collect::<Result<_>>()?;
    let mut offs = vec![0usize; n];
    let mut bat_logits: Vec<Option<Vec<f32>>> = vec![None; n];
    let mut bat_first: Vec<Option<i32>> = vec![None; n];
    let mut steps = 0;
    while offs.iter().zip(&prompts).any(|(o, p)| *o < p.len()) {
        steps += 1;
        // Round-robin a small budget over all unfinished sequences
        let mut plan = Vec::new();
        let mut budget = BATCH_BUDGET;
        for i in 0..n {
            if offs[i] < prompts[i].len() && budget > 0 {
                let end = (offs[i] + budget.min(BATCH_BUDGET / 2)).min(prompts[i].len());
                budget -= end - offs[i];
                plan.push((i, offs[i], end));
            }
        }
        {
            let mut refs: Vec<&mut SessionCache> = Vec::new();
            let mut rest: &mut [SessionCache] = &mut caches;
            let mut base = 0;
            for &(i, _, _) in &plan {
                let (_, tail) = std::mem::take(&mut rest).split_at_mut(i - base);
                let (one, tail2) = tail.split_at_mut(1);
                refs.push(&mut one[0]);
                rest = tail2;
                base = i + 1;
            }
            let chunks: Vec<&[i32]> = plan.iter().map(|&(i, o, e)| &prompts[i][o..e]).collect();
            let need: Vec<bool> = plan.iter().map(|&(i, _, e)| e == prompts[i].len()).collect();
            model.forward_prefill_batch(&mut ws, &mut refs, &chunks, &need)?;
        }
        let mut row = 0;
        for &(i, _, e) in &plan {
            offs[i] = e;
            if e == prompts[i].len() {
                bat_first[i] = Some(model.sample_logits_row(&mut ws, row, 0.0, 1.0)?);
                bat_logits[i] = Some(logits_to_host(&ws)?); // sample_logits_row copied the row into ws.logits
                row += 1;
            }
        }
    }
    info!("selftest: batched prefill finished in {} packed steps (budget {} tokens)", steps, BATCH_BUDGET);

    let mut failed = false;
    for i in 0..n {
        let bl = bat_logits[i].as_ref().unwrap();
        let rl = &ref_logits[i];
        let cos = cosine_similarity(rl, bl);
        let max_diff = rl.iter().zip(bl).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let toks = greedy_continue(model, &mut ws, &mut caches[i], n + i, bat_first[i].unwrap())?;
        let matching = toks.iter().zip(&ref_tokens[i]).take_while(|(a, b)| a == b).count();
        let first_ok = toks[0] == ref_tokens[i][0];
        // Rank of batched first token in reference logits (0 = exact top-1 match)
        let ref_bat_logit = rl[toks[0] as usize];
        let ref_rank = rl.iter().filter(|&&v| v > ref_bat_logit).count();
        info!(
            "selftest seq={} len={} first_token {} (ref={} batched={} ref_rank={}) | cosine={:.6} max|diff|={:.4} | greedy match {}/{}",
            i, prompts[i].len(), if first_ok { "OK" } else { "MISMATCH" },
            ref_tokens[i][0], toks[0], ref_rank, cos, max_diff, matching, toks.len()
        );
        let tok_ok = if prompts[i].len() == 1 { ref_rank < 5 } else { first_ok };
        if !tok_ok || cos < min_cosine {
            failed = true;
        }
    }
    if failed {
        bail!("selftest-prefill FAILED: batched prefill diverges from sequential prefill");
    }
    info!("selftest-prefill PASSED");
    Ok(())
}
