//! `--selftest-prefill`: checks that batched (varlen) prefill matches sequential prefill.
//!
//! Runs a few synthetic prompts twice on the real model:
//!   A) one sequence at a time with `forward_chunk` (the reference path), and
//!   B) packed together with `forward_prefill_batch`, in several steps with a small token
//!      budget so chunks of different sequences are mixed and split mid-prompt.
//! Then compares first-token logits and greedy continuations.
//!
//! FP4 GEMMs may pick different algorithms for different row counts, so tiny logit
//! differences are expected; the first greedy token and most continuation tokens should match.

use anyhow::{bail, Result};
use tracing::info;

use crate::model::{Qwen4Model, SessionCache, Workspace, PREFILL_CHUNK, VOCAB_SIZE};

const SELFTEST_CTX: usize = 8192;
const DECODE_STEPS: usize = 16;
const BATCH_BUDGET: usize = 700;

fn synthetic_prompt(seed: u64, len: usize) -> Vec<i32> {
    // Deterministic LCG over ordinary (non-special) token ids
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            1000 + ((x >> 33) % 100_000) as i32
        })
        .collect()
}

fn logits_to_host(ws: &Workspace) -> Result<Vec<f32>> {
    let mut v = vec![0f32; VOCAB_SIZE];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, VOCAB_SIZE * 4) };
    ws.logits.copy_to_host(b)?;
    Ok(v)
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

pub fn run(model: &Qwen4Model) -> Result<()> {
    crate::cuda::init_device(0)?;
    let lens = [1500usize, 37, 300, 1];
    let prompts: Vec<Vec<i32>> = lens.iter().enumerate().map(|(i, &l)| synthetic_prompt(i as u64 + 1, l)).collect();
    let n = prompts.len();
    let mut ws = Workspace::new(2 * PREFILL_CHUNK)?;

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
        let max_abs = rl.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        let max_diff = rl.iter().zip(bl).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let toks = greedy_continue(model, &mut ws, &mut caches[i], n + i, bat_first[i].unwrap())?;
        let matching = toks.iter().zip(&ref_tokens[i]).take_while(|(a, b)| a == b).count();
        let first_ok = toks[0] == ref_tokens[i][0];
        info!(
            "selftest seq={} len={} first_token {} (ref={} batched={}) | logits max|diff|={:.4} (rel {:.2e}) | greedy match {}/{}",
            i, prompts[i].len(), if first_ok { "OK" } else { "MISMATCH" },
            ref_tokens[i][0], toks[0], max_diff, max_diff / max_abs, matching, toks.len()
        );
        if !first_ok || max_diff / max_abs > 0.05 {
            failed = true;
        }
    }
    if failed {
        bail!("selftest-prefill FAILED: batched prefill diverges from sequential prefill");
    }
    info!("selftest-prefill PASSED");
    Ok(())
}
