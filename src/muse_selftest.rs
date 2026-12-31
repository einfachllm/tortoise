//! Muse golden-reference self test: runs prompts from `tools/muse_golden.py` dumps through the
//! engine and writes the engine's per-layer hidden states / logits to a safetensors file
//! for `tools/muse_compare.py`.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

use crate::arch::muse::{MuseModel, MUSE_MAX_LOGIT_ROWS};
use crate::cuda::CublasHandle;

pub struct StTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn read_safetensors(path: &Path) -> Result<BTreeMap<String, StTensor>> {
    let raw = std::fs::read(path).with_context(|| format!("read {:?}", path))?;
    let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&raw[8..8 + hlen])?;
    let mut out = BTreeMap::new();
    for (k, v) in header.as_object().context("bad header")? {
        if k == "__metadata__" {
            continue;
        }
        let off = v["data_offsets"].as_array().context("offsets")?;
        let (s, e) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
        out.insert(
            k.clone(),
            StTensor {
                dtype: v["dtype"].as_str().unwrap_or("").to_string(),
                shape: v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
                data: raw[8 + hlen + s..8 + hlen + e].to_vec(),
            },
        );
    }
    Ok(out)
}

pub fn write_safetensors_f32(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, shape, data) in tensors {
        let n = data.len() * 4;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + n]}),
        );
        off += n;
    }
    let mut hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while hbytes.len() % 8 != 0 {
        hbytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hbytes.len() + off);
    out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hbytes);
    for (_, _, data) in tensors {
        for v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn bf16_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
}

/// `golden`: safetensors from tools/muse_golden.py. `out`: where to write the engine dump.
pub fn run(model: &mut MuseModel, golden: &Path, out: &Path, chunk: usize) -> Result<()> {
    let g = read_safetensors(golden)?;
    let ids_t = g.get("input_ids").context("golden: input_ids missing")?;
    if ids_t.dtype != "I64" {
        bail!("golden input_ids dtype {}", ids_t.dtype);
    }
    let ids: Vec<i32> = ids_t.data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32).collect();
    let n = ids.len();
    let save_last = g.get("logits").map(|t| t.shape[0]).unwrap_or(n.min(MUSE_MAX_LOGIT_ROWS)).min(MUSE_MAX_LOGIT_ROWS);
    let c = model.cfg.clone();
    let h = c.hidden;
    let dump_layers = n <= 64;
    if dump_layers {
        model.tap_layers = (0..c.n_layers).collect();
    }
    let cublas = CublasHandle::new()?;
    let mut cache = model.alloc_cache((n + 64).max(4096))?;
    let ws = model.alloc_workspace(chunk.max(16), model.tap_layers.len())?;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();

    // 1. chunked prefill of the whole prompt
    let t0 = std::time::Instant::now();
    let mut off = 0;
    while off < n {
        let end = (off + chunk).min(n);
        let last = end == n;
        model.forward(&cublas, &mut cache, &ws, &ids[off..end], if last { save_last.min(end - off) } else { 0 })?;
        if last && dump_layers && off == 0 {
            let mut taps = vec![0u8; n * c.n_layers * h * 2];
            crate::cuda::sync()?;
            ws.taps.copy_to_host(&mut taps)?;
            let tf = bf16_to_f32(&taps);
            for l in 0..c.n_layers {
                let mut v = Vec::with_capacity(n * h);
                for t in 0..n {
                    let base = (t * c.n_layers + l) * h;
                    v.extend_from_slice(&tf[base..base + h]);
                }
                tensors.push((format!("hidden.{}", l), vec![n, h], v));
            }
        }
        off = end;
    }
    crate::cuda::sync()?;
    let rows = save_last.min(n - (n - 1) / chunk * chunk);
    let mut logits = vec![0f32; rows * c.vocab];
    ws.logits.copy_to_host_slice(&mut logits)?;
    println!("prefill {} tokens (chunk {}) in {:.3}s; logits rows {}", n, chunk, t0.elapsed().as_secs_f32(), rows);
    tensors.push(("logits".to_string(), vec![rows, c.vocab], logits.clone()));
    let last = &logits[(rows - 1) * c.vocab..rows * c.vocab];
    let mut idx: Vec<usize> = (0..c.vocab).collect();
    idx.sort_by(|&a, &b| last[b].partial_cmp(&last[a]).unwrap());
    println!("engine top-5 next tokens: {:?}", idx[..5].iter().map(|&i| (i, last[i])).collect::<Vec<_>>());

    // 2. incremental decode: prefill n-4, then 4 single-token steps; compare last-token logits
    if n > 8 {
        model.tap_layers.clear();
        cache.seq_len = 0;
        model.forward(&cublas, &mut cache, &ws, &ids[..n.min(chunk) - 4], 0)?;
        let mut pos = n.min(chunk) - 4;
        if n > chunk {
            // feed the remainder in chunk-sized pieces up to n-4
            while pos < n - 4 {
                let end = (pos + chunk).min(n - 4);
                model.forward(&cublas, &mut cache, &ws, &ids[pos..end], 0)?;
                pos = end;
            }
        }
        let mut decode_logits = Vec::new();
        for i in pos..n {
            model.forward(&cublas, &mut cache, &ws, &ids[i..i + 1], 1)?;
            crate::cuda::sync()?;
            let mut l = vec![0f32; c.vocab];
            ws.logits.copy_to_host_slice(&mut l)?;
            decode_logits.extend_from_slice(&l);
        }
        let k = n - pos;
        tensors.push(("logits_decode".to_string(), vec![k, c.vocab], decode_logits));
        // verify-style: same 4 tokens as one T=4 forward
        cache.seq_len = pos;
        model.forward(&cublas, &mut cache, &ws, &ids[pos..n], k)?;
        crate::cuda::sync()?;
        let mut l = vec![0f32; k * c.vocab];
        ws.logits.copy_to_host_slice(&mut l)?;
        tensors.push(("logits_verify".to_string(), vec![k, c.vocab], l));
    }
    write_safetensors_f32(out, &tensors)?;
    println!("wrote {:?}", out);
    Ok(())
}

/// Decode / verify step timing at a given context length (greedy, no drafter).
pub fn bench(model: &mut MuseModel, ctx: usize, steps: usize) -> Result<()> {
    let cublas = CublasHandle::new()?;
    let mut cache = model.alloc_cache(ctx + steps + 4096)?;
    let mut ws = model.alloc_workspace(2048, model.tap_layers.len())?;
    let prompt: Vec<i32> = (0..ctx).map(|i| 1000 + (i as i32 * 7919) % 50000).collect();
    let t0 = std::time::Instant::now();
    let mut off = 0;
    while off < ctx {
        let end = (off + 2048).min(ctx);
        model.forward(&cublas, &mut cache, &ws, &prompt[off..end], if end == ctx { 1 } else { 0 })?;
        off = end;
    }
    crate::cuda::sync()?;
    let pf = t0.elapsed().as_secs_f64();
    println!("prefill {} tokens: {:.3}s ({:.0} tok/s)", ctx, pf, ctx as f64 / pf);
    let mut tok = model.argmax_rows(&ws, 1)?[0];
    let t1 = std::time::Instant::now();
    for _ in 0..steps {
        model.forward_graphed(&cublas, &mut cache, &mut ws, &[tok], 1)?;
        tok = model.argmax_rows(&ws, 1)?[0];
    }
    let dt = t1.elapsed().as_secs_f64();
    println!("decode T=1: {:.2} ms/step ({:.1} tok/s)", dt * 1e3 / steps as f64, steps as f64 / dt);
    for &t in &[2usize, 4, 8, 12, 16, 24, 32, 48, 64] {
        let base = cache.seq_len;
        let ids = vec![tok; t];
        let n = 10;
        let t2 = std::time::Instant::now();
        for _ in 0..n {
            cache.seq_len = base;
            model.forward_graphed(&cublas, &mut cache, &mut ws, &ids, t)?;
            let _ = model.argmax_rows(&ws, t)?;
        }
        let dt = t2.elapsed().as_secs_f64() / n as f64;
        println!("verify T={:2}: {:.2} ms/step", t, dt * 1e3);
        cache.seq_len = base;
    }
    Ok(())
}

/// Greedy speculative decoding benchmark with the DFlash2 drafter.
/// `prompt_ids`: rendered chat prompt. Returns (tokens, seconds, steps).
pub fn spec_generate(
    model: &mut MuseModel,
    drafter: &crate::muse_dflash::MuseDrafter,
    cublas: &CublasHandle,
    cache: &mut crate::arch::muse::MuseCache,
    ws: &mut crate::arch::muse::MuseWorkspace,
    dc: &mut crate::muse_dflash::DraftCache,
    dws: &mut crate::muse_dflash::DraftWs,
    prompt_ids: &[i32],
    max_new: usize,
    blk: usize,
) -> Result<(Vec<i32>, f64, usize, f64)> {
    model.tap_layers = drafter.cfg.taps.clone();
    cache.seq_len = 0;
    dc.ctx_len = 0;
    let n = prompt_ids.len();
    let tp = std::time::Instant::now();
    let mut off = 0;
    while off < n {
        let end = (off + ws.max_t).min(n);
        model.forward(cublas, cache, ws, &prompt_ids[off..end], if end == n { 1 } else { 0 })?;
        if end + drafter.cfg.window > n {
            drafter.ingest(cublas, dws, dc, ws.taps.as_ptr(), end - off, off)?;
        } else {
            dc.ctx_len = end;
        }
        off = end;
    }
    let mut anchor = model.argmax_rows(ws, 1)?[0];
    crate::cuda::sync()?;
    let prefill_s = tp.elapsed().as_secs_f64();
    let mut out = vec![anchor];
    let t0 = std::time::Instant::now();
    let mut steps = 0usize;
    let eos = model.cfg.eos.clone();
    let mut step_ms: Vec<f64> = Vec::new();
    let (mut d_s, mut v_s, mut i_s) = (0.0f64, 0.0f64, 0.0f64);
    while out.len() < max_new && !eos.contains(&anchor) {
        let anchor_pos = cache.seq_len;
        let ts = std::time::Instant::now();
        let (t, draft_on_dev) = if blk >= 2 {
            drafter.draft_to_device(cublas, model, dws, &[(&*dc, anchor, anchor_pos)], blk, Some(&ws.ids))?;
            (blk, true)
        } else {
            (1, false)
        };
        let td = ts.elapsed().as_secs_f64();
        if draft_on_dev {
            model.forward_graphed_device_ids(cublas, cache, ws, t, t)?;
        } else {
            model.forward_graphed(cublas, cache, ws, &[anchor], 1)?;
        }
        let verified = model.argmax_rows(ws, t)?;
        let draft = if draft_on_dev {
            crate::muse_dflash::MuseDrafter::read_drafted_ids(dws, t)?
        } else {
            vec![anchor]
        };
        let tv = ts.elapsed().as_secs_f64();
        let mut k = 0;
        while k + 1 < t && verified[k] == draft[k + 1] {
            k += 1;
        }
        let n_accept = k + 1;
        cache.seq_len = anchor_pos + n_accept;
        if blk >= 2 {
            drafter.ingest(cublas, dws, dc, ws.taps.as_ptr(), n_accept, anchor_pos)?;
            crate::cuda::sync()?;
        }
        let te = ts.elapsed().as_secs_f64();
        d_s += td; v_s += tv - td; i_s += te - tv;
        step_ms.push(te * 1e3);
        for i in 1..=k {
            out.push(draft[i]);
        }
        anchor = verified[k];
        out.push(anchor);
        steps += 1;
        if out[out.len() - n_accept..].iter().any(|x| eos.contains(x)) {
            break;
        }
    }
    crate::cuda::sync()?;
    if steps > 0 {
        step_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = steps as f64;
        println!("   step ms: median {:.1} p90 {:.1} | avg draft {:.1} verify {:.1} ingest {:.1}",
            step_ms[steps / 2], step_ms[steps * 9 / 10], d_s * 1e3 / n, v_s * 1e3 / n, i_s * 1e3 / n);
    }
    Ok((out, t0.elapsed().as_secs_f64(), steps, prefill_s))
}

pub fn spec_bench(model: &mut MuseModel, draft_dir: &Path, prompts_file: &Path, max_new: usize) -> Result<()> {
    let drafter = crate::muse_dflash::MuseDrafter::load(draft_dir, model)?;
    let cublas = CublasHandle::new()?;
    let mut cache = model.alloc_cache(32768)?;
    let mut ws = model.alloc_workspace(2048, drafter.cfg.taps.len())?;
    let mut dc = drafter.alloc_cache()?;
    let mut dws = drafter.alloc_ws(2048)?;
    let tok = crate::muse_tokenizer::MuseTokenizer::load(&std::env::var("MUSE_TOK_DIR").map(std::path::PathBuf::from).unwrap_or_else(|_| std::path::PathBuf::from(".")))
        .ok();
    let blk: usize = std::env::var("MUSE_BLK").ok().and_then(|s| s.parse().ok()).unwrap_or(drafter.cfg.block);
    let text = std::fs::read_to_string(prompts_file)?;
    let mut tot_tok = 0usize;
    let mut tot_s = 0.0;
    for (pi, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let ids: Vec<i32> = line.split(',').map(|x| x.trim().parse::<i32>().unwrap()).collect();
        // warm-up graphs on first prompt
        if pi == 0 {
            let _ = spec_generate(model, &drafter, &cublas, &mut cache, &mut ws, &mut dc, &mut dws, &ids, 40, blk)?;
        }
        let (out, s, steps, pf) = spec_generate(model, &drafter, &cublas, &mut cache, &mut ws, &mut dc, &mut dws, &ids, max_new, blk)?;
        let gen = out.len();
        tot_tok += gen;
        tot_s += s;
        println!(
            "prompt {} ({} tok, prefill {:.2}s): {} tokens in {:.2}s = {:.1} tok/s, {} steps, {:.2} tok/step",
            pi, ids.len(), pf, gen, s, gen as f64 / s, steps, gen as f64 / steps.max(1) as f64
        );
        if let Some(ref t) = tok {
            let txt = t.decode(&out);
            println!("   >> {}", txt.chars().take(300).collect::<String>().replace('\n', "\\n"));
        }
    }
    println!("TOTAL: {:.1} tok/s", tot_tok as f64 / tot_s);
    Ok(())
}

/// Compare `encode_with_special` with HF token ids. File: JSON lines {"text": ..., "ids": [...]}.
pub fn tokenizer_test(tok: &crate::muse_tokenizer::MuseTokenizer, file: &Path) -> Result<()> {
    let text = std::fs::read_to_string(file)?;
    let (mut ok, mut bad) = (0, 0);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        let s = v["text"].as_str().unwrap_or("");
        let want: Vec<i32> = v["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
        let got = tok.encode_with_special(s);
        let rt = tok.decode(&got);
        if got == want {
            ok += 1;
        } else {
            bad += 1;
            let i = got.iter().zip(want.iter()).take_while(|(a, b)| a == b).count();
            println!("MISMATCH at {} (len got {} want {}): got {:?} want {:?} | {:?}", i, got.len(), want.len(),
                &got[i..(i + 5).min(got.len())], &want[i..(i + 5).min(want.len())], s.chars().take(80).collect::<String>());
        }
        if !v["render"].is_null() {
            // chat template check: {"messages":..., "tools":..., "effort":..., "date":..., "render": "..."}
        }
        let _ = rt;
    }
    println!("tokenizer: {} ok, {} mismatched", ok, bad);
    Ok(())
}

/// Compare `render_chat` with HF `apply_chat_template` text. File: JSON lines {"messages", "tools", "effort", "date", "text"}.
pub fn template_test(file: &Path) -> Result<()> {
    let text = std::fs::read_to_string(file)?;
    let (mut ok, mut bad) = (0, 0);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        let msgs = v["messages"].as_array().cloned().unwrap_or_default();
        let tools = v["tools"].as_array().cloned().unwrap_or_default();
        let got = crate::muse_api::render_chat(&msgs, &tools, v["effort"].as_str().unwrap_or("xhigh"), v["date"].as_str(), v.get("response_format"), true)?;
        let want = v["text"].as_str().unwrap_or("");
        if got == want {
            ok += 1;
        } else {
            bad += 1;
            let i = got.chars().zip(want.chars()).take_while(|(a, b)| a == b).count();
            let g: String = got.chars().skip(i.saturating_sub(40)).take(120).collect();
            let w: String = want.chars().skip(i.saturating_sub(40)).take(120).collect();
            println!("TEMPLATE MISMATCH at char {}:\n got: {:?}\nwant: {:?}", i, g, w);
        }
    }
    println!("template: {} ok, {} mismatched", ok, bad);
    Ok(())
}

/// Mixed prefill + verify pass test (`MUSE_MIXED_TEST=<chunk>,<B>,<blk>`): compares
/// [`MuseModel::forward_mixed`] against a separate prompt-chunk `forward` plus
/// `forward_batched_verify_graphed` on identical caches, then times both variants.
pub fn mixed_test(model: &mut MuseModel, chunk: usize, b: usize, blk: usize) -> Result<()> {
    if b == 0 || blk == 0 || b * blk > crate::arch::muse::MUSE_MAX_BATCH {
        bail!("mixed_test: need 1 <= B*blk <= {}", crate::arch::muse::MUSE_MAX_BATCH);
    }
    if chunk < 2 || chunk + b * blk > 2048 {
        bail!("mixed_test: need chunk >= 2 and chunk + B*blk <= 2048 (got {} + {})", chunk, b * blk);
    }
    let cublas = CublasHandle::new()?;
    let mut ws = model.alloc_workspace(2048, model.tap_layers.len())?;
    let vocab = model.cfg.vocab;
    let ctx = 16384;
    let mut seed = 0x2545F491u64;
    let mut rnd = |n: usize| -> Vec<i32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                1000 + (seed % 100_000) as i32
            })
            .collect()
    };
    let prefill = |cache: &mut crate::arch::muse::MuseCache, ws: &crate::arch::muse::MuseWorkspace, ids: &[i32]| -> Result<()> {
        let mut off = 0;
        while off < ids.len() {
            let end = (off + 2048).min(ids.len());
            model.forward(&cublas, cache, ws, &ids[off..end], 0)?;
            off = end;
        }
        Ok(())
    };

    // Identical history for the prefilling slot (A) and the decoding slots (B_i), twice.
    let hist_a = rnd(3000);
    let hist_b: Vec<Vec<i32>> = (0..b).map(|i| rnd(700 + 450 * i)).collect();
    let chunk_ids = rnd(chunk);
    let v_ids = rnd(b * blk);
    let mut a = model.alloc_cache(ctx)?;
    let mut a_ref = model.alloc_cache(ctx)?;
    prefill(&mut a, &ws, &hist_a)?;
    prefill(&mut a_ref, &ws, &hist_a)?;
    let mut bs: Vec<_> = (0..b).map(|_| model.alloc_cache(ctx)).collect::<Result<_>>()?;
    let mut bs_ref: Vec<_> = (0..b).map(|_| model.alloc_cache(ctx)).collect::<Result<_>>()?;
    for i in 0..b {
        prefill(&mut bs[i], &ws, &hist_b[i])?;
        prefill(&mut bs_ref[i], &ws, &hist_b[i])?;
    }
    let rows = |ws: &crate::arch::muse::MuseWorkspace, n: usize| -> Result<Vec<f32>> {
        crate::cuda::sync()?;
        let mut out = vec![0f32; n * vocab];
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * vocab * 4) };
        ws.logits.copy_to_host_offset(0, bytes)?;
        Ok(out)
    };
    let argmax = |r: &[f32]| r.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map(|(i, _)| i).unwrap();
    let cmp = |name: &str, x: &[f32], y: &[f32], n: usize| {
        let mut agree = 0;
        let mut max_d = 0f32;
        for r in 0..n {
            let (xr, yr) = (&x[r * vocab..(r + 1) * vocab], &y[r * vocab..(r + 1) * vocab]);
            if argmax(xr) == argmax(yr) {
                agree += 1;
            }
            for (p, q) in xr.iter().zip(yr) {
                max_d = max_d.max((p - q).abs());
            }
        }
        println!("{:<28} argmax agree {:>2}/{:<2}  max |dlogit| {:.4}", name, agree, n, max_d);
    };

    // Reference: separate prompt-chunk pass, then batched verify.
    model.forward(&cublas, &mut a_ref, &ws, &chunk_ids, 1)?;
    let ref_pf = rows(&ws, 1)?;
    {
        let mut refs: Vec<&mut _> = bs_ref.iter_mut().collect();
        model.forward_batched_verify_graphed(&cublas, &mut refs, &mut ws, &v_ids, b, blk)?;
    }
    let ref_v = rows(&ws, b * blk)?;

    // Mixed.
    {
        let mut refs: Vec<&mut _> = bs.iter_mut().collect();
        model.forward_mixed(&cublas, &mut a, &chunk_ids, true, &mut refs, &mut ws, &v_ids, b, blk)?;
    }
    let mix = rows(&ws, 1 + b * blk)?;
    println!("mixed test: chunk={} B={} blk={} (history A={}, B={:?})", chunk, b, blk, hist_a.len(), hist_b.iter().map(|h| h.len()).collect::<Vec<_>>());
    cmp("prompt chunk last row", &mix[..vocab], &ref_pf, 1);
    cmp("verify rows (vs W4A16)", &mix[vocab..], &ref_v, b * blk);

    // Baseline 1: same prompt chunk computed as two half chunks (only GEMM shape / order changes).
    {
        let mut a2 = model.alloc_cache(ctx)?;
        prefill(&mut a2, &ws, &hist_a)?;
        let h = chunk / 2;
        model.forward(&cublas, &mut a2, &ws, &chunk_ids[..h], 0)?;
        model.forward(&cublas, &mut a2, &ws, &chunk_ids[h..], 1)?;
        let split = rows(&ws, 1)?;
        cmp("baseline: chunk as 2 halves", &split, &ref_pf, 1);
    }
    // Isolation: the same verify rows next to a different, short prompt chunk must not change.
    {
        let pos: Vec<usize> = bs.iter().map(|c| c.seq_len - blk).collect();
        for (c, &p) in bs.iter_mut().zip(&pos) {
            c.seq_len = p;
        }
        let mut a3 = model.alloc_cache(ctx)?;
        prefill(&mut a3, &ws, &rnd(500))?;
        let other = rnd(40);
        let mut refs: Vec<&mut _> = bs.iter_mut().collect();
        model.forward_mixed(&cublas, &mut a3, &other, false, &mut refs, &mut ws, &v_ids, b, blk)?;
        drop(refs);
        let iso = rows(&ws, b * blk)?;
        cmp("verify rows, other chunk", &iso, &mix[vocab..], b * blk);
    }

    // Follow-up passes read the K/V the mixed pass wrote.
    let next_a = rnd(16);
    let next_v = rnd(b * blk);
    model.forward(&cublas, &mut a, &ws, &next_a, 16)?;
    let fa = rows(&ws, 16)?;
    model.forward(&cublas, &mut a_ref, &ws, &next_a, 16)?;
    let fa_ref = rows(&ws, 16)?;
    cmp("next 16 tokens of A (K/V)", &fa, &fa_ref, 16);
    {
        let mut refs: Vec<&mut _> = bs.iter_mut().collect();
        model.forward_batched_verify_graphed(&cublas, &mut refs, &mut ws, &next_v, b, blk)?;
    }
    let fb = rows(&ws, b * blk)?;
    {
        let mut refs: Vec<&mut _> = bs_ref.iter_mut().collect();
        model.forward_batched_verify_graphed(&cublas, &mut refs, &mut ws, &next_v, b, blk)?;
    }
    let fb_ref = rows(&ws, b * blk)?;
    cmp("next verify of B_i (K/V)", &fb, &fb_ref, b * blk);

    // Timing (positions are rewound, so the values are no longer meaningful).
    let n = 10;
    let (pa, pb): (usize, Vec<usize>) = (a.seq_len, bs.iter().map(|c| c.seq_len).collect());
    let t0 = std::time::Instant::now();
    for _ in 0..n {
        a.seq_len = pa;
        for (c, &p) in bs.iter_mut().zip(&pb) {
            c.seq_len = p;
        }
        model.forward(&cublas, &mut a, &ws, &chunk_ids, 1)?;
        let mut refs: Vec<&mut _> = bs.iter_mut().collect();
        model.forward_batched_verify_graphed(&cublas, &mut refs, &mut ws, &v_ids, b, blk)?;
    }
    crate::cuda::sync()?;
    let t_sep = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
    let t1 = std::time::Instant::now();
    for _ in 0..n {
        a.seq_len = pa;
        for (c, &p) in bs.iter_mut().zip(&pb) {
            c.seq_len = p;
        }
        let mut refs: Vec<&mut _> = bs.iter_mut().collect();
        model.forward_mixed(&cublas, &mut a, &chunk_ids, true, &mut refs, &mut ws, &v_ids, b, blk)?;
    }
    crate::cuda::sync()?;
    let t_mix = t1.elapsed().as_secs_f64() * 1e3 / n as f64;
    println!("time: separate {:.1} ms  mixed {:.1} ms  ({:+.1}%)", t_sep, t_mix, (t_mix / t_sep - 1.0) * 100.0);
    Ok(())
}

/// Numerical check of token-tree verification (`MUSE_TREE_TEST=1`): a pure chain must match the
/// ordinary verify pass (bit for bit inside the window), every row of random trees must match a plain forward of its own
/// path, and the cache must be usable after committing a path. At `p0 = 100` (inside SWA-2048) and
/// `p0 = 2500` (past the window).
pub fn tree_test(model: &mut MuseModel) -> Result<()> {
    let cublas = CublasHandle::new()?;
    let mut ws = model.alloc_workspace(2048, model.tap_layers.len())?;
    let vocab = model.cfg.vocab;
    let ctx = 8192;
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = |n: usize| -> Vec<i32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                1000 + (seed % 100_000) as i32
            })
            .collect()
    };
    let rows = |ws: &crate::arch::muse::MuseWorkspace, n: usize| -> Result<Vec<f32>> {
        crate::cuda::sync()?;
        let mut out = vec![0f32; n * vocab];
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * vocab * 4) };
        ws.logits.copy_to_host_offset(0, bytes)?;
        Ok(out)
    };
    let row_metrics = |a: &[f32], b: &[f32]| -> (bool, f32, f64) {
        let mut max_d = 0.0f32;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let (mut ia, mut va) = (0usize, f32::NEG_INFINITY);
        let (mut ib, mut vb) = (0usize, f32::NEG_INFINITY);
        for i in 0..a.len() {
            let (x, y) = (a[i], b[i]);
            max_d = max_d.max((x - y).abs());
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            if x > va { va = x; ia = i; }
            if y > vb { vb = y; ib = i; }
        }
        (ia == ib, max_d, dot / (na.sqrt() * nb.sqrt() + 1e-12))
    };

    for (p0, total_t) in [(100usize, 16usize), (2500, 16), (100, 24), (2500, 24)] {
        let hist = rnd(p0);
        let ids = rnd(total_t);
        let next_tok = rnd(1)[0];
        let mut c_tree = model.alloc_cache(ctx)?;
        let mut c_ref = model.alloc_cache(ctx)?;
        for off in (0..p0).step_by(2048) {
            let end = (off + 2048).min(p0);
            model.forward(&cublas, &mut c_tree, &ws, &hist[off..end], 0)?;
            model.forward(&cublas, &mut c_ref, &ws, &hist[off..end], 0)?;
        }

        // 1. A chain-shaped tree against the ordinary verify pass
        let depth: Vec<i32> = (0..total_t as i32).collect();
        let seen: Vec<u32> = (0..total_t).map(|r| u32::MAX >> (31 - r)).collect();
        model.forward_tree(&cublas, &mut c_tree, &mut ws, &ids, &depth, &seen)?;
        let a = rows(&ws, total_t)?;
        model.forward_graphed(&cublas, &mut c_ref, &mut ws, &ids, total_t)?;
        let b = rows(&ws, total_t)?;
        let chain_same = a == b;
        let chain_cos = (0..total_t).map(|r| row_metrics(&a[r * vocab..(r + 1) * vocab], &b[r * vocab..(r + 1) * vocab]).2).fold(1.0f64, f64::min);
        // Past the window the tree's key blocks start at another offset, so sums round differently.
        let chain_ok = if p0 + total_t <= model.cfg.window { chain_same } else { chain_cos >= 0.9995 };

        // 2. A random tree against a plain forward of each row's path
        let mut parent = vec![0usize; total_t];
        let (mut depth, mut seen) = (vec![0i32; total_t], vec![1u32; total_t]);
        for r in 1..total_t {
            // half of the rows extend the previous one, the rest branch off anywhere
            parent[r] = if r % 2 == 1 { r - 1 } else { rnd(1)[0] as usize % r };
            depth[r] = depth[parent[r]] + 1;
            seen[r] = seen[parent[r]] | 1 << r;
        }
        c_tree.seq_len = p0;
        model.forward_tree(&cublas, &mut c_tree, &mut ws, &ids, &depth, &seen)?;
        let tree_logits = rows(&ws, total_t)?;
        let (mut agree, mut min_cos) = (0usize, 1.0f64);
        let (mut closer, mut err_right, mut err_wrong) = (0usize, 0.0f64, 0.0f64);
        for r in 0..total_t {
            let mut path: Vec<i32> = (0..=r).filter(|&i| seen[r] >> i & 1 == 1).map(|i| ids[i]).collect();
            let row = &tree_logits[r * vocab..(r + 1) * vocab];
            c_ref.seq_len = p0;
            model.forward(&cublas, &mut c_ref, &ws, &path, 1)?;
            let (ok, _, cos) = row_metrics(row, &rows(&ws, 1)?);
            agree += ok as usize;
            min_cos = min_cos.min(cos);
            if r == 0 {
                continue;
            }
            // Negative control: the same path with its parent token missing. How much that moves a
            // row varies a lot, so errors are judged against it instead of a fixed tolerance alone.
            path.remove(path.len() - 2);
            c_ref.seq_len = p0;
            model.forward(&cublas, &mut c_ref, &ws, &path, 1)?;
            let (_, _, cos_wrong) = row_metrics(row, &rows(&ws, 1)?);
            closer += (cos_wrong < cos) as usize;
            err_right += 1.0 - cos;
            err_wrong += 1.0 - cos_wrong;
        }

        // 3. Commit the last row's path and continue from it
        let path: Vec<usize> = (0..total_t).filter(|&i| seen[total_t - 1] >> i & 1 == 1).collect();
        for (d, &r) in path.iter().enumerate().filter(|&(d, &r)| d != r) {
            model.copy_kv_slot_all_layers(&mut c_tree, p0 + r, p0 + d)?;
        }
        c_tree.seq_len = p0 + path.len();
        model.forward(&cublas, &mut c_tree, &ws, &[next_tok], 1)?;
        let tree_next = rows(&ws, 1)?;
        let mut seq: Vec<i32> = path.iter().map(|&r| ids[r]).collect();
        seq.push(next_tok);
        c_ref.seq_len = p0;
        model.forward(&cublas, &mut c_ref, &ws, &seq, 1)?;
        let (next_ok, _, next_cos) = row_metrics(&tree_next, &rows(&ws, 1)?);

        println!(
            "tree_test p0={:4} T={}: chain identical={} cos={:.6} | tree argmax={}/{} min_cos={:.6} closer_than_wrong={}/{} err_ratio={:.4} | after commit ({} moved) argmax={} cos={:.6}",
            p0, total_t, chain_same, chain_cos, agree, total_t, min_cos, closer, total_t - 1, err_right / err_wrong,
            path.iter().enumerate().filter(|&(d, &r)| d != r).count(), next_ok, next_cos
        );
        // Row-count and key-order rounding alone moves plain chain rows to ~0.9998 as well.
        if !chain_ok || min_cos < 0.9995 || closer + 1 < total_t || err_right > 0.05 * err_wrong || next_cos < 0.9995 {
            bail!("tree_test failed numerical equivalence at p0={}", p0);
        }
    }
    Ok(())
}
