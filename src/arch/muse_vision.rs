//! Muse-Glimmer vision encoder: ViT-G/14 (50 layers, 1536 wide), 2x2 patch merge, adapter and
//! projection into the text model. Follows `modeling_muse_glimmer.py` / `image_processing_muse_glimmer.py`.

use anyhow::{bail, Result};
use half::bf16;
use std::ffi::c_void;
use tracing::info;

use crate::cuda::*;
use crate::safetensors::ShardedSafeTensors;

unsafe extern "C" {
    fn launch_muse_vit_dequant(w: *const u8, sc: *const u8, scale2: f32, mxfp8: i32, out: *mut c_void, total: i64);
    fn launch_muse_vit_pos_embed(x: *mut c_void, table: *const c_void, idx: *const i32, wt: *const f32, n: i32, d: i32);
    fn launch_muse_vit_layernorm(x: *const f32, w: *const c_void, b: *const c_void, out: *mut c_void, n: i32, d: i32, eps: f32);
    fn launch_muse_vit_residual(x: *mut f32, delta: *const c_void, bias: *const c_void, n: i32, d: i32, keep: i32);
    fn launch_muse_vit_merge(x: *const c_void, idx: *const i32, out: *mut c_void, m: i32, d: i32);
    fn launch_muse_vit_attn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, tiles: *const i32, n_tiles: i32, nh: i32);
    fn launch_muse_rmsnorm(x: *const c_void, w: *const f32, out: *mut c_void, t: i32, h: i32, eps: f32);
}

const D: usize = 1536;
const HEADS: usize = 16;
const INTER: usize = 8960;
const PATCH: usize = 14;
/// Two frames x RGB x 14 x 14.
const PATCH_DIM: usize = 2 * 3 * PATCH * PATCH;
/// Side of the learned position table, and of an attention window, in patches.
const SIDE: usize = 32;
const MERGED: usize = D * 4;
const PROJ: usize = 4096;
const LN_EPS: f32 = 1e-5;
/// Rows per MLP pass; keeps the 8960-wide buffer small for large images.
const MLP_ROWS: usize = 4096;

pub const MUSE_MAX_IMAGE_TOKENS: usize = 4096;
pub const MUSE_MAX_FRAME_TOKENS: usize = 256;

/// Preprocessed image, or one temporal group (two frames) of a video.
#[derive(Clone)]
pub struct MuseImage {
    /// bf16 patches in raster order, `[t * h * w, PATCH_DIM]`.
    pub patches: Vec<u16>,
    /// Patch grid; `h` and `w` are even.
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl MuseImage {
    pub fn tokens(&self) -> usize {
        self.t * self.h * self.w / 4
    }
}

/// Token grid closest to the image's aspect ratio under `max_tokens` (HF `smart_resize`, in tokens).
fn token_grid(height: usize, width: usize, max_tokens: usize) -> (usize, usize) {
    let f = (2 * PATCH) as f64;
    let (mut ih, mut iw) = (height as f64 / f, width as f64 / f);
    let ratio = iw / ih;
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt();
        iw = ih * ratio;
    }
    let want = height as f64 / width as f64;
    let mut best: Option<(f64, (usize, usize))> = None;
    for h in [ih.floor() as usize, ih.ceil() as usize] {
        for w in [iw.floor() as usize, iw.ceil() as usize] {
            if h >= 1 && w >= 1 && h * w <= max_tokens {
                let err = (h as f64 / w as f64 - want).abs();
                if best.is_none_or(|(e, _)| err < e) {
                    best = Some((err, (h, w)));
                }
            }
        }
    }
    best.map(|b| b.1).unwrap_or(((ih.round() as usize).max(1), (iw.round() as usize).max(1)))
}

/// Resize, normalize to `[-1, 1]` and cut into patches. `frames`: one image, or two video frames.
pub fn preprocess(frames: &[&image::RgbImage], max_tokens: usize) -> Result<MuseImage> {
    let (fw, fh) = (frames[0].width() as usize, frames[0].height() as usize);
    if fw == 0 || fh == 0 {
        bail!("image has zero size");
    }
    // Extreme strips would not fit the token cap even at one token per row.
    if fw.max(fh) > 200 * fw.min(fh) {
        bail!("image aspect ratio {}x{} is too extreme", fw, fh);
    }
    let (th, tw) = token_grid(fh, fw, max_tokens);
    let (h, w) = (th * 2, tw * 2);
    let (ph, pw) = (h * PATCH, w * PATCH);
    let resized: Vec<image::RgbImage> = frames
        .iter()
        .map(|f| {
            if (f.width() as usize, f.height() as usize) == (pw, ph) {
                (*f).clone()
            } else {
                image::imageops::resize(*f, pw as u32, ph as u32, image::imageops::FilterType::Lanczos3)
            }
        })
        .collect();
    let lut: Vec<u16> = (0..256).map(|v| bf16::from_f32((v as f32 / 255.0 - 0.5) / 0.5).to_bits()).collect();
    let mut patches = Vec::with_capacity(h * w * PATCH_DIM);
    for y in 0..h {
        for x in 0..w {
            for t in 0..2 {
                let raw = resized[t.min(resized.len() - 1)].as_raw();
                for c in 0..3 {
                    for dy in 0..PATCH {
                        let row = ((y * PATCH + dy) * pw + x * PATCH) * 3 + c;
                        patches.extend((0..PATCH).map(|dx| lut[raw[row + dx * 3] as usize]));
                    }
                }
            }
        }
    }
    Ok(MuseImage { patches, t: 1, h, w })
}

pub fn preprocess_image_url(url: &str) -> Result<MuseImage> {
    let (_, bytes) = super::qwen4_vision::decode_media_url(url)?;
    let img = image::load_from_memory(&bytes).map_err(|e| anyhow::anyhow!("failed to decode image: {}", e))?.to_rgb8();
    preprocess(&[&img], MUSE_MAX_IMAGE_TOKENS)
}

/// Video frames per second and frame limit of the model's video processor.
const VIDEO_FPS: usize = 2;
const VIDEO_MAX_FRAMES: usize = 600;

/// Decode a video given as one URL (container or GIF) or as a list of frame images at 2 frames/s.
pub fn preprocess_video(urls: &[String], single: bool) -> Result<Vec<(f64, MuseImage)>> {
    let max = std::env::var("TORTOISE_VIDEO_MAX_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(VIDEO_MAX_FRAMES).clamp(2, VIDEO_MAX_FRAMES);
    let mut frames: Vec<(f64, image::RgbImage)> = if single {
        let (mime, bytes) = super::qwen4_vision::decode_media_url(&urls[0])?;
        super::qwen4_vision::decode_video_frames(&mime, &bytes, max, VIDEO_FPS)?
    } else {
        let mut v = Vec::with_capacity(urls.len());
        for (i, u) in urls.iter().enumerate() {
            let (_, bytes) = super::qwen4_vision::decode_media_url(u)?;
            let img = image::load_from_memory(&bytes).map_err(|e| anyhow::anyhow!("failed to decode video frame {}: {}", i, e))?;
            v.push((i as f64 / VIDEO_FPS as f64, img.to_rgb8()));
        }
        v
    };
    // Keep at most 2 frames/s, an even number, spread over the whole clip.
    let total = frames.len();
    let span = frames.last().map(|f| f.0).unwrap_or(0.0) + 1.0 / VIDEO_FPS as f64;
    let want = ((span * VIDEO_FPS as f64).round() as usize).min(max).min(total);
    let want = (want / 2 * 2).max(2).min(total);
    if want < total {
        let keep: std::collections::BTreeSet<usize> = (0..want).map(|i| i * (total - 1) / (want - 1).max(1)).collect();
        let mut i = 0;
        frames.retain(|_| {
            i += 1;
            keep.contains(&(i - 1))
        });
    }
    preprocess_frames(&frames)
}

/// Video frames `(seconds, frame)` -> one [`MuseImage`] per pair of frames with its timestamp.
pub fn preprocess_frames(frames: &[(f64, image::RgbImage)]) -> Result<Vec<(f64, MuseImage)>> {
    if frames.is_empty() {
        bail!("video contains no frames");
    }
    let (w, h) = frames[0].1.dimensions();
    if frames.iter().any(|f| f.1.dimensions() != (w, h)) {
        bail!("all video frames must have the same size");
    }
    frames
        .chunks(2)
        .map(|c| {
            let pair: Vec<&image::RgbImage> = c.iter().map(|f| &f.1).collect();
            Ok((c[0].0, preprocess(&pair, MUSE_MAX_FRAME_TOKENS)?))
        })
        .collect()
}

/// Patch order, positions and attention segments for one grid.
struct Layout {
    /// Raster patch index at each position of the window order.
    order: Vec<usize>,
    /// `(w + 1, h + 1)` per patch, as the reference passes them to the rotary embedding.
    coords: Vec<i32>,
    pos_idx: Vec<i32>,
    pos_wt: Vec<f32>,
    window_tiles: Vec<i32>,
    full_tiles: Vec<i32>,
    /// Window-order rows of the 4 patches of every output token.
    merge: Vec<i32>,
}

/// Two bilinear taps of `F.grid_sample(align_corners=False, padding_mode="zeros")` on one axis.
fn axis_taps(i: usize, size: usize) -> [(usize, f32); 2] {
    let src = (i as f32 + 0.5) * SIDE as f32 / size as f32 - 0.5;
    let lo = src.floor();
    let f = src - lo;
    let tap = |p: f32, w: f32| if p >= 0.0 && p < SIDE as f32 { (p as usize, w) } else { (0, 0.0) };
    [tap(lo, 1.0 - f), tap(lo + 1.0, f)]
}

fn push_tiles(tiles: &mut Vec<i32>, begin: usize, end: usize) {
    for r in (begin..end).step_by(64) {
        tiles.extend([r as i32, (end - r).min(64) as i32, begin as i32, end as i32]);
    }
}

fn layout(t: usize, h: usize, w: usize) -> Layout {
    let n = t * h * w;
    let mut l = Layout {
        order: Vec::with_capacity(n),
        coords: Vec::with_capacity(2 * n),
        pos_idx: Vec::with_capacity(4 * n),
        pos_wt: Vec::with_capacity(4 * n),
        window_tiles: Vec::new(),
        full_tiles: Vec::new(),
        merge: Vec::with_capacity(n),
    };
    for f in 0..t {
        push_tiles(&mut l.full_tiles, f * h * w, (f + 1) * h * w);
        for wy in (0..h).step_by(SIDE) {
            for wx in (0..w).step_by(SIDE) {
                let begin = l.order.len();
                for y in wy..(wy + SIDE).min(h) {
                    l.order.extend((wx..(wx + SIDE).min(w)).map(|x| f * h * w + y * w + x));
                }
                push_tiles(&mut l.window_tiles, begin, l.order.len());
            }
        }
    }
    let mut row_of = vec![0i32; n];
    for (row, &p) in l.order.iter().enumerate() {
        row_of[p] = row as i32;
        let p = p % (h * w);
        l.coords.extend([(p % w + 1) as i32, (p / w + 1) as i32]);
        // The reference reads the position table with height and width swapped.
        let (a, b) = (axis_taps(p / h, w), axis_taps(p % h, h));
        for (i, wi) in a {
            for (j, wj) in b {
                l.pos_idx.push((i * SIDE + j) as i32);
                l.pos_wt.push(wi * wj);
            }
        }
    }
    for f in 0..t {
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    l.merge.push(row_of[f * h * w + (y + dy) * w + x + dx]);
                }
            }
        }
    }
    l
}

struct Block {
    norm1: (DeviceBuf, DeviceBuf),
    qkv: (DeviceBuf, DeviceBuf),
    proj: (DeviceBuf, DeviceBuf),
    norm2: (DeviceBuf, DeviceBuf),
    fc1: (DeviceBuf, DeviceBuf),
    fc2: (DeviceBuf, DeviceBuf),
    full: bool,
}

pub struct MuseVision {
    patch: DeviceBuf,
    pos_table: DeviceBuf,
    ln_pre: (DeviceBuf, DeviceBuf),
    blocks: Vec<Block>,
    ln_post: (DeviceBuf, DeviceBuf),
    adapter1: DeviceBuf,
    adapter2: DeviceBuf,
    projection: DeviceBuf,
    ones: DeviceBuf,
    zeros: DeviceBuf,
    hidden: usize,
    eps: f32,
}

/// Dequantize the 2-D weights `names` to bf16, stacked along the output dimension.
fn load_weight(st: &ShardedSafeTensors, names: &[String], n: usize, k: usize) -> Result<DeviceBuf> {
    let out = DeviceBuf::alloc(names.len() * n * k * 2)?;
    for (i, name) in names.iter().enumerate() {
        let (wb, wm) = st.get_bytes(&format!("{}.weight", name))?;
        let (mx, sname, s2) = match wm.dtype.as_str() {
            "F8_E4M3" => (true, "weight_scale_inv", 1.0),
            "U8" => (false, "weight_scale", st.read_f32_scalar(&format!("{}.weight_scale_2", name))?),
            d => bail!("{}: unsupported vision weight type {}", name, d),
        };
        let (sb, _) = st.get_bytes(&format!("{}.{}", name, sname))?;
        let (want_w, want_s) = if mx { (n * k, n * k / 32) } else { (n * k / 2, n * k / 16) };
        if wb.len() != want_w || sb.len() != want_s {
            bail!("{}: unexpected vision weight shape {:?}", name, wm.shape);
        }
        let (dw, ds) = (DeviceBuf::from_bytes(wb)?, DeviceBuf::from_bytes(sb)?);
        unsafe {
            launch_muse_vit_dequant(
                dw.as_u8_ptr(), ds.as_u8_ptr(), s2, mx as i32,
                (out.as_mut_ptr() as *mut u8).add(i * n * k * 2) as *mut c_void, (n * k) as i64,
            );
        }
        sync()?;
    }
    Ok(out)
}

impl MuseVision {
    /// `None` when the checkpoint has no vision weights or `TORTOISE_NO_VISION=1`.
    pub fn try_load(st: &ShardedSafeTensors, cfg: &serde_json::Value, hidden: usize, eps: f32) -> Result<Option<Self>> {
        let v = &cfg["vision_config"];
        if std::env::var("TORTOISE_NO_VISION").as_deref() == Ok("1")
            || !v.is_object()
            || st.get_bytes("model.vision_tower.patch_embedder.patch_embedding.weight").is_err()
        {
            return Ok(None);
        }
        for (key, want) in [
            ("hidden_size", D), ("intermediate_size", INTER), ("num_attention_heads", HEADS), ("patch_size", PATCH),
            ("patch_temporal", 2), ("merge_size", 2), ("pos_emb_height", SIDE), ("pos_emb_width", SIDE),
        ] {
            if v[key].as_u64() != Some(want as u64) {
                bail!("vision_config.{} = {}, expected {}", key, v[key], want);
            }
        }
        let t0 = std::time::Instant::now();
        let types = v["layer_types"].as_array().cloned().unwrap_or_default();
        let bf = |n: &str| st.upload_device_bf16(&format!("model.{}", n));
        let pair = |n: String| -> Result<(DeviceBuf, DeviceBuf)> { Ok((bf(&format!("{}.weight", n))?, bf(&format!("{}.bias", n))?)) };
        let mut blocks = Vec::new();
        for (l, ty) in types.iter().enumerate() {
            let p = format!("vision_tower.layers.{}", l);
            let q = |m: &str, n: usize, k: usize| -> Result<(DeviceBuf, DeviceBuf)> {
                let name = format!("{}.{}", p, m);
                Ok((load_weight(st, &[format!("model.{}", name)], n, k)?, bf(&format!("{}.bias", name))?))
            };
            let heads = ["q_proj", "k_proj", "v_proj"].map(|m| format!("model.{}.attn.{}", p, m));
            let mut bias = Vec::with_capacity(3 * D * 2);
            for h in &heads {
                bias.extend_from_slice(st.get_bytes(&format!("{}.bias", h))?.0);
            }
            blocks.push(Block {
                norm1: pair(format!("{}.norm1", p))?,
                qkv: (load_weight(st, &heads, D, D)?, DeviceBuf::from_bytes(&bias)?),
                proj: q("attn.proj", D, D)?,
                norm2: pair(format!("{}.norm2", p))?,
                fc1: q("mlp.fc1", INTER, D)?,
                fc2: q("mlp.fc2", D, INTER)?,
                full: match ty.as_str() {
                    Some("full_attention") => true,
                    Some("window_attention") => false,
                    other => bail!("unknown vision layer type {:?}", other),
                },
            });
        }
        if blocks.is_empty() {
            bail!("vision_config.layer_types is empty");
        }
        let me = Self {
            patch: bf("vision_tower.patch_embedder.patch_embedding.weight")?,
            pos_table: bf("vision_tower.patch_embedder.position_embedding_table.weight")?,
            ln_pre: pair("vision_tower.ln_pre".into())?,
            blocks,
            ln_post: pair("vision_tower.ln_post".into())?,
            adapter1: bf("vision_adapter.fc1.weight")?,
            adapter2: bf("vision_adapter.fc2.weight")?,
            projection: bf("vision_projection.weight")?,
            ones: DeviceBuf::from_slice(&vec![1.0f32; hidden])?,
            zeros: DeviceBuf::from_slice(&vec![0u16; PROJ])?,
            hidden,
            eps,
        };
        info!("Loaded Muse vision encoder ({} layers) in {:.1}s", me.blocks.len(), t0.elapsed().as_secs_f64());
        Ok(Some(me))
    }

    /// Encode one image -> `[tokens, hidden]` bf16, ready to replace token embeddings.
    /// `probe` sees named intermediate results (self test only).
    pub fn encode(&self, cublas: &CublasHandle, img: &MuseImage, mut probe: Option<&mut dyn FnMut(&str, &DeviceBuf) -> Result<()>>) -> Result<DeviceBuf> {
        let n = img.t * img.h * img.w;
        if img.h % 2 != 0 || img.w % 2 != 0 || n == 0 || img.patches.len() != n * PATCH_DIM {
            bail!("invalid vision input {}x{}x{}", img.t, img.h, img.w);
        }
        let l = layout(img.t, img.h, img.w);
        let mut packed = Vec::with_capacity(img.patches.len());
        for &p in &l.order {
            packed.extend_from_slice(&img.patches[p * PATCH_DIM..(p + 1) * PATCH_DIM]);
        }
        let patches = DeviceBuf::from_slice(&packed)?;
        let coords = DeviceBuf::from_slice(&l.coords)?;
        let (pos_idx, pos_wt) = (DeviceBuf::from_slice(&l.pos_idx)?, DeviceBuf::from_slice(&l.pos_wt)?);
        let (win, full) = (DeviceBuf::from_slice(&l.window_tiles)?, DeviceBuf::from_slice(&l.full_tiles)?);
        let merge = DeviceBuf::from_slice(&l.merge)?;

        let (ni, di) = (n as i32, D as i32);
        let buf = || DeviceBuf::alloc(n * D * 2);
        let (y, q, k, v) = (buf()?, buf()?, buf()?, buf()?);
        let x = DeviceBuf::alloc(n * D * 4)?; // residual stream, f32
        let qkv = DeviceBuf::alloc(3 * n * D * 2)?;
        let mlp = DeviceBuf::alloc(n.min(MLP_ROWS) * INTER * 2)?;
        // `x` -> normalized bf16 copy in `y`
        let norm = |w: &(DeviceBuf, DeviceBuf)| unsafe {
            launch_muse_vit_layernorm(x.as_f32_ptr(), w.0.as_ptr(), w.1.as_ptr(), y.as_mut_ptr(), ni, di, LN_EPS);
        };
        let add = |delta: &DeviceBuf, bias: *const c_void, keep: bool| unsafe {
            launch_muse_vit_residual(x.as_mut_f32_ptr(), delta.as_ptr(), bias, ni, di, keep as i32);
        };

        cublas.linear_bf16_nt(ni, di, PATCH_DIM as i32, patches.as_ptr(), self.patch.as_ptr(), y.as_mut_ptr(), false)?;
        unsafe {
            launch_muse_vit_pos_embed(y.as_mut_ptr(), self.pos_table.as_ptr(), pos_idx.as_i32_ptr(), pos_wt.as_f32_ptr(), ni, di);
        }
        add(&y, std::ptr::null(), false);
        norm(&self.ln_pre);
        add(&y, std::ptr::null(), false);
        for (i, b) in self.blocks.iter().enumerate() {
            norm(&b.norm1);
            cublas.linear_bf16_nt(ni, 3 * di, di, y.as_ptr(), b.qkv.0.as_ptr(), qkv.as_mut_ptr(), false)?;
            let tiles = if b.full { &full } else { &win };
            let n_tiles = if b.full { l.full_tiles.len() } else { l.window_tiles.len() } / 4;
            unsafe {
                launch_qwen4_vision_qkv_bias_rope2d_bf16(
                    qkv.as_ptr(), b.qkv.1.as_ptr(), coords.as_i32_ptr(), q.as_mut_ptr(), k.as_mut_ptr(), v.as_mut_ptr(),
                    ni, HEADS as i32, (D / HEADS) as i32, 10000.0,
                );
                launch_muse_vit_attn(q.as_ptr(), k.as_ptr(), v.as_ptr(), y.as_mut_ptr(), tiles.as_i32_ptr(), n_tiles as i32, HEADS as i32);
            }
            cublas.linear_bf16_nt(ni, di, di, y.as_ptr(), b.proj.0.as_ptr(), q.as_mut_ptr(), false)?;
            add(&q, b.proj.1.as_ptr(), true);
            norm(&b.norm2);
            for r in (0..n).step_by(MLP_ROWS) {
                let m = (n - r).min(MLP_ROWS) as i32;
                let at = |b: &DeviceBuf| unsafe { (b.as_mut_ptr() as *mut u8).add(r * D * 2) as *mut c_void };
                cublas.linear_bf16_nt(m, INTER as i32, di, at(&y), b.fc1.0.as_ptr(), mlp.as_mut_ptr(), false)?;
                unsafe {
                    launch_qwen4_vision_add_bias_gelu_exact_bf16(mlp.as_mut_ptr(), b.fc1.1.as_ptr(), m, INTER as i32);
                }
                cublas.linear_bf16_nt(m, di, INTER as i32, mlp.as_ptr(), b.fc2.0.as_ptr(), at(&q), false)?;
            }
            add(&q, b.fc2.1.as_ptr(), true);
            if let Some(p) = probe.as_mut() {
                p(&format!("l{}", i), &x)?;
            }
        }
        norm(&self.ln_post);

        let m = img.tokens();
        let (mi, pi, hi) = (m as i32, PROJ as i32, self.hidden as i32);
        let merged = DeviceBuf::alloc(m * MERGED * 2)?;
        unsafe {
            launch_muse_vit_merge(y.as_ptr(), merge.as_i32_ptr(), merged.as_mut_ptr(), mi, di);
        }
        if let Some(p) = probe.as_mut() {
            p("tower", &merged)?;
        }
        let (a, b) = (DeviceBuf::alloc(m * PROJ * 2)?, DeviceBuf::alloc(m * PROJ * 2)?);
        cublas.linear_bf16_nt(mi, pi, MERGED as i32, merged.as_ptr(), self.adapter1.as_ptr(), a.as_mut_ptr(), false)?;
        unsafe {
            launch_qwen4_vision_add_bias_gelu_exact_bf16(a.as_mut_ptr(), self.zeros.as_ptr(), mi, pi);
        }
        cublas.linear_bf16_nt(mi, pi, pi, a.as_ptr(), self.adapter2.as_ptr(), b.as_mut_ptr(), false)?;
        unsafe {
            launch_qwen4_vision_add_bias_gelu_exact_bf16(b.as_mut_ptr(), self.zeros.as_ptr(), mi, pi);
        }
        let (raw, out) = (DeviceBuf::alloc(m * self.hidden * 2)?, DeviceBuf::alloc(m * self.hidden * 2)?);
        cublas.linear_bf16_nt(mi, hi, pi, b.as_ptr(), self.projection.as_ptr(), raw.as_mut_ptr(), false)?;
        unsafe {
            launch_muse_rmsnorm(raw.as_ptr(), self.ones.as_f32_ptr(), out.as_mut_ptr(), mi, hi, self.eps);
        }
        sync()?;
        if let Some(p) = probe.as_mut() {
            p("feat", &out)?;
        }
        Ok(out)
    }
}

/// Compare the encoder with reference outputs (`<case>.pv`, `.grid`, `.l0`, `.l3`, `.l49`, `.tower`, `.feat`).
pub fn vision_test(dir: &std::path::Path, golden: &std::path::Path) -> Result<()> {
    let st = ShardedSafeTensors::open(dir)?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let vis = MuseVision::try_load(&st, &cfg, 6656, 1e-5)?.ok_or_else(|| anyhow::anyhow!("no vision weights"))?;
    let cublas = CublasHandle::new()?;
    let gold = crate::muse_selftest::read_safetensors(golden)?;
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let mut bad = 0;
    for case in ["wide", "small"] {
        let g: Vec<usize> = gold[&format!("{}.grid", case)].data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        let patches = f32s(&gold[&format!("{}.pv", case)].data).iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
        let img = MuseImage { patches, t: g[0], h: g[1], w: g[2] };
        let mut probe = |name: &str, buf: &DeviceBuf| -> Result<()> {
            let Some(want) = gold.get(&format!("{}.{}", case, name)) else { return Ok(()) };
            let want_v = f32s(&want.data);
            sync()?;
            // layer outputs are f32, the rest bf16
            let got: Vec<f32> = if name.starts_with('l') {
                let mut v = vec![0f32; want_v.len()];
                buf.copy_to_host_slice(&mut v)?;
                v
            } else {
                let mut v = vec![0u16; want_v.len()];
                buf.copy_to_host_slice(&mut v)?;
                v.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
            };
            let row = want.shape[1];
            let (mut min_cos, mut mean) = (1.0f64, 0.0f64);
            for (a, b) in got.chunks(row).zip(want_v.chunks(row)) {
                let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
                for (x, y) in a.iter().zip(b) {
                    let (x, y) = (*x as f64, *y as f64);
                    ab += x * y;
                    aa += x * x;
                    bb += y * y;
                }
                let c = ab / (aa.sqrt() * bb.sqrt() + 1e-30);
                min_cos = if c.is_nan() { -1.0 } else { min_cos.min(c) };
                mean += c / want.shape[0] as f64;
            }
            println!("vision {:5} {:5}: mean cos {:.6} min {:.6}", case, name, mean, min_cos);
            // Flat background patches are very sensitive to rounding: the reference code itself only
            // reaches 0.983 against its own f32 run when it runs in bf16.
            if name == "feat" && !(mean >= 0.983) {
                bad += 1;
            }
            Ok(())
        };
        vis.encode(&cublas, &img, Some(&mut probe))?;
        for _ in 0..2 {
            let t0 = std::time::Instant::now();
            vis.encode(&cublas, &img, None)?;
            println!("vision {}: {} tokens in {:.1} ms", case, img.tokens(), t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    let big = MuseImage { patches: vec![0; 128 * 128 * PATCH_DIM], t: 1, h: 128, w: 128 };
    let t0 = std::time::Instant::now();
    vis.encode(&cublas, &big, None)?;
    println!("vision largest image: {} tokens in {:.1} ms", big.tokens(), t0.elapsed().as_secs_f64() * 1e3);
    if bad > 0 {
        bail!("vision features differ from the reference");
    }
    Ok(())
}
