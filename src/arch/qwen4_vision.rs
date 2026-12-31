use anyhow::{bail, Result};
use half::bf16;
use tracing::info;

use crate::config::VisionConfig;
use crate::cuda::*;
use crate::safetensors::ShardedSafeTensors;

/// Preprocessed Qwen4 vision image ready for GPU encoding.
#[derive(Debug, Clone)]
pub struct Qwen4ImageInput {
    /// Patches packed in 2x2 spatial-merge block order `[merged_h, merged_w, 2, 2]`,
    /// each patch laid out as `[C=3, T=2, Ph=16, Pw=16]` = 1536 BF16 values.
    pub patches_bf16: Vec<u16>,
    /// Patch grid coordinates `[h_idx, w_idx]` for each of the `h_p * w_p` patches (in 2x2-block order).
    pub coords_hw: Vec<i32>,
    pub h_p: usize,
    pub w_p: usize,
}

impl Qwen4ImageInput {
    #[inline]
    pub fn merged_h(&self) -> usize {
        self.h_p / 2
    }

    #[inline]
    pub fn merged_w(&self) -> usize {
        self.w_p / 2
    }

    #[inline]
    pub fn num_merged_tokens(&self) -> usize {
        self.merged_h() * self.merged_w()
    }
}

pub(crate) fn decode_media_url(url: &str) -> Result<(String, Vec<u8>)> {
    use base64::Engine as _;
    if let Some(rest) = url.strip_prefix("data:") {
        let comma = rest
            .find(',')
            .ok_or_else(|| anyhow::anyhow!("Invalid data: URL (missing comma)"))?;
        let meta = &rest[..comma];
        let payload = &rest[comma + 1..];
        if !meta.contains(";base64") {
            bail!("Only base64-encoded data: URLs are supported");
        }
        let mime = meta.split(';').next().unwrap_or("").to_ascii_lowercase();
        let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&cleaned)
            .map_err(|e| anyhow::anyhow!("Invalid base64 media data: {}", e))?;
        Ok((mime, bytes))
    } else if let Some(path) = url.strip_prefix("file://") {
        let bytes = std::fs::read(path).map_err(|e| anyhow::anyhow!("Failed to read {}: {}", path, e))?;
        let mime = if path.to_ascii_lowercase().ends_with(".gif") {
            "image/gif".to_string()
        } else if path.to_ascii_lowercase().ends_with(".mp4") {
            "video/mp4".to_string()
        } else if path.to_ascii_lowercase().ends_with(".webm") {
            "video/webm".to_string()
        } else {
            String::new()
        };
        Ok((mime, bytes))
    } else {
        bail!("Unsupported media URL scheme (expected data:...;base64,... or file://...)");
    }
}

fn pack_rgb_frame(
    img: &image::RgbImage,
    vcfg: &VisionConfig,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<Qwen4ImageInput> {
    let orig_w = img.width() as usize;
    let orig_h = img.height() as usize;
    if orig_w == 0 || orig_h == 0 {
        bail!("Image/frame has zero dimensions");
    }

    let ps = vcfg.patch_size;
    let ms = vcfg.spatial_merge_size;
    let factor = ps * ms; // 32

    let mut h_bar = ((orig_h as f64 / factor as f64).round() as usize).max(1) * factor;
    let mut w_bar = ((orig_w as f64 / factor as f64).round() as usize).max(1) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((orig_h * orig_w) as f64 / max_pixels as f64).sqrt();
        h_bar = (((orig_h as f64 / beta / factor as f64).floor() as usize).max(1)) * factor;
        w_bar = (((orig_w as f64 / beta / factor as f64).floor() as usize).max(1)) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (orig_h * orig_w) as f64).sqrt();
        h_bar = (((orig_h as f64 * beta / factor as f64).ceil() as usize).max(1)) * factor;
        w_bar = (((orig_w as f64 * beta / factor as f64).ceil() as usize).max(1)) * factor;
    }

    let resized_owned;
    let raw = if w_bar != orig_w || h_bar != orig_h {
        resized_owned = image::imageops::resize(img, w_bar as u32, h_bar as u32, image::imageops::FilterType::CatmullRom);
        resized_owned.as_raw()
    } else {
        img.as_raw()
    };

    let h_p = h_bar / ps;
    let w_p = w_bar / ps;
    let mh = h_p / ms;
    let mw = w_p / ms;
    let n_patches = h_p * w_p;
    let t_ps = vcfg.temporal_patch_size;
    let patch_dim = vcfg.in_channels * t_ps * ps * ps;

    let mut patches_bf16 = Vec::with_capacity(n_patches * patch_dim);
    let mut coords_hw = Vec::with_capacity(n_patches * 2);

    for mhi in 0..mh {
        for mwi in 0..mw {
            for sh in 0..ms {
                for sw in 0..ms {
                    let py_idx = mhi * ms + sh;
                    let px_idx = mwi * ms + sw;
                    coords_hw.push(py_idx as i32);
                    coords_hw.push(px_idx as i32);
                    let y0 = py_idx * ps;
                    let x0 = px_idx * ps;
                    for c in 0..3 {
                        for _tp in 0..t_ps {
                            for dy in 0..ps {
                                let row_off = (y0 + dy) * w_bar;
                                for dx in 0..ps {
                                    let px = raw[(row_off + x0 + dx) * 3 + c] as f32;
                                    let v = (px / 255.0 - 0.5) * 2.0;
                                    patches_bf16.push(bf16::from_f32(v).to_bits());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(Qwen4ImageInput {
        patches_bf16,
        coords_hw,
        h_p,
        w_p,
    })
}

/// Decode and preprocess an OpenAI `image_url` (`data:image/...;base64,...` or `file://...`)
/// matching Hugging Face `Qwen4` / `Qwen3-VL` `preprocessor_config.json`:
/// - pixel area clamped to `[65_536, max_pixels]`, dimensions aligned to `patch_size * merge_size = 32`
/// - mean = `[0.5, 0.5, 0.5]`, std = `[0.5, 0.5, 0.5]`
/// - temporal duplication (`temporal_patch_size = 2`)
/// - 2x2-block patch ordering `[merged_h, merged_w, 2, 2]`
pub fn preprocess_qwen4_image_url(url: &str, vcfg: &VisionConfig) -> Result<Qwen4ImageInput> {
    let (_mime, raw_bytes) = decode_media_url(url)?;
    let img = image::load_from_memory(&raw_bytes)
        .map_err(|e| anyhow::anyhow!("Failed to decode image: {}", e))?
        .to_rgb8();
    let min_pixels: usize = 65_536;
    let max_pixels: usize = std::env::var("TORTOISE_VISION_MAX_PIXELS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1_003_520)
        .clamp(min_pixels, 16_777_216);
    pack_rgb_frame(&img, vcfg, min_pixels, max_pixels)
}

/// Decode a video container or animated GIF into `(seconds, frame)`. Containers are sampled at `fps`
/// through `ffmpeg`; a GIF returns all its frames.
pub(crate) fn decode_video_frames(mime: &str, raw_bytes: &[u8], max_frames: usize, fps: usize) -> Result<Vec<(f64, image::RgbImage)>> {
    use image::AnimationDecoder as _;
    let is_gif = mime == "image/gif" || raw_bytes.starts_with(b"GIF87a") || raw_bytes.starts_with(b"GIF89a");
    let mut raw_frames: Vec<(f64, image::RgbImage)> = Vec::new();

    if is_gif {
        let decoder = image::codecs::gif::GifDecoder::new(std::io::Cursor::new(raw_bytes))
            .map_err(|e| anyhow::anyhow!("Failed to decode GIF video: {}", e))?;
        let frames = decoder
            .into_frames()
            .collect_frames()
            .map_err(|e| anyhow::anyhow!("Failed to collect GIF frames: {}", e))?;
        let mut t_sec = 0.0f64;
        for frame in frames {
            let (num, den) = frame.delay().numer_denom_ms();
            let dt = if den > 0 { (num as f64) / (den as f64) / 1000.0 } else { 0.1 };
            let rgba = frame.into_buffer();
            let rgb = image::DynamicImage::ImageRgba8(rgba).to_rgb8();
            raw_frames.push((t_sec, rgb));
            t_sec += if dt > 0.0 { dt } else { 0.1 };
        }
    } else if mime.starts_with("video/") || raw_bytes.len() > 12 && (&raw_bytes[4..8] == b"ftyp" || raw_bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3])) {
        let tmp_dir = std::env::temp_dir().join(format!("tortoise-vid-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir)?;
        let in_path = tmp_dir.join("input.bin");
        std::fs::write(&in_path, raw_bytes)?;
        let out_pattern = tmp_dir.join("frame_%04d.png");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                in_path.to_str().unwrap_or(""),
                "-vf",
                &format!("fps={}", fps),
                "-frames:v",
                &max_frames.to_string(),
                out_pattern.to_str().unwrap_or(""),
            ])
            .status();
        let mut frame_paths: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(st) = status {
            if st.success() {
                if let Ok(entries) = std::fs::read_dir(&tmp_dir) {
                    for e in entries.flatten() {
                        let p = e.path();
                        if p.extension().and_then(|s| s.to_str()) == Some("png") {
                            frame_paths.push(p);
                        }
                    }
                }
                frame_paths.sort();
            }
        }
        for (idx, p) in frame_paths.iter().enumerate() {
            if let Ok(img) = image::open(p) {
                raw_frames.push((idx as f64 / fps as f64, img.to_rgb8()));
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
        if raw_frames.is_empty() {
            bail!("Failed to decode video container (install ffmpeg for MP4/WebM or pass animated GIF / frame array)");
        }
    } else {
        let img = image::load_from_memory(raw_bytes)
            .map_err(|e| anyhow::anyhow!("Failed to decode video/image bytes: {}", e))?
            .to_rgb8();
        raw_frames.push((0.0, img));
    }

    if raw_frames.is_empty() {
        bail!("Video contains zero frames");
    }
    Ok(raw_frames)
}

/// Decode and preprocess an OpenAI `video_url` (`data:image/gif;base64,...`, `data:video/mp4;base64,...`,
/// or `file://...`) into timestamped Qwen4 vision frames `(timestamp_seconds, Qwen4ImageInput)`.
/// Animated GIFs are decoded natively in pure Rust; MP4/WebM/MOV/AVI fall back to `ffmpeg` if installed.
pub fn preprocess_qwen4_video_url(url: &str, vcfg: &VisionConfig) -> Result<Vec<(f64, Qwen4ImageInput)>> {
    let (mime, raw_bytes) = decode_media_url(url)?;
    let max_frames: usize = std::env::var("TORTOISE_VIDEO_MAX_FRAMES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(32)
        .clamp(1, 128);
    let min_pixels: usize = 16_384;
    let max_pixels: usize = std::env::var("TORTOISE_VIDEO_MAX_PIXELS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(262_144)
        .clamp(min_pixels, 1_003_520);

    let raw_frames = decode_video_frames(&mime, &raw_bytes, max_frames, 1)?;

    // Evenly subsample if more than max_frames
    let selected: Vec<(f64, &image::RgbImage)> = if raw_frames.len() <= max_frames {
        raw_frames.iter().map(|(t, img)| (*t, img)).collect()
    } else {
        let n = raw_frames.len();
        (0..max_frames)
            .map(|i| {
                let idx = (i * (n - 1)) / (max_frames - 1).max(1);
                (raw_frames[idx].0, &raw_frames[idx].1)
            })
            .collect()
    };

    let mut out = Vec::with_capacity(selected.len());
    for (ts, img) in selected {
        out.push((ts, pack_rgb_frame(img, vcfg, min_pixels, max_pixels)?));
    }
    Ok(out)
}

/// Preprocess an explicit array of frame image URLs (`{"type": "video", "video": [...]}`).
pub fn preprocess_qwen4_video_frames(urls: &[String], vcfg: &VisionConfig) -> Result<Vec<(f64, Qwen4ImageInput)>> {
    if urls.is_empty() {
        bail!("Video frame list is empty");
    }
    let min_pixels: usize = 16_384;
    let max_pixels: usize = std::env::var("TORTOISE_VIDEO_MAX_PIXELS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(262_144)
        .clamp(min_pixels, 1_003_520);
    let mut out = Vec::with_capacity(urls.len());
    for (idx, url) in urls.iter().enumerate() {
        let (_mime, raw_bytes) = decode_media_url(url)?;
        let img = image::load_from_memory(&raw_bytes)
            .map_err(|e| anyhow::anyhow!("Failed to decode video frame {}: {}", idx, e))?
            .to_rgb8();
        out.push((idx as f64, pack_rgb_frame(&img, vcfg, min_pixels, max_pixels)?));
    }
    Ok(out)
}

pub struct Qwen4VisionBlock {
    pub norm1_w: DeviceBuf,
    pub norm1_b: DeviceBuf,
    pub qkv_w: DeviceBuf,
    pub qkv_b: DeviceBuf,
    pub proj_w: DeviceBuf,
    pub proj_b: DeviceBuf,
    pub norm2_w: DeviceBuf,
    pub norm2_b: DeviceBuf,
    pub fc1_w: DeviceBuf,
    pub fc1_b: DeviceBuf,
    pub fc2_w: DeviceBuf,
    pub fc2_b: DeviceBuf,
}

pub struct Qwen4VisionWeights {
    pub cfg: VisionConfig,
    pub patch_proj_w: DeviceBuf, // [1152, 1536] bf16
    pub patch_proj_b: DeviceBuf, // [1152] bf16
    pub pos_embed_w: DeviceBuf,  // [2304, 1152] bf16
    pub blocks: Vec<Qwen4VisionBlock>,
    pub merger_norm_w: DeviceBuf,
    pub merger_norm_b: DeviceBuf,
    pub merger_fc1_w: DeviceBuf,
    pub merger_fc1_b: DeviceBuf,
    pub merger_fc2_w: DeviceBuf,
    pub merger_fc2_b: DeviceBuf,
}

impl Qwen4VisionWeights {
    pub fn try_load(st: &ShardedSafeTensors, vcfg: &VisionConfig) -> Result<Option<Self>> {
        if std::env::var("TORTOISE_NO_VISION").as_deref() == Ok("1") {
            return Ok(None);
        }
        if st.get_bytes("model.visual.patch_embed.proj.weight").is_err() {
            return Ok(None);
        }
        let patch_proj_w = st.upload_device("model.visual.patch_embed.proj.weight")?;
        let patch_proj_b = st.upload_device_bf16("model.visual.patch_embed.proj.bias")?;
        let pos_embed_w = st.upload_device_bf16("model.visual.pos_embed.weight")?;
        let mut blocks = Vec::with_capacity(vcfg.depth);
        for l in 0..vcfg.depth {
            let p = format!("model.visual.blocks.{}", l);
            blocks.push(Qwen4VisionBlock {
                norm1_w: st.upload_device_bf16(&format!("{}.norm1.weight", p))?,
                norm1_b: st.upload_device_bf16(&format!("{}.norm1.bias", p))?,
                qkv_w: st.upload_device_bf16(&format!("{}.attn.qkv.weight", p))?,
                qkv_b: st.upload_device_bf16(&format!("{}.attn.qkv.bias", p))?,
                proj_w: st.upload_device_bf16(&format!("{}.attn.proj.weight", p))?,
                proj_b: st.upload_device_bf16(&format!("{}.attn.proj.bias", p))?,
                norm2_w: st.upload_device_bf16(&format!("{}.norm2.weight", p))?,
                norm2_b: st.upload_device_bf16(&format!("{}.norm2.bias", p))?,
                fc1_w: st.upload_device_bf16(&format!("{}.mlp.linear_fc1.weight", p))?,
                fc1_b: st.upload_device_bf16(&format!("{}.mlp.linear_fc1.bias", p))?,
                fc2_w: st.upload_device_bf16(&format!("{}.mlp.linear_fc2.weight", p))?,
                fc2_b: st.upload_device_bf16(&format!("{}.mlp.linear_fc2.bias", p))?,
            });
        }
        let merger_norm_w = st.upload_device_bf16("model.visual.merger.norm.weight")?;
        let merger_norm_b = st.upload_device_bf16("model.visual.merger.norm.bias")?;
        let merger_fc1_w = st.upload_device_bf16("model.visual.merger.linear_fc1.weight")?;
        let merger_fc1_b = st.upload_device_bf16("model.visual.merger.linear_fc1.bias")?;
        let merger_fc2_w = st.upload_device_bf16("model.visual.merger.linear_fc2.weight")?;
        let merger_fc2_b = st.upload_device_bf16("model.visual.merger.linear_fc2.bias")?;
        info!(
            "Loaded native Qwen4 Vision Encoder (qwen4_moe_vision: {} layers, D={}, inter={}, {}x{} heads, merge={}, out={})",
            vcfg.depth,
            vcfg.hidden_size,
            vcfg.intermediate_size,
            vcfg.num_heads,
            vcfg.hidden_size / vcfg.num_heads,
            vcfg.spatial_merge_size,
            vcfg.out_hidden_size
        );
        Ok(Some(Self {
            cfg: vcfg.clone(),
            patch_proj_w,
            patch_proj_b,
            pos_embed_w,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
        }))
    }

    /// Encode one preprocessed image on GPU -> returns `[num_merged_tokens, out_hidden_size]` BF16 DeviceBuf.
    pub fn encode_image(&self, cublas: &CublasHandle, img: &Qwen4ImageInput) -> Result<DeviceBuf> {
        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let num_heads = self.cfg.num_heads;
        let head_dim = d / num_heads;
        let patch_dim = self.cfg.in_channels * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        let n = img.h_p * img.w_p;
        let n_i = n as i32;
        let d_i = d as i32;
        let inter_i = inter as i32;
        let grid_side = (self.cfg.num_position_embeddings as f64).sqrt().round() as i32;
        let eps = 1e-6f32;

        // Upload patches and 2D coordinates
        let patch_bytes = unsafe {
            std::slice::from_raw_parts(img.patches_bf16.as_ptr() as *const u8, img.patches_bf16.len() * 2)
        };
        let d_patches = DeviceBuf::from_bytes(patch_bytes)?;
        let coord_bytes = unsafe {
            std::slice::from_raw_parts(img.coords_hw.as_ptr() as *const u8, img.coords_hw.len() * 4)
        };
        let d_coords = DeviceBuf::from_bytes(coord_bytes)?;

        // Scratch buffers
        let x = DeviceBuf::alloc(n * d * 2)?;
        let x_norm = DeviceBuf::alloc(n * d * 2)?;
        let qkv = DeviceBuf::alloc(n * 3 * d * 2)?;
        let q = DeviceBuf::alloc(n * d * 2)?;
        let k = DeviceBuf::alloc(n * d * 2)?;
        let v = DeviceBuf::alloc(n * d * 2)?;
        let attn_out = DeviceBuf::alloc(n * d * 2)?;
        let mlp_buf = DeviceBuf::alloc(n * inter * 2)?;

        // 1. Patch embedding + bias + bilinear interpolated 2D pos_embed
        cublas.linear_bf16_nt(n_i, d_i, patch_dim as i32, d_patches.as_ptr(), self.patch_proj_w.as_ptr(), x.as_mut_ptr(), false)?;
        unsafe {
            launch_qwen4_vision_add_bias_bf16(x.as_mut_ptr(), self.patch_proj_b.as_ptr(), n_i, d_i);
            launch_qwen4_vision_add_pos_embed_interp_bf16(
                x.as_mut_ptr(), self.pos_embed_w.as_ptr(), d_coords.as_i32_ptr(),
                n_i, img.h_p as i32, img.w_p as i32, grid_side, d_i,
            );
        }

        // 2. 27 ViT Transformer blocks (bidirectional MHA + 2D RoPE + gelu_pytorch_tanh MLP)
        for blk in &self.blocks {
            unsafe {
                launch_nemo_layernorm_affine(x.as_ptr(), blk.norm1_w.as_ptr(), blk.norm1_b.as_ptr(), x_norm.as_mut_ptr(), n_i, d_i, eps);
            }
            cublas.linear_bf16_nt(n_i, (3 * d) as i32, d_i, x_norm.as_ptr(), blk.qkv_w.as_ptr(), qkv.as_mut_ptr(), false)?;
            unsafe {
                launch_qwen4_vision_qkv_bias_rope2d_bf16(
                    qkv.as_ptr(), blk.qkv_b.as_ptr(), d_coords.as_i32_ptr(),
                    q.as_mut_ptr(), k.as_mut_ptr(), v.as_mut_ptr(),
                    n_i, num_heads as i32, head_dim as i32, 10000.0f32,
                );
                launch_qwen4_vision_mha_d72_bf16(
                    q.as_ptr(), k.as_ptr(), v.as_ptr(), attn_out.as_mut_ptr(),
                    n_i, num_heads as i32,
                );
            }
            cublas.linear_bf16_nt(n_i, d_i, d_i, attn_out.as_ptr(), blk.proj_w.as_ptr(), x_norm.as_mut_ptr(), false)?;
            unsafe {
                launch_qwen4_vision_add_bias_residual_bf16(x.as_mut_ptr(), x_norm.as_ptr(), blk.proj_b.as_ptr(), n_i, d_i);
                launch_nemo_layernorm_affine(x.as_ptr(), blk.norm2_w.as_ptr(), blk.norm2_b.as_ptr(), x_norm.as_mut_ptr(), n_i, d_i, eps);
            }
            cublas.linear_bf16_nt(n_i, inter_i, d_i, x_norm.as_ptr(), blk.fc1_w.as_ptr(), mlp_buf.as_mut_ptr(), false)?;
            unsafe {
                launch_qwen4_vision_add_bias_gelu_tanh_bf16(mlp_buf.as_mut_ptr(), blk.fc1_b.as_ptr(), n_i, inter_i);
            }
            cublas.linear_bf16_nt(n_i, d_i, inter_i, mlp_buf.as_ptr(), blk.fc2_w.as_ptr(), x_norm.as_mut_ptr(), false)?;
            unsafe {
                launch_qwen4_vision_add_bias_residual_bf16(x.as_mut_ptr(), x_norm.as_ptr(), blk.fc2_b.as_ptr(), n_i, d_i);
            }
        }

        // 3. Patch Merger: LayerNorm on [N, 1152] -> contiguous [N/4, 4608] -> fc1 + GELU -> fc2 [N/4, 2048]
        let n_merged = img.num_merged_tokens();
        let n_m_i = n_merged as i32;
        let merge_dim = d * self.cfg.spatial_merge_size * self.cfg.spatial_merge_size; // 4608
        let out_h = self.cfg.out_hidden_size; // 2048
        unsafe {
            launch_nemo_layernorm_affine(x.as_ptr(), self.merger_norm_w.as_ptr(), self.merger_norm_b.as_ptr(), x_norm.as_mut_ptr(), n_i, d_i, eps);
        }
        let m_mid = DeviceBuf::alloc(n_merged * merge_dim * 2)?;
        cublas.linear_bf16_nt(n_m_i, merge_dim as i32, merge_dim as i32, x_norm.as_ptr(), self.merger_fc1_w.as_ptr(), m_mid.as_mut_ptr(), false)?;
        unsafe {
            launch_qwen4_vision_add_bias_gelu_exact_bf16(m_mid.as_mut_ptr(), self.merger_fc1_b.as_ptr(), n_m_i, merge_dim as i32);
        }
        let out = DeviceBuf::alloc(n_merged * out_h * 2)?;
        cublas.linear_bf16_nt(n_m_i, out_h as i32, merge_dim as i32, m_mid.as_ptr(), self.merger_fc2_w.as_ptr(), out.as_mut_ptr(), false)?;
        unsafe {
            launch_qwen4_vision_add_bias_bf16(out.as_mut_ptr(), self.merger_fc2_b.as_ptr(), n_m_i, out_h as i32);
        }
        sync()?;
        Ok(out)
    }
}
