use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::fs::File;
use std::path::Path;

use crate::cuda::{
    launch_quantize_bf16_to_fp8_rowwise, launch_quantize_bf16_to_nvfp4_group16,
    launch_quantize_bf16_to_q2_group64, launch_swizzle_fp8_scales, DeviceBuf,
};

#[derive(Debug, Deserialize, Clone)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: FxHashMap<String, String>,
}

struct Shard {
    path: std::path::PathBuf,
    mmap: Mmap,
    data_start: usize,
    tensors: FxHashMap<String, TensorMeta>,
}

/// Zero-copy multi-shard SafeTensors reader for Qwen4-35B-A3B-NVFP4 (11 shards).
pub struct ShardedSafeTensors {
    shards: Vec<Shard>,
    tensor_to_shard: FxHashMap<String, usize>,
}

/// Runtime weight precision for dense projections and LM-head (loaded from BF16 checkpoint tensors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearDtype {
    Nvfp4,
    Fp8,
    Bf16,
    Q2Bf16,
    /// Dual-resident FP8 (prefill M>8 & prompt NLL) + NVFP4 (decode M<=8).
    Dual,
}

impl LinearDtype {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            "fp8" => Ok(Self::Fp8),
            "bf16" => Ok(Self::Bf16),
            "q2bf16" | "q2" => Ok(Self::Q2Bf16),
            "dual" | "fp8nvfp4" => Ok(Self::Dual),
            _ => bail!("Invalid linear dtype '{}': expected nvfp4, fp8, bf16, q2bf16, or dual", s),
        }
    }
}

/// Layer-wise precision schedule for dense projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseSchedule {
    Uniform(LinearDtype),
    /// Outer 12 layers (0..6 and 34..40) + PLE in FP8, middle 28 layers in NVFP4.
    Outer12Fp8,
}

impl DenseSchedule {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "outer12" | "outer12fp8" => Ok(Self::Outer12Fp8),
            other => Ok(Self::Uniform(LinearDtype::parse(other)?)),
        }
    }

    pub fn for_layer(self, layer_idx: usize) -> LinearDtype {
        match self {
            Self::Uniform(dt) => dt,
            Self::Outer12Fp8 => {
                if layer_idx < 6 || layer_idx >= 34 {
                    LinearDtype::Fp8
                } else {
                    LinearDtype::Nvfp4
                }
            }
        }
    }

    pub fn for_ple(self) -> LinearDtype {
        match self {
            Self::Uniform(dt) => dt,
            Self::Outer12Fp8 => LinearDtype::Fp8,
        }
    }
}

/// Polymorphic 2D linear weight supporting NVFP4, row-wise FP8, exact BF16, or Q2-screen + BF16-rescore.
pub enum LinearWeight {
    Nvfp4(Nvfp4Weight),
    Fp8(Fp8Weight),
    Bf16 { data: DeviceBuf, n: i32, k: i32 },
    Q2Bf16 { q2_data: DeviceBuf, q2_scale: DeviceBuf, bf16_data: DeviceBuf, n: i32, k: i32 },
    /// Dual-resident FP8 (prefill M>8 & prompt logprobs) + NVFP4 (decode M<=8).
    Dual { fp8: Fp8Weight, nvfp4: Nvfp4Weight },
}

impl LinearWeight {
    /// Concatenate multiple row-major weights `[N_i, K]` along rows into a single `[sum(N_i), K]` weight.
    pub fn concat_rows(parts: &[&LinearWeight]) -> Result<Self> {
        if parts.is_empty() {
            bail!("LinearWeight::concat_rows: empty slice");
        }
        match parts[0] {
            LinearWeight::Fp8(_) => {
                let mut fp8s = Vec::with_capacity(parts.len());
                for p in parts {
                    match p {
                        LinearWeight::Fp8(w) => fp8s.push(w),
                        _ => bail!("LinearWeight::concat_rows: mixed dtypes"),
                    }
                }
                Ok(LinearWeight::Fp8(Fp8Weight::concat_rows(&fp8s)?))
            }
            LinearWeight::Nvfp4(_) => {
                let mut nv4s = Vec::with_capacity(parts.len());
                for p in parts {
                    match p {
                        LinearWeight::Nvfp4(w) => nv4s.push(w),
                        _ => bail!("LinearWeight::concat_rows: mixed dtypes"),
                    }
                }
                Ok(LinearWeight::Nvfp4(Nvfp4Weight::concat_rows(&nv4s)?))
            }
            LinearWeight::Dual { .. } => {
                let mut fp8s = Vec::with_capacity(parts.len());
                let mut nv4s = Vec::with_capacity(parts.len());
                for p in parts {
                    match p {
                        LinearWeight::Dual { fp8, nvfp4 } => {
                            fp8s.push(fp8);
                            nv4s.push(nvfp4);
                        }
                        _ => bail!("LinearWeight::concat_rows: mixed dtypes"),
                    }
                }
                Ok(LinearWeight::Dual {
                    fp8: Fp8Weight::concat_rows(&fp8s)?,
                    nvfp4: Nvfp4Weight::concat_rows(&nv4s)?,
                })
            }
            _ => bail!("LinearWeight::concat_rows: unsupported dtype"),
        }
    }
}

/// Per-row FP8 E4M3FN quantized dense weight on GPU (`[N, K]` u8 + `[N]` f32 scale),
/// plus optional Blackwell MXFP8 (`1x32` UE8M0 swizzled) copy for 172+ TFLOPS prefill.
pub struct Fp8Weight {
    pub data: DeviceBuf,
    pub scale: DeviceBuf,
    pub mx_data: Option<DeviceBuf>,
    pub mx_scale: Option<DeviceBuf>,
    pub n: i32,
    pub k: i32,
}

impl Fp8Weight {
    /// Concatenate multiple row-major FP8 weights `[N_i, K]` along rows into a single `[sum(N_i), K]` FP8 weight.
    pub fn concat_rows(parts: &[&Fp8Weight]) -> Result<Self> {
        if parts.is_empty() {
            bail!("Fp8Weight::concat_rows: empty slice");
        }
        let k = parts[0].k;
        let mut total_n = 0i32;
        for p in parts {
            if p.k != k {
                bail!("Fp8Weight::concat_rows: K mismatch ({} vs {})", p.k, k);
            }
            total_n += p.n;
        }
        let data = DeviceBuf::alloc((total_n as usize) * (k as usize))?;
        let scale = DeviceBuf::alloc((total_n as usize) * 4)?;
        let mut row_off = 0usize;
        for p in parts {
            let n_rows = p.n as usize;
            let data_bytes = n_rows * (k as usize);
            let scale_bytes = n_rows * 4;
            unsafe {
                let d_dst = data.as_mut_u8_ptr().add(row_off * (k as usize)) as *mut std::ffi::c_void;
                let s_dst = scale.as_mut_u8_ptr().add(row_off * 4) as *mut std::ffi::c_void;
                p.data.copy_to_raw_device(d_dst, data_bytes)?;
                p.scale.copy_to_raw_device(s_dst, scale_bytes)?;
            }
            row_off += n_rows;
        }
        Ok(Self {
            data,
            scale,
            mx_data: None,
            mx_scale: None,
            n: total_n,
            k,
        })
    }
}

/// Group-16 NVFP4 quantized dense weight on GPU (`[N, K/2]` u8 + `[N, K/16]` fp8 + swizzled UE4M3 + `[N]` f32 row_scale).
pub struct Nvfp4Weight {
    pub data: DeviceBuf,
    pub scale_fp8: DeviceBuf,
    pub scale_fp8_swz: DeviceBuf,
    pub row_scale: DeviceBuf,
    /// Optional W4A16 MMA-repacked weights & scales (`launch_muse_nvfp4_mma_gemm`, `M <= 64`).
    pub wm: Option<DeviceBuf>,
    pub sm: Option<DeviceBuf>,
    pub n: i32,
    pub k: i32,
}

impl Nvfp4Weight {
    /// Concatenate multiple row-major NVFP4 weights `[N_i, K]` along rows (all `N_i % 128 == 0` so swizzled & MMA scales concat directly!).
    pub fn concat_rows(parts: &[&Nvfp4Weight]) -> Result<Self> {
        if parts.is_empty() {
            bail!("Nvfp4Weight::concat_rows: empty slice");
        }
        let k = parts[0].k;
        let k_half = (k as usize) / 2;
        let k_blks = (k as usize) / 16;
        let all_mma = parts.iter().all(|p| p.wm.is_some() && p.sm.is_some());
        let any_mma = parts.iter().any(|p| p.wm.is_some() || p.sm.is_some());
        if any_mma && !all_mma {
            bail!("Nvfp4Weight::concat_rows: cannot mix MMA-repacked and legacy NVFP4 weights");
        }
        let mut total_n = 0i32;
        let mut total_swz = 0usize;
        for p in parts {
            if p.k != k {
                bail!("Nvfp4Weight::concat_rows: K mismatch ({} vs {})", p.k, k);
            }
            if (p.n & 127) != 0 {
                bail!("Nvfp4Weight::concat_rows: N={} must be a multiple of 128", p.n);
            }
            total_n += p.n;
            total_swz += p.scale_fp8_swz.len_bytes();
        }
        let row_scale = DeviceBuf::alloc((total_n as usize) * 4)?;
        if all_mma {
            let wm = DeviceBuf::alloc((total_n as usize) * k_half)?;
            let sm = DeviceBuf::alloc((total_n as usize) * k_blks)?;
            let mut row_off = 0usize;
            for p in parts {
                let n_rows = p.n as usize;
                unsafe {
                    p.wm.as_ref().unwrap().copy_to_raw_device(wm.as_mut_u8_ptr().add(row_off * k_half) as *mut std::ffi::c_void, n_rows * k_half)?;
                    p.sm.as_ref().unwrap().copy_to_raw_device(sm.as_mut_u8_ptr().add(row_off * k_blks) as *mut std::ffi::c_void, n_rows * k_blks)?;
                    p.row_scale.copy_to_raw_device(row_scale.as_mut_u8_ptr().add(row_off * 4) as *mut std::ffi::c_void, n_rows * 4)?;
                }
                row_off += n_rows;
            }
            return Ok(Self {
                data: DeviceBuf::alloc(16)?,
                scale_fp8: DeviceBuf::alloc(16)?,
                scale_fp8_swz: DeviceBuf::alloc(16)?,
                row_scale,
                wm: Some(wm),
                sm: Some(sm),
                n: total_n,
                k,
            });
        }
        let data = DeviceBuf::alloc((total_n as usize) * k_half)?;
        let scale_fp8 = DeviceBuf::alloc((total_n as usize) * k_blks)?;
        let scale_fp8_swz = DeviceBuf::alloc(total_swz)?;
        let mut row_off = 0usize;
        let mut swz_off = 0usize;
        for p in parts {
            let n_rows = p.n as usize;
            let swz_bytes = p.scale_fp8_swz.len_bytes();
            unsafe {
                p.data.copy_to_raw_device(data.as_mut_u8_ptr().add(row_off * k_half) as *mut std::ffi::c_void, n_rows * k_half)?;
                p.scale_fp8.copy_to_raw_device(scale_fp8.as_mut_u8_ptr().add(row_off * k_blks) as *mut std::ffi::c_void, n_rows * k_blks)?;
                p.scale_fp8_swz.copy_to_raw_device(scale_fp8_swz.as_mut_u8_ptr().add(swz_off) as *mut std::ffi::c_void, swz_bytes)?;
                p.row_scale.copy_to_raw_device(row_scale.as_mut_u8_ptr().add(row_off * 4) as *mut std::ffi::c_void, n_rows * 4)?;
            }
            row_off += n_rows;
            swz_off += swz_bytes;
        }
        Ok(Self {
            data,
            scale_fp8,
            scale_fp8_swz,
            row_scale,
            wm: None,
            sm: None,
            n: total_n,
            k,
        })
    }
}

#[inline]
pub fn swizzled_scale_bytes(rows: usize, k_blks: usize) -> usize {
    let r_tiles = (rows + 127) / 128;
    let k_tiles = (k_blks + 3) / 4;
    r_tiles * k_tiles * 512
}

/// Element size in bytes for standard SafeTensors dtypes.
fn dtype_elem_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "U16" | "I16" | "F16" | "BF16" => Some(2),
        "U32" | "I32" | "F32" => Some(4),
        "U64" | "I64" | "F64" => Some(8),
        _ => None,
    }
}

#[inline]
fn dim_to_i32(dim: usize, name: &str) -> Result<i32> {
    i32::try_from(dim).with_context(|| format!("Tensor {} dimension {} exceeds i32::MAX", name, dim))
}

impl ShardedSafeTensors {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let model_idx = model_dir.join("model.safetensors.index.json");
        let consolidated_idx = model_dir.join("consolidated.safetensors.index.json");
        let index_path = if model_idx.is_file() {
            Some(model_idx)
        } else if consolidated_idx.is_file() {
            Some(consolidated_idx)
        } else {
            None
        };
        let (shard_names, index_weight_map): (Vec<String>, Option<FxHashMap<String, String>>) =
            if let Some(index_path) = index_path {
                let idx_str = std::fs::read_to_string(&index_path)
                    .with_context(|| format!("Failed to read {:?}", index_path))?;
                let index: SafetensorsIndex = serde_json::from_str(&idx_str)?;
                let mut seen: FxHashMap<String, usize> = FxHashMap::default();
                let mut names: Vec<String> = Vec::new();
                for sf in index.weight_map.values() {
                    if !seen.contains_key(sf) {
                        seen.insert(sf.clone(), names.len());
                        names.push(sf.clone());
                    }
                }
                names.sort();
                (names, Some(index.weight_map))
            } else {
                let mut names: Vec<String> = Vec::new();
                if model_dir.join("model.safetensors").is_file() {
                    names.push("model.safetensors".to_string());
                } else {
                    for entry in std::fs::read_dir(model_dir)
                        .with_context(|| format!("Failed to read {:?}", model_dir))?
                    {
                        let entry = entry?;
                        let fname = entry.file_name().to_string_lossy().into_owned();
                        if fname.ends_with(".safetensors") {
                            names.push(fname);
                        }
                    }
                    names.sort();
                }
                if names.is_empty() {
                    bail!("No model.safetensors.index.json or *.safetensors found in {:?}", model_dir);
                }
                (names, None)
            };

        let mut shard_name_to_id: FxHashMap<String, usize> = FxHashMap::default();
        for (i, s) in shard_names.iter().enumerate() {
            shard_name_to_id.insert(s.clone(), i);
        }

        let mut shards = Vec::with_capacity(shard_names.len());
        for sf in &shard_names {
            let path = model_dir.join(sf);
            let file = File::open(&path).with_context(|| format!("Failed to open {:?}", path))?;
            let mmap = unsafe { Mmap::map(&file)? };
            if mmap.len() < 8 {
                bail!("Shard {:?} too small", path);
            }
            let header_len_u64 = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
            let header_len = usize::try_from(header_len_u64)
                .with_context(|| format!("Shard {:?} header_len {} overflows usize", path, header_len_u64))?;
            let data_start = 8usize
                .checked_add(header_len)
                .with_context(|| format!("Shard {:?} header_len {} overflows data_start", path, header_len))?;
            if data_start > mmap.len() {
                bail!(
                    "Shard {:?} is truncated: header requires {} bytes, file is {} bytes",
                    path,
                    data_start,
                    mmap.len()
                );
            }
            let header_val: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
                .with_context(|| format!("Failed to parse SafeTensors header JSON in {:?}", path))?;
            let mut tensors = FxHashMap::default();
            if let Some(obj) = header_val.as_object() {
                for (k, v) in obj {
                    if k == "__metadata__" {
                        continue;
                    }
                    let meta: TensorMeta = serde_json::from_value(v.clone())
                        .with_context(|| format!("Invalid tensor metadata for {} in {:?}", k, path))?;
                    let [off0, off1] = meta.data_offsets;
                    if off0 > off1 {
                        bail!(
                            "Tensor {} in {:?} has inverted data_offsets [{}, {}]",
                            k,
                            path,
                            off0,
                            off1
                        );
                    }
                    let start = data_start.checked_add(off0).with_context(|| {
                        format!("Tensor {} in {:?} start offset overflows usize", k, path)
                    })?;
                    let end = data_start.checked_add(off1).with_context(|| {
                        format!("Tensor {} in {:?} end offset overflows usize", k, path)
                    })?;
                    if end > mmap.len() {
                        bail!(
                            "Shard {:?} is truncated: tensor {} ends at byte {} (start={}), file is {} bytes",
                            path,
                            k,
                            end,
                            start,
                            mmap.len()
                        );
                    }
                    let actual_bytes = off1 - off0;
                    if let Some(elem_bytes) = dtype_elem_bytes(&meta.dtype) {
                        let mut elem_count: usize = 1;
                        for &d in &meta.shape {
                            elem_count = elem_count.checked_mul(d).with_context(|| {
                                format!("Tensor {} in {:?} shape {:?} overflows element count", k, path, meta.shape)
                            })?;
                        }
                        let expected_bytes = elem_count.checked_mul(elem_bytes).with_context(|| {
                            format!("Tensor {} in {:?} byte size overflows usize", k, path)
                        })?;
                        if actual_bytes != expected_bytes {
                            bail!(
                                "Tensor {} in {:?} byte length mismatch: offsets give {} bytes, but shape {:?} x {} ({}B) = {} bytes",
                                k,
                                path,
                                actual_bytes,
                                meta.shape,
                                meta.dtype,
                                elem_bytes,
                                expected_bytes
                            );
                        }
                    }
                    tensors.insert(k.clone(), meta);
                }
            }
            shards.push(Shard {
                path,
                mmap,
                data_start,
                tensors,
            });
        }

        let mut tensor_to_shard = FxHashMap::default();
        if let Some(wm) = index_weight_map {
            for (k, sf) in wm {
                let &sid = shard_name_to_id
                    .get(&sf)
                    .with_context(|| format!("Index references unknown shard {} for tensor {}", sf, k))?;
                if !shards[sid].tensors.contains_key(&k) {
                    bail!("Index maps tensor {} to shard {}, but shard header does not contain it", k, sf);
                }
                tensor_to_shard.insert(k, sid);
            }
        } else {
            for (sid, shard) in shards.iter().enumerate() {
                for k in shard.tensors.keys() {
                    tensor_to_shard.insert(k.clone(), sid);
                }
            }
        }

        Ok(Self {
            shards,
            tensor_to_shard,
        })
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&[u8], &TensorMeta)> {
        let &sid = self
            .tensor_to_shard
            .get(name)
            .with_context(|| format!("Tensor not found in index: {}", name))?;
        let shard = &self.shards[sid];
        let meta = shard
            .tensors
            .get(name)
            .with_context(|| format!("Tensor metadata missing: {}", name))?;
        let start = shard.data_start + meta.data_offsets[0];
        let end = shard.data_start + meta.data_offsets[1];
        Ok((&shard.mmap[start..end], meta))
    }

    pub fn get_tensor_loc(&self, name: &str) -> Result<(usize, usize, usize)> {
        let &sid = self
            .tensor_to_shard
            .get(name)
            .with_context(|| format!("Tensor not found in index: {}", name))?;
        let shard = &self.shards[sid];
        let meta = shard
            .tensors
            .get(name)
            .with_context(|| format!("Tensor metadata missing: {}", name))?;
        Ok((sid, shard.data_start + meta.data_offsets[0], shard.data_start + meta.data_offsets[1]))
    }

    /// Return the ordered list of shard file paths (indexed by `shard_id`).
    #[allow(dead_code)]
    pub fn shard_paths(&self) -> Vec<std::path::PathBuf> {
        self.shards.iter().map(|s| s.path.clone()).collect()
    }

    /// Optional lookup returning `(shard_id, file_offset, byte_len)` for SSD expert indexing.
    #[allow(dead_code)]
    pub fn try_get_disk_slice(&self, name: &str) -> Option<(usize, u64, usize)> {
        let &sid = self.tensor_to_shard.get(name)?;
        let shard = &self.shards[sid];
        let meta = shard.tensors.get(name)?;
        let start = shard.data_start + meta.data_offsets[0];
        let end = shard.data_start + meta.data_offsets[1];
        Some((sid, start as u64, end - start))
    }

    #[inline]
    pub fn get_slice_by_loc(&self, loc: (usize, usize, usize)) -> &[u8] {
        &self.shards[loc.0].mmap[loc.1..loc.2]
    }

    /// Advise the OS kernel that access to this tensor's mmap range is random (`MADV_RANDOM`),
    /// disabling 128 KiB readahead amplification on small random NVMe reads (e.g. PLE n-gram rows).
    pub fn advise_random(&self, loc: (usize, usize, usize)) -> std::io::Result<()> {
        self.shards[loc.0]
            .mmap
            .advise_range(memmap2::Advice::Random, loc.1, loc.2 - loc.1)
    }

    /// Advise the OS kernel to prefetch this tensor's mmap range into page cache (`MADV_SEQUENTIAL` + `MADV_WILLNEED`).
    pub fn advise_willneed(&self, loc: (usize, usize, usize)) -> std::io::Result<()> {
        let _ = self.shards[loc.0]
            .mmap
            .advise_range(memmap2::Advice::Sequential, loc.1, loc.2 - loc.1);
        self.shards[loc.0]
            .mmap
            .advise_range(memmap2::Advice::WillNeed, loc.1, loc.2 - loc.1)
    }

    /// Advise the OS kernel to asynchronously prefetch a sub-range `[off..off+len)` of a tensor (`MADV_WILLNEED`).
    pub fn advise_willneed_slice(&self, loc: (usize, usize, usize), off: usize, len: usize) -> std::io::Result<()> {
        let base = loc.1.saturating_add(off);
        let end = base.saturating_add(len).min(loc.2);
        if end > base {
            self.shards[loc.0]
                .mmap
                .advise_range(memmap2::Advice::WillNeed, base, end - base)
        } else {
            Ok(())
        }
    }

    pub fn upload_device(&self, name: &str) -> Result<DeviceBuf> {
        let (bytes, _) = self.get_bytes(name)?;
        DeviceBuf::from_bytes(bytes)
    }

    /// Upload a tensor as BF16 on GPU, automatically converting F32 tensors to BF16 if needed.
    pub fn upload_device_bf16(&self, name: &str) -> Result<DeviceBuf> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype == "BF16" {
            DeviceBuf::from_bytes(bytes)
        } else if meta.dtype == "F32" {
            let n = bytes.len() / 4;
            let mut out = Vec::with_capacity(n * 2);
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            }
            DeviceBuf::from_bytes(&out)
        } else {
            bail!("upload_device_bf16 expects BF16 or F32 tensor, got {} for {}", meta.dtype, name);
        }
    }

    pub fn upload_device_fp8(&self, name: &str) -> Result<Fp8Weight> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "BF16" || meta.shape.len() != 2 {
            bail!(
                "upload_device_fp8 expects 2D BF16 tensor, got {} {:?} for {}",
                meta.dtype,
                meta.shape,
                name
            );
        }
        let n = dim_to_i32(meta.shape[0], name)?;
        let k = dim_to_i32(meta.shape[1], name)?;
        let tmp_bf16 = DeviceBuf::from_bytes(bytes)?;
        let data = DeviceBuf::alloc((n as usize) * (k as usize))?;
        let scale = DeviceBuf::alloc((n as usize) * 4)?;
        unsafe {
            launch_quantize_bf16_to_fp8_rowwise(
                tmp_bf16.as_ptr(),
                data.as_mut_u8_ptr(),
                scale.as_mut_f32_ptr(),
                n,
                k,
            );
        }
        let (mx_data, mx_scale) = if (k & 31) == 0 && (n & 15) == 0 && n < 8192 && k < 8192 {
            let num_k_tiles = ((k as usize / 32) + 3) / 4;
            let sc_bytes = ((n as usize + 127) / 128) * num_k_tiles * 512;
            let mxd = DeviceBuf::alloc((n as usize) * (k as usize))?;
            let mxs = DeviceBuf::alloc(sc_bytes)?;
            unsafe {
                crate::cuda::launch_quantize_bf16_to_mxfp8_swizzle(
                    tmp_bf16.as_ptr(),
                    mxd.as_mut_u8_ptr(),
                    mxs.as_mut_u8_ptr(),
                    n,
                    k,
                );
            }
            (Some(mxd), Some(mxs))
        } else {
            (None, None)
        };
        crate::cuda::sync()?;
        Ok(Fp8Weight { data, scale, mx_data, mx_scale, n, k })
    }

    pub fn upload_device_nvfp4(&self, name: &str) -> Result<Nvfp4Weight> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "BF16" || meta.shape.len() != 2 || meta.shape[1] % 16 != 0 {
            bail!(
                "upload_device_nvfp4 expects 2D BF16 tensor with K%16==0, got {} {:?} for {}",
                meta.dtype,
                meta.shape,
                name
            );
        }
        let n = dim_to_i32(meta.shape[0], name)?;
        let k = dim_to_i32(meta.shape[1], name)?;
        let tmp_bf16 = DeviceBuf::from_bytes(bytes)?;
        let data = DeviceBuf::alloc((n as usize) * (k as usize / 2))?;
        let scale_fp8 = DeviceBuf::alloc((n as usize) * (k as usize / 16))?;
        let scale_fp8_swz = DeviceBuf::alloc(swizzled_scale_bytes(n as usize, k as usize / 16))?;
        let row_scale = DeviceBuf::alloc((n as usize) * 4)?;
        unsafe {
            launch_quantize_bf16_to_nvfp4_group16(
                tmp_bf16.as_ptr(),
                data.as_mut_u8_ptr(),
                scale_fp8.as_mut_u8_ptr(),
                row_scale.as_mut_f32_ptr(),
                n,
                k,
            );
            launch_swizzle_fp8_scales(scale_fp8.as_u8_ptr(), scale_fp8_swz.as_mut_u8_ptr(), n, k / 16);
        }
        crate::cuda::sync()?;
        Ok(Nvfp4Weight { data, scale_fp8, scale_fp8_swz, row_scale, wm: None, sm: None, n, k })
    }

    /// Upload NVFP4 weight repacked for W4A16 MMA (`launch_muse_nvfp4_mma_gemm`, `M <= 64`) when
    /// `N % 32 == 0 && K % 128 == 0`, dropping unused `data`, `scale_fp8`, and `scale_fp8_swz`
    /// (~160-250 MiB VRAM saved on NemoChonk Dual layers + zero FP4 activation quantization!).
    pub fn upload_device_nvfp4_mma(&self, name: &str) -> Result<Nvfp4Weight> {
        self.upload_device_nvfp4_mma_ex(name, false)
    }

    pub fn upload_device_nvfp4_mma_ex(&self, name: &str, keep_lt: bool) -> Result<Nvfp4Weight> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "BF16" || meta.shape.len() != 2 || meta.shape[1] % 16 != 0 {
            bail!(
                "upload_device_nvfp4_mma expects 2D BF16 tensor with K%16==0, got {} {:?} for {}",
                meta.dtype,
                meta.shape,
                name
            );
        }
        let n = dim_to_i32(meta.shape[0], name)?;
        let k = dim_to_i32(meta.shape[1], name)?;
        if (n & 31) != 0 || (k & 127) != 0 {
            return self.upload_device_nvfp4(name);
        }
        let tmp_bf16 = DeviceBuf::from_bytes(bytes)?;
        let tmp_data = DeviceBuf::alloc((n as usize) * (k as usize / 2))?;
        let tmp_sc = DeviceBuf::alloc((n as usize) * (k as usize / 16))?;
        let row_scale = DeviceBuf::alloc((n as usize) * 4)?;
        let wm = DeviceBuf::alloc((n as usize) * (k as usize / 2))?;
        let sm = DeviceBuf::alloc((n as usize) * (k as usize / 16))?;
        let scale_fp8_swz = if keep_lt {
            DeviceBuf::alloc(swizzled_scale_bytes(n as usize, k as usize / 16))?
        } else {
            DeviceBuf::alloc(16)?
        };
        unsafe {
            launch_quantize_bf16_to_nvfp4_group16(
                tmp_bf16.as_ptr(),
                tmp_data.as_mut_u8_ptr(),
                tmp_sc.as_mut_u8_ptr(),
                row_scale.as_mut_f32_ptr(),
                n,
                k,
            );
            crate::cuda::launch_muse_repack_mma(
                tmp_data.as_u8_ptr(),
                tmp_sc.as_u8_ptr(),
                wm.as_mut_u8_ptr(),
                sm.as_mut_u8_ptr(),
                n,
                k,
            );
            if keep_lt {
                launch_swizzle_fp8_scales(tmp_sc.as_u8_ptr(), scale_fp8_swz.as_mut_u8_ptr(), n, k / 16);
            }
        }
        crate::cuda::sync()?;
        Ok(Nvfp4Weight {
            data: if keep_lt { tmp_data } else { DeviceBuf::alloc(16)? },
            scale_fp8: if keep_lt { tmp_sc } else { DeviceBuf::alloc(16)? },
            scale_fp8_swz,
            row_scale,
            wm: Some(wm),
            sm: Some(sm),
            n,
            k,
        })
    }

    pub fn upload_device_dual_with_lt(&self, name: &str) -> Result<LinearWeight> {
        let fp8 = self.upload_device_fp8(name)?;
        let nvfp4 = self.upload_device_nvfp4_mma_ex(name, true)?;
        Ok(LinearWeight::Dual { fp8, nvfp4 })
    }

    pub fn upload_device_linear(&self, name: &str, dtype: LinearDtype) -> Result<LinearWeight> {
        match dtype {
            LinearDtype::Nvfp4 => Ok(LinearWeight::Nvfp4(self.upload_device_nvfp4(name)?)),
            LinearDtype::Fp8 => Ok(LinearWeight::Fp8(self.upload_device_fp8(name)?)),
            LinearDtype::Bf16 => {
                let (bytes, meta) = self.get_bytes(name)?;
                if meta.dtype != "BF16" || meta.shape.len() != 2 {
                    bail!("upload_device_linear(bf16) expects 2D BF16 tensor, got {} {:?} for {}", meta.dtype, meta.shape, name);
                }
                let data = DeviceBuf::from_bytes(bytes)?;
                Ok(LinearWeight::Bf16 { data, n: meta.shape[0] as i32, k: meta.shape[1] as i32 })
            }
            LinearDtype::Q2Bf16 => {
                let (bytes, meta) = self.get_bytes(name)?;
                if meta.dtype != "BF16" || meta.shape.len() != 2 || meta.shape[1] % 64 != 0 {
                    bail!("upload_device_linear(q2bf16) expects 2D BF16 tensor with K%64==0, got {} {:?} for {}", meta.dtype, meta.shape, name);
                }
                let n = meta.shape[0] as i32;
                let k = meta.shape[1] as i32;
                let bf16_data = DeviceBuf::from_bytes(bytes)?;
                let q2_data = DeviceBuf::alloc((n as usize) * (k as usize / 4))?;
                let q2_scale = DeviceBuf::alloc((n as usize) * (k as usize / 64) * 2)?;
                unsafe {
                    launch_quantize_bf16_to_q2_group64(bf16_data.as_ptr(), q2_data.as_mut_u8_ptr(), q2_scale.as_mut_ptr(), n, k);
                }
                crate::cuda::sync()?;
                Ok(LinearWeight::Q2Bf16 { q2_data, q2_scale, bf16_data, n, k })
            }
            LinearDtype::Dual => {
                let fp8 = self.upload_device_fp8(name)?;
                let nvfp4 = self.upload_device_nvfp4_mma(name)?;
                Ok(LinearWeight::Dual { fp8, nvfp4 })
            }
        }
    }

    /// Load a ModelOpt pre-quantized linear projection (`prefix.weight`):
    /// auto-detects `U8` (NVFP4 + `weight_scale` + `weight_scale_2`), `F8_E4M3` (FP8 + `weight_scale`), or `BF16`.
    pub fn upload_device_linear_prequant(&self, prefix: &str) -> Result<LinearWeight> {
        let w_name = format!("{}.weight", prefix);
        let (bytes, meta) = self.get_bytes(&w_name)?;
        if meta.shape.len() != 2 {
            bail!("Expected 2D weight for {}, got {:?}", w_name, meta.shape);
        }
        match meta.dtype.as_str() {
            "U8" => {
                // ModelOpt NVFP4: weight is [N, K/2] U8, weight_scale is [N, K/16] F8_E4M3, weight_scale_2 is F32 scalar
                let n = dim_to_i32(meta.shape[0], &w_name)?;
                let k = dim_to_i32(
                    meta.shape[1].checked_mul(2).with_context(|| format!("NVFP4 K overflow for {}", w_name))?,
                    &w_name,
                )?;
                let data = DeviceBuf::from_bytes(bytes)?;
                let (sc_bytes, sc_meta) = self.get_bytes(&format!("{}.weight_scale", prefix))?;
                if sc_meta.dtype != "F8_E4M3" {
                    bail!("Expected F8_E4M3 weight_scale for {}, got {}", prefix, sc_meta.dtype);
                }
                let scale_fp8 = DeviceBuf::from_bytes(sc_bytes)?;
                let scale_fp8_swz = DeviceBuf::alloc(swizzled_scale_bytes(n as usize, k as usize / 16))?;
                unsafe {
                    launch_swizzle_fp8_scales(
                        scale_fp8.as_u8_ptr(),
                        scale_fp8_swz.as_mut_u8_ptr(),
                        n,
                        k / 16,
                    );
                }
                let s2_name = format!("{}.weight_scale_2", prefix);
                let s2 = self
                    .read_f32_scalar(&s2_name)
                    .with_context(|| format!("Missing required NVFP4 global scale tensor {}", s2_name))?;
                let row_scales = vec![s2; n as usize];
                let row_scale = DeviceBuf::from_slice(&row_scales)?;
                crate::cuda::sync()?;
                Ok(LinearWeight::Nvfp4(Nvfp4Weight {
                    data,
                    scale_fp8,
                    scale_fp8_swz,
                    row_scale,
                    wm: None,
                    sm: None,
                    n,
                    k,
                }))
            }
            "F8_E4M3" => {
                // ModelOpt FP8: weight is [N, K] F8_E4M3, weight_scale is F32 scalar (or [N] per-row)
                let n = dim_to_i32(meta.shape[0], &w_name)?;
                let k = dim_to_i32(meta.shape[1], &w_name)?;
                let data = DeviceBuf::from_bytes(bytes)?;
                let sc_name = format!("{}.weight_scale", prefix);
                let scale = if let Ok((sc_bytes, sc_meta)) = self.get_bytes(&sc_name) {
                    if sc_meta.shape.iter().product::<usize>() == n as usize && sc_meta.dtype == "F32" {
                        DeviceBuf::from_bytes(sc_bytes)?
                    } else {
                        let s = self.read_f32_scalar(&sc_name)?;
                        let row_scales = vec![s; n as usize];
                        DeviceBuf::from_slice(&row_scales)?
                    }
                } else {
                    let row_scales = vec![1.0f32; n as usize];
                    DeviceBuf::from_slice(&row_scales)?
                };
                Ok(LinearWeight::Fp8(Fp8Weight {
                    data,
                    scale,
                    mx_data: None,
                    mx_scale: None,
                    n,
                    k,
                }))
            }
            "BF16" => {
                let data = DeviceBuf::from_bytes(bytes)?;
                Ok(LinearWeight::Bf16 {
                    data,
                    n: meta.shape[0] as i32,
                    k: meta.shape[1] as i32,
                })
            }
            other => bail!("Unsupported prequant weight dtype '{}' for {}", other, w_name),
        }
    }

    pub fn read_f32_scalar(&self, name: &str) -> Result<f32> {
        let (bytes, meta) = self.get_bytes(name)?;
        match meta.dtype.as_str() {
            "F32" if bytes.len() >= 4 => Ok(f32::from_le_bytes(bytes[0..4].try_into().unwrap())),
            "BF16" if bytes.len() >= 2 => {
                let bits = u16::from_le_bytes(bytes[0..2].try_into().unwrap()) as u32;
                Ok(f32::from_bits(bits << 16))
            }
            _ => bail!("Expected F32/BF16 scalar for {}, got {} ({}B)", name, meta.dtype, bytes.len()),
        }
    }

    pub fn read_i64_vec(&self, name: &str) -> Result<Vec<i64>> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "I64" || bytes.len() % 8 != 0 {
            bail!("Expected I64 vec for {}, got {}", name, meta.dtype);
        }
        let mut out = Vec::with_capacity(bytes.len() / 8);
        for chunk in bytes.chunks_exact(8) {
            out.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    /// Load a native Blackwell MXFP8 linear weight (`prefix.weight` F8_E4M3 `[N, K]`
    /// + `prefix.qscale_weight` U8 UE8M0 `[N, K/32]`).
    pub fn upload_device_mxfp8(&self, prefix: &str) -> Result<Mxfp8Weight> {
        let w_name = format!("{}.weight", prefix);
        let s_name = format!("{}.qscale_weight", prefix);
        let (w_bytes, w_meta) = self.get_bytes(&w_name)?;
        if w_meta.shape.len() != 2 || w_meta.dtype != "F8_E4M3" {
            bail!(
                "Expected 2D F8_E4M3 for {}, got {} {:?}",
                w_name,
                w_meta.dtype,
                w_meta.shape
            );
        }
        let (s_bytes, s_meta) = self.get_bytes(&s_name)?;
        if s_meta.shape.len() != 2 || s_meta.dtype != "U8" {
            bail!(
                "Expected 2D U8 UE8M0 scale for {}, got {} {:?}",
                s_name,
                s_meta.dtype,
                s_meta.shape
            );
        }
        let n = w_meta.shape[0] as i32;
        let k = w_meta.shape[1] as i32;
        Ok(Mxfp8Weight {
            data: DeviceBuf::from_bytes(w_bytes)?,
            scale_ue8m0: DeviceBuf::from_bytes(s_bytes)?,
            n,
            k,
        })
    }

    /// Load a single native Blackwell MXFP4 linear weight (`prefix.weight` U8 `[N, K/2]`
    /// + `prefix.weight_scale` U8 UE8M0 `[N, K/32]`).
    pub fn upload_device_mxfp4(&self, prefix: &str) -> Result<Mxfp4Weight> {
        let w_name = format!("{}.weight", prefix);
        let s_name = format!("{}.weight_scale", prefix);
        let (w_bytes, w_meta) = self.get_bytes(&w_name)?;
        if w_meta.shape.len() != 2 || w_meta.dtype != "U8" {
            bail!(
                "Expected 2D U8 packed FP4 for {}, got {} {:?}",
                w_name,
                w_meta.dtype,
                w_meta.shape
            );
        }
        let (s_bytes, s_meta) = self.get_bytes(&s_name)?;
        if s_meta.shape.len() != 2 || s_meta.dtype != "U8" {
            bail!(
                "Expected 2D U8 UE8M0 scale for {}, got {} {:?}",
                s_name,
                s_meta.dtype,
                s_meta.shape
            );
        }
        let n = w_meta.shape[0] as i32;
        let k = (w_meta.shape[1] * 2) as i32;
        Ok(Mxfp4Weight {
            data: DeviceBuf::from_bytes(w_bytes)?,
            scale_ue8m0: DeviceBuf::from_bytes(s_bytes)?,
            n,
            k,
        })
    }

    /// Pack `num_experts` MXFP4 expert weights (`{layer_prefix}.experts.{e}.{proj}.{weight,weight_scale}`)
    /// into two contiguous GPU buffers: `[E, N, K/2]` U8 data + `[E, N, K/32]` U8 UE8M0 scales.
    pub fn upload_device_mxfp4_experts_stacked(
        &self,
        layer_prefix: &str,
        proj: &str,
        num_experts: usize,
    ) -> Result<Mxfp4Weight> {
        let first_w = format!("{}.experts.0.{}.weight", layer_prefix, proj);
        let first_s = format!("{}.experts.0.{}.weight_scale", layer_prefix, proj);
        let (w0, wm0) = self.get_bytes(&first_w)?;
        let (s0, sm0) = self.get_bytes(&first_s)?;
        if wm0.shape.len() != 2 || wm0.dtype != "U8" {
            bail!("Expected 2D U8 MXFP4 for {}, got {} {:?}", first_w, wm0.dtype, wm0.shape);
        }
        if sm0.shape.len() != 2 || sm0.dtype != "U8" {
            bail!("Expected 2D U8 UE8M0 scale for {}, got {} {:?}", first_s, sm0.dtype, sm0.shape);
        }
        let n = wm0.shape[0] as i32;
        let k = (wm0.shape[1] * 2) as i32;
        let w_stride = w0.len();
        let s_stride = s0.len();

        let data_buf = DeviceBuf::alloc(num_experts * w_stride)?;
        let scale_buf = DeviceBuf::alloc(num_experts * s_stride)?;
        data_buf.copy_from_host_offset(0, w0)?;
        scale_buf.copy_from_host_offset(0, s0)?;

        for e in 1..num_experts {
            let wn = format!("{}.experts.{}.{}.weight", layer_prefix, e, proj);
            let sn = format!("{}.experts.{}.{}.weight_scale", layer_prefix, e, proj);
            let (wb, _) = self.get_bytes(&wn)?;
            let (sb, _) = self.get_bytes(&sn)?;
            data_buf.copy_from_host_offset(e * w_stride, wb)?;
            scale_buf.copy_from_host_offset(e * s_stride, sb)?;
        }
        Ok(Mxfp4Weight {
            data: data_buf,
            scale_ue8m0: scale_buf,
            n,
            k,
        })
    }
}

/// Native Blackwell MXFP8 linear weight (F8_E4M3 `[N, K]` + UE8M0 block-32 scale `[N, K/32]`).
pub struct Mxfp8Weight {
    pub data: DeviceBuf,
    pub scale_ue8m0: DeviceBuf,
    pub n: i32,
    pub k: i32,
}

/// Native Blackwell MXFP4 linear weight (packed E2M1 U8 `[N, K/2]` + UE8M0 block-32 scale `[N, K/32]`).
/// When stacked across experts, `data` holds `[E, N, K/2]` and `scale_ue8m0` holds `[E, N, K/32]`.
pub struct Mxfp4Weight {
    pub data: DeviceBuf,
    pub scale_ue8m0: DeviceBuf,
    pub n: i32,
    pub k: i32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tortoise_st_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(dir: &Path, header_json: &str, payload: &[u8]) {
        let mut f = File::create(dir.join("model.safetensors")).unwrap();
        let hdr = header_json.as_bytes();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr).unwrap();
        f.write_all(payload).unwrap();
    }

    #[test]
    fn open_valid_safetensors_succeeds() {
        let dir = make_temp_dir("valid");
        let hdr = r#"{"w":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
        write_safetensors(&dir, hdr, &[0u8; 16]);
        let st = ShardedSafeTensors::open(&dir).expect("valid safetensors should open");
        let (bytes, meta) = st.get_bytes("w").unwrap();
        assert_eq!(bytes.len(), 16);
        assert_eq!(meta.shape, vec![2, 4]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_rejects_truncated_tensor_data() {
        let dir = make_temp_dir("trunc");
        let hdr = r#"{"w":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
        write_safetensors(&dir, hdr, &[0u8; 8]);
        let err = ShardedSafeTensors::open(&dir).err().expect("truncated file must fail");
        assert!(err.to_string().contains("truncated"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_rejects_size_mismatch_vs_shape() {
        let dir = make_temp_dir("mismatch");
        let hdr = r#"{"w":{"dtype":"F32","shape":[2,4],"data_offsets":[0,16]}}"#;
        write_safetensors(&dir, hdr, &[0u8; 16]);
        let err = ShardedSafeTensors::open(&dir).err().expect("shape/offset mismatch must fail");
        assert!(err.to_string().contains("byte length mismatch"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_rejects_overflowing_header_len() {
        let dir = make_temp_dir("overflow");
        let mut f = File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&u64::MAX.to_le_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
        let err = ShardedSafeTensors::open(&dir).err().expect("overflowing header_len must fail");
        assert!(err.to_string().contains("overflow"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
