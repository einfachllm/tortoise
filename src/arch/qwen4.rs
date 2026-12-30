use anyhow::{bail, Result};
use half::bf16;
use rand::Rng;
use rustc_hash::FxHashMap;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use tracing::info;

use crate::config::ModelConfig;
use crate::cuda::*;
use crate::dflash2::{DFLASH_BLOCK_SIZE, DFLASH_EXP_CAPTURE_AT_LAYERS, DFLASH_TARGET_LAYERS};
use crate::expert_cache::{
    index_experts_from_safetensors, ExpertStorageMode, GpuExpertPoolSink, GpuExpertSlotBuffers,
    SsdExpertCache,
};
use crate::safetensors::{DenseSchedule, LinearDtype, LinearWeight, ShardedSafeTensors};
use crate::tokenizer::ENDOFTEXT_ID;

// ============================================================================
// Qwen4-35B-A3B-NVFP4 Exact Architecture Constants
// ============================================================================
pub const H: usize = 2048;
pub const HC_COUNT: usize = 4;
pub const HC_DIM: usize = H * HC_COUNT; // 8192
pub const HC_LOWRANK: usize = 256;
pub const NUM_LAYERS: usize = 40;
pub const VOCAB_SIZE: usize = 248320;
pub const MAX_BATCH_VERIFY_T: usize = 64;
pub const MAX_VERIFY_K: usize = 32;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;

// Gated DeltaNet (30 linear_attention layers: i % 4 != 3)
pub const GDN_K_HEADS: usize = 16;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_QKV_DIM: usize = GDN_K_HEADS * GDN_HEAD_DIM * 2 + GDN_V_HEADS * GDN_HEAD_DIM; // 8192
pub const GDN_V_DIM: usize = GDN_V_HEADS * GDN_HEAD_DIM; // 4096

// Qwen Sparse Attention (10 full_attention layers: i % 4 == 3)
pub const QSA_Q_HEADS: usize = 16;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_Q_DIM: usize = QSA_Q_HEADS * QSA_HEAD_DIM; // 4096
pub const QSA_KV_DIM: usize = QSA_KV_HEADS * QSA_HEAD_DIM; // 512
pub const QSA_IDX_HEAD_DIM: usize = 128;
pub const QSA_IDX_Q_DIM: usize = 4 * QSA_IDX_HEAD_DIM; // 512
pub const QSA_IDX_QK_DIM: usize = 5 * QSA_IDX_HEAD_DIM; // 640
pub const QSA_IDX_MAX_BLOCKS: usize = 65536; // 262144 / 4

// MoE (all 40 layers)
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const MOE_INTER: usize = 512;
pub const SHARED_INTER: usize = 512;

// PLE (layer 1 only)
pub const PLE_LAYER_IDX: usize = 1;
pub const PLE_NGRAM_SHARDS: usize = 128;
pub const PLE_SHARD_ROWS: usize = 1_250_028;
pub const PLE_HEAD_DIM: usize = 128;
pub const PLE_CONV_STATE_LEN: usize = 9; // (4 - 1) * 3

pub const PREFILL_CHUNK: usize = 1024;

/// `TORTOISE_MOE_CPU_ROUTE=1`: build prefill MoE routing with the old host counting sort (A/B testing).
fn moe_cpu_route() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TORTOISE_MOE_CPU_ROUTE").is_some())
}

#[inline]
pub fn is_full_attn_layer(layer_idx: usize) -> bool {
    layer_idx % 4 == 3
}

// Fast FP8 E4M3FN lookup table on CPU for zero-copy PLE n-gram gather
fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256usize {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0f;
        let man = b & 0x07;
        let val = if exp == 0 {
            // subnormal: 2^-6 * (man / 8)
            (man as f32) * 2.0f32.powi(-9)
        } else if exp == 15 && man == 7 {
            0.0 // NaN
        } else {
            (1.0 + (man as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
        };
        lut[b] = sign * val;
    }
    lut
}

fn build_fp8_e4m3_bf16_lut(scale: f32) -> [u16; 256] {
    let f32_lut = build_fp8_e4m3_lut();
    let mut out = [0u16; 256];
    for b in 0..256usize {
        out[b] = bf16::from_f32(f32_lut[b] * scale).to_bits();
    }
    out
}

const PLE_NF4_MAGIC: &[u8; 8] = b"TORTPLE4";
const PLE_NF4_HEADER_BYTES: usize = 64;
const PLE_NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.39491749,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

#[inline(always)]
fn quantize_nf4_unit(v: f32) -> u8 {
    if v < 0.03979015 {
        if v < -0.33967944 {
            if v < -0.61063293 {
                if v < -0.8480964 { 0 } else { 1 }
            } else if v < -0.45999527 {
                2
            } else {
                3
            }
        } else if v < -0.13791174 {
            if v < -0.2346074 { 4 } else { 5 }
        } else if v < -0.04552502 {
            6
        } else {
            7
        }
    } else if v < 0.38931254 {
        if v < 0.20352125 {
            if v < 0.12025525 { 8 } else { 9 }
        } else if v < 0.29201377 {
            10
        } else {
            11
        }
    } else if v < 0.64278692 {
        if v < 0.50166342 { 12 } else { 13 }
    } else if v < 0.86147842 {
        14
    } else {
        15
    }
}

// 0 = unset (default true), 1 = force false (FP8), 2 = force true (Q4/NF4)
static PLE_Q4_OVERRIDE: AtomicU8 = AtomicU8::new(0);
static KV_Q4_OVERRIDE: AtomicU8 = AtomicU8::new(0);

pub fn set_ple_q4_enabled(enabled: bool) {
    PLE_Q4_OVERRIDE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
}

pub fn set_kv_q4_enabled(enabled: bool) {
    KV_Q4_OVERRIDE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
}

pub fn ple_q4_enabled() -> bool {
    if let Ok(v) = std::env::var("TORTOISE_PLE_Q4") {
        return !matches!(
            v.to_ascii_lowercase().as_str(),
            "0" | "false" | "fp8" | "off" | "no"
        );
    }
    match PLE_Q4_OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => false, // Default: lossless shipped FP8 PLE Engram
    }
}

pub fn kv_q4_enabled() -> bool {
    if let Ok(v) = std::env::var("TORTOISE_KV_Q4") {
        return !matches!(
            v.to_ascii_lowercase().as_str(),
            "0" | "false" | "fp8" | "off" | "no"
        );
    }
    match KV_Q4_OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => false, // Default: FP8 QSA KV (preserves 10/12 Quality & full DFlash2 speed); opt-in --kv-dtype q4 for -50% KV VRAM
    }
}

fn validate_ple_nf4_header(
    mmap: &memmap2::Mmap,
    shard_rows: usize,
    head_dim: usize,
    ngram_scale: f32,
) -> bool {
    let row_stride = 2 + head_dim / 2;
    let expected_len = PLE_NF4_HEADER_BYTES + PLE_NGRAM_SHARDS * shard_rows * row_stride;
    if mmap.len() != expected_len || mmap.len() < PLE_NF4_HEADER_BYTES {
        return false;
    }
    if &mmap[0..8] != PLE_NF4_MAGIC {
        return false;
    }
    let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
    let num_shards = u32::from_le_bytes(mmap[12..16].try_into().unwrap());
    let f_shard_rows = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
    let f_head_dim = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;
    let f_scale_bits = u32::from_le_bytes(mmap[32..36].try_into().unwrap());
    version == 1
        && num_shards as usize == PLE_NGRAM_SHARDS
        && f_shard_rows == shard_rows
        && f_head_dim == head_dim
        && f_scale_bits == ngram_scale.to_bits()
}

fn load_or_build_ple_nf4(
    model_dir: &Path,
    st: &ShardedSafeTensors,
    shard_locs: &[(usize, usize, usize); PLE_NGRAM_SHARDS],
    shard_rows: usize,
    head_dim: usize,
    ngram_scale: f32,
) -> Result<(memmap2::Mmap, usize, PathBuf)> {
    anyhow::ensure!(head_dim % 2 == 0, "PLE NF4 requires even head_dim, got {}", head_dim);
    let row_stride = 2 + head_dim / 2;
    let cache_path = model_dir.join("ple_ngram_nf4.bin");

    if let Ok(file) = File::open(&cache_path) {
        if let Ok(mmap) = unsafe { memmap2::Mmap::map(&file) } {
            if validate_ple_nf4_header(&mmap, shard_rows, head_dim, ngram_scale) {
                info!(
                    "Loaded cached 4-bit NF4 PLE Engram table from {} ({:.2} GiB)",
                    cache_path.display(),
                    mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0)
                );
                return Ok((mmap, row_stride, cache_path));
            }
        }
    }

    let total_rows = PLE_NGRAM_SHARDS * shard_rows;
    let total_bytes = PLE_NF4_HEADER_BYTES + total_rows * row_stride;
    let tmp_path = model_dir.join("ple_ngram_nf4.bin.tmp");
    let t0 = std::time::Instant::now();
    info!(
        "Building 4-bit NF4 PLE Engram cache at {} ({:.2} GiB from 128 FP8 shards, one-time)...",
        cache_path.display(),
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)?;
    file.set_len(total_bytes as u64)?;
    let mut mmap_mut = unsafe { memmap2::MmapMut::map_mut(&file)? };

    // Write 64-byte header
    mmap_mut[0..PLE_NF4_HEADER_BYTES].fill(0);
    mmap_mut[0..8].copy_from_slice(PLE_NF4_MAGIC);
    mmap_mut[8..12].copy_from_slice(&1u32.to_le_bytes());
    mmap_mut[12..16].copy_from_slice(&(PLE_NGRAM_SHARDS as u32).to_le_bytes());
    mmap_mut[16..24].copy_from_slice(&(shard_rows as u64).to_le_bytes());
    mmap_mut[24..32].copy_from_slice(&(head_dim as u64).to_le_bytes());
    mmap_mut[32..36].copy_from_slice(&ngram_scale.to_bits().to_le_bytes());

    let fp8_f32_lut = build_fp8_e4m3_lut();
    let body_ptr = unsafe { mmap_mut.as_mut_ptr().add(PLE_NF4_HEADER_BYTES) } as usize;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(20))
        .unwrap_or(8);

    std::thread::scope(|scope| {
        for tid in 0..n_threads {
            scope.spawn(move || {
                let mut row_vals = vec![0.0f32; head_dim];
                let mut s = tid;
                while s < PLE_NGRAM_SHARDS {
                    let src = st.get_slice_by_loc(shard_locs[s]);
                    let shard_dst_base =
                        (body_ptr as *mut u8).wrapping_add(s * shard_rows * row_stride);
                    for r in 0..shard_rows {
                        let s_row = &src[r * head_dim..(r + 1) * head_dim];
                        let mut amax = 0.0f32;
                        for d in 0..head_dim {
                            let v = fp8_f32_lut[s_row[d] as usize];
                            row_vals[d] = v;
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let inv_amax = if amax > 1e-12 { 1.0f32 / amax } else { 0.0f32 };
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                shard_dst_base.add(r * row_stride),
                                row_stride,
                            )
                        };
                        let scale_bits = bf16::from_f32(amax * ngram_scale).to_bits();
                        dst[0..2].copy_from_slice(&scale_bits.to_le_bytes());
                        for j in 0..(head_dim / 2) {
                            let q0 = quantize_nf4_unit(row_vals[j * 2] * inv_amax);
                            let q1 = quantize_nf4_unit(row_vals[j * 2 + 1] * inv_amax);
                            dst[2 + j] = q0 | (q1 << 4);
                        }
                    }
                    s += n_threads;
                }
            });
        }
    });

    mmap_mut.flush()?;
    drop(mmap_mut);
    drop(file);
    std::fs::rename(&tmp_path, &cache_path)?;
    let dt = t0.elapsed().as_secs_f64();
    info!(
        "Built 4-bit NF4 PLE Engram cache in {:.2} s ({:.2} GiB, saved {:.2} GiB vs FP8)",
        dt,
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        (PLE_NGRAM_SHARDS * shard_rows * head_dim - total_bytes) as f64
            / (1024.0 * 1024.0 * 1024.0),
    );
    let ro_file = File::open(&cache_path)?;
    let mmap = unsafe { memmap2::Mmap::map(&ro_file)? };
    Ok((mmap, row_stride, cache_path))
}

#[derive(Clone, Copy)]
struct PleGatherJob {
    st: usize,       // *const ShardedSafeTensors
    ple: usize,      // *const PleWeights
    mixes: usize,    // *const (i64, i64)
    out_bf16: usize, // *mut u16
    t_len: usize,
    h_dim: usize,
}

struct PlePoolShared {
    state: Mutex<(u64, bool, Option<PleGatherJob>)>, // (generation, shutdown, job)
    cv_work: Condvar,
    done_count: AtomicUsize,
}

/// Persistent lightweight worker pool for parallel NVMe mmap PLE n-gram gathers
/// (achieves NVMe Queue Depth ~16 on random 4 KiB page faults with ~10 us wakeup).
pub struct PleWorkerPool {
    num_threads: usize, // total threads including caller (1 + workers.len())
    shared: Arc<PlePoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl PleWorkerPool {
    fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new(PlePoolShared {
            state: Mutex::new((0, false, None)),
            cv_work: Condvar::new(),
            done_count: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));
        for tid in 1..num_threads {
            let shared_w = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("ple-io-{}", tid))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let job = {
                            let mut guard = shared_w.state.lock().unwrap();
                            while guard.0 == seen_gen && !guard.1 {
                                guard = shared_w.cv_work.wait(guard).unwrap();
                            }
                            if guard.1 {
                                break;
                            }
                            seen_gen = guard.0;
                            guard.2.unwrap()
                        };
                        unsafe {
                            Self::run_slice(job, tid, num_threads);
                        }
                        shared_w.done_count.fetch_add(1, Ordering::Release);
                    }
                })
                .expect("failed to spawn PLE I/O worker");
            workers.push(handle);
        }
        Self {
            num_threads,
            shared,
            workers,
        }
    }

    #[inline]
    unsafe fn run_slice(job: PleGatherJob, tid: usize, num_threads: usize) {
        let st = &*(job.st as *const ShardedSafeTensors);
        let ple = &*(job.ple as *const PleWeights);
        let mixes = std::slice::from_raw_parts(job.mixes as *const (i64, i64), job.t_len);
        let out_ptr = job.out_bf16 as *mut u16;
        let shard_rows = ple.shard_rows;
        let head_dim = ple.head_dim;
        let sizes = &ple.head_vocab_sizes;
        let offs = &ple.head_offsets;
        let lut = &ple.fp8_bf16_lut;
        let total_tasks = job.t_len * 16;

        let mut task = tid;
        if let Some(ref nf4_mmap) = ple.nf4_mmap {
            let row_stride = ple.nf4_row_stride;
            let base = nf4_mmap.as_ptr().add(PLE_NF4_HEADER_BYTES);
            let half_dim = head_dim >> 1;
            while task < total_tasks {
                let ti = task >> 4;
                let h = task & 15;
                let (mix2, mix3) = mixes[ti];
                let mixed = if h < 8 { mix2 } else { mix3 };
                let rem = mixed.rem_euclid(sizes[h]);
                let global_row = (rem + offs[h]) as usize;
                let row = std::slice::from_raw_parts(base.add(global_row * row_stride), row_stride);
                let scale = bf16::from_bits(u16::from_le_bytes([row[0], row[1]])).to_f32();
                let mut rlut = [0u16; 16];
                for k in 0..16 {
                    rlut[k] = bf16::from_f32(PLE_NF4_LEVELS[k] * scale).to_bits();
                }
                let dst_h = std::slice::from_raw_parts_mut(
                    out_ptr.add(ti * job.h_dim + h * head_dim),
                    head_dim,
                );
                let packed = &row[2..];
                for j in 0..half_dim {
                    let b = packed[j];
                    dst_h[j * 2] = rlut[(b & 0x0F) as usize];
                    dst_h[j * 2 + 1] = rlut[(b >> 4) as usize];
                }
                task += num_threads;
            }
            return;
        }
        while task < total_tasks {
            let ti = task >> 4;
            let h = task & 15;
            let (mix2, mix3) = mixes[ti];
            let mixed = if h < 8 { mix2 } else { mix3 };
            let rem = mixed.rem_euclid(sizes[h]);
            let global_row = (rem + offs[h]) as usize;
            let shard_id = global_row / shard_rows;
            let local_row = global_row % shard_rows;
            let shard = st.get_slice_by_loc(ple.shard_locs[shard_id]);
            let row_bytes = &shard[local_row * head_dim..(local_row + 1) * head_dim];
            let dst_h = std::slice::from_raw_parts_mut(
                out_ptr.add(ti * job.h_dim + h * head_dim),
                head_dim,
            );
            for d in 0..head_dim {
                dst_h[d] = lut[row_bytes[d] as usize];
            }
            task += num_threads;
        }
    }

    fn execute(
        &self,
        st: &ShardedSafeTensors,
        ple: &PleWeights,
        mixes: &[(i64, i64)],
        out_bf16: &mut [u16],
        h_dim: usize,
    ) {
        let job = PleGatherJob {
            st: st as *const ShardedSafeTensors as usize,
            ple: ple as *const PleWeights as usize,
            mixes: mixes.as_ptr() as usize,
            out_bf16: out_bf16.as_mut_ptr() as usize,
            t_len: mixes.len(),
            h_dim,
        };
        let n_workers = self.workers.len();
        if n_workers == 0 || (ple.ram_resident && mixes.len() <= 64) {
            unsafe {
                Self::run_slice(job, 0, 1);
            }
            return;
        }
        self.shared.done_count.store(0, Ordering::Release);
        {
            let mut guard = self.shared.state.lock().unwrap();
            guard.0 = guard.0.wrapping_add(1);
            guard.2 = Some(job);
            self.shared.cv_work.notify_all();
        }
        // Calling thread executes slice 0 immediately.
        unsafe {
            Self::run_slice(job, 0, self.num_threads);
        }
        // Spin briefly, then yield while waiting for NVMe page faults on workers to complete.
        let mut spins = 0u32;
        while self.shared.done_count.load(Ordering::Acquire) < n_workers {
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Drop for PleWorkerPool {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.state.lock().unwrap();
            guard.1 = true;
            self.shared.cv_work.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// Model Weights
// ============================================================================

pub struct HyperConnWeights {
    pub hc_norm: DeviceBuf,       // [8192] bf16
    pub mix_down: LinearWeight,     // [256, 8192]
    pub mix_up: LinearWeight,       // [8192, 256]
    pub block_inject: Option<DeviceBuf>, // [4, 8192] bf16 (None for final mixer)
}

pub struct PleWeights {
    pub layer_idx: usize,
    pub shard_rows: usize,
    pub head_dim: usize,
    pub layer_multipliers: [i64; 3],
    pub head_vocab_sizes: [i64; 16],
    pub head_offsets: [i64; 16],
    pub ngram_scale: f32,
    pub fp8_bf16_lut: [u16; 256],
    pub shard_locs: [(usize, usize, usize); PLE_NGRAM_SHARDS],
    pub nf4_mmap: Option<memmap2::Mmap>,
    pub nf4_row_stride: usize,
    pub gpu_fp8_table: Option<DeviceBuf>, // contiguous [128 * shard_rows, head_dim] FP8 on GPU (zero NVMe faults!)
    pub ram_resident: bool,
    pub pool: PleWorkerPool,
    pub key_proj: LinearWeight,     // [hc_dim, h]
    pub value_proj: LinearWeight,   // [h, h]
    pub norm_key: DeviceBuf,        // [hc_dim] bf16
    pub norm_query: DeviceBuf,      // [hc_dim] bf16
    pub norm_conv: DeviceBuf,       // [hc_dim] bf16
    pub conv1d_w: DeviceBuf,        // [hc_dim, 4] bf16
}

pub struct GdnWeights {
    pub in_proj_qkv: LinearWeight,  // [8192, 2048]
    pub in_proj_z: LinearWeight,    // [4096, 2048]
    pub in_proj_a: DeviceBuf,     // [32, 2048] bf16
    pub in_proj_b: DeviceBuf,     // [32, 2048] bf16
    pub conv1d_w: DeviceBuf,      // [8192, 4] bf16
    pub a_log: DeviceBuf,         // [32] bf16
    pub dt_bias: DeviceBuf,       // [32] bf16
    pub norm_w: DeviceBuf,        // [128] bf16
    pub out_proj: LinearWeight,     // [2048, 4096]
}

pub struct QsaWeights {
    pub q_proj: LinearWeight,       // [8192, 2048] (16 * 512 -> Q + Gate)
    pub k_proj: LinearWeight,       // [512, 2048]
    pub v_proj: LinearWeight,       // [512, 2048]
    pub o_proj: LinearWeight,       // [2048, 4096]
    pub q_norm: DeviceBuf,          // [256] bf16
    pub k_norm: DeviceBuf,          // [256] bf16
    pub idx_qk_proj: DeviceBuf,     // [640, 2048] bf16 (4*128 Q + 1*128 K)
    pub idx_q_norm: DeviceBuf,      // [128] bf16
    pub idx_k_norm: DeviceBuf,      // [128] bf16
}

pub enum AttnBlockWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct Nvfp4ExpertsWeights {
    pub w_gate_up: DeviceBuf,     // [256, 2 * 512, 1024] u8 (interleaved [gate_e; up_e] per expert!)
    pub s_gate_up: DeviceBuf,     // [256, 2 * 512, 128] u8 (fp8 linear for decode)
    pub s_gate_up_swz: DeviceBuf, // [256, 2 * swz(512, 128)] u8 (exact swizzled UE4M3 for [1024, 2048] FP4 TC!)
    pub s2_gate: DeviceBuf,       // [256] f32
    pub s2_up: DeviceBuf,         // [256] f32
    pub w_down: DeviceBuf,        // [256, 2048, 256] u8
    pub s_down: DeviceBuf,        // [256, 2048, 32] u8
    pub s_down_swz: DeviceBuf,    // [256, 2048, 32] u8
    pub s2_down: DeviceBuf,       // [256] f32
}

pub enum LayerExperts {
    /// All routed experts for this layer live permanently in GPU/unified memory.
    Resident(Nvfp4ExpertsWeights),
    /// Experts are served through the shared `Qwen4Model::ssd_expert_cache` slot pool.
    SsdTiered { layer_idx: usize },
}

pub struct LayerWeights {
    pub attn_hc: HyperConnWeights,
    pub attn: AttnBlockWeights,
    pub mlp_hc: HyperConnWeights,
    pub router_w: DeviceBuf,         // [num_experts, H] bf16
    pub experts: LayerExperts,
    pub shared_gate: LinearWeight,     // [shared_inter, H]
    pub shared_up: LinearWeight,       // [shared_inter, H]
    pub shared_down: LinearWeight,     // [H, shared_inter]
    pub shared_gate_proj: DeviceBuf, // [1, H] bf16
}

pub struct Qwen4Model {
    pub config: ModelConfig,
    pub cublas: CublasHandle,
    pub safetensors: ShardedSafeTensors, // kept open for zero-copy mmap PLE lookup!
    pub embed_weight: DeviceBuf,         // [vocab_size, H] bf16
    pub ple: PleWeights,
    pub layers: Vec<LayerWeights>,       // num_layers
    pub final_hc_mixer: HyperConnWeights,
    pub lm_head: LinearWeight,           // [vocab_size, H]
    pub vision: Option<crate::arch::qwen4_vision::Qwen4VisionWeights>,
    /// Shared hot-expert GPU slot pool + NVMe SSD backing when running in `ExpertStorageMode::SsdTiered`.
    pub ssd_expert_cache: Option<Mutex<SsdExpertCache<GpuExpertPoolSink>>>,
}

impl Qwen4Model {
    #[inline]
    pub fn uses_ssd_experts(&self) -> bool {
        self.ssd_expert_cache.is_some()
    }

    #[allow(dead_code)]
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::load_with_dtypes(model_dir, DenseSchedule::Uniform(LinearDtype::Nvfp4), LinearDtype::Nvfp4, LinearDtype::Nvfp4)
    }

    #[allow(dead_code)]
    pub fn load_with_dtypes(
        model_dir: &Path,
        dense_sched: DenseSchedule,
        lm_head_dtype: LinearDtype,
        hc_dtype: LinearDtype,
    ) -> Result<Self> {
        Self::load_with_options(model_dir, dense_sched, lm_head_dtype, hc_dtype, ExpertStorageMode::Resident)
    }

    pub fn load_with_options(
        model_dir: &Path,
        dense_sched: DenseSchedule,
        lm_head_dtype: LinearDtype,
        hc_dtype: LinearDtype,
        expert_storage: ExpertStorageMode,
    ) -> Result<Self> {
        let config = ModelConfig::from_model_dir(model_dir).unwrap_or_else(|_| ModelConfig::qwen4_35b_a3b());
        init_device(0)?;
        let mut cublas = CublasHandle::new()?;
        cublas.set_dual_nvfp4_max_m(64);
        info!(
            "Opening {} sharded safetensors in {:?} (layers={}, H={}, experts={}, top_k={}, dense={:?}, lm_head={:?}, hc={:?}, storage={:?})",
            config.model_type, model_dir, config.num_layers, config.hidden_size, config.num_experts, config.top_k, dense_sched, lm_head_dtype, hc_dtype, expert_storage
        );
        let st = ShardedSafeTensors::open(model_dir)?;

        let embed_weight = st.upload_device("model.language_model.embed_tokens.weight")?;
        let lm_head = st.upload_device_linear("lm_head.weight", lm_head_dtype)?;

        let load_hc = |prefix: &str, has_inject: bool| -> Result<HyperConnWeights> {
            let md_name = format!("{}.input_mix_weight_down.weight", prefix);
            let mix_down = st.upload_device_linear(&md_name, hc_dtype)?;
            Ok(HyperConnWeights {
                hc_norm: st.upload_device_bf16(&format!("{}.hc_norm.weight", prefix))?,
                mix_down,
                mix_up: st.upload_device_linear(&format!("{}.input_mix_weight_up.weight", prefix), hc_dtype)?,
                block_inject: if has_inject {
                    Some(st.upload_device_bf16(&format!("{}.block_inject_weight.weight", prefix))?)
                } else {
                    None
                },
            })
        };

        let final_hc_mixer = load_hc("model.language_model.hyper_connection_mixer", false)?;

        // Load PLE metadata (layer 1) - 128 n-gram shards stay zero-copy mmap'd!
        let ple_layer_idx = config.ple_layer_idx().unwrap_or(PLE_LAYER_IDX);
        let ple_p = format!("model.language_model.layers.{}.ple", ple_layer_idx);
        let mults_v = st.read_i64_vec(&format!("{}.ple_embedding.layer_multipliers", ple_p))?;
        let sizes_v = st.read_i64_vec(&format!("{}.ple_embedding.ngram_heads_vocab_sizes", ple_p))?;
        let offs_v = st.read_i64_vec(&format!("{}.ple_embedding.ngram_heads_offsets", ple_p))?;
        let ngram_scale = st.read_f32_scalar(&format!("{}.ple_embedding.ngram_embedding.weight_scale", ple_p))?;
        let shard0_name = format!("{}.ple_embedding.ngram_embedding.shard_0.weight", ple_p);
        let (_, shard0_meta) = st.get_bytes(&shard0_name)?;
        let ple_shard_rows = shard0_meta.shape[0];
        let ple_head_dim = shard0_meta.shape[1];
        let mut shard_locs = [(0usize, 0usize, 0usize); PLE_NGRAM_SHARDS];
        for s in 0..PLE_NGRAM_SHARDS {
            let name = format!("{}.ple_embedding.ngram_embedding.shard_{}.weight", ple_p, s);
            shard_locs[s] = st.get_tensor_loc(&name)?;
        }
        let (nf4_mmap, nf4_row_stride) = if ple_q4_enabled() {
            let (mmap, stride, _) = load_or_build_ple_nf4(
                model_dir,
                &st,
                &shard_locs,
                ple_shard_rows,
                ple_head_dim,
                ngram_scale,
            )?;
            (Some(mmap), stride)
        } else {
            (None, 0)
        };
        let ple_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(8);
        let mut ple = PleWeights {
            layer_idx: ple_layer_idx,
            shard_rows: ple_shard_rows,
            head_dim: ple_head_dim,
            layer_multipliers: mults_v.try_into().map_err(|_| anyhow::anyhow!("bad layer_multipliers"))?,
            head_vocab_sizes: sizes_v.try_into().map_err(|_| anyhow::anyhow!("bad head_vocab_sizes"))?,
            head_offsets: offs_v.try_into().map_err(|_| anyhow::anyhow!("bad head_offsets"))?,
            ngram_scale,
            fp8_bf16_lut: build_fp8_e4m3_bf16_lut(ngram_scale),
            shard_locs,
            nf4_mmap,
            nf4_row_stride,
            gpu_fp8_table: None,
            ram_resident: false,
            pool: PleWorkerPool::new(ple_threads),
            key_proj: st.upload_device_linear(&format!("{}.key_proj.weight", ple_p), dense_sched.for_ple())?,
            value_proj: st.upload_device_linear(&format!("{}.value_proj.weight", ple_p), dense_sched.for_ple())?,
            norm_key: st.upload_device_bf16(&format!("{}.norm_key.weight", ple_p))?,
            norm_query: st.upload_device_bf16(&format!("{}.norm_query.weight", ple_p))?,
            norm_conv: st.upload_device_bf16(&format!("{}.norm_conv.weight", ple_p))?,
            conv1d_w: st.upload_device_bf16(&format!("{}.conv1d.weight", ple_p))?,
        };
        info!(
            "Loaded PLE layer {} metadata (128 FP8 shards, {} rows x {} head_dim, zero-copy MADV_RANDOM mmap, {} I/O threads!)",
            ple_layer_idx, ple_shard_rows, ple_head_dim, ple_threads
        );

        // Optional SSD-backed global MoE expert slot pool
        let ssd_expert_cache = match expert_storage {
            ExpertStorageMode::Resident => None,
            ExpertStorageMode::SsdTiered { cache_budget_bytes } => {
                let layout = config.expert_layout();
                let num_slots = SsdExpertCache::<GpuExpertPoolSink>::slots_for_budget(&config, cache_budget_bytes);
                let entries = index_experts_from_safetensors(&config, &st)?;
                let sink = GpuExpertPoolSink::new(num_slots, layout)?;
                let cache = SsdExpertCache::new(layout, num_slots, &st.shard_paths(), entries, sink)?;
                info!(
                    "Initialized SSD-tiered MoE expert cache: {} hot GPU slots ({:.2} GiB) backing {} total experts",
                    num_slots,
                    (num_slots * layout.total_slot_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0),
                    config.total_routed_experts()
                );
                Some(Mutex::new(cache))
            }
        };

        // Load all layers
        let num_layers = config.num_layers;
        let num_experts = config.num_experts;
        let exp_layout = config.expert_layout();
        // Reusable host staging buffers for parallel multi-threaded NVMe/mmap expert packing
        // (replaces ~147K synchronous single-threaded cudaMemcpy calls with 4 bulk copies/layer).
        let mut host_w_gu = if ssd_expert_cache.is_none() {
            vec![0u8; num_experts * 2 * exp_layout.gate_w_bytes]
        } else {
            Vec::new()
        };
        let mut host_s_gu = if ssd_expert_cache.is_none() {
            vec![0u8; num_experts * 2 * exp_layout.gate_s_bytes]
        } else {
            Vec::new()
        };
        let mut host_w_dn = if ssd_expert_cache.is_none() {
            vec![0u8; num_experts * exp_layout.down_w_bytes]
        } else {
            Vec::new()
        };
        let mut host_s_dn = if ssd_expert_cache.is_none() {
            vec![0u8; num_experts * exp_layout.down_s_bytes]
        } else {
            Vec::new()
        };
        let load_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(12))
            .unwrap_or(8)
            .max(1);
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("model.language_model.layers.{}", l);
            let dense_dtype = dense_sched.for_layer(l);
            let attn_hc = load_hc(&format!("{}.attn_hyper_connection", p), true)?;
            let mlp_hc = load_hc(&format!("{}.mlp_hyper_connection", p), true)?;

            let attn = if config.is_full_attn_layer(l) {
                AttnBlockWeights::Qsa(QsaWeights {
                    q_proj: st.upload_device_linear(&format!("{}.self_attn.q_proj.weight", p), dense_dtype)?,
                    k_proj: st.upload_device_linear(&format!("{}.self_attn.k_proj.weight", p), dense_dtype)?,
                    v_proj: st.upload_device_linear(&format!("{}.self_attn.v_proj.weight", p), dense_dtype)?,
                    o_proj: st.upload_device_linear(&format!("{}.self_attn.o_proj.weight", p), dense_dtype)?,
                    q_norm: st.upload_device(&format!("{}.self_attn.q_norm.weight", p))?,
                    k_norm: st.upload_device(&format!("{}.self_attn.k_norm.weight", p))?,
                    idx_qk_proj: st.upload_device(&format!("{}.self_attn.indexer.index_qk_proj.weight", p))?,
                    idx_q_norm: st.upload_device(&format!("{}.self_attn.indexer.q_layernorm.weight", p))?,
                    idx_k_norm: st.upload_device(&format!("{}.self_attn.indexer.k_layernorm.weight", p))?,
                })
            } else {
                AttnBlockWeights::Gdn(GdnWeights {
                    in_proj_qkv: st.upload_device_linear(&format!("{}.linear_attn.in_proj_qkv.weight", p), dense_dtype)?,
                    in_proj_z: st.upload_device_linear(&format!("{}.linear_attn.in_proj_z.weight", p), dense_dtype)?,
                    in_proj_a: st.upload_device(&format!("{}.linear_attn.in_proj_a.weight", p))?,
                    in_proj_b: st.upload_device(&format!("{}.linear_attn.in_proj_b.weight", p))?,
                    conv1d_w: st.upload_device(&format!("{}.linear_attn.conv1d.weight", p))?,
                    a_log: st.upload_device(&format!("{}.linear_attn.A_log", p))?,
                    dt_bias: st.upload_device(&format!("{}.linear_attn.dt_bias", p))?,
                    norm_w: st.upload_device(&format!("{}.linear_attn.norm.weight", p))?,
                    out_proj: st.upload_device_linear(&format!("{}.linear_attn.out_proj.weight", p), dense_dtype)?,
                })
            };

            let experts = if ssd_expert_cache.is_some() {
                LayerExperts::SsdTiered { layer_idx: l }
            } else {
                // Pack all routed NVFP4 experts into contiguous GPU buffers
                let gw_bytes = exp_layout.gate_w_bytes;
                let gs_bytes = exp_layout.gate_s_bytes;
                let gs_swz_bytes = exp_layout.gate_s_swz_bytes;
                let dw_bytes = exp_layout.down_w_bytes;
                let ds_bytes = exp_layout.down_s_bytes;
                let ds_swz_bytes = exp_layout.down_s_swz_bytes;

                let w_gate_up = DeviceBuf::alloc(num_experts * 2 * gw_bytes)?;
                let s_gate_up = DeviceBuf::alloc(num_experts * 2 * gs_bytes)?;
                let s_gate_up_swz = DeviceBuf::alloc(num_experts * 2 * gs_swz_bytes)?;
                let w_down = DeviceBuf::alloc(num_experts * dw_bytes)?;
                let s_down = DeviceBuf::alloc(num_experts * ds_bytes)?;
                let s_down_swz = DeviceBuf::alloc(num_experts * ds_swz_bytes)?;

                let mut s2_g_host = vec![0.0f32; num_experts];
                let mut s2_u_host = vec![0.0f32; num_experts];
                let mut s2_d_host = vec![0.0f32; num_experts];

                // Parallel multi-threaded staging from mmap'd safetensors into contiguous host buffers
                let chunk_e = (num_experts + load_threads - 1) / load_threads;
                let st_ref = &st;
                let p_ref = p.as_str();
                let mut w_gu_chunks = host_w_gu.chunks_mut(chunk_e * 2 * gw_bytes);
                let mut s_gu_chunks = host_s_gu.chunks_mut(chunk_e * 2 * gs_bytes);
                let mut w_dn_chunks = host_w_dn.chunks_mut(chunk_e * dw_bytes);
                let mut s_dn_chunks = host_s_dn.chunks_mut(chunk_e * ds_bytes);
                let mut s2_g_chunks = s2_g_host.chunks_mut(chunk_e);
                let mut s2_u_chunks = s2_u_host.chunks_mut(chunk_e);
                let mut s2_d_chunks = s2_d_host.chunks_mut(chunk_e);

                let pack_res: Result<()> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mut e_start = 0usize;
                    while let (
                        Some(w_gu_c), Some(s_gu_c), Some(w_dn_c), Some(s_dn_c),
                        Some(s2_g_c), Some(s2_u_c), Some(s2_d_c),
                    ) = (
                        w_gu_chunks.next(), s_gu_chunks.next(), w_dn_chunks.next(), s_dn_chunks.next(),
                        s2_g_chunks.next(), s2_u_chunks.next(), s2_d_chunks.next(),
                    ) {
                        let e0 = e_start;
                        let count = s2_g_c.len();
                        e_start += count;
                        handles.push(scope.spawn(move || -> Result<()> {
                            for local_e in 0..count {
                                let e = e0 + local_e;
                                let ep = format!("{}.mlp.experts.{}", p_ref, e);
                                let gw = st_ref.get_bytes(&format!("{}.gate_proj.weight", ep))?.0;
                                let gs = st_ref.get_bytes(&format!("{}.gate_proj.weight_scale", ep))?.0;
                                s2_g_c[local_e] = st_ref.read_f32_scalar(&format!("{}.gate_proj.weight_scale_2", ep))?;

                                let uw = st_ref.get_bytes(&format!("{}.up_proj.weight", ep))?.0;
                                let us = st_ref.get_bytes(&format!("{}.up_proj.weight_scale", ep))?.0;
                                s2_u_c[local_e] = st_ref.read_f32_scalar(&format!("{}.up_proj.weight_scale_2", ep))?;

                                let dw = st_ref.get_bytes(&format!("{}.down_proj.weight", ep))?.0;
                                let ds = st_ref.get_bytes(&format!("{}.down_proj.weight_scale", ep))?.0;
                                s2_d_c[local_e] = st_ref.read_f32_scalar(&format!("{}.down_proj.weight_scale_2", ep))?;

                                w_gu_c[(2 * local_e) * gw_bytes..(2 * local_e + 1) * gw_bytes].copy_from_slice(gw);
                                w_gu_c[(2 * local_e + 1) * gw_bytes..(2 * local_e + 2) * gw_bytes].copy_from_slice(uw);
                                s_gu_c[(2 * local_e) * gs_bytes..(2 * local_e + 1) * gs_bytes].copy_from_slice(gs);
                                s_gu_c[(2 * local_e + 1) * gs_bytes..(2 * local_e + 2) * gs_bytes].copy_from_slice(us);
                                w_dn_c[local_e * dw_bytes..(local_e + 1) * dw_bytes].copy_from_slice(dw);
                                s_dn_c[local_e * ds_bytes..(local_e + 1) * ds_bytes].copy_from_slice(ds);
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| anyhow::anyhow!("expert loader thread panicked"))??;
                    }
                    Ok(())
                });
                pack_res?;

                // 4 bulk H2D transfers per layer instead of 6 * num_experts individual copies
                w_gate_up.copy_from_host(&host_w_gu)?;
                s_gate_up.copy_from_host(&host_s_gu)?;
                w_down.copy_from_host(&host_w_dn)?;
                s_down.copy_from_host(&host_s_dn)?;

                for e in 0..num_experts {
                    unsafe {
                        launch_swizzle_fp8_scales(
                            s_gate_up.as_u8_ptr().add((2 * e) * gs_bytes),
                            s_gate_up_swz.as_mut_u8_ptr().add((2 * e) * gs_swz_bytes),
                            config.moe_inter as i32, (config.hidden_size / 16) as i32,
                        );
                        launch_swizzle_fp8_scales(
                            s_gate_up.as_u8_ptr().add((2 * e + 1) * gs_bytes),
                            s_gate_up_swz.as_mut_u8_ptr().add((2 * e + 1) * gs_swz_bytes),
                            config.moe_inter as i32, (config.hidden_size / 16) as i32,
                        );
                        launch_swizzle_fp8_scales(
                            s_down.as_u8_ptr().add(e * ds_bytes),
                            s_down_swz.as_mut_u8_ptr().add(e * ds_swz_bytes),
                            config.hidden_size as i32, (config.moe_inter / 16) as i32,
                        );
                    }
                }
                let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
                let s2_gate = DeviceBuf::from_bytes(to_bytes(&s2_g_host))?;
                let s2_up = DeviceBuf::from_bytes(to_bytes(&s2_u_host))?;
                let s2_down = DeviceBuf::from_bytes(to_bytes(&s2_d_host))?;
                LayerExperts::Resident(Nvfp4ExpertsWeights {
                    w_gate_up, s_gate_up, s_gate_up_swz, s2_gate, s2_up,
                    w_down, s_down, s_down_swz, s2_down,
                })
            };

            layers.push(LayerWeights {
                attn_hc,
                attn,
                mlp_hc,
                router_w: st.upload_device(&format!("{}.mlp.gate.weight", p))?,
                experts,
                shared_gate: st.upload_device_linear(&format!("{}.mlp.shared_expert.gate_proj.weight", p), dense_dtype)?,
                shared_up: st.upload_device_linear(&format!("{}.mlp.shared_expert.up_proj.weight", p), dense_dtype)?,
                shared_down: st.upload_device_linear(&format!("{}.mlp.shared_expert.down_proj.weight", p), dense_dtype)?,
                shared_gate_proj: st.upload_device(&format!("{}.mlp.shared_expert_gate.weight", p))?,
            });

            if (l + 1) % 8 == 0 {
                sync()?;
                info!("Loaded {}/{} {} layers onto GPU", l + 1, num_layers, config.model_type);
            }
        }
        sync()?;
        // Auto-prewarm PLE n-gram table into Linux page cache when plenty of RAM is free
        // (eliminates 3-19 ms/step random 4 KiB NVMe page faults during speculative decode!).
        let ple_total_bytes: usize = if let Some(ref mmap) = ple.nf4_mmap {
            mmap.len()
        } else {
            ple.shard_locs.iter().map(|loc| loc.2 - loc.1).sum()
        };
        let mem_avail_bytes: usize = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|line| {
                    let rest = line.strip_prefix("MemAvailable:")?;
                    let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
                    Some(kb.saturating_mul(1024))
                })
            })
            .unwrap_or(0);
        let warm_env = std::env::var("TORTOISE_PLE_WARM").ok();
        let should_warm = match warm_env.as_deref() {
            Some("0") | Some("false") | Some("FALSE") => false,
            Some("1") | Some("true") | Some("TRUE") => true,
            _ => ssd_expert_cache.is_none()
                && mem_avail_bytes >= ple_total_bytes.saturating_add(24usize * 1024 * 1024 * 1024),
        };
        if should_warm && ple_total_bytes > 0 && ple.nf4_mmap.is_none()
            && std::env::var("TORTOISE_PLE_GPU").as_deref() != Ok("0")
            && mem_avail_bytes >= ple_total_bytes.saturating_add(48usize * 1024 * 1024 * 1024)
        {
            let t_gpu = std::time::Instant::now();
            // Parallel pre-fault into OS page cache first (25-30 GB/s instead of QD=1 0.2 GB/s!)
            let st_ref = &st;
            let locs = &ple.shard_locs;
            std::thread::scope(|scope| {
                for tid in 0..8usize {
                    scope.spawn(move || {
                        let mut acc = 0u8;
                        let mut s = tid;
                        while s < PLE_NGRAM_SHARDS {
                            let slice = st_ref.get_slice_by_loc(locs[s]);
                            let mut off = 0usize;
                            while off < slice.len() {
                                acc ^= slice[off];
                                off += 4096;
                            }
                            s += 8;
                        }
                        std::hint::black_box(acc);
                    });
                }
            });
            if let Ok(gpu_tbl) = DeviceBuf::alloc(ple_total_bytes) {
                let mut ok = true;
                let mut off_bytes = 0usize;
                for &loc in &ple.shard_locs {
                    let slice = st.get_slice_by_loc(loc);
                    if gpu_tbl.copy_from_host_offset(off_bytes, slice).is_err() {
                        ok = false;
                        break;
                    }
                    off_bytes += slice.len();
                }
                if ok {
                    let dt = t_gpu.elapsed().as_secs_f64();
                    info!(
                        "Loaded {:.2} GiB PLE FP8 n-gram table onto GPU in {:.2} s ({:.2} GB/s, zero NVMe page faults!)",
                        ple_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        dt,
                        if dt > 0.0 { (ple_total_bytes as f64 / 1e9) / dt } else { 0.0 },
                    );
                    ple.gpu_fp8_table = Some(gpu_tbl);
                    ple.ram_resident = true;
                }
            }
        }
        if ple.gpu_fp8_table.is_none() && should_warm && ple_total_bytes > 0 {
            let t_warm = std::time::Instant::now();
            let n_threads = 8usize;
            if let Some(ref nf4_mmap) = ple.nf4_mmap {
                let _ = nf4_mmap.advise(memmap2::Advice::Sequential);
                let _ = nf4_mmap.advise(memmap2::Advice::WillNeed);
                let data: &[u8] = &nf4_mmap[..];
                let chunk = (data.len() + n_threads - 1) / n_threads;
                std::thread::scope(|scope| {
                    for tid in 0..n_threads {
                        scope.spawn(move || {
                            let start = tid * chunk;
                            let end = (start + chunk).min(data.len());
                            let mut acc = 0u8;
                            let mut off = start;
                            while off < end {
                                acc ^= data[off];
                                off += 4096;
                            }
                            std::hint::black_box(acc);
                        });
                    }
                });
            } else {
                let st_ref = &st;
                let locs = &ple.shard_locs;
                std::thread::scope(|scope| {
                    for tid in 0..n_threads {
                        scope.spawn(move || {
                            let mut acc = 0u8;
                            let mut s = tid;
                            while s < PLE_NGRAM_SHARDS {
                                let loc = locs[s];
                                let _ = st_ref.advise_willneed(loc);
                                let slice = st_ref.get_slice_by_loc(loc);
                                let mut off = 0usize;
                                while off < slice.len() {
                                    acc ^= slice[off];
                                    off += 4096;
                                }
                                s += n_threads;
                            }
                            std::hint::black_box(acc);
                        });
                    }
                });
            }
            let dt = t_warm.elapsed().as_secs_f64();
            ple.ram_resident = true;
            info!(
                "Pre-warmed {:.2} GiB PLE {} n-gram table into RAM page cache in {:.2} s ({:.2} GB/s, MemAvailable was {:.1} GiB)",
                ple_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                if ple.nf4_mmap.is_some() { "NF4" } else { "FP8" },
                dt,
                if dt > 0.0 { (ple_total_bytes as f64 / 1e9) / dt } else { 0.0 },
                mem_avail_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        } else if let Some(ref nf4_mmap) = ple.nf4_mmap {
            let _ = nf4_mmap.advise(memmap2::Advice::Random);
        } else {
            for &loc in &ple.shard_locs {
                let _ = st.advise_random(loc);
            }
        }
        let vision = if let Some(ref vcfg) = config.vision {
            crate::arch::qwen4_vision::Qwen4VisionWeights::try_load(&st, vcfg)?
        } else {
            None
        };
        info!(
            "{} loaded successfully (storage={:?}, dense={:?}, lm_head={:?}, hc={:?}, ple={}, kv={}, vision={})",
            config.model_type,
            expert_storage,
            dense_sched,
            lm_head_dtype,
            hc_dtype,
            if ple.nf4_mmap.is_some() { "NF4" } else { "FP8" },
            if kv_q4_enabled() { "Q4" } else { "FP8" },
            if vision.is_some() { "native" } else { "none" },
        );
        Ok(Self {
            config,
            cublas,
            safetensors: st,
            embed_weight,
            ple,
            layers,
            final_hc_mixer,
            lm_head,
            vision,
            ssd_expert_cache,
        })
    }

    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn encode_image_patches(&self, img: &crate::arch::qwen4_vision::Qwen4ImageInput) -> Result<DeviceBuf> {
        let vis = self.vision.as_ref().ok_or_else(|| anyhow::anyhow!("Vision encoder is not loaded"))?;
        vis.encode_image(&self.cublas, img)
    }

    /// Compute the 16-head n-gram hash mixes for `tokens` (appending to `out`) and advance
    /// `ple_prev_tokens`, matching the exact EOS segment-reset semantics.
    pub fn compute_ple_mixes(&self, tokens: &[i32], ple_prev_tokens: &mut [i32; 2], out: &mut Vec<(i64, i64)>) {
        let t_len = tokens.len();
        if t_len == 0 {
            return;
        }
        let mult = self.ple.layer_multipliers;
        let eos = ENDOFTEXT_ID as i64;

        if t_len == 1 {
            let p0 = ple_prev_tokens[0] as i64;
            let p1 = ple_prev_tokens[1] as i64;
            let s0 = tokens[0] as i64;
            ple_prev_tokens[0] = ple_prev_tokens[1];
            ple_prev_tokens[1] = tokens[0];

            let s1 = if p1 == eos { eos } else { p1 };
            let s2 = if p1 == eos || p0 == eos { eos } else { p0 };

            let m0 = s0.wrapping_mul(mult[0]);
            let mix2 = m0 ^ s1.wrapping_mul(mult[1]);
            let mix3 = mix2 ^ s2.wrapping_mul(mult[2]);
            out.push((mix2, mix3));
            return;
        }

        let mut hist = Vec::with_capacity(t_len + 2);
        hist.push(ple_prev_tokens[0] as i64);
        hist.push(ple_prev_tokens[1] as i64);
        for &tok in tokens {
            hist.push(tok as i64);
        }
        let total = hist.len();
        ple_prev_tokens[0] = hist[total - 2] as i32;
        ple_prev_tokens[1] = hist[total - 1] as i32;

        let mut seg_start = vec![0usize; total];
        let mut last_eos: isize = -1;
        for i in 0..total {
            seg_start[i] = (last_eos + 1) as usize;
            if hist[i] == eos {
                last_eos = i as isize;
            }
        }

        for ti in 0..t_len {
            let pos = ti + 2;
            let pos_in_seg = pos - seg_start[pos];
            let s0 = hist[pos];
            let s1 = if pos_in_seg >= 1 { hist[pos - 1] } else { eos };
            let s2 = if pos_in_seg >= 2 { hist[pos - 2] } else { eos };

            let m0 = s0.wrapping_mul(mult[0]);
            let mix2 = m0 ^ s1.wrapping_mul(mult[1]);
            let mix3 = mix2 ^ s2.wrapping_mul(mult[2]);
            out.push((mix2, mix3));
        }
    }

    /// Non-blocking `MADV_WILLNEED` prefetch of the 16 PLE n-gram mmap pages for `tok`
    /// so NVMe DMA overlaps with GPU DFlash2 drafting (~5 ms free window).
    pub fn prefault_ple_token(&self, cache: &SessionCache, tok: i32) {
        let mut prev = cache.ple_prev_tokens;
        let mut mixes = Vec::with_capacity(1);
        self.compute_ple_mixes(&[tok], &mut prev, &mut mixes);
        if let Some(&(mix2, mix3)) = mixes.first() {
            let shard_rows = self.ple.shard_rows;
            let head_dim = self.ple.head_dim;
            let sizes = &self.ple.head_vocab_sizes;
            let offs = &self.ple.head_offsets;
            for h in 0..16usize {
                let mixed = if h < 8 { mix2 } else { mix3 };
                let rem = mixed.rem_euclid(sizes[h]);
                let global_row = (rem + offs[h]) as usize;
                if let Some(ref nf4_mmap) = self.ple.nf4_mmap {
                    let off = PLE_NF4_HEADER_BYTES + global_row * self.ple.nf4_row_stride;
                    let _ = nf4_mmap.advise_range(
                        memmap2::Advice::WillNeed,
                        off,
                        self.ple.nf4_row_stride,
                    );
                } else {
                    let shard_id = global_row / shard_rows;
                    let local_row = global_row % shard_rows;
                    let _ = self.safetensors.advise_willneed_slice(
                        self.ple.shard_locs[shard_id],
                        local_row * head_dim,
                        head_dim,
                    );
                }
            }
        }
    }

    /// Gather `mixes.len()` rows of PLE n-gram embeddings into `ws.ple_emb` (rows `0..T`)
    /// using the parallel CPU mmap worker pool.
    pub fn load_ple_embeddings(&self, ws: &mut Workspace, mixes: &[(i64, i64)]) -> Result<()> {
        let t = mixes.len();
        if t == 0 {
            return Ok(());
        }
        let prof_ple = std::env::var_os("TORTOISE_PROFILE_PLE").is_some();
        let t0 = if prof_ple { Some(std::time::Instant::now()) } else { None };
        let h_dim = self.config.hidden_size;
        if let Some(ref gpu_tbl) = self.ple.gpu_fp8_table {
            let n_ids = t * 16;
            let id_bytes = n_ids * 4;
            let sizes = &self.ple.head_vocab_sizes;
            let offs = &self.ple.head_offsets;
            if id_bytes <= ws.ple_decode_pinned.len_bytes() {
                let ids = unsafe { std::slice::from_raw_parts_mut(ws.ple_decode_pinned.as_mut_ptr() as *mut u32, n_ids) };
                for (ti, &(mix2, mix3)) in mixes.iter().enumerate() {
                    let base = ti * 16;
                    for h in 0..8 {
                        ids[base + h] = (mix2.rem_euclid(sizes[h]) + offs[h]) as u32;
                    }
                    for h in 8..16 {
                        ids[base + h] = (mix3.rem_euclid(sizes[h]) + offs[h]) as u32;
                    }
                }
                ws.ple_row_ids.copy_from_host_async(&ws.ple_decode_pinned.as_slice()[..id_bytes])?;
            } else {
                ws.ple_host_buf.resize(id_bytes, 0);
                let ids = unsafe { std::slice::from_raw_parts_mut(ws.ple_host_buf.as_mut_ptr() as *mut u32, n_ids) };
                for (ti, &(mix2, mix3)) in mixes.iter().enumerate() {
                    let base = ti * 16;
                    for h in 0..8 {
                        ids[base + h] = (mix2.rem_euclid(sizes[h]) + offs[h]) as u32;
                    }
                    for h in 8..16 {
                        ids[base + h] = (mix3.rem_euclid(sizes[h]) + offs[h]) as u32;
                    }
                }
                ws.ple_row_ids.copy_from_host_async(&ws.ple_host_buf)?;
            }
            unsafe {
                launch_ple_gather_fp8_to_bf16(
                    gpu_tbl.as_u8_ptr(),
                    ws.ple_row_ids.as_ptr() as *const u32,
                    ws.ple_emb.as_mut_ptr(),
                    t as i32,
                    self.ple.head_dim as i32,
                    self.ple.ngram_scale,
                );
            }
            if let Some(s) = t0 {
                info!("PLE_GATHER_GPU T={} elapsed={:.3}ms", t, s.elapsed().as_secs_f64() * 1000.0);
            }
            return Ok(());
        }
        let bytes = t * h_dim * 2;
        if bytes <= ws.ple_decode_pinned.len_bytes() {
            let out_bf16 = unsafe {
                std::slice::from_raw_parts_mut(ws.ple_decode_pinned.as_mut_ptr() as *mut u16, t * h_dim)
            };
            self.ple.pool.execute(&self.safetensors, &self.ple, mixes, out_bf16, h_dim);
            ws.ple_emb.copy_from_host_async(&ws.ple_decode_pinned.as_slice()[..bytes])?;
        } else {
            ws.ple_host_buf.resize(bytes, 0);
            let out_bf16 = unsafe {
                std::slice::from_raw_parts_mut(ws.ple_host_buf.as_mut_ptr() as *mut u16, t * h_dim)
            };
            self.ple.pool.execute(&self.safetensors, &self.ple, mixes, out_bf16, h_dim);
            ws.ple_emb.copy_from_host_async(&ws.ple_host_buf)?;
        }
        if let Some(s) = t0 {
            info!("PLE_GATHER T={} elapsed={:.3}ms", t, s.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(())
    }
}

// ============================================================================
// SessionCache (30 GDN States + 10 QSA FP8 KV Caches + PLE Conv State)
// ============================================================================

pub enum LayerState {
    Gdn {
        conv_state: DeviceBuf, // [8192, 3] bf16 (48 KB)
        ssm_state: DeviceBuf,  // [32, 128, 128] fp16 (1 MB)
    },
    Qsa {
        k_cache: DeviceBuf,       // [max_ctx, 2, 256] fp8
        v_cache: DeviceBuf,       // [max_ctx, 2, 256] fp8
        k_scale: DeviceBuf,       // [max_ctx, 2] f32
        v_scale: DeviceBuf,       // [max_ctx, 2] f32
        idx_k_cache: DeviceBuf,   // [max_ctx / 4, 128] fp8
        idx_k_scale: DeviceBuf,   // [max_ctx / 4] f32
        idx_pending_k: DeviceBuf, // [4, 128] bf16
    },
}

pub struct SessionCache {
    pub max_ctx: usize,
    pub seq_len: usize,
    pub rope_delta: i32,
    pub qsa_kv_dim: usize,
    pub qsa_kv_stride: usize, // bytes per token per QSA layer (qsa_kv_dim for FP8, qsa_kv_dim/2 for Q4)
    pub kv_q4: bool,
    pub qsa_kv_heads: usize,
    pub qsa_idx_head_dim: usize,
    pub ple_prev_tokens: [i32; 2],
    pub ple_conv_state: DeviceBuf, // [hc_dim, 9] bf16
    pub layers: Vec<LayerState>,
}

pub struct CacheSnapshot {
    pub seq_len: usize,
    pub rope_delta: i32,
    pub ple_prev_tokens: [i32; 2],
    pub data: DeviceBuf, // 1 contiguous GPU-to-GPU snapshot buffer (~5ms!)
}

impl SessionCache {
    pub fn new(cfg: &ModelConfig, max_ctx: usize) -> Result<Self> {
        let qsa_kv_dim = cfg.qsa_kv_dim();
        let kv_q4 = kv_q4_enabled();
        let qsa_kv_stride = if kv_q4 { qsa_kv_dim / 2 } else { qsa_kv_dim };
        let qsa_kv_heads = cfg.qsa_kv_heads;
        let qsa_idx_head_dim = cfg.qsa_idx_head_dim;
        let gdn_qkv_dim = cfg.gdn_qkv_dim();
        let gdn_v_heads = cfg.gdn_v_heads;
        let gdn_k_dim = cfg.gdn_key_head_dim;
        let gdn_v_dim = cfg.gdn_val_head_dim;
        let gdn_conv_len = cfg.gdn_conv_kernel_dim.saturating_sub(1);
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            if cfg.is_full_attn_layer(l) {
                let max_blks = (max_ctx + cfg.qsa_idx_compress_ratio - 1) / cfg.qsa_idx_compress_ratio;
                layers.push(LayerState::Qsa {
                    k_cache: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_stride)?,
                    v_cache: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_stride)?,
                    k_scale: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_heads * 4)?,
                    v_scale: DeviceBuf::alloc_zeroed(max_ctx * qsa_kv_heads * 4)?,
                    idx_k_cache: DeviceBuf::alloc_zeroed(max_blks * qsa_idx_head_dim)?,
                    idx_k_scale: DeviceBuf::alloc_zeroed(max_blks * 4)?,
                    idx_pending_k: DeviceBuf::alloc_zeroed(cfg.qsa_idx_compress_ratio * qsa_idx_head_dim * 2)?,
                });
            } else {
                layers.push(LayerState::Gdn {
                    conv_state: DeviceBuf::alloc_zeroed(gdn_qkv_dim * gdn_conv_len * 2)?,
                    ssm_state: DeviceBuf::alloc_zeroed(gdn_v_heads * gdn_k_dim * gdn_v_dim * 2)?,
                });
            }
        }
        Ok(Self {
            max_ctx,
            seq_len: 0,
            rope_delta: 0,
            qsa_kv_dim,
            qsa_kv_stride,
            kv_q4,
            qsa_kv_heads,
            qsa_idx_head_dim,
            ple_prev_tokens: [ENDOFTEXT_ID, ENDOFTEXT_ID],
            ple_conv_state: DeviceBuf::alloc_zeroed(cfg.hc_dim() * PLE_CONV_STATE_LEN * 2)?,
            layers,
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.seq_len = 0;
        self.rope_delta = 0;
        self.ple_prev_tokens = [ENDOFTEXT_ID, ENDOFTEXT_ID];
        self.ple_conv_state.zero()?;
        for l in &self.layers {
            if let LayerState::Gdn { conv_state, ssm_state } = l {
                conv_state.zero()?;
                ssm_state.zero()?;
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Result<CacheSnapshot> {
        let mut total = self.ple_conv_state.len_bytes();
        for l in &self.layers {
            match l {
                LayerState::Gdn { conv_state, ssm_state } => {
                    total += conv_state.len_bytes() + ssm_state.len_bytes();
                }
                LayerState::Qsa { .. } => {
                    let n_blks = self.seq_len >> 2;
                    total += self.seq_len * self.qsa_kv_stride * 2
                        + self.seq_len * self.qsa_kv_heads * 4 * 2
                        + n_blks * self.qsa_idx_head_dim
                        + n_blks * 4
                        + 4 * self.qsa_idx_head_dim * 2;
                }
            }
        }
        let data = DeviceBuf::alloc(total.max(16))?;
        let base = data.as_mut_u8_ptr();
        let mut off = 0usize;
        let ple_b = self.ple_conv_state.len_bytes();
        self.ple_conv_state.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, ple_b)?;
        off += ple_b;
        for l in &self.layers {
            match l {
                LayerState::Gdn { conv_state, ssm_state } => {
                    let cb = conv_state.len_bytes();
                    conv_state.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, cb)?;
                    off += cb;
                    let sb = ssm_state.len_bytes();
                    ssm_state.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, sb)?;
                    off += sb;
                }
                LayerState::Qsa { k_cache, v_cache, k_scale, v_scale, idx_k_cache, idx_k_scale, idx_pending_k } => {
                    let kv_b = self.seq_len * self.qsa_kv_stride;
                    let sc_b = self.seq_len * self.qsa_kv_heads * 4;
                    if kv_b > 0 {
                        k_cache.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, kv_b)?;
                        off += kv_b;
                        v_cache.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, kv_b)?;
                        off += kv_b;
                        k_scale.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, sc_b)?;
                        off += sc_b;
                        v_scale.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, sc_b)?;
                        off += sc_b;
                    }
                    let n_blks = self.seq_len >> 2;
                    if n_blks > 0 {
                        let ik_b = n_blks * self.qsa_idx_head_dim;
                        let is_b = n_blks * 4;
                        idx_k_cache.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, ik_b)?;
                        off += ik_b;
                        idx_k_scale.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, is_b)?;
                        off += is_b;
                    }
                    let pk_b = 4 * self.qsa_idx_head_dim * 2;
                    idx_pending_k.copy_to_raw_device(unsafe { base.add(off) as *mut c_void }, pk_b)?;
                    off += pk_b;
                }
            }
        }
        Ok(CacheSnapshot {
            seq_len: self.seq_len,
            rope_delta: self.rope_delta,
            ple_prev_tokens: self.ple_prev_tokens,
            data,
        })
    }

    pub fn restore(&mut self, snap: &CacheSnapshot) -> Result<()> {
        if snap.seq_len > self.max_ctx {
            bail!("Snapshot seq_len {} exceeds max_ctx {}", snap.seq_len, self.max_ctx);
        }
        self.seq_len = snap.seq_len;
        self.rope_delta = snap.rope_delta;
        self.ple_prev_tokens = snap.ple_prev_tokens;
        let base = snap.data.as_ptr() as *const u8;
        let mut off = 0usize;
        let ple_b = self.ple_conv_state.len_bytes();
        self.ple_conv_state.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, ple_b)?;
        off += ple_b;
        for l in &self.layers {
            match l {
                LayerState::Gdn { conv_state, ssm_state } => {
                    let cb = conv_state.len_bytes();
                    conv_state.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, cb)?;
                    off += cb;
                    let sb = ssm_state.len_bytes();
                    ssm_state.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, sb)?;
                    off += sb;
                }
                LayerState::Qsa { k_cache, v_cache, k_scale, v_scale, idx_k_cache, idx_k_scale, idx_pending_k } => {
                    let kv_b = snap.seq_len * self.qsa_kv_stride;
                    let sc_b = snap.seq_len * self.qsa_kv_heads * 4;
                    if kv_b > 0 {
                        k_cache.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, kv_b)?;
                        off += kv_b;
                        v_cache.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, kv_b)?;
                        off += kv_b;
                        k_scale.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, sc_b)?;
                        off += sc_b;
                        v_scale.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, sc_b)?;
                        off += sc_b;
                    }
                    let n_blks = snap.seq_len >> 2;
                    if n_blks > 0 {
                        let ik_b = n_blks * self.qsa_idx_head_dim;
                        let is_b = n_blks * 4;
                        idx_k_cache.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, ik_b)?;
                        off += ik_b;
                        idx_k_scale.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, is_b)?;
                        off += is_b;
                    }
                    let pk_b = 4 * self.qsa_idx_head_dim * 2;
                    idx_pending_k.copy_from_raw_device(unsafe { base.add(off) as *const c_void }, pk_b)?;
                    off += pk_b;
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Workspace (Pre-allocated Scratch Buffers, Zero Allocations During Inference)
// ============================================================================

/// One sequence inside a packed (varlen) forward pass.
pub(crate) struct PrefillSeg<'a> {
    pub cache: &'a SessionCache,
    /// First row of this sequence in the packed `[T, *]` activation buffers
    pub row: usize,
    pub len: usize,
    pub start_pos: usize,
    /// Device position pointer (CUDA-graph decode) or null to use `start_pos`
    pub d_pos: *const i32,
    /// Optional device row offset & length pointers for variable-length CUDA-graphed verify
    pub d_row: *const i32,
    pub d_len: *const i32,
    /// Optional device `[len, 3]` 3D M-RoPE positions for multimodal prefill (null for pure text)
    pub d_mrope_pos: *const i32,
}

pub struct Workspace {
    pub max_t: usize,
    pub token_ids: DeviceBuf,
    pub d_pos: DeviceBuf,
    pub d_batch_pos: DeviceBuf,      // [8] i32
    pub d_batch_row: DeviceBuf,      // [8] i32
    pub d_batch_len: DeviceBuf,      // [8] i32
    pub d_batch_active_t: DeviceBuf, // [1] i32
    pub d_batch_n_accept: DeviceBuf, // [8] i32
    pub batch_ptrs_dev: DeviceBuf,   // [(1 + NUM_LAYERS * 4) * 8] u64
    pub decode_graphs: Vec<Option<CudaGraphExec>>,       // 1 persistent CUDA graph per slot (T=1)
    pub batch_decode_graphs: Vec<Option<CudaGraphExec>>, // 1 persistent CUDA graph per batch size B (2..=8)
    pub verify_graphs: Vec<Vec<Option<CudaGraphExec>>>,  // persistent speculative verify CUDA Graph [slot][k_blk * 2 + record_taps]
    pub verify_stoch_graphs: Vec<Vec<Option<CudaGraphExec>>>, // persistent stochastic verify+sample+rollback graph [slot][k_blk]
    pub rollback_graphs: Vec<Option<CudaGraphExec>>,     // persistent single-slot varlen rollback CUDA Graph [slot]
    pub batch_verify_graphs: std::collections::HashMap<(Vec<usize>, usize), CudaGraphExec>, // persistent batched DFlash2 verify graphs keyed by (slot_indices, blk_sz)
    pub batch_verify_hits: std::collections::HashMap<(Vec<usize>, usize), u32>,            // hit counts so 1-step tail transitions don't waste capture time
    pub batch_rollback_graphs: std::collections::HashMap<(Vec<usize>, usize), CudaGraphExec>,
    pub batch_rollback_hits: std::collections::HashMap<(Vec<usize>, usize), u32>,
    pub batch_varlen_graphs: std::collections::HashMap<(Vec<usize>, usize, usize), CudaGraphExec>, // (slot_indices, t_bucket, max_blk)
    pub batch_varlen_hits: std::collections::HashMap<(Vec<usize>, usize, usize), u32>,
    pub batch_varlen_rollback_graphs: std::collections::HashMap<(Vec<usize>, usize), CudaGraphExec>,
    pub batch_varlen_rollback_hits: std::collections::HashMap<(Vec<usize>, usize), u32>,
    pub ple_host_buf: Vec<u8>,       // reusable host scratch for PLE gather (zero allocs!)
    pub ple_decode_pinned: PinnedBuf,// 256 KB pinned host scratch for async decode PLE gather (T<=64)
    pub ple_row_ids: DeviceBuf,      // [max_t * 16] u32 row indices for GPU-resident PLE gather

    pub hyper: DeviceBuf,          // [max_t, 8192] bf16
    pub hyper_norm: DeviceBuf,     // [max_t, 8192] bf16
    pub hc_mid: DeviceBuf,         // [max_t, 256] bf16
    pub hc_mix_pre: DeviceBuf,     // [max_t, 8192] bf16
    pub hc_inj_pre: DeviceBuf,     // [max_t, 4] bf16
    pub block_in: DeviceBuf,       // [max_t, 2048] bf16
    pub block_out: DeviceBuf,      // [max_t, 2048] bf16

    // PLE scratch
    pub ple_emb: DeviceBuf,        // [max_t, 2048] bf16
    pub ple_key: DeviceBuf,        // [max_t, 8192] bf16
    pub ple_val: DeviceBuf,        // [max_t, 2048] bf16
    pub ple_gated: DeviceBuf,      // [max_t, 8192] bf16
    pub ple_conv_out: DeviceBuf,   // [max_t, 8192] bf16

    // GDN & QSA scratch
    pub qkv_buf: DeviceBuf,        // [max_t, 8192] bf16 (also Q+Gate for QSA)
    pub qkv_conv: DeviceBuf,       // [max_t, 8192] bf16
    pub z_buf: DeviceBuf,          // [max_t, 4096] bf16 (also QSA Q)
    pub a_buf: DeviceBuf,          // [max_t, 32] bf16
    pub b_buf: DeviceBuf,          // [max_t, 32] bf16
    pub gdn_out: DeviceBuf,        // [max_t, 4096] bf16 (also QSA Gate)
    pub gdn_normed: DeviceBuf,     // [max_t, 4096] bf16 (also QSA attn_out)
    pub k_buf: DeviceBuf,          // [max_t, 512] bf16
    pub v_buf: DeviceBuf,          // [max_t, 512] bf16
    pub idx_qk_buf: DeviceBuf,     // [max_t, 640] bf16
    pub idx_q_buf: DeviceBuf,      // [max_t, 512] bf16
    pub idx_max_blocks: usize,     // dynamic: max((max_ctx + 3) / 4, 65536) (supports up to 1M+ ctx)
    pub idx_scores: DeviceBuf,     // [48, idx_max_blocks] f32 (prefill scores 48 tiles per launch; batched decode uses <= 8 rows)
    pub idx_top_blocks: DeviceBuf, // [max(8, ceil(max_t/16)), 512] i32

    // MoE scratch
    pub router_logits: DeviceBuf,  // [max_t, 256] f32
    pub topk_idx: DeviceBuf,       // [max_t, 8] i32
    pub topk_w: DeviceBuf,         // [max_t, 8] f32
    pub moe_inter: DeviceBuf,      // [max_t * 8, 512] bf16
    pub shared_g: DeviceBuf,       // [max_t, 512] bf16
    pub shared_u: DeviceBuf,       // [max_t, 512] bf16
    pub shared_out: DeviceBuf,     // [max_t, 2048] bf16
    pub shared_logit: DeviceBuf,   // [max_t, 1] bf16

    // Expert-grouped prefill MoE scratch
    pub moe_deq_w1: DeviceBuf,     // [512, 2048] bf16
    pub moe_deq_w2: DeviceBuf,     // [2048, 512] bf16
    pub moe_gather: DeviceBuf,     // [max_t, 2048] bf16
    pub moe_eg: DeviceBuf,         // [max_t, 512] bf16
    pub moe_eu: DeviceBuf,         // [max_t, 512] bf16
    pub moe_ed: DeviceBuf,         // [max_t, 2048] bf16
    pub moe_ed_all: DeviceBuf,     // [(max_t * 8 + 256 * 31), 2048] bf16 (zero-scatter prefill MoE)
    pub moe_prefill_act_fp4: DeviceBuf,
    pub moe_prefill_act_sc: DeviceBuf,
    pub moe_prefill_eg: DeviceBuf,
    pub moe_prefill_inter_fp4: DeviceBuf,
    pub moe_prefill_inter_sc: DeviceBuf,
    pub moe_prefill_meta: DeviceBuf, // [num_experts * 5] i32: {tok_off, count, pad_off, sc_row_off, slot}
    pub moe_inv_row: DeviceBuf,    // [max_t * 8] i32
    pub moe_acc_f32: DeviceBuf,    // [max_t, 2048] f32
    pub moe_group_buf: DeviceBuf,  // [1 + 64 + 64 + 512] i32 for small-T GPU expert grouping
    pub moe_tok_idx: DeviceBuf,    // [max_t] i32
    pub moe_tok_w: DeviceBuf,      // [max_t] f32
    pub moe_route_scratch: DeviceBuf, // GPU prefill MoE routing: [counts E][offsets E][pad_offsets E][chunk bases] i32

    // Dequant scratch for FP8/NVFP4 dense prefill (max = 8192 x 2048 = 32 MB)
    pub dequant_scratch: DeviceBuf,
    pub fp8_act_sc: DeviceBuf,     // [max_t] f32 persistent rowwise FP8 activation scale (safe across scratch reuse)
    pub logits: DeviceBuf,         // [VOCAB_SIZE] f32
    pub argmax_dev: DeviceBuf,     // [1] i32
    pub topk20_ids_dev: DeviceBuf, // [8 * 20] i32
    pub topk20_vals_dev: DeviceBuf,// [8 * 20] f32

    // DFlash2 taps & lossless 8-token verify + sub-ms GDN/PLE rollback buffers
    pub dflash_taps: DeviceBuf,    // [max_t, 5 * H] bf16
    pub verify_logits: DeviceBuf,  // [8, VOCAB_SIZE] f32
    pub verify_argmax: DeviceBuf,  // [8] i32
    pub stoch_ctl: DeviceBuf,      // 32B sampling params + seed for graph-resident sampling
    pub stoch_out: DeviceBuf,      // [4] i32: k, bonus, keep, pad
    pub stoch_seen_mask: DeviceBuf,// presence-penalty seen-token bitmask
    pub stoch_seen_host: Vec<u32>, // reusable host bitmask scratch
    pub ple_conv_backup: DeviceBuf,
    pub ple_conv_in_hist: DeviceBuf,
    pub gdn_conv_backup: Vec<DeviceBuf>,   // 30 x [8192, 3] bf16
    pub gdn_ssm_backup: Vec<DeviceBuf>,    // 30 x [32, 128, 128] f32
    pub gdn_qkv_in_hist: Vec<DeviceBuf>,   // 30 x [8, 8192] bf16
    pub gdn_qkv_conv_hist: Vec<DeviceBuf>, // 30 x [8, 8192] bf16
    pub gdn_a_hist: Vec<DeviceBuf>,        // 30 x [8, 32] bf16
    pub gdn_b_hist: Vec<DeviceBuf>,        // 30 x [8, 32] bf16
    // Batched MTP=1 rollback backups (up to 4 concurrent agents)
    pub batch_ple_backup: Vec<DeviceBuf>,        // 4 x ple_conv_state
    pub batch_gdn_conv_backup: Vec<Vec<DeviceBuf>>, // 4 x 30 x gdn_conv_state
    pub batch_gdn_ssm_backup: Vec<Vec<DeviceBuf>>,  // 4 x 30 x gdn_ssm_state
}

impl Workspace {
    pub fn new(cfg: &ModelConfig, max_t: usize, max_ctx: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc_count = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let hc_lowrank = cfg.hc_lowrank;
        let num_layers = cfg.num_layers;
        let num_gdn = cfg.num_gdn_layers();
        let gdn_qkv_dim = cfg.gdn_qkv_dim();
        let gdn_v_dim = cfg.gdn_v_dim();
        let gdn_v_heads = cfg.gdn_v_heads;
        let gdn_k_dim = cfg.gdn_key_head_dim;
        let gdn_v_head_dim = cfg.gdn_val_head_dim;
        let gdn_conv_len = cfg.gdn_conv_kernel_dim.saturating_sub(1);
        let qsa_q_dim = cfg.qsa_q_dim();
        let qsa_kv_dim = cfg.qsa_kv_dim();
        let qsa_idx_q_dim = cfg.qsa_idx_q_dim();
        let qsa_idx_qk_dim = cfg.qsa_idx_qk_dim();
        let qkv_buf_dim = gdn_qkv_dim.max(2 * qsa_q_dim);
        let qsa_or_gdn_v_dim = gdn_v_dim.max(qsa_q_dim);
        let num_experts = cfg.num_experts;
        let top_k = cfg.top_k;
        let moe_inter = cfg.moe_inter;
        let shared_inter = cfg.shared_inter;
        let vocab_size = cfg.vocab_size;

        let idx_max_blocks = ((max_ctx + cfg.qsa_idx_compress_ratio - 1) / cfg.qsa_idx_compress_ratio)
            .max(QSA_IDX_MAX_BLOCKS);
        let idx_top_rows = 8.max((max_t + 15) / 16);
        let moe_group_buf_elems = 1 + num_experts * 20;
        Ok(Self {
            max_t,
            token_ids: DeviceBuf::alloc(max_t * 4)?,
            d_pos: DeviceBuf::alloc(4)?,
            d_batch_pos: DeviceBuf::alloc(8 * 4)?,
            d_batch_row: DeviceBuf::alloc(8 * 4)?,
            d_batch_len: DeviceBuf::alloc(8 * 4)?,
            d_batch_active_t: DeviceBuf::alloc(4)?,
            d_batch_n_accept: DeviceBuf::alloc(8 * 4)?,
            batch_ptrs_dev: DeviceBuf::alloc((1 + num_layers * 7) * 8 * 8)?,
            decode_graphs: (0..8).map(|_| None).collect(),
            batch_decode_graphs: (0..9).map(|_| None).collect(),
            verify_graphs: (0..8).map(|_| (0..(MAX_VERIFY_K + 1) * 2).map(|_| None).collect()).collect(),
            verify_stoch_graphs: (0..8).map(|_| (0..(MAX_VERIFY_K + 1) * 2).map(|_| None).collect()).collect(),
            rollback_graphs: (0..8).map(|_| None).collect(),
            batch_verify_graphs: std::collections::HashMap::new(),
            batch_verify_hits: std::collections::HashMap::new(),
            batch_rollback_graphs: std::collections::HashMap::new(),
            batch_rollback_hits: std::collections::HashMap::new(),
            batch_varlen_graphs: std::collections::HashMap::new(),
            batch_varlen_hits: std::collections::HashMap::new(),
            batch_varlen_rollback_graphs: std::collections::HashMap::new(),
            batch_varlen_rollback_hits: std::collections::HashMap::new(),
            ple_host_buf: Vec::with_capacity(max_t * h * 2),
            ple_decode_pinned: PinnedBuf::alloc(64 * h * 2)?,
            ple_row_ids: DeviceBuf::alloc(max_t * 16 * 4)?,

            hyper: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hyper_norm: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hc_mid: DeviceBuf::alloc(max_t * hc_lowrank * 2)?,
            hc_mix_pre: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            hc_inj_pre: DeviceBuf::alloc(max_t * hc_count * 2)?,
            block_in: DeviceBuf::alloc(max_t * h * 2)?,
            block_out: DeviceBuf::alloc(max_t * h * 2)?,

            ple_emb: DeviceBuf::alloc(max_t * h * 2)?,
            ple_key: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            ple_val: DeviceBuf::alloc(max_t * h * 2)?,
            ple_gated: DeviceBuf::alloc(max_t * hc_dim * 2)?,
            ple_conv_out: DeviceBuf::alloc(max_t * hc_dim * 2)?,

            qkv_buf: DeviceBuf::alloc(max_t * qkv_buf_dim * 2)?,
            qkv_conv: DeviceBuf::alloc(max_t * gdn_qkv_dim * 2)?,
            z_buf: DeviceBuf::alloc(max_t * qsa_or_gdn_v_dim * 2)?,
            a_buf: DeviceBuf::alloc(max_t * gdn_v_heads * 2)?,
            b_buf: DeviceBuf::alloc(max_t * gdn_v_heads * 2)?,
            gdn_out: DeviceBuf::alloc(max_t * qsa_or_gdn_v_dim * 2)?,
            gdn_normed: DeviceBuf::alloc(max_t * qsa_or_gdn_v_dim * 2)?,
            k_buf: DeviceBuf::alloc(max_t * qsa_kv_dim * 2)?,
            v_buf: DeviceBuf::alloc(max_t * qsa_kv_dim * 2)?,
            idx_qk_buf: DeviceBuf::alloc(max_t * qsa_idx_qk_dim * 2)?,
            idx_q_buf: DeviceBuf::alloc(max_t * qsa_idx_q_dim * 2)?,
            idx_max_blocks,
            // Must match IDX_PREFILL_TILE_BATCH in cuda/kernels.cu (>= 8 for batched decode)
            idx_scores: DeviceBuf::alloc(48 * idx_max_blocks * 4)?,
            idx_top_blocks: DeviceBuf::alloc(idx_top_rows * 512 * 4)?,

            router_logits: DeviceBuf::alloc(max_t * num_experts * 4)?,
            topk_idx: DeviceBuf::alloc(max_t * top_k * 4)?,
            topk_w: DeviceBuf::alloc(max_t * top_k * 4)?,
            moe_inter: DeviceBuf::alloc(max_t * top_k * moe_inter * 2)?,
            shared_g: DeviceBuf::alloc(max_t * shared_inter * 2)?,
            shared_u: DeviceBuf::alloc(max_t * shared_inter * 2)?,
            shared_out: DeviceBuf::alloc(max_t * h * 2)?,
            shared_logit: DeviceBuf::alloc(max_t * 2)?,

            moe_deq_w1: DeviceBuf::alloc(moe_inter * h * 2)?,
            moe_deq_w2: DeviceBuf::alloc(h * moe_inter * 2)?,
            moe_gather: DeviceBuf::alloc(max_t * h * 2)?,
            moe_eg: DeviceBuf::alloc(max_t * (2 * moe_inter) * 2)?, // fused [max_t, 2*moe_inter] gate+up
            moe_eu: DeviceBuf::alloc(16)?,
            moe_ed: DeviceBuf::alloc(max_t * h * 2)?,
            moe_ed_all: DeviceBuf::alloc((max_t * top_k + num_experts * 31) * h * 2)?,
            moe_prefill_act_fp4: DeviceBuf::alloc((max_t * top_k + num_experts * 31) * (h / 2))?,
            moe_prefill_act_sc: DeviceBuf::alloc((max_t * top_k + num_experts * 127) * ((((h / 16) + 3) / 4) * 4))?,
            moe_prefill_eg: DeviceBuf::alloc((max_t * top_k + num_experts * 31) * (2 * moe_inter) * 2)?,
            moe_prefill_inter_fp4: DeviceBuf::alloc((max_t * top_k + num_experts * 31) * (moe_inter / 2))?,
            moe_prefill_inter_sc: DeviceBuf::alloc((max_t * top_k + num_experts * 127) * ((((moe_inter / 16) + 3) / 4) * 4))?,
            moe_prefill_meta: DeviceBuf::alloc(num_experts * 5 * 4)?,
            moe_inv_row: DeviceBuf::alloc(max_t * top_k * 4)?,
            moe_acc_f32: DeviceBuf::alloc(max_t.max(64 * top_k) * h * 4)?,
            moe_group_buf: DeviceBuf::alloc(moe_group_buf_elems.max(5121) * 4)?,
            moe_tok_idx: DeviceBuf::alloc(max_t * top_k * 4)?,
            moe_tok_w: DeviceBuf::alloc(max_t * top_k * 4)?,
            moe_route_scratch: DeviceBuf::alloc(unsafe { moe_route_scratch_ints((max_t * top_k) as i32, num_experts as i32) } as usize * 4)?,

            dequant_scratch: DeviceBuf::alloc(
                (max_t * hc_dim + max_t * 4 + 4096)
                    .max(max_t * (hc_dim / 2) + ((max_t + 127) / 128) * 128 * 512 + 4096)
                    .max(hc_dim * h * 2)
            )?,
            fp8_act_sc: DeviceBuf::alloc(max_t * 4 + 256)?,
            logits: DeviceBuf::alloc(vocab_size * 4)?,
            argmax_dev: DeviceBuf::alloc(4)?,
            topk20_ids_dev: DeviceBuf::alloc(MAX_BATCH_VERIFY_T * 20 * 4)?,
            topk20_vals_dev: DeviceBuf::alloc(MAX_BATCH_VERIFY_T * 20 * 4)?,
            stoch_ctl: DeviceBuf::alloc(32)?,
            stoch_out: DeviceBuf::alloc(16)?,
            stoch_seen_mask: DeviceBuf::alloc((VOCAB_SIZE / 32 + 1) * 4)?,
            stoch_seen_host: Vec::new(),

            dflash_taps: DeviceBuf::alloc(max_t * 5 * h * 2)?,
            verify_logits: DeviceBuf::alloc(MAX_BATCH_VERIFY_T * vocab_size * 4)?,
            verify_argmax: DeviceBuf::alloc(MAX_BATCH_VERIFY_T * 4)?,
            ple_conv_backup: DeviceBuf::alloc(hc_dim * PLE_CONV_STATE_LEN * 2)?,
            ple_conv_in_hist: DeviceBuf::alloc(MAX_BATCH_VERIFY_T * hc_dim * 2)?,
            gdn_conv_backup: (0..num_gdn).map(|_| DeviceBuf::alloc(gdn_qkv_dim * gdn_conv_len * 2)).collect::<Result<Vec<_>>>()?,
            gdn_ssm_backup: (0..num_gdn).map(|_| DeviceBuf::alloc(gdn_v_heads * gdn_k_dim * gdn_v_head_dim * 2)).collect::<Result<Vec<_>>>()?,
            gdn_qkv_in_hist: (0..num_gdn).map(|_| DeviceBuf::alloc(MAX_BATCH_VERIFY_T * gdn_qkv_dim * 2)).collect::<Result<Vec<_>>>()?,
            gdn_qkv_conv_hist: (0..num_gdn).map(|_| DeviceBuf::alloc(MAX_BATCH_VERIFY_T * gdn_qkv_dim * 2)).collect::<Result<Vec<_>>>()?,
            gdn_a_hist: (0..num_gdn).map(|_| DeviceBuf::alloc(MAX_BATCH_VERIFY_T * gdn_v_heads * 2)).collect::<Result<Vec<_>>>()?,
            gdn_b_hist: (0..num_gdn).map(|_| DeviceBuf::alloc(MAX_BATCH_VERIFY_T * gdn_v_heads * 2)).collect::<Result<Vec<_>>>()?,
            batch_ple_backup: (0..8).map(|_| DeviceBuf::alloc(hc_dim * PLE_CONV_STATE_LEN * 2)).collect::<Result<Vec<_>>>()?,
            batch_gdn_conv_backup: (0..8).map(|_| (0..num_gdn).map(|_| DeviceBuf::alloc(gdn_qkv_dim * gdn_conv_len * 2)).collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?,
            batch_gdn_ssm_backup: (0..8).map(|_| (0..num_gdn).map(|_| DeviceBuf::alloc(gdn_v_heads * gdn_k_dim * gdn_v_head_dim * 2)).collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?,
        })
    }
}

// ============================================================================
// Forward Pass (CUDA-Graphed T=1 Decode + Tensor-Core Expert-Grouped Prefill)
// ============================================================================

impl Qwen4Model {
    fn run_hc_pre(&self, ws: &Workspace, hc: &HyperConnWeights, t: usize) -> Result<()> {
        self.run_hc_pre_with_inject(ws, hc, t, false)
    }

    fn run_hc_pre_with_inject(&self, ws: &Workspace, hc: &HyperConnWeights, t: usize, pending_inject: bool) -> Result<()> {
        let ti = t as i32;
        let h = self.config.hidden_size;
        let hc_dim = self.config.hc_dim();
        let hc_lowrank = self.config.hc_lowrank;
        let hc_count = self.config.hc_count;
        let is_h2048 = h == 2048 && hc_lowrank == 256;
        let is_h2560 = h == 2560 && hc_lowrank == 320;

        if is_h2560 {
            static HC_CHUNK_MAX_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let hc_chunk_max_t = *HC_CHUNK_MAX_T.get_or_init(|| {
                std::env::var("TORTOISE_HC_CHUNK_MAX_T")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(8)
            });
            if t <= hc_chunk_max_t {
                if let (LinearWeight::Dual { nvfp4: md, .. }, LinearWeight::Dual { fp8: mu_fp8, .. }) = (&hc.mix_down, &hc.mix_up) {
                    let mut off = 0usize;
                    while off < t {
                        let cur = (t - off).min(8);
                        let cur_i = cur as i32;
                        unsafe {
                            let hyp_ptr = ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                            let hnorm_ptr = ws.hyper_norm.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                            let hmid_ptr = ws.hc_mid.as_mut_u8_ptr().add(off * hc_lowrank * 2) as *mut c_void;
                            let blk_in_ptr = ws.block_in.as_mut_u8_ptr().add(off * h * 2) as *mut c_void;
                            let inj_out_ptr = ws.hc_inj_pre.as_mut_u8_ptr().add(off * hc_count * 2) as *mut c_void;
                            if pending_inject {
                                let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                                launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
                                    hyp_ptr, bout_ptr, inj_out_ptr as *const c_void,
                                    hc.hc_norm.as_ptr(), hnorm_ptr, cur_i, RMS_EPS,
                                );
                            } else {
                                launch_group_rmsnorm_1pw_bf16(
                                    hyp_ptr as *const c_void, hc.hc_norm.as_ptr(), hnorm_ptr,
                                    cur_i, hc_dim as i32, h as i32, RMS_EPS,
                                );
                            }
                            let inj_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                            if let (Some(ref wm), Some(ref sm)) = (&md.wm, &md.sm) {
                                launch_hc_mix_down_silu_inject_mma_nvfp4(
                                    hnorm_ptr as *const c_void,
                                    wm.as_u8_ptr(), sm.as_u8_ptr(), md.row_scale.as_f32_ptr(),
                                    inj_ptr, hmid_ptr, inj_out_ptr, cur_i, hc_lowrank as i32, hc_dim as i32,
                                );
                            } else {
                                launch_hc_mix_down_silu_inject_nvfp4_h2560(
                                    hnorm_ptr as *const c_void,
                                    md.data.as_u8_ptr(), md.scale_fp8.as_u8_ptr(), md.row_scale.as_f32_ptr(),
                                    inj_ptr, hmid_ptr, inj_out_ptr, cur_i,
                                );
                            }
                            launch_hc_mix_up_streams_fp8_h2560(
                                hmid_ptr as *const c_void, hnorm_ptr as *const c_void,
                                mu_fp8.data.as_u8_ptr(), mu_fp8.scale.as_f32_ptr(),
                                blk_in_ptr, cur_i,
                            );
                        }
                        off += cur;
                    }
                    return Ok(());
                }
            }
            if t <= 8 {
                if let (LinearWeight::Nvfp4(md), LinearWeight::Nvfp4(mu)) = (&hc.mix_down, &hc.mix_up) {
                    unsafe {
                        if pending_inject {
                            launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
                                ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(),
                                hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, RMS_EPS,
                            );
                        } else {
                            launch_group_rmsnorm_1pw_bf16(
                                ws.hyper.as_ptr(), hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                ti, hc_dim as i32, h as i32, RMS_EPS,
                            );
                        }
                    }
                    let inj_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                    unsafe {
                        launch_hc_mix_down_silu_inject_nvfp4_h2560(
                            ws.hyper_norm.as_ptr(),
                            md.data.as_u8_ptr(), md.scale_fp8.as_u8_ptr(), md.row_scale.as_f32_ptr(),
                            inj_ptr, ws.hc_mid.as_mut_ptr(), ws.hc_inj_pre.as_mut_ptr(), ti,
                        );
                        launch_hc_mix_up_streams_nvfp4_h2560(
                            ws.hc_mid.as_ptr(), ws.hyper_norm.as_ptr(),
                            mu.data.as_u8_ptr(), mu.scale_fp8.as_u8_ptr(), mu.row_scale.as_f32_ptr(),
                            ws.block_in.as_mut_ptr(), ti,
                        );
                    }
                    return Ok(());
                }
            }
            if t <= 7 {
                if let (LinearWeight::Fp8(md), LinearWeight::Fp8(mu)) = (&hc.mix_down, &hc.mix_up) {
                    unsafe {
                        if pending_inject {
                            launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
                                ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(),
                                hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, RMS_EPS,
                            );
                        } else {
                            launch_group_rmsnorm_1pw_bf16(
                                ws.hyper.as_ptr(), hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                ti, hc_dim as i32, h as i32, RMS_EPS,
                            );
                        }
                    }
                    let inj_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                    unsafe {
                        launch_hc_mix_down_silu_inject_fp8_h2560(
                            ws.hyper_norm.as_ptr(),
                            md.data.as_u8_ptr(), md.scale.as_f32_ptr(),
                            inj_ptr, ws.hc_mid.as_mut_ptr(), ws.hc_inj_pre.as_mut_ptr(),
                            ti,
                        );
                        launch_hc_mix_up_streams_fp8_h2560(
                            ws.hc_mid.as_ptr(), ws.hyper_norm.as_ptr(),
                            mu.data.as_u8_ptr(), mu.scale.as_f32_ptr(),
                            ws.block_in.as_mut_ptr(), ti,
                        );
                    }
                    return Ok(());
                }
            }
        }

        if is_h2048 {
            // Dual-resident HC: Tensor-Core W4A16 MMA NVFP4 mix_down + mix_up (single pass up to M<=64 -> decode + C4 + C8!),
            // and L2-chunked fused FP8 TC for prefill (t > 64)!
            static HC_H2048_CHUNK_MAX_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let hc_h2048_chunk_max_t = *HC_H2048_CHUNK_MAX_T.get_or_init(|| {
                std::env::var("TORTOISE_HC_CHUNK_MAX_T")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(64)
            });
            if t <= hc_h2048_chunk_max_t {
                if let (LinearWeight::Dual { nvfp4: md, .. }, LinearWeight::Dual { fp8: mu_fp8, nvfp4: mu_nvfp4 }) = (&hc.mix_down, &hc.mix_up) {
                    if let (Some(ref md_wm), Some(ref md_sm), Some(ref mu_wm), Some(ref mu_sm)) = (&md.wm, &md.sm, &mu_nvfp4.wm, &mu_nvfp4.sm) {
                        let mut off = 0usize;
                        while off < t {
                            let cur = (t - off).min(64);
                            let cur_i = cur as i32;
                            unsafe {
                                let hyp_ptr = ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                                let hnorm_ptr = ws.hyper_norm.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                                let hmid_ptr = ws.hc_mid.as_mut_u8_ptr().add(off * hc_lowrank * 2) as *mut c_void;
                                let blk_in_ptr = ws.block_in.as_mut_u8_ptr().add(off * h * 2) as *mut c_void;
                                let inj_out_ptr = ws.hc_inj_pre.as_mut_u8_ptr().add(off * hc_count * 2) as *mut c_void;
                                if pending_inject {
                                    let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                                    launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                                        hyp_ptr, bout_ptr, inj_out_ptr as *const c_void,
                                        hc.hc_norm.as_ptr(), hnorm_ptr, cur_i, RMS_EPS,
                                    );
                                } else {
                                    launch_group_rmsnorm_1pw_bf16(
                                        hyp_ptr as *const c_void, hc.hc_norm.as_ptr(), hnorm_ptr,
                                        cur_i, hc_dim as i32, h as i32, RMS_EPS,
                                    );
                                }
                                let inj_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                                launch_hc_mix_down_silu_inject_mma_nvfp4(
                                    hnorm_ptr as *const c_void,
                                    md_wm.as_u8_ptr(), md_sm.as_u8_ptr(), md.row_scale.as_f32_ptr(),
                                    inj_ptr, hmid_ptr, inj_out_ptr, cur_i, hc_lowrank as i32, hc_dim as i32,
                                );
                                launch_hc_mix_up_streams_mma_nvfp4(
                                    hmid_ptr as *const c_void, hnorm_ptr as *const c_void,
                                    mu_wm.as_u8_ptr(), mu_sm.as_u8_ptr(), mu_nvfp4.row_scale.as_f32_ptr(),
                                    blk_in_ptr, cur_i, h as i32, hc_lowrank as i32,
                                );
                            }
                            off += cur;
                        }
                        return Ok(());
                    }
                    let mut off = 0usize;
                    while off < t {
                        let cur = (t - off).min(8);
                        let cur_i = cur as i32;
                        unsafe {
                            let hyp_ptr = ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                            let hnorm_ptr = ws.hyper_norm.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                            let hmid_ptr = ws.hc_mid.as_mut_u8_ptr().add(off * hc_lowrank * 2) as *mut c_void;
                            let blk_in_ptr = ws.block_in.as_mut_u8_ptr().add(off * h * 2) as *mut c_void;
                            let inj_out_ptr = ws.hc_inj_pre.as_mut_u8_ptr().add(off * hc_count * 2) as *mut c_void;
                            if pending_inject {
                                let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                                launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                                    hyp_ptr, bout_ptr, inj_out_ptr as *const c_void,
                                    hc.hc_norm.as_ptr(), hnorm_ptr, cur_i, RMS_EPS,
                                );
                            } else {
                                launch_group_rmsnorm_1pw_bf16(
                                    hyp_ptr as *const c_void, hc.hc_norm.as_ptr(), hnorm_ptr,
                                    cur_i, hc_dim as i32, h as i32, RMS_EPS,
                                );
                            }
                            let inj_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                            launch_hc_mix_down_silu_inject_nvfp4(
                                hnorm_ptr as *const c_void,
                                md.data.as_u8_ptr(), md.scale_fp8.as_u8_ptr(), md.row_scale.as_f32_ptr(),
                                inj_ptr, hmid_ptr, inj_out_ptr, cur_i,
                            );
                            launch_hc_mix_up_streams_fp8(
                                hmid_ptr as *const c_void, hnorm_ptr as *const c_void,
                                mu_fp8.data.as_u8_ptr(), mu_fp8.scale.as_f32_ptr(),
                                blk_in_ptr, cur_i,
                            );
                        }
                        off += cur;
                    }
                    return Ok(());
                }
            }
            if let (LinearWeight::Nvfp4(md), LinearWeight::Nvfp4(mu)) = (&hc.mix_down, &hc.mix_up) {
                if t <= 8 {
                    unsafe {
                        if pending_inject {
                            launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                                ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(),
                                hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, RMS_EPS,
                            );
                        } else {
                            launch_group_rmsnorm_1pw_bf16(
                                ws.hyper.as_ptr(), hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                ti, hc_dim as i32, h as i32, RMS_EPS,
                            );
                        }
                    }
                    let inj_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                    unsafe {
                        launch_hc_mix_down_silu_inject_nvfp4(
                            ws.hyper_norm.as_ptr(),
                            md.data.as_u8_ptr(),
                            md.scale_fp8.as_u8_ptr(),
                            md.row_scale.as_f32_ptr(),
                            inj_ptr,
                            ws.hc_mid.as_mut_ptr(),
                            ws.hc_inj_pre.as_mut_ptr(),
                            ti,
                        );
                        launch_hc_mix_up_streams_nvfp4(
                            ws.hc_mid.as_ptr(),
                            ws.hyper_norm.as_ptr(),
                            mu.data.as_u8_ptr(),
                            mu.scale_fp8.as_u8_ptr(),
                            mu.row_scale.as_f32_ptr(),
                            ws.block_in.as_mut_ptr(),
                            ti,
                        );
                    }
                    return Ok(());
                }
                // L2-resident chunked HC pre-mix + fused inject/group-RMSNorm/NVFP4-quantize + fused NVFP4 TC mix_up (zero hc_mix_pre DRAM!)
                static HC_NVFP4_TC_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_hc_nvfp4_tc = hc_lowrank == 256 && *HC_NVFP4_TC_ENV.get_or_init(|| {
                    std::env::var("TORTOISE_HC_NVFP4_TC").as_deref() != Ok("0")
                });
                static HC_L2_CHUNK_ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let hc_l2_chunk = *HC_L2_CHUNK_ENV.get_or_init(|| {
                    std::env::var("TORTOISE_HC_L2_CHUNK")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .filter(|&v| v >= 128)
                        .unwrap_or(if use_hc_nvfp4_tc { 256 } else { 512 })
                });
                let act_fp4 = ws.dequant_scratch.as_mut_u8_ptr();
                let inj_w_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                let mut off = 0usize;
                while off < t {
                    let cur = (t - off).min(hc_l2_chunk);
                    let cur_i = cur as i32;
                    let down_fp4_bytes = ((cur * (hc_dim / 2)) + 255) & !255;
                    let down_sc = unsafe { act_fp4.add(down_fp4_bytes) };
                    unsafe {
                        let hyp_ptr = ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                        let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                        let bin_ptr = ws.block_in.as_mut_u8_ptr().add(off * h * 2) as *mut c_void;
                        let inj_ptr = ws.hc_inj_pre.as_mut_u8_ptr().add(off * hc_count * 2) as *mut c_void;
                        if use_hc_nvfp4_tc {
                            if pending_inject {
                                launch_hc_inject_group_rmsnorm_1pw_to_nvfp4_swz_h2048(
                                    hyp_ptr, bout_ptr, inj_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                    inj_w_ptr, inj_ptr, ws.hyper_norm.as_mut_ptr(),
                                    act_fp4, down_sc, cur_i, RMS_EPS,
                                );
                            } else {
                                launch_group_rmsnorm_1pw_to_nvfp4_swz_h2048(
                                    hyp_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                    inj_w_ptr, inj_ptr, ws.hyper_norm.as_mut_ptr(),
                                    act_fp4, down_sc, cur_i, RMS_EPS,
                                );
                            }
                            let err_d = cublaslt_gemm_nvfp4_nt(
                                cur_i, hc_lowrank as i32, hc_dim as i32,
                                act_fp4, down_sc,
                                md.data.as_u8_ptr(), md.scale_fp8_swz.as_u8_ptr(),
                                ws.hc_mid.as_mut_ptr(),
                            );
                            let act_fp4_bytes = ((cur * (hc_lowrank / 2)) + 255) & !255;
                            let act_sc = act_fp4.add(act_fp4_bytes);
                            if err_d == 0 {
                                launch_scale_rows_hc_silu_to_nvfp4_linear_k256(
                                    ws.hc_mid.as_ptr(), md.row_scale.as_f32_ptr(),
                                    act_fp4, act_sc, cur_i, 0.25,
                                );
                            } else {
                                self.cublas.linear_nvfp4_nt(cur_i, md, ws.hyper_norm.as_ptr(), ws.hc_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (cur * hc_lowrank) as i32, 0.25);
                                launch_quantize_bf16_to_nvfp4_linear(ws.hc_mid.as_ptr(), act_fp4, act_sc, cur_i, hc_lowrank as i32);
                            }
                            launch_hc_mix_up_streams_tc_nvfp4(
                                act_fp4, act_sc,
                                mu.data.as_u8_ptr(), mu.scale_fp8.as_u8_ptr(), mu.row_scale.as_f32_ptr(),
                                ws.hyper_norm.as_ptr(), bin_ptr, cur_i, h as i32, hc_lowrank as i32,
                            );
                            off += cur;
                            continue;
                        }
                        if pending_inject {
                            launch_hc_inject_and_group_rmsnorm_1pw_and_quantize_nvfp4_bf16(
                                hyp_ptr, bout_ptr, inj_ptr as *const c_void,
                                hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                act_fp4, down_sc, cur_i, RMS_EPS,
                            );
                        } else {
                            launch_group_rmsnorm_1pw_and_quantize_nvfp4_bf16(
                                hyp_ptr as *const c_void, hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                act_fp4, down_sc, cur_i, RMS_EPS,
                            );
                        }
                        let err_d = cublaslt_gemm_nvfp4_nt(
                            cur_i, hc_lowrank as i32, hc_dim as i32,
                            act_fp4, down_sc,
                            md.data.as_u8_ptr(), md.scale_fp8_swz.as_u8_ptr(),
                            ws.hc_mid.as_mut_ptr(),
                        );
                        let act_fp4_bytes = ((cur * (hc_lowrank / 2)) + 255) & !255;
                        let act_sc = act_fp4.add(act_fp4_bytes);
                        if err_d == 0 && hc_lowrank == 256 {
                            launch_scale_rows_hc_silu_to_nvfp4_swizzled_k256(
                                ws.hc_mid.as_ptr(), md.row_scale.as_f32_ptr(),
                                act_fp4, act_sc, cur_i, 0.25,
                            );
                        } else {
                            if err_d == 0 {
                                launch_scale_rows_bf16(ws.hc_mid.as_mut_ptr(), md.row_scale.as_f32_ptr(), std::ptr::null(), cur_i, hc_lowrank as i32);
                            } else {
                                self.cublas.linear_nvfp4_nt(cur_i, md, ws.hyper_norm.as_ptr(), ws.hc_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            }
                            launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (cur * hc_lowrank) as i32, 0.25);
                            launch_quantize_bf16_act_to_nvfp4_swizzled(ws.hc_mid.as_ptr(), act_fp4, act_sc, std::ptr::null_mut(), cur_i, hc_lowrank as i32);
                        }
                        let err = cublaslt_gemm_nvfp4_nt(
                            cur_i, hc_dim as i32, hc_lowrank as i32,
                            act_fp4, act_sc,
                            mu.data.as_u8_ptr(), mu.scale_fp8_swz.as_u8_ptr(),
                            ws.hc_mix_pre.as_mut_ptr(),
                        );
                        if err == 0 {
                            launch_hc_mix_streams_scaled_and_inject_bf16(
                                ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(),
                                mu.row_scale.as_f32_ptr(), inj_w_ptr,
                                bin_ptr, inj_ptr, cur_i, h as i32,
                            );
                        } else {
                            self.cublas.linear_nvfp4_nt(cur_i, mu, ws.hc_mid.as_ptr(), ws.hc_mix_pre.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            launch_hc_mix_streams_and_inject_bf16(
                                ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(), inj_w_ptr,
                                bin_ptr, inj_ptr, cur_i, h as i32,
                            );
                        }
                    }
                    off += cur;
                }
                return Ok(());
            }

            // Fused FP8 Hyper-Connection fast path (t <= 7: 1-launch scalar is faster; t >= 8 uses cuBLASLt FP8 TC!)
            if t <= 7 {
                if let (LinearWeight::Fp8(md), LinearWeight::Fp8(mu)) = (&hc.mix_down, &hc.mix_up) {
                    unsafe {
                        if pending_inject {
                            launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                                ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(),
                                hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, RMS_EPS,
                            );
                        } else {
                            launch_group_rmsnorm_1pw_bf16(
                                ws.hyper.as_ptr(), hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                ti, hc_dim as i32, h as i32, RMS_EPS,
                            );
                        }
                    }
                    let inj_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                    unsafe {
                        launch_hc_mix_down_silu_inject_fp8(
                            ws.hyper_norm.as_ptr(),
                            md.data.as_u8_ptr(), md.scale.as_f32_ptr(),
                            inj_ptr, ws.hc_mid.as_mut_ptr(), ws.hc_inj_pre.as_mut_ptr(),
                            ti,
                        );
                        launch_hc_mix_up_streams_fp8(
                            ws.hc_mid.as_ptr(), ws.hyper_norm.as_ptr(),
                            mu.data.as_u8_ptr(), mu.scale.as_f32_ptr(),
                            ws.block_in.as_mut_ptr(), ti,
                        );
                    }
                    return Ok(());
                }
            }
        }

        // L2-chunked fused Rowwise-FP8 TC path for H=2048 & H=2560 Dual/Fp8 (t >= 16 -> single-pass TC for C=4/C=8 & all prefills!)
        if t >= 16 && (is_h2048 || is_h2560) {
            static HC_FP8_TC_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_hc_fp8_tc = *HC_FP8_TC_ENV.get_or_init(|| {
                std::env::var("TORTOISE_HC_FP8_TC").as_deref() != Ok("0")
            });
            if use_hc_fp8_tc {
                let fp8_pair = match (&hc.mix_down, &hc.mix_up) {
                    (LinearWeight::Fp8(md), LinearWeight::Fp8(mu))
                    | (LinearWeight::Dual { fp8: md, .. }, LinearWeight::Dual { fp8: mu, .. }) => Some((md, mu)),
                    _ => None,
                };
                if let Some((md, mu)) = fp8_pair {
                    static HC_FP8_CHUNK_ENV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    let hc_chunk = *HC_FP8_CHUNK_ENV.get_or_init(|| {
                        std::env::var("TORTOISE_HC_FP8_CHUNK")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .filter(|&v| v >= 64)
                            .unwrap_or(256)
                    });
                    let base = ws.dequant_scratch.as_mut_u8_ptr();
                    let act_fp8 = base;
                    let act_sc_off = ((hc_chunk * hc_dim) + 255) & !255;
                    let act_sc = unsafe { base.add(act_sc_off) as *mut f32 };
                    let mid_fp8_off = act_sc_off + (((hc_chunk * 4) + 255) & !255);
                    let mid_fp8 = unsafe { base.add(mid_fp8_off) };
                    let mid_sc_off = mid_fp8_off + (((hc_chunk * hc_lowrank) + 255) & !255);
                    let mid_sc = unsafe { base.add(mid_sc_off) as *mut f32 };
                    let inj_w_ptr = hc.block_inject.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                    let mut off = 0usize;
                    while off < t {
                        let rem = t - off;
                        if rem < 16 {
                            // Small tail (< 16 tokens): use exact fused FP8 decode kernels in slices of <= 7 (zero double-inject!).
                            let cur = rem.min(7);
                            let cur_i = cur as i32;
                            unsafe {
                                let hyp_ptr = ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                                let hnorm_ptr = ws.hyper_norm.as_mut_ptr();
                                let hmid_ptr = ws.hc_mid.as_mut_ptr();
                                let bin_ptr = ws.block_in.as_mut_u8_ptr().add(off * h * 2) as *mut c_void;
                                let inj_ptr = ws.hc_inj_pre.as_mut_u8_ptr().add(off * hc_count * 2) as *mut c_void;
                                if pending_inject {
                                    let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                                    if is_h2048 {
                                        launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                                            hyp_ptr, bout_ptr, inj_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                            hnorm_ptr, cur_i, RMS_EPS,
                                        );
                                    } else {
                                        launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
                                            hyp_ptr, bout_ptr, inj_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                            hnorm_ptr, cur_i, RMS_EPS,
                                        );
                                    }
                                } else {
                                    launch_group_rmsnorm_1pw_bf16(
                                        hyp_ptr as *const c_void, hc.hc_norm.as_ptr(), hnorm_ptr,
                                        cur_i, hc_dim as i32, h as i32, RMS_EPS,
                                    );
                                }
                                if is_h2048 {
                                    launch_hc_mix_down_silu_inject_fp8(
                                        hnorm_ptr as *const c_void,
                                        md.data.as_u8_ptr(), md.scale.as_f32_ptr(),
                                        inj_w_ptr, hmid_ptr, inj_ptr, cur_i,
                                    );
                                    launch_hc_mix_up_streams_fp8(
                                        hmid_ptr as *const c_void, hnorm_ptr as *const c_void,
                                        mu.data.as_u8_ptr(), mu.scale.as_f32_ptr(),
                                        bin_ptr, cur_i,
                                    );
                                } else {
                                    launch_hc_mix_down_silu_inject_fp8_h2560(
                                        hnorm_ptr as *const c_void,
                                        md.data.as_u8_ptr(), md.scale.as_f32_ptr(),
                                        inj_w_ptr, hmid_ptr, inj_ptr, cur_i,
                                    );
                                    launch_hc_mix_up_streams_fp8_h2560(
                                        hmid_ptr as *const c_void, hnorm_ptr as *const c_void,
                                        mu.data.as_u8_ptr(), mu.scale.as_f32_ptr(),
                                        bin_ptr, cur_i,
                                    );
                                }
                            }
                            off += cur;
                            continue;
                        }
                        let cur = rem.min(hc_chunk) & !15;
                        let cur_i = cur as i32;
                        unsafe {
                            let hyp_ptr = ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void;
                            let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                            let bin_ptr = ws.block_in.as_mut_u8_ptr().add(off * h * 2) as *mut c_void;
                            let inj_ptr = ws.hc_inj_pre.as_mut_u8_ptr().add(off * hc_count * 2) as *mut c_void;
                            if pending_inject {
                                if is_h2048 {
                                    launch_hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_h2048(
                                        hyp_ptr, bout_ptr, inj_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                        inj_w_ptr, inj_ptr,
                                        ws.hyper_norm.as_mut_ptr(), act_fp8, act_sc, cur_i, RMS_EPS,
                                    );
                                } else {
                                    launch_hc_inject_group_rmsnorm_1pw_to_fp8_rowwise_h2560(
                                        hyp_ptr, bout_ptr, inj_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                        inj_w_ptr, inj_ptr,
                                        ws.hyper_norm.as_mut_ptr(), act_fp8, act_sc, cur_i, RMS_EPS,
                                    );
                                }
                            } else if is_h2048 {
                                launch_group_rmsnorm_1pw_to_fp8_rowwise_h2048(
                                    hyp_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                    inj_w_ptr, inj_ptr,
                                    ws.hyper_norm.as_mut_ptr(), act_fp8, act_sc, cur_i, RMS_EPS,
                                );
                            } else {
                                launch_group_rmsnorm_1pw_to_fp8_rowwise_h2560(
                                    hyp_ptr as *const c_void, hc.hc_norm.as_ptr(),
                                    inj_w_ptr, inj_ptr,
                                    ws.hyper_norm.as_mut_ptr(), act_fp8, act_sc, cur_i, RMS_EPS,
                                );
                            }
                            let e1 = cublaslt_gemm_fp8_nt_noscale(
                                cur_i, hc_lowrank as i32, hc_dim as i32,
                                act_fp8, md.data.as_u8_ptr(), ws.hc_mid.as_mut_ptr(), 0,
                            );
                            if e1 != 0 { bail!("cublaslt_gemm_fp8_nt_noscale HC mix_down failed: {} (cur={})", e1, cur); }
                            if is_h2048 {
                                launch_scale_outer_hc_silu_to_fp8_rowwise_k256(
                                    ws.hc_mid.as_ptr(), act_sc, md.scale.as_f32_ptr(),
                                    mid_fp8, mid_sc, cur_i, 0.25,
                                );
                            } else {
                                launch_scale_outer_hc_silu_to_fp8_rowwise_k320(
                                    ws.hc_mid.as_ptr(), act_sc, md.scale.as_f32_ptr(),
                                    mid_fp8, mid_sc, cur_i, 0.25,
                                );
                            }
                            launch_hc_mix_up_streams_tc_fp8(
                                mid_fp8, mid_sc, mu.data.as_u8_ptr(), mu.scale.as_f32_ptr(),
                                ws.hyper_norm.as_ptr(), bin_ptr, cur_i, h as i32, hc_lowrank as i32,
                            );
                        }
                        off += cur;
                    }
                    return Ok(());
                }
            }
        }

        // L2-cache-tiled prefill HC path (t >= 512): keeps hyper_norm_tile + hc_mix_pre_tile
        // + mix_down/mix_up resident in GB10's 24 MB L2 cache -> cuts DRAM traffic ~5x!
        if t >= 512 {
            // Optional native sm_121 MXFP8 (VEC32_UE8M0) path for H=2560: halves weight L2 footprint
            // (13.1 MB BF16 -> 6.55 MB MXFP8) and uses 172 TFLOPS MXFP8 Tensor Cores for mix_down/mix_up.
            static HC_MXFP8_ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
            let use_hc_mxfp8 = (*HC_MXFP8_ENV.get_or_init(|| {
                std::env::var("TORTOISE_HC_MXFP8").ok().map(|v| v != "0")
            }))
            .unwrap_or(false);
            if use_hc_mxfp8 && (hc_dim & 31) == 0 && (hc_lowrank & 31) == 0 {
                let mx_pair = match (&hc.mix_down, &hc.mix_up) {
                    (LinearWeight::Fp8(md), LinearWeight::Fp8(mu))
                    | (LinearWeight::Dual { fp8: md, .. }, LinearWeight::Dual { fp8: mu, .. }) => {
                        match (&md.mx_data, &md.mx_scale, &mu.mx_data, &mu.mx_scale) {
                            (Some(md_w), Some(md_s), Some(mu_w), Some(mu_s)) => Some((md_w, md_s, mu_w, mu_s)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some((md_w, md_s, mu_w, mu_s)) = mx_pair {
                    static HC_TILE_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                    let hc_tile = (*HC_TILE_ENV.get_or_init(|| {
                        std::env::var("TORTOISE_HC_TILE").ok().and_then(|v| v.parse::<usize>().ok())
                    }))
                    .unwrap_or(512)
                    .max(64);
                    static HC_FUSE_INJ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let fuse_inj = *HC_FUSE_INJ.get_or_init(|| {
                        std::env::var("TORTOISE_HC_FUSE_INJ").map(|v| v != "0").unwrap_or(true)
                    });
                    let base = ws.dequant_scratch.as_mut_u8_ptr();
                    let md_act_bytes = ((hc_tile * hc_dim) + 255) & !255;
                    let mu_act_bytes = ((hc_tile * hc_lowrank) + 255) & !255;
                    let md_act_fp8 = base;
                    let md_act_sc = unsafe { base.add(md_act_bytes) };
                    let mu_act_fp8 = base;
                    let mu_act_sc = unsafe { base.add(mu_act_bytes) };

                    let mut off = 0usize;
                    while off < t {
                        let cur = (t - off).min(hc_tile);
                        let cur_i = cur as i32;
                        let hyp_ptr = unsafe { ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void };
                        let blk_ptr = unsafe { (ws.block_in.as_mut_u8_ptr()).add(off * h * 2) as *mut c_void };
                        unsafe {
                            if pending_inject && (is_h2048 || is_h2560) {
                                let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                                let inj_in_ptr = (ws.hc_inj_pre.as_ptr() as *const u8).add(off * hc_count * 2) as *const c_void;
                                if is_h2048 {
                                    launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                                        hyp_ptr, bout_ptr, inj_in_ptr, hc.hc_norm.as_ptr(),
                                        ws.hyper_norm.as_mut_ptr(), cur_i, RMS_EPS,
                                    );
                                } else {
                                    launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
                                        hyp_ptr, bout_ptr, inj_in_ptr, hc.hc_norm.as_ptr(),
                                        ws.hyper_norm.as_mut_ptr(), cur_i, RMS_EPS,
                                    );
                                }
                            } else {
                                if pending_inject {
                                    let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                                    let inj_in_ptr = (ws.hc_inj_pre.as_ptr() as *const u8).add(off * hc_count * 2) as *const c_void;
                                    launch_hc_inject_bf16(hyp_ptr, bout_ptr, inj_in_ptr, cur_i, h as i32);
                                }
                                launch_group_rmsnorm_1pw_bf16(
                                    hyp_ptr as *const c_void, hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                    cur_i, hc_dim as i32, h as i32, RMS_EPS,
                                );
                            }
                        }
                        if cur >= 32 {
                            unsafe {
                                launch_quantize_bf16_to_mxfp8_swizzle(ws.hyper_norm.as_ptr(), md_act_fp8, md_act_sc, cur_i, hc_dim as i32);
                                let e1 = cublaslt_gemm_mxfp8_nt(
                                    cur_i, hc_lowrank as i32, hc_dim as i32,
                                    md_act_fp8, md_act_sc, md_w.as_u8_ptr(), md_s.as_u8_ptr(),
                                    ws.hc_mid.as_mut_ptr(), 0,
                                );
                                if e1 != 0 {
                                    bail!("cublaslt_gemm_mxfp8_nt HC mix_down failed: {}", e1);
                                }
                                launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (cur * hc_lowrank) as i32, 0.25);
                                launch_quantize_bf16_to_mxfp8_swizzle(ws.hc_mid.as_ptr(), mu_act_fp8, mu_act_sc, cur_i, hc_lowrank as i32);
                                let e2 = cublaslt_gemm_mxfp8_nt(
                                    cur_i, hc_dim as i32, hc_lowrank as i32,
                                    mu_act_fp8, mu_act_sc, mu_w.as_u8_ptr(), mu_s.as_u8_ptr(),
                                    ws.hc_mix_pre.as_mut_ptr(), 0,
                                );
                                if e2 != 0 {
                                    bail!("cublaslt_gemm_mxfp8_nt HC mix_up failed: {}", e2);
                                }
                            }
                        } else {
                            self.cublas.linear_weight_nt(cur_i, &hc.mix_down, ws.hyper_norm.as_ptr(), ws.hc_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            unsafe {
                                launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (cur * hc_lowrank) as i32, 0.25);
                            }
                            self.cublas.linear_weight_nt(cur_i, &hc.mix_up, ws.hc_mid.as_ptr(), ws.hc_mix_pre.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        }
                        if fuse_inj && (is_h2048 || is_h2560) {
                            let (inj_w_ptr, inj_out_ptr) = match &hc.block_inject {
                                Some(inj_w) => (
                                    inj_w.as_ptr(),
                                    unsafe { (ws.hc_inj_pre.as_mut_u8_ptr()).add(off * hc_count * 2) as *mut c_void },
                                ),
                                None => (std::ptr::null(), std::ptr::null_mut()),
                            };
                            unsafe {
                                launch_hc_mix_streams_and_inject_bf16(
                                    ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(),
                                    inj_w_ptr, blk_ptr, inj_out_ptr, cur_i, h as i32,
                                );
                            }
                        } else {
                            unsafe {
                                launch_hc_mix_streams_bf16(ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(), blk_ptr, cur_i, h as i32);
                            }
                            if let Some(ref inj_w) = hc.block_inject {
                                let inj_out = unsafe { (ws.hc_inj_pre.as_mut_u8_ptr()).add(off * hc_count * 2) as *mut c_void };
                                self.cublas.linear_bf16_nt(cur_i, hc_count as i32, hc_dim as i32, ws.hyper_norm.as_ptr(), inj_w.as_ptr(), inj_out, false)?;
                            }
                        }
                        off += cur;
                    }
                    return Ok(());
                }
            }

            // Pre-dequantize mix_down and mix_up once if FP8 (stays hot in L2 across all tiles!)
            let (md_bf16, mu_bf16) = match (&hc.mix_down, &hc.mix_up) {
                (LinearWeight::Fp8(md), LinearWeight::Fp8(mu))
                | (LinearWeight::Dual { fp8: md, .. }, LinearWeight::Dual { fp8: mu, .. }) => {
                    let md_bytes = (md.n as usize) * (md.k as usize) * 2;
                    let md_ptr = ws.dequant_scratch.as_mut_ptr();
                    let mu_ptr = unsafe { ws.dequant_scratch.as_mut_u8_ptr().add(md_bytes) as *mut c_void };
                    unsafe {
                        launch_dequant_fp8_to_bf16_rowwise(md.data.as_u8_ptr(), md.scale.as_f32_ptr(), md_ptr, md.n, md.k);
                        launch_dequant_fp8_to_bf16_rowwise(mu.data.as_u8_ptr(), mu.scale.as_f32_ptr(), mu_ptr, mu.n, mu.k);
                    }
                    (Some(md_ptr as *const c_void), Some(mu_ptr as *const c_void))
                }
                (LinearWeight::Bf16 { data: md, .. }, LinearWeight::Bf16 { data: mu, .. }) => {
                    (Some(md.as_ptr()), Some(mu.as_ptr()))
                }
                _ => (None, None),
            };
            if let (Some(md_w), Some(mu_w)) = (md_bf16, mu_bf16) {
                static HC_TILE_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                let hc_tile = (*HC_TILE_ENV.get_or_init(|| {
                    std::env::var("TORTOISE_HC_TILE").ok().and_then(|v| v.parse::<usize>().ok())
                }))
                .unwrap_or(512)
                .max(64);
                static HC_FUSE_INJ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let fuse_inj = *HC_FUSE_INJ.get_or_init(|| {
                    std::env::var("TORTOISE_HC_FUSE_INJ").map(|v| v != "0").unwrap_or(true)
                });
                let mut off = 0usize;
                while off < t {
                    let cur = (t - off).min(hc_tile);
                    let cur_i = cur as i32;
                    let hyp_ptr = unsafe { ws.hyper.as_mut_u8_ptr().add(off * hc_dim * 2) as *mut c_void };
                    let blk_ptr = unsafe { (ws.block_in.as_mut_u8_ptr()).add(off * h * 2) as *mut c_void };
                    unsafe {
                        if pending_inject && (is_h2048 || is_h2560) {
                            let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                            let inj_in_ptr = (ws.hc_inj_pre.as_ptr() as *const u8).add(off * hc_count * 2) as *const c_void;
                            if is_h2048 {
                                launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                                    hyp_ptr, bout_ptr, inj_in_ptr, hc.hc_norm.as_ptr(),
                                    ws.hyper_norm.as_mut_ptr(), cur_i, RMS_EPS,
                                );
                            } else {
                                launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
                                    hyp_ptr, bout_ptr, inj_in_ptr, hc.hc_norm.as_ptr(),
                                    ws.hyper_norm.as_mut_ptr(), cur_i, RMS_EPS,
                                );
                            }
                        } else {
                            if pending_inject {
                                let bout_ptr = (ws.block_out.as_ptr() as *const u8).add(off * h * 2) as *const c_void;
                                let inj_in_ptr = (ws.hc_inj_pre.as_ptr() as *const u8).add(off * hc_count * 2) as *const c_void;
                                launch_hc_inject_bf16(hyp_ptr, bout_ptr, inj_in_ptr, cur_i, h as i32);
                            }
                            launch_group_rmsnorm_1pw_bf16(
                                hyp_ptr as *const c_void, hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                                cur_i, hc_dim as i32, h as i32, RMS_EPS,
                            );
                        }
                    }
                    self.cublas.linear_bf16_nt(cur_i, hc_lowrank as i32, hc_dim as i32, ws.hyper_norm.as_ptr(), md_w, ws.hc_mid.as_mut_ptr(), false)?;
                    unsafe {
                        launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (cur * hc_lowrank) as i32, 0.25);
                    }
                    static HC_FUSE_UP_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let fuse_up = *HC_FUSE_UP_ENV.get_or_init(|| {
                        std::env::var("TORTOISE_HC_FUSE_UP").map(|v| v != "0").unwrap_or(true)
                    });
                    if fuse_up && (is_h2048 || is_h2560) {
                        if let Some(ref inj_w) = hc.block_inject {
                            let inj_out = unsafe { (ws.hc_inj_pre.as_mut_u8_ptr()).add(off * hc_count * 2) as *mut c_void };
                            self.cublas.linear_bf16_nt(cur_i, hc_count as i32, hc_dim as i32, ws.hyper_norm.as_ptr(), inj_w.as_ptr(), inj_out, false)?;
                        }
                        unsafe {
                            launch_hc_mix_up_streams_tc_bf16(
                                ws.hc_mid.as_ptr(), mu_w, ws.hyper_norm.as_ptr(), blk_ptr,
                                cur_i, h as i32, hc_lowrank as i32,
                            );
                        }
                    } else {
                        self.cublas.linear_bf16_nt(cur_i, hc_dim as i32, hc_lowrank as i32, ws.hc_mid.as_ptr(), mu_w, ws.hc_mix_pre.as_mut_ptr(), false)?;
                        if fuse_inj && (is_h2048 || is_h2560) {
                            let (inj_w_ptr, inj_out_ptr) = match &hc.block_inject {
                                Some(inj_w) => (
                                    inj_w.as_ptr(),
                                    unsafe { (ws.hc_inj_pre.as_mut_u8_ptr()).add(off * hc_count * 2) as *mut c_void },
                                ),
                                None => (std::ptr::null(), std::ptr::null_mut()),
                            };
                            unsafe {
                                launch_hc_mix_streams_and_inject_bf16(
                                    ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(),
                                    inj_w_ptr, blk_ptr, inj_out_ptr, cur_i, h as i32,
                                );
                            }
                        } else {
                            unsafe {
                                launch_hc_mix_streams_bf16(ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(), blk_ptr, cur_i, h as i32);
                            }
                            if let Some(ref inj_w) = hc.block_inject {
                                let inj_out = unsafe { (ws.hc_inj_pre.as_mut_u8_ptr()).add(off * hc_count * 2) as *mut c_void };
                                self.cublas.linear_bf16_nt(cur_i, hc_count as i32, hc_dim as i32, ws.hyper_norm.as_ptr(), inj_w.as_ptr(), inj_out, false)?;
                            }
                        }
                    }
                    off += cur;
                }
                return Ok(());
            }
        }

        // Generic NVFP4 / FP8 / BF16 Hyper-Connection path
        unsafe {
            if pending_inject && (is_h2048 || is_h2560) {
                if is_h2048 {
                    launch_hc_inject_and_group_rmsnorm_1pw_h2048_bf16(
                        ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(),
                        hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, RMS_EPS,
                    );
                } else {
                    launch_hc_inject_and_group_rmsnorm_1pw_h2560_bf16(
                        ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(),
                        hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, RMS_EPS,
                    );
                }
            } else {
                if pending_inject {
                    launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), ti, h as i32);
                }
                launch_group_rmsnorm_1pw_bf16(
                    ws.hyper.as_ptr(), hc.hc_norm.as_ptr(), ws.hyper_norm.as_mut_ptr(),
                    ti, hc_dim as i32, h as i32, RMS_EPS,
                );
            }
        }
        self.cublas.linear_weight_nt(ti, &hc.mix_down, ws.hyper_norm.as_ptr(), ws.hc_mid.as_mut_ptr(), false, &ws.dequant_scratch)?;
        unsafe {
            launch_hc_scale_silu_bf16(ws.hc_mid.as_mut_ptr(), (t * hc_lowrank) as i32, 0.25);
        }
        self.cublas.linear_weight_nt(ti, &hc.mix_up, ws.hc_mid.as_ptr(), ws.hc_mix_pre.as_mut_ptr(), false, &ws.dequant_scratch)?;
        unsafe {
            launch_hc_mix_streams_bf16(ws.hc_mix_pre.as_ptr(), ws.hyper_norm.as_ptr(), ws.block_in.as_mut_ptr(), ti, h as i32);
        }
        if let Some(ref inj_w) = hc.block_inject {
            self.cublas.linear_bf16_nt(ti, hc_count as i32, hc_dim as i32, ws.hyper_norm.as_ptr(), inj_w.as_ptr(), ws.hc_inj_pre.as_mut_ptr(), false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_experts_with_buffers(
        &self,
        ws: &Workspace,
        w_gate_up: &DeviceBuf,
        s_gate_up: &DeviceBuf,
        s_gate_up_swz: &DeviceBuf,
        s2_gate: &DeviceBuf,
        s2_up: &DeviceBuf,
        w_down: &DeviceBuf,
        s_down: &DeviceBuf,
        s_down_swz: &DeviceBuf,
        s2_down: &DeviceBuf,
        t: usize,
        slot_remap: Option<&FxHashMap<usize, usize>>,
        d_active_t: *const i32,
        shared_add: Option<(*const c_void, *const c_void)>,
    ) -> Result<bool> {
        let ti = t as i32;
        let h = self.config.hidden_size;
        let moe_inter = self.config.moe_inter;
        let top_k = self.config.top_k;
        let num_experts = self.config.num_experts;
        let layout = self.config.expert_layout();
        let gw_bytes = layout.gate_w_bytes;
        let gs_bytes = layout.gate_s_bytes;

        static MOE_SMALL_T_MMA_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let moe_mma_min_t = *MOE_SMALL_T_MMA_MIN.get_or_init(|| {
            std::env::var("TORTOISE_MOE_SMALL_T_NVF4_MIN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
        });
        if (2..=64).contains(&t) {
            if t >= moe_mma_min_t && slot_remap.is_none() && (h & 127) == 0 && (moe_inter & 127) == 0 && num_experts <= 512 {
                let x_fp4 = ws.dequant_scratch.as_mut_u8_ptr();
                let x_sc = unsafe { x_fp4.add(((t * (h / 2)) + 255) & !255) };
                unsafe {
                    if let Some((shared_out, shared_logit)) = shared_add {
                        launch_moe_nvfp4_grouped_small_t_mma_add_shared(
                            ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                            w_gate_up.as_u8_ptr(), s_gate_up.as_u8_ptr(), s2_gate.as_f32_ptr(), s2_up.as_f32_ptr(),
                            w_down.as_u8_ptr(), s_down.as_u8_ptr(), s2_down.as_f32_ptr(),
                            ws.moe_group_buf.as_mut_i32_ptr(), x_fp4, x_sc,
                            ws.moe_prefill_inter_fp4.as_mut_u8_ptr(), ws.moe_prefill_inter_sc.as_mut_u8_ptr(),
                            ws.moe_acc_f32.as_mut_f32_ptr(), shared_out, shared_logit, ws.block_out.as_mut_ptr(),
                            ti, d_active_t, num_experts as i32, top_k as i32, h as i32, moe_inter as i32,
                        );
                        return Ok(true);
                    } else {
                        launch_moe_nvfp4_grouped_small_t_mma(
                            ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                            w_gate_up.as_u8_ptr(), s_gate_up.as_u8_ptr(), s2_gate.as_f32_ptr(), s2_up.as_f32_ptr(),
                            w_down.as_u8_ptr(), s_down.as_u8_ptr(), s2_down.as_f32_ptr(),
                            ws.moe_group_buf.as_mut_i32_ptr(), x_fp4, x_sc,
                            ws.moe_prefill_inter_fp4.as_mut_u8_ptr(), ws.moe_prefill_inter_sc.as_mut_u8_ptr(),
                            ws.moe_acc_f32.as_mut_f32_ptr(), ws.block_out.as_mut_ptr(),
                            ti, d_active_t, num_experts as i32, top_k as i32, h as i32, moe_inter as i32,
                        );
                    }
                }
            } else {
                unsafe {
                    if !d_active_t.is_null() {
                        launch_moe_nvfp4_grouped_small_t_varlen(
                            ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                            w_gate_up.as_u8_ptr(), s_gate_up.as_u8_ptr(), s2_gate.as_f32_ptr(),
                            w_gate_up.as_u8_ptr().add(gw_bytes), s_gate_up.as_u8_ptr().add(gs_bytes), s2_up.as_f32_ptr(),
                            w_down.as_u8_ptr(), s_down.as_u8_ptr(), s2_down.as_f32_ptr(),
                            ws.moe_group_buf.as_mut_i32_ptr(), ws.moe_inter.as_mut_ptr(),
                            ws.moe_acc_f32.as_mut_f32_ptr(), ws.block_out.as_mut_ptr(),
                            ti, d_active_t, top_k as i32, h as i32, moe_inter as i32,
                        );
                    } else {
                        launch_moe_nvfp4_grouped_small_t(
                            ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                            w_gate_up.as_u8_ptr(), s_gate_up.as_u8_ptr(), s2_gate.as_f32_ptr(),
                            w_gate_up.as_u8_ptr().add(gw_bytes), s_gate_up.as_u8_ptr().add(gs_bytes), s2_up.as_f32_ptr(),
                            w_down.as_u8_ptr(), s_down.as_u8_ptr(), s2_down.as_f32_ptr(),
                            ws.moe_group_buf.as_mut_i32_ptr(), ws.moe_inter.as_mut_ptr(),
                            ws.moe_acc_f32.as_mut_f32_ptr(), ws.block_out.as_mut_ptr(),
                            ti, top_k as i32, h as i32, moe_inter as i32,
                        );
                    }
                }
            }
        } else if t <= 64 {
            unsafe {
                launch_moe_nvfp4_gate_up_silu(
                    ws.block_in.as_ptr(), ws.topk_idx.as_i32_ptr(),
                    w_gate_up.as_u8_ptr(), s_gate_up.as_u8_ptr(), s2_gate.as_f32_ptr(),
                    w_gate_up.as_u8_ptr().add(gw_bytes), s_gate_up.as_u8_ptr().add(gs_bytes), s2_up.as_f32_ptr(),
                    ws.moe_inter.as_mut_ptr(), ti, top_k as i32, h as i32, moe_inter as i32,
                );
                launch_moe_nvfp4_down_reduce(
                    ws.moe_inter.as_ptr(), ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                    w_down.as_u8_ptr(), s_down.as_u8_ptr(), s2_down.as_f32_ptr(),
                    ws.block_out.as_mut_ptr(), ti, top_k as i32, h as i32, moe_inter as i32,
                );
            }
        } else {
            // Fast path: Native Blackwell sm_120a/sm_121a persistent kind::mxf4nvf4 grouped MoE
            // (zero host sync, fused W1+SiLU+NVFP4 quantize in registers/SMEM, coalesced W2 -> moe_ed_all).
            static USE_QWEN4_NVF4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_qwen4_nvf4 = *USE_QWEN4_NVF4.get_or_init(|| {
                std::env::var("TORTOISE_QWEN4_MOE_NVF4").as_deref() != Ok("0")
            });
            if use_qwen4_nvf4
                && slot_remap.is_none()
                && !moe_cpu_route()
                && h == 2048
                && moe_inter == 512
                && num_experts == 256
                && t >= 512
            {
                static USE_DIRECT_REDUCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_direct = *USE_DIRECT_REDUCE.get_or_init(|| {
                    std::env::var("TORTOISE_MOE_DIRECT_REDUCE").as_deref() == Ok("1")
                });
                let pre_fp4 = ws.dequant_scratch.as_mut_u8_ptr();
                let pre_sc = unsafe { pre_fp4.add(((t * (h / 2)) + 255) & !255) };
                if use_direct {
                    let rc = unsafe {
                        launch_moe_route_build_with_w(
                            ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                            (t * top_k) as i32, top_k as i32, num_experts as i32,
                            ws.moe_route_scratch.as_mut_i32_ptr(), ws.moe_tok_idx.as_mut_i32_ptr(),
                            ws.moe_inv_row.as_mut_f32_ptr(),
                        )
                    };
                    if rc != 0 {
                        bail!("launch_moe_route_build_with_w failed: {}", rc);
                    }
                    unsafe {
                        launch_quantize_bf16_to_nvfp4_linear(ws.block_in.as_ptr(), pre_fp4, pre_sc, ti, h as i32);
                        launch_qwen4_moe_prefill_nvf4_direct(
                            pre_fp4, pre_sc,
                            ws.moe_tok_idx.as_i32_ptr(), ws.moe_inv_row.as_f32_ptr(), ws.moe_route_scratch.as_i32_ptr(),
                            w_gate_up.as_u8_ptr(), s_gate_up.as_u8_ptr(),
                            s2_gate.as_f32_ptr(), s2_up.as_f32_ptr(),
                            w_down.as_u8_ptr(), s_down.as_u8_ptr(), s2_down.as_f32_ptr(),
                            ws.moe_prefill_inter_fp4.as_mut_u8_ptr(), ws.moe_prefill_inter_sc.as_mut_u8_ptr(),
                            ws.moe_prefill_act_fp4.as_mut_u8_ptr() as *mut i32,
                            ws.block_out.as_mut_ptr(),
                            ti, num_experts as i32, top_k as i32,
                        );
                    }
                } else {
                    let rc = unsafe {
                        launch_moe_route_build(
                            ws.topk_idx.as_i32_ptr(), (t * top_k) as i32, top_k as i32, num_experts as i32,
                            ws.moe_route_scratch.as_mut_i32_ptr(), ws.moe_tok_idx.as_mut_i32_ptr(), ws.moe_inv_row.as_mut_i32_ptr(),
                        )
                    };
                    if rc != 0 {
                        bail!("launch_moe_route_build failed: {}", rc);
                    }
                    unsafe {
                        launch_quantize_bf16_to_nvfp4_linear(ws.block_in.as_ptr(), pre_fp4, pre_sc, ti, h as i32);
                        launch_qwen4_moe_prefill_nvf4(
                            pre_fp4, pre_sc,
                            ws.moe_tok_idx.as_i32_ptr(), ws.moe_route_scratch.as_i32_ptr(),
                            w_gate_up.as_u8_ptr(), s_gate_up.as_u8_ptr(),
                            s2_gate.as_f32_ptr(), s2_up.as_f32_ptr(),
                            w_down.as_u8_ptr(), s_down.as_u8_ptr(),
                            ws.moe_prefill_inter_fp4.as_mut_u8_ptr(), ws.moe_prefill_inter_sc.as_mut_u8_ptr(),
                            ws.moe_prefill_act_fp4.as_mut_u8_ptr() as *mut i32,
                            ws.moe_ed_all.as_mut_ptr(),
                            ti, num_experts as i32, top_k as i32,
                        );
                        if let Some((shared_out, shared_logit)) = shared_add {
                            launch_moe_gather_reduce_add_shared_bf16(
                                ws.moe_ed_all.as_ptr(), ws.moe_inv_row.as_i32_ptr(),
                                ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                                s2_down.as_f32_ptr(), shared_out, shared_logit,
                                ws.block_out.as_mut_ptr(),
                                ti, h as i32, top_k as i32,
                            );
                        } else {
                            launch_moe_gather_reduce_bf16(
                                ws.moe_ed_all.as_ptr(), ws.moe_inv_row.as_i32_ptr(),
                                ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                                s2_down.as_f32_ptr(), ws.block_out.as_mut_ptr(),
                                ti, h as i32, top_k as i32,
                            );
                        }
                    }
                    return Ok(shared_add.is_some());
                }
                return Ok(false);
            }

            // Native Blackwell sm_121 FP4 Tensor-Core Expert-Grouped Prefill MoE (fused gate+up!)
            // Expert routing (counts, per-expert packed token list, inverse row map). Default: built on the GPU,
            // only the per-expert counts (num_experts i32) come back to the host for the cuBLASLt launch plan.
            // The CPU counting sort is kept for SSD-tiered experts (needs host ids for slot remap) and for A/B
            // (`TORTOISE_MOE_CPU_ROUTE=1`). Both produce identical tok_idx / inv_row.
            let gpu_route = slot_remap.is_none() && !moe_cpu_route();
            let mut idx_host: Vec<i32> = Vec::new();
            let mut counts = vec![0usize; num_experts];
            let mut offsets = vec![0usize; num_experts + 1];
            let mut pad_offsets = vec![0usize; num_experts + 1];
            if gpu_route {
                let rc = unsafe {
                    launch_moe_route_build(
                        ws.topk_idx.as_i32_ptr(), (t * top_k) as i32, top_k as i32, num_experts as i32,
                        ws.moe_route_scratch.as_mut_i32_ptr(), ws.moe_tok_idx.as_mut_i32_ptr(), ws.moe_inv_row.as_mut_i32_ptr(),
                    )
                };
                if rc != 0 {
                    bail!("launch_moe_route_build failed: {}", rc);
                }
                // Pre-quantize activations before the host routing sync so GPU quant overlaps CPU metadata planning.
                let pre_fp4_b = ws.dequant_scratch.as_mut_u8_ptr();
                unsafe {
                    let pre_sc_b = pre_fp4_b.add(((t * (h / 2)) + 255) & !255);
                    launch_quantize_bf16_to_nvfp4_linear(ws.block_in.as_ptr(), pre_fp4_b, pre_sc_b, ti, h as i32);
                }
                let mut counts_i32 = vec![0i32; num_experts];
                let cb = unsafe { std::slice::from_raw_parts_mut(counts_i32.as_mut_ptr() as *mut u8, num_experts * 4) };
                ws.moe_route_scratch.copy_to_host(cb)?;
                for e in 0..num_experts {
                    counts[e] = counts_i32[e] as usize;
                    offsets[e + 1] = offsets[e] + counts[e];
                    pad_offsets[e + 1] = pad_offsets[e] + ((counts[e] + 31) & !31);
                }
            } else {
                idx_host = vec![0i32; t * top_k];
                let idx_b = unsafe { std::slice::from_raw_parts_mut(idx_host.as_mut_ptr() as *mut u8, t * top_k * 4) };
                ws.topk_idx.copy_to_host(idx_b)?;

                for &e in &idx_host {
                    counts[e as usize] += 1;
                }
                for e in 0..num_experts {
                    offsets[e + 1] = offsets[e] + counts[e];
                    let pad_c = (counts[e] + 31) & !31;
                    pad_offsets[e + 1] = pad_offsets[e] + pad_c;
                }
                let mut cursors = offsets.clone();
                let mut packed_tok = vec![0i32; t * top_k];
                let mut inv_row = vec![0i32; t * top_k];
                for tok in 0..t {
                    for k in 0..top_k {
                        let e = idx_host[tok * top_k + k] as usize;
                        let pos = cursors[e];
                        cursors[e] += 1;
                        packed_tok[pos] = tok as i32;
                        inv_row[tok * top_k + k] = (pad_offsets[e] + (pos - offsets[e])) as i32;
                    }
                }
                let pt_b = unsafe { std::slice::from_raw_parts(packed_tok.as_ptr() as *const u8, packed_tok.len() * 4) };
                let ir_b = unsafe { std::slice::from_raw_parts(inv_row.as_ptr() as *const u8, inv_row.len() * 4) };
                ws.moe_tok_idx.copy_from_host(pt_b)?;
                ws.moe_inv_row.copy_from_host(ir_b)?;
                unsafe {
                    let p4 = ws.dequant_scratch.as_mut_u8_ptr();
                    let psc = p4.add(((t * (h / 2)) + 255) & !255);
                    launch_quantize_bf16_to_nvfp4_linear(ws.block_in.as_ptr(), p4, psc, ti, h as i32);
                }
            }

            let gs_swz_bytes = layout.gate_s_swz_bytes;
            let dw_bytes = layout.down_w_bytes;
            let ds_swz_bytes = layout.down_s_swz_bytes;

            let scratch_base = ws.dequant_scratch.as_mut_u8_ptr();
            let pre_fp4 = scratch_base;
            let pre_fp4_bytes = ((t * (h / 2)) + 255) & !255;
            let pre_sc = unsafe { scratch_base.add(pre_fp4_bytes) };
            // Activation NVFP4 quantization was enqueued on g_stream ahead of the routing sync.

            // Build batched active-expert metadata: {tok_off, count, pad_off, sc_row_off, slot}
            let mut slots_host: Vec<i32> = Vec::with_capacity(num_experts);
            let mut ci_pads_host: Vec<i32> = Vec::with_capacity(num_experts);
            let mut pad_offs_host: Vec<i32> = Vec::with_capacity(num_experts);
            let mut sc_row_offs_host: Vec<i32> = Vec::with_capacity(num_experts);
            let mut meta_host: Vec<i32> = Vec::with_capacity(num_experts * 5);
            let mut sc_row_cursor = 0usize;
            let mut max_m_pad = 0usize;
            for e in 0..num_experts {
                let count = counts[e];
                if count == 0 { continue; }
                let slot = match slot_remap {
                    Some(map) => map[&e],
                    None => e,
                };
                let ci_pad = (count + 31) & !31;
                let m_tiles_128 = ((ci_pad + 127) >> 7) << 7;
                if ci_pad > max_m_pad { max_m_pad = ci_pad; }
                meta_host.push(offsets[e] as i32);
                meta_host.push(count as i32);
                meta_host.push(pad_offsets[e] as i32);
                meta_host.push(sc_row_cursor as i32);
                meta_host.push(slot as i32);
                slots_host.push(slot as i32);
                ci_pads_host.push(ci_pad as i32);
                pad_offs_host.push(pad_offsets[e] as i32);
                sc_row_offs_host.push(sc_row_cursor as i32);
                sc_row_cursor += m_tiles_128;
            }
            let num_active = slots_host.len();
            if num_active > 0 {
                let meta_b = unsafe { std::slice::from_raw_parts(meta_host.as_ptr() as *const u8, meta_host.len() * 4) };
                ws.moe_prefill_meta.copy_from_host_async(meta_b)?;

                let h_sc_stride = (((h / 16) + 3) / 4) * 4;
                let i_sc_stride = (((moe_inter / 16) + 3) / 4) * 4;
                let act_fp4_all = ws.moe_prefill_act_fp4.as_mut_u8_ptr();
                let act_sc_all = ws.moe_prefill_act_sc.as_mut_u8_ptr();
                let eg_all = ws.moe_prefill_eg.as_mut_ptr();
                let inter_fp4_all = ws.moe_prefill_inter_fp4.as_mut_u8_ptr();
                let inter_sc_all = ws.moe_prefill_inter_sc.as_mut_u8_ptr();

                // L2-resident expert-batching: keeps act_fp4 + eg + inter_fp4 inside GB10's 24 MB L2
                // instead of spilling 268-419 MB of eg_all to DRAM on 256/512-expert 8K-16K prefill.
                static MOE_L2_ROWS_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                let l2_row_budget = (*MOE_L2_ROWS_ENV.get_or_init(|| {
                    std::env::var("TORTOISE_MOE_L2_ROWS").ok().and_then(|v| v.parse::<usize>().ok())
                }))
                .unwrap_or(if num_experts >= 512 && t >= 2048 {
                    6144
                } else if num_experts >= 256 && t >= 2048 {
                    4096
                } else {
                    0
                });

                let mut b_start = 0usize;
                while b_start < num_active {
                    let (b_end, b_max_m) = if l2_row_budget == 0 {
                        (num_active, max_m_pad)
                    } else {
                        let mut end = b_start;
                        let mut rows_acc = 0usize;
                        let mut max_m = 0usize;
                        while end < num_active {
                            let m = ci_pads_host[end] as usize;
                            if end > b_start && rows_acc + m > l2_row_budget {
                                break;
                            }
                            rows_acc += m;
                            if m > max_m { max_m = m; }
                            end += 1;
                        }
                        (end, max_m)
                    };
                    let b_cnt = (b_end - b_start) as i32;
                    unsafe {
                        let meta_ptr = ws.moe_prefill_meta.as_i32_ptr().add(b_start * 5);
                        // 1) Batched gather + scale swizzle for this L2-resident expert group
                        launch_moe_gather_nvfp4_swizzle_batched(
                            pre_fp4, pre_sc, ws.moe_tok_idx.as_i32_ptr(),
                            meta_ptr,
                            act_fp4_all, act_sc_all,
                            b_cnt, b_max_m as i32, h as i32,
                        );
                        // 2) Gate+Up Blackwell FP4 Tensor Core GEMMs overlapped across CUDA streams
                        let e1 = cublaslt_gemm_nvfp4_nt_moe_multi(
                            b_cnt, (2 * moe_inter) as i32, h as i32,
                            slots_host.as_ptr().add(b_start), ci_pads_host.as_ptr().add(b_start),
                            pad_offs_host.as_ptr().add(b_start), sc_row_offs_host.as_ptr().add(b_start),
                            act_fp4_all, act_sc_all, h_sc_stride,
                            w_gate_up.as_u8_ptr(), 2 * gw_bytes,
                            s_gate_up_swz.as_u8_ptr(), 2 * gs_swz_bytes,
                            eg_all,
                        );
                        if e1 != 0 {
                            bail!("cublaslt_gemm_nvfp4_nt_moe_multi MoE gate_up failed: {}", e1);
                        }
                        // 3) Batched SiLU(gate)*up + NVFP4 quantize (reads eg_all hot from L2!)
                        launch_moe_silu_mul_quantize_nvfp4_batched(
                            eg_all as *const c_void,
                            s2_gate.as_f32_ptr(), s2_up.as_f32_ptr(),
                            meta_ptr,
                            inter_fp4_all, inter_sc_all,
                            b_cnt, b_max_m as i32, moe_inter as i32,
                        );
                        // 4) Down Blackwell FP4 Tensor Core GEMMs (reads inter_fp4_all hot from L2!)
                        let e3 = cublaslt_gemm_nvfp4_nt_moe_multi(
                            b_cnt, h as i32, moe_inter as i32,
                            slots_host.as_ptr().add(b_start), ci_pads_host.as_ptr().add(b_start),
                            pad_offs_host.as_ptr().add(b_start), sc_row_offs_host.as_ptr().add(b_start),
                            inter_fp4_all, inter_sc_all, i_sc_stride,
                            w_down.as_u8_ptr(), dw_bytes,
                            s_down_swz.as_u8_ptr(), ds_swz_bytes,
                            ws.moe_ed_all.as_mut_ptr(),
                        );
                        if e3 != 0 {
                            bail!("cublaslt_gemm_nvfp4_nt_moe_multi MoE down failed: {}", e3);
                        }
                    }
                    b_start = b_end;
                }
            }
            if let Some(map) = slot_remap {
                let remapped: Vec<i32> = idx_host.iter().map(|&e| map[&(e as usize)] as i32).collect();
                let rb = unsafe { std::slice::from_raw_parts(remapped.as_ptr() as *const u8, remapped.len() * 4) };
                ws.topk_idx.copy_from_host_async(rb)?;
            }
            unsafe {
                if let Some((shared_out, shared_logit)) = shared_add {
                    launch_moe_gather_reduce_add_shared_bf16(
                        ws.moe_ed_all.as_ptr(), ws.moe_inv_row.as_i32_ptr(),
                        ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                        s2_down.as_f32_ptr(), shared_out, shared_logit,
                        ws.block_out.as_mut_ptr(),
                        ti, h as i32, top_k as i32,
                    );
                } else {
                    launch_moe_gather_reduce_bf16(
                        ws.moe_ed_all.as_ptr(), ws.moe_inv_row.as_i32_ptr(),
                        ws.topk_idx.as_i32_ptr(), ws.topk_w.as_f32_ptr(),
                        s2_down.as_f32_ptr(), ws.block_out.as_mut_ptr(),
                        ti, h as i32, top_k as i32,
                    );
                }
            }
            return Ok(shared_add.is_some());
        }
        Ok(false)
    }

    fn run_shared_expert(&self, ws: &Workspace, layer: &LayerWeights, t: usize) -> Result<()> {
        let ti = t as i32;
        let h = self.config.hidden_size;
        let shared_inter = self.config.shared_inter;
        let mut shared_fused = false;
        if t >= 64 {
            if let (LinearWeight::Nvfp4(wg), LinearWeight::Nvfp4(wu), LinearWeight::Nvfp4(wd)) =
                (&layer.shared_gate, &layer.shared_up, &layer.shared_down)
            {
                let act_fp4 = ws.dequant_scratch.as_mut_u8_ptr();
                let act_sc = unsafe { act_fp4.add(((t * (h / 2)) + 255) & !255) };
                unsafe {
                    launch_quantize_bf16_act_to_nvfp4_swizzled(ws.block_in.as_ptr(), act_fp4, act_sc, std::ptr::null_mut(), ti, h as i32);
                    let eg = cublaslt_gemm_nvfp4_nt(ti, wg.n, wg.k, act_fp4, act_sc, wg.data.as_u8_ptr(), wg.scale_fp8_swz.as_u8_ptr(), ws.shared_g.as_mut_ptr());
                    let eu = cublaslt_gemm_nvfp4_nt(ti, wu.n, wu.k, act_fp4, act_sc, wu.data.as_u8_ptr(), wu.scale_fp8_swz.as_u8_ptr(), ws.shared_u.as_mut_ptr());
                    if eg == 0 && eu == 0 {
                        let mid_sc = act_fp4.add(((t * (shared_inter / 2)) + 255) & !255);
                        launch_silu_mul_scaled_to_nvfp4_swizzled(
                            ws.shared_g.as_ptr(), ws.shared_u.as_ptr(),
                            wg.row_scale.as_f32_ptr(), wu.row_scale.as_f32_ptr(),
                            act_fp4, mid_sc, ti, shared_inter as i32,
                        );
                        let ed = cublaslt_gemm_nvfp4_nt(ti, wd.n, wd.k, act_fp4, mid_sc, wd.data.as_u8_ptr(), wd.scale_fp8_swz.as_u8_ptr(), ws.shared_out.as_mut_ptr());
                        if ed == 0 {
                            launch_scale_rows_bf16(ws.shared_out.as_mut_ptr(), wd.row_scale.as_f32_ptr(), std::ptr::null(), ti, wd.n);
                            shared_fused = true;
                        }
                    }
                }
            } else if let (
                LinearWeight::Fp8(wg) | LinearWeight::Dual { fp8: wg, .. },
                LinearWeight::Fp8(wu) | LinearWeight::Dual { fp8: wu, .. },
                LinearWeight::Fp8(wd) | LinearWeight::Dual { fp8: wd, .. },
            ) = (&layer.shared_gate, &layer.shared_up, &layer.shared_down)
            {
                if let (
                    Some(wg_d), Some(wg_s),
                    Some(wu_d), Some(wu_s),
                    Some(wd_d), Some(wd_s),
                ) = (&wg.mx_data, &wg.mx_scale, &wu.mx_data, &wu.mx_scale, &wd.mx_data, &wd.mx_scale)
                {
                    let act_fp8 = ws.dequant_scratch.as_mut_u8_ptr();
                    let act_sc_off = ((t * h) + 255) & !255;
                    let mid_sc_off = ((t * shared_inter) + 255) & !255;
                    let act_sc = unsafe { act_fp8.add(act_sc_off) };
                    let mid_sc = unsafe { act_fp8.add(mid_sc_off) };
                    unsafe {
                        launch_quantize_bf16_to_mxfp8_swizzle(ws.block_in.as_ptr(), act_fp8, act_sc, ti, h as i32);
                        let eg = cublaslt_gemm_mxfp8_nt(ti, wg.n, wg.k, act_fp8, act_sc, wg_d.as_u8_ptr(), wg_s.as_u8_ptr(), ws.shared_g.as_mut_ptr(), 0);
                        let eu = cublaslt_gemm_mxfp8_nt(ti, wu.n, wu.k, act_fp8, act_sc, wu_d.as_u8_ptr(), wu_s.as_u8_ptr(), ws.shared_u.as_mut_ptr(), 0);
                        if eg == 0 && eu == 0 {
                            launch_silu_mul_to_mxfp8_swizzled(ws.shared_g.as_ptr(), ws.shared_u.as_ptr(), act_fp8, mid_sc, ti, shared_inter as i32);
                            let ed = cublaslt_gemm_mxfp8_nt(ti, wd.n, wd.k, act_fp8, mid_sc, wd_d.as_u8_ptr(), wd_s.as_u8_ptr(), ws.shared_out.as_mut_ptr(), 0);
                            if ed == 0 {
                                shared_fused = true;
                            }
                        }
                    }
                }
            }
        }
        if !shared_fused {
            self.cublas.linear_weight_nt(ti, &layer.shared_gate, ws.block_in.as_ptr(), ws.shared_g.as_mut_ptr(), false, &ws.dequant_scratch)?;
            self.cublas.linear_weight_nt(ti, &layer.shared_up, ws.block_in.as_ptr(), ws.shared_u.as_mut_ptr(), false, &ws.dequant_scratch)?;
            unsafe {
                launch_silu_mul_bf16(ws.shared_g.as_ptr(), ws.shared_u.as_ptr(), ws.shared_g.as_mut_ptr(), (t * shared_inter) as i32);
            }
            self.cublas.linear_weight_nt(ti, &layer.shared_down, ws.shared_g.as_ptr(), ws.shared_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
        }
        self.cublas.linear_bf16_nt(ti, 1, h as i32, ws.block_in.as_ptr(), layer.shared_gate_proj.as_ptr(), ws.shared_logit.as_mut_ptr(), false)?;
        Ok(())
    }

    fn run_moe(&self, ws: &Workspace, layer: &LayerWeights, t: usize, d_active_t: *const i32) -> Result<()> {
        let ti = t as i32;
        let h = self.config.hidden_size;
        let num_experts = self.config.num_experts;
        let top_k = self.config.top_k;

        // 1. Router
        self.cublas.linear_bf16_nt(ti, num_experts as i32, h as i32, ws.block_in.as_ptr(), layer.router_w.as_ptr(), ws.router_logits.as_mut_ptr(), true)?;
        unsafe {
            launch_moe_softmax_topk(ws.router_logits.as_f32_ptr(), ws.topk_idx.as_mut_i32_ptr(), ws.topk_w.as_mut_f32_ptr(), ti, num_experts as i32, top_k as i32);
        }

        // For t >= 8 (batched/speculative decode & prefill), compute shared expert + sigmoid gate
        // BEFORE routed experts so its gated addition fuses directly into `moe_reduce_slots` /
        // `moe_gather_reduce_add_shared_bf16` (saves 40 kernel launches & block_out passes per step).
        let shared_add = if t >= 8 {
            self.run_shared_expert(ws, layer, t)?;
            Some((ws.shared_out.as_ptr(), ws.shared_logit.as_ptr()))
        } else {
            None
        };

        // 2. Routed NVFP4 Experts (either permanent resident buffers or SSD-tiered GPU slot pool)
        let shared_added = match &layer.experts {
            LayerExperts::Resident(exp) => {
                self.run_moe_experts_with_buffers(
                    ws,
                    &exp.w_gate_up, &exp.s_gate_up, &exp.s_gate_up_swz, &exp.s2_gate, &exp.s2_up,
                    &exp.w_down, &exp.s_down, &exp.s_down_swz, &exp.s2_down,
                    t, None, d_active_t, shared_add,
                )?
            }
            LayerExperts::SsdTiered { layer_idx } => {
                let cache_mtx = self
                    .ssd_expert_cache
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("Layer {} configured SsdTiered but ssd_expert_cache is None", layer_idx))?;

                // Read routed expert IDs to host (for T=1, top_k=10 this is only 40 bytes!)
                let mut idx_host = vec![0i32; t * top_k];
                let idx_bytes = unsafe { std::slice::from_raw_parts_mut(idx_host.as_mut_ptr() as *mut u8, t * top_k * 4) };
                ws.topk_idx.copy_to_host(idx_bytes)?;
                let req_ids: Vec<usize> = idx_host.iter().map(|&e| e as usize).collect();

                let mut cache = cache_mtx.lock().unwrap();
                let resolved = cache.prepare_layer(*layer_idx, &req_ids)?;
                let mut remap: FxHashMap<usize, usize> = FxHashMap::default();
                remap.reserve(resolved.len());
                for r in &resolved {
                    remap.insert(r.expert_id, r.slot_id);
                }

                // For t <= 64, kernels read slot IDs directly from ws.topk_idx -> upload remapped IDs.
                // For t > 64, prefill uses `slot_remap` on host and remaps ws.topk_idx before gather_reduce.
                if t <= 64 {
                    let remapped: Vec<i32> = idx_host.iter().map(|&e| remap[&(e as usize)] as i32).collect();
                    let rb = unsafe { std::slice::from_raw_parts(remapped.as_ptr() as *const u8, remapped.len() * 4) };
                    ws.topk_idx.copy_from_host_async(rb)?;
                }

                let bufs: &GpuExpertSlotBuffers = &cache.sink.bufs;
                let res = self.run_moe_experts_with_buffers(
                    ws,
                    &bufs.w_gate_up, &bufs.s_gate_up, &bufs.s_gate_up_swz, &bufs.s2_gate, &bufs.s2_up,
                    &bufs.w_down, &bufs.s_down, &bufs.s_down_swz, &bufs.s2_down,
                    t,
                    if t > 64 { Some(&remap) } else { None },
                    d_active_t, shared_add,
                );
                // Ensure GPU kernels finish reading pinned slots before unpinning for the next layer.
                let sync_res = sync();
                cache.unpin_layer(&resolved);
                let added = res?;
                sync_res?;
                added
            }
        };

        // 3. Shared expert (if not already computed & fused above)
        if shared_add.is_none() {
            self.run_shared_expert(ws, layer, t)?;
        }
        if !shared_added {
            unsafe {
                launch_shared_expert_gate_add_bf16(ws.block_out.as_mut_ptr(), ws.shared_out.as_ptr(), ws.shared_logit.as_ptr(), ti, h as i32);
            }
        }
        Ok(())
    }

    fn execute_forward_ops(
        &self, ws: &Workspace, cache: &SessionCache, t: usize,
        start_pos: usize, d_pos: *const i32, compute_logits: bool,
        record_taps: bool, record_rollback: bool,
    ) -> Result<()> {
        let segs = [PrefillSeg { cache, row: 0, len: t, start_pos, d_pos, d_row: std::ptr::null(), d_len: std::ptr::null(), d_mrope_pos: std::ptr::null() }];
        self.execute_forward_ops_segs_ex(ws, &segs, t, compute_logits, None, record_taps, record_rollback, std::ptr::null(), None)
    }

    /// Forward pass over `t` packed tokens belonging to one or more sequences (`segs`).
    ///
    /// Token-wise ops (embeddings, hyper-connections, norms, all linears, MoE) run once over
    /// the whole packed batch, so expert GEMMs see the tokens of every sequence at once.
    /// Sequence-dependent ops (PLE conv, GDN conv + recurrence, QSA RoPE/KV write/attention)
    /// run per segment with pointer offsets into the packed buffers and the segment's own cache.
    ///
    /// Logits:
    /// - `seg_logits = None`, `compute_logits`: last row (or all 8 rows for DFlash verify) as before.
    /// - `seg_logits = Some(idx)`: last row of each listed segment -> `ws.verify_logits[i]`.
    #[inline]
    fn has_q2_fast_lm_head(&self, ws: &Workspace) -> bool {
        matches!(
            &self.lm_head,
            LinearWeight::Q2Bf16 { k, .. } if matches!(*k, 2048 | 2560) && ws.dequant_scratch.len_bytes() >= 320 * 1024
        )
    }

    fn execute_forward_ops_segs(
        &self, ws: &Workspace, segs: &[PrefillSeg], t: usize,
        compute_logits: bool, seg_logits: Option<&[usize]>,
        record_taps: bool, record_rollback: bool, d_active_t: *const i32,
    ) -> Result<()> {
        self.execute_forward_ops_segs_ex(ws, segs, t, compute_logits, seg_logits, record_taps, record_rollback, d_active_t, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_forward_ops_segs_ex(
        &self, ws: &Workspace, segs: &[PrefillSeg], t: usize,
        compute_logits: bool, seg_logits: Option<&[usize]>,
        record_taps: bool, record_rollback: bool, d_active_t: *const i32,
        vision_scatter: Option<(&DeviceBuf, *const i32, usize, usize)>,
    ) -> Result<()> {
        debug_assert!(!segs.is_empty());
        debug_assert!(!d_active_t.is_null() || segs.iter().map(|s| s.len).sum::<usize>() == t);
        debug_assert!(segs.len() == 1 || !record_rollback || t <= MAX_BATCH_VERIFY_T);
        let ti = t as i32;
        let h = self.config.hidden_size;
        let hc_dim = self.config.hc_dim();
        let num_layers = self.config.num_layers;
        let ple_layer_idx = self.ple.layer_idx;
        let gdn_k_heads = self.config.gdn_k_heads;
        let gdn_v_heads = self.config.gdn_v_heads;
        let gdn_head_dim = self.config.gdn_key_head_dim;
        let gdn_qkv_dim = self.config.gdn_qkv_dim();
        let gdn_v_dim = self.config.gdn_v_dim();
        let qsa_q_heads = self.config.qsa_q_heads;
        let qsa_head_dim = self.config.qsa_head_dim;
        let qsa_q_dim = self.config.qsa_q_dim();
        let qsa_kv_dim = self.config.qsa_kv_dim();
        let qsa_idx_q_dim = self.config.qsa_idx_q_dim();
        let qsa_idx_qk_dim = self.config.qsa_idx_qk_dim();
        // Byte offset of row `r` in a [*, dim] bf16 buffer
        let bf16_row = |buf: &DeviceBuf, r: usize, dim: usize| unsafe { (buf.as_mut_u8_ptr()).add(r * dim * 2) as *mut c_void };

        unsafe {
            launch_embed_repeat4_bf16(ws.token_ids.as_i32_ptr(), self.embed_weight.as_ptr(), ws.hyper.as_mut_ptr(), ti, h as i32);
            if let Some((img_emb, d_positions, img_offset, n_img)) = vision_scatter {
                if n_img > 0 {
                    launch_vision_scatter_repeat4_bf16(
                        ws.hyper.as_mut_ptr(), img_emb.as_ptr(), d_positions, img_offset as i32, n_img as i32, h as i32,
                    );
                }
            }
        }

        let mut gdn_idx = 0usize;
        let prof = (t >= 512 && std::env::var_os("TORTOISE_PROFILE_PREFILL").is_some())
            || (t <= 32 && segs[0].d_pos.is_null() && std::env::var_os("TORTOISE_PROFILE_SMALL").is_some());
        let (mut ms_hc, mut ms_gdn_proj, mut ms_gdn_rec, mut ms_qsa_proj, mut ms_qsa_attn, mut ms_moe) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

        for l in 0..num_layers {
            let layer = &self.layers[l];

            // PLE injection at layer 1
            if l == ple_layer_idx {
                self.cublas.linear_weight_nt(ti, &self.ple.key_proj, ws.ple_emb.as_ptr(), ws.ple_key.as_mut_ptr(), false, &ws.dequant_scratch)?;
                self.cublas.linear_weight_nt(ti, &self.ple.value_proj, ws.ple_emb.as_ptr(), ws.ple_val.as_mut_ptr(), false, &ws.dequant_scratch)?;
                unsafe {
                    launch_group_rmsnorm_1pw_bf16(ws.ple_key.as_ptr(), self.ple.norm_key.as_ptr(), ws.ple_key.as_mut_ptr(), ti, hc_dim as i32, h as i32, RMS_EPS);
                    launch_group_rmsnorm_1pw_bf16(ws.hyper.as_ptr(), self.ple.norm_query.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, hc_dim as i32, h as i32, RMS_EPS);
                    launch_ple_gate_bf16(ws.ple_key.as_ptr(), ws.hyper_norm.as_ptr(), ws.ple_val.as_ptr(), ws.ple_gated.as_mut_ptr(), ti, h as i32);
                    launch_group_rmsnorm_1pw_bf16(ws.ple_gated.as_ptr(), self.ple.norm_conv.as_ptr(), ws.hyper_norm.as_mut_ptr(), ti, hc_dim as i32, h as i32, RMS_EPS);
                }
                if record_rollback {
                    ws.ple_conv_in_hist.copy_from_raw_device(ws.hyper_norm.as_ptr(), t * hc_dim * 2)?;
                }
                for s in segs {
                    unsafe {
                        if !s.d_len.is_null() {
                            launch_dilated_conv1d_silu_bf16_varlen(
                                ws.hyper_norm.as_ptr(), self.ple.conv1d_w.as_ptr(), s.cache.ple_conv_state.as_mut_ptr(),
                                ws.ple_conv_out.as_mut_ptr(), s.d_row, s.d_len, hc_dim as i32, 4, 3,
                            );
                        } else {
                            launch_dilated_conv1d_silu_bf16(
                                bf16_row(&ws.hyper_norm, s.row, hc_dim), self.ple.conv1d_w.as_ptr(), s.cache.ple_conv_state.as_mut_ptr(),
                                bf16_row(&ws.ple_conv_out, s.row, hc_dim), s.len as i32, hc_dim as i32, 4, 3,
                            );
                        }
                    }
                }
                unsafe {
                    launch_add_bf16_inplace(ws.hyper.as_mut_ptr(), ws.ple_gated.as_ptr(), (t * hc_dim) as i32);
                    launch_add_bf16_inplace(ws.hyper.as_mut_ptr(), ws.ple_conv_out.as_ptr(), (t * hc_dim) as i32);
                }
            }

            // 1. Attention Hyper-Connection pre-mix (fuses previous layer's MoE inject for l > 0!)
            let t0 = if prof { sync()?; Some(std::time::Instant::now()) } else { None };
            self.run_hc_pre_with_inject(ws, &layer.attn_hc, t, l > 0)?;
            // Capture DFlash2 target taps:
            // - Qwen4-35B-A3B: next-layer attn_hc pre-mixed readout (ws.block_in) at layers [20, 24, 28, 32, 36]
            // - Qwen3.8-Flash-Next (qwen4_exp): completed-layer 4-stream HC mean (ws.hyper) of layers [5, 15, 25, 35, 45],
            //   captured right after run_hc_pre_with_inject finishes layer l-1's MoE inject at l = [6, 16, 26, 36, 46].
            if record_taps {
                if self.config.model_type == "qwen4_exp" {
                    if let Some(tap_idx) = DFLASH_EXP_CAPTURE_AT_LAYERS.iter().position(|&id| id == l) {
                        unsafe {
                            launch_copy_tap_bf16(
                                ws.hyper.as_ptr(), ws.dflash_taps.as_mut_ptr(),
                                ti, h as i32, tap_idx as i32, DFLASH_EXP_CAPTURE_AT_LAYERS.len() as i32,
                            );
                        }
                    }
                } else if let Some(tap_idx) = DFLASH_TARGET_LAYERS.iter().position(|&id| id == l) {
                    unsafe {
                        launch_copy_block_in_tap_bf16(
                            ws.block_in.as_ptr(), ws.dflash_taps.as_mut_ptr(),
                            ti, h as i32, tap_idx as i32, DFLASH_TARGET_LAYERS.len() as i32,
                        );
                    }
                }
            }
            if let Some(s0) = t0 { sync()?; ms_hc += s0.elapsed().as_secs_f64() * 1000.0; }

            // 2. Attention block (GDN or QSA)
            match &layer.attn {
                AttnBlockWeights::Gdn(gdn) => {
                    let tp0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let gdn_chunked_ok = !record_rollback
                        && gdn_k_heads == 16
                        && (gdn_v_heads == 32 || gdn_v_heads == 48)
                        && ws.dequant_scratch.len_bytes() >= 58 * 1024 * 1024
                        && std::env::var("TORTOISE_GDN_CHUNKED").as_deref() != Ok("0");
                    let fuse_gdn_conv = gdn_chunked_ok && std::env::var("TORTOISE_GDN_FUSE_CONV").as_deref() != Ok("0");
                    let can_noscale_qkv = fuse_gdn_conv
                        && !segs.is_empty()
                        && segs.iter().all(|s| s.d_len.is_null())
                        && segs.iter().any(|s| s.len >= 64)
                        && t >= 64;
                    let can_noscale_z = can_noscale_qkv
                        && gdn_head_dim == 128
                        && matches!(&gdn.out_proj, LinearWeight::Fp8(wo) | LinearWeight::Dual { fp8: wo, .. } if wo.mx_data.is_some() && wo.mx_scale.is_some());
                    let mut qkv_noscale_col: *const f32 = std::ptr::null();
                    let mut z_noscale_col: *const f32 = std::ptr::null();
                    let (qkv_dst_buf, a_dst_buf, b_dst_buf, conv_dst_buf) = if record_rollback {
                        (
                            &ws.gdn_qkv_in_hist[gdn_idx],
                            &ws.gdn_a_hist[gdn_idx],
                            &ws.gdn_b_hist[gdn_idx],
                            &ws.gdn_qkv_conv_hist[gdn_idx],
                        )
                    } else {
                        (&ws.qkv_buf, &ws.a_buf, &ws.b_buf, &ws.qkv_conv)
                    };
                    if t >= 64 {
                        if let (LinearWeight::Nvfp4(wqkv), LinearWeight::Nvfp4(wz)) = (&gdn.in_proj_qkv, &gdn.in_proj_z) {
                            let act_fp4 = ws.dequant_scratch.as_mut_u8_ptr();
                            let act_sc = unsafe { act_fp4.add(((t * (h / 2)) + 255) & !255) };
                            unsafe {
                                launch_quantize_bf16_act_to_nvfp4_swizzled(ws.block_in.as_ptr(), act_fp4, act_sc, std::ptr::null_mut(), ti, h as i32);
                                let e1 = cublaslt_gemm_nvfp4_nt(ti, wqkv.n, wqkv.k, act_fp4, act_sc, wqkv.data.as_u8_ptr(), wqkv.scale_fp8_swz.as_u8_ptr(), qkv_dst_buf.as_mut_ptr());
                                if e1 == 0 {
                                    launch_scale_rows_bf16(qkv_dst_buf.as_mut_ptr(), wqkv.row_scale.as_f32_ptr(), std::ptr::null(), ti, wqkv.n);
                                } else {
                                    self.cublas.linear_weight_nt(ti, &gdn.in_proj_qkv, ws.block_in.as_ptr(), qkv_dst_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                }
                                let e2 = cublaslt_gemm_nvfp4_nt(ti, wz.n, wz.k, act_fp4, act_sc, wz.data.as_u8_ptr(), wz.scale_fp8_swz.as_u8_ptr(), ws.z_buf.as_mut_ptr());
                                if e2 == 0 {
                                    launch_scale_rows_bf16(ws.z_buf.as_mut_ptr(), wz.row_scale.as_f32_ptr(), std::ptr::null(), ti, wz.n);
                                } else {
                                    self.cublas.linear_weight_nt(ti, &gdn.in_proj_z, ws.block_in.as_ptr(), ws.z_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                }
                            }
                        } else if let (
                            LinearWeight::Fp8(wqkv) | LinearWeight::Dual { fp8: wqkv, .. },
                            LinearWeight::Fp8(wz) | LinearWeight::Dual { fp8: wz, .. },
                        ) = (&gdn.in_proj_qkv, &gdn.in_proj_z)
                        {
                            // Share single rowwise-FP8 quantize of ws.block_in across in_proj_qkv ([8192, H]) and in_proj_z ([4096, H]),
                            // skipping the 23 GB scale_outer_bf16 DRAM pass by fusing row*col scales into GDN conv+WY & gated RMSNorm!
                            let act_fp8_bytes = ((t * h) + 255) & !255;
                            if act_fp8_bytes <= ws.dequant_scratch.len_bytes() && (wqkv.n & 15) == 0 && (wz.n & 15) == 0 && (h & 15) == 0 {
                                let act_fp8 = ws.dequant_scratch.as_mut_u8_ptr();
                                let act_sc = ws.fp8_act_sc.as_mut_f32_ptr();
                                unsafe {
                                    launch_quantize_bf16_to_fp8_rowwise(ws.block_in.as_ptr(), act_fp8, act_sc, ti, h as i32);
                                    if can_noscale_qkv && cublaslt_gemm_fp8_nt_noscale(ti, wqkv.n, wqkv.k, act_fp8, wqkv.data.as_u8_ptr(), qkv_dst_buf.as_mut_ptr(), 0) == 0 {
                                        qkv_noscale_col = wqkv.scale.as_f32_ptr();
                                    } else if cublaslt_gemm_fp8_nt(ti, wqkv.n, wqkv.k, act_fp8, act_sc, wqkv.data.as_u8_ptr(), wqkv.scale.as_f32_ptr(), qkv_dst_buf.as_mut_ptr(), 0) != 0 {
                                        self.cublas.linear_weight_nt(ti, &gdn.in_proj_qkv, ws.block_in.as_ptr(), qkv_dst_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                    }
                                    if can_noscale_z && cublaslt_gemm_fp8_nt_noscale(ti, wz.n, wz.k, act_fp8, wz.data.as_u8_ptr(), ws.z_buf.as_mut_ptr(), 0) == 0 {
                                        z_noscale_col = wz.scale.as_f32_ptr();
                                    } else if cublaslt_gemm_fp8_nt(ti, wz.n, wz.k, act_fp8, act_sc, wz.data.as_u8_ptr(), wz.scale.as_f32_ptr(), ws.z_buf.as_mut_ptr(), 0) != 0 {
                                        self.cublas.linear_weight_nt(ti, &gdn.in_proj_z, ws.block_in.as_ptr(), ws.z_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                    }
                                }
                            } else {
                                self.cublas.linear_weight_nt(ti, &gdn.in_proj_qkv, ws.block_in.as_ptr(), qkv_dst_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                self.cublas.linear_weight_nt(ti, &gdn.in_proj_z, ws.block_in.as_ptr(), ws.z_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            }
                        } else {
                            self.cublas.linear_weight_nt(ti, &gdn.in_proj_qkv, ws.block_in.as_ptr(), qkv_dst_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            self.cublas.linear_weight_nt(ti, &gdn.in_proj_z, ws.block_in.as_ptr(), ws.z_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        }
                    } else {
                        self.cublas.linear_weight_nt(ti, &gdn.in_proj_qkv, ws.block_in.as_ptr(), qkv_dst_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        self.cublas.linear_weight_nt(ti, &gdn.in_proj_z, ws.block_in.as_ptr(), ws.z_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    self.cublas.linear_bf16_nt(ti, gdn_v_heads as i32, h as i32, ws.block_in.as_ptr(), gdn.in_proj_a.as_ptr(), a_dst_buf.as_mut_ptr(), false)?;
                    self.cublas.linear_bf16_nt(ti, gdn_v_heads as i32, h as i32, ws.block_in.as_ptr(), gdn.in_proj_b.as_ptr(), b_dst_buf.as_mut_ptr(), false)?;
                    for s in segs {
                        if fuse_gdn_conv && s.d_len.is_null() && s.len >= 64 {
                            continue;
                        }
                        let LayerState::Gdn { conv_state, .. } = &s.cache.layers[l] else { unreachable!() };
                        unsafe {
                            if !s.d_len.is_null() {
                                launch_causal_conv1d_silu_bf16_varlen(
                                    qkv_dst_buf.as_ptr(), gdn.conv1d_w.as_ptr(), conv_state.as_mut_ptr(),
                                    conv_dst_buf.as_mut_ptr(), s.d_row, s.d_len, gdn_qkv_dim as i32,
                                );
                            } else {
                                if !qkv_noscale_col.is_null() {
                                    for r in 0..s.len {
                                        launch_scale_rows_bf16(
                                            bf16_row(qkv_dst_buf, s.row + r, gdn_qkv_dim),
                                            qkv_noscale_col,
                                            ws.fp8_act_sc.as_f32_ptr().add(s.row + r),
                                            1,
                                            gdn_qkv_dim as i32,
                                        );
                                    }
                                }
                                launch_causal_conv1d_silu_bf16(
                                    bf16_row(qkv_dst_buf, s.row, gdn_qkv_dim), gdn.conv1d_w.as_ptr(), conv_state.as_mut_ptr(),
                                    bf16_row(conv_dst_buf, s.row, gdn_qkv_dim), s.len as i32, gdn_qkv_dim as i32,
                                );
                            }
                        }
                    }
                    if let Some(s0) = tp0 { sync()?; ms_gdn_proj += s0.elapsed().as_secs_f64() * 1000.0; }
                    let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
                    for (seg_i, s) in segs.iter().enumerate() {
                        let LayerState::Gdn { conv_state, ssm_state } = &s.cache.layers[l] else { unreachable!() };
                        unsafe {
                            if record_rollback {
                                let backup_ptr = if segs.len() > 1 {
                                    ws.batch_gdn_ssm_backup[seg_i][gdn_idx].as_mut_ptr()
                                } else {
                                    ws.gdn_ssm_backup[gdn_idx].as_mut_ptr()
                                };
                                if !s.d_len.is_null() {
                                    launch_gdn_recurrent_bf16_io_varlen(
                                        conv_dst_buf.as_ptr(), a_dst_buf.as_ptr(), b_dst_buf.as_ptr(),
                                        gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                        ssm_state.as_ptr(), ssm_state.as_mut_ptr(), backup_ptr,
                                        ws.gdn_out.as_mut_ptr(), s.d_row, s.d_len,
                                        gdn_k_heads as i32, gdn_v_heads as i32,
                                    );
                                } else {
                                    launch_gdn_recurrent_bf16_io(
                                        bf16_row(conv_dst_buf, s.row, gdn_qkv_dim),
                                        bf16_row(a_dst_buf, s.row, gdn_v_heads),
                                        bf16_row(b_dst_buf, s.row, gdn_v_heads),
                                        gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                        ssm_state.as_ptr(), ssm_state.as_mut_ptr(),
                                        backup_ptr,
                                        bf16_row(&ws.gdn_out, s.row, gdn_v_dim),
                                        s.len as i32, gdn_k_heads as i32, gdn_v_heads as i32,
                                    );
                                }
                            } else if s.len >= 64 && gdn_chunked_ok {
                                if fuse_gdn_conv && s.d_len.is_null() {
                                    let qkv_rs = if !qkv_noscale_col.is_null() {
                                        ws.fp8_act_sc.as_f32_ptr().add(s.row)
                                    } else {
                                        std::ptr::null()
                                    };
                                    if gdn_v_heads == 32 {
                                        crate::cuda::launch_gdn_chunked_wy_fused_conv_scaled_bf16(
                                            bf16_row(qkv_dst_buf, s.row, gdn_qkv_dim),
                                            qkv_rs, qkv_noscale_col,
                                            gdn.conv1d_w.as_ptr(), conv_state.as_mut_ptr(),
                                            ws.qkv_conv.as_mut_ptr(),
                                            bf16_row(a_dst_buf, s.row, gdn_v_heads),
                                            bf16_row(b_dst_buf, s.row, gdn_v_heads),
                                            gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                            ssm_state.as_mut_ptr(), bf16_row(&ws.gdn_out, s.row, gdn_v_dim),
                                            ws.dequant_scratch.as_mut_ptr(), s.len as i32,
                                        );
                                    } else {
                                        crate::cuda::launch_gdn_chunked_wy_v48_fused_conv_scaled_bf16(
                                            bf16_row(qkv_dst_buf, s.row, gdn_qkv_dim),
                                            qkv_rs, qkv_noscale_col,
                                            gdn.conv1d_w.as_ptr(), conv_state.as_mut_ptr(),
                                            ws.qkv_conv.as_mut_ptr(),
                                            bf16_row(a_dst_buf, s.row, gdn_v_heads),
                                            bf16_row(b_dst_buf, s.row, gdn_v_heads),
                                            gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                            ssm_state.as_mut_ptr(), bf16_row(&ws.gdn_out, s.row, gdn_v_dim),
                                            ws.dequant_scratch.as_mut_ptr(), s.len as i32,
                                        );
                                    }
                                } else if gdn_v_heads == 32 {
                                    crate::cuda::launch_gdn_chunked_wy_bf16(
                                        bf16_row(&ws.qkv_conv, s.row, gdn_qkv_dim),
                                        bf16_row(&ws.a_buf, s.row, gdn_v_heads),
                                        bf16_row(&ws.b_buf, s.row, gdn_v_heads),
                                        gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                        ssm_state.as_mut_ptr(), bf16_row(&ws.gdn_out, s.row, gdn_v_dim),
                                        ws.dequant_scratch.as_mut_ptr(), s.len as i32,
                                    );
                                } else {
                                    crate::cuda::launch_gdn_chunked_wy_v48_bf16(
                                        bf16_row(&ws.qkv_conv, s.row, gdn_qkv_dim),
                                        bf16_row(&ws.a_buf, s.row, gdn_v_heads),
                                        bf16_row(&ws.b_buf, s.row, gdn_v_heads),
                                        gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                        ssm_state.as_mut_ptr(), bf16_row(&ws.gdn_out, s.row, gdn_v_dim),
                                        ws.dequant_scratch.as_mut_ptr(), s.len as i32,
                                    );
                                }
                            } else {
                                launch_gdn_recurrent_bf16(
                                    bf16_row(&ws.qkv_conv, s.row, gdn_qkv_dim),
                                    bf16_row(&ws.a_buf, s.row, gdn_v_heads),
                                    bf16_row(&ws.b_buf, s.row, gdn_v_heads),
                                    gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                    ssm_state.as_mut_ptr(), bf16_row(&ws.gdn_out, s.row, gdn_v_dim),
                                    s.len as i32, gdn_k_heads as i32, gdn_v_heads as i32,
                                );
                            }
                        }
                    }
                    if let Some(s0) = tr0 { sync()?; ms_gdn_rec += s0.elapsed().as_secs_f64() * 1000.0; }
                    let tp1 = if prof { Some(std::time::Instant::now()) } else { None };
                    let mut fused_gdn_out = false;
                    if t >= 64 && gdn_head_dim == 128 {
                        if let LinearWeight::Nvfp4(wo) = &gdn.out_proj {
                            let act_fp4 = ws.dequant_scratch.as_mut_u8_ptr();
                            let act_sc = unsafe { act_fp4.add(((t * (gdn_v_dim / 2)) + 255) & !255) };
                            unsafe {
                                launch_rmsnorm_gated_sigmoid_to_nvfp4_swizzled(
                                    ws.gdn_out.as_ptr(), ws.z_buf.as_ptr(), gdn.norm_w.as_ptr(),
                                    act_fp4, act_sc, ti, gdn_v_heads as i32, RMS_EPS,
                                );
                                let eo = cublaslt_gemm_nvfp4_nt(
                                    ti, wo.n, wo.k, act_fp4, act_sc,
                                    wo.data.as_u8_ptr(), wo.scale_fp8_swz.as_u8_ptr(),
                                    ws.block_out.as_mut_ptr(),
                                );
                                if eo == 0 {
                                    launch_scale_rows_bf16(ws.block_out.as_mut_ptr(), wo.row_scale.as_f32_ptr(), std::ptr::null(), ti, wo.n);
                                    fused_gdn_out = true;
                                }
                            }
                        } else if let LinearWeight::Fp8(wo) | LinearWeight::Dual { fp8: wo, .. } = &gdn.out_proj {
                            if let (Some(wo_d), Some(wo_s)) = (&wo.mx_data, &wo.mx_scale) {
                                let act_fp8 = ws.dequant_scratch.as_mut_u8_ptr();
                                let act_sc = unsafe { act_fp8.add(((t * gdn_v_dim) + 255) & !255) };
                                unsafe {
                                    if !z_noscale_col.is_null() {
                                        launch_rmsnorm_gated_sigmoid_scaled_to_mxfp8_swizzled(
                                            ws.gdn_out.as_ptr(), ws.z_buf.as_ptr(), gdn.norm_w.as_ptr(),
                                            ws.fp8_act_sc.as_f32_ptr(), z_noscale_col,
                                            act_fp8, act_sc, ti, gdn_v_heads as i32, RMS_EPS,
                                        );
                                    } else {
                                        launch_rmsnorm_gated_sigmoid_to_mxfp8_swizzled(
                                            ws.gdn_out.as_ptr(), ws.z_buf.as_ptr(), gdn.norm_w.as_ptr(),
                                            act_fp8, act_sc, ti, gdn_v_heads as i32, RMS_EPS,
                                        );
                                    }
                                    let eo = cublaslt_gemm_mxfp8_nt(
                                        ti, wo.n, wo.k, act_fp8, act_sc,
                                        wo_d.as_u8_ptr(), wo_s.as_u8_ptr(),
                                        ws.block_out.as_mut_ptr(), 0,
                                    );
                                    if eo == 0 {
                                        fused_gdn_out = true;
                                    }
                                }
                            }
                        }
                    }
                    if !fused_gdn_out {
                        unsafe {
                            launch_rmsnorm_gated_sigmoid_bf16(
                                ws.gdn_out.as_ptr(), ws.z_buf.as_ptr(), gdn.norm_w.as_ptr(), ws.gdn_normed.as_mut_ptr(),
                                ti, gdn_v_heads as i32, gdn_head_dim as i32, RMS_EPS,
                            );
                        }
                        self.cublas.linear_weight_nt(ti, &gdn.out_proj, ws.gdn_normed.as_ptr(), ws.block_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    if let Some(s0) = tp1 { sync()?; ms_gdn_proj += s0.elapsed().as_secs_f64() * 1000.0; }
                    gdn_idx += 1;
                }
                AttnBlockWeights::Qsa(qsa) => {
                    let tq0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let mut qsa_split_done = false;
                    if t >= 64 {
                        if let (LinearWeight::Nvfp4(wq), LinearWeight::Nvfp4(wk), LinearWeight::Nvfp4(wv)) =
                            (&qsa.q_proj, &qsa.k_proj, &qsa.v_proj)
                        {
                            let act_fp4 = ws.dequant_scratch.as_mut_u8_ptr();
                            let act_sc = unsafe { act_fp4.add(((t * (h / 2)) + 255) & !255) };
                            unsafe {
                                launch_quantize_bf16_act_to_nvfp4_swizzled(ws.block_in.as_ptr(), act_fp4, act_sc, std::ptr::null_mut(), ti, h as i32);
                                if cublaslt_gemm_nvfp4_nt(ti, wq.n, wq.k, act_fp4, act_sc, wq.data.as_u8_ptr(), wq.scale_fp8_swz.as_u8_ptr(), ws.qkv_buf.as_mut_ptr()) == 0 {
                                    launch_scale_rows_bf16(ws.qkv_buf.as_mut_ptr(), wq.row_scale.as_f32_ptr(), std::ptr::null(), ti, wq.n);
                                } else {
                                    self.cublas.linear_weight_nt(ti, &qsa.q_proj, ws.block_in.as_ptr(), ws.qkv_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                }
                                if cublaslt_gemm_nvfp4_nt(ti, wk.n, wk.k, act_fp4, act_sc, wk.data.as_u8_ptr(), wk.scale_fp8_swz.as_u8_ptr(), ws.k_buf.as_mut_ptr()) == 0 {
                                    launch_scale_rows_bf16(ws.k_buf.as_mut_ptr(), wk.row_scale.as_f32_ptr(), std::ptr::null(), ti, wk.n);
                                } else {
                                    self.cublas.linear_weight_nt(ti, &qsa.k_proj, ws.block_in.as_ptr(), ws.k_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                }
                                if cublaslt_gemm_nvfp4_nt(ti, wv.n, wv.k, act_fp4, act_sc, wv.data.as_u8_ptr(), wv.scale_fp8_swz.as_u8_ptr(), ws.v_buf.as_mut_ptr()) == 0 {
                                    launch_scale_rows_bf16(ws.v_buf.as_mut_ptr(), wv.row_scale.as_f32_ptr(), std::ptr::null(), ti, wv.n);
                                } else {
                                    self.cublas.linear_weight_nt(ti, &qsa.v_proj, ws.block_in.as_ptr(), ws.v_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                }
                            }
                        } else if let (
                            LinearWeight::Fp8(wq) | LinearWeight::Dual { fp8: wq, .. },
                            LinearWeight::Fp8(wk) | LinearWeight::Dual { fp8: wk, .. },
                            LinearWeight::Fp8(wv) | LinearWeight::Dual { fp8: wv, .. },
                        ) = (&qsa.q_proj, &qsa.k_proj, &qsa.v_proj)
                        {
                            // Single rowwise FP8 quant of ws.block_in shared across q_proj (noscale -> fused into split_q_gate!),
                            // k_proj, and v_proj — eliminates BOTH the double MXFP8 quant AND the 5.12 GB scale_outer_bf16 on q_proj!
                            let act_fp8_bytes = ((t * h) + 255) & !255;
                            let mut q_noscale_col: *const f32 = std::ptr::null();
                            if act_fp8_bytes <= ws.dequant_scratch.len_bytes() && (wq.n & 15) == 0 && (wk.n & 15) == 0 && (wv.n & 15) == 0 && (h & 15) == 0 {
                                let act_fp8 = ws.dequant_scratch.as_mut_u8_ptr();
                                let act_sc = ws.fp8_act_sc.as_mut_f32_ptr();
                                unsafe {
                                    launch_quantize_bf16_to_fp8_rowwise(ws.block_in.as_ptr(), act_fp8, act_sc, ti, h as i32);
                                    if cublaslt_gemm_fp8_nt_noscale(ti, wq.n, wq.k, act_fp8, wq.data.as_u8_ptr(), ws.qkv_buf.as_mut_ptr(), 0) == 0 {
                                        q_noscale_col = wq.scale.as_f32_ptr();
                                    } else if cublaslt_gemm_fp8_nt(ti, wq.n, wq.k, act_fp8, act_sc, wq.data.as_u8_ptr(), wq.scale.as_f32_ptr(), ws.qkv_buf.as_mut_ptr(), 0) != 0 {
                                        self.cublas.linear_weight_nt(ti, &qsa.q_proj, ws.block_in.as_ptr(), ws.qkv_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                    }
                                    if cublaslt_gemm_fp8_nt(ti, wk.n, wk.k, act_fp8, act_sc, wk.data.as_u8_ptr(), wk.scale.as_f32_ptr(), ws.k_buf.as_mut_ptr(), 0) != 0 {
                                        self.cublas.linear_weight_nt(ti, &qsa.k_proj, ws.block_in.as_ptr(), ws.k_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                    }
                                    if cublaslt_gemm_fp8_nt(ti, wv.n, wv.k, act_fp8, act_sc, wv.data.as_u8_ptr(), wv.scale.as_f32_ptr(), ws.v_buf.as_mut_ptr(), 0) != 0 {
                                        self.cublas.linear_weight_nt(ti, &qsa.v_proj, ws.block_in.as_ptr(), ws.v_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                    }
                                }
                            } else {
                                self.cublas.linear_weight_nt(ti, &qsa.q_proj, ws.block_in.as_ptr(), ws.qkv_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                self.cublas.linear_weight_nt(ti, &qsa.k_proj, ws.block_in.as_ptr(), ws.k_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                                self.cublas.linear_weight_nt(ti, &qsa.v_proj, ws.block_in.as_ptr(), ws.v_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            }
                            self.cublas.linear_bf16_nt(ti, qsa_idx_qk_dim as i32, h as i32, ws.block_in.as_ptr(), qsa.idx_qk_proj.as_ptr(), ws.idx_qk_buf.as_mut_ptr(), false)?;
                            unsafe {
                                if !q_noscale_col.is_null() {
                                    launch_qsa_split_q_gate_scaled_bf16(
                                        ws.qkv_buf.as_ptr(), ws.fp8_act_sc.as_f32_ptr(), q_noscale_col,
                                        ws.z_buf.as_mut_ptr(), ws.gdn_out.as_mut_ptr(), ti, qsa_q_heads as i32, qsa_head_dim as i32,
                                    );
                                } else {
                                    launch_qsa_split_q_gate_bf16(ws.qkv_buf.as_ptr(), ws.z_buf.as_mut_ptr(), ws.gdn_out.as_mut_ptr(), ti, qsa_q_heads as i32, qsa_head_dim as i32);
                                }
                            }
                            qsa_split_done = true;
                        } else {
                            self.cublas.linear_weight_nt(ti, &qsa.q_proj, ws.block_in.as_ptr(), ws.qkv_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            self.cublas.linear_weight_nt(ti, &qsa.k_proj, ws.block_in.as_ptr(), ws.k_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                            self.cublas.linear_weight_nt(ti, &qsa.v_proj, ws.block_in.as_ptr(), ws.v_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        }
                    } else {
                        self.cublas.linear_weight_nt(ti, &qsa.q_proj, ws.block_in.as_ptr(), ws.qkv_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        self.cublas.linear_weight_nt(ti, &qsa.k_proj, ws.block_in.as_ptr(), ws.k_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                        self.cublas.linear_weight_nt(ti, &qsa.v_proj, ws.block_in.as_ptr(), ws.v_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    if !qsa_split_done {
                        self.cublas.linear_bf16_nt(ti, qsa_idx_qk_dim as i32, h as i32, ws.block_in.as_ptr(), qsa.idx_qk_proj.as_ptr(), ws.idx_qk_buf.as_mut_ptr(), false)?;
                        unsafe {
                            launch_qsa_split_q_gate_bf16(ws.qkv_buf.as_ptr(), ws.z_buf.as_mut_ptr(), ws.gdn_out.as_mut_ptr(), ti, qsa_q_heads as i32, qsa_head_dim as i32);
                        }
                    }
                    if let Some(s0) = tq0 { sync()?; ms_qsa_proj += s0.elapsed().as_secs_f64() * 1000.0; }
                    let ta0 = if prof { Some(std::time::Instant::now()) } else { None };
                    let dense_qsa = std::env::var_os("TORTOISE_DENSE_QSA").is_some();
                    let kv_q4 = kv_q4_enabled();
                    for s in segs {
                        let LayerState::Qsa { k_cache, v_cache, k_scale, v_scale, idx_k_cache, idx_k_scale, idx_pending_k } = &s.cache.layers[l] else { unreachable!() };
                        unsafe {
                            if !s.d_len.is_null() {
                                if kv_q4 {
                                    launch_qsa_qk_norm_rope_cache_q4_varlen(
                                        ws.z_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                                        qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                        k_cache.as_mut_u8_ptr(), v_cache.as_mut_u8_ptr(),
                                        k_scale.as_mut_f32_ptr(), v_scale.as_mut_f32_ptr(),
                                        s.len as i32, qsa_q_heads as i32, s.d_pos, s.d_row, s.d_len, RMS_EPS, ROPE_THETA,
                                    );
                                } else {
                                    launch_qsa_qk_norm_rope_cache_fp8_varlen(
                                        ws.z_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                                        qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                        k_cache.as_mut_u8_ptr(), v_cache.as_mut_u8_ptr(),
                                        k_scale.as_mut_f32_ptr(), v_scale.as_mut_f32_ptr(),
                                        s.len as i32, qsa_q_heads as i32, s.d_pos, s.d_row, s.d_len, RMS_EPS, ROPE_THETA,
                                    );
                                }
                                launch_qsa_idx_q_norm_rope_and_k_compress_fp8_varlen(
                                    ws.idx_qk_buf.as_ptr(), qsa.idx_q_norm.as_ptr(), qsa.idx_k_norm.as_ptr(),
                                    ws.idx_q_buf.as_mut_ptr(), idx_pending_k.as_mut_ptr(),
                                    idx_k_cache.as_mut_u8_ptr(), idx_k_scale.as_mut_f32_ptr(),
                                    s.len as i32, s.d_pos, s.d_row, s.d_len, RMS_EPS, ROPE_THETA,
                                );
                                if kv_q4 {
                                    launch_qsa_attention_sparse_q4_varlen(
                                        ws.z_buf.as_ptr(), ws.idx_q_buf.as_ptr(),
                                        k_cache.as_u8_ptr(), v_cache.as_u8_ptr(),
                                        k_scale.as_f32_ptr(), v_scale.as_f32_ptr(),
                                        idx_k_cache.as_u8_ptr(), idx_k_scale.as_f32_ptr(),
                                        ws.idx_scores.as_mut_f32_ptr(), ws.idx_top_blocks.as_mut_i32_ptr(),
                                        ws.gdn_normed.as_mut_ptr(), s.len as i32, qsa_q_heads as i32,
                                        s.d_pos, s.d_row, s.d_len,
                                    );
                                } else {
                                    launch_qsa_attention_sparse_fp8_varlen(
                                        ws.z_buf.as_ptr(), ws.idx_q_buf.as_ptr(),
                                        k_cache.as_u8_ptr(), v_cache.as_u8_ptr(),
                                        k_scale.as_f32_ptr(), v_scale.as_f32_ptr(),
                                        idx_k_cache.as_u8_ptr(), idx_k_scale.as_f32_ptr(),
                                        ws.idx_scores.as_mut_f32_ptr(), ws.idx_top_blocks.as_mut_i32_ptr(), ws.idx_max_blocks as i32,
                                        ws.gdn_normed.as_mut_ptr(), s.len as i32, qsa_q_heads as i32,
                                        s.d_pos, s.d_row, s.d_len,
                                    );
                                }
                            } else {
                                let use_mrope = !s.d_mrope_pos.is_null() || s.cache.rope_delta != 0;
                                if use_mrope {
                                    if kv_q4 {
                                        launch_qsa_qk_norm_rope_cache_q4_mrope(
                                            bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                            bf16_row(&ws.k_buf, s.row, qsa_kv_dim),
                                            bf16_row(&ws.v_buf, s.row, qsa_kv_dim),
                                            qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                            k_cache.as_mut_u8_ptr(), v_cache.as_mut_u8_ptr(),
                                            k_scale.as_mut_f32_ptr(), v_scale.as_mut_f32_ptr(),
                                            s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_mrope_pos, s.cache.rope_delta, RMS_EPS, ROPE_THETA,
                                        );
                                    } else {
                                        launch_qsa_qk_norm_rope_cache_fp8_mrope(
                                            bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                            bf16_row(&ws.k_buf, s.row, qsa_kv_dim),
                                            bf16_row(&ws.v_buf, s.row, qsa_kv_dim),
                                            qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                            k_cache.as_mut_u8_ptr(), v_cache.as_mut_u8_ptr(),
                                            k_scale.as_mut_f32_ptr(), v_scale.as_mut_f32_ptr(),
                                            s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_mrope_pos, s.cache.rope_delta, RMS_EPS, ROPE_THETA,
                                        );
                                    }
                                } else if kv_q4 {
                                    launch_qsa_qk_norm_rope_cache_q4(
                                        bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                        bf16_row(&ws.k_buf, s.row, qsa_kv_dim),
                                        bf16_row(&ws.v_buf, s.row, qsa_kv_dim),
                                        qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                        k_cache.as_mut_u8_ptr(), v_cache.as_mut_u8_ptr(),
                                        k_scale.as_mut_f32_ptr(), v_scale.as_mut_f32_ptr(),
                                        s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_pos, RMS_EPS, ROPE_THETA,
                                    );
                                } else {
                                    launch_qsa_qk_norm_rope_cache_fp8(
                                        bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                        bf16_row(&ws.k_buf, s.row, qsa_kv_dim),
                                        bf16_row(&ws.v_buf, s.row, qsa_kv_dim),
                                        qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                        k_cache.as_mut_u8_ptr(), v_cache.as_mut_u8_ptr(),
                                        k_scale.as_mut_f32_ptr(), v_scale.as_mut_f32_ptr(),
                                        s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_pos, RMS_EPS, ROPE_THETA,
                                    );
                                }
                                let need_idx_q = !dense_qsa && (s.len <= MAX_VERIFY_K || !s.d_pos.is_null() || (s.start_pos + s.len > 2048));
                                if use_mrope {
                                    launch_qsa_idx_q_norm_rope_and_k_compress_fp8_mrope(
                                        bf16_row(&ws.idx_qk_buf, s.row, qsa_idx_qk_dim),
                                        qsa.idx_q_norm.as_ptr(), qsa.idx_k_norm.as_ptr(),
                                        if need_idx_q { bf16_row(&ws.idx_q_buf, s.row, qsa_idx_q_dim) } else { std::ptr::null_mut() },
                                        idx_pending_k.as_mut_ptr(),
                                        idx_k_cache.as_mut_u8_ptr(), idx_k_scale.as_mut_f32_ptr(),
                                        s.len as i32, s.start_pos as i32, s.d_mrope_pos, s.cache.rope_delta, RMS_EPS, ROPE_THETA,
                                    );
                                } else {
                                    launch_qsa_idx_q_norm_rope_and_k_compress_fp8(
                                        bf16_row(&ws.idx_qk_buf, s.row, qsa_idx_qk_dim),
                                        qsa.idx_q_norm.as_ptr(), qsa.idx_k_norm.as_ptr(),
                                        if need_idx_q { bf16_row(&ws.idx_q_buf, s.row, qsa_idx_q_dim) } else { std::ptr::null_mut() },
                                        idx_pending_k.as_mut_ptr(),
                                        idx_k_cache.as_mut_u8_ptr(), idx_k_scale.as_mut_f32_ptr(),
                                        s.len as i32, s.start_pos as i32, s.d_pos, RMS_EPS, ROPE_THETA,
                                    );
                                }
                                if need_idx_q {
                                    if kv_q4 {
                                        launch_qsa_attention_sparse_q4(
                                            bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                            bf16_row(&ws.idx_q_buf, s.row, qsa_idx_q_dim),
                                            k_cache.as_u8_ptr(), v_cache.as_u8_ptr(),
                                            k_scale.as_f32_ptr(), v_scale.as_f32_ptr(),
                                            idx_k_cache.as_u8_ptr(), idx_k_scale.as_f32_ptr(),
                                            ws.idx_scores.as_mut_f32_ptr(), ws.idx_top_blocks.as_mut_i32_ptr(), ws.idx_max_blocks as i32,
                                            bf16_row(&ws.gdn_normed, s.row, qsa_q_dim), s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_pos,
                                        );
                                    } else {
                                        launch_qsa_attention_sparse_fp8(
                                            bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                            bf16_row(&ws.idx_q_buf, s.row, qsa_idx_q_dim),
                                            k_cache.as_u8_ptr(), v_cache.as_u8_ptr(),
                                            k_scale.as_f32_ptr(), v_scale.as_f32_ptr(),
                                            idx_k_cache.as_u8_ptr(), idx_k_scale.as_f32_ptr(),
                                            ws.idx_scores.as_mut_f32_ptr(), ws.idx_top_blocks.as_mut_i32_ptr(), ws.idx_max_blocks as i32,
                                            bf16_row(&ws.gdn_normed, s.row, qsa_q_dim), s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_pos,
                                        );
                                    }
                                } else if kv_q4 {
                                    launch_qsa_attention_q4(
                                        bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                        k_cache.as_u8_ptr(), v_cache.as_u8_ptr(),
                                        k_scale.as_f32_ptr(), v_scale.as_f32_ptr(),
                                        bf16_row(&ws.gdn_normed, s.row, qsa_q_dim), s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_pos,
                                    );
                                } else {
                                    launch_qsa_attention_fp8(
                                        bf16_row(&ws.z_buf, s.row, qsa_q_dim),
                                        k_cache.as_u8_ptr(), v_cache.as_u8_ptr(),
                                        k_scale.as_f32_ptr(), v_scale.as_f32_ptr(),
                                        bf16_row(&ws.gdn_normed, s.row, qsa_q_dim), s.len as i32, qsa_q_heads as i32, s.start_pos as i32, s.d_pos,
                                    );
                                }
                            }
                        }
                    }
                    if let Some(s0) = ta0 { sync()?; ms_qsa_attn += s0.elapsed().as_secs_f64() * 1000.0; }
                    let tq1 = if prof { Some(std::time::Instant::now()) } else { None };
                    let mut fused_qsa_o = false;
                    if t >= 32 {
                        if let LinearWeight::Fp8(wo) | LinearWeight::Dual { fp8: wo, .. } = &qsa.o_proj {
                            if let (Some(wo_d), Some(wo_s)) = (&wo.mx_data, &wo.mx_scale) {
                                let act_fp8 = ws.dequant_scratch.as_mut_u8_ptr();
                                let act_sc = unsafe { act_fp8.add(((t * qsa_q_dim) + 255) & !255) };
                                unsafe {
                                    launch_sigmoid_gate_mul_to_mxfp8_swizzled(
                                        ws.gdn_normed.as_ptr(), ws.gdn_out.as_ptr(),
                                        act_fp8, act_sc, ti, qsa_q_dim as i32,
                                    );
                                    let eo = cublaslt_gemm_mxfp8_nt(
                                        ti, wo.n, wo.k, act_fp8, act_sc,
                                        wo_d.as_u8_ptr(), wo_s.as_u8_ptr(),
                                        ws.block_out.as_mut_ptr(), 0,
                                    );
                                    if eo == 0 {
                                        fused_qsa_o = true;
                                    }
                                }
                            }
                        }
                    }
                    if !fused_qsa_o {
                        unsafe {
                            launch_sigmoid_gate_mul_bf16(ws.gdn_normed.as_mut_ptr(), ws.gdn_out.as_ptr(), (t * qsa_q_dim) as i32);
                        }
                        self.cublas.linear_weight_nt(ti, &qsa.o_proj, ws.gdn_normed.as_ptr(), ws.block_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    }
                    if let Some(s0) = tq1 { sync()?; ms_qsa_proj += s0.elapsed().as_secs_f64() * 1000.0; }
                }
            }

            // 3+4. Fused Attention Hyper-Connection inject + MLP Hyper-Connection pre-mix -> MoE
            let th1 = if prof { Some(std::time::Instant::now()) } else { None };
            self.run_hc_pre_with_inject(ws, &layer.mlp_hc, t, true)?;
            if let Some(s0) = th1 { sync()?; ms_hc += s0.elapsed().as_secs_f64() * 1000.0; }
            let tm0 = if prof { Some(std::time::Instant::now()) } else { None };
            self.run_moe(ws, layer, t, d_active_t)?;
            if let Some(s0) = tm0 { sync()?; ms_moe += s0.elapsed().as_secs_f64() * 1000.0; }
            if l + 1 == self.layers.len() {
                let th2 = if prof { Some(std::time::Instant::now()) } else { None };
                unsafe {
                    launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), ti, h as i32);
                }
                if let Some(s0) = th2 { sync()?; ms_hc += s0.elapsed().as_secs_f64() * 1000.0; }
            }
        }
        if prof {
            let tot = ms_hc + ms_gdn_proj + ms_gdn_rec + ms_qsa_proj + ms_qsa_attn + ms_moe;
            info!(
                "PREFILL_PROFILE T={} total={:.1}ms ({:.0} tok/s) | MoE={:.1}ms ({:.0}%) | GDN_rec={:.1}ms ({:.0}%) | GDN_proj={:.1}ms ({:.0}%) | QSA_attn={:.1}ms ({:.0}%) | QSA_proj={:.1}ms ({:.0}%) | HC={:.1}ms ({:.0}%)",
                t, tot, t as f64 / (tot / 1000.0),
                ms_moe, 100.0 * ms_moe / tot,
                ms_gdn_rec, 100.0 * ms_gdn_rec / tot,
                ms_gdn_proj, 100.0 * ms_gdn_proj / tot,
                ms_qsa_attn, 100.0 * ms_qsa_attn / tot,
                ms_qsa_proj, 100.0 * ms_qsa_proj / tot,
                ms_hc, 100.0 * ms_hc / tot
            );
        }

        // 5. Final Hyper-Connection Mixer & LM Head
        if let Some(idx) = seg_logits {
            if !idx.is_empty() {
                if idx.len() > DFLASH_BLOCK_SIZE {
                    bail!("seg_logits: {} rows > {}", idx.len(), DFLASH_BLOCK_SIZE);
                }
                self.run_hc_pre(ws, &self.final_hc_mixer, t)?;
                // Gather the last hidden row of each requested segment into moe_gather[0..n]
                // (free scratch at this point), then ONE lm_head pass (reads lm_head once).
                for (i, &si) in idx.iter().enumerate() {
                    let s = &segs[si];
                    let src = bf16_row(&ws.block_in, s.row + s.len - 1, h) as *const c_void;
                    memcpy_d2d(bf16_row(&ws.moe_gather, i, h), src, h * 2)?;
                }
                self.cublas.linear_weight_nt(idx.len() as i32, &self.lm_head, ws.moe_gather.as_ptr(), ws.verify_logits.as_mut_ptr(), true, &ws.dequant_scratch)?;
            }
        } else if compute_logits {
            self.run_hc_pre(ws, &self.final_hc_mixer, t)?;
            if record_rollback && t <= MAX_BATCH_VERIFY_T {
                if self.has_q2_fast_lm_head(ws) {
                    // Zero-logits-buffer Q2 screen -> exact BF16 rescore -> top-20 + argmax in ONE pass!
                    self.cublas.linear_lmhead_topk20_nt(
                        t as i32,
                        &self.lm_head,
                        ws.block_in.as_ptr(),
                        ws.topk20_ids_dev.as_mut_i32_ptr(),
                        ws.topk20_vals_dev.as_mut_f32_ptr(),
                        ws.verify_argmax.as_mut_i32_ptr(),
                        ws.verify_logits.as_mut_ptr(),
                        &ws.dequant_scratch,
                    )?;
                } else {
                    // Compute logits for ALL t speculative block tokens in ONE batched launch!
                    self.cublas.linear_weight_nt(t as i32, &self.lm_head, ws.block_in.as_ptr(), ws.verify_logits.as_mut_ptr(), true, &ws.dequant_scratch)?;
                }
            } else {
                let last_h = unsafe { (ws.block_in.as_ptr() as *const u8).add((t - 1) * h * 2) as *const c_void };
                self.cublas.linear_weight_nt(1, &self.lm_head, last_h, ws.logits.as_mut_ptr(), true, &ws.dequant_scratch)?;
            }
        }
        Ok(())
    }

    /// Prefill chunks of several sequences in ONE forward pass (varlen packing).
    ///
    /// `chunks[i]` is appended to `caches[i]`. For every `i` with `need_logits[i]`, the logits of
    /// that chunk's last token land in `ws.verify_logits` at row = rank among the `need_logits`
    /// entries (in order); sample them with [`Self::sample_logits_row`].
    pub fn forward_prefill_batch(
        &self,
        ws: &mut Workspace,
        caches: &mut [&mut SessionCache],
        chunks: &[&[i32]],
        need_logits: &[bool],
        record_taps: bool,
    ) -> Result<()> {
        let n = chunks.len();
        if n == 0 || caches.len() != n || need_logits.len() != n {
            bail!("forward_prefill_batch: mismatched inputs ({} caches, {} chunks, {} flags)", caches.len(), n, need_logits.len());
        }
        let t: usize = chunks.iter().map(|c| c.len()).sum();
        if t == 0 { return Ok(()); }
        if t > ws.max_t { bail!("Packed prefill {} > ws.max_t {}", t, ws.max_t); }
        if need_logits.iter().filter(|&&b| b).count() > DFLASH_BLOCK_SIZE {
            bail!("forward_prefill_batch: at most {} sequences may request logits", DFLASH_BLOCK_SIZE);
        }
        for (i, c) in chunks.iter().enumerate() {
            if c.is_empty() { bail!("forward_prefill_batch: empty chunk for sequence {}", i); }
            if caches[i].seq_len + c.len() > caches[i].max_ctx {
                bail!("Context {} exceeds max_ctx {}", caches[i].seq_len + c.len(), caches[i].max_ctx);
            }
        }

        // PLE n-gram embeddings per sequence (each with its own previous tokens), packed.
        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(t);
        for (i, c) in chunks.iter().enumerate() {
            self.compute_ple_mixes(c, &mut caches[i].ple_prev_tokens, &mut mixes);
        }
        self.load_ple_embeddings(ws, &mixes)?;
        let tokens: Vec<i32> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, t * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        let mut segs = Vec::with_capacity(n);
        let mut row = 0usize;
        for (i, c) in chunks.iter().enumerate() {
            segs.push(PrefillSeg { cache: &*caches[i], row, len: c.len(), start_pos: caches[i].seq_len, d_pos: std::ptr::null(), d_row: std::ptr::null(), d_len: std::ptr::null(), d_mrope_pos: std::ptr::null() });
            row += c.len();
        }
        let logit_segs: Vec<usize> = (0..n).filter(|&i| need_logits[i]).collect();
        let res = self.execute_forward_ops_segs(ws, &segs, t, false, Some(&logit_segs), record_taps, false, std::ptr::null());
        // Async H2D copies above read `ple_all` / `tokens`: keep them alive until the stream is done.
        let synced = sync();
        drop(segs);
        res?;
        synced?;

        for (i, c) in chunks.iter().enumerate() {
            caches[i].seq_len += c.len();
        }
        Ok(())
    }

    /// Build a normalized top-p probability distribution over a top-20 `(ids, vals)` slice,
    /// optionally applying OpenAI-style `presence_penalty` to tokens present in `seen` / `extra_seen`.
    pub(crate) fn build_topk20_dist(
        raw_ids: &[i32],
        raw_vals: &[f32],
        temperature: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
        extra_seen: &[i32],
    ) -> ([i32; 20], [f32; 20], usize) {
        let mut r_ids = [0i32; 20];
        let mut r_vals = [0.0f32; 20];
        r_ids.copy_from_slice(&raw_ids[..20]);
        for a in 0..20 {
            r_vals[a] = if raw_vals[a].is_finite() {
                raw_vals[a]
            } else if raw_vals[a].is_sign_positive() && raw_vals[a].is_infinite() {
                f32::MAX / 4.0
            } else {
                f32::NEG_INFINITY
            };
        }
        let apply_pen = presence_penalty.abs() > 1e-6
            && (seen.map_or(false, |s| !s.is_empty()) || !extra_seen.is_empty());
        if apply_pen {
            for a in 0..20 {
                let id = r_ids[a];
                if seen.map_or(false, |s| s.contains(&id)) || extra_seen.contains(&id) {
                    r_vals[a] -= presence_penalty;
                }
            }
        }
        for a in 0..20 {
            for c in (a + 1)..20 {
                if r_vals[c] > r_vals[a] {
                    r_vals.swap(a, c);
                    r_ids.swap(a, c);
                }
            }
        }
        if temperature <= 1e-5 || !r_vals[0].is_finite() {
            let mut probs = [0.0f32; 20];
            probs[0] = 1.0;
            return (r_ids, probs, 1);
        }
        let inv_t = 1.0 / temperature;
        let max_v = r_vals[0];
        let mut probs = [0.0f32; 20];
        let mut sum = 0.0f32;
        for a in 0..20 {
            let p = if r_vals[a].is_finite() {
                ((r_vals[a] - max_v) * inv_t).exp()
            } else {
                0.0
            };
            probs[a] = p;
            sum += p;
        }
        if !(sum > 0.0) || !sum.is_finite() {
            probs = [0.0f32; 20];
            probs[0] = 1.0;
            return (r_ids, probs, 1);
        }
        for a in 0..20 {
            probs[a] /= sum;
        }
        let mut cum = 0.0f32;
        let mut cut = 20usize;
        for a in 0..20 {
            cum += probs[a];
            if cum >= top_p {
                cut = a + 1;
                break;
            }
        }
        let cut_sum: f32 = probs[..cut].iter().sum();
        for a in 0..cut {
            probs[a] /= cut_sum;
        }
        for a in cut..20 {
            probs[a] = 0.0;
        }
        (r_ids, probs, cut)
    }

    /// Sample from row `row` of `ws.verify_logits` with the same sampler as single-sequence prefill.
    pub fn sample_logits_row(
        &self,
        ws: &mut Workspace,
        row: usize,
        temperature: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
    ) -> Result<i32> {
        if row >= DFLASH_BLOCK_SIZE { bail!("sample_logits_row: row {} out of range", row); }
        let src = unsafe { (ws.verify_logits.as_u8_ptr()).add(row * VOCAB_SIZE * 4) as *const c_void };
        ws.logits.copy_from_raw_device(src, VOCAB_SIZE * 4)?;
        self.sample_next_token(ws, temperature, top_p, presence_penalty, seen)
    }

    pub fn forward_chunk(
        &self,
        ws: &mut Workspace,
        cache: &mut SessionCache,
        slot_idx: usize,
        tokens: &[i32],
        compute_logits: bool,
        record_taps: bool,
    ) -> Result<()> {
        let t = tokens.len();
        if t == 0 { return Ok(()); }
        if t > ws.max_t { bail!("Chunk {} > ws.max_t {}", t, ws.max_t); }
        let start_pos = cache.seq_len;
        if start_pos + t > cache.max_ctx {
            bail!("Context {} exceeds max_ctx {}", start_pos + t, cache.max_ctx);
        }

        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(t);
        self.compute_ple_mixes(tokens, &mut cache.ple_prev_tokens, &mut mixes);
        self.load_ple_embeddings(ws, &mixes)?;

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, t * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        if t == 1 && compute_logits && !record_taps && !self.uses_ssd_experts() && cache.rope_delta == 0 {
            let pos_i32 = start_pos as i32;
            ws.d_pos.copy_from_host_async(&pos_i32.to_le_bytes())?;
            if ws.decode_graphs[slot_idx].is_none() {
                sync()?;
                CudaGraphExec::begin_capture()?;
                let res = self.execute_forward_ops(ws, cache, 1, 0, ws.d_pos.as_i32_ptr(), true, false, false);
                let graph = CudaGraphExec::end_capture()?;
                res?;
                ws.decode_graphs[slot_idx] = Some(graph);
                info!("Captured persistent {}-layer {} decode CUDA Graph (slot={})!", self.config.num_layers, self.config.model_type, slot_idx);
            }
            ws.decode_graphs[slot_idx].as_ref().unwrap().launch()?;
        } else {
            self.execute_forward_ops(ws, cache, t, start_pos, std::ptr::null(), compute_logits, record_taps, false)?;
        }

        cache.seq_len += t;
        Ok(())
    }

    /// Multimodal chunk forward pass with 4-stream vision embedding scatter and 3D interleaved M-RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk_with_vision(
        &self,
        ws: &mut Workspace,
        cache: &mut SessionCache,
        slot_idx: usize,
        tokens: &[i32],
        compute_logits: bool,
        record_taps: bool,
        vision: Option<(&DeviceBuf, &[i32], usize)>,
        mrope_pos: Option<&[[i32; 3]]>,
    ) -> Result<()> {
        if vision.is_none() && mrope_pos.is_none() {
            return self.forward_chunk(ws, cache, slot_idx, tokens, compute_logits, record_taps);
        }
        let t = tokens.len();
        if t == 0 { return Ok(()); }
        if t > ws.max_t { bail!("Chunk {} > ws.max_t {}", t, ws.max_t); }
        let start_pos = cache.seq_len;
        if start_pos + t > cache.max_ctx {
            bail!("Context {} exceeds max_ctx {}", start_pos + t, cache.max_ctx);
        }

        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(t);
        self.compute_ple_mixes(tokens, &mut cache.ple_prev_tokens, &mut mixes);
        self.load_ple_embeddings(ws, &mixes)?;

        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, t * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        let d_pos_buf = if let Some((_, positions, _)) = vision {
            if !positions.is_empty() {
                let pb = unsafe { std::slice::from_raw_parts(positions.as_ptr() as *const u8, positions.len() * 4) };
                Some(DeviceBuf::from_bytes(pb)?)
            } else {
                None
            }
        } else {
            None
        };
        let d_mrope_buf = if let Some(mp) = mrope_pos {
            anyhow::ensure!(mp.len() == t, "mrope_pos len {} != chunk len {}", mp.len(), t);
            let mb = unsafe { std::slice::from_raw_parts(mp.as_ptr() as *const u8, t * 3 * 4) };
            Some(DeviceBuf::from_bytes(mb)?)
        } else {
            None
        };

        let vis_arg = match (vision, &d_pos_buf) {
            (Some((img_emb, positions, img_offset)), Some(pb)) => Some((img_emb, pb.as_i32_ptr(), img_offset, positions.len())),
            _ => None,
        };
        let segs = [PrefillSeg {
            cache,
            row: 0,
            len: t,
            start_pos,
            d_pos: std::ptr::null(),
            d_row: std::ptr::null(),
            d_len: std::ptr::null(),
            d_mrope_pos: d_mrope_buf.as_ref().map_or(std::ptr::null(), |b| b.as_i32_ptr()),
        }];
        self.execute_forward_ops_segs_ex(ws, &segs, t, compute_logits, None, record_taps, false, std::ptr::null(), vis_arg)?;
        sync()?;
        cache.seq_len += t;
        Ok(())
    }

    /// Teacher-forced prompt logprobs for `/v1/completions` (`echo=true, logprobs=1`).
    /// Returns `Vec<Option<f32>>` of length `tokens.len()` where `out[0] = None` and
    /// `out[i] = Some(log P(tokens[i] | tokens[0..i]))` for `i >= 1`.
    pub fn compute_prompt_logprobs(
        &self,
        ws: &mut Workspace,
        cache: &mut SessionCache,
        tokens: &[i32],
    ) -> Result<Vec<Option<f32>>> {
        let _ = cache.reset();
        let n = tokens.len();
        let mut out: Vec<Option<f32>> = vec![None; n];
        if n <= 1 {
            return Ok(out);
        }
        if n > cache.max_ctx {
            bail!("Prompt length {} exceeds max_ctx {}", n, cache.max_ctx);
        }
        let mut off = 0usize;
        while off < n {
            let end = (off + PREFILL_CHUNK).min(n);
            let chunk = &tokens[off..end];
            let t = chunk.len();
            self.forward_chunk(ws, cache, 0, chunk, false, false)?;
            self.run_hc_pre(ws, &self.final_hc_mixer, t)?;
            let n_score = if end < n { t } else { t - 1 };
            let mut i = 0usize;
            while i < n_score {
                let m = (n_score - i).min(DFLASH_BLOCK_SIZE);
                let mut targets = [0i32; DFLASH_BLOCK_SIZE];
                for k in 0..m {
                    targets[k] = tokens[off + i + k + 1];
                }
                let tgt_bytes = unsafe { std::slice::from_raw_parts(targets.as_ptr() as *const u8, m * 4) };
                ws.verify_argmax.copy_from_host_async(tgt_bytes)?;
                let h = self.config.hidden_size;
                let h_ptr = unsafe { (ws.block_in.as_ptr() as *const u8).add(i * h * 2) as *const c_void };
                self.cublas.linear_weight_full_nt(
                    m as i32,
                    &self.lm_head,
                    h_ptr,
                    ws.verify_logits.as_mut_ptr(),
                    true,
                    &ws.dequant_scratch,
                )?;
                unsafe {
                    launch_logprob_targets_f32(
                        ws.verify_logits.as_f32_ptr(),
                        ws.verify_argmax.as_i32_ptr(),
                        ws.topk20_vals_dev.as_mut_f32_ptr(),
                        m as i32,
                        VOCAB_SIZE as i32,
                    );
                }
                let mut lps = [0.0f32; DFLASH_BLOCK_SIZE];
                let lp_bytes = unsafe { std::slice::from_raw_parts_mut(lps.as_mut_ptr() as *mut u8, m * 4) };
                ws.topk20_vals_dev.copy_to_host(lp_bytes)?;
                for k in 0..m {
                    out[off + i + k + 1] = Some(lps[k]);
                }
                i += m;
            }
            off = end;
        }
        Ok(out)
    }

    /// Lossless batched MTP=1 verification for `B` concurrent agents (`1 <= B <= 4`, `T = 2*B <= 8`).
    /// Supports both greedy (`temp <= 1e-5`) and stochastic top-20/top-p rejection sampling per agent.
    /// Returns `(results_per_agent: Vec<(accepted_drafts 0|1, bonus_tok)>, old_ple_prevs)`.
    pub fn verify_batch_mtp1(
        &self,
        ws: &mut Workspace,
        caches: &mut [&mut SessionCache],
        drafts: &[[i32; 2]],
        temps: &[f32],
        top_ps: &[f32],
    ) -> Result<(Vec<(usize, i32)>, Vec<[i32; 2]>)> {
        let b = drafts.len();
        if b == 0 || b > 4 || caches.len() != b {
            bail!("verify_batch_mtp1: invalid batch size {}", b);
        }
        let t = b * 2;
        let mut old_ples = Vec::with_capacity(b);
        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(t);
        let mut flat_toks: Vec<i32> = Vec::with_capacity(t);

        for i in 0..b {
            if caches[i].seq_len + 2 > caches[i].max_ctx {
                bail!("Context exceeds max_ctx during verify_batch_mtp1 (slot {})", i);
            }
            old_ples.push(caches[i].ple_prev_tokens);
            ws.batch_ple_backup[i].copy_from_raw_device(caches[i].ple_conv_state.as_ptr(), caches[i].ple_conv_state.len_bytes())?;
            let mut gdn_idx = 0usize;
            for l in &caches[i].layers {
                if let LayerState::Gdn { conv_state, .. } = l {
                    ws.batch_gdn_conv_backup[i][gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                    // ssm_state backup is fused into launch_gdn_recurrent_bf16_io (zero extra DRAM reads / cudaMemcpy!)
                    gdn_idx += 1;
                }
            }
            self.compute_ple_mixes(&drafts[i], &mut caches[i].ple_prev_tokens, &mut mixes);
            flat_toks.push(drafts[i][0]);
            flat_toks.push(drafts[i][1]);
        }

        self.load_ple_embeddings(ws, &mixes)?;
        let tok_bytes = unsafe { std::slice::from_raw_parts(flat_toks.as_ptr() as *const u8, t * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        let mut segs = Vec::with_capacity(b);
        for i in 0..b {
            segs.push(PrefillSeg { cache: &*caches[i], row: i * 2, len: 2, start_pos: caches[i].seq_len, d_pos: std::ptr::null(), d_row: std::ptr::null(), d_len: std::ptr::null(), d_mrope_pos: std::ptr::null() });
        }
        let res = self.execute_forward_ops_segs(ws, &segs, t, true, None, false, true, std::ptr::null());
        drop(segs);
        res?;

        let all_greedy = temps.iter().all(|&temp| temp <= 1e-5);
        let mut out = Vec::with_capacity(b);
        if all_greedy {
            if !self.has_q2_fast_lm_head(ws) {
                unsafe {
                    launch_argmax_batched_f32(ws.verify_logits.as_f32_ptr(), ws.verify_argmax.as_mut_i32_ptr(), t as i32, VOCAB_SIZE as i32);
                }
            }
            let mut verified = vec![0i32; t];
            let v_bytes = unsafe { std::slice::from_raw_parts_mut(verified.as_mut_ptr() as *mut u8, t * 4) };
            ws.verify_argmax.copy_to_host(v_bytes)?;
            for i in 0..b {
                if verified[i * 2] == drafts[i][1] {
                    out.push((1, verified[i * 2 + 1]));
                } else {
                    out.push((0, verified[i * 2]));
                }
            }
        } else {
            if !self.has_q2_fast_lm_head(ws) {
                unsafe {
                    launch_topk20_batched_f32(
                        ws.verify_logits.as_f32_ptr(),
                        ws.topk20_ids_dev.as_mut_i32_ptr(),
                        ws.topk20_vals_dev.as_mut_f32_ptr(),
                        t as i32,
                        VOCAB_SIZE as i32,
                    );
                }
            }
            let mut ids = vec![0i32; t * 20];
            let mut vals = vec![0.0f32; t * 20];
            ws.topk20_ids_dev.copy_to_host(unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, ids.len() * 4) })?;
            ws.topk20_vals_dev.copy_to_host(unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, vals.len() * 4) })?;
            let mut rng = rand::thread_rng();
            for i in 0..b {
                let temp = temps[i];
                let top_p = top_ps[i];
                if temp <= 1e-5 {
                    let v0 = ids[i * 2 * 20];
                    let v1 = ids[(i * 2 + 1) * 20];
                    if v0 == drafts[i][1] { out.push((1, v1)); } else { out.push((0, v0)); }
                    continue;
                }
                let build_dist = |row: usize| -> ([i32; 20], [f32; 20], usize) {
                    let base = row * 20;
                    let mut r_ids = [0i32; 20];
                    let mut r_vals = [0.0f32; 20];
                    r_ids.copy_from_slice(&ids[base..base + 20]);
                    r_vals.copy_from_slice(&vals[base..base + 20]);
                    for a in 0..20 {
                        for c in (a + 1)..20 {
                            if r_vals[c] > r_vals[a] {
                                r_vals.swap(a, c);
                                r_ids.swap(a, c);
                            }
                        }
                    }
                    let max_v = r_vals[0];
                    let mut probs = [0.0f32; 20];
                    let mut sum = 0.0f32;
                    for a in 0..20 {
                        probs[a] = ((r_vals[a] - max_v) / temp).exp();
                        sum += probs[a];
                    }
                    for a in 0..20 { probs[a] /= sum; }
                    let mut cum = 0.0f32;
                    let mut cut = 20usize;
                    for a in 0..20 {
                        cum += probs[a];
                        if cum >= top_p { cut = a + 1; break; }
                    }
                    let cut_sum: f32 = probs[..cut].iter().sum();
                    for a in 0..cut { probs[a] /= cut_sum; }
                    for a in cut..20 { probs[a] = 0.0; }
                    (r_ids, probs, cut)
                };
                let (r0_ids, p0, cut0) = build_dist(i * 2);
                let draft_tok = drafts[i][1];
                let p_draft = r0_ids[..cut0].iter().position(|&id| id == draft_tok).map(|idx| p0[idx]).unwrap_or(0.0);
                if rng.gen::<f32>() < p_draft {
                    let (r1_ids, p1, cut1) = build_dist(i * 2 + 1);
                    let mut u = rng.gen::<f32>();
                    let mut bonus = r1_ids[0];
                    for a in 0..cut1 {
                        u -= p1[a];
                        if u <= 0.0 { bonus = r1_ids[a]; break; }
                    }
                    out.push((1, bonus));
                } else {
                    let mut u = rng.gen::<f32>();
                    let mut bonus = r0_ids[0];
                    for a in 0..cut0 {
                        u -= p0[a];
                        if u <= 0.0 { bonus = r0_ids[a]; break; }
                    }
                    out.push((0, bonus));
                }
            }
        }

        for i in 0..b {
            caches[i].seq_len += 2;
        }
        Ok((out, old_ples))
    }

    /// Roll back a single rejected agent `slot_in_batch` (`0..B`) from `start_pos + 2` to `start_pos + 1`.
    pub fn rollback_batch_mtp1_slot(
        &self,
        ws: &Workspace,
        cache: &mut SessionCache,
        slot_in_batch: usize,
        start_pos: usize,
        old_ple_prev: [i32; 2],
        anchor_tok: i32,
    ) -> Result<()> {
        let row = slot_in_batch * 2;
        cache.ple_prev_tokens = [old_ple_prev[1], anchor_tok];
        cache.ple_conv_state.copy_from_raw_device(ws.batch_ple_backup[slot_in_batch].as_ptr(), cache.ple_conv_state.len_bytes())?;
        let ple_in = unsafe { (ws.ple_conv_in_hist.as_ptr() as *const u8).add(row * self.config.hc_dim() * 2) as *const c_void };
        unsafe {
            launch_dilated_conv1d_silu_bf16(
                ple_in, self.ple.conv1d_w.as_ptr(), cache.ple_conv_state.as_mut_ptr(),
                ws.ple_conv_out.as_mut_ptr(), 1, self.config.hc_dim() as i32, 4, 3,
            );
        }
        let mut gdn_idx = 0usize;
        for l in 0..self.config.num_layers {
            if let (AttnBlockWeights::Gdn(gdn), LayerState::Gdn { conv_state, ssm_state }) = (&self.layers[l].attn, &cache.layers[l]) {
                let gdn_qkv_dim = self.config.gdn_qkv_dim();
                let gdn_v_heads = self.config.gdn_v_heads;
                let gdn_k_heads = self.config.gdn_k_heads;
                conv_state.copy_from_raw_device(ws.batch_gdn_conv_backup[slot_in_batch][gdn_idx].as_ptr(), conv_state.len_bytes())?;
                ssm_state.copy_from_raw_device(ws.batch_gdn_ssm_backup[slot_in_batch][gdn_idx].as_ptr(), ssm_state.len_bytes())?;
                let qkv_in = unsafe { (ws.gdn_qkv_in_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_qkv_dim * 2) as *const c_void };
                let qkv_conv = unsafe { (ws.gdn_qkv_conv_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_qkv_dim * 2) as *const c_void };
                let a_in = unsafe { (ws.gdn_a_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_v_heads * 2) as *const c_void };
                let b_in = unsafe { (ws.gdn_b_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_v_heads * 2) as *const c_void };
                unsafe {
                    launch_causal_conv1d_silu_bf16(qkv_in, gdn.conv1d_w.as_ptr(), conv_state.as_mut_ptr(), ws.qkv_conv.as_mut_ptr(), 1, gdn_qkv_dim as i32);
                    launch_gdn_recurrent_bf16(qkv_conv, a_in, b_in, gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(), ssm_state.as_mut_ptr(), ws.gdn_out.as_mut_ptr(), 1, gdn_k_heads as i32, gdn_v_heads as i32);
                }
                gdn_idx += 1;
            }
        }
        cache.seq_len = start_pos + 1;
        Ok(())
    }

    /// Batched DFlash2 speculative verification across `B` concurrent agents (`1 <= B <= 8`, `B * blk_sz <= 32`)!
    /// Records both DFlash2 target taps (`ws.dflash_taps`) and GDN/PLE rollback history.
    /// Returns `(results_per_agent: Vec<(n_accept 1..=blk_sz, bonus_tok)>, old_ple_prevs)`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch_dflash(
        &self,
        ws: &mut Workspace,
        caches: &mut [&mut SessionCache],
        slot_indices: &[usize],
        drafts: &[Vec<i32>],
        temps: &[f32],
        top_ps: &[f32],
        presence_penalties: &[f32],
        seen_tokens: &[&std::collections::HashSet<i32>],
    ) -> Result<(Vec<(usize, i32)>, Vec<[i32; 2]>)> {
        let b = drafts.len();
        if b == 0 || b > 8 || caches.len() != b || slot_indices.len() != b {
            bail!("verify_batch_dflash: invalid batch size {}", b);
        }
        let blk_sz = drafts[0].len();
        let is_varlen = drafts.iter().any(|d| d.len() != blk_sz);
        let max_blk = drafts.iter().map(|d| d.len()).max().unwrap_or(0);
        let active_t: usize = drafts.iter().map(|d| d.len()).sum();
        let t = if is_varlen {
            ((active_t + 7) / 8 * 8).clamp(8, MAX_BATCH_VERIFY_T)
        } else {
            active_t
        };
        if max_blk < 2 || drafts.iter().any(|d| d.is_empty()) || active_t > MAX_BATCH_VERIFY_T {
            bail!("verify_batch_dflash: invalid block sizes (B={}, active_t={}, max_blk={})", b, active_t, max_blk);
        }

        let mut old_ples = Vec::with_capacity(b);
        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(t);
        let mut flat_toks: Vec<i32> = Vec::with_capacity(t);
        let mut positions = [0i32; 8];
        let mut row_offsets = [0i32; 8];
        let mut seg_lens = [0i32; 8];

        let mut cur_row = 0usize;
        for i in 0..b {
            let slen = drafts[i].len();
            if caches[i].seq_len + slen > caches[i].max_ctx {
                bail!("Context exceeds max_ctx during verify_batch_dflash (slot {})", i);
            }
            old_ples.push(caches[i].ple_prev_tokens);
            positions[i] = caches[i].seq_len as i32;
            row_offsets[i] = cur_row as i32;
            seg_lens[i] = slen as i32;
            self.compute_ple_mixes(&drafts[i], &mut caches[i].ple_prev_tokens, &mut mixes);
            flat_toks.extend_from_slice(&drafts[i]);
            cur_row += slen;
        }
        while flat_toks.len() < t {
            flat_toks.push(drafts[0][0]);
            mixes.push(mixes[0]);
        }

        self.load_ple_embeddings(ws, &mixes)?;
        let tok_bytes = unsafe { std::slice::from_raw_parts(flat_toks.as_ptr() as *const u8, t * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        static USE_BATCH_VERIFY_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_graph = !self.uses_ssd_experts()
            && caches.iter().all(|c| c.rope_delta == 0)
            && *USE_BATCH_VERIFY_GRAPH.get_or_init(|| {
                std::env::var("TORTOISE_BATCH_VERIFY_GRAPH").as_deref() != Ok("0")
            });

        let is_canonical = slot_indices.iter().enumerate().all(|(i, &s)| s == i);
        let capture_min = if is_canonical && (b == 8 || b == 4 || b == 2) { 2 } else { 20 };
        if is_varlen {
            let cap_blk = 8usize.min(64 / b).max(max_blk);
            let pos_bytes = unsafe { std::slice::from_raw_parts(positions.as_ptr() as *const u8, b * 4) };
            let row_bytes = unsafe { std::slice::from_raw_parts(row_offsets.as_ptr() as *const u8, b * 4) };
            let len_bytes = unsafe { std::slice::from_raw_parts(seg_lens.as_ptr() as *const u8, b * 4) };
            let act_i32 = active_t as i32;
            ws.d_batch_pos.copy_from_host_async(pos_bytes)?;
            ws.d_batch_row.copy_from_host_async(row_bytes)?;
            ws.d_batch_len.copy_from_host_async(len_bytes)?;
            ws.d_batch_active_t.copy_from_host_async(&act_i32.to_le_bytes())?;

            let vkey = (slot_indices.to_vec(), t, cap_blk);
            let hits = if use_graph {
                let h = ws.batch_varlen_hits.entry(vkey.clone()).or_insert(0);
                *h = h.saturating_add(1);
                *h
            } else {
                0
            };
            if use_graph && (ws.batch_varlen_graphs.contains_key(&vkey) || hits >= capture_min) {
                if !ws.batch_varlen_graphs.contains_key(&vkey) {
                    if ws.batch_varlen_graphs.len() >= 48 {
                        ws.batch_varlen_graphs.clear();
                        ws.batch_varlen_hits.clear();
                    }
                    let mut segs = Vec::with_capacity(b);
                    for i in 0..b {
                        let d_pos = unsafe { ws.d_batch_pos.as_i32_ptr().add(i) };
                        let d_row = unsafe { ws.d_batch_row.as_i32_ptr().add(i) };
                        let d_len = unsafe { ws.d_batch_len.as_i32_ptr().add(i) };
                        segs.push(PrefillSeg { cache: &*caches[i], row: 0, len: cap_blk, start_pos: 0, d_pos, d_row, d_len, d_mrope_pos: std::ptr::null() });
                    }
                    sync()?;
                    CudaGraphExec::begin_capture()?;
                    let res = (|| -> Result<()> {
                        for i in 0..b {
                            ws.batch_ple_backup[i].copy_from_raw_device(caches[i].ple_conv_state.as_ptr(), caches[i].ple_conv_state.len_bytes())?;
                            let mut gdn_idx = 0usize;
                            for l in &caches[i].layers {
                                if let LayerState::Gdn { conv_state, .. } = l {
                                    ws.batch_gdn_conv_backup[i][gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                                    gdn_idx += 1;
                                }
                            }
                        }
                        self.execute_forward_ops_segs(ws, &segs, t, true, None, true, true, ws.d_batch_active_t.as_i32_ptr())
                    })();
                    let graph = CudaGraphExec::end_capture()?;
                    drop(segs);
                    res?;
                    ws.batch_varlen_graphs.insert(vkey.clone(), graph);
                    info!("Captured varlen batched DFlash2 verify CUDA Graph (slots={:?}, T_bucket={}, max_blk={})", slot_indices, t, max_blk);
                }
                ws.batch_varlen_graphs.get(&vkey).unwrap().launch()?;
            } else {
                for i in 0..b {
                    ws.batch_ple_backup[i].copy_from_raw_device(caches[i].ple_conv_state.as_ptr(), caches[i].ple_conv_state.len_bytes())?;
                    let mut gdn_idx = 0usize;
                    for l in &caches[i].layers {
                        if let LayerState::Gdn { conv_state, .. } = l {
                            ws.batch_gdn_conv_backup[i][gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                            gdn_idx += 1;
                        }
                    }
                }
                let mut segs = Vec::with_capacity(b);
                for i in 0..b {
                    let d_pos = unsafe { ws.d_batch_pos.as_i32_ptr().add(i) };
                    let d_row = unsafe { ws.d_batch_row.as_i32_ptr().add(i) };
                    let d_len = unsafe { ws.d_batch_len.as_i32_ptr().add(i) };
                    segs.push(PrefillSeg { cache: &*caches[i], row: 0, len: max_blk, start_pos: 0, d_pos, d_row, d_len, d_mrope_pos: std::ptr::null() });
                }
                let res = self.execute_forward_ops_segs(ws, &segs, t, true, None, true, true, ws.d_batch_active_t.as_i32_ptr());
                drop(segs);
                res?;
            }
        } else {
            let key = (slot_indices.to_vec(), blk_sz);
            let hits = if use_graph {
                let h = ws.batch_verify_hits.entry(key.clone()).or_insert(0);
                *h = h.saturating_add(1);
                *h
            } else {
                0
            };

            if use_graph && (ws.batch_verify_graphs.contains_key(&key) || hits >= capture_min) {
                let pos_bytes = unsafe { std::slice::from_raw_parts(positions.as_ptr() as *const u8, b * 4) };
                ws.d_batch_pos.copy_from_host_async(pos_bytes)?;
                if !ws.batch_verify_graphs.contains_key(&key) {
                    if ws.batch_verify_graphs.len() >= 48 {
                        ws.batch_verify_graphs.clear();
                        ws.batch_verify_hits.clear();
                    }
                    let mut segs = Vec::with_capacity(b);
                    for i in 0..b {
                        let d_pos = unsafe { ws.d_batch_pos.as_i32_ptr().add(i) };
                        segs.push(PrefillSeg { cache: &*caches[i], row: i * blk_sz, len: blk_sz, start_pos: 0, d_pos, d_row: std::ptr::null(), d_len: std::ptr::null(), d_mrope_pos: std::ptr::null() });
                    }
                    sync()?;
                    CudaGraphExec::begin_capture()?;
                    let res = (|| -> Result<()> {
                        for i in 0..b {
                            ws.batch_ple_backup[i].copy_from_raw_device(caches[i].ple_conv_state.as_ptr(), caches[i].ple_conv_state.len_bytes())?;
                            let mut gdn_idx = 0usize;
                            for l in &caches[i].layers {
                                if let LayerState::Gdn { conv_state, .. } = l {
                                    ws.batch_gdn_conv_backup[i][gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                                    gdn_idx += 1;
                                }
                            }
                        }
                        self.execute_forward_ops_segs(ws, &segs, t, true, None, true, true, std::ptr::null())
                    })();
                    let graph = CudaGraphExec::end_capture()?;
                    drop(segs);
                    res?;
                    ws.batch_verify_graphs.insert(key.clone(), graph);
                    info!("Captured batched DFlash2 verify CUDA Graph (slots={:?}, blk_sz={}, T={})", slot_indices, blk_sz, t);
                }
                ws.batch_verify_graphs.get(&key).unwrap().launch()?;
            } else {
                for i in 0..b {
                    ws.batch_ple_backup[i].copy_from_raw_device(caches[i].ple_conv_state.as_ptr(), caches[i].ple_conv_state.len_bytes())?;
                    let mut gdn_idx = 0usize;
                    for l in &caches[i].layers {
                        if let LayerState::Gdn { conv_state, .. } = l {
                            ws.batch_gdn_conv_backup[i][gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                            gdn_idx += 1;
                        }
                    }
                }
                let mut segs = Vec::with_capacity(b);
                for i in 0..b {
                    segs.push(PrefillSeg { cache: &*caches[i], row: i * blk_sz, len: blk_sz, start_pos: caches[i].seq_len, d_pos: std::ptr::null(), d_row: std::ptr::null(), d_len: std::ptr::null(), d_mrope_pos: std::ptr::null() });
                }
                let res = self.execute_forward_ops_segs(ws, &segs, t, true, None, true, true, std::ptr::null());
                drop(segs);
                res?;
            }
        }

        let all_greedy = temps.iter().all(|&temp| temp <= 1e-5)
            && presence_penalties.iter().all(|&pp| pp.abs() <= 1e-6);
        let mut out = Vec::with_capacity(b);
        if all_greedy {
            if !self.has_q2_fast_lm_head(ws) {
                unsafe {
                    launch_argmax_batched_f32(ws.verify_logits.as_f32_ptr(), ws.verify_argmax.as_mut_i32_ptr(), active_t as i32, VOCAB_SIZE as i32);
                }
            }
            let mut verified = vec![0i32; active_t];
            let v_bytes = unsafe { std::slice::from_raw_parts_mut(verified.as_mut_ptr() as *mut u8, active_t * 4) };
            ws.verify_argmax.copy_to_host(v_bytes)?;
            for i in 0..b {
                let base = row_offsets[i] as usize;
                let slen = drafts[i].len();
                let mut k = 0usize;
                while k < slen - 1 && verified[base + k] == drafts[i][k + 1] {
                    k += 1;
                }
                out.push((k + 1, verified[base + k]));
            }
        } else {
            if !self.has_q2_fast_lm_head(ws) {
                unsafe {
                    launch_topk20_batched_f32(
                        ws.verify_logits.as_f32_ptr(),
                        ws.topk20_ids_dev.as_mut_i32_ptr(),
                        ws.topk20_vals_dev.as_mut_f32_ptr(),
                        active_t as i32,
                        VOCAB_SIZE as i32,
                    );
                }
            }
            let mut ids = vec![0i32; active_t * 20];
            let mut vals = vec![0.0f32; active_t * 20];
            ws.topk20_ids_dev.copy_to_host(unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, ids.len() * 4) })?;
            ws.topk20_vals_dev.copy_to_host(unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, vals.len() * 4) })?;
            let mut rng = rand::thread_rng();
            for i in 0..b {
                let base = row_offsets[i] as usize;
                let slen = drafts[i].len();
                let temp = temps[i];
                let top_p = top_ps[i];
                let pp = presence_penalties[i];
                let seen = seen_tokens[i];
                if temp <= 1e-5 && pp.abs() <= 1e-6 {
                    let mut k = 0usize;
                    while k < slen - 1 && ids[(base + k) * 20] == drafts[i][k + 1] {
                        k += 1;
                    }
                    out.push((k + 1, ids[(base + k) * 20]));
                    continue;
                }
                let mut k = 0usize;
                let mut bonus = 0i32;
                let mut rejected = false;
                while k < slen - 1 {
                    let rbase = (base + k) * 20;
                    let (r_ids, p, cut) = Self::build_topk20_dist(
                        &ids[rbase..rbase + 20],
                        &vals[rbase..rbase + 20],
                        temp,
                        top_p,
                        pp,
                        Some(seen),
                        &drafts[i][..=k],
                    );
                    // Exact deterministic-draft target sampling: draw x ~ p_target; accept iff x == draft_tok.
                    let mut u = rng.gen::<f32>();
                    let mut x = r_ids[0];
                    for a in 0..cut {
                        u -= p[a];
                        if u <= 0.0 { x = r_ids[a]; break; }
                    }
                    let draft_tok = drafts[i][k + 1];
                    if x == draft_tok {
                        k += 1;
                        continue;
                    }
                    bonus = x;
                    rejected = true;
                    break;
                }
                if !rejected {
                    let rbase = (base + k) * 20;
                    let (r_ids, p, cut) = Self::build_topk20_dist(
                        &ids[rbase..rbase + 20],
                        &vals[rbase..rbase + 20],
                        temp,
                        top_p,
                        pp,
                        Some(seen),
                        &drafts[i][..=k],
                    );
                    let mut u = rng.gen::<f32>();
                    bonus = r_ids[0];
                    for a in 0..cut {
                        u -= p[a];
                        if u <= 0.0 { bonus = r_ids[a]; break; }
                    }
                }
                out.push((k + 1, bonus));
            }
        }

        for i in 0..b {
            caches[i].seq_len += drafts[i].len();
        }
        Ok((out, old_ples))
    }

    /// Roll back a single agent `slot_in_batch` (`0..B`) from `start_pos + blk_sz` to `start_pos + n_accept`.
    pub fn rollback_batch_dflash_slot(
        &self,
        ws: &Workspace,
        cache: &mut SessionCache,
        slot_in_batch: usize,
        blk_sz: usize,
        start_pos: usize,
        n_accept: usize,
        old_ple_prev: [i32; 2],
        draft_block: &[i32],
    ) -> Result<()> {
        if n_accept >= blk_sz {
            return Ok(());
        }
        let row = slot_in_batch * blk_sz;
        let mut ple_prev = old_ple_prev;
        for &tok in &draft_block[..n_accept] {
            ple_prev = [ple_prev[1], tok];
        }
        cache.ple_prev_tokens = ple_prev;
        cache.ple_conv_state.copy_from_raw_device(ws.batch_ple_backup[slot_in_batch].as_ptr(), cache.ple_conv_state.len_bytes())?;
        let ple_in = unsafe { (ws.ple_conv_in_hist.as_ptr() as *const u8).add(row * self.config.hc_dim() * 2) as *const c_void };
        unsafe {
            launch_dilated_conv1d_silu_bf16(
                ple_in, self.ple.conv1d_w.as_ptr(), cache.ple_conv_state.as_mut_ptr(),
                ws.ple_conv_out.as_mut_ptr(), n_accept as i32, self.config.hc_dim() as i32, 4, 3,
            );
        }
        let mut gdn_idx = 0usize;
        for l in 0..self.config.num_layers {
            if let (AttnBlockWeights::Gdn(gdn), LayerState::Gdn { conv_state, ssm_state }) = (&self.layers[l].attn, &cache.layers[l]) {
                conv_state.copy_from_raw_device(ws.batch_gdn_conv_backup[slot_in_batch][gdn_idx].as_ptr(), conv_state.len_bytes())?;
                let gdn_qkv_dim = self.config.gdn_qkv_dim();
                let gdn_v_heads = self.config.gdn_v_heads;
                let gdn_k_heads = self.config.gdn_k_heads;
                let qkv_in = unsafe { (ws.gdn_qkv_in_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_qkv_dim * 2) as *const c_void };
                let qkv_conv = unsafe { (ws.gdn_qkv_conv_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_qkv_dim * 2) as *const c_void };
                let a_in = unsafe { (ws.gdn_a_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_v_heads * 2) as *const c_void };
                let b_in = unsafe { (ws.gdn_b_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_v_heads * 2) as *const c_void };
                unsafe {
                    launch_causal_conv1d_silu_bf16(qkv_in, gdn.conv1d_w.as_ptr(), conv_state.as_mut_ptr(), ws.qkv_conv.as_mut_ptr(), n_accept as i32, gdn_qkv_dim as i32);
                    // Read pre-step backup directly and write replayed state to ssm_state (zero restore cudaMemcpy!)
                    launch_gdn_recurrent_bf16_io(
                        qkv_conv, a_in, b_in, gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                        ws.batch_gdn_ssm_backup[slot_in_batch][gdn_idx].as_ptr(),
                        ssm_state.as_mut_ptr(), std::ptr::null_mut(),
                        ws.gdn_out.as_mut_ptr(), n_accept as i32, gdn_k_heads as i32, gdn_v_heads as i32,
                    );
                }
                gdn_idx += 1;
            }
        }
        cache.seq_len = start_pos + n_accept;
        Ok(())
    }

    /// Batched CUDA-graphed rollback across all `B` slots in ONE graph launch (zero `conv_state` restore memcpys,
    /// zero per-slot ungraphed launches; slots with `n_accept >= blk_sz` early-exit on GPU!).
    #[allow(clippy::too_many_arguments)]
    pub fn rollback_batch_dflash(
        &self,
        ws: &mut Workspace,
        caches: &mut [&mut SessionCache],
        slot_indices: &[usize],
        blk_sz: usize,
        start_positions: &[usize],
        n_accepts: &[usize],
        old_ples: &[[i32; 2]],
        drafts: &[Vec<i32>],
    ) -> Result<()> {
        let b = caches.len();
        // Match `verify_batch_dflash`: determine uniformity against the actual (possibly trimmed) draft lengths,
        // NOT the caller's pre-trim max `blk_sz` (otherwise uniform trimmed batches like [2,2,2] would take
        // the varlen rollback path and read uninitialized `d_batch_row`/`d_batch_len`!).
        let blk_sz = drafts.first().map(|d| d.len()).unwrap_or(blk_sz);
        let is_varlen = drafts.iter().any(|d| d.len() != blk_sz);
        let max_blk = drafts.iter().map(|d| d.len()).max().unwrap_or(blk_sz);
        let mut any_rollback = false;
        let mut n_acc_i32 = [0i32; 8];
        for i in 0..b {
            let n_acc = n_accepts[i];
            let slen = drafts[i].len();
            n_acc_i32[i] = n_acc as i32;
            if n_acc < slen {
                any_rollback = true;
                let mut ple_prev = old_ples[i];
                for &tok in &drafts[i][..n_acc] {
                    ple_prev = [ple_prev[1], tok];
                }
                caches[i].ple_prev_tokens = ple_prev;
                caches[i].seq_len = start_positions[i] + n_acc;
            }
        }
        if !any_rollback {
            return Ok(());
        }

        let acc_bytes = unsafe { std::slice::from_raw_parts(n_acc_i32.as_ptr() as *const u8, b * 4) };
        ws.d_batch_n_accept.copy_from_host_async(acc_bytes)?;

        static USE_BATCH_ROLLBACK_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_graph = *USE_BATCH_ROLLBACK_GRAPH.get_or_init(|| {
            std::env::var("TORTOISE_BATCH_VERIFY_GRAPH").as_deref() != Ok("0")
        });
        let is_canonical = slot_indices.iter().enumerate().all(|(i, &s)| s == i);
        let capture_min = if is_canonical && (b == 8 || b == 4 || b == 2) { 2 } else { 20 };

        if is_varlen {
            let cap_blk = 8usize.min(64 / b).max(max_blk);
            let vkey = (slot_indices.to_vec(), cap_blk);
            let hits = if use_graph {
                let h = ws.batch_varlen_rollback_hits.entry(vkey.clone()).or_insert(0);
                *h = h.saturating_add(1);
                *h
            } else {
                0
            };
            let run_rb_varlen = |ws_ref: &Workspace, caches_ref: &[&mut SessionCache]| {
                let hc_dim = self.config.hc_dim();
                let gdn_qkv_dim = self.config.gdn_qkv_dim();
                let gdn_v_heads = self.config.gdn_v_heads;
                let gdn_k_heads = self.config.gdn_k_heads;
                for i in 0..b {
                    let d_row = unsafe { ws_ref.d_batch_row.as_i32_ptr().add(i) };
                    let d_len = unsafe { ws_ref.d_batch_len.as_i32_ptr().add(i) };
                    let d_na = unsafe { ws_ref.d_batch_n_accept.as_i32_ptr().add(i) };
                    unsafe {
                        launch_dilated_conv1d_rollback_bf16_varlen(
                            ws_ref.ple_conv_in_hist.as_ptr(), ws_ref.batch_ple_backup[i].as_ptr(),
                            caches_ref[i].ple_conv_state.as_mut_ptr(),
                            d_row, d_len, d_na, hc_dim as i32, 4, 3,
                        );
                    }
                }
                let mut gdn_idx = 0usize;
                for l in 0..self.config.num_layers {
                    if let AttnBlockWeights::Gdn(gdn) = &self.layers[l].attn {
                        for i in 0..b {
                            let LayerState::Gdn { conv_state, ssm_state } = &caches_ref[i].layers[l] else { unreachable!() };
                            let d_row = unsafe { ws_ref.d_batch_row.as_i32_ptr().add(i) };
                            let d_len = unsafe { ws_ref.d_batch_len.as_i32_ptr().add(i) };
                            let d_na = unsafe { ws_ref.d_batch_n_accept.as_i32_ptr().add(i) };
                            unsafe {
                                launch_causal_conv1d_rollback_bf16_varlen(
                                    ws_ref.gdn_qkv_in_hist[gdn_idx].as_ptr(),
                                    ws_ref.batch_gdn_conv_backup[i][gdn_idx].as_ptr(),
                                    conv_state.as_mut_ptr(),
                                    d_row, d_len, d_na, gdn_qkv_dim as i32,
                                );
                                launch_gdn_recurrent_bf16_rollback_varlen(
                                    ws_ref.gdn_qkv_conv_hist[gdn_idx].as_ptr(),
                                    ws_ref.gdn_a_hist[gdn_idx].as_ptr(),
                                    ws_ref.gdn_b_hist[gdn_idx].as_ptr(),
                                    gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                    ws_ref.batch_gdn_ssm_backup[i][gdn_idx].as_ptr(),
                                    ssm_state.as_mut_ptr(),
                                    d_row, d_len, d_na, gdn_k_heads as i32, gdn_v_heads as i32,
                                );
                            }
                        }
                        gdn_idx += 1;
                    }
                }
            };
            if use_graph && (ws.batch_varlen_rollback_graphs.contains_key(&vkey) || hits >= capture_min) {
                if !ws.batch_varlen_rollback_graphs.contains_key(&vkey) {
                    if ws.batch_varlen_rollback_graphs.len() >= 48 {
                        ws.batch_varlen_rollback_graphs.clear();
                        ws.batch_varlen_rollback_hits.clear();
                    }
                    sync()?;
                    CudaGraphExec::begin_capture()?;
                    run_rb_varlen(ws, caches);
                    let graph = CudaGraphExec::end_capture()?;
                    ws.batch_varlen_rollback_graphs.insert(vkey.clone(), graph);
                }
                ws.batch_varlen_rollback_graphs.get(&vkey).unwrap().launch()?;
            } else {
                run_rb_varlen(ws, caches);
            }
            return Ok(());
        }

        let key = (slot_indices.to_vec(), blk_sz);
        let hits = if use_graph {
            let h = ws.batch_rollback_hits.entry(key.clone()).or_insert(0);
            *h = h.saturating_add(1);
            *h
        } else {
            0
        };

        let run_rb = |ws_ref: &Workspace, caches_ref: &[&mut SessionCache]| {
            let hc_dim = self.config.hc_dim();
            let gdn_qkv_dim = self.config.gdn_qkv_dim();
            let gdn_v_heads = self.config.gdn_v_heads;
            let gdn_k_heads = self.config.gdn_k_heads;
            for i in 0..b {
                let row = i * blk_sz;
                let d_na = unsafe { ws_ref.d_batch_n_accept.as_i32_ptr().add(i) };
                let ple_in = unsafe { (ws_ref.ple_conv_in_hist.as_ptr() as *const u8).add(row * hc_dim * 2) as *const c_void };
                unsafe {
                    launch_dilated_conv1d_rollback_bf16(
                        ple_in, ws_ref.batch_ple_backup[i].as_ptr(), caches_ref[i].ple_conv_state.as_mut_ptr(),
                        d_na, blk_sz as i32, hc_dim as i32, 4, 3,
                    );
                }
            }
            let mut gdn_idx = 0usize;
            for l in 0..self.config.num_layers {
                if let AttnBlockWeights::Gdn(gdn) = &self.layers[l].attn {
                    for i in 0..b {
                        let LayerState::Gdn { conv_state, ssm_state } = &caches_ref[i].layers[l] else { unreachable!() };
                        let row = i * blk_sz;
                        let d_na = unsafe { ws_ref.d_batch_n_accept.as_i32_ptr().add(i) };
                        let qkv_in = unsafe { (ws_ref.gdn_qkv_in_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_qkv_dim * 2) as *const c_void };
                        let qkv_conv = unsafe { (ws_ref.gdn_qkv_conv_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_qkv_dim * 2) as *const c_void };
                        let a_in = unsafe { (ws_ref.gdn_a_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_v_heads * 2) as *const c_void };
                        let b_in = unsafe { (ws_ref.gdn_b_hist[gdn_idx].as_ptr() as *const u8).add(row * gdn_v_heads * 2) as *const c_void };
                        unsafe {
                            launch_causal_conv1d_rollback_bf16(
                                qkv_in, ws_ref.batch_gdn_conv_backup[i][gdn_idx].as_ptr(), conv_state.as_mut_ptr(),
                                d_na, blk_sz as i32, gdn_qkv_dim as i32,
                            );
                            launch_gdn_recurrent_bf16_rollback(
                                qkv_conv, a_in, b_in, gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                ws_ref.batch_gdn_ssm_backup[i][gdn_idx].as_ptr(), ssm_state.as_mut_ptr(),
                                d_na, blk_sz as i32, gdn_k_heads as i32, gdn_v_heads as i32,
                            );
                        }
                    }
                    gdn_idx += 1;
                }
            }
        };

        if use_graph && (ws.batch_rollback_graphs.contains_key(&key) || hits >= capture_min) {
            if !ws.batch_rollback_graphs.contains_key(&key) {
                if ws.batch_rollback_graphs.len() >= 48 {
                    ws.batch_rollback_graphs.clear();
                    ws.batch_rollback_hits.clear();
                }
                sync()?;
                CudaGraphExec::begin_capture()?;
                run_rb(ws, caches);
                let graph = CudaGraphExec::end_capture()?;
                ws.batch_rollback_graphs.insert(key.clone(), graph);
            }
            ws.batch_rollback_graphs.get(&key).unwrap().launch()?;
        } else {
            run_rb(ws, caches);
        }
        Ok(())
    }

    /// Lossless K-token speculative verification (2 <= K <= 8) with automatic GDN+PLE backup for sub-ms rollback!
    /// When `graph_slot` is `Some(slot)`, uses a persistent CUDA Graph per `(slot, k_blk)`!
    pub fn verify_block_k(
        &self,
        ws: &mut Workspace,
        cache: &mut SessionCache,
        draft_block: &[i32],
        graph_slot: Option<usize>,
        record_taps: bool,
    ) -> Result<(Vec<i32>, [i32; 2])> {
        let k_blk = draft_block.len();
        if k_blk == 0 || k_blk > MAX_VERIFY_K {
            bail!("Invalid verify_block_k size {}", k_blk);
        }
        let start_pos = cache.seq_len;
        if start_pos + k_blk > cache.max_ctx {
            bail!("Context exceeds max_ctx during verify_block_k");
        }
        let old_ple_prev = cache.ple_prev_tokens;

        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(k_blk);
        self.compute_ple_mixes(draft_block, &mut cache.ple_prev_tokens, &mut mixes);
        self.load_ple_embeddings(ws, &mixes)?;
        let tok_bytes = unsafe { std::slice::from_raw_parts(draft_block.as_ptr() as *const u8, k_blk * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        let allow_graph = std::env::var_os("TORTOISE_NO_VERIFY_GRAPH").is_none() && cache.rope_delta == 0;
        if let Some(slot_idx) = graph_slot.filter(|&s| allow_graph && !self.uses_ssd_experts() && s < ws.verify_graphs.len() && k_blk <= MAX_VERIFY_K) {
            let pos_i32 = start_pos as i32;
            ws.d_pos.copy_from_host_async(&pos_i32.to_le_bytes())?;
            let taps_idx = k_blk * 2 + (record_taps as usize);
            let mut use_graph = ws.verify_graphs[slot_idx][taps_idx].is_some();
            if !use_graph {
                sync()?;
                CudaGraphExec::begin_capture()?;
                let res = (|| -> Result<()> {
                    ws.ple_conv_backup.copy_from_raw_device(cache.ple_conv_state.as_ptr(), cache.ple_conv_state.len_bytes())?;
                    let mut gdn_idx = 0usize;
                    for l in &cache.layers {
                        if let LayerState::Gdn { conv_state, .. } = l {
                            ws.gdn_conv_backup[gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                            gdn_idx += 1;
                        }
                    }
                    self.execute_forward_ops(ws, cache, k_blk, 0, ws.d_pos.as_i32_ptr(), true, record_taps, true)?;
                    if !self.has_q2_fast_lm_head(ws) {
                        unsafe {
                            launch_argmax_batched_f32(ws.verify_logits.as_f32_ptr(), ws.verify_argmax.as_mut_i32_ptr(), k_blk as i32, VOCAB_SIZE as i32);
                        }
                    }
                    Ok(())
                })();
                match CudaGraphExec::end_capture() {
                    Ok(graph) => {
                        res?;
                        ws.verify_graphs[slot_idx][taps_idx] = Some(graph);
                        use_graph = true;
                    }
                    Err(e) => {
                        tracing::warn!("verify_block_k(k={}) graph capture failed ({}), falling back to eager", k_blk, e);
                    }
                }
            }
            if use_graph {
                ws.verify_graphs[slot_idx][taps_idx].as_ref().unwrap().launch()?;
            } else {
                ws.ple_conv_backup.copy_from_raw_device(cache.ple_conv_state.as_ptr(), cache.ple_conv_state.len_bytes())?;
                let mut gdn_idx = 0usize;
                for l in &cache.layers {
                    if let LayerState::Gdn { conv_state, .. } = l {
                        ws.gdn_conv_backup[gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                        gdn_idx += 1;
                    }
                }
                self.execute_forward_ops(ws, cache, k_blk, start_pos, std::ptr::null(), true, record_taps, true)?;
                if !self.has_q2_fast_lm_head(ws) {
                    unsafe {
                        launch_argmax_batched_f32(ws.verify_logits.as_f32_ptr(), ws.verify_argmax.as_mut_i32_ptr(), k_blk as i32, VOCAB_SIZE as i32);
                    }
                }
            }
        } else {
            ws.ple_conv_backup.copy_from_raw_device(cache.ple_conv_state.as_ptr(), cache.ple_conv_state.len_bytes())?;
            let mut gdn_idx = 0usize;
            for l in &cache.layers {
                if let LayerState::Gdn { conv_state, .. } = l {
                    ws.gdn_conv_backup[gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                    gdn_idx += 1;
                }
            }
            self.execute_forward_ops(ws, cache, k_blk, start_pos, std::ptr::null(), true, record_taps, true)?;
            if !self.has_q2_fast_lm_head(ws) {
                unsafe {
                    launch_argmax_batched_f32(ws.verify_logits.as_f32_ptr(), ws.verify_argmax.as_mut_i32_ptr(), k_blk as i32, VOCAB_SIZE as i32);
                }
            }
        }

        let mut verified = vec![0i32; k_blk];
        let v_bytes = unsafe { std::slice::from_raw_parts_mut(verified.as_mut_ptr() as *mut u8, k_blk * 4) };
        ws.verify_argmax.copy_to_host(v_bytes)?;
        cache.seq_len += k_blk;
        Ok((verified, old_ple_prev))
    }

    pub fn rollback_verify_k(
        &self,
        ws: &mut Workspace,
        cache: &mut SessionCache,
        start_pos: usize,
        old_ple_prev: [i32; 2],
        draft_block: &[i32],
        n_accept: usize,
        graph_slot: Option<usize>,
    ) -> Result<()> {
        if n_accept >= draft_block.len() {
            return Ok(());
        }
        let mut hist = Vec::with_capacity(2 + n_accept);
        hist.push(old_ple_prev[0]);
        hist.push(old_ple_prev[1]);
        hist.extend_from_slice(&draft_block[..n_accept]);
        cache.ple_prev_tokens = [hist[hist.len() - 2], hist[hist.len() - 1]];

        if let Some(slot_idx) = graph_slot.filter(|&s| s < ws.rollback_graphs.len()) {
            let zero_i32 = 0i32;
            let keep_i32 = n_accept as i32;
            ws.d_batch_row.copy_from_host_async(&zero_i32.to_le_bytes())?;
            ws.d_batch_len.copy_from_host_async(&keep_i32.to_le_bytes())?;
            if ws.rollback_graphs[slot_idx].is_none() {
                let d_row = ws.d_batch_row.as_i32_ptr();
                let d_len = ws.d_batch_len.as_i32_ptr();
                sync()?;
                CudaGraphExec::begin_capture()?;
                let res = (|| -> Result<()> {
                    cache.ple_conv_state.copy_from_raw_device(ws.ple_conv_backup.as_ptr(), ws.ple_conv_backup.len_bytes())?;
                    unsafe {
                        launch_dilated_conv1d_silu_bf16_varlen(
                            ws.ple_conv_in_hist.as_ptr(), self.ple.conv1d_w.as_ptr(), cache.ple_conv_state.as_mut_ptr(),
                            ws.ple_conv_out.as_mut_ptr(), d_row, d_len, HC_DIM as i32, 4, 3,
                        );
                    }
                    let mut gdn_idx = 0usize;
                    for l in 0..self.config.num_layers {
                        if let (AttnBlockWeights::Gdn(gdn), LayerState::Gdn { conv_state, ssm_state }) = (&self.layers[l].attn, &cache.layers[l]) {
                            conv_state.copy_from_raw_device(ws.gdn_conv_backup[gdn_idx].as_ptr(), conv_state.len_bytes())?;
                            unsafe {
                                launch_causal_conv1d_silu_bf16_varlen(
                                    ws.gdn_qkv_in_hist[gdn_idx].as_ptr(), gdn.conv1d_w.as_ptr(),
                                    conv_state.as_mut_ptr(), ws.qkv_conv.as_mut_ptr(), d_row, d_len, self.config.gdn_qkv_dim() as i32,
                                );
                                launch_gdn_recurrent_bf16_io_varlen(
                                    ws.gdn_qkv_conv_hist[gdn_idx].as_ptr(), ws.gdn_a_hist[gdn_idx].as_ptr(), ws.gdn_b_hist[gdn_idx].as_ptr(),
                                    gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                                    ws.gdn_ssm_backup[gdn_idx].as_ptr(), ssm_state.as_mut_ptr(), std::ptr::null_mut(),
                                    ws.gdn_out.as_mut_ptr(), d_row, d_len,
                                    self.config.gdn_k_heads as i32, self.config.gdn_v_heads as i32,
                                );
                            }
                            gdn_idx += 1;
                        }
                    }
                    Ok(())
                })();
                let graph = CudaGraphExec::end_capture()?;
                res?;
                ws.rollback_graphs[slot_idx] = Some(graph);
            }
            ws.rollback_graphs[slot_idx].as_ref().unwrap().launch()?;
            cache.seq_len = start_pos + n_accept;
            return Ok(());
        }

        cache.ple_conv_state.copy_from_raw_device(ws.ple_conv_backup.as_ptr(), ws.ple_conv_backup.len_bytes())?;
        unsafe {
            launch_dilated_conv1d_silu_bf16(
                ws.ple_conv_in_hist.as_ptr(), self.ple.conv1d_w.as_ptr(), cache.ple_conv_state.as_mut_ptr(),
                ws.ple_conv_out.as_mut_ptr(), n_accept as i32, HC_DIM as i32, 4, 3,
            );
        }

        let mut gdn_idx = 0usize;
        for l in 0..self.config.num_layers {
            if let (AttnBlockWeights::Gdn(gdn), LayerState::Gdn { conv_state, ssm_state }) = (&self.layers[l].attn, &cache.layers[l]) {
                conv_state.copy_from_raw_device(ws.gdn_conv_backup[gdn_idx].as_ptr(), conv_state.len_bytes())?;
                unsafe {
                    launch_causal_conv1d_silu_bf16(
                        ws.gdn_qkv_in_hist[gdn_idx].as_ptr(), gdn.conv1d_w.as_ptr(),
                        conv_state.as_mut_ptr(), ws.qkv_conv.as_mut_ptr(), n_accept as i32, self.config.gdn_qkv_dim() as i32,
                    );
                    // Read pre-step backup directly and write replayed state to ssm_state (zero restore cudaMemcpy!)
                    launch_gdn_recurrent_bf16_io(
                        ws.gdn_qkv_conv_hist[gdn_idx].as_ptr(), ws.gdn_a_hist[gdn_idx].as_ptr(), ws.gdn_b_hist[gdn_idx].as_ptr(),
                        gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                        ws.gdn_ssm_backup[gdn_idx].as_ptr(), ssm_state.as_mut_ptr(), std::ptr::null_mut(),
                        ws.gdn_out.as_mut_ptr(),
                        n_accept as i32, self.config.gdn_k_heads as i32, self.config.gdn_v_heads as i32,
                    );
                }
                gdn_idx += 1;
            }
        }
        cache.seq_len = start_pos + n_accept;
        Ok(())
    }


    /// Lossless 8-token DFlash2 verification with automatic GDN+PLE backup for sub-ms rollback!
    pub fn verify_block_8(
        &self,
        ws: &mut Workspace,
        cache: &mut SessionCache,
        draft_block: &[i32; DFLASH_BLOCK_SIZE],
    ) -> Result<([i32; DFLASH_BLOCK_SIZE], [i32; 2])> {
        let start_pos = cache.seq_len;
        if start_pos + DFLASH_BLOCK_SIZE > cache.max_ctx {
            bail!("Context exceeds max_ctx during verify_block_8");
        }
        let old_ple_prev = cache.ple_prev_tokens;

        // 1. Fast async D2D backup of PLE + 30 GDN states (~0.25 ms total on GB10!)
        ws.ple_conv_backup.copy_from_raw_device(cache.ple_conv_state.as_ptr(), cache.ple_conv_state.len_bytes())?;
        let mut gdn_idx = 0usize;
        for l in &cache.layers {
            if let LayerState::Gdn { conv_state, .. } = l {
                ws.gdn_conv_backup[gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                gdn_idx += 1;
            }
        }

        // 2. Upload PLE embeddings & 8 draft token IDs
        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(DFLASH_BLOCK_SIZE);
        self.compute_ple_mixes(draft_block, &mut cache.ple_prev_tokens, &mut mixes);
        self.load_ple_embeddings(ws, &mixes)?;
        let tok_bytes = unsafe { std::slice::from_raw_parts(draft_block.as_ptr() as *const u8, DFLASH_BLOCK_SIZE * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        // 3. Execute 40-layer forward pass for all 8 tokens (capturing taps + rollback histories)
        self.execute_forward_ops(ws, cache, DFLASH_BLOCK_SIZE, start_pos, std::ptr::null(), true, true, true)?;

        // 4. Batched argmax over all 8 positions
        if !self.has_q2_fast_lm_head(ws) {
            unsafe {
                launch_argmax_batched_f32(ws.verify_logits.as_f32_ptr(), ws.verify_argmax.as_mut_i32_ptr(), DFLASH_BLOCK_SIZE as i32, VOCAB_SIZE as i32);
            }
        }
        let mut verified = [0i32; DFLASH_BLOCK_SIZE];
        let v_bytes = unsafe { std::slice::from_raw_parts_mut(verified.as_mut_ptr() as *mut u8, DFLASH_BLOCK_SIZE * 4) };
        ws.verify_argmax.copy_to_host(v_bytes)?;
        cache.seq_len += DFLASH_BLOCK_SIZE;
        Ok((verified, old_ple_prev))
    }

    fn prepare_stoch_ctl(
        &self,
        ws: &mut Workspace,
        temperature: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
        k_blk: usize,
    ) -> Result<bool> {
        let seed: u64 = rand::random::<u64>();
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(&temperature.to_le_bytes());
        buf[4..8].copy_from_slice(&top_p.to_le_bytes());
        buf[8..12].copy_from_slice(&presence_penalty.to_le_bytes());
        buf[12..16].copy_from_slice(&(k_blk as i32).to_le_bytes());
        buf[16..24].copy_from_slice(&seed.to_le_bytes());
        ws.stoch_ctl.copy_from_host_async(&buf)?;

        let need_mask = presence_penalty.abs() > 1e-6;
        if need_mask {
            let words = VOCAB_SIZE / 32 + 1;
            ws.stoch_seen_host.clear();
            ws.stoch_seen_host.resize(words, 0u32);
            if let Some(s) = seen {
                for &t in s.iter() {
                    if t >= 0 && (t as usize) < VOCAB_SIZE {
                        let ti = t as usize;
                        ws.stoch_seen_host[ti >> 5] |= 1u32 << (ti & 31);
                    }
                }
            }
            let mb = unsafe { std::slice::from_raw_parts(ws.stoch_seen_host.as_ptr() as *const u8, words * 4) };
            ws.stoch_seen_mask.copy_from_host_async(mb)?;
        }
        Ok(need_mask)
    }

    fn stoch_ops_graph_safe(
        &self,
        ws: &Workspace,
        cache: &SessionCache,
        k_blk: usize,
        record_taps: bool,
        need_mask: bool,
    ) -> Result<()> {
        ws.ple_conv_backup.copy_from_raw_device(cache.ple_conv_state.as_ptr(), cache.ple_conv_state.len_bytes())?;
        let mut gdn_idx = 0usize;
        for l in &cache.layers {
            if let LayerState::Gdn { conv_state, .. } = l {
                ws.gdn_conv_backup[gdn_idx].copy_from_raw_device(conv_state.as_ptr(), conv_state.len_bytes())?;
                gdn_idx += 1;
            }
        }
        self.execute_forward_ops(ws, cache, k_blk, 0, ws.d_pos.as_i32_ptr(), true, record_taps, true)?;
        if !self.has_q2_fast_lm_head(ws) {
            unsafe {
                launch_topk20_batched_f32(
                    ws.verify_logits.as_f32_ptr(),
                    ws.topk20_ids_dev.as_mut_i32_ptr(),
                    ws.topk20_vals_dev.as_mut_f32_ptr(),
                    k_blk as i32,
                    VOCAB_SIZE as i32,
                );
            }
        }
        let seed_ptr = unsafe { ws.stoch_ctl.as_ptr().add(16) as *const u64 };
        let mask_ptr = if need_mask { ws.stoch_seen_mask.as_ptr() as *const u32 } else { std::ptr::null() };
        unsafe {
            launch_tortoise_stoch_verify(
                ws.topk20_ids_dev.as_i32_ptr(),
                ws.topk20_vals_dev.as_f32_ptr(),
                ws.token_ids.as_i32_ptr(),
                ws.stoch_ctl.as_f32_ptr(),
                seed_ptr,
                mask_ptr,
                k_blk as i32,
                ws.stoch_out.as_mut_i32_ptr(),
            );
        }
        // Roll back GPU states to `keep = k + 1` tokens directly inside the stream/graph.
        // Rollback kernels early-exit when `keep >= k_blk` (full acceptance leaves forward states untouched).
        let d_na = unsafe { ws.stoch_out.as_i32_ptr().add(2) };
        let hc_dim = self.config.hc_dim();
        unsafe {
            launch_dilated_conv1d_rollback_bf16(
                ws.ple_conv_in_hist.as_ptr(), ws.ple_conv_backup.as_ptr(), cache.ple_conv_state.as_mut_ptr(),
                d_na, k_blk as i32, hc_dim as i32, 4, 3,
            );
            self.launch_gdn_rollback_device_keep(ws, cache, d_na, k_blk as i32);
        }
        Ok(())
    }

    unsafe fn launch_gdn_rollback_device_keep(
        &self,
        ws: &Workspace,
        cache: &SessionCache,
        d_na: *const i32,
        blk_sz: i32,
    ) {
        let gdn_qkv_dim = self.config.gdn_qkv_dim();
        let gdn_k_heads = self.config.gdn_k_heads;
        let gdn_v_heads = self.config.gdn_v_heads;
        let mut gdn_idx = 0usize;
        for l in 0..self.config.num_layers {
            if let AttnBlockWeights::Gdn(gdn) = &self.layers[l].attn {
                if let LayerState::Gdn { conv_state, ssm_state } = &cache.layers[l] {
                    launch_causal_conv1d_rollback_bf16(
                        ws.gdn_qkv_in_hist[gdn_idx].as_ptr(), ws.gdn_conv_backup[gdn_idx].as_ptr(), conv_state.as_mut_ptr(),
                        d_na, blk_sz, gdn_qkv_dim as i32,
                    );
                    launch_gdn_recurrent_bf16_rollback(
                        ws.gdn_qkv_conv_hist[gdn_idx].as_ptr(),
                        ws.gdn_a_hist[gdn_idx].as_ptr(),
                        ws.gdn_b_hist[gdn_idx].as_ptr(),
                        gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                        ws.gdn_ssm_backup[gdn_idx].as_ptr(), ssm_state.as_mut_ptr(),
                        d_na, blk_sz, gdn_k_heads as i32, gdn_v_heads as i32,
                    );
                }
                gdn_idx += 1;
            }
        }
    }

    /// Stochastic K-token speculative verification with fused CUDA Graph + on-device sampling & rollback.
    /// Also restores cache states on GPU to `keep = k + 1` committed tokens and updates `cache.seq_len` and
    /// `cache.ple_prev_tokens` accordingly. Callers only need to invoke `rollback_verify_k` when EOS/max-token
    /// truncation makes their `rollback_keep` smaller than `k + 1`.
    pub fn verify_block_k_stochastic(
        &self,
        ws: &mut Workspace,
        cache: &mut SessionCache,
        draft_block: &[i32],
        temperature: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
        record_taps: bool,
        graph_slot: Option<usize>,
    ) -> Result<(usize, i32, [i32; 2])> {
        let k_blk = draft_block.len();
        if k_blk == 0 || k_blk > MAX_VERIFY_K {
            bail!("Invalid verify_block_k_stochastic size {}", k_blk);
        }
        let start_pos = cache.seq_len;
        if start_pos + k_blk > cache.max_ctx {
            bail!("Context exceeds max_ctx during verify_block_k_stochastic");
        }
        let old_ple_prev = cache.ple_prev_tokens;

        let need_mask = self.prepare_stoch_ctl(ws, temperature, top_p, presence_penalty, seen, k_blk)?;
        let pos_i32 = start_pos as i32;
        ws.d_pos.copy_from_host_async(&pos_i32.to_le_bytes())?;

        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(k_blk);
        self.compute_ple_mixes(draft_block, &mut cache.ple_prev_tokens, &mut mixes);
        self.load_ple_embeddings(ws, &mixes)?;
        let tok_bytes = unsafe { std::slice::from_raw_parts(draft_block.as_ptr() as *const u8, k_blk * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;

        static USE_STOCH_GRAPH: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("TORTOISE_STOCH_VERIFY_GRAPH").as_deref() != Ok("0")
        });
        let use_graph = *USE_STOCH_GRAPH && !self.uses_ssd_experts() && cache.rope_delta == 0;
        let mut graph_ran = false;
        let stoch_key = k_blk * 2 + (record_taps as usize);
        if use_graph {
            if let Some(slot_idx) = graph_slot.filter(|&s| s < ws.verify_stoch_graphs.len()) {
                if ws.verify_stoch_graphs[slot_idx][stoch_key].is_none() {
                    sync()?;
                    CudaGraphExec::begin_capture()?;
                    let res = self.stoch_ops_graph_safe(ws, cache, k_blk, record_taps, need_mask);
                    match CudaGraphExec::end_capture() {
                        Ok(graph) => {
                            if res.is_ok() {
                                ws.verify_stoch_graphs[slot_idx][stoch_key] = Some(graph);
                            }
                        }
                        Err(e) => {
                            tracing::warn!("stochastic verify graph capture failed ({}), falling back to eager", e);
                        }
                    }
                    res?;
                }
                if let Some(g) = ws.verify_stoch_graphs[slot_idx][stoch_key].as_ref() {
                    g.launch()?;
                    graph_ran = true;
                }
            }
        }
        if !graph_ran {
            self.stoch_ops_graph_safe(ws, cache, k_blk, record_taps, need_mask)?;
        }

        let mut out_i32 = [0i32; 4];
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_i32.as_mut_ptr() as *mut u8, 16) };
        ws.stoch_out.copy_to_host(out_bytes)?;
        let k = (out_i32[0].max(0) as usize).min(k_blk.saturating_sub(1));
        let bonus = out_i32[1];
        let keep = (k + 1).min(k_blk);

        let mut hist = Vec::with_capacity(2 + keep);
        hist.push(old_ple_prev[0]);
        hist.push(old_ple_prev[1]);
        hist.extend_from_slice(&draft_block[..keep]);
        cache.ple_prev_tokens = [hist[hist.len() - 2], hist[hist.len() - 1]];
        cache.seq_len = start_pos + keep;

        Ok((k, bonus, old_ple_prev))
    }

    /// Exact sub-millisecond rollback of PLE + 30 GDN states to `start_pos + n_accept` (zero MoE/attention recompute!).
    pub fn rollback_verify(
        &self,
        ws: &Workspace,
        cache: &mut SessionCache,
        start_pos: usize,
        old_ple_prev: [i32; 2],
        draft_block: &[i32; DFLASH_BLOCK_SIZE],
        n_accept: usize,
    ) -> Result<()> {
        if n_accept >= DFLASH_BLOCK_SIZE {
            return Ok(());
        }
        // Restore exact ple_prev_tokens for [old_ple_prev, draft_block[0..n_accept]]
        let mut hist = Vec::with_capacity(2 + n_accept);
        hist.push(old_ple_prev[0]);
        hist.push(old_ple_prev[1]);
        hist.extend_from_slice(&draft_block[..n_accept]);
        cache.ple_prev_tokens = [hist[hist.len() - 2], hist[hist.len() - 1]];

        // Restore PLE conv state & replay ONLY n_accept tokens through dilated conv1d
        cache.ple_conv_state.copy_from_raw_device(ws.ple_conv_backup.as_ptr(), ws.ple_conv_backup.len_bytes())?;
        unsafe {
            launch_dilated_conv1d_silu_bf16(
                ws.ple_conv_in_hist.as_ptr(), self.ple.conv1d_w.as_ptr(), cache.ple_conv_state.as_mut_ptr(),
                ws.ple_conv_out.as_mut_ptr(), n_accept as i32, HC_DIM as i32, 4, 3,
            );
        }

        // Restore 30 GDN conv+SSM states & replay ONLY n_accept tokens using saved histories (~0.35 ms total!)
        let mut gdn_idx = 0usize;
        for l in 0..self.config.num_layers {
            if let (AttnBlockWeights::Gdn(gdn), LayerState::Gdn { conv_state, ssm_state }) = (&self.layers[l].attn, &cache.layers[l]) {
                conv_state.copy_from_raw_device(ws.gdn_conv_backup[gdn_idx].as_ptr(), conv_state.len_bytes())?;
                unsafe {
                    launch_causal_conv1d_silu_bf16(
                        ws.gdn_qkv_in_hist[gdn_idx].as_ptr(), gdn.conv1d_w.as_ptr(),
                        conv_state.as_mut_ptr(), ws.qkv_conv.as_mut_ptr(), n_accept as i32, self.config.gdn_qkv_dim() as i32,
                    );
                    // Read pre-step backup directly and write replayed state to ssm_state (zero restore cudaMemcpy!)
                    launch_gdn_recurrent_bf16_io(
                        ws.gdn_qkv_conv_hist[gdn_idx].as_ptr(), ws.gdn_a_hist[gdn_idx].as_ptr(), ws.gdn_b_hist[gdn_idx].as_ptr(),
                        gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(),
                        ws.gdn_ssm_backup[gdn_idx].as_ptr(), ssm_state.as_mut_ptr(), std::ptr::null_mut(),
                        ws.gdn_out.as_mut_ptr(),
                        n_accept as i32, self.config.gdn_k_heads as i32, self.config.gdn_v_heads as i32,
                    );
                }
                gdn_idx += 1;
            }
        }
        cache.seq_len = start_pos + n_accept;
        Ok(())
    }


    pub fn sample_next_token(
        &self,
        ws: &mut Workspace,
        temperature: f32,
        top_p: f32,
        presence_penalty: f32,
        seen: Option<&std::collections::HashSet<i32>>,
    ) -> Result<i32> {
        if temperature <= 1e-5 && (presence_penalty.abs() <= 1e-6 || seen.map_or(true, |s| s.is_empty())) {
            unsafe {
                launch_argmax_f32(ws.logits.as_f32_ptr(), ws.argmax_dev.as_mut_i32_ptr(), VOCAB_SIZE as i32);
            }
            let mut buf = [0u8; 4];
            ws.argmax_dev.copy_to_host(&mut buf)?;
            return Ok(i32::from_le_bytes(buf));
        }

        unsafe {
            launch_topk20_f32(
                ws.logits.as_f32_ptr(),
                ws.topk20_ids_dev.as_mut_i32_ptr(),
                ws.topk20_vals_dev.as_mut_f32_ptr(),
                VOCAB_SIZE as i32,
            );
        }
        let need_mask = self.prepare_stoch_ctl(ws, temperature, top_p, presence_penalty, seen, 1)?;
        let seed_ptr = unsafe { ws.stoch_ctl.as_ptr().add(16) as *const u64 };
        let mask_ptr = if need_mask { ws.stoch_seen_mask.as_ptr() as *const u32 } else { std::ptr::null() };
        unsafe {
            launch_tortoise_sample_one(
                ws.topk20_ids_dev.as_i32_ptr(),
                ws.topk20_vals_dev.as_f32_ptr(),
                ws.stoch_ctl.as_f32_ptr(),
                seed_ptr,
                mask_ptr,
                ws.argmax_dev.as_mut_i32_ptr(),
            );
        }
        let mut buf = [0u8; 4];
        ws.argmax_dev.copy_to_host(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    fn execute_batch_decode_ops(&self, ws: &Workspace, b: usize) -> Result<()> {
        let bi = b as i32;
        let h = self.config.hidden_size;
        let hc_dim = self.config.hc_dim();
        let num_layers = self.config.num_layers;
        let ple_layer_idx = self.ple.layer_idx;
        let gdn_k_heads = self.config.gdn_k_heads;
        let gdn_v_heads = self.config.gdn_v_heads;
        let gdn_head_dim = self.config.gdn_key_head_dim;
        let gdn_qkv_dim = self.config.gdn_qkv_dim();
        let qsa_q_heads = self.config.qsa_q_heads;
        let qsa_head_dim = self.config.qsa_head_dim;
        let qsa_q_dim = self.config.qsa_q_dim();
        let qsa_idx_qk_dim = self.config.qsa_idx_qk_dim();
        let ptr_base = ws.batch_ptrs_dev.as_ptr() as *const u64;
        let ple_states_p = ptr_base as *const *mut c_void;

        unsafe {
            launch_embed_repeat4_bf16(ws.token_ids.as_i32_ptr(), self.embed_weight.as_ptr(), ws.hyper.as_mut_ptr(), bi, h as i32);
        }

        for l in 0..num_layers {
            let layer = &self.layers[l];
            let l_base = unsafe { ptr_base.add((1 + l * 7) * 8) };

            if l == ple_layer_idx {
                self.cublas.linear_weight_nt(bi, &self.ple.key_proj, ws.ple_emb.as_ptr(), ws.ple_key.as_mut_ptr(), false, &ws.dequant_scratch)?;
                self.cublas.linear_weight_nt(bi, &self.ple.value_proj, ws.ple_emb.as_ptr(), ws.ple_val.as_mut_ptr(), false, &ws.dequant_scratch)?;
                unsafe {
                    launch_group_rmsnorm_1pw_bf16(ws.ple_key.as_ptr(), self.ple.norm_key.as_ptr(), ws.ple_key.as_mut_ptr(), bi, hc_dim as i32, h as i32, RMS_EPS);
                    launch_group_rmsnorm_1pw_bf16(ws.hyper.as_ptr(), self.ple.norm_query.as_ptr(), ws.hyper_norm.as_mut_ptr(), bi, hc_dim as i32, h as i32, RMS_EPS);
                    launch_ple_gate_bf16(ws.ple_key.as_ptr(), ws.hyper_norm.as_ptr(), ws.ple_val.as_ptr(), ws.ple_gated.as_mut_ptr(), bi, h as i32);
                    launch_group_rmsnorm_1pw_bf16(ws.ple_gated.as_ptr(), self.ple.norm_conv.as_ptr(), ws.hyper_norm.as_mut_ptr(), bi, hc_dim as i32, h as i32, RMS_EPS);
                    launch_dilated_conv1d_silu_batched_slots_bf16(
                        ws.hyper_norm.as_ptr(), self.ple.conv1d_w.as_ptr(), ple_states_p,
                        ws.ple_conv_out.as_mut_ptr(), bi, hc_dim as i32, 4, 3,
                    );
                    launch_add_bf16_inplace(ws.hyper.as_mut_ptr(), ws.ple_gated.as_ptr(), (b * hc_dim) as i32);
                    launch_add_bf16_inplace(ws.hyper.as_mut_ptr(), ws.ple_conv_out.as_ptr(), (b * hc_dim) as i32);
                }
            }

            self.run_hc_pre(ws, &layer.attn_hc, b)?;

            match &layer.attn {
                AttnBlockWeights::Gdn(gdn) => {
                    let conv_p = l_base as *const *mut c_void;
                    let ssm_p = unsafe { l_base.add(8) } as *const *mut c_void;
                    self.cublas.linear_weight_nt(bi, &gdn.in_proj_qkv, ws.block_in.as_ptr(), ws.qkv_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    self.cublas.linear_weight_nt(bi, &gdn.in_proj_z, ws.block_in.as_ptr(), ws.z_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    self.cublas.linear_bf16_nt(bi, gdn_v_heads as i32, h as i32, ws.block_in.as_ptr(), gdn.in_proj_a.as_ptr(), ws.a_buf.as_mut_ptr(), false)?;
                    self.cublas.linear_bf16_nt(bi, gdn_v_heads as i32, h as i32, ws.block_in.as_ptr(), gdn.in_proj_b.as_ptr(), ws.b_buf.as_mut_ptr(), false)?;
                    unsafe {
                        launch_causal_conv1d_silu_batched_slots_bf16(ws.qkv_buf.as_ptr(), gdn.conv1d_w.as_ptr(), conv_p, ws.qkv_conv.as_mut_ptr(), bi, gdn_qkv_dim as i32);
                        launch_gdn_recurrent_batched_slots_bf16(
                            ws.qkv_conv.as_ptr(), ws.a_buf.as_ptr(), ws.b_buf.as_ptr(),
                            gdn.a_log.as_ptr(), gdn.dt_bias.as_ptr(), ssm_p, ws.gdn_out.as_mut_ptr(),
                            bi, gdn_k_heads as i32, gdn_v_heads as i32,
                        );
                        launch_rmsnorm_gated_sigmoid_bf16(
                            ws.gdn_out.as_ptr(), ws.z_buf.as_ptr(), gdn.norm_w.as_ptr(), ws.gdn_normed.as_mut_ptr(),
                            bi, gdn_v_heads as i32, gdn_head_dim as i32, RMS_EPS,
                        );
                    }
                    self.cublas.linear_weight_nt(bi, &gdn.out_proj, ws.gdn_normed.as_ptr(), ws.block_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                }
                AttnBlockWeights::Qsa(qsa) => {
                    let kc_p = l_base as *const *mut c_void;
                    let vc_p = unsafe { l_base.add(8) } as *const *mut c_void;
                    let ks_p = unsafe { l_base.add(16) } as *const *mut f32;
                    let vs_p = unsafe { l_base.add(24) } as *const *mut f32;
                    let idx_kc_p = unsafe { l_base.add(32) } as *const *mut c_void;
                    let idx_ks_p = unsafe { l_base.add(40) } as *const *mut f32;
                    let idx_pk_p = unsafe { l_base.add(48) } as *const *mut c_void;
                    self.cublas.linear_weight_nt(bi, &qsa.q_proj, ws.block_in.as_ptr(), ws.qkv_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    self.cublas.linear_weight_nt(bi, &qsa.k_proj, ws.block_in.as_ptr(), ws.k_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    self.cublas.linear_weight_nt(bi, &qsa.v_proj, ws.block_in.as_ptr(), ws.v_buf.as_mut_ptr(), false, &ws.dequant_scratch)?;
                    self.cublas.linear_bf16_nt(bi, qsa_idx_qk_dim as i32, h as i32, ws.block_in.as_ptr(), qsa.idx_qk_proj.as_ptr(), ws.idx_qk_buf.as_mut_ptr(), false)?;
                    let dense_qsa = std::env::var_os("TORTOISE_DENSE_QSA").is_some();
                    let kv_q4 = kv_q4_enabled();
                    unsafe {
                        launch_qsa_split_q_gate_bf16(ws.qkv_buf.as_ptr(), ws.z_buf.as_mut_ptr(), ws.gdn_out.as_mut_ptr(), bi, qsa_q_heads as i32, qsa_head_dim as i32);
                        if kv_q4 {
                            launch_qsa_qk_norm_rope_cache_batched_slots_q4(
                                ws.z_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                                qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                kc_p, vc_p, ks_p, vs_p, bi, qsa_q_heads as i32, ws.d_batch_pos.as_i32_ptr(), RMS_EPS, ROPE_THETA,
                            );
                        } else {
                            launch_qsa_qk_norm_rope_cache_batched_slots_fp8(
                                ws.z_buf.as_mut_ptr(), ws.k_buf.as_ptr(), ws.v_buf.as_ptr(),
                                qsa.q_norm.as_ptr(), qsa.k_norm.as_ptr(),
                                kc_p, vc_p, ks_p, vs_p, bi, qsa_q_heads as i32, ws.d_batch_pos.as_i32_ptr(), RMS_EPS, ROPE_THETA,
                            );
                        }
                        launch_qsa_idx_q_norm_rope_and_k_compress_batched_slots_fp8(
                            ws.idx_qk_buf.as_ptr(), qsa.idx_q_norm.as_ptr(), qsa.idx_k_norm.as_ptr(),
                            ws.idx_q_buf.as_mut_ptr(), idx_pk_p, idx_kc_p, idx_ks_p,
                            bi, ws.d_batch_pos.as_i32_ptr(), RMS_EPS, ROPE_THETA,
                        );
                        if dense_qsa {
                            if kv_q4 {
                                launch_qsa_attention_batched_slots_q4(
                                    ws.z_buf.as_ptr(), kc_p, vc_p, ks_p, vs_p,
                                    ws.gdn_normed.as_mut_ptr(), bi, qsa_q_heads as i32, ws.d_batch_pos.as_i32_ptr(),
                                );
                            } else {
                                launch_qsa_attention_batched_slots_fp8(
                                    ws.z_buf.as_ptr(), kc_p, vc_p, ks_p, vs_p,
                                    ws.gdn_normed.as_mut_ptr(), bi, qsa_q_heads as i32, ws.d_batch_pos.as_i32_ptr(),
                                );
                            }
                        } else if kv_q4 {
                            launch_qsa_attention_sparse_batched_slots_q4(
                                ws.z_buf.as_ptr(), ws.idx_q_buf.as_ptr(),
                                kc_p, vc_p, ks_p, vs_p, idx_kc_p, idx_ks_p,
                                ws.idx_scores.as_mut_f32_ptr(), ws.idx_top_blocks.as_mut_i32_ptr(), ws.idx_max_blocks as i32,
                                ws.gdn_normed.as_mut_ptr(), bi, qsa_q_heads as i32, ws.d_batch_pos.as_i32_ptr(),
                            );
                        } else {
                            launch_qsa_attention_sparse_batched_slots_fp8(
                                ws.z_buf.as_ptr(), ws.idx_q_buf.as_ptr(),
                                kc_p, vc_p, ks_p, vs_p, idx_kc_p, idx_ks_p,
                                ws.idx_scores.as_mut_f32_ptr(), ws.idx_top_blocks.as_mut_i32_ptr(), ws.idx_max_blocks as i32,
                                ws.gdn_normed.as_mut_ptr(), bi, qsa_q_heads as i32, ws.d_batch_pos.as_i32_ptr(),
                            );
                        }
                        launch_sigmoid_gate_mul_bf16(ws.gdn_normed.as_mut_ptr(), ws.gdn_out.as_ptr(), (b * qsa_q_dim) as i32);
                    }
                    self.cublas.linear_weight_nt(bi, &qsa.o_proj, ws.gdn_normed.as_ptr(), ws.block_out.as_mut_ptr(), false, &ws.dequant_scratch)?;
                }
            }

            unsafe {
                launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), bi, h as i32);
            }
            self.run_hc_pre(ws, &layer.mlp_hc, b)?;
            self.run_moe(ws, layer, b, std::ptr::null())?;
            unsafe {
                launch_hc_inject_bf16(ws.hyper.as_mut_ptr(), ws.block_out.as_ptr(), ws.hc_inj_pre.as_ptr(), bi, h as i32);
            }
        }

        self.run_hc_pre(ws, &self.final_hc_mixer, b)?;
        if self.has_q2_fast_lm_head(ws) {
            self.cublas.linear_lmhead_topk20_nt(
                bi,
                &self.lm_head,
                ws.block_in.as_ptr(),
                ws.topk20_ids_dev.as_mut_i32_ptr(),
                ws.topk20_vals_dev.as_mut_f32_ptr(),
                ws.verify_argmax.as_mut_i32_ptr(),
                ws.verify_logits.as_mut_ptr(),
                &ws.dequant_scratch,
            )?;
        } else {
            self.cublas.linear_weight_nt(bi, &self.lm_head, ws.block_in.as_ptr(), ws.verify_logits.as_mut_ptr(), true, &ws.dequant_scratch)?;
        }
        Ok(())
    }

    /// True Continuous Batching decode step for `B` parallel coding agents (`1 <= B <= 8`), CUDA-Graphed per `B`!
    pub fn decode_batch_slots(
        &self,
        ws: &mut Workspace,
        caches: &mut [&mut SessionCache],
        tokens: &[i32],
    ) -> Result<()> {
        let b = tokens.len();
        debug_assert!((1..=8).contains(&b));
        if caches.iter().any(|c| c.rope_delta != 0) {
            let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(b);
            for i in 0..b {
                if caches[i].seq_len + 1 > caches[i].max_ctx {
                    bail!("Slot {} exceeds max_ctx {}", i, caches[i].max_ctx);
                }
                self.compute_ple_mixes(&[tokens[i]], &mut caches[i].ple_prev_tokens, &mut mixes);
            }
            self.load_ple_embeddings(ws, &mixes)?;
            let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, b * 4) };
            ws.token_ids.copy_from_host_async(tok_bytes)?;
            let mut segs: Vec<PrefillSeg> = Vec::with_capacity(b);
            let mut seg_idx: Vec<usize> = Vec::with_capacity(b);
            for i in 0..b {
                segs.push(PrefillSeg {
                    cache: &*caches[i],
                    row: i,
                    len: 1,
                    start_pos: caches[i].seq_len,
                    d_pos: std::ptr::null(),
                    d_row: std::ptr::null(),
                    d_len: std::ptr::null(),
                    d_mrope_pos: std::ptr::null(),
                });
                seg_idx.push(i);
            }
            self.execute_forward_ops_segs_ex(ws, &segs, b, false, Some(&seg_idx), false, false, std::ptr::null(), None)?;
            if self.has_q2_fast_lm_head(ws) {
                self.cublas.linear_lmhead_topk20_nt(
                    b as i32,
                    &self.lm_head,
                    ws.moe_gather.as_ptr(),
                    ws.topk20_ids_dev.as_mut_i32_ptr(),
                    ws.topk20_vals_dev.as_mut_f32_ptr(),
                    ws.verify_argmax.as_mut_i32_ptr(),
                    ws.verify_logits.as_mut_ptr(),
                    &ws.dequant_scratch,
                )?;
            }
            for c in caches.iter_mut() {
                c.seq_len += 1;
            }
            return Ok(());
        }
        let h = self.config.hidden_size;
        let num_layers = self.config.num_layers;

        // 1. Compute per-agent PLE embeddings & upload tokens + positions
        let mut mixes: Vec<(i64, i64)> = Vec::with_capacity(b);
        let mut positions = [0i32; 8];
        for i in 0..b {
            if caches[i].seq_len + 1 > caches[i].max_ctx {
                bail!("Slot {} exceeds max_ctx {}", i, caches[i].max_ctx);
            }
            positions[i] = caches[i].seq_len as i32;
            self.compute_ple_mixes(&[tokens[i]], &mut caches[i].ple_prev_tokens, &mut mixes);
        }
        self.load_ple_embeddings(ws, &mixes)?;
        let tok_bytes = unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, b * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(positions.as_ptr() as *const u8, b * 4) };
        ws.token_ids.copy_from_host_async(tok_bytes)?;
        ws.d_batch_pos.copy_from_host_async(pos_bytes)?;

        // 2. Pack per-slot device pointers
        let mut ptrs = vec![0u64; (1 + num_layers * 7) * 8];
        for i in 0..b {
            ptrs[i] = caches[i].ple_conv_state.as_ptr() as u64;
        }
        for l in 0..num_layers {
            let base = (1 + l * 7) * 8;
            for i in 0..b {
                match &caches[i].layers[l] {
                    LayerState::Gdn { conv_state, ssm_state } => {
                        ptrs[base + 0 * 8 + i] = conv_state.as_ptr() as u64;
                        ptrs[base + 1 * 8 + i] = ssm_state.as_ptr() as u64;
                    }
                    LayerState::Qsa { k_cache, v_cache, k_scale, v_scale, idx_k_cache, idx_k_scale, idx_pending_k } => {
                        ptrs[base + 0 * 8 + i] = k_cache.as_ptr() as u64;
                        ptrs[base + 1 * 8 + i] = v_cache.as_ptr() as u64;
                        ptrs[base + 2 * 8 + i] = k_scale.as_ptr() as u64;
                        ptrs[base + 3 * 8 + i] = v_scale.as_ptr() as u64;
                        ptrs[base + 4 * 8 + i] = idx_k_cache.as_ptr() as u64;
                        ptrs[base + 5 * 8 + i] = idx_k_scale.as_ptr() as u64;
                        ptrs[base + 6 * 8 + i] = idx_pending_k.as_ptr() as u64;
                    }
                }
            }
        }
        let ptr_bytes = unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * 8) };
        ws.batch_ptrs_dev.copy_from_host_async(ptr_bytes)?;

        // 3. Persistent CUDA Graph per batch size B (bypassed in SSD-tiered MoE mode since host-driven cache misses cannot be captured)
        if self.uses_ssd_experts() || caches.iter().any(|c| c.rope_delta != 0) {
            self.execute_batch_decode_ops(ws, b)?;
        } else {
            if ws.batch_decode_graphs[b].is_none() {
                sync()?;
                CudaGraphExec::begin_capture()?;
                let res = self.execute_batch_decode_ops(ws, b);
                let graph = CudaGraphExec::end_capture()?;
                res?;
                ws.batch_decode_graphs[b] = Some(graph);
                info!("Captured persistent {}-layer {} batched decode CUDA Graph (B={})!", self.config.num_layers, self.config.model_type, b);
            }
            ws.batch_decode_graphs[b].as_ref().unwrap().launch()?;
        }

        for i in 0..b {
            caches[i].seq_len += 1;
        }
        Ok(())
    }

    pub fn sample_batch_greedy(&self, ws: &Workspace, b: usize) -> Result<Vec<i32>> {
        if !self.has_q2_fast_lm_head(ws) {
            unsafe {
                launch_argmax_batched_f32(ws.verify_logits.as_f32_ptr(), ws.verify_argmax.as_mut_i32_ptr(), b as i32, VOCAB_SIZE as i32);
            }
        }
        let mut out = vec![0i32; b];
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, b * 4) };
        ws.verify_argmax.copy_to_host(bytes)?;
        Ok(out)
    }

    pub fn sample_batch_topk20(
        &self,
        ws: &Workspace,
        temps: &[f32],
        top_ps: &[f32],
        presence_penalties: &[f32],
        seen_tokens: &[&std::collections::HashSet<i32>],
    ) -> Result<Vec<i32>> {
        let b = temps.len();
        if !self.has_q2_fast_lm_head(ws) {
            unsafe {
                launch_topk20_batched_f32(
                    ws.verify_logits.as_f32_ptr(),
                    ws.topk20_ids_dev.as_mut_i32_ptr(),
                    ws.topk20_vals_dev.as_mut_f32_ptr(),
                    b as i32,
                    VOCAB_SIZE as i32,
                );
            }
        }
        let mut ids = vec![0i32; b * 20];
        let mut vals = vec![0.0f32; b * 20];
        let ids_b = unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, b * 20 * 4) };
        let vals_b = unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, b * 20 * 4) };
        ws.topk20_ids_dev.copy_to_host(ids_b)?;
        ws.topk20_vals_dev.copy_to_host(vals_b)?;

        let mut rng = rand::thread_rng();
        let mut out = Vec::with_capacity(b);
        for row in 0..b {
            let (r_ids, probs, cut) = Self::build_topk20_dist(
                &ids[row * 20..(row + 1) * 20],
                &vals[row * 20..(row + 1) * 20],
                temps[row],
                top_ps[row],
                presence_penalties[row],
                Some(seen_tokens[row]),
                &[],
            );
            if temps[row] <= 1e-5 {
                out.push(r_ids[0]);
                continue;
            }
            let mut r: f32 = rng.gen::<f32>();
            let mut picked = r_ids[0];
            for i in 0..cut {
                r -= probs[i];
                if r <= 0.0 {
                    picked = r_ids[i];
                    break;
                }
            }
            out.push(picked);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn seq_ids() -> [i32; 20] {
        let mut ids = [0i32; 20];
        for i in 0..20 {
            ids[i] = 100 + i as i32;
        }
        ids
    }

    #[test]
    fn build_topk20_dist_greedy_picks_argmax_from_unsorted() {
        let mut ids = seq_ids();
        let mut vals = [-10.0f32; 20];
        vals[7] = 5.5;
        ids[7] = 42;
        vals[12] = 3.0;
        ids[12] = 99;

        let (r_ids, probs, cut) = Qwen4Model::build_topk20_dist(&ids, &vals, 0.0, 0.95, 0.0, None, &[]);
        assert_eq!(cut, 1);
        assert_eq!(r_ids[0], 42);
        assert_eq!(r_ids[1], 99);
        assert_eq!(probs[0], 1.0);
        assert!(probs[1..].iter().all(|&p| p == 0.0));

        // Near-zero temperature (<= 1e-5) is also greedy
        let (r_ids2, probs2, cut2) = Qwen4Model::build_topk20_dist(&ids, &vals, 1e-6, 0.5, 0.0, None, &[]);
        assert_eq!(cut2, 1);
        assert_eq!(r_ids2[0], 42);
        assert_eq!(probs2[0], 1.0);
    }

    #[test]
    fn build_topk20_dist_softmax_and_top_p_cutoff() {
        let ids = seq_ids();
        let mut vals = [-100.0f32; 20];
        // Three equal top logits -> each has prob 1/3 (~0.3333)
        vals[0] = 2.0;
        vals[1] = 2.0;
        vals[2] = 2.0;

        // top_p = 0.6 -> first two sum to 0.6667 >= 0.6 -> cut = 2, renormalized to 0.5 each
        let (_, probs, cut) = Qwen4Model::build_topk20_dist(&ids, &vals, 1.0, 0.6, 0.0, None, &[]);
        assert_eq!(cut, 2);
        assert!((probs[0] - 0.5).abs() < 1e-5);
        assert!((probs[1] - 0.5).abs() < 1e-5);
        assert_eq!(probs[2], 0.0);

        // top_p = 0.95 -> all three needed (sum ~ 1.0) -> cut = 3, each ~ 1/3
        let (_, probs3, cut3) = Qwen4Model::build_topk20_dist(&ids, &vals, 1.0, 0.95, 0.0, None, &[]);
        assert_eq!(cut3, 3);
        let sum: f32 = probs3[..cut3].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for i in 0..3 {
            assert!((probs3[i] - 1.0 / 3.0).abs() < 1e-5);
        }
    }

    #[test]
    fn build_topk20_dist_temperature_controls_sharpness() {
        let ids = seq_ids();
        let mut vals = [-50.0f32; 20];
        vals[0] = 3.0;
        vals[1] = 2.0;

        let (_, p_low, _) = Qwen4Model::build_topk20_dist(&ids, &vals, 0.25, 1.0, 0.0, None, &[]);
        let (_, p_mid, _) = Qwen4Model::build_topk20_dist(&ids, &vals, 1.0, 1.0, 0.0, None, &[]);
        let (_, p_high, _) = Qwen4Model::build_topk20_dist(&ids, &vals, 2.0, 1.0, 0.0, None, &[]);

        assert!(p_low[0] > p_mid[0]);
        assert!(p_mid[0] > p_high[0]);
        assert!(p_high[0] > 0.5);
    }

    #[test]
    fn build_topk20_dist_presence_penalty_reorders_seen_tokens() {
        let ids = seq_ids();
        let mut vals = [-50.0f32; 20];
        vals[0] = 5.0; // id 100
        vals[1] = 4.5; // id 101
        vals[2] = 4.2; // id 102

        let mut seen = HashSet::new();
        seen.insert(100);
        let extra = [101];

        // Penalty 1.0 lowers id 100 to 4.0 and id 101 to 3.5 -> id 102 (4.2) becomes top-1
        let (r_ids, probs, cut) =
            Qwen4Model::build_topk20_dist(&ids, &vals, 0.0, 0.95, 1.0, Some(&seen), &extra);
        assert_eq!(cut, 1);
        assert_eq!(r_ids[0], 102);
        assert_eq!(r_ids[1], 100);
        assert_eq!(r_ids[2], 101);
        assert_eq!(probs[0], 1.0);
    }

    #[test]
    fn build_topk20_dist_handles_non_finite_and_extreme_logits() {
        let ids = seq_ids();
        let mut vals = [f32::NAN; 20];
        vals[3] = 1.0;
        vals[4] = 0.0;
        vals[5] = f32::NEG_INFINITY;

        let (r_ids, probs, cut) = Qwen4Model::build_topk20_dist(&ids, &vals, 0.7, 1.0, 0.0, None, &[]);
        assert_eq!(r_ids[0], ids[3]);
        assert_eq!(r_ids[1], ids[4]);
        assert!(cut >= 2);
        assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
        let sum: f32 = probs[..cut].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // All NaN -> falls back cleanly to single valid probability 1.0 without NaN
        let all_nan = [f32::NAN; 20];
        let (_, probs_nan, cut_nan) = Qwen4Model::build_topk20_dist(&ids, &all_nan, 0.7, 0.95, 0.0, None, &[]);
        assert_eq!(cut_nan, 1);
        assert_eq!(probs_nan[0], 1.0);
        assert!(probs_nan.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn test_tortoise_stoch_verify_kernel_greedy_and_penalty() {
        let _ = crate::cuda::init_device(0);
        let k_blk = 8usize;
        // Draft [anchor=50, 11, 12, 13, 14, 15, 16, 17]
        let draft = [50i32, 11, 12, 13, 14, 15, 16, 17];
        let mut ids = vec![0i32; k_blk * 20];
        let mut vals = vec![0.0f32; k_blk * 20];
        for r in 0..k_blk {
            for j in 0..20 {
                ids[r * 20 + j] = 1000 + r as i32 * 100 + j as i32;
                vals[r * 20 + j] = 10.0 - j as f32;
            }
            // Rows 0,1,2: argmax matches draft[1..4] (11,12,13) -> 3 drafts accepted.
            // Row 3: argmax != draft[4] (14) -> bonus from row 3 top1.
            if r < 3 {
                ids[r * 20] = draft[r + 1];
            }
        }
        let d_ids = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) }).unwrap();
        let d_vals = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) }).unwrap();
        let d_draft = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(draft.as_ptr() as *const u8, draft.len() * 4) }).unwrap();
        let cfg = [0.0f32, 1.0, 0.0];
        let d_cfg = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(cfg.as_ptr() as *const u8, 12) }).unwrap();
        let seed: u64 = 12345;
        let d_seed = DeviceBuf::from_bytes(&seed.to_le_bytes()).unwrap();
        let d_out = DeviceBuf::alloc(16).unwrap();
        unsafe {
            launch_tortoise_stoch_verify(d_ids.as_i32_ptr(), d_vals.as_f32_ptr(), d_draft.as_i32_ptr(), d_cfg.as_f32_ptr(), d_seed.as_ptr() as *const u64, std::ptr::null(), k_blk as i32, d_out.as_mut_i32_ptr());
        }
        crate::cuda::sync().unwrap();
        let mut out = [0i32; 4];
        d_out.copy_to_host(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, 16) }).unwrap();
        assert_eq!(out[0], 3, "expected k=3 drafts accepted, got {:?}", out);
        assert_eq!(out[1], ids[3 * 20], "expected bonus from row 3 argmax");
        assert_eq!(out[2], 4, "keep should be k+1 = 4");

        // Presence penalty on seen token (row 0 top-1 token 11) forces rejection of 11.
        let mut mask = vec![0u32; VOCAB_SIZE / 32 + 1];
        let t_pen = draft[1] as usize;
        mask[t_pen >> 5] |= 1u32 << (t_pen & 31);
        let d_mask = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(mask.as_ptr() as *const u8, mask.len() * 4) }).unwrap();
        let cfg_pen = [0.0f32, 1.0, 100.0];
        let d_cfg_pen = DeviceBuf::from_bytes(unsafe { std::slice::from_raw_parts(cfg_pen.as_ptr() as *const u8, 12) }).unwrap();
        unsafe {
            launch_tortoise_stoch_verify(d_ids.as_i32_ptr(), d_vals.as_f32_ptr(), d_draft.as_i32_ptr(), d_cfg_pen.as_f32_ptr(), d_seed.as_ptr() as *const u64, d_mask.as_ptr() as *const u32, k_blk as i32, d_out.as_mut_i32_ptr());
        }
        crate::cuda::sync().unwrap();
        d_out.copy_to_host(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, 16) }).unwrap();
        assert_eq!(out[0], 0, "seen penalized draft must not be accepted");
        assert_ne!(out[1], draft[1], "bonus must not be the penalized token");
    }
}
