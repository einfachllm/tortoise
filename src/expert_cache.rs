use anyhow::{bail, Context, Result};
use rustc_hash::FxHashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use crate::config::{ExpertByteLayout, ModelConfig};
use crate::cuda::{launch_swizzle_fp8_scales, DeviceBuf};
use crate::safetensors::ShardedSafeTensors;

/// How MoE routed experts are stored in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertStorageMode {
    /// All routed experts live permanently in GPU / unified memory (default when VRAM fits).
    Resident,
    /// Hot experts live in a fixed-size GPU / unified-RAM slot pool; cold experts stay on NVMe SSD
    /// and are streamed on demand via positional `pread` (`FileExt::read_at`).
    SsdTiered { cache_budget_bytes: usize },
}

/// Byte slice inside a SafeTensors shard file on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSlice {
    pub shard_id: usize,
    pub offset: u64,
    pub len: usize,
}

/// On-disk location of an NVFP4 expert projection's scale factor tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleDiskLoc {
    /// Standard dense FP8 E4M3 block-16 scale tensor (`weight_scale`).
    LinearFp8(DiskSlice),
    /// Compressed Scale Factor (CSF) encoding used by ModelOpt NVFP4 checkpoints
    /// (`weight_scale.nvfp4_csf_fixed` + `weight_scale.nvfp4_csf_exceptions`).
    Csf {
        fixed: DiskSlice,
        exceptions: DiskSlice,
        rows: usize,
        cols: usize,
    },
}

/// Complete on-disk index entry for a single routed expert `(layer, expert_id)`.
#[derive(Debug, Clone, Copy)]
pub struct ExpertDiskEntry {
    pub layer: usize,
    pub expert_id: usize,
    pub gate_w: DiskSlice,
    pub gate_s: ScaleDiskLoc,
    pub up_w: DiskSlice,
    pub up_s: ScaleDiskLoc,
    pub down_w: DiskSlice,
    pub down_s: ScaleDiskLoc,
    /// Pre-read FP32 global scale factors (`weight_scale_2`), tiny (12 B/expert) so always in RAM.
    pub s2_gate: f32,
    pub s2_up: f32,
    pub s2_down: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert_id: usize,
}

/// Reusable host staging buffers populated via `pread` on a cache miss before uploading to a slot.
pub struct StagedExpertPayload {
    pub gate_up_w: Vec<u8>,
    pub gate_up_s: Vec<u8>,
    pub down_w: Vec<u8>,
    pub down_s: Vec<u8>,
    /// Temporary scratch buffer when decoding CSF scale factors on host.
    pub csf_scratch: Vec<u8>,
}

impl StagedExpertPayload {
    pub fn new(layout: ExpertByteLayout) -> Self {
        Self {
            gate_up_w: vec![0u8; layout.gate_up_w_bytes],
            gate_up_s: vec![0u8; layout.gate_up_s_bytes],
            down_w: vec![0u8; layout.down_w_bytes],
            down_s: vec![0u8; layout.down_s_bytes],
            csf_scratch: Vec::new(),
        }
    }
}

/// Sink that receives staged expert payloads into device (or host-test) slot buffers.
pub trait ExpertSlotSink {
    fn upload_slot(
        &mut self,
        slot_id: usize,
        entry: &ExpertDiskEntry,
        payload: &StagedExpertPayload,
    ) -> Result<()>;
}

/// Result of resolving one requested expert for a layer forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedExpert {
    pub expert_id: usize,
    pub slot_id: usize,
    pub was_miss: bool,
}

/// Runtime telemetry for the SSD-backed expert cache.
#[derive(Debug, Default, Clone, Copy)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub ssd_bytes_read: u64,
}

impl ExpertCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    key: Option<ExpertKey>,
    pin_count: u32,
    ref_bit: bool,
}

/// Global tiered MoE expert cache: keeps hot experts resident in a fixed-size slot pool
/// and streams cold experts from NVMe SSD via lock-free positional `pread` (`FileExt::read_at`).
pub struct SsdExpertCache<S: ExpertSlotSink> {
    layout: ExpertByteLayout,
    shard_files: Vec<File>,
    entries: FxHashMap<ExpertKey, ExpertDiskEntry>,
    slots: Vec<SlotMeta>,
    key_to_slot: FxHashMap<ExpertKey, usize>,
    clock_hand: usize,
    staging: StagedExpertPayload,
    pub sink: S,
    pub stats: ExpertCacheStats,
}

impl<S: ExpertSlotSink> SsdExpertCache<S> {
    pub fn new(
        layout: ExpertByteLayout,
        num_slots: usize,
        shard_paths: &[PathBuf],
        entries: Vec<ExpertDiskEntry>,
        sink: S,
    ) -> Result<Self> {
        if num_slots == 0 {
            bail!("SsdExpertCache requires num_slots >= 1");
        }
        let mut shard_files = Vec::with_capacity(shard_paths.len());
        for p in shard_paths {
            let f = File::open(p).with_context(|| format!("Failed to open shard {:?} for SSD expert cache", p))?;
            shard_files.push(f);
        }
        let mut entry_map = FxHashMap::default();
        entry_map.reserve(entries.len());
        for e in entries {
            entry_map.insert(
                ExpertKey {
                    layer: e.layer,
                    expert_id: e.expert_id,
                },
                e,
            );
        }
        let slots = vec![
            SlotMeta {
                key: None,
                pin_count: 0,
                ref_bit: false,
            };
            num_slots
        ];
        Ok(Self {
            layout,
            shard_files,
            entries: entry_map,
            slots,
            key_to_slot: FxHashMap::default(),
            clock_hand: 0,
            staging: StagedExpertPayload::new(layout),
            sink,
            stats: ExpertCacheStats::default(),
        })
    }

    /// Compute how many expert slots fit in `cache_budget_bytes`, clamping to at least `min_slots`.
    pub fn slots_for_budget(cfg: &ModelConfig, cache_budget_bytes: usize) -> usize {
        let slot_bytes = cfg.expert_layout().total_slot_bytes();
        let fit = cache_budget_bytes / slot_bytes;
        fit.clamp(cfg.top_k, cfg.total_routed_experts())
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn num_indexed_experts(&self) -> usize {
        self.entries.len()
    }

    /// Resolve and pin all unique `expert_ids` required for `layer` in the current forward step.
    ///
    /// - Hits are pinned first so they can never be evicted while loading misses for the same step.
    /// - Misses evict unpinned cold slots via second-chance Clock, `pread` weights from SSD, and
    ///   upload them through `self.sink`.
    /// - Caller MUST call `unpin_layer(&resolved)` once the layer's MoE kernel has completed.
    pub fn prepare_layer(&mut self, layer: usize, expert_ids: &[usize]) -> Result<Vec<ResolvedExpert>> {
        // Deduplicate while preserving deterministic order.
        let mut unique: Vec<usize> = Vec::with_capacity(expert_ids.len());
        for &eid in expert_ids {
            if !unique.contains(&eid) {
                unique.push(eid);
            }
        }
        if unique.len() > self.slots.len() {
            bail!(
                "Layer {} requested {} unique experts, exceeding SSD expert cache capacity ({} slots)",
                layer,
                unique.len(),
                self.slots.len()
            );
        }

        let mut resolved: Vec<Option<ResolvedExpert>> = vec![None; unique.len()];
        let mut misses: Vec<(usize, ExpertKey)> = Vec::new();

        // Pass 1: pin all cache hits first so they cannot be evicted during Pass 2.
        for (idx, &eid) in unique.iter().enumerate() {
            let key = ExpertKey {
                layer,
                expert_id: eid,
            };
            if let Some(&slot_id) = self.key_to_slot.get(&key) {
                let meta = &mut self.slots[slot_id];
                meta.pin_count += 1;
                meta.ref_bit = true;
                self.stats.hits += 1;
                resolved[idx] = Some(ResolvedExpert {
                    expert_id: eid,
                    slot_id,
                    was_miss: false,
                });
            } else {
                misses.push((idx, key));
            }
        }

        // Pass 2: evict unpinned cold slots and stream missing experts from SSD.
        for (idx, key) in misses {
            let entry = *self
                .entries
                .get(&key)
                .with_context(|| format!("Expert ({}, {}) missing from SSD index", key.layer, key.expert_id))?;

            let slot_id = self.select_victim_slot()?;
            if let Some(old_key) = self.slots[slot_id].key.take() {
                self.key_to_slot.remove(&old_key);
                self.stats.evictions += 1;
            }

            let bytes_read = self.read_expert_into_staging(&entry)?;
            self.stats.ssd_bytes_read += bytes_read as u64;
            self.sink.upload_slot(slot_id, &entry, &self.staging)?;

            self.slots[slot_id] = SlotMeta {
                key: Some(key),
                pin_count: 1,
                ref_bit: true,
            };
            self.key_to_slot.insert(key, slot_id);
            self.stats.misses += 1;

            resolved[idx] = Some(ResolvedExpert {
                expert_id: key.expert_id,
                slot_id,
                was_miss: true,
            });
        }

        Ok(resolved.into_iter().map(|r| r.unwrap()).collect())
    }

    /// Release pins acquired by `prepare_layer`.
    pub fn unpin_layer(&mut self, resolved: &[ResolvedExpert]) {
        for r in resolved {
            let meta = &mut self.slots[r.slot_id];
            debug_assert!(meta.pin_count > 0, "double unpin on slot {}", r.slot_id);
            meta.pin_count = meta.pin_count.saturating_sub(1);
        }
    }

    fn select_victim_slot(&mut self) -> Result<usize> {
        let n = self.slots.len();
        // Up to 2 full sweeps: first sweep clears ref_bit on unpinned slots, second sweep evicts.
        for _ in 0..(2 * n) {
            let slot_id = self.clock_hand;
            self.clock_hand = (self.clock_hand + 1) % n;
            let meta = &mut self.slots[slot_id];
            if meta.pin_count > 0 {
                continue;
            }
            if meta.key.is_none() {
                return Ok(slot_id);
            }
            if meta.ref_bit {
                meta.ref_bit = false;
            } else {
                return Ok(slot_id);
            }
        }
        bail!("All {} slots in SsdExpertCache are pinned; cannot evict", n)
    }

    fn read_slice(shard_files: &[File], slice: DiskSlice, dst: &mut [u8]) -> Result<usize> {
        if dst.len() != slice.len {
            bail!(
                "DiskSlice length mismatch: expected {} bytes, got {}",
                slice.len,
                dst.len()
            );
        }
        if slice.len == 0 {
            return Ok(0);
        }
        let file = shard_files
            .get(slice.shard_id)
            .with_context(|| format!("Invalid shard_id {}", slice.shard_id))?;
        file.read_exact_at(dst, slice.offset)
            .with_context(|| format!("pread failed on shard {} at offset {}", slice.shard_id, slice.offset))?;
        Ok(slice.len)
    }

    fn read_scale_loc(
        shard_files: &[File],
        loc: ScaleDiskLoc,
        dst: &mut [u8],
        csf_scratch: &mut Vec<u8>,
    ) -> Result<usize> {
        match loc {
            ScaleDiskLoc::LinearFp8(slice) => Self::read_slice(shard_files, slice, dst),
            ScaleDiskLoc::Csf { fixed, exceptions, rows, cols } => {
                let total = fixed
                    .len
                    .checked_add(exceptions.len)
                    .context("CSF stream size overflow")?;
                csf_scratch.resize(total, 0);
                Self::read_slice(shard_files, fixed, &mut csf_scratch[..fixed.len])?;
                Self::read_slice(shard_files, exceptions, &mut csf_scratch[fixed.len..])?;
                decode_csf_scales(
                    &csf_scratch[..fixed.len],
                    &csf_scratch[fixed.len..],
                    rows,
                    cols,
                    dst,
                )?;
                Ok(total)
            }
        }
    }

    fn read_expert_into_staging(&mut self, entry: &ExpertDiskEntry) -> Result<usize> {
        let gw = self.layout.gate_w_bytes;
        let gs = self.layout.gate_s_bytes;
        let files = &self.shard_files;
        let stg = &mut self.staging;
        let mut total = 0usize;

        total += Self::read_slice(files, entry.gate_w, &mut stg.gate_up_w[..gw])?;
        total += Self::read_slice(files, entry.up_w, &mut stg.gate_up_w[gw..2 * gw])?;
        total += Self::read_scale_loc(files, entry.gate_s, &mut stg.gate_up_s[..gs], &mut stg.csf_scratch)?;
        total += Self::read_scale_loc(files, entry.up_s, &mut stg.gate_up_s[gs..2 * gs], &mut stg.csf_scratch)?;
        total += Self::read_slice(files, entry.down_w, &mut stg.down_w)?;
        total += Self::read_scale_loc(files, entry.down_s, &mut stg.down_s, &mut stg.csf_scratch)?;
        Ok(total)
    }
}

/// Contiguous GPU slot buffers matching `Nvfp4ExpertsWeights` layout, sized for `num_slots`
/// hot experts so existing Blackwell FP4 decode & prefill MoE kernels work via slot indirection.
pub struct GpuExpertSlotBuffers {
    pub w_gate_up: DeviceBuf,
    pub s_gate_up: DeviceBuf,
    pub s_gate_up_swz: DeviceBuf,
    pub s2_gate: DeviceBuf,
    pub s2_up: DeviceBuf,
    pub w_down: DeviceBuf,
    pub s_down: DeviceBuf,
    pub s_down_swz: DeviceBuf,
    pub s2_down: DeviceBuf,
}

impl GpuExpertSlotBuffers {
    pub fn alloc(num_slots: usize, layout: ExpertByteLayout) -> Result<Self> {
        Ok(Self {
            w_gate_up: DeviceBuf::alloc(num_slots * layout.gate_up_w_bytes)?,
            s_gate_up: DeviceBuf::alloc(num_slots * layout.gate_up_s_bytes)?,
            s_gate_up_swz: DeviceBuf::alloc(num_slots * layout.gate_up_s_swz_bytes)?,
            s2_gate: DeviceBuf::alloc(num_slots * 4)?,
            s2_up: DeviceBuf::alloc(num_slots * 4)?,
            w_down: DeviceBuf::alloc(num_slots * layout.down_w_bytes)?,
            s_down: DeviceBuf::alloc(num_slots * layout.down_s_bytes)?,
            s_down_swz: DeviceBuf::alloc(num_slots * layout.down_s_swz_bytes)?,
            s2_down: DeviceBuf::alloc(num_slots * 4)?,
        })
    }
}

/// GPU-backed `ExpertSlotSink` that uploads staged NVFP4 experts into a device slot pool
/// and swizzles UE4M3 block scales on GPU for Blackwell FP4 Tensor Core prefill.
pub struct GpuExpertPoolSink {
    pub layout: ExpertByteLayout,
    pub bufs: GpuExpertSlotBuffers,
}

impl GpuExpertPoolSink {
    pub fn new(num_slots: usize, layout: ExpertByteLayout) -> Result<Self> {
        Ok(Self {
            layout,
            bufs: GpuExpertSlotBuffers::alloc(num_slots, layout)?,
        })
    }
}

impl ExpertSlotSink for GpuExpertPoolSink {
    fn upload_slot(
        &mut self,
        slot_id: usize,
        entry: &ExpertDiskEntry,
        payload: &StagedExpertPayload,
    ) -> Result<()> {
        let l = self.layout;
        unsafe {
            // 1. Copy [gate; up] weights & linear scales into slot_id
            let wgu_dst = self.bufs.w_gate_up.as_mut_u8_ptr().add(slot_id * l.gate_up_w_bytes);
            crate::cuda::memcpy_h2d_raw(wgu_dst as *mut c_void, payload.gate_up_w.as_ptr() as *const c_void, l.gate_up_w_bytes)?;

            let sgu_dst = self.bufs.s_gate_up.as_mut_u8_ptr().add(slot_id * l.gate_up_s_bytes);
            crate::cuda::memcpy_h2d_raw(sgu_dst as *mut c_void, payload.gate_up_s.as_ptr() as *const c_void, l.gate_up_s_bytes)?;

            // 2. Copy down weights & linear scales into slot_id
            let wd_dst = self.bufs.w_down.as_mut_u8_ptr().add(slot_id * l.down_w_bytes);
            crate::cuda::memcpy_h2d_raw(wd_dst as *mut c_void, payload.down_w.as_ptr() as *const c_void, l.down_w_bytes)?;

            let sd_dst = self.bufs.s_down.as_mut_u8_ptr().add(slot_id * l.down_s_bytes);
            crate::cuda::memcpy_h2d_raw(sd_dst as *mut c_void, payload.down_s.as_ptr() as *const c_void, l.down_s_bytes)?;

            // 3. Upload scalar s2_gate, s2_up, s2_down at slot_id
            let s2g_dst = self.bufs.s2_gate.as_mut_f32_ptr().add(slot_id);
            crate::cuda::memcpy_h2d_raw(s2g_dst as *mut c_void, &entry.s2_gate as *const f32 as *const c_void, 4)?;
            let s2u_dst = self.bufs.s2_up.as_mut_f32_ptr().add(slot_id);
            crate::cuda::memcpy_h2d_raw(s2u_dst as *mut c_void, &entry.s2_up as *const f32 as *const c_void, 4)?;
            let s2d_dst = self.bufs.s2_down.as_mut_f32_ptr().add(slot_id);
            crate::cuda::memcpy_h2d_raw(s2d_dst as *mut c_void, &entry.s2_down as *const f32 as *const c_void, 4)?;

            // 4. Swizzle FP8 scales on GPU for Blackwell FP4 Tensor Core prefill
            let sgu_swz_dst = self.bufs.s_gate_up_swz.as_mut_u8_ptr().add(slot_id * l.gate_up_s_swz_bytes);
            launch_swizzle_fp8_scales(
                sgu_dst,
                sgu_swz_dst,
                l.moe_inter as i32,
                (l.hidden_size / 16) as i32,
            );
            launch_swizzle_fp8_scales(
                sgu_dst.add(l.gate_s_bytes),
                sgu_swz_dst.add(l.gate_s_swz_bytes),
                l.moe_inter as i32,
                (l.hidden_size / 16) as i32,
            );
            let sd_swz_dst = self.bufs.s_down_swz.as_mut_u8_ptr().add(slot_id * l.down_s_swz_bytes);
            launch_swizzle_fp8_scales(
                sd_dst,
                sd_swz_dst,
                l.hidden_size as i32,
                (l.moe_inter / 16) as i32,
            );
        }
        Ok(())
    }
}

/// Losslessly decode a ModelOpt NVFP4 CSF block-scale pair into row-major E4M3 bytes.
///
/// `fixed` is a sequence of 16-row slabs: 16 base bytes followed by each row's packed 4-bit
/// codes (low nibble first). `exceptions` is a sorted, strictly increasing list of little-endian
/// u32 words whose low 24 bits are flat `row * cols + col` positions and whose high byte replaces
/// the decoded scale at that position.
pub(crate) fn decode_csf_scales(
    fixed: &[u8],
    exceptions: &[u8],
    rows: usize,
    cols: usize,
    dst: &mut [u8],
) -> Result<()> {
    if rows == 0 || rows % 16 != 0 || cols == 0 || cols % 2 != 0 {
        bail!("invalid CSF geometry: rows={} cols={} (need rows%16==0, cols%2==0)", rows, cols);
    }
    let n_scales = rows.checked_mul(cols).context("CSF scale count overflow")?;
    if dst.len() != n_scales {
        bail!("CSF destination length mismatch: expected {} bytes, got {}", n_scales, dst.len());
    }
    let slab_bytes = 16usize
        .checked_add(cols.checked_mul(8).context("CSF slab size overflow")?)
        .context("CSF slab size overflow")?;
    let expected_fixed = (rows / 16)
        .checked_mul(slab_bytes)
        .context("CSF fixed size overflow")?;
    if fixed.len() != expected_fixed {
        bail!(
            "CSF fixed stream length mismatch: expected {} bytes for {}x{}, got {}",
            expected_fixed,
            rows,
            cols,
            fixed.len()
        );
    }
    if exceptions.len() % 4 != 0 {
        bail!("CSF exceptions stream length {} is not a multiple of 4", exceptions.len());
    }

    let codes_per_row = cols / 2;
    for (slab_i, slab) in fixed.chunks_exact(slab_bytes).enumerate() {
        let bases = &slab[..16];
        for r in 0..16 {
            let row = slab_i * 16 + r;
            let base = bases[r];
            if base > 240 {
                bail!("CSF row base {} exceeds 240 at row {}", base, row);
            }
            let codes = &slab[16 + r * codes_per_row..16 + (r + 1) * codes_per_row];
            let out = &mut dst[row * cols..(row + 1) * cols];
            for c in 0..cols {
                let byte = codes[c / 2];
                let code = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                out[c] = base + code;
            }
        }
    }

    let mut prev_pos: Option<usize> = None;
    for entry in exceptions.chunks_exact(4) {
        let word = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let pos = (word & 0x00ff_ffff) as usize;
        if pos >= n_scales {
            bail!("CSF exception position {} out of range ({} scales)", pos, n_scales);
        }
        if let Some(prev) = prev_pos {
            if pos <= prev {
                bail!(
                    "CSF exception positions must be strictly increasing ({} after {})",
                    pos,
                    prev
                );
            }
        }
        prev_pos = Some(pos);
        dst[pos] = (word >> 24) as u8;
    }
    Ok(())
}

/// Build the SSD disk index for all routed experts across all layers from SafeTensors metadata
/// (reads only header offsets and 12-byte `weight_scale_2` scalars; zero expert weight GPU upload).
pub fn index_experts_from_safetensors(
    cfg: &ModelConfig,
    st: &ShardedSafeTensors,
) -> Result<Vec<ExpertDiskEntry>> {
    let mut entries = Vec::with_capacity(cfg.total_routed_experts());
    let resolve_slice = |name: &str| -> Result<DiskSlice> {
        let (shard_id, offset, len) = st
            .try_get_disk_slice(name)
            .with_context(|| format!("Missing expert tensor in safetensors index: {}", name))?;
        Ok(DiskSlice { shard_id, offset, len })
    };
    let resolve_scale = |prefix: &str, rows: usize, cols: usize| -> Result<ScaleDiskLoc> {
        let linear_name = format!("{}.weight_scale", prefix);
        if let Some((shard_id, offset, len)) = st.try_get_disk_slice(&linear_name) {
            return Ok(ScaleDiskLoc::LinearFp8(DiskSlice { shard_id, offset, len }));
        }
        let fixed_name = format!("{}.weight_scale.nvfp4_csf_fixed", prefix);
        let exc_name = format!("{}.weight_scale.nvfp4_csf_exceptions", prefix);
        let fixed = resolve_slice(&fixed_name)?;
        let exceptions = resolve_slice(&exc_name)?;
        Ok(ScaleDiskLoc::Csf { fixed, exceptions, rows, cols })
    };

    let gate_rows = cfg.moe_inter;
    let gate_cols = cfg.hidden_size / 16;
    let down_rows = cfg.hidden_size;
    let down_cols = cfg.moe_inter / 16;
    for l in 0..cfg.num_layers {
        for e in 0..cfg.num_experts {
            let ep = format!("model.language_model.layers.{}.mlp.experts.{}", l, e);
            let gp = format!("{}.gate_proj", ep);
            let up = format!("{}.up_proj", ep);
            let dp = format!("{}.down_proj", ep);
            entries.push(ExpertDiskEntry {
                layer: l,
                expert_id: e,
                gate_w: resolve_slice(&format!("{}.weight", gp))?,
                gate_s: resolve_scale(&gp, gate_rows, gate_cols)?,
                up_w: resolve_slice(&format!("{}.weight", up))?,
                up_s: resolve_scale(&up, gate_rows, gate_cols)?,
                down_w: resolve_slice(&format!("{}.weight", dp))?,
                down_s: resolve_scale(&dp, down_rows, down_cols)?,
                s2_gate: st.read_f32_scalar(&format!("{}.weight_scale_2", gp))?,
                s2_up: st.read_f32_scalar(&format!("{}.weight_scale_2", up))?,
                s2_down: st.read_f32_scalar(&format!("{}.weight_scale_2", dp))?,
            });
        }
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct MemorySlotSink {
        gate_up_w: Vec<Vec<u8>>,
        down_w: Vec<Vec<u8>>,
        uploads: usize,
    }

    impl MemorySlotSink {
        fn new(num_slots: usize, layout: ExpertByteLayout) -> Self {
            Self {
                gate_up_w: vec![vec![0u8; layout.gate_up_w_bytes]; num_slots],
                down_w: vec![vec![0u8; layout.down_w_bytes]; num_slots],
                uploads: 0,
            }
        }
    }

    impl ExpertSlotSink for MemorySlotSink {
        fn upload_slot(
            &mut self,
            slot_id: usize,
            _entry: &ExpertDiskEntry,
            payload: &StagedExpertPayload,
        ) -> Result<()> {
            self.gate_up_w[slot_id].copy_from_slice(&payload.gate_up_w);
            self.down_w[slot_id].copy_from_slice(&payload.down_w);
            self.uploads += 1;
            Ok(())
        }
    }

    fn make_mock_shard(layout: ExpertByteLayout, num_experts: usize) -> (PathBuf, Vec<ExpertDiskEntry>) {
        let mut path = std::env::temp_dir();
        path.push(format!("tortoise_ssd_cache_test_{}.bin", std::process::id()));
        let mut file = File::create(&path).unwrap();
        let mut offset = 0u64;
        let mut entries = Vec::with_capacity(num_experts);

        for e in 0..num_experts {
            let tag = (e as u8).wrapping_add(1);
            let mut write_blob = |len: usize, val: u8| -> DiskSlice {
                let buf = vec![val; len];
                file.write_all(&buf).unwrap();
                let sl = DiskSlice {
                    shard_id: 0,
                    offset,
                    len,
                };
                offset += len as u64;
                sl
            };
            let gate_w = write_blob(layout.gate_w_bytes, tag);
            let gate_s = ScaleDiskLoc::LinearFp8(write_blob(layout.gate_s_bytes, tag ^ 0x11));
            let up_w = write_blob(layout.gate_w_bytes, tag ^ 0x22);
            let up_s = ScaleDiskLoc::LinearFp8(write_blob(layout.gate_s_bytes, tag ^ 0x33));
            let down_w = write_blob(layout.down_w_bytes, tag ^ 0x44);
            let down_s = ScaleDiskLoc::LinearFp8(write_blob(layout.down_s_bytes, tag ^ 0x55));
            entries.push(ExpertDiskEntry {
                layer: 0,
                expert_id: e,
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
                s2_gate: 1.0,
                s2_up: 1.0,
                s2_down: 1.0,
            });
        }
        file.flush().unwrap();
        (path, entries)
    }

    #[test]
    fn test_ssd_cache_pread_eviction_and_pin_safety() {
        // Tiny synthetic layout (H=64, inter=32) for fast unit testing.
        let layout = ExpertByteLayout::new(64, 32);
        let (shard_path, entries) = make_mock_shard(layout, 6);
        let sink = MemorySlotSink::new(3, layout);
        let mut cache = SsdExpertCache::new(layout, 3, &[shard_path.clone()], entries, sink).unwrap();

        // Step 1: load experts 0, 1, 2 (3 misses, fills all 3 slots)
        let r1 = cache.prepare_layer(0, &[0, 1, 2]).unwrap();
        assert_eq!(cache.stats.misses, 3);
        assert_eq!(cache.stats.hits, 0);
        assert_eq!(cache.stats.evictions, 0);
        // Verify exact pread payload bytes for expert 0 (tag = 1)
        assert!(cache.sink.gate_up_w[r1[0].slot_id][..layout.gate_w_bytes].iter().all(|&b| b == 1));
        assert!(cache.sink.down_w[r1[0].slot_id].iter().all(|&b| b == (1 ^ 0x44)));
        cache.unpin_layer(&r1);

        // Step 2: request [2, 3, 4] -> expert 2 must HIT and stay pinned, experts 0 & 1 evicted!
        let r2 = cache.prepare_layer(0, &[2, 3, 4]).unwrap();
        assert!(!r2[0].was_miss);
        assert!(r2[1].was_miss);
        assert!(r2[2].was_miss);
        assert_eq!(cache.stats.hits, 1);
        assert_eq!(cache.stats.misses, 5);
        assert_eq!(cache.stats.evictions, 2);
        // Expert 2's slot must remain intact and match tag 3
        assert!(cache.sink.gate_up_w[r2[0].slot_id][..layout.gate_w_bytes].iter().all(|&b| b == 3));
        // Expert 4's slot must match tag 5
        assert!(cache.sink.gate_up_w[r2[2].slot_id][..layout.gate_w_bytes].iter().all(|&b| b == 5));
        cache.unpin_layer(&r2);

        // Step 3: requesting more unique experts than slots must error cleanly
        let err = cache.prepare_layer(0, &[0, 1, 2, 3]);
        assert!(err.is_err());

        let _ = std::fs::remove_file(shard_path);
    }

    #[test]
    fn test_decode_csf_scales_hand_example_and_validation() {
        // One 16-row slab, 4 columns: bases 10..25, per-row codes 0,1,2,3, exception at row 3 col 2.
        let rows = 16usize;
        let cols = 4usize;
        let slab_bytes = 16 + 8 * cols;
        let mut fixed = vec![0u8; slab_bytes];
        for r in 0..16 {
            fixed[r] = 10 + r as u8;
            fixed[16 + r * 2] = 0 | (1 << 4);
            fixed[16 + r * 2 + 1] = 2 | (3 << 4);
        }
        let pos = 3 * cols + 2;
        let mut exceptions = Vec::new();
        exceptions.extend_from_slice(&((pos as u32) | (99u32 << 24)).to_le_bytes());
        let mut out = vec![0u8; rows * cols];
        decode_csf_scales(&fixed, &exceptions, rows, cols, &mut out).unwrap();
        assert_eq!(&out[0..4], &[10, 11, 12, 13]);
        assert_eq!(&out[5 * cols..6 * cols], &[15, 16, 17, 18]);
        assert_eq!(&out[3 * cols..4 * cols], &[13, 14, 99, 16]);

        let mut dst = vec![0u8; rows * cols];
        assert!(decode_csf_scales(&fixed[..slab_bytes - 1], &exceptions, rows, cols, &mut dst).is_err());
        let mut bad = fixed.clone();
        bad[0] = 241;
        assert!(decode_csf_scales(&bad, &exceptions, rows, cols, &mut dst).is_err());
        let oob = (((rows * cols) as u32) | (1u32 << 24)).to_le_bytes();
        assert!(decode_csf_scales(&fixed, &oob, rows, cols, &mut dst).is_err());
        let mut dup = Vec::new();
        dup.extend_from_slice(&(1u32 | (7u32 << 24)).to_le_bytes());
        dup.extend_from_slice(&(1u32 | (8u32 << 24)).to_le_bytes());
        assert!(decode_csf_scales(&fixed, &dup, rows, cols, &mut dst).is_err());
        assert!(decode_csf_scales(&fixed, &exceptions[..3], rows, cols, &mut dst).is_err());
        assert!(decode_csf_scales(&fixed, &exceptions, rows, cols, &mut vec![0u8; 63]).is_err());
    }

    #[test]
    fn test_slots_for_budget_flash_next() {
        let cfg = ModelConfig::qwen38_flash_next();
        // 32 GiB budget on Flash-Next (~2.93 MiB/slot) -> ~11,000+ slots out of 24,576 experts
        let slots = SsdExpertCache::<MemorySlotSink>::slots_for_budget(&cfg, 32 * 1024 * 1024 * 1024);
        assert!(slots > 10_000 && slots < cfg.total_routed_experts());
    }
}
