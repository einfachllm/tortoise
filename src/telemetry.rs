use serde::Serialize;
use std::collections::VecDeque;
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const HISTORY_LEN: usize = 120; // 2 minutes @ 1 Hz
const MAX_RECENT_REQUESTS: usize = 50;

#[derive(Clone, Debug, Serialize)]
pub struct HistoryPoint {
    pub ts_ms: u64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub spec_tok_per_round: f64,
    pub spec_accept_pct: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlotSnapshot {
    pub id: usize,
    pub busy: bool,
    pub seq_len: usize,
    pub max_ctx: usize,
    pub resp_id: Option<String>,
    pub output_tokens: usize,
    pub max_output_tokens: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct RequestRecord {
    pub finished_at: String,
    pub api: String,
    pub status: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub tok_s: f64,
    pub ttft_ms: f64,
    pub cache_hit_pct: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SystemStats {
    pub gpu_name: String,
    pub gpu_util_pct: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub gpu_power_w: Option<f64>,
    pub vram_used_gib: Option<f64>,
    pub vram_total_gib: Option<f64>,
    pub vram_unified: bool,
    pub ram_used_gib: f64,
    pub ram_total_gib: f64,
    pub proc_rss_gib: f64,
    pub cpu_pct: f64,
    pub proc_cpu_pct: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ActiveBanner {
    pub state: String, // "idle" | "prefilling" | "decoding"
    pub output_tokens: usize,
    pub max_output_tokens: usize,
    pub active_sessions: usize,
    pub elapsed_s: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TelemetrySnapshot {
    pub model_name: String,
    pub drafter: String,
    pub drafter_max_k: usize,
    pub host: String,
    pub port: u16,
    pub uptime_s: u64,
    pub banner: ActiveBanner,
    pub decode_tok_s_now: f64,
    pub prefill_tok_s_now: f64,
    pub spec_tok_per_round_now: f64,
    pub spec_accept_pct_now: f64,
    pub last_ttft_ms: f64,
    pub last_new_tokens: usize,
    pub running: usize,
    pub queued: usize,
    pub max_slots: usize,
    pub max_context: usize,
    pub slots: Vec<SlotSnapshot>,
    pub history: Vec<HistoryPoint>,
    pub recent_requests: Vec<RequestRecord>,
    pub total_requests: u64,
    pub system: SystemStats,
}

struct TelemetryInner {
    history: VecDeque<HistoryPoint>,
    recent_requests: VecDeque<RequestRecord>,
    slots: Vec<SlotSnapshot>,
    banner: ActiveBanner,
    system: SystemStats,
    last_ttft_ms: f64,
    last_new_tokens: usize,
    last_prefill_tok_s: f64,
}

pub struct Telemetry {
    pub model_name: String,
    pub drafter: String,
    pub drafter_max_k: usize,
    pub host: String,
    pub port: u16,
    pub max_slots: usize,
    pub max_context: usize,
    started_at: Instant,

    // Lock-free hot-path accumulators drained once per second by sampler
    decode_tokens_acc: AtomicU64,
    prefill_tokens_acc: AtomicU64,
    spec_rounds_acc: AtomicU64,
    spec_accepted_tokens_acc: AtomicU64,
    spec_drafted_tokens_acc: AtomicU64,
    spec_draft_hits_acc: AtomicU64,

    running_count: AtomicUsize,
    queued_count: AtomicUsize,
    total_requests: AtomicU64,

    inner: Mutex<TelemetryInner>,
}

impl Telemetry {
    pub fn new(
        model_name: String,
        drafter: String,
        drafter_max_k: usize,
        host: String,
        port: u16,
        max_slots: usize,
        max_context: usize,
    ) -> Arc<Self> {
        let now_ms = unix_now_ms();
        let mut history = VecDeque::with_capacity(HISTORY_LEN);
        for i in (0..HISTORY_LEN).rev() {
            history.push_back(HistoryPoint {
                ts_ms: now_ms.saturating_sub((i as u64) * 1000),
                decode_tok_s: 0.0,
                prefill_tok_s: 0.0,
                spec_tok_per_round: 0.0,
                spec_accept_pct: 0.0,
            });
        }
        let slots = (0..max_slots)
            .map(|id| SlotSnapshot {
                id: id + 1,
                busy: false,
                seq_len: 0,
                max_ctx: max_context,
                resp_id: None,
                output_tokens: 0,
                max_output_tokens: 0,
            })
            .collect();

        let t = Arc::new(Self {
            model_name,
            drafter,
            drafter_max_k,
            host,
            port,
            max_slots,
            max_context,
            started_at: Instant::now(),
            decode_tokens_acc: AtomicU64::new(0),
            prefill_tokens_acc: AtomicU64::new(0),
            spec_rounds_acc: AtomicU64::new(0),
            spec_accepted_tokens_acc: AtomicU64::new(0),
            spec_drafted_tokens_acc: AtomicU64::new(0),
            spec_draft_hits_acc: AtomicU64::new(0),
            running_count: AtomicUsize::new(0),
            queued_count: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            inner: Mutex::new(TelemetryInner {
                history,
                recent_requests: VecDeque::with_capacity(MAX_RECENT_REQUESTS),
                slots,
                banner: ActiveBanner {
                    state: "idle".to_string(),
                    output_tokens: 0,
                    max_output_tokens: 0,
                    active_sessions: 0,
                    elapsed_s: 0.0,
                },
                system: SystemStats::default(),
                last_ttft_ms: 0.0,
                last_new_tokens: 0,
                last_prefill_tok_s: 0.0,
            }),
        });

        spawn_sampler(t.clone());
        t
    }

    #[inline]
    pub fn record_decode_tokens(&self, n: usize) {
        if n > 0 {
            self.decode_tokens_acc.fetch_add(n as u64, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_prefill_tokens(&self, n: usize, elapsed_ms: f64) {
        if n > 0 {
            self.prefill_tokens_acc.fetch_add(n as u64, Ordering::Relaxed);
            if elapsed_ms > 0.1 {
                if let Ok(mut g) = self.inner.try_lock() {
                    g.last_prefill_tok_s = (n as f64) / (elapsed_ms / 1000.0);
                }
            }
        }
    }

    /// Record one speculative verification round.
    /// `emitted` = total tokens produced this round (1..=drafted+1).
    /// `drafted` = number of draft tokens proposed this round (>= 1).
    #[inline]
    pub fn record_spec_round(&self, emitted: usize, drafted: usize) {
        self.spec_rounds_acc.fetch_add(1, Ordering::Relaxed);
        self.spec_accepted_tokens_acc.fetch_add(emitted as u64, Ordering::Relaxed);
        if drafted > 0 {
            let hits = emitted.saturating_sub(1).min(drafted);
            self.spec_drafted_tokens_acc.fetch_add(drafted as u64, Ordering::Relaxed);
            self.spec_draft_hits_acc.fetch_add(hits as u64, Ordering::Relaxed);
        }
    }

    pub fn update_scheduler_state(
        &self,
        running: usize,
        queued: usize,
        banner: ActiveBanner,
        slots: Vec<SlotSnapshot>,
    ) {
        self.running_count.store(running, Ordering::Relaxed);
        self.queued_count.store(queued, Ordering::Relaxed);
        if let Ok(mut g) = self.inner.try_lock() {
            g.banner = banner;
            g.slots = slots;
        }
    }

    pub fn record_completed_request(
        &self,
        api: &str,
        status: &str,
        prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        tok_s: f64,
        ttft_ms: f64,
    ) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        let cache_hit_pct = if prompt_tokens > 0 {
            (cached_tokens.min(prompt_tokens) as f64 / prompt_tokens as f64) * 100.0
        } else {
            0.0
        };
        let rec = RequestRecord {
            finished_at: format_hms_utc(),
            api: api.to_string(),
            status: status.to_string(),
            prompt_tokens,
            output_tokens,
            tok_s,
            ttft_ms,
            cache_hit_pct,
        };
        if let Ok(mut g) = self.inner.lock() {
            g.last_ttft_ms = ttft_ms;
            g.last_new_tokens = prompt_tokens.saturating_sub(cached_tokens);
            g.recent_requests.push_front(rec);
            while g.recent_requests.len() > MAX_RECENT_REQUESTS {
                g.recent_requests.pop_back();
            }
        }
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        let g = self.inner.lock().unwrap();
        let latest = g.history.back();
        let decode_now = latest.map(|p| p.decode_tok_s).unwrap_or(0.0);
        let prefill_now = latest
            .map(|p| if p.prefill_tok_s > 0.0 { p.prefill_tok_s } else { g.last_prefill_tok_s })
            .unwrap_or(0.0);
        let spec_tpr = latest.map(|p| p.spec_tok_per_round).unwrap_or(0.0);
        let spec_acc = latest.map(|p| p.spec_accept_pct).unwrap_or(0.0);

        TelemetrySnapshot {
            model_name: self.model_name.clone(),
            drafter: self.drafter.clone(),
            drafter_max_k: self.drafter_max_k,
            host: self.host.clone(),
            port: self.port,
            uptime_s: self.started_at.elapsed().as_secs(),
            banner: g.banner.clone(),
            decode_tok_s_now: decode_now,
            prefill_tok_s_now: prefill_now,
            spec_tok_per_round_now: spec_tpr,
            spec_accept_pct_now: spec_acc,
            last_ttft_ms: g.last_ttft_ms,
            last_new_tokens: g.last_new_tokens,
            running: self.running_count.load(Ordering::Relaxed),
            queued: self.queued_count.load(Ordering::Relaxed),
            max_slots: self.max_slots,
            max_context: self.max_context,
            slots: g.slots.clone(),
            history: g.history.iter().cloned().collect(),
            recent_requests: g.recent_requests.iter().cloned().collect(),
            total_requests: self.total_requests.load(Ordering::Relaxed),
            system: g.system.clone(),
        }
    }
}

/// Emit vLLM-compatible live engine stats lines every 2s while active (plus one idle line on cooldown)
/// so headless consoles and orchestrators (e.g. LLMDeck's logstats parser) show live throughput & KV usage.
pub fn spawn_headless_stats_logger(t: Arc<Telemetry>) {
    tokio::spawn(async move {
        let mut was_active = false;
        let mut tick = tokio::time::interval(Duration::from_secs(2));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            let snap = t.snapshot();
            let active = snap.running > 0 || snap.queued > 0;
            if !active && !was_active {
                continue;
            }
            let total_cap: usize = snap.slots.iter().map(|s| s.max_ctx).sum();
            let total_used: usize = snap.slots.iter().filter(|s| s.busy).map(|s| s.seq_len).sum();
            let kv_pct = if total_cap > 0 {
                (total_used as f64 / total_cap as f64) * 100.0
            } else {
                0.0
            };
            let prefix_hit = snap
                .recent_requests
                .first()
                .map(|r| r.cache_hit_pct)
                .unwrap_or(0.0);
            tracing::info!(
                "Engine 000: Avg prompt throughput: {:.1} tokens/s, Avg generation throughput: {:.1} tokens/s, Running: {} reqs, Waiting: {} reqs, GPU KV cache usage: {:.1}%, Prefix cache hit rate: {:.1}%",
                snap.prefill_tok_s_now,
                snap.decode_tok_s_now,
                snap.running,
                snap.queued,
                kv_pct,
                prefix_hit,
            );
            was_active = active;
        }
    });
}

fn spawn_sampler(t: Arc<Telemetry>) {
    tokio::spawn(async move {
        let mut prev_cpu = read_cpu_ticks();
        let mut prev_proc = read_proc_cpu_ticks();
        let mut last_tick = Instant::now();
        let mut sys_tick: u64 = 0;

        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let dt = last_tick.elapsed().as_secs_f64().max(0.2);
            last_tick = Instant::now();

            let dec = t.decode_tokens_acc.swap(0, Ordering::Relaxed) as f64;
            let pre = t.prefill_tokens_acc.swap(0, Ordering::Relaxed) as f64;
            let rounds = t.spec_rounds_acc.swap(0, Ordering::Relaxed) as f64;
            let acc_toks = t.spec_accepted_tokens_acc.swap(0, Ordering::Relaxed) as f64;
            let drafted = t.spec_drafted_tokens_acc.swap(0, Ordering::Relaxed) as f64;
            let hits = t.spec_draft_hits_acc.swap(0, Ordering::Relaxed) as f64;

            let point = HistoryPoint {
                ts_ms: unix_now_ms(),
                decode_tok_s: dec / dt,
                prefill_tok_s: pre / dt,
                spec_tok_per_round: if rounds > 0.0 { acc_toks / rounds } else { 0.0 },
                spec_accept_pct: if drafted > 0.0 { (hits / drafted) * 100.0 } else { 0.0 },
            };

            // Sample CPU/RAM every tick, nvidia-smi every 2 ticks (keeps overhead tiny)
            let (ram_used, ram_total) = read_mem_gib();
            let proc_rss = read_proc_rss_gib();

            let cur_cpu = read_cpu_ticks();
            let cur_proc = read_proc_cpu_ticks();
            let (cpu_pct, proc_cpu_pct) = compute_cpu_pct(prev_cpu, cur_cpu, prev_proc, cur_proc);
            prev_cpu = cur_cpu;
            prev_proc = cur_proc;

            let gpu_opt = if sys_tick % 2 == 0 {
                tokio::task::spawn_blocking(query_nvidia_smi).await.ok().flatten()
            } else {
                None
            };
            sys_tick = sys_tick.wrapping_add(1);

            if let Ok(mut g) = t.inner.lock() {
                g.history.push_back(point);
                while g.history.len() > HISTORY_LEN {
                    g.history.pop_front();
                }
                g.system.ram_used_gib = ram_used;
                g.system.ram_total_gib = ram_total;
                g.system.proc_rss_gib = proc_rss;
                g.system.cpu_pct = cpu_pct;
                g.system.proc_cpu_pct = proc_cpu_pct;
                if let Some((name, util, temp, power, vused, vtot)) = gpu_opt {
                    g.system.gpu_name = name;
                    g.system.gpu_util_pct = util;
                    g.system.gpu_temp_c = temp;
                    g.system.gpu_power_w = power;
                    if let (Some(u), Some(tot)) = (vused, vtot) {
                        g.system.vram_used_gib = Some(u);
                        g.system.vram_total_gib = Some(tot);
                        g.system.vram_unified = false;
                    } else {
                        // Unified memory GPU (e.g. NVIDIA GB10 / DGX Spark)
                        g.system.vram_used_gib = Some(ram_used);
                        g.system.vram_total_gib = Some(ram_total);
                        g.system.vram_unified = true;
                    }
                }
            }
        }
    });
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn format_hms_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let s = secs % 60;
    let m = (secs / 60) % 60;
    let h = (secs / 3600) % 24;
    format!("{:02}:{:02}:{:02}", h, m, s)
}

fn read_mem_gib() -> (f64, f64) {
    let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
        return (0.0, 0.0);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
        }
    }
    let used_kb = total_kb.saturating_sub(avail_kb);
    let gib = 1024.0 * 1024.0;
    (used_kb as f64 / gib, total_kb as f64 / gib)
}

fn read_proc_rss_gib() -> f64 {
    let Ok(txt) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                return kb as f64 / (1024.0 * 1024.0);
            }
        }
    }
    0.0
}

fn read_cpu_ticks() -> Option<(u64, u64)> {
    let txt = std::fs::read_to_string("/proc/stat").ok()?;
    let line = txt.lines().next()?;
    let parts: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|v| v.parse::<u64>().ok())
        .collect();
    if parts.len() < 4 {
        return None;
    }
    let idle = parts[3] + parts.get(4).copied().unwrap_or(0);
    let total: u64 = parts.iter().sum();
    Some((idle, total))
}

fn read_proc_cpu_ticks() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rparen = txt.rfind(')')?;
    let fields: Vec<&str> = txt[rparen + 2..].split_whitespace().collect();
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    Some(utime + stime)
}

fn compute_cpu_pct(
    prev_sys: Option<(u64, u64)>,
    cur_sys: Option<(u64, u64)>,
    prev_proc: Option<u64>,
    cur_proc: Option<u64>,
) -> (f64, f64) {
    let (Some((pi, pt)), Some((ci, ct))) = (prev_sys, cur_sys) else {
        return (0.0, 0.0);
    };
    let dt = ct.saturating_sub(pt);
    if dt == 0 {
        return (0.0, 0.0);
    }
    let di = ci.saturating_sub(pi);
    let sys_pct = ((dt.saturating_sub(di) as f64) / (dt as f64) * 100.0).clamp(0.0, 100.0);
    let proc_pct = match (prev_proc, cur_proc) {
        (Some(pp), Some(cp)) => ((cp.saturating_sub(pp) as f64) / (dt as f64) * 100.0).clamp(0.0, 100.0),
        _ => 0.0,
    };
    (sys_pct, proc_pct)
}

fn query_nvidia_smi() -> Option<(String, Option<f64>, Option<f64>, Option<f64>, Option<f64>, Option<f64>)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string();
    let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if cols.len() < 6 {
        return None;
    }
    let parse_f = |s: &str| -> Option<f64> {
        let s = s.trim();
        if s.is_empty() || s.contains("N/A") || s.contains("Not Supported") {
            None
        } else {
            s.parse::<f64>().ok()
        }
    };
    let name = cols[0].to_string();
    let util = parse_f(cols[1]);
    let temp = parse_f(cols[2]);
    let power = parse_f(cols[3]);
    let vused = parse_f(cols[4]).map(|mb| mb / 1024.0);
    let vtot = parse_f(cols[5]).map(|mb| mb / 1024.0);
    Some((name, util, temp, power, vused, vtot))
}
