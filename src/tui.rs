use anyhow::{anyhow, Result};
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::telemetry::{
    ActiveBanner, HistoryPoint, RequestRecord, SlotSnapshot, SystemStats, Telemetry, TelemetrySnapshot,
};

// 24-bit Truecolor Rosa Palette
const RST: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const ROSE_BORDER: &str = "\x1b[38;2;201;104;134m"; // #C96886 dusty rose
const ROSE_BRIGHT: &str = "\x1b[38;2;244;114;150m"; // #F47296 vivid rose pink
const ROSE_BLUSH: &str = "\x1b[38;2;251;207;232m";  // #FBCFE8 soft blush
const ROSE_CORAL: &str = "\x1b[38;2;251;146;122m";  // #FB927A warm coral
const ROSE_BG_PILL: &str = "\x1b[48;2;158;42;71m\x1b[38;2;255;240;245m"; // #9E2A47 berry pill
const AMBER_BG_PILL: &str = "\x1b[48;2;146;84;28m\x1b[38;2;255;248;235m";
const IDLE_BG_PILL: &str = "\x1b[48;2;68;49;58m\x1b[38;2;230;208;216m";
const MINT_FG: &str = "\x1b[38;2;110;231;183m";     // #6EE7B7
const AMBER_FG: &str = "\x1b[38;2;252;211;77m";     // #FCD34D
const TEXT_FG: &str = "\x1b[38;2;249;240;243m";     // #F9F0F3 warm white
const MUTED_FG: &str = "\x1b[38;2;166;139;149m";    // #A68B95 mauve muted
const DIM_FG: &str = "\x1b[38;2;105;79;90m";        // #694F5A

const SPARK_CHARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// RAII guard that enters the alternate screen & hides cursor, and always restores on Drop.
pub struct TermGuard {
    active: bool,
}

impl TermGuard {
    pub fn enter() -> Self {
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = out.flush();
        Self { active: true }
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        if self.active {
            let mut out = io::stdout();
            let _ = write!(out, "{}\x1b[?25h\x1b[?1049l", RST);
            let _ = out.flush();
            self.active = false;
        }
    }
}

pub fn is_tty_stdout() -> bool {
    // POSIX isatty(1) via std::io::IsTerminal (stable since Rust 1.70)
    use std::io::IsTerminal;
    io::stdout().is_terminal()
}

fn terminal_width() -> usize {
    if let Ok(cols) = std::env::var("COLUMNS") {
        if let Ok(w) = cols.parse::<usize>() {
            return w.clamp(80, 136);
        }
    }
    if let Ok(out) = std::process::Command::new("stty")
        .arg("size")
        .stdin(std::process::Stdio::inherit())
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(cols_str) = s.split_whitespace().nth(1) {
                if let Ok(w) = cols_str.parse::<usize>() {
                    return w.clamp(80, 136);
                }
            }
        }
    }
    108
}

/// Animation state for the live speed-reactive tortoise at the bottom of the TUI.
#[derive(Clone, Debug)]
pub struct TortoiseAnim {
    pub pos: f64,
    pub phase: f64,
    pub idle_ticks: u64,
}

impl Default for TortoiseAnim {
    fn default() -> Self {
        Self {
            pos: 36.0,
            phase: 0.0,
            idle_ticks: 0,
        }
    }
}

impl TortoiseAnim {
    pub fn effective_speed(snap: &TelemetrySnapshot) -> f64 {
        if snap.banner.state == "decoding" || snap.decode_tok_s_now > 0.5 {
            snap.decode_tok_s_now.max(0.0)
        } else if snap.banner.state == "prefilling" && snap.prefill_tok_s_now > 1.0 {
            (snap.prefill_tok_s_now / 25.0).clamp(40.0, 260.0)
        } else {
            0.0
        }
    }

    pub fn advance(&mut self, speed_tok_s: f64, dt_s: f64) {
        if speed_tok_s <= 0.5 {
            self.idle_ticks = self.idle_ticks.wrapping_add(1);
            return;
        }
        // Columns per second scales smoothly with tok/s:
        // 30 tok/s -> 5 cols/s, 80 tok/s -> 10 cols/s, 140 tok/s -> 16 cols/s, 250+ -> 27+ cols/s
        let cols_per_sec = 2.0 + (speed_tok_s / 10.0).min(30.0);
        let delta = cols_per_sec * dt_s;
        self.pos += delta;
        self.phase = (self.phase + delta * 1.6) % 4.0;
    }
}

/// Run the live Rosa TUI attached directly to the in-process `Telemetry` store.
/// Runs until `shutdown` is set to true (e.g. on Ctrl-C).
pub async fn run_live_tui(telemetry: Arc<Telemetry>, shutdown: Arc<AtomicBool>) {
    let _guard = TermGuard::enter();
    let mut anim = TortoiseAnim { pos: 0.0, phase: 0.0, idle_ticks: 0 };
    loop {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }
        let snap = telemetry.snapshot();
        anim.advance(TortoiseAnim::effective_speed(&snap), 0.10);
        let w = terminal_width();
        let frame = render_dashboard_with_anim(&snap, w, "Ctrl+C to stop server · live /v1/telemetry", &anim);
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[H{}\x1b[J", frame);
        let _ = out.flush();
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Run standalone `tortoise monitor` polling `GET /v1/telemetry` over HTTP.
pub async fn run_remote_monitor(url: String, demo: bool) -> Result<()> {
    if demo {
        let snap = build_demo_snapshot();
        let w = terminal_width();
        if is_tty_stdout() {
            let shutdown = Arc::new(AtomicBool::new(false));
            let sh_c = shutdown.clone();
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                sh_c.store(true, Ordering::Relaxed);
            });
            let _guard = TermGuard::enter();
            let mut anim = TortoiseAnim::default();
            let mut tick: u64 = 0;
            loop {
                if shutdown.load(Ordering::Relaxed) {
                    break;
                }
                let live_snap = build_demo_snapshot_at(tick);
                let cur_w = terminal_width();
                let frame = render_dashboard_with_anim(&live_snap, cur_w, "Demo preview · Ctrl+C to exit", &anim);
                let mut out = io::stdout();
                let _ = write!(out, "\x1b[H{}\x1b[J", frame);
                let _ = out.flush();
                anim.advance(TortoiseAnim::effective_speed(&live_snap), 0.10);
                tick = tick.wrapping_add(1);
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            return Ok(());
        } else {
            // Non-TTY print once (great for scripting/verification)
            print!("{}", render_dashboard(&snap, w, "Demo preview"));
            return Ok(());
        }
    }

    let (host, port, path) = parse_http_url(&url)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let sh_c = shutdown.clone();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        sh_c.store(true, Ordering::Relaxed);
    });

    let _guard = TermGuard::enter();
    let footer = format!("Connected to {} · Ctrl+C to exit", url);
    let mut anim = TortoiseAnim { pos: 0.0, phase: 0.0, idle_ticks: 0 };
    let mut last_snap: Option<TelemetrySnapshot> = None;
    let mut last_err: String = "connecting...".to_string();
    let mut tick: u64 = 0;
    loop {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }
        if tick % 5 == 0 {
            match fetch_telemetry_json(&host, port, &path).await {
                Ok(snap) => last_snap = Some(snap),
                Err(e) => {
                    last_snap = None;
                    last_err = e.to_string();
                }
            }
        }
        let w = terminal_width();
        let frame = match &last_snap {
            Some(snap) => {
                anim.advance(TortoiseAnim::effective_speed(snap), 0.10);
                render_dashboard_with_anim(snap, w, &footer, &anim)
            }
            None => render_waiting(&url, &last_err, w),
        };
        let mut out = io::stdout();
        let _ = write!(out, "\x1b[H{}\x1b[J", frame);
        let _ = out.flush();
        tick = tick.wrapping_add(1);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Ok(())
}

/// Render one complete frame of the Rosa Terminal Dashboard.
pub fn render_dashboard(snap: &TelemetrySnapshot, total_w: usize, footer_hint: &str) -> String {
    render_dashboard_with_anim(snap, total_w, footer_hint, &TortoiseAnim::default())
}

/// Render one complete frame of the Rosa Terminal Dashboard with animated tortoise state.
pub fn render_dashboard_with_anim(
    snap: &TelemetrySnapshot,
    total_w: usize,
    footer_hint: &str,
    anim: &TortoiseAnim,
) -> String {
    let w = total_w.clamp(80, 136);
    let inner = w - 2;
    let mut out = String::with_capacity(8192);

    // ── Header Card ──────────────────────────────────────────────────────────
    let state_pill = match snap.banner.state.as_str() {
        "decoding" => format!("{}● DECODING{}", ROSE_BG_PILL, RST),
        "prefilling" => format!("{}● PREFILLING{}", AMBER_BG_PILL, RST),
        _ => format!("{}○ IDLE{}", IDLE_BG_PILL, RST),
    };
    let state_plain_len = match snap.banner.state.as_str() {
        "decoding" => 10,
        "prefilling" => 12,
        _ => 6,
    };
    let drafter_tag = if snap.drafter.is_empty() || snap.drafter == "None" {
        String::new()
    } else {
        format!(" · {}", snap.drafter)
    };
    let url_host = if snap.host == "0.0.0.0" || snap.host == "::" {
        "localhost"
    } else {
        snap.host.as_str()
    };
    let right_txt = format!("http://{}:{}/v1  up {}", url_host, snap.port, format_uptime(snap.uptime_s));

    out.push_str(&format!("{}╭{}╮{}\n", ROSE_BORDER, "─".repeat(inner), RST));

    let fixed_w = 15 + state_plain_len + right_txt.chars().count(); // " TORTOISE  " + "  " + pill + " " + right + " "
    let avail_model = inner.saturating_sub(fixed_w).max(8);
    let model_and_drafter = truncate_str(&format!("{}{}", snap.model_name, drafter_tag), avail_model);
    let left_plain_len = 11 + model_and_drafter.chars().count() + 2;
    let left_styled = format!(
        " {}{}TORTOISE{}  {}{}{}{}  {}",
        BOLD, ROSE_BRIGHT, RST,
        BOLD, TEXT_FG, model_and_drafter, RST,
        state_pill
    );
    let used = left_plain_len + state_plain_len + right_txt.chars().count() + 1;
    let gap = inner.saturating_sub(used).max(1);
    out.push_str(&format!(
        "{}│{}{}{}{}{}{} │{}\n",
        ROSE_BORDER, RST,
        left_styled,
        " ".repeat(gap),
        ROSE_BLUSH, right_txt, ROSE_BORDER,
        RST
    ));

    // Status sub-line inside header
    let status_line = match snap.banner.state.as_str() {
        "decoding" => format!(
            " Generating {} / {} tokens · {} active session{} · {:.1} tok/s · {:.1}s",
            fmt_num(snap.banner.output_tokens),
            fmt_num(snap.banner.max_output_tokens),
            snap.banner.active_sessions,
            if snap.banner.active_sessions == 1 { "" } else { "s" },
            snap.decode_tok_s_now,
            snap.banner.elapsed_s
        ),
        "prefilling" => format!(
            " Prefilling prompt ({} / {} tokens) · {} active · {:.0} tok/s",
            fmt_num(snap.banner.output_tokens),
            fmt_num(snap.banner.max_output_tokens),
            snap.banner.active_sessions,
            snap.prefill_tok_s_now
        ),
        _ => format!(
            " Ready for OpenAI-compatible requests · {} total completed · {} max slots · {} context",
            snap.total_requests,
            snap.max_slots,
            fmt_ctx(snap.max_context)
        ),
    };
    let status_trunc = truncate_str(&status_line, inner);
    let status_pad = inner.saturating_sub(status_trunc.chars().count());
    out.push_str(&format!(
        "{}│{}{}{}{}│{}\n",
        ROSE_BORDER, MUTED_FG, status_trunc, " ".repeat(status_pad), ROSE_BORDER, RST
    ));
    out.push_str(&format!("{}╰{}╯{}\n", ROSE_BORDER, "─".repeat(inner), RST));

    // ── Two-Column Row 1: Throughput & Speculative Decoding ──────────────────
    let left_w = (w - 1) / 2;
    let right_w = w - 1 - left_w;
    let li = left_w - 2;
    let ri = right_w - 2;

    let dec_vals: Vec<f64> = snap.history.iter().map(|h| h.decode_tok_s).collect();
    let dec_peak = dec_vals.iter().copied().fold(0.0_f64, f64::max).max(10.0);
    let dec_spark_w = li.saturating_sub(2);
    let dec_spark = sparkline(&dec_vals, dec_spark_w, dec_peak);

    let tpr_vals: Vec<f64> = snap.history.iter().map(|h| h.spec_tok_per_round).collect();
    let tpr_peak = tpr_vals.iter().copied().fold(0.0_f64, f64::max).max(4.0);
    let tpr_spark_w = ri.saturating_sub(2);
    let tpr_spark = sparkline(&tpr_vals, tpr_spark_w, tpr_peak);

    let tp_lines = vec![
        box_kv_line(
            &format!("{}{}{:.1}{} {}decode tok/s{}", BOLD, ROSE_BRIGHT, snap.decode_tok_s_now, RST, MUTED_FG, RST),
            visible_len(&format!("{:.1} decode tok/s", snap.decode_tok_s_now)),
            &format!("{}{}{:.0}{} {}prefill tok/s{}", BOLD, ROSE_CORAL, snap.prefill_tok_s_now, RST, MUTED_FG, RST),
            visible_len(&format!("{:.0} prefill tok/s", snap.prefill_tok_s_now)),
            li,
        ),
        format!(" {}{}{}{}", ROSE_BRIGHT, dec_spark, RST, " ".repeat(li.saturating_sub(1 + dec_spark.chars().count()))),
        box_kv_line(
            &format!("{}-2 min{}", DIM_FG, RST),
            6,
            &format!("{}peak {:.0} tok/s  now{}", DIM_FG, dec_peak, RST),
            visible_len(&format!("peak {:.0} tok/s  now", dec_peak)),
            li,
        ),
    ];

    let spec_lines = vec![
        box_kv_line(
            &format!("{}{}{:.2}{} {}tok/round{}", BOLD, ROSE_BRIGHT, snap.spec_tok_per_round_now, RST, MUTED_FG, RST),
            visible_len(&format!("{:.2} tok/round", snap.spec_tok_per_round_now)),
            &format!("{}{}{:.0}%{} {}accepted{}", BOLD, ROSE_CORAL, snap.spec_accept_pct_now, RST, MUTED_FG, RST),
            visible_len(&format!("{:.0}% accepted", snap.spec_accept_pct_now)),
            ri,
        ),
        format!(" {}{}{}{}", ROSE_CORAL, tpr_spark, RST, " ".repeat(ri.saturating_sub(1 + tpr_spark.chars().count()))),
        box_kv_line(
            &format!("{}TTFT {}{:.0} ms{}", MUTED_FG, TEXT_FG, snap.last_ttft_ms, RST),
            visible_len(&format!("TTFT {:.0} ms", snap.last_ttft_ms)),
            &format!("{}{} new tok{}", DIM_FG, fmt_num(snap.last_new_tokens), RST),
            visible_len(&format!("{} new tok", fmt_num(snap.last_new_tokens))),
            ri,
        ),
    ];

    render_side_by_side(
        &mut out,
        "Throughput (2m)",
        &tp_lines,
        left_w,
        "Speculative Decoding",
        &spec_lines,
        right_w,
    );

    // ── Two-Column Row 2: System Hardware & Active KV Sessions ───────────────
    let sys = &snap.system;
    let bar_w = li.saturating_sub(28).clamp(10, 26);

    let (vram_label, vram_used, vram_tot) = if let (Some(u), Some(t)) = (sys.vram_used_gib, sys.vram_total_gib) {
        (if sys.vram_unified { "UMA " } else { "VRAM" }, u, t.max(0.1))
    } else {
        ("MEM ", sys.ram_used_gib, sys.ram_total_gib.max(0.1))
    };
    let vram_bar = progress_bar(vram_used / vram_tot, bar_w, ROSE_BRIGHT);
    let ram_bar = progress_bar(sys.ram_used_gib / sys.ram_total_gib.max(0.1), bar_w, ROSE_CORAL);

    let gpu_line = format!(
        " {}GPU{}  {}{:>3}%{}  {}{:>2}°C{}  {}{:>4} W{}  {}{}{}",
        MUTED_FG, RST,
        TEXT_FG, sys.gpu_util_pct.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "—".into()), RST,
        ROSE_CORAL, sys.gpu_temp_c.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "—".into()), RST,
        ROSE_BLUSH, sys.gpu_power_w.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "—".into()), RST,
        DIM_FG, truncate_str(&sys.gpu_name, li.saturating_sub(28)), RST,
    );
    let gpu_plain = format!(
        " GPU  {:>3}%  {:>2}°C  {:>4} W  {}",
        sys.gpu_util_pct.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "—".into()),
        sys.gpu_temp_c.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "—".into()),
        sys.gpu_power_w.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "—".into()),
        truncate_str(&sys.gpu_name, li.saturating_sub(28)),
    );

    let cpu_plain = format!(
        " CPU  {:>4.1}% (proc {:>4.1}%)   Run/Q: {} / {}",
        sys.cpu_pct, sys.proc_cpu_pct, snap.running, snap.queued
    );
    let cpu_line = format!(
        " {}CPU{}  {}{:>4.1}%{} {}(proc {:>4.1}%){}   {}Run/Q:{} {}{} / {}{}",
        MUTED_FG, RST,
        TEXT_FG, sys.cpu_pct, RST,
        DIM_FG, sys.proc_cpu_pct, RST,
        MUTED_FG, RST,
        ROSE_BRIGHT, snap.running, snap.queued, RST
    );

    let vram_right = format!("{:5.1}/{:5.1} GiB", vram_used, vram_tot);
    let ram_right = format!("{:5.1}/{:5.1} GiB", sys.ram_used_gib, sys.ram_total_gib);
    let vram_plain_len = 1 + 4 + 2 + bar_w + 2 + vram_right.len();
    let ram_plain_len = 1 + 4 + 2 + bar_w + 2 + ram_right.len();

    let mut sys_lines = vec![
        format!(
            " {}{}{}  {}  {}{}{}{}",
            MUTED_FG, vram_label, RST, vram_bar, TEXT_FG, vram_right, RST,
            " ".repeat(li.saturating_sub(vram_plain_len))
        ),
        format!(
            " {}RAM {}  {}  {}{}{}{}",
            MUTED_FG, RST, ram_bar, TEXT_FG, ram_right, RST,
            " ".repeat(li.saturating_sub(ram_plain_len))
        ),
        format!("{}{}", gpu_line, " ".repeat(li.saturating_sub(gpu_plain.chars().count()))),
        format!("{}{}", cpu_line, " ".repeat(li.saturating_sub(cpu_plain.chars().count()))),
    ];

    // Sessions (KV slots)
    let slot_bar_w = ri.saturating_sub(27).clamp(8, 24);
    let mut sess_lines: Vec<String> = Vec::new();
    let max_show_slots = 4.max(sys_lines.len());
    for s in snap.slots.iter().take(max_show_slots) {
        let ratio = if s.max_ctx > 0 { s.seq_len as f64 / s.max_ctx as f64 } else { 0.0 };
        let bar = progress_bar(ratio, slot_bar_w, if s.busy { ROSE_BRIGHT } else { DIM_FG });
        let dot = if s.busy {
            format!("{}●{}", ROSE_BRIGHT, RST)
        } else {
            format!("{}○{}", DIM_FG, RST)
        };
        let ctx_txt = format!("{:>6} / {:<5}", fmt_ctx(s.seq_len), fmt_ctx(s.max_ctx));
        let plain_len = 10 + slot_bar_w + ctx_txt.chars().count();
        sess_lines.push(format!(
            " {}#{:<2}{} {}  {}  {}{}{}{}",
            MUTED_FG, s.id, RST, dot, bar,
            if s.busy { TEXT_FG } else { DIM_FG }, ctx_txt, RST,
            " ".repeat(ri.saturating_sub(plain_len))
        ));
    }
    while sess_lines.len() < sys_lines.len() {
        sess_lines.push(" ".repeat(ri));
    }
    while sys_lines.len() < sess_lines.len() {
        sys_lines.push(" ".repeat(li));
    }

    let sess_title = format!(
        "Sessions ({}/{} busy)",
        snap.slots.iter().filter(|s| s.busy).count(),
        snap.slots.len()
    );
    render_side_by_side(
        &mut out,
        "Hardware & Memory",
        &sys_lines,
        left_w,
        &sess_title,
        &sess_lines,
        right_w,
    );

    // ── Full-Width Recent Requests Table ─────────────────────────────────────
    let req_title = format!("Recent Requests ({})", snap.total_requests);
    let top_fill = inner.saturating_sub(req_title.chars().count() + 3);
    out.push_str(&format!(
        "{}╭─ {}{}{} {}╮{}\n",
        ROSE_BORDER, BOLD, ROSE_BLUSH, req_title,
        format!("{}{}", ROSE_BORDER, "─".repeat(top_fill)),
        RST
    ));

    let hdr = format!(
        " {:<9} {:<12} {:<12} {:>8} {:>9} {:>9} {:>10}",
        "Finished", "API", "Status", "Output", "Tok/s", "TTFT", "Cache hit"
    );
    let hdr_pad = inner.saturating_sub(hdr.chars().count());
    out.push_str(&format!(
        "{}│{}{}{}{}│{}\n",
        ROSE_BORDER, MUTED_FG, hdr, " ".repeat(hdr_pad), ROSE_BORDER, RST
    ));

    let max_rows = 6;
    if snap.recent_requests.is_empty() {
        let empty = " No completed requests yet — send a request to /v1/chat/completions or /v1/responses";
        let e_trunc = truncate_str(empty, inner);
        let pad = inner.saturating_sub(e_trunc.chars().count());
        out.push_str(&format!(
            "{}│{}{}{}{}│{}\n",
            ROSE_BORDER, DIM_FG, e_trunc, " ".repeat(pad), ROSE_BORDER, RST
        ));
    } else {
        for r in snap.recent_requests.iter().take(max_rows) {
            let status_color = match r.status.as_str() {
                "Done" => MINT_FG,
                "Tool calls" => AMBER_FG,
                _ => ROSE_CORAL,
            };
            let row_plain = format!(
                " {:<9} {:<12} {:<12} {:>8} {:>9} {:>9} {:>9.1}%",
                r.finished_at,
                truncate_str(&r.api, 12),
                truncate_str(&r.status, 12),
                fmt_num(r.output_tokens),
                format!("{:.1}", r.tok_s),
                format!("{:.0} ms", r.ttft_ms),
                r.cache_hit_pct,
            );
            let row_styled = format!(
                " {}{:<9}{} {}{:<12}{} {}{:<12}{} {}{:>8}{} {}{}{:>9}{} {}{:>9}{} {}{:>9.1}%{}",
                DIM_FG, r.finished_at, RST,
                TEXT_FG, truncate_str(&r.api, 12), RST,
                status_color, truncate_str(&r.status, 12), RST,
                TEXT_FG, fmt_num(r.output_tokens), RST,
                BOLD, ROSE_BRIGHT, format!("{:.1}", r.tok_s), RST,
                TEXT_FG, format!("{:.0} ms", r.ttft_ms), RST,
                ROSE_BLUSH, r.cache_hit_pct, RST,
            );
            let pad = inner.saturating_sub(row_plain.chars().count());
            out.push_str(&format!(
                "{}│{}{}{}{}│{}\n",
                ROSE_BORDER, row_styled, " ".repeat(pad), ROSE_BORDER, "", RST
            ));
        }
    }
    out.push_str(&format!("{}╰{}╯{}\n", ROSE_BORDER, "─".repeat(inner), RST));

    // Animated speed-reactive Tortoise Track
    render_tortoise_track(&mut out, w, snap, anim);

    // Footer
    out.push_str(&format!(" {}◆{} {}{}{}\n", ROSE_BRIGHT, RST, MUTED_FG, footer_hint, RST));
    out
}

fn render_tortoise_track(
    out: &mut String,
    total_w: usize,
    snap: &TelemetrySnapshot,
    anim: &TortoiseAnim,
) {
    let speed = TortoiseAnim::effective_speed(snap);
    let is_prefill = snap.banner.state == "prefilling" && snap.decode_tok_s_now <= 0.5;

    let (pace_label, pace_color, pace_val) = if speed <= 0.5 {
        ("IDLE", MUTED_FG, "0.0 tok/s".to_string())
    } else if is_prefill {
        ("PREFILL", AMBER_FG, format!("{:.0} tok/s", snap.prefill_tok_s_now))
    } else if speed >= 160.0 {
        ("TURBO", AMBER_FG, format!("{:.1} tok/s", speed))
    } else if speed >= 90.0 {
        ("SPRINT", ROSE_BRIGHT, format!("{:.1} tok/s", speed))
    } else {
        ("CRUISE", ROSE_CORAL, format!("{:.1} tok/s", speed))
    };

    let badge_plain = format!(" {} · {} ", pace_label, pace_val);
    let badge_w = badge_plain.chars().count();
    let track_w = total_w.saturating_sub(badge_w + 3).max(28);

    // Cell buffers for exact-width rendering of 4 tortoises (2 regular + 2 small)
    let mut top: Vec<(char, &'static str)> = vec![(' ', ""); track_w];
    let mut bot: Vec<(char, &'static str)> = vec![('─', DIM_FG); track_w];

    let put = |buf: &mut Vec<(char, &'static str)>, idx: isize, ch: char, col: &'static str| {
        if idx >= 0 && (idx as usize) < buf.len() {
            buf[idx as usize] = (ch, col);
        }
    };

    // 4 tortoises: (is_small, offset_from_pos, shell_color, phase_offset)
    // Parade order from left to right: baby2 -> parent2 -> baby1 -> parent1
    let family: [(bool, usize, &'static str, usize); 4] = [
        (true,  0,  ROSE_BLUSH,  3), // small #2 (trailing baby)
        (false, 12, ROSE_CORAL,  2), // regular #2
        (true,  26, ROSE_BLUSH,  1), // small #1
        (false, 38, ROSE_BRIGHT, 0), // regular #1 (lead)
    ];

    let base_x = anim.pos as usize;
    let idle = speed <= 0.5;
    let fast = speed >= 90.0;
    let turbo = speed >= 160.0;
    let mid_col = if idle { MUTED_FG } else if turbo { AMBER_FG } else { ROSE_BLUSH };
    let z_ch = if (anim.idle_ticks / 8) % 2 == 0 { 'z' } else { 'Z' };

    for &(is_small, offset, shell_col, phase_off) in &family {
        let x = ((base_x + offset) % track_w) as isize;
        let step = ((anim.phase as usize) + phase_off) % 4;

        if !is_small {
            // Speed trail behind regular tortoise
            if turbo {
                put(&mut top, x - 4, '·', AMBER_FG);
                put(&mut top, x - 3, '·', AMBER_FG);
                put(&mut top, x - 2, '·', ROSE_CORAL);
                put(&mut top, x - 1, '»', ROSE_CORAL);
            } else if fast {
                put(&mut top, x - 3, '·', ROSE_CORAL);
                put(&mut top, x - 2, '·', ROSE_CORAL);
                put(&mut top, x - 1, '»', ROSE_BRIGHT);
            } else if speed >= 20.0 {
                put(&mut top, x - 1, '·', DIM_FG);
            }

            // Regular tortoise top: ╭─◈─╮o> (width 7)
            put(&mut top, x,     '╭', shell_col);
            put(&mut top, x + 1, '─', shell_col);
            put(&mut top, x + 2, '◈', mid_col);
            put(&mut top, x + 3, '─', shell_col);
            put(&mut top, x + 4, '╮', shell_col);
            if idle {
                put(&mut top, x + 5, '_', MINT_FG);
                put(&mut top, x + 6, z_ch, DIM_FG);
            } else {
                put(&mut top, x + 5, 'o', MINT_FG);
                if fast {
                    put(&mut top, x + 6, '>', MINT_FG);
                }
            }

            // Regular tortoise legs on ground (under x..x+5)
            let (l_leg, r_leg) = if idle {
                ('┴', '┴')
            } else {
                match step {
                    0 => ('/', '\\'),
                    1 => ('│', '│'),
                    2 => ('\\', '/'),
                    _ => ('│', '│'),
                }
            };
            put(&mut bot, x,     l_leg, MINT_FG);
            put(&mut bot, x + 4, r_leg, MINT_FG);
        } else {
            // Speed trail behind small baby tortoise
            if turbo {
                put(&mut top, x - 2, '·', AMBER_FG);
                put(&mut top, x - 1, '»', ROSE_CORAL);
            } else if fast {
                put(&mut top, x - 2, '·', ROSE_CORAL);
                put(&mut top, x - 1, '·', ROSE_BRIGHT);
            }

            // Small baby tortoise top: ╭◈╮o (width 4)
            put(&mut top, x,     '╭', shell_col);
            put(&mut top, x + 1, '◈', mid_col);
            put(&mut top, x + 2, '╮', shell_col);
            if idle {
                put(&mut top, x + 3, '_', MINT_FG);
            } else {
                put(&mut top, x + 3, 'o', MINT_FG);
            }

            // Small baby tortoise legs (under x..x+3)
            let (l_leg, r_leg) = if idle {
                ('┴', '┴')
            } else {
                match step {
                    0 => ('/', '\\'),
                    1 => ('│', '│'),
                    2 => ('\\', '/'),
                    _ => ('│', '│'),
                }
            };
            put(&mut bot, x,     l_leg, MINT_FG);
            put(&mut bot, x + 2, r_leg, MINT_FG);
        }
    }

    let render_cells = |cells: &[(char, &'static str)]| -> String {
        let mut s = String::with_capacity(cells.len() * 4);
        let mut cur: &'static str = "";
        for &(ch, col) in cells {
            if col != cur {
                if !cur.is_empty() {
                    s.push_str(RST);
                }
                if !col.is_empty() {
                    s.push_str(col);
                }
                cur = col;
            }
            s.push(ch);
        }
        if !cur.is_empty() {
            s.push_str(RST);
        }
        s
    };

    out.push_str(&format!(
        " {}  {}{}{}{} · {}{}{}\n",
        render_cells(&top),
        BOLD, pace_color, pace_label, RST,
        TEXT_FG, pace_val, RST,
    ));
    out.push_str(&format!(" {}\n", render_cells(&bot)));
}

fn render_waiting(url: &str, err: &str, total_w: usize) -> String {
    let w = total_w.clamp(80, 120);
    let inner = w - 2;
    let mut out = String::new();
    out.push_str(&format!("{}╭{}╮{}\n", ROSE_BORDER, "─".repeat(inner), RST));
    let l1 = format!(" TORTOISE Rosa Monitor — waiting for {}", url);
    let l2 = format!(" ({}) · retrying every 750 ms · Ctrl+C to exit", truncate_str(err, inner.saturating_sub(48)));
    let p1 = inner.saturating_sub(l1.chars().count());
    let p2 = inner.saturating_sub(l2.chars().count());
    out.push_str(&format!("{}│{}{}{}{}│{}\n", ROSE_BORDER, ROSE_BRIGHT, l1, " ".repeat(p1), ROSE_BORDER, RST));
    out.push_str(&format!("{}│{}{}{}{}│{}\n", ROSE_BORDER, MUTED_FG, l2, " ".repeat(p2), ROSE_BORDER, RST));
    out.push_str(&format!("{}╰{}╯{}\n", ROSE_BORDER, "─".repeat(inner), RST));
    out
}

fn render_side_by_side(
    out: &mut String,
    lt: &str,
    llines: &[String],
    lw: usize,
    rt: &str,
    rlines: &[String],
    rw: usize,
) {
    let li = lw - 2;
    let ri = rw - 2;
    let lf = li.saturating_sub(lt.chars().count() + 3);
    let rf = ri.saturating_sub(rt.chars().count() + 3);
    out.push_str(&format!(
        "{}╭─ {}{}{} {}╮ {}╭─ {}{}{} {}╮{}\n",
        ROSE_BORDER, BOLD, ROSE_BLUSH, lt, format!("{}{}", ROSE_BORDER, "─".repeat(lf)),
        ROSE_BORDER, BOLD, ROSE_BLUSH, rt, format!("{}{}", ROSE_BORDER, "─".repeat(rf)),
        RST
    ));
    let rows = llines.len().max(rlines.len());
    for i in 0..rows {
        let l = llines.get(i).map(|s| s.as_str()).unwrap_or("");
        let r = rlines.get(i).map(|s| s.as_str()).unwrap_or("");
        out.push_str(&format!(
            "{}│{}{}{}│ {}│{}{}{}│{}\n",
            ROSE_BORDER, RST, l, ROSE_BORDER,
            ROSE_BORDER, RST, r, ROSE_BORDER, RST
        ));
    }
    out.push_str(&format!(
        "{}╰{}╯ {}╰{}╯{}\n",
        ROSE_BORDER, "─".repeat(li), ROSE_BORDER, "─".repeat(ri), RST
    ));
}

fn box_kv_line(left: &str, left_len: usize, right: &str, right_len: usize, width: usize) -> String {
    let gap = width.saturating_sub(left_len + right_len + 2).max(1);
    format!(" {}{}{} ", left, " ".repeat(gap), right)
}

fn progress_bar(ratio: f64, width: usize, fill_color: &str) -> String {
    let r = ratio.clamp(0.0, 1.0);
    let filled = ((r * width as f64).round() as usize).min(width);
    let empty = width.saturating_sub(filled);
    format!(
        "{}{}{}{}{}",
        fill_color,
        "█".repeat(filled),
        DIM_FG,
        "░".repeat(empty),
        RST
    )
}

fn sparkline(values: &[f64], width: usize, max_val: f64) -> String {
    if width == 0 {
        return String::new();
    }
    let slice = if values.len() > width {
        &values[values.len() - width..]
    } else {
        values
    };
    let mut s = String::with_capacity(width * 3);
    for _ in 0..width.saturating_sub(slice.len()) {
        s.push('▁');
    }
    let denom = max_val.max(1e-6);
    for &v in slice {
        let norm = (v / denom).clamp(0.0, 1.0);
        let idx = ((norm * 7.0).round() as usize).min(7);
        s.push(SPARK_CHARS[idx]);
    }
    s
}

fn visible_len(s: &str) -> usize {
    s.chars().count()
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else if max_chars <= 1 {
        s.chars().take(max_chars).collect()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

fn fmt_num(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn fmt_ctx(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.0}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn format_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{}h {:02}m", h, m)
    } else if m > 0 {
        format!("{}m {:02}s", m, s)
    } else {
        format!("{}s", s)
    }
}

fn parse_http_url(url: &str) -> Result<(String, u16, String)> {
    let stripped = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let (hostport, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/v1/telemetry"),
    };
    let path = if path.is_empty() || path == "/" {
        "/v1/telemetry".to_string()
    } else {
        path.to_string()
    };
    let (host, port) = match hostport.rfind(':') {
        Some(idx) => (
            hostport[..idx].to_string(),
            hostport[idx + 1..].parse::<u16>().map_err(|_| anyhow!("invalid port in {}", url))?,
        ),
        None => (hostport.to_string(), 8089),
    };
    Ok((host, port, path))
}

async fn fetch_telemetry_json(host: &str, port: u16, path: &str) -> Result<TelemetrySnapshot> {
    let mut stream = tokio::time::timeout(
        Duration::from_secs(2),
        TcpStream::connect((host, port)),
    )
    .await
    .map_err(|_| anyhow!("connect timeout"))??;

    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
        path, host, port
    );
    stream.write_all(req.as_bytes()).await?;
    let mut buf = Vec::with_capacity(16384);
    tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut buf))
        .await
        .map_err(|_| anyhow!("read timeout"))??;

    let text = String::from_utf8_lossy(&buf);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .ok_or_else(|| anyhow!("malformed HTTP response"))?;
    let val: serde_json::Value = serde_json::from_str(body)?;
    Ok(telemetry_from_value(&val))
}

fn telemetry_from_value(v: &serde_json::Value) -> TelemetrySnapshot {
    let get_str = |obj: &serde_json::Value, k: &str| obj.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    let get_f64 = |obj: &serde_json::Value, k: &str| obj.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
    let get_u64 = |obj: &serde_json::Value, k: &str| obj.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
    let get_usize = |obj: &serde_json::Value, k: &str| get_u64(obj, k) as usize;

    let b = v.get("banner").unwrap_or(&serde_json::Value::Null);
    let s = v.get("system").unwrap_or(&serde_json::Value::Null);

    let slots = v
        .get("slots")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| SlotSnapshot {
                    id: get_usize(x, "id"),
                    busy: x.get("busy").and_then(|b| b.as_bool()).unwrap_or(false),
                    seq_len: get_usize(x, "seq_len"),
                    max_ctx: get_usize(x, "max_ctx"),
                    resp_id: x.get("resp_id").and_then(|r| r.as_str()).map(|s| s.to_string()),
                    output_tokens: get_usize(x, "output_tokens"),
                    max_output_tokens: get_usize(x, "max_output_tokens"),
                })
                .collect()
        })
        .unwrap_or_default();

    let history = v
        .get("history")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| HistoryPoint {
                    ts_ms: get_u64(x, "ts_ms"),
                    decode_tok_s: get_f64(x, "decode_tok_s"),
                    prefill_tok_s: get_f64(x, "prefill_tok_s"),
                    spec_tok_per_round: get_f64(x, "spec_tok_per_round"),
                    spec_accept_pct: get_f64(x, "spec_accept_pct"),
                })
                .collect()
        })
        .unwrap_or_default();

    let recent_requests = v
        .get("recent_requests")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| RequestRecord {
                    finished_at: get_str(x, "finished_at"),
                    api: get_str(x, "api"),
                    status: get_str(x, "status"),
                    prompt_tokens: get_usize(x, "prompt_tokens"),
                    output_tokens: get_usize(x, "output_tokens"),
                    tok_s: get_f64(x, "tok_s"),
                    ttft_ms: get_f64(x, "ttft_ms"),
                    cache_hit_pct: get_f64(x, "cache_hit_pct"),
                })
                .collect()
        })
        .unwrap_or_default();

    TelemetrySnapshot {
        model_name: get_str(v, "model_name"),
        drafter: get_str(v, "drafter"),
        drafter_max_k: get_usize(v, "drafter_max_k"),
        host: get_str(v, "host"),
        port: get_u64(v, "port") as u16,
        uptime_s: get_u64(v, "uptime_s"),
        banner: ActiveBanner {
            state: get_str(b, "state"),
            output_tokens: get_usize(b, "output_tokens"),
            max_output_tokens: get_usize(b, "max_output_tokens"),
            active_sessions: get_usize(b, "active_sessions"),
            elapsed_s: get_f64(b, "elapsed_s"),
        },
        decode_tok_s_now: get_f64(v, "decode_tok_s_now"),
        prefill_tok_s_now: get_f64(v, "prefill_tok_s_now"),
        spec_tok_per_round_now: get_f64(v, "spec_tok_per_round_now"),
        spec_accept_pct_now: get_f64(v, "spec_accept_pct_now"),
        last_ttft_ms: get_f64(v, "last_ttft_ms"),
        last_new_tokens: get_usize(v, "last_new_tokens"),
        running: get_usize(v, "running"),
        queued: get_usize(v, "queued"),
        max_slots: get_usize(v, "max_slots"),
        max_context: get_usize(v, "max_context"),
        slots,
        history,
        recent_requests,
        total_requests: get_u64(v, "total_requests"),
        system: SystemStats {
            gpu_name: get_str(s, "gpu_name"),
            gpu_util_pct: s.get("gpu_util_pct").and_then(|x| x.as_f64()),
            gpu_temp_c: s.get("gpu_temp_c").and_then(|x| x.as_f64()),
            gpu_power_w: s.get("gpu_power_w").and_then(|x| x.as_f64()),
            vram_used_gib: s.get("vram_used_gib").and_then(|x| x.as_f64()),
            vram_total_gib: s.get("vram_total_gib").and_then(|x| x.as_f64()),
            vram_unified: s.get("vram_unified").and_then(|x| x.as_bool()).unwrap_or(false),
            ram_used_gib: get_f64(s, "ram_used_gib"),
            ram_total_gib: get_f64(s, "ram_total_gib"),
            proc_rss_gib: get_f64(s, "proc_rss_gib"),
            cpu_pct: get_f64(s, "cpu_pct"),
            proc_cpu_pct: get_f64(s, "proc_cpu_pct"),
        },
    }
}

fn build_demo_snapshot() -> TelemetrySnapshot {
    build_demo_snapshot_at(0)
}

fn build_demo_snapshot_at(tick: u64) -> TelemetrySnapshot {
    let shift = (tick / 2) as usize;
    let t_sec = tick as f64 * 0.1;
    let live_wave = (t_sec * 1.4).sin();
    let dec_now = 136.5 + live_wave * 11.5;
    let tpr_now = 4.60 + live_wave * 0.48;
    let acc_now = (82.0 + live_wave * 5.5).clamp(72.0, 91.0);
    let gen_toks = 342 + (tick as usize * 14) % 1800;

    let mut history = Vec::with_capacity(60);
    for i in 0..60 {
        let idx = i + shift;
        let wave = ((idx as f64) * 0.35).sin().abs();
        let dec = if idx % 15 < 3 { 0.0 } else { 95.0 + wave * 52.0 };
        let pre = if idx % 15 == 2 { 5840.0 } else { 0.0 };
        let tpr = if dec > 0.0 { 3.1 + wave * 2.1 } else { 0.0 };
        let acc = if dec > 0.0 { 68.0 + wave * 20.0 } else { 0.0 };
        history.push(HistoryPoint {
            ts_ms: idx as u64 * 1000,
            decode_tok_s: dec,
            prefill_tok_s: pre,
            spec_tok_per_round: tpr,
            spec_accept_pct: acc,
        });
    }
    TelemetrySnapshot {
        model_name: "qwen4-35b-a3b-nvfp4".to_string(),
        drafter: "DFlash2 + SAM".to_string(),
        drafter_max_k: 4,
        host: "0.0.0.0".to_string(),
        port: 8089,
        uptime_s: 1425 + tick / 10,
        banner: ActiveBanner {
            state: "decoding".to_string(),
            output_tokens: gen_toks,
            max_output_tokens: 4096,
            active_sessions: 2,
            elapsed_s: 2.7 + t_sec,
        },
        decode_tok_s_now: dec_now,
        prefill_tok_s_now: 5840.0 + (t_sec * 0.9).cos() * 140.0,
        spec_tok_per_round_now: tpr_now,
        spec_accept_pct_now: acc_now,
        last_ttft_ms: 34.0,
        last_new_tokens: 660,
        running: 2,
        queued: 0,
        max_slots: 4,
        max_context: 270336,
        slots: vec![
            SlotSnapshot { id: 1, busy: true, seq_len: 132_822 + gen_toks, max_ctx: 270_336, resp_id: Some("resp_1".into()), output_tokens: gen_toks, max_output_tokens: 4096 },
            SlotSnapshot { id: 2, busy: true, seq_len: 18_420 + (tick as usize * 8), max_ctx: 270_336, resp_id: Some("resp_2".into()), output_tokens: 94 + (tick as usize * 8), max_output_tokens: 4096 },
            SlotSnapshot { id: 3, busy: false, seq_len: 0, max_ctx: 270_336, resp_id: None, output_tokens: 0, max_output_tokens: 0 },
            SlotSnapshot { id: 4, busy: false, seq_len: 0, max_ctx: 270_336, resp_id: None, output_tokens: 0, max_output_tokens: 0 },
        ],
        history,
        recent_requests: vec![
            RequestRecord { finished_at: "20:24:19".into(), api: "chat".into(), status: "Tool calls".into(), prompt_tokens: 32_100, output_tokens: 284, tok_s: 141.2, ttft_ms: 32.0, cache_hit_pct: 99.5 },
            RequestRecord { finished_at: "20:23:43".into(), api: "responses".into(), status: "Done".into(), prompt_tokens: 16_400, output_tokens: 412, tok_s: 126.8, ttft_ms: 28.0, cache_hit_pct: 100.0 },
            RequestRecord { finished_at: "20:22:11".into(), api: "chat".into(), status: "Done".into(), prompt_tokens: 8_192, output_tokens: 518, tok_s: 152.4, ttft_ms: 41.0, cache_hit_pct: 97.3 },
        ],
        total_requests: 48,
        system: SystemStats {
            gpu_name: "NVIDIA GB10".into(),
            gpu_util_pct: Some((96.0 + live_wave * 2.5).clamp(90.0, 99.0)),
            gpu_temp_c: Some(61.0 + if tick > 25 { 1.0 } else { 0.0 }),
            gpu_power_w: Some(54.0 + live_wave * 3.5),
            vram_used_gib: Some(47.4),
            vram_total_gib: Some(128.0),
            vram_unified: true,
            ram_used_gib: 47.4,
            ram_total_gib: 128.0,
            proc_rss_gib: 46.8,
            cpu_pct: 8.2 + (t_sec * 1.7).cos() * 1.1,
            proc_cpu_pct: 1.4 + (t_sec * 1.3).sin().abs() * 0.4,
        },
    }
}
