use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::net::{TcpListener, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::ServeArgs;

/// Top-level `tortoise` CLI (clean subcommands for humans; raw flags fall through to `ServeArgs`).
#[derive(Parser, Debug)]
#[command(
    name = "tortoise",
    version,
    about = "Tortoise — fast local AI inference engine for NVIDIA Blackwell GPUs",
    long_about = "Tortoise — fast local AI inference engine for NVIDIA Blackwell GPUs.\n\nRun `tortoise` with no arguments for the interactive guided setup and launcher."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<CliCommand>,
}

#[derive(Subcommand, Debug)]
pub enum CliCommand {
    /// Start a model with optimal presets (downloads it first if missing)
    Run(RunArgs),
    /// Download a supported model (and its DFlash2 fast-mode drafter)
    Pull(PullArgs),
    /// List supported models and their local download status
    #[command(visible_alias = "ls")]
    Models(ModelsArgs),
    /// Check GPU, memory, disk space, Hugging Face CLI, and port availability
    Doctor,
    /// Open the live Rosa terminal dashboard attached to a running Tortoise server
    Monitor(MonitorArgs),
    /// View or update saved Tortoise preferences (~/.config/tortoise/config.json)
    Config(ConfigArgs),
    /// Advanced: start the engine directly with raw low-level flags
    Serve(ServeArgs),
}

#[derive(Args, Debug, Clone)]
pub struct RunArgs {
    /// Model name (`qwen4`, `flash-next`) or path to a local model folder
    pub model: Option<String>,
    /// Bind address (default: saved preference or 0.0.0.0)
    #[arg(long)]
    pub host: Option<String>,
    /// Port to listen on (default: saved preference or 8089)
    #[arg(long)]
    pub port: Option<u16>,
    /// Override context window length
    #[arg(long)]
    pub max_context: Option<usize>,
    /// Override maximum concurrent slots
    #[arg(long)]
    pub max_slots: Option<usize>,
    /// Optional GPU/RAM budget in GiB for hot MoE experts (streams cold experts from SSD)
    #[arg(long)]
    pub expert_cache_gb: Option<f64>,
    /// Directory where models are stored (default: saved preference or ~/models)
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    /// Disable DFlash2 speculative drafter
    #[arg(long)]
    pub no_draft: bool,
    /// Disable CPU Suffix Automaton speculative drafting
    #[arg(long)]
    pub no_suffix: bool,
    /// Disable system-prompt & multi-turn prefix caching
    #[arg(long)]
    pub no_prefix_cache: bool,
    /// Never ask interactive questions (auto-download if missing)
    #[arg(long)]
    pub no_prompt: bool,
    /// Disable the live Rosa terminal dashboard (print standard logs instead)
    #[arg(long)]
    pub no_tui: bool,
    /// Use built-in MTP speculative decoding with this depth (0 = off, 1..=3) instead of DFlash2
    #[arg(long)]
    pub mtp: Option<usize>,
    /// Default output token limit when a request doesn't set max_tokens (default 4096)
    #[arg(long)]
    pub max_tokens: Option<usize>,
    /// Default sampling temperature when a request doesn't set one (0 = deterministic; default 0.7)
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Default nucleus top-p when a request doesn't set one (default 0.95)
    #[arg(long)]
    pub top_p: Option<f32>,
}

#[derive(Args, Debug, Clone)]
pub struct MonitorArgs {
    /// Server base URL or telemetry endpoint (default: http://127.0.0.1:8089)
    #[arg(long, default_value = "http://127.0.0.1:8089")]
    pub url: String,
    /// Preview the Rosa dashboard with sample telemetry (no running server required)
    #[arg(long)]
    pub demo: bool,
}

#[derive(Args, Debug, Clone)]
pub struct PullArgs {
    /// Model to download: `qwen4` or `flash-next`
    pub model: String,
    /// Directory where models are stored (default: saved preference or ~/models)
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    /// Skip downloading the DFlash2 fast-mode drafter
    #[arg(long)]
    pub no_draft: bool,
}

#[derive(Args, Debug, Clone)]
pub struct ModelsArgs {
    /// Directory where models are stored (default: saved preference or ~/models)
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct ConfigArgs {
    /// Set default models directory
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    /// Set default bind host (e.g. 127.0.0.1 or 0.0.0.0)
    #[arg(long)]
    pub host: Option<String>,
    /// Set default port
    #[arg(long)]
    pub port: Option<u16>,
    /// Reset saved configuration to defaults
    #[arg(long)]
    pub reset: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub tagline: &'static str,
    pub folder_name: &'static str,
    pub hf_repo: &'static str,
    pub draft_folder_name: &'static str,
    pub draft_hf_repo: &'static str,
    pub disk_gb: u64,
    pub draft_size_label: &'static str,
    pub ram_gib: u64,
}

pub const MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "qwen4",
        display_name: "Qwen4-35B-A3B",
        tagline: "Fast coding (recommended)",
        folder_name: "Qwen4-35B-A3B-NVFP4",
        hf_repo: "nvidia/Qwen4-35B-A3B-NVFP4",
        draft_folder_name: "Qwen4-35B-A3B-Dflash2",
        draft_hf_repo: "RadixArk/Qwen4-35B-A3B-Dflash2",
        disk_gb: 47,
        draft_size_label: "~0.8 GB",
        ram_gib: 47,
    },
    ModelSpec {
        id: "flash-next",
        display_name: "Qwen3.8-Flash-Next",
        tagline: "Larger, smarter model",
        folder_name: "Qwen3.8-Flash-Next-NVFP4",
        hf_repo: "nvidia/Qwen3.8-Flash-Next-NVFP4",
        draft_folder_name: "Qwen3.8-Flash-Next-DFlash2",
        draft_hf_repo: "incoai/Qwen3.8-Flash-Next-DFlash2",
        disk_gb: 136,
        draft_size_label: "~1.2 GB",
        ram_gib: 97,
    },
    ModelSpec {
        id: "decision",
        display_name: "Nemotron-3.5-Decision-8B",
        tagline: "Fast 8B classifier & router (/v1/systemone)",
        folder_name: "NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        hf_repo: "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        draft_folder_name: "",
        draft_hf_repo: "",
        disk_gb: 7,
        draft_size_label: "none",
        ram_gib: 8,
    },
    ModelSpec {
        id: "nemochonk",
        display_name: "NemoChonk-Nano-95B",
        tagline: "Mistral 5 95B-A7B MXFP4 hybrid (1M × 4 slots, MTP-3)",
        folder_name: "NemoChonk-Nano-95B-A7B-Preview",
        hf_repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        draft_folder_name: "",
        draft_hf_repo: "",
        disk_gb: 64,
        draft_size_label: "built-in MTP-3",
        ram_gib: 110,
    },
    ModelSpec {
        id: "muse",
        display_name: "Muse-Glimmer-1.5-30B",
        tagline: "Meta dense 30B NVFP4 with reasoning (DFlash2-16, 1 slot)",
        folder_name: "Muse-Glimmer-1.5-30B-NVFP4",
        hf_repo: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        draft_folder_name: "Muse-Glimmer-1.5-30B-NVFP4-assistant",
        draft_hf_repo: "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
        disk_gb: 17,
        draft_size_label: "~1.8 GB",
        // measured: ~34 GiB device memory at the 131K default (NVFP4 weights are held in two
        // layouts, ~30 GB) + headroom
        ram_gib: 36,
    },
];

// --- Minimal ANSI styling (auto-disabled when stdout is not a TTY or NO_COLOR is set) ---
struct Style {
    color: bool,
}

impl Style {
    fn detect() -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some();
        Self {
            color: !no_color && io::stdout().is_terminal(),
        }
    }

    fn wrap(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    fn bold(&self, s: &str) -> String { self.wrap("1", s) }
    fn dim(&self, s: &str) -> String { self.wrap("2", s) }
    fn green(&self, s: &str) -> String { self.wrap("32", s) }
    fn yellow(&self, s: &str) -> String { self.wrap("33", s) }
    fn cyan(&self, s: &str) -> String { self.wrap("36", s) }
    fn bold_green(&self, s: &str) -> String { self.wrap("1;32", s) }

    fn status_pill(&self, status: DownloadStatus, with_draft: bool) -> String {
        match status {
            DownloadStatus::Ready if with_draft => self.green("● ready (DFlash2)"),
            DownloadStatus::Ready => self.green("● ready"),
            DownloadStatus::Incomplete => self.yellow("◐ partial (will resume)"),
            DownloadStatus::NotDownloaded => self.dim("○ not downloaded"),
        }
    }
}

pub fn lookup_model(name: &str) -> Option<&'static ModelSpec> {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "qwen4" | "qwen4-35b" | "qwen4-35b-a3b" | "qwen4-35b-a3b-nvfp4" => Some(&MODEL_CATALOG[0]),
        "flash-next" | "flashnext" | "qwen3.8" | "qwen3.8-flash-next" | "qwen3.8-flash-next-nvfp4" => {
            Some(&MODEL_CATALOG[1])
        }
        "decision" | "nemotron-decision" | "nemotron-3.5-decision-8b" | "nvidia-nemotron-3.5-decision-8b-nvfp4" => {
            Some(&MODEL_CATALOG[2])
        }
        "nemochonk" | "nemochonk-nano-95b" | "nemochonk-nano-95b-a7b-preview" | "mistral5" | "mistral-5" => {
            Some(&MODEL_CATALOG[3])
        }
        "muse" | "muse-glimmer" | "muse-glimmer-1.5" | "muse-glimmer-1.5-30b" | "muse-glimmer-1.5-30b-nvfp4" => {
            Some(&MODEL_CATALOG[4])
        }
        _ => None,
    }
}

fn default_prefix_cache() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserConfig {
    pub models_dir: PathBuf,
    pub last_model: Option<String>,
    pub host: String,
    pub port: u16,
    #[serde(default)]
    pub max_context: Option<usize>,
    #[serde(default)]
    pub max_slots: Option<usize>,
    #[serde(default = "default_prefix_cache")]
    pub prefix_cache: bool,
    /// Speculative decoding: None = recommended per model, "mtp" = built-in MTP, "off" = none.
    #[serde(default)]
    pub spec_mode: Option<String>,
    /// MTP depth (1..=3) when `spec_mode == "mtp"`; None = model default.
    #[serde(default)]
    pub mtp_depth: Option<usize>,
    /// Default output token limit; None = 4096.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Default sampling temperature; None = 0.7.
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub setup_completed: bool,
}

/// Generation preferences that shape `ServeArgs` (speculative decoding, output limit, temperature).
#[derive(Debug, Clone, Default)]
pub struct GenPrefs {
    pub spec_mode: Option<String>,
    pub mtp_depth: Option<usize>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub no_draft: bool,
    pub no_suffix: bool,
    /// When true (explicit CLI flags via `tortoise run`), fields take precedence over env vars.
    /// When false (saved `UserConfig` in guided mode), env vars take precedence over saved prefs.
    pub from_cli: bool,
}

impl GenPrefs {
    pub fn from_config(cfg: &UserConfig) -> Self {
        Self {
            spec_mode: cfg.spec_mode.clone(),
            mtp_depth: cfg.mtp_depth,
            max_tokens: cfg.max_tokens,
            temperature: cfg.temperature,
            top_p: None,
            no_draft: false,
            no_suffix: false,
            from_cli: false,
        }
    }

    pub fn from_run_args(ra: &RunArgs) -> Self {
        Self {
            spec_mode: ra.mtp.map(|k| if k == 0 { "off".to_string() } else { "mtp".to_string() }),
            mtp_depth: ra.mtp.filter(|&k| k > 0),
            max_tokens: ra.max_tokens,
            temperature: ra.temperature,
            top_p: ra.top_p,
            no_draft: ra.no_draft,
            no_suffix: ra.no_suffix,
            from_cli: true,
        }
    }
}

/// Setup step: show recommended generation settings, let the user keep or change them.
fn ask_generation_settings(
    prompter: &mut Prompter,
    st: &Style,
    cfg: &mut UserConfig,
    model_id: &str,
    total_steps: usize,
) -> Result<()> {
    let cur_max = cfg.max_tokens.unwrap_or(crate::gen_defaults::DEFAULT_MAX_TOKENS);
    let cur_temp = cfg.temperature.unwrap_or(crate::gen_defaults::DEFAULT_TEMPERATURE);
    println!();
    println!("  {}  {}", st.bold("Generation"), st.dim(&format!("(5/{total_steps})")));
    println!(
        "    {:<22} {}",
        "Speculative decoding",
        spec_label_for(model_id, cfg.spec_mode.as_deref(), cfg.mtp_depth)
    );
    println!(
        "    {:<22} {} {}",
        "Output limit",
        format!("{cur_max} tokens"),
        st.dim("(when a request doesn't set max_tokens)")
    );
    println!(
        "    {:<22} {} {}",
        "Temperature",
        cur_temp,
        st.dim("(0 = deterministic; requests can override)")
    );
    if prompter.yes_no("  Keep these?", true)? {
        return Ok(());
    }

    // Speculative decoding
    println!();
    println!("  {}", st.bold("Speculative decoding"));
    let options: Vec<(&str, &str, Option<&str>, Option<usize>)> = if model_id == "muse" {
        vec![
            ("DFlash2 (default)", "16-token block drafter, fastest", None, None),
            ("Off", "plain decoding", Some("off"), None),
        ]
    } else if model_id == "nemochonk" {
        vec![
            ("MTP-2 (default)", "balanced speed for 1–2 users", None, None),
            ("MTP-3", "fastest for a single user", Some("mtp"), Some(3)),
            ("MTP-1", "lighter drafting", Some("mtp"), Some(1)),
            ("Off", "plain decoding", Some("off"), None),
        ]
    } else {
        vec![
            ("DFlash2 + Suffix (default)", "fastest; uses the small drafter model", None, None),
            ("MTP + Suffix", "built-in, no drafter download", Some("mtp"), None),
            ("Off", "plain decoding", Some("off"), None),
        ]
    };
    for (i, (label, detail, _, _)) in options.iter().enumerate() {
        println!("    {}) {:<28} {}", i + 1, label, st.dim(detail));
    }
    let spec_choice = prompter.ask("  Choice [1]:", "1")?;
    let idx = spec_choice
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&i| i >= 1 && i <= options.len())
        .unwrap_or(1);
    cfg.spec_mode = options[idx - 1].2.map(str::to_string);
    cfg.mtp_depth = options[idx - 1].3;

    // Output limit
    let def_max = cur_max.to_string();
    let max_raw = prompter.ask(&format!("  Output limit in tokens [{def_max}]:"), &def_max)?;
    cfg.max_tokens = match max_raw.trim().replace(['_', ','], "").parse::<usize>() {
        Ok(n) if n >= 1 && n != crate::gen_defaults::DEFAULT_MAX_TOKENS => Some(n),
        Ok(n) if n == crate::gen_defaults::DEFAULT_MAX_TOKENS => None,
        _ => cfg.max_tokens,
    };

    // Temperature
    let def_temp = cur_temp.to_string();
    let temp_raw = prompter.ask(&format!("  Temperature 0–2 [{def_temp}]:"), &def_temp)?;
    cfg.temperature = match temp_raw.trim().replace(',', ".").parse::<f32>() {
        Ok(t) if t.is_finite() && (0.0..=2.0).contains(&t) => {
            if (t - crate::gen_defaults::DEFAULT_TEMPERATURE).abs() < 1e-6 { None } else { Some(t) }
        }
        _ => cfg.temperature,
    };
    Ok(())
}

/// Human-readable speculative decoding label for a model id + saved preferences.
fn spec_label_for(model_id: &str, spec_mode: Option<&str>, mtp_depth: Option<usize>) -> String {
    let default_k = match model_id {
        "nemochonk" => 2,
        "flash-next" => 3,
        _ => 1,
    };
    match (model_id, spec_mode) {
        (_, Some("off")) => "Off (plain decoding)".to_string(),
        ("muse", _) => "DFlash2 (block 16)".to_string(),
        ("nemochonk", _) => format!("MTP-{}", mtp_depth.unwrap_or(default_k).clamp(1, 3)),
        (_, Some("mtp")) => format!("MTP-{} + Suffix", mtp_depth.unwrap_or(default_k).clamp(1, 3)),
        _ => "DFlash2 + Suffix (fastest)".to_string(),
    }
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            last_model: None,
            host: "0.0.0.0".to_string(),
            port: 8089,
            max_context: None,
            max_slots: None,
            prefix_cache: true,
            spec_mode: None,
            mtp_depth: None,
            max_tokens: None,
            temperature: None,
            setup_completed: false,
        }
    }
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            return expand_tilde(&env_dir);
        }
    }
    home_dir().join("models")
}

pub fn config_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("tortoise").join("config.json");
        }
    }
    home_dir().join(".config").join("tortoise").join("config.json")
}

pub fn load_config() -> UserConfig {
    let path = config_path();
    if let Ok(text) = fs::read_to_string(&path) {
        if let Ok(mut cfg) = serde_json::from_str::<UserConfig>(&text) {
            if let Ok(env_dir) = std::env::var("MODELS_DIR") {
                if !env_dir.trim().is_empty() {
                    cfg.models_dir = expand_tilde(&env_dir);
                }
            }
            return cfg;
        }
    }
    UserConfig::default()
}

pub fn save_config(cfg: &UserConfig) -> Result<()> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(cfg)?;
    fs::write(&path, format!("{json}\n"))?;
    Ok(())
}

pub fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        home_dir()
    } else if let Some(rest) = trimmed.strip_prefix("~/") {
        home_dir().join(rest)
    } else {
        PathBuf::from(trimmed)
    }
}

pub fn display_path(p: &Path) -> String {
    let home = home_dir();
    if let Ok(stripped) = p.strip_prefix(&home) {
        if stripped.as_os_str().is_empty() {
            "~".to_string()
        } else {
            format!("~/{}", stripped.display())
        }
    } else {
        p.display().to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadStatus {
    Ready,
    Incomplete,
    NotDownloaded,
}

fn has_model_manifest(dir: &Path) -> bool {
    dir.join("config.json").is_file() || dir.join("params.json").is_file()
}

fn is_ready_model_dir(dir: &Path) -> bool {
    dir.is_dir() && has_model_manifest(dir) && !dir.join(".tortoise-downloading").exists()
}

fn resolve_hf_cache_snapshot(hf_repo: &str) -> Option<PathBuf> {
    let env_nonempty = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    let hub_root = if let Some(hub) = env_nonempty("HF_HUB_CACHE") {
        expand_tilde(&hub)
    } else if let Some(hf_home) = env_nonempty("HF_HOME") {
        expand_tilde(&hf_home).join("hub")
    } else {
        home_dir().join(".cache/huggingface/hub")
    };
    let repo_cache = hub_root.join(format!("models--{}", hf_repo.replace('/', "--")));
    let snapshots_dir = repo_cache.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }
    if let Ok(rev) = fs::read_to_string(repo_cache.join("refs/main")) {
        let rev = rev.trim();
        if !rev.is_empty() {
            let candidate = snapshots_dir.join(rev);
            if is_ready_model_dir(&candidate) {
                return Some(candidate);
            }
        }
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(&snapshots_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    entries.into_iter().find(|p| is_ready_model_dir(p))
}

/// Locate an existing model folder across common layouts:
/// 1) `./<folder_name>` or `./<hf_repo>`
/// 2) `<models_dir>/<folder_name>` (flat)
/// 3) `<models_dir>/<hf_repo>` (org-grouped, e.g. `~/models/nvidia/<folder>`)
/// 4) `<models_dir>/*/<folder_name>` (any 1-level org subfolder)
/// 5) Standard Hugging Face Hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`)
/// Falls back to `<models_dir>/<folder_name>` as the default download target.
pub fn resolve_model_folder(
    models_dir: &Path,
    folder_name: &str,
    hf_repo: Option<&str>,
) -> PathBuf {
    let local = PathBuf::from(".").join(folder_name);
    if is_ready_model_dir(&local) {
        return local;
    }
    if let Some(repo) = hf_repo {
        let local_repo = PathBuf::from(".").join(repo);
        if is_ready_model_dir(&local_repo) {
            return local_repo;
        }
    }

    let flat = models_dir.join(folder_name);
    if is_ready_model_dir(&flat) {
        return flat;
    }

    if let Some(repo) = hf_repo {
        let org_grouped = models_dir.join(repo);
        if is_ready_model_dir(&org_grouped) {
            return org_grouped;
        }
    }

    if let Ok(read_dir) = fs::read_dir(models_dir) {
        let mut subdirs: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        for sub in subdirs {
            let candidate = sub.join(folder_name);
            if is_ready_model_dir(&candidate) {
                return candidate;
            }
        }
    }

    if let Some(repo) = hf_repo {
        if let Some(snap) = resolve_hf_cache_snapshot(repo) {
            return snap;
        }
    }

    flat
}

pub fn model_status(dir: &Path) -> DownloadStatus {
    if dir.join(".tortoise-downloading").exists() {
        DownloadStatus::Incomplete
    } else if has_model_manifest(dir) {
        DownloadStatus::Ready
    } else {
        DownloadStatus::NotDownloaded
    }
}

pub struct HardwareInfo {
    pub gpu_name: Option<String>,
    pub gpu_vram_gib: Option<u64>,
    pub compute_cap: Option<String>,
    pub system_ram_gib: Option<u64>,
}

pub fn detect_hardware() -> HardwareInfo {
    let mut gpu_name = None;
    let mut gpu_vram_gib = None;
    let mut compute_cap = None;

    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(first_line) = stdout.lines().next() {
                let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
                if let Some(name) = parts.first() {
                    if !name.is_empty() {
                        gpu_name = Some((*name).to_string());
                    }
                }
                if let Some(mem) = parts.get(1) {
                    if let Ok(mib) = mem.parse::<u64>() {
                        gpu_vram_gib = Some((mib + 512) / 1024);
                    }
                }
                if let Some(cc) = parts.get(2) {
                    if !cc.is_empty() {
                        compute_cap = Some((*cc).to_string());
                    }
                }
            }
        }
    }

    let system_ram_gib = fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some((kib + 524_288) / 1_048_576);
            }
        }
        None
    });

    HardwareInfo {
        gpu_name,
        gpu_vram_gib,
        compute_cap,
        system_ram_gib,
    }
}

impl HardwareInfo {
    pub fn effective_gpu_ram_gib(&self) -> Option<u64> {
        self.gpu_vram_gib.or(self.system_ram_gib)
    }

    pub fn summary_line(&self) -> String {
        match (&self.gpu_name, self.gpu_vram_gib, self.system_ram_gib) {
            (Some(gpu), Some(vram), _) => format!("{gpu} · {vram} GiB VRAM"),
            (Some(gpu), None, Some(ram)) => format!("{gpu} · {ram} GiB RAM"),
            (Some(gpu), None, None) => gpu.clone(),
            (None, _, Some(ram)) => format!("No GPU detected · {ram} GiB RAM"),
            (None, _, None) => "No GPU detected".to_string(),
        }
    }
}

pub fn free_disk_gb(path: &Path) -> Option<u64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            probe = PathBuf::from("/");
            break;
        }
    }
    let out = Command::new("df")
        .args(["-BG", "--output=avail"])
        .arg(&probe)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout.lines().nth(1)?.trim();
    let num = line.trim_end_matches('G').trim();
    num.parse::<u64>().ok()
}

pub fn detect_lan_ip() -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let addr = sock.local_addr().ok()?;
    let ip = addr.ip();
    if ip.is_loopback() || ip.is_unspecified() {
        None
    } else {
        Some(ip.to_string())
    }
}

fn is_interactive(no_prompt_flag: bool) -> bool {
    if no_prompt_flag {
        return false;
    }
    if let Ok(v) = std::env::var("TORTOISE_NO_PROMPT") {
        if !v.is_empty() && v != "0" {
            return false;
        }
    }
    io::stdin().is_terminal() || fs::OpenOptions::new().read(true).open("/dev/tty").is_ok()
}

struct Prompter {
    reader: BufReader<Box<dyn io::Read>>,
}

impl Prompter {
    fn open() -> Result<Self> {
        if let Ok(tty) = fs::OpenOptions::new().read(true).open("/dev/tty") {
            Ok(Self {
                reader: BufReader::new(Box::new(tty)),
            })
        } else {
            Ok(Self {
                reader: BufReader::new(Box::new(io::stdin())),
            })
        }
    }

    fn ask(&mut self, prompt: &str, default: &str) -> Result<String> {
        let mut out = io::stdout();
        write!(out, "{prompt} ")?;
        out.flush()?;
        let mut line = String::new();
        let n = self.reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(default.to_string());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            Ok(default.to_string())
        } else {
            Ok(trimmed.to_string())
        }
    }

    fn yes_no(&mut self, question: &str, default_yes: bool) -> Result<bool> {
        let hint = if default_yes { "[Y/n]" } else { "[y/N]" };
        let def = if default_yes { "y" } else { "n" };
        let ans = self.ask(&format!("{question} {hint}"), def)?;
        Ok(ans.to_ascii_lowercase().starts_with('y'))
    }
}

fn find_hf_cli() -> Option<PathBuf> {
    for bin in ["hf", "huggingface-cli"] {
        if let Ok(out) = Command::new("which").arg(bin).output() {
            if out.status.success() {
                let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !p.is_empty() {
                    return Some(PathBuf::from(p));
                }
            }
        }
        let local = home_dir().join(".local/bin").join(bin);
        if local.is_file() {
            return Some(local);
        }
    }
    None
}

fn ensure_hf_cli(interactive: bool, prompter: Option<&mut Prompter>) -> Result<PathBuf> {
    if let Some(path) = find_hf_cli() {
        return Ok(path);
    }

    println!();
    println!("The Hugging Face CLI (`hf`) is needed to download model weights.");

    let should_install = if interactive {
        if let Some(p) = prompter {
            p.yes_no("Install it now (`pip install --user -U huggingface_hub`)?", true)?
        } else {
            true
        }
    } else {
        true
    };

    if should_install {
        println!("Installing huggingface_hub...");
        let status = Command::new("python3")
            .args(["-m", "pip", "install", "--user", "-U", "huggingface_hub"])
            .status()
            .or_else(|_| {
                Command::new("pip")
                    .args(["install", "--user", "-U", "huggingface_hub"])
                    .status()
            });
        if let Ok(s) = status {
            if s.success() {
                if let Some(path) = find_hf_cli() {
                    return Ok(path);
                }
            }
        }
    }

    bail!("Hugging Face CLI (`hf`) not found. Install it with: pip install -U huggingface_hub")
}

fn download_repo(
    hf_bin: &Path,
    repo: &str,
    target_dir: &Path,
    size_label: &str,
) -> Result<()> {
    fs::create_dir_all(target_dir)
        .with_context(|| format!("failed to create {}", target_dir.display()))?;
    let marker = target_dir.join(".tortoise-downloading");
    fs::write(&marker, b"downloading\n")?;

    println!();
    println!("Downloading {repo} ({size_label})");
    println!("  Destination: {}", display_path(target_dir));
    if let Some(free) = free_disk_gb(target_dir) {
        println!("  Free space:  {free} GB");
    }
    println!("  (Safe to interrupt with Ctrl+C — rerun `tortoise` to resume.)");
    println!();

    let status = Command::new(hf_bin)
        .args(["download", repo, "--local-dir"])
        .arg(target_dir)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("failed to launch {}", hf_bin.display()))?;

    if !status.success() {
        bail!("download of {repo} exited with status {status}");
    }

    let _ = fs::remove_file(&marker);
    Ok(())
}

pub fn build_serve_args_for_dir(
    model_dir: PathBuf,
    models_dir: &Path,
    host: String,
    port: u16,
    max_context_override: Option<usize>,
    max_slots_override: Option<usize>,
    expert_cache_gb: Option<f64>,
    gen: &GenPrefs,
) -> Result<ServeArgs> {
    let spec_off = gen.spec_mode.as_deref() == Some("off");
    let spec_mtp = gen.spec_mode.as_deref() == Some("mtp");
    let no_draft = gen.no_draft || spec_off || spec_mtp;
    let no_suffix = gen.no_suffix || spec_off;
    let cfg_path = model_dir.join("config.json");
    if !has_model_manifest(&model_dir) || model_dir.join(".tortoise-downloading").exists() {
        bail!(
            "Model not found (or download unfinished) in: {}\nRun `tortoise` to download and start a model.",
            model_dir.display()
        );
    }

    let cfg_text = fs::read_to_string(&cfg_path).unwrap_or_default();
    let is_flash_next = cfg_text.contains("\"qwen4_exp\"");
    let is_nemochonk = crate::arch::nemochonk::NemoChonkConfig::is_nemochonk_dir(&model_dir);
    let is_muse = crate::arch::muse::MuseConfig::is_muse_dir(&model_dir);

    let env_opt = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());

    let (
        max_context,
        max_slots,
        dense_dtype,
        hc_dtype,
        lm_head_dtype,
        default_draft_folder,
        default_draft_repo,
        default_mtp,
    ) = if is_muse {
        (
            max_context_override
                .or_else(|| env_opt("MAX_CONTEXT").and_then(|v| v.parse().ok()))
                .unwrap_or(131_072),
            1,
            "nvfp4".to_string(),
            "nvfp4".to_string(),
            "nvfp4".to_string(),
            MODEL_CATALOG[4].draft_folder_name,
            MODEL_CATALOG[4].draft_hf_repo,
            0usize,
        )
    } else if is_nemochonk {
        (
            max_context_override
                .or_else(|| env_opt("MAX_CONTEXT").and_then(|v| v.parse().ok()))
                .unwrap_or(1_048_576),
            max_slots_override
                .or_else(|| env_opt("MAX_SLOTS").and_then(|v| v.parse().ok()))
                .unwrap_or(4),
            env_opt("DENSE_DTYPE").unwrap_or_else(|| "fp8".to_string()),
            env_opt("HC_DTYPE").unwrap_or_else(|| "fp8".to_string()),
            env_opt("LM_HEAD_DTYPE").unwrap_or_else(|| "q2bf16".to_string()),
            "",
            "",
            2usize,
        )
    } else if is_flash_next {
            (
                max_context_override
                    .or_else(|| env_opt("MAX_CONTEXT").and_then(|v| v.parse().ok()))
                    .unwrap_or(270336),
                max_slots_override
                    .or_else(|| env_opt("MAX_SLOTS").and_then(|v| v.parse().ok()))
                    .unwrap_or(8),
                env_opt("DENSE_DTYPE").unwrap_or_else(|| "dual".to_string()),
                env_opt("HC_DTYPE").unwrap_or_else(|| "dual".to_string()),
                env_opt("LM_HEAD_DTYPE").unwrap_or_else(|| "q2bf16".to_string()),
                MODEL_CATALOG[1].draft_folder_name,
                MODEL_CATALOG[1].draft_hf_repo,
                3usize,
            )
        } else {
            (
                max_context_override
                    .or_else(|| env_opt("MAX_CONTEXT").and_then(|v| v.parse().ok()))
                    .unwrap_or(270336),
                max_slots_override
                    .or_else(|| env_opt("MAX_SLOTS").and_then(|v| v.parse().ok()))
                    .unwrap_or(8),
                env_opt("DENSE_DTYPE").unwrap_or_else(|| "dual".to_string()),
                env_opt("HC_DTYPE").unwrap_or_else(|| "dual".to_string()),
                env_opt("LM_HEAD_DTYPE").unwrap_or_else(|| "q2bf16".to_string()),
                MODEL_CATALOG[0].draft_folder_name,
                MODEL_CATALOG[0].draft_hf_repo,
                1usize,
            )
        };

    // Precedence: explicit CLI flags > env vars > saved config > model defaults.
    let gen_mtp = if spec_off {
        Some(0)
    } else if spec_mtp {
        Some(gen.mtp_depth.unwrap_or(default_mtp))
    } else {
        None
    };
    let env_mtp = env_opt("MTP").and_then(|v| v.parse::<usize>().ok());
    let explicit_mtp = if gen.from_cli {
        gen_mtp.or(env_mtp)
    } else {
        env_mtp.or(gen_mtp)
    }
    .map(|k| k.min(3));
    let draft_dir_candidate = env_opt("DRAFT_DIR")
        .map(|s| expand_tilde(&s))
        .unwrap_or_else(|| {
            resolve_model_folder(models_dir, default_draft_folder, Some(default_draft_repo))
        });

    let use_draft = !no_draft
        && !default_draft_repo.is_empty()
        && explicit_mtp.is_none()
        && model_status(&draft_dir_candidate) == DownloadStatus::Ready;

    let draft_dir = if use_draft {
        Some(draft_dir_candidate)
    } else {
        None
    };

    let draft_k = env_opt("DRAFT_K")
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let mtp = if draft_dir.is_some() {
        0
    } else {
        explicit_mtp.unwrap_or(default_mtp)
    };
    let suffix = !no_suffix && env_opt("SUFFIX").map(|v| v != "0").unwrap_or(true);
    let expert_cache_gb = expert_cache_gb
        .or_else(|| env_opt("EXPERT_CACHE_GB").and_then(|v| v.parse().ok()));

    Ok(ServeArgs {
        model_dir,
        draft_dir,
        draft_k,
        mtp: Some(mtp),
        suffix,
        host,
        port,
        max_context,
        max_slots,
        max_stored_responses: 32,
        prefill_chunk_busy: 2048,
        prefill_share: 1.0,
        prefill_batch_tokens: 16384,
        dense_dtype,
        lm_head_dtype,
        hc_dtype,
        ple_dtype: env_opt("PLE_DTYPE").unwrap_or_else(|| "auto".to_string()),
        kv_dtype: env_opt("KV_DTYPE").unwrap_or_else(|| "fp8".to_string()),
        selftest_prefill: false,
        expert_cache_gb,
        print_config: false,
        no_tui: false,
        temperature: {
            let env_t = env_opt("TEMPERATURE").and_then(|v| v.parse().ok());
            if gen.from_cli { gen.temperature.or(env_t) } else { env_t.or(gen.temperature) }
                .unwrap_or(crate::gen_defaults::DEFAULT_TEMPERATURE)
        },
        top_p: {
            let env_p = env_opt("TOP_P").and_then(|v| v.parse().ok());
            if gen.from_cli { gen.top_p.or(env_p) } else { env_p.or(gen.top_p) }
                .unwrap_or(crate::gen_defaults::DEFAULT_TOP_P)
        },
        default_max_tokens: {
            let env_m = env_opt("MAX_TOKENS").and_then(|v| v.parse().ok());
            if gen.from_cli { gen.max_tokens.or(env_m) } else { env_m.or(gen.max_tokens) }
                .unwrap_or(crate::gen_defaults::DEFAULT_MAX_TOKENS)
        },
    })
}

pub fn print_loading_banner(args: &ServeArgs) {
    let st = Style::detect();
    let model_folder = args
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let folder_lower = model_folder.to_ascii_lowercase();
    let is_flash = folder_lower.contains("flash");
    let is_nemochonk = folder_lower.contains("nemochonk") || crate::arch::nemochonk::NemoChonkConfig::is_nemochonk_dir(&args.model_dir);
    let is_decision = folder_lower.contains("decision");
    let is_muse = crate::arch::muse::MuseConfig::is_muse_dir(&args.model_dir);
    let eta = if is_flash {
        "~75-84 s"
    } else if is_nemochonk {
        "~45-50 s"
    } else if is_decision {
        "~14 s"
    } else {
        "~20 s"
    };
    let nemo_label;
    let spec_label = if is_muse {
        if args.draft_dir.is_some() { "DFlash2 (block 16)" } else { "Standard" }
    } else if is_nemochonk {
        // Approximate (env overrides + checkpoint MTP head are resolved at load time).
        nemo_label = crate::nemochonk_api::nemo_mtp_label(
            crate::nemochonk_api::resolve_nemo_mtp_k(args.mtp, true),
        );
        nemo_label.as_str()
    } else if is_decision {
        "Classifier"
    } else if args.draft_dir.is_some() {
        if args.suffix { "DFlash2 + Suffix" } else { "DFlash2" }
    } else if args.mtp.unwrap_or(0) > 0 {
        if args.suffix { "MTP + Suffix" } else { "MTP" }
    } else if args.suffix {
        "Suffix"
    } else {
        "Standard"
    };

    println!();
    println!("  {} {}", st.bold("Starting"), st.cyan(model_folder));
    println!(
        "  {}",
        st.dim(&format!("Weights: {}", display_path(&args.model_dir)))
    );
    let gen_summary = if is_decision {
        String::new()
    } else {
        format!(" · temp {} · {} max tokens", args.temperature, args.default_max_tokens)
    };
    println!(
        "  {}",
        st.dim(&format!(
            "Context {} · {} slots · {}{} · loads in {}",
            args.max_context, args.max_slots, spec_label, gen_summary, eta
        ))
    );
    println!();
}

pub fn print_ready_card(host: &str, port: u16, model_name: &str) {
    let st = Style::detect();
    let lan_url = if host == "0.0.0.0" || host == "::" {
        detect_lan_ip().map(|ip| format!("http://{ip}:{port}/v1"))
    } else {
        None
    };

    let rule = st.dim("────────────────────────────────────────────────────────────");
    println!();
    println!("  {rule}");
    println!("  {}", st.bold_green("✓ Tortoise is ready"));
    println!();
    println!("    {}  {}", st.dim("Model   "), st.bold(model_name));
    println!("    {}  {}", st.dim("Base URL"), st.cyan(&format!("http://localhost:{port}/v1")));
    if let Some(lan) = lan_url {
        println!("    {}  {}", st.dim("LAN URL "), st.cyan(&lan));
    }
    println!("    {}  {} {}", st.dim("API Key "), "tortoise", st.dim("(any value works)"));
    println!();
    println!("    {}  curl http://localhost:{port}/v1/models", st.dim("Test    "));
    println!("    {}  Ctrl+C", st.dim("Stop    "));
    println!("  {rule}");
    println!();
}

pub fn run_models_cmd(args: ModelsArgs) -> Result<()> {
    let st = Style::detect();
    let cfg = load_config();
    let models_dir = args
        .models_dir
        .map(|p| expand_tilde(&p.to_string_lossy()))
        .unwrap_or(cfg.models_dir);

    let free_str = free_disk_gb(&models_dir)
        .map(|gb| format!(" · {gb} GB free"))
        .unwrap_or_default();

    println!();
    println!(
        "  {}  {}",
        st.bold("Models"),
        st.dim(&format!("({}{free_str})", display_path(&models_dir)))
    );
    println!();

    for (i, spec) in MODEL_CATALOG.iter().enumerate() {
        let dir = resolve_model_folder(&models_dir, spec.folder_name, Some(spec.hf_repo));
        let status = model_status(&dir);
        let draft_ready = !spec.draft_folder_name.is_empty()
            && model_status(&resolve_model_folder(
                &models_dir,
                spec.draft_folder_name,
                Some(spec.draft_hf_repo),
            )) == DownloadStatus::Ready;
        println!(
            "    {}) {} {}",
            i + 1,
            st.bold(&format!("{:<20}", spec.display_name)),
            st.status_pill(status, draft_ready)
        );
        let source_line = if status == DownloadStatus::Ready {
            format!("local: {}", display_path(&dir))
        } else {
            format!("hf: {}", spec.hf_repo)
        };
        println!(
            "       {}",
            st.dim(&format!(
                "id: {} · {} GB disk · {} GiB RAM · {}",
                spec.id, spec.disk_gb, spec.ram_gib, source_line
            ))
        );
        println!();
    }

    println!(
        "  {}",
        st.dim("Run `tortoise` for guided setup, or `tortoise run qwen4` to start.")
    );
    println!();
    Ok(())
}

pub fn run_doctor_cmd() -> Result<()> {
    let st = Style::detect();
    let cfg = load_config();
    let hw = detect_hardware();

    println!();
    println!(
        "  {}  {}",
        st.bold("Tortoise Doctor"),
        st.dim(&format!("v{}", env!("CARGO_PKG_VERSION")))
    );
    println!();

    // GPU
    match &hw.gpu_name {
        Some(name) => {
            let cc = hw.compute_cap.as_deref().unwrap_or("unknown");
            let blackwell = cc.starts_with("12.");
            let icon = if blackwell { st.green("✓") } else { st.yellow("!") };
            let note = if blackwell {
                format!("sm_{}, Blackwell", cc.replace('.', ""))
            } else {
                format!("sm_{} — needs Blackwell sm_120/sm_121", cc.replace('.', ""))
            };
            println!("    {icon} {:<9} {} {}", "GPU", name, st.dim(&format!("({note})")));
        }
        None => {
            println!("    {} {:<9} {}", st.yellow("!"), "GPU", "not detected (nvidia-smi failed)");
        }
    }

    // Memory
    if let Some(vram) = hw.gpu_vram_gib {
        println!("    {} {:<9} {vram} GiB VRAM", st.green("✓"), "Memory");
    } else if let Some(ram) = hw.system_ram_gib {
        println!("    {} {:<9} {ram} GiB unified RAM", st.green("✓"), "Memory");
    }

    // Disk
    match free_disk_gb(&cfg.models_dir) {
        Some(gb) => println!(
            "    {} {:<9} {gb} GB free {}",
            st.green("✓"),
            "Disk",
            st.dim(&format!("in {}", display_path(&cfg.models_dir)))
        ),
        None => println!(
            "    {} {:<9} {}",
            st.dim("·"),
            "Disk",
            display_path(&cfg.models_dir)
        ),
    }

    // HF CLI
    match find_hf_cli() {
        Some(p) => println!("    {} {:<9} {}", st.green("✓"), "HF CLI", display_path(&p)),
        None => println!(
            "    {} {:<9} {}",
            st.dim("·"),
            "HF CLI",
            st.dim("not installed (auto-installs on download)")
        ),
    }

    // Port
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    match TcpListener::bind(&bind_addr) {
        Ok(_) => println!(
            "    {} {:<9} {} available {}",
            st.green("✓"),
            "Port",
            cfg.port,
            st.dim(&format!("({})", cfg.host))
        ),
        Err(_) => println!(
            "    {} {:<9} {} in use {}",
            st.yellow("!"),
            "Port",
            cfg.port,
            st.dim(&format!("on {} — override with --port", cfg.host))
        ),
    }

    // Config
    let cfg_p = config_path();
    let cfg_state = if cfg_p.is_file() { "saved" } else { "defaults" };
    println!(
        "    {} {:<9} {} {}",
        st.dim("·"),
        "Config",
        display_path(&cfg_p),
        st.dim(&format!("({cfg_state})"))
    );

    // Models
    println!();
    println!("  {}", st.bold("Models"));
    for spec in MODEL_CATALOG {
        let dir = resolve_model_folder(&cfg.models_dir, spec.folder_name, Some(spec.hf_repo));
        let status = model_status(&dir);
        let fit = match hw.effective_gpu_ram_gib() {
            Some(avail) if avail >= spec.ram_gib + 8 => "fits comfortably",
            Some(avail) if avail >= spec.ram_gib => "fits",
            Some(_) => "tight — use --expert-cache-gb",
            None => "",
        };
        let fit_col = if fit.is_empty() {
            String::new()
        } else {
            format!("  {}", st.dim(&format!("· {fit}")))
        };
        println!(
            "    {:<20} {}{}",
            spec.display_name,
            st.status_pill(status, false),
            fit_col
        );
    }
    println!();

    Ok(())
}

pub fn run_config_cmd(args: ConfigArgs) -> Result<()> {
    if args.reset {
        let path = config_path();
        if path.is_file() {
            fs::remove_file(&path)?;
        }
        println!("Reset configuration to defaults ({}).", display_path(&path));
        return Ok(());
    }

    let mut cfg = load_config();
    let mut changed = false;

    if let Some(dir) = args.models_dir {
        cfg.models_dir = expand_tilde(&dir.to_string_lossy());
        changed = true;
    }
    if let Some(host) = args.host {
        cfg.host = host;
        changed = true;
    }
    if let Some(port) = args.port {
        cfg.port = port;
        changed = true;
    }

    if changed {
        cfg.setup_completed = true;
        save_config(&cfg)?;
        println!("Updated {}.", display_path(&config_path()));
    }

    println!("Current Tortoise configuration ({}):", display_path(&config_path()));
    println!("  models_dir: {}", display_path(&cfg.models_dir));
    println!("  host:       {}", cfg.host);
    println!("  port:       {}", cfg.port);
    println!(
        "  last_model: {}",
        cfg.last_model.as_deref().unwrap_or("(none)")
    );
    Ok(())
}

pub fn run_pull_cmd(args: PullArgs) -> Result<()> {
    let spec = lookup_model(&args.model).ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown model '{}'. Supported models: qwen4, flash-next",
            args.model
        )
    })?;
    let cfg = load_config();
    let models_dir = args
        .models_dir
        .map(|p| expand_tilde(&p.to_string_lossy()))
        .unwrap_or(cfg.models_dir);

    let interactive = is_interactive(false);
    let mut prompter = if interactive { Prompter::open().ok() } else { None };
    let hf_bin = ensure_hf_cli(interactive, prompter.as_mut())?;

    let model_dir = resolve_model_folder(&models_dir, spec.folder_name, Some(spec.hf_repo));
    if model_status(&model_dir) != DownloadStatus::Ready {
        download_repo(&hf_bin, spec.hf_repo, &model_dir, &format!("~{} GB", spec.disk_gb))?;
    } else {
        println!("{} is already downloaded at {}.", spec.display_name, display_path(&model_dir));
    }

    if !args.no_draft {
        let draft_dir =
            resolve_model_folder(&models_dir, spec.draft_folder_name, Some(spec.draft_hf_repo));
        if model_status(&draft_dir) != DownloadStatus::Ready {
            download_repo(&hf_bin, spec.draft_hf_repo, &draft_dir, spec.draft_size_label)?;
        }
    }

    println!();
    println!("Done! Start it anytime with: tortoise run {}", spec.id);
    Ok(())
}

/// Interactive walkthrough (`tortoise` with no args) or direct preset launch (`tortoise run ...`).
/// Returns `Ok(Some(ServeArgs))` when ready to start the engine, or `Ok(None)` if user quit.
pub fn resolve_guided_or_run(run_args: Option<RunArgs>) -> Result<Option<ServeArgs>> {
    let mut cfg = load_config();
    let env_host = std::env::var("HOST").ok().filter(|v| !v.trim().is_empty());
    let env_port = std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok());
    let env_model = std::env::var("MODEL").ok().filter(|v| !v.trim().is_empty());
    let env_model_dir = std::env::var("MODEL_DIR").ok().filter(|v| !v.trim().is_empty());

    // Direct `tortoise run ...` or env-driven launch (e.g. `MODEL=qwen4 tortoise-start`)
    if let Some(ra) = run_args {
        let models_dir = ra
            .models_dir
            .clone()
            .map(|p| expand_tilde(&p.to_string_lossy()))
            .unwrap_or_else(|| cfg.models_dir.clone());
        let host = ra.host.clone().or(env_host).unwrap_or_else(|| cfg.host.clone());
        let port = ra.port.or(env_port).unwrap_or(cfg.port);
        let interactive = is_interactive(ra.no_prompt);

        let target = ra
            .model
            .clone()
            .or(env_model)
            .or_else(|| cfg.last_model.clone())
            .unwrap_or_else(|| "qwen4".to_string());

        let (model_dir, spec_opt) = if let Some(spec) = lookup_model(&target) {
            (
                resolve_model_folder(&models_dir, spec.folder_name, Some(spec.hf_repo)),
                Some(spec),
            )
        } else {
            (expand_tilde(&target), None)
        };

        if let Some(spec) = spec_opt {
            if model_status(&model_dir) != DownloadStatus::Ready {
                let mut prompter = if interactive { Prompter::open().ok() } else { None };
                let hf_bin = ensure_hf_cli(interactive, prompter.as_mut())?;
                download_repo(
                    &hf_bin,
                    spec.hf_repo,
                    &model_dir,
                    &format!("~{} GB", spec.disk_gb),
                )?;
                if !ra.no_draft {
                    let draft_dir = resolve_model_folder(
                        &models_dir,
                        spec.draft_folder_name,
                        Some(spec.draft_hf_repo),
                    );
                    if model_status(&draft_dir) != DownloadStatus::Ready {
                        download_repo(
                            &hf_bin,
                            spec.draft_hf_repo,
                            &draft_dir,
                            spec.draft_size_label,
                        )?;
                    }
                }
            }
            cfg.last_model = Some(spec.id.to_string());
            cfg.models_dir = models_dir.clone();
            cfg.host = host.clone();
            cfg.port = port;
            cfg.setup_completed = true;
            let _ = save_config(&cfg);
        }

        if ra.no_prefix_cache {
            unsafe { std::env::set_var("TORTOISE_PREFIX_CACHE", "0"); }
        } else if std::env::var_os("TORTOISE_PREFIX_CACHE").is_none() && !cfg.prefix_cache {
            unsafe { std::env::set_var("TORTOISE_PREFIX_CACHE", "0"); }
        }

        let serve = build_serve_args_for_dir(
            model_dir,
            &models_dir,
            host,
            port,
            ra.max_context,
            ra.max_slots,
            ra.expert_cache_gb,
            &GenPrefs::from_run_args(&ra),
        )?;
        print_loading_banner(&serve);
        return Ok(Some(serve));
    }

    // If MODEL_DIR or MODEL is set in the environment, skip prompts (backwards compat with start.sh)
    if env_model_dir.is_some() || env_model.is_some() || !is_interactive(false) {
        let models_dir = cfg.models_dir.clone();
        let host = env_host.unwrap_or_else(|| cfg.host.clone());
        let port = env_port.unwrap_or(cfg.port);
        let model_dir = if let Some(dir) = env_model_dir {
            expand_tilde(&dir)
        } else {
            let model_key = env_model
                .or_else(|| cfg.last_model.clone())
                .unwrap_or_else(|| "qwen4".to_string());
            let spec = lookup_model(&model_key).unwrap_or(&MODEL_CATALOG[0]);
            resolve_model_folder(&models_dir, spec.folder_name, Some(spec.hf_repo))
        };
        let serve = build_serve_args_for_dir(
            model_dir,
            &models_dir,
            host,
            port,
            None,
            None,
            None,
            &GenPrefs::default(),
        )?;
        print_loading_banner(&serve);
        return Ok(Some(serve));
    }

    // --- Interactive guided walkthrough -------------------------------------
    let st = Style::detect();
    let hw = detect_hardware();
    let mut prompter = Prompter::open()?;

    let disk_part = free_disk_gb(&cfg.models_dir)
        .map(|gb| format!(" · {gb} GB free"))
        .unwrap_or_default();

    println!();
    println!(
        "  {} {}",
        st.bold("Tortoise"),
        st.dim(&format!("v{}", env!("CARGO_PKG_VERSION")))
    );
    println!("  {}", st.dim(&format!("{}{disk_part}", hw.summary_line())));

    // Fast path for returning users who already have a working last_model
    let mut run_full_setup = !cfg.setup_completed;
    if cfg.setup_completed {
        if let Some(ref last_id) = cfg.last_model {
            if let Some(spec) = lookup_model(last_id) {
                let dir =
                    resolve_model_folder(&cfg.models_dir, spec.folder_name, Some(spec.hf_repo));
                if model_status(&dir) == DownloadStatus::Ready {
                    let host = env_host.clone().unwrap_or_else(|| cfg.host.clone());
                    let port = env_port.unwrap_or(cfg.port);
                    println!();
                    println!(
                        "  {}  {}",
                        st.bold(spec.display_name),
                        st.dim(&format!("http://localhost:{port}/v1"))
                    );
                    let ctx_note = cfg
                        .max_context
                        .map(|c| format!("{}K ctx", c / 1024))
                        .unwrap_or_else(|| "default ctx".to_string());
                    let slots_note = cfg
                        .max_slots
                        .map(|s| format!("{s} slots"))
                        .unwrap_or_else(|| "default slots".to_string());
                    let pc_note = if cfg.prefix_cache { "prefix cache on" } else { "prefix cache off" };
                    let gen_note = if spec.id == "decision" {
                        String::new()
                    } else {
                        format!(
                            " · {} · {} max tok · temp {}",
                            spec_label_for(spec.id, cfg.spec_mode.as_deref(), cfg.mtp_depth),
                            cfg.max_tokens.unwrap_or(crate::gen_defaults::DEFAULT_MAX_TOKENS),
                            cfg.temperature.unwrap_or(crate::gen_defaults::DEFAULT_TEMPERATURE)
                        )
                    };
                    println!(
                        "  {}",
                        st.dim(&format!(
                            "local: {} · {} · {} · {}{}",
                            display_path(&dir),
                            ctx_note,
                            slots_note,
                            pc_note,
                            gen_note
                        ))
                    );
                    println!();
                    println!("    {}  Start {}", st.bold("[Enter]"), spec.display_name);
                    println!("    {}      Change model or settings", st.dim("[c]"));
                    println!("    {}      Quit", st.dim("[q]"));
                    println!();
                    let ans = prompter.ask("  Action [Enter]:", "")?;
                    match ans.to_ascii_lowercase().as_str() {
                        "" | "y" | "yes" | "s" | "start" => {
                            if std::env::var_os("TORTOISE_PREFIX_CACHE").is_none() {
                                unsafe {
                                    std::env::set_var(
                                        "TORTOISE_PREFIX_CACHE",
                                        if cfg.prefix_cache { "1" } else { "0" },
                                    );
                                }
                            }
                            let (ctx_arg, slots_arg) = if spec.id == "decision" {
                                (None, None)
                            } else {
                                (cfg.max_context, cfg.max_slots)
                            };
                            let serve = build_serve_args_for_dir(
                                dir,
                                &cfg.models_dir,
                                host,
                                port,
                                ctx_arg,
                                slots_arg,
                                None,
                                &GenPrefs::from_config(&cfg),
                            )?;
                            print_loading_banner(&serve);
                            return Ok(Some(serve));
                        }
                        "q" | "quit" | "exit" => {
                            println!("  Bye.");
                            return Ok(None);
                        }
                        _ => {
                            run_full_setup = true;
                        }
                    }
                }
            }
        }
    }

    // Step 1: Pick a model
    let qwen4_ready = model_status(&resolve_model_folder(
        &cfg.models_dir,
        MODEL_CATALOG[0].folder_name,
        Some(MODEL_CATALOG[0].hf_repo),
    )) == DownloadStatus::Ready;
    let flash_ready = model_status(&resolve_model_folder(
        &cfg.models_dir,
        MODEL_CATALOG[1].folder_name,
        Some(MODEL_CATALOG[1].hf_repo),
    )) == DownloadStatus::Ready;
    let default_idx = if !qwen4_ready && flash_ready { "2" } else { "1" };

    let total_steps = if run_full_setup { 7 } else { 5 };
    println!();
    println!("  {}  {}", st.bold("Choose a model"), st.dim(&format!("(1/{total_steps})")));
    println!();
    for (i, spec) in MODEL_CATALOG.iter().enumerate() {
        let dir = resolve_model_folder(&cfg.models_dir, spec.folder_name, Some(spec.hf_repo));
        let status = model_status(&dir);
        let ram_note = match hw.effective_gpu_ram_gib() {
            Some(avail) if avail < spec.ram_gib => " · tight RAM",
            _ => "",
        };
        let source_line = if status == DownloadStatus::Ready {
            format!("local: {}", display_path(&dir))
        } else {
            format!("hf: {}", spec.hf_repo)
        };
        println!(
            "    {}) {} {}",
            i + 1,
            st.bold(&format!("{:<20}", spec.display_name)),
            st.status_pill(status, false)
        );
        println!(
            "       {}",
            st.dim(&format!(
                "{} · {} GB{} · {}",
                spec.tagline, spec.disk_gb, ram_note, source_line
            ))
        );
        println!();
    }
    println!("    {}  Quit", st.dim("q)"));
    println!();

    let chosen_spec: &'static ModelSpec = loop {
        let choice = prompter.ask(&format!("  Choice [{default_idx}]:"), default_idx)?;
        let trimmed = choice.trim();
        let lower = trimmed.to_ascii_lowercase();
        if matches!(lower.as_str(), "q" | "quit" | "exit") {
            println!("  Bye.");
            return Ok(None);
        }
        if let Ok(idx) = trimmed.parse::<usize>() {
            if idx >= 1 && idx <= MODEL_CATALOG.len() {
                break &MODEL_CATALOG[idx - 1];
            }
        }
        if let Some(spec) = lookup_model(trimmed) {
            break spec;
        }
        println!("  Please type 1-{}, a model name, or q.", MODEL_CATALOG.len());
    };

    // Step 2 & 3: Context window & Prefix caching (for chat/coding models)
    if chosen_spec.id != "decision" {
        let ctx_presets: &[(&str, &str, Option<usize>)] = match chosen_spec.id {
            "muse" => &[
                ("131K (default)", "131,072 tokens · 1 slot", None),
                ("262K (long)", "262,144 tokens", Some(262_144)),
                ("1M (max)", "1,048,576 tokens", Some(1_048_576)),
            ],
            "nemochonk" => &[
                ("1M (default)", "1,048,576 tokens · 4 slots", None),
                ("262K (less RAM)", "262,144 tokens", Some(262_144)),
                ("131K (compact)", "131,072 tokens", Some(131_072)),
            ],
            "flash-next" => &[
                ("270K (default)", "270,336 tokens · 8 tiered slots", None),
                ("131K (less RAM)", "131,072 tokens", Some(131_072)),
                ("65K (compact)", "65,536 tokens", Some(65_536)),
            ],
            _ => &[
                ("270K (default)", "270,336 tokens", None),
                ("131K (less RAM)", "131,072 tokens", Some(131_072)),
                ("524K (long)", "524,288 tokens", Some(524_288)),
                ("1M (max)", "1,048,576 tokens", Some(1_048_576)),
            ],
        };
        println!();
        println!("  {}  {}", st.bold("Context window"), st.dim(&format!("(2/{total_steps})")));
        for (i, (label, detail, _)) in ctx_presets.iter().enumerate() {
            println!("    {}) {:<20} {}", i + 1, label, st.dim(detail));
        }
        let ctx_choice = prompter.ask("  Choice [1]:", "1")?;
        cfg.max_context = match ctx_choice.trim().parse::<usize>() {
            Ok(idx) if idx >= 1 && idx <= ctx_presets.len() => ctx_presets[idx - 1].2,
            Ok(custom) if custom >= 4096 => Some(custom),
            _ => None,
        };

        // Step 3: Concurrent slots (direct count 1..=8 so typing "3" means 3 slots)
        if chosen_spec.id == "muse" {
            println!();
            println!("  {}  {}", st.bold("Concurrent slots"), st.dim(&format!("(3/{total_steps})")));
            println!("    {}", st.dim("Muse Glimmer serves one request at a time (1 slot); others wait in a queue."));
            cfg.max_slots = None;
        } else {
            let def_slots_label = if chosen_spec.id == "nemochonk" { "4" } else { "8" };
            println!();
            println!("  {}  {}", st.bold("Concurrent slots"), st.dim(&format!("(3/{total_steps})")));
            println!(
                "    {}",
                st.dim(&format!(
                    "Enter 1–8 (1 = lowest VRAM, 4 = balanced, 8 = max multi-agent; default: {def_slots_label})"
                ))
            );
            let slot_choice = prompter.ask(&format!("  Slots [{def_slots_label}]:"), "")?;
            cfg.max_slots = match slot_choice.trim().parse::<usize>() {
                Ok(n) if (1..=8).contains(&n) => Some(n),
                _ => None,
            };
        }

        println!();
        println!("  {}  {}", st.bold("Prefix caching"), st.dim(&format!("(4/{total_steps})")));
        println!(
            "    1) {:<20} {}",
            "Enabled (default)",
            st.dim("instant multi-turn & system-prompt replay")
        );
        println!(
            "    2) {:<20} {}",
            "Disabled",
            st.dim("lower RAM usage, fresh prefill every turn")
        );
        let def_pc = if cfg.prefix_cache { "1" } else { "2" };
        let pc_choice = prompter.ask(&format!("  Choice [{def_pc}]:"), def_pc)?;
        cfg.prefix_cache = pc_choice.trim() != "2";

        // Step 5: Generation (speculative decoding, output limit, temperature)
        ask_generation_settings(&mut prompter, &st, &mut cfg, chosen_spec.id, total_steps)?;
    }

    // Step 5: Models folder (asked on first run or when reconfiguring)
    if run_full_setup {
        println!();
        let current_disp = display_path(&cfg.models_dir);
        let free_hint = free_disk_gb(&cfg.models_dir)
            .map(|gb| format!(" ({gb} GB free)"))
            .unwrap_or_default();
        println!("  {}  {}", st.bold("Models folder"), st.dim(&format!("(6/{total_steps})")));
        let raw_dir = prompter.ask(
            &format!("  Folder [{current_disp}]{free_hint}:"),
            &current_disp,
        )?;
        cfg.models_dir = expand_tilde(&raw_dir);

        if let Some(free) = free_disk_gb(&cfg.models_dir) {
            let model_dir_check = resolve_model_folder(
                &cfg.models_dir,
                chosen_spec.folder_name,
                Some(chosen_spec.hf_repo),
            );
            if model_status(&model_dir_check) != DownloadStatus::Ready && free < chosen_spec.disk_gb + 2 {
                println!(
                    "  {} only {free} GB free in {}, but {} needs ~{} GB.",
                    st.yellow("Warning:"),
                    display_path(&cfg.models_dir),
                    chosen_spec.display_name,
                    chosen_spec.disk_gb
                );
            }
        }

        // Step 6: Network access & Port
        println!();
        let lan_hint = detect_lan_ip()
            .map(|ip| format!("  (http://{ip}:{}/v1)", cfg.port))
            .unwrap_or_default();
        println!("  {}  {}", st.bold("Network & port"), st.dim(&format!("(7/{total_steps})")));
        println!(
            "    1) {:<22} {}",
            "This computer only",
            st.dim(&format!("127.0.0.1:{}", cfg.port))
        );
        println!(
            "    2) {:<22} {}",
            "Local network (LAN)",
            st.dim(&format!("0.0.0.0:{}{lan_hint}", cfg.port))
        );
        let def_net = if cfg.host == "127.0.0.1" { "1" } else { "2" };
        let net_choice = prompter.ask(&format!("  Access [{def_net}]:"), def_net)?;
        cfg.host = if net_choice.trim() == "1" {
            "127.0.0.1".to_string()
        } else {
            "0.0.0.0".to_string()
        };
        let def_port = cfg.port.to_string();
        let port_raw = prompter.ask(&format!("  Port [{def_port}]:"), &def_port)?;
        if let Ok(p) = port_raw.trim().parse::<u16>() {
            if p > 0 {
                cfg.port = p;
            }
        }
    }

    // Download model (+ DFlash2 drafter) if missing
    let model_dir = resolve_model_folder(
        &cfg.models_dir,
        chosen_spec.folder_name,
        Some(chosen_spec.hf_repo),
    );
    if model_status(&model_dir) != DownloadStatus::Ready {
        println!();
        let action = if model_status(&model_dir) == DownloadStatus::Incomplete {
            "Resume downloading"
        } else {
            "Download"
        };
        let ok = prompter.yes_no(
            &format!(
                "  {action} {} now (~{} GB + {} fast-mode drafter)?",
                chosen_spec.display_name, chosen_spec.disk_gb, chosen_spec.draft_size_label
            ),
            true,
        )?;
        if !ok {
            println!("  Not downloading. Run `tortoise` again when you're ready.");
            return Ok(None);
        }

        let hf_bin = ensure_hf_cli(true, Some(&mut prompter))?;
        download_repo(
            &hf_bin,
            chosen_spec.hf_repo,
            &model_dir,
            &format!("~{} GB", chosen_spec.disk_gb),
        )?;

        if !chosen_spec.draft_hf_repo.is_empty() && !chosen_spec.draft_folder_name.is_empty() {
            let draft_dir = resolve_model_folder(
                &cfg.models_dir,
                chosen_spec.draft_folder_name,
                Some(chosen_spec.draft_hf_repo),
            );
            if model_status(&draft_dir) != DownloadStatus::Ready {
                download_repo(
                    &hf_bin,
                    chosen_spec.draft_hf_repo,
                    &draft_dir,
                    chosen_spec.draft_size_label,
                )?;
            }
        }
    }

    if chosen_spec.id == "decision" {
        cfg.max_context = None;
        cfg.max_slots = None;
    }
    cfg.last_model = Some(chosen_spec.id.to_string());
    cfg.setup_completed = true;
    let _ = save_config(&cfg);

    if std::env::var_os("TORTOISE_PREFIX_CACHE").is_none() {
        unsafe {
            std::env::set_var(
                "TORTOISE_PREFIX_CACHE",
                if cfg.prefix_cache { "1" } else { "0" },
            );
        }
    }

    let host = env_host.unwrap_or_else(|| cfg.host.clone());
    let port = env_port.unwrap_or(cfg.port);
    let serve = build_serve_args_for_dir(
        model_dir,
        &cfg.models_dir,
        host,
        port,
        cfg.max_context,
        cfg.max_slots,
        None,
        &GenPrefs::from_config(&cfg),
    )?;
    print_loading_banner(&serve);
    Ok(Some(serve))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen_defaults::test_support::lock_global_state;

    struct EnvGuard(Vec<(&'static str, Option<String>)>);
    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            let mut prev = Vec::with_capacity(vars.len());
            for &(k, v) in vars {
                prev.push((k, std::env::var(k).ok()));
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
            Self(prev)
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, v) in self.0.drain(..) {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    fn make_temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tortoise_cli_test_{}_{}_{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_ready_qwen_dir(dir: &Path, is_flash_next: bool) {
        fs::create_dir_all(dir).unwrap();
        let cfg = if is_flash_next {
            r#"{"model_type":"qwen4_exp"}"#
        } else {
            r#"{"model_type":"qwen4"}"#
        };
        fs::write(dir.join("config.json"), cfg).unwrap();
        fs::write(dir.join("model.safetensors"), b"stub").unwrap();
    }

    fn write_ready_nemochonk_dir(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("params.json"),
            r#"{"hybrid_layer_pattern":"G","gdp":{"num_householder":3},"wide_residual":{}}"#,
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), b"stub").unwrap();
    }

    #[test]
    fn build_serve_args_muse_defaults_draft_and_off() {
        let _lock = lock_global_state();
        let _env = EnvGuard::set(&[("MTP", None), ("DRAFT_DIR", None), ("MAX_CONTEXT", None), ("MAX_SLOTS", None)]);
        let root = make_temp_dir("muse_def");
        let model_dir = root.join(MODEL_CATALOG[4].folder_name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#).unwrap();
        fs::write(model_dir.join("model.safetensors"), b"stub").unwrap();
        let draft_dir = root.join(MODEL_CATALOG[4].draft_folder_name);
        fs::create_dir_all(&draft_dir).unwrap();
        fs::write(draft_dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(draft_dir.join("model.safetensors"), b"stub").unwrap();

        let s = build_serve_args_for_dir(model_dir.clone(), &root, "127.0.0.1".into(), 8089, None, None, None, &GenPrefs::default()).unwrap();
        assert_eq!(s.max_context, 131_072);
        assert_eq!(s.max_slots, 1);
        assert_eq!(s.draft_dir.as_deref(), Some(draft_dir.as_path()));

        let off = build_serve_args_for_dir(
            model_dir, &root, "127.0.0.1".into(), 8089, None, None, None,
            &GenPrefs { spec_mode: Some("off".into()), from_cli: true, ..Default::default() },
        )
        .unwrap();
        assert!(off.draft_dir.is_none());
        assert_eq!(off.mtp, Some(0));
        assert_eq!(lookup_model("muse").map(|m| m.id), Some("muse"));
        assert_eq!(spec_label_for("muse", None, None), "DFlash2 (block 16)");
    }

    #[test]
    fn spec_label_for_all_models_and_modes() {
        assert_eq!(spec_label_for("qwen4", None, None), "DFlash2 + Suffix (fastest)");
        assert_eq!(spec_label_for("qwen4", Some("mtp"), None), "MTP-1 + Suffix");
        assert_eq!(spec_label_for("qwen4", Some("mtp"), Some(3)), "MTP-3 + Suffix");
        assert_eq!(spec_label_for("qwen4", Some("mtp"), Some(9)), "MTP-3 + Suffix");
        assert_eq!(spec_label_for("qwen4", Some("off"), None), "Off (plain decoding)");

        assert_eq!(spec_label_for("flash-next", Some("mtp"), None), "MTP-3 + Suffix");
        assert_eq!(spec_label_for("nemochonk", None, None), "MTP-2");
        assert_eq!(spec_label_for("nemochonk", Some("mtp"), Some(3)), "MTP-3");
        assert_eq!(spec_label_for("nemochonk", Some("mtp"), Some(0)), "MTP-1");
        assert_eq!(spec_label_for("nemochonk", Some("off"), None), "Off (plain decoding)");
    }

    #[test]
    fn user_config_serde_is_backward_compatible() {
        let old_json = r#"{
            "models_dir": "/tmp/models",
            "last_model": "qwen4",
            "host": "127.0.0.1",
            "port": 8089,
            "setup_completed": true
        }"#;
        let cfg: UserConfig = serde_json::from_str(old_json).unwrap();
        assert_eq!(cfg.last_model.as_deref(), Some("qwen4"));
        assert!(cfg.prefix_cache);
        assert_eq!(cfg.spec_mode, None);
        assert_eq!(cfg.mtp_depth, None);
        assert_eq!(cfg.max_tokens, None);
        assert_eq!(cfg.temperature, None);
    }

    #[test]
    fn build_serve_args_qwen4_mtp_env_and_cli_precedence() {
        let _lock = lock_global_state();
        let _env = EnvGuard::set(&[
            ("MTP", None),
            ("TEMPERATURE", None),
            ("TOP_P", None),
            ("MAX_TOKENS", None),
            ("DRAFT_DIR", None),
            ("SUFFIX", None),
        ]);

        let root = make_temp_dir("qwen4_prec");
        let model_dir = root.join(MODEL_CATALOG[0].folder_name);
        let draft_dir = root.join(MODEL_CATALOG[0].draft_folder_name);
        write_ready_qwen_dir(&model_dir, false);
        write_ready_qwen_dir(&draft_dir, false);

        // Default with ready DFlash2 draft: uses DFlash2 + Suffix, mtp = 0
        let s_def = build_serve_args_for_dir(
            model_dir.clone(),
            &root,
            "127.0.0.1".into(),
            8089,
            None,
            None,
            None,
            &GenPrefs::default(),
        )
        .unwrap();
        assert!(s_def.draft_dir.is_some());
        assert_eq!(s_def.mtp, Some(0));
        assert!(s_def.suffix);
        assert_eq!(s_def.temperature, crate::gen_defaults::DEFAULT_TEMPERATURE);
        assert_eq!(s_def.top_p, crate::gen_defaults::DEFAULT_TOP_P);
        assert_eq!(s_def.default_max_tokens, crate::gen_defaults::DEFAULT_MAX_TOKENS);

        // Env MTP=1 disables DFlash2 on Qwen4 too (not just flash-next!)
        {
            let _e = EnvGuard::set(&[
                ("MTP", Some("1")),
                ("TEMPERATURE", Some("0.2")),
                ("TOP_P", Some("0.8")),
                ("MAX_TOKENS", Some("2048")),
            ]);
            let s_env = build_serve_args_for_dir(
                model_dir.clone(),
                &root,
                "127.0.0.1".into(),
                8089,
                None,
                None,
                None,
                &GenPrefs::default(),
            )
            .unwrap();
            assert!(s_env.draft_dir.is_none());
            assert_eq!(s_env.mtp, Some(1));
            assert_eq!(s_env.temperature, 0.2);
            assert_eq!(s_env.top_p, 0.8);
            assert_eq!(s_env.default_max_tokens, 2048);

            // Explicit CLI flags (from_cli = true) override env vars!
            let cli_prefs = GenPrefs {
                spec_mode: Some("off".into()),
                mtp_depth: None,
                max_tokens: Some(8192),
                temperature: Some(0.0),
                top_p: Some(0.9),
                no_draft: false,
                no_suffix: false,
                from_cli: true,
            };
            let s_cli = build_serve_args_for_dir(
                model_dir.clone(),
                &root,
                "127.0.0.1".into(),
                8089,
                None,
                None,
                None,
                &cli_prefs,
            )
            .unwrap();
            assert!(s_cli.draft_dir.is_none());
            assert_eq!(s_cli.mtp, Some(0));
            assert!(!s_cli.suffix);
            assert_eq!(s_cli.temperature, 0.0);
            assert_eq!(s_cli.top_p, 0.9);
            assert_eq!(s_cli.default_max_tokens, 8192);

            // Saved UserConfig (from_cli = false) lets env vars override saved config!
            let cfg_prefs = GenPrefs {
                spec_mode: Some("off".into()),
                mtp_depth: None,
                max_tokens: Some(8192),
                temperature: Some(0.0),
                top_p: None,
                no_draft: false,
                no_suffix: false,
                from_cli: false,
            };
            let s_cfg = build_serve_args_for_dir(
                model_dir.clone(),
                &root,
                "127.0.0.1".into(),
                8089,
                None,
                None,
                None,
                &cfg_prefs,
            )
            .unwrap();
            assert_eq!(s_cfg.mtp, Some(1));
            assert_eq!(s_cfg.temperature, 0.2);
            assert_eq!(s_cfg.default_max_tokens, 2048);
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_serve_args_nemochonk_defaults_and_mtp_override() {
        let _lock = lock_global_state();
        let _env = EnvGuard::set(&[
            ("MTP", None),
            ("TEMPERATURE", None),
            ("TOP_P", None),
            ("MAX_TOKENS", None),
        ]);

        let root = make_temp_dir("nemochonk_def");
        let model_dir = root.join(MODEL_CATALOG[2].folder_name);
        write_ready_nemochonk_dir(&model_dir);

        let s_def = build_serve_args_for_dir(
            model_dir.clone(),
            &root,
            "127.0.0.1".into(),
            8089,
            None,
            None,
            None,
            &GenPrefs::default(),
        )
        .unwrap();
        assert_eq!(s_def.max_context, 1_048_576);
        assert_eq!(s_def.max_slots, 4);
        assert_eq!(s_def.mtp, Some(2));
        assert!(s_def.draft_dir.is_none());

        let s_mtp3 = build_serve_args_for_dir(
            model_dir.clone(),
            &root,
            "127.0.0.1".into(),
            8089,
            None,
            None,
            None,
            &GenPrefs {
                spec_mode: Some("mtp".into()),
                mtp_depth: Some(3),
                from_cli: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s_mtp3.mtp, Some(3));

        let _ = fs::remove_dir_all(&root);
    }
}
