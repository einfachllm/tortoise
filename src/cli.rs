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
    long_about = "Tortoise — fast local AI inference engine for NVIDIA Blackwell GPUs.\n\nRun `tortoise` with no arguments for the interactive guided setup and launcher.\nRun `tortoise <model>` (e.g. `tortoise muse`) to start a model with its saved profile.",
    after_help = "Models: qwen4, flash-next, nemochonk, muse, decision — `tortoise muse` is short for `tortoise run muse`."
)]
pub struct Cli {
    /// Use this config file instead of ~/.config/tortoise/config.json (or set TORTOISE_CONFIG)
    #[arg(long, global = true, value_name = "FILE")]
    pub config: Option<PathBuf>,
    /// Open the live Rosa dashboard for the running server (same as `tortoise monitor`)
    #[arg(
        long,
        value_name = "on|off",
        num_args = 0..=1,
        default_missing_value = "on",
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    pub monitor: Option<bool>,
    #[command(subcommand)]
    pub command: Option<CliCommand>,
}

#[derive(Subcommand, Debug)]
pub enum CliCommand {
    /// Start a model with optimal presets (downloads it first if missing)
    Run(RunArgs),
    /// `tortoise <model> [flags]` — shortcut for `tortoise run <model> [flags]`
    #[command(external_subcommand)]
    Shortcut(Vec<String>),
    /// Download a supported model (and its DFlash2 fast-mode drafter)
    Pull(PullArgs),
    /// List supported models and their local download status
    #[command(visible_alias = "ls")]
    Models(ModelsArgs),
    /// Update Tortoise to the latest release from GitHub
    #[command(alias = "upgrade")]
    Update(UpdateArgs),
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
    /// Model name (`qwen4`, `flash-next`, `nemochonk`, `muse`, `decision`) or path to a local model folder
    pub model: Option<String>,
    /// Optional Bearer API key required on all endpoints except `/health` (or set `TORTOISE_API_KEY`)
    #[arg(long)]
    pub api_key: Option<String>,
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
    /// Muse: default top-k when a request doesn't set one (default 64; 0 = off)
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Muse: default reasoning effort (low, medium, high, xhigh; default xhigh)
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Muse: DFlash2 draft block size (2..=16; default 16)
    #[arg(long)]
    pub draft_block: Option<usize>,
}

/// `tortoise <model> [flags]`: the same flags as `tortoise run`.
#[derive(Parser, Debug)]
#[command(name = "tortoise <model>", no_binary_name = true)]
struct ShortcutCli {
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    #[command(flatten)]
    run: RunArgs,
}

/// Turns `tortoise <model> [flags]` into `RunArgs` (+ an optional `--config` given after the model).
pub fn parse_shortcut(argv: &[String]) -> Result<(RunArgs, Option<PathBuf>)> {
    let (target, rest) = argv.split_first().context("missing model name")?;
    let looks_like_path = target.contains('/') || target.starts_with('.') || target.starts_with('~');
    if lookup_model(target).is_none() && !looks_like_path {
        bail!(
            "unknown command or model '{target}'. Models: qwen4, flash-next, nemochonk, muse, decision. Run `tortoise --help` for commands."
        );
    }
    let parsed = match ShortcutCli::try_parse_from(rest) {
        Ok(p) => p,
        Err(e) => e.exit(),
    };
    if let Some(extra) = parsed.run.model.as_deref() {
        bail!("unexpected argument '{extra}' after model '{target}'");
    }
    let mut run = parsed.run;
    run.model = Some(target.clone());
    Ok((run, parsed.config))
}

#[derive(Args, Debug, Clone)]
pub struct MonitorArgs {
    /// Server base URL or telemetry endpoint (default: saved host and port from config)
    #[arg(long)]
    pub url: Option<String>,
    /// Preview the Rosa dashboard with sample telemetry (no running server required)
    #[arg(long)]
    pub demo: bool,
}

fn monitor_url_for(host: &str, port: u16) -> String {
    let host = host.trim();
    let host = match host {
        "" | "0.0.0.0" | "::" | "::0" => "127.0.0.1",
        h => h,
    };
    if host.contains(':') {
        format!("http://[{host}]:{port}")
    } else {
        format!("http://{host}:{port}")
    }
}

/// Default URL for `tortoise monitor`: the saved host/port (HOST/PORT env vars win, like the server).
pub fn default_monitor_url() -> String {
    let cfg = load_config().unwrap_or_default();
    let host = std::env::var("HOST")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or(cfg.host);
    let port = std::env::var("PORT")
        .ok()
        .and_then(|v| v.trim().parse::<u16>().ok())
        .unwrap_or(cfg.port);
    monitor_url_for(&host, port)
}

#[derive(Args, Debug, Clone)]
pub struct PullArgs {
    /// Model to download: `qwen4`, `flash-next`, `nemochonk`, `muse`, or `decision`
    pub model: String,
    /// Directory where models are stored (default: saved preference or ~/models)
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    /// Skip downloading the DFlash2 fast-mode drafter
    #[arg(long)]
    pub no_draft: bool,
}

#[derive(Args, Debug, Clone, Default)]
pub struct UpdateArgs {
    /// Only check whether a newer release is available without installing it
    #[arg(long)]
    pub check: bool,
    /// Reinstall the latest release even if it matches the current version
    #[arg(long)]
    pub force: bool,
    /// Build and install from source (latest main) instead of a prebuilt release binary
    #[arg(long)]
    pub from_source: bool,
}

#[derive(Args, Debug, Clone)]
pub struct ModelsArgs {
    /// Directory where models are stored (default: saved preference or ~/models)
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
#[command(after_help = "Examples:\n  tortoise config                          show global settings and saved model profiles\n  tortoise config muse                     show Muse's effective settings and where each comes from\n  tortoise config muse --temperature 1.0   save a Muse setting\n  tortoise config muse --reset             reset Muse to the built-in defaults\n  tortoise config --reset                  delete the whole config file")]
pub struct ConfigArgs {
    /// Model whose profile to show or change (qwen4, flash-next, nemochonk, muse, decision)
    pub model: Option<String>,
    /// Set default models directory
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    /// Set default bind host (e.g. 127.0.0.1 or 0.0.0.0)
    #[arg(long)]
    pub host: Option<String>,
    /// Set default port
    #[arg(long)]
    pub port: Option<u16>,
    /// Reset: with a model, its profile goes back to built-in defaults; without, the whole file is deleted
    #[arg(long)]
    pub reset: bool,
    /// Save the model's context window (tokens)
    #[arg(long)]
    pub max_context: Option<usize>,
    /// Save the model's concurrent slots (1..=16 for Muse, 1..=12 for NemoChonk, 1..=8 for other models)
    #[arg(long)]
    pub max_slots: Option<usize>,
    /// Save prefix caching on/off (true/false)
    #[arg(long)]
    pub prefix_cache: Option<bool>,
    /// Save speculative decoding: auto (recommended), mtp, suffix (CPU suffix drafting only), or off
    #[arg(long, value_parser = ["auto", "mtp", "suffix", "off"])]
    pub speculative: Option<String>,
    /// Save the MTP depth (1..=3) used when MTP is active
    #[arg(long)]
    pub mtp_depth: Option<usize>,
    /// Save the default output token limit
    #[arg(long)]
    pub max_tokens: Option<usize>,
    /// Save the default sampling temperature (0..=2)
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Save the default nucleus top-p (0..=1)
    #[arg(long)]
    pub top_p: Option<f32>,
    /// Muse: save the default top-k (0 = off)
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Muse: save the default reasoning effort (low, medium, high, xhigh)
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Muse: save the DFlash2 draft block size (2..=16)
    #[arg(long)]
    pub draft_block: Option<usize>,
    /// Save the GPU/RAM budget in GiB for hot MoE experts
    #[arg(long)]
    pub expert_cache_gb: Option<f64>,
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
        tagline: "Mistral 5 95B-A7B MXFP4 hybrid (10 tiered slots: 4×1M + 6×256K, MTP-2)",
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

/// Per-model settings, saved under `"models": { "<id>": { ... } }` in the config file.
///
/// Every field is optional. A value is resolved, first match wins, from:
/// command-line flags → environment variables → this saved profile → `builtin_profile(id)`.
/// Only values the user chose are stored: anything left out follows the built-in default, so
/// changed defaults in a new release reach existing users.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelProfile {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_context: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_slots: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_cache: Option<bool>,
    /// `auto` (recommended drafter / MTP for the model), `mtp`, or `off`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative: Option<String>,
    /// MTP depth (1..=3) used whenever MTP drafting is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_depth: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Muse only: default top-k (0 = off).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Muse only: default reasoning effort (low, medium, high, xhigh).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Muse only: DFlash2 draft block size (2..=16).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_block: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_cache_gb: Option<f64>,
    /// Keys this version does not know (e.g. written by a newer Tortoise) and values it cannot
    /// use. Reported at load and ignored, but written back unchanged so no setting is lost.
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Every setting key a profile can hold (the named fields of [`ModelProfile`]).
pub const PROFILE_KEYS: [&str; 12] = [
    "max_context", "max_slots", "prefix_cache", "speculative", "mtp_depth",
    "max_tokens", "temperature", "top_p", "top_k", "reasoning_effort", "draft_block",
    "expert_cache_gb",
];

/// Closest known name within a small edit distance, for "did you mean" hints.
fn closest<'a>(name: &str, known: &[&'a str]) -> Option<&'a str> {
    fn dist(a: &str, b: &str) -> usize {
        let b: Vec<char> = b.chars().collect();
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        for (i, ca) in a.chars().enumerate() {
            let mut cur = vec![i + 1];
            for (j, &cb) in b.iter().enumerate() {
                cur.push((prev[j] + (ca != cb) as usize).min(prev[j + 1] + 1).min(cur[j] + 1));
            }
            prev = cur;
        }
        prev[b.len()]
    }
    known.iter().map(|k| (dist(name, k), *k)).filter(|(d, _)| *d <= 3).min().map(|(_, k)| k)
}

/// Parses and validates one setting of a model's profile on its own.
fn single_setting(model_id: &str, key: &str, value: &serde_json::Value) -> Result<ModelProfile> {
    let mut m = serde_json::Map::new();
    m.insert(key.to_string(), value.clone());
    let p: ModelProfile = serde_json::from_value(serde_json::Value::Object(m))?;
    p.validate(model_id)?;
    Ok(p)
}

/// What the guided setup stores: values that differ from the built-in default, plus values that
/// were already saved. Defaults the user just confirmed stay unsaved, so they keep following
/// future releases.
fn profile_to_save(chosen: &ModelProfile, saved: &ModelProfile, builtin: &ModelProfile) -> ModelProfile {
    let map = |p: &ModelProfile| match serde_json::to_value(p) {
        Ok(serde_json::Value::Object(m)) => m,
        _ => serde_json::Map::new(),
    };
    let (saved, builtin) = (map(saved), map(builtin));
    let keep: serde_json::Map<String, serde_json::Value> = map(chosen)
        .into_iter()
        .filter(|(k, v)| saved.contains_key(k) || builtin.get(k) != Some(v))
        .collect();
    serde_json::from_value(serde_json::Value::Object(keep)).unwrap_or_default()
}

impl ModelProfile {
    /// Field-wise `self.or(fallback)`: keeps every value set here, fills the rest from `fallback`.
    pub fn or(&self, fallback: &ModelProfile) -> ModelProfile {
        ModelProfile {
            max_context: self.max_context.or(fallback.max_context),
            max_slots: self.max_slots.or(fallback.max_slots),
            prefix_cache: self.prefix_cache.or(fallback.prefix_cache),
            speculative: self.speculative.clone().or_else(|| fallback.speculative.clone()),
            mtp_depth: self.mtp_depth.or(fallback.mtp_depth),
            max_tokens: self.max_tokens.or(fallback.max_tokens),
            temperature: self.temperature.or(fallback.temperature),
            top_p: self.top_p.or(fallback.top_p),
            top_k: self.top_k.or(fallback.top_k),
            reasoning_effort: self.reasoning_effort.clone().or_else(|| fallback.reasoning_effort.clone()),
            draft_block: self.draft_block.or(fallback.draft_block),
            expert_cache_gb: self.expert_cache_gb.or(fallback.expert_cache_gb),
            extra: {
                let mut extra = fallback.extra.clone();
                extra.extend(self.extra.clone());
                extra
            },
        }
    }

    /// Settings taken from environment variables (`MAX_CONTEXT`, `TEMPERATURE`, `MUSE_REASONING_EFFORT`, ...).
    pub fn from_env(model_id: &str) -> ModelProfile {
        Self::from_env_noted(model_id).0
    }

    /// Like [`from_env`](Self::from_env), plus notes about shared variables ignored for this model.
    /// `MAX_SLOTS` / `MTP` are often exported for the other models; Muse has always ignored
    /// them, so they must not stop it from starting.
    pub fn from_env_noted(model_id: &str) -> (ModelProfile, Vec<String>) {
        let mut notes = Vec::new();
        let env = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let num = |k: &str| env(k).and_then(|v| v.parse::<usize>().ok());
        let float = |k: &str| env(k).and_then(|v| v.parse::<f32>().ok());
        let mtp = num("MTP");
        let mut p = ModelProfile {
            max_context: num("MAX_CONTEXT"),
            max_slots: num("MAX_SLOTS"),
            prefix_cache: env("TORTOISE_PREFIX_CACHE").map(|v| v != "0" && !v.eq_ignore_ascii_case("false")),
            // MTP=0 has always meant "no drafter, no MTP" with suffix drafting still on
            // (unlike `--mtp 0` / `speculative: off`, which turn all speculation off)
            speculative: mtp.map(|k| if k == 0 { "suffix" } else { "mtp" }.to_string()),
            mtp_depth: mtp.filter(|&k| k > 0).map(|k| k.min(3)),
            max_tokens: num("MAX_TOKENS"),
            temperature: float("TEMPERATURE"),
            top_p: float("TOP_P"),
            expert_cache_gb: env("EXPERT_CACHE_GB").and_then(|v| v.parse::<f64>().ok()),
            ..Default::default()
        };
        if model_id == "muse" {
            match mtp {
                Some(0) => p.speculative = Some("off".to_string()), // no drafter
                Some(k) => {
                    notes.push(format!("ignoring MTP={k} for muse (it has no MTP head; DFlash2 stays on)"));
                    p.speculative = None;
                }
                None => {}
            }
            p.mtp_depth = None;
            p.top_k = num("MUSE_TOP_K");
            p.reasoning_effort = env("MUSE_REASONING_EFFORT");
            p.draft_block = num("MUSE_DRAFT_BLOCK");
            if env("MUSE_NO_DRAFT").as_deref() == Some("1") {
                p.speculative = Some("off".to_string());
            }
        }
        (p, notes)
    }

    /// Checks ranges, and that Muse-only settings are not set for other models.
    pub fn validate(&self, model_id: &str) -> Result<()> {
        let is_muse = model_id == "muse";
        if !is_muse {
            for (name, set) in [
                ("top_k", self.top_k.is_some()),
                ("reasoning_effort", self.reasoning_effort.is_some()),
                ("draft_block", self.draft_block.is_some()),
            ] {
                if set {
                    bail!("`{name}` only applies to muse, not {model_id}");
                }
            }
        }
        if let Some(c) = self.max_context {
            if c < 4096 {
                bail!("max_context must be at least 4096 (got {c})");
            }
        }
        if let Some(s) = self.max_slots {
            let max_allowed = if is_muse {
                crate::arch::muse::MUSE_MAX_SLOTS
            } else if model_id == "nemochonk" {
                crate::arch::nemochonk::NEMO_MAX_SLOTS
            } else {
                8
            };
            if !(1..=max_allowed).contains(&s) {
                bail!("max_slots must be 1..={max_allowed} (got {s})");
            }
        }
        if let Some(s) = self.speculative.as_deref() {
            if !matches!(s, "auto" | "mtp" | "suffix" | "off") {
                bail!("speculative must be auto, mtp, suffix, or off (got {s:?})");
            }
            if is_muse && matches!(s, "mtp" | "suffix") {
                bail!("muse has no MTP head or suffix drafter: speculative must be auto (DFlash2) or off");
            }
        }
        if let Some(k) = self.mtp_depth {
            if !(1..=3).contains(&k) {
                bail!("mtp_depth must be 1..=3 (got {k})");
            }
        }
        if self.max_tokens == Some(0) {
            bail!("max_tokens must be at least 1");
        }
        if let Some(t) = self.temperature {
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                bail!("temperature must be 0..=2 (got {t})");
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                bail!("top_p must be in (0, 1] (got {p})");
            }
        }
        if let Some(e) = self.reasoning_effort.as_deref() {
            if !matches!(e, "low" | "medium" | "high" | "xhigh") {
                bail!("reasoning_effort must be low, medium, high, or xhigh (got {e:?})");
            }
        }
        if let Some(b) = self.draft_block {
            if !(2..=16).contains(&b) {
                bail!("draft_block must be 2..=16 (got {b})");
            }
        }
        if let Some(g) = self.expert_cache_gb {
            // 0 = all experts resident (the engine's meaning of a non-positive budget)
            if !g.is_finite() || g < 0.0 {
                bail!("expert_cache_gb must be 0 (all experts resident) or a positive size in GB (got {g})");
            }
        }
        Ok(())
    }
}

/// Built-in defaults for a model id (what `tortoise config <model> --reset` restores).
pub fn builtin_profile(model_id: &str) -> ModelProfile {
    let chat = ModelProfile {
        speculative: Some("auto".to_string()),
        max_tokens: Some(crate::gen_defaults::DEFAULT_MAX_TOKENS),
        temperature: Some(crate::gen_defaults::DEFAULT_TEMPERATURE),
        top_p: Some(crate::gen_defaults::DEFAULT_TOP_P),
        ..Default::default()
    };
    match model_id {
        "muse" => ModelProfile {
            max_context: Some(131_072),
            max_slots: Some(8),
            prefix_cache: Some(true),
            top_k: Some(crate::muse_api::MUSE_DEFAULT_TOP_K),
            reasoning_effort: Some("xhigh".to_string()),
            draft_block: Some(16),
            ..chat
        },
        "nemochonk" => ModelProfile {
            max_context: Some(1_048_576),
            max_slots: Some(10),
            prefix_cache: Some(true),
            mtp_depth: Some(2),
            ..chat
        },
        "flash-next" => ModelProfile {
            max_context: Some(270_336),
            max_slots: Some(8),
            prefix_cache: Some(true),
            mtp_depth: Some(3),
            ..chat
        },
        // Nemotron Decision is a classifier: no chat generation settings.
        "decision" => ModelProfile::default(),
        _ => ModelProfile {
            max_context: Some(1_048_576),
            max_slots: Some(8),
            prefix_cache: Some(true),
            mtp_depth: Some(1),
            ..chat
        },
    }
}

/// Explicit per-launch choices from `tortoise run` / `tortoise <model>` flags (never saved).
#[derive(Debug, Clone, Default)]
pub struct Overrides {
    pub profile: ModelProfile,
    pub no_draft: bool,
    pub no_suffix: bool,
}

impl Overrides {
    pub fn from_run_args(ra: &RunArgs) -> Self {
        Self {
            profile: ModelProfile {
                max_context: ra.max_context,
                max_slots: ra.max_slots,
                prefix_cache: ra.no_prefix_cache.then_some(false),
                speculative: ra.mtp.map(|k| if k == 0 { "off" } else { "mtp" }.to_string()),
                mtp_depth: ra.mtp.filter(|&k| k > 0).map(|k| k.min(3)),
                max_tokens: ra.max_tokens,
                temperature: ra.temperature,
                top_p: ra.top_p,
                top_k: ra.top_k,
                reasoning_effort: ra.reasoning_effort.clone(),
                draft_block: ra.draft_block,
                expert_cache_gb: ra.expert_cache_gb,
                ..Default::default()
            },
            no_draft: ra.no_draft,
            no_suffix: ra.no_suffix,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserConfig {
    pub models_dir: PathBuf,
    pub last_model: Option<String>,
    pub host: String,
    pub port: u16,
    #[serde(default)]
    pub setup_completed: bool,
    /// Saved settings per model id (`qwen4`, `flash-next`, `nemochonk`, `muse`, `decision`).
    #[serde(default)]
    pub models: std::collections::BTreeMap<String, ModelProfile>,
    // Pre-profile global settings: read from old config files, moved into the profile of
    // `last_model` by `migrate_legacy`, never written back.
    #[serde(default, skip_serializing)]
    max_context: Option<usize>,
    #[serde(default, skip_serializing)]
    max_slots: Option<usize>,
    #[serde(default, skip_serializing)]
    prefix_cache: Option<bool>,
    #[serde(default, skip_serializing)]
    spec_mode: Option<String>,
    #[serde(default, skip_serializing)]
    mtp_depth: Option<usize>,
    #[serde(default, skip_serializing)]
    max_tokens: Option<usize>,
    #[serde(default, skip_serializing)]
    temperature: Option<f32>,
    /// Profiles under ids this version does not know: written back unchanged.
    #[serde(skip)]
    pub unknown_models: std::collections::BTreeMap<String, serde_json::Value>,
    /// Top-level keys this version does not know: written back unchanged.
    #[serde(flatten)]
    extra: std::collections::BTreeMap<String, serde_json::Value>,
    /// Problems found while loading (reported by `load_config`; never saved).
    #[serde(skip)]
    pub warnings: Vec<String>,
}

impl UserConfig {
    /// Moves pre-profile global settings into the profile of the model they were used with.
    fn migrate_legacy(&mut self) {
        let mut legacy = ModelProfile {
            max_context: self.max_context.take(),
            max_slots: self.max_slots.take(),
            prefix_cache: self.prefix_cache.take(),
            speculative: self.spec_mode.take(),
            mtp_depth: self.mtp_depth.take(),
            max_tokens: self.max_tokens.take(),
            temperature: self.temperature.take(),
            ..Default::default()
        };
        if legacy == ModelProfile::default() {
            return;
        }
        let id = self
            .last_model
            .as_deref()
            .and_then(lookup_model)
            .map(|s| s.id)
            .unwrap_or("qwen4");
        let builtin = builtin_profile(id);
        // Drop values the model does not use (e.g. slots on muse, context on decision).
        if builtin.max_context.is_none() { legacy.max_context = None; }
        if builtin.max_slots.is_none() { legacy.max_slots = None; }
        if builtin.prefix_cache.is_none() { legacy.prefix_cache = None; }
        if builtin.max_tokens.is_none() {
            legacy.speculative = None;
            legacy.mtp_depth = None;
            legacy.max_tokens = None;
            legacy.temperature = None;
        }
        if id == "muse" && legacy.speculative.as_deref() == Some("mtp") { legacy.speculative = None; }
        // keep only the moved settings that are valid for this model
        let mut valid = ModelProfile::default();
        if let Ok(serde_json::Value::Object(m)) = serde_json::to_value(&legacy) {
            for (k, v) in m {
                match single_setting(id, &k, &v) {
                    Ok(one) => valid = one.or(&valid),
                    Err(e) => self.warnings.push(format!("old setting \"{k}\" not moved to \"{id}\": {e:#}")),
                }
            }
        }
        let entry = self.models.entry(id.to_string()).or_default();
        *entry = entry.or(&valid);
    }

    /// Loads one profile leniently: unknown keys and unusable values are reported and kept
    /// (unused) so a later save writes them back; unknown model ids are kept the same way.
    fn load_profile(&mut self, id: String, raw: serde_json::Value) {
        if lookup_model(&id).map(|s| s.id) != Some(id.as_str()) {
            let hint = match lookup_model(&id) {
                Some(s) => format!("use the model id \"{}\"", s.id),
                None => "models: qwen4, flash-next, nemochonk, muse, decision".to_string(),
            };
            self.warnings.push(format!("\"models\".\"{id}\": unknown model ({hint}); ignored"));
            self.unknown_models.insert(id, raw);
            return;
        }
        let serde_json::Value::Object(fields) = raw else {
            self.warnings.push(format!("\"models\".\"{id}\" must be an object of settings; ignored"));
            self.unknown_models.insert(id, raw);
            return;
        };
        let mut p = ModelProfile::default();
        for (k, v) in fields {
            if !PROFILE_KEYS.contains(&k.as_str()) {
                let hint = closest(&k, &PROFILE_KEYS).map(|c| format!(" (did you mean \"{c}\"?)")).unwrap_or_default();
                self.warnings.push(format!("\"models\".\"{id}\".\"{k}\": unknown setting{hint}; ignored"));
                p.extra.insert(k, v);
                continue;
            }
            match single_setting(&id, &k, &v) {
                Ok(one) => p = one.or(&p),
                Err(e) => {
                    self.warnings.push(format!("\"models\".\"{id}\".\"{k}\": {e:#}; using the default"));
                    p.extra.insert(k, v);
                }
            }
        }
        self.models.insert(id, p);
    }

    /// The saved profile for a model (empty when nothing is saved).
    pub fn saved_profile(&self, model_id: &str) -> ModelProfile {
        self.models.get(model_id).cloned().unwrap_or_default()
    }

    /// Saved profile filled up with built-in defaults (env vars and flags not applied).
    pub fn effective_profile(&self, model_id: &str) -> ModelProfile {
        self.saved_profile(model_id).or(&builtin_profile(model_id))
    }

}

/// Setup step: show the model's generation settings, let the user keep or change them.
fn ask_generation_settings(
    prompter: &mut Prompter,
    st: &Style,
    profile: &mut ModelProfile,
    model_id: &str,
    total_steps: usize,
) -> Result<()> {
    let cur_max = profile.max_tokens.unwrap_or(crate::gen_defaults::DEFAULT_MAX_TOKENS);
    let cur_temp = profile.temperature.unwrap_or(crate::gen_defaults::DEFAULT_TEMPERATURE);
    println!();
    println!("  {}  {}", st.bold("Generation"), st.dim(&format!("(5/{total_steps})")));
    println!(
        "    {:<22} {}",
        "Speculative decoding",
        spec_label_for(model_id, profile.speculative.as_deref(), profile.mtp_depth)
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
    if model_id == "muse" {
        println!(
            "    {:<22} {} {}",
            "Reasoning effort",
            profile.reasoning_effort.as_deref().unwrap_or("xhigh"),
            st.dim("(low, medium, high, xhigh; requests can override)")
        );
    }
    if prompter.yes_no("  Keep these?", true)? {
        return Ok(());
    }

    // Speculative decoding: (label, detail, speculative, mtp depth or None = keep)
    println!();
    println!("  {}", st.bold("Speculative decoding"));
    let options: Vec<(&str, &str, &str, Option<usize>)> = if model_id == "muse" {
        vec![
            ("DFlash2 (default)", "16-token block drafter, fastest", "auto", None),
            ("Off", "plain decoding", "off", None),
        ]
    } else if model_id == "nemochonk" {
        vec![
            ("MTP-2 (default)", "balanced speed for 1–2 users", "auto", Some(2)),
            ("MTP-3", "fastest for a single user", "mtp", Some(3)),
            ("MTP-1", "lighter drafting", "mtp", Some(1)),
            ("Off", "plain decoding", "off", None),
        ]
    } else {
        vec![
            ("DFlash2 + Suffix (default)", "fastest; uses the small drafter model", "auto", None),
            ("MTP + Suffix", "built-in, no drafter download", "mtp", None),
            ("Off", "plain decoding", "off", None),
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
    profile.speculative = Some(options[idx - 1].2.to_string());
    if let Some(k) = options[idx - 1].3 {
        profile.mtp_depth = Some(k);
    }

    // Output limit
    let def_max = cur_max.to_string();
    let max_raw = prompter.ask(&format!("  Output limit in tokens [{def_max}]:"), &def_max)?;
    if let Ok(n) = max_raw.trim().replace(['_', ','], "").parse::<usize>() {
        if n >= 1 {
            profile.max_tokens = Some(n);
        }
    }

    // Temperature
    let def_temp = cur_temp.to_string();
    let temp_raw = prompter.ask(&format!("  Temperature 0–2 [{def_temp}]:"), &def_temp)?;
    if let Ok(t) = temp_raw.trim().replace(',', ".").parse::<f32>() {
        if t.is_finite() && (0.0..=2.0).contains(&t) {
            profile.temperature = Some(t);
        }
    }

    // Reasoning effort (Muse)
    if model_id == "muse" {
        let def_eff = profile.reasoning_effort.clone().unwrap_or_else(|| "xhigh".to_string());
        let eff_raw = prompter.ask(&format!("  Reasoning effort low/medium/high/xhigh [{def_eff}]:"), &def_eff)?;
        let eff = eff_raw.trim().to_ascii_lowercase();
        if matches!(eff.as_str(), "low" | "medium" | "high" | "xhigh") {
            profile.reasoning_effort = Some(eff);
        }
    }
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
        (_, Some("suffix")) => "Suffix only (no drafter, no MTP)".to_string(),
        ("muse", _) => "DFlash2 (block 16)".to_string(),
        ("nemochonk", _) => format!("MTP-{}", mtp_depth.unwrap_or(default_k).clamp(1, 3)),
        (_, Some("mtp")) => format!("MTP-{} + Suffix", mtp_depth.unwrap_or(default_k).clamp(1, 3)),
        _ => "DFlash2 + Suffix (fastest)".to_string(),
    }
}

/// One-line summary of a model's settings for the guided launcher.
fn profile_summary(model_id: &str, p: &ModelProfile) -> String {
    if model_id == "decision" {
        return "classifier (/v1/systemone, /v1/decisions)".to_string();
    }
    let mut parts = Vec::new();
    if let Some(c) = p.max_context {
        parts.push(format!("{}K ctx", c / 1024));
    }
    if let Some(s) = p.max_slots {
        parts.push(format!("{s} slot{}", if s == 1 { "" } else { "s" }));
    }
    if let Some(pc) = p.prefix_cache {
        parts.push(if pc { "prefix cache on" } else { "prefix cache off" }.to_string());
    }
    parts.push(spec_label_for(model_id, p.speculative.as_deref(), p.mtp_depth));
    if let Some(m) = p.max_tokens {
        parts.push(format!("{m} max tok"));
    }
    if let Some(t) = p.temperature {
        parts.push(format!("temp {t}"));
    }
    if let Some(e) = p.reasoning_effort.as_deref() {
        parts.push(format!("effort {e}"));
    }
    parts.join(" · ")
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            last_model: None,
            host: "0.0.0.0".to_string(),
            port: 8089,
            setup_completed: false,
            models: Default::default(),
            max_context: None,
            max_slots: None,
            prefix_cache: None,
            spec_mode: None,
            mtp_depth: None,
            max_tokens: None,
            temperature: None,
            unknown_models: Default::default(),
            extra: Default::default(),
            warnings: Vec::new(),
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

static CONFIG_PATH_OVERRIDE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Use `path` as the config file for this process (`--config` / `TORTOISE_CONFIG`).
pub fn set_config_path(path: &Path) {
    let _ = CONFIG_PATH_OVERRIDE.set(expand_tilde(&path.to_string_lossy()));
}

pub fn config_path() -> PathBuf {
    if let Some(p) = CONFIG_PATH_OVERRIDE.get() {
        return p.clone();
    }
    if let Ok(p) = std::env::var("TORTOISE_CONFIG") {
        if !p.trim().is_empty() {
            return expand_tilde(&p);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("tortoise").join("config.json");
        }
    }
    home_dir().join(".config").join("tortoise").join("config.json")
}

/// Loads the config file (defaults when it does not exist). A file that exists but cannot be
/// parsed is an error, so a hand-edited typo is reported instead of silently overwritten.
pub fn load_config() -> Result<UserConfig> {
    let path = config_path();
    let mut cfg = match fs::read_to_string(&path) {
        Ok(text) => match parse_config(&text) {
            Ok(cfg) => cfg,
            Err(e) => {
                // Not readable at all (JSON syntax, wrong top-level types). Keep a copy and go on
                // with defaults, so `tortoise config --reset`, `doctor` and launches still work.
                let mut backup = path.clone().into_os_string();
                backup.push(".broken");
                let backup = PathBuf::from(backup);
                fs::copy(&path, &backup).with_context(|| {
                    format!("invalid config file {} ({e:#}), and it cannot be backed up", display_path(&path))
                })?;
                eprintln!(
                    "Warning: cannot read {} ({e:#}); using defaults. A copy is kept in {}.",
                    display_path(&path),
                    display_path(&backup)
                );
                UserConfig::default()
            }
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => UserConfig::default(),
        Err(e) => return Err(e).with_context(|| format!("cannot read {}", display_path(&path))),
    };
    for w in std::mem::take(&mut cfg.warnings) {
        eprintln!("Warning: {}: {w}", display_path(&path));
    }
    if let Ok(env_dir) = std::env::var("MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            cfg.models_dir = expand_tilde(&env_dir);
        }
    }
    Ok(cfg)
}

/// Parses config JSON and migrates pre-profile settings. Fails only if the file is not a JSON
/// object of the expected top-level shape; problems inside model profiles end up in
/// `warnings` (the setting is ignored but kept for saving).
pub fn parse_config(text: &str) -> Result<UserConfig> {
    let mut root: serde_json::Value = serde_json::from_str(text)?;
    let models = root
        .as_object_mut()
        .context("the config file must contain a JSON object")?
        .remove("models");
    let mut cfg: UserConfig = serde_json::from_value(root)?;
    cfg.models_dir = expand_tilde(&cfg.models_dir.to_string_lossy());
    match models {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Object(m)) => {
            for (id, raw) in m {
                cfg.load_profile(id, raw);
            }
        }
        Some(_) => cfg.warnings.push("\"models\" must be an object of model profiles; ignored".to_string()),
    }
    cfg.migrate_legacy();
    Ok(cfg)
}

pub fn save_config(cfg: &UserConfig) -> Result<()> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    // Serialize the struct directly: going through `Value` would print f32 settings widened
    // (0.9 -> 0.8999999761581421). Unknown model profiles are merged into the parsed text.
    let mut json = serde_json::to_string_pretty(cfg)?;
    if !cfg.unknown_models.is_empty() {
        let mut value: serde_json::Value = serde_json::from_str(&json)?;
        if let Some(models) = value.get_mut("models").and_then(|m| m.as_object_mut()) {
            for (id, raw) in &cfg.unknown_models {
                models.entry(id.clone()).or_insert_with(|| raw.clone());
            }
        }
        json = serde_json::to_string_pretty(&value)?;
    }
    // write + rename: a crash mid-write must not leave a truncated config behind
    let mut tmp = path.clone().into_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, format!("{json}\n")).with_context(|| format!("cannot write {}", display_path(&tmp)))?;
    fs::rename(&tmp, &path).with_context(|| format!("cannot write {}", display_path(&path)))?;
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

/// Which catalog model a weights folder holds (decides its profile and built-in defaults).
pub fn detect_model_id(model_dir: &Path) -> &'static str {
    if crate::arch::muse::MuseConfig::is_muse_dir(model_dir) {
        "muse"
    } else if crate::arch::nemochonk::NemoChonkConfig::is_nemochonk_dir(model_dir) {
        "nemochonk"
    } else if crate::arch::decision::is_decision_model(model_dir) {
        "decision"
    } else if fs::read_to_string(model_dir.join("config.json"))
        .unwrap_or_default()
        .contains("\"qwen4_exp\"")
    {
        "flash-next"
    } else {
        "qwen4"
    }
}

/// The settings a launch uses: flags → env vars → saved profile → built-in defaults.
pub fn resolve_profile(cfg: &UserConfig, model_id: &str, ov: &Overrides) -> Result<ModelProfile> {
    ov.profile
        .validate(model_id)
        .context("invalid command-line flag")?;
    let (env, notes) = ModelProfile::from_env_noted(model_id);
    for n in notes {
        eprintln!("Note: {n}");
    }
    env.validate(model_id).context("invalid environment variable")?;
    let eff = ov.profile.or(&env).or(&cfg.effective_profile(model_id));
    eff.validate(model_id)?;
    Ok(eff)
}

pub fn build_serve_args_for_dir(
    model_dir: PathBuf,
    models_dir: &Path,
    host: String,
    port: u16,
    cfg: &UserConfig,
    ov: &Overrides,
) -> Result<ServeArgs> {
    if !has_model_manifest(&model_dir) || model_dir.join(".tortoise-downloading").exists() {
        bail!(
            "Model not found (or download unfinished) in: {}\nRun `tortoise` to download and start a model.",
            model_dir.display()
        );
    }

    let model_id = detect_model_id(&model_dir);
    let is_muse = model_id == "muse";
    let p = resolve_profile(cfg, model_id, ov)?;
    let env_opt = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());

    // Fixed per-architecture choices (precision, drafter, fallback context/slots).
    let (dense_dtype, hc_dtype, lm_head_dtype, draft_spec, fallback_ctx, fallback_slots) = match model_id {
        "muse" => ("nvfp4".to_string(), "nvfp4".to_string(), "nvfp4".to_string(), lookup_model("muse"), 131_072, 8),
        "nemochonk" => (
            env_opt("DENSE_DTYPE").unwrap_or_else(|| "fp8".to_string()),
            env_opt("HC_DTYPE").unwrap_or_else(|| "fp8".to_string()),
            env_opt("LM_HEAD_DTYPE").unwrap_or_else(|| "q2bf16".to_string()),
            None,
            1_048_576,
            4,
        ),
        _ => (
            env_opt("DENSE_DTYPE").unwrap_or_else(|| "dual".to_string()),
            env_opt("HC_DTYPE").unwrap_or_else(|| "dual".to_string()),
            env_opt("LM_HEAD_DTYPE").unwrap_or_else(|| "q2bf16".to_string()),
            lookup_model(if model_id == "flash-next" { "flash-next" } else { "qwen4" }),
            270_336,
            8,
        ),
    };

    let speculative = p.speculative.as_deref().unwrap_or("auto");
    let spec_off = speculative == "off";
    let spec_mtp = speculative == "mtp";
    let spec_suffix = speculative == "suffix"; // no drafter, no MTP, suffix drafting on
    let no_draft = ov.no_draft || spec_off || spec_mtp || spec_suffix;
    let no_suffix = ov.no_suffix || spec_off;
    // Muse has no MTP head: 0 tells it "no drafter" when DFlash2 is off.
    let mtp_depth = if is_muse { 0 } else { p.mtp_depth.unwrap_or(1).clamp(1, 3) };

    let draft_dir = draft_spec.filter(|s| !s.draft_hf_repo.is_empty()).and_then(|s| {
        let candidate = env_opt("DRAFT_DIR")
            .map(|d| expand_tilde(&d))
            .unwrap_or_else(|| resolve_model_folder(models_dir, s.draft_folder_name, Some(s.draft_hf_repo)));
        (!no_draft && model_status(&candidate) == DownloadStatus::Ready).then_some(candidate)
    });
    let mtp = if draft_dir.is_some() || spec_off || spec_suffix { 0 } else { mtp_depth };
    let suffix = !no_suffix && env_opt("SUFFIX").map(|v| v != "0").unwrap_or(true);

    Ok(ServeArgs {
        model_dir,
        draft_dir,
        draft_k: env_opt("DRAFT_K").and_then(|v| v.parse().ok()).unwrap_or(3),
        mtp: Some(mtp),
        suffix,
        host,
        port,
        max_context: p.max_context.unwrap_or(fallback_ctx),
        max_slots: p.max_slots.unwrap_or(fallback_slots),
        max_stored_responses: 32,
        prefill_chunk_busy: 8192,
        prefill_share: 1.0,
        prefill_batch_tokens: 16384,
        dense_dtype,
        lm_head_dtype,
        hc_dtype,
        ple_dtype: env_opt("PLE_DTYPE").unwrap_or_else(|| "auto".to_string()),
        kv_dtype: env_opt("KV_DTYPE").unwrap_or_else(|| "fp8".to_string()),
        selftest_prefill: false,
        expert_cache_gb: p.expert_cache_gb,
        print_config: false,
        no_tui: false,
        temperature: p.temperature.unwrap_or(crate::gen_defaults::DEFAULT_TEMPERATURE),
        top_p: p.top_p.unwrap_or(crate::gen_defaults::DEFAULT_TOP_P),
        default_max_tokens: p.max_tokens.unwrap_or(crate::gen_defaults::DEFAULT_MAX_TOKENS),
        top_k: p.top_k,
        reasoning_effort: p.reasoning_effort.clone(),
        draft_block: p.draft_block,
        api_key: env_opt("TORTOISE_API_KEY"),
        prefix_cache: p.prefix_cache,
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
    let cfg = load_config()?;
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
        st.dim("Run `tortoise` for guided setup, or `tortoise qwen4` to start. `tortoise config <model>` shows its settings.")
    );
    println!();
    Ok(())
}

pub fn run_doctor_cmd() -> Result<()> {
    let st = Style::detect();
    let cfg = load_config()?;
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

/// (setting name, env var that overrides it, value) for every field of a profile.
fn profile_rows(p: &ModelProfile) -> Vec<(&'static str, &'static str, Option<String>)> {
    let s = |v: Option<String>| v;
    vec![
        ("max_context", "MAX_CONTEXT", s(p.max_context.map(|v| v.to_string()))),
        ("max_slots", "MAX_SLOTS", s(p.max_slots.map(|v| v.to_string()))),
        ("prefix_cache", "TORTOISE_PREFIX_CACHE", s(p.prefix_cache.map(|v| v.to_string()))),
        ("speculative", "MTP", p.speculative.clone()),
        ("mtp_depth", "MTP", s(p.mtp_depth.map(|v| v.to_string()))),
        ("max_tokens", "MAX_TOKENS", s(p.max_tokens.map(|v| v.to_string()))),
        ("temperature", "TEMPERATURE", s(p.temperature.map(|v| v.to_string()))),
        ("top_p", "TOP_P", s(p.top_p.map(|v| v.to_string()))),
        ("top_k", "MUSE_TOP_K", s(p.top_k.map(|v| v.to_string()))),
        ("reasoning_effort", "MUSE_REASONING_EFFORT", p.reasoning_effort.clone()),
        ("draft_block", "MUSE_DRAFT_BLOCK", s(p.draft_block.map(|v| v.to_string()))),
        ("expert_cache_gb", "EXPERT_CACHE_GB", s(p.expert_cache_gb.map(|v| v.to_string()))),
    ]
}

fn print_model_profile(cfg: &UserConfig, model_id: &str) {
    let st = Style::detect();
    let spec = lookup_model(model_id);
    let rows_saved = profile_rows(&cfg.saved_profile(model_id));
    let rows_builtin = profile_rows(&builtin_profile(model_id));
    let rows_env = profile_rows(&ModelProfile::from_env(model_id));
    let rows_eff = profile_rows(&cfg.effective_profile(model_id));
    println!(
        "{} profile ({}):",
        spec.map(|s| s.display_name).unwrap_or(model_id),
        display_path(&config_path())
    );
    let mut any = false;
    for i in 0..rows_eff.len() {
        let (name, env_name, value) = &rows_eff[i];
        let Some(value) = value else { continue };
        any = true;
        let source = if rows_saved[i].2.is_some() {
            if rows_saved[i].2 == rows_builtin[i].2 { "config (= default)" } else { "config" }
        } else {
            "default"
        };
        let env_note = match &rows_env[i].2 {
            Some(v) => st.yellow(&format!("  ← {env_name}={v} overrides this at launch")),
            None => String::new(),
        };
        println!("  {:<17} {:<10} {}{}", name, value, st.dim(&format!("({source})")), env_note);
    }
    if !any {
        println!("  {}", st.dim("(no settings: this model takes none)"));
    }
    println!();
    println!(
        "  {}",
        st.dim(&format!(
            "Change: tortoise config {model_id} --<setting> <value> · reset: tortoise config {model_id} --reset · one launch only: tortoise {model_id} --<setting> <value>"
        ))
    );
}

pub fn run_config_cmd(args: ConfigArgs) -> Result<()> {
    let setters = ModelProfile {
        max_context: args.max_context,
        max_slots: args.max_slots,
        prefix_cache: args.prefix_cache,
        speculative: args.speculative.clone(),
        mtp_depth: args.mtp_depth,
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        reasoning_effort: args.reasoning_effort.clone(),
        draft_block: args.draft_block,
        expert_cache_gb: args.expert_cache_gb,
        ..Default::default()
    };
    let has_setters = setters != ModelProfile::default();
    let path = config_path();

    let Some(model) = args.model.as_deref() else {
        if has_setters {
            bail!("model settings need a model, e.g. `tortoise config muse --temperature 1.0`");
        }
        if args.reset {
            if path.is_file() {
                fs::remove_file(&path)?;
            }
            println!("Reset configuration to defaults ({}).", display_path(&path));
            return Ok(());
        }
        let mut cfg = load_config()?;
        if apply_global_config_args(&mut cfg, &args) {
            save_config(&cfg)?;
            println!("Updated {}.", display_path(&path));
        }
        println!("Current Tortoise configuration ({}):", display_path(&path));
        println!("  models_dir: {}", display_path(&cfg.models_dir));
        println!("  host:       {}", cfg.host);
        println!("  port:       {}", cfg.port);
        println!("  last_model: {}", cfg.last_model.as_deref().unwrap_or("(none)"));
        if cfg.models.is_empty() {
            println!("  profiles:   (none saved — every model uses its built-in defaults)");
        } else {
            let ids: Vec<&str> = cfg.models.keys().map(String::as_str).collect();
            println!("  profiles:   {}", ids.join(", "));
        }
        println!();
        println!("Show a model's settings with `tortoise config <model>` (e.g. `tortoise config muse`).");
        return Ok(());
    };

    let spec = lookup_model(model).with_context(|| {
        format!("unknown model '{model}'. Models: qwen4, flash-next, nemochonk, muse, decision")
    })?;
    let id = spec.id;
    if args.reset && has_setters {
        bail!("use either --reset or settings, not both");
    }
    let mut cfg = load_config()?;
    let mut changed = apply_global_config_args(&mut cfg, &args);
    if args.reset {
        cfg.models.remove(id);
        changed = true;
        println!("Reset {} to the built-in defaults.", spec.display_name);
    } else if has_setters {
        setters.validate(id)?;
        // store only what was set now or before, never the defaults
        let updated = setters.or(&cfg.saved_profile(id));
        cfg.models.insert(id.to_string(), updated);
        changed = true;
    }
    if changed {
        save_config(&cfg)?;
        println!("Updated {}.", display_path(&path));
        println!();
    }
    print_model_profile(&cfg, id);
    Ok(())
}

/// Applies `--models-dir`, `--host`, `--port`; returns whether anything changed.
fn apply_global_config_args(cfg: &mut UserConfig, args: &ConfigArgs) -> bool {
    let mut changed = false;
    if let Some(dir) = &args.models_dir {
        cfg.models_dir = expand_tilde(&dir.to_string_lossy());
        changed = true;
    }
    if let Some(host) = &args.host {
        cfg.host = host.clone();
        changed = true;
    }
    if let Some(port) = args.port {
        cfg.port = port;
        changed = true;
    }
    if changed {
        cfg.setup_completed = true;
    }
    changed
}

const GITHUB_REPO: &str = "einfachllm/tortoise";

/// Parses `v0.1.39` / `0.1.39` (ignoring any `-pre` suffix) into comparable numeric parts.
fn parse_version(tag: &str) -> Option<Vec<u64>> {
    let core = tag.trim().trim_start_matches('v').split('-').next()?;
    let parts: Vec<u64> = core.split('.').map(|p| p.parse().ok()).collect::<Option<_>>()?;
    if parts.is_empty() { None } else { Some(parts) }
}

fn latest_release_tag() -> Result<String> {
    let url = format!("https://api.github.com/repos/{GITHUB_REPO}/releases/latest");
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--connect-timeout",
            "15",
            "-H",
            "User-Agent: tortoise-cli",
            "-H",
            "Accept: application/vnd.github+json",
            &url,
        ])
        .output()
        .context("failed to run curl (is curl installed?)")?;
    if !out.status.success() {
        bail!(
            "could not check the latest GitHub release (curl exit {}). Check your network connection.",
            out.status.code().unwrap_or(-1)
        );
    }
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).context("GitHub release response was not valid JSON")?;
    json.get("tag_name")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .context("GitHub release response is missing tag_name")
}

/// Finds the SHA-256 hex digest for `asset` in a `sha256sum` format manifest.
fn checksum_for_asset<'a>(sums: &'a str, asset: &str) -> Option<&'a str> {
    for line in sums.lines() {
        let mut fields = line.split_whitespace();
        let (Some(digest), Some(name)) = (fields.next(), fields.next()) else {
            continue;
        };
        if name.trim_start_matches('*') == asset
            && digest.len() == 64
            && digest.chars().all(|c| c.is_ascii_hexdigit())
        {
            return Some(digest);
        }
    }
    None
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn current_exe_path() -> Result<PathBuf> {
    let raw = std::env::current_exe().context("could not determine current binary path")?;
    let text = raw.to_string_lossy();
    let cleaned = text.strip_suffix(" (deleted)").unwrap_or(&text);
    Ok(PathBuf::from(cleaned))
}

pub fn run_update_cmd(args: UpdateArgs) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let st = Style::detect();
    let current_version = env!("CARGO_PKG_VERSION");

    if args.from_source && !args.check {
        let target = current_exe_path()?;
        let install_dir = target.parent().context("binary path has no parent directory")?;
        let tmp = std::env::temp_dir().join(format!("tortoise-install-{}", std::process::id()));
        fs::create_dir_all(&tmp)?;
        let _guard = TempDirGuard(tmp.clone());
        let script = tmp.join("install.sh");
        println!("Fetching install.sh to build from source...");
        let status = Command::new("curl")
            .args([
                "-fsSL",
                "--connect-timeout",
                "15",
                &format!("https://raw.githubusercontent.com/{GITHUB_REPO}/main/install.sh"),
                "-o",
            ])
            .arg(&script)
            .status()
            .context("failed to run curl")?;
        if !status.success() {
            bail!("failed to download install.sh");
        }
        let status = Command::new("bash")
            .arg(&script)
            .arg("--from-source")
            .env("TORTOISE_NO_PROMPT", "1")
            .env("TORTOISE_INSTALL_DIR", install_dir)
            .status()
            .context("failed to run bash")?;
        if !status.success() {
            bail!("source build failed");
        }
        println!("{} Updated Tortoise from source at {}", st.green("✓"), display_path(&target));
        return Ok(());
    }

    let tag = latest_release_tag()?;
    let latest_ver = parse_version(&tag).with_context(|| format!("unrecognized release tag '{tag}'"))?;
    let current_ver = parse_version(current_version).unwrap_or_default();
    let update_available = latest_ver > current_ver;

    if args.check {
        if update_available {
            println!(
                "{} Update available: v{current_version} → {tag}. Run `tortoise update` to install it.",
                st.yellow("!")
            );
        } else {
            println!("{} Tortoise is up to date (v{current_version}, latest {tag}).", st.green("✓"));
        }
        return Ok(());
    }

    if !update_available && !args.force {
        println!(
            "{} Tortoise is already up to date (v{current_version}, latest {tag}). Use `--force` to reinstall.",
            st.green("✓")
        );
        return Ok(());
    }

    if std::env::consts::OS != "linux" {
        bail!("self-update only supports Linux (and WSL2); reinstall manually on this platform");
    }
    let arch = match std::env::consts::ARCH {
        "aarch64" => "aarch64",
        "x86_64" => "x86_64",
        other => bail!("unsupported architecture '{other}' for prebuilt binaries"),
    };

    let target = current_exe_path()?;
    let target_dir = target.parent().context("binary path has no parent directory")?;
    let asset = format!("tortoise-linux-{arch}.tar.gz");
    let release_base = format!("https://github.com/{GITHUB_REPO}/releases/download/{tag}");

    let tmp = std::env::temp_dir().join(format!("tortoise-update-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp)?;
    let _guard = TempDirGuard(tmp.clone());

    println!("Downloading {tag} ({asset})...");
    for (name, url) in [
        (asset.as_str(), format!("{release_base}/{asset}")),
        ("SHA256SUMS.txt", format!("{release_base}/SHA256SUMS.txt")),
    ] {
        let status = Command::new("curl")
            .args(["-fsSL", "--connect-timeout", "15", &url, "-o"])
            .arg(tmp.join(name))
            .status()
            .context("failed to run curl")?;
        if !status.success() {
            bail!("failed to download {url}");
        }
    }

    let sums = fs::read_to_string(tmp.join("SHA256SUMS.txt"))?;
    let expected = checksum_for_asset(&sums, &asset)
        .context("SHA256SUMS.txt has no valid checksum for this platform's tarball")?
        .to_ascii_lowercase();
    let sha_out = Command::new("sha256sum")
        .arg(tmp.join(&asset))
        .output()
        .context("failed to run sha256sum")?;
    if !sha_out.status.success() {
        bail!("sha256sum failed on downloaded tarball");
    }
    let actual = String::from_utf8_lossy(&sha_out.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if actual != expected {
        bail!("checksum verification failed for {asset}; refusing to install unverified binary");
    }

    let untar = Command::new("tar")
        .arg("-xzf")
        .arg(tmp.join(&asset))
        .arg("-C")
        .arg(&tmp)
        .status()
        .context("failed to run tar")?;
    if !untar.success() {
        bail!("failed to extract {asset}");
    }
    let extracted = tmp.join("tortoise");
    if !extracted.is_file() {
        bail!("release archive did not contain a `tortoise` binary");
    }
    let runs = Command::new(&extracted).arg("--version").output();
    if !runs.as_ref().map(|o| o.status.success()).unwrap_or(false) {
        bail!("downloaded binary failed to run on this machine");
    }

    // Stage inside the target directory so rename(2) replaces the binary atomically on one filesystem.
    let staging = target_dir.join(format!(".tortoise-update-{}", std::process::id()));
    let install_result = (|| -> Result<()> {
        fs::copy(&extracted, &staging).with_context(|| {
            format!(
                "cannot write to {} (if Tortoise is in a system directory such as /usr/local/bin, re-run with sudo)",
                display_path(target_dir)
            )
        })?;
        fs::set_permissions(&staging, fs::Permissions::from_mode(0o755))?;
        fs::rename(&staging, &target)?;
        Ok(())
    })();
    if install_result.is_err() {
        let _ = fs::remove_file(&staging);
    }
    install_result?;

    println!(
        "{} Updated Tortoise to {} (at {}).",
        st.green("✓"),
        st.bold(&tag),
        display_path(&target)
    );
    println!("Restart any running Tortoise server to use the new binary.");
    Ok(())
}

pub fn run_pull_cmd(args: PullArgs) -> Result<()> {
    let spec = lookup_model(&args.model).ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown model '{}'. Supported models: qwen4, flash-next, nemochonk, muse, decision",
            args.model
        )
    })?;
    let cfg = load_config()?;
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

    if !args.no_draft && !spec.draft_hf_repo.is_empty() {
        let draft_dir =
            resolve_model_folder(&models_dir, spec.draft_folder_name, Some(spec.draft_hf_repo));
        if model_status(&draft_dir) != DownloadStatus::Ready {
            download_repo(&hf_bin, spec.draft_hf_repo, &draft_dir, spec.draft_size_label)?;
        }
    }

    println!();
    println!("Done! Start it anytime with: tortoise {}", spec.id);
    Ok(())
}

/// Interactive walkthrough (`tortoise` with no args) or direct preset launch (`tortoise run ...`).
/// Returns `Ok(Some(ServeArgs))` when ready to start the engine, or `Ok(None)` if user quit.
pub fn resolve_guided_or_run(run_args: Option<RunArgs>) -> Result<Option<ServeArgs>> {
    let mut cfg = load_config()?;
    let env_host = std::env::var("HOST").ok().filter(|v| !v.trim().is_empty());
    let env_port = std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok());
    let env_model = std::env::var("MODEL").ok().filter(|v| !v.trim().is_empty());
    let env_model_dir = std::env::var("MODEL_DIR").ok().filter(|v| !v.trim().is_empty());

    // Direct `tortoise <model>` / `tortoise run ...` launch with the model's saved profile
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
                if let Some(p) = prompter.as_mut() {
                    let ok = p.yes_no(
                        &format!(
                            "{} is not downloaded yet. Download it now (~{} GB) into {}?",
                            spec.display_name,
                            spec.disk_gb,
                            display_path(&models_dir)
                        ),
                        true,
                    )?;
                    if !ok {
                        println!("Not downloading. Run `tortoise pull {}` when you're ready.", spec.id);
                        return Ok(None);
                    }
                }
                let hf_bin = ensure_hf_cli(interactive, prompter.as_mut())?;
                download_repo(
                    &hf_bin,
                    spec.hf_repo,
                    &model_dir,
                    &format!("~{} GB", spec.disk_gb),
                )?;
                if !ra.no_draft && !spec.draft_hf_repo.is_empty() {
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
            // one-off setting flags are never saved; the profile only ever holds explicit choices
            if let Err(e) = save_config(&cfg) {
                eprintln!("Warning: could not save {}: {e:#}", display_path(&config_path()));
            }
        }

        let serve = build_serve_args_for_dir(
            model_dir,
            &models_dir,
            host,
            port,
            &cfg,
            &Overrides::from_run_args(&ra),
        )?;
        print_loading_banner(&serve);
        return Ok(Some(serve));
    }

    // If MODEL_DIR or MODEL is set in the environment, skip prompts (scripted / headless use)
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
            &cfg,
            &Overrides::default(),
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
                    println!(
                        "  {}",
                        st.dim(&format!(
                            "local: {} · {}",
                            display_path(&dir),
                            profile_summary(spec.id, &cfg.effective_profile(spec.id))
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
                            let serve = build_serve_args_for_dir(
                                dir,
                                &cfg.models_dir,
                                host,
                                port,
                                &cfg,
                                &Overrides::default(),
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

    // This model's settings: saved profile filled up with built-in defaults. The steps below
    // start from the current values, so pressing Enter keeps them.
    let builtin = builtin_profile(chosen_spec.id);
    let mut profile = cfg.effective_profile(chosen_spec.id);

    // Step 2 & 3: Context window & Prefix caching (for chat/coding models)
    if chosen_spec.id != "decision" {
        let ctx_presets: &[(&str, &str, Option<usize>)] = match chosen_spec.id {
            "muse" => &[
                ("131K (default)", "131,072 tokens · up to 16 slots", None),
                ("262K (long)", "262,144 tokens", Some(262_144)),
                ("1M (max)", "1,048,576 tokens · 2 slots, further slots 270K", Some(1_048_576)),
            ],
            "nemochonk" => &[
                ("1M (default)", "1,048,576 tokens · 10 tiered slots", None),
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
        println!("    {}", st.dim("or type a token count, e.g. 200000"));
        let cur_ctx = profile.max_context.or(builtin.max_context).unwrap_or(270_336);
        let ctx_choice = prompter.ask(&format!("  Choice [Enter = keep {cur_ctx}]:"), "")?;
        profile.max_context = Some(match ctx_choice.trim().replace(['_', ','], "").parse::<usize>() {
            Ok(idx) if idx >= 1 && idx <= ctx_presets.len() => {
                ctx_presets[idx - 1].2.or(builtin.max_context).unwrap_or(cur_ctx)
            }
            Ok(custom) if custom >= 4096 => custom,
            _ => cur_ctx,
        });

        // Step 3: Concurrent slots (1..=16 for Muse, 1..=12 for NemoChonk, 1..=8 for other models)
        {
            let max_s = if chosen_spec.id == "muse" {
                crate::arch::muse::MUSE_MAX_SLOTS
            } else if chosen_spec.id == "nemochonk" {
                crate::arch::nemochonk::NEMO_MAX_SLOTS
            } else {
                8
            };
            let cur_slots = profile.max_slots.or(builtin.max_slots).unwrap_or(8);
            let def_slots_label = cur_slots.to_string();
            println!();
            println!("  {}  {}", st.bold("Concurrent slots"), st.dim(&format!("(3/{total_steps})")));
            println!(
                "    {}",
                st.dim(&format!(
                    "Enter 1–{max_s} (1 = lowest VRAM, 4 = balanced, {max_s} = max multi-agent; default: {})",
                    builtin.max_slots.unwrap_or(8)
                ))
            );
            let slot_choice = prompter.ask(&format!("  Slots [{def_slots_label}]:"), "")?;
            profile.max_slots = Some(match slot_choice.trim().parse::<usize>() {
                Ok(n) if (1..=max_s).contains(&n) => n,
                _ => cur_slots,
            });
        }

        {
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
        let def_pc = if profile.prefix_cache.unwrap_or(true) { "1" } else { "2" };
        let pc_choice = prompter.ask(&format!("  Choice [{def_pc}]:"), def_pc)?;
        profile.prefix_cache = Some(pc_choice.trim() != "2");
        }

        // Step 5: Generation (speculative decoding, output limit, temperature)
        ask_generation_settings(&mut prompter, &st, &mut profile, chosen_spec.id, total_steps)?;
    }
    let to_save = profile_to_save(&profile, &cfg.saved_profile(chosen_spec.id), &builtin);
    if to_save == ModelProfile::default() {
        cfg.models.remove(chosen_spec.id);
    } else {
        cfg.models.insert(chosen_spec.id.to_string(), to_save);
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

    cfg.last_model = Some(chosen_spec.id.to_string());
    cfg.setup_completed = true;
    match save_config(&cfg) {
        Ok(()) => println!(
            "  {}",
            st.dim(&format!(
                "Saved to {} — next time just run `tortoise {}`; change settings with `tortoise config {}`.",
                display_path(&config_path()),
                chosen_spec.id,
                chosen_spec.id
            ))
        ),
        Err(e) => eprintln!("  Warning: could not save {}: {e:#}", display_path(&config_path())),
    }

    let host = env_host.unwrap_or_else(|| cfg.host.clone());
    let port = env_port.unwrap_or(cfg.port);
    let serve = build_serve_args_for_dir(
        model_dir,
        &cfg.models_dir,
        host,
        port,
        &cfg,
        &Overrides::default(),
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

    /// Clears every env var that feeds a model profile or the launcher.
    fn clean_env() -> EnvGuard {
        EnvGuard::set(&[
            ("MTP", None),
            ("DRAFT_DIR", None),
            ("DRAFT_K", None),
            ("MAX_CONTEXT", None),
            ("MAX_SLOTS", None),
            ("MAX_TOKENS", None),
            ("TEMPERATURE", None),
            ("TOP_P", None),
            ("SUFFIX", None),
            ("EXPERT_CACHE_GB", None),
            ("TORTOISE_PREFIX_CACHE", None),
            ("MUSE_TOP_K", None),
            ("MUSE_REASONING_EFFORT", None),
            ("MUSE_DRAFT_BLOCK", None),
            ("MUSE_NO_DRAFT", None),
        ])
    }

    fn write_ready_muse_dirs(root: &Path) -> (PathBuf, PathBuf) {
        let model_dir = root.join(MODEL_CATALOG[4].folder_name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#).unwrap();
        fs::write(model_dir.join("model.safetensors"), b"stub").unwrap();
        let draft_dir = root.join(MODEL_CATALOG[4].draft_folder_name);
        fs::create_dir_all(&draft_dir).unwrap();
        fs::write(draft_dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(draft_dir.join("model.safetensors"), b"stub").unwrap();
        (model_dir, draft_dir)
    }

    fn build(dir: &Path, root: &Path, cfg: &UserConfig, ov: &Overrides) -> Result<ServeArgs> {
        build_serve_args_for_dir(dir.to_path_buf(), root, "127.0.0.1".into(), 8089, cfg, ov)
    }

    fn cli_profile(p: ModelProfile) -> Overrides {
        Overrides { profile: p, ..Default::default() }
    }

    #[test]
    fn build_serve_args_muse_defaults_draft_and_off() {
        let _lock = lock_global_state();
        let _env = clean_env();
        let root = make_temp_dir("muse_def");
        let (model_dir, draft_dir) = write_ready_muse_dirs(&root);
        let cfg = UserConfig::default();

        let s = build(&model_dir, &root, &cfg, &Overrides::default()).unwrap();
        assert_eq!(s.max_context, 131_072);
        assert_eq!(s.max_slots, 8);
        assert_eq!(s.draft_dir.as_deref(), Some(draft_dir.as_path()));
        assert_eq!(s.mtp, Some(0));
        assert_eq!(s.top_k, Some(64));
        assert_eq!(s.reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(s.draft_block, Some(16));
        assert_eq!(s.prefix_cache, Some(true));

        let off = build(
            &model_dir,
            &root,
            &cfg,
            &cli_profile(ModelProfile { speculative: Some("off".into()), ..Default::default() }),
        )
        .unwrap();
        assert!(off.draft_dir.is_none());
        assert_eq!(off.mtp, Some(0));
        assert_eq!(lookup_model("muse").map(|m| m.id), Some("muse"));
        assert_eq!(spec_label_for("muse", None, None), "DFlash2 (block 16)");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn muse_saved_profile_env_and_flags_precedence() {
        let _lock = lock_global_state();
        let _env = clean_env();
        let root = make_temp_dir("muse_prec");
        let (model_dir, _) = write_ready_muse_dirs(&root);
        let cfg = parse_config(
            r#"{"models_dir":"/tmp/m","last_model":"muse","host":"127.0.0.1","port":8089,
                "models":{"muse":{"max_context":262144,"temperature":1.0,"top_k":40,"reasoning_effort":"high","draft_block":8}}}"#,
        )
        .unwrap();

        // Saved profile beats built-in defaults.
        let s = build(&model_dir, &root, &cfg, &Overrides::default()).unwrap();
        assert_eq!(s.max_context, 262_144);
        assert_eq!(s.temperature, 1.0);
        assert_eq!(s.top_p, crate::gen_defaults::DEFAULT_TOP_P);
        assert_eq!(s.top_k, Some(40));
        assert_eq!(s.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(s.draft_block, Some(8));

        // Env beats the saved profile.
        {
            let _e = EnvGuard::set(&[("MUSE_REASONING_EFFORT", Some("low")), ("TEMPERATURE", Some("0.3"))]);
            let s = build(&model_dir, &root, &cfg, &Overrides::default()).unwrap();
            assert_eq!(s.reasoning_effort.as_deref(), Some("low"));
            assert_eq!(s.temperature, 0.3);

            // Flags beat env.
            let s = build(
                &model_dir,
                &root,
                &cfg,
                &cli_profile(ModelProfile {
                    reasoning_effort: Some("medium".into()),
                    temperature: Some(0.0),
                    ..Default::default()
                }),
            )
            .unwrap();
            assert_eq!(s.reasoning_effort.as_deref(), Some("medium"));
            assert_eq!(s.temperature, 0.0);
        }

        // Muse accepts up to 16 slots, and rejects > 16.
        let s16 = build(
            &model_dir,
            &root,
            &cfg,
            &cli_profile(ModelProfile { max_slots: Some(16), ..Default::default() }),
        )
        .unwrap();
        assert_eq!(s16.max_slots, 16);
        let err = build(
            &model_dir,
            &root,
            &cfg,
            &cli_profile(ModelProfile { max_slots: Some(17), ..Default::default() }),
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("max_slots must be 1..=16"), "{err:#}");
        {
            let _e = EnvGuard::set(&[("MUSE_REASONING_EFFORT", Some("ultra"))]);
            let err = build(&model_dir, &root, &cfg, &Overrides::default()).unwrap_err();
            assert!(format!("{err:#}").contains("environment"), "{err:#}");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn spec_label_for_all_models_and_modes() {
        assert_eq!(spec_label_for("qwen4", None, None), "DFlash2 + Suffix (fastest)");
        assert_eq!(spec_label_for("qwen4", Some("auto"), Some(1)), "DFlash2 + Suffix (fastest)");
        assert_eq!(spec_label_for("qwen4", Some("mtp"), None), "MTP-1 + Suffix");
        assert_eq!(spec_label_for("qwen4", Some("mtp"), Some(3)), "MTP-3 + Suffix");
        assert_eq!(spec_label_for("qwen4", Some("mtp"), Some(9)), "MTP-3 + Suffix");
        assert_eq!(spec_label_for("qwen4", Some("off"), None), "Off (plain decoding)");

        assert_eq!(spec_label_for("flash-next", Some("mtp"), None), "MTP-3 + Suffix");
        assert_eq!(spec_label_for("nemochonk", None, None), "MTP-2");
        assert_eq!(spec_label_for("nemochonk", Some("auto"), Some(2)), "MTP-2");
        assert_eq!(spec_label_for("nemochonk", Some("mtp"), Some(3)), "MTP-3");
        assert_eq!(spec_label_for("nemochonk", Some("mtp"), Some(0)), "MTP-1");
        assert_eq!(spec_label_for("nemochonk", Some("off"), None), "Off (plain decoding)");
    }

    #[test]
    fn old_config_without_profiles_still_loads() {
        let cfg = parse_config(
            r#"{"models_dir":"/tmp/models","last_model":"qwen4","host":"127.0.0.1","port":8089,"setup_completed":true}"#,
        )
        .unwrap();
        assert_eq!(cfg.last_model.as_deref(), Some("qwen4"));
        assert!(cfg.models.is_empty());
        assert_eq!(cfg.effective_profile("qwen4"), builtin_profile("qwen4"));
    }

    #[test]
    fn legacy_global_settings_move_into_last_model_profile() {
        let cfg = parse_config(
            r#"{"models_dir":"/tmp/models","last_model":"nemochonk","host":"127.0.0.1","port":8099,
                "max_context":null,"max_slots":6,"prefix_cache":true,"temperature":0.5,"setup_completed":true}"#,
        )
        .unwrap();
        let nemo = cfg.saved_profile("nemochonk");
        assert_eq!(nemo.max_slots, Some(6));
        assert_eq!(nemo.prefix_cache, Some(true));
        assert_eq!(nemo.temperature, Some(0.5));
        assert_eq!(nemo.max_context, None);
        assert!(cfg.saved_profile("qwen4") == ModelProfile::default());

        // Legacy fields are not written back.
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("\"nemochonk\""), "{json}");
        let top: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(top.get("max_slots").is_none() && top.get("temperature").is_none(), "{json}");

        // Muse supports multi-slot: legacy max_slots is preserved into muse's profile.
        let muse = parse_config(
            r#"{"models_dir":"/tmp/m","last_model":"muse","host":"h","port":1,"max_slots":6,"max_tokens":8192}"#,
        )
        .unwrap();
        assert_eq!(muse.saved_profile("muse").max_slots, Some(6));
        assert_eq!(muse.saved_profile("muse").max_tokens, Some(8192));
    }

    #[test]
    fn config_problems_are_reported_ignored_and_kept() {
        let base = |models: &str| {
            format!(r#"{{"models_dir":"/tmp/m","last_model":null,"host":"h","port":1,"future_key":[1,2],"models":{models}}}"#)
        };
        let cfg = parse_config(&base(
            r#"{"muse":{"temprature":1.0,"top_p":0.9,"min_p":0.05,"speculative":"mtp"},
                "qwen4":{"top_k":40,"temperature":3.0,"max_slots":4},
                "gpt":{"x":1},"mistral5":{"max_slots":2}}"#,
        ))
        .unwrap();
        let w = cfg.warnings.join("\n");
        for needle in [
            "\"temprature\": unknown setting (did you mean \"temperature\"?)",
            "\"min_p\": unknown setting",
            "\"muse\".\"speculative\": muse has no MTP head",
            "\"qwen4\".\"top_k\": `top_k` only applies to muse",
            "\"qwen4\".\"temperature\": temperature must be 0..=2",
            "\"gpt\": unknown model",
            "\"mistral5\": unknown model (use the model id \"nemochonk\")",
        ] {
            assert!(w.contains(needle), "missing {needle:?} in:\n{w}");
        }
        // valid settings still apply, broken ones fall back to the default
        let muse = cfg.effective_profile("muse");
        assert_eq!(muse.top_p, Some(0.9));
        assert_eq!(muse.speculative.as_deref(), Some("auto"));
        let qwen = cfg.effective_profile("qwen4");
        assert_eq!(qwen.max_slots, Some(4));
        assert_eq!(qwen.temperature, Some(crate::gen_defaults::DEFAULT_TEMPERATURE));
        assert_eq!(qwen.top_k, None);

        // nothing is lost on save: unknown keys, unusable values, unknown models, top-level keys
        let saved: serde_json::Value = {
            let mut v = serde_json::to_value(&cfg).unwrap();
            for (id, raw) in &cfg.unknown_models {
                v["models"][id] = raw.clone();
            }
            v
        };
        assert_eq!(saved["future_key"], serde_json::json!([1, 2]));
        assert_eq!(saved["models"]["muse"]["temprature"], 1.0);
        assert_eq!(saved["models"]["muse"]["min_p"], 0.05);
        assert_eq!(saved["models"]["muse"]["speculative"], "mtp");
        assert_eq!(saved["models"]["qwen4"]["temperature"], 3.0);
        assert_eq!(saved["models"]["gpt"], serde_json::json!({"x": 1}));
        assert_eq!(saved["models"]["mistral5"], serde_json::json!({"max_slots": 2}));

        // only unreadable files fail (load_config then backs them up and uses defaults)
        assert!(parse_config("{ not json").is_err());
        assert!(parse_config("[1, 2]").is_err());
    }

    #[test]
    fn broken_or_future_config_does_not_block_the_cli() {
        let _lock = lock_global_state();
        let dir = make_temp_dir("cfg_broken");
        let path = dir.join("config.json");
        let _ = CONFIG_PATH_OVERRIDE.set(path.clone());
        if config_path() != path {
            return; // another test already pinned the config path in this process
        }
        fs::write(&path, "{ \"models_dir\": ").unwrap();
        let cfg = load_config().unwrap();
        assert_eq!(cfg.port, UserConfig::default().port);
        assert!(dir.join("config.json.broken").is_file());
        let mut cfg = cfg;
        cfg.models.insert("muse".into(), ModelProfile { temperature: Some(0.9), ..Default::default() });
        cfg.unknown_models.insert("future-model".into(), serde_json::json!({"a": 1}));
        save_config(&cfg).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"temperature\": 0.9\n") && text.contains("\"future-model\""), "{text}");
        assert!(parse_config(&text).is_ok());
        assert!(!dir.join("config.json.tmp").exists());
    }

    #[test]
    fn profiles_store_only_explicit_choices() {
        let builtin = builtin_profile("muse");
        // guided setup: Enter on every default saves nothing ...
        let none = profile_to_save(&builtin, &ModelProfile::default(), &builtin);
        assert_eq!(none, ModelProfile::default());
        // ... a changed value is saved alone, and an earlier explicit choice is kept even if it
        // equals the default
        let saved = ModelProfile { top_p: Some(0.95), ..Default::default() };
        let chosen = ModelProfile { temperature: Some(1.0), ..builtin.clone() };
        let to_save = profile_to_save(&chosen, &saved, &builtin);
        assert_eq!(to_save, ModelProfile { temperature: Some(1.0), top_p: Some(0.95), ..Default::default() });
        let json = serde_json::to_string(&to_save).unwrap();
        assert_eq!(json, r#"{"temperature":1.0,"top_p":0.95}"#);
        // so a changed built-in default still reaches this user
        let mut cfg = UserConfig::default();
        cfg.models.insert("muse".into(), to_save);
        assert_eq!(cfg.effective_profile("muse").top_k, builtin.top_k);
        assert_eq!(cfg.effective_profile("muse").max_context, builtin.max_context);
    }

    #[test]
    fn shared_env_vars_do_not_break_muse_and_mtp0_keeps_suffix() {
        let _lock = lock_global_state();
        let _env = clean_env();
        {
            let _e = EnvGuard::set(&[("MAX_SLOTS", Some("16")), ("MTP", Some("2"))]);
            let (p, notes) = ModelProfile::from_env_noted("muse");
            assert_eq!((p.max_slots, p.speculative.as_deref(), p.mtp_depth), (Some(16), None, None));
            assert_eq!(notes.len(), 1, "{notes:?}");
            assert!(resolve_profile(&UserConfig::default(), "muse", &Overrides::default()).is_ok());
            // still applied to the models they are meant for
            let _e2 = EnvGuard::set(&[("MAX_SLOTS", Some("8")), ("MTP", Some("2"))]);
            let q = resolve_profile(&UserConfig::default(), "qwen4", &Overrides::default()).unwrap();
            assert_eq!((q.max_slots, q.speculative.as_deref(), q.mtp_depth), (Some(8), Some("mtp"), Some(2)));
        }
        {
            // MTP=0: no drafter and no MTP, but suffix drafting stays on (as before profiles);
            // for muse it means "no drafter"
            let _e = EnvGuard::set(&[("MTP", Some("0"))]);
            let q = resolve_profile(&UserConfig::default(), "qwen4", &Overrides::default()).unwrap();
            assert_eq!(q.speculative.as_deref(), Some("suffix"));
            let m = resolve_profile(&UserConfig::default(), "muse", &Overrides::default()).unwrap();
            assert_eq!(m.speculative.as_deref(), Some("off"));
        }
        {
            // EXPERT_CACHE_GB=0 means all experts resident
            let _e = EnvGuard::set(&[("EXPERT_CACHE_GB", Some("0"))]);
            let f = resolve_profile(&UserConfig::default(), "flash-next", &Overrides::default()).unwrap();
            assert_eq!(f.expert_cache_gb, Some(0.0));
        }
    }

    #[test]
    fn shortcut_parses_model_and_run_flags() {
        let argv = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (ra, cfg) = parse_shortcut(&argv(&["muse", "--temperature", "1.0", "--reasoning-effort", "low"])).unwrap();
        assert_eq!(ra.model.as_deref(), Some("muse"));
        assert_eq!(ra.temperature, Some(1.0));
        assert_eq!(ra.reasoning_effort.as_deref(), Some("low"));
        assert!(cfg.is_none());

        let (ra, cfg) = parse_shortcut(&argv(&["mistral5", "--config", "/tmp/x.json", "--no-tui"])).unwrap();
        assert_eq!(ra.model.as_deref(), Some("mistral5"));
        assert!(ra.no_tui);
        assert_eq!(cfg.as_deref(), Some(Path::new("/tmp/x.json")));

        let (ra, _) = parse_shortcut(&argv(&["./my-model"])).unwrap();
        assert_eq!(ra.model.as_deref(), Some("./my-model"));

        assert!(parse_shortcut(&argv(&["gpt5"])).is_err());
        assert!(parse_shortcut(&argv(&["muse", "qwen4"])).is_err());
    }

    #[test]
    fn build_serve_args_qwen4_mtp_env_and_cli_precedence() {
        let _lock = lock_global_state();
        let _env = clean_env();

        let root = make_temp_dir("qwen4_prec");
        let model_dir = root.join(MODEL_CATALOG[0].folder_name);
        let draft_dir = root.join(MODEL_CATALOG[0].draft_folder_name);
        write_ready_qwen_dir(&model_dir, false);
        write_ready_qwen_dir(&draft_dir, false);
        let empty = UserConfig::default();

        // Default with ready DFlash2 draft: uses DFlash2 + Suffix, mtp = 0
        let s_def = build(&model_dir, &root, &empty, &Overrides::default()).unwrap();
        assert!(s_def.draft_dir.is_some());
        assert_eq!(s_def.mtp, Some(0));
        assert!(s_def.suffix);
        assert_eq!(s_def.max_context, 1_048_576);
        assert_eq!(s_def.max_slots, 8);
        assert_eq!(s_def.prefix_cache, Some(true));
        assert_eq!(s_def.top_k, None);
        assert_eq!(s_def.temperature, crate::gen_defaults::DEFAULT_TEMPERATURE);
        assert_eq!(s_def.top_p, crate::gen_defaults::DEFAULT_TOP_P);
        assert_eq!(s_def.default_max_tokens, crate::gen_defaults::DEFAULT_MAX_TOKENS);

        // A saved profile is used by `tortoise qwen4` / `tortoise run qwen4` too.
        let mut saved = UserConfig::default();
        saved.models.insert(
            "qwen4".into(),
            ModelProfile {
                speculative: Some("off".into()),
                max_slots: Some(3),
                max_tokens: Some(8192),
                temperature: Some(0.0),
                prefix_cache: Some(false),
                ..Default::default()
            },
        );
        let s_saved = build(&model_dir, &root, &saved, &Overrides::default()).unwrap();
        assert!(s_saved.draft_dir.is_none());
        assert_eq!(s_saved.mtp, Some(0));
        assert!(!s_saved.suffix);
        assert_eq!(s_saved.max_slots, 3);
        assert_eq!(s_saved.default_max_tokens, 8192);
        assert_eq!(s_saved.prefix_cache, Some(false));

        // Env MTP=1 disables DFlash2 on Qwen4 too (not just flash-next!)
        {
            let _e = EnvGuard::set(&[
                ("MTP", Some("1")),
                ("TEMPERATURE", Some("0.2")),
                ("TOP_P", Some("0.8")),
                ("MAX_TOKENS", Some("2048")),
            ]);
            let s_env = build(&model_dir, &root, &empty, &Overrides::default()).unwrap();
            assert!(s_env.draft_dir.is_none());
            assert_eq!(s_env.mtp, Some(1));
            assert_eq!(s_env.temperature, 0.2);
            assert_eq!(s_env.top_p, 0.8);
            assert_eq!(s_env.default_max_tokens, 2048);

            // Env vars override the saved profile.
            let s_cfg = build(&model_dir, &root, &saved, &Overrides::default()).unwrap();
            assert_eq!(s_cfg.mtp, Some(1));
            assert_eq!(s_cfg.temperature, 0.2);
            assert_eq!(s_cfg.default_max_tokens, 2048);
            assert_eq!(s_cfg.max_slots, 3);

            // Explicit flags override env vars.
            let s_cli = build(
                &model_dir,
                &root,
                &saved,
                &cli_profile(ModelProfile {
                    speculative: Some("off".into()),
                    max_tokens: Some(8192),
                    temperature: Some(0.0),
                    top_p: Some(0.9),
                    ..Default::default()
                }),
            )
            .unwrap();
            assert!(s_cli.draft_dir.is_none());
            assert_eq!(s_cli.mtp, Some(0));
            assert!(!s_cli.suffix);
            assert_eq!(s_cli.temperature, 0.0);
            assert_eq!(s_cli.top_p, 0.9);
            assert_eq!(s_cli.default_max_tokens, 8192);
        }

        // Muse-only flags are refused for other models.
        let err = build(
            &model_dir,
            &root,
            &empty,
            &cli_profile(ModelProfile { top_k: Some(40), ..Default::default() }),
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("only applies to muse"), "{err:#}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_serve_args_nemochonk_defaults_and_mtp_override() {
        let _lock = lock_global_state();
        let _env = clean_env();

        let root = make_temp_dir("nemochonk_def");
        let model_dir = root.join(MODEL_CATALOG[3].folder_name);
        write_ready_nemochonk_dir(&model_dir);
        let empty = UserConfig::default();

        let s_def = build(&model_dir, &root, &empty, &Overrides::default()).unwrap();
        assert_eq!(s_def.max_context, 1_048_576);
        assert_eq!(s_def.max_slots, 10);
        assert_eq!(s_def.mtp, Some(2));
        assert!(s_def.draft_dir.is_none());

        let s_mtp3 = build(
            &model_dir,
            &root,
            &empty,
            &cli_profile(ModelProfile { speculative: Some("mtp".into()), mtp_depth: Some(3), ..Default::default() }),
        )
        .unwrap();
        assert_eq!(s_mtp3.mtp, Some(3));

        // A saved MTP depth applies with the default ("auto") speculative mode.
        let mut saved = UserConfig::default();
        saved.models.insert("nemochonk".into(), ModelProfile { mtp_depth: Some(3), ..Default::default() });
        assert_eq!(build(&model_dir, &root, &saved, &Overrides::default()).unwrap().mtp, Some(3));

        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn monitor_url_defaults_to_saved_host_and_port() {
        assert_eq!(monitor_url_for("0.0.0.0", 8080), "http://127.0.0.1:8080");
        assert_eq!(monitor_url_for("::", 8080), "http://127.0.0.1:8080");
        assert_eq!(monitor_url_for("127.0.0.1", 9000), "http://127.0.0.1:9000");
        assert_eq!(monitor_url_for("192.168.1.5", 8080), "http://192.168.1.5:8080");
    }

    #[test]
    fn cli_accepts_monitor_shortcut_and_monitor_command() {
        let c = Cli::try_parse_from(["tortoise"]).unwrap();
        assert_eq!(c.monitor, None);
        let c = Cli::try_parse_from(["tortoise", "--monitor"]).unwrap();
        assert_eq!(c.monitor, Some(true));
        let c = Cli::try_parse_from(["tortoise", "--monitor", "on"]).unwrap();
        assert_eq!(c.monitor, Some(true));
        let c = Cli::try_parse_from(["tortoise", "--monitor", "off"]).unwrap();
        assert_eq!(c.monitor, Some(false));
        let c = Cli::try_parse_from(["tortoise", "monitor"]).unwrap();
        match c.command {
            Some(CliCommand::Monitor(a)) => {
                assert!(a.url.is_none());
                assert!(!a.demo);
            }
            other => panic!("expected monitor command, got {other:?}"),
        }
    }

    #[test]
    fn update_version_parsing_and_comparison() {
        assert_eq!(parse_version("v0.1.39"), Some(vec![0, 1, 39]));
        assert_eq!(parse_version("0.1.39"), Some(vec![0, 1, 39]));
        assert_eq!(parse_version("v0.1.40-rc.1"), Some(vec![0, 1, 40]));
        assert_eq!(parse_version("not-a-version"), None);
        assert!(parse_version("v0.1.40").unwrap() > parse_version("0.1.9").unwrap());
        assert!(parse_version("v0.2.0").unwrap() > parse_version("v0.1.99").unwrap());
        assert!(parse_version("v0.1.39").unwrap() <= parse_version("v0.1.39").unwrap());
    }

    #[test]
    fn update_checksum_lookup_matches_exact_asset() {
        let d1 = "a".repeat(64);
        let d2 = "b".repeat(64);
        let manifest = format!(
            "{d1}  tortoise-linux-x86_64.tar.gz\n{d2} *tortoise-linux-aarch64.tar.gz\n"
        );
        assert_eq!(checksum_for_asset(&manifest, "tortoise-linux-aarch64.tar.gz"), Some(d2.as_str()));
        assert_eq!(checksum_for_asset(&manifest, "tortoise-linux-x86_64.tar.gz"), Some(d1.as_str()));
        assert_eq!(checksum_for_asset(&manifest, "tortoise"), None);
        assert!(checksum_for_asset("abc123  tortoise-linux-x86_64.tar.gz", "tortoise-linux-x86_64.tar.gz").is_none());
    }

    #[test]
    fn cli_parses_update_command_and_flags() {
        let c = Cli::try_parse_from(["tortoise", "update"]).unwrap();
        match c.command {
            Some(CliCommand::Update(a)) => {
                assert!(!a.check && !a.force && !a.from_source);
            }
            other => panic!("expected update command, got {other:?}"),
        }
        let c = Cli::try_parse_from(["tortoise", "upgrade", "--check"]).unwrap();
        match c.command {
            Some(CliCommand::Update(a)) => assert!(a.check),
            other => panic!("expected upgrade alias, got {other:?}"),
        }
        assert!(matches!(
            Cli::try_parse_from(["tortoise", "update", "--force"]).unwrap().command,
            Some(CliCommand::Update(UpdateArgs { force: true, .. }))
        ));
    }
}
