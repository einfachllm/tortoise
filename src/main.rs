mod chat_completions;
mod cli;
mod config;
mod cuda;
mod decision_api;
mod dflash2;
mod expert_cache;
mod gen_defaults;
mod arch;
mod mtp;
mod muse_api;
mod muse_dflash;
mod muse_selftest;
mod muse_tokenizer;
mod nemochonk_api;
mod responses_api;
mod safetensors;
mod scheduler;
mod selftest;
mod suffix;
mod tekken;
mod telemetry;
mod tokenizer;
mod tui;

use anyhow::{Context, Result};
use clap::Parser;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::info;

use crate::config::ModelConfig;
use crate::dflash2::DFlash2Model;
use crate::expert_cache::{ExpertStorageMode, SsdExpertCache};
use crate::arch::EngineModel;
use crate::mtp::MtpModel;
use crate::responses_api::{build_router, AppState};
use crate::safetensors::{DenseSchedule, LinearDtype};
use crate::scheduler::{spawn_scheduler, SchedulerConfig};
use crate::telemetry::Telemetry;
use crate::tokenizer::Qwen4Tokenizer;

static LOG_MUTED: AtomicBool = AtomicBool::new(false);

struct GatedStdout;

impl io::Write for GatedStdout {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if LOG_MUTED.load(Ordering::Relaxed) {
            Ok(buf.len())
        } else {
            io::stdout().write(buf)
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        if LOG_MUTED.load(Ordering::Relaxed) {
            Ok(())
        } else {
            io::stdout().flush()
        }
    }
}

#[derive(Parser, Debug)]
#[command(name = "tortoise", about = "Tortoise: Rust + Blackwell CUDA inference engine with an OpenAI-compatible API (Responses, Chat & Completions)")]
pub struct ServeArgs {
    #[arg(long, default_value = "./Qwen4-35B-A3B-NVFP4")]
    pub model_dir: PathBuf,
    #[arg(long)]
    pub draft_dir: Option<PathBuf>,
    /// Number of speculative draft tokens for DFlash2 (1..=7; default 3 -> T=4 verify at B=1, T=8 at B=2).
    #[arg(long, default_value_t = 3)]
    pub draft_k: usize,
    /// Native Multi-Token Prediction speculative depth (0=off, 1..=3).
    /// Default when omitted: off for Qwen models, MTP-2 for NemoChonk.
    #[arg(long)]
    pub mtp: Option<usize>,
    /// Enable CPU Suffix Automaton (SAM-Decoding) speculative drafting (works standalone or hybrid with --mtp).
    #[arg(long)]
    pub suffix: bool,
    #[arg(long, default_value = "0.0.0.0")]
    pub host: String,
    #[arg(long, default_value_t = 8089)]
    pub port: u16,
    #[arg(long, default_value_t = 262144)]
    pub max_context: usize,
    #[arg(long, default_value_t = 4)]
    pub max_slots: usize,
    #[arg(long, default_value_t = 32)]
    pub max_stored_responses: usize,
    /// Max prefill tokens per step while other agents are decoding.
    /// Smaller = smoother decode, larger = faster prefill.
    #[arg(long, default_value_t = 8192)]
    pub prefill_chunk_busy: usize,
    /// Share of GPU time given to prefill while other agents are decoding (0.05..=1.0).
    #[arg(long, default_value_t = 1.0)]
    pub prefill_share: f64,
    /// Max tokens packed into one prefill pass across requests when nobody is decoding
    /// (1024..=16384). Larger = bigger expert GEMMs, more workspace memory.
    #[arg(long, default_value_t = 16384)]
    pub prefill_batch_tokens: usize,
    /// Precision for dense projections (attention, GDN, PLE, shared expert): nvfp4, fp8, bf16, outer12, or dual (NVFP4 decode M<=8 + FP8 prefill).
    #[arg(long, default_value = "nvfp4")]
    pub dense_dtype: String,
    /// Precision for lm_head projection: q2bf16 (default: 2-bit screen + exact BF16 rescore), nvfp4, fp8, or bf16.
    #[arg(long, default_value = "q2bf16")]
    pub lm_head_dtype: String,
    /// Precision for Hyper-Connection projections (mix_down, mix_up): nvfp4, fp8, bf16, or dual (NVFP4 mix_down + FP8 mix_up decode, FP8 prefill).
    #[arg(long, default_value = "nvfp4")]
    pub hc_dtype: String,
    /// Precision for PLE Engram n-gram table: auto (default: lossless fp8), nf4 (-48% PLE RAM), or fp8.
    #[arg(long, default_value = "auto")]
    pub ple_dtype: String,
    /// Precision for attention KV cache: fp8 (default), q4 (Qwen4/Flash-Next Hadamard 4-bit Lloyd-Max), or bf16 (NemoChonk).
    #[arg(long, default_value = "fp8")]
    pub kv_dtype: String,
    /// Check batched prefill against sequential prefill on the loaded model, then exit.
    #[arg(long)]
    pub selftest_prefill: bool,
    /// Optional GPU/RAM budget in GiB for hot MoE experts; remaining cold experts stream from NVMe SSD.
    /// Omit to keep all routed experts resident in memory.
    #[arg(long)]
    pub expert_cache_gb: Option<f64>,
    /// Parse config.json and print architecture + MoE memory/SSD cache plan, then exit without loading weights.
    #[arg(long)]
    pub print_config: bool,
    /// Disable the live Rosa terminal dashboard (print standard logs instead).
    #[arg(long)]
    pub no_tui: bool,
    /// Default sampling temperature when a request omits `temperature` (0 = greedy).
    #[arg(long, default_value_t = crate::gen_defaults::DEFAULT_TEMPERATURE)]
    pub temperature: f32,
    /// Default nucleus `top_p` when a request omits it.
    #[arg(long, default_value_t = crate::gen_defaults::DEFAULT_TOP_P)]
    pub top_p: f32,
    /// Default output token limit when a request omits `max_tokens` / `max_output_tokens`.
    #[arg(long, default_value_t = crate::gen_defaults::DEFAULT_MAX_TOKENS)]
    pub default_max_tokens: usize,
    /// Muse: default top-k when a request omits `top_k` (0 = off; default 64, or MUSE_TOP_K).
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Muse: default reasoning effort: low, medium, high, xhigh (default xhigh, or MUSE_REASONING_EFFORT).
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Muse: DFlash2 draft block size 2..=16 (default: the drafter's block, or MUSE_DRAFT_BLOCK).
    #[arg(long)]
    pub draft_block: Option<usize>,
    /// Optional Bearer API key required on all endpoints except `/health` (or set `TORTOISE_API_KEY`).
    #[arg(long)]
    pub api_key: Option<String>,
    /// Prefix caching resolved by the launcher (flag > env > profile); overrides TORTOISE_PREFIX_CACHE.
    #[arg(skip)]
    pub prefix_cache: Option<bool>,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn apply_api_key_auth(router: axum::Router, api_key: Option<String>) -> axum::Router {
    let key = api_key
        .or_else(|| std::env::var("TORTOISE_API_KEY").ok())
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty());
    let key = match key {
        Some(k) => std::sync::Arc::new(k),
        None => return router,
    };
    info!("API key authentication enabled (Authorization: Bearer <key>; /health remains open)");
    router.layer(axum::middleware::from_fn(
        move |req: axum::extract::Request, next: axum::middleware::Next| {
            let expected = key.clone();
            async move {
                if req.uri().path() == "/health" {
                    return next.run(req).await;
                }
                let authorized = req
                    .headers()
                    .get(axum::http::header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
                    .map(|tok| constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()))
                    .unwrap_or(false);
                if authorized {
                    next.run(req).await
                } else {
                    use axum::response::IntoResponse;
                    (
                        axum::http::StatusCode::UNAUTHORIZED,
                        axum::Json(serde_json::json!({
                            "error": {
                                "message": "Invalid or missing API key",
                                "type": "authentication_error"
                            }
                        })),
                    )
                        .into_response()
                }
            }
        },
    ))
}

#[tokio::main]
async fn main() -> Result<()> {
    let first_arg = std::env::args().nth(1);
    let is_raw_flag_mode = matches!(
        first_arg.as_deref(),
        Some(a) if a.starts_with('-')
            && !matches!(a, "-h" | "--help" | "-V" | "--version" | "--config" | "--monitor")
            && !a.starts_with("--config=")
            && !a.starts_with("--monitor=")
    );

    if is_raw_flag_mode {
        let args = ServeArgs::parse();
        return run_server(args, false).await;
    }

    let parsed = cli::Cli::parse();
    if let Some(path) = parsed.config.as_deref() {
        cli::set_config_path(path);
    }
    if parsed.monitor == Some(true) && parsed.command.is_none() {
        return tui::run_remote_monitor(cli::default_monitor_url(), false).await;
    }
    match parsed.command {
        Some(cli::CliCommand::Models(a)) => cli::run_models_cmd(a),
        Some(cli::CliCommand::Doctor) => cli::run_doctor_cmd(),
        Some(cli::CliCommand::Monitor(a)) => {
            let url = a.url.unwrap_or_else(cli::default_monitor_url);
            tui::run_remote_monitor(url, a.demo).await
        }
        Some(cli::CliCommand::Config(a)) => cli::run_config_cmd(a),
        Some(cli::CliCommand::Pull(a)) => cli::run_pull_cmd(a),
        Some(cli::CliCommand::Update(a)) => cli::run_update_cmd(a),
        Some(cli::CliCommand::Serve(args)) => run_server(args, false).await,
        Some(cli::CliCommand::Shortcut(argv)) => {
            let (run_args, config) = cli::parse_shortcut(&argv)?;
            if let Some(path) = config.as_deref() {
                cli::set_config_path(path);
            }
            let no_tui = run_args.no_tui;
            let api_key = run_args.api_key.clone();
            if let Some(mut args) = cli::resolve_guided_or_run(Some(run_args))? {
                args.no_tui = no_tui;
                if api_key.is_some() {
                    args.api_key = api_key;
                }
                run_server(args, true).await
            } else {
                Ok(())
            }
        }
        Some(cli::CliCommand::Run(run_args)) => {
            let no_tui = run_args.no_tui;
            let api_key = run_args.api_key.clone();
            if let Some(mut args) = cli::resolve_guided_or_run(Some(run_args))? {
                args.no_tui = no_tui;
                if api_key.is_some() {
                    args.api_key = api_key;
                }
                run_server(args, true).await
            } else {
                Ok(())
            }
        }
        None => {
            if let Some(args) = cli::resolve_guided_or_run(None)? {
                run_server(args, true).await
            } else {
                Ok(())
            }
        }
    }
}

async fn run_server(args: ServeArgs, show_ready_card: bool) -> Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_writer(|| GatedStdout)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .try_init();

    info!("Starting Tortoise (NVIDIA GB10 sm_121 native Rust + CUDA)");
    if let Some(pc) = args.prefix_cache {
        // already resolved by the launcher (flag > env > profile), so it wins over the env var
        crate::gen_defaults::set_prefix_cache(pc);
    }
    crate::gen_defaults::init(args.temperature, args.top_p, args.default_max_tokens);
    info!(
        "Generation defaults: temperature={:.2}, top_p={:.2}, max_tokens={}",
        crate::gen_defaults::temperature(),
        crate::gen_defaults::top_p(),
        crate::gen_defaults::max_tokens()
    );
    info!("Model directory: {:?}", args.model_dir);

    if crate::arch::decision::is_decision_model(&args.model_dir) {
        let max_seq = args.max_context.min(131072);
        let tokenizer = crate::arch::decision::DecisionTokenizer::load(&args.model_dir)?;
        let model = crate::arch::decision::DecisionModel::load(&args.model_dir, &tokenizer, max_seq)?;
        let model_name = args
            .model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "nvidia-nemotron-3.5-decision-8b-nvfp4".to_string());
        let state = Arc::new(crate::decision_api::DecisionAppState::new(
            model,
            tokenizer,
            model_name.clone(),
        ));
        let app = apply_api_key_auth(crate::decision_api::build_decision_router(state), args.api_key.clone());
        let addr = format!("{}:{}", args.host, args.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        info!(
            "NemotronForDecision listening on http://{} (POST /v1/systemone, POST /v1/decisions, GET /v1/models)",
            addr
        );
        if show_ready_card {
            cli::print_ready_card(&args.host, args.port, &model_name);
        }
        axum::serve(listener, app).await?;
        return Ok(());
    }

    if crate::arch::muse::MuseConfig::is_muse_dir(&args.model_dir) {
        cuda::init_device(0)?;
        if args.selftest_prefill {
            if let Some(golden) = std::env::var_os("MUSE_VISION_TEST") {
                return crate::arch::muse_vision::vision_test(&args.model_dir, &PathBuf::from(golden));
            }
            let mut model = crate::arch::muse::MuseModel::load(&args.model_dir)?;
            let golden = std::env::var("MUSE_GOLDEN").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("muse_golden.safetensors"));
            let out = std::env::var("MUSE_GOLDEN_OUT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("muse_engine.safetensors"));
            if let Ok(pf) = std::env::var("MUSE_SPEC_PROMPTS") {
                let dd = args.draft_dir.clone().context("--draft-dir required for MUSE_SPEC_PROMPTS")?;
                let max_new = std::env::var("MUSE_MAX_NEW").ok().and_then(|s| s.parse().ok()).unwrap_or(512);
                return crate::muse_selftest::spec_bench(&mut model, &dd, &PathBuf::from(pf), max_new);
            }
            if let Ok(spec) = std::env::var("MUSE_MIXED_TEST") {
                let v: Vec<usize> = spec.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                let (chunk, b, blk) = (v.first().copied().unwrap_or(512), v.get(1).copied().unwrap_or(4), v.get(2).copied().unwrap_or(4));
                return crate::muse_selftest::mixed_test(&mut model, chunk, b, blk);
            }
            if std::env::var_os("MUSE_TREE_TEST").is_some() {
                return crate::muse_selftest::tree_test(&mut model);
            }
            if let Ok(ctx) = std::env::var("MUSE_BENCH") {
                let ctx: usize = ctx.parse().unwrap_or(1024);
                return crate::muse_selftest::bench(&mut model, ctx, 64);
            }
            let chunk = std::env::var("MUSE_CHUNK").ok().and_then(|s| s.parse().ok()).unwrap_or(2048);
            return crate::muse_selftest::run(&mut model, &golden, &out, chunk);
        }
        let tokenizer = std::sync::Arc::new(crate::muse_tokenizer::MuseTokenizer::load(&args.model_dir)?);
        if let Ok(f) = std::env::var("MUSE_TEMPLATE_TEST") {
            return crate::muse_selftest::template_test(&PathBuf::from(f));
        }
        if let Ok(f) = std::env::var("MUSE_TOK_TEST") {
            return crate::muse_selftest::tokenizer_test(&tokenizer, &PathBuf::from(f));
        }
        let model = crate::arch::muse::MuseModel::load(&args.model_dir)?;
        // DFlash2 drafter: --draft-dir, else a sibling "<model>-assistant" directory when present.
        let draft_dir = args.draft_dir.clone().or_else(|| {
            let name = args.model_dir.file_name()?.to_string_lossy().to_string();
            let cand = args.model_dir.with_file_name(format!("{}-assistant", name));
            cand.join("config.json").exists().then_some(cand)
        });
        // `--mtp 0` without `--draft-dir` (what `tortoise` passes for "Off") disables drafting.
        let no_draft = std::env::var("MUSE_NO_DRAFT").map(|v| v == "1").unwrap_or(false)
            || (args.draft_dir.is_none() && args.mtp == Some(0));
        let drafter = match draft_dir {
            Some(ref d) if !no_draft => Some(crate::muse_dflash::MuseDrafter::load(d, &model)?),
            _ => None,
        };
        let draft_block = args.draft_block
            .or_else(|| std::env::var("MUSE_DRAFT_BLOCK").ok().and_then(|v| v.parse::<usize>().ok()))
            .unwrap_or(drafter.as_ref().map(|d| d.cfg.block).unwrap_or(1)).clamp(1, 16);
        let max_ctx = args.max_context.min(model.cfg.max_pos).max(4096);
        let num_slots = args.max_slots.clamp(1, crate::arch::muse::MUSE_MAX_SLOTS);
        let prefix_cache_enabled = crate::gen_defaults::prefix_cache_enabled();
        let model_name = "muse-glimmer-1.5-30b".to_string();
        let spec_label = if drafter.is_some() { format!("DFlash2 block {}", draft_block) } else { "no speculative decoding".to_string() };
        let drafter_max_k = if drafter.is_some() { draft_block.saturating_sub(1) } else { 0 };
        let telemetry = Telemetry::new(
            model_name.clone(),
            spec_label.clone(),
            drafter_max_k,
            args.host.clone(),
            args.port,
            num_slots,
            max_ctx,
        );
        let has_vision = model.vision.is_some();
        let engine = crate::muse_api::MuseEngine::new(
            model,
            drafter,
            max_ctx,
            num_slots,
            draft_block,
            prefix_cache_enabled,
            telemetry.clone(),
        )?;
        let job_tx = crate::muse_api::spawn_engine(engine);
        let default_effort = args.reasoning_effort.clone()
            .or_else(|| std::env::var("MUSE_REASONING_EFFORT").ok())
            .unwrap_or_else(|| "xhigh".to_string());
        if !matches!(default_effort.as_str(), "low" | "medium" | "high" | "xhigh") {
            anyhow::bail!(
                "reasoning effort must be one of low, medium, high, xhigh (got {:?} from --reasoning-effort or MUSE_REASONING_EFFORT)",
                default_effort
            );
        }
        let state = Arc::new(crate::muse_api::MuseAppState {
            job_tx,
            tokenizer,
            model_name: model_name.clone(),
            max_ctx,
            has_vision,
            default_effort,
            default_max_tokens: args.default_max_tokens,
            default_top_k: args.top_k
                .or_else(|| std::env::var("MUSE_TOP_K").ok().and_then(|v| v.trim().parse().ok()))
                .unwrap_or(crate::muse_api::MUSE_DEFAULT_TOP_K),
            telemetry: telemetry.clone(),
            responses: std::sync::Mutex::new(crate::muse_api::MuseResponseStore::new(128)),
        });
        telemetry::spawn_headless_stats_logger(telemetry);
        let app = apply_api_key_auth(crate::muse_api::build_router(state), args.api_key.clone());
        let addr = format!("{}:{}", args.host, args.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        info!(
            "Muse Glimmer 1.5 30B listening on http://{} ({} continuous-batching slot(s), prefix cache {}, {}, ctx {}; /v1/chat/completions, /v1/responses, /v1/completions, /v1/models, /v1/telemetry)",
            addr, num_slots, if prefix_cache_enabled { "ON" } else { "OFF" }, spec_label, max_ctx
        );
        if show_ready_card {
            cli::print_ready_card(&args.host, args.port, &model_name);
        }
        axum::serve(listener, app).await?;
        return Ok(());
    }

    if crate::arch::nemochonk::NemoChonkConfig::is_nemochonk_dir(&args.model_dir) {
        let cfg = crate::arch::nemochonk::NemoChonkConfig::from_model_dir(&args.model_dir)?;
        if args.print_config {
            println!("{:#?}", cfg);
            return Ok(());
        }
        cuda::init_device(0)?;
        let tokenizer = crate::tekken::TekkenTokenizer::load(&args.model_dir)?;
        let model = crate::arch::nemochonk::NemoChonkModel::load(&args.model_dir)?;
        let nemo_mtp_k = crate::nemochonk_api::resolve_nemo_mtp_k(args.mtp, model.weights.mtp.is_some());
        let cublas = cuda::CublasHandle::new()?;
        cublas.set_dual_nvfp4_max_m(32);
        let max_ctx = args.max_context.min(cfg.max_position_embeddings);
        let kv_fp8 = match args.kv_dtype.to_ascii_lowercase().as_str() {
            "fp8" => true,
            "bf16" => false,
            other => anyhow::bail!(
                "Unsupported --kv-dtype '{}' for NemoChonk (expected 'fp8' or 'bf16')",
                other
            ),
        };
        info!(
            "NemoChonk DSA KV cache dtype: {} (max_ctx={})",
            if kv_fp8 { "fp8 (per-token E4M3FN)" } else { "bf16" },
            max_ctx
        );
        let cache = crate::arch::nemochonk::NemoSessionCache::alloc(&cfg, max_ctx, kv_fp8)?;
        let max_prefill_t = std::env::var("NEMO_MAX_PREFILL_T")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16384)
            .clamp(4096, 16384);
        let mut ws = crate::arch::nemochonk::NemoWorkspace::alloc(&cfg, max_prefill_t)?;
        let nemo_dflash_opt_in = args.draft_dir.is_some()
            || std::env::var("NEMO_USE_DFLASH").as_deref() == Ok("1");
        let nemo_dflash_disabled = !nemo_dflash_opt_in
            || std::env::var("NEMO_NO_DFLASH").as_deref() == Ok("1")
            || args.mtp == Some(0);
        let nemo_draft_dir = if nemo_dflash_disabled {
            None
        } else {
            args.draft_dir.clone().or_else(|| {
                let candidates = [
                    args.model_dir.parent().map(|p| p.join("TensorFold/NemoChonk-Nano-95B-A7B-DFlash2")),
                    args.model_dir.parent().map(|p| p.join("NemoChonk-Nano-95B-A7B-DFlash2")),
                ];
                candidates
                    .into_iter()
                    .flatten()
                    .find(|p| p.join("model.safetensors").exists() && p.join("config.json").exists())
            })
        };
        let nemo_dflash = if let Some(ref dd) = nemo_draft_dir {
            match dflash2::DFlash2Model::load_with_head(dd, cfg.dim, cfg.vocab_size, &model.weights.output) {
                Ok(df) => {
                    ws.enable_dflash_taps(cfg.dim)?;
                    Some(df)
                }
                Err(e) => {
                    tracing::warn!("Failed to load NemoChonk DFlash2 from {:?}: {} (falling back to MTP)", dd, e);
                    None
                }
            }
        } else {
            None
        };
        let mut inner = crate::nemochonk_api::NemoServerInner {
            model,
            cublas,
            cache,
            ws,
        };
        if args.selftest_prefill {
            return crate::nemochonk_api::run_nemo_selftest(&mut inner, &tokenizer, nemo_mtp_k);
        }
        let model_name = "nemochonk-nano-95b-a7b-preview".to_string();
        let num_slots = args.max_slots.clamp(1, crate::arch::nemochonk::NEMO_MAX_SLOTS);
        let max_ctx = inner.cache.max_ctx;
        let crate::nemochonk_api::NemoServerInner { model, cublas, cache: slot0_cache, ws } = inner;
        let spec_label = if let Some(ref df) = nemo_dflash {
            format!("DFlash2-{}", df.config.block_size)
        } else {
            crate::nemochonk_api::nemo_mtp_label(nemo_mtp_k)
        };
        let telemetry = Telemetry::new(
            model_name.clone(),
            spec_label,
            if nemo_dflash.is_some() { 15 } else { nemo_mtp_k },
            args.host.clone(),
            args.port,
            num_slots,
            max_ctx,
        );
        let job_tx = crate::nemochonk_api::spawn_nemo_scheduler(
            model,
            cublas,
            slot0_cache,
            ws,
            num_slots,
            nemo_mtp_k,
            nemo_dflash,
            telemetry.clone(),
        )?;
        let state = Arc::new(crate::nemochonk_api::NemoAppState {
            job_tx,
            tokenizer,
            vocab_size: cfg.vocab_size,
            model_name: model_name.clone(),
            telemetry: telemetry.clone(),
        });
        telemetry::spawn_headless_stats_logger(telemetry);
        let app = apply_api_key_auth(crate::nemochonk_api::build_nemo_router(state), args.api_key.clone());
        let addr = format!("{}:{}", args.host, args.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        info!(
            "NemoChonk-Nano-95B listening on http://{} ({} continuous-batching slots, prefix cache ON; /v1/chat/completions, /v1/completions, /v1/models, /v1/telemetry)",
            addr, num_slots
        );
        if show_ready_card {
            cli::print_ready_card(&args.host, args.port, &model_name);
        }
        axum::serve(listener, app).await?;
        return Ok(());
    }

    let cfg = ModelConfig::from_model_dir(&args.model_dir).unwrap_or_else(|_| ModelConfig::qwen4_35b_a3b());
    let expert_mode = match args.expert_cache_gb {
        Some(gb) if gb > 0.0 => ExpertStorageMode::SsdTiered {
            cache_budget_bytes: (gb * 1024.0 * 1024.0 * 1024.0) as usize,
        },
        _ => ExpertStorageMode::Resident,
    };
    if args.print_config {
        let layout = cfg.expert_layout();
        let total_gib = cfg.total_resident_expert_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let active_mib = cfg.active_expert_bytes_per_token() as f64 / (1024.0 * 1024.0);
        println!("model_type: {}", cfg.model_type);
        println!(
            "layers: {} ({} GDN + {} QSA), H={}, HC={}x{} (lowrank={}), vocab={}",
            cfg.num_layers,
            cfg.num_gdn_layers(),
            cfg.num_full_attn_layers(),
            cfg.hidden_size,
            cfg.hc_count,
            cfg.hidden_size,
            cfg.hc_lowrank,
            cfg.vocab_size
        );
        println!(
            "GDN: k_heads={} v_heads={} head_dim={} qkv_dim={} v_dim={}",
            cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_key_head_dim, cfg.gdn_qkv_dim(), cfg.gdn_v_dim()
        );
        println!(
            "QSA: q_heads={} kv_heads={} head_dim={} budget={} compress={}",
            cfg.qsa_q_heads, cfg.qsa_kv_heads, cfg.qsa_head_dim, cfg.qsa_idx_budget, cfg.qsa_idx_compress_ratio
        );
        println!(
            "MoE: experts={} top_k={} inter={} shared_inter={} (per_expert_slot={:.2} MiB, all_resident={:.2} GiB, active/tok={:.1} MiB)",
            cfg.num_experts,
            cfg.top_k,
            cfg.moe_inter,
            cfg.shared_inter,
            layout.total_slot_bytes() as f64 / (1024.0 * 1024.0),
            total_gib,
            active_mib
        );
        println!(
            "PLE: layer_idx={:?} embed_dim={} head_dim={} shards={} dtype={:?}",
            cfg.ple_layer_idx(),
            cfg.ple_embed_dim,
            cfg.ple_head_dim(),
            cfg.ple_ngram_shards,
            cfg.ple_embedding_dtype
        );
        match expert_mode {
            ExpertStorageMode::Resident => println!("expert_storage: Resident (all {} experts in VRAM/RAM)", cfg.total_routed_experts()),
            ExpertStorageMode::SsdTiered { cache_budget_bytes } => {
                struct DummySink;
                impl crate::expert_cache::ExpertSlotSink for DummySink {
                    fn upload_slot(&mut self, _: usize, _: &crate::expert_cache::ExpertDiskEntry, _: &crate::expert_cache::StagedExpertPayload) -> Result<()> { Ok(()) }
                }
                let slots = SsdExpertCache::<DummySink>::slots_for_budget(&cfg, cache_budget_bytes);
                let pct = 100.0 * (slots as f64) / (cfg.total_routed_experts() as f64);
                println!(
                    "expert_storage: SsdTiered (budget={:.2} GiB -> {} / {} hot expert slots [{:.1}% resident], cold tail on SSD)",
                    cache_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    slots,
                    cfg.total_routed_experts(),
                    pct
                );
            }
        }
        return Ok(());
    }

    let dense_sched = DenseSchedule::parse(&args.dense_dtype)?;
    let lm_head_dtype = LinearDtype::parse(&args.lm_head_dtype)?;
    let hc_dtype = LinearDtype::parse(&args.hc_dtype)?;
    let ple_q4 = match args.ple_dtype.to_ascii_lowercase().as_str() {
        "auto" => false,
        "nf4" | "q4" | "4" => true,
        "fp8" | "8" => false,
        other => anyhow::bail!("Unknown --ple-dtype '{}' (expected auto, nf4, or fp8)", other),
    };
    let kv_q4 = match args.kv_dtype.to_ascii_lowercase().as_str() {
        "q4" | "turbo" | "int4" | "4" => true,
        "fp8" | "8" => false,
        other => anyhow::bail!("Unknown --kv-dtype '{}' (expected q4 or fp8)", other),
    };
    crate::arch::qwen4::set_ple_q4_enabled(ple_q4);
    crate::arch::qwen4::set_kv_q4_enabled(kv_q4);
    let tokenizer = Arc::new(Qwen4Tokenizer::load(&args.model_dir)?);
    let model = EngineModel::load_with_options(&args.model_dir, dense_sched, lm_head_dtype, hc_dtype, expert_mode)?;
    if args.selftest_prefill {
        return selftest::run(&model, &tokenizer);
    }
    let dflash = if let Some(ref ddir) = args.draft_dir {
        let df_blk_sz = args.draft_k.clamp(1, 7) + 1;
        info!("DFlash2 speculative config: draft_k={} (verify T={} at B=1, auto-scaled for B>1)", df_blk_sz - 1, df_blk_sz);
        Some((DFlash2Model::load(ddir, &model)?, df_blk_sz))
    } else {
        None
    };
    let mtp_k = if dflash.is_some() { 0 } else { args.mtp.unwrap_or(0).min(3) };
    let mtp = if mtp_k > 0 {
        Some((MtpModel::load(&args.model_dir, model.config())?, mtp_k))
    } else {
        None
    };
    let is_flash_next = model.config().model_type == "qwen4_exp";
    let model_name = args
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "qwen4-35b-a3b-nvfp4".to_string());
    let (drafter_label, drafter_max_k) = match (&dflash, &mtp, args.suffix) {
        (Some((_, blk)), _, true) => ("DFlash2 + SAM".to_string(), blk.saturating_sub(1)),
        (Some((_, blk)), _, false) => ("DFlash2".to_string(), blk.saturating_sub(1)),
        (None, Some((_, k)), true) => (format!("MTP-{} + SAM", k), *k),
        (None, Some((_, k)), false) => (format!("MTP-{}", k), *k),
        (None, None, true) => ("SAM".to_string(), 7),
        (None, None, false) => ("None".to_string(), 0),
    };
    let telemetry = Telemetry::new(
        model_name.clone(),
        drafter_label,
        drafter_max_k,
        args.host.clone(),
        args.port,
        args.max_slots.clamp(1, 8),
        args.max_context,
    );
    let vision_config = if model.has_vision() {
        model.config().vision.clone()
    } else {
        None
    };
    let scheduler = spawn_scheduler(
        model,
        dflash,
        mtp,
        args.max_context,
        args.max_slots,
        args.max_stored_responses,
        SchedulerConfig {
            prefill_chunk_busy: args.prefill_chunk_busy,
            prefill_share: args.prefill_share,
            prefill_batch_tokens: args.prefill_batch_tokens,
            use_suffix: args.suffix,
        },
        telemetry.clone(),
    )?;

    let state = Arc::new(AppState {
        scheduler,
        tokenizer,
        model_name: model_name.clone(),
        is_flash_next,
        vision_config,
        telemetry: telemetry.clone(),
    });
    let app = apply_api_key_auth(build_router(state), args.api_key.clone());

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("Tortoise listening on http://{} (OpenAI Responses API: POST /v1/responses, Chat Completions: POST /v1/chat/completions)", addr);

    let env_no_tui = std::env::var("TORTOISE_NO_TUI")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false);
    let use_tui = show_ready_card && !args.no_tui && !env_no_tui && tui::is_tty_stdout();

    if use_tui {
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_tui = shutdown.clone();
        let sh_srv = shutdown.clone();
        LOG_MUTED.store(true, Ordering::Relaxed);
        let tui_task = tokio::spawn(async move {
            tui::run_live_tui(telemetry, sh_tui).await;
        });
        let server_res = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = tokio::signal::ctrl_c().await;
                sh_srv.store(true, Ordering::Relaxed);
            })
            .await;
        shutdown.store(true, Ordering::Relaxed);
        let _ = tui_task.await;
        LOG_MUTED.store(false, Ordering::Relaxed);
        server_res?;
    } else {
        telemetry::spawn_headless_stats_logger(telemetry);
        if show_ready_card {
            cli::print_ready_card(&args.host, args.port, &model_name);
        }
        axum::serve(listener, app).await?;
    }
    Ok(())
}
