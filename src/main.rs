mod chat_completions;
mod cli;
mod config;
mod cuda;
mod dflash2;
mod expert_cache;
mod arch;
mod mtp;
mod responses_api;
mod safetensors;
mod scheduler;
mod selftest;
mod suffix;
mod tokenizer;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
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
use crate::tokenizer::Qwen4Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "qwen4-engine", about = "Dedicated Rust+CUDA inference engine for Qwen4 / Qwen3.8-Flash-Next (OpenAI Responses & Chat API)")]
pub struct ServeArgs {
    #[arg(long, default_value = "./Qwen4-35B-A3B-NVFP4")]
    pub model_dir: PathBuf,
    #[arg(long)]
    pub draft_dir: Option<PathBuf>,
    /// Number of speculative draft tokens for DFlash2 (1..=7; default 3 -> T=4 verify at B=1, T=8 at B=2).
    #[arg(long, default_value_t = 3)]
    pub draft_k: usize,
    /// Native Qwen4 Multi-Token Prediction speculative depth (0=off, 1=MTP-1, 2=MTP-2, 3=MTP-3).
    #[arg(long, default_value_t = 0)]
    pub mtp: usize,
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
    #[arg(long, default_value_t = 2048)]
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
    /// Precision for lm_head projection: nvfp4, fp8, bf16, or q2bf16 (2-bit screen + exact BF16 rescore).
    #[arg(long, default_value = "nvfp4")]
    pub lm_head_dtype: String,
    /// Precision for Hyper-Connection projections (mix_down, mix_up): nvfp4, fp8, bf16, or dual (NVFP4 mix_down + FP8 mix_up decode, FP8 prefill).
    #[arg(long, default_value = "nvfp4")]
    pub hc_dtype: String,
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
}

#[tokio::main]
async fn main() -> Result<()> {
    let first_arg = std::env::args().nth(1);
    let is_raw_flag_mode = matches!(
        first_arg.as_deref(),
        Some(a) if a.starts_with('-') && !matches!(a, "-h" | "--help" | "-V" | "--version")
    );

    if is_raw_flag_mode {
        let args = ServeArgs::parse();
        return run_server(args, false).await;
    }

    let parsed = cli::Cli::parse();
    match parsed.command {
        Some(cli::CliCommand::Models(a)) => cli::run_models_cmd(a),
        Some(cli::CliCommand::Doctor) => cli::run_doctor_cmd(),
        Some(cli::CliCommand::Config(a)) => cli::run_config_cmd(a),
        Some(cli::CliCommand::Pull(a)) => cli::run_pull_cmd(a),
        Some(cli::CliCommand::Serve(args)) => run_server(args, false).await,
        Some(cli::CliCommand::Run(run_args)) => {
            if let Some(args) = cli::resolve_guided_or_run(Some(run_args))? {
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
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .try_init();

    info!("Starting qwen4-engine (NVIDIA GB10 sm_121 native Rust + CUDA)");
    info!("Model directory: {:?}", args.model_dir);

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
    let mtp_k = if dflash.is_some() { 0 } else { args.mtp.min(3) };
    let mtp = if mtp_k > 0 {
        Some((MtpModel::load(&args.model_dir, model.config())?, mtp_k))
    } else {
        None
    };
    let is_flash_next = model.config().model_type == "qwen4_exp";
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
    )?;

    let model_name = args
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "qwen4-35b-a3b-nvfp4".to_string());
    let state = Arc::new(AppState { scheduler, tokenizer, model_name: model_name.clone(), is_flash_next });
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("qwen4-engine listening on http://{} (OpenAI Responses API: POST /v1/responses, Chat Completions: POST /v1/chat/completions)", addr);
    if show_ready_card {
        cli::print_ready_card(&args.host, args.port, &model_name);
    }
    axum::serve(listener, app).await?;
    Ok(())
}
