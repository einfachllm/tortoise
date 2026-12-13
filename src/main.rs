mod chat_completions;
mod cuda;
mod dflash2;
mod model;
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

use crate::dflash2::DFlash2Model;
use crate::model::Qwen4Model;
use crate::mtp::MtpModel;
use crate::responses_api::{build_router, AppState};
use crate::safetensors::{DenseSchedule, LinearDtype};
use crate::scheduler::{spawn_scheduler, SchedulerConfig};
use crate::tokenizer::Qwen4Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "qwen4-engine", about = "Dedicated Rust+CUDA inference engine for Qwen4-35B-A3B-NVFP4 (OpenAI Responses API)")]
struct Args {
    #[arg(long, default_value = "./Qwen4-35B-A3B-NVFP4")]
    model_dir: PathBuf,
    #[arg(long)]
    draft_dir: Option<PathBuf>,
    /// Number of speculative draft tokens for DFlash2 (1..=7; default 3 -> T=4 verify at B=1, T=8 at B=2).
    #[arg(long, default_value_t = 3)]
    draft_k: usize,
    /// Native Qwen4 Multi-Token Prediction speculative depth (0=off, 1=MTP-1, 2=MTP-2, 3=MTP-3).
    #[arg(long, default_value_t = 0)]
    mtp: usize,
    /// Enable CPU Suffix Automaton (SAM-Decoding) speculative drafting (works standalone or hybrid with --mtp).
    #[arg(long)]
    suffix: bool,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8089)]
    port: u16,
    #[arg(long, default_value_t = 262144)]
    max_context: usize,
    #[arg(long, default_value_t = 4)]
    max_slots: usize,
    #[arg(long, default_value_t = 32)]
    max_stored_responses: usize,
    /// Max prefill tokens per step while other agents are decoding.
    /// Smaller = smoother decode, larger = faster prefill.
    #[arg(long, default_value_t = 2048)]
    prefill_chunk_busy: usize,
    /// Share of GPU time given to prefill while other agents are decoding (0.05..=1.0).
    #[arg(long, default_value_t = 1.0)]
    prefill_share: f64,
    /// Max tokens packed into one prefill pass across requests when nobody is decoding
    /// (1024..=8192). Larger = bigger expert GEMMs, more workspace memory.
    #[arg(long, default_value_t = 8192)]
    prefill_batch_tokens: usize,
    /// Precision for dense projections (attention, GDN, PLE, shared expert): nvfp4, fp8, bf16, or outer12.
    #[arg(long, default_value = "nvfp4")]
    dense_dtype: String,
    /// Precision for lm_head projection: nvfp4, fp8, bf16, or q2bf16 (2-bit screen + exact BF16 rescore).
    #[arg(long, default_value = "nvfp4")]
    lm_head_dtype: String,
    /// Precision for Hyper-Connection projections (mix_down, mix_up): nvfp4, fp8, or bf16.
    #[arg(long, default_value = "nvfp4")]
    hc_dtype: String,
    /// Check batched prefill against sequential prefill on the loaded model, then exit.
    #[arg(long)]
    selftest_prefill: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let args = Args::parse();
    info!("Starting qwen4-engine (NVIDIA GB10 sm_121 native Rust + CUDA)");
    info!("Model directory: {:?}", args.model_dir);

    let dense_sched = DenseSchedule::parse(&args.dense_dtype)?;
    let lm_head_dtype = LinearDtype::parse(&args.lm_head_dtype)?;
    let hc_dtype = LinearDtype::parse(&args.hc_dtype)?;
    let tokenizer = Arc::new(Qwen4Tokenizer::load(&args.model_dir)?);
    let model = Qwen4Model::load_with_dtypes(&args.model_dir, dense_sched, lm_head_dtype, hc_dtype)?;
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
        Some((MtpModel::load(&args.model_dir)?, mtp_k))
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
    )?;

    let state = Arc::new(AppState { scheduler, tokenizer });
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("qwen4-engine listening on http://{} (OpenAI Responses API: POST /v1/responses, Chat Completions: POST /v1/chat/completions)", addr);
    axum::serve(listener, app).await?;
    Ok(())
}
