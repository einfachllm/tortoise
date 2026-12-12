mod chat_completions;
mod cuda;
mod dflash2;
mod model;
mod mtp;
mod responses_api;
mod safetensors;
mod scheduler;
mod selftest;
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
use crate::scheduler::{spawn_scheduler, SchedulerConfig};
use crate::tokenizer::Qwen4Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "qwen4-engine", about = "Dedicated Rust+CUDA inference engine for Qwen4-35B-A3B-NVFP4 (OpenAI Responses API)")]
struct Args {
    #[arg(long, default_value = "./Qwen4-35B-A3B-NVFP4")]
    model_dir: PathBuf,
    #[arg(long)]
    draft_dir: Option<PathBuf>,
    /// Number of speculative draft tokens for DFlash2 (1..=7; default 3 -> T=4 verify).
    #[arg(long, default_value_t = 3)]
    draft_k: usize,
    /// Native Qwen4 Multi-Token Prediction speculative depth (0=off, 1=MTP-1, 2=MTP-2, 3=MTP-3).
    #[arg(long, default_value_t = 0)]
    mtp: usize,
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
    /// Check batched prefill against sequential prefill on the loaded model, then exit.
    #[arg(long)]
    selftest_prefill: bool,
    /// Minimum first-token logit cosine similarity for `--selftest-prefill` to pass.
    #[arg(long, default_value_t = selftest::DEFAULT_MIN_COSINE)]
    selftest_min_cosine: f64,
}

/// DFlash2 verify block size for `--draft-k` (1..=7 drafts plus the anchor token).
fn dflash_block_size(draft_k: usize) -> usize {
    draft_k.clamp(1, dflash2::DFLASH_BLOCK_SIZE - 1) + 1
}

/// Effective MTP depth: 0..=3, and off when a DFlash2 drafter is loaded (they are exclusive).
fn mtp_depth(requested: usize, dflash_loaded: bool) -> usize {
    if dflash_loaded { 0 } else { requested.min(3) }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let args = Args::parse();
    info!("Starting qwen4-engine (NVIDIA GB10 sm_121 native Rust + CUDA)");
    info!("Model directory: {:?}", args.model_dir);

    let tokenizer = Arc::new(Qwen4Tokenizer::load(&args.model_dir)?);
    let model = Qwen4Model::load(&args.model_dir)?;
    if args.selftest_prefill {
        return selftest::run(&model, &tokenizer, args.selftest_min_cosine);
    }
    let dflash = if let Some(ref ddir) = args.draft_dir {
        let df_blk_sz = dflash_block_size(args.draft_k);
        info!("DFlash2 speculative config: draft_k={} (verify T={})", df_blk_sz - 1, df_blk_sz);
        Some((DFlash2Model::load(ddir)?, df_blk_sz))
    } else {
        None
    };
    let mtp_k = mtp_depth(args.mtp, dflash.is_some());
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The documented defaults (README "Configuration") must match the CLI.
    #[test]
    fn cli_defaults_match_documentation() {
        let a = Args::try_parse_from(["qwen4-engine"]).unwrap();
        assert_eq!(a.host, "0.0.0.0");
        assert_eq!(a.port, 8089);
        assert_eq!(a.max_context, 262_144);
        assert_eq!(a.max_slots, 4);
        assert_eq!(a.max_stored_responses, 32);
        assert_eq!(a.mtp, 0);
        assert_eq!(a.draft_k, 3);
        assert!(a.draft_dir.is_none());
        assert_eq!(a.prefill_chunk_busy, 2048);
        assert_eq!(a.prefill_share, 1.0);
        assert_eq!(a.prefill_batch_tokens, 8192);
        assert_eq!(a.selftest_min_cosine, 0.99);
    }

    #[test]
    fn cli_defaults_match_scheduler_defaults() {
        let a = Args::try_parse_from(["qwen4-engine"]).unwrap();
        let d = SchedulerConfig::default();
        assert_eq!(a.prefill_chunk_busy, d.prefill_chunk_busy);
        assert_eq!(a.prefill_share, d.prefill_share);
        assert_eq!(a.prefill_batch_tokens, d.prefill_batch_tokens);
    }

    #[test]
    fn draft_k_maps_to_block_size() {
        assert_eq!(dflash_block_size(0), 2);
        assert_eq!(dflash_block_size(3), 4);
        assert_eq!(dflash_block_size(7), dflash2::DFLASH_BLOCK_SIZE);
        assert_eq!(dflash_block_size(100), dflash2::DFLASH_BLOCK_SIZE);
    }

    #[test]
    fn mtp_depth_is_capped_and_exclusive_with_dflash() {
        assert_eq!(mtp_depth(0, false), 0);
        assert_eq!(mtp_depth(3, false), 3);
        assert_eq!(mtp_depth(9, false), 3);
        assert_eq!(mtp_depth(2, true), 0);
    }

    #[test]
    fn rejects_unknown_flags() {
        assert!(Args::try_parse_from(["qwen4-engine", "--no-such-flag"]).is_err());
    }
}
