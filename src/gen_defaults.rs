//! Server-wide generation defaults applied when a request omits a field
//! (`temperature`, `top_p`, `max_tokens` / `max_completion_tokens` / `max_output_tokens`).
//! Set once at startup from `--temperature`, `--top-p`, `--default-max-tokens`.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub const DEFAULT_TEMPERATURE: f32 = 0.7;
pub const DEFAULT_TOP_P: f32 = 0.95;
pub const DEFAULT_MAX_TOKENS: usize = 4096;

static TEMPERATURE_BITS: AtomicU32 = AtomicU32::new(DEFAULT_TEMPERATURE.to_bits());
static TOP_P_BITS: AtomicU32 = AtomicU32::new(DEFAULT_TOP_P.to_bits());
static MAX_TOKENS: AtomicUsize = AtomicUsize::new(DEFAULT_MAX_TOKENS);

pub fn init(temperature: f32, top_p: f32, max_tokens: usize) {
    let t = if temperature.is_finite() {
        temperature.clamp(0.0, 2.0)
    } else {
        DEFAULT_TEMPERATURE
    };
    let p = if top_p.is_finite() && top_p > 0.0 {
        top_p.min(1.0)
    } else {
        DEFAULT_TOP_P
    };
    TEMPERATURE_BITS.store(t.to_bits(), Ordering::Relaxed);
    TOP_P_BITS.store(p.to_bits(), Ordering::Relaxed);
    MAX_TOKENS.store(max_tokens.max(1), Ordering::Relaxed);
}

static PREFIX_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Prefix caching as resolved by the launcher (flag > env > saved profile > default). Call before
/// the scheduler starts; later calls are ignored.
pub fn set_prefix_cache(enabled: bool) {
    let _ = PREFIX_CACHE.set(enabled);
}

/// Whether prefix caching is on: the launcher's resolved value, else `TORTOISE_PREFIX_CACHE`
/// (raw `serve` launches), else on.
pub fn prefix_cache_enabled() -> bool {
    *PREFIX_CACHE.get_or_init(|| {
        std::env::var("TORTOISE_PREFIX_CACHE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

pub fn temperature() -> f32 {
    f32::from_bits(TEMPERATURE_BITS.load(Ordering::Relaxed))
}

pub fn top_p() -> f32 {
    f32::from_bits(TOP_P_BITS.load(Ordering::Relaxed))
}

pub fn max_tokens() -> usize {
    MAX_TOKENS.load(Ordering::Relaxed)
}

/// Sanitize a request's optional `temperature`, falling back to the server default
/// when omitted or non-finite, and clamping to `0.0..=2.0`.
pub fn sanitize_temperature(temp: Option<f32>) -> f32 {
    temp.filter(|t| t.is_finite())
        .unwrap_or_else(temperature)
        .clamp(0.0, 2.0)
}

/// Sanitize a request's optional `top_p`, falling back to the server default
/// when omitted, non-finite, or `<= 0.0`, and capping at `1.0`.
pub fn sanitize_top_p(p: Option<f32>) -> f32 {
    p.filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(top_p)
        .min(1.0)
}

/// Sanitize `(temperature, top_p)` together using server defaults and valid ranges.
pub fn sanitize_sampling(temp: Option<f32>, p: Option<f32>) -> (f32, f32) {
    (sanitize_temperature(temp), sanitize_top_p(p))
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::{Mutex, MutexGuard};

    /// Global lock for tests that mutate `gen_defaults` or process environment variables.
    static GLOBAL_STATE_LOCK: Mutex<()> = Mutex::new(());

    pub fn lock_global_state() -> MutexGuard<'static, ()> {
        GLOBAL_STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reset_defaults() {
        init(DEFAULT_TEMPERATURE, DEFAULT_TOP_P, DEFAULT_MAX_TOKENS);
    }

    #[test]
    fn initial_bits_match_constants() {
        let _guard = test_support::lock_global_state();
        reset_defaults();
        assert_eq!(temperature(), DEFAULT_TEMPERATURE);
        assert_eq!(top_p(), DEFAULT_TOP_P);
        assert_eq!(max_tokens(), DEFAULT_MAX_TOKENS);
    }

    #[test]
    fn init_clamps_and_handles_non_finite() {
        let _guard = test_support::lock_global_state();

        init(-5.0, 2.5, 0);
        assert_eq!(temperature(), 0.0);
        assert_eq!(top_p(), 1.0);
        assert_eq!(max_tokens(), 1);

        init(10.0, 0.5, 8192);
        assert_eq!(temperature(), 2.0);
        assert_eq!(top_p(), 0.5);
        assert_eq!(max_tokens(), 8192);

        init(f32::NAN, f32::NEG_INFINITY, 2048);
        assert_eq!(temperature(), DEFAULT_TEMPERATURE);
        assert_eq!(top_p(), DEFAULT_TOP_P);
        assert_eq!(max_tokens(), 2048);

        init(f32::INFINITY, 0.0, 1024);
        assert_eq!(temperature(), DEFAULT_TEMPERATURE);
        assert_eq!(top_p(), DEFAULT_TOP_P);
        assert_eq!(max_tokens(), 1024);

        reset_defaults();
    }

    #[test]
    fn sanitize_sampling_respects_defaults_and_bounds() {
        let _guard = test_support::lock_global_state();
        init(0.4, 0.85, 2048);

        assert_eq!(sanitize_sampling(None, None), (0.4, 0.85));
        assert_eq!(sanitize_sampling(Some(0.0), Some(1.0)), (0.0, 1.0));
        assert_eq!(sanitize_sampling(Some(-1.0), Some(0.0)), (0.0, 0.85));
        assert_eq!(sanitize_sampling(Some(5.0), Some(1.5)), (2.0, 1.0));
        assert_eq!(sanitize_sampling(Some(f32::NAN), Some(f32::INFINITY)), (0.4, 0.85));
        assert_eq!(sanitize_sampling(Some(f32::NEG_INFINITY), Some(-0.2)), (0.4, 0.85));

        reset_defaults();
    }
}
