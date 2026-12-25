//! Shared qualification infrastructure for `krisix-bench` (ADR-0010, `bench/README.md`).
#![forbid(unsafe_code)]

use std::time::Duration;
use verim::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

struct ExecutedLevel;
impl SimdDispatch for ExecutedLevel {
    type Output = SimdLevel;
    #[inline(always)]
    fn call<S: Simd>(self, _: S) -> SimdLevel {
        S::LEVEL
    }
}

/// Deterministic SplitMix64 PRNG for reproducible benchmark fixtures and eviction patterns.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Seed a new generator.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Emit next deterministic `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Emit deterministic `f32` in `[0.0, 1.0]`.
    #[inline]
    pub fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Summary timing statistics computed over preserved raw per-sample nanosecond observations.
#[derive(Debug, Clone, Copy)]
pub struct SampleStats {
    pub count: usize,
    pub min_ns: u64,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub max_ns: u64,
    pub mean_ns: f64,
}

impl SampleStats {
    /// Compute percentiles from a slice of nanosecond samples (clones and sorts internally).
    pub fn from_nanos(samples: &[u64]) -> Self {
        assert!(!samples.is_empty(), "samples must not be empty");
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let n = sorted.len();
        let sum: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
        let pct = |num: usize, den: usize| -> u64 {
            let idx = ((n - 1) * num) / den;
            sorted[idx]
        };
        Self {
            count: n,
            min_ns: sorted[0],
            p50_ns: pct(50, 100),
            p95_ns: pct(95, 100),
            p99_ns: pct(99, 100),
            max_ns: sorted[n - 1],
            mean_ns: (sum as f64) / (n as f64),
        }
    }

    /// Compute from `Duration` samples.
    pub fn from_durations(samples: &[Duration]) -> Self {
        let nanos: Vec<u64> = samples.iter().map(|d| d.as_nanos() as u64).collect();
        Self::from_nanos(&nanos)
    }

    /// Format compact microsecond summary (`p50=..us p99=..us max=..us`).
    pub fn fmt_us(&self) -> String {
        format!(
            "n={} min={:.2}us p50={:.2}us p95={:.2}us p99={:.2}us max={:.2}us",
            self.count,
            self.min_ns as f64 / 1_000.0,
            self.p50_ns as f64 / 1_000.0,
            self.p95_ns as f64 / 1_000.0,
            self.p99_ns as f64 / 1_000.0,
            self.max_ns as f64 / 1_000.0,
        )
    }
}

/// Print pinned environment & SIMD evidence header (`bench/README.md`).
pub fn print_run_header(suite: &str, seed: u64, workers: usize) {
    let backend: SimdLevel = dispatch_simd(SimdLevel::resolve(SimdMode::Auto), ExecutedLevel);
    println!(
        "=== KRISIX QUALIFICATION RUN ===\nsuite={suite} arch={} os={} simd_auto={backend:?} workers={workers} seed=0x{seed:016x} fp_guard=DeterministicFpGuard",
        std::env::consts::ARCH,
        std::env::consts::OS,
    );
}
