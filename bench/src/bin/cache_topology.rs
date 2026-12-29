//! Cache Topology Sensitivity Protocol (`bench/README.md` — Hot / Warm / Cold + `FieldLayoutSkew` +0..+4096 B).
#![forbid(unsafe_code)]

use std::{hint::black_box, time::Instant};

use krisix::{identity::CellKey, score::UtilityValue, tick::Tick};
use krisix_bench::{SampleStats, SplitMix64, print_run_header};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    grid::{ChunkedGridField, GridConfig},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

/// Seeded randomized 64-byte cache-line pointer-chasing buffer spanning `2-4x LLC` to evict caches
/// cleanly outside the timed region.
struct LlcEvictor {
    nodes: Vec<usize>,
    stride_words: usize,
    llc_bytes_assumed: usize,
    llc_source: &'static str,
}

impl LlcEvictor {
    fn new(llc_bytes: usize, llc_source: &'static str, seed: u64) -> Self {
        // Span 3x assumed LLC using 64-byte strides (8 `usize` words per cache line on 64-bit).
        let span_bytes = llc_bytes * 3;
        let line_bytes = 64usize;
        let lines = (span_bytes / line_bytes).max(1024);
        let stride_words = (line_bytes / core::mem::size_of::<usize>()).max(1);
        let mut perm: Vec<usize> = (0..lines).collect();
        let mut rng = SplitMix64::new(seed);
        // Sattolo single-cycle permutation so chasing touches EVERY line exactly once.
        for i in (1..lines).rev() {
            let j = (rng.next_u64() as usize) % i;
            perm.swap(i, j);
        }
        let mut nodes = vec![0usize; lines * stride_words];
        for (i, &next) in perm.iter().enumerate() {
            nodes[i * stride_words] = next * stride_words;
        }
        Self {
            nodes,
            stride_words,
            llc_bytes_assumed: llc_bytes,
            llc_source,
        }
    }

    fn evict(&self) -> usize {
        let mut cur = 0usize;
        let steps = self.nodes.len() / self.stride_words;
        for _ in 0..steps {
            cur = self.nodes[cur];
        }
        black_box(cur)
    }
}

fn make_grid(skew_bytes: u32, chunk_size: u16, chunks: u16) -> ChunkedGridField<'static> {
    let cfg = GridConfig {
        chunk_size,
        chunks_x: chunks,
        chunks_y: chunks,
        floors: 2,
        layers: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layer_params: Default::default(),
        layout_skew: FieldLayoutSkew(skew_bytes),
        max_portals: 4,
        tile_pool_pages: usize::from(chunks) * usize::from(chunks) * 2 * 2 * 2 + 8,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    g.splat_stamp(
        0,
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 2,
            local_y: 2,
        },
        6,
        UtilityValue::try_new(10.0).unwrap(),
    )
    .unwrap();
    g.set_wall(
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 4,
            local_y: 4,
        },
        true,
    )
    .unwrap();
    g
}

fn main() {
    let _guard = DeterministicFpGuard::enter();
    let quick = std::env::args().any(|a| a == "--quick");
    let (chunk_size, chunks, samples_per_skew, llc_bytes, llc_source) = if quick {
        (16u16, 4u16, 5usize, 2 * 1024 * 1024, "quick_smoke_2MiB")
    } else {
        // 256 x 256 x 2 floors x 2 layers (4 planes, matching B8/B9 footprint).
        (
            32u16,
            8u16,
            12usize,
            16 * 1024 * 1024,
            "conservative_16MiB_fallback_unknown_os_llc",
        )
    };

    print_run_header("cache_topology", 0xCAC4_E001, 1);
    let evictor = LlcEvictor::new(llc_bytes, llc_source, 0xCAC4_E002);
    println!(
        "grid={}x{}x4 chunk_size={} llc_assumed={}B ({}) eviction_span={}B samples={}",
        usize::from(chunk_size) * usize::from(chunks),
        usize::from(chunk_size) * usize::from(chunks),
        chunk_size,
        evictor.llc_bytes_assumed,
        evictor.llc_source,
        evictor.nodes.len() * core::mem::size_of::<usize>(),
        samples_per_skew,
    );

    // Sweep added stride padding from +0 through +4096 B inclusive (randomized sample order).
    let skews: [u32; 7] = [0, 64, 256, 512, 1024, 2048, 4096];

    // Establish scalar unskewed reference digest BEFORE timing any condition!
    let mut scalar_ref = make_grid(0, chunk_size, chunks);
    let _ = scalar_ref
        .step_slice(Tick(0), u32::MAX, SimdMode::Scalar4)
        .unwrap();
    let p_ref = scalar_ref.prepare_commit(Tick(1)).unwrap();
    scalar_ref.publish_commit(p_ref);
    let expected_digest = scalar_ref.canonical_digest();
    println!("scalar_unskewed_digest={:02x?}", &expected_digest[..8]);

    let mut rng = SplitMix64::new(0xCAC4_E003);
    for condition in ["Hot", "Warm", "Cold"] {
        let mut order: Vec<u32> = skews.to_vec();
        // Fisher-Yates randomized sample order per condition.
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut p50s = Vec::new();
        println!("--- Condition: {condition} ---");
        for skew in order {
            let mut pool: Vec<ChunkedGridField<'static>> = if condition == "Warm" {
                (0..4)
                    .map(|_| make_grid(skew, chunk_size, chunks))
                    .collect()
            } else {
                vec![make_grid(skew, chunk_size, chunks)]
            };
            // Warmup & digest parity verification OUTSIDE timer!
            for g in &mut pool {
                let mut check = make_grid(skew, chunk_size, chunks);
                let _ = check.step_slice(Tick(0), u32::MAX, SimdMode::Auto).unwrap();
                let cp = check.prepare_commit(Tick(1)).unwrap();
                check.publish_commit(cp);
                assert_eq!(
                    check.canonical_digest(),
                    expected_digest,
                    "FieldLayoutSkew({skew}) diverged from scalar unskewed digest!"
                );
                let _ = g.step_slice(Tick(0), u32::MAX, SimdMode::Auto).unwrap();
                let p = g.prepare_commit(Tick(1)).unwrap();
                g.publish_commit(p);
            }

            let pool_len = pool.len();
            let mut nanos = Vec::with_capacity(samples_per_skew);
            for s in 0..samples_per_skew {
                let g = &mut pool[s % pool_len];
                if condition == "Cold" {
                    black_box(evictor.evict());
                }
                let tick = ((s as u64) + 1) * 2;
                let t0 = Instant::now();
                let worked = black_box(g.step_slice(Tick(tick), u32::MAX, SimdMode::Auto).unwrap());
                let p = g.prepare_commit(Tick(tick + 1)).unwrap();
                g.publish_commit(p);
                nanos.push(t0.elapsed().as_nanos() as u64);
                assert!(
                    worked > 0,
                    "every cache_topology sample must run a full sweep"
                );
            }
            let stats = SampleStats::from_nanos(&nanos);
            p50s.push((skew, stats.p50_ns));
            println!(
                "  skew=+{skew:>4}B  stride_f32={}  {}",
                pool[0].config().tile_stride_f32().unwrap(),
                stats.fmt_us()
            );
        }
        let min_p50 = p50s.iter().map(|&(_, v)| v).min().unwrap().max(1);
        let max_p50 = p50s.iter().map(|&(_, v)| v).max().unwrap();
        println!(
            "  [{condition}] worst/best p50 ratio = {:.3}x (all 7 layouts matched scalar digest bit-exact!)",
            (max_p50 as f64) / (min_p50 as f64)
        );
    }
}
