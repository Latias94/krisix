//! Deterministic mutation fuzz runner executing all 5 Krisix fuzz harnesses offline (`D11`, ADR-0010 L4).
#![forbid(unsafe_code)]

use krisix_fuzz::{
    fuzz_checkpoint_diff, fuzz_stateful_lifecycle, fuzz_wire_krisixbn, fuzz_wire_krisixcp,
    fuzz_wire_krisixdl, generate_seed_corpus,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn mutate(&mut self, seed: &[u8]) -> Vec<u8> {
        let mut out = seed.to_vec();
        if out.is_empty() {
            out.push((self.next() & 0xFF) as u8);
            return out;
        }
        match self.next() % 5 {
            0 => {
                // Bit flips
                let flips = (self.next() % 4) + 1;
                for _ in 0..flips {
                    let i = (self.next() as usize) % out.len();
                    out[i] ^= 1 << ((self.next() % 8) as u8);
                }
            }
            1 => {
                // Truncate
                let cut = (self.next() as usize) % out.len();
                out.truncate(cut);
            }
            2 => {
                // Append hostile trailing bytes
                let extra = ((self.next() % 16) + 1) as usize;
                for _ in 0..extra {
                    out.push((self.next() & 0xFF) as u8);
                }
            }
            3 => {
                // Overwrite u32 length bomb (0xFFFF_FFFF or 0x7FFF_FFFF)
                if out.len() >= 4 {
                    let pos = (self.next() as usize) % (out.len() - 3);
                    let bomb = if (self.next() & 1) == 0 {
                        u32::MAX
                    } else {
                        0x7FFF_FFFF
                    };
                    out[pos..pos + 4].copy_from_slice(&bomb.to_le_bytes());
                }
            }
            _ => {
                // Pure random bytes
                let len = (self.next() as usize) % 256;
                out.clear();
                for _ in 0..len {
                    out.push((self.next() & 0xFF) as u8);
                }
            }
        }
        out
    }
}

fn main() {
    let iters: usize = std::env::args()
        .skip_while(|a| a != "--iters")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_000);

    let corpus = generate_seed_corpus();
    corpus.assert_publication();
    let (bn_seeds, cp_seeds, dl_seeds) = (corpus.bn, corpus.cp, corpus.dl);
    let mut rng = Rng(0xF022_1234_5678_9ABC);

    for s in &bn_seeds {
        fuzz_wire_krisixbn(s);
    }
    for s in &cp_seeds {
        fuzz_wire_krisixcp(s);
    }
    for s in &dl_seeds {
        fuzz_wire_krisixdl(s);
    }
    fuzz_checkpoint_diff(&cp_seeds[0], &cp_seeds[0]);
    fuzz_checkpoint_diff(&cp_seeds[1], cp_seeds.last().unwrap());

    for i in 0..iters {
        let bn = rng.mutate(&bn_seeds[i % bn_seeds.len()]);
        fuzz_wire_krisixbn(&bn);

        let cp = rng.mutate(&cp_seeds[i % cp_seeds.len()]);
        fuzz_wire_krisixcp(&cp);

        let dl = rng.mutate(&dl_seeds[i % dl_seeds.len()]);
        fuzz_wire_krisixdl(&dl);

        let cp_b = rng.mutate(&cp_seeds[(i + 1) % cp_seeds.len()]);
        fuzz_checkpoint_diff(&cp, &cp_b);

        let cmd_len = ((rng.next() % 90) + 12) as usize;
        let mut ops = Vec::with_capacity(cmd_len);
        for _ in 0..cmd_len {
            ops.push((rng.next() & 0xFF) as u8);
        }
        fuzz_stateful_lifecycle(&ops);
    }
    println!(
        "KRISIX FUZZ SMOKE PASSED: {iters} mutations x 5 harnesses (KRISIXBN v1, KRISIXCP v1 + HTN_PLANNER_SET, KRISIXDL v1, checkpoint diff, stateful lifecycle) — 0 panics, 0 invariant violations."
    );
}
