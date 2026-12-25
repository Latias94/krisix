//! Browser WASM (`wasm32-unknown-unknown`) interactive 10k-unit RTS + 32-agent tactical squad
//! sandbox with live trace inspection and canonical BLAKE3 digests (`ADR-0010 L7`).

use krisix::{
    brain::{ActionDeliveryPolicy, Aggregation, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ResourceMask, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, TraceEvent, TraceSink, WorldView},
};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder, BuiltBrain},
    cook_brain, extract_debug_symbols,
    symbols::DebugSymbolTable,
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    grid::{ChunkedGridField, GridConfig},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct SandboxWorld {
    tick: u64,
}

impl WorldView for SandboxWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let tid = match target {
            TargetKey::Slot(SlotId(s)) => u64::from(s),
            _ => 0,
        };
        let mix = agent.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ tid.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ u64::from(input.0).wrapping_mul(17)
            ^ self.tick.wrapping_mul(31);
        NormalizedScore::try_new(((mix % 85) + 10) as f32 / 100.0)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 4] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(3)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(4)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

struct RingTrace {
    events: Vec<TraceEvent>,
    cap: usize,
}

impl TraceSink for RingTrace {
    fn is_enabled(&self) -> bool {
        self.cap > 0
    }
    fn record(&mut self, event: TraceEvent) {
        if self.events.len() < self.cap {
            self.events.push(event);
        }
    }
}

/// Summary frame exported to either a host test or browser WASM inspector.
#[derive(Debug, Clone)]
pub struct SandboxFrame {
    pub tick: u64,
    pub live_agents: usize,
    pub live_leases: usize,
    pub committed_events: usize,
    pub core_digest_prefix: u64,
    pub grid_digest_prefix: u64,
    pub trace_lines: Vec<String>,
}

/// Build the shared tactical squad / RTS demo brain with full debug symbol table.
pub fn build_demo_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 1);
    let cover_pool = b.add_quota_pool("cover_slots", 1, true);
    let root = b.add_scope("engagement", None, UnhandledCompletionPolicy::Stay);
    let a_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .aggregation(Aggregation::CompensatedProduct)
            .quota(cover_pool, TickDelta(4))
            .max_duration(TickDelta(6))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a_suppress = b.add_action(
        "suppress",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .consideration(
                InputSource::Agent(InputKey(1)),
                ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, a_cover);
    b.scope_action(root, a_suppress);
    b.build().unwrap()
}

/// Run `ticks` of either the 32-agent tactical squad or the 10,000-unit RTS scenario and return
/// the final summary frame with hydrated trace inspector lines.
pub fn run_sandbox_scenario(agent_count: usize, ticks: u64, trace_cap: usize) -> SandboxFrame {
    let _guard = DeterministicFpGuard::enter();
    let built = build_demo_brain();
    let cooked = cook_brain(&built, true).unwrap();
    let symbols: DebugSymbolTable =
        extract_debug_symbols(&cooked.0, &krisix::wire::WireLimits::default())
            .unwrap()
            .unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(agent_count, 64)).unwrap();
    for id in 1..=(agent_count as u64) {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut grid = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 4,
        chunks_x: 4,
        chunks_y: 4,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 48,
    })
    .unwrap();
    grid.splat_stamp(
        0,
        CellKey {
            chunk_x: 1,
            chunk_y: 1,
            floor: 0,
            local_x: 2,
            local_y: 2,
        },
        3,
        UtilityValue::try_new(9.0).unwrap(),
    )
    .unwrap();

    let mut batch =
        BatchOutput::new_owned(agent_count * 2 + 16, agent_count * 2 + 16, trace_cap > 0);
    let mut trace = RingTrace {
        events: Vec::with_capacity(trace_cap),
        cap: trace_cap,
    };
    let mut last_events = 0usize;

    for t in 0..ticks {
        trace.events.clear();
        let _ = grid.step_slice(Tick(t), u32::MAX, SimdMode::Auto).unwrap();
        let rep = k
            .tick_all(
                &SandboxWorld { tick: t },
                Tick(t),
                agent_count as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        last_events = rep.event_count;
        let pg = grid.prepare_commit(Tick(t)).unwrap();
        grid.publish_commit(pg);
    }

    let cd = k.canonical_digest();
    let gd = grid.canonical_digest();
    let core_digest_prefix = u64::from_le_bytes(cd[0..8].try_into().unwrap());
    let grid_digest_prefix = u64::from_le_bytes(gd[0..8].try_into().unwrap());
    let trace_lines: Vec<String> = trace
        .events
        .iter()
        .take(12)
        .map(|&ev| {
            let scope = k.agent_scope(ev.agent).map(|(s, _)| s);
            let act = k.active_execution(ev.agent, ChannelId(0)).map(|e| e.action);
            symbols.hydrate_trace(ev, scope, act).summary
        })
        .collect();

    SandboxFrame {
        tick: ticks,
        live_agents: k.live_agents(),
        live_leases: k.live_leases(),
        committed_events: last_events,
        core_digest_prefix,
        grid_digest_prefix,
        trace_lines,
    }
}

/// C-ABI WASM export running the 32-agent tactical squad for `ticks` and returning the canonical
/// 64-bit Core digest prefix for browser verification against native runs!
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_run_squad(ticks: u32) -> u64 {
    run_sandbox_scenario(32, u64::from(ticks.max(1)), 16).core_digest_prefix
}

/// C-ABI WASM export running the 10,000-unit RTS scenario for `ticks` and returning the canonical
/// 64-bit Core digest prefix!
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_run_rts_10k(ticks: u32) -> u64 {
    run_sandbox_scenario(10_000, u64::from(ticks.max(1)), 0).core_digest_prefix
}
