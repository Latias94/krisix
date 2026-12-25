//! Browser WASM (`wasm32-unknown-unknown +simd128`) interactive 32-agent tactical squad +
//! 10,000-unit RTS sandbox with live 2.5D heatmap, hydrated trace inspection, and canonical
//! cross-ISA BLAKE3 digests (`ADR-0010 L7`).

use std::sync::OnceLock;

use krisix::{
    prelude::*,
    wire::WireLimits,
    world::{TraceEvent, TraceSink},
};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder, BuiltBrain},
    cook_brain, extract_debug_symbols,
    symbols::DebugSymbolTable,
};
use krisix_spatial::prelude::*;
use verim::simd::SimdLevel;

/// Grid side length (`4` chunks × `4` cells = `16 × 16` cells) for the interactive squad arena.
pub const SQUAD_GRID_DIM: usize = 16;
/// Number of agents in the interactive tactical squad arena.
pub const SQUAD_AGENT_COUNT: usize = 32;
/// Total grid cells (`16 × 16 = 256`).
pub const SQUAD_GRID_CELLS: usize = SQUAD_GRID_DIM * SQUAD_GRID_DIM;

/// Locked native canonical digest prefix for 32-agent squad after 6 ticks (`Scalar4 == Neon == Avx2 == Wasm128`).
pub const EXPECTED_SQUAD6_CORE_DIGEST: u64 = 0xbffecb5e_dc77e587;
/// Locked native canonical grid digest prefix for 32-agent squad after 6 ticks.
pub const EXPECTED_SQUAD6_GRID_DIGEST: u64 = 0x1bf6f6dd_41b7af55;
/// Locked native canonical core digest prefix for 10,000-unit RTS after 2 ticks.
pub const EXPECTED_RTS2_CORE_DIGEST: u64 = 0x04c103bc_1ea187be;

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

/// Summary frame exported to host tests or the browser WASM inspector.
#[derive(Debug, Clone)]
pub struct SandboxFrame {
    pub tick: u64,
    pub live_agents: usize,
    pub live_leases: usize,
    pub committed_events: usize,
    pub core_digest: [u8; 32],
    pub grid_digest: [u8; 32],
    pub core_digest_prefix: u64,
    pub grid_digest_prefix: u64,
    pub trace_lines: Vec<String>,
}

/// Build the shared tactical squad / RTS demo brain with a full debug symbol table.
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
                ResponseCurve::identity(),
            ),
    );
    let a_suppress = b.add_action(
        "suppress",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::smoothstep()),
    );
    b.scope_action(root, a_cover);
    b.scope_action(root, a_suppress);
    b.add_input_name(InputKey(0), "cover_utility");
    b.add_input_name(InputKey(1), "suppression_pressure");
    b.build().unwrap()
}

fn demo_assets() -> (&'static BuiltBrain, &'static DebugSymbolTable) {
    static ASSETS: OnceLock<(&'static BuiltBrain, DebugSymbolTable)> = OnceLock::new();
    let (built, symbols) = ASSETS.get_or_init(|| {
        let leaked: &'static BuiltBrain = Box::leak(Box::new(build_demo_brain()));
        let cooked = cook_brain(leaked, true).unwrap();
        let symbols = extract_debug_symbols(&cooked.0, &WireLimits::default())
            .unwrap()
            .unwrap();
        (leaked, symbols)
    });
    (*built, symbols)
}

fn build_demo_grid() -> ChunkedGridField<'static> {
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

    // Carve two symmetric tactical barricades inside the 16x16 arena to showcase zero wall leakage.
    for gx in 5..=10usize {
        if gx == 7 || gx == 8 {
            continue; // Center breach corridor
        }
        let cell = grid.local_to_cell(0, 7, gx).unwrap();
        grid.set_wall(cell, true).unwrap();
    }
    for gy in 3..=5usize {
        let left = grid.local_to_cell(0, gy, 4).unwrap();
        let right = grid.local_to_cell(0, gy, 11).unwrap();
        grid.set_wall(left, true).unwrap();
        grid.set_wall(right, true).unwrap();
    }

    // Seed two tactical influence hotspots (upper-left flank + lower-right push).
    grid.splat_stamp(
        0,
        CellKey {
            chunk_x: 1,
            chunk_y: 1,
            floor: 0,
            local_x: 2,
            local_y: 1,
        },
        3,
        UtilityValue::try_new(9.0).unwrap(),
    )
    .unwrap();
    grid.splat_stamp(
        0,
        CellKey {
            chunk_x: 2,
            chunk_y: 2,
            floor: 0,
            local_x: 2,
            local_y: 2,
        },
        2,
        UtilityValue::try_new(6.5).unwrap(),
    )
    .unwrap();
    grid
}

/// Interactive step-by-step tactical squad session (32 agents + 16x16 masked 2.5D grid).
pub struct SquadSession {
    kernel: Kernel<'static, 'static>,
    grid: ChunkedGridField<'static>,
    batch: BatchOutput<'static>,
    trace: RingTrace,
    tick: u64,
    last_events: usize,
    pub grid_cells: [f32; SQUAD_GRID_CELLS],
    pub grid_walls: [u8; SQUAD_GRID_CELLS],
    /// Flat per-agent snapshot: `[agent_id, ch0_action_plus1, ch0_cover_slot, ch1_action_plus1]`.
    pub agents_flat: [u32; SQUAD_AGENT_COUNT * 4],
    /// `[tick, live_agents, live_leases, committed_events]`.
    pub summary: [u32; 4],
    pub core_digest: [u8; 32],
    pub grid_digest: [u8; 32],
    pub trace_utf8: Vec<u8>,
}

impl Default for SquadSession {
    fn default() -> Self {
        Self::new()
    }
}

impl SquadSession {
    /// Initialize a fresh 32-agent tactical squad session at tick 0.
    pub fn new() -> Self {
        let _guard = DeterministicFpGuard::enter();
        let (built, _) = demo_assets();
        let mut kernel = Kernel::new_owned(
            &built.brain,
            KernelConfig::for_brain(&built.brain, SQUAD_AGENT_COUNT, 64),
        )
        .unwrap();
        for id in 1..=(SQUAD_AGENT_COUNT as u64) {
            kernel
                .spawn_agent(AgentId(id), PhaseSlot(id as u32))
                .unwrap();
        }
        let grid = build_demo_grid();
        let batch = kernel.alloc_batch_output(true);
        let mut session = Self {
            kernel,
            grid,
            batch,
            trace: RingTrace {
                events: Vec::with_capacity(24),
                cap: 24,
            },
            tick: 0,
            last_events: 0,
            grid_cells: [0.0; SQUAD_GRID_CELLS],
            grid_walls: [1; SQUAD_GRID_CELLS],
            agents_flat: [0; SQUAD_AGENT_COUNT * 4],
            summary: [0; 4],
            core_digest: [0; 32],
            grid_digest: [0; 32],
            trace_utf8: Vec::new(),
        };
        session.refresh_exports();
        session
    }

    /// Advance the session by one deterministic tick with the requested `SimdMode`.
    pub fn step_with_mode(&mut self, simd: SimdMode) -> u64 {
        let _guard = DeterministicFpGuard::enter();
        let t = self.tick;
        self.trace.events.clear();

        // Periodically inject a fresh influence pulse so interactive play stays visually alive.
        if t > 0 && t % 12 == 0 {
            let phase = ((t / 12) % 4) as i32;
            let (cx, cy) = match phase {
                0 => (0, 0),
                1 => (3, 0),
                2 => (3, 3),
                _ => (0, 3),
            };
            let _ = self.grid.splat_stamp(
                0,
                CellKey {
                    chunk_x: cx,
                    chunk_y: cy,
                    floor: 0,
                    local_x: 2,
                    local_y: 2,
                },
                2,
                UtilityValue::try_new(7.5).unwrap(),
            );
        }

        let _ = self.grid.step_slice(Tick(t), u32::MAX, simd).unwrap();
        let rep = self
            .kernel
            .tick_all(
                &SandboxWorld { tick: t },
                Tick(t),
                SQUAD_AGENT_COUNT as u32,
                simd,
                ScoringMode::Pruned,
                &mut self.batch,
                &mut self.trace,
                None,
            )
            .unwrap();
        self.last_events = rep.event_count;
        let pg = self.grid.prepare_commit(Tick(t)).unwrap();
        self.grid.publish_commit(pg);
        self.tick = t + 1;
        self.refresh_exports();
        self.tick
    }

    /// Advance the session by one tick using `SimdMode::Auto`.
    pub fn step(&mut self) -> u64 {
        self.step_with_mode(SimdMode::Auto)
    }

    /// Current canonical Core digest prefix (first 8 little-endian bytes).
    pub fn core_digest_prefix(&self) -> u64 {
        u64::from_le_bytes(self.core_digest[0..8].try_into().unwrap())
    }

    /// Current canonical Grid digest prefix (first 8 little-endian bytes).
    pub fn grid_digest_prefix(&self) -> u64 {
        u64::from_le_bytes(self.grid_digest[0..8].try_into().unwrap())
    }

    /// Snapshot the current state into a `SandboxFrame`.
    pub fn frame(&self) -> SandboxFrame {
        let trace_text = core::str::from_utf8(&self.trace_utf8).unwrap_or("");
        let trace_lines = trace_text
            .lines()
            .filter(|l| !l.is_empty())
            .map(String::from)
            .collect();
        SandboxFrame {
            tick: self.tick,
            live_agents: self.kernel.live_agents(),
            live_leases: self.kernel.live_leases(),
            committed_events: self.last_events,
            core_digest: self.core_digest,
            grid_digest: self.grid_digest,
            core_digest_prefix: self.core_digest_prefix(),
            grid_digest_prefix: self.grid_digest_prefix(),
            trace_lines,
        }
    }

    fn refresh_exports(&mut self) {
        let (_, symbols) = demo_assets();
        for gy in 0..SQUAD_GRID_DIM {
            for gx in 0..SQUAD_GRID_DIM {
                let idx = gy * SQUAD_GRID_DIM + gx;
                if let Some(cell) = self.grid.local_to_cell(0, gy, gx) {
                    let open = self.grid.is_open(cell);
                    self.grid_walls[idx] = u8::from(open);
                    self.grid_cells[idx] = if open {
                        self.grid.sample(0, cell).map_or(0.0, |s| s.value.get())
                    } else {
                        0.0
                    };
                }
            }
        }

        for i in 0..SQUAD_AGENT_COUNT {
            let aid = AgentId((i + 1) as u64);
            let ch0 = self.kernel.active_execution(aid, ChannelId(0));
            let ch1 = self.kernel.active_execution(aid, ChannelId(1));
            let ch0_act = ch0.map_or(0, |e| u32::from(e.action.0) + 1);
            let ch0_slot = ch0.map_or(0, |e| match e.target {
                TargetKey::Slot(SlotId(s)) => s,
                _ => 0,
            });
            let ch1_act = ch1.map_or(0, |e| u32::from(e.action.0) + 1);
            let base = i * 4;
            self.agents_flat[base] = (i + 1) as u32;
            self.agents_flat[base + 1] = ch0_act;
            self.agents_flat[base + 2] = ch0_slot;
            self.agents_flat[base + 3] = ch1_act;
        }

        self.core_digest = self.kernel.canonical_digest();
        self.grid_digest = self.grid.canonical_digest();
        self.summary = [
            self.tick as u32,
            self.kernel.live_agents() as u32,
            self.kernel.live_leases() as u32,
            self.last_events as u32,
        ];

        self.trace_utf8.clear();
        for ev in self.kernel.committed_events().iter().take(10) {
            let line = symbols.hydrate_intent_event(*ev);
            self.trace_utf8.extend_from_slice(line.as_bytes());
            self.trace_utf8.push(b'\n');
        }
        for &ev in self.trace.events.iter().take(14) {
            let scope = self.kernel.agent_scope(ev.agent).map(|(s, _)| s);
            let act = self
                .kernel
                .active_execution(ev.agent, ChannelId(0))
                .map(|e| e.action);
            let line = symbols.hydrate_trace(ev, scope, act).summary;
            self.trace_utf8.extend_from_slice(line.as_bytes());
            self.trace_utf8.push(b'\n');
        }
    }
}

/// Run `ticks` of either the 32-agent tactical squad or the 10,000-unit RTS scenario with an
/// explicit `SimdMode`, returning the final summary frame with canonical digests and hydrated trace.
pub fn run_sandbox_scenario_with_mode(
    agent_count: usize,
    ticks: u64,
    trace_cap: usize,
    simd: SimdMode,
) -> SandboxFrame {
    if agent_count == SQUAD_AGENT_COUNT && trace_cap > 0 {
        let mut session = SquadSession::new();
        for _ in 0..ticks {
            session.step_with_mode(simd);
        }
        return session.frame();
    }

    let _guard = DeterministicFpGuard::enter();
    let (built, symbols) = demo_assets();
    let mut k = Kernel::new_owned(
        &built.brain,
        KernelConfig::for_brain(&built.brain, agent_count, 64),
    )
    .unwrap();
    for id in 1..=(agent_count as u64) {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut grid = build_demo_grid();
    let mut batch = k.alloc_batch_output(trace_cap > 0);
    let mut trace = RingTrace {
        events: Vec::with_capacity(trace_cap),
        cap: trace_cap,
    };
    let mut last_events = 0usize;

    for t in 0..ticks {
        trace.events.clear();
        let _ = grid.step_slice(Tick(t), u32::MAX, simd).unwrap();
        let rep = k
            .tick_all(
                &SandboxWorld { tick: t },
                Tick(t),
                agent_count as u32,
                simd,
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

    let core_digest = k.canonical_digest();
    let grid_digest = grid.canonical_digest();
    let core_digest_prefix = u64::from_le_bytes(core_digest[0..8].try_into().unwrap());
    let grid_digest_prefix = u64::from_le_bytes(grid_digest[0..8].try_into().unwrap());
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
        core_digest,
        grid_digest,
        core_digest_prefix,
        grid_digest_prefix,
        trace_lines,
    }
}

/// Run `ticks` of either the 32-agent tactical squad or the 10,000-unit RTS scenario using `SimdMode::Auto`.
pub fn run_sandbox_scenario(agent_count: usize, ticks: u64, trace_cap: usize) -> SandboxFrame {
    run_sandbox_scenario_with_mode(agent_count, ticks, trace_cap, SimdMode::Auto)
}

/// Map the resolved `SimdLevel` to a stable numeric code for the browser UI.
pub fn active_simd_backend_id() -> u32 {
    match format!("{:?}", SimdLevel::resolve(SimdMode::Auto)).as_str() {
        "Scalar4" => 0,
        "Sse2" => 1,
        "Avx2" => 2,
        "Neon" => 3,
        "Wasm128" => 4,
        _ => 255,
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_abi {
    use core::cell::UnsafeCell;

    use super::*;

    /// Single-threaded linear-memory state cell for `wasm32-unknown-unknown` (no threads/atomics).
    struct WasmSlot<T>(UnsafeCell<T>);
    unsafe impl<T> Sync for WasmSlot<T> {}

    static SESSION: WasmSlot<Option<SquadSession>> = WasmSlot(UnsafeCell::new(None));

    fn with_session_mut<R>(f: impl FnOnce(&mut SquadSession) -> R) -> R {
        // SAFETY: `wasm32-unknown-unknown` without atomics is strictly single-threaded, and no
        // exported function re-enters another exported function.
        let slot = unsafe { &mut *SESSION.0.get() };
        let s = slot.get_or_insert_with(SquadSession::new);
        f(s)
    }

    fn with_session_ref<R>(f: impl FnOnce(&SquadSession) -> R) -> R {
        with_session_mut(|s| f(s))
    }

    /// Return active `verim` SIMD backend code (`0=Scalar4, 1=Sse2, 2=Avx2, 3=Neon, 4=Wasm128`).
    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_simd_backend_id() -> u32 {
        active_simd_backend_id()
    }

    /// Initialize or reset the 32-agent tactical squad interactive session. Returns `0` (tick 0).
    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_init_squad() -> u32 {
        let slot = unsafe { &mut *SESSION.0.get() };
        *slot = Some(SquadSession::new());
        0
    }

    /// Step the active 32-agent tactical squad session by one tick. Returns the new tick number.
    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_step_squad() -> u32 {
        with_session_mut(|s| s.step() as u32)
    }

    /// Reset and run the 32-agent tactical squad for `ticks`, returning the 64-bit Core digest prefix.
    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_run_squad(ticks: u32) -> u64 {
        let slot = unsafe { &mut *SESSION.0.get() };
        let mut s = SquadSession::new();
        for _ in 0..ticks.max(1) {
            s.step();
        }
        let digest = s.core_digest_prefix();
        *slot = Some(s);
        digest
    }

    /// Run the 10,000-unit RTS scenario for `ticks`, returning the 64-bit Core digest prefix.
    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_run_rts_10k(ticks: u32) -> u64 {
        run_sandbox_scenario(10_000, u64::from(ticks.max(1)), 0).core_digest_prefix
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_grid_dim() -> u32 {
        SQUAD_GRID_DIM as u32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_grid_cells_ptr() -> *const f32 {
        with_session_ref(|s| s.grid_cells.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_grid_walls_ptr() -> *const u8 {
        with_session_ref(|s| s.grid_walls.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_agent_count() -> u32 {
        SQUAD_AGENT_COUNT as u32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_agents_ptr() -> *const u32 {
        with_session_ref(|s| s.agents_flat.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_summary_ptr() -> *const u32 {
        with_session_ref(|s| s.summary.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_core_digest_ptr() -> *const u8 {
        with_session_ref(|s| s.core_digest.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_grid_digest_ptr() -> *const u8 {
        with_session_ref(|s| s.grid_digest.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_trace_ptr() -> *const u8 {
        with_session_ref(|s| s.trace_utf8.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_trace_len() -> u32 {
        with_session_ref(|s| s.trace_utf8.len() as u32)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_expected_squad6_core_digest() -> u64 {
        EXPECTED_SQUAD6_CORE_DIGEST
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_expected_squad6_grid_digest() -> u64 {
        EXPECTED_SQUAD6_GRID_DIGEST
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn krisix_wasm_expected_rts2_core_digest() -> u64 {
        EXPECTED_RTS2_CORE_DIGEST
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squad_and_rts_scalar4_matches_auto_and_locked_native_digests() {
        let squad_scalar = run_sandbox_scenario_with_mode(32, 6, 16, SimdMode::Scalar4);
        let squad_auto = run_sandbox_scenario_with_mode(32, 6, 16, SimdMode::Auto);
        assert_eq!(squad_scalar.core_digest, squad_auto.core_digest);
        assert_eq!(squad_scalar.grid_digest, squad_auto.grid_digest);

        let rts_scalar = run_sandbox_scenario_with_mode(10_000, 2, 0, SimdMode::Scalar4);
        let rts_auto = run_sandbox_scenario_with_mode(10_000, 2, 0, SimdMode::Auto);
        assert_eq!(rts_scalar.core_digest, rts_auto.core_digest);
        assert_eq!(rts_scalar.grid_digest, rts_auto.grid_digest);

        eprintln!(
            "SQUAD6_CORE=0x{:016x} SQUAD6_GRID=0x{:016x} RTS2_CORE=0x{:016x}",
            squad_auto.core_digest_prefix,
            squad_auto.grid_digest_prefix,
            rts_auto.core_digest_prefix
        );
        if EXPECTED_SQUAD6_CORE_DIGEST != 0 {
            assert_eq!(squad_auto.core_digest_prefix, EXPECTED_SQUAD6_CORE_DIGEST);
            assert_eq!(squad_auto.grid_digest_prefix, EXPECTED_SQUAD6_GRID_DIGEST);
            assert_eq!(rts_auto.core_digest_prefix, EXPECTED_RTS2_CORE_DIGEST);
        }
    }
}
