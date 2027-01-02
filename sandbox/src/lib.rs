//! Interactive causal 2.5D Tactical Squad + 10,000-Unit RTS WASM SIMD128 Sandbox (`ADR-0010 L7`).
//!
//! Demonstrates real closed-loop coupling between `krisix` (Core IAUS + orthogonal channels +
//! indivisible `ResourceMask` + exclusive `QuotaPool` leases + `KrisixSnapshot`) and
//! `krisix-spatial` (`ChunkedGridField` masked 2.5D Neumann SIMD diffusion + refcounted Tile-CoW
//! `GridSnapshot` rollback ring).

use std::sync::{Arc, OnceLock};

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

pub mod crowd_bench;
pub mod siege_flow;

/// Flat stride (`u32` words per row) for [`SquadSession::explain_flat`].
pub const EXPLAIN_STRIDE: usize = 8;

/// Grid side length (`4` chunks × `4` cells = `16 × 16` cells) for the interactive squad arena.
pub const SQUAD_GRID_DIM: usize = 16;
/// Number of visible tactical squad units in the interactive arena.
pub const SQUAD_AGENT_COUNT: usize = 12;
/// Total grid cells (`16 × 16 = 256`).
pub const SQUAD_GRID_CELLS: usize = SQUAD_GRID_DIM * SQUAD_GRID_DIM;
/// Rollback ring depth (supports real 6-tick joint Core + Tile-CoW rewind & replay).
const ROLLBACK_RING_SLOTS: usize = 8;

/// Four exclusive cover positions (`SlotId(1..=4)`) in milli-cells (`1000 == 1.0 cell`).
pub const COVER_COORDS_MILLI: [(i32, i32); 4] = [
    (3_500, 4_500),   // C1: upper-left barricade pocket
    (12_500, 4_500),  // C2: upper-right barricade pocket
    (5_500, 10_500),  // C3: lower-left flank bunker
    (10_500, 10_500), // C4: lower-right flank bunker
];

/// Locked native canonical digests for the default deterministic 12-tick squad run and 2-tick 10k RTS.
pub const EXPECTED_SQUAD_CORE_DIGEST: u64 = 0xbfae82d9_9b50b78b;
pub const EXPECTED_SQUAD_GRID_DIGEST: u64 = 0x5d105bc2_3d1f4048;
pub const EXPECTED_RTS2_CORE_DIGEST: u64 = 0x2f03093c_3f473003;

// Action IDs inside the interactive tactical brain:
// Ch0 (Movement / Position, bit 0b01):
//   0 = take_cover      (targeted Slot 1..4, exclusive QuotaPool cap=1, prio 10, res 0b01)
//   1 = retreat_danger  (untargeted, prio 8, res 0b01)
//   2 = patrol_flank    (untargeted, prio 4, res 0b01)
//   3 = emergency_med   (untargeted, prio 14, res 0b11 — 2-handed preempts BOTH Ch0 & Ch1!)
// Ch1 (Weapon / Overwatch, bit 0b10):
//   4 = suppress_fire   (untargeted, prio 6, res 0b10)
//   5 = hold_position   (untargeted, prio 2, res 0b10)
const ACT_TAKE_COVER: u16 = 0;
const ACT_RETREAT: u16 = 1;
const ACT_EMERGENCY_MED: u16 = 3;

// InputKeys read by the brain from `TacticalWorld`:
const IN_COVER_DESIRABILITY: u16 = 0; // TargetPaired: safety at cover * proximity * need_for_cover
const IN_LOCAL_DANGER: u16 = 1; // Agent: danger heat sampled at agent's current cell
const IN_PATROL_DRIVE: u16 = 2; // Agent: inverse danger (patrol when calm)
const IN_CRITICAL_DANGER: u16 = 3;
const CRITICAL_DANGER_MILLI: i32 = 720; // EmergencyMed entry threshold (0.72).
const IN_FIRE_OPPORTUNITY: u16 = 4; // Agent: drone in range + threat pressure -> SuppressFire

/// Deterministic host-side unit kinematics (integer milli-cells for 100% cross-ISA bit-exactness).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnitKinematics {
    x: i32,
    y: i32,
    home_x: i32,
    home_y: i32,
    local_danger_milli: i32,
    cover_scores_milli: [i32; 4],
}

/// Deterministic enemy threat drone moving along a patrol loop around the central barricade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ThreatDrone {
    x: i32,
    y: i32,
}

impl ThreatDrone {
    fn at_tick(t: u64) -> Self {
        // 48-tick deterministic perimeter/breach patrol loop around the 16x16 city block.
        const WAYPOINTS: [(i32, i32); 8] = [
            (7_500, 2_500),
            (13_500, 3_000),
            (13_500, 8_000),
            (11_500, 13_500),
            (7_500, 13_500),
            (2_500, 13_000),
            (2_500, 8_000),
            (4_500, 3_000),
        ];
        let seg = ((t / 6) as usize) % WAYPOINTS.len();
        let next = (seg + 1) % WAYPOINTS.len();
        let frac = (t % 6) as i32;
        let (x0, y0) = WAYPOINTS[seg];
        let (x1, y1) = WAYPOINTS[next];
        Self {
            x: x0 + ((x1 - x0) * frac) / 6,
            y: y0 + ((y1 - y0) * frac) / 6,
        }
    }
}

/// Read-only `WorldView` projecting real `ChunkedGridField` danger heat + integer unit positions.
struct TacticalWorld<'a> {
    units: &'a [UnitKinematics; SQUAD_AGENT_COUNT],
    drone: ThreatDrone,
    grid: &'a ChunkedGridField<'static>,
    cover_danger_milli: [i32; 4],
}

impl<'a> TacticalWorld<'a> {
    fn sample_danger_milli(grid: &ChunkedGridField<'static>, x_milli: i32, y_milli: i32) -> i32 {
        let gx = (x_milli / 1000).clamp(0, (SQUAD_GRID_DIM - 1) as i32) as usize;
        let gy = (y_milli / 1000).clamp(0, (SQUAD_GRID_DIM - 1) as i32) as usize;
        let Some(cell) = grid.local_to_cell(0, gy, gx) else {
            return 0;
        };
        let raw = grid.sample(0, cell).map_or(0.0, |s| s.value.get());
        // Normalize raw field intensity [0.0 .. 6.0] into integer milli-score [0 .. 1000].
        let scaled = (raw * (1000.0 / 6.0)) as i32;
        scaled.clamp(0, 1000)
    }

    fn compute_cover_score_milli(
        u: &UnitKinematics,
        slot_idx: usize,
        cover_danger_milli: i32,
        local_danger_milli: i32,
    ) -> i32 {
        let (cx, cy) = COVER_COORDS_MILLI[slot_idx];
        let dist_milli = (u.x - cx).abs() + (u.y - cy).abs(); // Manhattan distance in milli-cells
        let proximity = (1000 - (dist_milli * 30) / 1000).clamp(320, 1000);
        let cover_safety = (1000 - cover_danger_milli).clamp(200, 1000);
        let urge = (580 + (local_danger_milli * 420) / 1000).clamp(580, 1000);
        // Combine into [0..1000] deterministically using integer arithmetic.
        let prod = (proximity as i64 * cover_safety as i64) / 1000;
        let final_score = (prod * urge as i64) / 1000;
        (final_score as i32).clamp(80, 990)
    }
}

impl WorldView for TacticalWorld<'_> {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let idx = (agent.0.saturating_sub(1) as usize).min(SQUAD_AGENT_COUNT - 1);
        let u = &self.units[idx];
        let local_danger = Self::sample_danger_milli(self.grid, u.x, u.y);

        let milli = match input.0 {
            IN_COVER_DESIRABILITY => {
                let slot_idx = match target {
                    TargetKey::Slot(SlotId(s)) if (1..=4).contains(&s) => (s - 1) as usize,
                    _ => 0,
                };
                Self::compute_cover_score_milli(
                    u,
                    slot_idx,
                    self.cover_danger_milli[slot_idx],
                    local_danger,
                )
            }
            IN_LOCAL_DANGER => local_danger,
            IN_PATROL_DRIVE => (900 - local_danger).clamp(150, 900),
            IN_CRITICAL_DANGER => {
                if local_danger >= CRITICAL_DANGER_MILLI {
                    local_danger
                } else {
                    0
                }
            }
            IN_FIRE_OPPORTUNITY => {
                let d_drone = (u.x - self.drone.x).abs() + (u.y - self.drone.y).abs();
                let in_range = (1000 - (d_drone * 45) / 1000).clamp(100, 950);
                // Suppress when drone is within ~11 cells or unit is under fire.
                in_range.max(local_danger)
            }
            _ => 200,
        };
        // Quantize to exact 1/1000 steps (cleanly represented via NormalizedScore).
        NormalizedScore::try_new((milli as f32) / 1000.0)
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

/// Fast deterministic world for the 10,000-unit RTS throughput stress benchmark.
struct Rts10kWorld {
    tick: u64,
}

impl WorldView for Rts10kWorld {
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
        let raw = if input.0 == IN_CRITICAL_DANGER {
            0.0
        } else {
            ((mix % 85) + 10) as f32 / 100.0
        };
        NormalizedScore::try_new(raw)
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

/// Build the shared tactical squad / RTS brain with rich symbols, hysteresis, 2-handed resource
/// preemption (`ResourceMask(0b11)`), and exclusive cover leases (`QuotaPool` cap=1 per slot).
pub fn build_demo_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 1);
    let cover_pool = b.add_quota_pool("cover_slots", 1, QuotaKeying::ByTargetSlot);
    let root = b.add_scope("tactical_engagement", None, UnhandledCompletionPolicy::Stay);

    // Action 0: Take Cover (Ch0, bit 0b01, targeted C1..C4, exclusive QuotaPool cap=1, hysteresis!)
    let a_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .aggregation(Aggregation::Product)
            .weight(UtilityValue::try_new(1.15).unwrap())
            .hysteresis(
                UtilityValue::try_new(1.15).unwrap(),
                UtilityValue::try_new(0.05).unwrap(),
            )
            .min_commit(TickDelta(2))
            .quota(cover_pool, TickDelta(6))
            .max_duration(TickDelta(10))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(IN_COVER_DESIRABILITY)),
                ResponseCurve::identity(),
            ),
    );
    // Action 1: Retreat from Danger (Ch0, bit 0b01, untargeted fallback when cover is denied/hot)
    let a_retreat = b.add_action(
        "retreat_danger",
        ActionDraft::new(ChannelId(0))
            .priority(8)
            .resources(ResourceMask(0b01))
            .weight(UtilityValue::try_new(1.05).unwrap())
            .consideration(
                InputSource::Agent(InputKey(IN_LOCAL_DANGER)),
                ResponseCurve::smoothstep(),
            ),
    );
    // Action 2: Patrol Flank (Ch0, bit 0b01, calm low-danger movement)
    let a_patrol = b.add_action(
        "patrol_flank",
        ActionDraft::new(ChannelId(0))
            .priority(4)
            .resources(ResourceMask(0b01))
            .weight(UtilityValue::try_new(0.36).unwrap())
            .consideration(
                InputSource::Agent(InputKey(IN_PATROL_DRIVE)),
                ResponseCurve::identity(),
            ),
    );
    // Action 3: Emergency Medkit (Ch0, bit 0b11 — 2-HANDED! Atomically preempts BOTH Ch0 & Ch1!)
    let a_med = b.add_action(
        "emergency_med",
        ActionDraft::new(ChannelId(0))
            .priority(14)
            .resources(ResourceMask(0b11))
            .weight(UtilityValue::try_new(1.5).unwrap())
            .min_commit(TickDelta(2))
            .cooldown(TickDelta(4))
            .max_duration(TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(IN_CRITICAL_DANGER)),
                ResponseCurve::Step {
                    threshold: NormalizedScore::try_new(CRITICAL_DANGER_MILLI as f32 / 1000.0)
                        .unwrap(),
                    below: NormalizedScore::ZERO,
                    above: NormalizedScore::ONE,
                },
            ),
    );
    // Action 4: Suppress Fire (Ch1, bit 0b10, orthogonal weapon channel)
    let a_suppress = b.add_action(
        "suppress_fire",
        ActionDraft::new(ChannelId(1))
            .priority(6)
            .resources(ResourceMask(0b10))
            .consideration(
                InputSource::Agent(InputKey(IN_FIRE_OPPORTUNITY)),
                ResponseCurve::Step {
                    threshold: NormalizedScore::try_new(0.42).unwrap(),
                    below: NormalizedScore::ZERO,
                    above: NormalizedScore::try_new(0.85).unwrap(),
                },
            ),
    );
    // Action 5: Hold Position / Overwatch (Ch1, bit 0b10, calm fallback)
    let a_hold = b.add_action(
        "hold_fire",
        ActionDraft::new(ChannelId(1))
            .priority(2)
            .resources(ResourceMask(0b10))
            .weight(UtilityValue::try_new(0.35).unwrap())
            .consideration(
                InputSource::Agent(InputKey(IN_PATROL_DRIVE)),
                ResponseCurve::identity(),
            ),
    );

    for act in [a_cover, a_retreat, a_patrol, a_med, a_suppress, a_hold] {
        b.scope_action(root, act);
    }
    b.name_channel(ChannelId(0), "movement");
    b.name_channel(ChannelId(1), "weapon");
    b.name_resource_bit(0, "movement");
    b.name_resource_bit(1, "weapon");
    b.add_input_name(InputKey(IN_COVER_DESIRABILITY), "cover_safety_proximity");
    b.add_input_name(InputKey(IN_LOCAL_DANGER), "local_danger_heat");
    b.add_input_name(InputKey(IN_PATROL_DRIVE), "calm_patrol_drive");
    b.add_input_name(InputKey(IN_CRITICAL_DANGER), "critical_danger_spike");
    b.add_input_name(InputKey(IN_FIRE_OPPORTUNITY), "fire_opportunity");
    b.build().unwrap()
}

fn demo_assets() -> &'static (Arc<CompiledBrain<'static>>, DebugSymbolTable) {
    static ASSETS: OnceLock<(Arc<CompiledBrain<'static>>, DebugSymbolTable)> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let built = build_demo_brain();
        let cooked = cook_brain(&built, true).unwrap();
        let symbols = extract_debug_symbols(&cooked.0, &WireLimits::default())
            .unwrap()
            .unwrap();
        (Arc::new(built.brain), symbols)
    })
}

fn build_demo_grid() -> ChunkedGridField<'static> {
    let mut cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 4,
        chunks_y: 4,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.45,
        decay: 0.08,
        layer_params: Default::default(),
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 1,
    };
    // Both front and back may diverge in every retained frame and in the live grid.
    cfg.tile_pool_pages = cfg.min_tile_pool_pages().unwrap() * (ROLLBACK_RING_SLOTS + 1);
    let mut grid = ChunkedGridField::new_owned(cfg).unwrap();

    // Central tactical barricades with a center breach corridor (zero wall leakage!).
    for gx in 5..=10usize {
        if gx == 7 || gx == 8 {
            continue;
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
    for gy in 10..=11usize {
        let left = grid.local_to_cell(0, gy, 4).unwrap();
        let right = grid.local_to_cell(0, gy, 11).unwrap();
        grid.set_wall(left, true).unwrap();
        grid.set_wall(right, true).unwrap();
    }

    // Seed initial enemy drone danger hotspot at tick 0.
    let drone0 = ThreatDrone::at_tick(0);
    let gx = (drone0.x / 1000) as usize;
    let gy = (drone0.y / 1000) as usize;
    if let Some(cell) = grid.local_to_cell(0, gy, gx) {
        grid.splat_stamp(0, cell, 3, UtilityValue::try_new(7.5).unwrap())
            .expect("initial drone stamp fits the empty grid");
    }
    grid
}

fn initial_units() -> [UnitKinematics; SQUAD_AGENT_COUNT] {
    // 12 squad members positioned cleanly across northern & southern sectors (avoiding wall cells).
    const STARTS: [(i32, i32); SQUAD_AGENT_COUNT] = [
        (2_000, 2_000),
        (5_500, 2_000),
        (10_500, 2_000),
        (14_000, 2_000),
        (1_500, 6_000),
        (14_500, 6_000),
        (1_500, 10_000),
        (14_500, 10_000),
        (2_500, 14_500),
        (6_000, 14_500),
        (10_000, 14_500),
        (13_500, 14_500),
    ];
    let mut out = [UnitKinematics {
        x: 0,
        y: 0,
        home_x: 0,
        home_y: 0,
        local_danger_milli: 0,
        cover_scores_milli: [0; 4],
    }; SQUAD_AGENT_COUNT];
    for (i, &(x, y)) in STARTS.iter().enumerate() {
        out[i] = UnitKinematics {
            x,
            y,
            home_x: x,
            home_y: y,
            local_danger_milli: 0,
            cover_scores_milli: [0; 4],
        };
    }
    out
}

/// Maximum pending interactive flare/wall actions queued before a tick.
pub const MAX_PENDING_ACTIONS: usize = 64;
/// Maximum ticks executed in one `krisix_wasm_run_squad` ABI call (guards JS `ToUint32` wraparound).
pub const MAX_SQUAD_RUN_TICKS: u32 = 256;
/// Maximum ticks executed in one `krisix_wasm_run_rts_10k` ABI call.
pub const MAX_RTS_RUN_TICKS: u32 = 16;
/// Maximum rollback window frames accepted by `krisix_wasm_rollback_replay`.
pub const MAX_ROLLBACK_FRAMES: u32 = 6;

/// Clamp a raw untrusted squad tick count from JS/WASM into `1..=MAX_SQUAD_RUN_TICKS`.
pub const fn clamp_squad_ticks(ticks: u32) -> u32 {
    if ticks == 0 {
        1
    } else if ticks > MAX_SQUAD_RUN_TICKS {
        MAX_SQUAD_RUN_TICKS
    } else {
        ticks
    }
}

/// Clamp a raw untrusted 10k-RTS tick count from JS/WASM into `1..=MAX_RTS_RUN_TICKS`.
pub const fn clamp_rts_ticks(ticks: u32) -> u32 {
    if ticks == 0 {
        1
    } else if ticks > MAX_RTS_RUN_TICKS {
        MAX_RTS_RUN_TICKS
    } else {
        ticks
    }
}

/// Clamp a raw untrusted rollback frame count from JS/WASM into `1..=MAX_ROLLBACK_FRAMES`.
pub const fn clamp_rollback_frames(frames: u32) -> u32 {
    if frames == 0 {
        1
    } else if frames > MAX_ROLLBACK_FRAMES {
        MAX_ROLLBACK_FRAMES
    } else {
        frames
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostAction {
    DropFlare(u8, u8),
    ToggleWall(u8, u8),
}

type SessionResult<T> = Result<T, Box<dyn std::error::Error>>;

struct RollbackSlot {
    tick: Option<u64>,
    core: KrisixSnapshot<'static>,
    grid: GridSnapshot<'static>,
    units: [UnitKinematics; SQUAD_AGENT_COUNT],
    drone: ThreatDrone,
    last_events: usize,
}

/// Interactive step-by-step tactical squad session with real closed-loop movement,
/// `ChunkedGridField` danger sampling, user flare/wall interaction, and live Tile-CoW rollback ring!
pub struct SquadSession {
    kernel: Kernel<'static, 'static>,
    grid: ChunkedGridField<'static>,
    batch: BatchOutput<'static>,
    trace: RingTrace,
    tick: u64,
    last_events: usize,
    units: [UnitKinematics; SQUAD_AGENT_COUNT],
    drone: ThreatDrone,
    cover_danger_milli: [i32; 4],
    pending_actions: Vec<HostAction>,
    event_history: Vec<(u64, Vec<HostAction>)>,
    ring: Vec<RollbackSlot>,
    pub last_rollback_status: u32, // 0=none, 1=match, 2=mismatch
    pub last_rollback_from: u32,
    pub last_rollback_to: u32,
    pub last_step_ok: bool,
    pub grid_cells: [f32; SQUAD_GRID_CELLS],
    pub grid_walls: [u8; SQUAD_GRID_CELLS],
    /// Flat per-unit export (`13` u32s per unit):
    /// `[id, x_milli, y_milli, ch0_act_plus1, ch0_slot, ch0_lease_rem, ch1_act_plus1, res_mask, local_danger, c1_score, c2_score, c3_score, c4_score]`
    pub units_flat: [u32; SQUAD_AGENT_COUNT * 13],
    /// `[tick, live_agents, live_leases, committed_events, drone_x_milli, drone_y_milli, rb_status, rb_from, rb_to]`
    pub summary: [u32; 9],
    pub core_digest: [u8; 32],
    pub grid_digest: [u8; 32],
    pub intent_digest: [u8; 32],
    /// Flat `Kernel::explain_agent_scoring` rows (`EXPLAIN_STRIDE = 8` u32s per candidate):
    /// `[channel, action_plus1, target_slot, final_utility_milli, base_score_milli, disposition, is_incumbent, raw_input_milli]`
    pub explain_flat: Vec<u32>,
    pub explain_count: usize,
    pub trace_utf8: Vec<u8>,
}

impl Default for SquadSession {
    fn default() -> Self {
        Self::new()
    }
}

impl SquadSession {
    /// Initialize a fresh 12-unit causal tactical squad session at tick 0.
    pub fn new() -> Self {
        let _guard = DeterministicFpGuard::enter();
        let (brain, _) = demo_assets();
        let mut kernel = Kernel::new_shared(
            Arc::clone(brain),
            KernelConfig::for_brain(brain, SQUAD_AGENT_COUNT, 32),
        )
        .unwrap();
        for id in 1..=(SQUAD_AGENT_COUNT as u64) {
            kernel.spawn_agent(AgentId(id), PhaseSlot(0)).unwrap();
        }
        let grid = build_demo_grid();
        let batch = kernel.alloc_batch_output(true);
        let units = initial_units();
        let drone = ThreatDrone::at_tick(0);

        let mut ring = Vec::with_capacity(ROLLBACK_RING_SLOTS);
        for _ in 0..ROLLBACK_RING_SLOTS {
            ring.push(RollbackSlot {
                tick: None,
                core: kernel.alloc_snapshot(),
                grid: grid.alloc_snapshot(),
                units,
                drone,
                last_events: 0,
            });
        }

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
            units,
            drone,
            cover_danger_milli: [0; 4],
            pending_actions: Vec::new(),
            event_history: Vec::new(),
            ring,
            last_rollback_status: 0,
            last_rollback_from: 0,
            last_rollback_to: 0,
            last_step_ok: true,
            grid_cells: [0.0; SQUAD_GRID_CELLS],
            grid_walls: [1; SQUAD_GRID_CELLS],
            units_flat: [0; SQUAD_AGENT_COUNT * 13],
            summary: [0; 9],
            core_digest: [0; 32],
            grid_digest: [0; 32],
            intent_digest: [0; 32],
            explain_flat: Vec::with_capacity(16 * EXPLAIN_STRIDE),
            explain_count: 0,
            trace_utf8: Vec::new(),
        };
        session.refresh_unit_perceptions();
        session
            .capture_ring_slot()
            .expect("preallocated initial snapshot");
        session.refresh_exports();
        session
    }

    /// Number of queued interactive clicks awaiting the next tick.
    pub fn pending_action_count(&self) -> usize {
        self.pending_actions.len()
    }

    /// Preview a flare immediately, retaining the click for the next tick.
    pub fn drop_flare(&mut self, gx: u32, gy: u32) {
        if gx >= SQUAD_GRID_DIM as u32 || gy >= SQUAD_GRID_DIM as u32 {
            self.last_step_ok = false;
            self.trace_utf8 = format!("Ignored out-of-bounds flare ({gx}, {gy})").into_bytes();
            return;
        }
        self.preview_action(HostAction::DropFlare(gx as u8, gy as u8));
    }

    /// Toggle a barricade, leaving the four cover centers open.
    pub fn toggle_wall(&mut self, gx: u32, gy: u32) {
        if gx >= SQUAD_GRID_DIM as u32 || gy >= SQUAD_GRID_DIM as u32 {
            self.last_step_ok = false;
            self.trace_utf8 =
                format!("Ignored out-of-bounds wall toggle ({gx}, {gy})").into_bytes();
            return;
        }
        self.preview_action(HostAction::ToggleWall(gx as u8, gy as u8));
    }

    fn preview_action(&mut self, action: HostAction) {
        let _guard = DeterministicFpGuard::enter();
        if self.pending_actions.len() >= MAX_PENDING_ACTIONS {
            self.last_step_ok = false;
            self.trace_utf8 = format!(
                "Pending action cap reached ({MAX_PENDING_ACTIONS}); step before queueing more edits"
            )
            .into_bytes();
            return;
        }
        self.last_rollback_status = 0;
        let result = self.apply_action(action);
        self.refresh_unit_perceptions();
        self.refresh_preview_exports();
        match result {
            Ok(()) => {
                self.last_step_ok = true;
                self.pending_actions.push(action);
            }
            Err(err) => {
                self.last_step_ok = false;
                self.trace_utf8 = format!("Grid edit failed: {err}").into_bytes();
            }
        }
    }

    fn apply_action(&mut self, action: HostAction) -> SessionResult<()> {
        let (gx, gy) = match action {
            HostAction::DropFlare(x, y) | HostAction::ToggleWall(x, y) => (x, y),
        };
        let cell = self
            .grid
            .local_to_cell(0, usize::from(gy), usize::from(gx))
            .ok_or(SpatialError::InvalidField)?;
        match action {
            HostAction::DropFlare(..) if self.grid.is_open(cell) => {
                self.grid
                    .splat_stamp(0, cell, 2, UtilityValue::try_new(8.5)?)?;
            }
            HostAction::ToggleWall(..)
                if !COVER_COORDS_MILLI
                    .iter()
                    .any(|&(x, y)| (x / 1000, y / 1000) == (i32::from(gx), i32::from(gy))) =>
            {
                self.grid.set_wall(cell, self.grid.is_open(cell))?;
            }
            _ => {}
        }
        Ok(())
    }

    fn capture_ring_slot(&mut self) -> SessionResult<()> {
        let slot = &mut self.ring[self.tick as usize % ROLLBACK_RING_SLOTS];
        if slot.tick.is_some() {
            slot.tick = None;
            self.grid.recycle(&mut slot.grid)?;
        }
        self.kernel.capture_with_digest(&mut slot.core)?;
        self.grid.capture_with_digest(&mut slot.grid)?;
        self.core_digest = slot.core.canonical_digest().expect("captured core digest");
        self.grid_digest = slot.grid.canonical_digest().expect("captured grid digest");
        slot.tick = Some(self.tick);
        slot.units = self.units;
        slot.drone = self.drone;
        slot.last_events = self.last_events;
        Ok(())
    }

    fn restore_slot(&mut self, tick: u64) -> SessionResult<()> {
        let slot = &self.ring[tick as usize % ROLLBACK_RING_SLOTS];
        if slot.tick != Some(tick) {
            return Err("rollback anchor expired".into());
        }
        let pk = self.kernel.prepare_restore(&slot.core)?;
        let pg = self.grid.prepare_restore(&slot.grid)?;
        self.kernel.publish_restore(pk);
        self.grid.publish_restore(pg);
        self.tick = tick;
        self.units = slot.units;
        self.drone = slot.drone;
        self.last_events = slot.last_events;
        Ok(())
    }

    fn refresh_unit_perceptions(&mut self) {
        for (i, &(cx, cy)) in COVER_COORDS_MILLI.iter().enumerate() {
            self.cover_danger_milli[i] = TacticalWorld::sample_danger_milli(&self.grid, cx, cy);
        }
        for u in &mut self.units {
            u.local_danger_milli = TacticalWorld::sample_danger_milli(&self.grid, u.x, u.y);
            for s in 0..4 {
                u.cover_scores_milli[s] = TacticalWorld::compute_cover_score_milli(
                    u,
                    s,
                    self.cover_danger_milli[s],
                    u.local_danger_milli,
                );
            }
        }
    }

    fn step_internal(&mut self, simd: SimdMode, actions: &[HostAction]) -> SessionResult<()> {
        // An immediate preview invalidates staged diffusion. Recover both buffers first.
        if !actions.is_empty() {
            self.grid
                .restore(&self.ring[self.tick as usize % ROLLBACK_RING_SLOTS].grid)?;
        }
        self.advance_tick(simd, actions)?;
        self.capture_ring_slot()
    }

    // Replay shares the simulation path but never writes to the live ring or input history.
    fn advance_tick(&mut self, simd: SimdMode, actions: &[HostAction]) -> SessionResult<()> {
        let t = self.tick;
        self.trace.events.clear();
        // Front edits invalidate staged work. Publish F+1 before the first edit of this tick.
        if t > 0 {
            let pg = self.grid.prepare_commit(Tick(t))?;
            self.grid.publish_commit(pg);
        }
        for &action in actions {
            self.apply_action(action)?;
        }
        self.drone = ThreatDrone::at_tick(t);
        let dgx = (self.drone.x / 1000) as usize;
        let dgy = (self.drone.y / 1000) as usize;
        if let Some(cell) = self.grid.local_to_cell(0, dgy, dgx)
            && self.grid.is_open(cell)
        {
            self.grid
                .splat_stamp(0, cell, 2, UtilityValue::try_new(6.0)?)?;
        }

        self.refresh_unit_perceptions();
        let world = TacticalWorld {
            units: &self.units,
            drone: self.drone,
            grid: &self.grid,
            cover_danger_milli: self.cover_danger_milli,
        };

        let rep = self.kernel.tick_all(
            &world,
            Tick(t),
            SQUAD_AGENT_COUNT as u32,
            simd,
            ScoringMode::Pruned,
            &mut self.batch,
            &mut self.trace,
            None,
        )?;
        self.last_events = rep.event_count;
        self.advance_unit_kinematics();
        self.grid.step_slice(Tick(t), u32::MAX, simd)?;
        self.tick = t + 1;
        self.refresh_unit_perceptions();
        Ok(())
    }

    fn advance_unit_kinematics(&mut self) {
        const STEP_MILLI: i32 = 650; // Smooth 0.65 cells/tick deterministic movement.
        for i in 0..SQUAD_AGENT_COUNT {
            let aid = AgentId((i + 1) as u64);
            let Some(exec) = self.kernel.active_execution(aid, ChannelId(0)) else {
                continue;
            };
            let cur_x = self.units[i].x;
            let cur_y = self.units[i].y;

            let (goal_x, goal_y) = match exec.action.0 {
                ACT_TAKE_COVER => match exec.target {
                    TargetKey::Slot(SlotId(s)) if (1..=4).contains(&s) => {
                        COVER_COORDS_MILLI[(s - 1) as usize]
                    }
                    _ => (cur_x, cur_y),
                },
                ACT_EMERGENCY_MED => {
                    // Hold ground while applying 2-handed emergency medkit!
                    (cur_x, cur_y)
                }
                ACT_RETREAT => {
                    // Move downhill along the negative `ChunkedGridField` danger gradient!
                    let gx = (cur_x / 1000).clamp(0, (SQUAD_GRID_DIM - 1) as i32);
                    let gy = (cur_y / 1000).clamp(0, (SQUAD_GRID_DIM - 1) as i32);
                    let mut best = (cur_x, cur_y);
                    let mut best_d = TacticalWorld::sample_danger_milli(&self.grid, cur_x, cur_y);
                    for &(dx, dy) in &[
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                        (-1, -1),
                        (1, 1),
                        (-1, 1),
                        (1, -1),
                    ] {
                        let nx = (gx + dx).clamp(0, (SQUAD_GRID_DIM - 1) as i32);
                        let ny = (gy + dy).clamp(0, (SQUAD_GRID_DIM - 1) as i32);
                        if let Some(c) = self.grid.local_to_cell(0, ny as usize, nx as usize)
                            && self.grid.is_open(c)
                        {
                            let cand_x = nx * 1000 + 500;
                            let cand_y = ny * 1000 + 500;
                            let d = TacticalWorld::sample_danger_milli(&self.grid, cand_x, cand_y);
                            if d < best_d {
                                best_d = d;
                                best = (cand_x, cand_y);
                            }
                        }
                    }
                    best
                }
                _ => {
                    // Patrol gently near home flank waypoint.
                    let phase = ((self.tick + i as u64 * 3) % 16) as i32;
                    let ox = if phase < 8 { 750 } else { -750 };
                    (
                        (self.units[i].home_x + ox).clamp(1_000, 15_000),
                        self.units[i].home_y,
                    )
                }
            };

            let dx = goal_x - cur_x;
            let dy = goal_y - cur_y;
            let nx = (cur_x + dx.clamp(-STEP_MILLI, STEP_MILLI)).clamp(500, 15_500);
            let ny = (cur_y + dy.clamp(-STEP_MILLI, STEP_MILLI)).clamp(500, 15_500);

            // Simple deterministic wall collision guard (try full step, then X-only, then Y-only).
            let can_stand = |grid: &ChunkedGridField<'static>, px: i32, py: i32| -> bool {
                let gx = (px / 1000).clamp(0, (SQUAD_GRID_DIM - 1) as i32) as usize;
                let gy = (py / 1000).clamp(0, (SQUAD_GRID_DIM - 1) as i32) as usize;
                grid.local_to_cell(0, gy, gx)
                    .is_some_and(|c| grid.is_open(c))
            };
            if can_stand(&self.grid, nx, ny) {
                self.units[i].x = nx;
                self.units[i].y = ny;
            } else if can_stand(&self.grid, nx, cur_y) {
                self.units[i].x = nx;
            } else if can_stand(&self.grid, cur_x, ny) {
                self.units[i].y = ny;
            }
        }
    }

    /// Advance the interactive squad by one deterministic tick, propagating any step error explicitly.
    pub fn try_step_with_mode(&mut self, simd: SimdMode) -> Result<u64, String> {
        let _guard = DeterministicFpGuard::enter();
        self.last_rollback_status = 0;
        let t = self.tick;
        let actions = core::mem::take(&mut self.pending_actions);
        if let Err(err) = self.step_internal(simd, &actions) {
            let recovery = self.restore_preview(t, &actions);
            self.pending_actions = actions;
            self.last_step_ok = false;
            self.refresh_preview_exports();
            let msg = format!("Step failed: {err}. Recovery: {recovery:?}");
            self.trace_utf8 = msg.as_bytes().to_vec();
            return Err(msg);
        }
        self.last_step_ok = true;
        if !actions.is_empty() {
            self.event_history.push((t, actions));
        }
        let oldest = self.tick.saturating_sub(ROLLBACK_RING_SLOTS as u64 - 1);
        self.event_history.retain(|(tick, _)| *tick >= oldest);
        self.refresh_exports();
        Ok(self.tick)
    }

    /// Advance the interactive squad by one deterministic tick with the requested `SimdMode`.
    /// Check `self.last_step_ok` (or use [Self::try_step_with_mode]) to observe step failures.
    pub fn step_with_mode(&mut self, simd: SimdMode) -> u64 {
        let _ = self.try_step_with_mode(simd);
        self.tick
    }

    /// Advance by one tick using `SimdMode::Auto`.
    pub fn step(&mut self) -> u64 {
        self.step_with_mode(SimdMode::Auto)
    }

    fn restore_preview(&mut self, tick: u64, pending: &[HostAction]) -> SessionResult<()> {
        self.restore_slot(tick)?;
        self.apply_preview(pending)
    }

    fn apply_preview(&mut self, pending: &[HostAction]) -> SessionResult<()> {
        for &action in pending {
            self.apply_action(action)?;
        }
        self.refresh_unit_perceptions();
        Ok(())
    }

    /// Verify Core, Grid and host kinematics without overwriting live history or consuming clicks.
    pub fn rollback_and_replay(&mut self, frames: u32) -> u32 {
        let _guard = DeterministicFpGuard::enter();
        let cur_tick = self.tick;
        let anchor_tick = cur_tick.saturating_sub(u64::from(clamp_rollback_frames(frames)));
        let before_core = self.kernel.canonical_digest();
        let before_grid = self.grid.canonical_digest();
        let before_units = self.units;
        let before_pending_actions = self.pending_actions.clone();
        let before_trace = self.trace.events.clone();

        let history = core::mem::take(&mut self.event_history);
        let replay = self.replay_ticks(anchor_tick, cur_tick, &history, &before_pending_actions);
        self.event_history = history;
        let matched = replay.is_ok()
            && self.kernel.canonical_digest() == before_core
            && self.grid.canonical_digest() == before_grid
            && self.units == before_units;

        let restored = self.restore_preview(cur_tick, &before_pending_actions);
        self.trace.events = before_trace;
        self.last_rollback_status = if matched && restored.is_ok() { 1 } else { 2 };
        self.last_rollback_from = cur_tick as u32;
        self.last_rollback_to = anchor_tick as u32;
        self.refresh_preview_exports();
        if let Err(err) = replay.and(restored) {
            self.trace_utf8 = format!("Replay failed: {err}").into_bytes();
        }
        self.last_rollback_status
    }

    fn replay_ticks(
        &mut self,
        anchor: u64,
        end: u64,
        history: &[(u64, Vec<HostAction>)],
        pending: &[HostAction],
    ) -> SessionResult<()> {
        self.restore_slot(anchor)?;
        for t in anchor..end {
            let actions = history
                .iter()
                .find(|(tick, _)| *tick == t)
                .map_or(&[][..], |(_, actions)| actions.as_slice());
            self.advance_tick(SimdMode::Auto, actions)?;
        }
        self.apply_preview(pending)
    }

    pub fn core_digest_prefix(&self) -> u64 {
        u64::from_le_bytes(self.core_digest[0..8].try_into().unwrap())
    }

    pub fn grid_digest_prefix(&self) -> u64 {
        u64::from_le_bytes(self.grid_digest[0..8].try_into().unwrap())
    }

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

    /// Run read-only `Kernel::explain_agent_scoring` for `unit_id` (1..=12) against the live
    /// tactical world and populate `self.explain_flat` with `EXPLAIN_STRIDE`-word candidate rows.
    /// Never mutates simulation state or digests.
    pub fn explain_unit(&mut self, unit_id: u32) -> u32 {
        let _guard = DeterministicFpGuard::enter();
        self.explain_flat.clear();
        self.explain_count = 0;
        let clamped = unit_id.clamp(1, SQUAD_AGENT_COUNT as u32);
        let world = TacticalWorld {
            units: &self.units,
            drone: self.drone,
            grid: &self.grid,
            cover_danger_milli: self.cover_danger_milli,
        };
        let Ok(exp) =
            self.kernel
                .explain_agent_scoring(AgentId(u64::from(clamped)), &world, Tick(self.tick))
        else {
            return 0;
        };
        let mut rows: Vec<_> = exp.candidates.iter().collect();
        rows.sort_by(|a, b| {
            a.channel
                .0
                .cmp(&b.channel.0)
                .then_with(|| b.final_utility.get().total_cmp(&a.final_utility.get()))
                .then_with(|| a.action.0.cmp(&b.action.0))
                .then_with(|| a.target.cmp(&b.target))
        });
        for row in rows {
            let slot = match row.target {
                TargetKey::Slot(SlotId(s)) => s,
                _ => 0,
            };
            let disp = match row.disposition {
                DecisionDisposition::Selected => 0u32,
                DecisionDisposition::Outscored => 1,
                DecisionDisposition::OnCooldown => 2,
                DecisionDisposition::CommitLocked => 3,
                DecisionDisposition::ZeroAxisPruned => 4,
                DecisionDisposition::NoCandidates => 5,
                DecisionDisposition::ProbeUnavailable => 6,
                DecisionDisposition::ConsiderationVeto => 7,
                DecisionDisposition::FilteredByQuotaKey => 8,
                DecisionDisposition::FilteredByMinScoreRatio => 9,
            };
            let raw_milli = exp
                .considerations
                .get(row.consideration_start)
                .and_then(|c| c.raw_input)
                .map_or(0u32, |v| {
                    ((v * 1000.0).round() as i32).clamp(0, 1000) as u32
                });
            let final_milli = ((row.final_utility.get() * 1000.0).round() as i32).max(0) as u32;
            let base_milli = ((row.base_score.get() * 1000.0).round() as i32).max(0) as u32;
            self.explain_flat.extend_from_slice(&[
                u32::from(row.channel.0),
                u32::from(row.action.0) + 1,
                slot,
                final_milli,
                base_milli,
                disp,
                u32::from(row.is_incumbent),
                raw_milli,
            ]);
            self.explain_count += 1;
        }
        self.explain_count as u32
    }

    // A preview may differ from the captured frame. Normal steps reuse both stored hashes.
    fn refresh_preview_exports(&mut self) {
        self.core_digest = self.kernel.canonical_digest();
        self.grid_digest = self.grid.canonical_digest();
        self.refresh_exports();
    }

    fn refresh_exports(&mut self) {
        self.intent_digest = self.kernel.intent_digest();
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

        // Index active lease expiries by `(owner_agent, channel)` for live countdown badges.
        let mut lease_rem = [0u32; SQUAD_AGENT_COUNT];
        for lease in self.kernel.active_leases() {
            let idx = lease.owner.agent.0.saturating_sub(1) as usize;
            if idx < SQUAD_AGENT_COUNT {
                lease_rem[idx] = lease.expires_at.0.saturating_sub(self.tick) as u32;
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
            let res_mask = ch0.map_or(0, |e| e.resources.0) | ch1.map_or(0, |e| e.resources.0);
            let u = &self.units[i];
            let base = i * 13;
            self.units_flat[base] = (i + 1) as u32;
            self.units_flat[base + 1] = u.x.max(0) as u32;
            self.units_flat[base + 2] = u.y.max(0) as u32;
            self.units_flat[base + 3] = ch0_act;
            self.units_flat[base + 4] = ch0_slot;
            self.units_flat[base + 5] = lease_rem[i];
            self.units_flat[base + 6] = ch1_act;
            self.units_flat[base + 7] = res_mask;
            self.units_flat[base + 8] = u.local_danger_milli.max(0) as u32;
            self.units_flat[base + 9] = u.cover_scores_milli[0].max(0) as u32;
            self.units_flat[base + 10] = u.cover_scores_milli[1].max(0) as u32;
            self.units_flat[base + 11] = u.cover_scores_milli[2].max(0) as u32;
            self.units_flat[base + 12] = u.cover_scores_milli[3].max(0) as u32;
        }

        self.summary = [
            self.tick as u32,
            self.kernel.live_agents() as u32,
            self.kernel.live_leases() as u32,
            self.last_events as u32,
            self.drone.x.max(0) as u32,
            self.drone.y.max(0) as u32,
            self.last_rollback_status,
            self.last_rollback_from,
            self.last_rollback_to,
        ];

        self.trace_utf8.clear();
        for ev in self.kernel.committed_events().iter().take(12) {
            let line = symbols.hydrate_intent_event(*ev);
            self.trace_utf8.extend_from_slice(line.as_bytes());
            self.trace_utf8.push(b'\n');
        }
        for &ev in self.trace.events.iter().take(8) {
            let line = symbols.hydrate_trace(ev).summary;
            self.trace_utf8.extend_from_slice(line.as_bytes());
            self.trace_utf8.push(b'\n');
        }
    }
}

/// Run `ticks` of either the causal tactical squad (`agent_count == 12`) or the 10,000-unit RTS
/// throughput scenario with an explicit `SimdMode`.
pub fn run_sandbox_scenario_with_mode(
    agent_count: usize,
    ticks: u64,
    trace_cap: usize,
    simd: SimdMode,
) -> SandboxFrame {
    if agent_count == SQUAD_AGENT_COUNT {
        let mut session = SquadSession::new();
        for _ in 0..ticks {
            session.step_with_mode(simd);
        }
        return session.frame();
    }

    let _guard = DeterministicFpGuard::enter();
    let (brain, symbols) = demo_assets();
    let mut k = Kernel::new_shared(
        Arc::clone(brain),
        KernelConfig::for_brain(brain, agent_count, 64),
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
        if t > 0 {
            grid.commit(Tick(t)).unwrap();
        }
        let rep = k
            .tick_all(
                &Rts10kWorld { tick: t },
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
        grid.step_slice(Tick(t), u32::MAX, simd).unwrap();
    }

    let core_digest = k.canonical_digest();
    let grid_digest = grid.canonical_digest();
    let core_digest_prefix = u64::from_le_bytes(core_digest[0..8].try_into().unwrap());
    let grid_digest_prefix = u64::from_le_bytes(grid_digest[0..8].try_into().unwrap());
    let trace_lines: Vec<String> = trace
        .events
        .iter()
        .take(12)
        .map(|&ev| symbols.hydrate_trace(ev).summary)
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

/// Run `ticks` of either the tactical squad (`12`) or `10,000`-unit RTS scenario using `SimdMode::Auto`.
pub fn run_sandbox_scenario(agent_count: usize, ticks: u64, trace_cap: usize) -> SandboxFrame {
    run_sandbox_scenario_with_mode(agent_count, ticks, trace_cap, SimdMode::Auto)
}

/// Map the resolved `SimdLevel` to a stable numeric code for the browser UI.
pub fn active_simd_backend_id() -> u32 {
    match SimdLevel::resolve(SimdMode::Auto) {
        SimdLevel::Scalar4 => 0,
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Sse2 => 1,
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Avx2 => 2,
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        SimdLevel::Neon => 3,
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdLevel::Wasm128 => 4,
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_abi;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_squad_rollback_and_cross_simd_parity() {
        let sq_scalar =
            run_sandbox_scenario_with_mode(SQUAD_AGENT_COUNT, 12, 16, SimdMode::Scalar4);
        let sq_auto = run_sandbox_scenario_with_mode(SQUAD_AGENT_COUNT, 12, 16, SimdMode::Auto);
        assert!(
            sq_auto
                .trace_lines
                .iter()
                .any(|line| line.contains("stage=")
                    && line.contains("action=")
                    && line.contains("channel=")),
            "{:?}",
            sq_auto.trace_lines
        );
        assert_eq!(sq_scalar.core_digest, sq_auto.core_digest);
        assert_eq!(sq_scalar.grid_digest, sq_auto.grid_digest);
        assert!(
            (2..=4).contains(&sq_auto.live_leases),
            "exclusive cover slots leased should reflect safe cover contention (got {})",
            sq_auto.live_leases
        );

        // Verify live 6-tick joint Core + Tile-CoW rollback & replay is bit-exact!
        let mut session = SquadSession::new();
        for _ in 0..12 {
            session.step();
        }
        assert_eq!(
            session.rollback_and_replay(6),
            1,
            "6-tick rollback replay must match bit-for-bit"
        );

        // Verify 10,000-unit RTS parity.
        let rts_scalar = run_sandbox_scenario_with_mode(10_000, 2, 0, SimdMode::Scalar4);
        let rts_auto = run_sandbox_scenario_with_mode(10_000, 2, 0, SimdMode::Auto);
        assert_eq!(rts_scalar.core_digest, rts_auto.core_digest);
        assert_eq!(rts_scalar.grid_digest, rts_auto.grid_digest);

        assert_eq!(sq_auto.core_digest_prefix, EXPECTED_SQUAD_CORE_DIGEST);
        assert_eq!(sq_auto.grid_digest_prefix, EXPECTED_SQUAD_GRID_DIGEST);
        assert_eq!(rts_auto.core_digest_prefix, EXPECTED_RTS2_CORE_DIGEST);
    }

    #[test]
    fn flare_diffuses_at_f_plus_one_and_decays_without_crossing_walls() {
        let mut s = SquadSession::new();
        // Enclose an open cell just beyond the radius-two stamp on the north side.
        for (x, y) in [(0, 12), (1, 11), (0, 10)] {
            s.toggle_wall(x, y);
        }
        s.drop_flare(0, 15);
        let origin = 15 * SQUAD_GRID_DIM;
        let stamped = s.grid_cells[origin];
        assert!(stamped > 0.0);
        assert_eq!(s.step(), 1);
        assert_eq!(s.grid_cells[origin], stamped);
        assert_eq!(s.grid_cells[origin + 3], 0.0);
        let mut previous = stamped;
        for tick in 2..=12 {
            assert_eq!(s.step(), tick);
            assert!(s.grid.has_staged_commit());
            assert!(
                s.grid_cells[origin + 3] > 0.0,
                "outside stamp at tick {tick}"
            );
            let heat = s.grid_cells[origin];
            assert!(
                heat > 0.0 && heat < previous,
                "tick {tick}: {heat} vs {previous}"
            );
            previous = heat;
            assert_eq!(s.grid_cells[12 * SQUAD_GRID_DIM], 0.0);
            assert_eq!(s.grid_cells[11 * SQUAD_GRID_DIM].to_bits(), 0);
        }
    }

    #[test]
    fn ordered_clicks_replay_from_clean_anchors_and_preserve_paused_preview() {
        let mut s = SquadSession::new();
        let drone_neighbor = 2 * SQUAD_GRID_DIM + 8;
        let initial_heat = s.grid_cells[drone_neighbor];
        for t in 0..12 {
            let drone = ThreatDrone::at_tick(t);
            let (x, y) = ((drone.x / 1000) as u32, (drone.y / 1000) as u32);
            if s.grid_walls[y as usize * SQUAD_GRID_DIM + x as usize] != 0 {
                s.toggle_wall(x, y);
            }
            s.drop_flare(x, y); // Blocked by the preceding click, as is this tick's drone.
            s.drop_flare(0, 15);
            s.toggle_wall(1, 15);
            s.toggle_wall(1, 15);
            s.drop_flare(2, 15);
            if t == 0 {
                assert_eq!(s.rollback_and_replay(6), 1);
            }
            assert_eq!(s.step(), t + 1);
            if t == 0 {
                // Neither the blocked flare nor the drone may stamp adjacent open cells.
                assert_eq!(s.grid_cells[drone_neighbor], initial_heat);
            }
            assert_eq!(s.summary[6], 0);
            assert_eq!(s.grid_walls[y as usize * SQUAD_GRID_DIM + x as usize], 0);
            assert_eq!(s.rollback_and_replay(6), 1);
            assert_eq!(s.last_rollback_to, (t + 1).saturating_sub(6) as u32);
        }
        assert_eq!(s.event_history.len(), ROLLBACK_RING_SLOTS - 1);
        s.drop_flare(0, 15);
        assert_eq!(s.summary[6], 0);
        assert_eq!(s.rollback_and_replay(6), 1);
        s.toggle_wall(0, 15);
        assert_eq!(s.summary[6], 0);
        s.toggle_wall(0, 15);
        s.drop_flare(0, 15);
        let pending = s.pending_actions.clone();
        let before = (s.core_digest, s.grid_digest, s.units);
        assert_eq!(s.rollback_and_replay(6), 1);
        assert_eq!(before, (s.core_digest, s.grid_digest, s.units));
        assert_eq!(pending, s.pending_actions);
        assert_eq!(s.step(), 13);
        assert!(s.pending_actions.is_empty());
        assert_eq!(s.rollback_and_replay(6), 1);
    }

    #[test]
    fn replay_detects_host_only_divergence_without_replacing_the_live_branch() {
        let mut s = SquadSession::new();
        for _ in 0..6 {
            s.step();
        }
        s.drop_flare(0, 15);
        let before = (
            s.core_digest,
            s.grid_digest,
            s.units,
            s.pending_actions.clone(),
        );
        // Perturb only a host field that does not affect decisions in this window.
        s.ring[0].units[0].home_y += 1;
        assert_eq!(s.rollback_and_replay(6), 2);
        assert_eq!(
            before,
            (
                s.core_digest,
                s.grid_digest,
                s.units,
                s.pending_actions.clone()
            )
        );
        s.ring[0].units[0].home_y -= 1;
        assert_eq!(s.rollback_and_replay(6), 1);
    }

    #[test]
    fn all_tiles_can_diverge_in_every_ring_slot() {
        let mut s = SquadSession::new();
        assert_eq!(s.grid.config().tile_pool_pages, 288);
        for tick in 1..=12 {
            for y in (1..16).step_by(4) {
                for x in (1..16).step_by(4) {
                    s.drop_flare(x, y);
                }
            }
            assert_eq!(s.pending_actions.len(), 16);
            assert_eq!(s.step(), tick);
            assert!(s.grid.has_staged_commit());
            assert_eq!(s.rollback_and_replay(6), 1);
        }
    }

    #[test]
    fn explain_unit_and_intent_digest_are_read_only_and_populated() {
        let mut s = SquadSession::new();
        for _ in 0..4 {
            s.step();
        }
        let before_core = s.core_digest;
        let before_grid = s.grid_digest;
        let before_intent = s.intent_digest;
        assert_eq!(before_intent, s.kernel.intent_digest());
        let rows = s.explain_unit(1);
        assert!(
            rows >= 6,
            "expected competing candidates across both channels, got {rows}"
        );
        assert_eq!(s.explain_flat.len(), rows as usize * EXPLAIN_STRIDE);
        // Must have at least one Selected candidate (disposition == 0).
        assert!(
            s.explain_flat
                .as_chunks::<EXPLAIN_STRIDE>()
                .0
                .iter()
                .any(|r| r[5] == 0)
        );
        // Read-only guarantee: digests untouched.
        assert_eq!(s.core_digest, before_core);
        assert_eq!(s.grid_digest, before_grid);
        assert_eq!(s.intent_digest, before_intent);
    }
}
