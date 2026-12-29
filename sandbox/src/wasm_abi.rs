use super::*;
use crate::crowd_bench::{CROWD_BENCH_SOLDIERS, EXPECTED_CROWD_50K_DIGEST, run_crowd_50k_scenario};
use crate::siege_flow::{FLOW_DIM, FLOW_MARCHER_COUNT, SiegeFlowSession};
use std::cell::RefCell;

thread_local! {
    static SESSION: RefCell<Option<SquadSession>> = const { RefCell::new(None) };
    static FLOW_SESSION: RefCell<Option<SiegeFlowSession>> = const { RefCell::new(None) };
    static CROWD_SUMMARY: RefCell<[u32; 5]> = const { RefCell::new([0; 5]) };
}

fn with_flow_mut<R>(f: impl FnOnce(&mut SiegeFlowSession) -> R) -> R {
    FLOW_SESSION.with_borrow_mut(|slot| f(slot.get_or_insert_with(SiegeFlowSession::new)))
}

fn with_flow_ref<R>(f: impl FnOnce(&SiegeFlowSession) -> R) -> R {
    with_flow_mut(|s| f(s))
}

fn with_session_mut<R>(f: impl FnOnce(&mut SquadSession) -> R) -> R {
    SESSION.with_borrow_mut(|slot| f(slot.get_or_insert_with(SquadSession::new)))
}

fn with_session_ref<R>(f: impl FnOnce(&SquadSession) -> R) -> R {
    with_session_mut(|s| f(s))
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_simd_backend_id() -> u32 {
    active_simd_backend_id()
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_init_squad() -> u32 {
    SESSION.set(Some(SquadSession::new()));
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_step_squad() -> u32 {
    with_session_mut(|s| s.step() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_drop_flare(gx: u32, gy: u32) {
    with_session_mut(|s| s.drop_flare(gx, gy));
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_toggle_wall(gx: u32, gy: u32) {
    with_session_mut(|s| s.toggle_wall(gx, gy));
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_last_step_ok() -> u32 {
    with_session_ref(|s| u32::from(s.last_step_ok))
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_rollback_replay(frames: u32) -> u32 {
    with_session_mut(|s| s.rollback_and_replay(clamp_rollback_frames(frames)))
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_run_squad(ticks: u32) -> u64 {
    let mut s = SquadSession::new();
    for _ in 0..clamp_squad_ticks(ticks) {
        if s.try_step_with_mode(SimdMode::Auto).is_err() {
            break;
        }
    }
    let digest = s.core_digest_prefix();
    SESSION.set(Some(s));
    digest
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_run_rts_10k(ticks: u32) -> u64 {
    run_sandbox_scenario(10_000, u64::from(clamp_rts_ticks(ticks)), 0).core_digest_prefix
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
pub extern "C" fn krisix_wasm_unit_count() -> u32 {
    SQUAD_AGENT_COUNT as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_units_ptr() -> *const u32 {
    with_session_ref(|s| s.units_flat.as_ptr())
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
pub extern "C" fn krisix_wasm_expected_squad_core_digest() -> u64 {
    EXPECTED_SQUAD_CORE_DIGEST
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_expected_squad_grid_digest() -> u64 {
    EXPECTED_SQUAD_GRID_DIGEST
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_expected_rts2_core_digest() -> u64 {
    EXPECTED_RTS2_CORE_DIGEST
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_intent_digest_ptr() -> *const u8 {
    with_session_ref(|s| s.intent_digest.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_explain_unit(unit_id: u32) -> u32 {
    with_session_mut(|s| s.explain_unit(unit_id))
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_explain_ptr() -> *const u32 {
    with_session_ref(|s| s.explain_flat.as_ptr())
}

// --- 50,000-Soldier CrowdWorld Benchmark ---

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_run_crowd_50k(ticks: u32) -> u64 {
    let res = run_crowd_50k_scenario(u64::from(ticks.clamp(1, 4)), SimdMode::Auto);
    CROWD_SUMMARY.with_borrow_mut(|buf| {
        *buf = [
            CROWD_BENCH_SOLDIERS as u32,
            res.evaluated_units,
            res.changed_units,
            res.casualties,
            u32::from(res.zero_copy_casualties),
        ];
    });
    res.digest_prefix
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_crowd_50k_summary_ptr() -> *const u32 {
    CROWD_SUMMARY.with_borrow(|buf| buf.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_expected_crowd_50k_digest() -> u64 {
    EXPECTED_CROWD_50K_DIGEST
}

// --- Tab 2: Interactive 2.5D Siege FlowField ---

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_init() -> u32 {
    FLOW_SESSION.set(Some(SiegeFlowSession::new()));
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_dim() -> u32 {
    FLOW_DIM as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_marcher_count() -> u32 {
    FLOW_MARCHER_COUNT as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_set_floor(floor: u32) {
    with_flow_mut(|s| s.set_floor(floor));
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_toggle_wall(gx: u32, gy: u32) {
    with_flow_mut(|s| s.toggle_wall(gx, gy));
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_toggle_mud(gx: u32, gy: u32) {
    with_flow_mut(|s| s.toggle_mud(gx, gy));
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_set_goal(gx: u32, gy: u32) {
    with_flow_mut(|s| s.set_goal(gx, gy));
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_preset(preset: u32) {
    with_flow_mut(|s| s.apply_preset(preset));
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_capture_snapshot() -> u32 {
    with_flow_mut(|s| s.capture_snapshot())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_restore_snapshot() -> u32 {
    with_flow_mut(|s| s.restore_snapshot())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_step_marchers() {
    with_flow_mut(|s| s.step_marchers());
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_terrain_ptr() -> *const u8 {
    with_flow_ref(|s| s.terrain.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_cost_ptr() -> *const u32 {
    with_flow_ref(|s| s.costs.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_vec_ptr() -> *const f32 {
    with_flow_ref(|s| s.vectors.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_kind_ptr() -> *const u8 {
    with_flow_ref(|s| s.kinds.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_marchers_ptr() -> *const u32 {
    with_flow_ref(|s| s.marchers_flat.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_summary_ptr() -> *const u32 {
    with_flow_ref(|s| s.summary.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn krisix_wasm_flow_digest_ptr() -> *const u8 {
    with_flow_ref(|s| s.digest.as_ptr())
}
