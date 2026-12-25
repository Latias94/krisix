use super::*;
use std::cell::RefCell;

thread_local! {
    static SESSION: RefCell<Option<SquadSession>> = const { RefCell::new(None) };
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
