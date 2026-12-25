//! Boundary and error-propagation tests for the WASM sandbox ABI guards.
#![forbid(unsafe_code)]

use krisix_sandbox::{
    MAX_PENDING_ACTIONS, MAX_ROLLBACK_FRAMES, MAX_RTS_RUN_TICKS, MAX_SQUAD_RUN_TICKS,
    SQUAD_GRID_DIM, SquadSession, clamp_rollback_frames, clamp_rts_ticks, clamp_squad_ticks,
};
use verim::simd::SimdMode;

#[test]
fn wasm_abi_clamps_js_to_uint32_extremes() {
    // JS `ToUint32(NaN) == 0`, `ToUint32(-1) == u32::MAX` must never hang or underflow.
    assert_eq!(clamp_squad_ticks(0), 1);
    assert_eq!(clamp_squad_ticks(12), 12);
    assert_eq!(clamp_squad_ticks(u32::MAX), MAX_SQUAD_RUN_TICKS);

    assert_eq!(clamp_rts_ticks(0), 1);
    assert_eq!(clamp_rts_ticks(2), 2);
    assert_eq!(clamp_rts_ticks(u32::MAX), MAX_RTS_RUN_TICKS);

    assert_eq!(clamp_rollback_frames(0), 1);
    assert_eq!(clamp_rollback_frames(4), 4);
    assert_eq!(clamp_rollback_frames(u32::MAX), MAX_ROLLBACK_FRAMES);
}

#[test]
fn out_of_bounds_edits_and_pending_action_cap_fail_closed_and_report_status() {
    let mut s = SquadSession::new();
    assert!(s.last_step_ok);

    // Out-of-bounds coordinates (e.g. JS negative -> u32::MAX) are rejected without mutating grid.
    let before_grid = s.grid_digest;
    s.drop_flare(u32::MAX, 0);
    assert!(!s.last_step_ok);
    assert_eq!(s.pending_action_count(), 0);
    assert_eq!(s.grid_digest, before_grid);

    s.toggle_wall(0, SQUAD_GRID_DIM as u32);
    assert!(!s.last_step_ok);
    assert_eq!(s.pending_action_count(), 0);
    assert_eq!(s.grid_digest, before_grid);

    // Queue up to MAX_PENDING_ACTIONS valid edits, then verify the next edit is bounded cleanly.
    for _ in 0..MAX_PENDING_ACTIONS {
        s.drop_flare(0, 15);
        assert!(s.last_step_ok);
    }
    assert_eq!(s.pending_action_count(), MAX_PENDING_ACTIONS);
    s.drop_flare(0, 15);
    assert!(!s.last_step_ok);
    assert_eq!(s.pending_action_count(), MAX_PENDING_ACTIONS);

    // Advancing a tick succeeds, drains the pending queue, and restores `last_step_ok`.
    assert_eq!(s.try_step_with_mode(SimdMode::Auto), Ok(1));
    assert!(s.last_step_ok);
    assert_eq!(s.pending_action_count(), 0);
}
