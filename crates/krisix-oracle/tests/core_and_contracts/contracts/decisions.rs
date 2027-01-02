#![forbid(unsafe_code)]

use krisix::{
    error::KrisixError,
    identity::{ActionId, AgentId, CellKey, InputKey, ProbeKind, ScopeId, SlotId, TargetKey},
    intent::EffectId,
    score::NormalizedScore,
    snapshot::{StageDigestEntry, StageId},
    tick::Tick,
    world::{Candidate, CandidateBatch, SpatialProbe, TraceEvent, WorldView},
};
use krisix_htn::{PlanOutcome, PlannerLimits};

struct FrozenWorld;

impl WorldView for FrozenWorld {
    fn gather_candidates(&self, _: AgentId, _: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&[
            Candidate {
                target: TargetKey::Entity(10),
            },
            Candidate {
                target: TargetKey::Entity(20),
            },
        ])
    }

    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let value = match (agent, target, input) {
            (AgentId(7), TargetKey::None, InputKey(0)) => 0.5,
            (AgentId(7), TargetKey::Entity(10), InputKey(1)) => 0.1,
            (AgentId(7), TargetKey::Entity(10), InputKey(2)) => 0.8,
            (AgentId(7), TargetKey::Entity(20), InputKey(1)) => 0.9,
            (AgentId(7), TargetKey::Entity(20), InputKey(2)) => 0.2,
            _ => return Err(KrisixError::InvalidInput),
        };
        NormalizedScore::try_new(value)
    }
}

#[test]
fn each_target_has_independent_axes_and_agent_inputs_remain_separate() {
    let _guard = verim::fp_guard::DeterministicFpGuard::enter();
    let world: &dyn WorldView = &FrozenWorld;
    let agent = AgentId(7);
    let candidates = world.gather_candidates(agent, ActionId(1));
    let read = |target, axis| {
        world
            .read_input(agent, target, InputKey(axis))
            .unwrap()
            .get()
    };
    assert_eq!(read(TargetKey::None, 0), 0.5);
    assert_eq!(candidates.0.len(), 2);
    for (candidate, expected) in candidates.0.iter().zip([[0.1, 0.8], [0.9, 0.2]]) {
        assert_eq!(
            [read(candidate.target, 1), read(candidate.target, 2)],
            expected
        );
        assert_eq!(
            world.read_input(agent, candidate.target, InputKey(0)),
            Err(KrisixError::InvalidInput)
        );
    }
    let probe = SpatialProbe {
        agent,
        target: candidates.0[0].target,
        kind: ProbeKind(1),
    };
    assert_ne!(
        probe,
        SpatialProbe {
            kind: ProbeKind(2),
            ..probe
        }
    );
}

#[test]
fn digest_and_trace_share_exactly_seven_fixed_stage_codes() {
    use StageId::*;
    let stages = [
        FreezeValidate,
        MandatoryInvalidations,
        ReadOnlyProposals,
        ChannelAndResourceArbitration,
        GlobalQuotaArbitration,
        AtomicCommit,
        IntentPublication,
    ];
    assert_eq!(stages.map(StageId::as_u8), [0, 1, 2, 3, 4, 5, 6]);
    for byte in 0..=u8::MAX {
        let expected = stages
            .get(usize::from(byte))
            .copied()
            .ok_or(KrisixError::InvalidInput);
        assert_eq!(StageId::try_from(byte), expected);
    }
    for stage_id in stages {
        let event = TraceEvent {
            detail: krisix::world::TraceDetail::AtomicCommit,
            tick: Tick(7),
            agent: AgentId(1),
            stage_id,
        };
        let digest = StageDigestEntry {
            step_index: event.tick.0,
            stage_id: event.stage_id,
            digest: [0; 32],
        };
        assert_eq!(digest.stage_id, stage_id);
    }
}

#[test]
fn a_fresh_slice_cannot_reset_the_request_expansion_cap() {
    let limits = PlannerLimits {
        max_depth: 2,
        max_frames: 4,
        max_facts: 4,
        max_expansions: 3,
        max_plan_steps: 8,
        max_undo_entries: 4,
    };
    assert_eq!(
        limits.check_expansion(2, 0),
        Err(PlanOutcome::BudgetExhausted)
    );
    assert_eq!(limits.check_expansion(2, 1), Ok(()));
    for remaining in [0, 1, u32::MAX] {
        assert_eq!(
            limits.check_expansion(3, remaining),
            Err(PlanOutcome::ExpansionLimitReached)
        );
    }
    assert_eq!(limits.check_expansion(0, 1), Ok(()));
}

#[test]
fn effect_ids_match_on_replay_and_change_with_corrected_edges() {
    let edge = |action, target, ordinal| {
        EffectId::from_edge(
            Tick(12),
            AgentId(7),
            ScopeId(3),
            ActionId(action),
            target,
            ordinal,
        )
    };
    let target = TargetKey::Entity(8);
    let original = edge(1, target, 0);
    assert_eq!(original, edge(1, target, 0));
    assert_ne!(original, edge(2, target, 0));
    assert_ne!(original, edge(1, TargetKey::Entity(9), 0));
    assert_ne!(edge(2, target, 0), edge(1, TargetKey::Entity(9), 0));
    for (tick, agent, scope) in [(13, 7, 3), (12, 8, 3), (12, 7, 4)] {
        assert_ne!(
            original,
            EffectId::from_edge(
                Tick(tick),
                AgentId(agent),
                ScopeId(scope),
                ActionId(1),
                target,
                0
            )
        );
    }
    assert_ne!(original, edge(1, target, 1));
    assert_ne!(original, edge(1, TargetKey::Slot(SlotId(8)), 0));
    let cell = CellKey {
        chunk_x: -1,
        chunk_y: 3,
        floor: 2,
        local_x: 4,
        local_y: 5,
    };
    let positioned = edge(1, TargetKey::positioned(cell, 9), 0);
    assert_ne!(positioned, edge(1, TargetKey::Entity(9), 0));
    assert_ne!(
        positioned,
        edge(1, TargetKey::positioned(CellKey { floor: 3, ..cell }, 9), 0)
    );
    assert_ne!(
        edge(1, TargetKey::Cell(cell), 0),
        edge(1, TargetKey::Cell(CellKey { floor: 3, ..cell }), 0)
    );
}
