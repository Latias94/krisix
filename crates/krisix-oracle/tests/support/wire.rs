//! Shared authoring fixtures and required-section codecs for the wire and parity suites.
#![forbid(unsafe_code)]

use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompareOp, InputSource, ResponseCurve, SlotValue,
        TransitionTrigger, UnavailableProbePolicy,
    },
    error::KrisixError,
    identity::{ActionId, AgentId, ChannelId, InputKey, ProbeKind, SlotId, TargetKey},
    intent::{ResourceMask, UnhandledCompletionPolicy},
    score::{NormalizedScore, UtilityValue},
    snapshot::KrisixSnapshot,
    tick::TickDelta,
    wire::{EnvelopeView, SectionFlags, SectionKind, SectionWriter, WireLimits},
    wire_codec::{
        CORE_SCHEMA_VERSION, core_delta_len, encode_core_delta, encode_snapshot_payload,
        snapshot_payload_len,
    },
    world::{Candidate, CandidateBatch, WorldView},
};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder, ScopeHandle},
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_htn::{
    EffectType, FactValue, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp},
    wire_section::HTN_SCHEMA_VERSION,
};
use krisix_spatial::{
    grid::{ChunkedGridField, GridSnapshot},
    wire_section::{
        SPATIAL_SCHEMA_VERSION, encode_grid_checkpoint, encode_grid_delta, grid_checkpoint_len,
        grid_delta_len,
    },
};

pub struct StaticWorld;
impl WorldView for StaticWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let base = ((agent.0.wrapping_mul(17) ^ u64::from(input.0).wrapping_mul(31)) % 70 + 20)
            as f32
            / 100.0;
        let bonus = match target {
            TargetKey::Slot(SlotId(s)) => (s % 4) as f32 * 0.05,
            TargetKey::Entity(e) => (e % 3) as f32 * 0.03,
            _ => 0.0,
        };
        let s = base + bonus;
        NormalizedScore::try_new(if s > 1.0 { 1.0 } else { s })
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 3] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(3)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

pub fn rich_core_builder() -> (BrainBuilder, ScopeHandle, ScopeHandle) {
    let mut b = BrainBuilder::new(2, 1);
    let cover_pool = b.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let tr = b.add_transient_slot("staged_flag", SlotValue::Bool(false));
    let _pe = b.add_persistent_slot("kills", SlotValue::Int(0));
    let lut = b
        .add_monotonic_lut(&[
            NormalizedScore::try_new(0.1).unwrap(),
            NormalizedScore::try_new(0.4).unwrap(),
            NormalizedScore::try_new(0.9).unwrap(),
        ])
        .unwrap();
    let s_idle = b.add_scope("idle", None, UnhandledCompletionPolicy::Stay);
    let s_combat = b.add_scope("combat", Some(s_idle), UnhandledCompletionPolicy::FailScope);

    let act_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .aggregation(Aggregation::CompensatedProduct)
            .weight(UtilityValue::try_new(1.5).unwrap())
            .quota(cover_pool, TickDelta(4))
            .max_duration(TickDelta(6))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::RationalSigmoid {
                    k: 4.0,
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::SpatialProbe {
                    kind: ProbeKind(2),
                    on_unavailable: UnavailableProbePolicy::Fallback(
                        NormalizedScore::try_new(0.6).unwrap(),
                    ),
                },
                lut.as_curve(),
            ),
    );
    let act_watch = b.add_action(
        "overwatch",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .aggregation(Aggregation::Minimum)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Polynomial {
                    exponent: 3,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::Agent(InputKey(2)),
                ResponseCurve::Step {
                    threshold: NormalizedScore::try_new(0.25).unwrap(),
                    below: NormalizedScore::try_new(0.2).unwrap(),
                    above: NormalizedScore::try_new(0.95).unwrap(),
                },
            ),
    );
    b.scope_action(s_idle, act_cover);
    b.scope_action(s_idle, act_watch);
    b.scope_action(s_combat, act_cover);
    b.scope_action(s_combat, act_watch);
    b.add_transition(
        s_idle,
        s_combat,
        1,
        10,
        TransitionTrigger::OnInputThreshold {
            input: InputKey(0),
            op: CompareOp::Ge,
            threshold: NormalizedScore::try_new(0.5).unwrap(),
        },
        &[krisix::brain::SlotWrite {
            key: krisix::brain::SlotKey::Transient(tr.0),
            op: krisix::brain::SlotWriteOp::Set(SlotValue::Bool(true)),
        }],
    );
    (b, s_idle, s_combat)
}

pub fn build_rich_htn_domain() -> krisix_cook::htn_builder::BuiltHtnDomain {
    let mut hb = HtnDomainBuilder::new();
    let f_alert = hb.add_bool_fact("alert", false);
    let f_ammo = hb.add_int_fact("ammo", 3);
    let f_hp = hb.add_score_fact("hp", NormalizedScore::try_new(0.85).unwrap());
    let f_target = hb.add_target_fact("target", TargetKey::Slot(SlotId(2)));

    let root = hb.add_compound("root");
    let sub = hb.add_compound("sub_engage");
    let p_cover = hb.add_primitive(
        "move_cover",
        PrimitiveDraft::new(ActionId(0))
            .target_fact(f_target)
            .precond(FactCondition::ScoreGte {
                key: f_hp.0,
                min: NormalizedScore::try_new(0.2).unwrap(),
            })
            .exec_cond(FactCondition::Eq {
                key: f_alert.0,
                value: FactValue::Bool(false),
            })
            .effect(FactEffect {
                key: f_ammo.0,
                op: FactEffectOp::AddInt(-1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    let p_pause = hb.add_pause_plan("recon_pause");
    let p_watch = hb.add_primitive(
        "watch",
        PrimitiveDraft::new(ActionId(1))
            .precond(FactCondition::IntGte {
                key: f_ammo.0,
                min: 1,
            })
            .effect(FactEffect {
                key: f_alert.0,
                op: FactEffectOp::Set(FactValue::Bool(true)),
                effect_type: EffectType::PlanOnly,
            }),
    );
    hb.add_method(root, [], [p_cover, p_pause, sub]).unwrap();
    hb.add_method(sub, [], [p_watch]).unwrap();
    hb.build().unwrap()
}

pub const LIMITS: PlannerLimits = PlannerLimits {
    max_depth: 6,
    max_frames: 16,
    max_facts: 8,
    max_expansions: 128,
    max_plan_steps: 8,
    max_undo_entries: 16,
};

pub fn core_grid_payloads(
    core: &KrisixSnapshot<'_>,
    grid: &ChunkedGridField<'_>,
    base: Option<(&KrisixSnapshot<'_>, &GridSnapshot<'_>)>,
) -> (Vec<u8>, Vec<u8>) {
    if let Some((old_core, old_grid)) = base {
        let mut c = vec![0; core_delta_len(old_core, core).unwrap()];
        let mut g = vec![0; grid_delta_len(old_grid, grid).unwrap()];
        assert_eq!(encode_core_delta(old_core, core, &mut c), Ok(c.len()));
        assert_eq!(encode_grid_delta(old_grid, grid, &mut g), Ok(g.len()));
        (c, g)
    } else {
        let mut c = vec![0; snapshot_payload_len(core).unwrap()];
        let mut g = vec![0; grid_checkpoint_len(grid).unwrap()];
        assert_eq!(encode_snapshot_payload(core, &mut c), Ok(c.len()));
        assert_eq!(encode_grid_checkpoint(grid, &mut g), Ok(g.len()));
        (c, g)
    }
}

fn schema(kind: SectionKind) -> Option<u16> {
    match kind {
        SectionKind::CORE => Some(CORE_SCHEMA_VERSION),
        SectionKind::SPATIAL_GRID
        | SectionKind::SPATIAL_GRAPH
        | SectionKind::SPATIAL_EQS
        | SectionKind::SPATIAL_FLOW_FIELD => Some(SPATIAL_SCHEMA_VERSION),
        SectionKind::HTN_PLANNER_SET => Some(HTN_SCHEMA_VERSION),
        SectionKind::CROWD_STATE => Some(krisix_crowd::CROWD_SCHEMA_VERSION),
        _ => None,
    }
}

pub fn envelope(magic: [u8; 8], sections: &[(SectionKind, &[u8])]) -> Vec<u8> {
    let count = sections.len() as u32;
    let len = sections.iter().map(|(_, bytes)| bytes.len()).sum();
    let mut bytes = vec![0; SectionWriter::envelope_len(count, len).unwrap()];
    let mut writer = SectionWriter::new(&mut bytes, magic, count).unwrap();
    for &(kind, payload) in sections {
        writer
            .push(kind, schema(kind).unwrap(), SectionFlags::REQUIRED, payload)
            .unwrap();
    }
    assert_eq!(writer.finish().unwrap().len(), bytes.len());
    bytes
}

pub fn parse(bytes: &[u8], magic: [u8; 8], count: u32) -> EnvelopeView<'_> {
    let view = EnvelopeView::parse_with_support(bytes, &WireLimits::default(), |k, v| {
        schema(k) == Some(v)
    })
    .unwrap();
    assert_eq!(view.header().magic, magic);
    assert_eq!(view.header().section_count, count);
    assert!(
        view.entries()
            .all(|entry| entry.flags == SectionFlags::REQUIRED)
    );
    view
}
