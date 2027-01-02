//! Tight-capacity deterministic SplitMix64 stateful sequence fuzzer (`baryx`-style).
//!
//! Verifies mechanical conservation laws that never rely on a shared-origin reference oracle:
//! - Strict `IntentEvent::Enter` / `IntentEvent::Exit` lifecycle pairing (zero phantom exits,
//!   zero silent overwrites).
//! - Per-agent `ResourceMask` disjointness across all orthogonal channels.
//! - Global `QuotaPool` lease conservation (`live_leases == active bindings`,
//!   per-key occupancy `<= pool.capacity`, every lease owner is live).
//! - Post-freeze async input preservation across `plan_tick -> publish_commit`.
//! - Full teardown zero-leak (`despawn_agent` for all live agents -> 0 live agents, 0 leases).
//! - Rollback replay bit-exactness and cross-SIMD / multi-worker parity.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompareOp, CompletionMatch, InputSource, ResponseCurve,
        SlotValue, SlotWrite, SlotWriteOp, TransitionTrigger,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::{
        ActionId, AgentId, ChannelId, ExecutionId, InputKey, PhaseSlot, PoolId, SlotId, TargetKey,
    },
    intent::{
        ActionFeedback, FeedbackKey, IntentEvent, ResourceMask, TaskStatus,
        UnhandledCompletionPolicy,
    },
    pipeline::{Kernel, KernelConfig},
    quota::{ActionProposal, LeaseKey},
    scheduler::{AgentEvent, AgentInvalidation, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::{NoopTrace, TraceEvent, TraceSink},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder, BuiltBrain};
use krisix_oracle::adapter::{MapWorld, SplitMix64};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct CountingTrace(usize);
impl TraceSink for CountingTrace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, _event: TraceEvent) {
        self.0 += 1;
    }
}

fn build_tight_chaos_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(3, 2);
    let shared_pool = b.add_quota_pool("shared_tokens", 2, krisix::brain::QuotaKeying::Global);
    let cover_pool = b.add_quota_pool(
        "exclusive_cover",
        1,
        krisix::brain::QuotaKeying::ByTargetSlot,
    );
    let ts_cnt = b.add_transient_slot("t_cnt", SlotValue::Int(0));
    let ps_cnt = b.add_persistent_slot("p_cnt", SlotValue::Int(0));

    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let alert = b.add_scope("alert", Some(root), UnhandledCompletionPolicy::FailScope);

    // Action 0: Ch0, bit 0b001, targeted, exclusive cover quota (cap 1 per slot), cooldown 2.
    let a_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b001))
            .aggregation(Aggregation::CompensatedProduct)
            .hysteresis(
                UtilityValue::try_new(1.15).unwrap(),
                UtilityValue::try_new(0.05).unwrap(),
            )
            .min_commit(TickDelta(2))
            .cooldown(TickDelta(2))
            .max_duration(TickDelta(5))
            .quota(cover_pool, TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
    );
    // Action 1: Ch1, bit 0b010, untargeted, shared quota (cap 2), max_duration 4.
    let a_burst = b.add_action(
        "burst_fire",
        ActionDraft::new(ChannelId(1))
            .priority(8)
            .resources(ResourceMask(0b010))
            .cooldown(TickDelta(1))
            .max_duration(TickDelta(4))
            .quota(shared_pool, TickDelta(2))
            .delivery(ActionDeliveryPolicy::DeferredUntilSettlement)
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::smoothstep()),
    );
    // Action 2: Ch0, bit 0b011 (2-handed! preempts BOTH Ch0 and Ch1!), priority 12, shared quota.
    let a_heavy = b.add_action(
        "heavy_breach",
        ActionDraft::new(ChannelId(0))
            .priority(12)
            .resources(ResourceMask(0b011))
            .cooldown(TickDelta(2))
            .max_duration(TickDelta(3))
            .quota(shared_pool, TickDelta(2))
            .consideration(
                InputSource::Agent(InputKey(2)),
                ResponseCurve::polynomial(2),
            ),
    );
    // Action 3: Ch2, bit 0b100, untargeted, no quota, continuous.
    let a_scan = b.add_action(
        "scan",
        ActionDraft::new(ChannelId(2))
            .priority(4)
            .resources(ResourceMask(0b100))
            .consideration(InputSource::Agent(InputKey(3)), ResponseCurve::identity()),
    );
    // Action 4: Ch1, bit 0b110 (overlaps Ch1 + Ch2!), priority 11, dual reservation.
    let enemy = b.add_quota_pool("enemy", 1, krisix::brain::QuotaKeying::ByTarget);
    let vantage = b.add_quota_pool("vantage", 1, krisix::brain::QuotaKeying::ByVantageCell);
    let a_overwatch = b.add_action(
        "overwatch",
        ActionDraft::new(ChannelId(1))
            .targeted(true)
            .priority(11)
            .quota_pools(enemy, vantage, TickDelta(3))
            .resources(ResourceMask(0b110))
            .min_commit(TickDelta(1))
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::linear(NormalizedScore::try_new(0.1).unwrap(), NormalizedScore::ONE),
            ),
    );

    for act in [a_cover, a_burst, a_heavy, a_scan, a_overwatch] {
        b.scope_action(root, act);
        b.scope_action(alert, act);
    }

    b.add_transition(
        root,
        alert,
        1,
        10,
        TransitionTrigger::OnEvent(1),
        &[
            SlotWrite {
                key: krisix::brain::SlotKey::Transient(ts_cnt.0),
                op: SlotWriteOp::AddInt(1),
            },
            SlotWrite {
                key: krisix::brain::SlotKey::Persistent(ps_cnt.0),
                op: SlotWriteOp::AddInt(1),
            },
        ],
    );
    b.add_transition(
        alert,
        alert,
        1,
        5,
        TransitionTrigger::OnEvent(2), // self-transition resets transient slot, keeps persistent
        &[SlotWrite {
            key: krisix::brain::SlotKey::Persistent(ps_cnt.0),
            op: SlotWriteOp::AddInt(1),
        }],
    );
    b.add_transition(
        alert,
        root,
        2,
        10,
        TransitionTrigger::OnCompletion {
            channel: ChannelId(0),
            action: None,
            status: CompletionMatch::AnyTerminal,
        },
        &[],
    );
    b.add_transition(
        root,
        alert,
        0,
        1,
        TransitionTrigger::OnInputThreshold {
            input: InputKey(2),
            op: CompareOp::Ge,
            threshold: NormalizedScore::try_new(0.95).unwrap(),
        },
        &[],
    );

    b.build().unwrap()
}

/// Mechanical conservation-law checker invoked after every single fuzz step.
#[track_caller]
fn assert_kernel_invariants(
    kernel: &Kernel<'_, '_>,
    live_expected: &BTreeSet<AgentId>,
    shadow_active: &BTreeMap<(AgentId, ChannelId), ExecutionId>,
    context: &str,
) {
    let brain = kernel.brain();
    let live_ids: BTreeSet<AgentId> = kernel.live_agent_ids().collect();
    assert_eq!(
        kernel.live_agents(),
        live_expected.len(),
        "live_agents count mismatch ({context})"
    );
    assert_eq!(
        &live_ids, live_expected,
        "live_agent_ids set mismatch ({context})"
    );

    // 1. Per-agent resource-mask disjointness + active execution extraction.
    let mut actual_active: BTreeMap<(AgentId, ChannelId), ExecutionId> = BTreeMap::new();
    let mut expected_leases = 0usize;
    let mut expected_per_key: BTreeMap<LeaseKey, u32> = BTreeMap::new();

    for &aid in &live_ids {
        let mut combined_mask = ResourceMask::NONE;
        for ch_idx in 0..brain.num_channels() {
            let ch = ChannelId(ch_idx);
            if let Some(exec) = kernel.active_execution(aid, ch) {
                let def = &brain.actions()[usize::from(exec.action.0)];
                assert_eq!(
                    def.channel, ch,
                    "active execution channel mismatch for {aid:?} ({context})"
                );
                assert_eq!(
                    combined_mask.0 & def.resources.0,
                    0,
                    "RESOURCE MASK OVERLAP for {aid:?} on {ch:?}: combined={combined_mask:?} new={:?} ({context})",
                    def.resources
                );
                combined_mask |= def.resources;
                actual_active.insert((aid, ch), exec.execution_id);

                assert!(
                    exec.lease_ids[def.quota_bindings.len()..]
                        .iter()
                        .all(|&id| id == 0)
                );
                for (j, pool) in def.quota_bindings.iter().enumerate() {
                    expected_leases += 1;
                    use krisix::brain::QuotaKeying;
                    let target =
                        match (brain.quota_pools()[usize::from(pool.0)].keying, exec.target) {
                            (QuotaKeying::ByTargetSlot, t @ TargetKey::Slot(_)) => t,
                            (QuotaKeying::Global, _) => TargetKey::None,
                            (QuotaKeying::ByTarget, TargetKey::Positioned { entity, .. }) => {
                                TargetKey::Entity(entity)
                            }
                            (QuotaKeying::ByVantageCell, t @ TargetKey::Positioned { .. }) => {
                                TargetKey::Cell(t.cell().unwrap())
                            }
                            other => panic!("unexpected binding {other:?} ({context})"),
                        };
                    let key = LeaseKey {
                        pool,
                        group: None,
                        target,
                    };
                    assert_ne!(exec.lease_ids[j], 0);
                    let lease = kernel.lease_by_id(exec.lease_ids[j]).unwrap();
                    assert_eq!(lease.key, key);
                    assert_eq!(lease.owner, exec.feedback_key(aid, ch));
                    *expected_per_key.entry(key).or_insert(0) += 1;
                }
            }
        }
    }

    // 2. Shadow Enter/Exit pairing MUST match live active executions 1-to-1!
    assert_eq!(
        &actual_active, shadow_active,
        "Enter/Exit event pairing drift vs active_execution ({context})"
    );

    // 3. Committed slots MUST match actual active executions 1-to-1!
    let mut slots_map: BTreeMap<(AgentId, ChannelId), ExecutionId> = BTreeMap::new();
    for slot in kernel.committed_slots() {
        let prev = slots_map.insert((slot.key.agent, slot.key.channel), slot.key.execution);
        assert!(
            prev.is_none(),
            "duplicate committed_slot for {:?} ({context})",
            slot.key
        );
    }
    assert_eq!(
        slots_map, actual_active,
        "committed_slots != active_execution ({context})"
    );

    // 4. Global QuotaPool lease conservation & capacity bounds!
    let leases: Vec<_> = kernel.active_leases().collect();
    assert_eq!(
        leases.len(),
        kernel.live_leases(),
        "active_leases().len() != live_leases() ({context})"
    );
    assert_eq!(
        leases.len(),
        expected_leases,
        "LEASE LEAK/ORPHAN: live_leases={} != active bindings={} ({context})",
        leases.len(),
        expected_leases
    );
    let mut lease_counts: BTreeMap<LeaseKey, u32> = BTreeMap::new();
    for lease in &leases {
        assert!(
            live_ids.contains(&lease.owner.agent),
            "lease owned by non-live agent {:?} ({context})",
            lease.owner
        );
        let c = lease_counts.entry(lease.key).or_insert(0);
        *c += 1;
        let cap = brain.quota_pools()[usize::from(lease.key.pool.0)].capacity;
        assert!(
            *c <= cap,
            "QUOTA CAPACITY EXCEEDED for {:?}: {c} > {cap} ({context})",
            lease.key
        );
        assert_eq!(
            kernel.active_lease_count(lease.key),
            expected_per_key.get(&lease.key).copied().unwrap_or(0),
            "active_lease_count mismatch for {:?} ({context})",
            lease.key
        );
    }
    assert_eq!(
        lease_counts, expected_per_key,
        "lease key distribution != active executions ({context})"
    );
}

#[track_caller]
fn apply_committed_events_to_shadow(
    kernel: &Kernel<'_, '_>,
    shadow_active: &mut BTreeMap<(AgentId, ChannelId), ExecutionId>,
    context: &str,
) {
    for ev in kernel.committed_events() {
        match *ev {
            IntentEvent::Exit(key, _reason) => {
                let removed = shadow_active.remove(&(key.agent, key.channel));
                assert_eq!(
                    removed,
                    Some(key.execution),
                    "PHANTOM OR MISMATCHED EXIT event {key:?}, shadow had {removed:?} ({context})"
                );
            }
            IntentEvent::Enter(slot, _delivery) => {
                let prev =
                    shadow_active.insert((slot.key.agent, slot.key.channel), slot.key.execution);
                assert_eq!(
                    prev, None,
                    "SILENT OVERWRITE ON ENTER without prior Exit for {:?}: prev={prev:?} ({context})",
                    slot.key
                );
            }
        }
    }
}

fn populate_world(rng: &mut SplitMix64, world: &mut MapWorld, agents: &[AgentId]) {
    let slots = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let positions = [(1, 10), (1, 20), (2, 10)].map(|(x, id)| {
        TargetKey::positioned(
            krisix::identity::CellKey {
                chunk_x: 0,
                chunk_y: 0,
                local_x: x,
                local_y: 0,
                floor: 0,
            },
            id,
        )
    });
    for &aid in agents {
        world.set_candidates(aid, ActionId(0), &slots);
        world.set_candidates(aid, ActionId(4), &positions);
        for k in 0..4u16 {
            let v = if rng.next_u64() % 5 == 0 {
                0.0
            } else {
                rng.next_score()
            };
            world.set_input(aid, TargetKey::None, InputKey(k), v);
            for &sl in slots.iter().chain(&positions) {
                let tv = if rng.next_u64() % 5 == 0 {
                    0.0
                } else {
                    rng.next_score()
                };
                world.set_input(aid, sl, InputKey(k), tv);
            }
        }
    }
}

#[derive(Default)]
struct TickInputs {
    spawn: Option<(AgentId, PhaseSlot)>,
    despawn: Option<AgentId>,
    sleep: Vec<(AgentId, bool)>,
    events: Vec<AgentEvent>,
    invalidations: Vec<AgentInvalidation>,
    feedback: Vec<ActionFeedback>,
    proposals: Vec<ActionProposal>,
    world: MapWorld,
    budget: u32,
    post_freeze: Option<AgentEvent>,
}

impl TickInputs {
    fn run(
        &self,
        tick: Tick,
        k: &mut Kernel<'_, '_>,
        batch: &mut krisix::pipeline::BatchOutput<'_>,
        trace: &mut CountingTrace,
        live: &mut BTreeSet<AgentId>,
        shadow: &mut BTreeMap<(AgentId, ChannelId), ExecutionId>,
    ) -> ([u8; 32], Vec<IntentEvent>, bool) {
        if let Some((id, phase)) = self.spawn {
            k.spawn_agent(id, phase).unwrap();
            assert!(live.insert(id));
        }
        if let Some(id) = self.despawn {
            k.despawn_agent(id).unwrap();
            assert!(live.remove(&id));
            shadow.retain(|&(a, _), _| a != id);
        }
        for &(id, sleep) in &self.sleep {
            k.set_agent_sleep(id, sleep).unwrap();
        }
        for &ev in &self.events {
            k.push_event(ev).unwrap();
        }
        for &inv in &self.invalidations {
            k.push_invalidation(inv).unwrap();
        }
        for &fb in &self.feedback {
            k.push_feedback(fb).unwrap();
        }
        for &prop in &self.proposals {
            k.push_external_proposal(prop).unwrap();
        }
        let before = k.canonical_digest();
        let plan = match k.plan_tick(&self.world, tick, self.budget, false) {
            Ok(p) => p,
            Err(KrisixError::MandatoryOverload) => {
                assert_eq!(before, k.canonical_digest());
                return (before, k.committed_events().to_vec(), false);
            }
            Err(e) => panic!("unexpected plan_tick error {e:?} at {tick:?}"),
        };
        if let Some(event) = self.post_freeze {
            k.push_event(event).unwrap();
        }
        batch.clear(true);
        k.run_batch(
            &plan,
            plan.worker_range(0, 1),
            &self.world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            batch,
        )
        .unwrap();
        let batches = core::slice::from_ref(batch);
        let prepared = k.prepare_commit(&plan, batches).unwrap();
        k.publish_commit(prepared, trace, None);
        assert_eq!(
            k.pending_events_len(),
            usize::from(self.post_freeze.is_some())
        );
        apply_committed_events_to_shadow(k, shadow, &format!("tick={tick:?}"));
        (k.canonical_digest(), k.committed_events().to_vec(), true)
    }
}

#[test]
fn stateful_tight_capacity_sequence_fuzz_with_invariants_and_full_teardown() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_tight_chaos_brain();
    let mut cfg = KernelConfig::for_brain(&built.brain, 5, 3); // Brutally tight: 5 agents, 3 total leases!
    cfg.mandatory = MandatoryLimits {
        max_feedback: 16,
        max_events_and_invalidations: 16,
        max_due_deadlines: 16,
        max_expiring_leases: 16,
        max_extension_mandatory: 8,
    };
    cfg.max_external_proposals = 16;

    for seed in 1..=40u64 {
        let mut rng = SplitMix64::new(0x57A7_E000 ^ seed.wrapping_mul(0x9E37_79B9));
        let mut k = Kernel::new_owned(&built.brain, cfg).unwrap();
        let mut batch = k.alloc_batch_output(true);
        let mut trace = CountingTrace(0);

        let mut live: BTreeSet<AgentId> = BTreeSet::new();
        let mut shadow_active: BTreeMap<(AgentId, ChannelId), ExecutionId> = BTreeMap::new();
        let mut next_agent_num = 1u64;
        let mut anchor = k.alloc_snapshot();
        let mut anchor_live = BTreeSet::new();
        let mut anchor_shadow = BTreeMap::new();
        let mut history = Vec::new();
        const ANCHOR: u64 = 15;
        const REWIND: u64 = 22;
        for t in 0..=45u64 {
            if t == ANCHOR {
                k.capture_with_digest(&mut anchor).unwrap();
                anchor_live.clone_from(&live);
                anchor_shadow.clone_from(&shadow_active);
            }
            let mut inputs = TickInputs::default();
            let mut projected = live.clone();
            // Random spawn/despawn churn (keeps compaction & ABA reuse hot).
            if projected.len() < 5 && (projected.len() < 2 || rng.next_u64() % 3 == 0) {
                let aid = AgentId(next_agent_num);
                next_agent_num += 1;
                inputs.spawn = Some((aid, PhaseSlot((rng.next_u64() % 4) as u32)));
                projected.insert(aid);
            }
            if projected.len() > 2 && rng.next_u64() % 4 == 0 {
                let idx = rng.next_usize(projected.len());
                let victim = *projected.iter().nth(idx).unwrap();
                inputs.despawn = Some(victim);
                projected.remove(&victim);
            }

            let live_vec: Vec<AgentId> = projected.iter().copied().collect();
            populate_world(&mut rng, &mut inputs.world, &live_vec);

            // Random sleep/wake toggles.
            for &aid in &live_vec {
                if rng.next_u64() % 5 == 0 {
                    let sleep = rng.next_u64() % 2 == 0;
                    inputs.sleep.push((aid, sleep));
                }
            }

            // Random events, invalidations, valid & stale feedbacks, external proposals.
            for &aid in &live_vec {
                if rng.next_u64() % 4 == 0 {
                    inputs.events.push(AgentEvent {
                        agent: aid,
                        event_code: 1 + (rng.next_u64() % 2) as u32,
                    });
                }
                if rng.next_u64() % 5 == 0 {
                    inputs.invalidations.push(AgentInvalidation {
                        agent: aid,
                        channel: Some(ChannelId((rng.next_u64() % 3) as u8)),
                    });
                }
                // Valid feedback for an active execution OR stale feedback for a dead execution.
                for ch_idx in 0..3u8 {
                    if let Some(exec) = k.active_execution(aid, ChannelId(ch_idx)) {
                        if rng.next_u64() % 5 == 0 {
                            let (_, act_id) = k.agent_scope(aid).unwrap();
                            let status = match rng.next_u64() % 3 {
                                0 => TaskStatus::Running,
                                1 => TaskStatus::Success,
                                _ => TaskStatus::Failure,
                            };
                            inputs.feedback.push(ActionFeedback {
                                key: FeedbackKey {
                                    agent: aid,
                                    activation: act_id,
                                    channel: ChannelId(ch_idx),
                                    execution: exec.execution_id,
                                },
                                status,
                            });
                        }
                    } else if rng.next_u64() % 9 == 0 {
                        // Stale feedback targeting an inactive execution must be ignored cleanly.
                        inputs.feedback.push(ActionFeedback {
                            key: FeedbackKey {
                                agent: aid,
                                activation: krisix::identity::ActivationId(999),
                                channel: ChannelId(ch_idx),
                                execution: ExecutionId(999_999),
                            },
                            status: TaskStatus::Success,
                        });
                    }
                }
                // External proposal competing with IAUS (including 2-handed & cover slot).
                if rng.next_u64() % 4 == 0 {
                    let pick = rng.next_u64() % 3;
                    let prop = match pick {
                        0 => ActionProposal {
                            agent: aid,
                            channel: ChannelId(0),
                            action: ActionId(0),
                            target: TargetKey::Slot(SlotId(1 + (rng.next_u64() % 2) as u32)),
                            priority: 10,
                            resources: ResourceMask(0b001),
                            utility: UtilityValue::try_new(0.85).unwrap(),
                            quota_bindings: krisix::quota::QuotaBindings::from_single(Some(
                                PoolId(1),
                            )),
                            quota_lease_ticks: TickDelta(3),
                            is_incumbent: false,
                        },
                        1 => ActionProposal {
                            agent: aid,
                            channel: ChannelId(0),
                            action: ActionId(2),
                            target: TargetKey::None,
                            priority: 12,
                            resources: ResourceMask(0b011),
                            utility: UtilityValue::try_new(0.92).unwrap(),
                            quota_bindings: krisix::quota::QuotaBindings::from_single(Some(
                                PoolId(0),
                            )),
                            quota_lease_ticks: TickDelta(2),
                            is_incumbent: false,
                        },
                        _ => ActionProposal {
                            agent: aid,
                            channel: ChannelId(1),
                            action: ActionId(1),
                            target: TargetKey::None,
                            priority: 8,
                            resources: ResourceMask(0b010),
                            utility: UtilityValue::try_new(0.75).unwrap(),
                            quota_bindings: krisix::quota::QuotaBindings::from_single(Some(
                                PoolId(0),
                            )),
                            quota_lease_ticks: TickDelta(2),
                            is_incumbent: false,
                        },
                    };
                    inputs.proposals.push(prop);
                }
            }

            inputs.budget = if rng.next_u64() % 5 == 0 { 0 } else { 5 };
            if let Some(&agent) = live_vec.first()
                && rng.next_u64() % 3 == 0
            {
                inputs.post_freeze = Some(AgentEvent {
                    agent,
                    event_code: 99,
                });
            }
            let ctx = format!("seed={seed} tick={t}");
            let result = inputs.run(
                Tick(t),
                &mut k,
                &mut batch,
                &mut trace,
                &mut live,
                &mut shadow_active,
            );
            assert_kernel_invariants(&k, &live, &shadow_active, &ctx);
            if (ANCHOR..=REWIND).contains(&t) {
                history.push((t, inputs, result));
            }
            if t == REWIND {
                k.restore(&anchor).unwrap();
                assert_eq!(Some(k.canonical_digest()), anchor.canonical_digest());
                live.clone_from(&anchor_live);
                shadow_active.clone_from(&anchor_shadow);
                assert_kernel_invariants(&k, &live, &shadow_active, &ctx);
                assert_eq!(history.len() as u64, REWIND - ANCHOR + 1);
                for (tick, inputs, expected) in &history {
                    let replay = inputs.run(
                        Tick(*tick),
                        &mut k,
                        &mut batch,
                        &mut trace,
                        &mut live,
                        &mut shadow_active,
                    );
                    assert_eq!(&replay, expected, "seed={seed} replay tick={tick}");
                    assert_kernel_invariants(&k, &live, &shadow_active, &ctx);
                }
            }
        }

        // Full teardown zero-leak verification!
        let remaining: Vec<AgentId> = live.iter().copied().collect();
        for aid in remaining {
            k.despawn_agent(aid).unwrap();
            live.remove(&aid);
            shadow_active.retain(|&(a, _), _| a != aid);
        }
        assert_eq!(k.live_agents(), 0, "seed={seed}: live_agents leaked");
        assert_eq!(k.live_leases(), 0, "seed={seed}: live_leases leaked");
        assert_eq!(
            k.active_leases().len(),
            0,
            "seed={seed}: active_leases leaked"
        );
    }
}

#[test]
fn stateful_fuzz_cross_simd_and_worker_parity() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_tight_chaos_brain();
    let cfg = KernelConfig::for_brain(&built.brain, 8, 4);

    let run_trajectory =
        |seed: u64, simd: SimdMode, workers: usize, reverse: bool| -> Vec<[u8; 32]> {
            let mut rng = SplitMix64::new(0xC055_0000 ^ seed);
            let mut k = Kernel::new_owned(&built.brain, cfg).unwrap();
            let mut live: Vec<AgentId> = Vec::new();
            for id in 1..=6u64 {
                k.spawn_agent(AgentId(id), PhaseSlot((id % 3) as u32))
                    .unwrap();
                live.push(AgentId(id));
            }
            let mut batches: Vec<_> = (0..workers).map(|_| k.alloc_batch_output(false)).collect();
            let mut trace = NoopTrace;
            let mut world = MapWorld::default();
            let mut digests = Vec::with_capacity(20);

            for t in 0..20u64 {
                populate_world(&mut rng, &mut world, &live);
                let plan = k.plan_tick(&world, Tick(t), 8, false).unwrap();
                for (wi, b) in batches.iter_mut().enumerate() {
                    b.clear(false);
                    k.run_batch(
                        &plan,
                        plan.worker_range(wi, workers),
                        &world,
                        simd,
                        ScoringMode::Pruned,
                        b,
                    )
                    .unwrap();
                }
                if reverse {
                    batches.reverse();
                }
                let pk = k.prepare_commit(&plan, &batches).unwrap();
                let _ = k.publish_commit(pk, &mut trace, None);
                digests.push(k.canonical_digest());
            }
            digests
        };

    for seed in 1..=8u64 {
        let base = run_trajectory(seed, SimdMode::Scalar4, 1, false);
        assert_eq!(
            run_trajectory(seed, SimdMode::Wide4, 3, true),
            base,
            "seed={seed} Wide4 3-worker reversed diverged from Scalar4 1-worker"
        );
        assert_eq!(
            run_trajectory(seed, SimdMode::Auto, 7, true),
            base,
            "seed={seed} Auto 7-worker reversed diverged from Scalar4 1-worker"
        );
    }
}
