use super::upgrade::axis;
use super::*;
use alloc::vec::Vec;
#[derive(Default)]
pub(super) struct Log(pub Vec<TraceEvent>);
impl TraceSink for Log {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, e: TraceEvent) {
        self.0.push(e);
    }
}

struct Pages(usize);
impl WorldView for Pages {
    fn read_input(
        &self,
        _: AgentId,
        t: TargetKey,
        _: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(if t == TargetKey::Slot(SlotId(33)) {
            NormalizedScore::ONE
        } else {
            NormalizedScore::try_new(0.25)?
        })
    }
    fn gather_candidates_into(
        &self,
        _: AgentId,
        _: ActionId,
        cursor: u32,
        out: &mut [TargetKey],
    ) -> Result<CandidatePage, KrisixError> {
        if self.0 == 0 {
            return Ok(CandidatePage {
                written: 0,
                next: Some(cursor + 1),
            });
        }
        if self.0 == usize::MAX {
            return Ok(CandidatePage {
                written: 1,
                next: Some(cursor),
            });
        }
        let written = (35 - cursor as usize).min(out.len()).min(self.0);
        for (i, v) in out[..written].iter_mut().enumerate() {
            let n = cursor + i as u32;
            *v = if n < 8 {
                TargetKey::Entity(n.into())
            } else {
                TargetKey::Slot(SlotId(n))
            };
        }
        let end = cursor + written as u32;
        Ok(CandidatePage {
            written,
            next: (end < 35).then_some(end),
        })
    }
}
#[test]
fn uneven_pages_match_every_available_width_and_explanation() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        keying: QuotaKeying::ByGroupAndSlot,
        capacity: 1,
    }];
    let actions = [ActionDef {
        targeted: true,
        considerations: IndexRange::new(0, 1),
        hysteresis_additive: UtilityValue::ONE,
        ..action(0, 0, 1, 0, Some(POOL))
    }];
    let axes = [axis(InputSource::TargetPaired(InputKey(0)))];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        considerations: &axes,
        scope_actions: &IDS[..1],
        quota_pools: &pools,
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 1);
    let plan = k.plan_tick(&EMPTY, Tick(0), 1, false).unwrap();
    let mut batch = k.alloc_batch_output(false);
    for width in [0, usize::MAX] {
        assert_eq!(
            k.run_batch(
                &plan,
                0..1,
                &Pages(width),
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch
            ),
            Err(KrisixError::InvalidInput)
        );
    }
    let mut reference = None;
    for width in [1, 3, 8, 13, 35] {
        for simd in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            for mode in [ScoringMode::Exhaustive, ScoringMode::Pruned] {
                k.run_batch(&plan, 0..1, &Pages(width), simd, mode, &mut batch)
                    .unwrap();
                let p = batch.proposals()[0];
                assert_eq!(p.target, TargetKey::Slot(SlotId(33)));
                assert_eq!(p, *reference.get_or_insert(p));
            }
        }
    }
    let before = k.canonical_digest();
    let why = k.explain_agent_scoring(AGENT, &Pages(5), Tick(0)).unwrap();
    assert_eq!(why.candidates.len(), 35);
    use DecisionDisposition::*;
    assert_eq!(why.candidates[0].disposition, FilteredByQuotaKey);
    assert_eq!(why.candidates[8].disposition, Outscored);
    assert_eq!(why.candidates[33].disposition, Selected);
    let c = why.considerations_for(&why.candidates[8])[0];
    assert!(c.evaluated);
    assert_eq!(
        (c.raw_input, c.normalized_t, c.curve_y),
        (Some(0.25), Some(0.25), Some(0.25))
    );
    let mut rows = [CandidateBreakdown::default(); 10];
    let mut cons = [ConsiderationBreakdown::default(); 9];
    let summary = k
        .explain_agent_scoring_into(
            AGENT,
            &Pages(7),
            Tick(0),
            ExplainBuffers {
                candidates: &mut rows,
                considerations: &mut cons,
            },
        )
        .unwrap();
    assert_eq!(
        (
            summary.candidate_count,
            summary.consideration_count,
            summary.truncated_candidates,
            summary.truncated_considerations
        ),
        (10, 9, 25, 26)
    );
    assert_eq!(rows[9].consideration_len, 0);
    assert!(!rows.iter().any(|c| c.disposition == Selected));
    assert_eq!(k.canonical_digest(), before);
    let prep = k.prepare_commit(&plan, &[batch]).unwrap();
    k.publish_commit(prep, &mut NoopTrace, None);
    let why = k.explain_agent_scoring(AGENT, &Pages(5), Tick(1)).unwrap();
    let winner = why.candidates[33];
    assert!(winner.is_incumbent);
    assert_eq!(winner.base_score, UtilityValue::ONE);
    assert_eq!(winner.final_utility.get(), 2.0);
}

#[test]
fn explains_cooldown_lock_probe_veto_pruning_and_no_candidates() {
    use DecisionDisposition::*;
    let _guard = DeterministicFpGuard::enter();
    let axes = [
        axis(InputSource::SpatialProbe {
            kind: ProbeKind(0),
            on_unavailable: UnavailableProbePolicy::RejectCandidate,
        }),
        axis(InputSource::SpatialProbe {
            kind: ProbeKind(0),
            on_unavailable: UnavailableProbePolicy::Fallback(NormalizedScore::ZERO),
        }),
    ];
    let actions = [
        ActionDef {
            min_commit_ticks: TickDelta(2),
            cooldown_ticks: TickDelta(3),
            ..action(0, 0, 5, 0, None)
        },
        ActionDef {
            weight: UtilityValue::try_new(0.5).unwrap(),
            ..action(1, 0, 1, 0, None)
        },
        ActionDef {
            targeted: true,
            ..action(2, 0, 1, 0, None)
        },
        ActionDef {
            considerations: IndexRange::new(0, 1),
            ..action(3, 0, 1, 0, None)
        },
        ActionDef {
            considerations: IndexRange::new(1, 1),
            ..action(4, 0, 1, 0, None)
        },
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 5),
        ..ROOT[0]
    }];
    let ids = actions.map(|a| a.id);
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &ids,
        considerations: &axes,
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    let reasons = |k: &Kernel<'_, '_>, t| {
        k.explain_agent_scoring(AGENT, &EMPTY, Tick(t))
            .unwrap()
            .candidates
            .into_iter()
            .map(|c| c.disposition)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        reasons(&k, 0),
        [
            Selected,
            ZeroAxisPruned,
            NoCandidates,
            ProbeUnavailable,
            ConsiderationVeto
        ]
    );
    tick(&mut k, 0, 1, &EMPTY);
    assert_eq!(reasons(&k, 1)[1], CommitLocked);
    k.push_invalidation(AgentInvalidation {
        agent: AGENT,
        channel: None,
    })
    .unwrap();
    tick(&mut k, 1, 0, &EMPTY);
    assert_eq!(reasons(&k, 2)[0], OnCooldown);
}
#[test]
fn tracing_is_canonical_across_reversed_workers_and_all_stage_digests() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        keying: QuotaKeying::Global,
        capacity: 1,
    }];
    let actions = [action(0, 0, 4, 1, Some(POOL)), action(1, 1, 2, 1, None)];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        actions: &actions,
        scope_actions: &IDS[..2],
        quota_pools: &pools,
        ..spec(&scopes, &[])
    })
    .unwrap();
    let run = |enabled: bool| {
        let mut k = kernel(&brain, 2);
        k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
        let mut entries = [StageDigestEntry {
            step_index: 0,
            stage_id: StageId::AtomicCommit,
            digest: [0; 32],
        }; 21];
        let mut db = StageDigestBuffer::new(&mut entries);
        let mut log = Log::default();
        let mut results = Vec::new();
        for t in 0..3 {
            if t == 2 {
                let key = k.committed_slots()[0].key;
                for _ in 0..2 {
                    k.push_feedback(ActionFeedback {
                        key,
                        status: TaskStatus::Success,
                    })
                    .unwrap();
                }
            }
            let plan = k.plan_tick(&EMPTY, Tick(t), 2, true).unwrap();
            let mut batches = [k.alloc_batch_output(enabled), k.alloc_batch_output(enabled)];
            for (i, batch) in batches.iter_mut().enumerate() {
                k.run_batch(
                    &plan,
                    plan.worker_range(i, 2),
                    &EMPTY,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    batch,
                )
                .unwrap();
            }
            if enabled {
                batches.reverse();
            }
            let prep = k.prepare_commit(&plan, &batches).unwrap();
            if t == 0 {
                let outcomes = k
                    .prepared_verdicts(&prep)
                    .unwrap()
                    .map(|v| v.outcome)
                    .collect::<Vec<_>>();
                use VerdictOutcome::*;
                assert_eq!(outcomes, [Accepted, DeniedLocal, DeniedQuota, Accepted]);
            }
            if t == 1 {
                assert_eq!(k.prepared_enters(&prep).unwrap().count(), 0);
            }
            for batch in &mut batches {
                batch.clear(false);
            }
            if enabled {
                k.publish_commit(prep, &mut log, Some(&mut db));
            } else {
                k.publish_commit(prep, &mut NoopTrace, Some(&mut db));
            }
            assert_eq!(db.as_slice().last().unwrap().digest, k.intent_digest());
            results.push((
                k.committed_slots().to_vec(),
                k.committed_events().to_vec(),
                k.canonical_digest(),
            ));
        }
        (results, entries, log.0)
    };
    let (off, a, _) = run(false);
    let (on, b, events) = run(true);
    assert_eq!(off, on);
    assert_eq!(a, b);
    assert!(events.is_sorted_by_key(|e| (e.tick, e.stage_id, e.agent)));
    use TraceDetail::*;
    let predicates: [fn(TraceDetail) -> bool; 10] = [
        |d| matches!(d, StaleFeedback { .. }),
        |d| matches!(d, MandatoryScheduled),
        |d| {
            matches!(
                d,
                MandatoryExit {
                    reason: ExitReason::Success,
                    ..
                }
            )
        },
        |d| matches!(d, ProposalWon { .. }),
        |d| matches!(d, LocalWinner { .. }),
        |d| {
            matches!(
                d,
                LocalBlocked {
                    conflict_mask: ResourceMask(1),
                    ..
                }
            )
        },
        |d| matches!(d, QuotaGranted { .. }),
        |d| matches!(d, QuotaDenied { waiting_age: 0, .. }),
        |d| matches!(d, QuotaRenewed { .. }),
        |d| matches!(d, AtomicCommit),
    ];
    for predicate in predicates {
        assert!(events.iter().any(|e| predicate(e.detail)));
    }
}
