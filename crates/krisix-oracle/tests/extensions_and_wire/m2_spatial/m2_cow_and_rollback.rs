#![forbid(unsafe_code)]

use super::*;

#[test]
fn joint_core_plus_spatial_transaction_failure_injection_and_rollback_chaos() {
    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(1, 1);
    let pool = builder.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = builder.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(pool, TickDelta(4))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    builder.scope_action(root, act);
    let built = builder.build().unwrap();
    let action_def = &built.brain.actions()[0];

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(8, 16)).unwrap();
    for i in 1..=6u64 {
        kernel.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }

    let gcfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(64),
        max_portals: 2,
        tile_pool_pages: 160,
    };
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut eqs = EqsPool::new_owned(8, 2).unwrap();

    let mut k_snaps: Vec<_> = (0..16).map(|_| kernel.alloc_snapshot()).collect();
    let mut g_snaps: Vec<_> = (0..16).map(|_| grid.alloc_snapshot()).collect();
    let mut e_snaps: Vec<_> = (0..16).map(|_| eqs.alloc_snapshot()).collect();
    let mut digests: Vec<([u8; 32], [u8; 32], [u8; 32])> = vec![([0; 32], [0; 32], [0; 32]); 16];

    let mut batches = [BatchOutput::new_owned(32, 32, false)];
    let mut trace = NoopTrace;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 8];
    let cover_targets = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];

    grid.set_cell(0, cell(0, 0, 0, 1, 1), UtilityValue::try_new(5.0).unwrap())
        .unwrap();
    kernel.capture_with_digest(&mut k_snaps[0]).unwrap();
    grid.capture(&mut g_snaps[0]).unwrap();
    eqs.capture(&mut e_snaps[0]).unwrap();
    let snap_d = (
        kernel.canonical_digest(),
        grid.canonical_digest(),
        eqs.canonical_digest(),
    );

    grid.set_cell(0, cell(1, 1, 0, 2, 2), UtilityValue::try_new(9.0).unwrap())
        .unwrap();
    let _ = grid.step_slice(Tick(0), 100, SimdMode::Auto).unwrap();
    let _ = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                timeout: TickDelta(4),
            },
            grid.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let live_d = (
        kernel.canonical_digest(),
        grid.canonical_digest(),
        eqs.canonical_digest(),
    );
    assert_ne!(live_d, snap_d);

    let mut other_cfg = gcfg;
    other_cfg.decay = 0.25;
    let mut other_grid = ChunkedGridField::new_owned(other_cfg).unwrap();
    let mut bad_g = other_grid.alloc_snapshot();
    other_grid.capture(&mut bad_g).unwrap();
    let joint_res = (|| -> Result<(), &'static str> {
        let pk = kernel.prepare_restore(&k_snaps[0]).map_err(|_| "core")?;
        let pg = grid.prepare_restore(&bad_g).map_err(|_| "grid")?;
        let pe = eqs.prepare_restore(&e_snaps[0]).map_err(|_| "eqs")?;
        kernel.publish_restore(pk);
        grid.publish_restore(pg);
        eqs.publish_restore(pe);
        Ok(())
    })();
    assert_eq!(joint_res, Err("grid"));
    assert_eq!(
        (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest()
        ),
        live_d,
    );
    assert_eq!(grid.recycle(&mut bad_g), Err(SpatialError::InvalidField));
    other_grid.recycle(&mut bad_g).unwrap();

    let pk = kernel.prepare_restore(&k_snaps[0]).unwrap();
    let pg = grid.prepare_restore(&g_snaps[0]).unwrap();
    let pe = eqs.prepare_restore(&e_snaps[0]).unwrap();
    kernel.publish_restore(pk);
    grid.publish_restore(pg);
    eqs.publish_restore(pe);
    assert_eq!(
        (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest()
        ),
        snap_d
    );

    // 120-tick joint Core + Grid + EQS nested 1..=6 frame rollback chaos with explicit ring horizon!
    let mut rng = SplitMix64::new(0x52_C001_BA11);
    let mut cur_tick = 0u64;
    let mut oldest_valid_tick = 0u64;
    let mut active_qids = [None; 6];
    let mut handle_history = [active_qids; 16];
    for step in 0..120u64 {
        let slot = (cur_tick as usize) % 16;
        kernel.capture_with_digest(&mut k_snaps[slot]).unwrap();
        grid.capture(&mut g_snaps[slot]).unwrap();
        eqs.capture(&mut e_snaps[slot]).unwrap();
        handle_history[slot] = active_qids;
        digests[slot] = (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest(),
        );
        if cur_tick >= 16 {
            oldest_valid_tick = oldest_valid_tick.max(cur_tick - 15);
        }

        if !grid.is_slice_in_progress() && !grid.has_staged_commit() {
            let lx = (rng.next_u64() % 4) as u16;
            let ly = (rng.next_u64() % 4) as u16;
            grid.set_cell(
                0,
                cell(0, 0, 0, lx, ly),
                UtilityValue::try_new(2.0).unwrap(),
            )
            .unwrap();
        }
        let _ = grid.step_slice(Tick(cur_tick), 25, SimdMode::Auto).unwrap();

        let src = SliceSource {
            stamp: grid.source_stamp(),
            items: &cover_targets,
        };
        let a_idx = (step as usize) % 6;
        if active_qids[a_idx].is_none() {
            let qid = eqs
                .submit(
                    EqsRequest {
                        query_tag: 0,
                        generator: Default::default(),
                        agent: AgentId(a_idx as u64 + 1),
                        top_k: 2,
                        restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                        timeout: TickDelta(4),
                    },
                    grid.source_stamp(),
                    Tick(cur_tick),
                )
                .unwrap();
            active_qids[a_idx] = Some(qid);
        }
        let (_, wake_n) = eqs
            .step_queries(
                Tick(cur_tick),
                4,
                &src,
                |ag, t| {
                    let bonus = match t {
                        TargetKey::Slot(SlotId(s)) => {
                            ((ag.agent.0 + u64::from(s)) % 5) as f32 * 0.2 + 0.1
                        }
                        _ => 0.1,
                    };
                    UtilityValue::try_new(bonus).ok()
                },
                &mut wakes,
            )
            .unwrap();
        for w in &wakes[..wake_n] {
            kernel.push_extension_mandatory(*w).unwrap();
        }
        for (i, qopt) in active_qids.iter_mut().enumerate() {
            if let Some(qid) = *qopt {
                if let Some(prop) = propose_reservation_from_eqs(
                    &eqs,
                    qid,
                    Tick(cur_tick),
                    grid.source_stamp(),
                    AgentId(i as u64 + 1),
                    action_def,
                    krisix::brain::QuotaKeying::ByTargetSlot,
                    |_| false,
                    |_| true,
                )
                .unwrap()
                {
                    kernel.push_external_proposal(prop).unwrap();
                    assert!(eqs.release(qid));
                    *qopt = None;
                } else if matches!(
                    eqs.status_at_stamp(qid, Tick(cur_tick), grid.source_stamp()),
                    Some(EqsStatus::Stale | EqsStatus::Failed | EqsStatus::Ready)
                ) {
                    assert!(eqs.release(qid));
                    *qopt = None;
                }
            }
        }

        assert_eq!(eqs.active_count(), active_qids.iter().flatten().count());
        let plan = kernel
            .plan_tick(&EmptyWorld, Tick(cur_tick), 6, false)
            .unwrap();
        batches[0].clear(false);
        kernel
            .run_batch(
                &plan,
                0..plan.work_count,
                &EmptyWorld,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batches[0],
            )
            .unwrap();
        let pk = kernel.prepare_commit(&plan, &batches).unwrap();
        let pg = grid.prepare_commit(Tick(cur_tick)).unwrap();
        let _ = kernel.publish_commit(pk, &mut trace, None);
        grid.publish_commit(pg);
        cur_tick += 1;

        let max_back = cur_tick.saturating_sub(oldest_valid_tick).min(6);
        if max_back >= 1 && (rng.next_u64() % 7) == 0 {
            let back = (rng.next_u64() % max_back) + 1;
            let target_tick = cur_tick - back;
            let rslot = (target_tick as usize) % 16;
            let rpk = kernel.prepare_restore(&k_snaps[rslot]).unwrap();
            let rpg = grid.prepare_restore(&g_snaps[rslot]).unwrap();
            let rpe = eqs.prepare_restore(&e_snaps[rslot]).unwrap();
            kernel.publish_restore(rpk);
            grid.publish_restore(rpg);
            eqs.publish_restore(rpe);
            assert_eq!(
                (
                    kernel.canonical_digest(),
                    grid.canonical_digest(),
                    eqs.canonical_digest()
                ),
                digests[rslot],
                "joint rollback to tick {target_tick} diverged"
            );
            active_qids = handle_history[rslot];
            for id in active_qids.iter().flatten() {
                assert!(eqs.query_state(*id).is_some());
            }
            cur_tick = target_tick;
        }
    }

    for id in active_qids.into_iter().flatten() {
        assert!(eqs.release(id));
    }
    assert_eq!(eqs.active_count(), 0);
    for s in &mut g_snaps {
        grid.recycle(s).unwrap();
    }
}

// ===== M2 ADVERSARIAL AUDIT REGRESSION LOCKS (P0-1..P1-6) =====

#[test]
fn audit_lock_cross_instance_grid_snapshot_cannot_corrupt_refcounts_or_panic() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 6,
    };
    let mut g1 = ChunkedGridField::new_owned(cfg).unwrap();
    let mut g2 = ChunkedGridField::new_owned(cfg).unwrap();
    let mut snap = g1.alloc_snapshot();
    g1.set_cell(0, cell(0, 0, 0, 0, 0), UtilityValue::try_new(5.0).unwrap())
        .unwrap();
    g1.capture(&mut snap).unwrap();

    // Foreign capture, restore, and recycle are strictly rejected!
    assert_eq!(g2.capture(&mut snap), Err(SpatialError::InvalidField));
    assert_eq!(
        g2.prepare_restore(&snap).unwrap_err(),
        SpatialError::InvalidField
    );
    assert_eq!(g2.recycle(&mut snap), Err(SpatialError::InvalidField));
    // Safe recycle on a larger grid must not panic OOB!
    let big_cfg = GridConfig {
        chunks_x: 3,
        tile_pool_pages: 12,
        ..cfg
    };
    let mut big = ChunkedGridField::new_owned(big_cfg).unwrap();
    assert_eq!(big.recycle(&mut snap), Err(SpatialError::InvalidField));
    assert!(snap.is_valid());
    g1.recycle(&mut snap).unwrap();
    assert!(!snap.is_valid());
}

#[test]
fn audit_lock_atomic_cow_exhaustion_prevents_portal_double_apply_and_partial_writes() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 2,
        chunks_x: 2,
        chunks_y: 1, // 2 tiles -> 2 front + 2 back + only 1 free page = 5 pages
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 5,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let p1 = FloorPortal {
        from: cell(0, 0, 0, 0, 0),
        to: cell(1, 0, 0, 0, 0),
        weight: NormalizedScore::ONE,
    };
    g.add_portal(p1).unwrap();
    // Duplicate portal rejected (P0-8)!
    assert_eq!(g.add_portal(p1), Err(SpatialError::InvalidField));
    g.set_cell(0, cell(0, 0, 0, 0, 0), UtilityValue::try_new(8.0).unwrap())
        .unwrap();

    // Pin all 4 live pages via snapshot -> only 1 free page left.
    let mut snap = g.alloc_snapshot();
    g.capture(&mut snap).unwrap();
    let d_before = g.canonical_digest();

    // Full step needs 2 back CoW pages (> 1 free) -> fails closed with ZERO mutation!
    assert_eq!(
        g.step_slice(Tick(0), 8, SimdMode::Auto),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(g.canonical_digest(), d_before);
    assert!(!g.is_slice_in_progress());

    // shift_origin needs 2 back CoW pages -> fails closed with ZERO mutation!
    assert_eq!(g.shift_origin(1, 0), Err(SpatialError::CapacityExceeded));
    assert_eq!(g.canonical_digest(), d_before);

    // fill_open_layer needs 2 front CoW pages -> fails closed with ZERO mutation!
    assert_eq!(
        g.fill_open_layer(0, UtilityValue::try_new(1.0).unwrap()),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(g.canonical_digest(), d_before);

    g.recycle(&mut snap).unwrap();
}

#[test]
fn audit_lock_mid_slice_wall_and_digest_completeness_and_max_tick_f_plus_one() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 2,
        chunks_x: 2,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 16,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let target = cell(0, 0, 0, 0, 0);
    g.set_cell(0, target, UtilityValue::try_new(10.0).unwrap())
        .unwrap();
    let _ = g.step_slice(Tick(0), 8, SimdMode::Auto).unwrap();
    assert!(g.has_staged_commit());

    // P0-4: Blocking `target` while staged cancels the staged commit & bumps revision -> wall stays 0!
    let rev_before = g.revision();
    g.set_wall(target, true).unwrap();
    assert_eq!(g.revision(), FieldRevision(rev_before.0 + 1));
    assert!(!g.has_staged_commit());
    let p = g.prepare_commit(Tick(1)).unwrap();
    g.publish_commit(p);
    assert_eq!(g.sample(0, target).unwrap().value, UtilityValue::ZERO);

    // P1-1: Strict F+1 even at `Tick(u64::MAX)`!
    let _ = g.step_slice(Tick(u64::MAX), 8, SimdMode::Auto).unwrap();
    let p_max = g.prepare_commit(Tick(u64::MAX)).unwrap();
    let rev_at_max = g.revision();
    g.publish_commit(p_max);
    assert_eq!(g.revision(), rev_at_max, "F+1 violated at Tick(u64::MAX)!");

    // P0-5 #1: Mid-slice canonical_digest excludes dead uncomputed back cells `>= slice_cursor`!
    let mut g_fresh = ChunkedGridField::new_owned(cfg).unwrap();
    let mut g_dirty_back = ChunkedGridField::new_owned(cfg).unwrap();
    g_dirty_back
        .set_cell(0, cell(1, 0, 0, 1, 1), UtilityValue::try_new(7.0).unwrap())
        .unwrap();
    let _ = step_and_commit_grid(&mut g_dirty_back, Tick(0), 8, SimdMode::Auto);
    // Align `revision` and `dirty` while keeping dead back-buffer bytes different (`7.0` vs `2.0`).
    g_fresh
        .fill_open_layer(0, UtilityValue::try_new(2.0).unwrap())
        .unwrap();
    let _ = step_and_commit_grid(&mut g_fresh, Tick(0), 8, SimdMode::Auto);
    g_fresh
        .fill_open_layer(0, UtilityValue::try_new(2.0).unwrap())
        .unwrap();
    g_dirty_back
        .fill_open_layer(0, UtilityValue::try_new(2.0).unwrap())
        .unwrap();
    let _ = g_fresh.step_slice(Tick(4), 1, SimdMode::Auto).unwrap();
    let _ = g_dirty_back.step_slice(Tick(4), 1, SimdMode::Auto).unwrap();
    assert_eq!(g_fresh.revision(), g_dirty_back.revision());
    assert_eq!(g_fresh.canonical_digest(), g_dirty_back.canonical_digest());
}
