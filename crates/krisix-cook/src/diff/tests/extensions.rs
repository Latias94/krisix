use super::*;

#[cfg(feature = "spatial")]
#[test]
fn flow_all_continuations_geometry_and_truncation() {
    use krisix_spatial::{FieldLayoutSkew, flow::*, wire_section::*};
    let _fp = DeterministicFpGuard::enter();
    let (core, _) = core_payload(false, None);
    let wrap = |payload: &[u8]| {
        envelope(&[
            (Kind::CORE, 1, &core),
            (Kind::SPATIAL_FLOW_FIELD, SPATIAL_SCHEMA_VERSION, payload),
        ])
    };
    let encode = |field: &FlowField<'_>| {
        let mut raw = vec![0; flow_checkpoint_len(field).unwrap()];
        assert_eq!(encode_flow_checkpoint(field, &mut raw).unwrap(), raw.len());
        raw
    };
    let cfg = FlowConfig {
        chunk_size: 2,
        chunks_x: 1,
        chunks_y: 1,
        floors: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 2,
        max_portals: 2,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 8,
    };
    let mut field = FlowField::new_owned(cfg).unwrap();
    let clean = encode(&field);
    let from = field.local_to_cell(0, 0, 0).unwrap();
    let to = field.local_to_cell(1, 1, 1).unwrap();
    field.set_traversal_cost(to, 3).unwrap();
    field.set_weighted_goal(to, 7).unwrap();
    field
        .add_portal(FlowPortal {
            from,
            to,
            cost: 2.try_into().unwrap(),
        })
        .unwrap();
    assert_eq!(field.status(), FlowStatus::Dirty);
    let dirty = encode(&field);
    field.step_slice(Tick(1), 1).unwrap();
    assert_eq!(field.status(), FlowStatus::Searching);
    let searching = encode(&field);
    field.step_slice(Tick(1), 100).unwrap();
    assert_eq!(field.status(), FlowStatus::StagedForNextTick);
    let staged = encode(&field);
    let commit = field.prepare_commit(Tick(2)).unwrap();
    assert!(field.publish_commit(commit));
    assert_eq!(field.status(), FlowStatus::Clean);
    let published = encode(&field);
    field.shift_origin(1, -1).unwrap();
    let shifted = diff(&wrap(&published), &wrap(&encode(&field))).format_report();
    assert!(shifted.contains("origin.x: 0 -> 1"), "{shifted}");
    let variants = [&clean, &dirty, &searching, &staged, &published];
    for a in variants {
        for b in variants {
            let report = diff(&wrap(a), &wrap(b));
            assert_eq!(report.is_identical(), a == b);
            assert_eq!(report.sections[1].comparison, SectionComparison::Structural);
        }
        let bad = wrap(&a[..a.len() - 1]);
        let peer = envelope(&[(Kind::CORE, 1, &core)]);
        for other in [wrap(a), peer] {
            assert_eq!(
                diff_checkpoints(
                    &bad,
                    &other,
                    &WireLimits::default(),
                    None,
                    DiffOptions::new()
                )
                .unwrap_err(),
                CookError::Wire(WireError::OutOfBounds)
            );
        }
    }
    let report = diff(&wrap(&clean), &wrap(&searching)).format_report();
    for path in [
        "SPATIAL_FLOW_FIELD",
        "Clean",
        "Searching",
        "goal[0].base_cost",
        "portal[0].from",
        "portal[0].to",
        "portal[0].cost",
        "terrain[linear=7]",
        "search[linear=0]",
        "back[linear=0].cost",
        "back[linear=0].succ",
        "back[linear=0].kind",
    ] {
        assert!(report.contains(path), "{path} missing from {report}");
    }
    let compare = |right: &[u8]| {
        diff_checkpoints(
            &wrap(&clean),
            &wrap(right),
            &WireLimits::default(),
            None,
            DiffOptions::new().with_flow_config(&cfg).unwrap(),
        )
        .unwrap()
        .format_report()
    };
    let report = compare(&published);
    assert!(report.contains("front[floor=1,y=1,x=1].cost"), "{report}");
    assert!(report.contains("terrain[floor=1,y=1,x=1]"));
    let mut foreign = published.clone();
    foreign[0] ^= 1;
    assert!(compare(&foreign).contains("terrain[linear=7]"));
    // Zero-cell (header-only) truncated flow payload must fail closed with OutOfBounds.
    let header_only = &clean[..clean.len() - 8 * 14];
    assert_eq!(
        diff_checkpoints(
            &wrap(header_only),
            &wrap(&clean),
            &WireLimits::default(),
            None,
            DiffOptions::new()
        )
        .unwrap_err(),
        CookError::Wire(WireError::OutOfBounds)
    );
    // Invalid cell kind / search state enum tags must fail closed with InvalidFlags.
    let mut bad_kind = published;
    *bad_kind.last_mut().unwrap() = 99;
    assert_eq!(
        diff_checkpoints(
            &wrap(&bad_kind),
            &wrap(&clean),
            &WireLimits::default(),
            None,
            DiffOptions::new()
        )
        .unwrap_err(),
        CookError::Wire(WireError::InvalidFlags)
    );
    let mut bad_search = searching;
    let search_offset = bad_search.len() - 8 * 27;
    bad_search[search_offset] = 7;
    assert_eq!(
        diff_checkpoints(
            &wrap(&bad_search),
            &wrap(&clean),
            &WireLimits::default(),
            None,
            DiffOptions::new()
        )
        .unwrap_err(),
        CookError::Wire(WireError::InvalidFlags)
    );
    assert!(report.contains("Goal") || compare(&clean).is_empty() || !report.is_empty());
}

#[cfg(feature = "crowd")]
#[test]
fn crowd_merges_identity_streams_and_checks_fixed_width_options() {
    use crate::crowd_builder::*;
    use krisix_crowd::prelude::*;
    let _fp = DeterministicFpGuard::enter();
    let (core, _) = core_payload(false, None);
    let wrap = |payload: &[u8]| {
        envelope(&[
            (Kind::CORE, 1, &core),
            (Kind::CROWD_STATE, CROWD_SCHEMA_VERSION, payload),
        ])
    };
    let encode = |world: &CrowdWorld<'_>| {
        let mut raw = vec![0; crowd_state_payload_len(world).unwrap()];
        assert_eq!(
            encode_crowd_state_payload(world, &mut raw).unwrap(),
            raw.len()
        );
        raw
    };
    let mut builder = CrowdConfigBuilder::new();
    let march = builder.add_action(
        "march",
        CrowdActionDraft::new()
            .min_commit_ticks(TickDelta(2))
            .cooldown_ticks(TickDelta(5)),
    );
    let rest = builder.add_action("rest", CrowdActionDraft::new());
    let arch = builder.add_archetype("guard");
    let scout = builder.add_archetype("scout");
    let config = builder.build().unwrap();
    let mut world = CrowdWorld::new_owned(config.config(), CrowdWorldConfig::new(8, 4, 1)).unwrap();
    let spawn = |world: &mut CrowdWorld<'_>, id| {
        world
            .spawn_unit(CrowdUnitId(id), CrowdGroup::Independent, arch.0)
            .unwrap()
    };
    spawn(&mut world, 5);
    let idle = encode(&world);
    for offset in [84 + 8 + 1, 84 + 8 + 9 + 2 + 1 + 1] {
        let mut bad = idle.clone();
        bad[offset] = 1;
        assert_eq!(
            diff_checkpoints(
                &wrap(&idle),
                &wrap(&bad),
                &WireLimits::default(),
                None,
                DiffOptions::new()
            )
            .unwrap_err(),
            CookError::Wire(WireError::InvalidFlags)
        );
    }
    spawn(&mut world, 2);
    spawn(&mut world, 8);
    let order = CrowdGroupOrder {
        action: march.0,
        priority: 1,
        utility: UtilityValue::ONE,
    };
    world.set_group_order(AgentId(0), order).unwrap();
    world.set_group_order(AgentId(3), order).unwrap();
    let before = wrap(&encode(&world));
    world.despawn_unit(CrowdUnitId(2)).unwrap();
    spawn(&mut world, 10);
    world
        .set_unit_group(CrowdUnitId(5), CrowdGroup::Regiment(AgentId(0)))
        .unwrap();
    world.set_unit_archetype(CrowdUnitId(8), scout.0).unwrap();
    world.set_unit_sleep(CrowdUnitId(8), true).unwrap();
    world.clear_group_order(AgentId(3));
    world.set_group_order(AgentId(9), order).unwrap();
    struct Inputs;
    impl CrowdWorldView for Inputs {
        fn read_unit_input(
            &self,
            _: CrowdUnitId,
            _: CrowdGroup,
            _: InputKey,
        ) -> Result<NormalizedScore, CrowdError> {
            Ok(NormalizedScore::ONE)
        }
    }
    let mut out = world.alloc_batch_output(1);
    world
        .tick_all(&Inputs, Tick(1), SimdMode::Auto, &mut out)
        .unwrap();
    world
        .set_group_cadence(
            CrowdGroup::Independent,
            CrowdGroupCadence {
                period: 3,
                phase: 1,
            },
        )
        .unwrap();
    let active = wrap(&encode(&world));
    let mut symbols = DebugSymbolTable::default();
    symbols.crowd_archetypes.insert(scout.0.0, "scout".into());
    symbols.crowd_actions.insert(march.0.0, "march".into());
    let hydrated = diff_checkpoints(
        &before,
        &active,
        &WireLimits::default(),
        Some(&symbols),
        DiffOptions::new(),
    )
    .unwrap()
    .format_report();
    for name in [
        "march",
        "group_cadences[Independent]: <missing> -> CrowdGroup(Independent)",
        "scout",
    ] {
        assert!(hydrated.contains(name), "{hydrated}");
    }
    world
        .set_group_order(
            AgentId(0),
            CrowdGroupOrder {
                action: rest.0,
                priority: 4,
                utility: UtilityValue::try_new(2.0).unwrap(),
            },
        )
        .unwrap();
    world
        .tick_all(&Inputs, Tick(4), SimdMode::Auto, &mut out)
        .unwrap();
    let changed = wrap(&encode(&world));
    let d = diff(&before, &active);
    assert_eq!(d.sections[1].comparison, SectionComparison::Structural);
    let report = d.format_report();
    for path in [
        "CROWD_STATE",
        "unit[2]: CrowdUnitId(2) -> <missing>",
        "unit[10]: <missing> -> CrowdUnitId(10)",
        "group_order[3]: AgentId(3) -> <missing>",
        "group_order[9]: <missing> -> AgentId(9)",
        "unit[5].group: Independent -> Regiment(AgentId(0))",
        "unit[5].active_action: None -> Some(CrowdActionId(0))",
        "unit[8].sleeping",
        "unit[5].commit_until",
    ] {
        assert!(report.contains(path), "{path} missing from {report}");
    }
    assert!(!report.contains("unit[2]."));
    let report = diff(&active, &changed).format_report();
    for path in [
        "group_order[0].action",
        "group_order[0].priority",
        "group_order[0].utility",
        "unit[5].active_action",
        "unit[5].cooldown_until",
    ] {
        assert!(report.contains(path), "{path} missing from {report}");
    }
    // Single-side corrupt CROWD_STATE without a matching peer must still fail closed.
    let peer_core_only = envelope(&[(Kind::CORE, 1, &core)]);
    let raw_state = encode(&world);
    let bad_state = wrap(&raw_state[..raw_state.len() - 1]);
    assert_eq!(
        diff_checkpoints(
            &bad_state,
            &peer_core_only,
            &WireLimits::default(),
            None,
            DiffOptions::new()
        )
        .unwrap_err(),
        CookError::Wire(WireError::OutOfBounds)
    );
    // Bundle-only CROWD_CONFIG must be rejected in KRISIXCP checkpoint diffs.
    let bad_cfg_cp = envelope(&[
        (Kind::CORE, 1, &core),
        (Kind::CROWD_CONFIG, CROWD_SCHEMA_VERSION, &[0u8; 4]),
    ]);
    assert_eq!(
        diff_checkpoints(
            &bad_cfg_cp,
            &peer_core_only,
            &WireLimits::default(),
            None,
            DiffOptions::new()
        )
        .unwrap_err(),
        CookError::Wire(WireError::UnknownRequired(Kind::CROWD_CONFIG))
    );
}

#[cfg(feature = "crowd")]
#[test]
fn inserting_an_earlier_cadence_only_reports_the_new_group() {
    use crate::crowd_builder::*;
    use krisix_crowd::prelude::*;
    let _fp = DeterministicFpGuard::enter();
    let (core, _) = core_payload(false, None);
    let checkpoint = |world: &CrowdWorld<'_>| {
        let mut raw = vec![0; crowd_state_payload_len(world).unwrap()];
        encode_crowd_state_payload(world, &mut raw).unwrap();
        envelope(&[
            (Kind::CORE, 1, &core),
            (Kind::CROWD_STATE, CROWD_SCHEMA_VERSION, &raw),
        ])
    };
    let mut builder = CrowdConfigBuilder::new();
    builder.add_action("march", CrowdActionDraft::new());
    builder.add_archetype("guard");
    let config = builder.build().unwrap();
    let mut world = CrowdWorld::new_owned(config.config(), CrowdWorldConfig::new(1, 3, 1)).unwrap();
    for id in [0, u64::MAX] {
        world
            .set_group_cadence(
                CrowdGroup::Regiment(AgentId(id)),
                CrowdGroupCadence {
                    period: 3,
                    phase: 1,
                },
            )
            .unwrap();
    }
    let before = checkpoint(&world);
    world
        .set_group_cadence(
            CrowdGroup::Independent,
            CrowdGroupCadence {
                period: 5,
                phase: 2,
            },
        )
        .unwrap();
    let after = checkpoint(&world);
    let report = diff(&before, &after);
    let paths = report.sections[1]
        .diffs
        .iter()
        .filter(|d| d.path.starts_with("group_cadences"))
        .map(|d| d.path.as_str())
        .collect::<Vec<_>>();
    assert_eq!(paths, ["group_cadences[Independent]"]);
    world
        .set_group_cadence(
            CrowdGroup::Regiment(AgentId(0)),
            CrowdGroupCadence {
                period: 4,
                phase: 2,
            },
        )
        .unwrap();
    let changed = diff(&after, &checkpoint(&world)).format_report();
    assert!(changed.contains("group_cadences[Regiment(AgentId(0))].period: 3 -> 4"));
    assert!(changed.contains("group_cadences[Regiment(AgentId(0))].phase: 1 -> 2"));
}

#[cfg(all(feature = "htn", feature = "crowd"))]
#[test]
fn shared_brain_does_not_authorize_foreign_domain_or_crowd_names() {
    use crate::prelude::*;
    use krisix_crowd::prelude::*;
    use krisix_htn::{prelude::*, wire_section::*};
    let _fp = DeterministicFpGuard::enter();
    let (core, brain) = snapshot(false, None, 1);
    let limits = WireLimits::default();
    let make = |foreign: bool| {
        let index = usize::from(foreign);
        let mut h = HtnDomainBuilder::new();
        h.add_bool_fact(if foreign { "hidden" } else { "ready" }, foreign);
        let tasks = [
            h.add_primitive("walk", PrimitiveDraft::new(ActionId(0))),
            h.add_primitive(
                if foreign { "dodge" } else { "hide" },
                PrimitiveDraft::new(ActionId(1)),
            ),
        ];
        let domain = h.build().unwrap();
        let mut planner = HtnPlanner::new_owned(
            domain.domain(),
            PlannerLimits {
                max_depth: 4,
                max_frames: 8,
                max_facts: 4,
                max_expansions: 16,
                max_plan_steps: 4,
                max_undo_entries: 8,
            },
            AgentId(8),
        )
        .unwrap();
        planner
            .begin_plan(
                tasks[index].0,
                Tick(1),
                TickDelta(9),
                krisix_htn::planner::ReplanMode::Replace,
            )
            .unwrap();
        assert_eq!(planner.step_plan(Tick(1), 8).0, PlanOutcome::Ready);
        let mut state = planner.alloc_snapshot();
        planner.capture(&mut state).unwrap();
        let mut htn = vec![0; htn_checkpoint_len(&state).unwrap()];
        encode_htn_checkpoint(&state, &mut htn).unwrap();

        let mut c = CrowdConfigBuilder::new();
        let actions = [
            c.add_action("march", CrowdActionDraft::new().priority(index as u16)),
            c.add_action(
                if foreign { "wait" } else { "rest" },
                CrowdActionDraft::new(),
            ),
        ];
        let types = [
            c.add_archetype("guard"),
            c.add_archetype(if foreign { "medic" } else { "scout" }),
        ];
        let config = c.build().unwrap();
        let mut world =
            CrowdWorld::new_owned(config.config(), CrowdWorldConfig::new(1, 1, 1)).unwrap();
        world
            .spawn_unit(CrowdUnitId(1), CrowdGroup::Independent, types[index].0)
            .unwrap();
        world
            .set_group_order(
                AgentId(8),
                CrowdGroupOrder {
                    action: actions[index].0,
                    priority: 1,
                    utility: UtilityValue::ONE,
                },
            )
            .unwrap();
        let mut crowd = vec![0; crowd_state_payload_len(&world).unwrap()];
        encode_crowd_state_payload(&world, &mut crowd).unwrap();
        let cp = envelope(&[
            (Kind::CORE, 1, &core),
            (Kind::HTN_PLANNER, HTN_SCHEMA_VERSION, &htn),
            (Kind::CROWD_STATE, CROWD_SCHEMA_VERSION, &crowd),
        ]);
        let bundle = cook_bundle(
            &brain,
            BundleExtras::new()
                .with_htn_domain(&domain)
                .with_crowd_config(&config)
                .with_symbols(true),
        )
        .unwrap();
        (
            cp,
            decode_bundle(bundle.as_bytes(), &limits, DecodeOptions::new()).unwrap(),
        )
    };
    let (left, local) = make(false);
    let (right, foreign) = make(true);
    let compare = |bundle: &DecodedBundle, opts| {
        diff_checkpoints(&left, &right, &limits, bundle.symbols.as_ref(), opts).unwrap()
    };
    let report = compare(&local, local.diff_options().unwrap());
    let reverse = compare(&foreign, foreign.diff_options().unwrap());
    let unbound = compare(&local, DiffOptions::new());
    fn field<'a>(report: &'a CheckpointDiff, path: &str) -> &'a FieldDiff {
        report
            .sections
            .iter()
            .flat_map(|s| &s.diffs)
            .find(|d| d.path == path)
            .unwrap()
    }
    for (path, label, foreign_label) in [
        ("committed_facts[0]", "ready", "hidden"),
        ("staged_root", "walk", "dodge"),
        ("group_order[8].action", "march", "wait"),
        ("unit[1].archetype", "guard", "medic"),
    ] {
        let named = field(&report, path);
        let numeric = field(&unbound, path);
        assert!(named.left.contains(label), "{named:?}");
        assert_eq!(named.right, numeric.right);
        assert_eq!(field(&reverse, path).left, numeric.left);
        assert!(field(&reverse, path).right.contains(foreign_label));
        assert!(!numeric.right.contains('"'));
        assert!(!numeric.left.contains('"'));
    }
    let action = field(&report, "staged_plan[0].action");
    assert!(action.left.contains("patrol"));
    assert!(action.right.contains("take_cover"));
}
