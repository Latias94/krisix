use crate::prelude::*;
use DiagnosticCode as Code;
use alloc::string::ToString;
use krisix::prelude::*;

fn brain() -> BrainBuilder {
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("camp", None, UnhandledCompletionPolicy::Stay);
    let action = b.add_action("wait", ActionDraft::new(ChannelId(0)));
    b.scope_action(root, action);
    b
}

#[test]
fn paired_input_requires_a_targeted_action() {
    let _fp = DeterministicFpGuard::enter();
    for targeted in [false, true] {
        let mut b = brain();
        let action = b.add_action(
            "chase",
            ActionDraft::new(ChannelId(0))
                .targeted(targeted)
                .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity())
                .consideration(
                    InputSource::TargetPaired(InputKey(1)),
                    ResponseCurve::identity(),
                ),
        );
        b.scope_action(ScopeHandle(ScopeId(0)), action);
        let report = b.diagnose();
        assert_eq!(report.has_errors(), !targeted, "{report}");
        if !targeted {
            let error = report.errors().next().unwrap();
            assert_eq!(error.code, Code::InvalidBrainStructure);
            assert_eq!(error.subject, "chase");
            assert!(error.message.contains("consideration[1]"));
            assert!(error.message.contains("TargetPaired"));
        }
        assert_eq!(b.build().is_ok(), targeted);
    }
}

#[test]
fn errors_and_warnings_survive_independent_failures() {
    let mut b = brain();
    let root = ScopeHandle(ScopeId(0));
    b.scope_action(root, ActionHandle(ActionId(0)));
    b.add_scope("island", None, UnhandledCompletionPolicy::FailScope);
    b.add_quota_pool("vacant", 0, krisix::brain::QuotaKeying::Global);
    b.add_action(
        "lost",
        ActionDraft::new(ChannelId(7))
            .max_duration(TickDelta(0))
            .consideration_window(
                InputSource::Agent(InputKey(0)),
                NormalizedScore::ONE,
                NormalizedScore::ZERO,
                ResponseCurve::identity(),
            ),
    );
    b.add_transition(root, root, 0, 0, TransitionTrigger::Always, &[]);
    let diagnostics = b.diagnose();
    assert_eq!(diagnostics, b.diagnose());
    assert_eq!(diagnostics.errors().count(), 7, "{diagnostics}");
    let duplicate = diagnostics
        .errors()
        .find(|d| d.code == Code::DuplicateScopeAction)
        .unwrap();
    assert_eq!(duplicate.subject, "camp");
    assert!(duplicate.message.contains("wait"));
    assert_eq!(
        diagnostics
            .warnings()
            .map(|d| d.code)
            .collect::<alloc::vec::Vec<_>>(),
        [
            Code::UnreachableScope,
            Code::UnusedAction,
            Code::UnusedQuotaPool
        ]
    );
    assert_eq!(b.clone().build().unwrap_err(), CookError::DuplicateBinding);
    b.scope_action(root, ActionHandle(ActionId(10)));
    b.optimize_scope_action_order();
    assert!(b.diagnose().errors().any(|d| d.code == Code::InvalidHandle));
    assert_eq!(b.build().unwrap_err(), CookError::InvalidHandle);
}

#[test]
fn root_hierarchy_transition_reachability_and_depth() {
    let mut b = BrainBuilder::new(1, 1);
    assert_eq!(b.diagnose().entries()[0].code, Code::MissingRootScope);
    // Dead child scope: entering `root` never enters `child` automatically, so both `child`
    // and `other` (only reachable from `child`) must be flagged as `UnreachableScope`.
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let child = b.add_scope("child", Some(root), UnhandledCompletionPolicy::Stay);
    let other = b.add_scope("other", None, UnhandledCompletionPolicy::Stay);
    b.add_transition(child, other, 0, 0, TransitionTrigger::OnEvent(1), &[]);
    let dead_warnings: alloc::vec::Vec<_> = b
        .diagnose()
        .warnings()
        .map(|d| (d.code, d.subject.clone()))
        .collect();
    assert_eq!(
        dead_warnings,
        alloc::vec![
            (Code::UnreachableScope, alloc::string::String::from("child")),
            (Code::UnreachableScope, alloc::string::String::from("other")),
        ]
    );

    // Inherited ancestor transitions: `patrol` (child of `combat_group`, set as root) inherits
    // `combat_group -> retreat`, so `retreat` is reachable at runtime!
    let mut hsm = BrainBuilder::new(1, 1);
    let group = hsm.add_scope("combat_group", None, UnhandledCompletionPolicy::Stay);
    let patrol = hsm.add_scope("patrol", Some(group), UnhandledCompletionPolicy::Stay);
    let retreat = hsm.add_scope("retreat", None, UnhandledCompletionPolicy::Stay);
    hsm.set_root_scope(patrol);
    hsm.add_transition(group, retreat, 0, 0, TransitionTrigger::OnEvent(2), &[]);
    let hsm_warnings: alloc::vec::Vec<_> = hsm
        .diagnose()
        .warnings()
        .map(|d| (d.code, d.subject.clone()))
        .collect();
    // `retreat` is reachable via inherited ancestor transition; only abstract `combat_group`
    // is never directly entered.
    assert_eq!(
        hsm_warnings,
        alloc::vec![(
            Code::UnreachableScope,
            alloc::string::String::from("combat_group")
        )]
    );

    // Adding an explicit entry transition `root -> child` makes the original graph fully reachable.
    b.add_transition(root, child, 0, 0, TransitionTrigger::OnEvent(3), &[]);
    assert!(b.diagnose().is_empty());
    b.add_action("unused", ActionDraft::new(ChannelId(0)));
    assert_eq!(b.diagnose().warnings().count(), 1);
    b.clone().build().unwrap();
    let mut parent = root;
    for _ in 0..krisix::brain::MAX_SCOPE_DEPTH {
        parent = b.add_scope("deep", Some(parent), UnhandledCompletionPolicy::Stay);
    }
    assert!(b.diagnose().to_string().contains("depth"));
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);
    let mut cycle = brain();
    cycle.add_scope(
        "cycle",
        Some(ScopeHandle(ScopeId(1))),
        UnhandledCompletionPolicy::Stay,
    );
    assert!(cycle.diagnose().to_string().contains("cycle"));
}

#[test]
fn provenance_checks_core_hash_and_optional_presence() {
    let built = brain().build().unwrap();
    let limits = WireLimits::default();
    let bare = cook_brain(&built, false).unwrap();
    assert_eq!(
        extract_debug_symbols_with_hash(bare.as_bytes(), &limits).unwrap(),
        None
    );
    // Missing/corrupt CORE must still fail even when DEBUG_SYMBOLS is absent!
    let mut corrupt_bare = bare.0.clone();
    let last = corrupt_bare.len() - 1;
    corrupt_bare[last] ^= 0xFF;
    assert!(extract_debug_symbols_with_hash(&corrupt_bare, &limits).is_err());
    let mut empty_bn = alloc::vec![0u8; SectionWriter::envelope_len(0, 0).unwrap()];
    let w = SectionWriter::new(&mut empty_bn, KRISIXBN_MAGIC, 0).unwrap();
    let empty_bytes = w.finish().unwrap();
    assert_eq!(
        extract_debug_symbols_with_hash(empty_bytes, &limits).unwrap_err(),
        CookError::Wire(WireError::MissingSection(SectionKind::CORE))
    );
    let mut bytes = cook_brain(&built, true).unwrap().0;
    let extracted = extract_debug_symbols_with_hash(&bytes, &limits)
        .unwrap()
        .unwrap();
    assert_eq!(extracted.brain_hash, built.brain.hash());
    assert_eq!(extracted.symbols, built.symbols);
    let decoded = decode_bundle(&bytes, &limits, DecodeOptions::new()).unwrap();
    assert_eq!(
        decoded.diff_options().unwrap().symbols_brain_hash,
        Some(extracted.brain_hash)
    );
    bytes[SectionWriter::HEADER_BYTES + 2 * SectionWriter::ENTRY_BYTES] ^= 1;
    assert!(extract_debug_symbols_with_hash(&bytes, &limits).is_err());
}

#[cfg(not(feature = "crowd"))]
#[test]
fn required_crowd_config_fails_closed() {
    let mut buf = alloc::vec![0;SectionWriter::envelope_len(2,0).unwrap()];
    let mut writer = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 2).unwrap();
    for kind in [SectionKind::CORE, SectionKind::CROWD_CONFIG] {
        writer.push(kind, 1, SectionFlags::REQUIRED, &[]).unwrap();
    }
    assert_eq!(
        decode_bundle(
            writer.finish().unwrap(),
            &WireLimits::default(),
            DecodeOptions::new()
        )
        .unwrap_err(),
        CookError::Wire(WireError::UnknownRequired(SectionKind::CROWD_CONFIG))
    );
}

#[cfg(feature = "htn")]
#[test]
fn htn_handles_and_fact_types() {
    use krisix_htn::prelude::*;
    let mut b = HtnDomainBuilder::new();
    let root = b.add_compound("root");
    let unused = b.add_bool_fact("unused", false);
    assert_eq!(b.diagnose().warnings().count(), 2);
    let id = b.add_primitive(
        "wrong",
        PrimitiveDraft::new(ActionId(0)).target_fact(unused),
    );
    assert!(
        b.diagnose()
            .errors()
            .any(|d| d.code == Code::HtnInvalidDomain && d.subject == "wrong")
    );
    let unknown = TaskHandle(TaskId(99));
    for (task, sub) in [(unknown, id), (root, unknown), (id, root)] {
        assert_eq!(b.add_method(task, [], [sub]), Err(CookError::InvalidHandle));
    }
    assert_eq!(b.build().unwrap_err(), CookError::InvalidHandle);
    let mut b = HtnDomainBuilder::new();
    b.add_primitive(
        "forward",
        PrimitiveDraft::new(ActionId(0)).target_fact(FactHandle(FactKey(0))),
    );
    b.add_target_fact("late", TargetKey::None);
    assert!(b.diagnose().has_errors());
    assert_eq!(b.build().unwrap_err(), CookError::InvalidHandle);
}

#[cfg(feature = "htn")]
#[test]
fn cross_asset_pass_names_every_writer_and_consumer() {
    use krisix_htn::prelude::*;
    let mut b = brain();
    let pool = b.add_quota_pool("cover", 2, krisix::brain::QuotaKeying::ByTargetSlot);
    let hold = b.add_action(
        "reserve",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .quota(pool, TickDelta(1)),
    );
    let built = b.build().unwrap();
    let mut h = HtnDomainBuilder::new();
    let target = h.add_target_fact("destination", TargetKey::Entity(2));
    h.add_primitive("missing", PrimitiveDraft::new(ActionId(99)));
    h.add_primitive("idle", PrimitiveDraft::new(ActionId(0)).target_fact(target));
    h.add_primitive("hold", PrimitiveDraft::new(hold.0).target_fact(target));
    h.add_primitive("keep", PrimitiveDraft::new(hold.0).target_fact(target));
    for name in ["move", "retreat"] {
        h.add_primitive(
            name,
            PrimitiveDraft::new(ActionId(0)).effect(FactEffect {
                key: target.0,
                op: FactEffectOp::Set(FactValue::Target(TargetKey::Entity(1))),
                effect_type: EffectType::PlanOnly,
            }),
        );
    }
    assert!(h.diagnose().is_empty());
    let domain = h.build().unwrap();
    assert_eq!(domain.hash(), domain.domain().hash());
    assert!(core::ptr::eq(domain.tasks(), domain.domain().tasks()));
    let extras = BundleExtras::new().with_htn_domain(&domain);
    let d = diagnose_bundle(&built, &extras);
    assert_eq!(d.errors().count(), 6, "{d}");
    for name in [
        "missing",
        "ActionId(99)",
        "idle",
        "wait",
        "hold",
        "keep",
        "reserve",
        "destination",
        "move",
        "retreat",
    ] {
        assert!(d.to_string().contains(name), "{d}");
    }
    assert_eq!(
        cook_bundle(&built, extras),
        Err(CookError::CrossAssetMismatch)
    );
}

#[cfg(feature = "crowd")]
fn crowd() -> BuiltCrowdConfig {
    let mut c = CrowdConfigBuilder::new();
    let lut = c
        .add_monotonic_lut(&[NormalizedScore::ZERO, NormalizedScore::ONE])
        .unwrap();
    let a = c.add_action(
        "march",
        CrowdActionDraft::new()
            .priority(7)
            .aggregation(Aggregation::Minimum)
            .weight(UtilityValue::ONE)
            .hysteresis(UtilityValue::ONE, UtilityValue::ZERO)
            .consideration(InputKey(1), lut.as_curve())
            .min_commit_ticks(TickDelta(2))
            .cooldown_ticks(TickDelta(1)),
    );
    let arch = c.add_archetype("guard");
    c.archetype_action(arch, a);
    assert!(c.diagnose().is_empty());
    let built = c.build().unwrap();
    assert_eq!(built.action_names()[&a.0], "march");
    assert_eq!(built.archetype_names()[&arch.0], "guard");
    assert_eq!(built.config().action(a.0).unwrap().priority, 7);
    built
}

#[cfg(feature = "crowd")]
#[test]
fn crowd_validation_and_roundtrip() {
    let _fp = DeterministicFpGuard::enter();
    let mut c = CrowdConfigBuilder::new();
    let a = c.add_action("idle", CrowdActionDraft::new());
    let guard = c.add_archetype("guard");
    assert_eq!(c.diagnose().warnings().count(), 2);
    c.archetype_action(guard, a);
    c.archetype_action(guard, a);
    assert!(c.diagnose().to_string().contains("idle"));
    assert_eq!(c.build().unwrap_err(), CookError::DuplicateBinding);
    let mut empty = CrowdConfigBuilder::new();
    empty.archetype_action(guard, a);
    assert_eq!(empty.build().unwrap_err(), CookError::InvalidHandle);
    let mut bad = CrowdConfigBuilder::new();
    bad.add_archetype("empty");
    bad.add_action(
        "bad",
        CrowdActionDraft::new()
            .hysteresis(UtilityValue::ZERO, UtilityValue::ZERO)
            .consideration_ranged(
                InputKey(1),
                NormalizedScore::ONE,
                NormalizedScore::ZERO,
                ResponseCurve::identity(),
            ),
    );
    assert_eq!(bad.diagnose().errors().count(), 2);
    assert_eq!(
        bad.build().unwrap_err(),
        CookError::Crowd(krisix_crowd::CrowdError::InvalidConfig)
    );
    let built = brain().build().unwrap();
    let crowd = crowd();
    let bundle = cook_bundle(&built, BundleExtras::new().with_crowd_config(&crowd)).unwrap();
    let decoded = decode_bundle(
        bundle.as_bytes(),
        &WireLimits::default(),
        DecodeOptions::new(),
    )
    .unwrap();
    assert_eq!(
        decoded.crowd_config.unwrap().config_hash(),
        crowd.config_hash()
    );
}

#[cfg(all(feature = "spatial", feature = "htn", feature = "crowd"))]
#[test]
fn all_five_sections_in_wire_order() {
    let _fp = DeterministicFpGuard::enter();
    let built = brain().build().unwrap();
    let mut grid = crate::target_fact_tests::grid_config().with_layer_diffusion(1, 0.125, 0.25);
    let mut h = HtnDomainBuilder::new();
    h.add_bool_fact("done", false);
    h.add_primitive("pause", PrimitiveDraft::new(ActionId(0)));
    let domain = h.build().unwrap();
    let crowd = crowd();
    let extras = BundleExtras::new()
        .with_symbols(true)
        .with_crowd_config(&crowd)
        .with_htn_domain(&domain)
        .with_spatial_grid(&grid);
    assert!(diagnose_bundle(&built, &extras).is_empty());
    let bytes = cook_bundle(&built, extras).unwrap();
    let limits = WireLimits::default();
    let view =
        krisix::wire::EnvelopeView::parse_with_support(bytes.as_bytes(), &limits, |_, _| true)
            .unwrap();
    assert_eq!(
        view.entries()
            .map(|e| e.kind.0)
            .collect::<alloc::vec::Vec<_>>(),
        [1, 2, 5, 9, 100]
    );
    for e in view.entries() {
        assert_eq!(e.schema_version, 1);
        assert_eq!(
            e.flags,
            if e.kind == SectionKind::DEBUG_SYMBOLS {
                SectionFlags::OPTIONAL
            } else {
                SectionFlags::REQUIRED
            }
        );
    }
    let decoded = decode_bundle(
        bytes.as_bytes(),
        &limits,
        DecodeOptions::new().with_spatial(grid.layout_skew, grid.tile_pool_pages),
    )
    .unwrap();
    assert_eq!(decoded.brain.hash(), built.brain.hash());
    assert_eq!(
        decoded.spatial_grid.unwrap().layer_params,
        grid.layer_params
    );
    assert_eq!(decoded.htn_domain.as_ref().unwrap().hash(), domain.hash());
    assert_eq!(
        decoded.crowd_config.as_ref().unwrap().config_hash(),
        crowd.config_hash()
    );
    assert_eq!(
        decoded.diff_options().unwrap(),
        DiffOptions::new()
            .with_grid_config(&grid)
            .unwrap()
            .with_symbols_brain_hash(built.brain.hash())
            .with_symbols_htn_domain_hash(domain.hash())
            .with_symbols_crowd_config_hash(crowd.config_hash())
    );
    let extracted = extract_debug_symbols_with_hash(bytes.as_bytes(), &limits)
        .unwrap()
        .unwrap();
    assert_eq!(extracted.brain_hash, built.brain.hash());
    assert_eq!(extracted.symbols, *decoded.symbols.unwrap());
    grid.chunk_size = 0;
    assert!(diagnose_bundle(&built, &BundleExtras::new().with_spatial_grid(&grid)).has_errors());
}

#[test]
fn always_budget_matches_runtime_even_with_independent_errors() {
    let mut b = brain();
    let mut last = ScopeHandle(ScopeId(0));
    for i in 1..=17 {
        let to = b.add_scope("step", None, UnhandledCompletionPolicy::Stay);
        b.add_transition(last, to, 0, 0, TransitionTrigger::Always, &[]);
        assert_eq!(b.diagnose().has_errors(), i > 16);
        assert_eq!(b.clone().build().is_err(), i > 16);
        last = to;
    }
    let mut b = brain();
    let root = ScopeHandle(ScopeId(0));
    let child = b.add_scope(
        "inherited cycle",
        Some(root),
        UnhandledCompletionPolicy::Stay,
    );
    b.add_transition(root, child, 0, 0, TransitionTrigger::Always, &[]);
    b.scope_action(root, ActionHandle(ActionId(8)));
    b.scope_action(root, ActionHandle(ActionId(9)));
    let d = b.diagnose();
    assert_eq!(
        d.errors().filter(|d| d.code == Code::InvalidHandle).count(),
        2
    );
    assert!(
        d.errors()
            .any(|d| d.subject == "inherited cycle" && d.message.contains("Always"))
    );
}

#[test]
fn invalid_slots_and_curves_are_independent() {
    use krisix::brain::{SlotValue, SlotWrite, SlotWriteOp};
    let _fp = DeterministicFpGuard::enter();
    let mut b = brain();
    let root = ScopeHandle(ScopeId(0));
    let flag = b.add_transient_slot("ready", SlotValue::Bool(false));
    b.add_transition(
        root,
        root,
        1,
        1,
        TransitionTrigger::OnSlotEquals {
            key: krisix::brain::SlotKey::Transient(flag.0),
            expected: SlotValue::Int(1),
        },
        &[SlotWrite {
            key: krisix::brain::SlotKey::Transient(flag.0),
            op: SlotWriteOp::AddInt(1),
        }],
    );
    b.add_action(
        "unknown LUT",
        ActionDraft::new(ChannelId(0)).consideration(
            InputSource::Agent(InputKey(0)),
            ResponseCurve::BakedLut { offset: 1, len: 2 },
        ),
    );
    assert_eq!(b.diagnose().errors().count(), 3);
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);
}

#[test]
fn capacity_and_lut_limits_are_checked_before_append() {
    let mut b = brain();
    let too_long = alloc::vec![NormalizedScore::ZERO;usize::from(u16::MAX)+1];
    assert_eq!(
        b.add_monotonic_lut(&too_long),
        Err(CookError::CapacityExceeded)
    );
    assert_eq!(
        b.add_monotonic_lut(&[
            NormalizedScore::ZERO,
            NormalizedScore::ONE,
            NormalizedScore::ZERO
        ]),
        Err(CookError::InvalidBrain)
    );
    assert_eq!(
        b.add_lut(&[NormalizedScore::ONE, NormalizedScore::ZERO])
            .unwrap()
            .offset,
        0
    );
    assert_eq!(
        crate::lower::table_range(u32::MAX as usize, 1),
        Err(CookError::CapacityExceeded)
    );
    let root = ScopeHandle(ScopeId(0));
    for _ in 0..=u16::MAX {
        b.add_transition(root, root, 0, 0, TransitionTrigger::OnEvent(1), &[]);
    }
    b.scope_action(ScopeHandle(ScopeId(0)), ActionHandle(ActionId(7)));
    let report = b.diagnose();
    assert!(report.errors().any(|d| d.code == Code::CapacityExceeded));
    assert_eq!(b.build().unwrap_err(), CookError::CapacityExceeded);
}

#[test]
fn bundle_reload_distinguishes_symbols_tuning_and_structure() {
    use AssetCompatibility::*;
    let compile = |name: &str, capacity, keying, delivery| {
        let mut b = brain();
        b.name_channel(ChannelId(0), name);
        let pool = b.add_quota_pool("supply", capacity, keying);
        let action = b.add_action(
            "claim",
            ActionDraft::new(ChannelId(0))
                .quota(pool, TickDelta(2))
                .delivery(delivery)
                .priority(capacity as u16)
                .cooldown(TickDelta(capacity)),
        );
        b.scope_action(ScopeHandle(ScopeId(0)), action);
        let bytes = cook_brain(&b.build().unwrap(), true).unwrap();
        decode_bundle(
            bytes.as_bytes(),
            &WireLimits::default(),
            DecodeOptions::new(),
        )
        .unwrap()
    };
    let make = |name, n| {
        compile(
            name,
            n,
            QuotaKeying::Global,
            ActionDeliveryPolicy::Continuous,
        )
    };
    let old = make("hands", 1);
    for (new, expected) in [
        (make("hands", 1), Unchanged),
        (make("arms", 1), SymbolsOnly),
        (make("arms", 2), ParametersOnly),
        (
            compile(
                "hands",
                1,
                QuotaKeying::ByGroup,
                ActionDeliveryPolicy::Continuous,
            ),
            RebuildRequired,
        ),
        (
            compile(
                "hands",
                1,
                QuotaKeying::Global,
                ActionDeliveryPolicy::DeferredUntilSettlement,
            ),
            RebuildRequired,
        ),
    ] {
        assert_eq!(classify_bundle_compatibility(&old, &new), expected);
    }
    #[cfg(feature = "crowd")]
    {
        let mut new = old.clone();
        new.crowd_config = Some(crowd().into_config());
        assert_eq!(classify_bundle_compatibility(&old, &new), RebuildRequired);
    }
}

#[test]
fn trace_uses_only_structured_details_and_resolves_conflict_bits_in_order() {
    let mut b = brain();
    let pool = b.add_quota_pool("supply", 2, QuotaKeying::ByGroup);
    let dest = b.add_scope("field", None, UnhandledCompletionPolicy::Stay);
    let channel = ChannelId(0);
    let action = ActionId(0);
    b.name_channel(channel, "movement");
    b.name_resource_bit(31, "legs");
    b.name_resource_bit(1, "hands");
    let symbols = b.build().unwrap().symbols;
    let hydrate = |detail| {
        symbols.hydrate_trace(TraceEvent {
            tick: Tick(3),
            agent: AgentId(5),
            stage_id: StageId::ChannelAndResourceArbitration,
            detail,
        })
    };
    let tr = hydrate(TraceDetail::ScopeTransition {
        from: ScopeId(0),
        to: dest.0,
    });
    assert_eq!(tr.from_scope_name.as_deref(), Some("camp"));
    assert_eq!(tr.scope_name.as_deref(), Some("field"));
    let blocked = hydrate(TraceDetail::LocalBlocked {
        channel,
        action,
        target: TargetKey::None,
        conflict_mask: ResourceMask(0x80000002),
    });
    assert_eq!(blocked.resource_names, ["hands", "legs"]);
    assert_eq!(blocked.action_name.as_deref(), Some("wait"));
    assert_eq!(blocked.channel_name.as_deref(), Some("movement"));
    let denied = hydrate(TraceDetail::QuotaDenied {
        channel,
        action,
        pool: pool.0,
        waiting_age: 4,
    });
    assert_eq!(denied.pool_name.as_deref(), Some("supply"));
    assert!(denied.summary.contains("waiting_age: 4"));
}

#[test]
fn typed_slot_rules_match_runtime_binding() {
    let mut b = brain();
    let root = ScopeHandle(ScopeId(0));
    let ready = b.add_transient_slot("ready", SlotValue::Bool(true));
    let count = b.add_persistent_slot("count", SlotValue::Int(2));
    let a = b.add_action(
        "run",
        ActionDraft::new(ChannelId(0)).consideration(ready.as_input(), ResponseCurve::identity()),
    );
    b.scope_action(root, a);
    b.add_transition(
        root,
        root,
        0,
        1,
        count.compare(CompareOp::Gt, SlotValue::Int(1)),
        &[count.add_int(-1), ready.set(SlotValue::Bool(false))],
    );
    assert!(b.diagnose().is_empty());
    assert!(b.clone().build().is_ok());
    b.add_transition(
        root,
        root,
        0,
        2,
        ready.compare(CompareOp::Lt, SlotValue::Bool(true)),
        &[],
    );
    b.add_action(
        "bad",
        ActionDraft::new(ChannelId(0)).consideration(count.as_input(), ResponseCurve::identity()),
    );
    assert_eq!(b.diagnose().errors().count(), 2);
    assert!(b.build().is_err());
}

#[cfg(feature = "htn")]
#[test]
fn target_partition_rules_follow_indirect_copies() {
    for (keying, slot_only) in [
        (QuotaKeying::ByTarget, false),
        (QuotaKeying::ByGroupAndTarget, false),
        (QuotaKeying::ByTargetSlot, true),
        (QuotaKeying::ByGroupAndSlot, true),
    ] {
        let mut b = brain();
        let pool = b.add_quota_pool("pool", 1, keying);
        let draft = ActionDraft::new(ChannelId(0)).quota(pool, TickDelta(1));
        let mut invalid = b.clone();
        invalid.add_action("untargeted", draft.clone());
        assert!(invalid.diagnose().has_errors());
        assert!(invalid.build().is_err());
        let action = b.add_action("seek", draft.targeted(true));
        let built = b.build().unwrap();
        let check = |draft| {
            let mut h = HtnDomainBuilder::new();
            let dst = h.add_target_fact("dst", TargetKey::None);
            let src = h.add_target_fact("src", TargetKey::Entity(5));
            let mid = h.add_target_fact("mid", TargetKey::None);
            let step = PrimitiveDraft::new(action.0)
                .effect(dst.copy_from(mid))
                .effect(mid.copy_from(src))
                .effect(src.copy_from(dst));
            h.add_primitive(
                "seek",
                match draft {
                    Some(target) => step.target(target),
                    None => step.target_fact(dst),
                },
            );
            let domain = h.build().unwrap();
            cook_bundle(&built, BundleExtras::new().with_htn_domain(&domain)).is_ok()
        };
        assert!(!check(Some(TargetKey::None)));
        assert!(check(Some(TargetKey::Slot(SlotId(1)))));
        assert_eq!(check(Some(TargetKey::Entity(7))), !slot_only);
        assert_eq!(check(None), !slot_only);
    }
}
