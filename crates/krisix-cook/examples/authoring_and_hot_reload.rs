//! Declarative `serde` authoring (`BundleDocument::compile`) and live parameter
//! hot-reload (`classify_bundle_compatibility` + `Kernel::try_hot_reload_brain`).
//!
//! In your own app, deserialize `BundleDocument` from JSON, RON, or TOML via
//! `serde_json::from_str(&text)?` (this example builds the same Serde DTO directly
//! so `krisix-cook` stays free of format-specific dev dependencies).
//!
//! Run with:
//! ```sh
//! cargo run -p krisix-cook --features serde --example authoring_and_hot_reload
//! ```

use std::collections::BTreeMap;
use std::sync::Arc;

use krisix::prelude::*;
use krisix_cook::authoring::{
    ActionDoc, AggregationDoc, BrainDocument, BundleDocument, ConsiderationDoc, DeliveryDoc, IdDoc,
    InputSourceDoc, ResourcesDoc, ResponseCurveDoc, SCHEMA_VERSION, ScopeDoc, SlotDoc,
    SlotValueDoc, UnhandledCompletionDoc,
};
use krisix_cook::prelude::*;

struct EmptyWorld;
impl WorldView for EmptyWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        _target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(NormalizedScore::ZERO)
    }
}

fn make_document(attack_weight: f32, attack_label: &str, num_channels: u8) -> BundleDocument {
    let mut channels = BTreeMap::new();
    channels.insert(0, "tactics".into());
    if num_channels > 1 {
        channels.insert(1, "voice".into());
    }

    let brain = BrainDocument {
        schema_version: SCHEMA_VERSION,
        num_channels,
        default_cadence_period: 1,
        root_scope: "combat".into(),
        optimize_scope_action_order: true,
        channels,
        resource_bits: BTreeMap::from([(0, "body".into())]),
        events: BTreeMap::new(),
        probes: BTreeMap::new(),
        inputs: BTreeMap::new(),
        quota_pools: Vec::new(),
        transient_slots: Vec::new(),
        group_slots: vec![],
        cooldown_groups: vec![],
        persistent_slots: vec![SlotDoc {
            name: "courage".into(),
            initial: SlotValueDoc::Score(0.5),
        }],
        scopes: vec![ScopeDoc {
            name: "combat".into(),
            parent: None,
            actions: vec!["defend".into(), attack_label.into()],
            unhandled_completion: UnhandledCompletionDoc::Stay,
            failure_target: None,
        }],
        actions: vec![
            ActionDoc {
                name: "defend".into(),
                channel: IdDoc::Name("tactics".into()),
                resources: ResourcesDoc::Names(vec!["body".into()]),
                targeted: false,
                priority: 10,
                aggregation: AggregationDoc::Product,
                weight: 1.0,
                hysteresis_multiplier: 1.0,
                hysteresis_additive: 0.0,
                min_commit: 0,
                cooldown: 0,
                max_duration: None,
                cooldown_group: None,
                secondary_quota_pool: None,
                quota_pool: None,
                quota_lease_ticks: 0,
                delivery: DeliveryDoc::Continuous,
                considerations: vec![ConsiderationDoc {
                    source: InputSourceDoc::Slot("courage".into()),
                    domain_min: 0.0,
                    domain_max: 1.0,
                    curve: ResponseCurveDoc::Linear { y0: 1.0, y1: 0.2 },
                }],
            },
            ActionDoc {
                name: attack_label.into(),
                channel: IdDoc::Name("tactics".into()),
                resources: ResourcesDoc::Names(vec!["body".into()]),
                targeted: false,
                priority: 10,
                aggregation: AggregationDoc::Product,
                weight: attack_weight,
                hysteresis_multiplier: 1.0,
                hysteresis_additive: 0.0,
                min_commit: 0,
                cooldown: 0,
                max_duration: None,
                cooldown_group: None,
                secondary_quota_pool: None,
                quota_pool: None,
                quota_lease_ticks: 0,
                delivery: DeliveryDoc::Continuous,
                considerations: vec![ConsiderationDoc {
                    source: InputSourceDoc::Slot("courage".into()),
                    domain_min: 0.0,
                    domain_max: 1.0,
                    curve: ResponseCurveDoc::Linear { y0: 0.0, y1: 1.0 },
                }],
            },
        ],
        transitions: Vec::new(),
    };

    BundleDocument {
        brain,
        #[cfg(feature = "htn")]
        htn: None,
        #[cfg(feature = "crowd")]
        crowd: None,
        include_symbols: true,
    }
}

fn main() -> Result<(), Box<dyn core::error::Error>> {
    let _fp = DeterministicFpGuard::enter();
    let limits = WireLimits::DEFAULT;

    // 1. Compile and load v1 declarative bundle (`defend` wins at courage = 0.6).
    let v1_compiled = make_document(0.6, "attack", 1)
        .compile()
        .map_err(|d| format!("v1 compile failed: {d:?}"))?;
    let v1 = decode_bundle(v1_compiled.cooked.as_bytes(), &limits, DecodeOptions::new())?;
    let courage_key = SlotKey::Persistent(0);

    let mut kernel = Kernel::new_shared(
        Arc::new(v1.brain.clone()),
        KernelConfig::for_brain(&v1.brain, 4, 2),
    )?;
    kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;
    kernel.set_agent_slots(
        AgentId(1),
        &[SlotUpdate {
            key: courage_key,
            value: SlotValue::Score(NormalizedScore::try_new(0.6)?),
        }],
    )?;

    let mut batch = kernel.alloc_batch_output(false);
    let mut trace = NoopTrace;
    kernel.tick_all(
        &EmptyWorld,
        Tick(0),
        4,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )?;
    let syms_v1 = v1.symbols.as_ref().expect("debug symbols present");
    let first = kernel.active_execution(AgentId(1), ChannelId(0)).unwrap();
    println!(
        "tick 0 (v1): active={} (courage={:?})",
        syms_v1.action_name(first.action).unwrap(),
        kernel.read_slot(AgentId(1), courage_key),
    );
    assert_eq!(syms_v1.action_name(first.action), Some("defend"));

    // 2. Symbols-only rename -> `AssetCompatibility::SymbolsOnly` (no kernel reload needed).
    let renamed_compiled = make_document(0.6, "strike", 1)
        .compile()
        .map_err(|d| format!("rename compile failed: {d:?}"))?;
    let renamed = decode_bundle(
        renamed_compiled.cooked.as_bytes(),
        &limits,
        DecodeOptions::new(),
    )?;
    assert_eq!(
        classify_bundle_compatibility(&v1, &renamed),
        AssetCompatibility::SymbolsOnly
    );

    // 3. Tune attack weight -> `ParametersOnly` -> hot-reload live without losing slot state!
    let tuned_compiled = make_document(2.0, "attack", 1)
        .compile()
        .map_err(|d| format!("tuned compile failed: {d:?}"))?;
    let tuned = decode_bundle(
        tuned_compiled.cooked.as_bytes(),
        &limits,
        DecodeOptions::new(),
    )?;
    assert_eq!(
        classify_bundle_compatibility(&v1, &tuned),
        AssetCompatibility::ParametersOnly
    );
    kernel.try_hot_reload_brain(Arc::new(tuned.brain.clone()))?;
    assert_eq!(
        kernel.read_slot(AgentId(1), courage_key),
        Some(SlotValue::Score(NormalizedScore::try_new(0.6)?))
    );

    kernel.tick_all(
        &EmptyWorld,
        Tick(1),
        4,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )?;
    let syms_v2 = tuned.symbols.as_ref().expect("debug symbols present");
    let second = kernel.active_execution(AgentId(1), ChannelId(0)).unwrap();
    println!(
        "tick 1 (hot-reloaded): active={} (courage preserved={:?})",
        syms_v2.action_name(second.action).unwrap(),
        kernel.read_slot(AgentId(1), courage_key),
    );
    assert_eq!(syms_v2.action_name(second.action), Some("attack"));

    // 4. Structural change (adding a channel) -> `RebuildRequired`.
    let rebuilt_compiled = make_document(2.0, "attack", 2)
        .compile()
        .map_err(|d| format!("rebuilt compile failed: {d:?}"))?;
    let rebuilt = decode_bundle(
        rebuilt_compiled.cooked.as_bytes(),
        &limits,
        DecodeOptions::new(),
    )?;
    assert_eq!(
        classify_bundle_compatibility(&tuned, &rebuilt),
        AssetCompatibility::RebuildRequired
    );
    println!(
        "compatibility gates verified: SymbolsOnly, ParametersOnly (live reload), RebuildRequired"
    );
    Ok(())
}
