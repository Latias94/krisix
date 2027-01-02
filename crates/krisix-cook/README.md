# `krisix-cook`

**Offline authoring builders, compiler-grade multi-diagnostics, portable `KRISIXBN v1` bundling, and structural `KRISIXCP v1` checkpoint diffing for [`krisix`](https://crates.io/crates/krisix).**

`krisix-cook` validates every table with the exact binders used by the Krisix runtimes, collects independent errors and static lint warnings in one pass, checks debug names against each asset hash, and isolates optional `serde` support outside all five `#![no_std]` runtime crates.

[API Reference](https://docs.rs/krisix-cook) · [Workspace README](https://github.com/Latias94/krisix) · [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md)

## Author and Validate

Use `BrainBuilder` for scopes and utility actions, `HtnDomainBuilder` for planning tasks and `CrowdConfigBuilder` for archetypes and local actions. Keep each builder's handles and LUT offsets local to that builder. Handles store dense IDs, so the same numeric ID can exist in different assets.

Call `diagnose()` before consuming a builder. `CookDiagnostics::errors()` lists blocking problems and `warnings()` reports issues such as unreachable scopes, unused actions or empty archetypes. `build()` checks bindings even if you skip diagnostics. The resulting `BuiltHtnDomain::domain()` and `BuiltCrowdConfig::config()` borrow validated, owned runtime tables.

```rust
use krisix::prelude::*;
use krisix_cook::prelude::*;

fn main() -> Result<(), CookError> {
    let _fp = DeterministicFpGuard::enter();
    let mut brain = BrainBuilder::new(1, 1);
    let root = brain.add_scope("camp", None, UnhandledCompletionPolicy::Stay);
    let wait = brain.add_action("wait", ActionDraft::new(ChannelId(0)));
    brain.scope_action(root, wait);
    assert!(brain.diagnose().is_empty());
    let built = brain.build()?;

    let mut crowd = CrowdConfigBuilder::new();
    let march = crowd.add_action("march", CrowdActionDraft::new().priority(4));
    let guard = crowd.add_archetype("guard");
    crowd.archetype_action(guard, march);
    let config = crowd.build()?;
    let extras = BundleExtras::new().with_crowd_config(&config).with_symbols(true);
    assert!(!diagnose_bundle(&built, &extras).has_errors());
    let bundle: CookedBundle = cook_bundle(&built, extras)?;
    let decoded = decode_bundle(bundle.as_bytes(), &WireLimits::default(), DecodeOptions::new())?;
    let options = decoded.diff_options()?;
    assert_eq!(options.symbols_brain_hash, Some(built.brain.hash()));
    Ok(())
}
```

The example uses `alloc,crowd`. Add `with_spatial_grid` and `with_htn_domain` for other extensions. `diagnose_bundle` reports incompatible HTN primitives and target writes by name. Cooking and decoding reject incompatible pairs with `CookError::CrossAssetMismatch`. `cook_brain` is the Core-only convenience wrapper.

## Declarative authoring

Enable `serde` to deserialize `authoring::BundleDocument` with a self-describing Serde format such as JSON. The following document defines a named channel, a score input and a single action.

```json
{
  "brain": {
    "schema_version": 1,
    "num_channels": 1,
    "default_cadence_period": 1,
    "root_scope": "camp",
    "channels": { "0": "movement" },
    "persistent_slots": [{ "name": "energy", "initial": { "Score": 0.75 } }],
    "scopes": [{ "name": "camp", "actions": ["walk"] }],
    "actions": [{
      "name": "walk",
      "channel": "movement",
      "considerations": [{
        "source": { "Slot": "energy" },
        "curve": { "Linear": { "y0": 0.0, "y1": 1.0 } }
      }]
    }]
  },
  "include_symbols": true
}
```

Lists assign IDs in declaration order. References to scopes, actions, quota pools, slots, facts, tasks and archetype actions use names. Transient, persistent and group slots share a namespace. Forward scope and subtask references are supported. Host channels, inputs, probes and events accept numeric IDs or names from the corresponding symbol maps. Resources accept a mask or a list of bit names. Numeric symbol keys must be unique, including alternate spellings such as `"0"` and `"00"`. Only targeted actions can use `TargetPaired` inputs. A `BakedLut` curve holds 2 to 65,535 samples directly.

Use `quota_pool` and `secondary_quota_pool` for an atomic pair with one `quota_lease_ticks` duration. The pools must be distinct and accept a common target kind. Declare shared inputs in `group_slots` and list cooldown group names in `cooldown_groups`. Refer to a name from the action's `cooldown_group` field.

`BundleDocument::compile()` runs the builders, `diagnose_bundle` and `cook_bundle`. A successful `CompiledAuthoring` contains the bound assets, cooked bytes and warnings. Invalid documents return `CookDiagnostics`. Add `htn` or `crowd` for their document fields. An HTN primitive names a Core action and can read a target fact. Compound methods can monitor execution conditions. Crowd archetypes reference local action names.

## Wire v1 and checkpoint inspection

Wire v1 uses section schema 1 inside a version 1 envelope. Bundles store required Core and any attached Spatial grid, HTN domain and Crowd configuration in section order. The optional `DEBUG_SYMBOLS` section holds sixteen maps covering Core scopes, actions, pools, cooldown groups, transient, persistent and group slots, inputs, channels, resource bits, events and probes, plus HTN facts and tasks and Crowd archetypes and actions. Names stay outside runtime hashes. Use `extract_debug_symbols_with_hash` to recover names without loading the extensions, or `symbols.hydrate_trace(event)` to resolve a structured Core event.

Pass `decoded.symbols.as_deref()` and `decoded.diff_options()?` to `diff_checkpoints` for asset-specific names and grid coordinates. The diff checks `brain_hash`, `domain_hash` and `config_hash` independently on each side. Unmatched IDs stay numeric. If you omit a provenance hash, the two checkpoints must agree on that asset hash for names to appear.

Core checkpoints include agent memberships, registered groups and their slot values, and both lease partitions. Pool keying lives in the compiled brain. Grid layer overrides live in the grid configuration referenced by the checkpoint hash. Graph checkpoints carry per-layer rates and mutable edge weights directly. Flow comparisons cover the origin, weighted goals, portals and search state. EQS reports include generators and query tags. HTN comparisons cover method monitors and dirty facts. Crowd comparisons match cadences by `CrowdGroup`, regiment orders by `AgentId` and units by `CrowdUnitId`. Disabled extensions use `SectionComparison::RawBytes`.

## Hot reload

`classify_brain_compatibility` checks the kernel's static layout rules. `ParametersOnly` allows a reload attempt. Changing group slot defaults, cooldown group count or action membership requires a rebuild. Cooldown durations can be tuned in place. The kernel still checks live executions, proposals and lease counts before publication. `classify_bundle_compatibility` distinguishes `SymbolsOnly` from `Unchanged` and reports `RebuildRequired` when a logical extension asset changes. Physical grid storage options do not affect this decision.

Run the offline authoring, live hot-reload, bundling, and structural checkpoint diffing examples from a checkout:

```sh
cargo run -p krisix-cook --features serde --example authoring_and_hot_reload
cargo run -p krisix-cook --all-features --example cook_and_diff
```

## Cargo Features

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | **on** | Includes `alloc` and forwards standard library support. |
| `alloc` | via `std` | Builders, diagnostics, `CookedBundle` codecs, debug symbols, and structural checkpoint diffing. |
| `spatial` | off | Spatial grid bundling and structural Grid / Graph / EQS / FlowField checkpoint diffs. |
| `htn` | off | `HtnDomainBuilder`, cross-asset HTN/Core validation, and planner checkpoint diffs. |
| `crowd` | off | `CrowdConfigBuilder` and keyed `CROWD_STATE` checkpoint diffs. |
| `serde` | off | Full `Serialize + Deserialize` for `authoring::*Document`, `CookedBundle`, `DebugSymbolTable` and `CookDiagnostics`. `HydratedTrace` and `CheckpointDiff` implement `Serialize` only. |

## License

Dual-licensed under either [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
