# `krisix-cook`

Author Core brains, HTN domains and crowd configurations offline. The cooker validates the tables with the same binders used by the [Krisix runtime](https://crates.io/crates/krisix) and emits portable `KRISIXBN v1` bundles.

## Author and validate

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

## Wire v1 and checkpoint inspection

Bundles contain required Core, then any attached Spatial grid, HTN domain and Crowd configuration in section order. Optional `DEBUG_SYMBOLS` schema 1 retains its original six Core name tables. HTN and Crowd names stay in the authoring tools. Decoding rejects unsupported required sections. Use `extract_debug_symbols_with_hash` to verify the Core payload and recover names without loading extension runtimes.

Pass `decoded.symbols.as_ref()` and `decoded.diff_options()?` to `diff_checkpoints` for brain-specific names and grid coordinates. `SPATIAL_FLOW_FIELD` comparisons cover terrain, goals, portals, the published field and any in-progress search. `DiffOptions::with_flow_config` enables floor, row and column labels when both logical hashes match. `CROWD_STATE` comparisons merge regiment orders by `AgentId` and units by `CrowdUnitId` so a spawn or removal produces a single presence change. Disabled extensions use `SectionComparison::RawBytes`.

## Features

The crate uses `#![no_std]`. The default `std` feature includes `alloc`. With defaults disabled, enable `alloc` for builders, diagnostics, bundling and diffing. `spatial`, `htn` and `crowd` independently enable their extensions. `serde` includes `alloc` and supports round trips for `CookedBundle`, `DebugSymbolTable`, `CookDiagnostic` and `CookDiagnostics`, plus serialization of hydrated traces and checkpoint reports.

See the [workspace README](https://github.com/Latias94/krisix) and [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md) for quickstart code and asset bundle workflows.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
