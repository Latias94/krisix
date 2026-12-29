//! Typed offline authoring of immutable crowd configurations.
use crate::{
    CookError,
    builder::{LutHandle, append_lut},
    validate::{CookDiagnostics, DiagnosticCode as Code, validate_monotonic_lut},
};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    format,
    string::String,
    vec,
    vec::Vec,
};
use krisix::{
    brain::{Aggregation, ConsiderationDef, IndexRange, InputSource, ResponseCurve},
    identity::InputKey,
    score::{NormalizedScore, UtilityValue},
    tick::TickDelta,
};
use krisix_crowd::{
    CompiledCrowdConfig, CrowdActionDef, CrowdActionId, CrowdArchetypeDef, CrowdArchetypeId,
    CrowdConsideration, OwnedCrowdConfigSpec, wire_section,
};

/// Action in this builder's dense table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CrowdActionHandle(pub CrowdActionId);
/// Archetype in this builder's dense table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CrowdArchetypeHandle(pub CrowdArchetypeId);

/// Untargeted utility action with ordered crowd inputs.
#[derive(Debug, Clone)]
pub struct CrowdActionDraft {
    def: CrowdActionDef,
    axes: Vec<CrowdConsideration>,
}
impl Default for CrowdActionDraft {
    fn default() -> Self {
        Self::new()
    }
}
impl CrowdActionDraft {
    /// Start with unit weight, product aggregation and no timing constraints.
    pub fn new() -> Self {
        Self {
            def: CrowdActionDef {
                id: CrowdActionId(0),
                priority: 0,
                aggregation: Aggregation::Product,
                weight: UtilityValue::ONE,
                hysteresis_multiplier: UtilityValue::ONE,
                hysteresis_additive: UtilityValue::ZERO,
                considerations: IndexRange::new(0, 0),
                min_commit_ticks: TickDelta(0),
                cooldown_ticks: TickDelta(0),
            },
            axes: Vec::new(),
        }
    }
    /// Set tie-breaking priority.
    pub fn priority(mut self, value: u16) -> Self {
        self.def.priority = value;
        self
    }
    /// Set the ordered fold rule.
    pub fn aggregation(mut self, value: Aggregation) -> Self {
        self.def.aggregation = value;
        self
    }
    /// Set the score multiplier.
    pub fn weight(mut self, value: UtilityValue) -> Self {
        self.def.weight = value;
        self
    }
    /// Set the incumbent multiplier and bonus.
    pub fn hysteresis(mut self, multiplier: UtilityValue, additive: UtilityValue) -> Self {
        self.def.hysteresis_multiplier = multiplier;
        self.def.hysteresis_additive = additive;
        self
    }
    /// Append an axis over the full normalized domain.
    pub fn consideration(self, input: InputKey, curve: ResponseCurve) -> Self {
        self.consideration_ranged(input, NormalizedScore::ZERO, NormalizedScore::ONE, curve)
    }
    /// Append an axis with a custom clamp window.
    pub fn consideration_ranged(
        mut self,
        input: InputKey,
        domain_min: NormalizedScore,
        domain_max: NormalizedScore,
        curve: ResponseCurve,
    ) -> Self {
        self.axes.push(CrowdConsideration {
            input,
            domain_min,
            domain_max,
            curve,
        });
        self
    }
    /// Set the minimum commitment after entry.
    pub fn min_commit_ticks(mut self, ticks: TickDelta) -> Self {
        self.def.min_commit_ticks = ticks;
        self
    }
    /// Set the restart delay after exit.
    pub fn cooldown_ticks(mut self, ticks: TickDelta) -> Self {
        self.def.cooldown_ticks = ticks;
        self
    }
}

/// Authored crowd actions and ordered archetype bindings.
#[derive(Debug, Default)]
pub struct CrowdConfigBuilder {
    actions: Vec<CrowdActionDraft>,
    archetypes: Vec<Vec<CrowdActionId>>,
    action_names: BTreeMap<CrowdActionId, String>,
    archetype_names: BTreeMap<CrowdArchetypeId, String>,
    lut_table: Vec<NormalizedScore>,
    bindings: BTreeSet<(CrowdArchetypeId, CrowdActionId)>,
    duplicates: BTreeSet<(CrowdArchetypeId, CrowdActionId)>,
    handle_errors: CookDiagnostics,
    overflowed: bool,
}
impl CrowdConfigBuilder {
    /// Create an empty configuration.
    pub fn new() -> Self {
        Self::default()
    }
    /// Append baked samples to this configuration's LUT table.
    pub fn add_lut(&mut self, samples: &[NormalizedScore]) -> Result<LutHandle, CookError> {
        append_lut(&mut self.lut_table, samples)
    }
    /// Require non-decreasing or non-increasing samples.
    pub fn add_monotonic_lut(
        &mut self,
        samples: &[NormalizedScore],
    ) -> Result<LutHandle, CookError> {
        validate_monotonic_lut(samples)?;
        self.add_lut(samples)
    }
    /// Declare an action in stable authored order.
    pub fn add_action(
        &mut self,
        name: impl Into<String>,
        mut draft: CrowdActionDraft,
    ) -> CrowdActionHandle {
        let Ok(i) = u16::try_from(self.actions.len()) else {
            self.overflowed = true;
            return CrowdActionHandle(CrowdActionId(u16::MAX));
        };
        let id = CrowdActionId(i);
        draft.def.id = id;
        self.actions.push(draft);
        self.action_names.insert(id, name.into());
        CrowdActionHandle(id)
    }
    /// Declare an initially empty archetype.
    pub fn add_archetype(&mut self, name: impl Into<String>) -> CrowdArchetypeHandle {
        let Ok(i) = u16::try_from(self.archetypes.len()) else {
            self.overflowed = true;
            return CrowdArchetypeHandle(CrowdArchetypeId(u16::MAX));
        };
        let id = CrowdArchetypeId(i);
        self.archetypes.push(Vec::new());
        self.archetype_names.insert(id, name.into());
        CrowdArchetypeHandle(id)
    }
    /// Attach a local action once. Invalid or repeated bindings block compilation.
    pub fn archetype_action(&mut self, archetype: CrowdArchetypeHandle, action: CrowdActionHandle) {
        let valid = usize::from(action.0.0) < self.actions.len();
        if !valid {
            self.handle_errors.error(
                Code::InvalidHandle,
                "crowd",
                format!("Unknown {:?}", action.0),
            );
        }
        let Some(list) = self.archetypes.get_mut(usize::from(archetype.0.0)) else {
            self.handle_errors.error(
                Code::InvalidHandle,
                "crowd",
                format!("Unknown {:?}", archetype.0),
            );
            return;
        };
        if !valid {
            return;
        }
        if self.bindings.insert((archetype.0, action.0)) {
            list.push(action.0);
        } else {
            self.duplicates.insert((archetype.0, action.0));
        }
    }
    /// Inspect all drafts, including unused actions and empty archetypes.
    pub fn diagnose(&self) -> CookDiagnostics {
        let mut out = self.handle_errors.clone();
        if self.overflowed {
            out.error(Code::CapacityExceeded, "crowd", "Identity table overflow");
        }
        if self.actions.is_empty() {
            out.error(
                Code::CrowdInvalidConfig,
                "actions",
                "Declare at least one action",
            );
        }
        if self.archetypes.is_empty() {
            out.error(
                Code::CrowdInvalidConfig,
                "archetypes",
                "Declare at least one archetype",
            );
        }
        for &(id, action) in &self.duplicates {
            out.error(
                Code::CrowdDuplicateArchetypeAction,
                &self.archetype_names[&id],
                format!(
                    "Action '{}' is attached more than once",
                    self.action_names[&action]
                ),
            );
        }
        let mut used = vec![false; self.actions.len()];
        for (id, name) in &self.archetype_names {
            let list = &self.archetypes[usize::from(id.0)];
            if list.is_empty() {
                out.warn(Code::CrowdEmptyArchetype, name, "No local actions");
            }
            for action in list {
                used[usize::from(action.0)] = true;
            }
        }
        for draft in &self.actions {
            let name = &self.action_names[&draft.def.id];
            if !used[usize::from(draft.def.id.0)] {
                out.warn(
                    Code::CrowdUnusedAction,
                    name,
                    "No archetype uses this action",
                );
            }
            if draft.def.hysteresis_multiplier < UtilityValue::ONE {
                out.error(
                    Code::CrowdInvalidConfig,
                    name,
                    "Hysteresis multiplier must be at least one",
                );
            }
            for (i, c) in draft.axes.iter().enumerate() {
                let axis = ConsiderationDef {
                    source: InputSource::Agent(c.input),
                    domain_min: c.domain_min,
                    domain_max: c.domain_max,
                    curve: c.curve,
                };
                if krisix::iaus::eval_consideration_scalar(c.domain_min, &axis, &self.lut_table)
                    .is_err()
                {
                    out.error(
                        Code::CrowdInvalidConfig,
                        name,
                        format!("Invalid consideration[{i}] domain, curve or LUT range"),
                    );
                }
            }
        }
        out
    }
    /// Flatten in declaration order and bind through the runtime validator.
    ///
    /// # Errors
    ///
    /// Returns [`CookError::CapacityExceeded`] if table indices overflow,
    /// [`CookError::InvalidHandle`] if any archetype or action handle was invalid,
    /// [`CookError::DuplicateBinding`] if an action was bound twice to the same archetype, or
    /// [`CookError::Crowd`] if runtime validation fails.
    pub fn build(self) -> Result<BuiltCrowdConfig, CookError> {
        if self.overflowed {
            return Err(CookError::CapacityExceeded);
        }
        if self.handle_errors.has_errors() {
            return Err(CookError::InvalidHandle);
        }
        if !self.duplicates.is_empty() {
            return Err(CookError::DuplicateBinding);
        }
        let mut spec = OwnedCrowdConfigSpec {
            lut_table: self.lut_table,
            ..Default::default()
        };
        for mut draft in self.actions {
            draft.def.considerations = append(&mut spec.considerations, draft.axes)?;
            spec.actions.push(draft.def);
        }
        for (index, list) in self.archetypes.into_iter().enumerate() {
            spec.archetypes.push(CrowdArchetypeDef {
                id: CrowdArchetypeId(index as u16),
                actions: append(&mut spec.archetype_actions, list)?,
            });
        }
        Ok(BuiltCrowdConfig {
            config: CompiledCrowdConfig::bind_owned(spec)?,
            archetype_names: self.archetype_names,
            action_names: self.action_names,
        })
    }
}
fn append<T>(table: &mut Vec<T>, items: Vec<T>) -> Result<IndexRange, CookError> {
    let range = crate::lower::table_range(table.len(), items.len())?;
    table.extend(items);
    Ok(range)
}

/// Validated crowd configuration with names available to the optional v2 debug section.
#[derive(Debug, Clone)]
pub struct BuiltCrowdConfig {
    config: CompiledCrowdConfig<'static>,
    archetype_names: BTreeMap<CrowdArchetypeId, String>,
    action_names: BTreeMap<CrowdActionId, String>,
}
impl BuiltCrowdConfig {
    /// Borrow runtime-ready tables.
    pub fn config(&self) -> &CompiledCrowdConfig<'static> {
        &self.config
    }

    /// Consume this built crowd asset and take ownership of the `'static` compiled config
    /// (for direct wrapping in `Arc::new(...)` with `CrowdWorld::new_shared`).
    pub fn into_config(self) -> CompiledCrowdConfig<'static> {
        self.config
    }

    /// Consume this built crowd asset into its runtime tables and authoring name maps.
    pub fn into_parts(
        self,
    ) -> (
        CompiledCrowdConfig<'static>,
        BTreeMap<CrowdArchetypeId, String>,
        BTreeMap<CrowdActionId, String>,
    ) {
        (self.config, self.archetype_names, self.action_names)
    }
    /// Canonical hash of the compiled tables.
    pub fn config_hash(&self) -> [u8; 32] {
        self.config.config_hash()
    }
    /// Archetype names by dense identity.
    pub fn archetype_names(&self) -> &BTreeMap<CrowdArchetypeId, String> {
        &self.archetype_names
    }
    /// Action names by dense identity.
    pub fn action_names(&self) -> &BTreeMap<CrowdActionId, String> {
        &self.action_names
    }
    /// Encode the required crowd configuration payload without an envelope.
    pub fn encode_wire_payload(&self) -> Result<Vec<u8>, CookError> {
        let mut bytes = vec![0; wire_section::crowd_config_payload_len(&self.config)?];
        let n = wire_section::encode_crowd_config_payload(&self.config, &mut bytes)?;
        bytes.truncate(n);
        Ok(bytes)
    }
}
