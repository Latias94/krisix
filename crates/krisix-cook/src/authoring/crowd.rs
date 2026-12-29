use super::*;
/// Ordered crowd configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrowdDocument {
    /// Host input labels.
    #[serde(default, deserialize_with = "crate::symbols::symbol_map::deserialize")]
    pub inputs: BTreeMap<u16, String>,
    /// Local action definitions.
    pub actions: Vec<CrowdActionDoc>,
    /// Archetype definitions.
    pub archetypes: Vec<CrowdArchetypeDoc>,
}
/// Local utility action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrowdActionDoc {
    /// Unique crowd action name.
    pub name: String,
    /// Tie-breaking priority.
    #[serde(default)]
    pub priority: u16,
    /// Ordered scoring rule.
    #[serde(default)]
    pub aggregation: AggregationDoc,
    /// Base utility multiplier.
    #[serde(default = "one")]
    pub weight: f32,
    /// Incumbent multiplier.
    #[serde(default = "one")]
    pub hysteresis_multiplier: f32,
    /// Incumbent bonus.
    #[serde(default)]
    pub hysteresis_additive: f32,
    /// Minimum commitment in ticks.
    #[serde(default)]
    pub min_commit: u32,
    /// Restart delay in ticks.
    #[serde(default)]
    pub cooldown: u32,
    /// Scoring axes.
    #[serde(default)]
    pub considerations: Vec<CrowdConsiderationDoc>,
}
/// Crowd input and curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrowdConsiderationDoc {
    /// Unit input.
    pub input: IdDoc<u16>,
    /// Lower clamp limit.
    #[serde(default)]
    pub domain_min: f32,
    /// Upper clamp limit.
    #[serde(default = "one")]
    pub domain_max: f32,
    /// Scoring curve.
    pub curve: ResponseCurveDoc,
}
/// Ordered bindings to crowd actions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrowdArchetypeDoc {
    /// Unique archetype name.
    pub name: String,
    /// Local action names.
    pub actions: Vec<String>,
}
impl CrowdDocument {
    /// Resolve archetype bindings and compile the local action tables.
    pub fn compile(&self) -> Result<BuiltCrowdConfig, CookDiagnostics> {
        self.build(&mut CookDiagnostics::default())
    }
    pub(super) fn build(&self, report: &mut CookDiagnostics) -> Checked<BuiltCrowdConfig> {
        let mut b = CrowdConfigBuilder::new();
        let inputs = Names::symbols("crowd input", &self.inputs)?;
        let mut actions = Names::new("crowd action");
        for a in &self.actions {
            let fields = ActionFields {
                asset: "crowd",
                name: &a.name,
                code: Code::CrowdInvalidConfig,
            };
            let mut draft = CrowdActionDraft::new()
                .priority(a.priority)
                .aggregation(a.aggregation.into())
                .weight(fields.utility("weight", a.weight)?)
                .hysteresis(
                    fields.utility("hysteresis_multiplier", a.hysteresis_multiplier)?,
                    fields.utility("hysteresis_additive", a.hysteresis_additive)?,
                )
                .min_commit_ticks(TickDelta(a.min_commit))
                .cooldown_ticks(TickDelta(a.cooldown));
            for (index, c) in a.considerations.iter().enumerate() {
                draft = draft.consideration_ranged(
                    InputKey(inputs.resolve(&c.input)?),
                    fields.score(index, "domain_min", c.domain_min)?,
                    fields.score(index, "domain_max", c.domain_max)?,
                    c.curve.lower(&fields, index, |v| b.add_lut(v))?,
                );
            }
            actions.insert(&a.name, b.add_action(&a.name, draft))?;
        }
        let mut types = Names::new("archetype");
        for a in &self.archetypes {
            let id = b.add_archetype(&a.name);
            types.insert(&a.name, id)?;
            for n in &a.actions {
                b.archetype_action(id, actions.get(n)?);
            }
        }
        report.extend(b.diagnose());
        if report.has_errors() {
            return Err(core::mem::take(report));
        }
        b.build()
            .map_err(|e| build_failure(Code::CrowdInvalidConfig, "crowd", e))
    }
}
