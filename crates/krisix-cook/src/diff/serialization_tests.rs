use super::*;
use crate::CookedBundle;
use serde::{
    Serialize, Serializer,
    de::value::Error,
    ser::{Impossible, SerializeStruct},
};

// Check the public data model without a format-specific dependency.
#[derive(Debug, PartialEq)]
enum Shape {
    Struct(&'static str, Vec<&'static str>),
    Variant(&'static str),
    Bytes(Vec<u8>),
    Text(String),
    Map(Vec<(&'static str, Shape)>),
    Seq(Vec<Shape>),
    Pairs(Vec<(Shape, Shape)>),
    Tagged(&'static str, alloc::boxed::Box<Shape>),
    Bool(bool),
    UInt(u64),
    Int(i32),
    Float(f32),
    None,
}

struct Probe;
struct Fields(
    &'static str,
    usize,
    Vec<&'static str>,
    Vec<(&'static str, Shape)>,
);
impl SerializeStruct for Fields {
    type Ok = Shape;
    type Error = Error;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Error> {
        if !matches!(
            self.0,
            "FieldDiff" | "SectionDiff" | "CheckpointDiff" | "HydratedTrace"
        ) {
            self.3.push((key, value.serialize(Probe)?));
        }
        self.2.push(key);
        Ok(())
    }
    fn end(self) -> Result<Shape, Error> {
        assert_eq!(self.1, self.2.len());
        if self.3.is_empty() {
            Ok(Shape::Struct(self.0, self.2))
        } else {
            Ok(Shape::Map(self.3))
        }
    }
}

macro_rules! unsupported {
        ($($name:ident ($($arg:ty),*) -> $result:ty; )*) => {$(
            fn $name(self, $(_: $arg),*) -> Result<$result, Error> { panic!(stringify!($name)) }
        )*};
    }
type Unsupported = Impossible<Shape, Error>;
impl Serializer for Probe {
    type Ok = Shape;
    type Error = Error;
    type SerializeStruct = Fields;
    type SerializeSeq = Items;
    type SerializeTuple = Unsupported;
    type SerializeTupleStruct = Unsupported;
    type SerializeTupleVariant = Unsupported;
    type SerializeMap = Unsupported;
    type SerializeStructVariant = Fields;
    fn serialize_struct(self, name: &'static str, n: usize) -> Result<Fields, Error> {
        Ok(Fields(name, n, Vec::new(), Vec::new()))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Items, Error> {
        Ok(Items(Vec::new()))
    }
    fn serialize_str(self, value: &str) -> Result<Shape, Error> {
        Ok(Shape::Text(value.into()))
    }
    fn serialize_bytes(self, bytes: &[u8]) -> Result<Shape, Error> {
        Ok(Shape::Bytes(bytes.to_vec()))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        name: &'static str,
    ) -> Result<Shape, Error> {
        Ok(Shape::Variant(name))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<Shape, Error> {
        v.serialize(self)
    }
    fn serialize_none(self) -> Result<Shape, Error> {
        Ok(Shape::None)
    }
    fn serialize_bool(self, v: bool) -> Result<Shape, Error> {
        Ok(Shape::Bool(v))
    }
    fn serialize_i32(self, v: i32) -> Result<Shape, Error> {
        Ok(Shape::Int(v))
    }
    fn serialize_f32(self, v: f32) -> Result<Shape, Error> {
        Ok(Shape::Float(v))
    }
    fn serialize_u8(self, v: u8) -> Result<Shape, Error> {
        self.serialize_u64(v.into())
    }
    fn serialize_u16(self, v: u16) -> Result<Shape, Error> {
        self.serialize_u64(v.into())
    }
    fn serialize_u32(self, v: u32) -> Result<Shape, Error> {
        self.serialize_u64(v.into())
    }
    fn serialize_u64(self, v: u64) -> Result<Shape, Error> {
        Ok(Shape::UInt(v))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        v: &T,
    ) -> Result<Shape, Error> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        name: &'static str,
        v: &T,
    ) -> Result<Shape, Error> {
        Ok(Shape::Tagged(
            name,
            alloc::boxed::Box::new(v.serialize(self)?),
        ))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        name: &'static str,
        n: usize,
    ) -> Result<Fields, Error> {
        self.serialize_struct(name, n)
    }
    fn collect_map<K: Serialize, V: Serialize, I: IntoIterator<Item = (K, V)>>(
        self,
        items: I,
    ) -> Result<Shape, Error> {
        items
            .into_iter()
            .map(|(k, v)| Ok((k.serialize(Probe)?, v.serialize(Probe)?)))
            .collect::<Result<_, _>>()
            .map(Shape::Pairs)
    }
    unsupported! {
    serialize_char(char) -> Shape;
        serialize_i8(i8) -> Shape; serialize_i16(i16) -> Shape;  serialize_i64(i64) -> Shape;

         serialize_f64(f64) -> Shape;
        serialize_unit() -> Shape; serialize_unit_struct(&'static str) -> Shape;
         serialize_tuple(usize) -> Unsupported;
        serialize_map(Option<usize>) -> Unsupported; serialize_tuple_struct(&'static str, usize) -> Unsupported;
        serialize_tuple_variant(&'static str, u32, &'static str, usize) -> Unsupported;

    }
}

impl serde::ser::SerializeStructVariant for Fields {
    type Ok = Shape;
    type Error = Error;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        k: &'static str,
        v: &T,
    ) -> Result<(), Error> {
        SerializeStruct::serialize_field(self, k, v)
    }
    fn end(self) -> Result<Shape, Error> {
        Ok(Shape::Tagged(
            self.0,
            alloc::boxed::Box::new(SerializeStruct::end(self)?),
        ))
    }
}

#[test]
fn reports_and_assets_serialize_with_stable_field_names() {
    use alloc::vec;
    let field = FieldDiff {
        path: "scope".into(),
        left: "0".into(),
        right: "1".into(),
    };
    assert_eq!(
        field.serialize(Probe).unwrap(),
        Shape::Struct("FieldDiff", vec!["path", "left", "right"])
    );
    let section = SectionDiff {
        section: "CORE",
        comparison: SectionComparison::Structural,
        identical: false,
        left_len: 1,
        right_len: 1,
        diffs: vec![field],
        truncated_count: 0,
    };
    assert_eq!(
        section.comparison.serialize(Probe).unwrap(),
        Shape::Variant("Structural")
    );
    assert_eq!(
        section.serialize(Probe).unwrap(),
        Shape::Struct(
            "SectionDiff",
            vec![
                "section",
                "comparison",
                "identical",
                "left_len",
                "right_len",
                "diffs",
                "truncated_count"
            ]
        )
    );
    let report = CheckpointDiff {
        identical: false,
        sections: vec![section],
    };
    assert_eq!(
        report.serialize(Probe).unwrap(),
        Shape::Struct("CheckpointDiff", vec!["identical", "sections"])
    );
    assert_eq!(
        CookedBundle(vec![1, 2]).serialize(Probe).unwrap(),
        Shape::Bytes(vec![1, 2])
    );
    let Shape::Map(fields) = DebugSymbolTable::default().serialize(Probe).unwrap() else {
        panic!("expected a symbol table")
    };
    assert_eq!(
        fields.into_iter().map(|(name, _)| name).collect::<Vec<_>>(),
        vec![
            "scopes",
            "actions",
            "quota_pools",
            "transient_slots",
            "persistent_slots",
            "group_slots",
            "cooldown_groups",
            "inputs",
            "channels",
            "resource_bits",
            "events",
            "probes",
            "htn_facts",
            "htn_tasks",
            "crowd_archetypes",
            "crowd_actions"
        ]
    );
}

struct Items(Vec<Shape>);
impl serde::ser::SerializeSeq for Items {
    type Ok = Shape;
    type Error = Error;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
        self.0.push(value.serialize(Probe)?);
        Ok(())
    }
    fn end(self) -> Result<Shape, Error> {
        Ok(Shape::Seq(self.0))
    }
}
impl<'de> serde::de::IntoDeserializer<'de, Error> for Shape {
    type Deserializer = Self;
    fn into_deserializer(self) -> Self {
        self
    }
}
impl<'de> serde::Deserializer<'de> for Shape {
    type Error = Error;
    fn deserialize_any<V: serde::de::Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
        use serde::de::value::{MapDeserializer, SeqDeserializer};
        match self {
            Self::UInt(n) => v.visit_u64(n),
            Self::Int(n) => v.visit_i32(n),
            Self::Float(n) => v.visit_f32(n),
            Self::Bool(b) => v.visit_bool(b),
            Self::Pairs(items) => v.visit_map(MapDeserializer::new(items.into_iter())),
            Self::Text(text) => v.visit_string(text),
            Self::Map(fields) => v.visit_map(MapDeserializer::new(fields.into_iter())),
            Self::Seq(items) => v.visit_seq(SeqDeserializer::new(items.into_iter())),
            Self::Bytes(bytes) => v.visit_byte_buf(bytes),
            _ => panic!("probe only recorded field names"),
        }
    }
    fn deserialize_option<V: serde::de::Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
        match self {
            Self::None => v.visit_none(),
            s => v.visit_some(s),
        }
    }
    fn deserialize_enum<V: serde::de::Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        v: V,
    ) -> Result<V::Value, Error> {
        use serde::de::value::{MapAccessDeserializer, MapDeserializer, StrDeserializer};
        match self {
            Self::Variant(s) => v.visit_enum(StrDeserializer::new(s)),
            Self::Tagged(s, inner) => v.visit_enum(MapAccessDeserializer::new(
                MapDeserializer::new(core::iter::once((s, *inner))),
            )),
            _ => panic!("expected an enum"),
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct newtype_struct seq tuple
        tuple_struct map struct identifier ignored_any
    }
}

#[test]
fn bundle_and_diagnostics_roundtrip() {
    use crate::prelude::{BrainBuilder, CookDiagnostic, CookDiagnostics};
    use serde::Deserialize;
    let bundle = CookedBundle(alloc::vec![0, 1, 255]);
    assert_eq!(
        CookedBundle::deserialize(bundle.serialize(Probe).unwrap()).unwrap(),
        bundle
    );
    let report = BrainBuilder::new(0, 0).diagnose();
    let entry = &report.entries()[0];
    assert_eq!(
        &CookDiagnostic::deserialize(entry.serialize(Probe).unwrap()).unwrap(),
        entry
    );
    assert_eq!(
        CookDiagnostics::deserialize(report.serialize(Probe).unwrap()).unwrap(),
        report
    );
}

fn authoring_document() -> crate::authoring::BundleDocument {
    use crate::authoring::*;
    use alloc::{collections::BTreeMap, vec};
    let scope = |name: &str, parent: Option<&str>| ScopeDoc {
        name: name.into(),
        parent: parent.map(String::from),
        actions: vec!["move".into()],
        unhandled_completion: UnhandledCompletionDoc::Stay,
        failure_target: None,
    };
    let curves = [
        ResponseCurveDoc::Linear { y0: 0., y1: 1. },
        ResponseCurveDoc::Step {
            threshold: 0.5,
            below: 0.,
            above: 1.,
        },
        ResponseCurveDoc::Smoothstep { y0: 0., y1: 1. },
        ResponseCurveDoc::Polynomial {
            exponent: 2,
            y0: 0.,
            y1: 1.,
        },
        ResponseCurveDoc::RationalSigmoid {
            k: 2.,
            y0: 0.,
            y1: 1.,
        },
        ResponseCurveDoc::BakedLut(vec![0., 0.5, 1.]),
    ];
    let action = ActionDoc {
        name: "move".into(),
        channel: IdDoc::Name("motion".into()),
        priority: 2,
        resources: ResourcesDoc::Names(vec!["legs".into()]),
        targeted: true,
        aggregation: AggregationDoc::Minimum,
        weight: 1.,
        hysteresis_multiplier: 1.,
        hysteresis_additive: 0.,
        min_commit: 1,
        cooldown: 2,
        max_duration: Some(10),
        cooldown_group: None,
        secondary_quota_pool: None,
        quota_pool: Some("spots".into()),
        quota_lease_ticks: 5,
        delivery: DeliveryDoc::Continuous,
        considerations: curves
            .into_iter()
            .map(|curve| ConsiderationDoc {
                source: InputSourceDoc::Slot("ready".into()),
                domain_min: 0.,
                domain_max: 1.,
                curve,
            })
            .collect(),
    };
    let brain = BrainDocument {
        schema_version: SCHEMA_VERSION,
        num_channels: 1,
        default_cadence_period: 1,
        root_scope: "root".into(),
        optimize_scope_action_order: true,
        channels: BTreeMap::from([(0, "motion".into())]),
        resource_bits: BTreeMap::from([(31, "legs".into())]),
        events: BTreeMap::from([(u32::MAX, "danger".into())]),
        probes: BTreeMap::from([(7, "cover".into())]),
        inputs: BTreeMap::new(),
        quota_pools: vec![QuotaPoolDoc {
            name: "spots".into(),
            capacity: 2,
            keying: QuotaKeyingDoc::ByGroupAndSlot,
        }],
        transient_slots: vec![SlotDoc {
            name: "ready".into(),
            initial: SlotValueDoc::Bool(true),
        }],
        group_slots: vec![],
        cooldown_groups: vec![],
        persistent_slots: vec![SlotDoc {
            name: "count".into(),
            initial: SlotValueDoc::Int(1),
        }],
        scopes: vec![scope("leaf", Some("root")), scope("root", None)],
        actions: vec![action],
        transitions: vec![TransitionDoc {
            from: "root".into(),
            to: "leaf".into(),
            tier: 1,
            priority: 3,
            trigger: TransitionTriggerDoc::OnSlotCompare {
                slot: "count".into(),
                op: CompareOpDoc::Gt,
                expected: SlotValueDoc::Int(0),
            },
            slot_writes: vec![SlotWriteDoc {
                slot: "count".into(),
                op: SlotWriteOpDoc::AddInt(-1),
            }],
        }],
    };
    #[cfg(feature = "htn")]
    let htn = Some(HtnDocument {
        facts: ["energy", "limit"]
            .map(|n| FactDoc {
                name: n.into(),
                kind: FactKindDoc::Score,
                default: FactValueDoc::Score(0.5),
            })
            .into(),
        tasks: vec![
            TaskDoc {
                name: "travel".into(),
                kind: TaskKindDoc::Compound {
                    methods: vec![MethodDoc {
                        preconditions: vec![FactConditionDoc::ScoreGt {
                            fact: "energy".into(),
                            min: 0.1,
                        }],
                        exec_conditions: vec![FactConditionDoc::CompareFacts {
                            lhs: "energy".into(),
                            rhs: "limit".into(),
                            op: FactCompareOpDoc::Le,
                        }],
                        subtasks: vec!["walk".into()],
                    }],
                },
            },
            TaskDoc {
                name: "walk".into(),
                kind: TaskKindDoc::Primitive(PrimitiveDoc {
                    action: "move".into(),
                    target: TargetDoc::Slot(3),
                    target_fact: None,
                    preconditions: vec![],
                    exec_conditions: vec![FactConditionDoc::ScoreLt {
                        fact: "limit".into(),
                        max: 1.,
                    }],
                    effects: [
                        FactEffectOpDoc::CopyFact("limit".into()),
                        FactEffectOpDoc::AddScore(-0.25),
                    ]
                    .map(|op| FactEffectDoc {
                        fact: "energy".into(),
                        op,
                        effect_type: EffectTypeDoc::PlanAndExecute,
                    })
                    .into(),
                }),
            },
        ],
    });
    #[cfg(feature = "crowd")]
    let crowd = Some(CrowdDocument {
        inputs: BTreeMap::new(),
        actions: vec![CrowdActionDoc {
            name: "march".into(),
            priority: 0,
            aggregation: AggregationDoc::Product,
            weight: 1.,
            hysteresis_multiplier: 1.,
            hysteresis_additive: 0.,
            min_commit: 0,
            cooldown: 2,
            considerations: vec![CrowdConsiderationDoc {
                input: IdDoc::Id(0),
                domain_min: 0.,
                domain_max: 1.,
                curve: ResponseCurveDoc::BakedLut(vec![0., 1.]),
            }],
        }],
        archetypes: vec![CrowdArchetypeDoc {
            name: "guard".into(),
            actions: vec!["march".into()],
        }],
    });
    BundleDocument {
        brain,
        #[cfg(feature = "htn")]
        htn,
        #[cfg(feature = "crowd")]
        crowd,
        include_symbols: true,
    }
}

#[test]
fn authoring_rejects_duplicate_numeric_symbol_keys() {
    use crate::authoring::*;
    use alloc::vec;
    use serde::Deserialize;

    for second in ["0", "00"] {
        let input = |field| {
            Shape::Map(vec![(
                field,
                Shape::Pairs(vec![
                    (Shape::Text("0".into()), Shape::Text("first".into())),
                    (Shape::Text(second.into()), Shape::Text("second".into())),
                ]),
            )])
        };
        for field in ["channels", "resource_bits", "events", "probes", "inputs"] {
            let err = BrainDocument::deserialize(input(field)).unwrap_err();
            assert!(
                err.to_string().contains("duplicate symbol ID 0"),
                "{field}: {err}"
            );
        }
        #[cfg(feature = "crowd")]
        {
            let err = CrowdDocument::deserialize(input("inputs")).unwrap_err();
            assert!(err.to_string().contains("duplicate symbol ID 0"), "{err}");
        }
    }
}

#[test]
fn authoring_rejects_paired_input_on_untargeted_action() {
    use crate::{authoring::*, validate::DiagnosticCode};
    let _fp = krisix::prelude::DeterministicFpGuard::enter();
    let mut doc = authoring_document();
    let action = &mut doc.brain.actions[0];
    action.targeted = false;
    action.quota_pool = None;
    action.quota_lease_ticks = 0;
    action.considerations[1].source = InputSourceDoc::TargetPaired(IdDoc::Id(0));
    let report = doc.compile().unwrap_err();
    let error = report.errors().next().unwrap();
    assert_eq!(error.code, DiagnosticCode::InvalidBrainStructure);
    assert_eq!(error.subject, "move");
    assert!(error.message.contains("consideration[1]"));
    assert!(error.message.contains("TargetPaired"));
}

#[test]
fn authoring_lut_capacity_preserves_asset_and_field() {
    use crate::{authoring::ResponseCurveDoc::BakedLut, validate::DiagnosticCode};
    let _fp = krisix::prelude::DeterministicFpGuard::enter();
    let mut doc = authoring_document();
    let max = usize::from(u16::MAX);
    doc.brain.actions[0].considerations[0].curve = BakedLut(alloc::vec![0.5; max]);
    doc.compile().unwrap();
    doc.brain.actions[0].considerations[0].curve = BakedLut(alloc::vec![0.5; max + 1]);
    let report = doc.compile().unwrap_err();
    let error = report.errors().next().unwrap();
    assert_eq!(error.code, DiagnosticCode::CapacityExceeded);
    assert_eq!(
        error.subject,
        "brain.actions[move].considerations[0].curve.BakedLut"
    );
    #[cfg(feature = "crowd")]
    {
        let mut crowd = doc.crowd.unwrap();
        crowd.actions[0].considerations[0].curve = BakedLut(alloc::vec![0.5; max]);
        crowd.compile().unwrap();
        crowd.actions[0].considerations[0].curve = BakedLut(alloc::vec![0.5; max + 1]);
        let report = crowd.compile().unwrap_err();
        let error = report.errors().next().unwrap();
        assert_eq!(error.code, DiagnosticCode::CapacityExceeded);
        assert_eq!(
            error.subject,
            "crowd.actions[march].considerations[0].curve.BakedLut"
        );
    }
}

#[cfg(feature = "crowd")]
#[test]
fn crowd_authoring_reports_local_build_errors() {
    use crate::{authoring::ResponseCurveDoc, validate::DiagnosticCode};
    let _fp = krisix::prelude::DeterministicFpGuard::enter();
    let mut doc = authoring_document();
    doc.crowd.as_mut().unwrap().actions[0].considerations[0].curve =
        ResponseCurveDoc::BakedLut(alloc::vec![1.]);
    let report = doc.compile().unwrap_err();
    let error = report.errors().next().unwrap();
    assert_eq!(error.code, DiagnosticCode::CrowdInvalidConfig);
    assert!(error.message.contains("at least two LUT samples"));
    assert_eq!(
        error.subject,
        "crowd.actions[march].considerations[0].curve.BakedLut"
    );
    doc.crowd.as_mut().unwrap().actions[0].weight = -1.;
    let report = doc.compile().unwrap_err();
    let error = report.errors().next().unwrap();
    assert_eq!(error.code, DiagnosticCode::CrowdInvalidConfig);
    assert_eq!(error.subject, "crowd.actions[march].weight");
}

#[cfg(feature = "htn")]
#[test]
fn positioned_authoring_round_trips_through_serde_and_wire_v1_bundle() {
    use crate::{
        authoring::*,
        prelude::{DecodeOptions, decode_bundle},
    };
    use serde::Deserialize;
    let _fp = krisix::prelude::DeterministicFpGuard::enter();
    let mut doc = authoring_document();
    let target = TargetDoc::Positioned {
        chunk_x: -1,
        chunk_y: 2,
        floor: 3,
        local_x: 4,
        local_y: 5,
        entity: u64::MAX,
    };
    let TaskKindDoc::Primitive(step) = &mut doc.htn.as_mut().unwrap().tasks[1].kind else {
        panic!()
    };
    step.target = target;
    doc.brain.quota_pools[0].keying = QuotaKeyingDoc::ByGroupAndTarget;
    let copy = BundleDocument::deserialize(doc.serialize(Probe).unwrap()).unwrap();
    assert_eq!(doc, copy);
    let built = copy.compile().unwrap();
    let decoded = decode_bundle(
        built.cooked.as_bytes(),
        &WireLimits::default(),
        DecodeOptions::new(),
    )
    .unwrap();
    let domain = decoded.htn_domain.unwrap();
    let krisix_htn::domain::TaskDef::Primitive { default_target, .. } = domain.tasks()[1] else {
        panic!()
    };
    assert_eq!(
        default_target,
        TargetKey::positioned(
            krisix::identity::CellKey {
                chunk_x: -1,
                chunk_y: 2,
                floor: 3,
                local_x: 4,
                local_y: 5
            },
            u64::MAX
        )
    );
}

#[test]
fn authoring_round_trip_preserves_order_bindings_and_cooked_bytes() {
    use crate::prelude::{BundleDocument, DecodeOptions, decode_bundle};
    use serde::Deserialize;
    let _fp = krisix::prelude::DeterministicFpGuard::enter();
    let doc = authoring_document();
    let mut copy = BundleDocument::deserialize(doc.serialize(Probe).unwrap()).unwrap();
    assert_eq!(doc, copy);
    let built = doc.compile().unwrap();
    assert_eq!(built.cooked, copy.compile().unwrap().cooked);
    let decoded = decode_bundle(
        built.cooked.as_bytes(),
        &WireLimits::default(),
        DecodeOptions::new(),
    )
    .unwrap();
    assert_eq!(decoded.brain.root_scope(), ScopeId(1));
    assert_eq!(decoded.brain.actions()[0].resources.0, 1 << 31);
    assert_eq!(decoded.brain.considerations().len(), 6);
    let names = decoded.symbols.unwrap();
    assert_eq!(
        DebugSymbolTable::deserialize(names.serialize(Probe).unwrap()).unwrap(),
        *names
    );
    assert_eq!(names.events[&u32::MAX], "danger");
    assert_eq!(names.probes[&7], "cover");
    #[cfg(feature = "htn")]
    {
        assert_eq!(names.htn_facts[&1], "limit");
        assert_eq!(names.htn_tasks[&1], "walk");
        let domain = decoded.htn_domain.unwrap();
        assert_eq!(domain.methods()[0].exec_cond_len, 1);
        assert_eq!(domain.effects().len(), 2);
    }
    #[cfg(feature = "crowd")]
    {
        assert_eq!(names.crowd_actions[&0], "march");
        assert_eq!(names.crowd_archetypes[&0], "guard");
    }
    copy.brain.transient_slots[0].name = "count".into();
    assert!(
        copy.compile()
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    copy.brain.transient_slots[0].name = "unknown".into();
    assert!(copy.compile().unwrap_err().to_string().contains("ready"));
    copy.brain.schema_version = 2;
    assert!(
        copy.compile()
            .unwrap_err()
            .to_string()
            .contains("schema_version")
    );
}

#[test]
fn shared_slots_bindings_and_cooldown_domains_serialize_and_validate() {
    use crate::{
        authoring::*,
        compatibility::{AssetCompatibility::*, classify_brain_compatibility},
    };
    use serde::Deserialize;
    let _fp = krisix::prelude::DeterministicFpGuard::enter();
    let mut doc = authoring_document().brain;
    doc.group_slots.push(SlotDoc {
        name: "alert".into(),
        initial: SlotValueDoc::Bool(true),
    });
    doc.cooldown_groups.push("spells".into());
    doc.actions[0].considerations[0].source = InputSourceDoc::Slot("alert".into());
    doc.actions[0].cooldown_group = Some("spells".into());
    doc.quota_pools.push(QuotaPoolDoc {
        name: "cover".into(),
        capacity: 1,
        keying: QuotaKeyingDoc::ByGroupAndVantageCell,
    });
    doc.actions[0].secondary_quota_pool = Some("cover".into());
    assert!(doc.compile().is_err());
    doc.quota_pools[0].keying = QuotaKeyingDoc::ByTarget;
    let restored = BrainDocument::deserialize(doc.serialize(Probe).unwrap()).unwrap();
    assert_eq!(doc, restored);
    let old = restored.compile().unwrap();
    assert_eq!(old.brain.actions()[0].quota_bindings.len(), 2);
    assert_eq!(
        DebugSymbolTable::decode_payload(&old.symbols.encode_payload().unwrap()).unwrap(),
        old.symbols
    );
    doc.actions[0].cooldown += 1;
    assert_eq!(
        classify_brain_compatibility(&old.brain, &doc.compile().unwrap().brain),
        ParametersOnly
    );
    doc.actions[0].cooldown_group = None;
    assert_eq!(
        classify_brain_compatibility(&old.brain, &doc.compile().unwrap().brain),
        RebuildRequired
    );
    doc.actions[0].cooldown_group = Some("spells".into());
    doc.group_slots[0].initial = SlotValueDoc::Bool(false);
    assert_eq!(
        classify_brain_compatibility(&old.brain, &doc.compile().unwrap().brain),
        RebuildRequired
    );
    doc.transitions[0].slot_writes[0] = SlotWriteDoc {
        slot: "alert".into(),
        op: SlotWriteOpDoc::Set(SlotValueDoc::Bool(true)),
    };
    assert!(doc.compile().is_err());
    doc.transitions[0].slot_writes.clear();
    doc.actions[0].secondary_quota_pool = Some("spots".into());
    assert!(doc.compile().is_err());
}
